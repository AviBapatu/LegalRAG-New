"""Retriever construction and federated (cross-category) retrieval for M7.

Each category has its own index namespace and index directory; queries are
fanned out to all three retrievers and merged by reciprocal rank (RRF). The
judgments retriever keeps its configured ``rrf_k`` (10) unchanged.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import yaml

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from legalrag.retrieval import HybridRetriever

def _rrf_score(rank: int, rrf_k: int) -> float:
    return 1.0 / (rrf_k + rank + 1)

# category -> (config file, HybridRetriever category)
CATEGORY_CONFIG: dict[str, tuple[str, str]] = {
    "acts": ("config_acts_eval.yaml", "acts"),
    "constitution": ("config.yaml", "constitution"),
    "judgments": ("config_judgments.yaml", "judgments"),
}
CATEGORIES: tuple[str, ...] = ("acts", "constitution", "judgments")
CROSS_CATEGORY_RRF_K = 60


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_retrievers(root: str | Path, categories: tuple[str, ...] = CATEGORIES) -> dict[str, HybridRetriever]:
    """Build one ``HybridRetriever`` per category from its own config file.

    A category whose index/corpus is not present in this deployment (e.g. the
    judgments index is far larger than Vercel's 500 MB Python bundle) is skipped
    rather than crashing the service; availability is reported via
    ``get_availability``.
    """
    import os
    root = Path(root)
    if os.getenv("LEGALRAG_SPARSE_ONLY") == "1":
        import logging
        import sqlite3
        from legalrag.app.sqlite_retrieval import DeploymentSparseRetriever
        sparse_retrievers = {}
        for category in categories:
            try:
                sparse_retrievers[category] = DeploymentSparseRetriever(root, category)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                logging.getLogger(__name__).warning("SQLite category %s unavailable: %s", category, type(exc).__name__)
        return sparse_retrievers
    from legalrag.retrieval import HybridRetriever
    retrievers: dict[str, HybridRetriever] = {}
    for category in categories:
        config_file, name = CATEGORY_CONFIG[category]
        try:
            cfg = load_config(root / config_file)
            retrievers[category] = HybridRetriever(cfg, category=name)
        except Exception:
            continue
    return retrievers


_AVAILABILITY: dict[str, dict] = {}


def get_availability() -> dict[str, dict]:
    """{category: {"available": bool, "reason": str}} for the current runtime."""
    return _AVAILABILITY


def set_availability(retrievers: dict) -> dict[str, dict]:
    """Record which categories loaded and why the others did not."""
    _AVAILABILITY.clear()
    for category in CATEGORIES:
        if category in retrievers:
            _AVAILABILITY[category] = {"available": True, "reason": ""}
        else:
            _AVAILABILITY[category] = {
                "available": False,
                "reason": "Index/corpus not bundled in this deployment",
            }
    return _AVAILABILITY


class MultiCategoryRetriever:
    """Fan out to per-category retrievers and merge results by rank."""

    def __init__(self, retrievers: dict[str, Any], rrf_k: int = CROSS_CATEGORY_RRF_K) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.last_retrieval_mode = "hybrid"

    def search(self, question: str, top_k: int = 8) -> list[tuple[str, float, dict]]:
        scores: dict[str, float] = {}
        meta: dict[str, dict] = {}
        # Best native (within-category) score per category, used only to break
        # rank-RRF ties: categories use different rrf_k/boost scales, so native
        # scores are not merged directly, but a stronger match should win a tie.
        category_strength: dict[str, float] = {}
        constitutional = bool(re.search(r"\barticle\s+\d+[a-z]?\b", question, re.I)) and bool(re.search(r"\bconstitution(?:al)?\b", question, re.I)) and not re.search(r"\b(section|statute|act|crpc|ipc|bnss|bns)\b", question, re.I)
        # Embed the query ONCE and reuse across every category retriever.
        query_embedding, dense_error = self._query_embedding(question)
        self.last_retrieval_mode = "bm25_only" if dense_error else "hybrid"
        for category, retriever in self.retrievers.items():
            if constitutional and category == "acts" and "constitution" in self.retrievers:
                continue
            try:
                results = retriever.search(question, query_embedding=query_embedding)
            except TypeError:
                results = retriever.search(question)
            except Exception:
                # A dense failure at query time must not break the answer; fall
                # back to BM25-only for every category.
                dense_error = True
                self.last_retrieval_mode = "bm25_only"
                try:
                    results = retriever.search(question, query_embedding=None)
                except Exception:
                    results = []
            if results:
                category_strength[category] = float(results[0][1])
            for rank, (chunk_id, _score, item_meta) in enumerate(results):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + _rrf_score(rank, self.rrf_k)
                merged = dict(item_meta or {})
                merged.setdefault("category", category)
                if dense_error:
                    merged["retrieval_mode"] = "bm25_only"
                meta[chunk_id] = merged

        def _sort_key(chunk_id: str) -> tuple[float, float]:
            category = meta[chunk_id].get("category")
            return (scores[chunk_id], float("inf") if constitutional and category == "constitution" else category_strength.get(category, 0.0))

        ordered = sorted(scores, key=_sort_key, reverse=True)[:top_k]
        return [(cid, scores[cid], meta[cid]) for cid in ordered]

    def _query_embedding(self, question: str):
        """Embed the question once; (embedding, dense_error).

        A dense error means embedding is unavailable (both free models failed /
        key missing), so callers degrade to clearly-labelled BM25-only results.
        """
        first = next(iter(self.retrievers.values()), None)
        embedder = getattr(first, "embedder", None)
        if embedder is None:
            return None, True
        # If no category has a compatible dense index, skip the paid-latency
        # embedding call entirely and retrieve with BM25 only.
        if not any(getattr(r, "dense", None) is not None for r in self.retrievers.values()):
            return None, True
        try:
            return embedder.encode([question], normalize=True)[0], False
        except Exception:
            return None, True

    def related_cases(self, question: str, top_k: int = 5) -> list[tuple[str, float, dict]]:
        """Top judgment results, treated as related cases."""
        retriever = self.retrievers.get("judgments")
        if retriever is None:
            return []
        out: list[tuple[str, float, dict]] = []
        for chunk_id, score, item_meta in retriever.search(question)[:top_k]:
            merged = dict(item_meta or {})
            merged["category"] = "judgments"
            out.append((chunk_id, score, merged))
        return out
