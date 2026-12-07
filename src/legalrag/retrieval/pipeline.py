"""M3 hybrid retrieval pipeline with RRF, MMR, and structural/citation boosting."""

import json
import logging
import os
import re

import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any

from .index import (
    BM25SparseIndex,
    ChunkStore,
    FAISSDenseIndex,
    FAISSIVFPQIndex,
    SQLiteFTS5SparseIndex,
)
from .embedding import Embedder, NOMIC_QUERY_PREFIX

logger = logging.getLogger(__name__)

# Index backends are config-selectable so the same retriever serves the flat
# local indexes and the memory-efficient deployment indexes.
DENSE_INDEX_TYPES = {"flat": FAISSDenseIndex, "ivfpq": FAISSIVFPQIndex}
SPARSE_INDEX_TYPES = {"bm25": BM25SparseIndex, "sqlite_fts5": SQLiteFTS5SparseIndex}


def _build_dense(dense_cfg: dict, dimension: int):
    kind = str(dense_cfg.get("type", "flat")).lower()
    if kind == "ivfpq":
        return FAISSIVFPQIndex(
            dimension,
            nlist=int(dense_cfg.get("nlist", 4096)),
            m=int(dense_cfg.get("m", 64)),
            nbits=int(dense_cfg.get("nbits", 8)),
            nprobe=int(dense_cfg.get("nprobe", 16)),
        )
    return FAISSDenseIndex(dimension)


def _build_sparse(sparse_cfg: dict):
    kind = str(sparse_cfg.get("type", "bm25")).lower()
    if kind == "sqlite_fts5":
        return SQLiteFTS5SparseIndex()
    return BM25SparseIndex()


def extract_explicit_references(query: str) -> List[Tuple[str, str]]:
    """Extract explicit legal references from the query (e.g., Article 21, Section 302)."""
    pattern = re.compile(
        r'\b((?:(?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth)\s+Schedule\s+)?Entry|Article|Section|Part|Chapter|Schedule)\s+([IVXLCDM\d]+[A-Z]?)\b', 
        re.IGNORECASE
    )
    refs = []
    for match in pattern.finditer(query):
        ref_type = " ".join(word.capitalize() for word in match.group(1).split())
        refs.append((ref_type, match.group(2).upper()))
    return refs


def is_structural_match(chunk_meta: dict, refs: List[Tuple[str, str]]) -> bool:
    """True if chunk itself is one of the referenced legal units, conforming to hierarchy rules."""
    section = chunk_meta.get("section")
    if not section:
        return False
        
    path_str = " ".join(chunk_meta.get("hierarchy_path", [])).lower()
    
    for ref_type, ref_val in refs:
        combo = f"{ref_type} {ref_val}"
        if section == ref_val or section == combo:
            rt = ref_type.lower()
            if rt == "article":
                if "schedule" in path_str or "appendix" in path_str:
                    continue
                if "part" not in path_str:
                    continue
                return True
            elif rt.endswith("entry"):
                if "schedule" not in path_str:
                    continue
                if rt != "entry":
                    qualifier = rt.replace(" entry", "").strip()
                    if qualifier not in path_str:
                        continue
                return True
            else:
                return True
    return False


def is_hierarchy_match(chunk_meta: dict, refs: List[Tuple[str, str]]) -> bool:
    """True if chunk's hierarchy (parent, hierarchy_path) contains the referenced unit."""
    path = chunk_meta.get("hierarchy_path", [])
    parent = chunk_meta.get("parent")
    for ref_type, ref_val in refs:
        combo = f"{ref_type} {ref_val}"
        for p in path:
            if ref_val == p or combo == p:
                return True
        if parent and (parent == ref_val or parent == combo):
            return True
    return False


def _rrf_score(rank: int, rrf_k: int) -> float:
    """Reciprocal-rank-fusion contribution for a 0-based *rank*.

    A smaller ``rrf_k`` makes each channel's top ranks count more, so a strong
    single-channel hit is not flattened below mediocre dual-channel hits.
    """
    return 1.0 / (rrf_k + rank + 1)


class HybridRetriever:
    def __init__(self, config: dict, category: str = "_merged"):
        self.config = config
        self.retrieval_cfg = config.get("retrieval", {})
        self.category = category
        
        self.index_dir = Path(self.retrieval_cfg.get("index_dir", "data/index"))
        self.top_k = int(self.retrieval_cfg.get("top_k", 10))
        self.rrf_k = int(self.retrieval_cfg.get("rrf_k", 60))
        self.mmr_lambda = float(self.retrieval_cfg.get("mmr_lambda", 0.7))
        self.use_mmr = self.retrieval_cfg.get("use_mmr", True)
        
        self.use_structural_boost = self.retrieval_cfg.get("use_structural_boost", True)
        self.structural_boost = float(self.retrieval_cfg.get("structural_boost_strength", 0.1))
        
        self.use_hierarchy_boost = self.retrieval_cfg.get("use_hierarchy_boost", True)
        self.hierarchy_boost = float(self.retrieval_cfg.get("hierarchy_boost_strength", 0.05))
        
        self.use_citation_boost = self.retrieval_cfg.get("use_citation_boost", True)
        self.citation_boost = float(self.retrieval_cfg.get("citation_boost_strength", 0.05))

        self.model_name = self.retrieval_cfg.get("embedding_model", "nomic-embed-text")
        
        use_sac = config.get("chunking", {}).get("use_sac", True)
        sac_suffix = "sac" if use_sac else "no_sac"
        # Model ids such as "vendor/model:free" contain "/" and ":", which are
        # unsafe in filenames; sanitise so namespaces stay portable.
        safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", self.model_name)
        self.namespace = f"{self.category}_{safe_model}_{sac_suffix}"
        prefix = str(self.index_dir / self.namespace)
        
        self.embedder = Embedder.from_config(self.retrieval_cfg)

        def _resolve(name: str) -> tuple[str, bool]:
            """Return (prefix, model_specific) for a namespace.

            A dense index is reused ONLY when its recorded embedding identity
            (model, dimension, normalization, prefix, preprocessing) exactly
            matches this embedder. An 8B index is never searched with 1B
            vectors, and different dimensions are never mixed.
            """
            specific = str(self.index_dir / name)
            required = None
            identity_fn = getattr(self.embedder, "index_identity", None)
            if identity_fn is not None:
                required = identity_fn()

            def _matches(cand: str) -> bool:
                if not os.path.exists(cand + "_dense.faiss"):
                    return False
                try:
                    with open(cand + "_meta.json", "r", encoding="utf-8") as fh:
                        meta = json.load(fh)
                except Exception:
                    return False
                if required is None:
                    return meta.get("embedding_dimension") == int(self.embedder.dimension)
                return all(meta.get(k) == v for k, v in required.items())

            if _matches(specific):
                return specific, True
            for p in sorted(self.index_dir.glob(f"{self.category}_*_{sac_suffix}_dense.faiss")):
                cand = str(p)[: -len("_dense.faiss")]
                if _matches(cand):
                    return cand, True
            # BM25 is embedding-model independent: reuse this category's
            # existing sparse index (any embedding-space namespace).
            sparse_candidates = sorted(
                p for p in self.index_dir.glob(f"{self.category}_*_{sac_suffix}_sparse_bm25.pkl")
            )
            if sparse_candidates:
                logger.warning(
                    "[%s] no dense index matches embedding identity %s; BM25-only",
                    name, required,
                )
                return str(sparse_candidates[0])[: -len("_sparse_bm25.pkl")], False
            return specific, True

        prefix, model_specific = _resolve(self.namespace)

        self.dense = _build_dense(self.retrieval_cfg.get("dense_index", {}) or {}, self.embedder.dimension)
        try:
            self.dense.load(prefix + "_dense")
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            # No compatible dense index for this embedding space (e.g. the
            # free-hosted 512-d models have not been reindexed yet). Degrade to
            # BM25-only rather than disabling retrieval entirely.
            logger.warning(
                "[%s] dense index unavailable (%s); BM25-only retrieval",
                self.namespace, type(exc).__name__,
            )
            self.dense = None

        self.sparse = _build_sparse(self.retrieval_cfg.get("sparse_index", {}) or {})
        self.sparse.load(prefix + "_sparse")

        self.chunk_store = ChunkStore()
        self.chunk_store.load(str(self.index_dir / "chunk_store.json"))

        self._doc_id_to_idx = {did: i for i, did in enumerate(self.dense.doc_ids)} if self.dense else {}

    def search(self, query: str, query_embedding=None) -> List[Tuple[str, float, dict]]:
        doc_prefix = NOMIC_QUERY_PREFIX if "nomic" in self.model_name else ""
        dense_ok = self.dense is not None
        if dense_ok and query_embedding is not None:
            query_emb = query_embedding
        elif dense_ok:
            try:
                query_emb = self.embedder.encode([query], prompt_prefix=doc_prefix, normalize=True)[0]
            except Exception as exc:  # embedding unavailable -> sparse-only
                logger.warning("dense query embedding failed (%s); using BM25-only", type(exc).__name__)
                dense_ok = False
                query_emb = None
        else:
            query_emb = None

        fetch_k = self.top_k * 5
        dense_results = self.dense.search(query_emb, top_k=fetch_k) if dense_ok else []
        sparse_results = self.sparse.search(query, top_k=fetch_k)
        
        rrf_scores = {}
        for rank, (doc_id, _) in enumerate(dense_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + _rrf_score(rank, self.rrf_k)

        for rank, (doc_id, _) in enumerate(sparse_results):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + _rrf_score(rank, self.rrf_k)
            
        refs = extract_explicit_references(query)
        
        # --- Metadata Candidate Expansion ---
        if refs:
            # We access the protected _store dict for fast scanning
            for did, meta in self.chunk_store._store.items():
                if self.category and self.category != "_merged" and meta.get("category") != self.category:
                    continue
                if is_structural_match(meta, refs):
                    if did not in rrf_scores:
                        rrf_scores[did] = 0.0
        
        candidates = list(rrf_scores.keys())
        
        cited_by = {did: False for did in candidates}
        if self.use_citation_boost:
            for did in candidates:
                meta = self.chunk_store.get(did) or {}
                cites = meta.get("cites", [])
                for cite in cites:
                    c_doc = cite.get("doc")
                    c_sec = cite.get("section")
                    for other_did in candidates:
                        if other_did == did:
                            continue
                        other_meta = self.chunk_store.get(other_did) or {}
                        if other_meta.get("source_doc") == c_doc:
                            if not c_sec or other_meta.get("section") == c_sec:
                                cited_by[other_did] = True

        boosted_scores = {}
        for did in candidates:
            score = rrf_scores[did]
            meta = self.chunk_store.get(did) or {}
            
            if refs:
                if self.use_structural_boost and is_structural_match(meta, refs):
                    score += self.structural_boost
                elif self.use_hierarchy_boost and is_hierarchy_match(meta, refs):
                    score += self.hierarchy_boost
                    
            if self.use_citation_boost and cited_by[did]:
                score += self.citation_boost
                
            boosted_scores[did] = score
            
        sorted_candidates = sorted(boosted_scores.keys(), key=lambda x: boosted_scores[x], reverse=True)
        
        if self.use_mmr and len(sorted_candidates) > 0 and self.dense is not None:
            final_ids = self._apply_mmr(sorted_candidates, boosted_scores)
        else:
            final_ids = sorted_candidates[:self.top_k]
            
        results = []
        for did in final_ids:
            meta = self.chunk_store.get(did) or {}
            results.append((did, boosted_scores[did], meta))
            
        return results

    def _apply_mmr(self, candidates: List[str], scores: Dict[str, float]) -> List[str]:
        cand_embs = []
        valid_cands = []
        valid_scores = []
        for did in candidates:
            if did in self._doc_id_to_idx:
                idx = self._doc_id_to_idx[did]
                vec = self.dense.index.reconstruct(int(idx))
                cand_embs.append(vec)
                valid_cands.append(did)
                valid_scores.append(scores[did])
                
        if not valid_cands:
            return []
            
        cand_embs = np.array(cand_embs, dtype=np.float32)
        
        # Normalize scores to [0, 1] for lambda weighting
        max_s = max(valid_scores)
        min_s = min(valid_scores)
        if max_s > min_s:
            rel_scores = np.array([(s - min_s)/(max_s - min_s) for s in valid_scores])
        else:
            rel_scores = np.ones(len(valid_scores))
            
        # Cosine similarity matrix (assumes vectors are already L2 normalized)
        sim_matrix = np.dot(cand_embs, cand_embs.T)
        
        selected = []
        unselected = list(range(len(valid_cands)))
        
        while len(selected) < self.top_k and unselected:
            if not selected:
                best_idx = max(unselected, key=lambda i: rel_scores[i])
            else:
                best_score = -float('inf')
                best_idx = -1
                for i in unselected:
                    max_sim = max(sim_matrix[i, j] for j in selected)
                    mmr_score = self.mmr_lambda * rel_scores[i] - (1 - self.mmr_lambda) * max_sim
                    if mmr_score > best_score:
                        best_score = mmr_score
                        best_idx = i
                        
            selected.append(best_idx)
            unselected.remove(best_idx)
            
        return [valid_cands[i] for i in selected]
