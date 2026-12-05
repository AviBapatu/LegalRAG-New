"""Regression tests: embedding-identity index compatibility & fallback safety."""

import json

import numpy as np
import pytest

from legalrag.retrieval import embedding as EMB
from legalrag.retrieval.embedding import (
    DailyQuotaExhausted,
    OpenRouterEmbedder,
    embedding_identity,
    index_namespace,
)


class Resp:
    def __init__(self, status, dim=512, count=1, body=None):
        self.status_code = status
        self._dim = dim
        self._count = count
        self._body = body

    def json(self):
        if self._body is not None:
            return self._body
        return {"data": [{"embedding": [0.1] * self._dim} for _ in range(self._count)]}


class HTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.models = []

    def post(self, url, *, headers, json):
        self.models.append(json["model"])
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_identity_is_not_dimension_only():
    a = embedding_identity("vendor/a:free", 512, True, "", "none")
    b = embedding_identity("vendor/b:free", 512, True, "", "none")
    assert a["embedding_dimension"] == b["embedding_dimension"]
    assert a != b  # same dims, different model => incompatible
    c = embedding_identity("vendor/a:free", 512, False)
    assert a != c  # normalization is part of identity
    d = embedding_identity("vendor/a:free", 512, True, "search_document: ")
    assert a != d  # preprocessing prefix is part of identity


def test_namespace_is_model_specific():
    ns8 = index_namespace("judgments", "nvidia/nemotron-3.5-embed-8b:free", True)
    ns1 = index_namespace("judgments", "nvidia/nemotron-3.5-embed-1b:free", True)
    assert ns8 != ns1
    assert "/" not in ns8 and ":" not in ns8


def test_cache_is_model_specific():
    http = HTTP([Resp(200)])
    emb = OpenRouterEmbedder(api_key="k", http_client=http)
    emb.encode(["q"])
    # A vector produced by the primary must not satisfy a 1B-only lookup.
    assert emb._cache_get(emb._cache_key(EMB.DEFAULT_EMBED_PRIMARY, "q")) is not None
    assert emb._cache_get(emb._cache_key(EMB.DEFAULT_EMBED_FALLBACK, "q")) is None


def test_build_mode_never_falls_back():
    http = HTTP([Resp(503)])
    emb = OpenRouterEmbedder(api_key="k", http_client=http, allow_fallback=False, max_retries=1)
    with pytest.raises(RuntimeError):
        emb.encode(["doc"])
    assert http.models == [EMB.DEFAULT_EMBED_PRIMARY]  # only one model ever used


def test_query_mode_can_fall_back():
    http = HTTP([Resp(503), Resp(200)])
    emb = OpenRouterEmbedder(api_key="k", http_client=http, max_retries=1)
    emb.encode(["q"])
    assert http.models == [EMB.DEFAULT_EMBED_PRIMARY, EMB.DEFAULT_EMBED_FALLBACK]


def test_daily_quota_is_not_retried_or_fallen_back():
    quota = Resp(429, body={"error": {"message": "Rate limit exceeded: free-models-per-day."}})
    http = HTTP([quota])
    emb = OpenRouterEmbedder(api_key="k", http_client=http, max_retries=3)
    with pytest.raises(DailyQuotaExhausted):
        emb.encode(["q"])
    assert http.models == [EMB.DEFAULT_EMBED_PRIMARY]  # one call, no retry/fallback
    assert emb.daily_quota_exhausted is True
    # Subsequent calls short-circuit without any HTTP request.
    with pytest.raises(DailyQuotaExhausted):
        emb.encode(["q2"])
    assert len(http.models) == 1


def test_per_model_429_still_retries():
    http = HTTP([Resp(429, body={"error": {"message": "provider busy"}}), Resp(200)])
    emb = OpenRouterEmbedder(api_key="k", http_client=http, max_retries=2)
    emb.encode(["q"])
    assert http.models == [EMB.DEFAULT_EMBED_PRIMARY, EMB.DEFAULT_EMBED_PRIMARY]


def _write_index(dir_path, prefix, identity, dim=512):
    (dir_path / f"{prefix}_dense.faiss").write_bytes(b"")
    meta = dict(identity)
    (dir_path / f"{prefix}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (dir_path / f"{prefix}_ids.json").write_text("[]", encoding="utf-8")
    (dir_path / f"{prefix}_sparse_bm25.pkl").write_bytes(b"")


def test_retriever_rejects_index_from_other_model(tmp_path, monkeypatch):
    """An 8B-built index must not be selected when serving with the 1B model."""
    from legalrag.retrieval.pipeline import HybridRetriever

    ident_8b = embedding_identity(EMB.DEFAULT_EMBED_PRIMARY, 512, True, "", "none")
    prefix_8b = index_namespace("acts", EMB.DEFAULT_EMBED_PRIMARY, True)
    _write_index(tmp_path, prefix_8b, ident_8b)

    # Prevent real FAISS loading; we only care which prefix gets selected.
    class Dense:
        def __init__(self, dim):
            self.dimension = dim

        def load(self, p, expected_metadata=None):
            raise RuntimeError(f"loaded {p}")

    monkeypatch.setattr("legalrag.retrieval.pipeline.FAISSDenseIndex", Dense)
    monkeypatch.setattr("legalrag.retrieval.pipeline.BM25SparseIndex",
                        lambda: type("S", (), {"load": lambda self, p: None})())
    monkeypatch.setattr("legalrag.retrieval.pipeline.ChunkStore",
                        lambda: type("C", (), {"load": lambda self, p: None, "_store": {}})())

    cfg = {
        "retrieval": {
            "embedding_provider": "openrouter",
            "embedding_model": EMB.DEFAULT_EMBED_FALLBACK,  # serving with 1B
            "embedding_dimensions": 512,
            "index_dir": str(tmp_path),
        },
        "chunking": {"use_sac": True},
    }
    r = HybridRetriever(cfg, category="acts")
    assert r.dense is None  # 8B index rejected -> BM25-only, not mixed
