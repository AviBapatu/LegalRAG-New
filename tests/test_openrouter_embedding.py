"""Focused tests for the OpenRouter embedder and dense-missing degradation."""

import numpy as np
import pytest

from legalrag.retrieval import embedding as EMB
from legalrag.retrieval.pipeline import HybridRetriever


class FakeResponse:
    def __init__(self, status, dim=512, count=1):
        self.status_code = status
        self._dim = dim
        self._count = count

    def json(self):
        return {"data": [{"embedding": [0.1] * self._dim} for _ in range(self._count)]}


class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, *, headers, json):
        self.calls.append(json)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _embedder(http_client, **kw):
    return EMB.OpenRouterEmbedder(api_key="k", http_client=http_client, **kw)


def test_embeds_with_512_dimensions_and_normalizes():
    http = FakeHTTP([FakeResponse(200)])
    vec = _embedder(http).encode(["hello"], normalize=True)
    assert vec.shape == (1, 512)
    assert pytest.approx(float(np.linalg.norm(vec[0])), abs=1e-5) == 1.0
    assert http.calls[0]["dimensions"] == 512


def test_falls_back_to_1b_model_on_primary_failure():
    http = FakeHTTP([FakeResponse(503), FakeResponse(200)])
    vec = _embedder(http, max_retries=1).encode(["hello"])
    assert vec.shape == (1, 512)
    models = [c["model"] for c in http.calls]
    assert models == [EMB.DEFAULT_EMBED_PRIMARY, EMB.DEFAULT_EMBED_FALLBACK]


def test_query_embedding_is_cached():
    http = FakeHTTP([FakeResponse(200)])
    emb = _embedder(http)
    emb.encode(["same query"])
    emb.encode(["same query"])
    assert len(http.calls) == 1


def test_batches_large_inputs():
    http = FakeHTTP([FakeResponse(200, count=2), FakeResponse(200, count=2)])
    vec = _embedder(http, batch_size=2).encode(["a", "b", "c", "d"])
    assert vec.shape == (4, 512)
    assert len(http.calls) == 2


def test_missing_api_key_raises_clear_error():
    emb = EMB.OpenRouterEmbedder(api_key="", http_client=FakeHTTP([]))
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        emb.encode(["hello"])


def test_auth_error_is_not_retried_across_models():
    http = FakeHTTP([FakeResponse(401)])
    with pytest.raises(PermissionError):
        _embedder(http).encode(["hello"])
    assert len(http.calls) == 1


def test_retries_transient_then_succeeds(monkeypatch):
    monkeypatch.setattr(EMB.time, "sleep", lambda *_: None)
    http = FakeHTTP([FakeResponse(429), FakeResponse(200)])
    vec = _embedder(http, max_retries=2).encode(["hello"])
    assert vec.shape == (1, 512)
    assert len(http.calls) == 2


def test_provider_selects_openrouter_embedder():
    emb = EMB.Embedder.from_config({
        "embedding_provider": "openrouter",
        "embedding_model": "nvidia/nemotron-3.5-embed-8b:free",
        "embedding_dimensions": 512,
    })
    assert isinstance(emb, EMB.OpenRouterEmbedder)
    assert emb.dimension == 512


class _BoomEmbedder:
    dimension = 512

    def encode(self, *a, **k):
        raise RuntimeError("both models failed")


class _SparseOnly:
    def __init__(self):
        self.calls = []

    def search(self, query, top_k=10):
        self.calls.append(query)
        return [("acts/doc/0", 5.0)]


def test_retriever_degrades_to_bm25_when_embedding_fails():
    r = HybridRetriever.__new__(HybridRetriever)
    r.model_name = "nvidia/nemotron-3.5-embed-8b:free"
    r.embedder = _BoomEmbedder()
    r.dense = None
    r.sparse = _SparseOnly()
    r.chunk_store = type("CS", (), {"_store": {}, "get": lambda self, i: None})()
    r.category = "acts"
    r.top_k = 5
    r.rrf_k = 60
    r.use_mmr = True
    r.use_structural_boost = r.use_hierarchy_boost = r.use_citation_boost = False
    r._doc_id_to_idx = {}

    results = r.search("Article 21")
    assert results and results[0][0] == "acts/doc/0"
    assert r.sparse.calls == ["Article 21"]


def test_retriever_uses_precomputed_query_embedding():
    class _Dense:
        def __init__(self):
            self.queries = []

        def search(self, emb, top_k):
            self.queries.append(emb)
            return [("d/0", 0.5)]

    class _Emb:
        dimension = 512

        def encode(self, *a, **k):  # must not be called when embedding supplied
            raise AssertionError("embedder should not be called")

    r = HybridRetriever.__new__(HybridRetriever)
    r.model_name = "m"
    r.embedder = _Emb()
    r.dense = _Dense()
    r.sparse = _SparseOnly()
    r.chunk_store = type("CS", (), {"_store": {}, "get": lambda self, i: None})()
    r.category = "acts"
    r.top_k = 5
    r.rrf_k = 60
    r.use_mmr = False
    r.use_structural_boost = r.use_hierarchy_boost = r.use_citation_boost = False
    r._doc_id_to_idx = {}

    r.search("q", query_embedding=np.zeros(512, dtype=np.float32))
    assert len(r.dense.queries) == 1
