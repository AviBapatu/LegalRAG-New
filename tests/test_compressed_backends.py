"""Regression tests: IVF-PQ dense index and SQLite FTS5 sparse index."""

import numpy as np
import pytest

from legalrag.retrieval.index import FAISSIVFPQIndex, SQLiteFTS5SparseIndex


# --------------------------------------------------------------------- IVF-PQ
def _vectors(n=2000, d=512, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, d)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


def test_ivfpq_roundtrip_and_search(tmp_path):
    vecs = _vectors()
    ids = [f"c{i}" for i in range(len(vecs))]
    idx = FAISSIVFPQIndex(512, nlist=64, m=32, nbits=8, nprobe=8)
    idx.train(vecs)
    idx.add(vecs, ids)
    idx.save(str(tmp_path / "x"), metadata={"embedding_dimension": 512})

    loaded = FAISSIVFPQIndex(512, nlist=64, m=32, nbits=8, nprobe=8)
    loaded.load(str(tmp_path / "x"))
    results = loaded.search(vecs[0], top_k=5)
    assert results and results[0][0] in ids


def test_ivfpq_rejects_wrong_dimension(tmp_path):
    idx = FAISSIVFPQIndex(512, nlist=32, m=32, nprobe=4)
    vecs = _vectors(500)
    idx.add(vecs, [f"c{i}" for i in range(len(vecs))])
    with pytest.raises(ValueError, match="dimension"):
        idx.search(np.zeros(256, dtype=np.float32), top_k=3)


def test_ivfpq_is_much_smaller_than_flat(tmp_path):
    import faiss

    vecs = _vectors(4000, 768)
    flat = faiss.IndexFlatIP(768)
    flat.add(vecs)
    faiss.write_index(flat, str(tmp_path / "flat.faiss"))

    idx = FAISSIVFPQIndex(768, nlist=64, m=96, nbits=8, nprobe=8)
    idx.train(vecs)
    idx.add(vecs, [f"c{i}" for i in range(len(vecs))])
    idx.save(str(tmp_path / "pq"))

    flat_size = (tmp_path / "flat.faiss").stat().st_size
    pq_size = (tmp_path / "pq.faiss").stat().st_size
    assert pq_size < flat_size * 0.25


def test_ivfpq_metadata_records_backend(tmp_path):
    vecs = _vectors(600)
    idx = FAISSIVFPQIndex(512, nlist=32, m=32, nprobe=8)
    idx.add(vecs, [f"c{i}" for i in range(len(vecs))])
    idx.save(str(tmp_path / "x"))
    meta = idx.read_meta(str(tmp_path / "x"))
    assert meta["index_type"] == "ivfpq"
    assert meta["pq_m"] == 32


# ------------------------------------------------------------------- FTS5
def test_sqlite_fts5_roundtrip_search(tmp_path):
    texts = ["Article 21 protects life and personal liberty",
             "Penalty for damage to computer systems",
             "Whether anticipatory bail may be granted"]
    ids = ["a/0", "b/1", "c/2"]
    idx = SQLiteFTS5SparseIndex(str(tmp_path / "s.sqlite"))
    idx.add(texts, ids)
    idx.save(str(tmp_path / "s"))

    loaded = SQLiteFTS5SparseIndex()
    loaded.load(str(tmp_path / "s"))
    hits = loaded.search("personal liberty", top_k=3)
    assert hits and hits[0][0] == "a/0"
    assert hits[0][1] > 0  # score flipped to positive for ranking


def test_sqlite_fts5_sanitises_malicious_query(tmp_path):
    idx = SQLiteFTS5SparseIndex(str(tmp_path / "s.sqlite"))
    idx.add(["alpha beta"], ["d/0"])
    # FTS5 syntax characters must not raise or inject.
    assert idx.search('"; DROP TABLE chunks; --', top_k=5) == []
    assert idx.search("alpha", top_k=5)[0][0] == "d/0"


def test_sqlite_fts5_metadata(tmp_path):
    idx = SQLiteFTS5SparseIndex(str(tmp_path / "s.sqlite"))
    idx.add(["one two"], ["d/0"])
    idx.save(str(tmp_path / "s"))
    assert idx.read_meta(str(tmp_path / "s"))["index_type"] == "sqlite_fts5"


def test_backend_selection_from_config(monkeypatch):
    from legalrag.retrieval.pipeline import _build_dense, _build_sparse

    assert isinstance(_build_dense({"type": "ivfpq", "nlist": 32, "m": 32}, 512), FAISSIVFPQIndex)
    assert _build_dense({"type": "flat"}, 512).__class__.__name__ == "FAISSDenseIndex"
    assert isinstance(_build_sparse({"type": "sqlite_fts5"}), SQLiteFTS5SparseIndex)
    assert _build_sparse({"type": "bm25"}).__class__.__name__ == "BM25SparseIndex"
