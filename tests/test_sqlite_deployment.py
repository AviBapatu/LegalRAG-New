"""Tests for the opt-in SQLite deployment profile (no external APIs)."""
import json
import sqlite3
import pytest
from legalrag.app import retrieval
from legalrag.app import sqlite_retrieval as sr


def test_sparse_profile(tmp_path, monkeypatch):
    monkeypatch.setitem(sr.CORPORA, "acts", ("corpus.jsonl", 2))
    (tmp_path / "corpus.jsonl").write_text("{}", encoding="utf-8")
    folder = tmp_path / "data/deployment/sparse"
    folder.mkdir(parents=True)
    with sqlite3.connect(folder / "acts_sparse.sqlite") as db:
        db.execute("CREATE VIRTUAL TABLE chunks USING fts5(doc_id UNINDEXED, body, tokenize='unicode61')")
        db.executemany("INSERT INTO chunks VALUES (?, ?)", [("acts/test/1", "identity theft password"), ("acts/test/2", "traffic regulation")])
    (folder / "acts_sparse_meta.json").write_text(json.dumps({"category":"acts", "index_type":"sqlite_fts5", "chunk_count":2, "sac_enabled":True}), encoding="utf-8")
    monkeypatch.setenv("LEGALRAG_SPARSE_ONLY", "1")
    rs = retrieval.build_retrievers(tmp_path, ("acts", "judgments"))
    assert list(rs) == ["acts"]
    assert rs["acts"].search("identity theft")[0][0] == "acts/test/1"
    assert rs["acts"].search("!!!") == []
    assert rs["acts"].search('" OR * identity')[0][0] == "acts/test/1"
    multi = retrieval.MultiCategoryRetriever(rs)
    result = multi.search("identity theft")
    assert result[0][2]["retrieval_mode"] == "bm25_only"
    assert multi.last_retrieval_mode == "bm25_only"
    assert rs["acts"].dense is None and rs["acts"].embedder is None
