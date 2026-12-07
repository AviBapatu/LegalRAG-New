"""Structure-aware sparse retrieval regression tests (no APIs)."""
import json
import sqlite3
from legalrag.app import sqlite_retrieval as sr


def test_exact_article_priority(tmp_path, monkeypatch):
    monkeypatch.setitem(sr.CORPORA, "constitution", ("corpus.jsonl", 4))
    rows = [
        {"chunk_id":"constitution/test/1","section":"21", "hierarchy_path":["Seventh Schedule", "21"], "text":"Article 21 constitution article 21"},
        {"chunk_id":"constitution/test/2","section":"21A", "hierarchy_path":["Part III", "21A"], "text":"The State shall provide education. Article 21A"},
        {"chunk_id":"constitution/test/3","section":"21", "hierarchy_path":["Part III", "21"], "text":"No person shall be deprived of life or personal liberty except according to procedure established by law."},
        {"chunk_id":"constitution/test/4","section":"14", "hierarchy_path":["Part III", "14"], "text":"Article 21 constitution Article 21 constitution Article 21"},
    ]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    folder = tmp_path / "data/deployment/sparse"
    folder.mkdir(parents=True)
    with sqlite3.connect(folder / "constitution_sparse.sqlite") as db:
        db.execute("CREATE VIRTUAL TABLE chunks USING fts5(doc_id UNINDEXED, body, tokenize='unicode61')")
        db.executemany("INSERT INTO chunks VALUES (?, ?)", [(r["chunk_id"],r["text"]) for r in rows])
    (folder / "constitution_sparse_meta.json").write_text(json.dumps({"category":"constitution", "index_type":"sqlite_fts5", "chunk_count":4, "sac_enabled":True}), encoding="utf-8")
    retriever = sr.DeploymentSparseRetriever(tmp_path, "constitution")
    hits = retriever.search("Explain Article 21 of the Constitution")
    assert hits[0][0] == "constitution/test/3"
    assert hits[0][2]["structural_match"] is True
    assert retriever.search("Article 21A")[0][0] == "constitution/test/2"
    assert len({r[0] for r in hits}) == len(hits)
    assert retriever._direct_ids("Article 999") == []
    assert retriever._direct_ids("Section 21") == []
