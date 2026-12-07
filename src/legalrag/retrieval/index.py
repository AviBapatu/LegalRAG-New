"""Persistent vector-store and sparse-index primitives for LegalRAG (Milestone 2).

Design
------
- ``VectorStore`` / ``SparseIndex`` are abstract base classes so a future
  MongoDB Atlas or other backend can be added without touching retrieval code.
- ``FAISSDenseIndex`` uses ``IndexFlatIP`` (inner product).  Because all
  vectors are L2-normalised by the Embedder, IP equals cosine similarity.
- ``BM25SparseIndex`` uses ``rank_bm25.BM25Okapi``, serialised with pickle
  (accepted for M2; ``index_version`` allows future format migrations).
- ``ChunkStore`` persists the ``chunk_id → metadata`` mapping so retrieval
  results can be enriched without re-reading chunks.jsonl.
- Staleness is signalled by ``IndexStaleError`` (a ``ValueError`` subclass),
  never silently ignored.  The stored ``corpus_fingerprint`` and
  ``config_fingerprint`` drive the freshness check.
- All public ``save()`` / ``load()`` signatures accept a ``metadata`` dict
  so the backend is extensible without an API change.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

# Increment to invalidate all persisted indexes (e.g. after a schema change).
INDEX_VERSION: str = "1.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class IndexStaleError(ValueError):
    """Raised when a persisted index is incompatible with current config/corpus.

    Callers should catch this and either rebuild or pass ``force_rebuild=True``
    to ``IndexBuilder``.
    """


# ---------------------------------------------------------------------------
# Fingerprinting helpers
# ---------------------------------------------------------------------------

def corpus_fingerprint(chunks_path: str) -> str:
    """SHA-256 of *chunks_path* content — changes whenever the corpus changes."""
    h = hashlib.sha256()
    with open(chunks_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def config_fingerprint(
    embedding_model: str,
    sac_enabled: bool,
    document_prefix: str,
    index_version: str,
) -> str:
    """SHA-256 of the key config parameters that affect the stored vectors."""
    blob = json.dumps(
        {
            "embedding_model": embedding_model,
            "sac_enabled": sac_enabled,
            "document_prefix": document_prefix,
            "index_version": index_version,
        },
        sort_keys=True,
    ).encode()
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _write_meta(meta_path: str, data: dict) -> None:
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _read_meta(meta_path: str) -> dict:
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Index metadata not found: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_meta(meta_path: str, expected: dict) -> None:
    """Raise ``IndexStaleError`` if any *expected* key differs from stored value."""
    stored = _read_meta(meta_path)
    for k, v in expected.items():
        if k in stored and stored[k] != v:
            raise IndexStaleError(
                f"Index metadata mismatch for '{k}': "
                f"expected {v!r}, stored {stored[k]!r}. "
                f"Delete the index directory or use --force-rebuild."
            )


# ---------------------------------------------------------------------------
# ChunkStore — chunk_id → metadata mapping
# ---------------------------------------------------------------------------

class ChunkStore:
    """Persistent mapping from ``chunk_id`` to non-text chunk metadata.

    ``text`` and ``original_text`` are excluded to keep the file small.
    Retrieval code looks up this store to enrich results; callers that need
    the full text re-read ``chunks.jsonl`` by offset.
    """

    _EXCLUDE = frozenset({"text", "original_text"})

    def __init__(self) -> None:
        self._store: dict[str, dict] = {}

    # -- Build ----------------------------------------------------------------

    def add_chunks(self, chunks: list[dict]) -> None:
        for c in chunks:
            self._store[c["chunk_id"]] = {
                k: v for k, v in c.items() if k not in self._EXCLUDE
            }

    # -- Persistence ----------------------------------------------------------

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._store, f, ensure_ascii=False)

    def load(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            self._store = json.load(f)

    # -- Lookup ----------------------------------------------------------------

    def get(self, chunk_id: str) -> dict | None:
        return self._store.get(chunk_id)

    def __len__(self) -> int:
        return len(self._store)

    def chunk_ids(self) -> list[str]:
        return list(self._store.keys())


# ---------------------------------------------------------------------------
# Abstract interfaces
# ---------------------------------------------------------------------------

class VectorStore(ABC):
    """Abstract dense vector store (FAISS for M2; MongoDB Atlas later)."""

    @abstractmethod
    def add(self, embeddings: np.ndarray, doc_ids: list[str]) -> None:
        """Add *embeddings* with corresponding *doc_ids*."""

    @abstractmethod
    def save(self, path_prefix: str, metadata: dict | None = None) -> None:
        """Persist to disk under *path_prefix*.{ext}."""

    @abstractmethod
    def load(self, path_prefix: str, expected_metadata: dict | None = None) -> None:
        """Load from disk, validating *expected_metadata* if given."""

    @property
    @abstractmethod
    def doc_ids(self) -> list[str]:
        """Ordered list of document IDs matching index positions."""

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Search for the *top_k* closest matches to *query_embedding*."""

class SparseIndex(ABC):
    """Abstract sparse index (BM25 for M2)."""

    @abstractmethod
    def add(self, texts: list[str], doc_ids: list[str]) -> None:
        """Build from *texts* with corresponding *doc_ids*."""

    @abstractmethod
    def save(self, path_prefix: str, metadata: dict | None = None) -> None:
        """Persist to disk."""

    @abstractmethod
    def load(self, path_prefix: str, expected_metadata: dict | None = None) -> None:
        """Load from disk, validating *expected_metadata* if given."""

    @property
    @abstractmethod
    def doc_ids(self) -> list[str]:
        """Ordered list of document IDs."""

    @abstractmethod
    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Search for the *top_k* closest matches to *query*."""

# ---------------------------------------------------------------------------
# FAISS dense index
# ---------------------------------------------------------------------------

class FAISSDenseIndex(VectorStore):
    """Dense vector index backed by ``faiss.IndexFlatIP``.

    Inner-product over L2-normalised vectors equals cosine similarity.
    Normalisation must be applied by the ``Embedder``; this class only
    casts to ``float32`` as required by FAISS.
    """

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self._doc_ids: list[str] = []

    @property
    def doc_ids(self) -> list[str]:
        return list(self._doc_ids)

    def add(self, embeddings: np.ndarray, doc_ids: list[str]) -> None:
        if len(embeddings) != len(doc_ids):
            raise ValueError(
                f"Embeddings length ({len(embeddings)}) != doc_ids length ({len(doc_ids)})"
            )
        self.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
        self._doc_ids.extend(doc_ids)

    def save(self, path_prefix: str, metadata: dict | None = None) -> None:
        faiss.write_index(self.index, f"{path_prefix}.faiss")
        with open(f"{path_prefix}_ids.json", "w", encoding="utf-8") as f:
            json.dump(self._doc_ids, f)
        meta = (metadata or {}).copy()
        meta.update({"chunk_count": len(self._doc_ids), "index_version": INDEX_VERSION})
        _write_meta(f"{path_prefix}_meta.json", meta)

    def load(self, path_prefix: str, expected_metadata: dict | None = None) -> None:
        if expected_metadata:
            _check_meta(f"{path_prefix}_meta.json", expected_metadata)
        self.index = faiss.read_index(f"{path_prefix}.faiss")
        # Keep the reported dimension in sync with what was actually loaded;
        # otherwise a caller-constructed dimension can silently disagree with
        # the on-disk index and FAISS asserts at search time.
        self.dimension = int(self.index.d)
        with open(f"{path_prefix}_ids.json", "r", encoding="utf-8") as f:
            self._doc_ids = json.load(f)

    def read_meta(self, path_prefix: str) -> dict:
        return _read_meta(f"{path_prefix}_meta.json")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if self.index.ntotal == 0 or not self._doc_ids:
            return []
            
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
            
        if query_embedding.shape[-1] != self.dimension:
            raise ValueError(
                f"Query dimension {query_embedding.shape[-1]} does not match "
                f"index dimension {self.dimension}"
            )
            
        distances, indices = self.index.search(
            np.ascontiguousarray(query_embedding, dtype=np.float32), 
            top_k
        )
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                results.append((self._doc_ids[idx], float(dist)))
                
        return results


# ---------------------------------------------------------------------------
# Compressed FAISS index (IVF-PQ)
# ---------------------------------------------------------------------------

class FAISSIVFPQIndex(VectorStore):
    """Memory-efficient dense index using ``IndexIVFPQ`` (product quantisation).

    Stores ~``m`` bytes per vector instead of ``4 * dimension``, at the cost of
    approximate search. Trained once on the corpus; ``nprobe`` trades recall for
    latency. Same on-disk contract as ``FAISSDenseIndex`` so the retriever treats
    them identically.
    """

    def __init__(
        self,
        dimension: int,
        nlist: int = 4096,
        m: int = 64,
        nbits: int = 8,
        nprobe: int = 16,
        trained: bool = False,
    ) -> None:
        self.dimension = int(dimension)
        self.nlist = int(nlist)
        self.m = int(m)
        self.nbits = int(nbits)
        self.nprobe = int(nprobe)
        self.index = self._new_index()
        self._doc_ids: list[str] = []
        self._trained = bool(trained)

    def _new_index(self):
        quantizer = faiss.IndexFlatIP(self.dimension)
        if self.dimension % self.m:
            # PQ requires dim % m == 0; fall back to the largest valid divisor.
            for candidate in range(min(self.m, self.dimension), 0, -1):
                if self.dimension % candidate == 0:
                    self.m = candidate
                    break
        return faiss.IndexIVFPQ(
            quantizer, self.dimension, self.nlist, self.m, self.nbits,
            faiss.METRIC_INNER_PRODUCT,
        )

    @property
    def doc_ids(self) -> list[str]:
        return list(self._doc_ids)

    def train(self, embeddings: np.ndarray) -> None:
        data = np.ascontiguousarray(embeddings, dtype=np.float32)
        if not self.index.is_trained:
            self.index.train(data)
        self._trained = True

    def add(self, embeddings: np.ndarray, doc_ids: list[str]) -> None:
        if len(embeddings) != len(doc_ids):
            raise ValueError(
                f"Embeddings length ({len(embeddings)}) != doc_ids length ({len(doc_ids)})"
            )
        data = np.ascontiguousarray(embeddings, dtype=np.float32)
        if not self.index.is_trained:
            self.index.train(data)
            self._trained = True
        self.index.add(data)
        self._doc_ids.extend(doc_ids)

    def save(self, path_prefix: str, metadata: dict | None = None) -> None:
        faiss.write_index(self.index, f"{path_prefix}.faiss")
        with open(f"{path_prefix}_ids.json", "w", encoding="utf-8") as f:
            json.dump(self._doc_ids, f)
        meta = (metadata or {}).copy()
        meta.update({
            "chunk_count": len(self._doc_ids),
            "index_version": INDEX_VERSION,
            "index_type": "ivfpq",
            "nlist": self.nlist,
            "pq_m": self.m,
            "pq_nbits": self.nbits,
            "nprobe": self.nprobe,
        })
        _write_meta(f"{path_prefix}_meta.json", meta)

    def load(self, path_prefix: str, expected_metadata: dict | None = None) -> None:
        if expected_metadata:
            _check_meta(f"{path_prefix}_meta.json", expected_metadata)
        self.index = faiss.read_index(f"{path_prefix}.faiss")
        self.dimension = int(self.index.d)
        self.nlist = int(getattr(self.index, "nlist", self.nlist))
        self.index.nprobe = int(self.nprobe)
        with open(f"{path_prefix}_ids.json", "r", encoding="utf-8") as f:
            self._doc_ids = json.load(f)

    def read_meta(self, path_prefix: str) -> dict:
        return _read_meta(f"{path_prefix}_meta.json")

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        if self.index.ntotal == 0 or not self._doc_ids:
            return []
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        if query_embedding.shape[-1] != self.dimension:
            raise ValueError(
                f"Query dimension {query_embedding.shape[-1]} does not match "
                f"index dimension {self.dimension}"
            )
        self.index.nprobe = int(self.nprobe)
        distances, indices = self.index.search(
            np.ascontiguousarray(query_embedding, dtype=np.float32), top_k
        )
        results: list[tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                results.append((self._doc_ids[idx], float(dist)))
        return results


# ---------------------------------------------------------------------------
# Disk-backed sparse index (SQLite FTS5)
# ---------------------------------------------------------------------------

class SQLiteFTS5SparseIndex(SparseIndex):
    """Sparse index stored in a SQLite FTS5 table (disk-backed, low RAM).

    The whole index lives on disk; only the matching rows are read per query, so
    the full judgment corpus fits on a small instance. ``bm25()`` is FTS5's
    built-in sparse scorer.
    """

    def __init__(self, path: str | None = None) -> None:
        self.path = path
        self._conn = None
        self._doc_ids: list[str] = []

    # -- helpers ---------------------------------------------------------
    def _connect(self):
        import sqlite3

        if self._conn is None:
            if not self.path:
                raise RuntimeError("SQLiteFTS5SparseIndex has no path.")
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        return self._conn

    @staticmethod
    def _fts_query(query: str) -> str:
        """Sanitise a user query into a safe FTS5 MATCH expression."""
        import re

        tokens = re.findall(r"[A-Za-z0-9]+", query.lower())
        return " OR ".join(f'"{t}"' for t in tokens if len(t) > 1)

    # -- SparseIndex -----------------------------------------------------
    @property
    def doc_ids(self) -> list[str]:
        return list(self._doc_ids)

    def add(self, texts: list[str], doc_ids: list[str]) -> None:
        if len(texts) != len(doc_ids):
            raise ValueError(
                f"Texts length ({len(texts)}) != doc_ids length ({len(doc_ids)})"
            )
        conn = self._connect()
        conn.execute("DROP TABLE IF EXISTS chunks")
        conn.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5(doc_id UNINDEXED, body, tokenize='unicode61')"
        )
        conn.executemany(
            "INSERT INTO chunks(doc_id, body) VALUES (?, ?)",
            [(cid, text) for cid, text in zip(doc_ids, texts)],
        )
        conn.commit()
        self._doc_ids = list(doc_ids)

    def save(self, path_prefix: str, metadata: dict | None = None) -> None:
        conn = self._connect()
        conn.commit()
        meta = (metadata or {}).copy()
        meta.update({
            "chunk_count": len(self._doc_ids),
            "index_version": INDEX_VERSION,
            "index_type": "sqlite_fts5",
            "path": self.path,
        })
        _write_meta(f"{path_prefix}_meta.json", meta)

    def load(self, path_prefix: str, expected_metadata: dict | None = None) -> None:
        if expected_metadata:
            _check_meta(f"{path_prefix}_meta.json", expected_metadata)
        self.path = f"{path_prefix}.sqlite"
        conn = self._connect()
        row = conn.execute("SELECT count(*) FROM chunks").fetchone()
        self._doc_ids = [None] * int(row[0]) if row else []

    def read_meta(self, path_prefix: str) -> dict:
        return _read_meta(f"{path_prefix}_meta.json")

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        match = self._fts_query(query)
        if not match:
            return []
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT doc_id, bm25(chunks) AS score FROM chunks "
                "WHERE chunks MATCH ? ORDER BY score LIMIT ?",
                (match, int(top_k)),
            ).fetchall()
        except Exception:
            return []
        # FTS5 bm25() returns negative values (lower = better); flip for ranking.
        return [(row[0], -float(row[1])) for row in rows if row[0]]


# ---------------------------------------------------------------------------
# BM25 sparse index
# ---------------------------------------------------------------------------

class BM25SparseIndex(SparseIndex):
    """Sparse index backed by ``rank_bm25.BM25Okapi``.

    Serialised via pickle for M2.  The ``index_version`` field in metadata
    allows future format migrations without a separate version flag.
    """

    def __init__(self) -> None:
        self.bm25: BM25Okapi | None = None
        self._doc_ids: list[str] = []

    @property
    def doc_ids(self) -> list[str]:
        return list(self._doc_ids)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()

    def add(self, texts: list[str], doc_ids: list[str]) -> None:
        if len(texts) != len(doc_ids):
            raise ValueError(
                f"Texts length ({len(texts)}) != doc_ids length ({len(doc_ids)})"
            )
        tokenised = [self._tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenised)
        self._doc_ids = list(doc_ids)

    def save(self, path_prefix: str, metadata: dict | None = None) -> None:
        with open(f"{path_prefix}_bm25.pkl", "wb") as f:
            pickle.dump({"bm25": self.bm25, "doc_ids": self._doc_ids}, f)
        meta = (metadata or {}).copy()
        meta.update({"chunk_count": len(self._doc_ids), "index_version": INDEX_VERSION})
        _write_meta(f"{path_prefix}_meta.json", meta)

    def load(self, path_prefix: str, expected_metadata: dict | None = None) -> None:
        if expected_metadata:
            _check_meta(f"{path_prefix}_meta.json", expected_metadata)
        with open(f"{path_prefix}_bm25.pkl", "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self._doc_ids = data["doc_ids"]

    def read_meta(self, path_prefix: str) -> dict:
        return _read_meta(f"{path_prefix}_meta.json")

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        if not self.bm25 or not self._doc_ids:
            return []
            
        tokens = self._tokenize(query)
        if not tokens:
            return []
            
        scores = self.bm25.get_scores(tokens)
        
        # Sort indices descending by score
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self._doc_ids[idx], float(scores[idx])))
                
        return results
