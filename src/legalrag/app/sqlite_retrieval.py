"""Disk-backed sparse-only deployment profile; no embedding inference."""
from __future__ import annotations
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

CORPORA = {
    "acts": ("data/pilot/processed/acts/chunks.jsonl", 620),
    "constitution": ("data/processed/chunks.jsonl", 3918),
    "judgments": ("data/pilot/processed/judgments-full/chunks.jsonl", 577552),
}

class DeploymentSparseRetriever:
    """Search the verified SQLite artifact, returning IDs for normal text lookup."""
    dense = None
    embedder = None

    def __init__(self, root, category, top_k=10):
        root = Path(root)
        self.category = category
        self.top_k = int(top_k)
        source, expected = CORPORA[category]
        if not (root / source).is_file():
            raise FileNotFoundError(root / source)
        folder = root / "data/deployment/sparse"
        self.path = folder / f"{category}_sparse.sqlite"
        meta = json.loads((folder / f"{category}_sparse_meta.json").read_text(encoding="utf-8"))
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        if (meta.get("category") != category or meta.get("index_type") != "sqlite_fts5"
                or meta.get("chunk_count") != expected or meta.get("sac_enabled") is not True):
            raise ValueError(f"Incompatible sparse artifact for {category}")
        self.source = root / source
        self._provisions = self._load_provisions() if category in {"acts", "constitution"} else {}
        with closing(self._connect()) as conn:
            # Confirm schema; full count and corpus hash checked at installation.
            conn.execute("SELECT doc_id, body FROM chunks LIMIT 1").fetchone()

    def _connect(self):
        conn = sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA cache_size=-16384")
        return conn

    def _load_provisions(self):
        # These two corpora are small. Do not load judgment records into memory.
        provisions = {}
        kind = "article" if self.category == "constitution" else "section"
        with self.source.open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                cid = record.get("chunk_id", "")
                section = str(record.get("section") or "").strip().lower()
                section = re.sub(r"^(?:article|section)\s+", "", section)
                if not re.fullmatch(r"[0-9]+[a-z]*", section) or not cid.startswith(self.category + "/"):
                    continue
                path = " ".join(str(x) for x in (record.get("hierarchy_path") or [])).lower()
                if self.category == "constitution" and ("part" not in path or "schedule" in path or "appendix" in path):
                    continue
                body = str(record.get("original_text") or record.get("text") or "")
                if not body.strip():
                    continue
                heading = str(record.get("heading") or "").strip().lower()
                # Prefer substantive text over table-of-contents entries, and
                # the opening passage over subsequent chunks of the same unit.
                substantive = bool(re.search(r"\b(?:shall|may|must|means|includes|is|are|has|have|shall not|no person)\b", body, re.I))
                header_match = len(heading) > 5 and heading in body[:220].lower()
                tail = cid.rsplit("/", 1)[-1]
                order = int(tail) if tail.isdigit() else 10**12
                rank = (substantive, header_match, -order)
                provisions.setdefault((kind, section), []).append((rank, cid))
        return {key: sorted(rows, reverse=True) for key, rows in provisions.items()}

    def _direct_ids(self, query):
        kind = "article" if self.category == "constitution" else "section"
        if self.category == "judgments":
            return []
        # Our Acts corpus contains only the IT Act. Do not inject its sections
        # into queries about an unrelated statute merely because numbers match.
        if self.category == "acts" and not re.search(r"\b(?:information technology act|i[.]?t[.]? act)\b", query, re.I):
            return []
        refs = list(dict.fromkeys(re.findall(r"\b" + kind + r"\s+([0-9]+[a-z]*)\b", query.lower())))
        selected = []
        for ref in refs[:5]:
            candidates = self._provisions.get((kind, ref), [])
            if candidates:
                selected.append(candidates[0][1])
        return selected

    def search(self, query, query_embedding=None):
        # Match the existing English/ASCII benchmark tokenisation. No claim
        # of multilingual sparse search; that requires a separate improvement.
        tokens = list(dict.fromkeys(t for t in re.findall(r"[A-Za-z0-9]+", query.lower()) if len(t)>1))[:128]
        if not tokens:
            return []
        match = " OR ".join(f'"{t}"' for t in tokens)
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT doc_id, bm25(chunks) AS score FROM chunks WHERE chunks MATCH ? ORDER BY score, rowid LIMIT ?", (match, self.top_k)).fetchall()
        ranked = [(cid, -float(score), {"category": self.category, "retrieval_mode": "bm25_only"}) for cid, score in rows]
        direct = self._direct_ids(query)
        # Structural priority is not a BM25 similarity score. Mark it explicitly
        # and preserve the ordinary ranking for the remaining results.
        direct_set = set(direct)
        strongest = max((score for _, score, _ in ranked), default=0.0)
        exact = [(cid, strongest + 1.0, {"category": self.category, "retrieval_mode": "bm25_only", "structural_match": True}) for cid in direct]
        return (exact + [row for row in ranked if row[0] not in direct_set])[:self.top_k]
