# Full-corpus retrieval on free hosting

Goal: all Constitution, Acts and Judgments documents retrievable, on free tiers,
without local neural inference and with the existing OpenRouter models.

## Measured (real judgment vectors, 768-d, 200k-chunk sample)

| Component | Bytes/vec | Full corpus (577,552) |
|---|---|---|
| Flat FAISS float32 768-d (current) | 3,072 | **1.77 GB** |
| IVF-PQ `nlist=2048, m=96, nbits=8` | 127 | **0.08 GB** |
| IVF-PQ `nlist=4096, m=64, nbits=8` | 127 | 0.08 GB |
| SQLite FTS5 (sparse) | 1,567 | **0.90 GB** |
| BM25 pickle (current, in RAM) | ~4,000 | 0.67 GB (fully resident) |
| Corpus JSONL | — | 1.25 GB |
| `chunk_store.json` | — | 0.23 GB |

Recall@10 vs exact (200k, 200 queries): `4096/64` = **0.636**, `2048/96` = **0.722**
(plateaus — the ceiling is corpus similarity, not PQ tuning). Build ≈ 110 s for
200k vectors; FTS5 build ≈ 10 s; FTS5 query ≈ 6–15 ms.

Implementation: `FAISSIVFPQIndex` and `SQLiteFTS5SparseIndex` in
`legalrag.retrieval.index`, selectable via `config_vercel.yaml`
(`dense_index.type: ivfpq`, `sparse_index.type: sqlite_fts5`).

## Verdict: Vercel Hobby cannot host the full corpus
Limits (Hobby): 500 MB Python bundle, 2 GB RAM, 300 s, read-only FS except `/tmp`.

Full stack needs ≈ **0.08 GB (IVF-PQ) + 0.90 GB (FTS5) + 1.25 GB (corpus) +
0.23 GB (chunk store) ≈ 2.5 GB** — far above 500 MB, and the corpus/chunk-store
must be read per request. **Verdict: not feasible on Vercel Hobby.**

### Recommended free topology
- **Frontend/API on Vercel** (small bundle, `< 500 MB`): FastAPI + frontend only.
- **Retrieval backend on a free container host with disk + ≥2–4 GB RAM**
  (e.g. Hugging Face Spaces (Docker, free CPU), Render free web service, Fly.io
  free allowance) holding IVF-PQ + FTS5 + corpus. Vercel proxies `/chat` to it.
- **Object storage** (Cloudflare R2 free tier / HF Datasets) for index artifacts,
  downloaded once to the container's disk.
- Keep judgments **unbundled** on Vercel; `/health` already reports unavailable
  categories and the UI states it — no false "full coverage" claim.

Serving Acts+Constitution only on Vercel is feasible today (≈ 0.15 GB total).

## Not done here
Full 512-d reindex (requires a fresh OpenRouter quota), external-storage wiring,
and the proxy hop. All datasets/indexes untouched.
