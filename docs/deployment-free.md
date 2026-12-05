# Free, lightweight deployment (OpenRouter embeddings)

## Model configuration (config.yaml / config_acts_eval.yaml / config_judgments.yaml)
```yaml
retrieval:
  embedding_provider: openrouter
  embedding_model: nvidia/nemotron-3.5-embed-8b:free
  embedding_fallback_model: nvidia/nemotron-3.5-embed-1b:free
  embedding_dimensions: 512        # verified: both endpoints honour dimensions=512
  embedding_timeout: 30
  embedding_max_retries: 3
  embedding_batch_size: 128
generation:
  provider: openrouter
  model: google/gemma-4-31b-it:free
  fallback_model: openrouter/free
  retry_rounds: 1
```

## Behaviour
- Queries are embedded **once** per request and reused across the Acts / Constitution /
  Judgments retrievers.
- Primary 8B → fallback 1B on 429/5xx/timeouts; bounded retries with backoff.
- If both embedding models fail (or no compatible dense index exists), retrieval degrades to
  **BM25-only** and results are labelled `retrieval_mode: bm25_only`.
- Dense indexes are reused only when their dimension matches the embedder — embedding spaces
  are never mixed. A 768-d Nomic index is **not** used with 512-d free-model vectors.
- Existing Nomic indexes are preserved untouched as a backup.

## Environment
`.env` (gitignored):
```
OPENROUTER_API_KEY=sk-or-...
```

## Run (Windows PowerShell)
```powershell
.\.venv\Scripts\python.exe -m uvicorn legalrag.app.main:app --host 127.0.0.1 --port 8000
```

Health check: `Invoke-RestMethod http://127.0.0.1:8000/health` → `{"status":"ok",...}`.

## Resource estimate (free hosting)
- No torch / transformers / sentence-transformers at runtime (moved to optional
  `local-embedding` extra) → image drops from multi-GB to ~400–600 MB.
- RAM: FAISS flat indexes + BM25 pickle. Constitution/Acts are trivial (<10 MB); the
  Judgments index is large (~1.8 GB dense + ~620 MB BM25 pickle) — do not ship it on a
  small free tier; serve Acts+Constitution there, or rebuild a 512-d index on a bigger box.
- Per query: 1 embedding request (~0.3–1 s) + local FAISS/BM25.
- Full-corpus 512-d reindex would be ~578,000 chunks ÷ 128/batch ≈ 4,500 requests;
  **not run** here (only a feasibility report was requested).

## Reindexing (only after approval; not performed)
```powershell
.\.venv\Scripts\python.exe scripts\build_index.py --config config.yaml
```
Indexes land in dimension-qualified namespaces and never touch the Nomic backups.
