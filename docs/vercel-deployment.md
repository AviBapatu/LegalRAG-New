# Vercel deployment

Current official limits (Vercel Functions, Hobby):
- **Bundle (uncompressed): 500 MB for Python** (250 MB for other runtimes).
- **Memory: 2 GB / 1 vCPU** (Hobby).
- **Max duration: 300 s** (Hobby).
- **Request body: 4.5 MB** by default (20 MiB is an opt-in beta; not assumed).
- Only **`/tmp`** is writable; the deployment filesystem is read-only.

## What this repo ships to Vercel
`vercel.json` → `api/index.py` (ASGI app re-exported from
`legalrag.app.main`), with `excludeFiles` keeping `.env`, `.venv`, `data/**`,
archives, backups and tests out of the function bundle.

Environment variable (server-side only, never bundled):
```
OPENROUTER_API_KEY=sk-or-...
```

Local run (Windows PowerShell):
```powershell
.\.venv\Scripts\python.exe -m uvicorn legalrag.app.main:app --host 127.0.0.1 --port 8000
```

## Category availability (important)
`data/index` is **2.56 GB** and `data/` is **4.53 GB**, far beyond the 500 MB
Python bundle limit. Therefore:

| Category | Bundled on Vercel | Reason |
|---|---|---|
| Acts (~30 MB) | possible | small enough |
| Constitution (~140 MB) | possible | small enough |
| Judgments (~2.4 GB) | **no** | exceeds the bundle limit |

The app does **not** crash and does **not** silently drop judgments: categories
whose indexes are absent are reported by `GET /health`
(`unavailable_categories`, `category_status`) and skipped at retrieval time.
To serve judgments on Vercel, host the indexes externally (object storage) — see
"External storage" below — rather than bundling them.

## Writable paths
Byte-offset sidecars and other caches go to `/tmp/legalrag-cache` when
`VERCEL`/`VERCEL_ENV` is set (`legalrag.app.paths`), and to `data/cache` locally.

## Uploads
`/case/extract` caps uploads at **4 MB** to stay under the 4.5 MB request-body
limit. Files are processed in memory and never persisted. The UI discloses that
case text is sent to the configured AI provider.

## External storage (not yet implemented)
Recommended: store the judgments FAISS/BM25 artifacts in object storage
(S3/R2/Vercel Blob), download lazily to `/tmp` on first use, or swap the flat
FAISS index for IVF-PQ (~4% of size) and a disk-backed FTS5 sparse table.
Feasibility was measured earlier; wiring it up is a separate change and was
**not** done here.
