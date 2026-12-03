# LegalRAG upgrade — review and local verification

This source-only update was prepared against the uploaded LegalRAG-Source.zip. It does not modify the existing corpora, FAISS/BM25 indexes, embeddings, `.env`, virtual environment, or model IDs. No new package dependencies are required. No Git changes have been committed or pushed.

## Included

- Sanitized model failure logs, one optional bounded retry round for transient failures, fallback handling, explicit `.env` resolution, and a small provider diagnosis script. The configured models are unchanged. If neither model generates successfully, the web UI offers clearly labeled search-only evidence and retry; this is **not** an AI-generated legal answer.
- A conversation-first responsive UI with compact navigation, persistent composer, clickable suggested questions, evidence disclosures, citation links, copy and export controls, and favicon.
- Follow-up history limits and contextual retrieval; explicit constitutional lookups prefer Constitution and judgment sources over the unrelated Acts index, unless the question also mentions a statutory provision. This is a narrow heuristic, not a general relevance guarantee. Actual corpus evaluation is still required.
- Judgment metadata display and related-case deduplication; missing case names remain explicitly unavailable, rather than being invented.
- PDF or UTF-8 TXT case attachment: max 5 MB, first 30 PDF pages / 12,000 characters. Extraction is in memory, scanned PDFs require OCR (not supported). Users must consent before uploading; when they ask a question, extracted case text is passed to OpenRouter as untrusted context. Attached-case conversations are not persisted in browser session storage. Do not upload confidential or privileged material. Removing an attachment does not remove facts already present in earlier conversation turns; use New chat to clear the conversation.
- PDF export of the existing response, no second generation request. English typography is normalized, Markdown decoration removed, and headings styled. Non-Latin scripts are explicitly marked as unsupported by the standard PDF font. Reports are not certified records. The original `/chat/pdf` endpoint is kept for API compatibility; the UI now uses `/report/pdf`.

## Local verification (PowerShell, from project root)

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\diagnose_generation.py
.\.venv\Scripts\python.exe -m uvicorn legalrag.app.main:app --host 127.0.0.1 --port 8000
```

The optional `scripts\diagnose_generation.py --live` sends at most one short test request to each configured model that the provider lists as free. It prints sanitized status only, never keys or generated content. If models are missing or fail, review the reported HTTP status and obtain approval before switching model IDs. A model catalog listing does not guarantee provider availability. OpenRouter outages can still occur.

Open `http://127.0.0.1:8000/` and press Ctrl+F5. Test Article 21, a suggested question, a manually typed follow-up, a citation jump, PDF export, a small nonsensitive text attachment, and New chat. Test with AI unavailable; the answer must clearly say search results only, and evidence should still be available. PDF export should not trigger a new OpenRouter call.

## Test evidence from preparation

66 focused API, generation, retrieval-merge, history and static frontend tests passed using simulated provider/retriever objects. JavaScript syntax and Python compilation passed. Generated PDF was readable with pypdf and could be extracted by the upload endpoint. Full pytest collection was attempted but the preparation environment lacks FAISS and other retrieval dependencies, and the actual index/data files and OpenRouter key were intentionally not provided. Browser navigation was blocked by the preparation environment; browser interaction and visual layout remain unverified. These are not production or full-corpus test results.

## Deployment preparation

Deploy only after the local full test suite and live legal question tests pass. Keep all existing configuration and index paths relative to the project root. Use a single worker initially to avoid loading multiple copies of the indexes and models. Provide the existing private data/index directories on persistent storage and supply the API key as a server-side environment variable. The ASGI entry point is `legalrag.app.main:app`; on a Linux VM from the project directory use `python -m uvicorn legalrag.app.main:app --host 0.0.0.0 --port "${PORT:-8000}"`. Liveness endpoint: `/health`; it does not establish AI availability or index readiness. Do not expose Uvicorn directly to the public internet without HTTPS, request-size limits, rate limiting, concurrency limits and access controls. Verify memory/storage and ARM64 dependency compatibility if using Oracle's ARM free tier. No free host or public deployment is guaranteed by this update.
