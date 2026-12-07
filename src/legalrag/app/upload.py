"""Bounded, in-memory text extraction; no uploaded files are persisted.

The limit is kept under Vercel's 4.5 MB function request-body cap so uploads
work unchanged on the Hobby plan.
"""
from io import BytesIO

MAX_UPLOAD_BYTES = 4 * 1024 * 1024
MAX_CONTEXT = 12000
MAX_PAGES = 30


def extract_case_text(content: bytes, content_type: str) -> dict:
    if not content or len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Select a nonempty file of at most 4 MB.")
    truncated = False
    if content_type == "text/plain":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("Use a UTF-8 text file.") from None
        if "\x00" in text:
            raise ValueError("Invalid text file.")
    elif content_type == "application/pdf" and content.startswith(b"%PDF-"):
        try:
            import pdfplumber
            parts = []
            total = 0
            with pdfplumber.open(BytesIO(content)) as pdf:
                truncated = len(pdf.pages) > MAX_PAGES
                for page in pdf.pages[:MAX_PAGES]:
                    part = page.extract_text() or ""
                    parts.append(part)
                    total += len(part)
                    if total > MAX_CONTEXT:
                        truncated = True
                        break
            text = "\n".join(parts)
        except Exception:
            raise ValueError("Could not read this PDF. Use an unlocked, text-based PDF.") from None
    else:
        raise ValueError("Invalid file format. Use PDF or UTF-8 text.")
    text = text.strip()
    if not text:
        raise ValueError("No readable text found. Scanned PDFs require OCR, which is not supported.")
    return {"text": text[:MAX_CONTEXT], "truncated": truncated or len(text) > MAX_CONTEXT}
