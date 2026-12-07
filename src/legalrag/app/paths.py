"""Writable-path helpers.

Vercel's deployment filesystem is read-only except ``/tmp``. Cache/offset
sidecars therefore must go to ``/tmp`` when running on Vercel, while local
development keeps everything inside the project.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def is_serverless() -> bool:
    """True when running on Vercel (read-only bundle filesystem)."""
    return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"))


def cache_root(root: str | Path) -> Path:
    """Return a writable cache directory for this runtime."""
    if is_serverless():
        base = Path(tempfile.gettempdir()) / "legalrag-cache"
    else:
        base = Path(root) / "data" / "cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def text_offsets_dir(root: str | Path) -> Path:
    path = cache_root(root) / "text_offsets"
    path.mkdir(parents=True, exist_ok=True)
    return path
