"""Vercel Python entrypoint.

Vercel's Python runtime looks for a module-level ASGI ``app``. This thin shim
avoids importing the project root factory with a relative path and keeps the
deployment import graph minimal.
"""

from legalrag.app.main import app  # noqa: F401  (re-exported for the runtime)

__all__ = ["app"]
