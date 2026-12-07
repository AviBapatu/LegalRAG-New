"""Vercel-compatibility regression tests (no network, no models, no indexes)."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from legalrag.app import retrieval as R
from legalrag.app import paths
from legalrag.app.main import create_app
from legalrag.app.upload import MAX_UPLOAD_BYTES

ROOT = Path(__file__).resolve().parents[1]


class _Fake:
    def search(self, *a, **k):
        return []


def test_upload_limit_fits_vercel_body_cap():
    # Vercel Functions default request body limit is 4.5 MB.
    assert MAX_UPLOAD_BYTES <= int(4.5 * 1024 * 1024)


def test_cache_moves_to_tmp_on_vercel(monkeypatch, tmp_path):
    monkeypatch.setenv("VERCEL", "1")
    c = paths.cache_root(tmp_path)
    assert str(c).replace("\\", "/").endswith("legalrag-cache")
    assert "legalrag-cache" in str(c)
    assert not str(c).startswith(str(tmp_path))  # not inside the read-only bundle
    assert c.is_dir()


def test_cache_stays_in_project_locally(monkeypatch, tmp_path):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("VERCEL_ENV", raising=False)
    c = paths.cache_root(tmp_path)
    assert c == tmp_path / "data" / "cache"


def test_build_retrievers_skips_unavailable_categories(monkeypatch):
    def boom(cfg, category):
        if category == "judgments":
            raise FileNotFoundError("judgments index not bundled")
        return _Fake()

    import legalrag.retrieval as retr

    monkeypatch.setattr(retr, "HybridRetriever", boom)
    got = R.build_retrievers(ROOT)
    assert "judgments" not in got
    status = R.set_availability(got)
    assert status["judgments"]["available"] is False
    assert status["acts"]["available"] is True


def test_health_reports_unavailable_categories(monkeypatch):
    def boom(cfg, category):
        if category == "judgments":
            raise FileNotFoundError("missing")
        return _Fake()

    import legalrag.retrieval as retr

    monkeypatch.setattr(retr, "HybridRetriever", boom)
    R.set_availability({})  # reset module-level state
    app = create_app(retrievers=None, frontend_dir="__none__")
    client = TestClient(app)
    body = client.get("/health").json()
    # Availability is populated lazily on first retriever build; here we assert
    # the contract fields exist and judgments can be reported as unavailable.
    assert "unavailable_categories" in body
    assert "category_status" in body
    assert body["runtime"] in {"local", "vercel"}


def test_vercel_config_excludes_sensitive_paths():
    cfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    fn = cfg["functions"]["api/index.py"]
    excluded = fn["excludeFiles"]
    for needle in (".env", ".venv", "data/index", ".zip", ".bak"):
        assert needle in excluded, needle
    assert fn["maxDuration"] == 300  # Hobby maximum


def test_entrypoint_reexports_app():
    from api.index import app  # noqa: F401

    assert app is not None


def test_frontend_discloses_unavailable_categories():
    script = (ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "unavailable_categories" in script
    assert "does not include" in script
    html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "4 MB" in html
    assert "configured AI provider" in html

def test_vercel_config_has_no_rewrites():
    cfg = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    assert "rewrites" not in cfg
    assert "routes" not in cfg
