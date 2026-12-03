"""Lightweight guards for the static frontend assets (no browser required)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"


def _read(name):
    return (FRONTEND / name).read_text(encoding="utf-8")


def test_frontend_assets_exist():
    for name in ("index.html", "app.js", "styles.css"):
        assert (FRONTEND / name).is_file(), name


def test_index_references_assets_and_core_controls():
    html = _read("index.html")
    assert "/static/app.js" in html
    assert "/static/styles.css" in html
    for element_id in ("ask-form", "question", "ask", "pdf", "new-chat", "conversation"):
        assert element_id in html, element_id


def test_script_uses_safe_dom_rendering():
    script = _read("app.js")
    # No raw-HTML injection into the document.
    assert "innerHTML" not in script
    assert "outerHTML" not in script
    assert "document.write" not in script
    assert "eval(" not in script
    # Answers are rendered through DOM nodes / textContent.
    assert "textContent" in script
    assert "createElement" in script


def test_script_sends_history_and_handles_states():
    script = _read("app.js")
    assert "conversation_history" in script
    assert "sessionStorage" in script
    assert "AbortController" in script
    assert "cite-badge" in script
    assert "suggestions" in script or "Suggested follow-ups" in script
    assert "No supporting passages" in script


def test_frontend_contains_no_secrets():
    for name in ("index.html", "app.js", "styles.css"):
        text = _read(name)
        assert "sk-or-" not in text, name
        assert "OPENROUTER_API_KEY" not in text, name


def test_styles_include_accessibility_and_responsive_rules():
    css = _read("styles.css")
    assert ":focus-visible" in css
    assert "@media (max-width" in css
    assert "prefers-reduced-motion" in css
