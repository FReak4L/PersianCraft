"""Verification tests for the standalone RTL PersianCraft Studio Web Admin Shell."""

from __future__ import annotations

import re
import shutil
import subprocess

from persiancraft.web import INDEX_HTML, STATIC_DIR, WEB_DIR

NODE_BIN = shutil.which("node") or "/usr/bin/node"
APP_JS = STATIC_DIR / "app.js"


def _read_index() -> str:
    assert WEB_DIR.is_dir(), f"Missing web package directory: {WEB_DIR}"
    assert INDEX_HTML.is_file(), f"Missing web shell HTML file: {INDEX_HTML}"
    return INDEX_HTML.read_text(encoding="utf-8")


def _read_app_js() -> str:
    assert STATIC_DIR.is_dir(), f"Missing web static directory: {STATIC_DIR}"
    assert APP_JS.is_file(), f"Missing extracted web shell script: {APP_JS}"
    return APP_JS.read_text(encoding="utf-8")


def test_web_shell_exists_and_is_rtl_persian() -> None:
    html = _read_index()
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert 'dir="rtl"' in html
    assert 'lang="fa"' in html
    assert "Vazirmatn" in html
    assert 'data-theme="dark"' in html


def test_web_shell_csp_strict_external_app_js_no_inline_script() -> None:
    html = _read_index()
    # Must load /static/app.js externally so Caddyfile `script-src 'self'` allows zero inline JS
    assert '<script src="/static/app.js" defer></script>' in html

    # Zero inline <script> blocks (any <script> tag without a src attribute or with non-empty body)
    script_tags = re.findall(r"<script\b([^>]*)>([\s\S]*?)</script>", html, re.IGNORECASE)
    assert len(script_tags) == 1, f"Expected exactly 1 external script tag, got {len(script_tags)}"
    attrs, body = script_tags[0]
    assert 'src="/static/app.js"' in attrs
    assert body.strip() == "", "Inline JavaScript body is forbidden under script-src 'self'"

    # Syntax-check persiancraft/web/static/app.js with Node
    assert APP_JS.is_file()
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--check", str(APP_JS)],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"node --check failed for app.js: {proc.stderr}"


def test_web_shell_wires_all_five_modular_api_prefixes() -> None:
    html = _read_index()
    js = _read_app_js()
    required_endpoints = [
        "/api/v1/health",
        "/api/v1/system/resources",
        "/api/v1/credits/summary",
        "/api/v1/system/kill-switch",
        "/api/v1/system/backup",
        "/api/v1/plugins",
        "/api/v1/plugins/health",
        "/api/v1/brand-kits",
        "/api/v1/ad-campaigns",
        "/api/v1/overlay-presets",
        "/api/v1/projects",
        "/api/v1/projects/persian-preview",
        "/api/v1/pronunciation-dict",
        "/api/v1/auth/login",
        "/api/v1/auth/session",
        "/api/v1/auth/logout",
    ]
    for endpoint in required_endpoints:
        assert endpoint in js, f"Web shell app.js missing live API wiring for {endpoint}"

    for panel_id in (
        "panel-dashboard",
        "panel-plugins",
        "panel-brand",
        "panel-projects",
        "panel-persian",
    ):
        assert f'id="{panel_id}"' in html, f"Missing modular tab panel: {panel_id}"


def test_web_shell_boot_session_crosswalk_and_form_preservation() -> None:
    js = _read_app_js()

    # Boot session restore call populates CSRF + username across reloads
    assert 'fetch("/api/v1/auth/session"' in js
    assert "restoreSession()" in js

    # Structured HTTP status error handling suppresses spurious 401 toast on initial load
    assert "err.status = status" in js
    assert "err.status !== 401" in js

    # Crosswalk reads tts_tokens array and display_index, and decodes basic HTML entities
    assert "row.tts_tokens" in js
    assert "row.display_index" in js
    assert "decodeBasicHtmlEntities" in js
    assert "&lt;" in js and "&gt;" in js and "&amp;" in js

    # Numeric form saves preserve 0 values via Number.isFinite and merge onto cached records
    assert "Number.isFinite" in js
    assert "state.brandKits.find" in js
    assert "state.adCampaigns.find" in js


def test_web_shell_security_invariants_zero_xss_zero_localstorage_csrf() -> None:
    html = _read_index()
    js = _read_app_js()
    combined = html + "\n" + js

    # Zero persistent browser secret/token storage
    assert "localStorage" not in combined
    assert "sessionStorage" not in combined

    # Zero unsafe DOM HTML sinks or dynamic code execution
    forbidden_sinks = (
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"insertAdjacentHTML\s*\(",
        r"document\.write\s*\(",
        r"\beval\s*\(",
    )
    for pattern in forbidden_sinks:
        assert re.search(pattern, combined) is None, f"Forbidden unsafe sink matched: {pattern}"

    # Must use same-origin cookies + explicit CSRF header on mutations
    assert '"same-origin"' in js
    assert ".credentials =" in js
    assert '"X-CSRF-Token"' in js

    # Must render dynamic text safely via textContent / createTextNode
    assert ".textContent" in js
    assert "createTextNode" in js


def test_web_shell_is_offline_first_with_zero_external_cdn_assets() -> None:
    html = _read_index()
    assert re.search(r'<script[^>]+src\s*=\s*["\']https?://', html, re.IGNORECASE) is None
    assert re.search(r'<link[^>]+href\s*=\s*["\']https?://', html, re.IGNORECASE) is None
