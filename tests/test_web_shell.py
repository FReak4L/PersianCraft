"""Verification tests for the standalone RTL PersianCraft Studio Web Admin Shell."""

from __future__ import annotations

import re

from persiancraft.web import INDEX_HTML, WEB_DIR


def _read_index() -> str:
    assert WEB_DIR.is_dir(), f"Missing web package directory: {WEB_DIR}"
    assert INDEX_HTML.is_file(), f"Missing web shell HTML file: {INDEX_HTML}"
    return INDEX_HTML.read_text(encoding="utf-8")


def test_web_shell_exists_and_is_rtl_persian() -> None:
    html = _read_index()
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert 'dir="rtl"' in html
    assert 'lang="fa"' in html
    assert "Vazirmatn" in html
    assert 'data-theme="dark"' in html


def test_web_shell_wires_all_five_modular_api_prefixes() -> None:
    html = _read_index()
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
    ]
    for endpoint in required_endpoints:
        assert endpoint in html, f"Web shell missing live API wiring for {endpoint}"

    for panel_id in (
        "panel-dashboard",
        "panel-plugins",
        "panel-brand",
        "panel-projects",
        "panel-persian",
    ):
        assert f'id="{panel_id}"' in html, f"Missing modular tab panel: {panel_id}"


def test_web_shell_security_invariants_zero_xss_zero_localstorage_csrf() -> None:
    html = _read_index()

    # Zero persistent browser secret/token storage
    assert "localStorage" not in html
    assert "sessionStorage" not in html

    # Zero unsafe DOM HTML sinks or dynamic code execution
    forbidden_sinks = (
        r"\.innerHTML\b",
        r"\.outerHTML\b",
        r"insertAdjacentHTML\s*\(",
        r"document\.write\s*\(",
        r"\beval\s*\(",
    )
    for pattern in forbidden_sinks:
        assert re.search(pattern, html) is None, f"Forbidden unsafe sink matched: {pattern}"

    # Must use same-origin cookies + explicit CSRF header on mutations
    assert 'credentials: "same-origin"' in html
    assert '"X-CSRF-Token"' in html

    # Must render dynamic text safely via textContent / createTextNode
    assert ".textContent" in html
    assert "createTextNode" in html


def test_web_shell_is_offline_first_with_zero_external_cdn_assets() -> None:
    html = _read_index()
    assert re.search(r'<script[^>]+src\s*=\s*["\']https?://', html, re.IGNORECASE) is None
    assert re.search(r'<link[^>]+href\s*=\s*["\']https?://', html, re.IGNORECASE) is None
