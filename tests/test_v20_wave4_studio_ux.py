"""Wave 4B tests: Studio v2.0 catalog API, 6 Mobbin UX patterns, and strict HTML/JS hygiene."""

from __future__ import annotations

import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.capsules import REGISTERED_SCENE_TYPES
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings

_REPO_ROOT = Path(__file__).resolve().parents[1]
_INDEX_HTML = _REPO_ROOT / "persiancraft" / "web" / "index.html"
_APP_JS = _REPO_ROOT / "persiancraft" / "web" / "static" / "app.js"


def _make_settings(
    tmp_path: Path,
    *,
    auth_enabled: bool = False,
    config_dir: Path | None = None,
) -> Settings:
    return Settings(
        env="test",
        config_dir=config_dir,
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=not auth_enabled,
        admin_username="admin",
        admin_password_hash=hash_password("StudioPass!2026"),
        session_secret="test-studio-v2-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


class _ScriptAndLinkAuditParser(HTMLParser):
    """Strict HTML audit parser for inline scripts and external CDN links."""

    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[dict[str, str | None]] = []
        self.links: list[dict[str, str | None]] = []
        self._in_script = False
        self._current_script_body: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): v for k, v in attrs}
        lower = tag.lower()
        if lower == "script":
            self._in_script = True
            self._current_script_body = []
            self.scripts.append({"src": attr_map.get("src"), "inline": ""})
        elif lower == "link":
            self.links.append({"href": attr_map.get("href"), "rel": attr_map.get("rel")})

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._current_script_body.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self._in_script = False
            if self.scripts:
                self.scripts[-1]["inline"] = "".join(self._current_script_body).strip()


def test_plugins_catalog_auth_and_payload_contract(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, auth_enabled=True))
    with TestClient(app) as client:
        # Unauthenticated request MUST be rejected with 401
        r_unauth = client.get("/api/v1/plugins/catalog")
        assert r_unauth.status_code == 401

        # Authenticate as operator via HttpOnly cookie session
        r_login = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "StudioPass!2026"},
        )
        assert r_login.status_code == 200

        # Authenticated operator gets full catalog payload
        r_cat = client.get("/api/v1/plugins/catalog")
        assert r_cat.status_code == 200
        body = r_cat.json()

        # 8 ThemePackV2 themes with palettes & css_vars
        themes = body["themes"]
        assert isinstance(themes, list)
        assert len(themes) == 8
        for pack in themes:
            assert "palette" in pack
            assert "css_vars" in pack
            assert "--sc-bg" in pack["css_vars"]
            assert "--sc-primary" in pack["css_vars"]
            assert "--sc-accent" in pack["css_vars"]

        # 5 Genre Capsules
        capsules = body["capsules"]
        assert isinstance(capsules, list)
        assert len(capsules) == 5

        # Dynamically reflects REGISTERED_SCENE_TYPES (>= 7)
        scenes = body["scenes"]
        assert isinstance(scenes, list)
        assert len(scenes) >= 7
        assert set(scenes) == set(REGISTERED_SCENE_TYPES)

        # 5 Persian tone presets
        tones = body["tones"]
        assert isinstance(tones, list)
        assert len(tones) == 5

        # Safe-zone profiles include all required multi-aspect platform presets
        safe_zones = body["safe_zones"]
        assert isinstance(safe_zones, dict)
        profiles = safe_zones.get("profiles", {})
        assert {
            "youtube_shorts",
            "aparat_16x9",
            "square_1x1",
            "instagram_feed_4x5",
        }.issubset(set(profiles.keys()))

        # 4 aspect ratios with dimensions and Persian labels
        aspect_ratios = body["aspect_ratios"]
        assert isinstance(aspect_ratios, list)
        assert len(aspect_ratios) == 4
        assert [item["id"] for item in aspect_ratios] == ["9:16", "16:9", "1:1", "4:5"]


def test_plugins_catalog_missing_safe_zones_falls_back_cleanly(tmp_path: Path) -> None:
    empty_cfg = tmp_path / "empty_config"
    empty_cfg.mkdir(parents=True, exist_ok=True)
    app = create_app(_make_settings(tmp_path, auth_enabled=False, config_dir=empty_cfg))
    with TestClient(app) as client:
        resp = client.get("/api/v1/plugins/catalog")
        assert resp.status_code == 200
        data = resp.json()
        assert data["safe_zones"] == {}
        assert len(data["aspect_ratios"]) == 4
        assert len(data["tones"]) == 5


def test_studio_html_security_headers_mobbin_anchors_and_zero_inline_or_cdn(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path, auth_enabled=False))
    with TestClient(app) as client:
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "no-referrer"

        html_text = resp.text

    # All 6 Mobbin Studio UX anchors + Persian "ابج" sample + preserved original 5 tabs
    required_snippets = [
        'data-tab="studio-v2"',
        'id="panel-studio-v2"',
        'id="studio-theme-grid"',
        'id="studio-aspect-switcher"',
        'id="studio-safezone-select"',
        'id="studio-live-stage"',
        'id="studio-capsule-select"',
        'id="studio-videomd-editor"',
        'id="studio-storyboard-cards"',
        'id="studio-caption-presets"',
        'id="btn-open-brand-drawer"',
        'id="studio-brand-drawer"',
        'id="studio-frame-scrubber"',
        'id="studio-timecode-readout"',
        "ابج",
        "پرشین‌کرفت",
        'id="panel-dashboard"',
        'id="panel-plugins"',
        'id="panel-brand"',
        'id="panel-projects"',
        'id="panel-persian"',
    ]
    for snippet in required_snippets:
        assert snippet in html_text, f"Missing expected Studio v2.0 anchor/snippet: {snippet!r}"

    # Parse HTML to verify ZERO inline <script> blocks and ZERO external CDN <script>/<link> URLs
    parser = _ScriptAndLinkAuditParser()
    parser.feed(html_text)
    assert len(parser.scripts) >= 1
    for script in parser.scripts:
        src = script["src"] or ""
        inline_body = script["inline"] or ""
        assert src.startswith("/static/"), f"Every <script> must load from /static/: got {src!r}"
        assert inline_body == "", "Inline <script> code is strictly forbidden in index.html"
        assert not re.match(r"^https?://", src, re.IGNORECASE), (
            f"External CDN <script> forbidden: {src!r}"
        )

    for link in parser.links:
        href = link["href"] or ""
        assert not re.match(r"^https?://", href, re.IGNORECASE), (
            f"External CDN <link> forbidden: {href!r}"
        )


def test_app_js_node_check_oxlint_and_zero_unsafe_innerhtml() -> None:
    js_text = _APP_JS.read_text(encoding="utf-8")
    assert not re.search(r"\b(?:innerHTML|outerHTML|insertAdjacentHTML)\b", js_text), (
        "Unsafe HTML DOM sink (innerHTML/outerHTML/insertAdjacentHTML) found in app.js"
    )
    assert "document.write" not in js_text, "Unsafe document.write found in app.js"

    # Verify authentic Studio v2.0 functions are present in app.js
    for fn_name in (
        "loadStudioV2",
        "applyStudioTheme",
        "renderStudioAspectAndSafeZone",
        "parseStudioVideoMd",
        "renderStudioCaptionPresets",
        "openStudioBrandDrawer",
        "renderStudioStageAtTime",
    ):
        assert fn_name in js_text, f"Missing Studio v2.0 function {fn_name!r} in app.js"

    # node --check syntax check
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary must be installed to validate app.js syntax"
    node_proc = subprocess.run(  # noqa: S603
        [node_bin, "--check", str(_APP_JS)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert node_proc.returncode == 0, (
        f"node --check failed:\n{node_proc.stdout}\n{node_proc.stderr}"
    )

    # oxlint check: 0 warnings, 0 errors (when installed on PATH)
    oxlint_bin = shutil.which("oxlint")
    if oxlint_bin is not None:
        ox_proc = subprocess.run(  # noqa: S603
            [oxlint_bin, str(_APP_JS)],
            capture_output=True,
            text=True,
            check=False,
        )
        combined = f"{ox_proc.stdout}\n{ox_proc.stderr}"
        assert ox_proc.returncode == 0, f"oxlint failed:\n{combined}"
        assert "0 warnings and 0 errors" in combined, (
            f"Expected 0 warnings and 0 errors:\n{combined}"
        )


def test_app_js_parses_bullet_display_fields_and_passes_brand_kit_in_export_cmd() -> None:
    """PR #22 CR #2 & #3: parseStudioVideoMd decodes '- display:' and export cmd passes kit."""
    js_text = _APP_JS.read_text(encoding="utf-8")
    assert "decodeStudioVideoMdScalar" in js_text
    assert "brand_kit=kit" in js_text
    assert "BrandKitSpec.model_validate_json" in js_text

    # Execute parseStudioVideoMd directly in Node to prove official VIDEO.md bullets parse cleanly
    node_bin = shutil.which("node")
    assert node_bin is not None
    start_idx = js_text.index("function parseFiniteInt(")
    end_idx = js_text.index("function getStudioThemes(")
    snippet = js_text[start_idx:end_idx]
    test_script = (
        snippet
        + "\n"
        + 'const md = "---\\nid: demo\\n---\\n\\n## Beat b0 [hook]\\n'
        + '- scene_type: kinetic_typo\\n- display: \\"سلام پرشین‌کرفت: نسخه ۲\\"\\n'
        + '## Beat b1\\n- display_text: ساده فارسی\\n";\n'
        + "const parsed = parseStudioVideoMd(md);\n"
        + "console.log(JSON.stringify(parsed));\n"
    )
    proc = subprocess.run(  # noqa: S603
        [node_bin, "-e", test_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node parseStudioVideoMd failed: {proc.stderr}"
    import json

    parsed = json.loads(proc.stdout)
    assert parsed["beats"][0]["display_text"] == "سلام پرشین‌کرفت: نسخه ۲"
    assert parsed["beats"][1]["display_text"] == "ساده فارسی"
