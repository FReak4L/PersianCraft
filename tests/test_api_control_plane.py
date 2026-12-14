"""Full end-to-end tests for PersianCraft Studio FastAPI Control Plane & CLI."""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
import shutil
import sqlite3
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from persiancraft.api import app as app_module
from persiancraft.api.app import _run_maintenance_tick, create_app
from persiancraft.api.routers import auth as auth_router
from persiancraft.api.routers import health as health_router
from persiancraft.cli import _cmd_smoke_test_elevenlabs
from persiancraft.cli import main as cli_main
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    build_container,
)
from persiancraft.core.domain import PluginKind
from persiancraft.core.hooks import HookEvent
from persiancraft.core.ledger import CreditGovernorError, QuotaCapExceededError
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(
    tmp_path: Path,
    *,
    auth_enabled: bool = False,
    admin_credentials: Mapping[str, str] | None = None,
) -> Settings:
    if auth_enabled:
        assert admin_credentials is not None, "admin_credentials required when auth_enabled=True"
        admin_username = admin_credentials["username"]
        admin_password_hash = admin_credentials["password_hash"]
    else:
        admin_username = "admin"
        admin_password_hash = ""
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=not auth_enabled,
        admin_username=admin_username,
        admin_password_hash=admin_password_hash,
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _sample_project_payload(
    *,
    brand_kit_id: str | None = "ch_tech_fa",
    ad_campaign_id: str | None = "camp_vpn_q4",
    paid_declared: bool = True,
) -> dict:
    return {
        "schema_version": "1.0",
        "project_meta": {
            "id": "proj_short_001",
            "title": "راز سرعت رم ۶ گیگابایتی",
            "lang": "fa",
            "brand_kit_id": brand_kit_id,
            "ad_campaign_id": ad_campaign_id,
            "style_pack_id": "blueprint_puppet",
            "typography_pack_id": "fa_bold_lalezar",
            "safe_zone_profile": "universal",
            "fps": 60,
        },
        "beats": [
            {
                "id": "b0",
                "index": 0,
                "is_hook": True,
                "display_text": "چرا ۲ گیگ رم اضافی همه‌چیز را عوض می‌کند؟",
                "tts_text": "[excited] چرا دو گیگ رم اضافی همه‌چیز را عوض می‌کند؟",
                "target_duration_ms": 2600,
                "visual_mode": "vector_motion",
            },
            {
                "id": "b1",
                "index": 1,
                "is_hook": False,
                "display_text": "این معماری ماژولار بدون OOM در ۶۰ فریم رندر می‌گیرد.",
                "tts_text": "این معماری ماژولار بدون او او ام در شصت فریم رندر می‌گیرد.",
                "target_duration_ms": 3000,
                "visual_mode": "vector_motion",
            },
        ],
        "audio_config": {
            "voice_provider": "elevenlabs_rest",
            "voice_id": "inf_persian_clone_01",
            "model_id": "eleven_v4_turbo",
        },
        "disclosure": {
            "voice_provenance": "own_clone",
            "realistic_synthetic_visuals": False,
            "has_paid_product_placement": paid_declared,
        },
    }


def test_health_plugins_hot_swap_and_hooks(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert r.headers.get("x-frame-options") == "DENY"
        assert r.headers.get("referrer-policy") == "no-referrer"
        body = r.json()
        assert body["status"] == "ok"
        assert body["runtime_profile"] == "6gb_studio"
        assert body["plugin_count"] >= 20

        # List all plugins and verify hot-swap configure works at runtime
        lp = client.get("/api/v1/plugins?kind=voice")
        assert lp.status_code == 200
        voice_ids = {p["id"] for p in lp.json()["plugins"]}
        assert {"elevenlabs_rest", "gemini_2_5_flash_tts", "human_deepfilter", "tiny_ava_v2"} <= (
            voice_ids
        )

        # Enable gemini_2_5_flash_tts and promote priority dynamically
        patch = client.patch(
            "/api/v1/plugins/gemini_2_5_flash_tts",
            json={"enabled": True, "priority": 5, "config_patch": {"promo_verified": True}},
        )
        assert patch.status_code == 200
        assert patch.json()["plugin"]["enabled"] is True
        assert patch.json()["plugin"]["priority"] == 5
        assert patch.json()["plugin"]["config"]["promo_verified"] is True

        # Dead /api/v1/hooks route has been pruned (returns 404)
        assert client.get("/api/v1/hooks").status_code == 404


def test_modular_brand_kit_watermark_ad_campaign_compose_lint_preflight(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # 1. Create BrandKit with channel logo watermark
        bk_payload = {
            "id": "ch_tech_fa",
            "name": "کانال تک فارسی",
            "default_lang": "fa",
            "watermark_layer": {
                "id": "channel_logo_wm",
                "layer_type": "watermark",
                "anchor": "top_left",
                "margin_x": 70,
                "margin_y": 260,
                "opacity": 0.75,
                "safe_zone_policy": "strict",
                "asset_ref": "vault/logo.png",
            },
        }
        r_bk = client.put("/api/v1/brand-kits/ch_tech_fa", json=bk_payload)
        assert r_bk.status_code == 200

        # 2. Create active AdCampaign (sponsor banner + audio ducking + paid flag)
        ad_payload = {
            "id": "camp_vpn_q4",
            "name": "اسپانسر آذر",
            "sponsor_name": "AcmeCloud",
            "enabled": True,
            "placement": "lower_third",
            "cta_text": "کد تخفیف ۵۰٪ در توضیحات",
            "promo_code": "SHORT50",
            "audio_duck_db": -8.0,
            "sets_paid_product_placement": True,
        }
        r_ad = client.put("/api/v1/ad-campaigns/camp_vpn_q4", json=ad_payload)
        assert r_ad.status_code == 200

        # 3. Create Project bound to BrandKit + AdCampaign
        r_p = client.put(
            "/api/v1/projects/proj_short_001",
            json=_sample_project_payload(paid_declared=True),
        )
        assert r_p.status_code == 200

        # 4. Compose modular video layers -> must include watermark + sponsor + rtl_captions
        r_comp = client.post("/api/v1/projects/proj_short_001/compose")
        assert r_comp.status_code == 200
        graph = r_comp.json()["composition_graph"]
        layer_types = {layer["layer_type"] for layer in graph["layers"]}
        assert {"watermark", "sponsor_banner", "rtl_captions"}.issubset(layer_types)
        assert graph["auto_paid_placement_triggered"] is True
        assert len(graph["audio_duck_windows"]) >= 1

        # 5. Lint project -> passes cleanly when paid placement is declared
        r_lint = client.post("/api/v1/projects/proj_short_001/lint")
        assert r_lint.status_code == 200
        assert r_lint.json()["qa_report"]["passed"] is True

        # 6. Pre-flight credit estimate separates Block 0 (Hook) & Body at 0.5x v4_turbo rate
        r_pre = client.post("/api/v1/projects/proj_short_001/preflight")
        assert r_pre.status_code == 200
        assert len(r_pre.json()["blocks"]) == 2
        assert r_pre.json()["blocks"][0]["is_hook_block"] is True
        assert r_pre.json()["preflight"]["total_estimated_credits"] > 0

        # 7. Export manifest respects private upload + paid placement flag
        r_exp = client.post("/api/v1/projects/proj_short_001/export-plan")
        assert r_exp.status_code == 200
        yt = r_exp.json()["export_manifest"]["youtube_shorts"]
        assert yt["privacyStatus"] == "private"
        assert yt["hasPaidProductPlacement"] is True


def test_persian_preview_pron_dict_kill_switch_and_backup(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Persian preview endpoint strips audio tags, normalizes Arabic chars, binds NBSP & BiDi
        r_fa = client.post(
            "/api/v1/projects/persian-preview",
            json={"display_text": "[excited] در 2026 سرعت API دو برابر مي شود"},
        )
        assert r_fa.status_code == 200
        data = r_fa.json()
        assert "[excited]" not in data["caption_safe"]
        assert "در\u00a0" in data["orphan_bound"]
        assert any('<bdi dir="ltr">' in line for line in data["bidi_html_lines"])

        # Pronunciation dictionary CRUD
        r_add = client.post(
            "/api/v1/pronunciation-dict",
            json={"term": "GitHub", "rule_type": "alias", "replacement": "گیت‌هاب"},
        )
        assert r_add.status_code == 200
        assert client.get("/api/v1/pronunciation-dict").json()["count"] == 1

        # Kill-switch & online backup
        r_ks = client.post("/api/v1/system/kill-switch", json={"enabled": True})
        assert r_ks.status_code == 200
        assert r_ks.json()["kill_switch"] is True
        assert client.get("/api/v1/credits/summary").json()["kill_switch"] is True

        r_bak = client.post("/api/v1/system/backup")
        assert r_bak.status_code == 200
        assert r_bak.json()["size_bytes"] > 0


def test_auth_session_recovery_csrf_and_logout_revocation(
    tmp_path: Path,
    session_argon2_credentials: Mapping[str, str],
) -> None:
    app = create_app(
        _make_settings(
            tmp_path,
            auth_enabled=True,
            admin_credentials=session_argon2_credentials,
        )
    )
    with TestClient(app) as client:
        # Public health works; protected endpoints & /auth/session return 401 unauthenticated
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/plugins").status_code == 401
        assert client.get("/api/v1/auth/session").status_code == 401

        # Login succeeds with Argon2id password and returns CSRF token + HttpOnly cookie
        r_login = client.post(
            "/api/v1/auth/login",
            json={
                "username": session_argon2_credentials["username"],
                "password": session_argon2_credentials["password"],
            },
        )
        assert r_login.status_code == 200
        csrf = r_login.json()["csrf_token"]
        assert csrf
        cookie_val = client.cookies.get("persiancraft_session")
        assert cookie_val

        # Authenticated GET /api/v1/auth/session restores CSRF with NO CSRF header needed
        r_sess = client.get("/api/v1/auth/session")
        assert r_sess.status_code == 200
        sess_body = r_sess.json()
        assert sess_body["authenticated"] is True
        assert sess_body["username"] == session_argon2_credentials["username"]
        recovered_csrf = sess_body["csrf_token"]
        assert recovered_csrf

        # Authenticated GET passes
        assert client.get("/api/v1/plugins").status_code == 200

        # Mutating POST without CSRF is rejected with 403
        assert client.post("/api/v1/system/kill-switch", json={"enabled": True}).status_code == 403

        # Mutating POST with recovered CSRF passes
        r_ok = client.post(
            "/api/v1/system/kill-switch",
            json={"enabled": True},
            headers={"X-CSRF-Token": recovered_csrf},
        )
        assert r_ok.status_code == 200

        # POST /api/v1/auth/logout requires CSRF (403 without header)
        assert client.post("/api/v1/auth/logout").status_code == 403

        # POST /api/v1/auth/logout succeeds with valid CSRF and revokes the session token
        r_out = client.post(
            "/api/v1/auth/logout",
            headers={"X-CSRF-Token": recovered_csrf},
        )
        assert r_out.status_code == 200
        assert r_out.json()["authenticated"] is False

        # Replaying the revoked session cookie MUST be rejected with 401!
        client.cookies.set("persiancraft_session", cookie_val)
        assert client.get("/api/v1/auth/session").status_code == 401
        assert client.get("/api/v1/plugins").status_code == 401


def test_root_admin_shell_and_jobs_sse_pipeline_mounted(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Root serves RTL Persian admin panel with security headers
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert 'dir="rtl"' in r_ui.text
        assert r_ui.headers.get("x-frame-options") == "DENY"

        # Create project & run dry-run pipeline via mounted /api/v1/jobs router
        r_p = client.put(
            "/api/v1/projects/proj_short_001",
            json=_sample_project_payload(
                brand_kit_id=None, ad_campaign_id=None, paid_declared=False
            ),
        )
        assert r_p.status_code == 200

        r_run = client.post(
            "/api/v1/jobs/projects/proj_short_001/run",
            json={"dry_run": True, "expected_max_credits": 0},
        )
        assert r_run.status_code == 200
        job_data = r_run.json()
        assert job_data["qa_passed"] is True
        assert job_data["credits_spent"] == 0
        job_id = job_data["job_id"]

        r_sse = client.get(f"/api/v1/jobs/{job_id}/events")
        assert r_sse.status_code == 200
        assert "text/event-stream" in r_sse.headers["content-type"]
        assert "data:" in r_sse.text


def test_persian_preview_bounds_and_preflight_query_return_422(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Oversized display_text, zero max_chars_per_line, zero max_lines -> 422 (NOT 500)
        assert (
            client.post(
                "/api/v1/projects/persian-preview",
                json={"display_text": "س" * 2501},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/projects/persian-preview",
                json={"display_text": "سلام دنیا", "max_chars_per_line": 0},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/projects/persian-preview",
                json={"display_text": "سلام دنیا", "max_lines": 0},
            ).status_code
            == 422
        )

        # Preflight promo_mult bounds -> 422
        client.put(
            "/api/v1/projects/proj_short_001",
            json=_sample_project_payload(
                brand_kit_id=None, ad_campaign_id=None, paid_declared=False
            ),
        )
        assert (
            client.post("/api/v1/projects/proj_short_001/preflight?promo_mult=0").status_code
            == 422
        )
        assert (
            client.post("/api/v1/projects/proj_short_001/preflight?promo_mult=3.5").status_code
            == 422
        )


def test_delete_project_and_compose_hooks_and_pruned_overlay_templates(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Dead /overlay-templates* routes are pruned while /overlay-presets stays active
        assert client.get("/api/v1/overlay-templates").status_code == 404
        assert client.get("/api/v1/overlay-templates/tpl_qr_01").status_code == 404
        assert client.get("/api/v1/overlay-presets").status_code == 200

        tpl_payload = {
            "id": "tpl_qr_01",
            "layer_type": "qr_promo",
            "anchor": "top_right",
            "margin_x": 200,
            "margin_y": 260,
            "z_index": 80,
            "opacity": 0.95,
            "safe_zone_policy": "strict",
            "props": {"qr_target_url": "https://example.com"},
        }

        # Project PUT -> compose with BEFORE_COMPOSE_LAYERS extra_overlays -> DELETE -> 404
        client.put(
            "/api/v1/projects/proj_short_001",
            json=_sample_project_payload(
                brand_kit_id=None, ad_campaign_id=None, paid_declared=False
            ),
        )

        def _inject_overlay(payload: dict[str, Any]) -> dict[str, Any]:
            extras = list(payload.get("extra_overlays", []))
            extras.append(tpl_payload)
            return {**payload, "extra_overlays": extras}

        app.state.container.hooks.subscribe(
            HookEvent.BEFORE_COMPOSE_LAYERS,
            "test_compose_extra_overlay",
            _inject_overlay,
            priority=10,
        )
        r_comp = client.post("/api/v1/projects/proj_short_001/compose")
        assert r_comp.status_code == 200
        layer_ids = {ly["id"] for ly in r_comp.json()["composition_graph"]["layers"]}
        assert "tpl_qr_01" in layer_ids

        r_del_p = client.delete("/api/v1/projects/proj_short_001")
        assert r_del_p.status_code == 200
        assert r_del_p.json() == {"deleted": True, "id": "proj_short_001"}
        assert client.get("/api/v1/projects/proj_short_001").status_code == 404
        assert client.delete("/api/v1/projects/proj_short_001").status_code == 404


def test_cli_smoke_test_rejects_oversized_text_and_ruff_b008_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PERSIANCRAFT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PERSIANCRAFT_ASSETS_DIR", str(tmp_path / "assets"))
    monkeypatch.setenv("PERSIANCRAFT_BACKUPS_DIR", str(tmp_path / "backups"))
    exit_code = cli_main(
        ["smoke-test-elevenlabs", "--voice-id", "test_voice", "--text", "ا" * 201]
    )
    assert exit_code == 2

    ruff_bin = shutil.which("ruff") or "/usr/local/bin/ruff"
    if Path(ruff_bin).is_file():
        proc = subprocess.run(  # noqa: S603
            [ruff_bin, "check", "--select", "B008", str(_REPO_ROOT / "persiancraft" / "api")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Ruff B008 failed:\n{proc.stdout}\n{proc.stderr}"


def test_pruned_dead_routes_return_404(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/v1/hooks").status_code == 404
        assert client.get("/api/v1/overlay-templates").status_code == 404
        assert client.get("/api/v1/persian/tones").status_code == 404
        assert (
            client.post("/api/v1/persian/prepare", json={"display_text": "سلام"}).status_code == 404
        )
        assert (
            client.post("/api/v1/credits/estimate", json={"sfx_duration_seconds": 2.0}).status_code
            == 404
        )


def test_cli_estimate_skips_container_pruned_subcommands_and_legacy_voice_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "data"
    monkeypatch.setenv("PERSIANCRAFT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("PERSIANCRAFT_ASSETS_DIR", str(tmp_path / "assets"))
    monkeypatch.setenv("PERSIANCRAFT_BACKUPS_DIR", str(tmp_path / "backups"))

    # Pruned CLI subcommands fail argparse validation cleanly
    for removed_cmd in ("tones", "backup-db"):
        with pytest.raises(SystemExit) as exc_info:
            cli_main([removed_cmd])
        assert exc_info.value.code == 2
        capsys.readouterr()

    # estimate runs without initializing SQLite DB or StudioContainer
    assert cli_main(["estimate", "--music-sec", "30", "--scribe-sec", "3600"]) == 0
    est_out = capsys.readouterr().out
    assert '"music_credits"' in est_out
    assert '"scribe_cost_usd": 0.2' in est_out
    assert not (data_dir / "persiancraft.db").exists()

    # Legacy Rachel voice blocked BEFORE API key check / ledger reservation
    rc_legacy = cli_main(["smoke-test-elevenlabs", "--voice-id", "21m00Tcm4TlvDq8ikWAM"])
    assert rc_legacy == 2
    err_out = capsys.readouterr().err
    assert "2026-12-31" in err_out or "legacy" in err_out.lower()


def test_factory_app_and_centralized_domain_exception_handlers(tmp_path: Path) -> None:
    # Module-level `app = create_app()` is removed (factory-only ASGI entrypoint)
    assert not hasattr(app_module, "app")

    app = create_app(_make_settings(tmp_path))

    @app.get("/_test/raise-sec")
    def _raise_sec() -> dict[str, Any]:
        raise SecurityViolationError("blocked traversal")

    @app.get("/_test/raise-missing-project")
    def _raise_missing_project() -> dict[str, Any]:
        raise ProjectNotFoundError("Project 'nope' not found")

    @app.get("/_test/raise-missing-ref")
    def _raise_missing_ref() -> dict[str, Any]:
        raise MissingProjectReferenceError("brand_kit", "bk_missing")

    @app.get("/_test/raise-credit")
    def _raise_credit() -> dict[str, Any]:
        raise CreditGovernorError("kill switch active")

    @app.get("/_test/raise-quota")
    def _raise_quota() -> dict[str, Any]:
        raise QuotaCapExceededError("daily cap exceeded")

    with TestClient(app, raise_server_exceptions=False) as client:
        cases = [
            ("/_test/raise-sec", 400),
            ("/_test/raise-missing-project", 404),
            ("/_test/raise-missing-ref", 422),
            ("/_test/raise-credit", 402),
            ("/_test/raise-quota", 429),
        ]
        for path, expected_status in cases:
            resp = client.get(path)
            assert resp.status_code == expected_status, f"{path} -> {resp.status_code}"
            body = resp.json()
            assert isinstance(body["detail"], str) and body["detail"]
            assert isinstance(body["request_id"], str) and body["request_id"]
            assert resp.headers.get("x-request-id") == body["request_id"]
            assert resp.headers.get("x-content-type-options") == "nosniff"


def test_health_ready_is_strictly_read_only_and_ignores_unauth_force(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        container = app.state.container
        container.binary_locator = lambda name: f"/usr/bin/{name}"

        probe_calls = 0
        orig_probe = health_router._check_sqlite_read_only

        def _counting_probe(c: Any) -> dict[str, Any]:
            nonlocal probe_calls
            probe_calls += 1
            return orig_probe(c)

        monkeypatch.setattr(health_router, "_check_sqlite_read_only", _counting_probe)

        # Hold an active BEGIN IMMEDIATE write lock on a separate connection;
        # read-only /health/ready MUST still return 200 without blocking on the write lock.
        writer = sqlite3.connect(str(container.db.db_path), isolation_level=None, timeout=0.1)
        try:
            writer.execute("BEGIN IMMEDIATE")
            r1 = client.get("/api/v1/health/ready")
            assert r1.status_code == 200
            body = r1.json()
            assert body["status"] == "ready"
            sq = body["checks"]["sqlite_wal_write"]
            assert sq["ok"] is True
            assert sq["journal_mode"] == "wal"
            assert sq["readable"] is True
            assert sq["read_only_probe"] is True

            # Unauthenticated ?force=true MUST NOT bypass the TTL cache
            r2 = client.get("/api/v1/health/ready?force=true")
            assert r2.status_code == 200
            assert probe_calls == 1
        finally:
            writer.execute("ROLLBACK")
            writer.close()

        # Simulated DB error returns 503 not_ready
        def _broken_connect() -> sqlite3.Connection:
            raise sqlite3.OperationalError("simulated db offline")

        monkeypatch.setattr(container.db, "connect", _broken_connect)
        r_err = client.get("/api/v1/health/ready")
        assert r_err.status_code == 503
        assert r_err.json()["status"] == "not_ready"
        assert r_err.json()["checks"]["sqlite_wal_write"]["ok"] is False


def test_project_asset_upload_validation_and_atomic_write(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    with TestClient(app) as client:
        # Missing project -> 404
        r_missing = client.post(
            "/api/v1/projects/missing_proj/assets/upload",
            json={
                "filename": "hero.png",
                "content_b64": base64.b64encode(png_bytes).decode("ascii"),
            },
        )
        assert r_missing.status_code == 404

        # Create project
        assert (
            client.put(
                "/api/v1/projects/proj_short_001",
                json=_sample_project_payload(
                    brand_kit_id=None, ad_campaign_id=None, paid_declared=False
                ),
            ).status_code
            == 200
        )

        # Valid PNG upload writes atomically under resolved_uploads_dir()/<project_id>/<uuid>.png
        r_ok = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "hero.png",
                "content_b64": base64.b64encode(png_bytes).decode("ascii"),
            },
        )
        assert r_ok.status_code == 200, r_ok.text
        body = r_ok.json()
        assert body["mime_type"] == "image/png"
        assert body["bytes"] == len(png_bytes)
        assert body["filename"].endswith(".png")
        assert body["asset_ref"] == f"uploads/proj_short_001/{body['filename']}"
        uploads_dir = app.state.container.settings.resolved_uploads_dir()
        written = uploads_dir / "proj_short_001" / body["filename"]
        assert written.is_file()
        assert written.read_bytes() == png_bytes
        assert not (tmp_path / "data" / "uploads" / "proj_short_001" / body["filename"]).exists()

        # Valid safe SVG upload writes under resolved_uploads_dir()
        safe_svg = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10"/></svg>'
        r_svg_ok = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "badge.svg",
                "content_b64": base64.b64encode(safe_svg).decode("ascii"),
            },
        )
        assert r_svg_ok.status_code == 200, r_svg_ok.text
        svg_body = r_svg_ok.json()
        assert svg_body["mime_type"] == "image/svg+xml"
        assert svg_body["filename"].endswith(".svg")
        svg_written = uploads_dir / "proj_short_001" / svg_body["filename"]
        assert svg_written.is_file()
        assert svg_written.read_bytes() == safe_svg

        # Valid .jpeg extension normalizes cleanly to .jpg for JPEG magic bytes
        jpg_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 32
        r_jpeg_ok = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "cover.JPEG",
                "content_b64": base64.b64encode(jpg_bytes).decode("ascii"),
            },
        )
        assert r_jpeg_ok.status_code == 200, r_jpeg_ok.text
        assert r_jpeg_ok.json()["mime_type"] == "image/jpeg"
        assert (uploads_dir / "proj_short_001" / r_jpeg_ok.json()["filename"]).is_file()

        # Extension mismatch: .png filename with safe <svg> bytes -> rejected (400)
        r_svg_as_png = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "photo.png",
                "content_b64": base64.b64encode(safe_svg).decode("ascii"),
            },
        )
        assert r_svg_as_png.status_code == 400
        assert "does not match" in r_svg_as_png.json()["detail"]

        # Extension mismatch: .exe filename with PNG bytes -> rejected (400)
        r_png_as_exe = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "malware.exe",
                "content_b64": base64.b64encode(png_bytes).decode("ascii"),
            },
        )
        assert r_png_as_exe.status_code == 400
        assert "does not match" in r_png_as_exe.json()["detail"]

        # Missing declared extension with PNG bytes -> rejected
        r_no_ext = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "noext",
                "content_b64": base64.b64encode(png_bytes).decode("ascii"),
            },
        )
        assert r_no_ext.status_code == 400
        assert "<none>" in r_no_ext.json()["detail"]

        # Spoofed magic bytes -> 400 (SecurityViolationError)
        r_spoof = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "fake.png",
                "content_b64": base64.b64encode(b"NOT_A_PNG_PAYLOAD").decode("ascii"),
            },
        )
        assert r_spoof.status_code == 400

        # XSS SVG -> 400 (SecurityViolationError)
        xss_svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
        r_xss = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={
                "filename": "icon.svg",
                "content_b64": base64.b64encode(xss_svg).decode("ascii"),
            },
        )
        assert r_xss.status_code == 400

        # Invalid base64 -> 400
        r_b64 = client.post(
            "/api/v1/projects/proj_short_001/assets/upload",
            json={"filename": "hero.png", "content_b64": "!!!not-base64!!!"},
        )
        assert r_b64.status_code == 400


def test_maintenance_tick_runs_full_gc_and_shutdown_truncates_wal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(_make_settings(tmp_path))
    events: list[tuple[str, Any]] = []

    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        container = app.state.container

        monkeypatch.setattr(
            container.cas,
            "gc_unreferenced",
            lambda **kwargs: events.append(("cas_gc", kwargs)) or 0,
        )
        monkeypatch.setattr(
            container.db,
            "prune_old_logs",
            lambda: events.append(("prune_logs", True)) or 0,
        )
        monkeypatch.setattr(
            container.db,
            "wal_checkpoint",
            lambda mode="PASSIVE": events.append(("wal", mode)) or (0, 0, 0),
        )

        # Idle tick before video_cas is ever accessed MUST NOT instantiate video_cas
        assert container.has_video_cas is False
        asyncio.run(_run_maintenance_tick(container))
        assert container.has_video_cas is False
        assert ("cas_gc", {"unpin_hook_after_days": 30}) in events
        assert ("prune_logs", True) in events
        assert ("wal", "TRUNCATE") in events
        assert ("video_cas_gc", True) not in events

        # Once video_cas is instantiated (has_video_cas is True), gc_lru_ttl runs off-loop
        events.clear()
        video_cas = container.video_cas
        assert container.has_video_cas is True
        monkeypatch.setattr(
            video_cas,
            "gc_lru_ttl",
            lambda: events.append(("video_cas_gc", True)) or 0,
            raising=False,
        )
        asyncio.run(_run_maintenance_tick(container))
        assert ("video_cas_gc", True) in events
        assert ("wal", "TRUNCATE") in events

        events.clear()

    # Lifespan shutdown runs wal_checkpoint("TRUNCATE")
    assert ("wal", "TRUNCATE") in events


def test_auth_login_cancelled_error_never_leaks_argon2_semaphore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    session_argon2_credentials: Mapping[str, str],
) -> None:
    app = create_app(
        _make_settings(
            tmp_path,
            auth_enabled=True,
            admin_credentials=session_argon2_credentials,
        )
    )
    admin_user = session_argon2_credentials["username"]
    admin_pass = session_argon2_credentials["password"]
    with TestClient(app) as client:
        container = app.state.container
        deferred_workers: list[Any] = []

        orig_to_thread = asyncio.to_thread

        async def _cancelling_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
            if getattr(func, "__name__", "") == "_verify_credentials":
                deferred_workers.append((func, args, kwargs))
                raise asyncio.CancelledError("client disconnected before worker started")
            return await orig_to_thread(func, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(auth_router.asyncio, "to_thread", _cancelling_to_thread)

            class _FakeClient:
                host = "127.0.0.1"

            class _FakeRequest:
                headers: dict[str, str] = {}
                client = _FakeClient()

            class _FakeResponse:
                def set_cookie(self, **_kwargs: Any) -> None:
                    return None

            async def _run_cancellations() -> None:
                for _ in range(10):
                    with pytest.raises(asyncio.CancelledError):
                        await auth_router.login(
                            request=_FakeRequest(),  # type: ignore[arg-type]
                            body=auth_router.LoginRequest(
                                username=admin_user, password=admin_pass
                            ),
                            response=_FakeResponse(),  # type: ignore[arg-type]
                            container=container,
                        )

            asyncio.run(_run_cancellations())
        assert len(deferred_workers) == 10

        # Late worker execution after abort MUST return (False, False) and NEVER double-release
        for fn, fn_args, fn_kwargs in deferred_workers:
            assert fn(*fn_args, **fn_kwargs) == (False, False)

        # All 3 semaphore slots MUST still be free (no permanent leak, no 429 lockout)
        acquired = 0
        try:
            for _ in range(3):
                assert auth_router._ARGON2_SEMAPHORE.acquire(blocking=False) is True
                acquired += 1
        finally:
            for _ in range(acquired):
                auth_router._ARGON2_SEMAPHORE.release()

        # Cancel while worker is mid-verification: slot released ONCE by worker's finally
        import threading

        entered = threading.Event()
        release_worker = threading.Event()

        def _blocking_verify(_expected_hash: str, _password: str) -> bool:
            entered.set()
            release_worker.wait(timeout=5.0)
            return True

        async def _run_mid_flight_cancel() -> None:
            task = asyncio.create_task(
                auth_router.login(
                    request=_FakeRequest(),  # type: ignore[arg-type]
                    body=auth_router.LoginRequest(username=admin_user, password=admin_pass),
                    response=_FakeResponse(),  # type: ignore[arg-type]
                    container=container,
                )
            )
            while not entered.is_set():
                await asyncio.sleep(0.005)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release_worker.set()
            # Give worker thread a moment to finish its finally release
            for _ in range(50):
                slots = 0
                try:
                    for _ in range(3):
                        if auth_router._ARGON2_SEMAPHORE.acquire(blocking=False):
                            slots += 1
                finally:
                    for _ in range(slots):
                        auth_router._ARGON2_SEMAPHORE.release()
                if slots == 3:
                    break
                await asyncio.sleep(0.01)
            assert slots == 3

        with monkeypatch.context() as mp:
            mp.setattr(auth_router, "verify_password", _blocking_verify)
            asyncio.run(_run_mid_flight_cancel())

        r_login = client.post(
            "/api/v1/auth/login",
            json={"username": admin_user, "password": admin_pass},
        )
        assert r_login.status_code == 200
        assert r_login.json()["authenticated"] is True


def test_maintenance_tick_idle_keeps_videogen_executor_none_and_sweeps_disk_video_cas(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        container = app.state.container

        # Pre-populate resolved_video_cas_dir() on disk (simulating CLI/MCP/prior restart)
        # while container.has_video_cas is still False and _videogen_db_executor is None.
        assert container.has_video_cas is False
        assert container._videogen_db_executor is None

        vcas_dir = container.settings.resolved_video_cas_dir()
        stale_key = "a" * 64
        shard = vcas_dir / stale_key[:2]
        shard.mkdir(parents=True, exist_ok=True)
        stale_tmp = shard / ".orphan.tmp"
        stale_mp4 = shard / f"{stale_key}.mp4"
        stale_meta = shard / f"{stale_key}.meta.json"
        stale_tmp.write_bytes(b"tmp")
        stale_mp4.write_bytes(b"ftyp_stale_video")
        stale_meta.write_text(f'{{"filename": "{stale_key}.mp4", "ext": "mp4"}}', encoding="utf-8")

        old_tmp_ts = time.time() - 7200
        old_clip_ts = time.time() - (20 * 86400)
        os.utime(stale_tmp, (old_tmp_ts, old_tmp_ts))
        os.utime(stale_mp4, (old_clip_ts, old_clip_ts))
        os.utime(stale_meta, (old_clip_ts, old_clip_ts))

        asyncio.run(_run_maintenance_tick(container))

        # Idle maintenance tick MUST NOT eagerly spawn _videogen_db_executor
        assert container._videogen_db_executor is None
        # Pre-existing stale files on disk under resolved_video_cas_dir() MUST be swept
        assert not stale_tmp.exists()
        assert not stale_meta.exists()
        assert not stale_mp4.exists()


def test_cli_and_video_providers_wire_shared_http_client_before_live_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. CLI _cmd_smoke_test_elevenlabs wires container.http_client to elevenlabs_rest
    cfg = _make_settings(tmp_path / "cli_smoke").model_copy(
        update={"elevenlabs_api_key": SecretStr("el_" + "dummy_wire_test")}
    )
    container = build_container(cfg)
    try:
        voice_plugin: Any = container.registry.resolve(
            PluginKind.VOICE, "elevenlabs_rest", strict=True
        )
        assert container._http_client is None
        assert voice_plugin._http_client is None
        seen_client: list[Any] = []

        async def _fake_smoke_live(**_kwargs: Any) -> dict[str, Any]:
            seen_client.append(voice_plugin._http_client)
            return {"ok": True, "character_cost": 0, "provider": "elevenlabs_rest"}

        monkeypatch.setattr(voice_plugin, "smoke_test_live", _fake_smoke_live)
        rc = _cmd_smoke_test_elevenlabs(
            container,
            argparse.Namespace(
                voice_id="custom_voice_wire_01",
                text="سلام تست",
                allow_legacy=False,
            ),
        )
        assert rc == 0
        assert len(seen_client) == 1
        assert isinstance(seen_client[0], httpx.AsyncClient)
        assert seen_client[0] is container.http_client
    finally:
        container.close_sync()

    # 2. Video providers router wires container.http_client before live cloud L1/L2/live_estimate
    app = create_app(_make_settings(tmp_path / "video_api"))
    with TestClient(app) as client:
        api_container = app.state.container
        fal_adapter: Any = api_container.registry.get("fal")
        assert api_container._http_client is None
        assert fal_adapter._http_client is None

        # Offline L0 probe and offline quote (live_estimate=False) keep http_client lazy (None)
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "fal", "level": "L0"},
            ).status_code
            == 200
        )
        assert api_container._http_client is None
        assert (
            client.post(
                "/api/v1/video-providers/quote",
                json={
                    "provider_id": "fal",
                    "request": {"prompt": "turbine cutaway", "mode": "t2v", "duration_sec": 5.0},
                    "live_estimate": False,
                },
            ).status_code
            == 200
        )
        assert api_container._http_client is None

        # Live L1 probe wires shared container.http_client to the cloud adapter BEFORE probe_l1()
        seen_probe_clients: list[Any] = []
        orig_probe_l1 = fal_adapter.probe_l1

        async def _spy_probe_l1() -> Any:
            seen_probe_clients.append(fal_adapter._http_client)
            return await orig_probe_l1()

        monkeypatch.setattr(fal_adapter, "probe_l1", _spy_probe_l1)
        r_l1 = client.post(
            "/api/v1/video-providers/probe",
            json={"provider_id": "fal", "level": "L1"},
        )
        assert r_l1.status_code == 200, r_l1.text
        assert len(seen_probe_clients) == 1
        assert isinstance(seen_probe_clients[0], httpx.AsyncClient)
        assert seen_probe_clients[0] is api_container.http_client
        assert fal_adapter._http_client is api_container.http_client

        # Reset and verify live quote (live_estimate=True) also wires shared container.http_client
        api_container._http_client = None
        fal_adapter._http_client = None
        seen_quote_clients: list[Any] = []
        orig_estimate_l2 = fal_adapter.estimate_l2

        async def _spy_estimate_l2(req: Any, *, live_estimate: bool = False) -> Any:
            seen_quote_clients.append((live_estimate, fal_adapter._http_client))
            return await orig_estimate_l2(req, live_estimate=False)

        monkeypatch.setattr(fal_adapter, "estimate_l2", _spy_estimate_l2)
        r_q_live = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "fal",
                "request": {"prompt": "turbine cutaway", "mode": "t2v", "duration_sec": 5.0},
                "live_estimate": True,
                "check_cas": False,
            },
        )
        assert r_q_live.status_code == 200, r_q_live.text
        assert len(seen_quote_clients) == 1
        assert seen_quote_clients[0][0] is True
        assert isinstance(seen_quote_clients[0][1], httpx.AsyncClient)
        assert seen_quote_clients[0][1] is api_container.http_client

        # Reset and verify L2 probe also wires shared container.http_client
        api_container._http_client = None
        fal_adapter._http_client = None
        seen_quote_clients.clear()
        r_l2 = client.post(
            "/api/v1/video-providers/probe",
            json={"provider_id": "fal", "level": "L2"},
        )
        assert r_l2.status_code == 200, r_l2.text
        assert len(seen_quote_clients) == 1
        assert seen_quote_clients[0][0] is True
        assert isinstance(seen_quote_clients[0][1], httpx.AsyncClient)
        assert seen_quote_clients[0][1] is api_container.http_client
