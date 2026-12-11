"""Full end-to-end tests for PersianCraft Studio FastAPI Control Plane & CLI."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.cli import main as cli_main
from persiancraft.core.hooks import HookEvent
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(tmp_path: Path, *, auth_enabled: bool = False) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=not auth_enabled,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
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
        assert {"elevenlabs_rest", "elevenlabs_mcp", "tiny_ava_v2", "ava_82m"}.issubset(voice_ids)

        # Enable elevenlabs_mcp and promote priority dynamically
        patch = client.patch(
            "/api/v1/plugins/elevenlabs_mcp",
            json={"enabled": True, "priority": 5, "config_patch": {"promo_verified": True}},
        )
        assert patch.status_code == 200
        assert patch.json()["plugin"]["enabled"] is True
        assert patch.json()["plugin"]["priority"] == 5
        assert patch.json()["plugin"]["config"]["promo_verified"] is True

        # Check lifecycle HookBus endpoint
        hooks_res = client.get("/api/v1/hooks")
        assert hooks_res.status_code == 200
        assert "before_compose_layers" in hooks_res.json()["available_events"]
        assert hooks_res.json()["count"] >= 1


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


def test_auth_session_recovery_csrf_and_logout_revocation(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, auth_enabled=True))
    with TestClient(app) as client:
        # Public health works; protected endpoints & /auth/session return 401 unauthenticated
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/plugins").status_code == 401
        assert client.get("/api/v1/auth/session").status_code == 401

        # Login succeeds with Argon2id password and returns CSRF token + HttpOnly cookie
        r_login = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "TestPass!2026"},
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
        assert sess_body["username"] == "admin"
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


@pytest.mark.parametrize("sfx_sec,expected", [(1.5, 60), (5.0, 200)])
def test_sfx_credit_estimate_api_break_even(
    tmp_path: Path, sfx_sec: float, expected: int
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/credits/estimate",
            json={"sfx_duration_seconds": sfx_sec, "promo_mult": 1.0},
        )
        assert r.status_code == 200
        assert r.json()["sfx_credits"] == expected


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


def test_delete_project_and_overlay_template_crud_and_compose_hooks(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Overlay template PUT -> GET -> DELETE -> 404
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
        r_put_tpl = client.put("/api/v1/overlay-templates/tpl_qr_01", json=tpl_payload)
        assert r_put_tpl.status_code == 200
        r_get_tpl = client.get("/api/v1/overlay-templates/tpl_qr_01")
        assert r_get_tpl.status_code == 200
        assert r_get_tpl.json()["overlay_template"]["id"] == "tpl_qr_01"

        r_del_tpl = client.delete("/api/v1/overlay-templates/tpl_qr_01")
        assert r_del_tpl.status_code == 200
        assert r_del_tpl.json() == {"deleted": True, "id": "tpl_qr_01"}
        assert client.get("/api/v1/overlay-templates/tpl_qr_01").status_code == 404
        assert client.delete("/api/v1/overlay-templates/tpl_qr_01").status_code == 404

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


def test_persian_tones_prepare_and_music_scribe_estimate_api(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        r_tones = client.get("/api/v1/persian/tones")
        assert r_tones.status_code == 200
        tones_data = r_tones.json()
        assert tones_data["count"] == 5
        tone_ids = {t["id"] for t in tones_data["tones"]}
        assert tone_ids == {
            "conversational_tehrani",
            "fast_viral_explainer",
            "suspense_dramatic",
            "sarcastic_genz",
            "newsreader_doc",
        }

        r_prep = client.post(
            "/api/v1/persian/prepare",
            json={
                "display_text": "برمی‌گردم خونه‌مون، قیمتش $50 بود!",
                "tone_id": "conversational_tehrani",
            },
        )
        assert r_prep.status_code == 200
        prep = r_prep.json()
        assert "$50" in prep["display_text"]
        assert "برمی\u200cگردم" in prep["display_text"]
        assert "برمی\u200cگردم" in prep["tts_text"]
        assert "پنجاه" in prep["tts_text"] and "دلار" in prep["tts_text"]

        # Unknown tone_id -> 422
        assert (
            client.post(
                "/api/v1/persian/prepare",
                json={"display_text": "سلام", "tone_id": "nonexistent_tone"},
            ).status_code
            == 422
        )

        # Music + Scribe estimation endpoint
        r_est = client.post(
            "/api/v1/credits/estimate",
            json={
                "music_duration_seconds": 30.0,
                "music_model_id": "music_v2_5",
                "scribe_duration_seconds": 1800.0,
                "promo_mult": 1.0,
            },
        )
        assert r_est.status_code == 200
        est = r_est.json()
        assert est["music_credits"] > 0
        assert est["music_model_id"] == "music_v2_5"
        assert est["scribe_cost_usd"] == pytest.approx(0.10, abs=1e-4)

        # Deprecated music_v1 -> 422
        assert (
            client.post(
                "/api/v1/credits/estimate",
                json={"music_duration_seconds": 30.0, "music_model_id": "music_v1"},
            ).status_code
            == 422
        )


def test_cli_tones_estimate_and_legacy_voice_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PERSIANCRAFT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PERSIANCRAFT_ASSETS_DIR", str(tmp_path / "assets"))
    monkeypatch.setenv("PERSIANCRAFT_BACKUPS_DIR", str(tmp_path / "backups"))

    assert cli_main(["tones"]) == 0
    tones_out = capsys.readouterr().out
    assert "conversational_tehrani" in tones_out

    assert cli_main(["estimate", "--music-sec", "30", "--scribe-sec", "3600"]) == 0
    est_out = capsys.readouterr().out
    assert '"music_credits"' in est_out
    assert '"scribe_cost_usd": 0.2' in est_out

    # Legacy Rachel voice blocked BEFORE API key check / ledger reservation
    rc_legacy = cli_main(["smoke-test-elevenlabs", "--voice-id", "21m00Tcm4TlvDq8ikWAM"])
    assert rc_legacy == 2
    err_out = capsys.readouterr().err
    assert "2026-12-31" in err_out or "legacy" in err_out.lower()
