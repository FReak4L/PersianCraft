"""Full end-to-end tests for PersianCraft Studio FastAPI Control Plane & CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings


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


def test_auth_and_csrf_enforced_when_enabled(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, auth_enabled=True))
    with TestClient(app) as client:
        # Public health works; protected plugins endpoint returns 401
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/plugins").status_code == 401

        # Login succeeds with Argon2id password and returns CSRF token + HttpOnly cookie
        r_login = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "TestPass!2026"},
        )
        assert r_login.status_code == 200
        csrf = r_login.json()["csrf_token"]
        assert csrf

        # Authenticated GET passes
        assert client.get("/api/v1/plugins").status_code == 200

        # Mutating POST without CSRF is rejected with 403
        assert client.post("/api/v1/system/kill-switch", json={"enabled": True}).status_code == 403

        # Mutating POST with valid CSRF passes
        r_ok = client.post(
            "/api/v1/system/kill-switch",
            json={"enabled": True},
            headers={"X-CSRF-Token": csrf},
        )
        assert r_ok.status_code == 200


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
