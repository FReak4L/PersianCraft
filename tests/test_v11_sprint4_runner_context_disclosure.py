"""Sprint 4 Track B tests: unified context loader, decomposed runner, and live disclosure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
    build_container,
)
from persiancraft.core.domain import (
    AdCampaignSpec,
    AudioBlockSpec,
    BrandKitSpec,
    DisclosureProfile,
    JobStage,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.hooks import HookEvent
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.pipeline import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _seed_project(
    container: StudioContainer,
    *,
    project_id: str = "proj_s4b_01",
    brand_kit_id: str | None = None,
    ad_campaign_id: str | None = None,
    seed_brand_kit: bool = False,
    seed_ad_campaign: bool = False,
    disclosure: DisclosureProfile | None = None,
) -> ProjectSpecV1:
    if seed_brand_kit and brand_kit_id:
        bk = BrandKitSpec(id=brand_kit_id, name="کانال تست", default_lang="fa")
        container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())

    if seed_ad_campaign and ad_campaign_id:
        ad = AdCampaignSpec(
            id=ad_campaign_id,
            name="اسپانسر تست",
            sponsor_name="AcmeTest",
            enabled=True,
            placement="lower_third",
            cta_text="کد تخفیف",
            sets_paid_product_placement=True,
        )
        container.db.upsert_ad_campaign(
            ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
        )

    disc = disclosure or DisclosureProfile(
        voice_provenance=VoiceProvenance.OWN_CLONE,
        realistic_synthetic_visuals=False,
        has_paid_product_placement=bool(ad_campaign_id),
    )

    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": project_id,
                "title": "تست یکپارچه اسپرینت چهار",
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
                    "display_text": "چرا لودر واحد خطاها را زود می‌گیرد؟",
                    "tts_text": "چرا لودر واحد خطاها را زود می‌گیرد؟",
                    "target_duration_ms": 2500,
                    "visual_mode": "vector_motion",
                },
                {
                    "id": "b1",
                    "index": 1,
                    "is_hook": False,
                    "display_text": "چون هیچ ارجاع گمشده‌ای بی‌صدا حذف نمی‌شود.",
                    "tts_text": "چون هیچ ارجاع گمشده‌ای بی‌صدا حذف نمی‌شود.",
                    "target_duration_ms": 2800,
                    "visual_mode": "vector_motion",
                },
            ],
            "audio_config": {
                "voice_provider": "elevenlabs_rest",
                "voice_id": "inf_persian_clone_01",
                "model_id": "eleven_v4_turbo",
            },
            "disclosure": disc.model_dump(),
        }
    )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
        brand_kit_id=spec.project_meta.brand_kit_id,
        ad_campaign_id=spec.project_meta.ad_campaign_id,
    )
    return spec


def _dummy_synth(block: AudioBlockSpec) -> dict[str, Any]:
    return {
        "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"s4b-{block.block_index}".encode(),
        "alignment": {
            "characters": ["ت", "س", "ت"],
            "character_start_times_seconds": [0.0, 0.1, 0.2],
            "character_end_times_seconds": [0.1, 0.2, 0.3],
        },
        "ext": "flac",
    }


def test_container_load_project_context_fails_fast_on_missing_project_and_refs(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))

    with pytest.raises(ProjectNotFoundError, match="missing_proj"):
        container.load_project_context("missing_proj")

    _seed_project(container, project_id="proj_missing_bk", brand_kit_id="ghost_bk_01")
    with pytest.raises(MissingProjectReferenceError) as exc_bk:
        container.load_project_context("proj_missing_bk")
    assert exc_bk.value.ref_kind == "brand_kit"
    assert exc_bk.value.ref_id == "ghost_bk_01"
    assert "brand_kit_id" in str(exc_bk.value)

    _seed_project(
        container,
        project_id="proj_missing_ad",
        brand_kit_id="valid_bk_01",
        ad_campaign_id="ghost_ad_99",
        seed_brand_kit=True,
    )
    with pytest.raises(MissingProjectReferenceError) as exc_ad:
        container.load_project_context("proj_missing_ad")
    assert exc_ad.value.ref_kind == "ad_campaign"
    assert exc_ad.value.ref_id == "ghost_ad_99"
    assert "ad_campaign_id" in str(exc_ad.value)

    _seed_project(
        container,
        project_id="proj_ok_refs",
        brand_kit_id="valid_bk_02",
        ad_campaign_id="valid_ad_02",
        seed_brand_kit=True,
        seed_ad_campaign=True,
    )
    spec, bk, ad = container.load_project_context("proj_ok_refs")
    assert spec.project_meta.id == "proj_ok_refs"
    assert bk is not None and bk.id == "valid_bk_02"
    assert ad is not None and ad.id == "valid_ad_02"


def test_api_compose_and_lint_return_422_on_missing_brand_kit_or_ad_campaign(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        container: StudioContainer = app.state.container
        _seed_project(container, project_id="proj_api_no_bk", brand_kit_id="missing_kit_x")
        _seed_project(container, project_id="proj_api_no_ad", ad_campaign_id="missing_sponsor_y")

        assert client.post("/api/v1/projects/does_not_exist/compose").status_code == 404

        for endpoint in ("compose", "lint", "export-plan"):
            r_bk = client.post(f"/api/v1/projects/proj_api_no_bk/{endpoint}")
            assert r_bk.status_code == 422
            assert "brand_kit_id" in r_bk.json()["detail"]
            assert "missing_kit_x" in r_bk.json()["detail"]

            r_ad = client.post(f"/api/v1/projects/proj_api_no_ad/{endpoint}")
            assert r_ad.status_code == 422
            assert "ad_campaign_id" in r_ad.json()["detail"]
            assert "missing_sponsor_y" in r_ad.json()["detail"]


async def test_runner_fails_fast_on_missing_brand_kit_or_ad_campaign(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_run_no_bk", brand_kit_id="missing_bk_run")
    _seed_project(container, project_id="proj_run_no_ad", ad_campaign_id="missing_ad_run")
    runner = ModularPipelineRunner(container)

    with pytest.raises(PipelineExecutionError) as exc_404:
        await runner.run("proj_unknown_404", PipelineRunOptions(dry_run=True))
    assert exc_404.value.status_code == 404
    assert exc_404.value.code == "project_not_found"

    with pytest.raises(PipelineExecutionError) as exc_bk:
        await runner.run(
            "proj_run_no_bk",
            PipelineRunOptions(dry_run=False, expected_max_credits=500),
            synthesizer=_dummy_synth,
        )
    assert exc_bk.value.status_code == 422
    assert exc_bk.value.code == "missing_project_reference"
    assert exc_bk.value.details == {"ref_kind": "brand_kit", "ref_id": "missing_bk_run"}

    with pytest.raises(PipelineExecutionError) as exc_ad:
        await runner.run(
            "proj_run_no_ad",
            PipelineRunOptions(dry_run=False, expected_max_credits=500),
            synthesizer=_dummy_synth,
        )
    assert exc_ad.value.status_code == 422
    assert exc_ad.value.code == "missing_project_reference"
    assert exc_ad.value.details == {"ref_kind": "ad_campaign", "ref_id": "missing_ad_run"}
    assert container.ledger.daily_spent_or_reserved() == 0


async def test_live_export_persists_disclosure_record_while_dry_run_and_failed_qa_do_not(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_disc_live",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            realistic_synthetic_visuals=True,
            studio_disclosure_confirmed=True,
            c2pa_explicit_opt_in=True,
            eu_ai_act_art50_enabled=True,
        ),
    )
    runner = ModularPipelineRunner(container)

    # Dry run MUST NOT persist disclosure_records row.
    dry_res = await runner.run(
        "proj_disc_live",
        PipelineRunOptions(dry_run=True, job_id="job_disc_dry"),
    )
    assert dry_res.final_stage == JobStage.QA_PASS
    assert dry_res.export_manifest["disclosure_persisted"] is False
    assert container.db.get_disclosure_record("proj_disc_live") is None

    # Live run MUST persist disclosure_records matching DisclosureProfile & export_manifest.
    live_res = await runner.run(
        "proj_disc_live",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_disc_live"),
        synthesizer=_dummy_synth,
    )
    assert live_res.final_stage == JobStage.EXPORTED
    assert live_res.export_manifest["disclosure_persisted"] is True
    record = container.db.get_disclosure_record("proj_disc_live")
    assert record is not None
    assert record["project_id"] == "proj_disc_live"
    assert record["youtube_contains_synthetic_media"] == 1
    assert record["c2pa_applied"] == 1
    assert record["eu_ai_act_art50"] == 1

    # Exempt creator clone with EU Art. 50 off persists zeros accurately.
    _seed_project(
        container,
        project_id="proj_disc_exempt",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            realistic_synthetic_visuals=False,
            c2pa_explicit_opt_in=False,
            eu_ai_act_art50_enabled=False,
        ),
    )
    exempt_res = await runner.run(
        "proj_disc_exempt",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_disc_exempt"),
        synthesizer=_dummy_synth,
    )
    assert exempt_res.final_stage == JobStage.EXPORTED
    exempt_rec = container.db.get_disclosure_record("proj_disc_exempt")
    assert exempt_rec is not None
    assert exempt_rec["youtube_contains_synthetic_media"] == 0
    assert exempt_rec["c2pa_applied"] == 0
    assert exempt_rec["eu_ai_act_art50"] == 0

    # Failed QA critic on live run MUST NOT persist disclosure_records.
    qa_container = build_container(_make_settings(tmp_path / "qa_no_disc"))
    _seed_project(qa_container, project_id="proj_disc_qa_fail")

    def _inject_bad_overlay(payload: dict[str, Any]) -> dict[str, Any]:
        extras = list(payload.get("extra_overlays", []))
        extras.append(
            {
                "id": "unsafe_strict_box",
                "layer_type": "lower_third",
                "anchor": "custom_rect",
                "rect": {"x": 0, "y": 0, "width": 300, "height": 200},
                "z_index": 85,
                "opacity": 1.0,
                "safe_zone_policy": "strict",
                "props": {"text": "Outside safe zone"},
            }
        )
        return {**payload, "extra_overlays": extras}

    qa_container.hooks.subscribe(
        HookEvent.BEFORE_COMPOSE_LAYERS,
        "test_unsafe_overlay_s4b",
        _inject_bad_overlay,
        priority=10,
    )
    qa_runner = ModularPipelineRunner(qa_container)
    with pytest.raises(PipelineExecutionError) as exc_qa:
        await qa_runner.run(
            "proj_disc_qa_fail",
            PipelineRunOptions(dry_run=False, expected_max_credits=500),
            synthesizer=_dummy_synth,
        )
    assert exc_qa.value.code == "qa_critic_failed"
    assert qa_container.db.get_disclosure_record("proj_disc_qa_fail") is None


async def test_live_run_blocks_unconfirmed_synthetic_project_via_r11_while_dry_run_warns(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_unconfirmed_synth",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            realistic_synthetic_visuals=False,
            studio_disclosure_confirmed=False,
        ),
    )
    runner = ModularPipelineRunner(container)

    # Dry-run passes with R11_SYNTHETIC_DISCLOSURE_GATE as WARN.
    dry_res = await runner.run(
        "proj_unconfirmed_synth",
        PipelineRunOptions(dry_run=True, job_id="job_r11_dry"),
    )
    assert dry_res.final_stage == JobStage.QA_PASS
    linter_issues = dry_res.render_bundle["qa"]["linter"]["issues"]
    r11_issues = [i for i in linter_issues if i["rule_id"] == "R11_SYNTHETIC_DISCLOSURE_GATE"]
    assert len(r11_issues) == 1
    assert r11_issues[0]["severity"] == "WARN"
    assert container.db.get_disclosure_record("proj_unconfirmed_synth") is None

    # Live run MUST block BEFORE any TTS spend!
    synth_called = False

    def _never_synth(block: AudioBlockSpec) -> dict[str, Any]:
        nonlocal synth_called
        synth_called = True
        return _dummy_synth(block)

    with pytest.raises(PipelineExecutionError) as exc_live:
        await runner.run(
            "proj_unconfirmed_synth",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_r11_live"),
            synthesizer=_never_synth,
        )
    assert exc_live.value.status_code == 422
    assert exc_live.value.code == "linter_failed"
    assert "R11_SYNTHETIC_DISCLOSURE_GATE" in str(exc_live.value)
    assert synth_called is False
    assert container.ledger.daily_spent_or_reserved() == 0
    assert container.db.get_disclosure_record("proj_unconfirmed_synth") is None


async def test_decomposed_runner_preserves_exact_hook_order(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_hook_order")
    seen_hooks: list[HookEvent] = []

    for ev in (
        HookEvent.BEFORE_SCRIPT_LOCK,
        HookEvent.BEFORE_TTS_SPEND,
        HookEvent.AFTER_AUDIO_COMMIT,
        HookEvent.BEFORE_COMPOSE_LAYERS,
        HookEvent.AFTER_COMPOSE_LAYERS,
        HookEvent.BEFORE_RENDER,
        HookEvent.AFTER_RENDER,
        HookEvent.BEFORE_EXPORT,
    ):
        def _make_handler(event: HookEvent) -> Any:
            def _handler(payload: dict[str, Any]) -> dict[str, Any]:
                seen_hooks.append(event)
                return payload

            return _handler

        container.hooks.subscribe(ev, f"spy_{ev.value}", _make_handler(ev), priority=10)

    runner = ModularPipelineRunner(container)
    res = await runner.run(
        "proj_hook_order",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_hooks_01"),
        synthesizer=_dummy_synth,
    )
    assert res.final_stage == JobStage.EXPORTED
    assert seen_hooks == [
        HookEvent.BEFORE_SCRIPT_LOCK,
        HookEvent.BEFORE_TTS_SPEND,
        HookEvent.AFTER_AUDIO_COMMIT,
        HookEvent.AFTER_AUDIO_COMMIT,
        HookEvent.BEFORE_COMPOSE_LAYERS,
        HookEvent.AFTER_COMPOSE_LAYERS,
        HookEvent.BEFORE_RENDER,
        HookEvent.AFTER_RENDER,
        HookEvent.BEFORE_EXPORT,
    ]
