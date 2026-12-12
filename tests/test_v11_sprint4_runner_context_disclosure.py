"""Sprint 4 Track B tests: unified context loader, decomposed runner, and live disclosure."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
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
    assert record["c2pa_applied"] == 0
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


async def test_get_project_readable_when_references_deleted_while_execution_routes_fail_fast(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        container: StudioContainer = app.state.container
        spec = _seed_project(
            container,
            project_id="proj_deleted_refs",
            brand_kit_id="bk_temp_01",
            ad_campaign_id="ad_temp_01",
            seed_brand_kit=True,
            seed_ad_campaign=True,
        )
        assert container.db.delete_brand_kit("bk_temp_01") is True
        assert container.db.delete_ad_campaign("ad_temp_01") is True

        # Direct container read with require_references=False succeeds for operator repair.
        loaded_spec, loaded_bk, loaded_ad = container.load_project_context(
            "proj_deleted_refs", require_references=False
        )
        assert loaded_spec.project_meta.id == "proj_deleted_refs"
        assert loaded_spec.project_meta.brand_kit_id == "bk_temp_01"
        assert loaded_bk is None
        assert loaded_ad is None

        # GET /api/v1/projects/{id} stays readable (200) even when refs were deleted.
        r_get = client.get("/api/v1/projects/proj_deleted_refs")
        assert r_get.status_code == 200
        assert r_get.json()["project"]["project_meta"]["brand_kit_id"] == "bk_temp_01"

        # Execution routes still fail-fast with 422.
        for endpoint in ("compose", "lint", "preflight", "export-plan"):
            r_exec = client.post(f"/api/v1/projects/proj_deleted_refs/{endpoint}")
            assert r_exec.status_code == 422
            assert "brand_kit_id" in r_exec.json()["detail"]

        runner = ModularPipelineRunner(container)
        with pytest.raises(PipelineExecutionError) as exc_run:
            await runner.run("proj_deleted_refs", PipelineRunOptions(dry_run=True))
        assert exc_run.value.status_code == 422
        assert exc_run.value.code == "missing_project_reference"

        # Operator repairs stored project by clearing deleted refs via PUT.
        repaired = spec.model_copy(
            update={
                "project_meta": spec.project_meta.model_copy(
                    update={"brand_kit_id": None, "ad_campaign_id": None}
                ),
                "disclosure": spec.disclosure.model_copy(
                    update={"has_paid_product_placement": False}
                ),
            }
        )
        r_put = client.put("/api/v1/projects/proj_deleted_refs", json=repaired.model_dump())
        assert r_put.status_code == 200
        assert client.post("/api/v1/projects/proj_deleted_refs/lint").status_code == 200


def test_whitespace_brand_kit_and_ad_campaign_ids_normalized_to_none(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        container: StudioContainer = app.state.container
        spec = _seed_project(container, project_id="proj_blank_refs")

        blank_payload = spec.model_dump()
        blank_payload["project_meta"]["brand_kit_id"] = "   \t "
        blank_payload["project_meta"]["ad_campaign_id"] = ""

        r_put = client.put("/api/v1/projects/proj_blank_refs", json=blank_payload)
        assert r_put.status_code == 200
        assert r_put.json()["project"]["project_meta"]["brand_kit_id"] is None
        assert r_put.json()["project"]["project_meta"]["ad_campaign_id"] is None

        row = container.db.get_project("proj_blank_refs")
        assert row is not None
        assert row["brand_kit_id"] is None
        assert row["ad_campaign_id"] is None
        assert client.post("/api/v1/projects/proj_blank_refs/lint").status_code == 200

        # Legacy DB row with whitespace refs directly in spec_json also normalizes on load.
        legacy_spec = spec.model_copy(
            update={
                "project_meta": spec.project_meta.model_copy(
                    update={
                        "id": "proj_legacy_blank",
                        "brand_kit_id": "   ",
                        "ad_campaign_id": "\t",
                    }
                )
            }
        )
        container.db.upsert_project(
            project_id="proj_legacy_blank",
            title=legacy_spec.project_meta.title,
            status=legacy_spec.project_meta.status.value,
            spec_json=legacy_spec.model_dump_json(),
            brand_kit_id="   ",
            ad_campaign_id="\t",
        )
        loaded_spec, bk, ad = container.load_project_context("proj_legacy_blank")
        assert loaded_spec.project_meta.brand_kit_id is None
        assert loaded_spec.project_meta.ad_campaign_id is None
        assert bk is None
        assert ad is None


async def test_compose_hooks_precede_alignment_in_events_and_run_even_if_alignment_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_compose_before_align")
    runner = ModularPipelineRunner(container)

    res = await runner.run(
        "proj_compose_before_align",
        PipelineRunOptions(dry_run=True, job_id="job_compose_align_order"),
    )
    event_names = [ev["event"] for ev in res.events]
    idx_before_compose = event_names.index("hook.before_compose_layers")
    idx_after_compose = event_names.index("hook.after_compose_layers")
    idx_aligned = event_names.index("aligned")
    idx_before_render = event_names.index("hook.before_render")
    assert idx_before_compose < idx_after_compose < idx_aligned < idx_before_render
    assert res.events[idx_before_compose]["stage"] == JobStage.MEDIA_READY.value
    assert res.events[idx_after_compose]["stage"] == JobStage.MEDIA_READY.value
    assert res.events[idx_aligned]["stage"] == JobStage.ALIGNED.value

    # Even if alignment raises, compose hooks MUST have already executed.
    compose_events_seen: list[HookEvent] = []
    for ev in (HookEvent.BEFORE_COMPOSE_LAYERS, HookEvent.AFTER_COMPOSE_LAYERS):
        def _make_spy(event: HookEvent) -> Any:
            def _spy(payload: dict[str, Any]) -> dict[str, Any]:
                compose_events_seen.append(event)
                return payload

            return _spy

        container.hooks.subscribe(ev, f"spy_fail_align_{ev.value}", _make_spy(ev), priority=10)

    def _boom_align(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("forced alignment failure")

    monkeypatch.setattr(runner, "_align_all_blocks", _boom_align)
    with pytest.raises(RuntimeError, match="forced alignment failure"):
        await runner.run(
            "proj_compose_before_align",
            PipelineRunOptions(dry_run=True, job_id="job_align_boom"),
        )
    assert compose_events_seen == [
        HookEvent.BEFORE_COMPOSE_LAYERS,
        HookEvent.AFTER_COMPOSE_LAYERS,
    ]


async def test_live_export_disclosure_and_finalize_commit_atomically_and_cancel_safely(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_atomic_rollback",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            studio_disclosure_confirmed=True,
        ),
    )

    # 1. Force second statement (job_steps) to fail via UNIQUE idempotency_key collision ->
    # disclosure_records MUST roll back atomically.
    container.db.upsert_job_step(
        job_id="other_job",
        step_key="finalize",
        stage=JobStage.EXPORTED.value,
        idempotency_key="shared_idem_collision",
        payload={"ok": True},
    )
    with pytest.raises(sqlite3.IntegrityError):
        container.db.finalize_live_export_with_disclosure(
            project_id="proj_atomic_rollback",
            youtube_contains_synthetic_media=True,
            c2pa_applied=False,
            eu_ai_act_art50=False,
            job_id="job_rollback_01",
            step_key="finalize",
            stage=JobStage.EXPORTED.value,
            idempotency_key="shared_idem_collision",
            payload={"dry_run": False},
        )
    assert container.db.get_disclosure_record("proj_atomic_rollback") is None
    assert container.db.get_job_steps("job_rollback_01") == []

    # 2. Cancel runner while atomic finalize waits on an external SQLite writer lock ->
    # disclosure record and finalize EXPORTED step MUST commit atomically together.
    _seed_project(
        container,
        project_id="proj_atomic_cancel",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            studio_disclosure_confirmed=True,
        ),
    )
    lock_acquired = threading.Event()
    release_lock = threading.Event()
    before_export_hit = asyncio.Event()

    def _hold_writer_lock() -> None:
        conn = sqlite3.connect(str(container.db.db_path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("BEGIN IMMEDIATE")
            lock_acquired.set()
            release_lock.wait(timeout=5.0)
            conn.execute("ROLLBACK")
        finally:
            conn.close()

    locker_thread: threading.Thread | None = None

    def _on_before_export(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal locker_thread
        locker_thread = threading.Thread(target=_hold_writer_lock, daemon=True)
        locker_thread.start()
        assert lock_acquired.wait(timeout=3.0)
        before_export_hit.set()
        return payload

    container.hooks.subscribe(
        HookEvent.BEFORE_EXPORT, "test_lock_before_finalize", _on_before_export, priority=10
    )

    runner = ModularPipelineRunner(container)
    run_task = asyncio.create_task(
        runner.run(
            "proj_atomic_cancel",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_atomic_cancel"),
            synthesizer=_dummy_synth,
        )
    )
    await asyncio.wait_for(before_export_hit.wait(), timeout=5.0)
    await asyncio.sleep(0.05)  # allow finalize_live_export_with_disclosure thread to block on lock
    run_task.cancel()
    await asyncio.sleep(0.05)
    release_lock.set()
    if locker_thread is not None:
        locker_thread.join(timeout=3.0)

    with pytest.raises(asyncio.CancelledError):
        await run_task

    disc = container.db.get_disclosure_record("proj_atomic_cancel")
    steps = {s["step_key"]: s for s in container.db.get_job_steps("job_atomic_cancel")}
    finalize_step = steps.get("finalize")
    # Disclosure and EXPORTED finalize step must be strictly consistent (both committed together).
    assert (disc is not None) == (
        finalize_step is not None and finalize_step["stage"] == JobStage.EXPORTED.value
    )
    assert disc is not None
    assert finalize_step is not None and finalize_step["stage"] == JobStage.EXPORTED.value


async def test_disclosure_upsert_and_live_rerun_preserve_external_video_id_and_submitted_at(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_preserve_yt_meta",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            studio_disclosure_confirmed=True,
            eu_ai_act_art50_enabled=True,
        ),
    )

    initial = container.db.upsert_disclosure_record(
        "proj_preserve_yt_meta",
        youtube_contains_synthetic_media=True,
        c2pa_applied=False,
        eu_ai_act_art50=False,
        external_video_id="yt_vid_abc123",
        submitted_at="2026-06-01T12:00:00+00:00",
    )
    assert initial["external_video_id"] == "yt_vid_abc123"
    assert initial["submitted_at"] == "2026-06-01T12:00:00+00:00"

    # Direct upsert with omitted/None external_video_id & submitted_at preserves existing values.
    updated = container.db.upsert_disclosure_record(
        "proj_preserve_yt_meta",
        youtube_contains_synthetic_media=True,
        c2pa_applied=False,
        eu_ai_act_art50=True,
    )
    assert updated["eu_ai_act_art50"] == 1
    assert updated["external_video_id"] == "yt_vid_abc123"
    assert updated["submitted_at"] == "2026-06-01T12:00:00+00:00"

    # Live pipeline rerun MUST NOT wipe YouTube submission metadata.
    runner = ModularPipelineRunner(container)
    res = await runner.run(
        "proj_preserve_yt_meta",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_preserve_meta"),
        synthesizer=_dummy_synth,
    )
    assert res.final_stage == JobStage.EXPORTED
    after_rerun = container.db.get_disclosure_record("proj_preserve_yt_meta")
    assert after_rerun is not None
    assert after_rerun["external_video_id"] == "yt_vid_abc123"
    assert after_rerun["submitted_at"] == "2026-06-01T12:00:00+00:00"

    # Explicit non-None values still update them.
    replaced = container.db.upsert_disclosure_record(
        "proj_preserve_yt_meta",
        youtube_contains_synthetic_media=True,
        external_video_id="yt_vid_xyz999",
        submitted_at="2026-06-02T15:30:00+00:00",
    )
    assert replaced["external_video_id"] == "yt_vid_xyz999"
    assert replaced["submitted_at"] == "2026-06-02T15:30:00+00:00"


async def test_c2pa_applied_recorded_only_when_export_manifest_confirms_embedding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_c2pa_truthful",
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            c2pa_explicit_opt_in=True,
        ),
    )
    runner = ModularPipelineRunner(container)

    # Default export adapter only emits inject_c2pa instruction -> c2pa_applied MUST be 0.
    res_plan_only = await runner.run(
        "proj_c2pa_truthful",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_c2pa_plan"),
        synthesizer=_dummy_synth,
    )
    assert res_plan_only.export_manifest["c2pa_policy"]["inject_c2pa"] is True
    rec_plan = container.db.get_disclosure_record("proj_c2pa_truthful")
    assert rec_plan is not None
    assert rec_plan["c2pa_applied"] == 0

    # When actual C2PA embedding confirms success via export_manifest["c2pa_applied"]=True -> 1.
    from persiancraft.core.domain import PluginKind

    export_plugin: Any = container.registry.resolve(PluginKind.EXPORT)
    orig_build = export_plugin.build_export_manifest

    def _build_with_embedded_c2pa(*args: Any, **kwargs: Any) -> dict[str, Any]:
        manifest = dict(orig_build(*args, **kwargs))
        manifest["c2pa_applied"] = True
        return manifest

    monkeypatch.setattr(export_plugin, "build_export_manifest", _build_with_embedded_c2pa)
    res_embedded = await runner.run(
        "proj_c2pa_truthful",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_c2pa_embedded"),
        synthesizer=_dummy_synth,
    )
    assert res_embedded.final_stage == JobStage.EXPORTED
    rec_embedded = container.db.get_disclosure_record("proj_c2pa_truthful")
    assert rec_embedded is not None
    assert rec_embedded["c2pa_applied"] == 1
