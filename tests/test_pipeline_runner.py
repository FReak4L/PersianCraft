"""Comprehensive tests for ModularPipelineRunner and live SSE Jobs API router."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import anyio
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from persiancraft.api.app import create_app
from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import (
    AdCampaignSpec,
    AudioBlockSpec,
    BrandKitSpec,
    JobStage,
    OverlayLayerSpec,
    OverlayLayerType,
    PluginKind,
    ProjectSpecV1,
)
from persiancraft.core.hooks import HookEvent
from persiancraft.core.ledger import KillSwitchActiveError
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import (
    clear_runtime_secrets,
    hash_password,
    register_runtime_secret,
)
from persiancraft.core.settings import Settings
from persiancraft.pipeline import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(
    tmp_path: Path,
    *,
    min_free_disk_gib: float = 0.01,
    min_free_ram_mib: int = 1,
    birefnet_min_free_ram_gib: float = 0.01,
) -> Settings:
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
        min_free_disk_gib=min_free_disk_gib,
        min_free_ram_mib=min_free_ram_mib,
        birefnet_min_free_ram_gib=birefnet_min_free_ram_gib,
    )


def _seed_studio_project(
    container: StudioContainer,
    *,
    project_id: str = "proj_pipe_001",
    paid_declared: bool = True,
    bad_display_text: str | None = None,
    tts_suffix: str = "",
    voice_provider: str = "elevenlabs_rest",
    extra_beat_fields: dict[str, Any] | None = None,
    extensions: dict[str, Any] | None = None,
) -> ProjectSpecV1:
    brand_kit = BrandKitSpec(
        id="ch_tech_fa",
        name="کانال تک فارسی",
        default_lang="fa",
        watermark_layer=OverlayLayerSpec(
            id="channel_logo_wm",
            layer_type=OverlayLayerType.WATERMARK,
            margin_x=70,
            margin_y=260,
            opacity=0.8,
            asset_ref="vault/logo.png",
            props={"label": "PersianCraft"},
        ),
    )
    container.db.upsert_brand_kit(brand_kit.id, brand_kit.name, brand_kit.model_dump_json())

    campaign = AdCampaignSpec(
        id="camp_cloud_q4",
        name="اسپانسر کلود",
        sponsor_name="AcmeCloud",
        enabled=True,
        placement="lower_third",
        cta_text="کد تخفیف ۵۰٪ در توضیحات",
        promo_code="SHORT50",
        audio_duck_db=-8.0,
        sets_paid_product_placement=True,
    )
    container.db.upsert_ad_campaign(
        campaign.id,
        campaign.name,
        campaign.sponsor_name,
        campaign.enabled,
        campaign.model_dump_json(),
    )

    beat1: dict[str, Any] = {
        "id": "b1",
        "index": 1,
        "is_hook": False,
        "display_text": "هر بلوک صوتی یک بار ساخته و کش می‌شود.",
        "tts_text": f"هر بلوک صوتی یک بار ساخته و کش می‌شود.{tts_suffix}",
        "target_duration_ms": 2800,
        "visual_mode": "vector_motion",
    }
    if extra_beat_fields:
        beat1.update(extra_beat_fields)

    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": project_id,
                "title": "معماری ماژولار رندر ۶۰ فریم",
                "lang": "fa",
                "brand_kit_id": brand_kit.id,
                "ad_campaign_id": campaign.id,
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
                    "display_text": bad_display_text or "چرا معماری ماژولار رم را نجات می‌دهد؟",
                    "tts_text": f"[excited] چرا معماری ماژولار رم را نجات می‌دهد؟{tts_suffix}",
                    "target_duration_ms": 2600,
                    "visual_mode": "vector_motion",
                },
                beat1,
            ],
            "audio_config": {
                "voice_provider": voice_provider,
                "voice_id": "inf_persian_clone_01",
                "model_id": "eleven_v4_turbo",
                "bgm_id": "ambient_tech_01",
            },
            "disclosure": {
                "voice_provenance": "own_clone",
                "realistic_synthetic_visuals": False,
                "has_paid_product_placement": paid_declared,
            },
            "extensions": extensions or {},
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


async def test_full_9_contract_dry_run_pipeline(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_studio_project(container)
    runner = ModularPipelineRunner(container)

    result = await runner.run(
        "proj_pipe_001",
        PipelineRunOptions(
            dry_run=True,
            job_id="job_dry_001",
            include_clean_plate=True,
            include_hook_ab=True,
        ),
    )

    assert result.job_id == "job_dry_001"
    assert result.project_id == "proj_pipe_001"
    assert result.dry_run is True
    assert result.final_stage == JobStage.QA_PASS
    assert result.qa_passed is True
    assert result.blocks_total == 2
    assert result.blocks_cached == 0
    assert result.blocks_synthesized == 0
    assert result.credits_estimated > 0
    assert result.credits_spent == 0
    assert container.ledger.daily_spent_or_reserved() == 0

    # Composition graph includes BrandKit watermark, AdCampaign sponsor banner, and RTL captions.
    layer_types = {layer.layer_type for layer in result.composition_graph.layers}
    assert {
        OverlayLayerType.WATERMARK,
        OverlayLayerType.SPONSOR_BANNER,
        OverlayLayerType.RTL_CAPTIONS,
    }.issubset(layer_types)
    assert result.composition_graph.auto_paid_placement_triggered is True

    # Render bundle wires all 9 plugin contracts and produces valid shell=False FFmpeg args.
    bundle = result.render_bundle
    assert bundle["canvas"]["width"] == 1080
    assert bundle["canvas"]["height"] == 1920
    assert bundle["canvas"]["fps"] == 60
    assert bundle["composition_graph"]["width"] == 1080
    assert bundle["timeline"] == bundle["word_timeline"]
    assert bundle["audio_path"] == bundle["output_paths"]["audio_master"]
    assert "vault/logo.png" in bundle["assets"]
    assert len(bundle["overlay_descriptors"]) == len(result.composition_graph.layers)
    assert len(bundle["audio_master_filtergraph"]) >= 5
    assert bundle["output_paths"]["clean_plate_mp4"] is not None
    assert bundle["hook_ab_plan"] is not None
    assert set(bundle["plugins"].keys()) == {
        "director",
        "voice",
        "aligner",
        "media",
        "overlay",
        "audio_master",
        "render",
        "qa_critic",
        "export",
    }

    ffmpeg_args: list[str] = bundle["ffmpeg_args"]
    assert isinstance(ffmpeg_args, list)
    assert "-use_editlist" not in ffmpeg_args
    assert "-use_editlist 0" not in " ".join(ffmpeg_args)
    ca_idx = ffmpeg_args.index("-c:a")
    assert ffmpeg_args[ca_idx + 1] == "copy"

    # Export manifest enforces private YT Shorts + paid placement flag.
    yt = result.export_manifest["youtube_shorts"]
    assert yt["privacyStatus"] == "private"
    assert yt["hasPaidProductPlacement"] is True

    # SQLite WAL persisted job steps.
    steps = container.db.get_job_steps("job_dry_001")
    step_keys = {s["step_key"] for s in steps}
    expected_steps = {
        "script_lock",
        "audio_block_0",
        "audio_block_1",
        "align",
        "render",
        "finalize",
    }
    assert expected_steps.issubset(step_keys)


async def test_dynamic_hookbus_before_compose_injects_qr_promo_overlay(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_studio_project(container)
    runner = ModularPipelineRunner(container)

    def _inject_qr_extension(payload: dict[str, Any]) -> dict[str, Any]:
        extras = list(payload.get("extra_overlays", []))
        extras.append(
            {
                "id": "hook_injected_qr_promo",
                "layer_type": "qr_promo",
                "anchor": "top_right",
                "margin_x": 200,
                "margin_y": 260,
                "z_index": 82,
                "opacity": 0.95,
                "safe_zone_policy": "strict",
                "props": {
                    "qr_target_url": "https://example.com/promo",
                    "caption": "اسکن کن",
                },
            }
        )
        return {**payload, "extra_overlays": extras}

    container.hooks.subscribe(
        HookEvent.BEFORE_COMPOSE_LAYERS,
        "ext_dynamic_qr_injector",
        _inject_qr_extension,
        priority=20,
    )

    result = await runner.run("proj_pipe_001", PipelineRunOptions(dry_run=True))

    injected_layers = [
        layer
        for layer in result.composition_graph.layers
        if layer.id == "hook_injected_qr_promo"
    ]
    assert len(injected_layers) == 1
    assert injected_layers[0].layer_type == OverlayLayerType.QR_PROMO
    assert injected_layers[0].safe_zone_ok is True

    # Verify overlay render descriptor was also generated for the dynamically injected QR layer.
    desc_ids = {d["layer_id"] for d in result.render_bundle["overlay_descriptors"]}
    assert "hook_injected_qr_promo" in desc_ids


async def test_live_mode_2phase_credits_cas_and_zero_credit_rerun_and_crash_resume(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_studio_project(container)
    runner = ModularPipelineRunner(container)

    synth_calls: list[int] = []

    async def _mock_synth(block: AudioBlockSpec) -> dict[str, Any]:
        synth_calls.append(block.block_index)
        chars = list("چرا معماری") if block.block_index == 0 else list("هر بلوک")
        starts = [round(i * 0.1, 2) for i in range(len(chars))]
        ends = [round((i + 1) * 0.1, 2) for i in range(len(chars))]
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": chars,
                "character_start_times_seconds": starts,
                "character_end_times_seconds": ends,
            },
            "ext": "flac",
        }

    # 1st live run: synthesizes both blocks, commits credits & writes CAS atomically.
    first = await runner.run(
        "proj_pipe_001",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_live_1"),
        synthesizer=_mock_synth,
    )
    assert first.final_stage == JobStage.EXPORTED
    assert first.blocks_total == 2
    assert first.blocks_cached == 0
    assert first.blocks_synthesized == 2
    assert first.credits_spent > 0
    assert first.credits_spent == first.credits_estimated
    assert sorted(synth_calls) == [0, 1]
    assert container.ledger.daily_spent_or_reserved() == first.credits_spent

    # Multi-block alignment includes BOTH Block 0 (Hook) AND Block 1 (Body) words with offset!
    words = first.render_bundle["word_timeline"]["words"]
    word_texts = [w["word"] for w in words]
    assert "چرا" in word_texts
    assert "هر" in word_texts
    assert "بلوک" in word_texts
    hook_end_max = max(w["end_ms"] for w in words if w["beat_id"] == "b0")
    body_start_min = min(w["start_ms"] for w in words if w["beat_id"] == "b1")
    assert body_start_min >= hook_end_max

    # Verify atomic CAS storage (non-blocking anyio.Path) & job_steps persistence.
    for artifact in first.render_bundle["audio_blocks"]:
        assert container.cas.has(artifact["cache_key"]) is True
        assert await anyio.Path(artifact["audio_path"]).is_file()
    first_steps = {s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_live_1")}
    assert first_steps["audio_block_0"] == JobStage.CAS_COMMITTED.value
    assert first_steps["audio_block_1"] == JobStage.CAS_COMMITTED.value

    # 2nd live run with expected_max_credits=0: 100% CAS hit -> burns 0 credits!
    synth_calls.clear()
    second = await runner.run(
        "proj_pipe_001",
        PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_live_2"),
        synthesizer=_mock_synth,
    )
    assert second.final_stage == JobStage.EXPORTED
    assert second.blocks_total == 2
    assert second.blocks_cached == 2
    assert second.blocks_synthesized == 0
    assert second.credits_estimated == 0
    assert second.credits_spent == 0
    assert synth_calls == []
    assert container.ledger.daily_spent_or_reserved() == first.credits_spent

    second_steps = {s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_live_2")}
    assert second_steps["audio_block_0"] == JobStage.CAS_HIT.value
    assert second_steps["audio_block_1"] == JobStage.CAS_HIT.value

    # Mid-job crash-resume on a fresh project with uncached tts_text:
    # fail block 1 -> release reservation -> resume skips block 0 via CAS.
    _seed_studio_project(
        container,
        project_id="proj_resume_002",
        tts_suffix=" نسخه تازه برای تست بازیابی",
    )
    fail_once = {"failed": False}
    resume_calls: list[int] = []

    def _flaky_synth(block: AudioBlockSpec) -> bytes:
        resume_calls.append(block.block_index)
        if block.block_index == 1 and not fail_once["failed"]:
            fail_once["failed"] = True
            raise RuntimeError("transient upstream 503")
        return b"fLaC\x00\x00\x00\x22" + f"resume-{block.block_index}".encode()

    spent_before_crash = container.ledger.daily_spent_or_reserved()
    with pytest.raises(PipelineExecutionError, match="transient upstream 503"):
        await runner.run(
            "proj_resume_002",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=500,
                job_id="job_crash_1",
                stitch_prosody=True,
            ),
            synthesizer=_flaky_synth,
        )

    # Block 0 was committed, block 1 reservation was released cleanly.
    crash_steps = {s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_crash_1")}
    assert crash_steps["audio_block_0"] == JobStage.CAS_COMMITTED.value
    assert crash_steps["audio_block_1"] == JobStage.FAILED.value
    spent_after_crash = container.ledger.daily_spent_or_reserved()
    assert spent_after_crash > spent_before_crash

    # Resume same job_id: block 0 is CAS_HIT (0 credits), only block 1 is synthesized.
    resume_calls.clear()
    resumed = await runner.run(
        "proj_resume_002",
        PipelineRunOptions(
            dry_run=False,
            expected_max_credits=500,
            job_id="job_crash_1",
            stitch_prosody=True,
        ),
        synthesizer=_flaky_synth,
    )
    assert resumed.final_stage == JobStage.EXPORTED
    assert resumed.blocks_cached == 1
    assert resumed.blocks_synthesized == 1
    assert resume_calls == [1]


async def test_guards_reject_budget_overflow_kill_switch_and_linter_errors_with_zero_spend(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_studio_project(container, project_id="proj_guard_ok")
    _seed_studio_project(
        container,
        project_id="proj_guard_bad_lint",
        bad_display_text="[excited] متن دارای تگ صوتی و حروف عربي ك",
    )
    runner = ModularPipelineRunner(container)

    synth_invoked = False

    def _never_called_synth(block: AudioBlockSpec) -> bytes:
        nonlocal synth_invoked
        synth_invoked = True
        return b"fLaC" + block.cache_key.encode()

    # 1. Linter failure blocks BEFORE any credits or synthesizer calls.
    with pytest.raises(PipelineExecutionError) as exc_lint:
        await runner.run(
            "proj_guard_bad_lint",
            PipelineRunOptions(dry_run=False, expected_max_credits=9999, job_id="job_bad_lint"),
            synthesizer=_never_called_synth,
        )
    assert "R05_CAPTION_AUDIO_TAGS" in str(exc_lint.value)
    assert "R04_ARABIC_CODEPOINTS" in str(exc_lint.value)
    assert synth_invoked is False
    assert container.ledger.daily_spent_or_reserved() == 0
    bad_steps = {s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_bad_lint")}
    assert bad_steps["script_lock"] == JobStage.FAILED.value

    # 2. Zero Autonomous Spend Guard blocks expected_max_credits overflow.
    with pytest.raises(PipelineExecutionError, match="expected_max_credits"):
        await runner.run(
            "proj_guard_ok",
            PipelineRunOptions(dry_run=False, expected_max_credits=1, job_id="job_budget_fail"),
            synthesizer=_never_called_synth,
        )
    assert synth_invoked is False
    assert container.ledger.daily_spent_or_reserved() == 0

    # 3. Synthesis kill-switch blocks live cloud reservation.
    container.ledger.set_kill_switch(True)
    with pytest.raises(KillSwitchActiveError):
        await runner.run(
            "proj_guard_ok",
            PipelineRunOptions(dry_run=False, expected_max_credits=9999, job_id="job_ks_fail"),
            synthesizer=_never_called_synth,
        )
    assert synth_invoked is False
    assert container.ledger.daily_spent_or_reserved() == 0


def test_sse_events_and_jobs_router_redact_sentinel_secrets(tmp_path: Path) -> None:
    sentinel_runtime = "SENTINEL_" + "RUNTIME_" + "991188"
    sentinel_api_key = "sk_" + "live_" + "SENTINEL_ELEVEN_KEY_7733"
    register_runtime_secret(sentinel_runtime)

    try:
        app = create_app(_make_settings(tmp_path))

        with TestClient(app) as client:
            container: StudioContainer = app.state.container
            _seed_studio_project(container, project_id="proj_sse_001")
            _seed_studio_project(
                container,
                project_id="proj_sse_bad",
                bad_display_text="[whisper] نشت تگ در کپشن",
            )

            # Hook injects sentinel secrets into payload to prove redaction works end-to-end.
            def _leaky_hook(payload: dict[str, Any]) -> dict[str, Any]:
                return {
                    **payload,
                    "debug_runtime": f"leaked={sentinel_runtime}",
                    "debug_header": f"xi-api-key: {sentinel_api_key}",
                    "debug_bearer": "Authorization: Bearer super_secret_jwt_token_xyz",
                }

            container.hooks.subscribe(
                HookEvent.BEFORE_SCRIPT_LOCK,
                "test_secret_injector",
                _leaky_hook,
                priority=10,
            )

            # 1. Execute pipeline via POST /api/v1/jobs/projects/{project_id}/run.
            run_resp = client.post(
                "/api/v1/jobs/projects/proj_sse_001/run",
                json={"dry_run": True, "job_id": "job_sse_001"},
            )
            assert run_resp.status_code == 200
            run_body = run_resp.json()
            assert run_body["job_id"] == "job_sse_001"
            assert run_body["final_stage"] == "QA_PASS"

            serialized_events = json.dumps(run_body["events"], ensure_ascii=False)
            assert sentinel_runtime not in serialized_events
            assert sentinel_api_key not in serialized_events
            assert "super_secret_jwt_token_xyz" not in serialized_events
            assert "[REDACTED]" in serialized_events

            # 2. Stream SSE frames via GET /api/v1/jobs/{job_id}/events.
            sse_resp = client.get("/api/v1/jobs/job_sse_001/events")
            assert sse_resp.status_code == 200
            assert sse_resp.headers["content-type"].startswith("text/event-stream")
            sse_body = sse_resp.text
            assert "data: " in sse_body
            assert "event: pipeline_completed" in sse_body
            assert sentinel_runtime not in sse_body
            assert sentinel_api_key not in sse_body
            assert "super_secret_jwt_token_xyz" not in sse_body
            assert "[REDACTED]" in sse_body

            # 3. Inspect persisted SQLite WAL job_steps via GET /api/v1/jobs/{job_id}/steps.
            steps_resp = client.get("/api/v1/jobs/job_sse_001/steps")
            assert steps_resp.status_code == 200
            steps_json = steps_resp.json()
            assert steps_json["job_id"] == "job_sse_001"
            assert steps_json["count"] >= 5
            assert sentinel_runtime not in steps_resp.text
            assert sentinel_api_key not in steps_resp.text

            # 4. Verify router error mapping (422 for linter fail, 409 for budget/kill-switch).
            lint_err = client.post(
                "/api/v1/jobs/projects/proj_sse_bad/run",
                json={"dry_run": True},
            )
            assert lint_err.status_code == 422
            assert "R05_CAPTION_AUDIO_TAGS" in lint_err.json()["detail"]
            assert lint_err.json()["error"]["code"] == "linter_failed"
            assert "project_lint" in lint_err.json()["error"]["details"]["hint"]

            budget_err = client.post(
                "/api/v1/jobs/projects/proj_sse_001/run",
                json={"dry_run": False, "expected_max_credits": 1},
            )
            assert budget_err.status_code == 409
            assert "expected_max_credits" in budget_err.json()["detail"]
            budget_error = budget_err.json()["error"]
            assert budget_error["code"] == "expected_max_credits_exceeded"
            estimated = budget_error["details"]["credits_estimated"]
            assert f"expected_max_credits={estimated}" in budget_error["details"]["hint"]

            container.ledger.set_kill_switch(True)
            ks_err = client.post(
                "/api/v1/jobs/projects/proj_sse_001/run",
                json={"dry_run": False, "expected_max_credits": 5000},
            )
            assert ks_err.status_code == 409
            assert ks_err.json()["error"]["code"] in {"kill_switch_active", "preflight_rejected"}
    finally:
        clear_runtime_secrets()


def test_job_id_traversal_rejected_with_422(tmp_path: Path) -> None:
    for bad_job_id in ("../escape", "nested/path", "job..bad", "", "a" * 65, "job id"):
        with pytest.raises(ValidationError):
            PipelineRunOptions(job_id=bad_job_id)

    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        _seed_studio_project(app.state.container, project_id="proj_trav_001")
        resp = client.post(
            "/api/v1/jobs/projects/proj_trav_001/run",
            json={"dry_run": True, "job_id": "../../etc/passwd"},
        )
        assert resp.status_code == 422


def test_render_bundle_passes_cdp_pipe_dry_run_exit_zero(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_studio_project(container, project_id="proj_cdp_001")
    runner = ModularPipelineRunner(container)

    result = asyncio.run(
        runner.run("proj_cdp_001", PipelineRunOptions(dry_run=True, job_id="job_cdp_001"))
    )
    bundle_path = tmp_path / "render_bundle.json"
    bundle_path.write_text(
        json.dumps(result.render_bundle, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    output_mp4 = tmp_path / "out.mp4"

    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary is required for cdp_pipe.mjs --dry-run"
    proc = subprocess.run(  # noqa: S603
        [
            node_bin,
            str(_REPO_ROOT / "renderer" / "engine" / "cdp_pipe.mjs"),
            "--bundle",
            str(bundle_path),
            "--output",
            str(output_mp4),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"cdp_pipe.mjs --dry-run failed: {proc.stderr}"
    report = json.loads(proc.stdout)
    assert report["dry_run"] is True
    assert report["width"] == 1080
    assert report["height"] == 1920
    assert report["fps"] == 60
    assert report["frame_count"] > 0


async def test_concurrent_runs_dedup_cas_and_no_false_cas_hit_after_gc(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_studio_project(container, project_id="proj_conc_001")
    runner = ModularPipelineRunner(container)

    call_count = 0

    async def _slow_synth(block: AudioBlockSpec) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        await asyncio.sleep(0.05)
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"conc-{block.block_index}".encode(),
            "alignment": {
                "characters": ["ت", "س", "ت"],
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    r1, r2 = await asyncio.gather(
        runner.run(
            "proj_conc_001",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_conc_1"),
            synthesizer=_slow_synth,
        ),
        runner.run(
            "proj_conc_001",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_conc_2"),
            synthesizer=_slow_synth,
        ),
    )
    # 2 blocks total; concurrent run must synthesize each unique block only ONCE!
    assert call_count == 2
    assert r1.blocks_synthesized + r2.blocks_synthesized == 2
    assert r1.blocks_cached + r2.blocks_cached == 2

    # Remove block 0 audio file from CAS (simulate GC) -> re-running same job_id must NOT false-hit!
    block0_path = anyio.Path(r1.render_bundle["audio_blocks"][0]["audio_path"])
    await block0_path.unlink()
    r3 = await runner.run(
        "proj_conc_001",
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_conc_1"),
        synthesizer=_slow_synth,
    )
    assert r3.blocks_synthesized == 1
    assert r3.blocks_cached == 1
    assert call_count == 3


async def test_strict_voice_provider_media_fail_qa_fail_governor_503_and_event_lru(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))

    # 1. Strict voice provider resolution rejects unknown provider (no silent fallback!).
    _seed_studio_project(
        container,
        project_id="proj_bad_voice",
        voice_provider="nonexistent_voice_plugin",
    )
    runner = ModularPipelineRunner(container, max_jobs=3)
    with pytest.raises(PluginNotFoundError):
        await runner.run("proj_bad_voice", PipelineRunOptions(dry_run=True))

    # 2. Voice provider without live synthesize fails BEFORE reserving credits!
    from persiancraft.core.plugins import PluginManifest

    class _NoSynthVoicePlugin:
        manifest = PluginManifest(
            id="stub_no_synth_voice",
            kind=PluginKind.VOICE,
            name="Stub Voice Without Synthesize",
            version="0.1.0",
            priority=99,
        )

    container.registry.register(_NoSynthVoicePlugin(), replace=True)
    _seed_studio_project(
        container,
        project_id="proj_no_synth",
        voice_provider="stub_no_synth_voice",
    )
    with pytest.raises(PipelineExecutionError) as exc_ns:
        await runner.run(
            "proj_no_synth",
            PipelineRunOptions(dry_run=False, expected_max_credits=500),
        )
    assert exc_ns.value.code == "voice_synthesis_unavailable"
    assert container.ledger.daily_spent_or_reserved() == 0

    # 3. Invalid media asset fails fast with 422.
    _seed_studio_project(
        container,
        project_id="proj_bad_media",
        extra_beat_fields={"asset_refs": ["vault/forbidden.exe"]},
    )
    with pytest.raises(PipelineExecutionError) as exc_media:
        await runner.run("proj_bad_media", PipelineRunOptions(dry_run=True))
    assert exc_media.value.status_code == 422
    assert exc_media.value.code == "media_validation_failed"

    # 4. QA critic failure sets final_stage=FAILED on dry_run and raises 422 on live run.
    qa_container = build_container(_make_settings(tmp_path / "qa_fail"))
    _seed_studio_project(qa_container, project_id="proj_qa_fail")

    def _inject_unsafe_overlay(payload: dict[str, Any]) -> dict[str, Any]:
        extras = list(payload.get("extra_overlays", []))
        extras.append(
            {
                "id": "hook_unsafe_strict_banner",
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
        "test_unsafe_overlay_injector",
        _inject_unsafe_overlay,
        priority=10,
    )
    qa_runner = ModularPipelineRunner(qa_container)
    qa_dry = await qa_runner.run(
        "proj_qa_fail", PipelineRunOptions(dry_run=True, job_id="job_qa_dry")
    )
    assert qa_dry.qa_passed is False
    assert qa_dry.final_stage == JobStage.FAILED

    with pytest.raises(PipelineExecutionError) as exc_qa:
        await qa_runner.run(
            "proj_qa_fail",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_qa_live"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"qa-{b.block_index}".encode(),
        )
    assert exc_qa.value.status_code == 422
    assert exc_qa.value.code == "qa_critic_failed"

    # 5. LRU cap on _job_events keeps at most max_jobs=3 entries.
    _seed_studio_project(container, project_id="proj_lru_ok")
    for idx in range(5):
        await runner.run(
            "proj_lru_ok",
            PipelineRunOptions(dry_run=True, job_id=f"job_lru_{idx}"),
        )
    assert len(runner._job_events) <= 3
    assert runner.get_job_events("job_lru_0") == []
    assert len(runner.get_job_events("job_lru_4")) > 0

    # 6. ResourceGovernor InsufficientResourcesError maps to PipelineExecutionError(503).
    tight_container = build_container(
        _make_settings(tmp_path / "tight", min_free_disk_gib=999_999.0)
    )
    _seed_studio_project(tight_container, project_id="proj_tight_disk")
    tight_runner = ModularPipelineRunner(tight_container)
    with pytest.raises(PipelineExecutionError) as exc_res:
        await tight_runner.run(
            "proj_tight_disk",
            PipelineRunOptions(dry_run=False, expected_max_credits=500),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"tight-{b.block_index}".encode(),
        )
    assert exc_res.value.status_code == 503
    assert exc_res.value.code == "insufficient_resources"
    # Verify disable + strict resolution on voice plugin also raises PluginNotFoundError
    tight_container.registry.configure("elevenlabs_rest", enabled=False)
    with pytest.raises(PluginNotFoundError):
        tight_container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)


def test_media_provider_without_validate_asset_fails_closed(tmp_path: Path) -> None:
    from persiancraft.core.plugins import PluginManifest

    container = build_container(_make_settings(tmp_path / "broken_media"))
    spec = _seed_studio_project(container, project_id="proj_broken_media")

    class _BrokenMediaProvider:
        manifest = PluginManifest(
            id="user_upload",
            name="Broken Media Provider",
            kind=PluginKind.MEDIA,
            version="0.1.0",
            priority=1,
        )

    container.registry.register(_BrokenMediaProvider(), replace=True)
    spec.beats[0].visual_mode = "user_upload"
    spec.beats[0].asset_refs = ["assets/uploads/sample.png"]

    runner = ModularPipelineRunner(container)
    used_ids, validations = runner._validate_media_assets(spec)
    assert "user_upload" in used_ids
    assert len(validations) == 1
    assert validations[0]["valid"] is False
    assert validations[0]["reason"] == "media_provider_missing_validate_asset"


async def test_runner_zero_credit_history_crash_recovery_after_cas_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Post-bill CAS failure persists history_item_id and recovers at 0 credits on retry."""
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_studio_project(container, project_id="proj_hist_rec")
        runner = ModularPipelineRunner(container)

        orig_put = container.cas.put_atomic
        fail_once = {"done": False}

        def _fail_block0_cas_once(*args: Any, **kwargs: Any) -> dict[str, Any]:
            if not fail_once["done"]:
                fail_once["done"] = True
                raise OSError("simulated disk write failure after cloud bill")
            return orig_put(*args, **kwargs)

        monkeypatch.setattr(container.cas, "put_atomic", _fail_block0_cas_once)

        synth_calls: list[int] = []

        async def _synth_returns_history_id(block: AudioBlockSpec) -> dict[str, Any]:
            synth_calls.append(block.block_index)
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22paid_audio",
                "alignment": {
                    "characters": list("چرا"),
                    "character_start_times_seconds": [0.0, 0.1, 0.2],
                    "character_end_times_seconds": [0.1, 0.2, 0.3],
                },
                "request_id": f"req_crash_{block.block_index}",
                "history_item_id": f"hist_crash_{block.block_index}",
                "output_format": "pcm_24000",
                "ext": "flac",
            }

        with pytest.raises(PipelineExecutionError, match="simulated disk write failure"):
            await runner.run(
                "proj_hist_rec",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=500,
                    job_id="job_rec_1",
                    stitch_prosody=True,
                ),
                synthesizer=_synth_returns_history_id,
            )

        # Persisted job_steps captured history_item_id before CAS failure.
        steps = {s["step_key"]: s for s in container.db.get_job_steps("job_rec_1")}
        b0_payload = json.loads(steps["audio_block_0"]["payload_json"])
        assert b0_payload["history_item_id"] == "hist_crash_0"
        assert b0_payload["request_id"] == "req_crash_0"
        assert b0_payload["output_format"] == "pcm_24000"
        assert container.cas.has(b0_payload["cache_key"]) is False

        # Restore CAS, attach mock recover_history_audio, and retry with expected_max_credits=0.
        monkeypatch.setattr(container.cas, "put_atomic", orig_put)
        recovered_ids: list[list[str]] = []
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)

        async def _mock_recover(ids: list[str], **_kwargs: Any) -> dict[str, Any]:
            recovered_ids.append(list(ids))
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22recovered_zero_credit",
                "content_type": "audio/flac",
                "credits_spent": 0,
                "recovered_ids": list(ids),
            }

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _mock_recover)

        spent_before_retry = container.ledger.daily_spent_or_reserved()
        synth_calls.clear()

        async def _synth_block1_only(block: AudioBlockSpec) -> dict[str, Any]:
            synth_calls.append(block.block_index)
            assert block.block_index != 0, "Block 0 must recover at 0 credits, not re-synthesize!"
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22b1_ok",
                "alignment": {
                    "characters": list("هر"),
                    "character_start_times_seconds": [0.0, 0.1],
                    "character_end_times_seconds": [0.1, 0.2],
                },
                "request_id": "req_b1_fresh",
                "ext": "flac",
            }

        resumed = await runner.run(
            "proj_hist_rec",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=500,
                job_id="job_rec_2",
                stitch_prosody=True,
            ),
            synthesizer=_synth_block1_only,
        )
        assert resumed.final_stage == JobStage.EXPORTED
        assert recovered_ids == [["hist_crash_0"]]
        assert synth_calls == [1]
        assert resumed.render_bundle["audio_blocks"][0]["recovered_from_history"] is True
        assert resumed.render_bundle["audio_blocks"][0]["credits_spent"] == 0
        assert container.cas.has(b0_payload["cache_key"]) is True
        # Only Block 1 incurred new credits; Block 0 burned 0 additional credits.
        assert (
            container.ledger.daily_spent_or_reserved()
            == spent_before_retry + resumed.render_bundle["audio_blocks"][1]["credits_spent"]
        )
    finally:
        await container.aclose()


async def test_runner_sanitized_credit_reservation_and_dry_run_tiny_ava_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """REST path reserves sanitized credits; custom synth preserves unsanitized identity."""
    import base64

    import httpx

    container = build_container(_make_settings(tmp_path))
    try:
        spec = _seed_studio_project(container, project_id="proj_san_credits")
        # Inject >2 inline [audio tags] so 3rd/4th tags are stripped before credit reservation.
        noisy_tts = "[excited] [whispers] [laughs] [sigh] سلام دنیا"
        clean_spec = spec.model_copy(
            update={
                "beats": [
                    spec.beats[0].model_copy(update={"tts_text": noisy_tts}),
                    spec.beats[1],
                ]
            }
        )
        container.db.upsert_project(
            project_id=clean_spec.project_meta.id,
            title=clean_spec.project_meta.title,
            status=clean_spec.project_meta.status.value,
            spec_json=clean_spec.model_dump_json(),
            brand_kit_id=clean_spec.project_meta.brand_kit_id,
            ad_campaign_id=clean_spec.project_meta.ad_campaign_id,
        )
        runner = ModularPipelineRunner(container)

        # 1. Dry-run wires TinyAvaPreviewProvider at 0 credits with valid WordTimelineV1.
        dry_res = await runner.run(
            "proj_san_credits",
            PipelineRunOptions(dry_run=True, job_id="job_tiny_dry"),
        )
        assert dry_res.credits_spent == 0
        assert dry_res.final_stage == JobStage.QA_PASS
        assert dry_res.render_bundle["audio_blocks"][0]["preview_provider"] == "tiny_ava_v2"
        assert dry_res.render_bundle["audio_blocks"][0]["audio_path"] is None
        assert len(dry_res.render_bundle["word_timeline"]["words"]) > 0

        # 2. Live REST reservation uses sanitized text (strictly lower credits than raw text).
        from persiancraft.core.cas import sanitize_tts_text_for_model
        from persiancraft.core.ledger import estimate_tts_credits

        raw_est = estimate_tts_credits(noisy_tts, "eleven_v4_turbo")
        san_est = estimate_tts_credits(
            sanitize_tts_text_for_model(noisy_tts, supports_audio_tags=True),
            "eleven_v4_turbo",
        )
        assert san_est < raw_est

        monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda _self: "el_test_san")
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)

        def _rest_handler(request: httpx.Request) -> httpx.Response:
            req_body = json.loads(request.content.decode("utf-8"))
            est = estimate_tts_credits(str(req_body["text"]), str(req_body["model_id"]))
            return httpx.Response(
                200,
                headers={"character-cost": str(est), "request-id": "req_san_1"},
                json={
                    "audio_base64": base64.b64encode(b"ID3\x04\x00" + b"\x00" * 32).decode("ascii"),
                    "alignment": {
                        "characters": ["س", "ل", "ا", "م"],
                        "character_start_times_seconds": [0.0, 0.1, 0.2, 0.3],
                        "character_end_times_seconds": [0.1, 0.2, 0.3, 0.4],
                    },
                },
            )

        reserve_calls: list[dict[str, Any]] = []
        orig_reserve = container.ledger.reserve

        def _spy_reserve(**kw: Any) -> str:
            reserve_calls.append(dict(kw))
            return orig_reserve(**kw)

        monkeypatch.setattr(container.ledger, "reserve", _spy_reserve)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_rest_handler)) as mock_client:
            voice_plugin.set_http_client(mock_client)
            live_res = await runner.run(
                "proj_san_credits",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_san_live"),
            )
        assert live_res.render_bundle["audio_blocks"][0]["credits_spent"] == san_est
        assert live_res.credits_spent == live_res.credits_estimated
        san_text = sanitize_tts_text_for_model(noisy_tts, supports_audio_tags=True)
        hook_cache_key = str(live_res.render_bundle["audio_blocks"][0]["cache_key"])
        assert reserve_calls
        hook_reserve = next(
            c for c in reserve_calls if str(c.get("block_hash") or "") == hook_cache_key
        )
        assert int(hook_reserve["est_credits"]) == san_est
        assert int(hook_reserve["est_credits"]) < raw_est
        assert int(hook_reserve["char_count"]) == len(san_text)
        with container.db.read_connection() as conn:
            led_row = conn.execute(
                "SELECT est_credits, actual_credits FROM credit_ledger "
                "WHERE project_id = ? AND block_hash = ? ORDER BY created_at ASC LIMIT 1",
                ("proj_san_credits", hook_cache_key),
            ).fetchone()
        assert led_row is not None
        assert int(led_row["est_credits"]) == san_est
        assert int(led_row["actual_credits"]) == san_est

        # 3. Custom synthesizer callback keeps distinct CAS keys for unsanitized [ABC] text!
        seen_custom_texts: list[str] = []

        def _literal_cb(block: AudioBlockSpec) -> bytes:
            seen_custom_texts.append(block.combined_tts_text)
            return b"fLaC\x00\x00\x00\x22" + block.combined_tts_text.encode("utf-8")

        for idx, text_val in enumerate(("Say [ABC] now", "Say now")):
            proj_custom = f"proj_custom_txt_{idx}"
            base_c = _seed_studio_project(container, project_id=proj_custom)
            c_spec = base_c.model_copy(
                update={
                    "project_meta": base_c.project_meta.model_copy(update={"lang": "en"}),
                    "audio_config": base_c.audio_config.model_copy(
                        update={"model_id": "eleven_multilingual_v2"}
                    ),
                    "beats": [
                        base_c.beats[0].model_copy(
                            update={"display_text": "Say now", "tts_text": text_val}
                        )
                    ],
                }
            )
            container.db.upsert_project(
                project_id=c_spec.project_meta.id,
                title=c_spec.project_meta.title,
                status=c_spec.project_meta.status.value,
                spec_json=c_spec.model_dump_json(),
                brand_kit_id=c_spec.project_meta.brand_kit_id,
                ad_campaign_id=c_spec.project_meta.ad_campaign_id,
            )
            c_res = await runner.run(
                proj_custom,
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id=f"job_ct_{idx}"),
                synthesizer=_literal_cb,
            )
            assert c_res.blocks_cached == 0
        assert seen_custom_texts == ["Say [ABC] now", "Say now"]
    finally:
        await container.aclose()


async def test_runner_human_deepfilter_real_photo_unblocked_and_still_matting_hook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HumanDeepFilterProvider, unrestricted real_photo, and StillOnnxMattingWorker hook."""
    import stat
    import struct
    import wave
    import zlib

    def _minimal_rgba_png(w: int = 4, h: int = 4) -> bytes:
        def _chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
        raw = b"".join(b"\x00" + b"\x10\x20\x30\xff" * w for _ in range(h))
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw))
            + _chunk(b"IEND", b"")
        )

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        mic_dir = assets_dir / "mic"
        mic_dir.mkdir(parents=True, exist_ok=True)
        mic_wav = mic_dir / "take1.wav"
        with wave.open(str(mic_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(b"\x00\x00" * 480)

        photo_dir = assets_dir / "uploads"
        photo_dir.mkdir(parents=True, exist_ok=True)
        portrait_png = photo_dir / "portrait.png"
        portrait_png.write_bytes(_minimal_rgba_png())

        # Create a fake deep-filter executable that copies input WAV into output dir.
        fake_df = tmp_path / "deep-filter"
        fake_df.write_text(
            "#!/bin/sh\n"
            "OUT_DIR=''\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    -o) OUT_DIR=\"$2\"; shift 2 ;;\n"
            "    -a) shift 2 ;;\n"
            "    -D) shift ;;\n"
            "    *) IN_FILE=\"$1\"; shift ;;\n"
            "  esac\n"
            "done\n"
            "cp \"$IN_FILE\" \"$OUT_DIR/$(basename \"$IN_FILE\")\"\n",
            encoding="utf-8",
        )
        fake_df.chmod(fake_df.stat().st_mode | stat.S_IXUSR)

        df_plugin = container.registry.resolve(PluginKind.VOICE, "human_deepfilter", strict=True)
        orig_denoise = df_plugin.denoise_wav
        monkeypatch.setattr(
            df_plugin,
            "denoise_wav",
            lambda inp, out, **kw: orig_denoise(inp, out, deepfilter_bin=str(fake_df), **kw),
        )

        # Disable real_photo_tasl -> real_photo must NOT raise 403 real_photo_tasl_disabled!
        container.registry.configure("real_photo_tasl", enabled=False)

        from persiancraft.workers.onnx_matting import StillOnnxMattingWorker

        matte_calls = 0

        def _fake_infer(raw_bytes: bytes, _info: dict[str, Any]) -> bytes:
            nonlocal matte_calls
            matte_calls += 1
            return _minimal_rgba_png()

        worker = StillOnnxMattingWorker(
            cache_dir=assets_dir / "matting_cas",
            runtime_profile="6gb_studio",
            inference_fn=_fake_infer,
            allow_unrestricted_licenses=True,
        )

        _seed_studio_project(
            container,
            project_id="proj_local_cpu_all",
            voice_provider="human_deepfilter",
            extra_beat_fields={
                "visual_mode": "real_photo",
                "asset_refs": ["uploads/portrait.png"],
                "tasl_attributions": [
                    {
                        "title": "Portrait",
                        "author": "Studio",
                        "source_url": "https://example.com/portrait.png",
                        "license_id": "CC-BY-4.0",
                    }
                ],
                "scene_props": {"matte_subject": "uploads/portrait.png"},
            },
            extensions={"human_mic_path": "mic/take1.wav"},
        )

        runner = ModularPipelineRunner(container, matting_worker=worker)
        res = await runner.run(
            "proj_local_cpu_all",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_local_cpu_1"),
        )
        assert res.final_stage == JobStage.EXPORTED
        assert res.credits_spent == 0
        assert container.ledger.daily_spent_or_reserved() == 0
        assert res.render_bundle["human_mic_denoised_path"] is not None
        assert Path(res.render_bundle["human_mic_denoised_path"]).is_file()
        assert len(res.render_bundle["matting_results"]) == 1
        assert res.render_bundle["matting_results"][0]["ok"] is True
        assert res.render_bundle["matting_results"][0]["cache_hit"] is False
        assert matte_calls == 1

        # Second run hits RGBA PNG matting CAS (0 extra matting inference calls) & Audio CAS!
        res2 = await runner.run(
            "proj_local_cpu_all",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_local_cpu_2"),
        )
        assert res2.render_bundle["matting_results"][0]["cache_hit"] is True
        assert matte_calls == 1
    finally:
        await container.aclose()


async def test_r3a_b1_crash_recovery_mp3_magic_sniffing_and_format_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B1: Recovered MP3/Ogg audio must be magic-sniffed & never transcoded as pcm_24000 FLAC."""
    container = build_container(_make_settings(tmp_path))
    try:
        for case_idx, (proj_id, raw_bytes, ct, expected_ext, expected_fmt) in enumerate(
            [
                (
                    "proj_rec_id3",
                    b"ID3\x04\x00\x00\x00\x00\x00\x00" + (b"\x11\x22" * 64),
                    "application/octet-stream",
                    "mp3",
                    "mp3",
                ),
                (
                    "proj_rec_mpeg",
                    b"\xff\xfb\x90\x00" + (b"\x33\x44" * 64),
                    "application/octet-stream",
                    "mp3",
                    "mp3",
                ),
                (
                    "proj_rec_ogg",
                    b"OggS\x00\x02" + (b"\x55\x66" * 64),
                    "audio/wav",  # misleading content-type; magic bytes must win
                    "opus",
                    "opus",
                ),
            ]
        ):
            _seed_studio_project(container, project_id=proj_id, tts_suffix=f" مورد {case_idx}")
            runner = ModularPipelineRunner(container)
            orig_put = container.cas.put_atomic

            def _fail_cas(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("crash before CAS commit")

            monkeypatch.setattr(container.cas, "put_atomic", _fail_cas)

            async def _pre_crash_synth(
                block: AudioBlockSpec, _idx: int = case_idx
            ) -> dict[str, Any]:
                return {
                    "audio_bytes": b"\x00\x01" * 16,
                    "alignment": {
                        "characters": ["ت", "س", "ت"],
                        "character_start_times_seconds": [0.0, 0.1, 0.2],
                        "character_end_times_seconds": [0.1, 0.2, 0.3],
                    },
                    "request_id": f"req_b1_{_idx}_{block.block_index}",
                    "history_item_id": f"hist_b1_{_idx}_{block.block_index}",
                    "output_format": "pcm_24000",
                    "ext": "pcm",
                }

            with pytest.raises(PipelineExecutionError, match="crash before CAS commit"):
                await runner.run(
                    proj_id,
                    PipelineRunOptions(
                        dry_run=False,
                        expected_max_credits=500,
                        job_id=f"job_b1_crash_{case_idx}",
                    ),
                    synthesizer=_pre_crash_synth,
                )

            monkeypatch.setattr(container.cas, "put_atomic", orig_put)
            voice_plugin = container.registry.resolve(
                PluginKind.VOICE, "elevenlabs_rest", strict=True
            )
            payload_b = raw_bytes
            payload_ct = ct

            async def _recover_blob(
                ids: list[str],
                _b: bytes = payload_b,
                _ct: str = payload_ct,
                **_kw: Any,
            ) -> dict[str, Any]:
                return {
                    "audio_bytes": _b,
                    "content_type": _ct,
                    "credits_spent": 0,
                    "recovered_ids": list(ids),
                }

            monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_blob)

            async def _fresh_other(block: AudioBlockSpec) -> dict[str, Any]:
                return {
                    "audio_bytes": b"fLaC\x00\x00\x00\x22ok",
                    "alignment": {
                        "characters": ["ت"],
                        "character_start_times_seconds": [0.0],
                        "character_end_times_seconds": [0.2],
                    },
                    "request_id": f"req_b1_ok_{block.block_index}",
                    "ext": "flac",
                }

            res = await runner.run(
                proj_id,
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=500,
                    job_id=f"job_b1_rec_{case_idx}",
                ),
                synthesizer=_fresh_other,
            )
            recovered_art = next(
                a for a in res.render_bundle["audio_blocks"] if a.get("recovered_from_history")
            )
            assert recovered_art["output_format"] == expected_fmt
            assert Path(recovered_art["audio_path"]).suffix == f".{expected_ext}"
            assert Path(recovered_art["audio_path"]).read_bytes() == raw_bytes
            cas_entry = container.cas.get_entry(recovered_art["cache_key"])
            assert cas_entry is not None
            assert cas_entry["meta"]["output_format"] == expected_fmt
            assert cas_entry["meta"].get("flac_compressed") is not True
    finally:
        await container.aclose()


async def test_r3a_b2_runner_forwards_effects_spec_prefer_mp3_stereo_and_explicit_output_format(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B2: runner forwards effects_spec, prefer_mp3_stereo & output_format to synthesize()."""
    import base64

    import httpx

    from persiancraft.core.domain import PluginManifest

    container = build_container(_make_settings(tmp_path))
    try:
        monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda _self: "el_test_b2")
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
        seen_requests: list[tuple[str, dict[str, Any]]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_requests.append((str(request.url), json.loads(request.content.decode("utf-8"))))
            return httpx.Response(
                200,
                json={
                    "audio_base64": base64.b64encode(b"ID3\x04\x00" + b"\x00" * 32).decode("ascii"),
                    "alignment": {
                        "characters": ["ت", "س", "ت"],
                        "character_start_times_seconds": [0.0, 0.1, 0.2],
                        "character_end_times_seconds": [0.1, 0.2, 0.3],
                    },
                },
                headers={"request-id": "req_b2_wire", "character-cost": "10"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as mock_client:
            voice_plugin.set_http_client(mock_client)
            runner = ModularPipelineRunner(container)

            # 1. Stereo effects_spec + prefer_mp3_stereo=True -> mp3_44100_192 + audio_effects
            _seed_studio_project(
                container,
                project_id="proj_b2_stereo",
                extensions={
                    "effects_spec": {"environment_id": "hall", "send_level": 0.8},
                    "prefer_mp3_stereo": True,
                },
            )
            res_stereo = await runner.run(
                "proj_b2_stereo",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b2_st"),
            )
            assert res_stereo.final_stage == JobStage.EXPORTED
            assert len(seen_requests) >= 1
            for req_url, req_body in seen_requests:
                assert "output_format=mp3_44100_192" in req_url
                assert req_body["audio_effects"] == {"environment_id": "hall", "send_level": 0.8}

            # 2. Explicit mono output_format -> mp3_44100_128 on the wire
            seen_requests.clear()
            _seed_studio_project(
                container,
                project_id="proj_b2_mono",
                extensions={"output_format": "mp3_44100_128"},
            )
            res_mono = await runner.run(
                "proj_b2_mono",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b2_mo"),
            )
            assert res_mono.final_stage == JobStage.EXPORTED
            assert len(seen_requests) >= 1
            assert all("output_format=mp3_44100_128" in u for u, _b in seen_requests)

        # 3. Minimal custom voice provider without extra kwargs must NOT raise TypeError
        class _MinimalVoiceProvider:
            def __init__(self) -> None:
                self.manifest = PluginManifest(
                    id="minimal_voice_b2",
                    kind=PluginKind.VOICE,
                    name="Minimal Voice",
                    version="1.0.0",
                    enabled=True,
                    priority=99,
                    ram_budget_mb=10,
                    requires_network=False,
                    requires_subprocess=False,
                    capabilities=["fa"],
                    config={},
                    description="Minimal test voice provider",
                )

            def synthesize(self, block: AudioBlockSpec) -> dict[str, Any]:
                return {
                    "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"m-{block.block_index}".encode(),
                    "alignment": {
                        "characters": ["ت"],
                        "character_start_times_seconds": [0.0],
                        "character_end_times_seconds": [0.2],
                    },
                    "actual_credits": 0,
                    "ext": "flac",
                }

        container.registry.register(_MinimalVoiceProvider(), replace=True)
        _seed_studio_project(
            container,
            project_id="proj_b2_min",
            voice_provider="minimal_voice_b2",
            extensions={
                "effects_spec": {"filter_preset_id": "phone"},
                "prefer_mp3_stereo": True,
                "output_format": "mp3_44100_128",
            },
        )
        res_min = await runner.run(
            "proj_b2_min",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b2_min"),
        )
        assert res_min.final_stage == JobStage.EXPORTED
    finally:
        await container.aclose()


async def test_r3a_b3_registry_get_missing_or_disabled_plugins_handled_safely(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3: All 3 registry.get() sites handle missing/disabled plugins safely."""
    import wave

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        mic_dir = assets_dir / "mic"
        mic_dir.mkdir(parents=True, exist_ok=True)
        mic_wav = mic_dir / "voice.wav"
        with wave.open(str(mic_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(b"\x00\x00" * 480)

        runner = ModularPipelineRunner(container)

        # Site 1 (:2624): Unregister tiny_ava_v2 -> dry_run succeeds without PluginNotFoundError
        container.registry._plugins.pop("tiny_ava_v2", None)
        _seed_studio_project(container, project_id="proj_b3_notiny")
        dry_res = await runner.run(
            "proj_b3_notiny",
            PipelineRunOptions(dry_run=True, job_id="job_b3_dry"),
        )
        assert dry_res.final_stage == JobStage.QA_PASS

        # Site 2 (:3462): Unregistered voice_provider does NOT crash preflight
        _seed_studio_project(
            container,
            project_id="proj_b3_unknown_voice",
            voice_provider="nonexistent_voice_plugin",
        )
        # Budget guard rejects in Phase 1 (after :3462) rather than crashing at registry.get()
        with pytest.raises(PipelineExecutionError) as exc_budget:
            await runner.run(
                "proj_b3_unknown_voice",
                PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_b3_unk"),
            )
        assert exc_budget.value.code == "expected_max_credits_exceeded"

        # Site 3 (:3877): Disabled human_deepfilter must NOT be invoked in Phase 3
        df_plugin = container.registry.get("human_deepfilter")
        denoise_called = False

        def _forbid_denoise(*_a: Any, **_kw: Any) -> Path:
            nonlocal denoise_called
            denoise_called = True
            raise AssertionError("disabled human_deepfilter must not be called")

        monkeypatch.setattr(df_plugin, "denoise_wav", _forbid_denoise)
        container.registry.configure("human_deepfilter", enabled=False)

        _seed_studio_project(
            container,
            project_id="proj_b3_df_disabled",
            extensions={"human_mic_path": "mic/voice.wav"},
        )
        res_dis = await runner.run(
            "proj_b3_df_disabled",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b3_dis"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"d-{b.block_index}".encode(),
        )
        assert res_dis.final_stage == JobStage.EXPORTED
        assert denoise_called is False

        # Site 3 (:3877): Unregistered human_deepfilter does NOT raise PluginNotFoundError
        container.registry._plugins.pop("human_deepfilter", None)
        _seed_studio_project(
            container,
            project_id="proj_b3_df_missing",
            extensions={"human_mic_path": "mic/voice.wav"},
        )
        res_miss = await runner.run(
            "proj_b3_df_missing",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b3_miss"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m-{b.block_index}".encode(),
        )
        assert res_miss.final_stage == JobStage.EXPORTED
    finally:
        await container.aclose()


async def test_r3a_m3_human_deepfilter_dedup_multiblock_and_phase1_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M3: Multi-block denoise deduplicates to 1 call, and Phase 1 validates mic & deep-filter."""
    import stat
    import wave

    from persiancraft.core.domain import BeatSpec

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        mic_dir = assets_dir / "mic"
        mic_dir.mkdir(parents=True, exist_ok=True)
        mic_wav = mic_dir / "multi.wav"
        with wave.open(str(mic_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(b"\x00\x00" * 480)

        fake_df = tmp_path / "deep-filter"
        fake_df.write_text(
            "#!/bin/sh\n"
            "OUT_DIR=''\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    -o) OUT_DIR=\"$2\"; shift 2 ;;\n"
            "    -a) shift 2 ;;\n"
            "    -D|--) shift ;;\n"
            "    *) IN_FILE=\"$1\"; shift ;;\n"
            "  esac\n"
            "done\n"
            "cp \"$IN_FILE\" \"$OUT_DIR/$(basename \"$IN_FILE\")\"\n",
            encoding="utf-8",
        )
        fake_df.chmod(fake_df.stat().st_mode | stat.S_IXUSR)

        runner = ModularPipelineRunner(container)

        # 1. Phase 1 preflight BEFORE paid TTS: missing mic, traversal, and missing deep-filter
        synth_calls = 0

        def _counting_synth(block: AudioBlockSpec) -> bytes:
            nonlocal synth_calls
            synth_calls += 1
            return b"fLaC\x00\x00\x00\x22" + f"c-{block.block_index}".encode()

        _seed_studio_project(
            container,
            project_id="proj_m3_missing_mic",
            extensions={"human_mic_path": "mic/does_not_exist.wav"},
        )
        with pytest.raises(PipelineExecutionError) as exc_missing:
            await runner.run(
                "proj_m3_missing_mic",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m3_miss"),
                synthesizer=_counting_synth,
            )
        assert exc_missing.value.code == "invalid_human_mic_path"
        assert synth_calls == 0

        _seed_studio_project(
            container,
            project_id="proj_m3_traversal",
            extensions={"human_mic_path": "../escape.wav"},
        )
        with pytest.raises(PipelineExecutionError) as exc_trav:
            await runner.run(
                "proj_m3_traversal",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m3_trav"),
                synthesizer=_counting_synth,
            )
        assert exc_trav.value.code == "invalid_human_mic_path"
        assert synth_calls == 0

        # Valid mic file, but deep-filter binary unavailable -> rejected in Phase 1 before TTS!
        monkeypatch.setattr(shutil, "which", lambda _name, *_a, **_kw: None)
        _seed_studio_project(
            container,
            project_id="proj_m3_nodf",
            extensions={"human_mic_path": "mic/multi.wav"},
        )
        with pytest.raises(PipelineExecutionError) as exc_nodf:
            await runner.run(
                "proj_m3_nodf",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m3_nodf"),
                synthesizer=_counting_synth,
            )
        assert exc_nodf.value.code == "deepfilter_unavailable"
        assert synth_calls == 0
        assert container.ledger.daily_spent_or_reserved() == 0

        # 2. Multi-block deduplication: 3 blocks run concurrently, denoise_wav called ONCE!
        df_plugin = container.registry.resolve(PluginKind.VOICE, "human_deepfilter", strict=True)
        orig_denoise = df_plugin.denoise_wav
        denoise_call_count = 0

        def _counting_denoise(inp: Path, out: Path, **kw: Any) -> Path:
            nonlocal denoise_call_count
            denoise_call_count += 1
            return orig_denoise(inp, out, deepfilter_bin=str(fake_df), **kw)

        monkeypatch.setattr(df_plugin, "denoise_wav", _counting_denoise)

        base_spec = _seed_studio_project(
            container,
            project_id="proj_m3_multi",
            voice_provider="human_deepfilter",
            extensions={"human_mic_path": "mic/multi.wav"},
        )
        extra_beats = [
            BeatSpec(
                id=f"b{i}",
                index=i,
                is_hook=(i == 0),
                display_text=f"بیت شماره {i} کوتاه است",
                tts_text=f"بیت شماره {i} کوتاه است",
                visual_mode="vector_motion",
                speaker_id=f"spk_{i}",
            )
            for i in range(4)
        ]
        multi_spec = base_spec.model_copy(update={"beats": extra_beats})
        container.db.upsert_project(
            project_id=multi_spec.project_meta.id,
            title=multi_spec.project_meta.title,
            status=multi_spec.project_meta.status.value,
            spec_json=multi_spec.model_dump_json(),
            brand_kit_id=multi_spec.project_meta.brand_kit_id,
            ad_campaign_id=multi_spec.project_meta.ad_campaign_id,
        )

        res_multi = await runner.run(
            "proj_m3_multi",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_m3_multi"),
        )
        assert res_multi.final_stage == JobStage.EXPORTED
        # Multi-block HumanDeepFilter emits ONE whole-project narration artifact so mastering
        # plays the recording once rather than concatenating the full recording N times.
        assert len(res_multi.render_bundle["audio_blocks"]) == 1
        assert res_multi.render_bundle["audio_blocks"][0]["beat_ids"] == ["b0", "b1", "b2", "b3"]
        aligned_beat_ids = {
            w["beat_id"] for w in res_multi.render_bundle["word_timeline"]["words"]
        }
        assert aligned_beat_ids == {"b0", "b1", "b2", "b3"}
        assert denoise_call_count == 1
    finally:
        await container.aclose()


async def test_pr46_cra_human_deepfilter_cache_identity_and_preflight_bin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HumanDeepFilter CAS key binds to recording SHA-256 and runs validated deepfilter_bin."""
    import stat
    import struct
    import wave

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        mic_dir = assets_dir / "mic"
        mic_dir.mkdir(parents=True, exist_ok=True)

        def _write_wav(path: Path, sample_val: int) -> None:
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(struct.pack("<480h", *([sample_val] * 480)))

        take1 = mic_dir / "take1.wav"
        take2 = mic_dir / "take2.wav"
        _write_wav(take1, 1000)
        _write_wav(take2, 2000)

        # Configure deepfilter_bin OUTSIDE PATH while PATH lookup returns None!
        exec_log = tmp_path / "df_exec.log"
        custom_df_dir = tmp_path / "opt_df"
        custom_df_dir.mkdir()
        custom_df = custom_df_dir / "custom-deep-filter"
        custom_df.write_text(
            "#!/bin/sh\n"
            f"echo 'ran' >> \"{exec_log}\"\n"
            "OUT_DIR=''\n"
            "while [ $# -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    -o) OUT_DIR=\"$2\"; shift 2 ;;\n"
            "    -a) shift 2 ;;\n"
            "    -D|--) shift ;;\n"
            "    *) IN_FILE=\"$1\"; shift ;;\n"
            "  esac\n"
            "done\n"
            "cp \"$IN_FILE\" \"$OUT_DIR/$(basename \"$IN_FILE\")\"\n",
            encoding="utf-8",
        )
        custom_df.chmod(custom_df.stat().st_mode | stat.S_IXUSR)

        monkeypatch.setattr(shutil, "which", lambda _name, *_a, **_kw: None)
        df_plugin = container.registry.resolve(PluginKind.VOICE, "human_deepfilter", strict=True)
        df_plugin.manifest.config["deepfilter_bin"] = str(custom_df)

        _seed_studio_project(
            container,
            project_id="proj_df_identity",
            voice_provider="human_deepfilter",
            extensions={"human_mic_path": "mic/take1.wav"},
        )
        runner = ModularPipelineRunner(container)

        # 1. Run 1 denoises take1.wav via custom_df outside PATH
        r1 = await runner.run(
            "proj_df_identity",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_df_id_1"),
        )
        assert r1.final_stage == JobStage.EXPORTED
        assert r1.blocks_cached == 0
        assert len(exec_log.read_text(encoding="utf-8").splitlines()) == 1
        key1 = r1.render_bundle["audio_blocks"][0]["cache_key"]

        # 2. Run 2 with unchanged take1.wav hits CAS (no second deep-filter invocation)
        r2 = await runner.run(
            "proj_df_identity",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_df_id_2"),
        )
        assert r2.blocks_cached == 1
        assert r2.render_bundle["audio_blocks"][0]["cache_key"] == key1
        assert len(exec_log.read_text(encoding="utf-8").splitlines()) == 1

        # 3. Switching human_mic_path to take2.wav (different bytes) invalidates CAS!
        _seed_studio_project(
            container,
            project_id="proj_df_identity",
            voice_provider="human_deepfilter",
            extensions={"human_mic_path": "mic/take2.wav"},
        )
        r3 = await runner.run(
            "proj_df_identity",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_df_id_3"),
        )
        assert r3.blocks_cached == 0
        key2 = r3.render_bundle["audio_blocks"][0]["cache_key"]
        assert key2 != key1
        assert len(exec_log.read_text(encoding="utf-8").splitlines()) == 2

        # 4. Overwriting take2.wav IN PLACE with new bytes invalidates CAS!
        _write_wav(take2, 3000)
        r4 = await runner.run(
            "proj_df_identity",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_df_id_4"),
        )
        assert r4.blocks_cached == 0
        key3 = r4.render_bundle["audio_blocks"][0]["cache_key"]
        assert key3 != key2
        assert len(exec_log.read_text(encoding="utf-8").splitlines()) == 3
    finally:
        await container.aclose()


async def test_pr46_cra_matting_preflight_before_tts_cutout_wiring_and_real_photo_avif(
    tmp_path: Path,
) -> None:
    """Matting fails before paid TTS, cutout wires to depth_cutout, and .avif works disabled."""
    import struct
    import zlib

    from persiancraft.workers.onnx_matting import (
        MattingRuntimeUnavailableError,
        StillOnnxMattingWorker,
    )

    def _minimal_rgba_png(w: int = 4, h: int = 4) -> bytes:
        def _chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
        raw = b"".join(b"\x00" + b"\x10\x20\x30\xff" * w for _ in range(h))
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw))
            + _chunk(b"IEND", b"")
        )

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        uploads = assets_dir / "uploads"
        uploads.mkdir(parents=True, exist_ok=True)
        (uploads / "portrait.png").write_bytes(_minimal_rgba_png())
        (uploads / "precut.png").write_bytes(_minimal_rgba_png())
        (uploads / "scene.avif").write_bytes(b"\x00\x00\x00\x1cftypavif" + b"\x00" * 32)

        # 1. Missing matting runtime fails BEFORE paid TTS (0 synth calls, 0 credits spent),
        #    while dry_run keeps reporting skipped_dry_run=True.
        def _unavailable_infer(_b: bytes, _i: dict[str, Any]) -> bytes:
            raise MattingRuntimeUnavailableError("no onnxruntime weights")

        unavail_worker = StillOnnxMattingWorker(
            cache_dir=assets_dir / "matting_unavail",
            runtime_profile="6gb_studio",
            inference_fn=_unavailable_infer,
        )
        _seed_studio_project(
            container,
            project_id="proj_matte_pre_tts",
            extra_beat_fields={
                "scene_type": "depth_cutout",
                "visual_mode": "hero_art",
                "asset_refs": ["uploads/portrait.png"],
                "scene_props": {"matte_subject": "uploads/portrait.png"},
            },
        )
        synth_calls = 0

        def _counting_synth(block: AudioBlockSpec) -> bytes:
            nonlocal synth_calls
            synth_calls += 1
            return b"fLaC\x00\x00\x00\x22" + f"m-{block.block_index}".encode()

        runner_unavail = ModularPipelineRunner(container, matting_worker=unavail_worker)
        with pytest.raises(PipelineExecutionError) as exc_matte:
            await runner_unavail.run(
                "proj_matte_pre_tts",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m_live"),
                synthesizer=_counting_synth,
            )
        assert exc_matte.value.code == "still_matting_unavailable"
        assert synth_calls == 0
        assert container.ledger.daily_spent_or_reserved() == 0

        dry_res = await runner_unavail.run(
            "proj_matte_pre_tts",
            PipelineRunOptions(dry_run=True, job_id="job_m_dry"),
        )
        assert dry_res.final_stage == JobStage.QA_PASS
        assert dry_res.render_bundle["matting_results"][0]["skipped_dry_run"] is True

        # 2. Successful matting wires cutout_url into depth_cutout props AND bundle assets allowlist
        ok_worker = StillOnnxMattingWorker(
            cache_dir=assets_dir / "matting_ok",
            runtime_profile="6gb_studio",
            inference_fn=lambda _b, _i: _minimal_rgba_png(),
        )
        runner_ok = ModularPipelineRunner(container, matting_worker=ok_worker)
        res_ok = await runner_ok.run(
            "proj_matte_pre_tts",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m_ok"),
            synthesizer=_counting_synth,
        )
        rel_cutout = res_ok.render_bundle["matting_results"][0]["cutout_url"]
        assert isinstance(rel_cutout, str) and rel_cutout.startswith("matting_ok/")
        assert rel_cutout in res_ok.render_bundle["assets"]
        beat1_props = res_ok.render_bundle["beats"][1]["scene_props"]
        assert beat1_props["cutout_url"] == f"/assets/{rel_cutout}"
        assert beat1_props["cutout_png_ref"] == f"/assets/{rel_cutout}"

        # 3. Explicit cutout_url preserved when matting is NOT requested
        _seed_studio_project(
            container,
            project_id="proj_explicit_cutout",
            extra_beat_fields={
                "scene_type": "depth_cutout",
                "visual_mode": "hero_art",
                "asset_refs": ["uploads/precut.png"],
                "scene_props": {"cutout_url": "uploads/precut.png"},
            },
        )
        res_exp = await runner_ok.run(
            "proj_explicit_cutout",
            PipelineRunOptions(dry_run=True, job_id="job_exp_cut"),
        )
        assert res_exp.render_bundle["matting_results"] == []
        assert "uploads/precut.png" in res_exp.render_bundle["assets"]
        exp_props = res_exp.render_bundle["beats"][1]["scene_props"]
        assert exp_props["cutout_url"] == "/assets/uploads/precut.png"

        # 4. Disabled real_photo_tasl still accepts .avif real photos (no HeroArt fallback reject)
        container.registry.configure("real_photo_tasl", enabled=False)
        _seed_studio_project(
            container,
            project_id="proj_real_avif",
            extra_beat_fields={
                "visual_mode": "real_photo",
                "asset_refs": ["uploads/scene.avif"],
                "tasl_attributions": [
                    {
                        "title": "Scene",
                        "author": "Studio",
                        "source_url": "https://example.com/scene.avif",
                        "license_id": "CC-BY-4.0",
                    }
                ],
            },
        )
        res_avif = await runner_ok.run(
            "proj_real_avif",
            PipelineRunOptions(dry_run=True, job_id="job_avif_ok"),
        )
        assert res_avif.final_stage == JobStage.QA_PASS
    finally:
        await container.aclose()


async def test_pr46_cra_history_recovery_settlement_preserve_id_hook_and_request_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify reservation settlement, stale-release settlement, ID retention, hook, & req_id."""
    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)

        # --- Case 1: Reserved > reported (e.g. 10 vs 6) + AFTER_AUDIO_COMMIT hook ---
        _seed_studio_project(container, project_id="proj_rec_settle")
        orig_put = container.cas.put_atomic
        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down")),
        )

        synth_keys_seen: list[str] = []

        async def _synth_reported_6(block: AudioBlockSpec) -> dict[str, Any]:
            synth_keys_seen.append(block.cache_key)
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22audio",
                "alignment": {
                    "characters": ["ت"],
                    "character_start_times_seconds": [0.0],
                    "character_end_times_seconds": [0.2],
                },
                "actual_credits": 6,
                "request_id": f"req_s_{block.block_index}",
                "history_item_id": f"hist_s_{block.block_index}",
                "ext": "flac",
            }

        with pytest.raises(PipelineExecutionError, match="cas down"):
            await runner.run(
                "proj_rec_settle",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_s_1"),
                synthesizer=_synth_reported_6,
            )

        r1_dispatched_keys = set(synth_keys_seen)
        assert len(r1_dispatched_keys) >= 1
        with container.db.read_connection() as conn:
            rows_before = conn.execute(
                "SELECT reservation_id, block_hash, status, est_credits, actual_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_rec_settle",),
            ).fetchall()
        assert len(rows_before) >= 1
        orig_dispatched_res: dict[str, str] = {
            str(r["block_hash"]): str(r["reservation_id"])
            for r in rows_before
            if r["status"] == "UNKNOWN_OUTCOME"
        }
        assert set(orig_dispatched_res.keys()) == r1_dispatched_keys

        # Restore CAS and subscribe to AFTER_AUDIO_COMMIT
        monkeypatch.setattr(container.cas, "put_atomic", orig_put)
        commit_events: list[dict[str, Any]] = []
        container.hooks.subscribe(
            HookEvent.AFTER_AUDIO_COMMIT,
            "test_rec_observer",
            lambda payload: commit_events.append(dict(payload)),
        )

        async def _ok_recover(ids: list[str], **_kw: Any) -> dict[str, Any]:
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22recovered",
                "content_type": "audio/flac",
                "credits_spent": 0,
                "recovered_ids": list(ids),
            }

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _ok_recover)
        synth_keys_seen.clear()
        res_rec = await runner.run(
            "proj_rec_settle",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_s_2"),
            synthesizer=_synth_reported_6,
        )
        assert res_rec.final_stage == JobStage.EXPORTED
        assert set(synth_keys_seen).isdisjoint(r1_dispatched_keys)
        recovered_hooks = [e for e in commit_events if e.get("recovered_from_history") is True]
        assert len(recovered_hooks) == len(orig_dispatched_res)
        assert all(e["actual_credits"] == 0 for e in recovered_hooks)

        with container.db.read_connection() as conn:
            rows_after = conn.execute(
                "SELECT reservation_id, block_hash, status, actual_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_rec_settle",),
            ).fetchall()
        rows_after_by_id = {str(r["reservation_id"]): r for r in rows_after}
        assert all(r["status"] in {"COMMITTED", "RELEASED"} for r in rows_after)
        for bhash, orig_res_id in orig_dispatched_res.items():
            assert rows_after_by_id[orig_res_id]["status"] == "COMMITTED"
            assert rows_after_by_id[orig_res_id]["actual_credits"] == 6
            # Zero replacement paid attempts for any recovered block_hash
            bhash_res_ids = [
                str(r["reservation_id"]) for r in rows_after if str(r["block_hash"]) == bhash
            ]
            assert bhash_res_ids == [orig_res_id]
        for r in rows_after:
            if r["status"] == "RELEASED":
                assert str(r["block_hash"]) not in orig_dispatched_res
        committed_after = [r for r in rows_after if r["status"] == "COMMITTED"]
        assert len(committed_after) == 2
        assert all(r["actual_credits"] == 6 for r in committed_after)

        # Later CAS hit MUST NOT emit AFTER_AUDIO_COMMIT again!
        commit_events.clear()
        res_hit = await runner.run(
            "proj_rec_settle",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_s_3"),
        )
        assert res_hit.blocks_cached == res_hit.blocks_total
        assert commit_events == []

        # --- Case 2: Stale reconciliation released RESERVED row before recovery ---
        _seed_studio_project(container, project_id="proj_rec_stale", tts_suffix=" استیل")
        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down stale")),
        )
        synth_keys_seen.clear()
        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_rec_stale",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_st_1"),
                synthesizer=_synth_reported_6,
            )
        stale_dispatched_keys = set(synth_keys_seen)
        assert len(stale_dispatched_keys) >= 1
        with container.db.read_connection() as conn:
            stale_before = conn.execute(
                "SELECT reservation_id, block_hash, status FROM credit_ledger "
                "WHERE project_id = ?",
                ("proj_rec_stale",),
            ).fetchall()
        stale_orig_res: dict[str, str] = {
            str(r["block_hash"]): str(r["reservation_id"])
            for r in stale_before
            if r["status"] == "UNKNOWN_OUTCOME"
        }
        assert set(stale_orig_res.keys()) == stale_dispatched_keys
        # Simulate crash leaving row RESERVED -> stale reaper marks RELEASED at 0 credits
        with container.db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET status = 'RELEASED', actual_credits = 0 "
                "WHERE project_id = ?",
                ("proj_rec_stale",),
            )
        monkeypatch.setattr(container.cas, "put_atomic", orig_put)
        synth_keys_seen.clear()
        await runner.run(
            "proj_rec_stale",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_st_2"),
            synthesizer=_synth_reported_6,
        )
        assert set(synth_keys_seen).isdisjoint(stale_dispatched_keys)
        with container.db.read_connection() as conn:
            stale_rows = conn.execute(
                "SELECT reservation_id, block_hash, status, actual_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_rec_stale",),
            ).fetchall()
        stale_by_id = {str(r["reservation_id"]): r for r in stale_rows}
        assert all(r["status"] in {"COMMITTED", "RELEASED"} for r in stale_rows)
        for bhash, orig_res_id in stale_orig_res.items():
            assert stale_by_id[orig_res_id]["status"] == "COMMITTED"
            assert stale_by_id[orig_res_id]["actual_credits"] == 6
            bhash_res_ids = [
                str(r["reservation_id"]) for r in stale_rows if str(r["block_hash"]) == bhash
            ]
            assert bhash_res_ids == [orig_res_id]
        for r in stale_rows:
            if r["status"] == "RELEASED":
                assert str(r["block_hash"]) not in stale_orig_res
        committed_stale = [r for r in stale_rows if r["status"] == "COMMITTED"]
        assert len(committed_stale) == 2
        assert all(r["actual_credits"] == 6 for r in committed_stale)

        # --- Case 3: Retry with SAME job_id while history returns 503 preserves history_item_id ---
        keep_base = _seed_studio_project(container, project_id="proj_rec_keep", tts_suffix=" نگه")
        keep_1beat = keep_base.model_copy(update={"beats": [keep_base.beats[0]]})
        container.db.upsert_project(
            project_id=keep_1beat.project_meta.id,
            title=keep_1beat.project_meta.title,
            status=keep_1beat.project_meta.status.value,
            spec_json=keep_1beat.model_dump_json(),
            brand_kit_id=keep_1beat.project_meta.brand_kit_id,
            ad_campaign_id=keep_1beat.project_meta.ad_campaign_id,
        )
        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down keep")),
        )
        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_rec_keep",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_same_id"),
                synthesizer=_synth_reported_6,
            )

        monkeypatch.setattr(container.cas, "put_atomic", orig_put)

        import httpx as _httpx

        async def _recover_404(_ids: list[str], **_kw: Any) -> dict[str, Any]:
            req = _httpx.Request("POST", "https://api.elevenlabs.io/v1/history/download")
            resp = _httpx.Response(404, request=req, text="Not Found")
            raise _httpx.HTTPStatusError("404 Not Found", request=req, response=resp)

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_404)

        async def _synth_fail_no_id(_block: AudioBlockSpec) -> dict[str, Any]:
            raise RuntimeError("replacement synthesis failed before returning ID")

        with pytest.raises(PipelineExecutionError, match="replacement synthesis failed"):
            await runner.run(
                "proj_rec_keep",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_same_id"),
                synthesizer=_synth_fail_no_id,
            )

        # Transient HTTP 503 on history download MUST NOT fall through to paid synthesis!
        synth_called_on_503 = 0

        async def _recover_503(_ids: list[str], **_kw: Any) -> dict[str, Any]:
            req = _httpx.Request("POST", "https://api.elevenlabs.io/v1/history/download")
            resp = _httpx.Response(503, request=req, text="Service Unavailable")
            raise _httpx.HTTPStatusError("503 Unavailable", request=req, response=resp)

        async def _synth_should_not_run(_block: AudioBlockSpec) -> dict[str, Any]:
            nonlocal synth_called_on_503
            synth_called_on_503 += 1
            raise AssertionError("must not re-bill synthesis on transient 503 history download")

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_503)
        with pytest.raises(PipelineExecutionError, match="refusing to re-bill") as exc_503:
            await runner.run(
                "proj_rec_keep",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_same_id"),
                synthesizer=_synth_should_not_run,
            )
        assert exc_503.value.code == "history_recovery_incomplete"
        assert exc_503.value.status_code == 503
        assert synth_called_on_503 == 0

        # History is healthy again -> retrying SAME job_id still recovers the original history ID!
        seen_hist_ids: list[list[str]] = []

        async def _recover_track(ids: list[str], **_kw: Any) -> dict[str, Any]:
            seen_hist_ids.append(list(ids))
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22kept_hist",
                "content_type": "audio/flac",
                "credits_spent": 0,
                "recovered_ids": list(ids),
            }

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_track)
        res_kept = await runner.run(
            "proj_rec_keep",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_same_id"),
            synthesizer=_synth_fail_no_id,
        )
        assert res_kept.final_stage == JobStage.EXPORTED
        assert any("hist_s_0" in batch for batch in seen_hist_ids)

        # --- Case 4: request_id alone is never sent to recover_history_audio ---
        _seed_studio_project(container, project_id="proj_req_only", tts_suffix=" ریک")
        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down req")),
        )

        dispatched_req_only_ids: list[str] = []
        both_req_only_reached = asyncio.Event()
        wait_for_both_req_only = [True]

        async def _synth_req_only(block: AudioBlockSpec) -> dict[str, Any]:
            req_id = f"req_only_{block.block_index}"
            dispatched_req_only_ids.append(req_id)
            if wait_for_both_req_only[0]:
                if len(dispatched_req_only_ids) >= 2:
                    both_req_only_reached.set()
                else:
                    await asyncio.wait_for(both_req_only_reached.wait(), timeout=5.0)
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22audio",
                "alignment": {},
                "request_id": req_id,
                "ext": "flac",
            }

        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_req_only",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_req_1"),
                synthesizer=_synth_req_only,
            )
        wait_for_both_req_only[0] = False
        r1_req_only = set(dispatched_req_only_ids)
        assert r1_req_only == {"req_only_0", "req_only_1"}
        monkeypatch.setattr(container.cas, "put_atomic", orig_put)
        called_recover_ids: list[list[str]] = []
        resolved_req_to_hist: dict[str, str] = {}

        async def _resolve_map(req_id: str, **_kw: Any) -> str | None:
            if req_id.startswith("req_only_"):
                mapped = f"hist_mapped_{req_id.rsplit('_', 1)[-1]}"
                resolved_req_to_hist[req_id] = mapped
                return mapped
            return None

        async def _recover_spy(ids: list[str], **_kw: Any) -> dict[str, Any]:
            called_recover_ids.append(list(ids))
            assert len(ids) == 1
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22mapped:" + ids[0].encode("ascii"),
                "content_type": "audio/flac",
                "credits_spent": 0,
                "recovered_ids": list(ids),
            }

        monkeypatch.setattr(voice_plugin, "resolve_history_item_id", _resolve_map)
        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_spy)
        dispatched_req_only_ids.clear()
        res_req_2 = await runner.run(
            "proj_req_only",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_req_2"),
            synthesizer=_synth_req_only,
        )
        assert resolved_req_to_hist == {
            "req_only_0": "hist_mapped_0",
            "req_only_1": "hist_mapped_1",
        }
        assert set(dispatched_req_only_ids).isdisjoint(r1_req_only)
        assert all("req_only_" not in hid for batch in called_recover_ids for hid in batch)
        recovered_flat = [hid for batch in called_recover_ids for hid in batch]
        assert len(recovered_flat) == 2
        recovered_events = [
            ev
            for ev in res_req_2.events
            if ev.get("event") == "audio_block_history_recovered"
        ]
        assert len(recovered_events) == 2
        recovered_pairs = {
            (int(ev["block_index"]), str(ev["request_id"]), str(ev["history_item_id"]))
            for ev in recovered_events
        }
        assert recovered_pairs == {
            (0, "req_only_0", "hist_mapped_0"),
            (1, "req_only_1", "hist_mapped_1"),
        }
        audio_blocks_by_idx = {
            int(blk["block_index"]): blk for blk in res_req_2.render_bundle["audio_blocks"]
        }
        assert set(audio_blocks_by_idx.keys()) == {0, 1}
        for idx in (0, 1):
            expected_req = f"req_only_{idx}"
            expected_hist = f"hist_mapped_{idx}"
            blk = audio_blocks_by_idx[idx]
            assert (
                Path(blk["audio_path"]).read_bytes()
                == b"fLaC\x00\x00\x00\x22mapped:" + expected_hist.encode("ascii")
            )
            cas_meta_path = Path(blk["audio_path"]).with_suffix(".meta.json")
            cas_meta = json.loads(cas_meta_path.read_text(encoding="utf-8"))
            assert cas_meta["request_id"] == expected_req
            assert cas_meta["history_item_id"] == expected_hist
    finally:
        await container.aclose()


async def test_pr46_cra_tiny_ava_live_rejected_before_credit_reservation(tmp_path: Path) -> None:
    """Live tiny_ava_v2 without loaded model fails voice_synthesis_unavailable before reserving."""
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_studio_project(
            container,
            project_id="proj_tiny_live_reject",
            voice_provider="tiny_ava_v2",
        )
        runner = ModularPipelineRunner(container)
        with pytest.raises(PipelineExecutionError) as exc_info:
            await runner.run(
                "proj_tiny_live_reject",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_tiny_1"),
            )
        assert exc_info.value.code == "voice_synthesis_unavailable"
        with container.db.read_connection() as conn:
            ledger_cnt = conn.execute("SELECT COUNT(*) FROM credit_ledger").fetchone()[0]
            blob_cnt = conn.execute("SELECT COUNT(*) FROM media_blobs").fetchone()[0]
        assert ledger_cnt == 0
        assert blob_cnt == 0
    finally:
        await container.aclose()


async def test_pr46_r2_legacy_dry_mono_cas_reuse_and_invalidation(tmp_path: Path) -> None:
    """Pre-upgrade dry-mono ('flac'-keyed) projects hit CAS at 0 credits; edits/changes miss."""
    from persiancraft.core.cas import (
        build_semantic_audio_blocks,
        compute_legacy_dry_mono_cache_keys,
    )

    container = build_container(_make_settings(tmp_path))
    try:
        spec = _seed_studio_project(
            container,
            project_id="proj_r2_leg_hit",
            tts_suffix=" لگسی",
        )
        blocks = build_semantic_audio_blocks(spec)
        legacy_map = compute_legacy_dry_mono_cache_keys(spec, blocks)
        assert len(legacy_map) == len(blocks)

        # Seed every block under its pre-upgrade merge-base "flac" key.
        for blk in blocks:
            leg_key = legacy_map[blk.cache_key][0]
            container.cas.put_atomic(
                key=leg_key,
                audio_bytes=b"fLaC\x00\x00\x00\x22legacy_audio",
                alignment_dict={},
                meta_dict={
                    "provider": "elevenlabs_rest",
                    "model_id": blk.model_id,
                    "voice_id": blk.voice_id,
                    "output_format": "pcm_24000",
                },
                ext="flac",
                pinned=blk.is_hook_block,
            )

        runner = ModularPipelineRunner(container)
        synth_calls = 0

        def _forbid_synth(_block: AudioBlockSpec) -> bytes:
            nonlocal synth_calls
            synth_calls += 1
            raise AssertionError("legacy dry-mono CAS hit must not synthesize")

        res = await runner.run(
            "proj_r2_leg_hit",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=0,
                stitch_prosody=False,
                job_id="job_r2_leg_hit",
            ),
            synthesizer=_forbid_synth,
        )
        assert res.final_stage == JobStage.EXPORTED
        assert res.blocks_cached == len(blocks)
        assert res.blocks_synthesized == 0
        assert res.credits_spent == 0
        assert synth_calls == 0

        # Mismatched stored metadata (e.g. mp3_44100_128) MUST NOT reuse legacy entry.
        spec_bad = _seed_studio_project(
            container,
            project_id="proj_r2_leg_bad_fmt",
            tts_suffix=" فرمت",
        )
        bad_blocks = build_semantic_audio_blocks(spec_bad)
        bad_legacy_map = compute_legacy_dry_mono_cache_keys(spec_bad, bad_blocks)
        for blk in bad_blocks:
            leg_key = bad_legacy_map[blk.cache_key][0]
            container.cas.put_atomic(
                key=leg_key,
                audio_bytes=b"ID3\x04\x00" + b"\x00" * 32,
                alignment_dict={},
                meta_dict={
                    "provider": "elevenlabs_rest",
                    "model_id": blk.model_id,
                    "voice_id": blk.voice_id,
                    "output_format": "mp3_44100_128",
                },
                ext="mp3",
            )
        with pytest.raises(PipelineExecutionError) as exc_miss:
            await runner.run(
                "proj_r2_leg_bad_fmt",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=0,
                    stitch_prosody=False,
                    job_id="job_r2_leg_miss",
                ),
            )
        assert exc_miss.value.code == "expected_max_credits_exceeded"
    finally:
        await container.aclose()


async def test_pr46_r2_g711_ulaw_alaw_rejected_preflight_and_mocked_response_decodes(
    tmp_path: Path,
) -> None:
    """Explicit ulaw/alaw overrides fail pre-TTS; mocked G.711 output decodes to valid WAV/PCM."""
    import io
    import shutil
    import subprocess
    import wave

    from persiancraft.pipeline.runner import _normalize_synthesis_output, _sanitize_cas_ext

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        synth_calls = 0

        def _counting_synth(_blk: AudioBlockSpec) -> bytes:
            nonlocal synth_calls
            synth_calls += 1
            return b"fLaC\x00\x00\x00\x22never"

        # 1. Explicit ulaw_8000 & alaw_8000 overrides rejected BEFORE any billable request.
        for fmt in ("ulaw_8000", "alaw_8000"):
            pid = f"proj_r2_{fmt}"
            _seed_studio_project(container, project_id=pid, extensions={"output_format": fmt})
            with pytest.raises(PipelineExecutionError) as exc_info:
                await runner.run(
                    pid,
                    PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id=f"j_{fmt}"),
                    synthesizer=_counting_synth,
                )
            assert exc_info.value.code == "unsupported_output_format"
            assert exc_info.value.status_code == 422
        assert synth_calls == 0

        with pytest.raises(PipelineExecutionError) as exc_ext:
            _sanitize_cas_ext("ulaw_8000")
        assert exc_ext.value.code == "unsupported_output_format"

        # 2. Mocked G.711 responses decode cleanly to 8kHz mono PCM16 WAV (never raw under .flac).
        raw_ulaw = bytes([0xFF, 0x80, 0x00, 0x7F] * 40)
        raw_alaw = bytes([0xD5, 0xAA, 0x2A, 0x55] * 40)
        for fmt, raw_payload in (("ulaw_8000", raw_ulaw), ("alaw_8000", raw_alaw)):
            dec_bytes, _al, _cr, ext, meta = _normalize_synthesis_output(
                {"audio_bytes": raw_payload, "output_format": fmt},
                default_credits=10,
                default_ext="flac",
            )
            assert ext == "wav"
            assert meta["output_format"] == "wav"
            assert meta["decoded_from_output_format"] == fmt
            assert meta["sample_rate_hz"] == 8000
            assert meta["channels"] == 1
            with wave.open(io.BytesIO(dec_bytes), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 8000
                assert wf.getnframes() == len(raw_payload)

        # End-to-end runner with a mocked G.711 response produces a decodable CAS artifact.
        _seed_studio_project(container, project_id="proj_r2_g711_mock", tts_suffix=" جی۷۱۱")

        async def _mock_g711(_blk: AudioBlockSpec) -> dict[str, Any]:
            return {
                "audio_bytes": raw_ulaw,
                "output_format": "ulaw_8000",
                "alignment": {},
            }

        res = await runner.run(
            "proj_r2_g711_mock",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_g711_ok"),
            synthesizer=_mock_g711,
        )
        assert res.final_stage == JobStage.EXPORTED
        stored_path = Path(res.render_bundle["audio_blocks"][0]["audio_path"])
        assert stored_path.is_file()
        stored_bytes = stored_path.read_bytes()
        # Either valid RIFF/WAVE or valid RFC 9639 FLAC transcoded from decoded PCM16 WAV.
        assert stored_bytes.startswith(b"RIFF") or stored_bytes.startswith(b"fLaC")
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin:
            probe = subprocess.run(  # noqa: S603
                [ffmpeg_bin, "-v", "error", "-i", str(stored_path), "-f", "s16le", "pipe:1"],
                capture_output=True,
                check=False,
                timeout=15,
            )
            assert probe.returncode == 0
            assert len(probe.stdout) == len(raw_ulaw) * 2
    finally:
        await container.aclose()


async def test_pr46_r2_recovery_settlement_retry_on_cas_hit_and_multi_attempt_tracking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arch #1/#2 & #4: unsettled recovery retries on CAS hit; 2 paid attempts both settle."""
    from persiancraft.core.ledger import CreditGovernorError

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
        orig_put = container.cas.put_atomic
        orig_commit = container.ledger.commit

        # --- Case A: Recovery publishes CAS, then ledger.commit fails once; CAS hit settles! ---
        base_a = _seed_studio_project(
            container, project_id="proj_r2_settle_retry", tts_suffix=" الف"
        )
        spec_a = base_a.model_copy(update={"beats": [base_a.beats[0]]})
        container.db.upsert_project(
            project_id=spec_a.project_meta.id,
            title=spec_a.project_meta.title,
            status=spec_a.project_meta.status.value,
            spec_json=spec_a.model_dump_json(),
            brand_kit_id=spec_a.project_meta.brand_kit_id,
            ad_campaign_id=spec_a.project_meta.ad_campaign_id,
        )
        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down A")),
        )

        async def _synth_a(_blk: AudioBlockSpec) -> dict[str, Any]:
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22a",
                "alignment": {},
                "actual_credits": 9,
                "request_id": "req_settle_a",
                "history_item_id": "hist_settle_a",
                "ext": "flac",
            }

        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_r2_settle_retry",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_a1"),
                synthesizer=_synth_a,
            )

        # Simulate stale reconciliation releasing res_a at 0.
        with container.db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET status = 'RELEASED', actual_credits = 0 "
                "WHERE project_id = ?",
                ("proj_r2_settle_retry",),
            )

        monkeypatch.setattr(container.cas, "put_atomic", orig_put)
        recover_calls = {"n": 0}
        after_commit_events: list[dict[str, Any]] = []
        container.hooks.subscribe(
            HookEvent.AFTER_AUDIO_COMMIT,
            "r2_settle_spy",
            lambda payload: after_commit_events.append(dict(payload)),
        )

        async def _recover_a(ids: list[str], **_kw: Any) -> dict[str, Any]:
            recover_calls["n"] += 1
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22recovered_a",
                "content_type": "audio/flac",
                "credits_spent": 0,
                "recovered_ids": list(ids),
            }

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_a)

        # Fail ledger.commit ONCE after CAS publish -> must fail loudly & preserve recovery record!
        commit_fail_once = {"failed": False}

        def _flaky_commit(res_id: str, actual: int) -> None:
            if not commit_fail_once["failed"]:
                commit_fail_once["failed"] = True
                raise CreditGovernorError("transient ledger commit failure")
            return orig_commit(res_id, actual)

        monkeypatch.setattr(container.ledger, "commit", _flaky_commit)
        with pytest.raises(CreditGovernorError, match="transient ledger commit failure"):
            await runner.run(
                "proj_r2_settle_retry",
                PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_a2"),
            )
        assert recover_calls["n"] == 1
        assert len(after_commit_events) == 0

        # Retry: CAS hits, finishes pending settlement WITHOUT re-downloading or re-emitting hook!
        res_a3 = await runner.run(
            "proj_r2_settle_retry",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_a3"),
        )
        assert res_a3.final_stage == JobStage.EXPORTED
        assert res_a3.blocks_cached == 1
        assert recover_calls["n"] == 1
        assert len(after_commit_events) == 0
        with container.db.read_connection() as conn:
            row_a = conn.execute(
                "SELECT status, actual_credits FROM credit_ledger WHERE project_id = ?",
                ("proj_r2_settle_retry",),
            ).fetchone()
        assert row_a is not None
        assert row_a["status"] == "COMMITTED"
        assert int(row_a["actual_credits"]) == 9

        # --- Case B: Two independent paid attempts (hist_1 + req_2) BOTH settle cleanly! ---
        monkeypatch.setattr(container.ledger, "commit", orig_commit)
        base_b = _seed_studio_project(container, project_id="proj_r2_two_att", tts_suffix=" دو")
        spec_b = base_b.model_copy(update={"beats": [base_b.beats[0]]})
        container.db.upsert_project(
            project_id=spec_b.project_meta.id,
            title=spec_b.project_meta.title,
            status=spec_b.project_meta.status.value,
            spec_json=spec_b.model_dump_json(),
            brand_kit_id=spec_b.project_meta.brand_kit_id,
            ad_campaign_id=spec_b.project_meta.ad_campaign_id,
        )
        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down B1")),
        )

        async def _synth_b1(_blk: AudioBlockSpec) -> dict[str, Any]:
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22b1",
                "alignment": {},
                "actual_credits": 6,
                "request_id": "req_b1",
                "history_item_id": "hist_b1",
                "ext": "flac",
            }

        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_r2_two_att",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b1"),
                synthesizer=_synth_b1,
            )

        # Retry 1: history download 503s -> replacement returns ONLY request_id -> CAS down B2!
        async def _recover_503(_ids: list[str], **_kw: Any) -> dict[str, Any]:
            raise RuntimeError("HTTP 503")

        async def _synth_b2_req_only(_blk: AudioBlockSpec) -> dict[str, Any]:
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22b2",
                "alignment": {},
                "actual_credits": 7,
                "request_id": "req_b2_only",
                "ext": "flac",
            }

        import httpx as _httpx

        async def _recover_404_b2(_ids: list[str], **_kw: Any) -> dict[str, Any]:
            req = _httpx.Request("POST", "https://api.elevenlabs.io/v1/history/download")
            resp = _httpx.Response(404, request=req, text="Not Found")
            raise _httpx.HTTPStatusError("404 Not Found", request=req, response=resp)

        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_404_b2)
        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_r2_two_att",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_b2"),
                synthesizer=_synth_b2_req_only,
            )

        # Simulate stale reconciliation releasing BOTH reservations at 0.
        with container.db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET status = 'RELEASED', actual_credits = 0 "
                "WHERE project_id = ?",
                ("proj_r2_two_att",),
            )

        # Restore CAS & history -> recovery succeeds at 0 new credits AND settles BOTH 6 & 7!
        monkeypatch.setattr(container.cas, "put_atomic", orig_put)
        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_a)
        res_b3 = await runner.run(
            "proj_r2_two_att",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_b3"),
        )
        assert res_b3.final_stage == JobStage.EXPORTED
        with container.db.read_connection() as conn:
            rows_b = conn.execute(
                "SELECT status, actual_credits FROM credit_ledger "
                "WHERE project_id = ? ORDER BY created_at ASC",
                ("proj_r2_two_att",),
            ).fetchall()
        assert len(rows_b) == 2
        assert [(r["status"], int(r["actual_credits"])) for r in rows_b] == [
            ("COMMITTED", 6),
            ("COMMITTED", 7),
        ]
    finally:
        await container.aclose()


async def test_pr46_r2_unrestricted_vs_strict_qa_license_policy_parity(tmp_path: Path) -> None:
    """Inline #5: real-photo without TASL passes BOTH preflight & final QA in unrestricted mode."""
    import struct
    import zlib

    def _tiny_png() -> bytes:
        def _chunk(tag: bytes, data: bytes) -> bytes:
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0)
        raw = b"".join(b"\x00" + b"\x10\x20\x30\xff" * 4 for _ in range(4))
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(raw))
            + _chunk(b"IEND", b"")
        )

    # 1. Unrestricted mode: passes preflight AND final QA critic with R09 downgraded to INFO.
    c_unr = build_container(
        _make_settings(tmp_path / "unr").model_copy(update={"unrestricted_licenses": True})
    )
    try:
        photo_dir = c_unr.settings.resolved_assets_dir() / "uploads"
        photo_dir.mkdir(parents=True, exist_ok=True)
        (photo_dir / "hero.png").write_bytes(_tiny_png())
        _seed_studio_project(
            c_unr,
            project_id="proj_r2_unr_qa",
            extra_beat_fields={
                "visual_mode": "real_photo",
                "asset_refs": ["uploads/hero.png"],
                "tasl_attributions": [],
            },
        )
        runner_unr = ModularPipelineRunner(c_unr)
        res_unr = await runner_unr.run(
            "proj_r2_unr_qa",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_unr_qa"),
            synthesizer=lambda _b: b"fLaC\x00\x00\x00\x22audio",
        )
        assert res_unr.final_stage == JobStage.EXPORTED
        assert res_unr.qa_passed is True
        critic_issues = res_unr.render_bundle["qa"]["critic"]["issues"]
        r09_issues = [i for i in critic_issues if i["rule_id"] == "R09_TASL_LICENSE_GUARD"]
        assert r09_issues and all(i["severity"] == "INFO" for i in r09_issues)
    finally:
        await c_unr.aclose()

    # 2. Strict mode: blocks real-photo without TASL in Phase 1 BEFORE paid synthesis!
    c_strict = build_container(
        _make_settings(tmp_path / "strict").model_copy(update={"unrestricted_licenses": False})
    )
    try:
        photo_dir = c_strict.settings.resolved_assets_dir() / "uploads"
        photo_dir.mkdir(parents=True, exist_ok=True)
        (photo_dir / "hero.png").write_bytes(_tiny_png())
        _seed_studio_project(
            c_strict,
            project_id="proj_r2_strict_qa",
            extra_beat_fields={
                "visual_mode": "real_photo",
                "asset_refs": ["uploads/hero.png"],
                "tasl_attributions": [],
            },
        )
        strict_synth_calls = 0

        def _strict_synth(_b: AudioBlockSpec) -> bytes:
            nonlocal strict_synth_calls
            strict_synth_calls += 1
            return b"fLaC\x00\x00\x00\x22never"

        runner_strict = ModularPipelineRunner(c_strict)
        with pytest.raises(PipelineExecutionError) as exc_strict:
            await runner_strict.run(
                "proj_r2_strict_qa",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_str_qa"),
                synthesizer=_strict_synth,
            )
        assert exc_strict.value.code == "linter_failed"
        assert strict_synth_calls == 0
    finally:
        await c_strict.aclose()


async def test_pr46_r2_human_mic_snapshot_prevents_toctou_and_passes_compensate_delay(
    tmp_path: Path,
) -> None:
    """Inline #6 & Minor 2633: mic swap during BEFORE_TTS_SPEND cannot corrupt CAS; -D obeys cfg."""
    import stat
    import struct
    import wave

    def _make_wav(path: Path, sample_val: int) -> bytes:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(struct.pack("<480h", *([sample_val] * 480)))
        return path.read_bytes()

    container = build_container(_make_settings(tmp_path))
    try:
        mic_dir = container.settings.resolved_assets_dir() / "mic"
        mic_dir.mkdir(parents=True, exist_ok=True)
        mic_wav = mic_dir / "take.wav"
        take1_bytes = _make_wav(mic_wav, 1111)

        args_log = tmp_path / "df_args.txt"
        fake_df = tmp_path / "deep-filter"
        fake_df.write_text(
            "#!/bin/sh\n"
            f'printf "%s\\n" "$@" > "{args_log}"\n'
            "OUT_DIR=''\n"
            "while [ $# -gt 0 ]; do\n"
            '  case "$1" in\n'
            '    -o) OUT_DIR="$2"; shift 2 ;;\n'
            "    -a) shift 2 ;;\n"
            "    -D|--) shift ;;\n"
            '    *) IN_FILE="$1"; shift ;;\n'
            "  esac\n"
            "done\n"
            'cp "$IN_FILE" "$OUT_DIR/$(basename "$IN_FILE")"\n',
            encoding="utf-8",
        )
        fake_df.chmod(fake_df.stat().st_mode | stat.S_IXUSR)

        df_plugin = container.registry.get("human_deepfilter")
        df_plugin.manifest.config.update(
            {
                "deepfilter_bin": str(fake_df),
                "attenuation_limit_db": 12,
                "compensate_delay": False,
            }
        )
        container.registry.configure("human_deepfilter", enabled=True)
        _seed_studio_project(
            container,
            project_id="proj_r2_mic_toctou",
            voice_provider="human_deepfilter",
            extensions={"human_mic_path": "mic/take.wav"},
        )

        # Swap mic_wav to a completely different take inside BEFORE_TTS_SPEND!
        def _swap_mic_file(_payload: dict[str, Any]) -> None:
            _make_wav(mic_wav, 9999)

        container.hooks.subscribe(HookEvent.BEFORE_TTS_SPEND, "swap_mic_hook", _swap_mic_file)
        runner = ModularPipelineRunner(container)
        res = await runner.run(
            "proj_r2_mic_toctou",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_mic_toctou"),
        )
        assert res.final_stage == JobStage.EXPORTED
        # DeepFilterNet denoised the EXACT preflight bytes (take1_bytes), NOT the swapped 9999 file!
        denoised_path = Path(res.render_bundle["human_mic_denoised_path"])
        assert denoised_path.read_bytes() == take1_bytes
        # And compensate_delay=False omitted '-D' while passing '-a 12'!
        logged_argv = args_log.read_text(encoding="utf-8").splitlines()
        assert "-D" not in logged_argv
        assert "-a" in logged_argv and logged_argv[logged_argv.index("-a") + 1] == "12"
    finally:
        await container.aclose()


async def test_pr46_r2_request_id_recovery_zero_budget_and_incomplete_lookup_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inline #7 & #9: request_id-only recovers at 0 budget; incomplete pagination fails closed."""
    from persiancraft.providers.voice.elevenlabs_rest import HistoryLookupIncompleteError

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
        orig_put = container.cas.put_atomic

        base = _seed_studio_project(container, project_id="proj_r2_req_zero", tts_suffix=" صفر")
        spec_1b = base.model_copy(update={"beats": [base.beats[0]]})
        container.db.upsert_project(
            project_id=spec_1b.project_meta.id,
            title=spec_1b.project_meta.title,
            status=spec_1b.project_meta.status.value,
            spec_json=spec_1b.model_dump_json(),
            brand_kit_id=spec_1b.project_meta.brand_kit_id,
            ad_campaign_id=spec_1b.project_meta.ad_campaign_id,
        )

        monkeypatch.setattr(
            container.cas,
            "put_atomic",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("cas down req zero")),
        )

        async def _synth_req_only(_blk: AudioBlockSpec) -> dict[str, Any]:
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22req0",
                "alignment": {},
                "actual_credits": 5,
                "request_id": "req_zero_only_0",
                "ext": "flac",
            }

        with pytest.raises(PipelineExecutionError):
            await runner.run(
                "proj_r2_req_zero",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_rz_1"),
                synthesizer=_synth_req_only,
            )

        monkeypatch.setattr(container.cas, "put_atomic", orig_put)

        # 1. Incomplete history lookup fails closed (503) and NEVER re-bills even with budget=500!
        synth_rebill_calls = 0

        def _forbid_rebill(_blk: AudioBlockSpec) -> bytes:
            nonlocal synth_rebill_calls
            synth_rebill_calls += 1
            return b"fLaC\x00\x00\x00\x22rebill"

        async def _resolve_incomplete(_req: str, **_kw: Any) -> str | None:
            raise HistoryLookupIncompleteError("pagination truncated at max_pages")

        monkeypatch.setattr(voice_plugin, "resolve_history_item_id", _resolve_incomplete)
        with pytest.raises(PipelineExecutionError) as exc_inc:
            await runner.run(
                "proj_r2_req_zero",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_rz_inc"),
                synthesizer=_forbid_rebill,
            )
        assert exc_inc.value.code == "history_recovery_incomplete"
        assert synth_rebill_calls == 0

        # 2. Definitive miss (None) still enforces expected_max_credits=0 budget guard!
        async def _resolve_none(_req: str, **_kw: Any) -> str | None:
            return None

        monkeypatch.setattr(voice_plugin, "resolve_history_item_id", _resolve_none)
        with pytest.raises(PipelineExecutionError) as exc_budget:
            await runner.run(
                "proj_r2_req_zero",
                PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_rz_none"),
                synthesizer=_forbid_rebill,
            )
        assert exc_budget.value.code == "expected_max_credits_exceeded"
        assert synth_rebill_calls == 0

        # 3. Valid resolution recovers cleanly at expected_max_credits=0 and settles reservation!
        async def _resolve_ok(req: str, **_kw: Any) -> str | None:
            return "hist_zero_resolved" if req == "req_zero_only_0" else None

        async def _recover_ok(ids: list[str], **_kw: Any) -> dict[str, Any]:
            assert ids == ["hist_zero_resolved"]
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22recovered_zero",
                "content_type": "audio/flac",
                "credits_spent": 0,
                "recovered_ids": list(ids),
            }

        monkeypatch.setattr(voice_plugin, "resolve_history_item_id", _resolve_ok)
        monkeypatch.setattr(voice_plugin, "recover_history_audio", _recover_ok)
        res_zero = await runner.run(
            "proj_r2_req_zero",
            PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_rz_ok"),
            synthesizer=_forbid_rebill,
        )
        assert res_zero.final_stage == JobStage.EXPORTED
        assert res_zero.credits_spent == 0
        assert synth_rebill_calls == 0
    finally:
        await container.aclose()


async def test_pr46_r2_missing_matting_input_rejected_pre_tts_and_dry_run_skips(
    tmp_path: Path,
) -> None:
    """Inline #8: live beat with needs_matting=True + missing file fails pre-TTS; dry-run skips."""
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_studio_project(
            container,
            project_id="proj_r2_missing_matte",
            extra_beat_fields={
                "scene_props": {
                    "needs_matting": True,
                    "image_url": "uploads/missing_subject.png",
                }
            },
        )
        runner = ModularPipelineRunner(container)
        synth_calls = 0

        def _counting_synth(_b: AudioBlockSpec) -> bytes:
            nonlocal synth_calls
            synth_calls += 1
            return b"fLaC\x00\x00\x00\x22never"

        # 1. Live run rejects missing matting input BEFORE paid TTS.
        with pytest.raises(PipelineExecutionError) as exc_live:
            await runner.run(
                "proj_r2_missing_matte",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_mat_live"),
                synthesizer=_counting_synth,
            )
        assert exc_live.value.code == "still_matting_input_missing"
        assert exc_live.value.status_code == 422
        assert synth_calls == 0

        # 2. Dry run succeeds with an explicit nonblocking skip entry.
        dry_res = await runner.run(
            "proj_r2_missing_matte",
            PipelineRunOptions(dry_run=True, job_id="job_mat_dry"),
        )
        assert dry_res.final_stage == JobStage.QA_PASS
        matting_res = dry_res.render_bundle["matting_results"]
        assert len(matting_res) == 1
        assert matting_res[0]["ok"] is False
        assert matting_res[0]["skipped_dry_run"] is True
        assert matting_res[0]["reason"] == "still_matting_input_missing"
    finally:
        await container.aclose()


async def test_pr46_r2_aligner_fallback_source_preserved_on_timeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Minor runner.py:2349: preserve drift_fallback aligner label on project timeline."""
    from persiancraft.core.domain import WordTimelineV1, WordTiming

    container = build_container(_make_settings(tmp_path))
    try:
        _seed_studio_project(container, project_id="proj_r2_align_src")
        aligner = container.registry.resolve(PluginKind.ALIGNER)
        monkeypatch.setattr(
            aligner,
            "align",
            lambda _audio, _text, **_kw: WordTimelineV1(
                source_aligner="mms_q8_onnx:drift_fallback",
                total_duration_ms=1000,
                words=[WordTiming(word="سلام", display_word="سلام", start_ms=0, end_ms=500)],
            ),
        )
        runner = ModularPipelineRunner(container)
        res = await runner.run(
            "proj_r2_align_src",
            PipelineRunOptions(dry_run=True, job_id="job_align_src"),
        )
        assert res.final_stage == JobStage.QA_PASS
        assert res.render_bundle["word_timeline"]["source_aligner"] == "mms_q8_onnx:drift_fallback"
    finally:
        await container.aclose()


async def test_v7_wave4_phase1_cost_gated_preflight_blocks_before_any_spend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 1 gates (QA, exporter, -use_editlist, VideoGen validate & caps) fire at 0 spend."""
    synth_calls = [0]

    def _forbid_synth(block: AudioBlockSpec) -> bytes:
        synth_calls[0] += 1
        raise AssertionError(
            f"TTS must not be called when Phase 1 fails (block {block.block_index})"
        )

    # 1. Failing QA critic (WCAG R11 low-contrast thumbnail) rejects in Phase 1 at 0 credits!
    c_qa = build_container(_make_settings(tmp_path / "p1_qa"))
    try:
        _seed_studio_project(
            c_qa,
            project_id="proj_p1_qa",
            extensions={"thumbnail_colors": {"fg_rgb": [128, 128, 128], "bg_rgb": [132, 132, 132]}},
        )
        r_qa = ModularPipelineRunner(c_qa)
        with pytest.raises(PipelineExecutionError) as exc_qa:
            await r_qa.run(
                "proj_p1_qa",
                PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_p1_qa"),
                synthesizer=_forbid_synth,
            )
        assert exc_qa.value.status_code == 422
        assert exc_qa.value.code == "qa_critic_failed"
        assert synth_calls[0] == 0
        assert c_qa.ledger.daily_spent_or_reserved() == 0
    finally:
        await c_qa.aclose()

    # 2. Missing publish-sheet export provider rejects in Phase 1 at 0 credits!
    c_exp = build_container(_make_settings(tmp_path / "p1_exp"))
    try:
        _seed_studio_project(c_exp, project_id="proj_p1_exp")
        for mf in c_exp.registry.list_manifests(kind=PluginKind.EXPORT, enabled_only=False):
            c_exp.registry.configure(mf.id, enabled=False)
        r_exp = ModularPipelineRunner(c_exp)
        with pytest.raises(PipelineExecutionError) as exc_exp:
            await r_exp.run(
                "proj_p1_exp",
                PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_p1_exp"),
                synthesizer=_forbid_synth,
            )
        assert exc_exp.value.status_code == 400
        assert exc_exp.value.code == "export_provider_unavailable"
        assert synth_calls[0] == 0
        assert c_exp.ledger.daily_spent_or_reserved() == 0
    finally:
        await c_exp.aclose()

    # 3. Forbidden -use_editlist flag from RenderBackend rejects in Phase 1 at 0 credits!
    c_ed = build_container(_make_settings(tmp_path / "p1_editlist"))
    try:
        _seed_studio_project(c_ed, project_id="proj_p1_ed")
        render_plugin = c_ed.registry.resolve(PluginKind.RENDER)
        monkeypatch.setattr(
            render_plugin,
            "build_ffmpeg_args",
            lambda *_a, **_kw: ["ffmpeg", "-use_editlist", "0", "out.mp4"],
        )
        r_ed = ModularPipelineRunner(c_ed)
        with pytest.raises(PipelineExecutionError) as exc_ed:
            await r_ed.run(
                "proj_p1_ed",
                PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_p1_ed"),
                synthesizer=_forbid_synth,
            )
        assert exc_ed.value.status_code == 422
        assert exc_ed.value.code == "forbidden_ffmpeg_flag"
        assert synth_calls[0] == 0
        assert c_ed.ledger.daily_spent_or_reserved() == 0
    finally:
        await c_ed.aclose()

    # 4. VideoGen validate_request() failure & aggregate CreditLedger caps reject in Phase 1!
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-p1-test-key")
    c_vg = build_container(
        _make_settings(tmp_path / "p1_vg").model_copy(
            update={"video_budget_enabled": True, "video_max_credits_per_job": 10000}
        )
    )
    try:
        # 4a. Invalid VideoGen beat (i2v missing first_frame) fails in Phase 1 at 0 TTS/video calls
        bad_vg_manifest = {
            "subject_id": "p1_vg_bad",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "b0",
                    "duration_s": 5.0,
                    "mode": "i2v",
                    "provider_id": "wavespeed",
                    "prompt": "missing conditioning frame",
                }
            ],
        }
        _seed_studio_project(
            c_vg,
            project_id="proj_p1_vg_bad",
            extensions={"shot_manifest": bad_vg_manifest},
        )
        r_vg = ModularPipelineRunner(c_vg)
        with pytest.raises(PipelineExecutionError) as exc_vg_bad:
            await r_vg.run(
                "proj_p1_vg_bad",
                PipelineRunOptions(dry_run=False, expected_max_credits=10000, job_id="job_vg_bad"),
                synthesizer=_forbid_synth,
            )
        assert exc_vg_bad.value.status_code == 422
        assert exc_vg_bad.value.code == "videogen_preflight_invalid"
        assert synth_calls[0] == 0
        assert c_vg.ledger.daily_spent_or_reserved() == 0
        assert c_vg.ledger.daily_spent_or_reserved(spend_category="video_gen") == 0

        # 4b. Valid VideoGen beat whose combined Audio+Video credits exceed expected_max_credits
        good_vg_manifest = {
            "subject_id": "p1_vg_cap",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "b0",
                    "duration_s": 5.0,
                    "mode": "t2v",
                    "provider_id": "wavespeed",
                    "prompt": "3D turbofan cutaway",
                }
            ],
        }
        _seed_studio_project(
            c_vg,
            project_id="proj_p1_vg_cap",
            extensions={"shot_manifest": good_vg_manifest},
        )
        dry_vg = await r_vg.run(
            "proj_p1_vg_cap",
            PipelineRunOptions(dry_run=True, job_id="job_vg_cap_dry"),
        )
        video_only_est = int(dry_vg.render_bundle["video_gen_plates"]["video_credits_estimated"])
        audio_only_est = int(dry_vg.credits_estimated) - video_only_est
        assert audio_only_est > 0
        assert video_only_est > 0
        # Limit is >= each individual estimate and strictly < their sum, proving BOTH are summed!
        combined_only_limit = max(audio_only_est, video_only_est)
        assert combined_only_limit < audio_only_est + video_only_est
        with pytest.raises(PipelineExecutionError) as exc_vg_cap:
            await r_vg.run(
                "proj_p1_vg_cap",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=combined_only_limit,
                    job_id="job_vg_cap",
                ),
                synthesizer=_forbid_synth,
            )
        assert exc_vg_cap.value.status_code == 409
        assert exc_vg_cap.value.code == "expected_max_credits_exceeded"
        assert exc_vg_cap.value.details["audio_credits_estimated"] == audio_only_est
        assert exc_vg_cap.value.details["video_credits_estimated"] == video_only_est
        assert exc_vg_cap.value.details["credits_estimated"] == audio_only_est + video_only_est
        assert synth_calls[0] == 0
        assert c_vg.ledger.daily_spent_or_reserved() == 0
        assert c_vg.ledger.daily_spent_or_reserved(spend_category="video_gen") == 0
    finally:
        await c_vg.aclose()


async def test_v7_wave4_narrowed_heavy_lock_videogen_wiring_and_cli_lazy_cold_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify narrowed heavy lock, runner plate_bridge wiring, and lazy CLI materialize-plates."""
    import subprocess
    import sys

    container = build_container(_make_settings(tmp_path / "narrow_lock"))
    try:
        _seed_studio_project(container, project_id="proj_narrow_lock")
        runner = ModularPipelineRunner(container)

        lock_states: dict[str, str | None] = {}

        def _spy_before_render(payload: dict[str, Any]) -> dict[str, Any]:
            lock_states["before_render"] = container.governor._active_stage
            return payload

        container.hooks.subscribe(
            HookEvent.BEFORE_RENDER, "spy_heavy_lock", _spy_before_render, priority=10
        )

        orig_align = runner._align_all_blocks

        def _spy_align(*args: Any, **kwargs: Any) -> Any:
            lock_states["align"] = container.governor._active_stage
            return orig_align(*args, **kwargs)

        monkeypatch.setattr(runner, "_align_all_blocks", _spy_align)

        qa_plugin = container.registry.resolve(PluginKind.QA_CRITIC)
        orig_eval = qa_plugin.evaluate

        def _spy_eval(spec_arg: Any, graph_arg: Any) -> Any:
            lock_states["qa_evaluate"] = container.governor._active_stage
            return orig_eval(spec_arg, graph_arg)

        monkeypatch.setattr(qa_plugin, "evaluate", _spy_eval)

        res = await runner.run(
            "proj_narrow_lock",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_narrow_1"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"nl-{b.block_index}".encode(),
        )
        assert res.final_stage == JobStage.EXPORTED
        assert lock_states["align"] == "align"
        assert lock_states["qa_evaluate"] is None
        assert lock_states["before_render"] is None

        # Wire shot_manifest in runner.py: live run invokes materialize_shot_manifest_plates
        # and binds video_plate_url onto matching beats!
        from persiancraft.providers.video_gen import plate_bridge as pb_mod

        called_manifests: list[dict[str, Any]] = []

        async def _fake_materialize(
            manifest_in: Any,
            _cont: Any,
            opts: Any,
            **_kw: Any,
        ) -> dict[str, Any]:
            called_manifests.append(dict(manifest_in))
            out_plate = opts.output_dir / "b0.mp4"
            out_plate.parent.mkdir(parents=True, exist_ok=True)
            out_plate.write_bytes(b"\x00\x00\x00\x18ftypisom")
            return {
                "project_id": opts.project_id,
                "subject_id": "runner_wired",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "blender_local",
                        "model_id": "blender_4_5_cutaway",
                        "cas_hit": False,
                        "credits_spent": 0,
                        "plate_mp4": str(out_plate),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _fake_materialize)
        local_src_video = tmp_path / "narrow_lock" / "b0_local_src.mp4"
        local_src_video.parent.mkdir(parents=True, exist_ok=True)
        local_src_video.write_bytes(b"\x00\x00\x00\x18ftypisom")
        local_manifest = {
            "subject_id": "runner_wired",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "b0",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": str(local_src_video),
                    "prompt": "3D wired shot",
                }
            ],
        }
        _seed_studio_project(
            container,
            project_id="proj_vg_wired",
            extensions={"shot_manifest": local_manifest, "video_gen_run_qa": False},
        )
        res_wired = await runner.run(
            "proj_vg_wired",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_vg_wired"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"vgw-{b.block_index}".encode(),
        )
        assert res_wired.final_stage == JobStage.EXPORTED
        assert len(called_manifests) == 1
        assert res_wired.render_bundle["video_gen_plates"]["subject_id"] == "runner_wired"
        b0_bundle = next(b for b in res_wired.render_bundle["beats"] if b["id"] == "b0")
        assert b0_bundle["scene_props"]["video_plate_url"].endswith("b0.mp4")
    finally:
        await container.aclose()

    # CLI cold-start gate: importing persiancraft.cli MUST NOT pull heavy runtime modules!
    repo_root = Path(__file__).resolve().parents[1]
    probe = (
        "import sys, persiancraft.cli; "
        "forbidden = ('httpx', 'argon2', 'fastapi', 'pydantic', "
        "'persiancraft.pipeline.runner', 'persiancraft.providers.video_gen.plate_bridge'); "
        "leaked = [m for m in forbidden if m in sys.modules]; "
        "assert not leaked, f'Cold-start leak: {leaked}'; "
        "args = persiancraft.cli._build_parser().parse_args("
        "['materialize-plates', 'm.json', '--project', 'p1', '--output-dir', '/tmp/o']); "
        "assert args.cmd == 'materialize-plates'; "
        "print('CLI_LAZY_OK')"
    )
    proc = subprocess.run(  # noqa: S603 - fixed local python probe
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLI_LAZY_OK" in proc.stdout


async def test_v7_wave4_b3_b5_phase1_preflight_checks_configured_and_runpod_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3 + B5: Phase 1 preflight rejects unconfigured cloud adapters & missing RunPod workflow."""
    synth_calls = [0]

    def _forbid_synth(_block: Any) -> bytes:
        synth_calls[0] += 1
        raise AssertionError("TTS synthesizer must NOT be called when Phase 1 preflight fails")

    # 1. B3 (explicit): Unconfigured wavespeed fails in Phase 1 with 0 TTS calls & 0 ledger rows
    monkeypatch.delenv("WAVESPEED_API_KEY", raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    monkeypatch.delenv("HIGGSFIELD_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    c_unconf = build_container(
        _make_settings(tmp_path / "b3_unconf").model_copy(
            update={"video_budget_enabled": True, "video_max_credits_per_job": 10000}
        )
    )
    try:
        _seed_studio_project(
            c_unconf,
            project_id="proj_b3_explicit",
            extensions={
                "shot_manifest": {
                    "subject_id": "b3_exp",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "provider_id": "wavespeed",
                            "prompt": "unconfigured explicit wavespeed",
                        }
                    ],
                }
            },
        )
        r_unconf = ModularPipelineRunner(c_unconf)
        with pytest.raises(PipelineExecutionError) as exc_exp:
            await r_unconf.run(
                "proj_b3_explicit",
                PipelineRunOptions(dry_run=False, expected_max_credits=10000, job_id="job_b3_exp"),
                synthesizer=_forbid_synth,
            )
        assert exc_exp.value.status_code == 422
        assert exc_exp.value.code == "videogen_provider_unconfigured"
        assert synth_calls[0] == 0
        assert c_unconf.ledger.daily_spent_or_reserved() == 0
        assert c_unconf.ledger.daily_spent_or_reserved(spend_category="video_gen") == 0
    finally:
        await c_unconf.aclose()

    # 2. B3 (static implicit): Unconfigured default_cloud_provider falls back to blender_local
    # and fails Phase 1 preflight before TTS when no local source_video/plate_path is supplied.
    monkeypatch.delenv("WAVESPEED_API_KEY", raising=False)
    c_dyn = build_container(
        _make_settings(tmp_path / "b3_dyn").model_copy(
            update={"video_budget_enabled": True, "video_max_credits_per_job": 10000}
        )
    )
    try:
        # Disable dynamic cost routing so implicit "auto" checks default_cloud_provider
        # readiness -> routes to blender_local -> Phase 1 rejects missing local source before TTS!
        assert c_dyn.video_providers_catalog is not None
        static_cat = c_dyn.video_providers_catalog.model_copy(
            update={
                "routing_policy": c_dyn.video_providers_catalog.routing_policy.model_copy(
                    update={"enable_dynamic_cost_routing": False}
                )
            }
        )
        monkeypatch.setattr(c_dyn, "video_providers_catalog", static_cat)
        _seed_studio_project(
            c_dyn,
            project_id="proj_b3_dyn",
            extensions={
                "shot_manifest": {
                    "subject_id": "b3_dyn",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "provider_id": "auto",
                            "prompt": "implicit routed unconfigured beat",
                        }
                    ],
                }
            },
        )
        r_dyn = ModularPipelineRunner(c_dyn)
        with pytest.raises(PipelineExecutionError) as exc_dyn:
            await r_dyn.run(
                "proj_b3_dyn",
                PipelineRunOptions(dry_run=False, expected_max_credits=10000, job_id="job_b3_dyn"),
                synthesizer=_forbid_synth,
            )
        assert exc_dyn.value.status_code == 422
        assert exc_dyn.value.code == "videogen_local_source_missing"
        assert synth_calls[0] == 0
        assert c_dyn.ledger.daily_spent_or_reserved() == 0
        assert c_dyn.ledger.daily_spent_or_reserved(spend_category="video_gen") == 0
    finally:
        await c_dyn.aclose()

    # 3. B5: Configured RunPod beat missing provider_params.workflow fails in Phase 1 (0 TTS!)
    monkeypatch.setenv("RUNPOD_API_KEY", "rp-b5-test-key")
    c_rp = build_container(
        _make_settings(tmp_path / "b5_rp").model_copy(
            update={"video_budget_enabled": True, "video_max_credits_per_job": 10000}
        )
    )
    try:
        rp_adapter = c_rp.registry.get("runpod_comfy")
        monkeypatch.setattr(
            rp_adapter,
            "effective_base_url",
            lambda: "https://api.runpod.ai/v2/ep-b5-test",
        )
        assert rp_adapter.is_configured() is True  # type: ignore[attr-defined]
        _seed_studio_project(
            c_rp,
            project_id="proj_b5_rp_nowf",
            extensions={
                "shot_manifest": {
                    "subject_id": "b5_rp",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "provider_id": "runpod_comfy",
                            "prompt": "missing runpod workflow",
                        }
                    ],
                }
            },
        )
        r_rp = ModularPipelineRunner(c_rp)
        with pytest.raises(PipelineExecutionError) as exc_rp:
            await r_rp.run(
                "proj_b5_rp_nowf",
                PipelineRunOptions(dry_run=False, expected_max_credits=10000, job_id="job_b5_rp"),
                synthesizer=_forbid_synth,
            )
        assert exc_rp.value.status_code == 422
        assert exc_rp.value.code == "videogen_preflight_invalid"
        assert "workflow" in str(exc_rp.value).lower()
        assert synth_calls[0] == 0
        assert c_rp.ledger.daily_spent_or_reserved() == 0
        assert c_rp.ledger.daily_spent_or_reserved(spend_category="video_gen") == 0
    finally:
        await c_rp.aclose()


async def test_v7_wave4_m1_runner_hud_anchors_key_containment_and_error_wrapping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: Runner sets hud_anchors_json, checks plates_dir containment & wraps bridge errors."""
    from persiancraft.core.ledger import CreditGovernorError
    from persiancraft.providers.video_gen import plate_bridge as pb_mod

    container = build_container(_make_settings(tmp_path / "m1_runner"))
    try:
        runner = ModularPipelineRunner(container)
        m1_local_src = tmp_path / "m1_runner" / "b0_local_src.mp4"
        m1_local_src.parent.mkdir(parents=True, exist_ok=True)
        m1_local_src.write_bytes(b"\x00\x00\x00\x18ftypisom")
        local_manifest = {
            "subject_id": "m1_wired",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "b0",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": str(m1_local_src),
                    "prompt": "3D anchors wired shot",
                }
            ],
        }

        # 1. Anchors JSON written under _HUD_ANCHOR_PROP_KEY ("hud_anchors_json") & rewritten
        async def _fake_mat_with_anchors(
            _manifest_in: Any,
            _cont: Any,
            opts: Any,
            **_kw: Any,
        ) -> dict[str, Any]:
            out_plate = opts.output_dir / "b0.mp4"
            out_anchors = opts.output_dir / "b0_anchors.json"
            out_plate.parent.mkdir(parents=True, exist_ok=True)
            out_plate.write_bytes(b"\x00\x00\x00\x18ftypisom")
            out_anchors.write_text('{"frames": []}', encoding="utf-8")
            return {
                "project_id": opts.project_id,
                "subject_id": "m1_wired",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "blender_local",
                        "model_id": "blender_4_5_cutaway",
                        "cas_hit": False,
                        "credits_spent": 0,
                        "plate_mp4": str(out_plate),
                        "anchors_json": str(out_anchors),
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _fake_mat_with_anchors)
        _seed_studio_project(
            container,
            project_id="proj_m1_anchors",
            extensions={"shot_manifest": local_manifest, "video_gen_run_qa": False},
        )
        res_ok = await runner.run(
            "proj_m1_anchors",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m1_anc"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m1a-{b.block_index}".encode(),
        )
        assert res_ok.final_stage == JobStage.EXPORTED
        b0_bundle = next(b for b in res_ok.render_bundle["beats"] if b["id"] == "b0")
        assert "anchors_json" not in b0_bundle["scene_props"]
        assert b0_bundle["scene_props"]["hud_anchors_json"].startswith("/assets/plates/")
        assert b0_bundle["scene_props"]["hud_anchors_json"].endswith("b0_anchors.json")
        assert any(
            k.endswith("b0_anchors.json") for k in res_ok.render_bundle["assets"]
        )

        # 2. Unhandled plate_bridge RuntimeError -> FAILED + PipelineExecutionError
        async def _boom_mat(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise RuntimeError("bridge exploded with token=sk_secret_value_1234567890")

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _boom_mat)
        _seed_studio_project(
            container,
            project_id="proj_m1_boom",
            extensions={"shot_manifest": local_manifest, "video_gen_run_qa": False},
        )
        with pytest.raises(PipelineExecutionError) as exc_boom:
            await runner.run(
                "proj_m1_boom",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m1_boom"),
                synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m1b-{b.block_index}".encode(),
            )
        assert "sk_secret_value_1234567890" not in str(exc_boom.value)
        boom_steps = {s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_m1_boom")}
        assert boom_steps["videogen_plates"] == JobStage.FAILED.value

        # 3. CreditGovernorError from plate_bridge preserved cleanly & checkpoints JobStage.FAILED
        async def _gov_mat(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise CreditGovernorError("video credit cap exceeded")

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _gov_mat)
        _seed_studio_project(
            container,
            project_id="proj_m1_gov",
            extensions={"shot_manifest": local_manifest, "video_gen_run_qa": False},
        )
        with pytest.raises(CreditGovernorError, match="video credit cap exceeded"):
            await runner.run(
                "proj_m1_gov",
                PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m1_gov"),
                synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m1g-{b.block_index}".encode(),
            )
        gov_steps = {s["step_key"]: s["stage"] for s in container.db.get_job_steps("job_m1_gov")}
        assert gov_steps["videogen_plates"] == JobStage.FAILED.value

        # 4. Defense-in-depth plates_dir containment blocks symlink escape before bridge call
        bridge_called = [0]

        async def _never_mat(*_a: Any, **_kw: Any) -> dict[str, Any]:
            bridge_called[0] += 1
            return {"shots": []}

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _never_mat)
        outside_dir = tmp_path / "outside_assets_escape"
        outside_dir.mkdir(parents=True, exist_ok=True)
        esc_parent = container.settings.resolved_assets_dir() / "plates" / "proj_m1_esc"
        esc_parent.mkdir(parents=True, exist_ok=True)
        (esc_parent / "job_m1_esc").symlink_to(outside_dir)
        _seed_studio_project(
            container,
            project_id="proj_m1_esc",
            extensions={"shot_manifest": local_manifest, "video_gen_run_qa": False},
        )
        with pytest.raises(PipelineExecutionError) as exc_esc:
            await runner.run(
                "proj_m1_esc",
                PipelineRunOptions(
                    dry_run=False, expected_max_credits=500, job_id="job_m1_esc"
                ),
                synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m1e-{b.block_index}".encode(),
            )
        assert exc_esc.value.code == "invalid_plates_dir"
        assert bridge_called[0] == 0
    finally:
        await container.aclose()


async def test_pr47_fix_b_runner_manifest_snapshot_budget_legacy_local_hud_disclosure_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR47-Fix-B: MAJOR #2, #3, #15, #16, #17, #18 + Minors 4859 & 1319 (--stitch-prosody)."""
    from persiancraft import cli as cli_mod
    from persiancraft.core.domain import VoiceProvenance
    from persiancraft.providers.render import cdp_ffmpeg
    from persiancraft.providers.video_gen import plate_bridge as pb_mod
    from persiancraft.providers.video_gen.cas import (
        compute_legacy_video_cas_key_v1,
        compute_video_cas_key,
    )

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-pr47b-runner-0000")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-pr47b-runner-0000")
    settings = _make_settings(tmp_path / "pr47b_runner").model_copy(
        update={
            "video_budget_enabled": True,
            "video_max_credits_per_job": 10000,
            "video_daily_credit_cap": 50000,
        }
    )
    container = build_container(settings)
    try:
        runner = ModularPipelineRunner(container)
        assets_dir = container.settings.resolved_assets_dir()

        # 1. MAJOR #2: File-backed shot_manifest mutated on disk AFTER preflight -> Phase 3
        # MUST materialize the preflight-validated manifest snapshot + original base_dir!
        mf_dir = assets_dir / "manifests" / "snap_test"
        mf_dir.mkdir(parents=True, exist_ok=True)
        (mf_dir / "rel_clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom")
        mf_file = mf_dir / "shot_manifest.json"
        original_manifest = {
            "subject_id": "snap_v1",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "b0",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": "rel_clip.mp4",
                    "prompt": "original validated prompt",
                }
            ],
        }
        mf_file.write_text(json.dumps(original_manifest), encoding="utf-8")

        seen_phase3_calls: list[tuple[Any, Path | None]] = []

        async def _spy_snapshot_materialize(
            manifest_in: Any,
            _cont: Any,
            opts: Any,
            *,
            manifest_base_dir: Path | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            seen_phase3_calls.append((manifest_in, manifest_base_dir))
            out_plate = opts.output_dir / "b0.mp4"
            out_plate.parent.mkdir(parents=True, exist_ok=True)
            out_plate.write_bytes(b"\x00\x00\x00\x18ftypisom")
            return {
                "project_id": opts.project_id,
                "subject_id": "snap_v1",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "blender_local",
                        "model_id": "blender_4_5_cutaway",
                        "cas_hit": False,
                        "credits_spent": 0,
                        "plate_mp4": str(out_plate),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        def _synth_and_corrupt_manifest(block: AudioBlockSpec) -> bytes:
            # Corrupt the file on disk during TTS (after Phase 1 preflight already validated it!)
            mf_file.write_text("{CORRUPTED AFTER PREFLIGHT", encoding="utf-8")
            return b"fLaC\x00\x00\x00\x22" + f"snap-{block.block_index}".encode()

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _spy_snapshot_materialize)
        _seed_studio_project(
            container,
            project_id="proj_m2_snap",
            extensions={
                "shot_manifest": "manifests/snap_test/shot_manifest.json",
                "video_gen_run_qa": False,
            },
        )
        res_snap = await runner.run(
            "proj_m2_snap",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m2_snap"),
            synthesizer=_synth_and_corrupt_manifest,
        )
        assert res_snap.final_stage == JobStage.EXPORTED
        assert len(seen_phase3_calls) == 1
        passed_manifest, passed_base_dir = seen_phase3_calls[0]
        assert isinstance(passed_manifest, dict)
        assert passed_manifest["subject_id"] == "snap_v1"
        assert passed_manifest["shots"][0]["prompt"] == "original validated prompt"
        assert passed_base_dir == mf_dir.resolve()
        monkeypatch.undo()
        monkeypatch.setenv("WAVESPEED_API_KEY", "ws-pr47b-runner-0000")
        monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-pr47b-runner-0000")

        # 2. MAJOR #3: Zero-credit rerun where video CAS disappears AFTER preflight (during TTS)
        # MUST reject BEFORE paid dispatch with expected_max_credits_exceeded!
        _seed_studio_project(
            container,
            project_id="proj_m3_zero",
            extensions={
                "shot_manifest": {
                    "subject_id": "m3_zero_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "provider_id": "wavespeed",
                            "prompt": "evicted mid run clip",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        # Seed audio CAS first (run 1 with fake materialize so audio is cached)
        ws_adapter = container.registry.get("wavespeed")
        ws_shot = {
            "id": "b0",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "wavespeed",
            "prompt": "evicted mid run clip",
        }
        ws_req = pb_mod._build_shot_request(ws_shot, width=360, height=640, fps=30)
        ws_model = ws_adapter._resolve_model_id(ws_req)  # type: ignore[attr-defined]
        ws_cas_key, _ = compute_video_cas_key(
            provider="wavespeed",
            model_id=ws_model,
            req=ws_req,
            billed_duration_sec=5.0,
        )
        seed_raw = tmp_path / "seed_m3.mp4"
        seed_raw.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        container.video_cas.put_file(
            ws_cas_key, seed_raw, metadata={"provider": "wavespeed", "billing_mode": "paid_cloud"}
        )

        # Populate audio CAS using expected_max_credits=500 with stubbed bridge
        async def _ok_stub_bridge(_m: Any, _c: Any, opts: Any, **_kw: Any) -> dict[str, Any]:
            p = opts.output_dir / "b0.mp4"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"\x00\x00\x00\x18ftypisom")
            return {
                "project_id": opts.project_id,
                "subject_id": "m3_zero_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "wavespeed",
                        "model_id": ws_model,
                        "cas_hit": True,
                        "credits_spent": 0,
                        "plate_mp4": str(p),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        orig_materialize = pb_mod.materialize_shot_manifest_plates
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _ok_stub_bridge)
        await runner.run(
            "proj_m3_zero",
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_m3_seed"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m3-{b.block_index}".encode(),
        )
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_materialize)

        # Now on rerun with expected_max_credits=0: evict video CAS right BEFORE Phase 3!
        ws_posts = [0]

        async def _forbid_ws_submit(*_a: Any, **_kw: Any) -> Any:
            ws_posts[0] += 1
            raise AssertionError("Paid WaveSpeed dispatch MUST NOT run at 0 remaining credits")

        monkeypatch.setattr(ws_adapter, "submit_job", _forbid_ws_submit)

        async def _evict_then_real_materialize(
            m_in: Any, cont: Any, opts: Any, **kw: Any
        ) -> dict[str, Any]:
            # Simulate raw video CAS vanishing between Phase 1 preflight and Phase 3!
            meta_p = container.video_cas.meta_path(ws_cas_key)
            meta_p.chmod(0o644)
            meta_p.unlink(missing_ok=True)
            return await orig_materialize(m_in, cont, opts, **kw)

        monkeypatch.setattr(
            pb_mod, "materialize_shot_manifest_plates", _evict_then_real_materialize
        )
        with pytest.raises(PipelineExecutionError) as exc_m3:
            await runner.run(
                "proj_m3_zero",
                PipelineRunOptions(dry_run=False, expected_max_credits=0, job_id="job_m3_rerun"),
            )
        assert exc_m3.value.status_code == 409
        assert exc_m3.value.code == "expected_max_credits_exceeded"
        assert ws_posts[0] == 0
        assert (
            container.ledger.project_spent_or_reserved("proj_m3_zero", spend_category="video_gen")
            == 0
        )
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_materialize)

        # 3. MAJOR #15: Unverified legacy v1 Video CAS entry rejected BEFORE TTS (0 TTS calls!)
        synth_calls_15 = [0]

        def _forbid_synth_15(_b: Any) -> bytes:
            synth_calls_15[0] += 1
            raise AssertionError("TTS must NOT run when unverified legacy v1 CAS blocks shot")

        leg_shot = {
            "id": "b0",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "higgsfield",
            "prompt": "legacy unverified preflight test",
        }
        leg_req = pb_mod._build_shot_request(leg_shot, width=360, height=640, fps=30)
        leg_v1_key, _ = compute_legacy_video_cas_key_v1(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=leg_req,
        )
        container.video_cas.put_file(
            leg_v1_key,
            seed_raw,
            metadata={"provider": "higgsfield", "billing_mode": "paid_cloud"},
        )
        _seed_studio_project(
            container,
            project_id="proj_m15_leg",
            extensions={
                "shot_manifest": {
                    "subject_id": "m15_leg",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [leg_shot],
                }
            },
        )
        with pytest.raises(PipelineExecutionError) as exc_m15:
            await runner.run(
                "proj_m15_leg",
                PipelineRunOptions(
                    dry_run=False, expected_max_credits=10000, job_id="job_m15_leg"
                ),
                synthesizer=_forbid_synth_15,
            )
        assert exc_m15.value.status_code == 409
        assert exc_m15.value.code == "legacy_video_cas_unverified"
        assert synth_calls_15[0] == 0

        # 4. MAJOR #16 (Half B): Phase 3 rejects incomplete local_render_required bridge result
        # so live run with execute_render=False NEVER reports EXPORTED without requested plate!
        loc_vanish = tmp_path / "vanish_src.mp4"
        loc_vanish.write_bytes(b"\x00\x00\x00\x18ftypisom")

        async def _incomplete_bridge(_m: Any, _c: Any, opts: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "project_id": opts.project_id,
                "subject_id": "m16_inc",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "local_render_required",
                        "error": "source vanished after preflight",
                        "provider_id": "blender_local",
                        "model_id": "blender_4_5_cutaway",
                        "cas_hit": False,
                        "credits_spent": 0,
                        "plate_mp4": None,
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _incomplete_bridge)
        _seed_studio_project(
            container,
            project_id="proj_m16_inc",
            extensions={
                "shot_manifest": {
                    "subject_id": "m16_inc",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(loc_vanish),
                            "prompt": "local source disappears",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        with pytest.raises(PipelineExecutionError) as exc_m16:
            await runner.run(
                "proj_m16_inc",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=500,
                    job_id="job_m16_inc",
                ),
                synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m16-{b.block_index}".encode(),
            )
        assert exc_m16.value.status_code == 422
        assert exc_m16.value.code == "videogen_plate_incomplete"

        # 5. MAJOR #17 + Minor runner.py:4859: All-generated video_plate project with untrimmed
        # shot ID " b0 " and hud_mode="cdp_transparent" on host with NO Chromium MUST fail
        # preflight BEFORE TTS!
        logo_png_17 = assets_dir / "vault" / "logo.png"
        logo_png_17.parent.mkdir(parents=True, exist_ok=True)
        logo_png_17.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        base_vp_spec = _seed_studio_project(
            container,
            project_id="proj_m17_hud",
            extensions={
                "shot_manifest": {
                    "subject_id": "m17_hud",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": " b0 ",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(loc_vanish),
                            "prompt": "trimmed shot id",
                        },
                        {
                            "id": "b1",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(loc_vanish),
                            "prompt": "second generated beat",
                        },
                    ],
                }
            },
        )
        vp_beats = [
            b.model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {"hud_mode": "cdp_transparent"},
                }
            )
            for b in base_vp_spec.beats
        ]
        vp_spec = base_vp_spec.model_copy(update={"beats": vp_beats})
        container.db.upsert_project(
            project_id=vp_spec.project_meta.id,
            title=vp_spec.project_meta.title,
            status=vp_spec.project_meta.status.value,
            spec_json=vp_spec.model_dump_json(),
            brand_kit_id=vp_spec.project_meta.brand_kit_id,
            ad_campaign_id=vp_spec.project_meta.ad_campaign_id,
        )
        monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        synth_calls_17 = [0]

        def _forbid_synth_17(_b: Any) -> bytes:
            synth_calls_17[0] += 1
            raise AssertionError("TTS must NOT run when cdp_transparent lacks Chromium")

        with pytest.raises(PipelineExecutionError) as exc_m17:
            await runner.run(
                "proj_m17_hud",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=True,
                    expected_max_credits=500,
                    job_id="job_m17_hud",
                ),
                synthesizer=_forbid_synth_17,
            )
        assert exc_m17.value.status_code == 422
        assert exc_m17.value.code == "video_plate_invalid"
        assert "cdp_transparent" in str(exc_m17.value)
        assert synth_calls_17[0] == 0

        # 6. MAJOR #18: Paid WaveSpeed plate sets synthetic-media disclosure in BOTH
        # build_export_manifest (publish sheet) AND finalization!
        async def _paid_ws_bridge(_m: Any, _c: Any, opts: Any, **_kw: Any) -> dict[str, Any]:
            out_p = opts.output_dir / "b0.mp4"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"\x00\x00\x00\x18ftypisom")
            return {
                "project_id": opts.project_id,
                "subject_id": "m18_disc",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "wavespeed",
                        "model_id": ws_model,
                        "cas_hit": False,
                        "credits_spent": 667,
                        "plate_mp4": str(out_p),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _paid_ws_bridge)
        disc_spec = _seed_studio_project(
            container,
            project_id="proj_m18_disc",
            extensions={
                "shot_manifest": {
                    "subject_id": "m18_disc",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "provider_id": "wavespeed",
                            "prompt": "paid wavespeed disclosure test",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        # Explicitly disable project synthetic visual flag & use OWN_CLONE voice
        disc_spec = disc_spec.model_copy(
            update={
                "disclosure": disc_spec.disclosure.model_copy(
                    update={
                        "voice_provenance": VoiceProvenance.OWN_CLONE,
                        "realistic_synthetic_visuals": False,
                    }
                )
            }
        )
        container.db.upsert_project(
            project_id=disc_spec.project_meta.id,
            title=disc_spec.project_meta.title,
            status=disc_spec.project_meta.status.value,
            spec_json=disc_spec.model_dump_json(),
            brand_kit_id=disc_spec.project_meta.brand_kit_id,
            ad_campaign_id=disc_spec.project_meta.ad_campaign_id,
        )
        res_m18 = await runner.run(
            "proj_m18_disc",
            PipelineRunOptions(dry_run=False, expected_max_credits=2000, job_id="job_m18_disc"),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m18-{b.block_index}".encode(),
        )
        assert res_m18.final_stage == JobStage.EXPORTED
        yt_sheet = res_m18.export_manifest["youtube_shorts"]
        assert yt_sheet["requires_synthetic_disclosure"] is True
        assert yt_sheet["api_v3_status_patch"]["containsSyntheticMedia"] is True
        assert any("Altered or synthetic content" in s for s in yt_sheet["publish_checklist"])

        # 7. Minor runner.py:1319: CLI render exposes --stitch-prosody / --no-stitch-prosody
        # while keeping parallel default False.
        parser = cli_mod._build_parser()
        default_args = parser.parse_args(["render", "--project", "p1", "--execute"])
        assert default_args.stitch_prosody is False
        stitched_args = parser.parse_args(
            ["render", "--project", "p1", "--execute", "--stitch-prosody"]
        )
        assert stitched_args.stitch_prosody is True
        nostitch_args = parser.parse_args(
            ["render", "--project", "p1", "--execute", "--no-stitch-prosody"]
        )
        assert nostitch_args.stitch_prosody is False
    finally:
        await container.aclose()


async def test_pr47_r2_b_mcp_stitch_prosody_and_runner_preflight_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR47-R2-B regressions: MAJOR #2, #3, #4, #5, #6, #7, #8 across MCP & runner."""
    import inspect

    import httpx

    from persiancraft.core.domain import VoiceProvenance
    from persiancraft.mcp_server import TOOL_NAMES, PersianCraftMcpToolset
    from persiancraft.providers.render import cdp_ffmpeg
    from persiancraft.providers.video_gen import plate_bridge as pb_mod
    from persiancraft.providers.video_gen.cas import compute_legacy_video_cas_key_v1

    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-r2b-key-0000")
    settings = _make_settings(tmp_path / "r2b_main").model_copy(
        update={
            "video_budget_enabled": True,
            "video_max_credits_per_job": 10000,
            "video_daily_credit_cap": 50000,
        }
    )
    container = build_container(settings)
    try:
        runner = ModularPipelineRunner(container)
        assets_dir = settings.resolved_assets_dir()
        assets_dir.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # 1. R2 MAJOR #2: MCP approve_and_render & render_multi_aspect expose
        #    stitch_prosody (default False), keep exact 10 TOOL_NAMES, and forward
        #    stitch_prosody=True so cached 2-body stitched projects resume at 0 credits!
        # ------------------------------------------------------------------
        assert len(TOOL_NAMES) == 10
        toolset = PersianCraftMcpToolset(container)
        sig_estimate = inspect.signature(toolset.estimate_credits)
        sig_approve = inspect.signature(toolset.approve_and_render)
        sig_multi = inspect.signature(toolset.render_multi_aspect)
        assert "stitch_prosody" in sig_estimate.parameters
        assert sig_estimate.parameters["stitch_prosody"].default is False
        assert "stitch_prosody" in sig_approve.parameters
        assert sig_approve.parameters["stitch_prosody"].default is False
        assert "stitch_prosody" in sig_multi.parameters
        assert sig_multi.parameters["stitch_prosody"].default is False

        # Build an eligible project with 1 Hook + 5 short Body beats so breath-group splitting
        # produces 2 Body blocks (where Body block 2's cache key depends on stitch_prosody).
        base_st = _seed_studio_project(container, project_id="proj_mcp_stitch")
        st_beats = [
            base_st.beats[0],
            *[
                base_st.beats[1].model_copy(
                    update={
                        "id": f"b{idx}",
                        "index": idx,
                        "is_hook": False,
                        "display_text": f"بخش {idx} توضیح معماری ماژولار",
                        "tts_text": f"در بخش شماره {idx} معماری کش و همزمانی را بررسی می‌کنیم.",
                    }
                )
                for idx in range(1, 6)
            ],
        ]
        st_spec = base_st.model_copy(
            update={
                "project_meta": base_st.project_meta.model_copy(update={"brand_kit_id": None}),
                "beats": st_beats,
            }
        )
        container.db.upsert_project(
            project_id=st_spec.project_meta.id,
            title=st_spec.project_meta.title,
            status=st_spec.project_meta.status.value,
            spec_json=st_spec.model_dump_json(),
            brand_kit_id=None,
            ad_campaign_id=st_spec.project_meta.ad_campaign_id,
        )

        # Warm CAS with stitch_prosody=True via direct runner
        def _st_synth(blk: AudioBlockSpec) -> dict[str, Any]:
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"st-{blk.block_index}".encode(),
                "alignment": {},
                "request_id": f"st_req_{blk.block_index}",
                "ext": "flac",
            }

        warm_res = await runner.run(
            "proj_mcp_stitch",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=50000,
                stitch_prosody=True,
                job_id="job_st_warm",
            ),
            synthesizer=_st_synth,
        )
        assert warm_res.blocks_total >= 3

        # Spy + forward via PersianCraftMcpToolset
        captured_opts: list[PipelineRunOptions] = []
        orig_run = toolset.runner.run

        async def _spy_run(pid: str, opts: PipelineRunOptions, **kw: Any) -> Any:
            captured_opts.append(opts)
            return await orig_run(pid, opts, **kw)

        toolset_forbid_calls = [0]

        def _forbid_st_synth(_blk: AudioBlockSpec) -> bytes:
            toolset_forbid_calls[0] += 1
            raise AssertionError("Should hit stitched CAS at 0 credits")

        toolset._synthesizer = _forbid_st_synth
        monkeypatch.setattr(toolset.runner, "run", _spy_run)

        # R3 Minor #2: estimate_credits matches approve_and_render on stitched vs unstitched
        est_nostitch = await toolset.estimate_credits("proj_mcp_stitch")
        assert captured_opts[-1].stitch_prosody is False
        assert est_nostitch["ok"] is True
        assert est_nostitch["credits_estimated"] > 0

        est_stitch = await toolset.estimate_credits("proj_mcp_stitch", stitch_prosody=True)
        assert captured_opts[-1].stitch_prosody is True
        assert est_stitch["ok"] is True
        assert est_stitch["credits_estimated"] == 0
        assert est_stitch["blocks_cached"] == est_stitch["blocks_total"]

        # Default stitch_prosody=False fails budget=0 because stitched second Body key misses!
        res_mcp_nostitch = await toolset.approve_and_render(
            "proj_mcp_stitch",
            dry_run=False,
            execute_render=False,
            expected_max_credits=0,
        )
        assert captured_opts[-1].stitch_prosody is False
        assert res_mcp_nostitch["ok"] is False
        assert res_mcp_nostitch["error"]["code"] == "expected_max_credits_exceeded"

        # Forwarding stitch_prosody=True hits stitched CAS at 0 credits on BOTH MCP tools!
        res_mcp_stitch = await toolset.approve_and_render(
            "proj_mcp_stitch",
            dry_run=False,
            execute_render=False,
            expected_max_credits=0,
            stitch_prosody=True,
        )
        assert captured_opts[-1].stitch_prosody is True
        assert res_mcp_stitch["ok"] is True, res_mcp_stitch
        assert res_mcp_stitch["credits_spent"] == 0

        res_multi_stitch = await toolset.render_multi_aspect(
            "proj_mcp_stitch",
            aspect_ratios=["9:16", "16:9"],
            dry_run=False,
            execute_render=False,
            expected_max_credits=0,
            stitch_prosody=True,
        )
        assert res_multi_stitch["ok"] is True, res_multi_stitch
        assert res_multi_stitch["total_credits_spent"] == 0
        assert captured_opts[-1].stitch_prosody is True
        assert captured_opts[-2].stitch_prosody is True
        assert toolset_forbid_calls[0] == 0

        # ------------------------------------------------------------------
        # 2. R2 MAJOR #3: Reject 0-byte local free_local source_video BEFORE TTS
        # ------------------------------------------------------------------
        empty_mp4 = assets_dir / "empty_local.mp4"
        empty_mp4.write_bytes(b"")
        _seed_studio_project(
            container,
            project_id="proj_empty_local",
            extensions={
                "shot_manifest": {
                    "subject_id": "empty_loc",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(empty_mp4),
                            "prompt": "empty local mp4 must fail pre-TTS",
                        }
                    ],
                }
            },
        )
        tts_calls_empty = [0]

        def _forbid_tts_empty(_b: Any) -> bytes:
            tts_calls_empty[0] += 1
            raise AssertionError("TTS must NOT run when local source_video is 0 bytes")

        with pytest.raises(PipelineExecutionError) as exc_empty:
            await runner.run(
                "proj_empty_local",
                PipelineRunOptions(
                    dry_run=False, expected_max_credits=500, job_id="job_empty_loc"
                ),
                synthesizer=_forbid_tts_empty,
            )
        assert exc_empty.value.status_code == 422
        assert exc_empty.value.code == "videogen_local_source_missing"
        assert tts_calls_empty[0] == 0

        # ------------------------------------------------------------------
        # 3. R2 MAJOR #4: Mixed static (ass_only) + generated (cdp_transparent) beats
        #    with a required custom_html overlay MUST resolve HUD mode ONCE across ALL beats!
        # ------------------------------------------------------------------
        logo_png_r2 = assets_dir / "vault" / "logo.png"
        logo_png_r2.parent.mkdir(parents=True, exist_ok=True)
        logo_png_r2.write_bytes(
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
            b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        static_plate = assets_dir / "static_r2m4.mp4"
        static_plate.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        valid_local_gen = assets_dir / "gen_r2m4.mp4"
        valid_local_gen.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)

        mixed_base = _seed_studio_project(
            container,
            project_id="proj_mixed_hud_ok",
            extensions={
                "shot_manifest": {
                    "subject_id": "mixed_hud",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b1",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(valid_local_gen),
                            "prompt": "generated beat overrides hud_mode to cdp_transparent",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        # b0 is static (ass_only), b1 is generated (cdp_transparent); add a required custom_html
        # browser-only overlay so ass_only rejects while cdp_transparent accepts.
        from persiancraft.core.domain import (
            AnchorPosition,
            OverlayLayerSpec,
            OverlayLayerType,
            RectPx,
        )

        req_html_layer = OverlayLayerSpec(
            id="req_browser_hud",
            layer_type=OverlayLayerType.CUSTOM_HTML,
            enabled=True,
            z_index=50,
            anchor=AnchorPosition.CUSTOM_RECT,
            rect=RectPx(x=200, y=500, width=400, height=120),
            props={"html": "<div>HUD</div>", "required": True},
        )
        mixed_base = mixed_base.model_copy(
            update={"custom_overlays": [*mixed_base.custom_overlays, req_html_layer]}
        )
        mixed_beats_ok = [
            mixed_base.beats[0].model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {
                        "video_plate_url": "static_r2m4.mp4",
                        "hud_mode": "ass_only",
                    },
                }
            ),
            mixed_base.beats[1].model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {"hud_mode": "cdp_transparent"},
                }
            ),
        ]
        mixed_spec_ok = mixed_base.model_copy(update={"beats": mixed_beats_ok})
        container.db.upsert_project(
            project_id=mixed_spec_ok.project_meta.id,
            title=mixed_spec_ok.project_meta.title,
            status=mixed_spec_ok.project_meta.status.value,
            spec_json=mixed_spec_ok.model_dump_json(),
            brand_kit_id=mixed_spec_ok.project_meta.brand_kit_id,
            ad_campaign_id=mixed_spec_ok.project_meta.ad_campaign_id,
        )

        async def _stub_bridge_ok(_m: Any, _c: Any, opts: Any, **_kw: Any) -> dict[str, Any]:
            out_p = opts.output_dir / "b1.mp4"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
            return {
                "project_id": opts.project_id,
                "subject_id": "mixed_hud",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b1",
                        "status": "ready",
                        "provider_id": "blender_local",
                        "model_id": "blender_4_5_cutaway",
                        "cas_hit": False,
                        "credits_spent": 0,
                        "cloud_generated": False,
                        "plate_mp4": str(out_p),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        orig_mat = pb_mod.materialize_shot_manifest_plates
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _stub_bridge_ok)
        monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: "/usr/bin/chromium")
        res_mixed_ok = await runner.run(
            "proj_mixed_hud_ok",
            PipelineRunOptions(
                dry_run=False,
                execute_render=False,
                expected_max_credits=500,
                job_id="job_mixed_hud_ok",
            ),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"mh-{b.block_index}".encode(),
        )
        assert res_mixed_ok.final_stage == JobStage.EXPORTED

        # Reversed order (cdp_transparent on b0, ass_only on later b1) MUST reject with 422!
        mixed_beats_bad = [
            mixed_base.beats[0].model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {
                        "video_plate_url": "static_r2m4.mp4",
                        "hud_mode": "cdp_transparent",
                    },
                }
            ),
            mixed_base.beats[1].model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {"hud_mode": "ass_only"},
                }
            ),
        ]
        mixed_spec_bad = mixed_base.model_copy(
            update={
                "project_meta": mixed_base.project_meta.model_copy(
                    update={"id": "proj_mixed_hud_bad"}
                ),
                "beats": mixed_beats_bad,
            }
        )
        container.db.upsert_project(
            project_id=mixed_spec_bad.project_meta.id,
            title=mixed_spec_bad.project_meta.title,
            status=mixed_spec_bad.project_meta.status.value,
            spec_json=mixed_spec_bad.model_dump_json(),
            brand_kit_id=mixed_spec_bad.project_meta.brand_kit_id,
            ad_campaign_id=mixed_spec_bad.project_meta.ad_campaign_id,
        )
        with pytest.raises(PipelineExecutionError) as exc_mixed_bad:
            await runner.run(
                "proj_mixed_hud_bad",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=500,
                    job_id="job_mixed_hud_bad",
                ),
                synthesizer=_forbid_tts_empty,
            )
        assert exc_mixed_bad.value.status_code == 422
        assert exc_mixed_bad.value.code == "video_plate_invalid"
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_mat)

        # ------------------------------------------------------------------
        # 4. R2 MAJOR #5: Strict boolean validation of allow_legacy_cas_regeneration
        # ------------------------------------------------------------------
        leg_shot_r2 = {
            "id": "b0",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "higgsfield",
            "prompt": "r2 m5 strict bool legacy cas check",
        }
        leg_req_r2 = pb_mod._build_shot_request(leg_shot_r2, width=360, height=640, fps=30)
        leg_v1_r2, _ = compute_legacy_video_cas_key_v1(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=leg_req_r2,
        )
        seed_raw_r2 = tmp_path / "seed_r2m5.mp4"
        seed_raw_r2.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        container.video_cas.put_file(
            leg_v1_r2,
            seed_raw_r2,
            metadata={"provider": "higgsfield", "billing_mode": "paid_cloud"},
        )
        for bad_idx, bad_val in enumerate(("false", "true", 1, None)):
            pid_bad = f"proj_r2m5_bad_{bad_idx}"
            _seed_studio_project(
                container,
                project_id=pid_bad,
                extensions={
                    "allow_legacy_cas_regeneration": bad_val,
                    "shot_manifest": {
                        "subject_id": "m5_bad",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [leg_shot_r2],
                    },
                },
            )
            with pytest.raises(PipelineExecutionError) as exc_bad_bool:
                await runner.run(
                    pid_bad,
                    PipelineRunOptions(
                        dry_run=False,
                        expected_max_credits=10000,
                        job_id=f"job_r2m5_bad_{bad_idx}",
                    ),
                    synthesizer=_forbid_tts_empty,
                )
            assert exc_bad_bool.value.status_code == 422
            assert exc_bad_bool.value.code == "videogen_preflight_invalid"

        # Explicit boolean True is accepted and forwarded into Phase 3 PlateBridgeOptions!
        seen_pb_allow_legacy: list[bool] = []

        async def _capture_allow_legacy(
            _m: Any, _c: Any, opts: Any, **_kw: Any
        ) -> dict[str, Any]:
            seen_pb_allow_legacy.append(opts.allow_legacy_cas_regeneration)
            out_p = opts.output_dir / "b0.mp4"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
            return {
                "project_id": opts.project_id,
                "subject_id": "m5_ok",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "higgsfield",
                        "model_id": "higgsfield-dop-standard",
                        "cas_hit": False,
                        "credits_spent": 100,
                        "cloud_generated": True,
                        "plate_mp4": str(out_p),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        _seed_studio_project(
            container,
            project_id="proj_r2m5_true",
            extensions={
                "allow_legacy_cas_regeneration": True,
                "shot_manifest": {
                    "subject_id": "m5_ok",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [leg_shot_r2],
                },
            },
        )
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _capture_allow_legacy)
        res_m5_true = await runner.run(
            "proj_r2m5_true",
            PipelineRunOptions(
                dry_run=False, expected_max_credits=10000, job_id="job_r2m5_true"
            ),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m5-{b.block_index}".encode(),
        )
        assert res_m5_true.final_stage == JobStage.EXPORTED
        assert seen_pb_allow_legacy == [True]
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_mat)

        # ------------------------------------------------------------------
        # 5. R2 MAJOR #6: split_render_worker=True blocks live execute_render=False
        #    with shot_manifest BEFORE TTS (0 TTS calls, 0 FFmpeg), while dry_run=True works!
        # ------------------------------------------------------------------
        split_settings = _make_settings(tmp_path / "r2b_split").model_copy(
            update={"split_render_worker": True}
        )
        split_container = build_container(split_settings)
        try:
            split_assets = split_settings.resolved_assets_dir()
            split_assets.mkdir(parents=True, exist_ok=True)
            split_clip = split_assets / "split_local.mp4"
            split_clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
            _seed_studio_project(
                split_container,
                project_id="proj_split_vg",
                extensions={
                    "shot_manifest": {
                        "subject_id": "split_vg",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "b0",
                                "duration_s": 2.0,
                                "provider_id": "blender_local",
                                "source_video": str(split_clip),
                                "prompt": "split node must reject plate normalization pre-TTS",
                            }
                        ],
                    }
                },
            )
            split_runner = ModularPipelineRunner(split_container)
            split_tts_calls = [0]

            def _forbid_split_tts(_b: Any) -> bytes:
                split_tts_calls[0] += 1
                raise AssertionError("TTS must NOT run on split API node with shot_manifest")

            # Live run with execute_render=False MUST reject 409 before TTS!
            with pytest.raises(PipelineExecutionError) as exc_split_vg:
                await split_runner.run(
                    "proj_split_vg",
                    PipelineRunOptions(
                        dry_run=False,
                        execute_render=False,
                        expected_max_credits=500,
                        job_id="job_split_vg_live",
                    ),
                    synthesizer=_forbid_split_tts,
                )
            assert exc_split_vg.value.status_code == 409
            assert exc_split_vg.value.code == "split_render_worker_required"
            split_err_text = str(exc_split_vg.value)
            assert "persiancraft materialize-plates" in split_err_text
            assert "scene_props.video_plate_url" in split_err_text
            assert "realistic_synthetic_visuals" in split_err_text
            assert "persiancraft-render" not in split_err_text
            assert split_tts_calls[0] == 0

            # Dry run on split API node still succeeds cleanly!
            dry_split_res = await split_runner.run(
                "proj_split_vg",
                PipelineRunOptions(
                    dry_run=True,
                    execute_render=False,
                    expected_max_credits=0,
                    job_id="job_split_vg_dry",
                ),
            )
            assert dry_split_res.dry_run is True
        finally:
            await split_container.aclose()

        # ------------------------------------------------------------------
        # 6. R2 MAJOR #7: Symlink repointing manifest pathname between preflight
        #    and Phase 3 preserves preflight's captured video_gen_manifest_base_dir!
        # ------------------------------------------------------------------
        dir_a = assets_dir / "r2m7_dir_a"
        dir_b = assets_dir / "r2m7_dir_b"
        dir_a.mkdir(parents=True, exist_ok=True)
        dir_b.mkdir(parents=True, exist_ok=True)
        (dir_a / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
        manifest_payload_m7 = {
            "subject_id": "r2m7_symlink",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "b0",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": "clip.mp4",
                    "prompt": "relative clip must stay bound to dir_a",
                }
            ],
        }
        manifest_a = dir_a / "shot_manifest.json"
        manifest_b = dir_b / "shot_manifest.json"
        manifest_a.write_text(json.dumps(manifest_payload_m7), encoding="utf-8")
        manifest_b.write_text(json.dumps(manifest_payload_m7), encoding="utf-8")

        _seed_studio_project(
            container,
            project_id="proj_r2m7_symlink",
            tts_suffix=" م۷",
            extensions={
                "shot_manifest": "r2m7_dir_a/shot_manifest.json",
                "video_gen_run_qa": False,
            },
        )
        observed_base_dirs: list[Path | None] = []

        async def _capture_base_dir(
            _m: Any,
            _c: Any,
            opts: Any,
            *,
            manifest_base_dir: Path | None = None,
            **_kw: Any,
        ) -> dict[str, Any]:
            observed_base_dirs.append(manifest_base_dir)
            assert manifest_base_dir is not None
            assert (manifest_base_dir / "clip.mp4").is_file()
            out_p = opts.output_dir / "b0.mp4"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
            return {
                "project_id": opts.project_id,
                "subject_id": "r2m7_symlink",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "blender_local",
                        "model_id": "blender_4_5_cutaway",
                        "cas_hit": False,
                        "credits_spent": 0,
                        "cloud_generated": False,
                        "plate_mp4": str(out_p),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        swapped = [False]
        swap_lock = threading.Lock()

        def _synth_repoint_symlink(blk: AudioBlockSpec) -> bytes:
            with swap_lock:
                if not swapped[0]:
                    manifest_a.unlink()
                    manifest_a.symlink_to(manifest_b)
                    swapped[0] = True
            return b"fLaC\x00\x00\x00\x22" + f"m7-{blk.block_index}".encode()

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _capture_base_dir)
        res_m7 = await runner.run(
            "proj_r2m7_symlink",
            PipelineRunOptions(
                dry_run=False, expected_max_credits=500, job_id="job_r2m7_symlink"
            ),
            synthesizer=_synth_repoint_symlink,
        )
        assert res_m7.final_stage == JobStage.EXPORTED
        assert swapped[0] is True
        assert observed_base_dirs == [dir_a.resolve()]
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_mat)

        # ------------------------------------------------------------------
        # 7. R2 MAJOR #8: $0-reported cloud job (actual_cost_usd="0", credits_spent=0)
        #    sets synthetic-media disclosure in BOTH publish sheet AND DB finalization
        #    on BOTH first use and CAS reuse!
        # ------------------------------------------------------------------
        def _hf_zero_runner_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-zero-runner-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-zero-runner-1/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.higgsfield.ai/zero_runner.mp4",
                    "actual_cost_usd": "0",
                },
            )

        # Mock plate_bridge output directly for $0-reported cloud job (first use: cas_hit=False,
        # credits_spent=0, cloud_generated=True; second use: cas_hit=True, cloud_generated=True)
        # so we verify runner.py's exact provenance handling for both export_manifest AND DB!
        m8_call = [0]

        async def _zero_cost_cloud_bridge(
            _m: Any, _c: Any, opts: Any, **_kw: Any
        ) -> dict[str, Any]:
            m8_call[0] += 1
            out_p = opts.output_dir / "b0.mp4"
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64)
            # Mimic real plate_bridge marking DB synthetic before runner finalizes
            _c.db.mark_youtube_synthetic_media(opts.project_id)
            return {
                "project_id": opts.project_id,
                "subject_id": "r2m8_zero",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "shot_id": "b0",
                        "status": "ready",
                        "provider_id": "higgsfield",
                        "model_id": "higgsfield-dop-standard",
                        "cas_hit": m8_call[0] > 1,
                        "credits_spent": 0,
                        "cloud_generated": True,
                        "plate_mp4": str(out_p),
                        "anchors_json": None,
                        "qa_receipt": None,
                        "qa_verdict": None,
                    }
                ],
            }

        # Wire mock HTTP client on higgsfield just in case preflight inspects it
        c_hf_zero_r = httpx.AsyncClient(transport=httpx.MockTransport(_hf_zero_runner_handler))
        container.registry.get("higgsfield").set_http_client(c_hf_zero_r, allow_in_test=True)  # type: ignore[attr-defined]

        z_spec = _seed_studio_project(
            container,
            project_id="proj_r2m8_zero_disc",
            extensions={
                "shot_manifest": {
                    "subject_id": "r2m8_zero",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "provider_id": "higgsfield",
                            "prompt": "r2 m8 zero dollar cloud provenance disclosure",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        z_spec = z_spec.model_copy(
            update={
                "disclosure": z_spec.disclosure.model_copy(
                    update={
                        "voice_provenance": VoiceProvenance.OWN_CLONE,
                        "realistic_synthetic_visuals": False,
                    }
                )
            }
        )
        container.db.upsert_project(
            project_id=z_spec.project_meta.id,
            title=z_spec.project_meta.title,
            status=z_spec.project_meta.status.value,
            spec_json=z_spec.model_dump_json(),
            brand_kit_id=z_spec.project_meta.brand_kit_id,
            ad_campaign_id=z_spec.project_meta.ad_campaign_id,
        )
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _zero_cost_cloud_bridge)
        for run_idx in (1, 2):
            res_z = await runner.run(
                "proj_r2m8_zero_disc",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=5000,
                    job_id=f"job_r2m8_zero_{run_idx}",
                ),
                synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"z8-{b.block_index}".encode(),
            )
            assert res_z.final_stage == JobStage.EXPORTED
            yt_z = res_z.export_manifest["youtube_shorts"]
            assert yt_z["requires_synthetic_disclosure"] is True
            assert yt_z["api_v3_status_patch"]["containsSyntheticMedia"] is True
            with container.db.read_connection() as conn:
                disc_row = conn.execute(
                    "SELECT youtube_contains_synthetic_media FROM disclosure_records "
                    "WHERE project_id = ?",
                    ("proj_r2m8_zero_disc",),
                ).fetchone()
            assert disc_row is not None
            assert int(disc_row["youtube_contains_synthetic_media"]) == 1
        await c_hf_zero_r.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_pr47_r3_b_runner_and_mcp_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR47-R3-B regressions: MAJOR #3, #5, #7, #8, #12 across runner & MCP."""
    import hashlib
    from decimal import Decimal

    import httpx

    from persiancraft.mcp_server import PersianCraftMcpToolset
    from persiancraft.providers.video_gen import plate_bridge as pb_mod
    from persiancraft.providers.video_gen.cas import (
        compute_legacy_video_cas_key_v1,
        compute_normalized_plate_key,
        compute_video_cas_key,
    )
    from persiancraft.providers.video_gen.models import CostEstimate

    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-r3b-key-0000")
    settings = _make_settings(tmp_path / "r3b_main").model_copy(
        update={
            "video_budget_enabled": True,
            "video_max_credits_per_job": 10000,
            "video_daily_credit_cap": 50000,
        }
    )
    container = build_container(settings)
    try:
        runner = ModularPipelineRunner(container)
        assets_dir = settings.resolved_assets_dir()
        assets_dir.mkdir(parents=True, exist_ok=True)
        local_clip = assets_dir / "r3b_local_clip.mp4"
        local_clip.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 128)

        # ------------------------------------------------------------------
        # 1. R3 MAJOR #3: Generated-plate beat with plate_in_ms >= planned duration
        #    and plate_loop=False MUST reject pre-TTS (422 video_plate_invalid, 0 TTS)!
        # ------------------------------------------------------------------
        trim_spec = _seed_studio_project(
            container,
            project_id="proj_r3m3_trim",
            extensions={
                "shot_manifest": {
                    "subject_id": "r3m3_trim_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(local_clip),
                            "prompt": "r3 m3 planned trim check",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        trim_beats = [
            trim_spec.beats[0].model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {
                        **trim_spec.beats[0].scene_props,
                        "plate_in_ms": 3000,
                        "plate_loop": False,
                    },
                }
            ),
            trim_spec.beats[1].model_copy(
                update={
                    "visual_mode": "video_plate",
                    "scene_props": {
                        **trim_spec.beats[1].scene_props,
                        "video_plate_url": local_clip.name,
                    },
                }
            ),
        ]
        trim_spec = trim_spec.model_copy(update={"beats": trim_beats})
        container.db.upsert_project(
            project_id=trim_spec.project_meta.id,
            title=trim_spec.project_meta.title,
            status=trim_spec.project_meta.status.value,
            spec_json=trim_spec.model_dump_json(),
            brand_kit_id=trim_spec.project_meta.brand_kit_id,
            ad_campaign_id=trim_spec.project_meta.ad_campaign_id,
        )
        trim_tts_calls = [0]

        def _forbid_trim_tts(_b: Any) -> bytes:
            trim_tts_calls[0] += 1
            raise AssertionError("TTS must NOT run when generated plate_in_ms >= planned duration")

        with pytest.raises(PipelineExecutionError) as exc_trim:
            await runner.run(
                "proj_r3m3_trim",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=500,
                    job_id="job_r3m3_trim",
                ),
                synthesizer=_forbid_trim_tts,
            )
        assert exc_trim.value.status_code == 422
        assert exc_trim.value.code == "video_plate_invalid"
        assert "planned generated plate duration" in str(exc_trim.value)
        assert trim_tts_calls[0] == 0

        # ------------------------------------------------------------------
        # 2. R3 MAJOR #5: Non-split host with execute_render=False and shot_manifest
        #    MUST fail pre-TTS when normalized CAS misses and ffmpeg/ffprobe are absent,
        #    while preserving the normalized-CAS-hit path (0 FFmpeg required)!
        # ------------------------------------------------------------------
        norm_src = assets_dir / "r3m5_src.mp4"
        norm_src.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x11" * 128)
        m5_shot = {
            "id": "b0",
            "duration_s": 2.0,
            "provider_id": "blender_local",
            "source_video": str(norm_src),
            "prompt": "r3 m5 ffmpeg preflight check",
        }
        _seed_studio_project(
            container,
            project_id="proj_r3m5_ffmpeg",
            extensions={
                "shot_manifest": {
                    "subject_id": "r3m5_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [m5_shot],
                },
                "video_gen_run_qa": False,
            },
        )
        orig_which = shutil.which
        monkeypatch.setattr(
            shutil,
            "which",
            lambda name, *a, **kw: (
                None if name in {"ffmpeg", "ffprobe"} else orig_which(name, *a, **kw)
            ),
        )
        m5_tts_calls = [0]

        def _forbid_m5_tts(_b: Any) -> bytes:
            m5_tts_calls[0] += 1
            raise AssertionError("TTS must NOT run when normalization misses CAS without FFmpeg")

        with pytest.raises(PipelineExecutionError) as exc_m5:
            await runner.run(
                "proj_r3m5_ffmpeg",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=500,
                    job_id="job_r3m5_miss",
                ),
                synthesizer=_forbid_m5_tts,
            )
        assert exc_m5.value.status_code == 503
        assert exc_m5.value.code == "render_prerequisites_missing"
        assert m5_tts_calls[0] == 0

        # Populate normalized plate CAS entry -> run MUST succeed with NO ffmpeg/ffprobe!
        m5_req = pb_mod._build_shot_request(m5_shot, width=360, height=640, fps=30)
        bl_adapter = container.registry.get("blender_local")
        bl_model = bl_adapter._resolve_model_id(m5_req)  # type: ignore[attr-defined]
        m5_raw_cas_key, _ = compute_video_cas_key(
            provider="blender_local",
            model_id=bl_model,
            req=m5_req,
            billed_duration_sec=2.0,
        )
        m5_raw_sha = hashlib.sha256(norm_src.read_bytes()).hexdigest()
        m5_norm_raw_key = hashlib.sha256(f"{m5_raw_cas_key}:{m5_raw_sha}".encode()).hexdigest()
        m5_norm_key = compute_normalized_plate_key(
            m5_norm_raw_key,
            width=360,
            height=640,
            fps=30,
            frame_count=60,
            profile="bt709_tv:6gb_studio",
        )
        fake_norm_plate = tmp_path / "r3m5_cached_norm.mp4"
        fake_norm_bytes = b"\x00\x00\x00\x18ftypisom" + b"\x22" * 256
        fake_norm_plate.write_bytes(fake_norm_bytes)
        fake_norm_sha = hashlib.sha256(fake_norm_bytes).hexdigest()
        container.video_cas.put_normalized_plate(
            m5_norm_key,
            fake_norm_plate,
            {
                "verdict": "PASS",
                "artifact": {"sha256": fake_norm_sha, "path": str(fake_norm_plate)},
            },
        )
        res_m5_hit = await runner.run(
            "proj_r3m5_ffmpeg",
            PipelineRunOptions(
                dry_run=False,
                execute_render=False,
                expected_max_credits=500,
                job_id="job_r3m5_hit",
            ),
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"m5-{b.block_index}".encode(),
        )
        assert res_m5_hit.final_stage == JobStage.EXPORTED
        monkeypatch.setattr(shutil, "which", orig_which)

        # ------------------------------------------------------------------
        # 3. R3 MAJOR #7: Parent directory rename + symlink swap during TTS
        #    MUST reject Phase 3 BEFORE materialize_shot_manifest_plates with
        #    409 videogen_manifest_dir_changed and report TTS run_credits_spent!
        # ------------------------------------------------------------------
        dir_orig = assets_dir / "r3m7_dir_orig"
        dir_orig.mkdir(parents=True, exist_ok=True)
        dir_swap_target = assets_dir / "r3m7_dir_evil"
        dir_swap_target.mkdir(parents=True, exist_ok=True)
        dir_backup = assets_dir / "r3m7_dir_moved"
        (dir_orig / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x33" * 64)
        (dir_swap_target / "clip.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x44" * 64)
        mf_m7 = dir_orig / "shot_manifest.json"
        mf_m7.write_text(
            json.dumps(
                {
                    "subject_id": "r3m7_dir_swap",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": "clip.mp4",
                            "prompt": "parent dir rename symlink swap test",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        _seed_studio_project(
            container,
            project_id="proj_r3m7_dirswap",
            tts_suffix=" د۷",
            extensions={
                "shot_manifest": "r3m7_dir_orig/shot_manifest.json",
                "video_gen_run_qa": False,
            },
        )
        mat_calls_m7 = [0]
        orig_mat_fn = pb_mod.materialize_shot_manifest_plates

        async def _forbid_m7_mat(*_a: Any, **_kw: Any) -> dict[str, Any]:
            mat_calls_m7[0] += 1
            raise AssertionError("materialize_shot_manifest_plates must NOT run after dir swap")

        dir_swapped = [False]
        dir_swap_lock = threading.Lock()

        def _synth_swap_parent_dir(blk: AudioBlockSpec) -> bytes:
            with dir_swap_lock:
                if not dir_swapped[0]:
                    dir_orig.rename(dir_backup)
                    dir_orig.symlink_to(dir_swap_target)
                    dir_swapped[0] = True
            return b"fLaC\x00\x00\x00\x22" + f"r3m7-{blk.block_index}".encode()

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _forbid_m7_mat)
        with pytest.raises(PipelineExecutionError) as exc_m7:
            await runner.run(
                "proj_r3m7_dirswap",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=500,
                    job_id="job_r3m7_dirswap",
                ),
                synthesizer=_synth_swap_parent_dir,
            )
        assert exc_m7.value.status_code == 409
        assert exc_m7.value.code == "videogen_manifest_dir_changed"
        assert mat_calls_m7[0] == 0
        assert exc_m7.value.details.get("run_credits_spent", 0) > 0
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_mat_fn)

        # ------------------------------------------------------------------
        # 4. R3 MAJOR #8: Report committed TTS + settled video credits on plate
        #    materialization failure (both PipelineExecutionError & MCP render_multi_aspect)!
        # ------------------------------------------------------------------
        # 4a. TTS spends credits, then plate normalization fails -> MCP render_multi_aspect
        #     reports exact non-zero TTS spend!
        _seed_studio_project(
            container,
            project_id="proj_r3m8_tts_fail",
            tts_suffix=" م۸",
            extensions={
                "shot_manifest": {
                    "subject_id": "r3m8_tts",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(local_clip),
                            "prompt": "r3 m8 normalization fail spend propagation",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )

        async def _boom_norm(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise RuntimeError("simulated FFmpeg normalization failure")

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _boom_norm)
        mcp_toolset_r3 = PersianCraftMcpToolset(
            container,
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"r3m8a-{b.block_index}".encode(),
        )
        multi_err_a = await mcp_toolset_r3.render_multi_aspect(
            "proj_r3m8_tts_fail",
            aspect_ratios=["9:16"],
            dry_run=False,
            execute_render=False,
            hero_approved=True,
            expected_max_credits=500,
        )
        assert multi_err_a["ok"] is False
        assert multi_err_a["error"]["code"] == "videogen_plate_materialization_failed"
        tts_ledger_a = container.ledger.project_spent_or_reserved("proj_r3m8_tts_fail")
        assert tts_ledger_a > 0
        assert multi_err_a["error"]["details"]["run_credits_spent"] == tts_ledger_a
        assert multi_err_a["error"]["details"]["credits_spent"] == tts_ledger_a
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_mat_fn)

        # 4b. TTS spends credits AND paid video beat A settles BEFORE normalization fails ->
        #     render_multi_aspect reports TTS + video spend!
        hf_m8_submits = [0]

        def _hf_m8_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                hf_m8_submits[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": f"hf-r3m8-{hf_m8_submits[0]}",
                        "status_url": (
                            f"https://api.higgsfield.ai/requests/hf-r3m8-{hf_m8_submits[0]}/status"
                        ),
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.higgsfield.ai/r3m8_settled.mp4",
                    "actual_cost_usd": "0.001",  # 7 canonical credits
                },
            )

        c_hf_m8 = httpx.AsyncClient(transport=httpx.MockTransport(_hf_m8_handler))
        hf_adp = container.registry.get("higgsfield")
        hf_adp.set_http_client(c_hf_m8, allow_in_test=True)  # type: ignore[attr-defined]
        orig_est_l2 = hf_adp.estimate_l2  # type: ignore[attr-defined]

        async def _est_7_cr(req: Any, **_kw: Any) -> CostEstimate:
            return CostEstimate(
                provider_id="higgsfield",
                model_id=req.model_id or "higgsfield-dop-standard",
                billing_mode="paid_cloud",
                estimated_usd=Decimal("0.001"),
                estimated_credits=7,
                source="rate_card",
            )

        monkeypatch.setattr(hf_adp, "estimate_l2", _est_7_cr)

        async def _real_mat_with_mock_cdn(m_in: Any, cont: Any, opts: Any, **kw: Any) -> Any:
            return await orig_mat_fn(
                m_in,
                cont,
                opts,
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(
                        200,
                        content=b"\x00\x00\x00\x18ftypisom" + b"\x55" * 128,
                        headers={"content-type": "video/mp4"},
                    )
                ),
                **kw,
            )

        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", _real_mat_with_mock_cdn)
        orig_norm_fn = pb_mod.normalize_video_plate

        def _fail_norm(*_a: Any, **_kw: Any) -> Path:
            raise RuntimeError("normalization boom after paid video commit")

        monkeypatch.setattr(pb_mod, "normalize_video_plate", _fail_norm)

        _seed_studio_project(
            container,
            project_id="proj_r3m8_vid_fail",
            tts_suffix=" و۸",
            extensions={
                "shot_manifest": {
                    "subject_id": "r3m8_vid",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "b0",
                            "duration_s": 5.0,
                            "provider_id": "higgsfield",
                            "prompt": "r3 m8 video commit then norm fail",
                        }
                    ],
                },
                "video_gen_run_qa": False,
            },
        )
        mcp_toolset_r3b = PersianCraftMcpToolset(
            container,
            synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"r3m8b-{b.block_index}".encode(),
        )
        multi_err_b = await mcp_toolset_r3b.render_multi_aspect(
            "proj_r3m8_vid_fail",
            aspect_ratios=["9:16"],
            dry_run=False,
            execute_render=False,
            hero_approved=True,
            expected_max_credits=500,
        )
        assert multi_err_b["ok"] is False
        assert multi_err_b["error"]["code"] == "videogen_plate_materialization_failed"
        with container.db.connect() as conn:
            vid_rows_b = conn.execute(
                "SELECT status, actual_credits FROM credit_ledger "
                "WHERE project_id = ? AND provider GLOB 'video_gen:*'",
                ("proj_r3m8_vid_fail",),
            ).fetchall()
        assert len(vid_rows_b) == 1
        assert vid_rows_b[0]["status"] == "COMMITTED"
        assert vid_rows_b[0]["actual_credits"] == 7
        vid_spent_b = container.ledger.project_spent_or_reserved(
            "proj_r3m8_vid_fail", spend_category="video_gen"
        )
        tts_spent_b = container.ledger.project_spent_or_reserved(
            "proj_r3m8_vid_fail", spend_category="audio_llm"
        )
        assert vid_spent_b == 7
        assert tts_spent_b > 0
        assert multi_err_b["error"]["details"]["video_credits_spent"] == 7
        assert multi_err_b["error"]["details"]["run_credits_spent"] == tts_spent_b + 7
        assert multi_err_b["error"]["details"]["credits_spent"] == tts_spent_b + 7
        monkeypatch.setattr(pb_mod, "normalize_video_plate", orig_norm_fn)
        monkeypatch.setattr(pb_mod, "materialize_shot_manifest_plates", orig_mat_fn)
        monkeypatch.setattr(hf_adp, "estimate_l2", orig_est_l2)

        # ------------------------------------------------------------------
        # 5. R3 MAJOR #12 (runner preflight side): 4.0s Higgsfield shot with
        #    unverified pre-v2 v1 entry rejects pre-TTS (409, 0 TTS calls)!
        # ------------------------------------------------------------------
        shot_4s_r3 = {
            "id": "b0",
            "duration_s": 4.0,
            "mode": "t2v",
            "provider_id": "higgsfield",
            "prompt": "r3 major12 runner preflight 4s unverified v1 guard",
        }
        req_4s_r3 = pb_mod._build_shot_request(shot_4s_r3, width=360, height=640, fps=30)
        v1_4s_r3_key, _ = compute_legacy_video_cas_key_v1(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_4s_r3,
        )
        container.video_cas.put_file(
            v1_4s_r3_key,
            local_clip,
            metadata={"provider": "higgsfield", "billing_mode": "paid_cloud"},
        )
        _seed_studio_project(
            container,
            project_id="proj_r3m12_v1_4s",
            tts_suffix=" ل۱۲",
            extensions={
                "shot_manifest": {
                    "subject_id": "r3m12_4s",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [shot_4s_r3],
                },
                "video_gen_run_qa": False,
            },
        )
        m12_tts_calls = [0]

        def _forbid_m12_tts(_b: Any) -> bytes:
            m12_tts_calls[0] += 1
            raise AssertionError("TTS must NOT run when 4s unverified v1 entry blocks shot")

        with pytest.raises(PipelineExecutionError) as exc_m12:
            await runner.run(
                "proj_r3m12_v1_4s",
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=False,
                    expected_max_credits=5000,
                    job_id="job_r3m12_4s",
                ),
                synthesizer=_forbid_m12_tts,
            )
        assert exc_m12.value.status_code == 409
        assert exc_m12.value.code == "legacy_video_cas_unverified"
        assert m12_tts_calls[0] == 0

        await c_hf_m8.aclose()
    finally:
        await container.aclose()


def test_wave5_runner_pruning_and_bounded_wav_header_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pruned legacy shims, bounded WAV header read (zero ffprobe), & declarative routing."""
    import shutil
    import struct
    import wave

    from persiancraft.pipeline import runner as runner_mod

    # 1. Legacy reflection shim, _pad_mastered_audio_if_short, and hardcoded maps are deleted
    assert not hasattr(runner_mod, "_resolve_bundle_theme")
    assert not hasattr(runner_mod, "_pad_mastered_audio_if_short")
    assert not hasattr(runner_mod, "_DEFAULT_SCENE_TYPE_BY_VISUAL_MODE")
    assert not hasattr(runner_mod, "_SPONSOR_OVERLAY_TYPES")
    assert not hasattr(runner_mod, "_resolved_layer_to_spec")
    assert not hasattr(ModularPipelineRunner, "_load_project_context")
    assert not hasattr(ModularPipelineRunner, "_resolve_voice_provider")

    # 2. Bounded WAV header duration read handles PCM + IEEE-float without calling ffprobe
    pcm_wav = tmp_path / "pcm_2s.wav"
    sr = 48000
    with wave.open(str(pcm_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00\x00\x00" * (sr * 2))

    # Build a synthetic IEEE float32 WAV with an extra JUNK chunk before fmt/data
    f32_wav = tmp_path / "f32_1p5s.wav"
    n_frames = int(sr * 1.5)
    data_size = n_frames * 2 * 4
    junk_body = b"\x00" * 10
    fmt_body = struct.pack("<HHIIHH", 3, 2, sr, sr * 8, 8, 32)
    riff_size = 4 + (8 + len(junk_body)) + (8 + len(fmt_body)) + (8 + data_size)
    with f32_wav.open("wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE")
        fh.write(b"JUNK" + struct.pack("<I", len(junk_body)) + junk_body)
        fh.write(b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body)
        fh.write(b"data" + struct.pack("<I", data_size))
        fh.truncate(fh.tell() + data_size)

    def _forbid_ffprobe(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("ffprobe must not be invoked for valid WAV headers")

    monkeypatch.setattr(runner_mod.subprocess, "run", _forbid_ffprobe)
    assert runner_mod._probe_audio_duration_s(pcm_wav, "/usr/bin/ffprobe") == pytest.approx(
        2.0, abs=1e-3
    )
    assert runner_mod._probe_audio_duration_s(f32_wav, "/usr/bin/ffprobe") == pytest.approx(
        1.5, abs=1e-3
    )

    # 3. Hybrid beat partitioning and Pattern A vs Pattern B selection
    hard_cut_beats = [
        {
            "id": "b0",
            "visual_mode": "vector_motion",
            "start_ms": 0,
            "end_ms": 1000,
            "transition_in": "cut",
            "transition_ms": 0,
        },
        {
            "id": "b1",
            "visual_mode": "video_plate",
            "start_ms": 1000,
            "end_ms": 2000,
            "transition_in": "cut",
            "transition_ms": 0,
        },
        {
            "id": "b2",
            "visual_mode": "video_plate",
            "start_ms": 2000,
            "end_ms": 3000,
            "transition_in": "cut",
            "transition_ms": 0,
        },
        {
            "id": "b3",
            "visual_mode": "hero_art",
            "start_ms": 3000,
            "end_ms": 4000,
            "transition_in": "cut",
            "transition_ms": 0,
        },
    ]
    runs_a = runner_mod._partition_hybrid_beat_runs(hard_cut_beats)
    assert [r["kind"] for r in runs_a] == ["cdp", "video_plate", "cdp"]
    assert runs_a[1]["duration_ms"] == 2000
    assert runner_mod._select_hybrid_assembly_pattern(runs_a) == "concat_copy"

    xfade_beats = [dict(b) for b in hard_cut_beats]
    xfade_beats[1]["transition_in"] = "crossfade"
    xfade_beats[1]["transition_ms"] = 250
    runs_b = runner_mod._partition_hybrid_beat_runs(xfade_beats)
    assert runner_mod._select_hybrid_assembly_pattern(runs_b) == "xfade"

    # Continuous global ASS across heterogeneous runs also selects Pattern B
    from persiancraft.core.themes import RenderProfileSpec

    assert (
        runner_mod._select_hybrid_assembly_pattern(
            runs_a,
            render_profile=RenderProfileSpec(caption_mode="ass_rtl"),
        )
        == "xfade"
    )
    assert shutil.which("ffmpeg") is None or True


@pytest.mark.asyncio
async def test_wave5_hybrid_multistyle_short_assembly_pattern_a_and_b_offline_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mixed video_plate + 2D CDP Shorts lift the all-or-nothing gate in Pattern A & B."""
    import shutil
    import subprocess
    from datetime import UTC, datetime

    from persiancraft.core.domain import (
        AudioConfigSpec,
        BeatSpec,
        DisclosureProfile,
        PluginKind,
        ProjectMeta,
        ProjectSpecV1,
        VoiceProvenance,
    )
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.pipeline.media_qa import RECEIPT_SCHEMA, _canonical_sha256, sha256_file
    from persiancraft.providers.render.ffmpeg_spec import (
        BT709_TAIL_FILTER,
        VIDEO_TRACK_TIMESCALE,
        build_h264_broadcast_encode_args,
    )

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg and ffprobe required for offline hybrid assembly test")

    def _gen_silent_h264(dest: Path, *, color: str, duration_s: float) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=360x640:r=30:d={duration_s:.3f}",
            "-vf",
            f"setsar=1,{BT709_TAIL_FILTER}",
            *build_h264_broadcast_encode_args(
                fps=30,
                profile="4gb_safe",
                preset="ultrafast",
                crf=23,
                video_track_timescale=VIDEO_TRACK_TIMESCALE,
            ),
            "-an",
            "-movflags",
            "+faststart",
            str(dest),
        ]
        subprocess.run(cmd, check=True, capture_output=True, timeout=30)  # noqa: S603

    def _gen_master_m4a(dest: Path, *, duration_s: float) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration_s:.3f}",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                str(dest),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )

    def _pass_qa(video_path: Path, _expect: Any, **_kwargs: Any) -> dict[str, Any]:
        resolved = Path(video_path).resolve()
        rec: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "verdict": "PASS",
            "failed_ids": [],
            "warning_ids": [],
            "checks": [],
            "artifact": {
                "path": str(resolved),
                "bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            },
        }
        rec["receipt_sha256"] = _canonical_sha256(rec)
        return rec

    monkeypatch.setattr(runner_mod, "run_media_qa", _pass_qa)

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        plate_rel = "plates/hybrid_plate.mp4"
        _gen_silent_h264(assets_dir / plate_rel, color="#D93829", duration_s=1.2)
        master_m4a = tmp_path / "master.m4a"
        _gen_master_m4a(master_m4a, duration_s=2.4)

        monkeypatch.setattr(
            runner_mod,
            "_master_live_audio_for_render",
            lambda *_a, **_kw: (master_m4a, True),
        )

        render_plugin = container.registry.resolve(PluginKind.RENDER)
        monkeypatch.setattr(
            render_plugin,
            "healthcheck",
            lambda: {"ok": True, "ffmpeg_available": True, "live_render_ready": True},
        )

        def _fake_cdp(bundle: dict[str, Any], out_mp4: Path, **_kw: Any) -> dict[str, Any]:
            dur_s = max(0.2, float(bundle["canvas"]["total_duration_ms"]) / 1000.0)
            _gen_silent_h264(Path(out_mp4), color="#0B1F3A", duration_s=dur_s)
            return {"output_mp4": str(out_mp4), "bytes": Path(out_mp4).stat().st_size}

        def _fake_plate(bundle: dict[str, Any], out_mp4: Path, **_kw: Any) -> dict[str, Any]:
            dur_s = max(0.2, float(bundle["canvas"]["total_duration_ms"]) / 1000.0)
            _gen_silent_h264(Path(out_mp4), color="#D93829", duration_s=dur_s)
            return {"output_mp4": str(out_mp4), "bytes": Path(out_mp4).stat().st_size}

        monkeypatch.setattr(render_plugin, "execute_render_bundle", _fake_cdp)
        monkeypatch.setattr(render_plugin, "execute_video_plate_render", _fake_plate)

        runner = ModularPipelineRunner(container)

        for case_id, transition_in, transition_ms in (
            ("proj_hybrid_pattern_a", "cut", 0),
            ("proj_hybrid_pattern_b", "crossfade", 200),
        ):
            spec = ProjectSpecV1(
                project_meta=ProjectMeta(
                    id=case_id,
                    title="تست ویدیوی ترکیبی",
                    lang="fa",
                    aspect_ratio="9:16",
                    width=360,
                    height=640,
                    fps=30,
                ),
                beats=[
                    BeatSpec(
                        id="b0",
                        index=0,
                        is_hook=True,
                        display_text="بخش دو بعدی",
                        tts_text="بخش دو بعدی",
                        target_duration_ms=1200,
                        visual_mode="vector_motion",
                        scene_type="kinetic_typo",
                        transition_in="cut",
                        transition_ms=0,
                    ),
                    BeatSpec(
                        id="b1",
                        index=1,
                        display_text="بخش ویدیویی سه‌بعدی",
                        tts_text="بخش ویدیویی سه‌بعدی",
                        target_duration_ms=1200,
                        visual_mode="video_plate",
                        scene_type="kinetic_typo",
                        scene_props={"video_plate_url": plate_rel, "hud_mode": "ass_only"},
                        transition_in=transition_in,
                        transition_ms=transition_ms,
                    ),
                ],
                audio_config=AudioConfigSpec(
                    voice_provider="elevenlabs_rest",
                    voice_id="custom_fa_clone_01",
                    model_id="eleven_v4_turbo",
                ),
                disclosure=DisclosureProfile(
                    voice_provenance=VoiceProvenance.OWN_CLONE,
                    studio_disclosure_confirmed=True,
                ),
            )
            container.db.upsert_project(
                project_id=spec.project_meta.id,
                title=spec.project_meta.title,
                status=spec.project_meta.status.value,
                spec_json=spec.model_dump_json(),
                brand_kit_id=None,
                ad_campaign_id=None,
            )

            res = await runner.run(
                case_id,
                PipelineRunOptions(
                    dry_run=False,
                    execute_render=True,
                    expected_max_credits=500,
                    job_id=f"job_{case_id}",
                ),
                synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"hyb-{b.block_index}".encode(),
            )
            assert res.final_stage == JobStage.EXPORTED
            assert res.render_bundle["render_backend"] == "hybrid"
            assert res.render_bundle["locale"] == {"lang": "fa", "dir": "rtl"}
            assert isinstance(res.render_bundle["render_profile"], dict)
            out_mp4 = Path(res.render_bundle["render_manifest"]["output_mp4"])
            assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

            probe = subprocess.run(  # noqa: S603
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=codec_type,codec_name,width,height",
                    "-of",
                    "json",
                    str(out_mp4),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            streams = json.loads(probe.stdout)["streams"]
            v_streams = [s for s in streams if s["codec_type"] == "video"]
            a_streams = [s for s in streams if s["codec_type"] == "audio"]
            assert len(v_streams) == 1 and v_streams[0]["codec_name"] == "h264"
            assert (v_streams[0]["width"], v_streams[0]["height"]) == (360, 640)
            assert len(a_streams) == 1 and a_streams[0]["codec_name"] == "aac"
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_wave5_r5b_b2_b3_m6_hybrid_xfade_duration_overlays_and_temp_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify B2 zero-drift xfade overlap tails, B3 dom_rtl+disclosure+PNG+fonts, & M6 cleanup."""
    import shutil
    import subprocess

    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.providers.render import cdp_ffmpeg as cdp_mod
    from persiancraft.providers.render.ffmpeg_spec import (
        BT709_TAIL_FILTER,
        VIDEO_TRACK_TIMESCALE,
        build_h264_broadcast_encode_args,
    )

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg and ffprobe required for offline hybrid Pattern B test")

    def _gen_h264(dest: Path, *, color: str, duration_s: float) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={color}:s=360x640:r=30:d={duration_s:.3f}",
                "-vf",
                f"setsar=1,{BT709_TAIL_FILTER}",
                *build_h264_broadcast_encode_args(
                    fps=30,
                    profile="4gb_safe",
                    preset="ultrafast",
                    crf=23,
                    video_track_timescale=VIDEO_TRACK_TIMESCALE,
                ),
                "-an",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )

    def _gen_m4a(dest: Path, *, duration_s: float) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=440:sample_rate=48000:duration={duration_s:.3f}",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                str(dest),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )

    def _gen_rgba_png(dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=blue@0.5:s=120x60:d=0.1,format=rgba",
                "-frames:v",
                "1",
                str(dest),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )

    container = build_container(_make_settings(tmp_path))
    try:
        assets_dir = container.settings.resolved_assets_dir()
        fonts_dir = assets_dir / "fonts"
        fonts_dir.mkdir(parents=True, exist_ok=True)
        plate_rel = "plates/mid_plate.mp4"
        wm_rel = "watermarks/brand_logo.png"
        _gen_h264(assets_dir / plate_rel, color="#D93829", duration_s=1.0)
        _gen_rgba_png(assets_dir / wm_rel)

        # Total beat duration = 1200 + 1000 + 1200 = 3400ms (3.40s) with 250ms & 300ms xfades
        master_m4a = tmp_path / "master_3p4s.m4a"
        _gen_m4a(master_m4a, duration_s=3.4)

        render_dir = tmp_path / "render_b2_b3"
        out_mp4 = render_dir / "hybrid_b2_b3.mp4"

        captured_cdp_bundles: list[dict[str, Any]] = []
        captured_xfade_calls: list[dict[str, Any]] = []
        real_xfade = cdp_mod.assemble_hybrid_segments_xfade

        class _SpyRenderPlugin:
            def execute_render_bundle(
                self, bundle: dict[str, Any], seg_out: Path, **_kw: Any
            ) -> dict[str, Any]:
                captured_cdp_bundles.append(bundle)
                dur_s = max(0.2, float(bundle["canvas"]["total_duration_ms"]) / 1000.0)
                _gen_h264(Path(seg_out), color="#0B1F3A", duration_s=dur_s)
                return {"output_mp4": str(seg_out), "bytes": Path(seg_out).stat().st_size}

            def execute_video_plate_render(
                self, bundle: dict[str, Any], seg_out: Path, **_kw: Any
            ) -> dict[str, Any]:
                dur_s = max(0.2, float(bundle["canvas"]["total_duration_ms"]) / 1000.0)
                _gen_h264(Path(seg_out), color="#D93829", duration_s=dur_s)
                return {"output_mp4": str(seg_out), "bytes": Path(seg_out).stat().st_size}

            def assemble_hybrid_segments_xfade(
                self,
                segment_specs: list[dict[str, Any]],
                mastered_audio_path: Path | None,
                output_path: Path,
                **kwargs: Any,
            ) -> dict[str, Any]:
                ass_p = kwargs.get("ass_path")
                ass_content = Path(ass_p).read_text(encoding="utf-8") if ass_p else ""
                captured_xfade_calls.append(
                    {
                        "segment_specs": [dict(s) for s in segment_specs],
                        "ass_path": ass_p,
                        "ass_content": ass_content,
                        "fonts_dir": kwargs.get("fonts_dir"),
                        "hud_overlays": list(kwargs.get("hud_overlays") or []),
                        "allowed_roots": kwargs.get("allowed_roots"),
                    }
                )
                return real_xfade(
                    segment_specs,
                    mastered_audio_path,
                    output_path,
                    **kwargs,
                )

        bundle: dict[str, Any] = {
            "lang": "fa",
            "locale": {"lang": "fa", "dir": "rtl"},
            "render_profile": {"caption_mode": "dom_rtl"},
            "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 3400},
            "composition_graph": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 3400,
                "layers": [
                    {
                        "id": "system_rtl_captions",
                        "layer_type": "rtl_captions",
                        "enabled": True,
                        "time_window": {"start_ms": 0, "end_ms": None},
                        "props": {"max_words_per_chunk": 3},
                    },
                    {
                        "id": "paid_disclosure_banner",
                        "layer_type": "sponsor_banner",
                        "enabled": True,
                        "is_paid_promotion": True,
                        "time_window": {"start_ms": 0, "end_ms": None},
                        "props": {"disclosure_text": "تبلیغ رسمی حامی"},
                    },
                    {
                        "id": "brand_watermark",
                        "layer_type": "watermark",
                        "enabled": True,
                        "asset_ref": wm_rel,
                        "time_window": {"start_ms": 0, "end_ms": None},
                        "props": {"label": "Brand"},
                    },
                ],
            },
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "visual_mode": "vector_motion",
                    "scene_type": "kinetic_typo",
                    "start_ms": 0,
                    "end_ms": 1200,
                    "transition_in": "cut",
                    "transition_ms": 0,
                },
                {
                    "id": "b1",
                    "index": 1,
                    "visual_mode": "video_plate",
                    "scene_type": "kinetic_typo",
                    "start_ms": 1200,
                    "end_ms": 2200,
                    "transition_in": "crossfade",
                    "transition_ms": 250,
                    "scene_props": {"video_plate_url": plate_rel, "hud_mode": "auto"},
                },
                {
                    "id": "b2",
                    "index": 2,
                    "visual_mode": "vector_motion",
                    "scene_type": "kinetic_typo",
                    "start_ms": 2200,
                    "end_ms": 3400,
                    "transition_in": "crossfade",
                    "transition_ms": 300,
                },
            ],
            "word_timeline": {
                "total_duration_ms": 3400,
                "words": [
                    {"word": "شروع", "display_word": "شروع", "start_ms": 100, "end_ms": 600},
                    {"word": "میانه", "display_word": "میانه", "start_ms": 1300, "end_ms": 1900},
                    {"word": "پایان", "display_word": "پایان", "start_ms": 2400, "end_ms": 3200},
                ],
            },
        }

        runner = ModularPipelineRunner(container)
        result = runner._execute_hybrid_render(
            _SpyRenderPlugin(),
            bundle,
            out_mp4,
            render_dir=render_dir,
            audio_path=master_m4a,
            assets_root=assets_dir,
            profile="4gb_safe",
            audio_stream_copy=True,
        )
        assert result["hybrid_pattern"] == "xfade"
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

        # M6: Zero pc_hybrid_* temp directories or hybrid_segments leaked on success
        assert list(render_dir.glob("pc_hybrid_*")) == []
        assert not (render_dir / "hybrid_segments").exists()

        # B2: Exact overlap tail compensation on segments 0 and 1, untouched final segment 2
        # fps=30: 250ms -> floor(7.5)=7f -> 233ms; 300ms -> floor(9.0)=9f -> 300ms
        assert len(captured_cdp_bundles) == 2
        cdp_b0, cdp_b2 = captured_cdp_bundles
        assert cdp_b0["canvas"]["total_duration_ms"] == 1200 + 233
        assert cdp_b0["beats"][-1]["end_ms"] == 1200 + 233
        assert cdp_b0["beats"][-1]["duration_ms"] == 1200 + 233
        assert cdp_b0["canvas"]["total_frames"] == 43
        assert cdp_b2["canvas"]["total_duration_ms"] == 1200
        assert cdp_b2["beats"][-1]["end_ms"] == 1200

        # B3: Global ASS enabled even with caption_mode="dom_rtl"; CDP DOM captions suppressed;
        # disclosure pill + captions compiled; fonts_dir & PNG watermark hud_overlays forwarded
        assert len(captured_xfade_calls) == 1
        xf_call = captured_xfade_calls[0]
        assert xf_call["segment_specs"][0]["duration_ms"] == 1433
        assert xf_call["segment_specs"][1]["duration_ms"] == 1300
        assert xf_call["segment_specs"][2]["duration_ms"] == 1200
        assert xf_call["ass_path"] is not None
        assert "DisclosurePill" in xf_call["ass_content"]
        assert "تبلیغ رسمی حامی" in xf_call["ass_content"]
        assert "میانه" in xf_call["ass_content"]
        assert xf_call["fonts_dir"] == fonts_dir.resolve()
        assert len(xf_call["hud_overlays"]) == 1
        assert Path(xf_call["hud_overlays"][0]["path"]).resolve() == (assets_dir / wm_rel).resolve()
        for cdp_sub in captured_cdp_bundles:
            cdp_layer_ids = {ly["id"] for ly in cdp_sub["composition_graph"]["layers"]}
            assert "system_rtl_captions" not in cdp_layer_ids
            assert "paid_disclosure_banner" not in cdp_layer_ids
            assert "brand_watermark" not in cdp_layer_ids

        # B2 mathematical invariant: probed output video duration matches sum(D_k) = 3.40s <= 0.05s
        probe = subprocess.run(  # noqa: S603
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,duration",
                "-of",
                "json",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        streams = json.loads(probe.stdout)["streams"]
        v_dur = float([s for s in streams if s["codec_type"] == "video"][0]["duration"])
        a_dur = float([s for s in streams if s["codec_type"] == "audio"][0]["duration"])
        assert abs(v_dur - 3.40) <= 0.05, f"Expected ~3.40s video duration, got {v_dur:.4f}s"
        assert abs(a_dur - 3.40) <= 0.08, f"Expected ~3.40s audio duration, got {a_dur:.4f}s"

        # M6 error cleanup: simulated failure inside xfade leaves zero pc_hybrid_* dirs behind
        class _FailingXfadePlugin(_SpyRenderPlugin):
            def assemble_hybrid_segments_xfade(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
                raise RuntimeError("simulated xfade failure")

        err_dir = tmp_path / "render_m6_err"
        with pytest.raises(RuntimeError, match="simulated xfade failure"):
            runner._execute_hybrid_render(
                _FailingXfadePlugin(),
                bundle,
                err_dir / "should_not_exist.mp4",
                render_dir=err_dir,
                audio_path=master_m4a,
                assets_root=assets_dir,
                profile="4gb_safe",
                audio_stream_copy=True,
            )
        assert list(err_dir.glob("pc_hybrid_*")) == []
        _ = runner_mod
    finally:
        await container.aclose()


def test_wave5_r5b_m2_governor_wired_to_mix_sfx_bus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify M2: _master_live_audio_for_render forwards governor to mix_sfx_bus."""
    import wave

    from persiancraft.core.domain import (
        AudioConfigSpec,
        BeatSpec,
        ProjectMeta,
        ProjectSpecV1,
        SfxCue,
    )
    from persiancraft.pipeline import runner as runner_mod

    assets_root = tmp_path / "assets"
    sfx_dir = assets_root / "audio" / "sfx"
    sfx_dir.mkdir(parents=True, exist_ok=True)

    def _write_silence_wav(path: Path, *, sr: int = 48000, frames: int = 4800) -> None:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(b"\x00\x00" * frames)

    _write_silence_wav(sfx_dir / "pop.wav")
    voice_wav = tmp_path / "voice.wav"
    _write_silence_wav(voice_wav, frames=48000)

    seen_governors: list[Any] = []
    real_mix = runner_mod.mix_sfx_bus

    def _spy_mix(*args: Any, **kwargs: Any) -> Path:
        seen_governors.append(kwargs.get("governor"))
        return real_mix(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "mix_sfx_bus", _spy_mix)

    class _DummyGovernor:
        def __init__(self) -> None:
            self.registered: dict[str, Any] = {}

        def register_evictable_cache(self, name: str, fn: Any) -> None:
            self.registered[name] = fn

    class _NoopMasterPlugin:
        pass

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="m2_gov_test", title="تست حاکم منابع"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="تست",
                tts_text="تست",
                target_duration_ms=1000,
                sfx_cues=[SfxCue(sfx_id="pop", offset_ms=100)],
            )
        ],
        audio_config=AudioConfigSpec(),
    )
    gov = _DummyGovernor()
    monkeypatch.setattr(
        runner_mod.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )
    runner_mod._master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        _NoopMasterPlugin(),
        [],
        tmp_path / "render",
        tmp_path / "render" / "master.m4a",
        assets_root=assets_root,
        governor=gov,
    )
    assert seen_governors == [gov]
    assert "sfx_decode_cache" in gov.registered


def test_wave5_r5b_m7_wav_header_bounds_extensible_guid_and_atomic_pcm_wrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify M7: truncated WAV, 0xFFFE GUID validation, and atomic _wrap_raw_pcm_to_wav."""
    import os
    import struct
    import wave

    from persiancraft.pipeline import runner as runner_mod

    sr = 48000

    # 1. Truncated WAV data chunk header claiming 2s when file has only 64 payload bytes -> None
    trunc_wav = tmp_path / "truncated.wav"
    claimed_data_size = sr * 2 * 2 * 2
    fmt_pcm = struct.pack("<HHIIHH", 1, 2, sr, sr * 4, 4, 16)
    with trunc_wav.open("wb") as fh:
        fh.write(b"RIFF" + struct.pack("<I", 36 + claimed_data_size) + b"WAVE")
        fh.write(b"fmt " + struct.pack("<I", len(fmt_pcm)) + fmt_pcm)
        fh.write(b"data" + struct.pack("<I", claimed_data_size))
        fh.write(b"\x00" * 64)
    assert runner_mod._read_wav_duration_s(trunc_wav) is None

    # 2. WAVE_FORMAT_EXTENSIBLE (0xFFFE): valid PCM & IEEE Float GUIDs pass, bad/short -> None
    def _write_extensible_wav(
        path: Path, *, subformat_guid: bytes, fmt_size: int = 40, dur_s: float = 1.0
    ) -> None:
        block_align = 4
        data_bytes = int(sr * dur_s) * block_align
        fmt_body = struct.pack(
            "<HHIIHHHHI",
            0xFFFE,
            2,
            sr,
            sr * block_align,
            block_align,
            16,
            22,
            16,
            3,
        ) + subformat_guid
        fmt_body = fmt_body[:fmt_size]
        with path.open("wb") as fh:
            fh.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt_body) + 8 + data_bytes) + b"WAVE")
            fh.write(b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body)
            fh.write(b"data" + struct.pack("<I", data_bytes))
            fh.truncate(fh.tell() + data_bytes)

    good_pcm_ext = tmp_path / "ext_pcm.wav"
    _write_extensible_wav(good_pcm_ext, subformat_guid=runner_mod._WAV_SUBFORMAT_PCM_GUID)
    assert runner_mod._read_wav_duration_s(good_pcm_ext) == pytest.approx(1.0, abs=1e-3)

    good_f32_ext = tmp_path / "ext_f32.wav"
    _write_extensible_wav(
        good_f32_ext, subformat_guid=runner_mod._WAV_SUBFORMAT_IEEE_FLOAT_GUID, dur_s=1.25
    )
    assert runner_mod._read_wav_duration_s(good_f32_ext) == pytest.approx(1.25, abs=1e-3)

    bad_guid_ext = tmp_path / "ext_bad_guid.wav"
    _write_extensible_wav(bad_guid_ext, subformat_guid=b"\x99" * 16)
    assert runner_mod._read_wav_duration_s(bad_guid_ext) is None

    short_ext = tmp_path / "ext_short_fmt.wav"
    _write_extensible_wav(
        short_ext, subformat_guid=runner_mod._WAV_SUBFORMAT_PCM_GUID, fmt_size=24
    )
    assert runner_mod._read_wav_duration_s(short_ext) is None

    # 3. _wrap_raw_pcm_to_wav invalid args guard + RIFF 4GB guard + atomic os.replace & cleanup
    pcm_file = tmp_path / "raw.pcm"
    pcm_file.write_bytes(b"\x01\x00" * 2400)  # 0.1s at 24kHz mono 16-bit
    dest_wav = tmp_path / "wrapped.wav"

    assert runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav, channels=0) is None
    assert runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav, sample_width=0) is None
    assert runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav, sample_rate=0) is None
    assert runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav, channels=True) is None

    # RIFF uint32 overflow guard (> 0xFFFFFFFF - 36)
    orig_stat = Path.stat

    class _HugeStat:
        st_size = 0xFFFFFFFF

    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: _HugeStat() if self == pcm_file else orig_stat(self, *a, **kw),
    )
    assert runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav) is None
    monkeypatch.undo()

    # Atomic staging: failure mid-write cleans up temp file and preserves existing dest_wav
    dest_wav.write_bytes(b"ORIGINAL_SENTINEL")
    orig_replace = os.replace

    def _boom_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(runner_mod.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav)
    assert dest_wav.read_bytes() == b"ORIGINAL_SENTINEL"
    assert list(tmp_path.glob("*.tmp.wav")) == []

    # Success replaces atomically and leaves zero temp files
    monkeypatch.setattr(runner_mod.os, "replace", orig_replace)
    wrapped = runner_mod._wrap_raw_pcm_to_wav(pcm_file, dest_wav, sample_rate=24000, channels=1)
    assert wrapped == dest_wav
    assert list(tmp_path.glob("*.tmp.wav")) == []
    with wave.open(str(dest_wav), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400


@pytest.mark.asyncio
async def test_pr48_fix_b_runner_hybrid_scene_clock_lifted_scrim_and_lock_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #5: scene_type, internal xfade, clock, HTML HUD, lifted_ids, scrim, and lock."""
    import asyncio
    import math
    import threading

    from persiancraft.core.container import build_container
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
    from persiancraft.core.themes import RenderProfileSpec
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.providers.render import cdp_ffmpeg as cdp_mod

    # 1. Inline #5: distinguish omitted scene_type from explicit "blueprint_puppet"
    profile = RenderProfileSpec(
        default_scene_type="blueprint_puppet",
        prop_scene_routes={"bar_chart": ["bars"]},
    )
    b_omitted = BeatSpec.model_validate(
        {
            "id": "b_omit",
            "index": 0,
            "is_hook": True,
            "display_text": "تست",
            "tts_text": "تست",
            "scene_props": {"bars": [{"label": "A", "value": 10}]},
        }
    )
    b_explicit = BeatSpec.model_validate(
        {
            "id": "b_exp",
            "index": 1,
            "display_text": "تست دو",
            "tts_text": "تست دو",
            "scene_type": "blueprint_puppet",
            "scene_props": {"bars": [{"label": "B", "value": 20}]},
        }
    )
    b_puppet_fb = BeatSpec.model_validate(
        {
            "id": "b_pf",
            "index": 2,
            "display_text": "تست سه",
            "tts_text": "تست سه",
            "puppet_state": {"scene_type": "kinetic_typo"},
        }
    )
    spec_scene = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_scene_res", title="تست"),
        beats=[b_omitted, b_explicit, b_puppet_fb],
    )
    timed = runner_mod._build_timed_render_beats(
        spec_scene,
        WordTimelineV1(source_aligner="none", total_duration_ms=3000, words=[]),
        3000,
        render_profile=profile,
    )
    assert timed[0]["scene_type"] == "bar_chart"
    assert timed[1]["scene_type"] == "blueprint_puppet"
    assert timed[2]["scene_type"] == "kinetic_typo"

    # 2. Inline #6: internal plate transition triggers xfade; all-cut stays concat_copy
    runs_internal_xfade = runner_mod._partition_hybrid_beat_runs(
        [
            {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 1000},
            {
                "id": "b1",
                "visual_mode": "video_plate",
                "start_ms": 1000,
                "end_ms": 2000,
                "transition_in": "cut",
                "transition_ms": 0,
            },
            {
                "id": "b2",
                "visual_mode": "video_plate",
                "start_ms": 2000,
                "end_ms": 3000,
                "transition_in": "crossfade",
                "transition_ms": 300,
            },
        ]
    )
    assert runner_mod._select_hybrid_assembly_pattern(runs_internal_xfade) == "xfade"
    runs_all_cut = runner_mod._partition_hybrid_beat_runs(
        [
            {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 1000},
            {"id": "b1", "visual_mode": "video_plate", "start_ms": 1000, "end_ms": 2000},
            {"id": "b2", "visual_mode": "video_plate", "start_ms": 2000, "end_ms": 3000},
        ]
    )
    assert runner_mod._select_hybrid_assembly_pattern(runs_all_cut) == "concat_copy"

    # Setup container for hybrid render tests
    container = build_container(_make_settings(tmp_path))
    try:
        runner = runner_mod.ModularPipelineRunner(container)
        assets_dir = container.settings.resolved_assets_dir()
        (assets_dir / "plates").mkdir(parents=True, exist_ok=True)
        (assets_dir / "hud").mkdir(parents=True, exist_ok=True)
        png_1x1 = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01\xe5'\xde\xfc\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        (assets_dir / "plates" / "p.png").write_bytes(png_1x1)
        (assets_dir / "hud" / "wm.png").write_bytes(png_1x1)

        # 3. Inline #7: Single project frame clock for Pattern A concat_copy (4 x 440ms @ 30fps)
        seen_cdp_subs: list[dict[str, Any]] = []
        seen_plate_subs: list[dict[str, Any]] = []

        class _ClockPlugin:
            def execute_render_bundle(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                seen_cdp_subs.append(b)
                Path(out).write_bytes(b"MP4_CDP")
                return {"output_mp4": str(out), "bytes": 7}

            def execute_video_plate_render(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                seen_plate_subs.append(b)
                Path(out).write_bytes(b"MP4_PLATE")
                return {"output_mp4": str(out), "bytes": 9}

            def assemble_hybrid_segments_concat_copy(
                self, _segs: list[Path], _aud: Path | None, out: Path, **_kw: Any
            ) -> dict[str, Any]:
                Path(out).write_bytes(b"CONCAT_OUT")
                return {"output_mp4": str(out), "bytes": 10}

        clock_bundle = {
            "render_profile": {"caption_mode": "dom_rtl"},
            "canvas": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 1760,
                "total_frames": 53,
            },
            "composition_graph": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 1760,
                "layers": [],
            },
            "beats": [
                {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 440},
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "start_ms": 440,
                    "end_ms": 880,
                    "scene_props": {"video_plate_url": "plates/p.png"},
                },
                {"id": "b2", "visual_mode": "vector_motion", "start_ms": 880, "end_ms": 1320},
                {
                    "id": "b3",
                    "visual_mode": "video_plate",
                    "start_ms": 1320,
                    "end_ms": 1760,
                    "scene_props": {"video_plate_url": "plates/p.png"},
                },
            ],
        }
        clock_out = tmp_path / "render_clock" / "out.mp4"
        clock_res = runner._execute_hybrid_render(
            _ClockPlugin(),
            clock_bundle,
            clock_out,
            render_dir=tmp_path / "render_clock",
            audio_path=None,
            assets_root=assets_dir,
            profile="4gb_safe",
            audio_stream_copy=False,
        )
        assert clock_res["hybrid_pattern"] == "concat_copy"
        assert len(seen_cdp_subs) == 2 and len(seen_plate_subs) == 2
        cdp_f = [s["canvas"]["total_frames"] for s in seen_cdp_subs]
        plate_f = [s["beats"][0]["target_frames"] for s in seen_plate_subs]
        assert sum(cdp_f) + sum(plate_f) == 53
        for sub in seen_cdp_subs:
            dur = sub["composition_graph"]["total_duration_ms"]
            assert math.ceil((dur / 1000.0) * 30) == sub["canvas"]["total_frames"]

        # 4. Inline #8 + #9 + Minor 6876 + Minor 6755/7003 in Pattern B xfade
        # 4a. progress_bar stays in CDP; sponsor_banner + PNG watermark lifted;
        #     pill_highlight theme_pack gets NO scrim; required HTML over plate pre-renders HUD
        cdp_b_bundles: list[dict[str, Any]] = []
        plate_hud_bundles: list[dict[str, Any]] = []
        xfade_calls: list[dict[str, Any]] = []

        class _PatternBSpyPlugin:
            def execute_render_bundle(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                cdp_b_bundles.append(b)
                Path(out).write_bytes(b"CDP_SEG")
                return {"output_mp4": str(out), "bytes": 7}

            def execute_video_plate_render(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                plate_hud_bundles.append(b)
                Path(out).write_bytes(b"PLATE_HUD_SEG")
                return {"output_mp4": str(out), "bytes": 13}

            def assemble_hybrid_segments_xfade(
                self, seg_specs: list[dict[str, Any]], _aud: Path | None, out: Path, **kw: Any
            ) -> dict[str, Any]:
                xfade_calls.append({"segment_specs": seg_specs, **kw})
                Path(out).write_bytes(b"XFADE_OUT")
                return {"output_mp4": str(out), "bytes": 9}

        pattern_b_bundle = {
            "lang": "fa",
            "theme_pack": {"captions": {"style": "pill_highlight"}},
            "render_profile": {"caption_mode": "ass_rtl"},
            "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2400},
            "composition_graph": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 2400,
                "layers": [
                    {
                        "id": "system_rtl_captions",
                        "layer_type": "rtl_captions",
                        "enabled": True,
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                    {
                        "id": "progress_bar",
                        "layer_type": "progress_bar",
                        "enabled": True,
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                    {
                        "id": "sponsor_banner",
                        "layer_type": "sponsor_banner",
                        "enabled": True,
                        "is_paid_promotion": True,
                        "props": {"disclosure_text": "حمایت‌شده"},
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                    {
                        "id": "wm_png",
                        "layer_type": "watermark",
                        "enabled": True,
                        "asset_ref": "hud/wm.png",
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                    {
                        "id": "plate_html",
                        "layer_type": "custom_html",
                        "enabled": True,
                        "required": True,
                        "html": "<div>Plate HUD</div>",
                        "time_window": {"start_ms": 1200, "end_ms": 2400},
                    },
                ],
            },
            "beats": [
                {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 1200},
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "start_ms": 1200,
                    "end_ms": 2400,
                    "transition_in": "crossfade",
                    "transition_ms": 200,
                    "scene_props": {"video_plate_url": "plates/p.png"},
                },
            ],
            "word_timeline": {
                "total_duration_ms": 2400,
                "words": [{"word": "سلام", "display_word": "سلام", "start_ms": 100, "end_ms": 600}],
            },
        }
        with monkeypatch.context() as mp:
            mp.setattr(cdp_mod, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome"))
            runner._execute_hybrid_render(
                _PatternBSpyPlugin(),
                pattern_b_bundle,
                tmp_path / "render_pb" / "out.mp4",
                render_dir=tmp_path / "render_pb",
                audio_path=None,
                assets_root=assets_dir,
                profile="4gb_safe",
                audio_stream_copy=False,
            )

        assert len(cdp_b_bundles) == 1
        cdp_ids = {ly["id"] for ly in cdp_b_bundles[0]["composition_graph"]["layers"]}
        assert "progress_bar" in cdp_ids
        assert "system_rtl_captions" not in cdp_ids
        assert "sponsor_banner" not in cdp_ids
        assert "wm_png" not in cdp_ids
        # Required HTML overlapping plate beat was pre-rendered via execute_video_plate_render
        assert len(plate_hud_bundles) == 1
        assert plate_hud_bundles[0]["beats"][0]["scene_props"]["hud_mode"] == "cdp_transparent"
        assert plate_hud_bundles[0]["word_timeline"]["words"] == []
        assert len(xfade_calls) == 1
        assert "plate_hud.mp4" in xfade_calls[0]["segment_specs"][1]["path"]
        # Minor 6876: pill_highlight in theme_pack MUST NOT emit a bold_outline scrim
        assert xfade_calls[0]["scrim_png_path"] is None

        # 4b. HTML strictly inside CDP run does NOT trigger plate HUD pre-render, and bold_outline
        #     in theme_pack DOES generate a scrim
        plate_hud_bundles.clear()
        xfade_calls.clear()
        cdp_only_html = json.loads(json.dumps(pattern_b_bundle))
        cdp_only_html["theme_pack"] = {"captions": {"style": "bold_outline"}}
        cdp_only_html["composition_graph"]["layers"][-1]["time_window"] = {
            "start_ms": 0,
            "end_ms": 1000,
        }
        with monkeypatch.context() as mp:
            mp.setattr(cdp_mod, "resolve_chrome_binary", lambda *_a, **_kw: None)
            runner._execute_hybrid_render(
                _PatternBSpyPlugin(),
                cdp_only_html,
                tmp_path / "render_pb2" / "out.mp4",
                render_dir=tmp_path / "render_pb2",
                audio_path=None,
                assets_root=assets_dir,
                profile="4gb_safe",
                audio_stream_copy=False,
            )
        assert plate_hud_bundles == []
        assert xfade_calls[0]["scrim_png_path"] is not None

        # 4c. Minor 6755 & 7003: Missing or 0-byte assembler output raises RuntimeError
        class _NoWriteConcatPlugin(_ClockPlugin):
            def assemble_hybrid_segments_concat_copy(
                self, _segs: list[Path], _aud: Path | None, _out: Path, **_kw: Any
            ) -> dict[str, Any]:
                return {"ok": True}

        with pytest.raises(RuntimeError, match="missing or empty MP4"):
            runner._execute_hybrid_render(
                _NoWriteConcatPlugin(),
                clock_bundle,
                tmp_path / "render_empty_a" / "out.mp4",
                render_dir=tmp_path / "render_empty_a",
                audio_path=None,
                assets_root=assets_dir,
                profile="4gb_safe",
                audio_stream_copy=False,
            )

        class _ZeroByteXfadePlugin(_PatternBSpyPlugin):
            def assemble_hybrid_segments_xfade(
                self, _segs: list[dict[str, Any]], _aud: Path | None, out: Path, **_kw: Any
            ) -> dict[str, Any]:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                Path(out).write_bytes(b"")
                return {"ok": True}

        with monkeypatch.context() as mp:
            mp.setattr(cdp_mod, "resolve_chrome_binary", lambda *_a, **_kw: None)
            with pytest.raises(RuntimeError, match="missing or empty MP4"):
                runner._execute_hybrid_render(
                    _ZeroByteXfadePlugin(),
                    cdp_only_html,
                    tmp_path / "render_empty_b" / "out.mp4",
                    render_dir=tmp_path / "render_empty_b",
                    audio_path=None,
                    assets_root=assets_dir,
                    profile="4gb_safe",
                    audio_stream_copy=False,
                )

        # 5. Inline #10: Cancelling live hybrid runner.run() holds heavy lock & active job ID
        #    until the _execute_hybrid_render worker thread settles
        from persiancraft.core.domain import (
            AudioConfigSpec,
            DisclosureProfile,
            VoiceProvenance,
        )

        entered = threading.Event()
        release = threading.Event()
        settled = threading.Event()

        def _blocking_hybrid(*_a: Any, **_kw: Any) -> dict[str, Any]:
            entered.set()
            release.wait(timeout=5.0)
            settled.set()
            return {"output_mp4": str(tmp_path / "never.mp4"), "bytes": 0}

        cancel_spec = ProjectSpecV1(
            project_meta=ProjectMeta(
                id="proj_cancel_hyb",
                title="تست لغو قفل سنگین",
                aspect_ratio="9:16",
                width=360,
                height=640,
                fps=30,
            ),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="شروع",
                    tts_text="شروع",
                    target_duration_ms=1000,
                    visual_mode="vector_motion",
                ),
                BeatSpec(
                    id="b1",
                    index=1,
                    display_text="پلیت",
                    tts_text="پلیت",
                    target_duration_ms=1000,
                    visual_mode="video_plate",
                    scene_props={"video_plate_url": "plates/p.png", "hud_mode": "ass_only"},
                ),
            ],
            audio_config=AudioConfigSpec(
                voice_provider="elevenlabs_rest",
                voice_id="custom_fa_clone_01",
                model_id="eleven_v4_turbo",
            ),
            disclosure=DisclosureProfile(
                voice_provenance=VoiceProvenance.OWN_CLONE,
                studio_disclosure_confirmed=True,
            ),
        )
        container.db.upsert_project(
            project_id=cancel_spec.project_meta.id,
            title=cancel_spec.project_meta.title,
            status=cancel_spec.project_meta.status.value,
            spec_json=cancel_spec.model_dump_json(),
            brand_kit_id=None,
            ad_campaign_id=None,
        )
        with monkeypatch.context() as mp:
            mp.setattr(runner, "_execute_hybrid_render", _blocking_hybrid)
            mp.setattr(
                runner_mod,
                "_master_live_audio_for_render",
                lambda *_a, **_kw: (None, False),
            )
            mp.setattr(
                runner_mod.shutil,
                "which",
                lambda name: f"/usr/bin/{name}" if name in {"ffmpeg", "node"} else None,
            )
            mp.setattr(cdp_mod, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome"))
            run_task = asyncio.create_task(
                runner.run(
                    "proj_cancel_hyb",
                    runner_mod.PipelineRunOptions(
                        dry_run=False,
                        execute_render=True,
                        expected_max_credits=500,
                        job_id="job_cancel_hyb_01",
                    ),
                    synthesizer=lambda b: b"fLaC\x00\x00\x00\x22" + f"c-{b.block_index}".encode(),
                )
            )
            for _ in range(200):
                if entered.is_set():
                    break
                await asyncio.sleep(0.01)
            assert entered.is_set()
            assert container.governor._heavy_semaphore.locked()
            run_task.cancel()
            await asyncio.sleep(0.05)
            assert not run_task.done()
            assert not settled.is_set()
            assert container.governor._heavy_semaphore.locked()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await run_task
            assert settled.is_set()
            assert not container.governor._heavy_semaphore.locked()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_pr48_r2_hybrid_caption_none_xfade_hud_png_once_and_preview_effective_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 Finding #3: Pattern A caption_mode='none', Pattern B hud_png_ref once, preview digest."""
    from datetime import UTC, datetime, timedelta

    from persiancraft.core.domain import (
        AdCampaignSpec,
        BeatSpec,
        BrandKitSpec,
        OverlayLayerSpec,
        ProjectMeta,
    )
    from persiancraft.pipeline.preview_queue import compute_effective_composition_digest
    from persiancraft.providers.render import cdp_ffmpeg as cdp_mod

    settings = _make_settings(tmp_path)
    container = build_container(settings)
    try:
        runner = ModularPipelineRunner(container)
        assets_dir = settings.resolved_assets_dir()
        (assets_dir / "plates").mkdir(parents=True, exist_ok=True)
        (assets_dir / "hud").mkdir(parents=True, exist_ok=True)
        png_1x1 = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01\xe5'\xde\xfc\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        (assets_dir / "plates" / "p.png").write_bytes(png_1x1)
        (assets_dir / "hud" / "wm.png").write_bytes(png_1x1)
        (assets_dir / "hud" / "beat_badge.png").write_bytes(png_1x1)

        # 3a. Pattern A (concat_copy) with caption_mode="none" clears caption words & caption
        #     layers on plate & CDP sub-bundles while preserving non-caption HUD layers!
        seen_cdp_a: list[dict[str, Any]] = []
        seen_plate_a: list[dict[str, Any]] = []

        class _SpyPluginA:
            def execute_render_bundle(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                seen_cdp_a.append(b)
                Path(out).write_bytes(b"CDP_A")
                return {"output_mp4": str(out), "bytes": 5}

            def execute_video_plate_render(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                seen_plate_a.append(b)
                Path(out).write_bytes(b"PLATE_A")
                return {"output_mp4": str(out), "bytes": 7}

            def assemble_hybrid_segments_concat_copy(
                self, _segs: list[Path], _aud: Path | None, out: Path, **_kw: Any
            ) -> dict[str, Any]:
                Path(out).write_bytes(b"OUT_A")
                return {"output_mp4": str(out), "bytes": 5}

        bundle_cap_none = {
            "render_profile": {"caption_mode": "none"},
            "canvas": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 2000,
                "total_frames": 60,
            },
            "composition_graph": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 2000,
                "layers": [
                    {
                        "id": "system_rtl_captions",
                        "layer_type": "rtl_captions",
                        "enabled": True,
                        "time_window": {"start_ms": 0, "end_ms": 2000},
                    },
                    {
                        "id": "wm_png",
                        "layer_type": "watermark",
                        "enabled": True,
                        "asset_ref": "hud/wm.png",
                        "time_window": {"start_ms": 0, "end_ms": 2000},
                    },
                    {
                        "id": "sponsor_pill",
                        "layer_type": "sponsor_banner",
                        "enabled": True,
                        "props": {"disclosure_text": "حمایت‌شده"},
                        "time_window": {"start_ms": 0, "end_ms": 2000},
                    },
                ],
            },
            "beats": [
                {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 1000},
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "start_ms": 1000,
                    "end_ms": 2000,
                    "scene_props": {"video_plate_url": "plates/p.png"},
                },
            ],
            "word_timeline": {
                "total_duration_ms": 2000,
                "words": [
                    {"word": "اول", "display_word": "اول", "start_ms": 100, "end_ms": 500},
                    {"word": "دوم", "display_word": "دوم", "start_ms": 1100, "end_ms": 1600},
                ],
            },
        }
        res_a = runner._execute_hybrid_render(
            _SpyPluginA(),
            bundle_cap_none,
            tmp_path / "render_cap_none" / "out.mp4",
            render_dir=tmp_path / "render_cap_none",
            audio_path=None,
            assets_root=assets_dir,
            profile="4gb_safe",
            audio_stream_copy=False,
        )
        assert res_a["hybrid_pattern"] == "concat_copy"
        assert len(seen_plate_a) == 1 and len(seen_cdp_a) == 1
        assert seen_plate_a[0]["word_timeline"]["words"] == []
        assert seen_plate_a[0]["timeline"]["words"] == []
        assert seen_cdp_a[0]["word_timeline"]["words"] == []
        plate_layer_ids = {ly["id"] for ly in seen_plate_a[0]["composition_graph"]["layers"]}
        assert "system_rtl_captions" not in plate_layer_ids
        assert {"wm_png", "sponsor_pill"}.issubset(plate_layer_ids)

        # 3b. Pattern B (xfade) plate beat with BOTH required custom_html AND beat-local
        #     hud_png_ref composites beat-local PNG EXACTLY ONCE (stripped in pre-render,
        #     drawn once in final xfade assembly with global HUD overlays).
        seen_plate_hud_b: list[dict[str, Any]] = []
        seen_xfade_b: list[dict[str, Any]] = []

        class _SpyPluginB:
            def execute_render_bundle(
                self, _b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                Path(out).write_bytes(b"CDP_B")
                return {"output_mp4": str(out), "bytes": 5}

            def execute_video_plate_render(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                seen_plate_hud_b.append(b)
                Path(out).write_bytes(b"PLATE_HUD_B")
                return {"output_mp4": str(out), "bytes": 11}

            def assemble_hybrid_segments_xfade(
                self, seg_specs: list[dict[str, Any]], _aud: Path | None, out: Path, **kw: Any
            ) -> dict[str, Any]:
                seen_xfade_b.append({"segment_specs": seg_specs, **kw})
                Path(out).write_bytes(b"OUT_B")
                return {"output_mp4": str(out), "bytes": 5}

        bundle_b = {
            "lang": "fa",
            "render_profile": {"caption_mode": "ass_rtl"},
            "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2400},
            "composition_graph": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 2400,
                "layers": [
                    {
                        "id": "wm_png",
                        "layer_type": "watermark",
                        "enabled": True,
                        "asset_ref": "hud/wm.png",
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                    {
                        "id": "plate_html",
                        "layer_type": "custom_html",
                        "enabled": True,
                        "required": True,
                        "html": "<div>Live HTML</div>",
                        "time_window": {"start_ms": 1200, "end_ms": 2400},
                    },
                ],
            },
            "beats": [
                {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 1200},
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "start_ms": 1200,
                    "end_ms": 2400,
                    "transition_in": "crossfade",
                    "transition_ms": 200,
                    "scene_props": {
                        "video_plate_url": "plates/p.png",
                        "hud_png_ref": "hud/beat_badge.png",
                    },
                },
            ],
        }
        with monkeypatch.context() as mp:
            mp.setattr(cdp_mod, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome"))
            runner._execute_hybrid_render(
                _SpyPluginB(),
                bundle_b,
                tmp_path / "render_b_once" / "out.mp4",
                render_dir=tmp_path / "render_b_once",
                audio_path=None,
                assets_root=assets_dir,
                profile="4gb_safe",
                audio_stream_copy=False,
            )

        assert len(seen_plate_hud_b) == 1
        assert "hud_png_ref" not in seen_plate_hud_b[0]["beats"][0]["scene_props"]
        assert len(seen_xfade_b) == 1
        final_huds = seen_xfade_b[0]["hud_overlays"]
        beat_badge_entries = [
            ov for ov in final_huds if Path(ov["path"]).name == "beat_badge.png"
        ]
        wm_entries = [ov for ov in final_huds if Path(ov["path"]).name == "wm.png"]
        assert len(beat_badge_entries) == 1
        assert beat_badge_entries[0]["start_ms"] == 1200
        assert beat_badge_entries[0]["end_ms"] == 2400
        assert len(wm_entries) == 1

        # 3c. generate_preview_frames computes & dispatches effective_composition_digest
        bk = BrandKitSpec(
            id="bk_r2_digest",
            name="Brand R2",
            watermark_layer=OverlayLayerSpec(
                id="bk_wm",
                layer_type=OverlayLayerType.WATERMARK,
                props={"text": "برند"},
            ),
        )
        now_utc = datetime.now(UTC)
        ad = AdCampaignSpec(
            id="ad_r2_digest",
            name="Ad R2",
            sponsor_name="حامی R2",
            enabled=True,
            starts_at=now_utc - timedelta(hours=1),
            ends_at=now_utc + timedelta(hours=1),
        )
        container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())
        container.db.upsert_ad_campaign(
            ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
        )
        spec_r2 = ProjectSpecV1(
            project_meta=ProjectMeta(
                id="proj_r2_eff_digest",
                title="تست دایجست مؤثر",
                brand_kit_id=bk.id,
                ad_campaign_id=ad.id,
            ),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام",
                    tts_text="سلام",
                    target_duration_ms=1500,
                )
            ],
        )
        from persiancraft.core.db import serialize_project_spec_json

        container.db.upsert_project(
            project_id=spec_r2.project_meta.id,
            title=spec_r2.project_meta.title,
            status=spec_r2.project_meta.status.value,
            spec_json=serialize_project_spec_json(spec_r2),
            brand_kit_id=bk.id,
            ad_campaign_id=ad.id,
        )
        split_container = container.with_settings(
            settings.model_copy(update={"split_render_worker": True})
        )
        split_runner = ModularPipelineRunner(split_container)
        dispatched_calls: list[dict[str, Any]] = []

        def _spy_dispatcher(**kw: Any) -> dict[str, Any]:
            dispatched_calls.append(kw)
            return {"ok": True, "images": [str(tmp_path / "preview.jpg")]}

        await split_runner.generate_preview_frames(
            spec_r2.project_meta.id,
            preview_frames=[0],
            preview_dispatcher=_spy_dispatcher,
        )
        assert len(dispatched_calls) == 1
        call_kw = dispatched_calls[0]
        bp = call_kw["bundle_payload"]
        expected_eff = compute_effective_composition_digest(
            spec_r2,
            brand_kit=bk,
            ad_campaign=ad,
            campaign_active=True,
            theme_pack=bp["theme_pack"],
            render_profile=bp["render_profile"],
        )
        assert bp["effective_composition_digest"] == expected_eff
        assert call_kw["expected_composition_digest"] == expected_eff
    finally:
        await container.aclose()


async def test_pr48_r3_pattern_b_xfade_caption_mode_none_suppresses_cdp_captions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #48 R3 (#7): Pattern B (xfade) honors caption_mode='none' on CDP sub-bundles
    even when global ASS is not emitted, while preserving non-caption overlays."""
    settings = _make_settings(tmp_path)
    container = build_container(settings)
    try:
        runner = ModularPipelineRunner(container)
        assets_dir = settings.resolved_assets_dir()
        (assets_dir / "plates").mkdir(parents=True, exist_ok=True)
        (assets_dir / "hud").mkdir(parents=True, exist_ok=True)
        png_1x1 = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01\xe5'\xde\xfc\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        (assets_dir / "plates" / "p.png").write_bytes(png_1x1)
        (assets_dir / "hud" / "wm.png").write_bytes(png_1x1)

        seen_cdp_bundles: list[dict[str, Any]] = []
        seen_xfade_calls: list[dict[str, Any]] = []

        class _SpyXfadePlugin:
            def execute_render_bundle(
                self, b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                seen_cdp_bundles.append(b)
                Path(out).write_bytes(b"CDP_NONE")
                return {"output_mp4": str(out), "bytes": 8}

            def assemble_hybrid_segments_xfade(
                self, seg_specs: list[dict[str, Any]], _aud: Path | None, out: Path, **kw: Any
            ) -> dict[str, Any]:
                seen_xfade_calls.append({"segment_specs": seg_specs, **kw})
                Path(out).write_bytes(b"OUT_NONE")
                return {"output_mp4": str(out), "bytes": 8}

        # No ASS pills + caption_mode="none" => ass_path is None (use_global_ass=False),
        # yet CDP sub-bundle MUST still strip captions & clear word_timeline while keeping
        # non-caption overlays (like progress_bar).
        bundle = {
            "lang": "fa",
            "render_profile": {"caption_mode": "none"},
            "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2400},
            "word_timeline": {
                "total_duration_ms": 2400,
                "words": [{"word": "سلام", "start_ms": 100, "end_ms": 500}],
            },
            "composition_graph": {
                "width": 360,
                "height": 640,
                "fps": 30,
                "total_duration_ms": 2400,
                "layers": [
                    {
                        "id": "system_rtl_captions",
                        "layer_type": "rtl_captions",
                        "enabled": True,
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                    {
                        "id": "prog_bar",
                        "layer_type": "progress_bar",
                        "enabled": True,
                        "time_window": {"start_ms": 0, "end_ms": 2400},
                    },
                ],
            },
            "beats": [
                {"id": "b0", "visual_mode": "vector_motion", "start_ms": 0, "end_ms": 1200},
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "start_ms": 1200,
                    "end_ms": 2400,
                    "transition_in": "crossfade",
                    "transition_ms": 200,
                    "scene_props": {"video_plate_url": "plates/p.png"},
                },
            ],
        }
        from persiancraft.providers.render import cdp_ffmpeg

        monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        res = runner._execute_hybrid_render(
            _SpyXfadePlugin(),
            bundle,
            tmp_path / "render_b_none" / "out.mp4",
            render_dir=tmp_path / "render_b_none",
            audio_path=None,
            assets_root=assets_dir,
            profile="4gb_safe",
            audio_stream_copy=False,
        )
        assert res["hybrid_pattern"] == "xfade"
        assert len(seen_xfade_calls) == 1
        assert seen_xfade_calls[0]["ass_path"] is None
        assert len(seen_cdp_bundles) == 1
        cdp_layers = {ly["id"] for ly in seen_cdp_bundles[0]["composition_graph"]["layers"]}
        assert "system_rtl_captions" not in cdp_layers
        assert "prog_bar" in cdp_layers
        assert seen_cdp_bundles[0]["word_timeline"]["words"] == []
        assert seen_cdp_bundles[0]["timeline"]["words"] == []
    finally:
        await container.aclose()




