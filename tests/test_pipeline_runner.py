"""Comprehensive tests for ModularPipelineRunner and live SSE Jobs API router."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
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
    assert synth_calls == [0, 1]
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
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_crash_1"),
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
        PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_crash_1"),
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
    _seed_studio_project(
        container,
        project_id="proj_no_synth",
        voice_provider="tiny_ava_v2",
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
