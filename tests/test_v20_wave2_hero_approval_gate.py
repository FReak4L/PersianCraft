"""Tests for PersianCraft v2.0 Wave 2 BEFORE_TTS_SPEND Hero Approval Gate & Zero-Credit Previews."""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import AudioBlockSpec, JobStage, PluginKind, ProjectSpecV1
from persiancraft.core.governor import ResourceSnapshot
from persiancraft.core.hooks import HookEvent
from persiancraft.core.security import (
    clear_runtime_secrets,
    hash_password,
    register_runtime_secret,
)
from persiancraft.core.settings import Settings
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)
from persiancraft.providers.render.cdp_ffmpeg import resolve_chrome_binary


def _make_settings(
    tmp_path: Path,
    *,
    split_render_worker: bool = False,
) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        split_render_worker=split_render_worker,
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _seed_project(
    container: StudioContainer,
    project_id: str = "proj_hero_01",
    *,
    extensions: dict[str, Any] | None = None,
    tts_suffix: str = "",
    beat_scene_props: dict[str, Any] | None = None,
) -> ProjectSpecV1:
    beat1: dict[str, Any] = {
        "id": "b1",
        "index": 1,
        "is_hook": False,
        "display_text": "قبل از خرج اعتبار صدا، قاب‌های کلیدی را بررسی می‌کنیم.",
        "tts_text": f"قبل از خرج اعتبار صدا، قاب‌های کلیدی را بررسی می‌کنیم.{tts_suffix}",
        "target_duration_ms": 2500,
        "visual_mode": "hero_art",
        "scene_type": "title_card",
        "scene_props": (
            beat_scene_props if beat_scene_props is not None else {"headline": "تأیید قاب"}
        ),
        "transition_in": "crossfade",
        "transition_ms": 300,
    }
    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": project_id,
                "title": "تست گیت تأیید قاب کلیدی",
                "lang": "fa",
                "style_pack_id": "blueprint_puppet",
                "typography_pack_id": "fa_bold_lalezar",
                "safe_zone_profile": "universal",
                "fps": 30,
            },
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "چرا باید اول شیت پیش‌نمایش را ببینیم؟",
                    "tts_text": f"چرا باید اول شیت پیش‌نمایش را ببینیم؟{tts_suffix}",
                    "target_duration_ms": 2000,
                    "visual_mode": "vector_motion",
                },
                beat1,
            ],
            "audio_config": {
                "voice_provider": "elevenlabs_rest",
                "voice_id": "inf_persian_clone_01",
                "model_id": "eleven_v4_turbo",
            },
            "extensions": extensions or {},
        }
    )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
        brand_kit_id=None,
        ad_campaign_id=None,
    )
    return spec


def _ledger_counts(container: StudioContainer) -> tuple[int, int, int]:
    """Return (total_rows, reserved_credits, committed_credits) from credit_ledger."""
    with container.db.read_connection() as conn:
        total_rows = int(conn.execute("SELECT COUNT(*) FROM credit_ledger").fetchone()[0])
        reserved = int(
            conn.execute(
                "SELECT COALESCE(SUM(est_credits), 0) FROM credit_ledger WHERE status = 'RESERVED'"
            ).fetchone()[0]
        )
        committed = int(
            conn.execute(
                "SELECT COALESCE(SUM(COALESCE(actual_credits, est_credits)), 0) "
                "FROM credit_ledger WHERE status = 'COMMITTED'"
            ).fetchone()[0]
        )
    return total_rows, reserved, committed


def _fake_synth(calls: list[int]) -> Any:
    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        calls.append(block.block_index)
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    return _synth


async def test_hero_gate_blocks_live_tts_with_zero_credits_and_records_sse_and_step(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_gate_opt")
    runner = ModularPipelineRunner(container)
    synth_calls: list[int] = []

    with pytest.raises(PipelineExecutionError) as exc_info:
        await runner.run(
            "proj_gate_opt",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=500,
                job_id="job_gate_blocked_01",
                require_hero_approval=True,
            ),
            synthesizer=_fake_synth(synth_calls),
        )

    err = exc_info.value
    assert err.status_code == 412
    assert err.code == "hero_approval_required"
    assert err.details["project_id"] == "proj_gate_opt"
    assert err.details["job_id"] == "job_gate_blocked_01"
    assert err.details["credits_spent"] == 0
    assert err.details["uncached_credits"] > 0

    # Zero synthesizer calls and zero reserved/committed ledger credits
    assert synth_calls == []
    assert container.ledger.daily_spent_or_reserved() == 0
    total_rows, reserved, committed = _ledger_counts(container)
    assert (total_rows, reserved, committed) == (0, 0, 0)

    # Job steps and SSE event stream record hero_approval_required under FAILED stage
    steps = {s["step_key"]: s for s in container.db.get_job_steps("job_gate_blocked_01")}
    assert "hero_approval_gate" in steps
    assert steps["hero_approval_gate"]["stage"] == JobStage.FAILED.value
    step_payload = json.loads(steps["hero_approval_gate"]["payload_json"])
    assert step_payload["reason"] == "hero_approval_required"
    assert step_payload["credits_spent"] == 0

    events = runner.get_job_events("job_gate_blocked_01")
    gate_events = [e for e in events if e["event"] == "hero_approval_required"]
    assert len(gate_events) == 1
    assert gate_events[0]["stage"] == JobStage.FAILED.value
    assert gate_events[0]["credits_spent"] == 0
    await container.aclose()


async def test_capsule_extension_require_hero_approval_blocks_live_but_allows_dry_run(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_capsule_gate",
        extensions={"require_hero_approval": True, "capsule_id": "cinema_noir"},
    )
    runner = ModularPipelineRunner(container)
    synth_calls: list[int] = []

    # dry_run=True MUST succeed freely so operators can lint/estimate/preview
    dry_res = await runner.run(
        "proj_capsule_gate",
        PipelineRunOptions(dry_run=True, job_id="job_capsule_dry"),
    )
    assert dry_res.final_stage == JobStage.QA_PASS
    assert dry_res.credits_spent == 0

    # Live run without approval MUST block with 412 and 0 credits
    with pytest.raises(PipelineExecutionError) as exc_info:
        await runner.run(
            "proj_capsule_gate",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=500,
                job_id="job_capsule_live_blocked",
            ),
            synthesizer=_fake_synth(synth_calls),
        )

    assert exc_info.value.status_code == 412
    assert exc_info.value.code == "hero_approval_required"
    assert synth_calls == []
    assert container.ledger.daily_spent_or_reserved() == 0
    assert _ledger_counts(container) == (0, 0, 0)
    await container.aclose()


async def test_approve_hero_persists_approval_audit_and_unblocks_live_run(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(
        container,
        project_id="proj_approve_flow",
        extensions={"require_hero_approval": True},
    )
    runner = ModularPipelineRunner(container)
    synth_calls: list[int] = []

    # Missing project raises 404 project_not_found
    with pytest.raises(PipelineExecutionError) as missing_exc:
        runner.approve_hero("proj_does_not_exist")
    assert missing_exc.value.status_code == 404
    assert missing_exc.value.code == "project_not_found"

    # Secret redaction check on note / contact_sheet_path
    sheet_path_str = str(tmp_path / "contact_sheet.jpg")
    secret_val = "sk_super_secret_hero_token_987654321"
    register_runtime_secret(secret_val)
    try:
        approval = runner.approve_hero(
            "proj_approve_flow",
            contact_sheet_path=sheet_path_str,
            note=f"approved cleanly (do not leak {secret_val})",
        )
    finally:
        clear_runtime_secrets()

    assert approval["ok"] is True
    assert approval["project_id"] == "proj_approve_flow"
    assert approval["hero_approved"] is True
    assert isinstance(approval["hero_approved_at"], str) and approval["hero_approved_at"]
    assert secret_val not in json.dumps(approval)

    # DB project spec reflects persisted hero_approved metadata
    row = container.db.get_project("proj_approve_flow")
    assert row is not None
    persisted_spec = ProjectSpecV1.model_validate_json(row["spec_json"])
    assert persisted_spec.extensions["hero_approved"] is True
    assert persisted_spec.extensions["hero_approved_at"] == approval["hero_approved_at"]
    assert persisted_spec.extensions["hero_contact_sheet_path"] == sheet_path_str
    assert secret_val not in persisted_spec.extensions["hero_approval_note"]

    # Audit log recorded hero_approved action
    audits = container.db.list_audit_logs(limit=20)
    hero_audits = [a for a in audits if a["action"] == "hero_approved"]
    assert len(hero_audits) == 1
    assert hero_audits[0]["target"] == "proj_approve_flow"
    assert secret_val not in (hero_audits[0]["detail_json"] or "")

    # Subsequent live run now proceeds and synthesizes cleanly
    res = await runner.run(
        "proj_approve_flow",
        PipelineRunOptions(
            dry_run=False,
            expected_max_credits=500,
            job_id="job_after_approve",
            require_hero_approval=True,
        ),
        synthesizer=_fake_synth(synth_calls),
    )
    assert res.final_stage == JobStage.EXPORTED
    assert len(synth_calls) == 2
    assert res.blocks_synthesized == 2
    assert res.credits_spent > 0
    await container.aclose()


async def test_options_hero_approved_true_allows_live_run(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_opt_approved")
    runner = ModularPipelineRunner(container)
    synth_calls: list[int] = []

    res = await runner.run(
        "proj_opt_approved",
        PipelineRunOptions(
            dry_run=False,
            expected_max_credits=500,
            job_id="job_opt_approved",
            require_hero_approval=True,
            hero_approved=True,
        ),
        synthesizer=_fake_synth(synth_calls),
    )
    assert res.final_stage == JobStage.EXPORTED
    assert len(synth_calls) == 2
    assert res.credits_spent > 0
    await container.aclose()


async def test_before_tts_spend_hook_can_dynamically_approve_or_enforce_gate(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_hook_enforce", tts_suffix=" الف")
    _seed_project(container, project_id="proj_hook_approve", tts_suffix=" ب")
    runner = ModularPipelineRunner(container)

    # Case A: Hook dynamically enforces require_hero_approval=True before any reservation
    seen_payloads: list[dict[str, Any]] = []

    def _enforce_hook(payload: dict[str, Any]) -> dict[str, Any]:
        seen_payloads.append(dict(payload))
        return {**payload, "require_hero_approval": True}

    container.hooks.subscribe(
        HookEvent.BEFORE_TTS_SPEND,
        "test_enforce_hero",
        _enforce_hook,
        priority=10,
    )
    enforce_calls: list[int] = []
    with pytest.raises(PipelineExecutionError) as exc_enforce:
        await runner.run(
            "proj_hook_enforce",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=500,
                job_id="job_hook_enforced",
                require_hero_approval=False,
            ),
            synthesizer=_fake_synth(enforce_calls),
        )

    assert exc_enforce.value.status_code == 412
    assert exc_enforce.value.code == "hero_approval_required"
    assert enforce_calls == []
    assert _ledger_counts(container) == (0, 0, 0)
    assert seen_payloads[-1]["require_hero_approval"] is False
    assert seen_payloads[-1]["hero_approved"] is False

    container.hooks.unsubscribe(HookEvent.BEFORE_TTS_SPEND, "test_enforce_hero")

    # Case B: Hook dynamically approves hero_approved=True when options require approval
    def _approve_hook(payload: dict[str, Any]) -> dict[str, Any]:
        seen_payloads.append(dict(payload))
        return {**payload, "hero_approved": True}

    container.hooks.subscribe(
        HookEvent.BEFORE_TTS_SPEND,
        "test_approve_hero",
        _approve_hook,
        priority=10,
    )
    approve_calls: list[int] = []
    res = await runner.run(
        "proj_hook_approve",
        PipelineRunOptions(
            dry_run=False,
            expected_max_credits=500,
            job_id="job_hook_approved",
            require_hero_approval=True,
            hero_approved=False,
        ),
        synthesizer=_fake_synth(approve_calls),
    )

    assert res.final_stage == JobStage.EXPORTED
    assert len(approve_calls) == 2
    assert seen_payloads[-1]["require_hero_approval"] is True
    assert seen_payloads[-1]["hero_approved"] is False
    await container.aclose()


async def test_preview_frames_contact_sheet_aspect_overrides_and_split_worker_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # --- Part 1: Monolithic mode (split_render_worker=False) ---
    container = build_container(_make_settings(tmp_path / "mono", split_render_worker=False))
    assets_dir = container.settings.resolved_assets_dir()
    assets_dir.mkdir(parents=True, exist_ok=True)
    (assets_dir / "hero.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    _seed_project(
        container,
        project_id="proj_preview_01",
        beat_scene_props={
            "headline": "پیش‌نمایش",
            "image_url": "hero.png",
            "media_ref": "../etc/passwd",  # must be stripped by allowlist sanitization
        },
    )
    runner = ModularPipelineRunner(container)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    captured_calls: list[dict[str, Any]] = []

    def _spy_preview(
        bundle_payload: dict[str, Any],
        output_path: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        captured_calls.append(
            {"bundle": bundle_payload, "output_path": output_path, "kwargs": kwargs}
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"\xff\xd8\xff\xe0fake-preview")
        return {
            "output_path": str(output_path),
            "bundle_path": str(output_path.parent / "preview_bundle.json"),
            "images": [str(output_path)],
            "bytes": output_path.stat().st_size,
            "preview_frames": list(kwargs.get("preview_frames") or []),
            "contact_sheet": kwargs.get("contact_sheet"),
            "elapsed_ms": 17,
        }

    monkeypatch.setattr(render_plugin, "execute_preview_frames", _spy_preview)

    # Verify aspect ratio overrides (16:9, 1:1, 4:5) & zero-credit hero contact sheet
    expected_dims = {
        "16:9": (1920, 1080),
        "1:1": (1080, 1080),
        "4:5": (1080, 1350),
    }
    for aspect, (exp_w, exp_h) in expected_dims.items():
        sheet_res = await runner.generate_hero_contact_sheet(
            "proj_preview_01",
            cols=3,
            rows=2,
            aspect_ratio=aspect,  # type: ignore[arg-type]
        )
        assert sheet_res["ok"] is True
        assert sheet_res["mode"] == "rendered"
        assert sheet_res["project_id"] == "proj_preview_01"
        assert sheet_res["aspect_ratio"] == aspect
        assert sheet_res["width"] == exp_w
        assert sheet_res["height"] == exp_h
        assert sheet_res["credits_spent"] == 0
        assert sheet_res["contact_sheet_path"] is not None
        assert len(sheet_res["images"]) == 1

        last_bundle = captured_calls[-1]["bundle"]
        assert last_bundle["audio_path"] is None
        assert last_bundle["timeline"] is None
        assert last_bundle["credits_spent"] == 0
        assert last_bundle["canvas"]["width"] == exp_w
        assert last_bundle["canvas"]["height"] == exp_h
        assert isinstance(last_bundle["theme_pack"], dict)
        assert isinstance(last_bundle["theme_tokens"], dict)
        beat1_props = last_bundle["beats"][1]["scene_props"]
        assert beat1_props["image_url"] == "/assets/hero.png"
        assert "media_ref" not in beat1_props
        assert captured_calls[-1]["kwargs"]["contact_sheet"] == (3, 2)

    # Verify generate_preview_frames returns contact_sheet_path=None when only timestamps requested
    frame_res = await runner.generate_preview_frames(
        "proj_preview_01",
        preview_frames=[0, 1500],
        frame_format="png",
    )
    assert frame_res["ok"] is True
    assert frame_res["mode"] == "rendered"
    assert frame_res["credits_spent"] == 0
    assert frame_res["contact_sheet_path"] is None
    assert captured_calls[-1]["output_path"].name == "preview.png"
    assert _ledger_counts(container) == (0, 0, 0)

    # Verify ValueError -> 400 invalid_preview_options & RuntimeError -> 422 preview_render_failed
    def _raise_val(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise ValueError("bad grid")

    monkeypatch.setattr(render_plugin, "execute_preview_frames", _raise_val)
    with pytest.raises(PipelineExecutionError) as exc_val:
        await runner.generate_preview_frames("proj_preview_01", contact_sheet="bad")
    assert exc_val.value.status_code == 400
    assert exc_val.value.code == "invalid_preview_options"

    def _raise_rt(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("chrome crashed")

    monkeypatch.setattr(render_plugin, "execute_preview_frames", _raise_rt)
    with pytest.raises(PipelineExecutionError) as exc_rt:
        await runner.generate_hero_contact_sheet("proj_preview_01")
    assert exc_rt.value.status_code == 422
    assert exc_rt.value.code == "preview_render_failed"
    await container.aclose()

    # --- Part 2: Split worker mode (split_render_worker=True) ---
    split_container = build_container(_make_settings(tmp_path / "split", split_render_worker=True))
    _seed_project(split_container, project_id="proj_split_preview")
    split_runner = ModularPipelineRunner(split_container)

    # Without an active preview_dispatcher, split mode MUST reject with 409
    with pytest.raises(PipelineExecutionError) as exc_split:
        await split_runner.generate_hero_contact_sheet("proj_split_preview")
    assert exc_split.value.status_code == 409
    assert exc_split.value.code == "split_render_worker_blocked"

    # Deprecated queue_if_split kwarg has been pruned cleanly from both preview methods
    with pytest.raises(TypeError):
        await split_runner.generate_hero_contact_sheet(  # type: ignore[call-arg]
            "proj_split_preview",
            queue_if_split=True,
        )

    # With an active preview_dispatcher, bundle is written atomically and options are forwarded
    dispatched_calls: list[dict[str, Any]] = []

    async def _fake_dispatcher(**kwargs: Any) -> dict[str, Any]:
        dispatched_calls.append(kwargs)
        out_path = Path(kwargs["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\xff\xd8\xff\xe0dispatched-sheet")
        return {
            "ok": True,
            "images": [str(out_path)],
            "contact_sheet_path": str(out_path),
            "elapsed_ms": 23,
        }

    dispatched_res = await split_runner.generate_hero_contact_sheet(
        "proj_split_preview",
        cols=3,
        rows=2,
        aspect_ratio="16:9",
        frame_format="jpeg",
        jpeg_quality=88,
        preview_dispatcher=_fake_dispatcher,
    )
    assert dispatched_res["ok"] is True
    assert dispatched_res["mode"] == "dispatched"
    assert dispatched_res["delegated_to"] == "persiancraft-render"
    assert dispatched_res["project_id"] == "proj_split_preview"
    assert dispatched_res["aspect_ratio"] == "16:9"
    assert len(dispatched_res["images"]) == 1
    assert dispatched_res["contact_sheet_path"] == dispatched_res["images"][0]
    assert Path(dispatched_res["contact_sheet_path"]).is_file()
    assert dispatched_res["credits_spent"] == 0

    assert len(dispatched_calls) == 1
    call_kw = dispatched_calls[0]
    assert call_kw["contact_sheet"] == (3, 2)
    assert call_kw["preview_frames"] is None
    assert call_kw["frame_format"] == "jpeg"
    assert call_kw["jpeg_quality"] == 88
    assert call_kw["aspect_ratio"] == "16:9"

    bundle_path = Path(dispatched_res["bundle_path"])
    assert bundle_path.is_file()
    assert bundle_path.name == "preview_bundle.json"
    renders_root = (split_container.settings.resolved_data_dir() / "renders").resolve()
    assert bundle_path.resolve().is_relative_to(renders_root)
    assert bundle_path.parent.name.startswith("preview_proj_split_preview_")

    disk_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert disk_bundle["project_id"] == "proj_split_preview"
    assert disk_bundle["canvas"]["aspect_ratio"] == "16:9"
    assert disk_bundle["canvas"]["width"] == 1920
    assert disk_bundle["canvas"]["height"] == 1080
    assert disk_bundle["audio_path"] is None
    assert disk_bundle["timeline"] is None
    assert disk_bundle["credits_spent"] == 0

    job_steps = split_container.db.get_job_steps(dispatched_res["job_id"])
    assert len(job_steps) == 1
    assert job_steps[0]["step_key"] == "dispatched_preview_render"
    assert job_steps[0]["stage"] == JobStage.PREVIEW_LOCAL.value
    assert _ledger_counts(split_container) == (0, 0, 0)

    # A dispatcher returning empty images or ok=False MUST fail with 502
    with pytest.raises(PipelineExecutionError) as exc_bad_disp:
        await split_runner.generate_preview_frames(
            "proj_split_preview",
            preview_frames=[0, 500],
            preview_dispatcher=lambda **_kw: {"ok": True, "images": []},
        )
    assert exc_bad_disp.value.status_code == 502
    assert exc_bad_disp.value.code == "preview_dispatch_invalid_response"

    await split_container.aclose()


async def test_live_end_to_end_hero_contact_sheet_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_live_hero_sheet")
    runner = ModularPipelineRunner(container)

    chrome_bin = resolve_chrome_binary()
    node_bin = shutil.which("node")
    ffmpeg_bin = shutil.which("ffmpeg")

    if chrome_bin is not None and node_bin is not None and ffmpeg_bin is not None:
        out_sheet = tmp_path / "hero_live_sheet.jpg"
        res = await runner.generate_hero_contact_sheet(
            "proj_live_hero_sheet",
            cols=2,
            rows=2,
            aspect_ratio="9:16",
            output_path=out_sheet,
            frame_format="jpeg",
            jpeg_quality=85,
            timeout_seconds=90.0,
        )
        assert res["ok"] is True
        assert res["mode"] == "rendered"
        assert res["credits_spent"] == 0
        assert res["aspect_ratio"] == "9:16"
        assert res["width"] == 1080
        assert res["height"] == 1920
        assert res["contact_sheet_path"] is not None
        sheet_file = Path(res["contact_sheet_path"])
        assert sheet_file.is_file()
        raw_bytes = sheet_file.read_bytes()
        assert len(raw_bytes) > 1024
        # Valid JPEG SOI magic header
        assert raw_bytes[:2] == b"\xff\xd8"
        assert _ledger_counts(container) == (0, 0, 0)
    else:
        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

        def _mock_sheet(
            _bundle: dict[str, Any],
            output_path: Path,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 128)
            return {
                "output_path": str(output_path),
                "images": [str(output_path)],
                "bytes": output_path.stat().st_size,
                "elapsed_ms": 5,
            }

        monkeypatch.setattr(render_plugin, "execute_preview_frames", _mock_sheet)
        res = await runner.generate_hero_contact_sheet("proj_live_hero_sheet", cols=2, rows=2)
        assert res["ok"] is True
        assert res["mode"] == "rendered"
        assert res["credits_spent"] == 0
        assert res["contact_sheet_path"] is not None
        assert Path(res["contact_sheet_path"]).is_file()
        assert _ledger_counts(container) == (0, 0, 0)

    await container.aclose()


async def test_approve_hero_atomic_preserves_concurrent_edit_and_enforces_cas_and_digest(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_project(
            container,
            project_id="proj_atomic_hero",
            extensions={"require_hero_approval": True},
        )
        runner = ModularPipelineRunner(container)
        row_v1 = container.db.get_project("proj_atomic_hero")
        assert row_v1 is not None
        stale_updated_at = str(row_v1["updated_at"])

        # Concurrent edit updates title & beat text (revision B) before approve_hero runs
        spec_v2 = ProjectSpecV1.model_validate_json(row_v1["spec_json"])
        spec_v2 = spec_v2.model_copy(
            update={
                "project_meta": spec_v2.project_meta.model_copy(
                    update={"title": "عنوان ویرایش همزمان نسخه ۲"}
                ),
            }
        )
        row_v2 = container.db.upsert_project(
            project_id=spec_v2.project_meta.id,
            title=spec_v2.project_meta.title,
            status=spec_v2.project_meta.status.value,
            spec_json=spec_v2.model_dump_json(),
            brand_kit_id=None,
            ad_campaign_id=None,
        )
        assert row_v2["updated_at"] != stale_updated_at

        # Stale CAS check MUST fail with 409 stale_project_revision without modifying DB
        with pytest.raises(PipelineExecutionError) as exc_stale:
            runner.approve_hero("proj_atomic_hero", expected_updated_at=stale_updated_at)
        assert exc_stale.value.status_code == 409
        assert exc_stale.value.code == "stale_project_revision"
        row_after_stale = container.db.get_project("proj_atomic_hero")
        assert row_after_stale is not None
        assert ProjectSpecV1.model_validate_json(row_after_stale["spec_json"]).extensions.get(
            "hero_approved"
        ) is None

        # Atomic approve_hero preserves the concurrent edit (title v2) & binds digest to v2
        approval = runner.approve_hero(
            "proj_atomic_hero",
            expected_updated_at=str(row_v2["updated_at"]),
            note="v2 approved",
        )
        assert approval["ok"] is True
        assert approval["hero_approved"] is True
        assert isinstance(approval["hero_approved_digest"], str)
        assert len(approval["hero_approved_digest"]) == 64
        assert approval["updated_at"]

        live_row = container.db.get_project("proj_atomic_hero")
        assert live_row is not None
        live_spec = ProjectSpecV1.model_validate_json(live_row["spec_json"])
        assert live_spec.project_meta.title == "عنوان ویرایش همزمان نسخه ۲"
        assert live_spec.extensions["hero_approved"] is True
        assert live_spec.extensions["hero_approved_digest"] == approval["hero_approved_digest"]

        # Mutating the spec AFTER approval (even keeping old hero_approved + digest) invalidates it
        mutated_spec = live_spec.model_copy(
            update={
                "project_meta": live_spec.project_meta.model_copy(
                    update={"title": "عنوان ویرایش‌شده بعد از تأیید"}
                ),
            }
        )
        container.db.upsert_project(
            project_id=mutated_spec.project_meta.id,
            title=mutated_spec.project_meta.title,
            status=mutated_spec.project_meta.status.value,
            spec_json=mutated_spec.model_dump_json(),
            brand_kit_id=None,
            ad_campaign_id=None,
        )

        synth_calls: list[int] = []
        with pytest.raises(PipelineExecutionError) as exc_mut:
            await runner.run(
                "proj_atomic_hero",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=500,
                    job_id="job_digest_mismatch",
                ),
                synthesizer=_fake_synth(synth_calls),
            )
        assert exc_mut.value.status_code == 412
        assert exc_mut.value.code == "hero_approval_required"
        assert synth_calls == []
        assert _ledger_counts(container) == (0, 0, 0)
    finally:
        await container.aclose()


async def test_preview_frames_enforces_governor_admission_and_holds_lock_until_thread_settles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_project(container, project_id="proj_gov_preview")
        runner = ModularPipelineRunner(container)
        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

        # Part A: Low free RAM snapshot MUST block preview execution with 503 before spawning
        called_on_low_ram = False

        def _should_not_run(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            nonlocal called_on_low_ram
            called_on_low_ram = True
            return {"images": []}

        monkeypatch.setattr(render_plugin, "execute_preview_frames", _should_not_run)
        monkeypatch.setattr(
            container.governor,
            "_snapshot_provider",
            lambda p: ResourceSnapshot(
                total_ram_mib=4096.0,
                free_ram_mib=0.2,
                free_ram_gib=0.0002,
                total_disk_gib=50.0,
                free_disk_gib=25.0,
                probed_path=str(p),
                captured_at="2026-12-12T00:00:00+00:00",
            ),
        )
        with pytest.raises(PipelineExecutionError) as exc_ram:
            await runner.generate_preview_frames("proj_gov_preview", preview_frames=[0])
        assert exc_ram.value.status_code == 503
        assert exc_ram.value.code == "insufficient_resources"
        assert called_on_low_ram is False

        # Part B: Restore healthy resources and verify heavy lock stays held through cancellation
        monkeypatch.setattr(
            container.governor,
            "_snapshot_provider",
            lambda p: ResourceSnapshot(
                total_ram_mib=6144.0,
                free_ram_mib=3072.0,
                free_ram_gib=3.0,
                total_disk_gib=50.0,
                free_disk_gib=25.0,
                probed_path=str(p),
                captured_at="2026-12-12T00:00:00+00:00",
            ),
        )
        thread_started = threading.Event()
        allow_thread_finish = threading.Event()
        thread_finished = threading.Event()
        observed_stage_inside: list[str | None] = []

        def _blocking_preview(
            _bundle: dict[str, Any],
            output_path: Path,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            observed_stage_inside.append(container.governor.active_stage)
            thread_started.set()
            allow_thread_finish.wait(timeout=5.0)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(b"\xff\xd8\xff\xe0done")
            thread_finished.set()
            return {"output_path": str(output_path), "images": [str(output_path)], "elapsed_ms": 5}

        monkeypatch.setattr(render_plugin, "execute_preview_frames", _blocking_preview)

        preview_task = asyncio.create_task(
            runner.generate_preview_frames("proj_gov_preview", preview_frames=[0])
        )
        await asyncio.to_thread(thread_started.wait, 5.0)
        assert observed_stage_inside == ["preview_render"]
        assert container.governor.active_stage == "preview_render"

        # Cancel the preview task while the worker thread is still running
        preview_task.cancel()
        await asyncio.sleep(0.05)

        # Heavy lock MUST still be held because worker thread has not settled yet
        second_acquired = False

        async def _try_second_heavy() -> None:
            nonlocal second_acquired
            async with container.governor.acquire_heavy_lock("other_heavy_stage"):
                second_acquired = True

        contender = asyncio.create_task(_try_second_heavy())
        await asyncio.sleep(0.05)
        assert second_acquired is False
        assert not thread_finished.is_set()
        assert container.governor.active_stage == "preview_render"

        # Now let the preview worker thread settle -> preview_task raises CancelledError
        # and contender immediately acquires the released lock
        allow_thread_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await preview_task
        assert thread_finished.is_set()
        await asyncio.wait_for(contender, timeout=2.0)
        assert second_acquired is True
        assert container.governor.active_stage is None
    finally:
        await container.aclose()


async def test_pr48_r3_hero_approval_digest_presence_routes_and_live_brand_ad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #48 R3 (#2): _compute_hero_approval_digest binds scene_type presence,
    prop_scene_routes order, and live BrandKit/AdCampaign state & schedule expiry."""
    from datetime import UTC, datetime, timedelta

    from persiancraft.core.db import serialize_project_spec_json
    from persiancraft.core.domain import (
        AdCampaignSpec,
        AnchorPosition,
        BrandKitSpec,
        OverlayLayerSpec,
        OverlayLayerType,
        RectPx,
    )
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.pipeline.runner import _compute_hero_approval_digest

    container = build_container(_make_settings(tmp_path))
    try:
        # 1. Single-arg backward compatibility + scene_type omission + prop_scene_routes order
        raw_omitted: dict[str, Any] = {
            "schema_version": "1.0",
            "project_meta": {"id": "proj_r3_hero", "title": "گیت تأیید R3"},
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "قبل از خرج اعتبار",
                    "tts_text": "قبل از خرج اعتبار",
                    "target_duration_ms": 2000,
                    "scene_props": {"left": "الف", "right": "ب"},
                }
            ],
            "disclosure": {
                "has_paid_product_placement": True,
                "studio_disclosure_confirmed": True,
            },
            "extensions": {
                "require_hero_approval": True,
                "render_profile": {
                    "prop_scene_routes": {
                        "split_compare": ["left", "right"],
                        "kinetic_typo": ["left"],
                    }
                },
            },
        }
        spec_omitted = ProjectSpecV1.model_validate(raw_omitted)
        raw_explicit = json.loads(json.dumps(raw_omitted))
        raw_explicit["beats"][0]["scene_type"] = "blueprint_puppet"
        spec_explicit = ProjectSpecV1.model_validate(raw_explicit)
        assert _compute_hero_approval_digest(spec_omitted) != _compute_hero_approval_digest(
            spec_explicit
        )

        raw_rev_routes = json.loads(json.dumps(raw_omitted))
        raw_rev_routes["extensions"]["render_profile"]["prop_scene_routes"] = {
            "kinetic_typo": ["left"],
            "split_compare": ["left", "right"],
        }
        spec_rev_routes = ProjectSpecV1.model_validate(raw_rev_routes)
        assert _compute_hero_approval_digest(spec_omitted) != _compute_hero_approval_digest(
            spec_rev_routes
        )

        # 2. End-to-end gate invalidation for omitted scene_type, route order, BrandKit,
        #    AdCampaign edits, and campaign expiry window flip!
        now_utc = datetime.now(UTC)
        bk = BrandKitSpec(
            id="bk_r3_hero",
            name="Brand Hero R3",
            watermark_layer=OverlayLayerSpec(
                id="bk_wm_r3",
                layer_type=OverlayLayerType.WATERMARK,
                anchor=AnchorPosition.TOP_LEFT,
                rect=RectPx(x=80, y=300, width=200, height=60),
                props={"text": "نسخه ۱"},
            ),
        )
        ad = AdCampaignSpec(
            id="ad_r3_hero",
            name="Ad Hero R3",
            sponsor_name="حامی ۱",
            enabled=True,
            starts_at=now_utc - timedelta(hours=1),
            ends_at=now_utc + timedelta(hours=1),
        )
        container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())
        container.db.upsert_ad_campaign(
            ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
        )

        linked_raw = json.loads(json.dumps(raw_explicit))
        linked_raw["project_meta"]["brand_kit_id"] = bk.id
        linked_raw["project_meta"]["ad_campaign_id"] = ad.id
        linked_spec = ProjectSpecV1.model_validate(linked_raw)
        container.db.upsert_project(
            project_id=linked_spec.project_meta.id,
            title=linked_spec.project_meta.title,
            status=linked_spec.project_meta.status.value,
            spec_json=serialize_project_spec_json(linked_spec),
            brand_kit_id=bk.id,
            ad_campaign_id=ad.id,
        )

        runner = ModularPipelineRunner(container)
        approval = runner.approve_hero(linked_spec.project_meta.id, note="approved v1")
        approved_row = container.db.get_project(linked_spec.project_meta.id)
        assert approved_row is not None
        approved_payload = json.loads(approved_row["spec_json"])

        async def _assert_blocked(job_id: str) -> None:
            synth_calls: list[int] = []
            with pytest.raises(PipelineExecutionError) as exc:
                await runner.run(
                    linked_spec.project_meta.id,
                    PipelineRunOptions(
                        dry_run=False, expected_max_credits=500, job_id=job_id
                    ),
                    synthesizer=_fake_synth(synth_calls),
                )
            assert exc.value.status_code == 412
            assert exc.value.code == "hero_approval_required"
            assert synth_calls == []

        # 2a. Switching beat from explicit "blueprint_puppet" to omitted scene_type blocks!
        omitted_after_approve = json.loads(json.dumps(approved_payload))
        omitted_after_approve["beats"][0].pop("scene_type", None)
        container.db.upsert_project(
            project_id=linked_spec.project_meta.id,
            title=linked_spec.project_meta.title,
            status=linked_spec.project_meta.status.value,
            spec_json=json.dumps(omitted_after_approve, ensure_ascii=False),
            brand_kit_id=bk.id,
            ad_campaign_id=ad.id,
        )
        await _assert_blocked("job_r3_omit_scene")

        # 2b. Reversing prop_scene_routes blocks!
        rev_after_approve = json.loads(json.dumps(approved_payload))
        rev_after_approve["extensions"]["render_profile"]["prop_scene_routes"] = {
            "kinetic_typo": ["left"],
            "split_compare": ["left", "right"],
        }
        container.db.upsert_project(
            project_id=linked_spec.project_meta.id,
            title=linked_spec.project_meta.title,
            status=linked_spec.project_meta.status.value,
            spec_json=json.dumps(rev_after_approve, ensure_ascii=False),
            brand_kit_id=bk.id,
            ad_campaign_id=ad.id,
        )
        await _assert_blocked("job_r3_rev_routes")

        # Restore exact approved project payload
        container.db.upsert_project(
            project_id=linked_spec.project_meta.id,
            title=linked_spec.project_meta.title,
            status=linked_spec.project_meta.status.value,
            spec_json=json.dumps(approved_payload, ensure_ascii=False),
            brand_kit_id=bk.id,
            ad_campaign_id=ad.id,
        )

        # 2c. In-place BrandKit edit invalidates hero approval!
        bk_v2 = bk.model_copy(
            update={
                "watermark_layer": OverlayLayerSpec(
                    id="bk_wm_r3",
                    layer_type=OverlayLayerType.WATERMARK,
                    anchor=AnchorPosition.TOP_LEFT,
                    rect=RectPx(x=80, y=300, width=200, height=60),
                    props={"text": "نسخه ۲"},
                )
            }
        )
        container.db.upsert_brand_kit(bk_v2.id, bk_v2.name, bk_v2.model_dump_json())
        await _assert_blocked("job_r3_bk_edit")
        container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())

        # 2d. In-place AdCampaign edit invalidates hero approval!
        ad_v2 = ad.model_copy(update={"sponsor_name": "حامی ۲"})
        container.db.upsert_ad_campaign(
            ad_v2.id, ad_v2.name, ad_v2.sponsor_name, ad_v2.enabled, ad_v2.model_dump_json()
        )
        await _assert_blocked("job_r3_ad_edit")
        container.db.upsert_ad_campaign(
            ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
        )

        # 2e. AdCampaign schedule window expiry invalidates hero approval!
        class _ExpiredDatetime(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:
                return now_utc + timedelta(hours=3)

        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "datetime", _ExpiredDatetime)
            await _assert_blocked("job_r3_ad_expired")

        # 2f. Unchanged project + BrandKit + active AdCampaign proceeds cleanly!
        assert approval["hero_approved"] is True
        ok_calls: list[int] = []
        ok_res = await runner.run(
            linked_spec.project_meta.id,
            PipelineRunOptions(dry_run=False, expected_max_credits=500, job_id="job_r3_ok"),
            synthesizer=_fake_synth(ok_calls),
        )
        assert ok_res.final_stage == JobStage.EXPORTED
        assert len(ok_calls) == 1
    finally:
        await container.aclose()


async def test_pr48_r4_campaign_eval_now_consistency_and_stale_contact_sheet_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #48 R4 (#4 & #5):
    - #5: approve_hero() rejects a contact sheet with 409 hero_contact_sheet_stale when an
      AdCampaign becomes active after generate_hero_contact_sheet() ran.
    - #4: runner.run() carries one campaign_eval_now from preflight through approval check,
      linting, and final composition so a campaign cannot flip inactive->active mid-TTS."""
    from datetime import UTC, datetime, timedelta

    from persiancraft.core.db import serialize_project_spec_json
    from persiancraft.core.domain import AdCampaignSpec, PluginKind
    from persiancraft.pipeline import runner as runner_mod

    container = build_container(_make_settings(tmp_path))
    try:
        t0 = datetime(2026, 12, 14, 12, 0, 0, tzinfo=UTC)
        clock = [t0]

        class _ControllableDatetime(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:
                return clock[0]

        ad_future = AdCampaignSpec(
            id="ad_r4_window",
            name="Future Campaign R4",
            sponsor_name="حامی زمان‌بندی",
            enabled=True,
            starts_at=t0 + timedelta(hours=1),
            ends_at=t0 + timedelta(hours=5),
        )
        container.db.upsert_ad_campaign(
            ad_future.id,
            ad_future.name,
            ad_future.sponsor_name,
            ad_future.enabled,
            ad_future.model_dump_json(),
        )

        spec = _seed_project(
            container,
            project_id="proj_r4_campaign_gate",
            extensions={"require_hero_approval": True},
        )
        spec_linked = spec.model_copy(
            update={
                "project_meta": spec.project_meta.model_copy(
                    update={"ad_campaign_id": ad_future.id}
                )
            }
        )
        container.db.upsert_project(
            project_id=spec_linked.project_meta.id,
            title=spec_linked.project_meta.title,
            status=spec_linked.project_meta.status.value,
            spec_json=serialize_project_spec_json(spec_linked),
            brand_kit_id=None,
            ad_campaign_id=ad_future.id,
        )

        runner = ModularPipelineRunner(container)
        render_plugin = container.registry.resolve(PluginKind.RENDER)

        def _fake_sheet(_bundle: dict[str, Any], out_path: Path, **_kw: Any) -> dict[str, Any]:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
            return {
                "images": [str(out_path)],
                "contact_sheet_path": str(out_path),
                "elapsed_ms": 2,
            }

        with monkeypatch.context() as mp:
            mp.setattr(runner_mod, "datetime", _ControllableDatetime)
            mp.setattr(render_plugin, "execute_preview_frames", _fake_sheet)

            # 1. Generate contact sheet at T0 (campaign INACTIVE)
            stale_sheet_res = await runner.generate_hero_contact_sheet(
                spec_linked.project_meta.id, cols=2, rows=1
            )
            stale_sheet_path = Path(stale_sheet_res["contact_sheet_path"])
            assert stale_sheet_path.is_file()
            assert Path(f"{stale_sheet_path}.meta.json").is_file()

            # 2. Campaign becomes ACTIVE at T0 + 2h BEFORE approve_hero() -> MUST reject 409!
            clock[0] = t0 + timedelta(hours=2)
            with pytest.raises(PipelineExecutionError) as stale_exc:
                runner.approve_hero(
                    spec_linked.project_meta.id,
                    contact_sheet_path=str(stale_sheet_path),
                    note="attempting stale sheet approval",
                )
            assert stale_exc.value.status_code == 409
            assert stale_exc.value.code == "hero_contact_sheet_stale"
            row_after_reject = container.db.get_project(spec_linked.project_meta.id)
            assert row_after_reject is not None
            assert (
                ProjectSpecV1.model_validate_json(row_after_reject["spec_json"]).extensions.get(
                    "hero_approved"
                )
                is None
            )

            # 3. Generating a fresh contact sheet at T0 + 2h lets approve_hero() succeed!
            fresh_sheet_res = await runner.generate_hero_contact_sheet(
                spec_linked.project_meta.id, cols=2, rows=1
            )
            fresh_approval = runner.approve_hero(
                spec_linked.project_meta.id,
                contact_sheet_path=str(fresh_sheet_res["contact_sheet_path"]),
                note="fresh active sheet approved",
            )
            assert fresh_approval["hero_approved"] is True

            # 4. Single campaign_eval_now across run(): approve at T0 (INACTIVE), then advance
            #    clock past starts_at mid-TTS -> final composition_graph MUST stay INACTIVE!
            clock[0] = t0
            t0_sheet_res = await runner.generate_hero_contact_sheet(
                spec_linked.project_meta.id, cols=2, rows=1
            )
            t0_approval = runner.approve_hero(
                spec_linked.project_meta.id,
                contact_sheet_path=str(t0_sheet_res["contact_sheet_path"]),
                note="approved inactive campaign at T0",
            )
            assert t0_approval["hero_approved"] is True

            synth_calls: list[int] = []
            base_synth = _fake_synth(synth_calls)

            def _mid_tts_clock_advancing_synth(block: AudioBlockSpec) -> Any:
                # Advance wall clock into the active campaign window during TTS synthesis!
                clock[0] = t0 + timedelta(hours=2)
                return base_synth(block)

            run_res = await runner.run(
                spec_linked.project_meta.id,
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=500,
                    job_id="job_r4_single_eval_now",
                    require_hero_approval=True,
                ),
                synthesizer=_mid_tts_clock_advancing_synth,
            )
            assert run_res.final_stage == JobStage.EXPORTED
            assert synth_calls, "synthesizer must run so the clock advances mid-TTS"
            assert clock[0] > ad_future.starts_at
            assert run_res.composition_graph is not None
            assert not any(
                ly.source == "ad_campaign" for ly in run_res.composition_graph.layers
            )
            assert run_res.composition_graph.auto_paid_placement_triggered is False

            # R5 #1: Editing safe_zones.json rectangle after approval MUST stop the live run
            # before TTS with hero_approval_required (copy to tmp_path so repo config is untouched).
            orig_sz_path = container.safe_zones_path()
            tmp_sz_path = tmp_path / "safe_zones_r5.json"
            sz_data = json.loads(orig_sz_path.read_text(encoding="utf-8"))
            prof_name = spec_linked.project_meta.safe_zone_profile
            sz_data["profiles"][prof_name]["safe_area"]["x"] = (
                int(sz_data["profiles"][prof_name]["safe_area"]["x"]) + 24
            )
            tmp_sz_path.write_text(json.dumps(sz_data), encoding="utf-8")
            mp.setattr(container, "safe_zones_path", lambda: tmp_sz_path)
            # Re-pin clock to T0 so campaign state matches approval and ONLY safe_area differs!
            clock[0] = t0

            blocked_synth_calls: list[int] = []
            with pytest.raises(PipelineExecutionError) as err_sz:
                await runner.run(
                    spec_linked.project_meta.id,
                    PipelineRunOptions(
                        dry_run=False,
                        expected_max_credits=500,
                        job_id="job_r5_safe_zone_edit_blocks",
                        require_hero_approval=True,
                    ),
                    synthesizer=_fake_synth(blocked_synth_calls),
                )
            assert err_sz.value.code == "hero_approval_required"
            assert blocked_synth_calls == []
    finally:
        await container.aclose()
