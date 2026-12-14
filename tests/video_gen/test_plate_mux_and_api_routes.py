"""Rec. 709 plate_mux normalization/QA, split-unit boundary, and /video-providers API."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import _run_maintenance_tick, create_app
from persiancraft.core.db import Database
from persiancraft.core.ledger import CreditGovernorError, CreditLedger
from persiancraft.pipeline.media_qa import (
    build_silent_plate_expectations,
    measure_video,
    run_silent_plate_qa,
)
from persiancraft.providers.render.plate_mux import (
    build_plate_mux_ffmpeg_args,
    build_video_plate_normalize_ffmpeg_args,
    mux_frames_to_mp4,
    normalize_video_plate,
    resolve_safe_asset_path,
    safe_ffprobe_args,
    validate_shot_manifest,
    write_anchors_envelope,
)
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    compute_legacy_video_cas_key_v1,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.models import VideoGenRequest
from persiancraft.providers.video_gen.resilience import SlidingWindowRateLimiter
from scripts.blender_cutaway import render_cutaway_manifest

from ._helpers import (
    FFMPEG,
    FFPROBE,
    REPO_ROOT,
    gen_frozen_mp4,
    gen_moving_mp4,
    isolated_settings,
    valid_mp4_bytes,
)


def test_plate_mux_ffmpeg_args_safe_ffprobe_anchors_and_wrapper_exports(tmp_path: Path) -> None:
    # Thin re-exports in scripts/blender_cutaway/render_cutaway_manifest.py
    assert render_cutaway_manifest.build_plate_mux_ffmpeg_args is build_plate_mux_ffmpeg_args
    assert render_cutaway_manifest.mux_frames_to_mp4 is mux_frames_to_mp4
    assert render_cutaway_manifest.validate_shot_manifest is validate_shot_manifest
    assert render_cutaway_manifest.resolve_safe_asset_path is resolve_safe_asset_path
    assert render_cutaway_manifest.write_anchors_envelope is write_anchors_envelope

    # Video normalize args: NO -framerate, explicit -an, profile-aware threads/rc-lookahead, bt709
    args_6gb = build_video_plate_normalize_ffmpeg_args(
        tmp_path / "in.mp4",
        tmp_path / "out.mp4",
        fps=30,
        width=1080,
        height=1920,
        n_frames=90,
        profile="6gb_studio",
        container_hint="mp4",
    )
    assert "-framerate" not in args_6gb
    assert "-use_editlist" not in args_6gb
    assert "-allowed_extensions" not in args_6gb
    assert "-an" in args_6gb
    assert "-enable_drefs" in args_6gb
    assert args_6gb[args_6gb.index("-threads") + 1] == "3"
    assert "open-gop=0:rc-lookahead=30" in args_6gb
    vf_val = args_6gb[args_6gb.index("-vf") + 1]
    assert "force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1" in vf_val
    assert "out_color_matrix=bt709:out_range=tv,format=yuv420p" in vf_val
    assert "+faststart" in args_6gb

    # 4gb_safe profile + webm container (NO -enable_drefs 0 on webm!)
    args_4gb = build_video_plate_normalize_ffmpeg_args(
        tmp_path / "in.webm",
        tmp_path / "out.mp4",
        fps=30,
        width=1080,
        height=1920,
        profile="4gb_safe",
        container_hint="webm",
    )
    assert "-enable_drefs" not in args_4gb
    assert args_4gb[args_4gb.index("-threads") + 1] == "2"
    assert "open-gop=0:rc-lookahead=20" in args_4gb

    # Invalid profile / odd dimensions rejected
    with pytest.raises(ValueError, match="profile"):
        build_video_plate_normalize_ffmpeg_args(
            tmp_path / "a.mp4",
            tmp_path / "b.mp4",
            fps=30,
            width=1080,
            height=1920,
            profile="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="even"):
        build_video_plate_normalize_ffmpeg_args(
            tmp_path / "a.mp4",
            tmp_path / "b.mp4",
            fps=30,
            width=1081,
            height=1920,
        )

    # PNG sequence mux keeps -framerate strictly BEFORE -i
    png_args = build_plate_mux_ffmpeg_args(
        tmp_path / "frame_%05d.png",
        tmp_path / "seq.mp4",
        fps=30,
        width=1080,
        height=1920,
        n_frames=60,
        input_fps=15.0,
    )
    assert png_args.index("-framerate") < png_args.index("-i")
    assert png_args[png_args.index("-framerate") + 1] == "15"
    assert "-an" in png_args

    # Safe ffprobe args: -enable_drefs 0 ONLY for mp4, NEVER -allowed_extensions NONE
    probe_mp4 = safe_ffprobe_args(tmp_path / "x.mp4", container_hint="mp4")
    probe_webm = safe_ffprobe_args(tmp_path / "x.webm", container_hint="webm")
    assert "-protocol_whitelist" in probe_mp4 and "file,pipe" in probe_mp4
    assert "-enable_drefs" in probe_mp4 and "-allowed_extensions" not in probe_mp4
    assert "-enable_drefs" not in probe_webm and "-allowed_extensions" not in probe_webm

    # Anchors envelope schema: "anchors" per-frame inside "frames", NEVER top-level
    anc_path = write_anchors_envelope(
        tmp_path / "s01_anchors.json",
        subject_id="jet_engine",
        shot_id="s01",
        fps=30,
        width=1080,
        height=1920,
        n_frames=3,
        telemetry_defaults={"provider_id": "wavespeed"},
    )
    anc = json.loads(anc_path.read_text(encoding="utf-8"))
    assert "anchors" not in anc
    assert anc["subject_id"] == "jet_engine"
    assert anc["shot_id"] == "s01"
    assert anc["resolution"] == [1080, 1920]
    assert len(anc["frames"]) == 3
    assert anc["frames"][0]["frame"] == 1
    assert anc["frames"][0]["anchors"] == []
    assert anc["frames"][0]["telemetry"]["provider_id"] == "wavespeed"

    # validate_shot_manifest preserves PR #36 fields and blocks traversal
    manifest = validate_shot_manifest(
        {
            "subject_id": "engine_01",
            "fps": 30,
            "resolution": [1080, 1920],
            "asset_path": "models/engine.blend",
            "shots": [
                {
                    "id": "s01",
                    "duration_s": 2.0,
                    "cutaway_plane_pct": 20.0,
                    "cutaway_plane_pct_end": 80.0,
                    "visible_objects": ["Rotor"],
                    "hidden_objects": ["Casing"],
                    "geonodes_params": [{"node": "Slice", "value": 0.5}],
                    "plate_loop": True,
                }
            ],
        },
        base_dir=tmp_path,
    )
    assert manifest["shots"][0]["cutaway_plane_pct_end"] == 80.0
    assert manifest["shots"][0]["plate_loop"] is True
    with pytest.raises(ValueError, match="escapes"):
        resolve_safe_asset_path("../outside.blend", base_dir=tmp_path)


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
def test_real_ffmpeg_normalize_mux_and_calibrated_silent_plate_qa(tmp_path: Path) -> None:
    expect = build_silent_plate_expectations(width=360, height=640, fps=30.0, duration_s=2.0)
    assert expect.require_audio is False
    assert expect.forbid_audio is True
    assert expect.target_lufs is None
    assert abs((expect.duration_tolerance_s or 0.0) - (2.0 / 30.0)) < 1e-6
    assert expect.freeze_threshold_s == 1.0
    assert expect.freeze_is_error is True
    assert expect.timeout_s == 30

    # 1) Moving video WITH audio -> normalize_video_plate strips audio (-an) & passes silent QA
    src_with_audio = gen_moving_mp4(tmp_path / "src_audio.mp4", duration_s=2.0, with_audio=True)
    # Raw clip with audio MUST fail silent-plate QA on audio_stream_forbidden
    raw_qa = run_silent_plate_qa(src_with_audio, width=360, height=640, fps=30.0, duration_s=2.0)
    assert raw_qa["verdict"] == "FAIL"
    assert "audio_stream_forbidden" in raw_qa["failed_ids"]

    norm_plate = normalize_video_plate(
        src_with_audio,
        tmp_path / "norm_silent.mp4",
        fps=30,
        width=360,
        height=640,
        n_frames=60,
        profile="4gb_safe",
    )
    ok_qa = run_silent_plate_qa(norm_plate, width=360, height=640, fps=30.0, duration_s=2.0)
    assert ok_qa["verdict"] == "PASS", ok_qa
    assert ok_qa["probe"]["acodec"] is None

    # 2) Frozen static plate -> HARD ERROR on freeze_longest_s (not merely a warn!)
    frozen = gen_frozen_mp4(tmp_path / "frozen.mp4", duration_s=2.0)
    frozen_qa = run_silent_plate_qa(frozen, width=360, height=640, fps=30.0, duration_s=2.0)
    assert frozen_qa["verdict"] == "FAIL"
    assert "freeze_longest_s" in frozen_qa["failed_ids"]

    # 3) measure_video accepts custom freeze_threshold_s and timeout_s cleanly
    meas = measure_video(norm_plate, FFMPEG or "ffmpeg", 2.0, freeze_threshold_s=1.0, timeout_s=30)
    assert "error" not in meas and meas["freeze_longest_s"] < 1.0

    # 4) PNG sequence mux_frames_to_mp4 works end-to-end
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    extract = subprocess.run(  # noqa: S603
        [
            FFMPEG or "ffmpeg",
            "-y",
            "-i",
            str(norm_plate),
            "-frames:v",
            "6",
            str(frames_dir / "frame_%05d.png"),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert extract.returncode == 0, extract.stderr
    muxed = mux_frames_to_mp4(
        frames_dir / "frame_%05d.png",
        tmp_path / "muxed.mp4",
        fps=30,
        width=360,
        height=640,
        n_frames=6,
    )
    assert muxed.is_file() and muxed.stat().st_size > 0


def test_systemd_split_unit_boundary_api_never_imports_ffmpeg_plate_modules() -> None:
    """Verify persiancraft/api/ never imports plate_mux, plate_bridge, or media_qa."""
    api_dir = REPO_ROOT / "persiancraft" / "api"
    forbidden = ("plate_mux", "plate_bridge", "media_qa")
    for py_file in sorted(api_dir.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, f"API file {py_file} must not reference '{token}'"


def test_video_providers_router_auth_rate_limit_manifest_and_plugin_patch_guard(
    tmp_path: Path,
) -> None:
    # 1. Auth enforced when auth_disabled_in_tests=False -> 401 without session cookie
    auth_app = create_app(isolated_settings(tmp_path / "auth", auth_disabled_in_tests=False))
    with TestClient(auth_app) as auth_client:
        assert auth_client.get("/api/v1/video-providers/catalog").status_code == 401
        assert (
            auth_client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "wavespeed", "level": "L0"},
            ).status_code
            == 401
        )

    # 2. Authenticated test app: catalog, probe, quote (CAS hit/miss), quote-manifest 402, PATCH 422
    cfg = isolated_settings(tmp_path / "main", video_budget_enabled=False)
    app = create_app(cfg)
    with TestClient(app) as client:
        # Immutable plugin config_patch keys return HTTP 422
        for forbidden_key in (
            "base_url",
            "base_url_allowlist",
            "adapter_module",
            "adapter_class",
            "api_key_env",
        ):
            patch_resp = client.patch(
                "/api/v1/plugins/wavespeed",
                json={"config_patch": {forbidden_key: "https://evil.example"}},
            )
            assert patch_resp.status_code == 422, f"Expected 422 for {forbidden_key}"

        cat_resp = client.get("/api/v1/video-providers/catalog")
        assert cat_resp.status_code == 200
        ids = {p["id"] for p in cat_resp.json()["providers"]}
        assert {"blender_local", "wavespeed", "fal"}.issubset(ids)
        assert "jenca" not in ids

        # L0 / L1 / L2 probes spend 0 credits and perform 0 outbound network
        for lvl in ("L0", "L1", "L2"):
            pr = client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "wavespeed", "level": lvl},
            )
            assert pr.status_code == 200
            assert pr.json()["credits_spent"] == 0

        # Unknown provider -> 404
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "no_such_provider", "level": "L0"},
            ).status_code
            == 404
        )

        # Quote miss -> rate card; populate CAS -> quote hit 0 credits!
        q_payload = {
            "provider_id": "wavespeed",
            "request": {"prompt": "cutaway gearbox", "mode": "t2v", "duration_sec": 5.0},
        }
        q1 = client.post("/api/v1/video-providers/quote", json=q_payload)
        assert q1.status_code == 200
        q1_data = q1.json()
        assert q1_data["cas_hit"] is False
        assert q1_data["estimate"]["estimated_credits"] == 667

        tmp_mp4 = tmp_path / "cached.mp4"
        tmp_mp4.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(q1_data["cas_key"], tmp_mp4)
        q2 = client.post("/api/v1/video-providers/quote", json=q_payload)
        assert q2.status_code == 200
        assert q2.json()["cas_hit"] is True
        assert q2.json()["estimate"]["estimated_credits"] == 0

        # quote-manifest: free_local + CAS hit bypass video_budget_enabled=False and kill-switch!
        app.state.container.ledger.set_kill_switch(True)
        m_free = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-free",
                "audio_credits": 500,
                "expected_max_credits": 1000,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "blender_local",
                        "request": {"prompt": "3D piston", "mode": "t2v", "duration_sec": 5.0},
                    },
                    {
                        "beat_id": "b2",
                        "provider_id": "wavespeed",
                        "request": {
                            "prompt": "cutaway gearbox",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                        },
                    },
                ],
            },
        )
        assert m_free.status_code == 200
        assert m_free.json()["video_credits"] == 0
        assert m_free.json()["total_credits"] == 500
        assert m_free.json()["cas_hits"] == 1

        # Uncached paid cloud beat when video_budget_enabled=False -> HTTP 402
        m_paid = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-paid",
                "audio_credits": 500,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "wavespeed",
                        "request": {"prompt": "uncached scene", "mode": "t2v", "duration_sec": 5.0},
                    }
                ],
            },
        )
        assert m_paid.status_code == 402

        # Rate limiter returns 429 + numeric Retry-After on BOTH /probe AND /quote
        app.state.container.video_rate_limiter = SlidingWindowRateLimiter(
            max_requests=1, window_s=60.0
        )
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "wavespeed", "level": "L0"},
            ).status_code
            == 200
        )
        rl_probe = client.post(
            "/api/v1/video-providers/probe",
            json={"provider_id": "wavespeed", "level": "L0"},
        )
        assert rl_probe.status_code == 429
        assert int(rl_probe.headers["Retry-After"]) >= 1

        assert client.post("/api/v1/video-providers/quote", json=q_payload).status_code == 200
        rl_quote = client.post("/api/v1/video-providers/quote", json=q_payload)
        assert rl_quote.status_code == 429
        assert int(rl_quote.headers["Retry-After"]) >= 1

        # Maintenance tick invokes reconcile_unknown_outcomes cleanly
        asyncio.run(_run_maintenance_tick(app.state.container))


def test_goal1_coderabbit_round3_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CodeRabbit Round-3 fixes across video_providers.py, ledger.py, and cas.py."""
    from persiancraft.providers.video_gen.providers.runpod_comfy import (
        validate_comfyui_workflow_single_batch,
    )

    # 1. Ledger: mark_unknown_outcome applies higher reported_credits in UNKNOWN_OUTCOME
    cfg_r3 = isolated_settings(tmp_path / "r3_ledger_ws")
    db = Database(cfg_r3.resolved_db_path())
    ledger = CreditLedger(db, cfg_r3)
    res_id = ledger.reserve_with_intent(
        "proj-r3-unk",
        "b" * 64,
        "wavespeed",
        "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
        2000,
    )
    ledger.mark_unknown_outcome(res_id, reason="maintenance_stale")
    assert ledger.get_reservation(res_id)["est_credits"] == 2000  # type: ignore[index]
    # Higher late report MUST raise est_credits in UNKNOWN_OUTCOME
    ledger.mark_unknown_outcome(res_id, reason="download_fail_billed", reported_credits=3000)
    assert ledger.get_reservation(res_id)["est_credits"] == 3000  # type: ignore[index]
    assert ledger.daily_spent_or_reserved(spend_category="video_gen") == 3000
    # Lower / unchanged / None report remains idempotent
    ledger.mark_unknown_outcome(res_id, reason="duplicate_report", reported_credits=2500)
    ledger.mark_unknown_outcome(res_id, reason="duplicate_none")
    assert ledger.get_reservation(res_id)["est_credits"] == 3000  # type: ignore[index]
    # Finalized COMMITTED row cannot be reopened
    ledger.commit(res_id, 3000)
    with pytest.raises(CreditGovernorError, match="Cannot mark reservation"):
        ledger.mark_unknown_outcome(res_id, reason="too_late", reported_credits=4000)

    # 2. CAS lookup(): invalid non-int/bool/negative bytes returns miss and put_file() repairs it
    cas_a = VideoContentAddressableStore(tmp_path / "r3_cas")
    cas_b = VideoContentAddressableStore(tmp_path / "r3_cas")
    src = tmp_path / "r3_clip.mp4"
    src.write_bytes(valid_mp4_bytes())
    k1, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="m1",
        req=VideoGenRequest(prompt="r3 cas bytes test", mode="t2v", duration_sec=2.0),
    )
    stored_a = cas_a.put_file(k1, src, metadata={"provider": "wavespeed"})
    assert cas_a.lookup(k1) == stored_a
    meta_path = cas_a.meta_path(k1)
    for bad_bytes in ([], "not-an-int", True, -1, 999999):
        os.chmod(meta_path, 0o644)
        meta_path.write_text(
            json.dumps({"filename": stored_a.name, "ext": "mp4", "bytes": bad_bytes}),
            encoding="utf-8",
        )
        assert cas_a.lookup(k1) is None
    # put_file() repairs the corrupt sidecar cleanly
    repaired = cas_a.put_file(k1, src, metadata={"provider": "wavespeed"})
    assert cas_a.lookup(k1) == repaired

    # 3. CAS put_file(): unique blob path per attempt keeps Writer A intact on Writer B failure
    k2, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="m1",
        req=VideoGenRequest(prompt="r3 concurrent writers", mode="t2v", duration_sec=2.0),
    )
    published_a = cas_a.put_file(k2, src, metadata={"provider": "wavespeed"})
    assert published_a.is_file()
    real_replace = os.replace
    real_lookup = cas_b.lookup
    monkeypatch.setattr(cas_b, "lookup", lambda _k: None)  # simulate Writer B miss before A

    def _fail_meta_replace(src_p: str | os.PathLike[str], dst_p: str | os.PathLike[str]) -> None:
        if str(dst_p).endswith(".meta.json"):
            raise OSError("simulated Writer B sidecar publish failure")
        real_replace(src_p, dst_p)

    monkeypatch.setattr(os, "replace", _fail_meta_replace)
    try:
        with pytest.raises(OSError, match="simulated Writer B"):
            cas_b.put_file(k2, src, metadata={"provider": "wavespeed"})
    finally:
        monkeypatch.setattr(os, "replace", real_replace)
        monkeypatch.setattr(cas_b, "lookup", real_lookup)
    # Writer A's published blob MUST still exist and lookup cleanly!
    assert published_a.is_file()
    assert cas_a.lookup(k2) == published_a

    # 4. HTTP /quote and /quote-manifest reject conflicting explicit workflow_hash vs graph
    settings = isolated_settings(tmp_path / "r3_api")
    app = create_app(settings)
    wf_a = {"1": {"class_type": "KSampler", "inputs": {"seed": 1, "batch_size": 1}}}
    wf_b = {"1": {"class_type": "KSampler", "inputs": {"seed": 2, "batch_size": 1}}}
    hash_a = validate_comfyui_workflow_single_batch(wf_a)
    hash_b = validate_comfyui_workflow_single_batch(wf_b)
    assert hash_a != hash_b

    with TestClient(app) as client:
        # Seed CAS with graph A using the adapter's resolved model ID
        runpod_adapter = app.state.container.registry.get("runpod_comfy")
        req_a = VideoGenRequest(
            prompt="runpod graph test",
            mode="t2v",
            duration_sec=5.0,
            provider_params={"workflow": wf_a},
        )
        runpod_model = runpod_adapter._resolve_model_id(req_a)
        key_a, _ = compute_video_cas_key(
            provider="runpod_comfy",
            model_id=runpod_model,
            req=req_a,
            workflow_hash=hash_a,
        )
        app.state.container.video_cas.put_file(key_a, src)

        # Supplying graph B with hash_a MUST return HTTP 422 (never 0-credit hit for A!)
        bad_q = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "runpod_comfy",
                "workflow_hash": hash_a,
                "request": {
                    "prompt": "runpod graph test",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                    "provider_params": {"workflow": wf_b},
                },
            },
        )
        assert bad_q.status_code == 422, bad_q.text
        assert "workflow_hash" in bad_q.text

        bad_qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-r3-wf",
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "runpod_comfy",
                        "workflow_hash": hash_a,
                        "request": {
                            "prompt": "runpod graph test",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                            "provider_params": {"workflow": wf_b},
                        },
                    }
                ],
            },
        )
        assert bad_qm.status_code == 422, bad_qm.text
        assert "workflow_hash" in bad_qm.text

        # Matching explicit hash_a with graph A on /quote-manifest returns HTTP 200 + CAS hit
        ok_qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-r3-wf",
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "runpod_comfy",
                        "workflow_hash": hash_a,
                        "request": {
                            "prompt": "runpod graph test",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                            "provider_params": {"workflow": wf_a},
                        },
                    }
                ],
            },
        )
        assert ok_qm.status_code == 200, ok_qm.text
        assert ok_qm.json()["beats"][0]["cas_hit"] is True

        # Matching explicit hash_a with graph A succeeds and hits CAS
        ok_match = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "runpod_comfy",
                "workflow_hash": hash_a,
                "request": {
                    "prompt": "runpod graph test",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                    "provider_params": {"workflow": wf_a},
                },
            },
        )
        assert ok_match.status_code == 200, ok_match.text
        assert ok_match.json()["cas_hit"] is True

        # Hash-only lookup (no workflow graph supplied) still works cleanly
        ok_hash_only = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "runpod_comfy",
                "workflow_hash": hash_a,
                "request": {
                    "prompt": "runpod graph test",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                },
            },
        )
        assert ok_hash_only.status_code == 200, ok_hash_only.text
        assert ok_hash_only.json()["cas_hit"] is True


def test_v7_wave4_quote_manifest_batches_cas_lookups_in_single_to_thread_and_dedups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /quote-manifest batches all N CAS lookups into ONE asyncio.to_thread call."""
    from persiancraft.api.routers import video_providers as vp_mod

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-batch-key-0000")
    cfg = isolated_settings(tmp_path / "batch_api")
    app = create_app(cfg)

    to_thread_calls: list[str] = []
    real_to_thread = vp_mod.asyncio.to_thread

    async def _spy_to_thread(func, /, *args, **kwargs):
        to_thread_calls.append(getattr(func, "__name__", str(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(vp_mod.asyncio, "to_thread", _spy_to_thread)

    with TestClient(app) as client:
        # Pre-seed CAS for beat b_cached
        cached_req = VideoGenRequest(prompt="already cached turbine", mode="t2v", duration_sec=5.0)
        ws_adapter = app.state.container.registry.get("wavespeed")
        ws_model = ws_adapter._resolve_model_id(cached_req)
        cached_key, _ = compute_video_cas_key(
            provider="wavespeed", model_id=ws_model, req=cached_req
        )
        mp4 = tmp_path / "cached_batch.mp4"
        mp4.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(cached_key, mp4)

        beats = [
            {
                "beat_id": "b1_primary",
                "provider_id": "wavespeed",
                "is_hook": True,
                "request": {
                    "prompt": "shared jet engine cutaway",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                },
            },
            {
                "beat_id": "b2_dup",
                "provider_id": "wavespeed",
                "request": {
                    "prompt": "shared jet engine cutaway",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                },
            },
            {
                "beat_id": "b3_cached",
                "provider_id": "wavespeed",
                "request": {"prompt": "already cached turbine", "mode": "t2v", "duration_sec": 5.0},
            },
            {
                "beat_id": "b4_unique",
                "provider_id": "wavespeed",
                "scene_role": "hero",
                "request": {"prompt": "unique stator blades", "mode": "t2v", "duration_sec": 5.0},
            },
            {
                "beat_id": "b5_local",
                "provider_id": "blender_local",
                "request": {"prompt": "local blender pass", "mode": "t2v", "duration_sec": 5.0},
            },
            {
                "beat_id": "b6_extra",
                "provider_id": "wavespeed",
                "request": {
                    "prompt": "extra afterburner flame",
                    "mode": "t2v",
                    "duration_sec": 5.0,
                },
            },
        ]
        resp = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-batch-cas",
                "audio_credits": 100,
                "apply_routing_policy": True,
                "beats": beats,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()

        # Exactly ONE to_thread hop for all 6 per-beat CAS lookups (NOT 6 hops!)
        assert to_thread_calls.count("lookup") == 1, to_thread_calls
        assert "route_manifest_beats" in to_thread_calls

        by_id = {b["beat_id"]: b for b in data["beats"]}
        assert by_id["b3_cached"]["cas_hit"] is True
        assert by_id["b3_cached"]["estimated_credits"] == 0
        # Duplicate beat b2_dup was deduplicated and NOT double-charged!
        assert by_id["b1_primary"]["estimated_credits"] == 667
        assert by_id["b2_dup"]["deduplicated_of_beat_id"] == "b1_primary"
        assert by_id["b2_dup"]["estimated_credits"] == 0
        # 3 unique uncached paid beats (b1_primary, b4_unique, b6_extra) * 667 = 2001 credits
        assert data["video_credits"] == 667 * 3
        assert data["total_credits"] == 100 + 667 * 3


def test_v7_wave4_m2_quote_manifest_passes_adapters_for_circuit_breaker_and_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M2: POST /quote-manifest passes adapters= so open breakers & unconfigured are excluded."""
    # 1. With wavespeed + fal configured, tripping wavespeed circuit breaker routes 'auto' to fal
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-m2-key-0000")
    monkeypatch.setenv("FAL_KEY", "fal-m2-id:fal-m2-secret")
    monkeypatch.delenv("HIGGSFIELD_API_KEY", raising=False)
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    app = create_app(isolated_settings(tmp_path / "m2_open_cb"))
    with TestClient(app) as client:
        ws = app.state.container.registry.get("wavespeed")
        for _ in range(10):
            ws.circuit_breaker.record_failure()
        assert ws.circuit_breaker.state == "open"

        resp = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-m2-cb",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b_auto_1",
                        "provider_id": "auto",
                        "is_hook": True,
                        "request": {
                            "prompt": "3D cutaway turbine",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                        },
                    }
                ],
            },
        )
        assert resp.status_code == 200, resp.text
        beat = resp.json()["beats"][0]
        assert beat["provider_id"] == "fal"

    # 2. With NO cloud providers configured, 'auto' routes to blender_local identically to bridge
    monkeypatch.delenv("WAVESPEED_API_KEY", raising=False)
    monkeypatch.delenv("FAL_KEY", raising=False)
    app_unconf = create_app(isolated_settings(tmp_path / "m2_unconf"))
    with TestClient(app_unconf) as client_u:
        resp_u = client_u.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-m2-unconf",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b_auto_u",
                        "provider_id": "auto",
                        "request": {
                            "prompt": "3D cutaway gearbox",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                        },
                    }
                ],
            },
        )
        assert resp_u.status_code == 200, resp_u.text
        beat_u = resp_u.json()["beats"][0]
        assert beat_u["provider_id"] == "blender_local"
        assert beat_u["routing_reason"] == "no_healthy_cloud_provider_routed_to_local"


def test_v7_wave4_m7_runpod_hero_consistency_no_pending_keyframe_dns_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M7: RunPod + hero_consistency=True never fabricates keyframe.pending DNS lookups."""
    from persiancraft.providers.video_gen.models import VideoGenRequest

    monkeypatch.setenv("RUNPOD_API_KEY", "rp-key-m7")
    monkeypatch.setenv("FAL_KEY", "fal-key-m7")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-key-m7")

    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    beats_payload = [
        {
            "beat_id": f"s{i}",
            "provider_id": "auto",
            "is_hook": i == 0,
            "hero_consistency": True,
            "request": {
                "prompt": f"3D cutaway watch movement shot {i}",
                "mode": "t2v",
                "duration_sec": 5.0,
                "provider_params": {"workflow": valid_wf},
            },
        }
        for i in range(3)
    ]

    app = create_app(isolated_settings(tmp_path / "m7_runpod"))
    with TestClient(app) as client:
        rp_adapter = app.state.container.registry.get("runpod_comfy")
        rp_adapter.manifest.enabled = True
        rp_adapter.config.base_url = "https://api.runpod.ai/v2/ep_m7"
        resp = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-m7-rp",
                "apply_routing_policy": True,
                "beats": beats_payload,
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert len(data["beats"]) == 3
        for b in data["beats"]:
            assert b["provider_id"] == "runpod_comfy"
            assert b["keyframe_provider_id"] == "fal"

        # Ensure Fal still strictly enforces image conditioning when has_pending_keyframe=False
        fal_adapter = app.state.container.registry.get("fal")
        req_no_img = VideoGenRequest(
            prompt="test",
            mode="i2v",
            model_id="fal-ai/kling-video/v2.5-turbo/standard/image-to-video",
            duration_sec=5.0,
        )
        with pytest.raises(ValueError, match="first_frame"):
            fal_adapter.validate_request(req_no_img)
        fal_adapter.validate_request(req_no_img, has_pending_keyframe=True)


def test_pr47_fix_b_api_quote_routed_mode_wave3_v2_billed_dur_and_kf_recipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR47-Fix-B: MAJOR #1 (routed mode w/ first_frame), #4 (Wave 3 v2), #6 (billed_dur), #8."""
    from persiancraft.providers.video_gen.cas import (
        compute_legacy_video_cas_key_v2,
        compute_video_cas_key,
    )
    from persiancraft.providers.video_gen.models import VideoGenRequest

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-pr47b-key-0000")
    monkeypatch.setenv("FAL_KEY", "fal-pr47b-id:fal-pr47b-secret")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-pr47b-key-0000")
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)

    app = create_app(isolated_settings(tmp_path / "pr47b_api"))
    with TestClient(app) as client:
        # MAJOR #1: auto T2V + hero_consistency=True + existing first_frame selects Wan 2.2 I2V
        # and estimates in routed I2V mode with NO keyframe charge (HTTP 200, not 422!).
        resp_m1 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-m1-routed",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b_with_frame",
                        "provider_id": "auto",
                        "hero_consistency": True,
                        "request": {
                            "prompt": "3D persian brass turbine",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                            "conditioning": [
                                {
                                    "role": "first_frame",
                                    "ref": "https://cdn.example.com/start.png",
                                    "mime_type": "image/png",
                                }
                            ],
                        },
                    },
                    {
                        "beat_id": "b_without_frame",
                        "provider_id": "auto",
                        "hero_consistency": True,
                        "request": {
                            "prompt": "3D persian brass turbine",
                            "mode": "t2v",
                            "duration_sec": 5.0,
                        },
                    },
                ],
            },
        )
        assert resp_m1.status_code == 200, resp_m1.text
        by_id = {b["beat_id"]: b for b in resp_m1.json()["beats"]}
        assert "i2v" in by_id["b_with_frame"]["model_id"]
        assert "keyframe_provider_id" not in by_id["b_with_frame"]
        assert "i2v" in by_id["b_without_frame"]["model_id"]
        assert by_id["b_without_frame"]["keyframe_provider_id"] == "fal"

        # MAJOR #4: Wave 3 v2 cached Higgsfield clip is discovered as a $0 CAS hit on /quote
        hf_req = VideoGenRequest(
            prompt="3D cutaway jet nozzle",
            mode="t2v",
            duration_sec=5.0,
            width=1080,
            height=1920,
            fps=60,
        )
        hf_model = "higgsfield-dop-standard"
        w3_key, _ = compute_legacy_video_cas_key_v2(
            provider="higgsfield",
            model_id=hf_model,
            req=hf_req,
        )
        raw_mp4 = tmp_path / "hf_w3.mp4"
        raw_mp4.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(
            w3_key,
            raw_mp4,
            metadata={"provider": "higgsfield", "model_id": hf_model, "billing_mode": "paid_cloud"},
        )
        resp_w3 = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "higgsfield",
                "request": hf_req.model_dump(mode="json"),
            },
        )
        assert resp_w3.status_code == 200, resp_w3.text
        assert resp_w3.json()["cas_hit"] is True
        assert resp_w3.json()["estimate"]["estimated_credits"] == 0

        # MAJOR #6 + R2 Minor #1 + R2 Review Minor:
        # 1) Rate-card override using duration_buckets_sec=[4, 7] actually changes billed
        #    duration (6.0s -> 7.0s) so this fails if billed_duration_sec is omitted from /quote!
        ws_adapter = app.state.container.registry.get("wavespeed")
        wan26_id = "alibaba/wan-2.6/image-to-video-flash"
        orig_pricing = ws_adapter.config.pricing[wan26_id]
        ws_adapter.config.pricing[wan26_id] = orig_pricing.model_copy(
            update={"duration_buckets_sec": [4, 7], "max_duration_sec": 7.0}
        )
        try:
            req_6s = VideoGenRequest(
                prompt="wan26 override test",
                mode="i2v",
                model_id=wan26_id,
                duration_sec=6.0,
                conditioning=[
                    {
                        "role": "first_frame",
                        "ref": "https://cdn.example.com/start_w26.png",
                        "mime_type": "image/png",
                    }
                ],
            )
            k_7s, _ = compute_video_cas_key(
                provider="wavespeed",
                model_id=wan26_id,
                req=req_6s,
                billed_duration_sec=7.0,
            )
            mp4_7s = tmp_path / "wan26_7s.mp4"
            mp4_7s.write_bytes(valid_mp4_bytes())
            app.state.container.video_cas.put_file(k_7s, mp4_7s)
            resp_6s_bucket = client.post(
                "/api/v1/video-providers/quote",
                json={
                    "provider_id": "wavespeed",
                    "request": req_6s.model_dump(mode="json"),
                },
            )
            assert resp_6s_bucket.status_code == 200, resp_6s_bucket.text
            assert resp_6s_bucket.json()["cas_hit"] is True
            assert resp_6s_bucket.json()["cas_key"] == k_7s
            assert resp_6s_bucket.json()["estimate"]["estimated_credits"] == 0
        finally:
            ws_adapter.config.pricing[wan26_id] = orig_pricing

        # 2) Separate invalid-duration check (R2 Minor #1): max_duration_sec=6.5 with cached 6.0s
        #    clip MUST reject BOTH 6.0004s (rounds to 7s > 6.5s) AND 7.0s with HTTP 422 BEFORE
        #    checking CAS, while valid 6.0s still hits the 6.0s cached clip!
        ws_adapter.config.pricing[wan26_id] = orig_pricing.model_copy(
            update={"max_duration_sec": 6.5}
        )
        try:
            req_6s_cont = VideoGenRequest(
                prompt="wan26 fractional invalid test",
                mode="i2v",
                model_id=wan26_id,
                duration_sec=6.0,
                conditioning=[
                    {
                        "role": "first_frame",
                        "ref": "https://cdn.example.com/start_w26_cont.png",
                        "mime_type": "image/png",
                    }
                ],
            )
            k_6s, _ = compute_video_cas_key(
                provider="wavespeed",
                model_id=wan26_id,
                req=req_6s_cont,
                billed_duration_sec=6.0,
            )
            mp4_6s = tmp_path / "wan26_6s.mp4"
            mp4_6s.write_bytes(valid_mp4_bytes())
            app.state.container.video_cas.put_file(k_6s, mp4_6s)
            # 6.0004s rounds to 7s (> 6.5s max) -> MUST 422 (NOT free 6.0s CAS hit!)
            resp_60004 = client.post(
                "/api/v1/video-providers/quote",
                json={
                    "provider_id": "wavespeed",
                    "request": req_6s_cont.model_copy(update={"duration_sec": 6.0004}).model_dump(
                        mode="json"
                    ),
                },
            )
            assert resp_60004.status_code == 422, resp_60004.text
            # 7.0s also exceeds max_duration_sec=6.5 -> MUST 422
            resp_7s = client.post(
                "/api/v1/video-providers/quote",
                json={
                    "provider_id": "wavespeed",
                    "request": req_6s_cont.model_copy(update={"duration_sec": 7.0}).model_dump(
                        mode="json"
                    ),
                },
            )
            assert resp_7s.status_code == 422, resp_7s.text
            # Valid 6.0s hits the cached key cleanly at 0 credits!
            resp_6s = client.post(
                "/api/v1/video-providers/quote",
                json={
                    "provider_id": "wavespeed",
                    "request": req_6s_cont.model_dump(mode="json"),
                },
            )
            assert resp_6s.status_code == 200, resp_6s.text
            assert resp_6s.json()["cas_hit"] is True
            assert resp_6s.json()["cas_key"] == k_6s
        finally:
            ws_adapter.config.pricing[wan26_id] = orig_pricing

        # R2 MAJOR #11: A 4.0s Wave 3 Higgsfield clip MUST NOT migrate to or satisfy a 5.0s
        # billed-duration key on /quote (nor pollute the 5.0s key for a later 5.0s request).
        hf_4s_req = VideoGenRequest(
            prompt="higgsfield 4s wave3 mismatch guard",
            mode="t2v",
            duration_sec=4.0,
            width=1080,
            height=1920,
            fps=60,
        )
        w3_4s_key, _ = compute_legacy_video_cas_key_v2(
            provider="higgsfield",
            model_id=hf_model,
            req=hf_4s_req,
        )
        mp4_4s = tmp_path / "hf_w3_4s.mp4"
        mp4_4s.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(
            w3_4s_key,
            mp4_4s,
            metadata={"provider": "higgsfield", "model_id": hf_model, "billing_mode": "paid_cloud"},
        )
        resp_4s_q = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "higgsfield",
                "request": hf_4s_req.model_dump(mode="json"),
            },
        )
        assert resp_4s_q.status_code == 200, resp_4s_q.text
        assert resp_4s_q.json()["cas_hit"] is False
        resp_5s_after = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "higgsfield",
                "request": hf_4s_req.model_copy(update={"duration_sec": 5.0}).model_dump(
                    mode="json"
                ),
            },
        )
        assert resp_5s_after.status_code == 200, resp_5s_after.text
        assert resp_5s_after.json()["cas_hit"] is False

        # MAJOR #8: Fal-keyframe cached clip MUST NOT hit when Fal is unavailable and router
        # switches keyframe provider to WaveSpeed!
        kf_beat_req = VideoGenRequest(
            prompt="3D keyframe recipe isolation",
            mode="t2v",
            duration_sec=5.0,
        )
        i2v_model = "wavespeed-ai/wan-2.2/i2v-720p-ultra-fast"
        fal_kf_key, _ = compute_video_cas_key(
            provider="wavespeed",
            model_id=i2v_model,
            req=kf_beat_req.model_copy(update={"mode": "i2v"}),
            billed_duration_sec=5.0,
            keyframe_provider="fal",
            keyframe_model="fal-ai/flux/schnell",
        )
        mp4_kf = tmp_path / "kf_fal.mp4"
        mp4_kf.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(fal_kf_key, mp4_kf)

        # While Fal is healthy, quote-manifest hits the Fal-keyframe CAS entry!
        resp_kf_hit = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-m8-hit",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b_kf",
                        "provider_id": "auto",
                        "hero_consistency": True,
                        "request": kf_beat_req.model_dump(mode="json"),
                    }
                ],
            },
        )
        assert resp_kf_hit.status_code == 200, resp_kf_hit.text
        assert resp_kf_hit.json()["beats"][0]["cas_hit"] is True
        assert resp_kf_hit.json()["beats"][0]["cas_key"] == fal_kf_key

        # Open Fal circuit breaker and check keyframe recipe key differs for WaveSpeed keyframe!
        ws_kf_key, _ = compute_video_cas_key(
            provider="wavespeed",
            model_id=i2v_model,
            req=kf_beat_req.model_copy(update={"mode": "i2v"}),
            billed_duration_sec=5.0,
            keyframe_provider="wavespeed",
            keyframe_model="wavespeed-ai/flux-schnell",
        )
        assert ws_kf_key != fal_kf_key

        # R2 MAJOR #12: Verified legacy v1 clip MUST NOT migrate into a generated-keyframe route
        # on /quote-manifest (current-key-only rule applies to both v1 and v2 legacy keys).
        from persiancraft.providers.video_gen.cas import (
            build_video_cas_input_fingerprint,
            compute_legacy_video_cas_key_v1,
        )

        kf_v1_req = VideoGenRequest(
            prompt="legacy v1 must not satisfy fal keyframe route",
            mode="t2v",
            duration_sec=5.0,
        )
        kf_v1_i2v_req = kf_v1_req.model_copy(update={"mode": "i2v"})
        v1_blind_key, _ = compute_legacy_video_cas_key_v1(
            provider="wavespeed",
            model_id=i2v_model,
            req=kf_v1_i2v_req,
        )
        mp4_v1_blind = tmp_path / "v1_blind_i2v.mp4"
        mp4_v1_blind.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(
            v1_blind_key,
            mp4_v1_blind,
            metadata={
                "provider": "wavespeed",
                "model_id": i2v_model,
                "billing_mode": "paid_cloud",
                **build_video_cas_input_fingerprint(kf_v1_i2v_req),
            },
        )
        resp_kf_v1 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-r2-m12-quote",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b_kf_v1",
                        "provider_id": "auto",
                        "hero_consistency": True,
                        "request": kf_v1_req.model_dump(mode="json"),
                    }
                ],
            },
        )
        assert resp_kf_v1.status_code == 200, resp_kf_v1.text
        beat_kf_v1 = resp_kf_v1.json()["beats"][0]
        assert beat_kf_v1["keyframe_provider_id"] == "fal"
        assert beat_kf_v1["cas_hit"] is False
        assert beat_kf_v1["estimated_credits"] > 0

        # R3 Minor #1: /quote-manifest with apply_routing_policy=True MUST validate explicit
        # paid provider durations BEFORE accepting a routed cache hit (6.0004s -> 422 even when
        # 6.0s clip is cached, while valid 6.0s hits and auto falls back to free_local!).
        ws_adapter_r3 = app.state.container.registry.get("wavespeed")
        orig_w26_r3 = ws_adapter_r3.config.pricing[wan26_id]
        ws_adapter_r3.config.pricing[wan26_id] = orig_w26_r3.model_copy(
            update={"max_duration_sec": 6.5}
        )
        try:
            req_r3_6s = VideoGenRequest(
                prompt="r3 minor1 quote-manifest invalid paid duration",
                mode="i2v",
                model_id=wan26_id,
                duration_sec=6.0,
                conditioning=[
                    {
                        "role": "first_frame",
                        "ref": "https://cdn.example.com/start_r3_m1.png",
                        "mime_type": "image/png",
                    }
                ],
            )
            k_r3_6s, _ = compute_video_cas_key(
                provider="wavespeed",
                model_id=wan26_id,
                req=req_r3_6s,
                billed_duration_sec=6.0,
            )
            mp4_r3_6s = tmp_path / "r3_m1_6s.mp4"
            mp4_r3_6s.write_bytes(valid_mp4_bytes())
            app.state.container.video_cas.put_file(k_r3_6s, mp4_r3_6s)

            # 6.0004s rounds to 7s (> 6.5s) -> MUST return HTTP 422 even with 6.0s clip cached!
            resp_r3_bad = client.post(
                "/api/v1/video-providers/quote-manifest",
                json={
                    "project_id": "proj-r3-m1-bad",
                    "apply_routing_policy": True,
                    "beats": [
                        {
                            "beat_id": "b_bad_dur",
                            "provider_id": "wavespeed",
                            "request": req_r3_6s.model_copy(
                                update={"duration_sec": 6.0004}
                            ).model_dump(mode="json"),
                        }
                    ],
                },
            )
            assert resp_r3_bad.status_code == 422, resp_r3_bad.text

            # Valid 6.0s STILL hits cached 6.0s clip at 0 credits!
            resp_r3_good = client.post(
                "/api/v1/video-providers/quote-manifest",
                json={
                    "project_id": "proj-r3-m1-good",
                    "apply_routing_policy": True,
                    "beats": [
                        {
                            "beat_id": "b_good_dur",
                            "provider_id": "wavespeed",
                            "request": req_r3_6s.model_dump(mode="json"),
                        }
                    ],
                },
            )
            assert resp_r3_good.status_code == 200, resp_r3_good.text
            assert resp_r3_good.json()["beats"][0]["cas_hit"] is True
            assert resp_r3_good.json()["beats"][0]["estimated_credits"] == 0

            # Free-local fallback for explicit blender_local with 6.0004s still succeeds!
            resp_r3_local = client.post(
                "/api/v1/video-providers/quote-manifest",
                json={
                    "project_id": "proj-r3-m1-local",
                    "apply_routing_policy": True,
                    "beats": [
                        {
                            "beat_id": "b_local_dur",
                            "provider_id": "blender_local",
                            "request": req_r3_6s.model_copy(
                                update={"duration_sec": 6.0004, "model_id": None}
                            ).model_dump(mode="json"),
                        }
                    ],
                },
            )
            assert resp_r3_local.status_code == 200, resp_r3_local.text
            assert resp_r3_local.json()["beats"][0]["billing_mode"] == "free_local"
        finally:
            ws_adapter_r3.config.pricing[wan26_id] = orig_w26_r3

        # R3 MAJOR #11 (API side): Wave 3 Wan 2.2 T2V clip with omitted seed returns
        # legacy_v2_hit (cas_hit=True, estimated_credits=0, cas_key=w3_key, effective_seed=w3_seed)
        # on BOTH /quote and /quote-manifest without writing under Wave 4 key!
        t2v_mid = "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
        req_w3_api = VideoGenRequest(
            prompt="r3 major11 api quote legacy v2 seed safety",
            mode="t2v",
            model_id=t2v_mid,
            duration_sec=5.0,
            width=360,
            height=640,
            fps=30,
        )
        w3_api_key, w3_api_seed = compute_legacy_video_cas_key_v2(
            provider="wavespeed", model_id=t2v_mid, req=req_w3_api
        )
        w4_api_key, w4_api_seed = compute_video_cas_key(
            provider="wavespeed", model_id=t2v_mid, req=req_w3_api, billed_duration_sec=5.0
        )
        assert w3_api_seed != w4_api_seed
        mp4_w3_api = tmp_path / "r3_m11_api.mp4"
        mp4_w3_api.write_bytes(valid_mp4_bytes())
        app.state.container.video_cas.put_file(
            w3_api_key,
            mp4_w3_api,
            metadata={
                "cas_key_version": 2,
                "provider": "wavespeed",
                "model_id": t2v_mid,
                "billing_mode": "paid_cloud",
                "effective_seed": w3_api_seed,
            },
        )
        resp_q_w3 = client.post(
            "/api/v1/video-providers/quote",
            json={"provider_id": "wavespeed", "request": req_w3_api.model_dump(mode="json")},
        )
        assert resp_q_w3.status_code == 200, resp_q_w3.text
        q_w3_body = resp_q_w3.json()
        assert q_w3_body["cas_hit"] is True
        assert q_w3_body["cas_key"] == w3_api_key
        assert q_w3_body["effective_seed"] == w3_api_seed
        assert q_w3_body["estimate"]["estimated_credits"] == 0
        assert app.state.container.video_cas.lookup(w4_api_key) is None

        resp_qm_w3 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj-r3-m11-api",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b_w3_api",
                        "provider_id": "wavespeed",
                        "request": req_w3_api.model_dump(mode="json"),
                    }
                ],
            },
        )
        assert resp_qm_w3.status_code == 200, resp_qm_w3.text
        qm_beat = resp_qm_w3.json()["beats"][0]
        assert qm_beat["cas_hit"] is True
        assert qm_beat["cas_key"] == w3_api_key
        assert qm_beat["effective_seed"] == w3_api_seed
        assert qm_beat["estimated_credits"] == 0
        assert app.state.container.video_cas.lookup(w4_api_key) is None


def test_pr48_fix_b_plate_mux_attached_pic_and_no_format_duration_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #4: Exclude attached_pic cover art and never fall back to format.duration."""
    from persiancraft.providers.render import plate_mux

    src_mp4 = tmp_path / "src.mp4"
    src_mp4.write_bytes(valid_mp4_bytes())

    # 1. Embedded cover art (disposition.attached_pic == 1) MUST NOT satisfy video stream guard
    with monkeypatch.context() as mp:
        mp.setattr(
            plate_mux,
            "probe_video_plate",
            lambda *_a, **_kw: {
                "streams": [
                    {"index": 0, "codec_type": "audio", "duration": "10.0"},
                    {
                        "index": 1,
                        "codec_type": "video",
                        "width": 600,
                        "height": 600,
                        "disposition": {"attached_pic": 1},
                    },
                ],
                "format": {"duration": "10.0"},
            },
        )
        with pytest.raises(RuntimeError, match="no decodable video stream"):
            plate_mux.normalize_video_plate(
                src_mp4,
                tmp_path / "out_pic.mp4",
                fps=30,
                width=360,
                height=640,
                defer_encode=True,
            )

    # 2. Missing video stream duration + frame count MUST NOT fall back to format.duration
    with monkeypatch.context() as mp:
        mp.setattr(
            plate_mux,
            "probe_video_plate",
            lambda *_a, **_kw: {
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "video",
                        "width": 360,
                        "height": 640,
                        "avg_frame_rate": "30/1",
                        "disposition": {"attached_pic": 0},
                    }
                ],
                "format": {"duration": "10.0"},
            },
        )
        mp.setattr(plate_mux, "_count_staged_video_frames", lambda *_a, **_kw: None)
        with pytest.raises(RuntimeError, match="Unable to verify frame/duration sufficiency"):
            plate_mux.normalize_video_plate(
                src_mp4,
                tmp_path / "out_unverif.mp4",
                fps=30,
                width=360,
                height=640,
                n_frames=30,
                defer_encode=True,
            )

    # 3. Decoded video frame count shorter than requested fails even when format.duration is long
    with monkeypatch.context() as mp:
        mp.setattr(
            plate_mux,
            "probe_video_plate",
            lambda *_a, **_kw: {
                "streams": [
                    {
                        "index": 0,
                        "codec_type": "video",
                        "width": 360,
                        "height": 640,
                        "avg_frame_rate": "30/1",
                        "disposition": {"attached_pic": 0},
                    }
                ],
                "format": {"duration": "10.0"},
            },
        )
        mp.setattr(plate_mux, "_count_staged_video_frames", lambda *_a, **_kw: 15)
        with pytest.raises(ValueError, match="shorter than requested"):
            plate_mux.normalize_video_plate(
                src_mp4,
                tmp_path / "out_short.mp4",
                fps=30,
                width=360,
                height=640,
                n_frames=60,
                defer_encode=True,
            )


def test_plate_mux_strict_bool_audio_and_quote_unverified_legacy_v1_cas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """validate_shot_manifest enforces bool generate_audio; /quote flags unverified v1 CAS."""
    bad_manifest = {
        "subject_id": "strict_bool",
        "fps": 30,
        "resolution": [1080, 1920],
        "shots": [{"id": "s1", "duration_s": 5.0, "generate_audio": "false"}],
    }
    with pytest.raises(ValueError, match="generate_audio must be a boolean"):
        validate_shot_manifest(bad_manifest)

    monkeypatch.setenv("FAL_KEY", "fal_id:fal_sec")
    clip_file = tmp_path / "legacy_clip.mp4"
    clip_file.write_bytes(valid_mp4_bytes())
    app = create_app(isolated_settings(tmp_path / "v1_unver"))
    with TestClient(app) as client:
        req_unv = VideoGenRequest(prompt="unverified legacy", mode="t2v", duration_sec=5.0, seed=12)
        v1_unv, _ = compute_legacy_video_cas_key_v1(
            provider="fal", model_id="fal-ai/kling-video/v2.6/pro/text-to-video", req=req_unv
        )
        app.state.container.video_cas.put_file(v1_unv, clip_file, metadata={"provider": "fal"})
        q_resp = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "fal",
                "check_cas": True,
                "request": req_unv.model_dump(mode="json"),
            },
        )
        assert q_resp.status_code == 200
        q_body = q_resp.json()
        assert q_body["cas_hit"] is False
        assert q_body["legacy_cas_invalidation_required"] is True
        assert q_body["legacy_cas_key"] == v1_unv
