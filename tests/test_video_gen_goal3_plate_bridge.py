"""Goal 3 TDD verification: shared Rec. 709 plate_mux, plate_bridge, silent-plate QA & docs."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.pipeline.media_qa import (
    build_silent_plate_expectations,
    measure_video,
    run_silent_plate_qa,
    verify_receipt,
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
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    materialize_shot_manifest_plates,
)
from scripts.blender_cutaway import render_cutaway_manifest

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _settings(tmp_path: Path, **kw: Any) -> Settings:
    base: dict[str, Any] = {
        "env": "test",
        "auth_disabled_in_tests": True,
        "data_dir": tmp_path / "data",
        "assets_dir": tmp_path / "assets",
        "backups_dir": tmp_path / "backups",
        "video_budget_enabled": True,
        "video_max_credits_per_job": 25000,
        "video_daily_credit_cap": 100000,
    }
    base.update(kw)
    return Settings(**base)


def _gen_moving_mp4(out_path: Path, *, duration_s: float = 2.0, with_audio: bool = False) -> Path:
    """Generate a real moving testsrc2 MP4 clip using FFmpeg (non-frozen, decodable)."""
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=360x640:rate=30:duration={duration_s}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}"])
        cmd.extend(["-c:a", "aac", "-b:a", "64k"])
    else:
        cmd.append("-an")
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out_path)])
    proc = subprocess.run(  # noqa: S603
        cmd, capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def _gen_frozen_mp4(out_path: Path, *, duration_s: float = 2.0) -> Path:
    """Generate a solid non-black static color MP4 clip (100% frozen)."""
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x336699:size=360x640:rate=30:duration={duration_s}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    proc = subprocess.run(  # noqa: S603
        cmd, capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


# ---------------------------------------------------------------------------
# 1. Shared plate_mux.py invariants & thin wrapper re-exports
# ---------------------------------------------------------------------------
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
        telemetry_defaults={"provider_id": "jenca"},
    )
    anc = json.loads(anc_path.read_text(encoding="utf-8"))
    assert "anchors" not in anc
    assert anc["subject_id"] == "jet_engine"
    assert anc["shot_id"] == "s01"
    assert anc["resolution"] == [1080, 1920]
    assert len(anc["frames"]) == 3
    assert anc["frames"][0]["frame"] == 1
    assert anc["frames"][0]["anchors"] == []
    assert anc["frames"][0]["telemetry"]["provider_id"] == "jenca"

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


# ---------------------------------------------------------------------------
# 2. Real FFmpeg plate normalization + calibrated silent-plate media_qa.py
# ---------------------------------------------------------------------------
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
    src_with_audio = _gen_moving_mp4(tmp_path / "src_audio.mp4", duration_s=2.0, with_audio=True)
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
    frozen = _gen_frozen_mp4(tmp_path / "frozen.mp4", duration_s=2.0)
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


# ---------------------------------------------------------------------------
# 3. End-to-End plate_bridge.py: WAI Ledger + Disclosure + CAS Hit + Free Local
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_plate_bridge_end_to_end_cloud_cas_disclosure_and_local_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moving_src = _gen_moving_mp4(tmp_path / "moving_raw.mp4", duration_s=2.0, with_audio=True)
    moving_bytes = moving_src.read_bytes()

    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-bridge-" + "00000000")
    cfg = _settings(tmp_path)
    container = build_container(cfg)
    try:
        jenca_submit_calls = [0]

        def _api_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/jobs" and request.method == "POST":
                jenca_submit_calls[0] += 1
                return httpx.Response(202, json={"job_id": "jc-bridge-1"})
            if request.url.path == "/v1/jobs/jc-bridge-1":
                return httpx.Response(
                    200,
                    json={
                        "status": "succeeded",
                        "video_url": "https://cdn.jenca.ai/render/bridge.mp4",
                        "actual_cost_usd": "0.12",
                    },
                )
            return httpx.Response(404)

        mock_api_client = httpx.AsyncClient(transport=httpx.MockTransport(_api_handler))
        jenca_adapter = container.registry.get("jenca")
        jenca_adapter.config.extra["allow_unverified_contract"] = True  # type: ignore[attr-defined]
        jenca_adapter.set_http_client(mock_api_client, allow_in_test=True)  # type: ignore[attr-defined]

        cdn_transport = httpx.MockTransport(
            lambda _req: httpx.Response(200, content=moving_bytes)
        )
        resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

        manifest = {
            "subject_id": "turbofan_v3",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s01_hook",
                    "duration_s": 2.0,
                    "is_hook": True,
                    "provider_id": "jenca",
                    "prompt": "3D turbofan intake cutaway",
                },
                {
                    "id": "s02_local",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": str(moving_src),
                    "prompt": "local blender rotor",
                },
            ],
        }
        out_dir = tmp_path / "plates_out"
        opts = PlateBridgeOptions(
            project_id="proj-bridge-1",
            output_dir=out_dir,
            profile="4gb_safe",
            run_qa=True,
            poll_base_s=0.01,
        )

        # First run: jenca paid_cloud (1 submit) + blender_local ($0)
        res1 = await materialize_shot_manifest_plates(
            manifest,
            container,
            opts,
            resolver=resolver,
            cdn_transport=cdn_transport,
        )
        assert jenca_submit_calls[0] == 1
        s01, s02 = res1["shots"][0], res1["shots"][1]
        assert s01["cas_hit"] is False and s01["credits_spent"] == 800
        assert s01["qa_verdict"] == "PASS"
        assert s02["provider_id"] == "blender_local" and s02["credits_spent"] == 0
        assert s02["qa_verdict"] == "PASS"

        # Tamper-evident QA receipt verifies on disk
        ok_rec, probs = verify_receipt(
            Path(s01["qa_receipt"]),
            expected_artifact=Path(s01["plate_mp4"]),
        )
        assert ok_rec is True and probs == []

        # Anchors JSON obeys per-frame schema (never top-level anchors)
        anc1 = json.loads(Path(s01["anchors_json"]).read_text(encoding="utf-8"))
        assert "anchors" not in anc1 and len(anc1["frames"]) == 60

        # Disclosure record persisted for paid_cloud AI clip
        disc = container.db.get_disclosure_record("proj-bridge-1")
        assert disc is not None and disc["youtube_contains_synthetic_media"] == 1

        # Second run with kill-switch ON -> CAS hit + blender_local BOTH succeed at 0 credits!
        container.ledger.set_kill_switch(True)
        res2 = await materialize_shot_manifest_plates(
            manifest,
            container,
            opts,
            resolver=resolver,
            cdn_transport=cdn_transport,
        )
        assert jenca_submit_calls[0] == 1  # zero extra cloud calls!
        assert res2["shots"][0]["cas_hit"] is True
        assert res2["shots"][0]["credits_spent"] == 0
        assert res2["shots"][1]["credits_spent"] == 0

        await mock_api_client.aclose()
    finally:
        await container.aclose()


def test_systemd_split_unit_boundary_api_never_imports_ffmpeg_plate_modules() -> None:
    """Verify persiancraft/api/ never imports plate_mux, plate_bridge, or media_qa."""
    api_dir = Path(__file__).resolve().parents[1] / "persiancraft" / "api"
    forbidden = ("plate_mux", "plate_bridge", "media_qa")
    for py_file in sorted(api_dir.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in content, f"API file {py_file} must not reference '{token}'"


@pytest.mark.asyncio
async def test_goal3_plate_mux_validation_and_plate_bridge_error_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. validate_shot_manifest error branches
    for bad_manifest in [
        "not-a-dict",
        {"subject_id": "../bad", "shots": [{"id": "s1", "duration_s": 2.0}]},
        {"subject_id": "ok", "fps": 12, "shots": [{"id": "s1", "duration_s": 2.0}]},
        {
            "subject_id": "ok",
            "fps": 30,
            "resolution": "bad",
            "shots": [{"id": "s1", "duration_s": 2.0}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "resolution": [1081, 1920],
            "shots": [{"id": "s1", "duration_s": 2.0}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "resolution": [8, 8],
            "shots": [{"id": "s1", "duration_s": 2.0}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "asset_path": "/abs/a.blend",
            "shots": [{"id": "s1", "duration_s": 2.0}],
        },
        {"subject_id": "ok", "fps": 30, "shots": []},
        {"subject_id": "ok", "fps": 30, "shots": ["not-obj"]},
        {"subject_id": "ok", "fps": 30, "shots": [{"id": "bad id!", "duration_s": 2.0}]},
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0}, {"id": "s1", "duration_s": 2.0}],
        },
        {"subject_id": "ok", "fps": 30, "shots": [{"id": "s1", "duration_s": -1.0}]},
        {"subject_id": "ok", "fps": 30, "shots": [{"id": "s1", "duration_s": True}]},
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "cutaway_plane_pct": 120}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "cutaway_plane_pct_end": -5}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "asset_path": "../x.blend"}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "anchors": "bad"}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "part_transforms": "bad"}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "camera_track": "bad"}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "visible_objects": [123]}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "hidden_objects": [123]}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "geonodes_params": ["x"]}],
        },
        {
            "subject_id": "ok",
            "fps": 30,
            "shots": [{"id": "s1", "duration_s": 2.0, "plate_loop": "yes"}],
        },
    ]:
        with pytest.raises(ValueError):
            validate_shot_manifest(bad_manifest)  # type: ignore[arg-type]

    # Mapping resolution & explicit frames in write_anchors_envelope
    m_map = validate_shot_manifest(
        {
            "subject_id": "s_map",
            "fps": 30,
            "resolution": {"width": 1920, "height": 1080},
            "shots": [{"id": "s1", "duration_s": 1.0}],
        }
    )
    assert m_map["resolution"] == [1920, 1080]
    anc_custom = write_anchors_envelope(
        tmp_path / "custom_anchors.json",
        subject_id="s_map",
        shot_id="s1",
        fps=30,
        width=1920,
        height=1080,
        frames=[{"frame": 1, "time_s": 0.0, "telemetry": {}, "anchors": [{"id": "a1"}]}],
    )
    custom_data = json.loads(anc_custom.read_text(encoding="utf-8"))
    assert custom_data["frames"][0]["anchors"][0]["id"] == "a1"

    # 2. plate_bridge: Path manifest, queued->failed release, and poll exception -> UNKNOWN_OUTCOME
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-err-" + "00000000")
    cfg = _settings(tmp_path / "pb_err")
    container = build_container(cfg)
    try:
        poll_count = [0]
        uploaded_count = [0]
        seen_submit_payloads: list[dict[str, Any]] = []

        def _fail_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/media/upload" and request.method == "POST":
                uploaded_count[0] += 1
                return httpx.Response(200, json={"url": "https://cdn.jenca.ai/uploads/ref1.png"})
            if request.url.path == "/v1/jobs" and request.method == "POST":
                seen_submit_payloads.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(202, json={"job_id": "jc-fail-1"})
            if request.url.path == "/v1/jobs/jc-fail-1":
                poll_count[0] += 1
                if poll_count[0] == 1:
                    return httpx.Response(200, json={"status": "running"})
                return httpx.Response(200, json={"status": "failed", "error": "oom"})
            return httpx.Response(500)

        c_fail = httpx.AsyncClient(transport=httpx.MockTransport(_fail_handler))
        jenca = container.registry.get("jenca")
        jenca.config.extra["allow_unverified_contract"] = True  # type: ignore[attr-defined]
        jenca.set_http_client(c_fail, allow_in_test=True)  # type: ignore[attr-defined]

        ref_img = tmp_path / "ref.png"
        ref_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
        manifest_file = tmp_path / "shot_manifest.json"
        manifest_file.write_text(
            json.dumps(
                {
                    "subject_id": "err_test",
                    "fps": 30,
                    "resolution": [1920, 1080],
                    "shots": [
                        {
                            "id": "s_fail",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "test fail",
                            "conditioning": [
                                {
                                    "role": "first_frame",
                                    "ref": str(ref_img),
                                    "mime_type": "image/png",
                                }
                            ],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        opts = PlateBridgeOptions(
            project_id="proj-fail",
            output_dir=tmp_path / "out_fail",
            run_qa=False,
            poll_base_s=0.005,
            heartbeat_interval_s=0.001,
        )
        with pytest.raises(RuntimeError, match="ended with status 'failed'"):
            await materialize_shot_manifest_plates(manifest_file, container, opts)
        # Local image was uploaded via /v1/media/upload and derived seed was forwarded
        assert uploaded_count[0] == 1
        assert len(seen_submit_payloads) == 1
        assert seen_submit_payloads[0]["image_refs"] == ["https://cdn.jenca.ai/uploads/ref1.png"]
        assert isinstance(seen_submit_payloads[0]["seed"], int)
        # Failed job released credits cleanly -> 0 used
        used_fail = container.ledger.project_spent_or_reserved(
            "proj-fail", spend_category="video_gen"
        )
        assert used_fail == 0
        await c_fail.aclose()

        # Poll timeout -> fails closed to UNKNOWN_OUTCOME (counts toward video_gen cap!)
        c_hang = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(202, json={"job_id": "jc-hang"})
                if r.method == "POST"
                else httpx.Response(200, json={"status": "queued"})
            )
        )
        jenca.set_http_client(c_hang, allow_in_test=True)  # type: ignore[attr-defined]
        opts_to = PlateBridgeOptions(
            project_id="proj-hang",
            output_dir=tmp_path / "out_hang",
            run_qa=False,
            poll_timeout_s=0.01,
            poll_base_s=0.005,
            heartbeat_interval_s=0.001,
        )
        with pytest.raises(TimeoutError):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "hang_sub",
                    "fps": 30,
                    "resolution": [1080, 1080],
                    "shots": [
                        {
                            "id": "s_hang",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "test hang",
                        }
                    ],
                },
                container,
                opts_to,
            )
        used_hang = container.ledger.project_spent_or_reserved(
            "proj-hang", spend_category="video_gen"
        )
        assert used_hang > 0
        with container.db.read_connection() as conn:
            hang_rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-hang",),
            ).fetchall()
        assert len(hang_rows) == 1 and hang_rows[0]["status"] == "UNKNOWN_OUTCOME"
        await c_hang.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_plate_bridge_post_success_download_failure_marks_unknown_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-dlfail-" + "00000000")
    cfg = _settings(tmp_path / "dlfail")
    container = build_container(cfg)
    try:
        def _ok_job_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/jobs" and request.method == "POST":
                return httpx.Response(202, json={"job_id": "jc-dlfail-1"})
            if request.url.path == "/v1/jobs/jc-dlfail-1":
                return httpx.Response(
                    200,
                    json={
                        "status": "succeeded",
                        "video_url": "https://cdn.jenca.ai/render/corrupt.mp4",
                    },
                )
            return httpx.Response(404)

        mock_api = httpx.AsyncClient(transport=httpx.MockTransport(_ok_job_handler))
        jenca = container.registry.get("jenca")
        jenca.config.extra["allow_unverified_contract"] = True  # type: ignore[attr-defined]
        jenca.set_http_client(mock_api, allow_in_test=True)  # type: ignore[attr-defined]

        # CDN returns non-video HTML -> detect_media_container raises SecurityViolationError
        cdn_calls = [0]

        def _bad_cdn_handler(_r: httpx.Request) -> httpx.Response:
            cdn_calls[0] += 1
            return httpx.Response(200, content=b"<html>bad</html>")

        bad_cdn = httpx.MockTransport(_bad_cdn_handler)
        opts = PlateBridgeOptions(
            project_id="proj-dlfail",
            output_dir=tmp_path / "out_dlfail",
            run_qa=False,
            poll_base_s=0.005,
        )
        with pytest.raises(SecurityViolationError):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "dlfail_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_dlfail",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "corrupt cdn test",
                        }
                    ],
                },
                container,
                opts,
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=bad_cdn,
            )
        assert cdn_calls[0] == 1

        # Ledger row MUST transition immediately to UNKNOWN_OUTCOME (NOT left dangling in RESERVED!)
        with container.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-dlfail",),
            ).fetchall()
        assert len(rows) == 1
        assert rows[0]["status"] == "UNKNOWN_OUTCOME"
        await mock_api.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_goal3_coderabbit_hardening_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify conditioning CAS isolation, pre-dispatch zero-credit reject, missing-URL fail-closed,
    local_render_required, QA PASS-only, short-plate reject, and stdlib Blender importability."""
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-cr3-" + "00000000")
    cfg = _settings(tmp_path / "cr3")
    container = build_container(cfg)
    try:
        # 1. Pre-dispatch rejection (local V2V source) MUST NOT reserve credits or UNKNOWN
        local_v2v = tmp_path / "local.mp4"
        local_v2v.write_bytes(b"dummy-local-video")
        with pytest.raises(SecurityViolationError, match="external HTTPS"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "predisp",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_bad_v2v",
                            "duration_s": 2.0,
                            "mode": "v2v",
                            "provider_id": "jenca",
                            "prompt": "bad local v2v",
                            "conditioning": [
                                {
                                    "role": "source_video",
                                    "ref": str(local_v2v),
                                    "mime_type": "video/mp4",
                                }
                            ],
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-predisp",
                    output_dir=tmp_path / "out_predisp",
                    run_qa=False,
                ),
            )
        with container.db.read_connection() as conn:
            assert (
                conn.execute(
                    "SELECT COUNT(*) FROM credit_ledger WHERE project_id = ?",
                    ("proj-predisp",),
                ).fetchone()[0]
                == 0
            )

        # 2. Provider succeeded with NO download_url -> MUST mark UNKNOWN_OUTCOME (not RELEASED)
        c_nourl = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(202, json={"job_id": "jc-nourl"})
                if r.method == "POST"
                else httpx.Response(200, json={"status": "completed"})
            )
        )
        jenca = container.registry.get("jenca")
        jenca.config.extra["allow_unverified_contract"] = True  # type: ignore[attr-defined]
        jenca.set_http_client(c_nourl, allow_in_test=True)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="succeeded without download_url"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "nourl_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_nourl",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "missing url",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-nourl",
                    output_dir=tmp_path / "out_nourl",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
            )
        with container.db.read_connection() as conn:
            st = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-nourl",),
            ).fetchone()["status"]
        assert st == "UNKNOWN_OUTCOME"
        await c_nourl.aclose()

        # 3. blender_local without source_video returns local_render_required & ignores stale files
        stale_dir = tmp_path / "stale_out"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "s_loc.mp4").write_bytes(b"stale")
        (stale_dir / "s_loc.qa.json").write_text("{}", encoding="utf-8")
        loc_res = await materialize_shot_manifest_plates(
            {
                "subject_id": "loc_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_loc",
                        "duration_s": 2.0,
                        "provider_id": "blender_local",
                        "prompt": "unrendered local",
                    }
                ],
            },
            container,
            PlateBridgeOptions(project_id="proj-loc", output_dir=stale_dir, run_qa=False),
        )
        loc_shot = loc_res["shots"][0]
        assert loc_shot["status"] == "local_render_required"
        assert loc_shot["plate_mp4"] is None
        assert loc_shot["qa_receipt"] is None

        # 4. Two otherwise identical I2V shots with DIFFERENT first frames NEVER share a CAS key
        if FFMPEG and FFPROBE:
            moving_src = _gen_moving_mp4(tmp_path / "cond_src.mp4", duration_s=2.0)
            moving_bytes = moving_src.read_bytes()
            f1 = tmp_path / "frame1.png"
            f2 = tmp_path / "frame2.png"
            f1.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x01" * 32)
            f2.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x02" * 32)
            submit_calls = [0]

            def _cond_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/media/upload":
                    return httpx.Response(
                        200, json={"url": f"https://cdn.jenca.ai/u/{submit_calls[0]}.png"}
                    )
                if request.url.path == "/v1/jobs" and request.method == "POST":
                    submit_calls[0] += 1
                    return httpx.Response(202, json={"job_id": f"jc-cond-{submit_calls[0]}"})
                return httpx.Response(
                    200,
                    json={
                        "status": "succeeded",
                        "video_url": "https://cdn.jenca.ai/out.mp4",
                    },
                )

            c_cond = httpx.AsyncClient(transport=httpx.MockTransport(_cond_handler))
            jenca.set_http_client(c_cond, allow_in_test=True)  # type: ignore[attr-defined]
            res_cond = await materialize_shot_manifest_plates(
                {
                    "subject_id": "cond_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_f1",
                            "duration_s": 2.0,
                            "mode": "i2v",
                            "provider_id": "jenca",
                            "prompt": "same prompt",
                            "conditioning": [
                                {"role": "first_frame", "ref": str(f1), "mime_type": "image/png"}
                            ],
                        },
                        {
                            "id": "s_f2",
                            "duration_s": 2.0,
                            "mode": "i2v",
                            "provider_id": "jenca",
                            "prompt": "same prompt",
                            "conditioning": [
                                {"role": "first_frame", "ref": str(f2), "mime_type": "image/png"}
                            ],
                        },
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-cond",
                    output_dir=tmp_path / "out_cond",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=moving_bytes)
                ),
            )
            assert submit_calls[0] == 2
            assert res_cond["shots"][0]["cas_key"] != res_cond["shots"][1]["cas_key"]
            await c_cond.aclose()

            # 5. Short source (1s = 30 frames) rejected when 2s (60 frames) requested
            short_src = _gen_moving_mp4(tmp_path / "short_1s.mp4", duration_s=1.0)
            with pytest.raises(ValueError, match="shorter than requested"):
                normalize_video_plate(
                    short_src,
                    tmp_path / "short_out.mp4",
                    fps=30,
                    width=360,
                    height=640,
                    n_frames=60,
                    profile="4gb_safe",
                )
            assert not (tmp_path / "short_out.mp4").exists()

            # 6. run_qa=True MUST reject UNVERIFIED AND preserve previously passing plate on disk
            unver_dir = tmp_path / "out_unver"
            unver_dir.mkdir(parents=True, exist_ok=True)
            prev_plate = unver_dir / "s_unver.mp4"
            prev_plate.write_bytes(b"previously-passing-plate-bytes")
            real_which = shutil.which
            monkeypatch.setattr(
                shutil,
                "which",
                lambda name, *a, **kw: None if name == "ffprobe" else real_which(name, *a, **kw),
            )
            try:
                with pytest.raises(RuntimeError, match="verdict=UNVERIFIED"):
                    await materialize_shot_manifest_plates(
                        {
                            "subject_id": "unver_sub",
                            "fps": 30,
                            "resolution": [360, 640],
                            "shots": [
                                {
                                    "id": "s_unver",
                                    "duration_s": 2.0,
                                    "provider_id": "blender_local",
                                    "source_video": str(moving_src),
                                    "prompt": "unverified qa",
                                }
                            ],
                        },
                        container,
                        PlateBridgeOptions(
                            project_id="proj-unver",
                            output_dir=unver_dir,
                            run_qa=True,
                        ),
                    )
                assert prev_plate.read_bytes() == b"previously-passing-plate-bytes"
            finally:
                monkeypatch.setattr(shutil, "which", real_which)

            # 6d. Paid clip preserves existing C2PA/EU disclosure flags & recovers after CAS error
            container.db.upsert_disclosure_record(
                "proj-recov",
                youtube_contains_synthetic_media=False,
                c2pa_applied=True,
                eu_ai_act_art50=True,
            )
            recov_submits = [0]

            def _recov_handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/v1/jobs" and request.method == "POST":
                    recov_submits[0] += 1
                    return httpx.Response(202, json={"job_id": "jc-recov-1"})
                return httpx.Response(
                    200,
                    json={"status": "succeeded", "video_url": "https://cdn.jenca.ai/recov.mp4"},
                )

            c_recov = httpx.AsyncClient(transport=httpx.MockTransport(_recov_handler))
            jenca.set_http_client(c_recov, allow_in_test=True)  # type: ignore[attr-defined]
            real_put = container.video_cas.put_file
            fail_once = [True]

            def _flaky_put(*args: Any, **kwargs: Any) -> Path:
                if fail_once[0]:
                    fail_once[0] = False
                    raise OSError("simulated CAS storage outage")
                return real_put(*args, **kwargs)

            monkeypatch.setattr(container.video_cas, "put_file", _flaky_put)
            recov_manifest = {
                "subject_id": "recov_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_recov",
                        "duration_s": 2.0,
                        "provider_id": "jenca",
                        "prompt": "recoverable cas outage test",
                    }
                ],
            }
            recov_opts = PlateBridgeOptions(
                project_id="proj-recov",
                output_dir=tmp_path / "out_recov",
                run_qa=False,
                poll_base_s=0.005,
            )
            with pytest.raises(OSError, match="simulated CAS storage outage"):
                await materialize_shot_manifest_plates(
                    recov_manifest,
                    container,
                    recov_opts,
                    resolver=lambda _h: ["93.184.216.34"],
                    cdn_transport=httpx.MockTransport(
                        lambda _r: httpx.Response(200, content=moving_bytes)
                    ),
                )
            # Second run recovers durable staged download at 0 extra provider submits!
            res_recov = await materialize_shot_manifest_plates(
                recov_manifest,
                container,
                recov_opts,
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=httpx.MockTransport(
                    lambda _r: httpx.Response(200, content=moving_bytes)
                ),
            )
            assert recov_submits[0] == 1
            assert res_recov["shots"][0]["cas_hit"] is True
            disc_recov = container.db.get_disclosure_record("proj-recov")
            assert disc_recov is not None
            assert disc_recov["youtube_contains_synthetic_media"] == 1
            assert disc_recov["c2pa_applied"] == 1
            assert disc_recov["eu_ai_act_art50"] == 1
            await c_recov.aclose()

            # 6b. Stale qa_receipt on disk is NOT returned when a subsequent run uses run_qa=False
            stale_qa_dir = tmp_path / "out_stale_qa"
            stale_qa_dir.mkdir(parents=True, exist_ok=True)
            (stale_qa_dir / "s_noqa.qa.json").write_text('{"verdict":"PASS"}', encoding="utf-8")
            noqa_res = await materialize_shot_manifest_plates(
                {
                    "subject_id": "noqa_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_noqa",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(moving_src),
                            "prompt": "noqa run",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-noqa",
                    output_dir=stale_qa_dir,
                    run_qa=False,
                ),
            )
            assert noqa_res["shots"][0]["qa_receipt"] is None

            # 6c. Terminal failure WITH positive reported cost marks UNKNOWN_OUTCOME (not RELEASED)
            c_billed_fail = httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda r: httpx.Response(202, json={"job_id": "jc-bf-1"})
                    if r.method == "POST"
                    else httpx.Response(
                        200, json={"status": "failed", "actual_cost_usd": "0.15", "error": "oom"}
                    )
                )
            )
            jenca.set_http_client(c_billed_fail, allow_in_test=True)  # type: ignore[attr-defined]
            with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "bf_sub",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_bf",
                                "duration_s": 2.0,
                                "provider_id": "jenca",
                                "prompt": "billed failure",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-bf",
                        output_dir=tmp_path / "out_bf",
                        run_qa=False,
                        poll_base_s=0.005,
                    ),
                )
            with container.db.read_connection() as conn:
                bf_st = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?",
                    ("proj-bf",),
                ).fetchone()["status"]
            assert bf_st == "UNKNOWN_OUTCOME"
            await c_billed_fail.aclose()
    finally:
        await container.aclose()

    # 7. Standalone stdlib-only Python (simulating Blender's bundled Python without httpx/argon2)
    # MUST be able to import scripts/blender_cutaway/render_cutaway_manifest.py cleanly.
    repo_root = Path(__file__).resolve().parents[1]
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "import scripts.blender_cutaway.render_cutaway_manifest as m; "
        "assert callable(m.validate_shot_manifest) and callable(m.mux_frames_to_mp4); "
        "print('BLENDER_STDLIB_IMPORT_OK')"
    )
    proc = subprocess.run(  # noqa: S603 - fixed local python probe
        [sys.executable, "-S", "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "BLENDER_STDLIB_IMPORT_OK" in proc.stdout

    # 8. Real probe_media() + run_silent_plate_qa() catch audio stream lacking codec_name
    from persiancraft.pipeline import media_qa as mqa

    ffprobe_json_unknown_audio = json.dumps(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "pix_fmt": "yuv420p",
                    "width": 360,
                    "height": 640,
                    "avg_frame_rate": "30/1",
                    "duration": "2.0",
                },
                {
                    "codec_type": "audio",
                    "sample_rate": "48000",
                    "channels": 2,
                },
            ],
            "format": {"duration": "2.0"},
        }
    )
    monkeypatch.setattr(
        mqa,
        "_run",
        lambda _cmd, **_kw: subprocess.CompletedProcess(
            args=[], returncode=0, stdout=ffprobe_json_unknown_audio, stderr=""
        ),
    )
    monkeypatch.setattr(
        mqa,
        "measure_video",
        lambda _p, _b, _d, **_kw: {
            "black_longest_s": 0.0,
            "black_ratio": 0.0,
            "freeze_longest_s": 0.0,
        },
    )
    fake_plate = tmp_path / "unknown_acodec.mp4"
    fake_plate.write_bytes(b"0" * 64)
    probed = mqa.probe_media(fake_plate, "/bin/true")
    assert probed["has_audio"] is True and probed["acodec"] is None
    qa_unknown_audio = run_silent_plate_qa(
        fake_plate,
        width=360,
        height=640,
        fps=30.0,
        duration_s=2.0,
        ffmpeg_bin="/bin/true",
        ffprobe_bin="/bin/true",
    )
    assert qa_unknown_audio["verdict"] == "FAIL"
    assert "audio_stream_forbidden" in qa_unknown_audio["failed_ids"]


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for Round-3 tests")
@pytest.mark.asyncio
async def test_goal3_coderabbit_round3_plate_bridge_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CodeRabbit Round-3 plate_bridge fixes: workflow hash, pre-routing recovery,
    double-cancel cleanup, pending-commit staging preservation, worker cancel cleanup, and
    atomic QA publication rollback.
    """
    import asyncio
    import os
    import threading

    from persiancraft.pipeline.media_qa import verify_receipt
    from persiancraft.providers.video_gen import plate_bridge as pb
    from persiancraft.providers.video_gen.providers.runpod_comfy import (
        validate_comfyui_workflow_single_batch,
    )

    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-r3-" + "00000000")
    moving_src = _gen_moving_mp4(tmp_path / "r3_moving.mp4", duration_s=2.0)
    moving_bytes = moving_src.read_bytes()

    async def _wait_event_or_fail(
        ev: threading.Event, task: asyncio.Task[Any], *, timeout_s: float = 10.0
    ) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while not ev.is_set():
            if task.done():
                exc = task.exception()
                raise AssertionError(f"Task exited before setting event: {exc!r}") from exc
            if asyncio.get_running_loop().time() > deadline:
                task.cancel()
                raise TimeoutError("Timed out waiting for worker gate event")
            await asyncio.sleep(0.01)

    settings = _settings(tmp_path / "r3_pb_ws")
    container = build_container(settings)
    try:
        jenca = container.registry.get("jenca")
        assert jenca is not None
        jenca.config.extra["allow_unverified_contract"] = True  # type: ignore[attr-defined]

        # 1. Conflicting explicit workflow_hash vs shot workflow graph rejected before routing
        wf_a = {"1": {"class_type": "KSampler", "inputs": {"seed": 11, "batch_size": 1}}}
        wf_b = {"1": {"class_type": "KSampler", "inputs": {"seed": 22, "batch_size": 1}}}
        hash_a = validate_comfyui_workflow_single_batch(wf_a)
        with pytest.raises(ValueError, match="workflow_hash"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "r3_wf",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_wf_bad",
                            "duration_s": 2.0,
                            "provider_id": "runpod_comfy",
                            "workflow_hash": hash_a,
                            "provider_params": {"workflow": wf_b},
                            "prompt": "mismatched hash",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-r3-wf",
                    output_dir=tmp_path / "out_wf",
                    run_qa=False,
                ),
            )

        # 2. Pre-routing settled staging recovery under max_ai_beats_per_project=1
        assert container.video_providers_catalog is not None
        one_slot_cat = container.video_providers_catalog.model_copy(
            update={
                "routing_policy": container.video_providers_catalog.routing_policy.model_copy(
                    update={"max_ai_beats_per_project": 1}
                )
            }
        )
        monkeypatch.setattr(container, "video_providers_catalog", one_slot_cat)
        submits: list[str] = []

        def _recov_slots_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/jobs" and request.method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                submits.append(str(body.get("prompt")))
                return httpx.Response(202, json={"job_id": f"jc-slot-{len(submits)}"})
            return httpx.Response(
                200,
                json={"status": "succeeded", "video_url": "https://cdn.jenca.ai/slot.mp4"},
            )

        c_slots = httpx.AsyncClient(transport=httpx.MockTransport(_recov_slots_handler))
        jenca.set_http_client(c_slots, allow_in_test=True)  # type: ignore[attr-defined]
        real_put = container.video_cas.put_file
        fail_first = [True]

        def _fail_once_put(*args: Any, **kwargs: Any) -> Path:
            if fail_first[0]:
                fail_first[0] = False
                raise OSError("temporary CAS outage for shot A")
            return real_put(*args, **kwargs)

        monkeypatch.setattr(container.video_cas, "put_file", _fail_once_put)
        out_slots = tmp_path / "out_slots"
        shot_a = {
            "id": "shot_a",
            "duration_s": 2.0,
            "provider_id": "jenca",
            "is_hook": False,
            "prompt": "shot A settled clip",
        }
        shot_b = {
            "id": "shot_b",
            "duration_s": 2.0,
            "provider_id": "jenca",
            "is_hook": True,
            "prompt": "shot B higher priority hook",
        }
        cdn_ok = httpx.MockTransport(lambda _r: httpx.Response(200, content=moving_bytes))
        with pytest.raises(OSError, match="temporary CAS outage"):
            await materialize_shot_manifest_plates(
                {"subject_id": "slot_sub", "fps": 30, "resolution": [360, 640], "shots": [shot_a]},
                container,
                PlateBridgeOptions(
                    project_id="proj-slot", output_dir=out_slots, run_qa=False, poll_base_s=0.005
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn_ok,
            )
        # Drop an UNSETTLED (UNKNOWN_OUTCOME) staged clip under shot_b's REAL computed CAS key
        # to prove unsettled clips are NEVER promoted into CAS during pre-routing recovery!
        from persiancraft.providers.video_gen.cas import compute_video_cas_key as _cvck
        from persiancraft.providers.video_gen.models import VideoGenRequest as _VGR

        shot_b_model = jenca._resolve_model_id(  # type: ignore[attr-defined]
            _VGR(prompt=shot_b["prompt"], mode="t2v", duration_sec=2.0)
        )
        shot_b_key, _ = _cvck(
            provider="jenca",
            model_id=shot_b_model,
            req=_VGR(
                prompt=shot_b["prompt"],
                mode="t2v",
                duration_sec=2.0,
                aspect_ratio="9:16",
                resolution="360x640",
                fps=30,
            ),
        )
        unsettled_res = container.ledger.reserve_with_intent(
            "proj-slot", "c" * 64, "jenca", shot_b_model, 100
        )
        container.ledger.mark_unknown_outcome(unsettled_res, reason="unsettled_test")
        unsettled_file = out_slots / ".videogen_staging" / f"{shot_b_key}.{unsettled_res}.mp4"
        unsettled_file.write_bytes(moving_bytes)

        # Retry with higher-priority shot B + previously settled shot A under 1-slot cap!
        res_both = await materialize_shot_manifest_plates(
            {
                "subject_id": "slot_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot_a, shot_b],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-slot", output_dir=out_slots, run_qa=False, poll_base_s=0.005
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_ok,
        )
        by_id = {s["shot_id"]: s for s in res_both["shots"]}
        assert by_id["shot_a"]["cas_hit"] is True
        assert by_id["shot_a"]["provider_id"] == "jenca"
        assert by_id["shot_b"]["cas_hit"] is False
        assert by_id["shot_b"]["provider_id"] == "jenca"
        assert len(submits) == 2  # 1 for A (first run) + 1 for B (retry); zero duplicate for A!
        assert unsettled_file.is_file()  # unsettled clip stayed staged & was NOT promoted
        assert container.ledger.is_confirmed_committed(unsettled_res) is False
        await c_slots.aclose()

        # 3. Cancelled reserve_with_intent hands release to retained task (survives double-cancel)
        res_started = threading.Event()
        res_release_gate = threading.Event()
        real_reserve = container.ledger.reserve_with_intent
        created_res_ids: list[str] = []

        def _blocking_reserve(*args: Any, **kwargs: Any) -> str:
            res_started.set()
            res_release_gate.wait(timeout=5.0)
            rid = real_reserve(*args, **kwargs)
            created_res_ids.append(rid)
            return rid

        monkeypatch.setattr(container.ledger, "reserve_with_intent", _blocking_reserve)
        task_res = asyncio.create_task(
            materialize_shot_manifest_plates(
                {
                    "subject_id": "cancel_res",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_cancel_res",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "cancel during reserve",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-cancel-res",
                    output_dir=tmp_path / "out_cancel_res",
                    run_qa=False,
                ),
            )
        )
        await _wait_event_or_fail(res_started, task_res)
        task_res.cancel()
        task_res.cancel()  # double cancel
        with pytest.raises(asyncio.CancelledError):
            await task_res
        res_release_gate.set()
        if pb._RETAINED_CLEANUP_TASKS:
            await asyncio.gather(*list(pb._RETAINED_CLEANUP_TASKS))
        monkeypatch.setattr(container.ledger, "reserve_with_intent", real_reserve)
        assert len(created_res_ids) == 1
        row_rel = container.ledger.get_reservation(created_res_ids[0])
        assert row_rel is not None and row_rel["status"] == "RELEASED"

        # 4. Pre-submit fence aborts dispatch if operator released reservation before submit_job
        fence_submits = [0]
        c_fence = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: (
                    fence_submits.__setitem__(0, fence_submits[0] + 1)
                    or httpx.Response(202, json={"job_id": "should-not-run"})
                )
            )
        )
        jenca.set_http_client(c_fence, allow_in_test=True)  # type: ignore[attr-defined]

        def _reserve_then_operator_release(*args: Any, **kwargs: Any) -> str:
            rid = real_reserve(*args, **kwargs)
            container.ledger.release(rid)
            return rid

        monkeypatch.setattr(container.ledger, "reserve_with_intent", _reserve_then_operator_release)
        with pytest.raises(RuntimeError, match="no longer RESERVED"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "fence_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_fence",
                            "duration_s": 2.0,
                            "provider_id": "jenca",
                            "prompt": "pre submit fence test",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-fence", output_dir=tmp_path / "out_fence", run_qa=False
                ),
            )
        assert fence_submits[0] == 0
        monkeypatch.setattr(container.ledger, "reserve_with_intent", real_reserve)
        await c_fence.aclose()

        # 5. Cancelled pending ledger.commit() preserves durable_staged & recovers at 0 submits
        commit_submits = [0]

        def _commit_cancel_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/jobs" and request.method == "POST":
                commit_submits[0] += 1
                return httpx.Response(202, json={"job_id": "jc-cc-1"})
            return httpx.Response(
                200,
                json={"status": "succeeded", "video_url": "https://cdn.jenca.ai/cc.mp4"},
            )

        c_cc = httpx.AsyncClient(transport=httpx.MockTransport(_commit_cancel_handler))
        jenca.set_http_client(c_cc, allow_in_test=True)  # type: ignore[attr-defined]
        commit_started = threading.Event()
        commit_gate = threading.Event()
        real_commit_reserved = container.ledger.commit_reserved

        def _blocking_commit_reserved(res_id: str, credits: int) -> None:
            commit_started.set()
            commit_gate.wait(timeout=5.0)
            real_commit_reserved(res_id, credits)

        monkeypatch.setattr(container.ledger, "commit_reserved", _blocking_commit_reserved)
        cc_manifest = {
            "subject_id": "cc_sub",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_cc",
                    "duration_s": 2.0,
                    "provider_id": "jenca",
                    "prompt": "cancel during pending commit",
                }
            ],
        }
        cc_opts = PlateBridgeOptions(
            project_id="proj-cc",
            output_dir=tmp_path / "out_cc",
            run_qa=False,
            poll_base_s=0.005,
        )
        task_cc = asyncio.create_task(
            materialize_shot_manifest_plates(
                cc_manifest,
                container,
                cc_opts,
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn_ok,
            )
        )
        await _wait_event_or_fail(commit_started, task_cc)
        task_cc.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_cc
        commit_gate.set()
        if pb._RETAINED_CLEANUP_TASKS:
            await asyncio.gather(*list(pb._RETAINED_CLEANUP_TASKS))
        monkeypatch.setattr(container.ledger, "commit_reserved", real_commit_reserved)
        # Durable staged clip MUST still exist and retry MUST recover with 0 extra submits!
        assert list((tmp_path / "out_cc" / ".videogen_staging").glob("*.mp4"))
        res_cc_retry = await materialize_shot_manifest_plates(
            cc_manifest,
            container,
            cc_opts,
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_ok,
        )
        assert commit_submits[0] == 1
        assert res_cc_retry["shots"][0]["cas_hit"] is True
        await c_cc.aclose()

        # 6. Cancelled normalize_video_plate cleans up staged file AFTER worker finishes
        norm_started = threading.Event()
        norm_gate = threading.Event()
        real_norm = pb.normalize_video_plate

        def _slow_norm(src_p: Path, dst_p: Path, **kwargs: Any) -> Path:
            norm_started.set()
            norm_gate.wait(timeout=5.0)
            dst_p.write_bytes(moving_bytes)
            return dst_p

        monkeypatch.setattr(pb, "normalize_video_plate", _slow_norm)
        out_norm_cancel = tmp_path / "out_norm_cancel"
        task_norm = asyncio.create_task(
            materialize_shot_manifest_plates(
                {
                    "subject_id": "norm_cancel",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_nc",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "source_video": str(moving_src),
                            "prompt": "cancel during normalize",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-nc", output_dir=out_norm_cancel, run_qa=True
                ),
            )
        )
        await _wait_event_or_fail(norm_started, task_norm)
        task_norm.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_norm
        norm_gate.set()
        if pb._RETAINED_CLEANUP_TASKS:
            await asyncio.gather(*list(pb._RETAINED_CLEANUP_TASKS))
        monkeypatch.setattr(pb, "normalize_video_plate", real_norm)
        assert not list(out_norm_cancel.glob("*.qa_staged*"))
        assert not (out_norm_cancel / "s_nc.mp4").exists()

        # 7. Atomic QA publication rollback preserves prior passing (plate, anchors, receipt)
        out_rb = tmp_path / "out_rollback"
        rb_manifest = {
            "subject_id": "rb_sub",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_rb",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": str(moving_src),
                    "prompt": "rollback test",
                }
            ],
        }
        rb_opts = PlateBridgeOptions(project_id="proj-rb", output_dir=out_rb, run_qa=True)
        await materialize_shot_manifest_plates(rb_manifest, container, rb_opts)
        orig_plate_bytes = (out_rb / "s_rb.mp4").read_bytes()
        orig_anchors_text = (out_rb / "s_rb_anchors.json").read_text(encoding="utf-8")
        orig_qa_text = (out_rb / "s_rb.qa.json").read_text(encoding="utf-8")
        ok_before, probs_before = verify_receipt(
            out_rb / "s_rb.qa.json", expected_artifact=out_rb / "s_rb.mp4"
        )
        assert ok_before is True and probs_before == []

        # Inject OSError when replacing s_rb_anchors.json (AFTER s_rb.mp4 was already swapped!)
        real_os_replace = os.replace

        def _fail_anchors_replace(
            src_p: str | os.PathLike[str], dst_p: str | os.PathLike[str]
        ) -> None:
            if Path(dst_p).name == "s_rb_anchors.json":
                raise OSError("simulated anchors publish error")
            real_os_replace(src_p, dst_p)

        monkeypatch.setattr(os, "replace", _fail_anchors_replace)
        try:
            with pytest.raises(OSError, match="simulated anchors publish error"):
                await materialize_shot_manifest_plates(rb_manifest, container, rb_opts)
        finally:
            monkeypatch.setattr(os, "replace", real_os_replace)

        # Prior passing trio MUST be completely restored and still verify cleanly!
        assert (out_rb / "s_rb.mp4").read_bytes() == orig_plate_bytes
        assert (out_rb / "s_rb_anchors.json").read_text(encoding="utf-8") == orig_anchors_text
        assert (out_rb / "s_rb.qa.json").read_text(encoding="utf-8") == orig_qa_text
        ok_after, probs_after = verify_receipt(
            out_rb / "s_rb.qa.json", expected_artifact=out_rb / "s_rb.mp4"
        )
        assert ok_after is True and probs_after == []
        assert not list(out_rb.glob("*.bak"))
        assert not list(out_rb.glob("*.qa_staged*"))
    finally:
        await container.aclose()
