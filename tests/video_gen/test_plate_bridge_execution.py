"""plate_bridge execution: cloud/CAS/disclosure e2e, manifest errors, and fail-closed paths."""

from __future__ import annotations

import asyncio
import json
import os
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.core.security import SecurityViolationError
from persiancraft.pipeline.media_qa import verify_receipt
from persiancraft.providers.render.plate_mux import (
    validate_shot_manifest,
    write_anchors_envelope,
)
from persiancraft.providers.video_gen import plate_bridge as pb
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import SubmittedJob, VideoGenRequest
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    _poll_until_terminal,
    materialize_shot_manifest_plates,
)
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.higgsfield import HiggsfieldVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import RunpodComfyVideoProvider
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider

from ._helpers import FFMPEG, FFPROBE, gen_moving_mp4, isolated_settings


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_plate_bridge_end_to_end_cloud_cas_disclosure_and_local_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moving_src = gen_moving_mp4(tmp_path / "moving_raw.mp4", duration_s=2.0, with_audio=True)
    moving_bytes = moving_src.read_bytes()

    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-bridge-" + "00000000")
    cfg = isolated_settings(tmp_path)
    container = build_container(cfg)
    try:
        hf_submit_calls = [0]

        def _api_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
                hf_submit_calls[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-bridge-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-bridge-1/status",
                    },
                )
            if request.url.path == "/requests/hf-bridge-1/status":
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "video_url": "https://cdn.higgsfield.ai/render/bridge.mp4",
                        "actual_cost_usd": "0.12",
                    },
                )
            return httpx.Response(404)

        mock_api_client = httpx.AsyncClient(transport=httpx.MockTransport(_api_handler))
        hf_adapter = container.registry.get("higgsfield")
        hf_adapter.set_http_client(mock_api_client, allow_in_test=True)  # type: ignore[attr-defined]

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
                    "provider_id": "higgsfield",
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

        # First run: higgsfield paid_cloud (1 submit) + blender_local ($0)
        res1 = await materialize_shot_manifest_plates(
            manifest,
            container,
            opts,
            resolver=resolver,
            cdn_transport=cdn_transport,
        )
        assert hf_submit_calls[0] == 1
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

        # Second run with kill-switch ON -> CAS hit + blender_local BOTH succeed at 0 credits
        # AND normalized Rec. 709 Plate CAS hardlinks at ZERO FFmpeg CPU!
        container.ledger.set_kill_switch(True)
        res2 = await materialize_shot_manifest_plates(
            manifest,
            container,
            opts,
            resolver=resolver,
            cdn_transport=cdn_transport,
        )
        assert hf_submit_calls[0] == 1  # zero extra cloud calls!
        assert res2["shots"][0]["cas_hit"] is True
        assert res2["shots"][0]["normalized_cas_hit"] is True
        assert res2["shots"][0]["credits_spent"] == 0
        assert res2["shots"][1]["normalized_cas_hit"] is True
        assert res2["shots"][1]["credits_spent"] == 0

        await mock_api_client.aclose()
    finally:
        await container.aclose()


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

    # 2. plate_bridge: Path manifest, failed without zero-spend -> UNKNOWN_OUTCOME,
    #    failed with confirmed $0 -> UNKNOWN_OUTCOME, and poll timeout -> UNKNOWN_OUTCOME
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-err-" + "00000000")
    cfg = isolated_settings(tmp_path / "pb_err")
    container = build_container(cfg)
    try:
        poll_count = [0]
        seen_submit_payloads: list[dict[str, Any]] = []

        def _fail_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
                seen_submit_payloads.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-fail-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-fail-1/status",
                    },
                )
            if request.url.path == "/requests/hf-fail-1/status":
                poll_count[0] += 1
                if poll_count[0] == 1:
                    return httpx.Response(200, json={"status": "in_progress"})
                return httpx.Response(200, json={"status": "failed", "error": "oom"})
            return httpx.Response(500)

        c_fail = httpx.AsyncClient(transport=httpx.MockTransport(_fail_handler))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_fail, allow_in_test=True)  # type: ignore[attr-defined]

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
                            "provider_id": "higgsfield",
                            "prompt": "test fail",
                            "conditioning": [
                                {
                                    "role": "first_frame",
                                    "ref": "https://cdn.example.com/uploads/ref1.png",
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
        with pytest.raises(RuntimeError, match="ended with status 'failed'.*UNKNOWN_OUTCOME"):
            await materialize_shot_manifest_plates(manifest_file, container, opts)
        # First-frame conditioning URL and derived seed were forwarded cleanly
        assert len(seen_submit_payloads) == 1
        assert seen_submit_payloads[0]["image_url"] == "https://cdn.example.com/uploads/ref1.png"
        assert isinstance(seen_submit_payloads[0]["seed"], int)
        # Failed job without zero-spend confirmation fails closed to UNKNOWN_OUTCOME
        used_fail = container.ledger.project_spent_or_reserved(
            "proj-fail", spend_category="video_gen"
        )
        assert used_fail > 0
        with container.db.read_connection() as conn:
            fail_rows = conn.execute(
                "SELECT status, est_credits FROM credit_ledger WHERE project_id = ?",
                ("proj-fail",),
            ).fetchall()
        assert len(fail_rows) == 1
        assert fail_rows[0]["status"] == "UNKNOWN_OUTCOME"
        assert used_fail == fail_rows[0]["est_credits"]
        await c_fail.aclose()

        # Even zero-cost terminal failure after dispatch stays UNKNOWN_OUTCOME until reconciliation
        c_fail_zero = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    201,
                    json={
                        "request_id": "hf-fail-zero-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-fail-zero-1/status",
                    },
                )
                if r.method == "POST"
                else httpx.Response(
                    200,
                    json={"status": "failed", "actual_cost_usd": "0", "error": "oom"},
                )
            )
        )
        hf.set_http_client(c_fail_zero, allow_in_test=True)  # type: ignore[attr-defined]
        opts_fail_zero = PlateBridgeOptions(
            project_id="proj-fail-zero",
            output_dir=tmp_path / "out_fail_zero",
            run_qa=False,
            poll_base_s=0.005,
            heartbeat_interval_s=0.001,
        )
        with pytest.raises(RuntimeError, match="ended with status 'failed'.*UNKNOWN_OUTCOME"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "err_zero_test",
                    "fps": 30,
                    "resolution": [1920, 1080],
                    "shots": [
                        {
                            "id": "s_fail_zero",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "test confirmed zero fail",
                        }
                    ],
                },
                container,
                opts_fail_zero,
            )
        used_zero = container.ledger.project_spent_or_reserved(
            "proj-fail-zero", spend_category="video_gen"
        )
        assert used_zero > 0
        with container.db.read_connection() as conn:
            zero_rows = conn.execute(
                "SELECT reservation_id, status, est_credits FROM credit_ledger "
                "WHERE project_id = ?",
                ("proj-fail-zero",),
            ).fetchall()
            audit_rows = conn.execute(
                "SELECT detail_json FROM audit_log "
                "WHERE action = 'credit_mark_unknown_outcome' AND target = ?",
                (zero_rows[0]["reservation_id"],),
            ).fetchall()
        assert len(zero_rows) == 1
        assert zero_rows[0]["status"] == "UNKNOWN_OUTCOME"
        assert used_zero == zero_rows[0]["est_credits"]
        assert len(audit_rows) == 1
        assert "terminal_failed_with_reported_cost:0" in str(audit_rows[0]["detail_json"] or "")
        await c_fail_zero.aclose()

        # Poll timeout -> fails closed to UNKNOWN_OUTCOME (counts toward video_gen cap!)
        c_hang = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    201,
                    json={
                        "request_id": "hf-hang",
                        "status_url": "https://api.higgsfield.ai/requests/hf-hang/status",
                    },
                )
                if r.method == "POST"
                else httpx.Response(200, json={"status": "queued"})
            )
        )
        hf.set_http_client(c_hang, allow_in_test=True)  # type: ignore[attr-defined]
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
                            "provider_id": "higgsfield",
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
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-dlfail-" + "00000000")
    cfg = isolated_settings(tmp_path / "dlfail")
    container = build_container(cfg)
    try:
        def _ok_job_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-dlfail-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-dlfail-1/status",
                    },
                )
            if request.url.path == "/requests/hf-dlfail-1/status":
                return httpx.Response(
                    200,
                    json={
                        "status": "completed",
                        "video_url": "https://cdn.higgsfield.ai/render/corrupt.mp4",
                    },
                )
            return httpx.Response(404)

        mock_api = httpx.AsyncClient(transport=httpx.MockTransport(_ok_job_handler))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(mock_api, allow_in_test=True)  # type: ignore[attr-defined]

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
                            "provider_id": "higgsfield",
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


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_v7_wave4_normalized_plate_cas_zero_ffmpeg_and_hardlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normalized Rec. 709 Plate CAS hardlinks via cas.materialize_plate with 0 FFmpeg CPU."""
    moving_src = gen_moving_mp4(tmp_path / "norm_cas_src.mp4", duration_s=2.0, with_audio=True)
    cfg = isolated_settings(tmp_path / "norm_cas_ws")
    container = build_container(cfg)
    try:
        norm_calls = [0]
        qa_calls = [0]
        real_norm = pb.normalize_video_plate
        real_qa = pb.run_silent_plate_qa

        def _spy_norm(*args: Any, **kwargs: Any) -> Path:
            norm_calls[0] += 1
            return real_norm(*args, **kwargs)

        def _spy_qa(*args: Any, **kwargs: Any) -> dict[str, Any]:
            qa_calls[0] += 1
            return real_qa(*args, **kwargs)

        monkeypatch.setattr(pb, "normalize_video_plate", _spy_norm)
        monkeypatch.setattr(pb, "run_silent_plate_qa", _spy_qa)

        manifest = {
            "subject_id": "norm_cas_sub",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_norm",
                    "duration_s": 2.0,
                    "provider_id": "blender_local",
                    "source_video": str(moving_src),
                    "prompt": "normalized cas test",
                }
            ],
        }
        out1 = tmp_path / "out_norm_1"
        out2 = tmp_path / "out_norm_2"
        res1 = await materialize_shot_manifest_plates(
            manifest,
            container,
            PlateBridgeOptions(project_id="proj-ncas-1", output_dir=out1, profile="4gb_safe"),
        )
        assert norm_calls[0] == 1 and qa_calls[0] == 1
        assert res1["shots"][0]["normalized_cas_hit"] is False
        assert res1["shots"][0]["qa_verdict"] == "PASS"

        # 2nd materialization to a fresh directory: ZERO FFmpeg normalize & ZERO ffprobe QA calls!
        res2 = await materialize_shot_manifest_plates(
            manifest,
            container,
            PlateBridgeOptions(project_id="proj-ncas-2", output_dir=out2, profile="4gb_safe"),
        )
        assert norm_calls[0] == 1 and qa_calls[0] == 1
        assert res2["shots"][0]["normalized_cas_hit"] is True
        assert res2["shots"][0]["qa_verdict"] == "PASS"

        # Verify hardlink inode sharing & valid rebound QA receipt on disk
        p1 = Path(res1["shots"][0]["plate_mp4"])
        p2 = Path(res2["shots"][0]["plate_mp4"])
        assert os.stat(p1).st_ino == os.stat(p2).st_ino
        ok_r2, probs_r2 = verify_receipt(
            Path(res2["shots"][0]["qa_receipt"]),
            expected_artifact=p2,
        )
        assert ok_r2 is True and probs_r2 == []
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_v7_wave4_parallel_taskgroup_cas_dedup_and_keyframe_i2v_arbitrage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify TaskGroup parallel beats, cas_key dedup before cap, and FLUX Schnell Keyframe->I2V."""
    moving_src = gen_moving_mp4(tmp_path / "par_kf_src.mp4", duration_s=5.0)
    moving_bytes = moving_src.read_bytes()

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-par-kf-key-0000")
    monkeypatch.setenv("FAL_KEY", "fal-par-kf-key-0000")
    cfg = isolated_settings(tmp_path / "par_kf_ws")
    container = build_container(cfg)
    try:
        # Cap at 2 AI beats so 4-shot manifest with 1 duplicate cas_key proves dedup BEFORE cap!
        assert container.video_providers_catalog is not None
        two_slot_cat = container.video_providers_catalog.model_copy(
            update={
                "routing_policy": container.video_providers_catalog.routing_policy.model_copy(
                    update={"max_ai_beats_per_project": 2}
                )
            }
        )
        monkeypatch.setattr(container, "video_providers_catalog", two_slot_cat)

        in_flight = [0]
        peak_in_flight = [0]
        both_started = asyncio.Event()
        ws_submits: list[dict[str, Any]] = []

        class _ParallelWsTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                if request.method == "POST" and "/api/v3/" in request.url.path:
                    payload = json.loads(request.content.decode("utf-8"))
                    ws_submits.append(payload)
                    idx = len(ws_submits)
                    in_flight[0] += 1
                    peak_in_flight[0] = max(peak_in_flight[0], in_flight[0])
                    if in_flight[0] >= 2:
                        both_started.set()
                    try:
                        await asyncio.wait_for(both_started.wait(), timeout=2.0)
                        await asyncio.sleep(0.08)
                    except TimeoutError:
                        pass
                    finally:
                        in_flight[0] -= 1
                    return httpx.Response(
                        200,
                        json={
                            "data": {
                                "id": f"ws-par-{idx}",
                                "urls": {
                                    "get": (
                                        f"https://api.wavespeed.ai/api/v3/predictions/"
                                        f"ws-par-{idx}/result"
                                    )
                                },
                            }
                        },
                    )
                if request.method == "GET" and "/predictions/" in request.url.path:
                    return httpx.Response(
                        200,
                        json={
                            "data": {
                                "status": "completed",
                                "outputs": ["https://cdn.wavespeed.ai/par.mp4"],
                                "cost_usd": "0.10",
                            }
                        },
                    )
                return httpx.Response(404)

        c_ws = httpx.AsyncClient(transport=_ParallelWsTransport())
        ws_adapter = container.registry.get("wavespeed")
        ws_adapter.set_http_client(c_ws, allow_in_test=True)  # type: ignore[attr-defined]
        cdn = httpx.MockTransport(lambda _r: httpx.Response(200, content=moving_bytes))

        # 4 beats: s1 & s2 have IDENTICAL cas_key, s3 is unique 2nd AI beat, s4 overflows to local!
        par_manifest = {
            "subject_id": "par_dedup_sub",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s1_primary",
                    "duration_s": 5.0,
                    "is_hook": True,
                    "provider_id": "wavespeed",
                    "prompt": "duplicate turbofan intake",
                },
                {
                    "id": "s2_dup",
                    "duration_s": 5.0,
                    "provider_id": "wavespeed",
                    "prompt": "duplicate turbofan intake",
                },
                {
                    "id": "s3_second_ai",
                    "duration_s": 5.0,
                    "scene_role": "hero",
                    "provider_id": "wavespeed",
                    "prompt": "unique compressor stator",
                },
                {
                    "id": "s4_overflow",
                    "duration_s": 2.0,
                    "provider_id": "wavespeed",
                    "prompt": "third unique overflows to local",
                },
            ],
        }
        t0 = time.monotonic()
        res_par = await materialize_shot_manifest_plates(
            par_manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-par-dedup",
                output_dir=tmp_path / "out_par_dedup",
                profile="4gb_safe",
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        _elapsed = time.monotonic() - t0
        await c_ws.aclose()

        # Exact manifest order preserved, 2 concurrent submits (NOT 3!), s2 reused CAS at 0 cr!
        assert [s["shot_id"] for s in res_par["shots"]] == [
            "s1_primary",
            "s2_dup",
            "s3_second_ai",
            "s4_overflow",
        ]
        assert len(ws_submits) == 2
        assert peak_in_flight[0] >= 2
        assert res_par["shots"][0]["cas_hit"] is False
        assert res_par["shots"][0]["credits_spent"] > 0
        assert res_par["shots"][1]["cas_hit"] is True
        assert res_par["shots"][1]["credits_spent"] == 0
        assert res_par["shots"][2]["cas_hit"] is False
        assert res_par["shots"][2]["provider_id"] == "wavespeed"
        assert res_par["shots"][3]["provider_id"] == "blender_local"

        # 2. FLUX Schnell Keyframe -> I2V Arbitrage Flow with exact combined WAI ledger settlement!
        kf_calls: list[dict[str, Any]] = []
        i2v_calls: list[dict[str, Any]] = []

        def _fal_kf_handler(request: httpx.Request) -> httpx.Response:
            if "flux/schnell" in request.url.path and request.method == "POST":
                kf_calls.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(
                    200,
                    json={"images": [{"url": "https://cdn.fal.media/flux_kf_1mp.png"}]},
                )
            return httpx.Response(404)

        def _ws_i2v_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and "/api/v3/" in request.url.path:
                i2v_calls.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "id": "ws-kf-i2v-1",
                            "urls": {
                                "get": (
                                    "https://api.wavespeed.ai/api/v3/predictions/"
                                    "ws-kf-i2v-1/result"
                                )
                            },
                        }
                    },
                )
            if request.method == "GET" and "/predictions/ws-kf-i2v-1/result" in request.url.path:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "status": "completed",
                            "outputs": ["https://cdn.wavespeed.ai/kf_i2v.mp4"],
                            "cost_usd": "0.10",
                        }
                    },
                )
            return httpx.Response(404)

        c_fal_kf = httpx.AsyncClient(transport=httpx.MockTransport(_fal_kf_handler))
        c_ws_i2v = httpx.AsyncClient(transport=httpx.MockTransport(_ws_i2v_handler))
        fal_adapter = container.registry.get("fal")
        fal_adapter.set_http_client(c_fal_kf, allow_in_test=True)  # type: ignore[attr-defined]
        ws_adapter.set_http_client(c_ws_i2v, allow_in_test=True)  # type: ignore[attr-defined]

        # Implicit auto-routed t2v beat with hero_consistency=True -> FLUX Schnell -> I2V arbitrage!
        kf_manifest = {
            "subject_id": "kf_arb_sub",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_hero_kf",
                    "duration_s": 5.0,
                    "mode": "t2v",
                    "is_hook": True,
                    "hero_consistency": True,
                    "prompt": "3D persian astrolabe brass gears",
                }
            ],
        }
        kf_opts = PlateBridgeOptions(
            project_id="proj-kf-arb",
            output_dir=tmp_path / "out_kf_arb",
            profile="4gb_safe",
            run_qa=False,
            poll_base_s=0.005,
        )
        res_kf = await materialize_shot_manifest_plates(
            kf_manifest,
            container,
            kf_opts,
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert len(kf_calls) == 1
        assert len(i2v_calls) == 1
        assert i2v_calls[0]["image"] == "https://cdn.fal.media/flux_kf_1mp.png"
        shot_kf = res_kf["shots"][0]
        assert shot_kf["keyframe_provider_id"] == "fal"
        assert shot_kf["keyframe_model_id"] == "fal-ai/flux/schnell"
        assert Decimal(shot_kf["keyframe_cost_usd"]) == Decimal("0.003000")
        assert Decimal(shot_kf["i2v_cost_usd"]) == Decimal("0.10")
        expected_combined_credits = usd_to_canonical_credits(Decimal("0.103000"))
        assert shot_kf["credits_spent"] == expected_combined_credits
        assert (
            container.ledger.project_spent_or_reserved("proj-kf-arb", spend_category="video_gen")
            == expected_combined_credits
        )

        # Rerun hits Video CAS at $0 -> ZERO extra keyframe calls & ZERO extra I2V submits!
        res_kf2 = await materialize_shot_manifest_plates(
            kf_manifest,
            container,
            kf_opts,
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert len(kf_calls) == 1
        assert len(i2v_calls) == 1
        assert res_kf2["shots"][0]["cas_hit"] is True
        assert res_kf2["shots"][0]["credits_spent"] == 0

        await c_fal_kf.aclose()
        await c_ws_i2v.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for M4 test")
@pytest.mark.asyncio
async def test_v7_wave4_m4_plate_bridge_passes_precomputed_sha256_to_cas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M4: plate_bridge passes precomputed_sha256 to video_cas.put_file & put_normalized_plate."""
    import hashlib

    moving_src = gen_moving_mp4(tmp_path / "m4_src.mp4", duration_s=2.0)
    moving_bytes = moving_src.read_bytes()
    expected_raw_sha = hashlib.sha256(moving_bytes).hexdigest()

    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-m4-" + "00000000")
    cfg = isolated_settings(tmp_path / "m4_ws")
    container = build_container(cfg)
    try:
        def _m4_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-m4-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-m4-1/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.higgsfield.ai/m4.mp4",
                    "actual_cost_usd": "0.10",
                },
            )

        c_api = httpx.AsyncClient(transport=httpx.MockTransport(_m4_handler))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_api, allow_in_test=True)  # type: ignore[attr-defined]

        seen_put_file_sha: list[str | None] = []
        seen_put_norm_sha: list[str | None] = []
        real_put_file = container.video_cas.put_file
        real_put_norm = container.video_cas.put_normalized_plate

        def _spy_put_file(*args: Any, **kwargs: Any) -> Path:
            seen_put_file_sha.append(kwargs.get("precomputed_sha256"))
            return real_put_file(*args, **kwargs)

        def _spy_put_norm(*args: Any, **kwargs: Any) -> Path:
            seen_put_norm_sha.append(kwargs.get("precomputed_sha256"))
            return real_put_norm(*args, **kwargs)

        monkeypatch.setattr(container.video_cas, "put_file", _spy_put_file)
        monkeypatch.setattr(container.video_cas, "put_normalized_plate", _spy_put_norm)

        res = await materialize_shot_manifest_plates(
            {
                "subject_id": "m4_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [
                    {
                        "id": "s_m4",
                        "duration_s": 2.0,
                        "provider_id": "higgsfield",
                        "prompt": "precomputed sha256 test",
                    }
                ],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-m4",
                output_dir=tmp_path / "out_m4",
                profile="4gb_safe",
                run_qa=True,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, content=moving_bytes)
            ),
        )
        assert seen_put_file_sha == [expected_raw_sha]
        assert len(seen_put_norm_sha) == 1
        assert isinstance(seen_put_norm_sha[0], str) and len(seen_put_norm_sha[0]) == 64
        qa_data = json.loads(Path(res["shots"][0]["qa_receipt"]).read_text(encoding="utf-8"))
        assert seen_put_norm_sha[0] == qa_data["artifact"]["sha256"]
        await c_api.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for PR47-Fix-B tests")
@pytest.mark.asyncio
async def test_pr47_fix_b_bridge_budget_reap_kf_cost_profile_relative_img_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR47-Fix-B: MAJOR #3 (run budget), #9 (I2V lease re-claim), Minors 308/1194/1291/CLI."""
    import asyncio

    from persiancraft import cli as cli_mod
    from persiancraft.providers.video_gen import plate_bridge as pb

    moving_src = gen_moving_mp4(tmp_path / "pr47b_src.mp4", duration_s=2.0)
    moving_bytes = moving_src.read_bytes()
    cdn = httpx.MockTransport(lambda _r: httpx.Response(200, content=moving_bytes))

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-pr47b-exec-0000")
    monkeypatch.setenv("FAL_KEY", "fal-pr47b-exec:secret")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-pr47b-exec-0000")

    cfg = isolated_settings(tmp_path / "pr47b_exec_ws")
    container = build_container(cfg)
    try:
        # 1. MAJOR #3: Cache miss at max_run_credits=0 rejects BEFORE ledger reservation/dispatch!
        hf_submits = [0]

        def _hf_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                hf_submits[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": f"hf-b3-{hf_submits[0]}",
                        "status_url": f"https://api.higgsfield.ai/requests/hf-b3-{hf_submits[0]}/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.higgsfield.ai/b3.mp4",
                    "actual_cost_usd": "0.10",
                },
            )

        c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_hf_handler))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_hf, allow_in_test=True)  # type: ignore[attr-defined]

        with pytest.raises(pb.RunCreditBudgetExceededError):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "b3_zero",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s0",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "must reject at 0 max_run_credits",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-b3-zero",
                    output_dir=tmp_path / "out_b3_zero",
                    run_qa=False,
                    max_run_credits=0,
                ),
            )
        assert hf_submits[0] == 0
        assert (
            container.ledger.project_spent_or_reserved("proj-b3-zero", spend_category="video_gen")
            == 0
        )
        with container.db.read_connection() as conn:
            zero_budget_rows = conn.execute(
                "SELECT COUNT(*) FROM credit_ledger WHERE project_id = ?",
                ("proj-b3-zero",),
            ).fetchone()[0]
        assert zero_budget_rows == 0

        # 1b. Concurrent beats cannot collectively exceed max_run_credits (limit allows 1, not 2)
        est_one_hf = await hf.estimate_l2(  # type: ignore[attr-defined]
            pb._build_shot_request(
                {"id": "s_c1", "duration_s": 2.0, "provider_id": "higgsfield", "prompt": "c1"},
                width=360,
                height=640,
                fps=30,
            ),
            live_estimate=False,
        )
        one_beat_only_limit = est_one_hf.estimated_credits + 1
        assert one_beat_only_limit < est_one_hf.estimated_credits * 2
        with pytest.raises(pb.RunCreditBudgetExceededError):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "b3_conc",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_c1",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "concurrent beat one",
                        },
                        {
                            "id": "s_c2",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "concurrent beat two",
                        },
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-b3-conc",
                    output_dir=tmp_path / "out_b3_conc",
                    run_qa=False,
                    poll_base_s=0.005,
                    max_run_credits=one_beat_only_limit,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn,
            )
        assert hf_submits[0] <= 1

        # 2. MAJOR #9: Keyframe path re-claims RESERVED lease AFTER prepare_submission and
        # BEFORE adapter.submit_job; reaped reservation aborts BEFORE paid I2V POST!
        ws_adapter = container.registry.get("wavespeed")
        fal_adapter = container.registry.get("fal")
        i2v_post_count = [0]

        async def _fake_kf_reap(*_a: Any, **_kw: Any) -> str:
            # Simulate reaper moving RESERVED -> UNKNOWN_OUTCOME during keyframe generation!
            with container.db.transaction(immediate=True) as conn:
                conn.execute(
                    "UPDATE credit_ledger SET status = 'UNKNOWN_OUTCOME' "
                    "WHERE project_id = 'proj-m9-reap' AND status = 'RESERVED'"
                )
            return "https://cdn.fal.media/reaped_kf.png"

        def _ws_reap_handler(_request: httpx.Request) -> httpx.Response:
            i2v_post_count[0] += 1
            raise AssertionError("Paid I2V POST MUST NOT execute after reservation was reaped")

        c_ws_reap = httpx.AsyncClient(transport=httpx.MockTransport(_ws_reap_handler))
        ws_adapter.set_http_client(c_ws_reap, allow_in_test=True)  # type: ignore[attr-defined]
        orig_gen_kf = fal_adapter.generate_keyframe
        monkeypatch.setattr(fal_adapter, "generate_keyframe", _fake_kf_reap)

        with pytest.raises(RuntimeError, match="no longer RESERVED before I2V submission"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "m9_reap",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_reap",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "hero_consistency": True,
                            "prompt": "reaped before i2v submit",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-m9-reap",
                    output_dir=tmp_path / "out_m9_reap",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn,
            )
        assert i2v_post_count[0] == 0

        # 3. Minor plate_bridge.py:1194 & R2 Review Minor (plate_bridge.py:1393-1397):
        # URL-only AND local-pricing cost_usd keyframe dicts keep reported_credits=None on
        # I2V failure while keeping settlement_usd available; only explicit actual_cost_usd /
        # reported_cost_usd populates reported_usd!
        url_est, sett_est, rep_est = pb._parse_keyframe_output(
            {"image_url": "https://cdn.fal.media/est_kf.png", "cost_usd": "0.003"},
            default_cost_usd=Decimal("0.005"),
            resolver=lambda _h: ["93.184.216.34"],
        )
        assert url_est == "https://cdn.fal.media/est_kf.png"
        assert sett_est == Decimal("0.003000")
        assert rep_est is None
        _, sett_act, rep_act = pb._parse_keyframe_output(
            {"image_url": "https://cdn.fal.media/act_kf.png", "actual_cost_usd": "0.004"},
            default_cost_usd=Decimal("0.005"),
            resolver=lambda _h: ["93.184.216.34"],
        )
        assert sett_act == Decimal("0.004000")
        assert rep_act == Decimal("0.004000")
        _, sett_rep_field, rep_field = pb._parse_keyframe_output(
            {"image_url": "https://cdn.fal.media/rep_kf.png", "reported_cost_usd": "0.006"},
            default_cost_usd=Decimal("0.005"),
            resolver=lambda _h: ["93.184.216.34"],
        )
        assert sett_rep_field == Decimal("0.006000")
        assert rep_field == Decimal("0.006000")

        async def _fake_kf_local_cost_only(*_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "provider_id": "fal",
                "model_id": "fal-ai/flux/schnell",
                "image_url": "https://cdn.fal.media/local_cost_only_kf.png",
                "cost_usd": Decimal("0.003"),
            }

        monkeypatch.setattr(fal_adapter, "generate_keyframe", _fake_kf_local_cost_only)
        c_ws_fail = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(500, text="upstream i2v error")
            )
        )
        ws_adapter.set_http_client(c_ws_fail, allow_in_test=True)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "m1194_sub",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_kf_fail",
                            "duration_s": 5.0,
                            "mode": "t2v",
                            "hero_consistency": True,
                            "prompt": "kf local cost only i2v fail",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-m1194",
                    output_dir=tmp_path / "out_m1194",
                    run_qa=False,
                    poll_base_s=0.005,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn,
            )
        with container.db.read_connection() as conn:
            row_1194 = conn.execute(
                "SELECT reservation_id, status FROM credit_ledger WHERE project_id = ?",
                ("proj-m1194",),
            ).fetchone()
            assert row_1194 is not None and row_1194["status"] == "UNKNOWN_OUTCOME"
            step_1194 = conn.execute(
                "SELECT payload_json FROM job_steps WHERE job_id = ? AND step_key = 'intent'",
                (f"vg:{row_1194['reservation_id']}",),
            ).fetchone()
            payload_1194 = json.loads(step_1194["payload_json"])
            assert payload_1194.get("reported_credits") is None
        monkeypatch.setattr(fal_adapter, "generate_keyframe", orig_gen_kf)

        # 4. Minor plate_bridge.py:308 + 1291: manifest-relative image_path resolves against
        # manifest parent from a different CWD; encode profile separates normalized CAS entries!
        manifest_dir = tmp_path / "rel_manifest_dir"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        (manifest_dir / "ref.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        (manifest_dir / "local_clip.mp4").write_bytes(moving_bytes)
        manifest_file = manifest_dir / "shot_manifest.json"
        manifest_file.write_text(
            json.dumps(
                {
                    "subject_id": "rel_img_prof",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_rel",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "image_path": "ref.png",
                            "source_video": "local_clip.mp4",
                            "prompt": "relative image and profile separation",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        other_cwd = tmp_path / "other_cwd"
        other_cwd.mkdir(parents=True, exist_ok=True)
        monkeypatch.chdir(other_cwd)

        res_4gb_1 = await materialize_shot_manifest_plates(
            manifest_file,
            container,
            PlateBridgeOptions(
                project_id="proj-prof",
                output_dir=tmp_path / "out_prof_4gb_1",
                profile="4gb_safe",
                run_qa=True,
            ),
        )
        assert res_4gb_1["shots"][0]["normalized_cas_hit"] is False
        # Same profile rerun hits normalized CAS!
        res_4gb_2 = await materialize_shot_manifest_plates(
            manifest_file,
            container,
            PlateBridgeOptions(
                project_id="proj-prof",
                output_dir=tmp_path / "out_prof_4gb_2",
                profile="4gb_safe",
                run_qa=True,
            ),
        )
        assert res_4gb_2["shots"][0]["normalized_cas_hit"] is True
        # Switched profile (6gb_studio) MUST NOT reuse 4gb_safe normalized entry!
        res_6gb = await materialize_shot_manifest_plates(
            manifest_file,
            container,
            PlateBridgeOptions(
                project_id="proj-prof",
                output_dir=tmp_path / "out_prof_6gb",
                profile="6gb_studio",
                run_qa=True,
            ),
        )
        assert res_6gb["shots"][0]["normalized_cas_hit"] is False

        # 5. Minors cli.py:606-609 & 626-627: non-finite poll flags rejected (exit 2) &
        # incomplete local_render_required shot returns exit 4 with preserved diagnostics!
        incomp_manifest = tmp_path / "incomp_manifest.json"
        incomp_manifest.write_text(
            json.dumps(
                {
                    "subject_id": "cli_incomp",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_missing_loc",
                            "duration_s": 2.0,
                            "provider_id": "blender_local",
                            "prompt": "missing local clip",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(cli_mod, "build_container", lambda _s=None: build_container(cfg))
        for bad_flags in (
            ["--poll-timeout", "inf"],
            ["--poll-base", "nan"],
        ):
            rc_bad = await asyncio.to_thread(
                cli_mod.main,
                [
                    "materialize-plates",
                    str(incomp_manifest),
                    "--project",
                    "proj-cli-bad",
                    "--output-dir",
                    str(tmp_path / "out_cli_bad"),
                    *bad_flags,
                ],
            )
            assert rc_bad == 2
        capsys.readouterr()
        rc_incomp = await asyncio.to_thread(
            cli_mod.main,
            [
                "materialize-plates",
                str(incomp_manifest),
                "--project",
                "proj-cli-incomp",
                "--output-dir",
                str(tmp_path / "out_cli_incomp"),
                "--no-qa",
            ],
        )
        assert rc_incomp == 4
        cli_out = json.loads(capsys.readouterr().out)
        assert cli_out["ok"] is False
        assert cli_out["shots"][0]["status"] == "local_render_required"
        assert cli_out["shots"][0]["plate_mp4"] is None

        # 5. R2 MAJOR #8: $0-reported Higgsfield cloud job sets cloud_generated=True on BOTH
        # first generation (credits_spent==0) AND subsequent CAS reuse!
        def _hf_zero_cost_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-zero-cost-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-zero-cost-1/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.higgsfield.ai/zero_cost.mp4",
                    "actual_cost_usd": "0",
                },
            )

        c_hf_zero = httpx.AsyncClient(transport=httpx.MockTransport(_hf_zero_cost_handler))
        hf.set_http_client(c_hf_zero, allow_in_test=True)  # type: ignore[attr-defined]
        zero_manifest = {
            "subject_id": "r2_m8_zero",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_zero",
                    "duration_s": 2.0,
                    "provider_id": "higgsfield",
                    "prompt": "zero reported cost cloud provenance test",
                }
            ],
        }
        res_zero_1 = await materialize_shot_manifest_plates(
            zero_manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-r2-m8-zero",
                output_dir=tmp_path / "out_r2_m8_1",
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert res_zero_1["shots"][0]["credits_spent"] == 0
        assert res_zero_1["shots"][0]["cas_hit"] is False
        assert res_zero_1["shots"][0]["cloud_generated"] is True
        res_zero_2 = await materialize_shot_manifest_plates(
            zero_manifest,
            container,
            PlateBridgeOptions(
                project_id="proj-r2-m8-zero-2",
                output_dir=tmp_path / "out_r2_m8_2",
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert res_zero_2["shots"][0]["credits_spent"] == 0
        assert res_zero_2["shots"][0]["cas_hit"] is True
        assert res_zero_2["shots"][0]["cloud_generated"] is True

        await c_hf_zero.aclose()
        await c_hf.aclose()
        await c_ws_reap.aclose()
        await c_ws_fail.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for R3 exec tests")
@pytest.mark.asyncio
async def test_pr47_r3_major6_serialized_paid_overage_enforces_max_run_credits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 MAJOR #6: Budget=2, 2 beats est=1, beat A settles at 2 -> beat B blocked pre-submit."""
    from decimal import Decimal

    from persiancraft.providers.video_gen import plate_bridge as pb
    from persiancraft.providers.video_gen.models import CostEstimate

    moving_src = gen_moving_mp4(tmp_path / "r3_m6_clip.mp4", duration_s=2.0)
    moving_bytes = moving_src.read_bytes()
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-r3-m6-key-0000")
    cfg = isolated_settings(tmp_path / "r3_m6_ws")
    container = build_container(cfg)
    try:
        hf_submits = [0]

        def _hf_overage_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                hf_submits[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": f"hf-r3-m6-{hf_submits[0]}",
                        "status_url": (
                            f"https://api.higgsfield.ai/requests/hf-r3-m6-{hf_submits[0]}/status"
                        ),
                    },
                )
            # Settle at $0.0003 -> 2 canonical credits (overage above 1-credit estimate!)
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": f"https://cdn.higgsfield.ai/r3_m6_{hf_submits[0]}.mp4",
                    "actual_cost_usd": "0.0003",
                },
            )

        c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_hf_overage_handler))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_hf, allow_in_test=True)  # type: ignore[attr-defined]
        cdn = httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=moving_bytes, headers={"content-type": "video/mp4"}
            )
        )

        # Both beats estimate 1 credit each against max_run_credits=2!
        async def _est_one_credit(req: Any, **_kw: Any) -> CostEstimate:
            return CostEstimate(
                provider_id="higgsfield",
                model_id=req.model_id or "higgsfield-dop-standard",
                billing_mode="paid_cloud",
                estimated_usd=Decimal("0.00015"),
                estimated_credits=1,
                source="rate_card",
            )

        monkeypatch.setattr(hf, "estimate_l2", _est_one_credit)

        with pytest.raises(pb.RunCreditBudgetExceededError) as exc_info:
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "r3_m6_overage",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "beat_a",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "r3 m6 overage beat alpha",
                        },
                        {
                            "id": "beat_b",
                            "duration_s": 2.0,
                            "provider_id": "higgsfield",
                            "prompt": "r3 m6 overage beat beta",
                        },
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-r3-m6",
                    output_dir=tmp_path / "out_r3_m6",
                    profile="4gb_safe",
                    run_qa=False,
                    poll_base_s=0.005,
                    max_run_credits=2,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn,
            )

        # Beat A settled at 2 -> Beat B was blocked BEFORE dispatch/reservation!
        assert hf_submits[0] == 1
        committed_total = container.ledger.project_spent_or_reserved(
            "proj-r3-m6", spend_category="video_gen"
        )
        assert committed_total == 2
        assert getattr(exc_info.value, "video_credits_spent", 0) == 2
        assert exc_info.value.details.get("video_credits_spent") == 2

        await c_hf.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_plate_bridge_pre_dispatch_failures_unconfigured_claim_race_and_cancel_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-dispatch prepare/unconfigured release credits; claim race aborts; cancel->UNKNOWN."""
    # 1. Unconfigured explicit Fal shot releases credits cleanly (NOT UNKNOWN_OUTCOME)
    for var in ("FAL_KEY", "PERSIANCRAFT_FAL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    cont_unconf = build_container(isolated_settings(tmp_path / "fal_unconf"))
    try:
        with pytest.raises(RuntimeError, match="not configured"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "fal_no_key",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s1",
                            "duration_s": 5.0,
                            "provider_id": "fal",
                            "prompt": "explicit fal no key",
                        }
                    ],
                },
                cont_unconf,
                PlateBridgeOptions(
                    project_id="proj-fal-unconf",
                    output_dir=tmp_path / "out_fal_unconf",
                    run_qa=False,
                ),
            )
        with cont_unconf.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-fal-unconf",),
            ).fetchall()
        assert len(rows) == 1 and rows[0]["status"] == "RELEASED"
    finally:
        await cont_unconf.aclose()

    # 2. prepare_submission error releases credits; reservation lost during prep aborts pre-POST;
    #    Higgsfield "canceled" without billing evidence marks UNKNOWN_OUTCOME.
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-ws-prep-0000")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf_id:hf_sec")
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_sec")
    container = build_container(isolated_settings(tmp_path / "pre_disp"))
    try:
        ws = container.registry.get("wavespeed")
        assert isinstance(ws, WavespeedVideoProvider)
        prep_attempts = [0]
        job_posts = [0]

        async def _fail_prepare(req: VideoGenRequest) -> VideoGenRequest:
            prep_attempts[0] += 1
            raise RuntimeError("pre-dispatch media upload service down")

        def _never_post(_request: httpx.Request) -> httpx.Response:
            job_posts[0] += 1
            return httpx.Response(200, json={"data": {"id": "should-never-happen"}})

        c_up = httpx.AsyncClient(transport=httpx.MockTransport(_never_post))
        ws.set_http_client(c_up, allow_in_test=True)
        monkeypatch.setattr(ws, "prepare_submission", _fail_prepare)
        try:
            with pytest.raises(RuntimeError, match="upload"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "up_err",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_up",
                                "duration_s": 5.0,
                                "mode": "t2v",
                                "provider_id": "wavespeed",
                                "prompt": "upload fail test",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-up-err",
                        output_dir=tmp_path / "out_up_err",
                        run_qa=False,
                    ),
                )
            assert prep_attempts[0] == 1 and job_posts[0] == 0
            with container.db.read_connection() as conn:
                rows = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?", ("proj-up-err",)
                ).fetchall()
            assert len(rows) == 1 and rows[0]["status"] == "RELEASED"
        finally:
            await c_up.aclose()

        # Reservation revoked during prepare_submission aborts before submit_job (0 POSTs)
        fal = container.registry.get("fal")
        assert isinstance(fal, FalVideoProvider)
        fal_posts = [0]
        c_fal_race = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r: (
                    fal_posts.__setitem__(0, fal_posts[0] + 1)
                    or httpx.Response(202, json={"request_id": "should-never-post"})
                )
            )
        )
        fal.set_http_client(c_fal_race, allow_in_test=True)
        orig_prep = fal.prepare_submission

        async def _prep_loses_res(req: VideoGenRequest) -> VideoGenRequest:
            res = await orig_prep(req)
            with container.db.read_connection() as conn:
                rid = conn.execute(
                    "SELECT reservation_id FROM credit_ledger WHERE project_id = ?",
                    ("proj-claim-race",),
                ).fetchone()["reservation_id"]
            container.ledger.mark_unknown_outcome(rid, reason="reaped_during_prep")
            return res

        monkeypatch.setattr(fal, "prepare_submission", _prep_loses_res)
        try:
            with pytest.raises(RuntimeError, match="no longer RESERVED"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "claim_race",
                        "fps": 30,
                        "resolution": [1080, 1920],
                        "shots": [
                            {
                                "id": "s_race",
                                "duration_s": 5.0,
                                "provider_id": "fal",
                                "prompt": "race claim",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-claim-race",
                        output_dir=tmp_path / "out_claim_race",
                        run_qa=False,
                    ),
                )
            assert fal_posts[0] == 0
        finally:
            monkeypatch.setattr(fal, "prepare_submission", orig_prep)
            await c_fal_race.aclose()

        # Higgsfield "canceled" without billing evidence marks UNKNOWN_OUTCOME
        hf = container.registry.get("higgsfield")
        assert isinstance(hf, HiggsfieldVideoProvider)
        c_hf_can = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda r: httpx.Response(
                    201,
                    json={
                        "request_id": "hf-can-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-can-1/status",
                    },
                )
                if r.method == "POST"
                else httpx.Response(200, json={"status": "canceled"})
            )
        )
        hf.set_http_client(c_hf_can, allow_in_test=True)
        try:
            with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "hf_can",
                        "fps": 30,
                        "resolution": [1080, 1920],
                        "shots": [
                            {
                                "id": "s_can",
                                "duration_s": 5.0,
                                "provider_id": "higgsfield",
                                "prompt": "canceled job",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-hf-can",
                        output_dir=tmp_path / "out_hf_can",
                        run_qa=False,
                        poll_base_s=0.005,
                    ),
                )
            with container.db.read_connection() as conn:
                st_can = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?", ("proj-hf-can",)
                ).fetchone()["status"]
            assert st_can == "UNKNOWN_OUTCOME"
        finally:
            await c_hf_can.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_poll_until_terminal_exec_deadline_mid_poll_cancel_and_permanent_401(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_poll_until_terminal enforces execution_deadline_s (loop + mid-poll) & fails fast on 401."""
    assert pb._is_transient_poll_error(RuntimeError("HTTP 405 Method Not Allowed")) is False
    assert pb._is_transient_poll_error(RuntimeError("HTTP 503 Service Unavailable")) is True

    monkeypatch.setenv("FAL_KEY", "fal_id:fal_sec")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_key_dl")
    cfg = isolated_settings(tmp_path / "poll_dl")
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/ep-dl"}
    )
    container = build_container(cfg)
    try:
        # 1. Permanent HTTP 401 fails fast on 1st call without retrying
        poll_401_calls = [0]

        def _401_poll(_r: httpx.Request) -> httpx.Response:
            poll_401_calls[0] += 1
            return httpx.Response(401)

        c_401 = httpx.AsyncClient(transport=httpx.MockTransport(_401_poll))
        try:
            fal_401 = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_401)
            res_401 = container.ledger.reserve_with_intent("proj-401", "b" * 64, "fal", "m1", 100)
            with pytest.raises(RuntimeError, match="HTTP 401"):
                await _poll_until_terminal(
                    fal_401,
                    SubmittedJob(
                        provider_id="fal",
                        remote_job_id="f-401",
                        poll_cursor={
                            "status_url": (
                                "https://queue.fal.run/fal-ai/kling-video/requests/f-401/status"
                            )
                        },
                    ),
                    container=container,
                    reservation_id=res_401,
                    poll_timeout_s=5.0,
                    poll_base_s=0.01,
                    heartbeat_interval_s=10.0,
                )
            assert poll_401_calls[0] == 1
        finally:
            await c_401.aclose()

        # 2. execution_deadline_s exceeded between polls cancels remote job
        cancelled_jobs: list[str] = []

        def _exec_hang_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/cancel/rp-exec-hang"):
                cancelled_jobs.append("rp-exec-hang")
                return httpx.Response(200, json={"status": "CANCELLED"})
            return httpx.Response(200, json={"status": "IN_PROGRESS"})

        c_exec = httpx.AsyncClient(transport=httpx.MockTransport(_exec_hang_handler))
        try:
            rp_exec = RunpodComfyVideoProvider(rp_cfg, cfg, http_client=c_exec)
            res_id = container.ledger.reserve_with_intent(
                "proj-exec-dl", "a" * 64, "runpod_comfy", "comfyui-wan22-l40s", 100
            )
            with pytest.raises(TimeoutError, match="execution_deadline_s"):
                await _poll_until_terminal(
                    rp_exec,
                    SubmittedJob(
                        provider_id="runpod_comfy",
                        remote_job_id="rp-exec-hang",
                        poll_cursor={
                            "status_url": "https://api.runpod.ai/v2/ep-dl/status/rp-exec-hang",
                            "cancel_url": "https://api.runpod.ai/v2/ep-dl/cancel/rp-exec-hang",
                            "execution_deadline_s": 0.04,
                        },
                    ),
                    container=container,
                    reservation_id=res_id,
                    poll_timeout_s=5.0,
                    poll_base_s=0.01,
                    heartbeat_interval_s=10.0,
                )
            assert cancelled_jobs == ["rp-exec-hang"]
        finally:
            await c_exec.aclose()

        # 3. execution_deadline_s applied mid-flight to a slow poll_job call cancels it & remote
        cancelled_late: list[str] = []
        poll_step = [0]
        second_poll_started = [False]
        second_poll_cancelled = [False]

        class _LatePollTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                if request.url.path.endswith("/cancel/late-1"):
                    cancelled_late.append("late-1")
                    return httpx.Response(200, json={"status": "CANCELLED"})
                poll_step[0] += 1
                if poll_step[0] == 1:
                    return httpx.Response(200, json={"status": "IN_PROGRESS"})
                second_poll_started[0] = True
                try:
                    await asyncio.sleep(0.25)
                except asyncio.CancelledError:
                    second_poll_cancelled[0] = True
                    raise
                return httpx.Response(
                    200, json={"status": "COMPLETED", "output": {"video_url": "https://cdn/v.mp4"}}
                )

        c_late = httpx.AsyncClient(transport=_LatePollTransport())
        try:
            rp_late = RunpodComfyVideoProvider(rp_cfg, cfg, http_client=c_late)
            res_late = container.ledger.reserve_with_intent(
                "proj-late-dl", "c" * 64, "runpod_comfy", "comfyui-wan22-l40s", 100
            )
            t0 = time.monotonic()
            with pytest.raises(TimeoutError, match="execution_deadline_s"):
                await _poll_until_terminal(
                    rp_late,
                    SubmittedJob(
                        provider_id="runpod_comfy",
                        remote_job_id="late-1",
                        poll_cursor={
                            "status_url": "https://api.runpod.ai/v2/ep-dl/status/late-1",
                            "cancel_url": "https://api.runpod.ai/v2/ep-dl/cancel/late-1",
                            "execution_deadline_s": 0.05,
                        },
                    ),
                    container=container,
                    reservation_id=res_late,
                    poll_timeout_s=5.0,
                    poll_base_s=0.005,
                    heartbeat_interval_s=10.0,
                )
            assert (time.monotonic() - t0) < 0.22
            assert second_poll_started[0] is True and second_poll_cancelled[0] is True
            assert cancelled_late == ["late-1"]
        finally:
            await c_late.aclose()
    finally:
        await container.aclose()
