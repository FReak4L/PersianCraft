"""plate_bridge execution: cloud/CAS/disclosure e2e, manifest errors, and fail-closed paths."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.core.security import SecurityViolationError
from persiancraft.pipeline.media_qa import verify_receipt
from persiancraft.providers.render.plate_mux import (
    validate_shot_manifest,
    write_anchors_envelope,
)
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    materialize_shot_manifest_plates,
)

from ._helpers import FFMPEG, FFPROBE, gen_moving_mp4, isolated_settings


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_plate_bridge_end_to_end_cloud_cas_disclosure_and_local_bypass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moving_src = gen_moving_mp4(tmp_path / "moving_raw.mp4", duration_s=2.0, with_audio=True)
    moving_bytes = moving_src.read_bytes()

    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-bridge-" + "00000000")
    cfg = isolated_settings(tmp_path)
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
    #    failed with confirmed $0 -> RELEASED, and poll timeout -> UNKNOWN_OUTCOME
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-err-" + "00000000")
    cfg = isolated_settings(tmp_path / "pb_err")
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
        with pytest.raises(RuntimeError, match="ended with status 'failed'.*UNKNOWN_OUTCOME"):
            await materialize_shot_manifest_plates(manifest_file, container, opts)
        # Local image was uploaded via /v1/media/upload and derived seed was forwarded
        assert uploaded_count[0] == 1
        assert len(seen_submit_payloads) == 1
        assert seen_submit_payloads[0]["image_refs"] == ["https://cdn.jenca.ai/uploads/ref1.png"]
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
                lambda r: httpx.Response(202, json={"job_id": "jc-fail-zero-1"})
                if r.method == "POST"
                else httpx.Response(
                    200,
                    json={"status": "failed", "actual_cost_usd": "0", "error": "oom"},
                )
            )
        )
        jenca.set_http_client(c_fail_zero, allow_in_test=True)  # type: ignore[attr-defined]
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
                            "provider_id": "jenca",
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
    cfg = isolated_settings(tmp_path / "dlfail")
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
