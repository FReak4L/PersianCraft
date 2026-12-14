"""plate_bridge recovery: pre-routing staging, cancel cleanup, fence, and QA rollback."""

from __future__ import annotations

import asyncio
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.providers.video_gen import plate_bridge as pb
from persiancraft.providers.video_gen.guard import VideoDownloadError
from persiancraft.providers.video_gen.models import VideoProviderModelPricing
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    _acquire_download_slot_with_heartbeat,
    materialize_shot_manifest_plates,
)
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.resilience import VideoGenBulkheads

from ._helpers import FFMPEG, FFPROBE, SlowChunkStream, gen_moving_mp4, isolated_settings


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

    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-higgs-r3-" + "00000000")
    moving_src = gen_moving_mp4(tmp_path / "r3_moving.mp4", duration_s=2.0)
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

    settings = isolated_settings(tmp_path / "r3_pb_ws")
    container = build_container(settings)
    try:
        higgs = container.registry.get("higgsfield")
        assert higgs is not None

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
            if request.method == "POST" and "/higgsfield-dop-standard" in request.url.path:
                body = json.loads(request.content.decode("utf-8"))
                submits.append(str(body.get("prompt")))
                idx = len(submits)
                return httpx.Response(
                    201,
                    json={
                        "request_id": f"hf-slot-{idx}",
                        "status_url": f"https://api.higgsfield.ai/requests/hf-slot-{idx}/status",
                    },
                )
            return httpx.Response(
                200,
                json={"status": "completed", "video_url": "https://cdn.higgsfield.ai/slot.mp4"},
            )

        c_slots = httpx.AsyncClient(transport=httpx.MockTransport(_recov_slots_handler))
        higgs.set_http_client(c_slots, allow_in_test=True)  # type: ignore[attr-defined]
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
            "provider_id": "higgsfield",
            "is_hook": False,
            "prompt": "shot A settled clip",
        }
        shot_b = {
            "id": "shot_b",
            "duration_s": 2.0,
            "provider_id": "higgsfield",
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

        shot_b_req = pb._build_shot_request(shot_b, width=360, height=640, fps=30)
        assert shot_b_req.width == 360 and shot_b_req.height == 640
        assert shot_b_req.aspect_ratio == "360:640"
        shot_b_model = higgs._resolve_model_id(shot_b_req)  # type: ignore[attr-defined]
        shot_b_key, _ = _cvck(
            provider="higgsfield",
            model_id=shot_b_model,
            req=shot_b_req,
        )
        unsettled_res = container.ledger.reserve_with_intent(
            "proj-slot", "c" * 64, "higgsfield", shot_b_model, 100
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
        assert by_id["shot_b"]["cas_key"] == shot_b_key
        assert by_id["shot_a"]["cas_hit"] is True
        assert by_id["shot_a"]["provider_id"] == "higgsfield"
        assert by_id["shot_b"]["cas_hit"] is False
        assert by_id["shot_b"]["provider_id"] == "higgsfield"
        assert len(submits) == 2  # 1 for A (first run) + 1 for B (retry); zero duplicate for A!
        assert unsettled_file.is_file()  # unsettled clip stayed staged & was NOT promoted
        assert container.ledger.is_confirmed_committed(unsettled_res) is False
        await c_slots.aclose()

        # 3. Cancelled reserve_with_intent hands release to retained task (survives double-cancel)
        res_started = threading.Event()
        res_release_gate = threading.Event()
        cleanup_entered = asyncio.Event()
        cleanup_done = asyncio.Event()
        real_reserve = container.ledger.reserve_with_intent
        real_cleanup = pb._cleanup_cancelled_reservation
        created_res_ids: list[str] = []

        def _blocking_reserve(*args: Any, **kwargs: Any) -> str:
            res_started.set()
            res_release_gate.wait(timeout=5.0)
            rid = real_reserve(*args, **kwargs)
            created_res_ids.append(rid)
            return rid

        async def _spy_cleanup(*args: Any, **kwargs: Any) -> None:
            cleanup_entered.set()
            try:
                await real_cleanup(*args, **kwargs)
            finally:
                cleanup_done.set()

        monkeypatch.setattr(container.ledger, "reserve_with_intent", _blocking_reserve)
        monkeypatch.setattr(pb, "_cleanup_cancelled_reservation", _spy_cleanup)
        try:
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
                                "provider_id": "higgsfield",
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
            await asyncio.wait_for(cleanup_entered.wait(), timeout=5.0)
            if not task_res.done():
                task_res.cancel()  # second cancel after cancellation handling started
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task_res, timeout=2.0)
            # Caller exited without waiting for the blocked reserve worker
            assert not res_release_gate.is_set()
            assert len(created_res_ids) == 0
            res_release_gate.set()
            await asyncio.wait_for(cleanup_done.wait(), timeout=5.0)
            if pb._RETAINED_CLEANUP_TASKS:
                await asyncio.gather(*list(pb._RETAINED_CLEANUP_TASKS))
        finally:
            res_release_gate.set()
            monkeypatch.setattr(pb, "_cleanup_cancelled_reservation", real_cleanup)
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
                    or httpx.Response(201, json={"request_id": "should-not-run"})
                )
            )
        )
        higgs.set_http_client(c_fence, allow_in_test=True)  # type: ignore[attr-defined]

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
                            "provider_id": "higgsfield",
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
            if request.method == "POST" and "/higgsfield-dop-standard" in request.url.path:
                commit_submits[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-cc-1",
                        "status_url": "https://api.higgsfield.ai/requests/hf-cc-1/status",
                    },
                )
            return httpx.Response(
                200,
                json={"status": "completed", "video_url": "https://cdn.higgsfield.ai/cc.mp4"},
            )

        c_cc = httpx.AsyncClient(transport=httpx.MockTransport(_commit_cancel_handler))
        higgs.set_http_client(c_cc, allow_in_test=True)  # type: ignore[attr-defined]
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
                    "provider_id": "higgsfield",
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
        norm_written = threading.Event()
        real_norm = pb.normalize_video_plate

        def _slow_norm(src_p: Path, dst_p: Path, **kwargs: Any) -> Path:
            norm_started.set()
            norm_gate.wait(timeout=5.0)
            dst_p.write_bytes(moving_bytes)
            norm_written.set()
            return dst_p

        monkeypatch.setattr(pb, "normalize_video_plate", _slow_norm)
        out_norm_cancel = tmp_path / "out_norm_cancel"
        try:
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
                await asyncio.wait_for(task_norm, timeout=1.0)
            assert not norm_written.is_set()
            pending_norm_cleanup = list(pb._RETAINED_CLEANUP_TASKS)
            norm_gate.set()
            assert await asyncio.to_thread(norm_written.wait, 5.0)
            if pending_norm_cleanup:
                await asyncio.gather(*pending_norm_cleanup)
            if pb._RETAINED_CLEANUP_TASKS:
                await asyncio.gather(*list(pb._RETAINED_CLEANUP_TASKS))
        finally:
            norm_gate.set()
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


@pytest.mark.asyncio
async def test_v7_wave4_b1_taskgroup_child_cancel_no_deadlock_and_no_silent_drop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B1: Child CancelledError in TaskGroup must NEVER deadlock duplicates or drop beats."""
    import asyncio

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-b1-cancel-key-0000")
    cfg = isolated_settings(tmp_path / "b1_ws")
    container = build_container(cfg)
    try:
        # 1. Single paid beat raising child-only CancelledError during poll_job:
        #    MUST raise RuntimeError (NOT return {"shots": []}) AND mark UNKNOWN_OUTCOME!
        ws = container.registry.get("wavespeed")
        submits_single = [0]

        def _single_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and "/api/v3/" in request.url.path:
                submits_single[0] += 1
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "id": f"ws-b1-single-{submits_single[0]}",
                            "urls": {
                                "get": (
                                    "https://api.wavespeed.ai/api/v3/predictions/"
                                    f"ws-b1-single-{submits_single[0]}/result"
                                )
                            },
                        }
                    },
                )
            return httpx.Response(404)

        c_single = httpx.AsyncClient(transport=httpx.MockTransport(_single_handler))
        ws.set_http_client(c_single, allow_in_test=True)  # type: ignore[attr-defined]
        real_poll_job = ws.poll_job  # type: ignore[attr-defined]

        async def _raise_child_cancel(_job: Any) -> Any:
            raise asyncio.CancelledError("injected unexpected child cancel")

        monkeypatch.setattr(ws, "poll_job", _raise_child_cancel)
        with pytest.raises(RuntimeError, match="cancelled|incomplete"):
            await asyncio.wait_for(
                materialize_shot_manifest_plates(
                    {
                        "subject_id": "b1_single",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_child_cancel",
                                "duration_s": 5.0,
                                "provider_id": "wavespeed",
                                "prompt": "child cancel must not drop",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-b1-single",
                        output_dir=tmp_path / "out_b1_single",
                        run_qa=False,
                        poll_base_s=0.005,
                    ),
                ),
                timeout=5.0,
            )
        assert submits_single[0] == 1
        with container.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-b1-single",),
            ).fetchall()
        assert len(rows) == 1 and rows[0]["status"] == "UNKNOWN_OUTCOME"

        # 2. Primary beat + duplicate sibling sharing cas_key:
        #    Primary child-only CancelledError MUST wake duplicate (no hang/deadlock!),
        #    abort with error, and NEVER let duplicate issue a second paid submit!
        submits_dup = [0]

        def _dup_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and "/api/v3/" in request.url.path:
                submits_dup[0] += 1
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "id": f"ws-b1-dup-{submits_dup[0]}",
                            "urls": {
                                "get": (
                                    "https://api.wavespeed.ai/api/v3/predictions/"
                                    f"ws-b1-dup-{submits_dup[0]}/result"
                                )
                            },
                        }
                    },
                )
            return httpx.Response(404)

        c_dup = httpx.AsyncClient(transport=httpx.MockTransport(_dup_handler))
        ws.set_http_client(c_dup, allow_in_test=True)  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="cancelled|aborted|incomplete"):
            await asyncio.wait_for(
                materialize_shot_manifest_plates(
                    {
                        "subject_id": "b1_dup",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_primary",
                                "duration_s": 5.0,
                                "is_hook": True,
                                "provider_id": "wavespeed",
                                "prompt": "shared duplicate prompt b1",
                            },
                            {
                                "id": "s_sibling",
                                "duration_s": 5.0,
                                "provider_id": "wavespeed",
                                "prompt": "shared duplicate prompt b1",
                            },
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-b1-dup",
                        output_dir=tmp_path / "out_b1_dup",
                        run_qa=False,
                        poll_base_s=0.005,
                    ),
                ),
                timeout=5.0,
            )
        assert submits_dup[0] == 1  # Duplicate sibling MUST NOT submit a second paid job!
        monkeypatch.setattr(ws, "poll_job", real_poll_job)
        await c_single.aclose()
        await c_dup.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for M5 test")
@pytest.mark.asyncio
async def test_v7_wave4_m5_pre_recover_staged_clips_auto_routing_and_keyframe_i2v(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M5: Pre-routing staging recovery works for provider_id='auto' and Keyframe->I2V mode."""
    moving_src = gen_moving_mp4(tmp_path / "m5_moving.mp4", duration_s=5.0)
    moving_bytes = moving_src.read_bytes()

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-test-key")
    monkeypatch.setenv("FAL_KEY", "fal-test-key")
    cfg = isolated_settings(tmp_path / "m5_ws")
    container = build_container(cfg)
    try:
        assert container.video_providers_catalog is not None
        one_slot_cat = container.video_providers_catalog.model_copy(
            update={
                "routing_policy": container.video_providers_catalog.routing_policy.model_copy(
                    update={"max_ai_beats_per_project": 1}
                )
            }
        )
        monkeypatch.setattr(container, "video_providers_catalog", one_slot_cat)

        kf_calls: list[str] = []
        ws_calls: list[str] = []

        def _fal_handler(request: httpx.Request) -> httpx.Response:
            if "flux/schnell" in request.url.path and request.method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                kf_calls.append(str(body.get("prompt")))
                return httpx.Response(
                    200,
                    json={"images": [{"url": "https://cdn.fal.media/m5_kf.png"}]},
                )
            return httpx.Response(404)

        def _ws_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and "/api/v3/" in request.url.path:
                body = json.loads(request.content.decode("utf-8"))
                ws_calls.append(str(body.get("prompt")))
                idx = len(ws_calls)
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "id": f"ws-m5-{idx}",
                            "urls": {
                                "get": (
                                    f"https://api.wavespeed.ai/api/v3/predictions/ws-m5-{idx}/result"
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
                            "outputs": ["https://cdn.wavespeed.ai/m5_clip.mp4"],
                            "cost_usd": "0.10",
                        }
                    },
                )
            return httpx.Response(404)

        c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_handler))
        c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_handler))
        fal = container.registry.get("fal")
        ws = container.registry.get("wavespeed")
        fal.set_http_client(c_fal, allow_in_test=True)  # type: ignore[attr-defined]
        ws.set_http_client(c_ws, allow_in_test=True)  # type: ignore[attr-defined]

        real_put = container.video_cas.put_file
        fail_once = [True]

        def _fail_first_put(*args: Any, **kwargs: Any) -> Path:
            if fail_once[0]:
                fail_once[0] = False
                raise OSError("temporary CAS outage during auto keyframe-i2v")
            return real_put(*args, **kwargs)

        monkeypatch.setattr(container.video_cas, "put_file", _fail_first_put)
        cdn_ok = httpx.MockTransport(lambda _r: httpx.Response(200, content=moving_bytes))
        out_m5 = tmp_path / "out_m5"

        shot_a = {
            "id": "shot_a_auto_kf",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "auto",
            "hero_consistency": True,
            "is_hook": False,
            "prompt": "auto keyframe i2v turbine cutaway",
        }
        shot_b = {
            "id": "shot_b_auto_hook",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "auto",
            "is_hook": True,
            "prompt": "auto hook priority jet intake",
        }

        with pytest.raises(OSError, match="temporary CAS outage"):
            await materialize_shot_manifest_plates(
                {"subject_id": "m5_sub", "fps": 30, "resolution": [360, 640], "shots": [shot_a]},
                container,
                PlateBridgeOptions(
                    project_id="proj-m5", output_dir=out_m5, run_qa=False, poll_base_s=0.005
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn_ok,
            )

        # Retry with higher-priority hook shot_b + previously settled shot_a under 1-slot cap!
        res_retry = await materialize_shot_manifest_plates(
            {
                "subject_id": "m5_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot_a, shot_b],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-m5", output_dir=out_m5, run_qa=False, poll_base_s=0.005
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_ok,
        )
        by_id = {s["shot_id"]: s for s in res_retry["shots"]}
        assert by_id["shot_a_auto_kf"]["cas_hit"] is True
        assert by_id["shot_a_auto_kf"]["provider_id"] == "wavespeed"
        assert by_id["shot_a_auto_kf"]["credits_spent"] == 0
        assert by_id["shot_b_auto_hook"]["cas_hit"] is False
        assert by_id["shot_b_auto_hook"]["provider_id"] == "wavespeed"
        assert len(kf_calls) == 1  # zero duplicate keyframe calls for shot_a!
        assert len(ws_calls) == 2  # 1 for shot_a (run 1) + 1 for shot_b (run 2)!
        await c_fal.aclose()
        await c_ws.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for PR47-Fix-B tests")
@pytest.mark.asyncio
async def test_pr47_fix_b_wave3_v2_staged_clip_recovery_zero_submits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR47-Fix-B MAJOR #4: Wave 3 v2 committed staged clip recovers into Wave 4 CAS at 0 spend."""
    from persiancraft.providers.video_gen import plate_bridge as pb
    from persiancraft.providers.video_gen.cas import (
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v2,
    )

    moving_src = gen_moving_mp4(tmp_path / "w3_staged.mp4", duration_s=5.0)
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-w3rec-" + "00000000")
    cfg = isolated_settings(tmp_path / "w3_staged_ws")
    container = build_container(cfg)
    try:
        submits = [0]

        def _forbid_hf(_request: httpx.Request) -> httpx.Response:
            submits[0] += 1
            raise AssertionError("Must recover Wave 3 staged clip without paid regeneration")

        c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_forbid_hf))
        hf = container.registry.get("higgsfield")
        hf.set_http_client(c_hf, allow_in_test=True)  # type: ignore[attr-defined]

        shot = {
            "id": "s_w3",
            "duration_s": 5.0,
            "provider_id": "higgsfield",
            "prompt": "wave3 committed staged clip recovery",
        }
        req = pb._build_shot_request(shot, width=360, height=640, fps=30)
        w3_key, _ = compute_legacy_video_cas_key_v2(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req,
        )
        res_id = container.ledger.reserve_with_intent(
            "proj-w3-rec", w3_key, "higgsfield", "higgsfield-dop-standard", 10
        )
        container.ledger.commit_reserved(res_id, 10)

        out_dir = tmp_path / "out_w3_rec"
        staging_dir = out_dir / ".videogen_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_mp4 = staging_dir / f"{w3_key}.tok123.mp4"
        staged_mp4.write_bytes(moving_src.read_bytes())
        pb._write_staged_sidecar_atomic(
            staging_dir / f"{w3_key}.tok123.meta.json",
            {
                "cas_key_version": 2,
                "beat_id": "s_w3",
                "provider": "higgsfield",
                "model_id": "higgsfield-dop-standard",
                "billing_mode": "paid_cloud",
                "reservation_id": res_id,
                **build_video_cas_input_fingerprint(req),
            },
        )

        res = await materialize_shot_manifest_plates(
            {
                "subject_id": "w3_rec_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-w3-rec",
                output_dir=out_dir,
                profile="4gb_safe",
                run_qa=False,
            ),
        )
        assert submits[0] == 0
        assert res["shots"][0]["cas_hit"] is True
        assert res["shots"][0]["credits_spent"] == 0
        assert Path(res["shots"][0]["plate_mp4"]).is_file()
        assert container.video_cas.lookup(res["shots"][0]["cas_key"]) is not None

        # R2 MAJOR #11: A 4.0s Wave 3 staged clip MUST NOT recover into a 5.0s billed-duration key!
        shot_4s = {
            "id": "s_w3_4s",
            "duration_s": 4.0,
            "provider_id": "higgsfield",
            "prompt": "wave3 4s staged must not satisfy 5s bucket",
        }
        req_4s = pb._build_shot_request(shot_4s, width=360, height=640, fps=30)
        w3_4s_key, _ = compute_legacy_video_cas_key_v2(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_4s,
        )
        res_4s_id = container.ledger.reserve_with_intent(
            "proj-w3-4s-no-rec", w3_4s_key, "higgsfield", "higgsfield-dop-standard", 10
        )
        container.ledger.commit_reserved(res_4s_id, 10)
        out_dir_4s = tmp_path / "out_w3_4s"
        staging_4s = out_dir_4s / ".videogen_staging"
        staging_4s.mkdir(parents=True, exist_ok=True)
        (staging_4s / f"{w3_4s_key}.tok4s.mp4").write_bytes(moving_src.read_bytes())
        pb._write_staged_sidecar_atomic(
            staging_4s / f"{w3_4s_key}.tok4s.meta.json",
            {
                "cas_key_version": 2,
                "beat_id": "s_w3_4s",
                "provider": "higgsfield",
                "model_id": "higgsfield-dop-standard",
                "billing_mode": "paid_cloud",
                "reservation_id": res_4s_id,
                **build_video_cas_input_fingerprint(req_4s),
            },
        )
        from persiancraft.providers.video_gen.cas import compute_video_cas_key

        w4_5s_key, _ = compute_video_cas_key(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_4s,
            billed_duration_sec=5.0,
        )
        assert (
            pb._check_recoverable_staged_clip_status(
                staging_dir=staging_4s,
                cas_key=w4_5s_key,
                container=container,
                legacy_v2_key=w3_4s_key,
                expected_v2_inputs=build_video_cas_input_fingerprint(req_4s),
                expected_billed_duration_sec=5.0,
                legacy_v2_duration_sec=4.0,
            )
            == "miss"
        )
        hf_4s_submits = [0]

        def _hf_4s_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                hf_4s_submits[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": "hf-4s-fresh",
                        "status_url": "https://api.higgsfield.ai/requests/hf-4s-fresh/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": "https://cdn.higgsfield.ai/fresh_5s.mp4",
                    "actual_cost_usd": "0.125",
                },
            )

        c_hf_4s = httpx.AsyncClient(transport=httpx.MockTransport(_hf_4s_handler))
        hf.set_http_client(c_hf_4s, allow_in_test=True)  # type: ignore[attr-defined]
        cdn_4s = httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                content=moving_src.read_bytes(),
                headers={"content-type": "video/mp4"},
            )
        )
        res_4s = await materialize_shot_manifest_plates(
            {
                "subject_id": "w3_4s_sub",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot_4s],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-w3-4s-fresh",
                output_dir=out_dir_4s,
                profile="4gb_safe",
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn_4s,
        )
        assert hf_4s_submits[0] == 1
        assert res_4s["shots"][0]["cas_hit"] is False
        await c_hf_4s.aclose()
        await c_hf.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for R2 recovery")
@pytest.mark.asyncio
async def test_pr47_r2_major12_generated_keyframe_skips_v1_cas_and_staged_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 MAJOR #12: Generated-keyframe routes skip both legacy v1 and v2 CAS & staged recovery."""
    from persiancraft.providers.video_gen import plate_bridge as pb
    from persiancraft.providers.video_gen.cas import (
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v1,
    )

    moving_src = gen_moving_mp4(tmp_path / "r2_m12_clip.mp4", duration_s=5.0)
    moving_bytes = moving_src.read_bytes()
    monkeypatch.setenv("FAL_KEY", "fal-r2-m12-key-0000")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-r2-m12-key-0000")
    cfg = isolated_settings(tmp_path / "r2_m12_ws")
    container = build_container(cfg)
    try:
        kf_calls = [0]
        ws_submits = [0]
        i2v_model = "wavespeed-ai/wan-2.2/i2v-720p-ultra-fast"

        def _fal_handler(request: httpx.Request) -> httpx.Response:
            if "flux/schnell" in request.url.path and request.method == "POST":
                kf_calls[0] += 1
                return httpx.Response(
                    200,
                    json={"images": [{"url": "https://cdn.fal.media/r2_m12_kf.png"}]},
                )
            return httpx.Response(404)

        def _ws_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and "/api/v3/" in request.url.path:
                ws_submits[0] += 1
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "id": "ws-r2-m12-1",
                            "urls": {
                                "get": "https://api.wavespeed.ai/api/v3/predictions/ws-r2-m12-1/result"
                            },
                        }
                    },
                )
            if request.method == "GET" and "/predictions/ws-r2-m12-1/result" in request.url.path:
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "status": "completed",
                            "outputs": ["https://cdn.wavespeed.ai/r2_m12.mp4"],
                            "cost_usd": "0.10",
                        }
                    },
                )
            return httpx.Response(404)

        c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_handler))
        c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_handler))
        container.registry.get("fal").set_http_client(c_fal, allow_in_test=True)  # type: ignore[attr-defined]
        container.registry.get("wavespeed").set_http_client(c_ws, allow_in_test=True)  # type: ignore[attr-defined]
        cdn = httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=moving_bytes, headers={"content-type": "video/mp4"}
            )
        )

        # Seed BOTH verified v1 CAS clip AND verified v1 committed staged clip under the
        # recipe-blind legacy v1 I2V key (matching effective_mode="i2v" without keyframe recipe).
        hero_shot = {
            "id": "s_hero_kf",
            "duration_s": 5.0,
            "mode": "t2v",
            "hero_consistency": True,
            "prompt": "r2 m12 hero keyframe must not adopt v1 clip",
        }
        req_t2v = pb._build_shot_request(hero_shot, width=360, height=640, fps=30)
        req_i2v = req_t2v.model_copy(update={"mode": "i2v"})
        v1_key, _ = compute_legacy_video_cas_key_v1(
            provider="wavespeed",
            model_id=i2v_model,
            req=req_i2v,
        )
        v1_fp = build_video_cas_input_fingerprint(req_i2v)
        container.video_cas.put_file(
            v1_key,
            moving_src,
            metadata={
                "provider": "wavespeed",
                "model_id": i2v_model,
                "billing_mode": "paid_cloud",
                **v1_fp,
            },
        )
        out_dir = tmp_path / "out_r2_m12"
        staging_dir = out_dir / ".videogen_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        res_v1 = container.ledger.reserve_with_intent(
            "proj-r2-m12-staged", v1_key, "wavespeed", i2v_model, 10
        )
        container.ledger.commit_reserved(res_v1, 10)
        (staging_dir / f"{v1_key}.tokv1.mp4").write_bytes(moving_bytes)
        pb._write_staged_sidecar_atomic(
            staging_dir / f"{v1_key}.tokv1.meta.json",
            {
                "cas_key_version": 1,
                "beat_id": "s_hero_kf",
                "provider": "wavespeed",
                "model_id": i2v_model,
                "effective_mode": "i2v",
                "billing_mode": "paid_cloud",
                "reservation_id": res_v1,
                **v1_fp,
            },
        )

        res_kf = await materialize_shot_manifest_plates(
            {
                "subject_id": "r2_m12_kf",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [hero_shot],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-r2-m12-kf",
                output_dir=out_dir,
                profile="4gb_safe",
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert kf_calls[0] == 1
        assert ws_submits[0] == 1
        assert res_kf["shots"][0]["cas_hit"] is False
        assert res_kf["shots"][0]["keyframe_provider_id"] == "fal"

        # Non-keyframe direct route (with matching seed) still migrates verified v1 at 0 submits!
        direct_shot = {
            "id": "s_direct_v1",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "wavespeed",
            "seed": 77,
            "prompt": "r2 m12 direct non keyframe v1 still migrates",
        }
        direct_req = pb._build_shot_request(direct_shot, width=360, height=640, fps=30)
        t2v_model = "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
        direct_v1_key, _ = compute_legacy_video_cas_key_v1(
            provider="wavespeed",
            model_id=t2v_model,
            req=direct_req,
        )
        container.video_cas.put_file(
            direct_v1_key,
            moving_src,
            metadata={
                "provider": "wavespeed",
                "model_id": t2v_model,
                "billing_mode": "paid_cloud",
                **build_video_cas_input_fingerprint(direct_req),
            },
        )
        res_direct = await materialize_shot_manifest_plates(
            {
                "subject_id": "r2_m12_direct",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [direct_shot],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-r2-m12-direct",
                output_dir=tmp_path / "out_r2_m12_direct",
                profile="4gb_safe",
                run_qa=False,
                poll_base_s=0.005,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert ws_submits[0] == 1  # Zero extra submits; verified v1 migrated cleanly!
        assert res_direct["shots"][0]["cas_hit"] is True
        assert res_direct["shots"][0]["credits_spent"] == 0

        await c_fal.aclose()
        await c_ws.aclose()
    finally:
        await container.aclose()


def test_pr47_r3_minor10_staged_duration_overflow_rejected_safely() -> None:
    """R3 Minor #10: Overflowing JSON ints in staged sidecar duration return False cleanly."""
    from persiancraft.providers.video_gen import plate_bridge as pb

    assert pb._staged_meta_duration_compatible({"duration_sec": 10**309}, 5.0) is False
    assert pb._staged_meta_duration_compatible({"billed_duration_sec": 10**400}, 5.0) is False
    assert pb._staged_meta_duration_compatible({"duration_s_3dp": "1e400"}, 5.0) is False
    assert pb._staged_meta_duration_compatible({"duration_sec": 5}, 5.0) is True


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required for R3 recovery")
@pytest.mark.asyncio
async def test_pr47_r3_major11_and_major12_seed_safety_and_v1_optin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3 MAJOR #11 (in-place legacy_v2_hit seed preservation + staged) & #12 (4s v1 opt-in)."""
    from persiancraft.providers.video_gen import plate_bridge as pb
    from persiancraft.providers.video_gen.cas import (
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v1,
        compute_legacy_video_cas_key_v2,
        compute_video_cas_key,
    )

    moving_src = gen_moving_mp4(tmp_path / "r3_rec_clip.mp4", duration_s=5.0)
    moving_bytes = moving_src.read_bytes()
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws-r3-m11-key-0000")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf-r3-m12-key-0000")
    cfg = isolated_settings(tmp_path / "r3_m11_m12_ws")
    container = build_container(cfg)
    try:
        # 1. R3 MAJOR #11 (stored Wave 3 clip): omitted-seed 5s WaveSpeed Wan 2.2 T2V clip
        #    reuses in-place at legacy_v2_key without writing under Wave 4 key, reports w3_seed!
        ws_submits = [0]

        def _forbid_ws(_request: httpx.Request) -> httpx.Response:
            ws_submits[0] += 1
            raise AssertionError("Must reuse Wave 3 clip in-place at 0 submits")

        c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_forbid_ws))
        container.registry.get("wavespeed").set_http_client(c_ws, allow_in_test=True)  # type: ignore[attr-defined]

        t2v_model = "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
        shot_w3 = {
            "id": "s_w3_seed",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "wavespeed",
            "model_id": t2v_model,
            "prompt": "r3 major11 omitted seed wan22 t2v stored",
        }
        req_w3 = pb._build_shot_request(shot_w3, width=360, height=640, fps=30)
        w3_key, w3_seed = compute_legacy_video_cas_key_v2(
            provider="wavespeed", model_id=t2v_model, req=req_w3
        )
        w4_key, w4_seed = compute_video_cas_key(
            provider="wavespeed", model_id=t2v_model, req=req_w3, billed_duration_sec=5.0
        )
        assert w3_key != w4_key
        assert w3_seed != w4_seed

        container.video_cas.put_file(
            w3_key,
            moving_src,
            metadata={
                "cas_key_version": 2,
                "provider": "wavespeed",
                "model_id": t2v_model,
                "billing_mode": "paid_cloud",
                "effective_seed": w3_seed,
                **build_video_cas_input_fingerprint(req_w3),
            },
        )
        out_stored = tmp_path / "out_r3_m11_stored"
        res_stored = await materialize_shot_manifest_plates(
            {
                "subject_id": "r3_m11_stored",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot_w3],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-r3-m11-stored",
                output_dir=out_stored,
                profile="4gb_safe",
                run_qa=False,
            ),
        )
        assert ws_submits[0] == 0
        s_res = res_stored["shots"][0]
        assert s_res["cas_hit"] is True
        assert s_res["credits_spent"] == 0
        assert s_res["cas_key"] == w3_key
        assert s_res["effective_seed"] == w3_seed
        assert container.video_cas.lookup(w4_key) is None
        anchors_data = json.loads(Path(s_res["anchors_json"]).read_text(encoding="utf-8"))
        assert anchors_data["frames"][0]["telemetry"]["effective_seed"] == w3_seed

        # Explicit request for w4_seed MUST NOT hit the w3_seed clip!
        req_explicit_w4 = req_w3.model_copy(update={"seed": w4_seed})
        exp_key, exp_seed = compute_video_cas_key(
            provider="wavespeed",
            model_id=t2v_model,
            req=req_explicit_w4,
            billed_duration_sec=5.0,
        )
        assert exp_key == w4_key and exp_seed == w4_seed
        assert container.video_cas.lookup(exp_key) is None

        # 2. R3 MAJOR #11 (staged Wave 3 clip): recover into legacy_v2_key (NOT w4_key)!
        shot_staged = {
            "id": "s_w3_staged_seed",
            "duration_s": 5.0,
            "mode": "t2v",
            "provider_id": "wavespeed",
            "model_id": t2v_model,
            "prompt": "r3 major11 omitted seed wan22 t2v staged",
        }
        req_staged = pb._build_shot_request(shot_staged, width=360, height=640, fps=30)
        st_w3_key, st_w3_seed = compute_legacy_video_cas_key_v2(
            provider="wavespeed", model_id=t2v_model, req=req_staged
        )
        st_w4_key, st_w4_seed = compute_video_cas_key(
            provider="wavespeed", model_id=t2v_model, req=req_staged, billed_duration_sec=5.0
        )
        assert st_w3_seed != st_w4_seed

        res_id_st = container.ledger.reserve_with_intent(
            "proj-r3-m11-staged", st_w3_key, "wavespeed", t2v_model, 10
        )
        container.ledger.commit_reserved(res_id_st, 10)
        out_staged = tmp_path / "out_r3_m11_staged"
        st_dir = out_staged / ".videogen_staging"
        st_dir.mkdir(parents=True, exist_ok=True)
        (st_dir / f"{st_w3_key}.tokw3.mp4").write_bytes(moving_bytes)
        pb._write_staged_sidecar_atomic(
            st_dir / f"{st_w3_key}.tokw3.meta.json",
            {
                "cas_key_version": 2,
                "beat_id": "s_w3_staged_seed",
                "provider": "wavespeed",
                "model_id": t2v_model,
                "billing_mode": "paid_cloud",
                "reservation_id": res_id_st,
                "effective_seed": st_w3_seed,
                **build_video_cas_input_fingerprint(req_staged),
            },
        )
        assert (
            pb._check_recoverable_staged_clip_status(
                staging_dir=st_dir,
                cas_key=st_w4_key,
                container=container,
                legacy_v2_key=st_w3_key,
                expected_v2_inputs=build_video_cas_input_fingerprint(req_staged),
                expected_billed_duration_sec=5.0,
                legacy_v2_duration_sec=5.0,
                expected_seed=st_w4_seed,
                legacy_v2_seed=st_w3_seed,
            )
            == "recoverable_legacy_v2_in_place"
        )
        res_staged = await materialize_shot_manifest_plates(
            {
                "subject_id": "r3_m11_staged",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot_staged],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-r3-m11-staged",
                output_dir=out_staged,
                profile="4gb_safe",
                run_qa=False,
            ),
        )
        assert ws_submits[0] == 0
        st_out = res_staged["shots"][0]
        assert st_out["cas_hit"] is True
        assert st_out["credits_spent"] == 0
        assert st_out["cas_key"] == st_w3_key
        assert st_out["effective_seed"] == st_w3_seed
        assert container.video_cas.lookup(st_w3_key) is not None
        assert container.video_cas.lookup(st_w4_key) is None

        # 3. R3 MAJOR #12: 4s Higgsfield shot with unverified pre-v2 v1 clip (stored AND staged)
        #    MUST STILL require allow_legacy_cas_regeneration=True before paid regeneration!
        hf_submits = [0]

        def _hf_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                hf_submits[0] += 1
                return httpx.Response(
                    201,
                    json={
                        "request_id": f"hf-r3-m12-{hf_submits[0]}",
                        "status_url": f"https://api.higgsfield.ai/requests/hf-r3-m12-{hf_submits[0]}/status",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "video_url": f"https://cdn.higgsfield.ai/r3_m12_{hf_submits[0]}.mp4",
                    "actual_cost_usd": "0.125",
                },
            )

        c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_hf_handler))
        container.registry.get("higgsfield").set_http_client(c_hf, allow_in_test=True)  # type: ignore[attr-defined]
        cdn = httpx.MockTransport(
            lambda _r: httpx.Response(
                200, content=moving_bytes, headers={"content-type": "video/mp4"}
            )
        )

        # 3a. Stored unverified v1 clip for 4.0s Higgsfield shot (billed 5.0s -> dur_compat=False)
        shot_4s_stored = {
            "id": "s_hf4_v1_stored",
            "duration_s": 4.0,
            "provider_id": "higgsfield",
            "prompt": "r3 major12 4s higgsfield stored unverified v1",
        }
        req_4s_stored = pb._build_shot_request(shot_4s_stored, width=360, height=640, fps=30)
        v1_4s_key, _ = compute_legacy_video_cas_key_v1(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_4s_stored,
        )
        container.video_cas.put_file(
            v1_4s_key,
            moving_src,
            metadata={"provider": "higgsfield", "billing_mode": "paid_cloud"},
        )
        with pytest.raises(RuntimeError, match="allow_legacy_cas_regeneration"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "r3_m12_stored",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [shot_4s_stored],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-r3-m12-stored-deny",
                    output_dir=tmp_path / "out_r3_m12_stored_deny",
                    profile="4gb_safe",
                    run_qa=False,
                    allow_legacy_cas_regeneration=False,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn,
            )
        assert hf_submits[0] == 0

        # With explicit opt-in, does fresh paid 5s regeneration (does NOT migrate 4s v1 clip!)
        res_optin = await materialize_shot_manifest_plates(
            {
                "subject_id": "r3_m12_stored",
                "fps": 30,
                "resolution": [360, 640],
                "shots": [shot_4s_stored],
            },
            container,
            PlateBridgeOptions(
                project_id="proj-r3-m12-stored-allow",
                output_dir=tmp_path / "out_r3_m12_stored_allow",
                profile="4gb_safe",
                run_qa=False,
                poll_base_s=0.005,
                allow_legacy_cas_regeneration=True,
            ),
            resolver=lambda _h: ["93.184.216.34"],
            cdn_transport=cdn,
        )
        assert hf_submits[0] == 1
        assert res_optin["shots"][0]["cas_hit"] is False

        # 3b. Staged unverified v1 clip for 4.0s Higgsfield shot ALSO requires opt-in!
        shot_4s_staged = {
            "id": "s_hf4_v1_staged",
            "duration_s": 4.0,
            "provider_id": "higgsfield",
            "prompt": "r3 major12 4s higgsfield staged unverified v1",
        }
        req_4s_staged = pb._build_shot_request(shot_4s_staged, width=360, height=640, fps=30)
        v1_4s_staged_key, _ = compute_legacy_video_cas_key_v1(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_4s_staged,
        )
        res_v1_st = container.ledger.reserve_with_intent(
            "proj-r3-m12-staged-deny", v1_4s_staged_key, "higgsfield", "higgsfield-dop-standard", 10
        )
        container.ledger.commit_reserved(res_v1_st, 10)
        out_m12_st = tmp_path / "out_r3_m12_staged_deny"
        st_m12_dir = out_m12_st / ".videogen_staging"
        st_m12_dir.mkdir(parents=True, exist_ok=True)
        (st_m12_dir / f"{v1_4s_staged_key}.tokv1.mp4").write_bytes(moving_bytes)
        pb._write_staged_sidecar_atomic(
            st_m12_dir / f"{v1_4s_staged_key}.tokv1.meta.json",
            {
                "cas_key_version": 1,
                "beat_id": "s_hf4_v1_staged",
                "provider": "higgsfield",
                "model_id": "higgsfield-dop-standard",
                "billing_mode": "paid_cloud",
                "reservation_id": res_v1_st,
            },
        )
        with pytest.raises(RuntimeError, match="allow_legacy_cas_regeneration"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "r3_m12_staged",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [shot_4s_staged],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-r3-m12-staged-deny",
                    output_dir=out_m12_st,
                    profile="4gb_safe",
                    run_qa=False,
                    allow_legacy_cas_regeneration=False,
                ),
                resolver=lambda _h: ["93.184.216.34"],
                cdn_transport=cdn,
            )
        assert hf_submits[0] == 1  # Still 1 (staged 4s unverified v1 blocked!)

        await c_hf.aclose()
        await c_ws.aclose()
    finally:
        await container.aclose()


@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_plate_bridge_transient_poll_no_qa_rollback_bulkheads_and_download_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient 503 poll recovery, container_hint, no-QA rollback, bulkheads & download lease."""
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    container = build_container(isolated_settings(tmp_path))
    moving_src = gen_moving_mp4(tmp_path / "moving.mp4", duration_s=2.0)
    moving_bytes = moving_src.read_bytes()
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    try:
        # 1. container.video_bulkheads singleton is reused (no ad-hoc VideoGenBulkheads created)
        custom_bh = VideoGenBulkheads(
            max_concurrent_jobs=1, max_concurrent_downloads=1, max_concurrent_ffprobe=1
        )
        monkeypatch.setattr(container, "video_bulkheads", custom_bh, raising=False)
        captured_bh: list[VideoGenBulkheads] = []
        orig_vgb = pb.VideoGenBulkheads

        def _spy_vgb(*a: Any, **kw: Any) -> VideoGenBulkheads:
            inst = orig_vgb(*a, **kw)
            captured_bh.append(inst)
            return inst

        monkeypatch.setattr(pb, "VideoGenBulkheads", _spy_vgb)

        # 2. Transient 503 poll retries + container_hint + UUID-safe staging sidecar recovery
        fal = container.registry.get("fal")
        assert isinstance(fal, FalVideoProvider)
        fal.config.pricing["fal-ai/test-fast"] = VideoProviderModelPricing(
            usd_per_second=Decimal("0.05"),
            supported_modes=["t2v"],
            supports_native_audio=True,
        )
        fal._timeout_profile = fal._timeout_profile.__class__(
            retry_max_attempts=0, retry_base_s=0.001, retry_cap_s=0.001
        )
        poll_hits = [0]

        def _fal_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(
                    202,
                    json={
                        "request_id": "fal-transient-1",
                        "status_url": (
                            "https://queue.fal.run/fal-ai/test-fast/requests/fal-transient-1/status"
                        ),
                        "response_url": (
                            "https://queue.fal.run/fal-ai/test-fast/requests/fal-transient-1"
                        ),
                    },
                )
            if request.url.path.endswith("/status"):
                poll_hits[0] += 1
                if poll_hits[0] <= 2:
                    return httpx.Response(503, text="temporary gateway error")
                return httpx.Response(200, json={"status": "COMPLETED"})
            return httpx.Response(
                200, json={"video": {"url": "https://v3.fal.media/files/out.mp4"}}
            )

        c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_handler))
        fal.set_http_client(c_fal, allow_in_test=True)

        seen_hints: list[str | None] = []
        real_norm = pb.normalize_video_plate

        def _spy_norm(*args: Any, **kwargs: Any) -> Path:
            seen_hints.append(kwargs.get("container_hint"))
            return real_norm(*args, **kwargs)

        monkeypatch.setattr(pb, "normalize_video_plate", _spy_norm)

        real_put = container.video_cas.put_file
        fail_put_once = [True]

        def _flaky_put(*args: Any, **kwargs: Any) -> Path:
            if fail_put_once[0]:
                fail_put_once[0] = False
                raise OSError("simulated CAS outage")
            return real_put(*args, **kwargs)

        monkeypatch.setattr(container.video_cas, "put_file", _flaky_put)

        out_dir = tmp_path / "out_pb"
        manifest = {
            "subject_id": "pb_v6",
            "fps": 30,
            "resolution": [360, 640],
            "shots": [
                {
                    "id": "s_v6",
                    "duration_s": 2.0,
                    "provider_id": "fal",
                    "model_id": "fal-ai/test-fast",
                    "prompt": "v6 bridge test",
                }
            ],
        }
        opts = PlateBridgeOptions(
            project_id="proj-v6",
            output_dir=out_dir,
            run_qa=True,
            poll_base_s=0.005,
            heartbeat_interval_s=0.05,
        )
        cdn_ok = httpx.MockTransport(lambda _r: httpx.Response(200, content=moving_bytes))

        with pytest.raises(OSError, match="simulated CAS outage"):
            await materialize_shot_manifest_plates(
                manifest, container, opts, resolver=resolver, cdn_transport=cdn_ok
            )
        assert poll_hits[0] == 3 and captured_bh == []

        sidecars = list((out_dir / ".videogen_staging").glob("*.meta.json"))
        assert len(sidecars) == 1
        sc_data = json.loads(sidecars[0].read_text(encoding="utf-8"))
        assert sc_data["remote_job_id"] == "fal-transient-1"
        assert sc_data["container"] == "mp4" and sc_data["settled_credits"] > 0

        res_rec = await materialize_shot_manifest_plates(
            manifest, container, opts, resolver=resolver, cdn_transport=cdn_ok
        )
        assert res_rec["shots"][0]["cas_hit"] is True
        assert res_rec["shots"][0]["qa_verdict"] == "PASS"
        assert (out_dir / "s_v6.qa.json").is_file()
        assert seen_hints[-1] == "mp4"
        cas_meta = container.video_cas.read_metadata(res_rec["shots"][0]["cas_key"])
        assert cas_meta is not None and cas_meta["remote_job_id"] == "fal-transient-1"
        assert cas_meta["settled_credits"] == sc_data["settled_credits"]
        assert cas_meta["container"] == sc_data["container"]
        assert not list((out_dir / ".videogen_staging").glob("*.meta.json"))

        # 3. run_qa=False unlinks stale qa_json & rolls back cleanly on anchors replace failure
        opts_noqa = PlateBridgeOptions(
            project_id="proj-v6", output_dir=out_dir, run_qa=False, poll_base_s=0.005
        )
        res_noqa = await materialize_shot_manifest_plates(
            manifest, container, opts_noqa, resolver=resolver, cdn_transport=cdn_ok
        )
        assert res_noqa["shots"][0]["qa_receipt"] is None
        assert not (out_dir / "s_v6.qa.json").exists()

        (out_dir / "s_v6.qa.json").write_text('{"verdict":"PASS"}', encoding="utf-8")
        orig_plate = (out_dir / "s_v6.mp4").read_bytes()
        real_replace = os.replace

        def _fail_anchors(src_p: Any, dst_p: Any) -> None:
            if Path(dst_p).name == "s_v6_anchors.json":
                raise OSError("boom anchors")
            real_replace(src_p, dst_p)

        monkeypatch.setattr(os, "replace", _fail_anchors)
        try:
            with pytest.raises(OSError, match="boom anchors"):
                await materialize_shot_manifest_plates(
                    manifest, container, opts_noqa, resolver=resolver, cdn_transport=cdn_ok
                )
        finally:
            monkeypatch.setattr(os, "replace", real_replace)
        assert (out_dir / "s_v6.mp4").read_bytes() == orig_plate
        assert (out_dir / "s_v6.qa.json").read_text(encoding="utf-8") == '{"verdict":"PASS"}'

        # 4. Download heartbeat lease aborts when reservation loses RESERVED -> UNKNOWN_OUTCOME
        stream_started = [False]

        class _SignalingSlowStream(SlowChunkStream):
            async def __aiter__(self):  # type: ignore[override]
                stream_started[0] = True
                async for chunk in super().__aiter__():
                    yield chunk

        class _SlowDownloadTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    stream=_SignalingSlowStream(
                        [moving_bytes[:16], moving_bytes[16:]], delay_s=0.25
                    ),
                )

        orig_get_res = container.ledger.get_reservation

        def _revoke_on_download(rid: str) -> dict[str, Any] | None:
            row = orig_get_res(rid)
            if row is not None and stream_started[0]:
                return {**row, "status": "UNKNOWN_OUTCOME"}
            return row

        monkeypatch.setattr(container.ledger, "get_reservation", _revoke_on_download)
        if hasattr(container.ledger, "refresh_reserved_heartbeat"):
            orig_refresh = container.ledger.refresh_reserved_heartbeat

            def _refresh_until_stream_starts(*args: Any, **kwargs: Any) -> bool:
                if stream_started[0]:
                    return False
                return bool(orig_refresh(*args, **kwargs))

            monkeypatch.setattr(
                container.ledger, "refresh_reserved_heartbeat", _refresh_until_stream_starts
            )

        with pytest.raises(VideoDownloadError, match="lease"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "pb_dl_hb",
                    "fps": 30,
                    "resolution": [360, 640],
                    "shots": [
                        {
                            "id": "s_dl_hb",
                            "duration_s": 2.0,
                            "provider_id": "fal",
                            "model_id": "fal-ai/test-fast",
                            "prompt": "download lease abort test",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-dl-hb",
                    output_dir=tmp_path / "out_dl_hb",
                    run_qa=False,
                    poll_base_s=0.005,
                    heartbeat_interval_s=0.02,
                ),
                resolver=resolver,
                cdn_transport=_SlowDownloadTransport(),
            )
        assert stream_started[0] is True
        with container.db.read_connection() as conn:
            dl_rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?", ("proj-dl-hb",)
            ).fetchall()
        assert len(dl_rows) == 1 and dl_rows[0]["status"] == "UNKNOWN_OUTCOME"
        await c_fal.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_acquire_download_slot_heartbeat_race_and_cancel_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Download-slot heartbeat ticks while waiting, never double-releases, and propagates cancel."""
    # 1. Event-driven heartbeat ticks while waiting for semaphore
    sem = asyncio.Semaphore(1)
    await sem.acquire()
    hb_ticks = [0]
    second_tick_seen = asyncio.Event()

    async def _tick_lease() -> bool:
        hb_ticks[0] += 1
        if hb_ticks[0] >= 2:
            second_tick_seen.set()
        return True

    async def _release_after_two_ticks() -> None:
        await second_tick_seen.wait()
        sem.release()

    async with asyncio.timeout(2.0):
        rel_task = asyncio.create_task(_release_after_two_ticks())
        async with _acquire_download_slot_with_heartbeat(
            sem, heartbeat_lease=_tick_lease, heartbeat_interval_s=0.005
        ):
            assert hb_ticks[0] >= 2
        await rel_task
    assert sem.locked() is False

    # 2. Simultaneous slot acquire + heartbeat failure releases permit ONCE (never 2x)
    sem_race = asyncio.Semaphore(1)
    await sem_race.acquire()
    release_calls = [0]
    orig_release = sem_race.release

    def _counting_release() -> None:
        release_calls[0] += 1
        orig_release()

    monkeypatch.setattr(sem_race, "release", _counting_release)

    async def _release_then_fail_hb() -> bool:
        orig_release()
        await asyncio.sleep(0)
        return False

    with pytest.raises(VideoDownloadError, match="lease lost"):
        async with _acquire_download_slot_with_heartbeat(
            sem_race, heartbeat_lease=_release_then_fail_hb, heartbeat_interval_s=0.001
        ):
            pass
    assert release_calls[0] <= 1 and sem_race._value == 1

    # 3. Parent cancellation during hb_task teardown propagates without yielding
    slot_hb_in_cleanup = asyncio.Event()
    slot_hb_allow_exit = asyncio.Event()
    slot_hb_ready = asyncio.Event()
    sem_cancel = asyncio.Semaphore(1)
    await sem_cancel.acquire()

    async def _slow_cleanup_hb() -> bool:
        slot_hb_ready.set()
        try:
            await asyncio.sleep(10.0)
        finally:
            slot_hb_in_cleanup.set()
            await slot_hb_allow_exit.wait()
        return True

    yielded_cancelled = [False]

    async def _run_slot_cancel() -> None:
        async with _acquire_download_slot_with_heartbeat(
            sem_cancel, heartbeat_lease=_slow_cleanup_hb, heartbeat_interval_s=0.0
        ):
            yielded_cancelled[0] = True

    slot_cancel_task = asyncio.create_task(_run_slot_cancel())
    await asyncio.wait_for(slot_hb_ready.wait(), timeout=2.0)
    sem_cancel.release()
    await asyncio.wait_for(slot_hb_in_cleanup.wait(), timeout=2.0)
    slot_cancel_task.cancel()
    slot_hb_allow_exit.set()
    with pytest.raises(asyncio.CancelledError):
        await slot_cancel_task
    assert yielded_cancelled[0] is False and sem_cancel._value == 1
