"""Higgsfield and RunPod ComfyUI provider adapters, deadlines, batch guard, and V2V checks."""

from __future__ import annotations

import base64
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.security import SecurityViolationError
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import ConditioningInput, SubmittedJob, VideoGenRequest
from persiancraft.providers.video_gen.providers.higgsfield import (
    HiggsfieldVideoProvider,
    _extract_higgsfield_raw_status,
)
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    RUNPOD_POLL_CAP_S,
    RUNPOD_QUEUE_DEADLINE_S,
    RunpodComfyVideoProvider,
    compute_legacy_comfyui_workflow_hash_v1,
    validate_comfyui_workflow_single_batch,
)
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    route_manifest_beats,
)

from ._helpers import isolated_settings


@pytest.mark.asyncio
async def test_higgsfield_adapter_l1_and_http_200_nsfw_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-id:test-hf-secret-" + "00000000")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == (
            "Key test-hf-id:test-hf-secret-" + "00000000"
        )
        assert "x-higgsfield-key" not in {k.lower() for k in request.headers}
        if request.url.path == "/v1/jobs" and request.method == "GET":
            return httpx.Response(200, json={"jobs": []})
        if request.url.path == "/higgsfield-dop-standard" and request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "request_id": "hf-job-1",
                    "status_url": "https://api.higgsfield.ai/requests/hf-job-1/status",
                    "cancel_url": "https://api.higgsfield.ai/requests/hf-job-1/cancel",
                },
            )
        if request.url.path == "/requests/hf-job-1/status":
            return httpx.Response(200, json={"status": "nsfw", "jobs": [{"status": "nsfw"}]})
        if request.url.path == "/requests/hf-job-ok/status":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "results": {"raw": {"url": "https://cdn.higgsfield.ai/v.mp4"}},
                },
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        hf = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg, http_client=client)
        assert hf.config.retention_ttl_s == 604800
        l1 = await hf.probe_l1()
        assert l1.ok is True and l1.auth_verified is True

        req = VideoGenRequest(prompt="kinetic cutaway", mode="t2v", duration_sec=5.0)
        assert (await hf.estimate_l2(req)).estimated_usd == Decimal("0.125000")

        sub = await hf.submit_job(req)
        poll_nsfw = await hf.poll_job(sub)
        assert poll_nsfw.status == "nsfw_blocked"
        assert poll_nsfw.download_url is None

        ok_job = sub.model_copy(
            update={
                "remote_job_id": "hf-job-ok",
                "poll_cursor": {
                    "status_url": "https://api.higgsfield.ai/requests/hf-job-ok/status"
                },
            }
        )
        poll_ok = await hf.poll_job(ok_job)
        assert poll_ok.status == "succeeded"
        assert poll_ok.download_url == "https://cdn.higgsfield.ai/v.mp4"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_runpod_comfy_health_deadlines_and_exhaustive_batch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Valid batch_size=1 workflow passes and yields 64-char hash
    valid_wf = {
        "1": {"class_type": "EmptyHunyuanLatentVideo", "inputs": {"batch_size": 1, "width": 720}},
        "2": {"class_type": "RepeatLatentBatch", "inputs": {"amount": 1}},
        "3": {"class_type": "KSampler", "inputs": {"steps": 20}},
    }
    wf_hash = validate_comfyui_workflow_single_batch(valid_wf)
    assert len(wf_hash) == 64

    # Reject batch_size>1, amount>1, graph-linked lists, and bool across guarded ComfyUI nodes
    bad_workflows = [
        {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 4}}},
        {"1": {"class_type": "EmptySD3LatentImage", "inputs": {"batch_size": ["9", 0]}}},
        {"1": {"class_type": "WanImageToVideoLatent", "inputs": {"batch_size": 2}}},
        {"1": {"class_type": "RepeatLatentBatch", "inputs": {"amount": 3}}},
        {"1": {"class_type": "RepeatLatentBatch", "inputs": {"amount": ["7", 0]}}},
        {"1": {"class_type": "EmptyMochiLatentVideo", "inputs": {"batch_size": True}}},
    ]
    for bad in bad_workflows:
        with pytest.raises(SecurityViolationError):
            validate_comfyui_workflow_single_batch(bad)

    monkeypatch.setenv("RUNPOD_API_KEY", "test-runpod-" + "00000000")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/comfyui"}
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/health"):
            return httpx.Response(200, json={"workers": {"idle": 2, "ready": 2}, "jobs": {}})
        if request.url.path.endswith("/run") and request.method == "POST":
            return httpx.Response(200, json={"id": "rp-job-99", "status": "IN_QUEUE"})
        if request.url.path.endswith("/status/rp-job-99"):
            return httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "executionTime": 120000,
                    "output": {"video_url": "https://cdn.runpod.net/out.mp4"},
                },
            )
        if request.url.path.endswith("/cancel/rp-job-99"):
            return httpx.Response(200, json={"status": "CANCELLED"})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        rp = RunpodComfyVideoProvider(rp_cfg, cfg, http_client=client)
        assert rp.config.retention_ttl_s == 900
        l1 = await rp.probe_l1()
        assert l1.ok is True and l1.auth_verified is True
        assert l1.details["queue_deadline_s"] == RUNPOD_QUEUE_DEADLINE_S
        assert l1.details["poll_cap_s"] == RUNPOD_POLL_CAP_S

        bad_req = VideoGenRequest(
            prompt="test",
            mode="t2v",
            duration_sec=5.0,
            provider_params={"workflow": bad_workflows[0]},
        )
        with pytest.raises(SecurityViolationError):
            await rp.submit_job(bad_req)

        good_req = VideoGenRequest(
            prompt="cutaway turbine",
            mode="t2v",
            duration_sec=5.0,
            provider_params={"workflow": valid_wf, "execution_deadline_s": 750},
        )
        sub = await rp.submit_job(good_req)
        assert sub.poll_cursor["queue_deadline_s"] == 300
        assert sub.poll_cursor["execution_deadline_s"] == 750
        assert sub.poll_cursor["workflow_hash"] == wf_hash

        poll = await rp.poll_job(sub)
        assert poll.status == "succeeded"
        assert poll.download_url == "https://cdn.runpod.net/out.mp4"
        assert poll.actual_cost_usd == Decimal("0.063000")
        assert await rp.cancel_job(sub) is True
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_goal2_runpod_policy_deadline_and_v2v_conditioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RunPod rejects null execution_deadline_s in preflight and sends executionTimeout + v2v."""
    import json as _json

    monkeypatch.setenv("RUNPOD_API_KEY", "test-rp-policy-" + "00000000")
    cfg = isolated_settings(tmp_path / "rp_pol")
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/comfyui"}
    )
    seen_rp_body: list[str] = []

    def _rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/run"):
            seen_rp_body.append(request.read().decode("utf-8"))
            return httpx.Response(200, json={"id": "rp-pol-1"})
        return httpx.Response(200, json={"status": "COMPLETED"})

    c_rp = httpx.AsyncClient(transport=httpx.MockTransport(_rp_handler))
    try:
        rp = RunpodComfyVideoProvider(
            rp_cfg,
            cfg,
            http_client=c_rp,
            resolver=lambda _h: ["93.184.216.34"],
        )
        with pytest.raises(ValueError, match="execution_deadline_s"):
            await rp.estimate_l2(
                VideoGenRequest(
                    prompt="bad dl",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"execution_deadline_s": None},
                )
            )
        await rp.submit_job(
            VideoGenRequest(
                prompt="v2v runpod",
                mode="v2v",
                duration_sec=5.0,
                conditioning=[
                    ConditioningInput(
                        role="source_video",
                        ref="https://cdn.example.com/plate.mp4",
                        mime_type="video/mp4",
                    )
                ],
                provider_params={
                    "execution_deadline_s": 750,
                    "workflow": {
                        "1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}
                    },
                },
            )
        )
        sent = _json.loads(seen_rp_body[0])
        assert sent["policy"]["executionTimeout"] == 750_000
        assert sent["input"]["mode"] == "v2v"
        assert sent["input"]["source_video_url"] == "https://cdn.example.com/plate.mp4"

        # RunPod v2v rejects missing source_video and unsafe URLs (http, userinfo, port, loopback)
        with pytest.raises(ValueError, match="requires a source_video"):
            rp.validate_request(VideoGenRequest(prompt="no sv", mode="v2v", duration_sec=5.0))
        for bad_url in (
            "http://cdn.example.com/v.mp4",
            "https://user:pass@cdn.example.com/v.mp4",
            "https://cdn.example.com:8443/v.mp4",
            "https://localhost/v.mp4",
            "https://127.0.0.1/v.mp4",
        ):
            with pytest.raises(SecurityViolationError):
                rp.validate_request(
                    VideoGenRequest(
                        prompt="bad sv",
                        mode="v2v",
                        duration_sec=5.0,
                        conditioning=[
                            ConditioningInput(
                                role="source_video", ref=bad_url, mime_type="video/mp4"
                            )
                        ],
                    )
                )
        for bad_dl in (True, "abc", 0, -5):
            with pytest.raises(ValueError, match="execution_deadline_s"):
                rp.validate_request(
                    VideoGenRequest(
                        prompt="bad dl",
                        mode="t2v",
                        duration_sec=5.0,
                        provider_params={"execution_deadline_s": bad_dl},
                    )
                )
    finally:
        await c_rp.aclose()

    # Wavespeed timeout/deleted terminal statuses and negative cost_usd sanitization
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-ws-term-" + "00000000")
    cfg_ws = isolated_settings(tmp_path / "ws_term")
    ws_responses = iter(
        [
            {"data": {"status": "timeout", "error": "worker timed out"}},
            {"data": {"status": "deleted"}},
            {
                "data": {
                    "status": "completed",
                    "outputs": ["https://cdn.wavespeed.ai/ok.mp4"],
                    "cost_usd": "-0.50",
                }
            },
        ]
    )
    c_ws = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=next(ws_responses)))
    )
    try:
        from persiancraft.providers.video_gen.models import SubmittedJob

        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg_ws, http_client=c_ws)
        dummy_job = SubmittedJob(
            provider_id="wavespeed",
            remote_job_id="ws-t1",
            poll_cursor={"status_url": "https://api.wavespeed.ai/api/v3/predictions/ws-t1/result"},
        )
        assert (await ws.poll_job(dummy_job)).status == "failed"
        assert (await ws.poll_job(dummy_job)).status == "cancelled"
        ok_poll = await ws.poll_job(dummy_job)
        assert ok_poll.status == "succeeded" and ok_poll.actual_cost_usd is None
    finally:
        await c_ws.aclose()

    # Router preserves provider default_model when it supports mode (not first pricing key)
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing

    hf_two = cat.providers["higgsfield"].model_copy(
        update={
            "default_model": "hf-v2-new",
            "pricing": {
                "hf-v1-old": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.04"), supported_modes=["t2v"]
                ),
                "hf-v2-new": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.06"), supported_modes=["t2v"]
                ),
            },
        }
    )
    decs_m = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="b_def",
                request=VideoGenRequest(prompt="default model test", mode="t2v", duration_sec=5.0),
                requested_provider="higgsfield",
            )
        ],
        policy=cat.routing_policy,
        providers={**cat.providers, "higgsfield": hf_two},
    )
    assert decs_m[0].model_id == "hf-v2-new"

    # RunPod quote-manifest derives distinct CAS keys from distinct ComfyUI workflow graphs
    app_wf = create_app(isolated_settings(tmp_path / "wf_hash"))
    with TestClient(app_wf) as c_wf:
        r_wf = c_wf.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-wf",
                "beats": [
                    {
                        "beat_id": "wf_512",
                        "provider_id": "runpod_comfy",
                        "request": {
                            "prompt": "same prompt",
                            "mode": "t2v",
                            "duration_sec": 4.0,
                            "provider_params": {
                                "workflow": {
                                    "1": {
                                        "class_type": "EmptyLatentImage",
                                        "inputs": {"width": 512, "batch_size": 1},
                                    }
                                }
                            },
                        },
                    },
                    {
                        "beat_id": "wf_768",
                        "provider_id": "runpod_comfy",
                        "request": {
                            "prompt": "same prompt",
                            "mode": "t2v",
                            "duration_sec": 4.0,
                            "provider_params": {
                                "workflow": {
                                    "1": {
                                        "class_type": "EmptyLatentImage",
                                        "inputs": {"width": 768, "batch_size": 1},
                                    }
                                }
                            },
                        },
                    },
                ],
            },
        )
        assert r_wf.status_code == 200
        beats_wf = r_wf.json()["beats"]
        assert beats_wf[0]["cas_key"] != beats_wf[1]["cas_key"]


@pytest.mark.asyncio
async def test_pr47_fix_a_runpod_gpu_cost_cap_and_quantize_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MAJOR #13 + Minor 477: RunPod GPU-time cost bounds block 100-cr cap; 1e30 keeps clip."""
    from persiancraft.core.container import build_container
    from persiancraft.core.ledger import QuotaCapExceededError
    from persiancraft.providers.video_gen.models import SubmittedJob

    monkeypatch.setenv("RUNPOD_API_KEY", "test-rp-gpu-cap-00000000")
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-ws-gpu-cap-00000000")
    cfg = isolated_settings(
        tmp_path / "rp_cap",
        video_max_credits_per_job=100,
        video_daily_credit_cap=10000,
    )
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/comfyui"}
    )
    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}

    # 1. RunPod estimate_l2 uses GPU execution time (conservative reservation bound >= 600s)
    rp = RunpodComfyVideoProvider(rp_cfg, cfg)
    req_5s = VideoGenRequest(
        prompt="gpu time bound",
        mode="t2v",
        duration_sec=5.0,
        provider_params={"workflow": valid_wf},
    )
    est_5s = await rp.estimate_l2(req_5s)
    assert est_5s.details["billing_unit"] == "gpu_seconds"
    assert Decimal(est_5s.details["estimated_gpu_seconds"]) == Decimal("120")
    assert est_5s.details["estimated_ranking_usd"] == "0.063000"
    assert est_5s.details["reservation_gpu_seconds"] == "600"
    assert est_5s.estimated_usd == Decimal("0.315000")
    assert est_5s.estimated_credits == 2100

    # Custom execution_deadline_s=750 scales conservative reservation bound proportionally
    est_750 = await rp.estimate_l2(
        req_5s.model_copy(
            update={"provider_params": {"workflow": valid_wf, "execution_deadline_s": 750}}
        )
    )
    assert est_750.estimated_usd == Decimal("0.393750")
    assert est_750.estimated_credits == 2625

    # 100-credit cap MUST reject reserving the 5s RunPod job (blocks 420-credit settlement overrun!)
    cont = build_container(cfg)
    try:
        with pytest.raises(QuotaCapExceededError, match="video_max_credits_per_job"):
            cont.ledger.reserve_with_intent(
                "proj-rp-100cap",
                "d" * 64,
                "runpod_comfy",
                est_5s.model_id,
                est_5s.estimated_credits,
            )
    finally:
        await cont.aclose()

    # 2. Router compares GPU-time estimate ($0.063 for 5s) against output-billed WaveSpeed ($0.10)
    provs_rp = {**cat.providers, "runpod_comfy": rp_cfg}
    warm_dec = route_manifest_beats(
        [BeatRoutingCandidate(beat_id="b_rp", request=req_5s)],
        policy=cat.routing_policy,
        providers=provs_rp,
        runpod_warm=True,
    )
    assert warm_dec[0].assigned_provider == "runpod_comfy"
    assert warm_dec[0].estimated_usd == Decimal("0.063000")

    # Slow GPU profile (50 GPU-s per video-s -> $0.13125 for 5s) loses to WaveSpeed ($0.10)
    slow_rp_cfg = rp_cfg.model_copy(
        update={
            "extra": {
                **rp_cfg.extra,
                "estimated_gpu_seconds_per_video_sec": "50.0",
            }
        }
    )
    slow_dec = route_manifest_beats(
        [BeatRoutingCandidate(beat_id="b_slow", request=req_5s)],
        policy=cat.routing_policy,
        providers={**cat.providers, "runpod_comfy": slow_rp_cfg},
        runpod_warm=True,
    )
    assert slow_dec[0].assigned_provider == "wavespeed"
    assert slow_dec[0].estimated_usd == Decimal("0.100000")

    # Output-billed providers retain output-duration pricing unchanged
    ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg)
    ws_est = await ws.estimate_l2(VideoGenRequest(prompt="ws 5s", mode="t2v", duration_sec=5.0))
    assert ws_est.estimated_usd == Decimal("0.100000")
    assert "billing_unit" not in ws_est.details

    # 3. Minor 477: executionTime="1e30" preserves terminal COMPLETED result with cost=None
    c_overflow = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "executionTime": "1e30",
                    "output": {"video_url": "https://cdn.runpod.net/completed_big_time.mp4"},
                },
            )
        )
    )
    try:
        rp_ov = RunpodComfyVideoProvider(rp_cfg, cfg, http_client=c_overflow)
        poll_ov = await rp_ov.poll_job(
            SubmittedJob(
                provider_id="runpod_comfy",
                remote_job_id="rp-ov-1",
                poll_cursor={"status_url": "https://api.runpod.ai/v2/comfyui/status/rp-ov-1"},
            )
        )
        assert poll_ov.status == "succeeded"
        assert poll_ov.download_url == "https://cdn.runpod.net/completed_big_time.mp4"
        assert poll_ov.actual_cost_usd is None
    finally:
        await c_overflow.aclose()


@pytest.mark.asyncio
async def test_pr47_r2_a_runpod_shared_gpu_rate_reservation_floor_and_decimal_overflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 MAJOR #9 (shared GPU rate), MAJOR #14 (deadline floor), Minor 498 (decimal.Overflow)."""
    from persiancraft.providers.video_gen.models import SubmittedJob

    monkeypatch.setenv("RUNPOD_API_KEY", "test-rp-r2a-00000000")
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-ws-r2a-00000000")
    cfg = isolated_settings(tmp_path / "rp_r2a")
    cat = load_video_providers_catalog(cfg)
    rp_base_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/comfyui"}
    )
    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    req_5s = VideoGenRequest(
        prompt="shared gpu rate test",
        mode="t2v",
        duration_sec=5.0,
        provider_params={"workflow": valid_wf},
    )

    # 1. MAJOR #9: Overriding ONLY extra.gpu_usd_per_sec (leaving pricing.usd_per_second=0.000525)
    #    updates ranking, reservation, AND settlement consistently!
    rp_override_cfg = rp_base_cfg.model_copy(
        update={"extra": {**rp_base_cfg.extra, "gpu_usd_per_sec": "0.00105"}}
    )
    assert rp_override_cfg.pricing["comfyui-wan22-l40s"].usd_per_second == Decimal("0.000525")

    c_settle = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "executionTime": 600_000,
                    "output": {"video_url": "https://cdn.runpod.net/settled_600s.mp4"},
                },
            )
        )
    )
    try:
        rp_ov = RunpodComfyVideoProvider(rp_override_cfg, cfg, http_client=c_settle)
        est_ov = await rp_ov.estimate_l2(req_5s)
        # 5s * 24 GPU-s/s * $0.00105 = $0.126000 ranking; 600s * $0.00105 = $0.630000 (4200 cr)
        assert est_ov.details["estimated_ranking_usd"] == "0.126000"
        assert est_ov.estimated_usd == Decimal("0.630000")
        assert est_ov.estimated_credits == 4200

        # Ranking: WaveSpeed ($0.10) now beats doubled RunPod ($0.126) even when warm!
        ranked_with_ws = route_manifest_beats(
            [BeatRoutingCandidate(beat_id="b_rank", request=req_5s)],
            policy=cat.routing_policy,
            providers={**cat.providers, "runpod_comfy": rp_override_cfg},
            runpod_warm=True,
        )
        assert ranked_with_ws[0].assigned_provider == "wavespeed"
        assert ranked_with_ws[0].estimated_usd == Decimal("0.100000")

        ranked_rp_only = route_manifest_beats(
            [BeatRoutingCandidate(beat_id="b_rp_only", request=req_5s)],
            policy=cat.routing_policy,
            providers={**cat.providers, "runpod_comfy": rp_override_cfg},
            configured_providers={"runpod_comfy"},
            runpod_warm=True,
        )
        assert ranked_rp_only[0].assigned_provider == "runpod_comfy"
        assert ranked_rp_only[0].estimated_usd == Decimal("0.126000")

        # Settlement for 600s matches the 600s reservation ($0.630000) identically!
        poll_ov = await rp_ov.poll_job(
            SubmittedJob(
                provider_id="runpod_comfy",
                remote_job_id="rp-rate-1",
                model_id="comfyui-wan22-l40s",
                poll_cursor={"status_url": "https://api.runpod.ai/v2/comfyui/status/rp-rate-1"},
            )
        )
        assert poll_ov.actual_cost_usd == Decimal("0.630000")

        # When extra.gpu_usd_per_sec is unset, pricing.usd_per_second drives all three paths!
        extra_no_rate = {k: v for k, v in rp_base_cfg.extra.items() if k != "gpu_usd_per_sec"}
        rp_card_cfg = rp_base_cfg.model_copy(
            update={
                "extra": extra_no_rate,
                "pricing": {
                    "comfyui-wan22-l40s": rp_base_cfg.pricing["comfyui-wan22-l40s"].model_copy(
                        update={"usd_per_second": Decimal("0.000900")}
                    )
                },
            }
        )
        rp_card = RunpodComfyVideoProvider(rp_card_cfg, cfg, http_client=c_settle)
        est_card = await rp_card.estimate_l2(req_5s)
        assert est_card.details["estimated_ranking_usd"] == "0.108000"
        assert est_card.estimated_usd == Decimal("0.540000")
        poll_card = await rp_card.poll_job(
            SubmittedJob(
                provider_id="runpod_comfy",
                remote_job_id="rp-card-1",
                model_id="comfyui-wan22-l40s",
                poll_cursor={"status_url": "https://api.runpod.ai/v2/comfyui/status/rp-card-1"},
            )
        )
        assert poll_card.actual_cost_usd == Decimal("0.540000")
    finally:
        await c_settle.aclose()

    # 2. MAJOR #14: reservation_gpu_seconds override NEVER undercuts execution_deadline_s,
    #    but overrides that RAISE the floor ARE honored.
    rp_low_override = RunpodComfyVideoProvider(
        rp_base_cfg.model_copy(
            update={"extra": {**rp_base_cfg.extra, "reservation_gpu_seconds": "120"}}
        ),
        cfg,
    )
    est_floor_default = await rp_low_override.estimate_l2(req_5s)
    assert est_floor_default.details["reservation_gpu_seconds"] == "600"
    assert est_floor_default.estimated_usd == Decimal("0.315000")
    assert est_floor_default.estimated_credits == 2100

    est_floor_750 = await rp_low_override.estimate_l2(
        req_5s.model_copy(
            update={"provider_params": {"workflow": valid_wf, "execution_deadline_s": 750}}
        )
    )
    assert est_floor_750.details["reservation_gpu_seconds"] == "750"
    assert est_floor_750.estimated_usd == Decimal("0.393750")

    rp_high_override = RunpodComfyVideoProvider(
        rp_base_cfg.model_copy(
            update={"extra": {**rp_base_cfg.extra, "reservation_gpu_seconds": "900"}}
        ),
        cfg,
    )
    est_raised = await rp_high_override.estimate_l2(req_5s)
    assert est_raised.details["reservation_gpu_seconds"] == "900"
    assert est_raised.estimated_usd == Decimal("0.472500")

    # 3. Minor 498: executionTime="1e1000004" triggers decimal.Overflow -> preserves completed clip
    c_dec_ov = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "executionTime": "1e1000004",
                    "output": {"video_url": "https://cdn.runpod.net/completed_dec_overflow.mp4"},
                },
            )
        )
    )
    try:
        rp_dec_ov = RunpodComfyVideoProvider(rp_base_cfg, cfg, http_client=c_dec_ov)
        poll_dec_ov = await rp_dec_ov.poll_job(
            SubmittedJob(
                provider_id="runpod_comfy",
                remote_job_id="rp-dec-ov-1",
                model_id="comfyui-wan22-l40s",
                poll_cursor={"status_url": "https://api.runpod.ai/v2/comfyui/status/rp-dec-ov-1"},
            )
        )
        assert poll_dec_ov.status == "succeeded"
        assert poll_dec_ov.download_url == "https://cdn.runpod.net/completed_dec_overflow.mp4"
        assert poll_dec_ov.actual_cost_usd is None
    finally:
        await c_dec_ov.aclose()


@pytest.mark.asyncio
async def test_pr47_r3_a_runpod_submit_persists_reserved_gpu_rate_for_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 MAJOR #13: RunPod audio vs silent rate card settles at the exact reserved GPU rate."""
    from persiancraft.providers.video_gen.models import SubmittedJob

    monkeypatch.setenv("RUNPOD_API_KEY", "rpa_r3a_rate_test_secret")
    monkeypatch.setenv("RUNPOD_COMFY_BASE_URL", "https://api.runpod.ai/v2/comfyui")
    cfg = isolated_settings(tmp_path, synthesis_kill_switch=True)
    cat = load_video_providers_catalog(cfg)

    valid_wf = {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
    rp_base_cfg = cat.providers["runpod_comfy"]
    extra_no_override = {k: v for k, v in rp_base_cfg.extra.items() if k != "gpu_usd_per_sec"}
    rp_dual_rate_cfg = rp_base_cfg.model_copy(
        update={
            "base_url": "https://api.runpod.ai/v2/comfyui",
            "supports_native_audio": True,
            "extra": extra_no_override,
            "pricing": {
                "comfyui-wan22-l40s": rp_base_cfg.pricing["comfyui-wan22-l40s"].model_copy(
                    update={
                        "usd_per_second": Decimal("0.000900"),
                        "audio_usd_per_second": Decimal("0.000525"),
                        "supports_native_audio": True,
                    }
                )
            },
        }
    )

    submit_seq = [0]

    def _runpod_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/run"):
            submit_seq[0] += 1
            return httpx.Response(200, json={"id": f"rp-r3a-{submit_seq[0]}"})
        return httpx.Response(
            200,
            json={
                "status": "COMPLETED",
                "executionTime": 600_000,  # 600 GPU-seconds
                "output": {"video_url": "https://cdn.runpod.net/settled_clip.mp4"},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_runpod_handler))
    try:
        rp = RunpodComfyVideoProvider(rp_dual_rate_cfg, cfg, http_client=client)

        # 1. Audio job reserves $0.315000 (2,100 cr @ $0.000525/s) -> settles at $0.315000
        req_audio = VideoGenRequest(
            prompt="audio runpod rate match",
            mode="t2v",
            duration_sec=5.0,
            generate_audio=True,
            provider_params={"workflow": valid_wf},
        )
        est_audio = await rp.estimate_l2(req_audio)
        assert est_audio.estimated_usd == Decimal("0.315000")
        assert est_audio.estimated_credits == 2100

        sub_audio = await rp.submit_job(req_audio)
        assert sub_audio.poll_cursor["gpu_usd_per_sec"] == "0.000525"
        assert sub_audio.poll_cursor["generate_audio"] is True

        poll_audio = await rp.poll_job(sub_audio)
        assert poll_audio.actual_cost_usd == Decimal("0.315000")

        # 2. Silent job reserves $0.540000 (3,600 cr @ $0.000900/s) -> settles at $0.540000
        req_silent = req_audio.model_copy(update={"generate_audio": False})
        est_silent = await rp.estimate_l2(req_silent)
        assert est_silent.estimated_usd == Decimal("0.540000")
        assert est_silent.estimated_credits == 3600

        sub_silent = await rp.submit_job(req_silent)
        assert sub_silent.poll_cursor["gpu_usd_per_sec"] == "0.000900"
        assert sub_silent.poll_cursor["generate_audio"] is False

        poll_silent = await rp.poll_job(sub_silent)
        assert poll_silent.actual_cost_usd == Decimal("0.540000")

        # 3. Explicit extra.gpu_usd_per_sec override retains precedence over both audio & silent
        rp_override_cfg = rp_dual_rate_cfg.model_copy(
            update={"extra": {**extra_no_override, "gpu_usd_per_sec": "0.000700"}}
        )
        rp_ov = RunpodComfyVideoProvider(rp_override_cfg, cfg, http_client=client)
        est_ov = await rp_ov.estimate_l2(req_audio)
        assert est_ov.estimated_usd == Decimal("0.420000")
        sub_ov = await rp_ov.submit_job(req_audio)
        assert sub_ov.poll_cursor["gpu_usd_per_sec"] == "0.000700"
        poll_ov = await rp_ov.poll_job(sub_ov)
        assert poll_ov.actual_cost_usd == Decimal("0.420000")

        # 4. Malformed / non-positive cursor rate falls back safely to resolve_gpu_usd_per_sec
        for bad_cursor_rate in ("NaN", "-0.001", "0", "bad"):
            poll_fb = await rp.poll_job(
                SubmittedJob(
                    provider_id="runpod_comfy",
                    remote_job_id="rp-bad-cursor",
                    model_id="comfyui-wan22-l40s",
                    poll_cursor={
                        "status_url": "https://api.runpod.ai/v2/comfyui/status/rp-bad-cursor",
                        "gpu_usd_per_sec": bad_cursor_rate,
                        "generate_audio": True,
                    },
                )
            )
            assert poll_fb.actual_cost_usd == Decimal("0.315000")
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_higgsfield_migrated_api_jobs_conditioning_legacy_poll_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Higgsfield api.higgsfield.ai auth, jobs[] aggregation, conditioning, cancel & legacy poll."""
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf_id_123:hf_secret_456")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Mixed & missing-child jobs[] status aggregation stays nonterminal until all complete
    assert (
        _extract_higgsfield_raw_status(
            {"jobs": [{"status": "completed"}, {"status": "in_progress"}]}
        )
        == "in_progress"
    )
    assert (
        _extract_higgsfield_raw_status({"jobs": [{"status": "completed"}, {"status": "succeeded"}]})
        == "completed"
    )
    assert (
        _extract_higgsfield_raw_status({"jobs": [{"status": "completed"}, {"id": "child-2"}]})
        == "running"
    )
    assert (
        _extract_higgsfield_raw_status({"jobs": [{"status": "completed"}, {"status": ""}]})
        == "running"
    )
    assert (
        _extract_higgsfield_raw_status({"jobs": [{"status": "completed"}, {"status": "completed"}]})
        == "completed"
    )

    # 2. Submit, Key auth, Idempotency-Key, conditioning, poll shapes, Decimal sanitation & cancel
    seen_reqs: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
    poll_payloads = iter(
        [
            {"status": "completed", "video": {"url": "https://cdn.higgsfield.ai/v1.mp4"}},
            {
                "status": "completed",
                "payload": {"video": {"url": "https://cdn.higgsfield.ai/v2.mp4"}},
                "actual_cost_usd": "NaN",
            },
            {
                "jobs": [
                    {
                        "status": "completed",
                        "results": {"raw": {"url": "https://cdn.higgsfield.ai/v3.mp4"}},
                    }
                ],
                "actual_cost_usd": "-0.50",
            },
            {"status": "canceled"},
            {"status": "nsfw", "actual_cost_usd": "0.50"},
            {"jobs": [{"status": "failed"}], "error": "bad frame"},
            {"jobs": [{"status": "canceled"}]},
            {"status": "completed", "payload": {"video_url": "https://cdn.higgsfield.ai/p.mp4"}},
            {"status": "completed", "video_url": "https://cdn.higgsfield.ai/top.mp4"},
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        seen_reqs.append(
            (request.method, f"{request.url.host}{request.url.path}", dict(request.headers), body)
        )
        if request.method == "POST" and request.url.path == "/higgsfield-dop-standard":
            return httpx.Response(
                201,
                json={
                    "request_id": "hf-req-1",
                    "status_url": "https://api.higgsfield.ai/requests/hf-req-1/status",
                    "cancel_url": "https://api.higgsfield.ai/requests/hf-req-1/cancel",
                },
            )
        if request.method == "POST" and request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={"status": "canceled"})
        if request.method == "GET" and request.url.path.endswith("/status"):
            return httpx.Response(200, json=next(poll_payloads))
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        hf = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg, http_client=client)

        with pytest.raises(SecurityViolationError):
            await hf.submit_job(
                VideoGenRequest(prompt="x", mode="t2v", model_id="../evil", duration_sec=5.0)
            )

        sub = await hf.submit_job(
            VideoGenRequest(
                prompt="kinetic",
                mode="i2v",
                duration_sec=5.5,
                negative_prompt="blur",
                seed=7,
                conditioning=[
                    ConditioningInput(
                        role="reference_image",
                        ref="https://cdn.example.com/r.png",
                        mime_type="image/png",
                    ),
                    ConditioningInput(
                        role="first_frame",
                        ref="https://cdn.example.com/f.png",
                        mime_type="image/png",
                    ),
                    ConditioningInput(
                        role="last_frame",
                        ref="https://cdn.example.com/l.png",
                        mime_type="image/png",
                    ),
                    ConditioningInput(
                        role="source_video",
                        ref="https://cdn.example.com/v.mp4",
                        mime_type="video/mp4",
                    ),
                ],
                provider_params={"idempotency_key": "idem-key-123"},
            )
        )
        method, host_path, hdrs, body = seen_reqs[0]
        assert (method, host_path) == ("POST", "api.higgsfield.ai/higgsfield-dop-standard")
        assert hdrs["authorization"] == "Key hf_id_123:hf_secret_456"
        assert "x-higgsfield-key" not in {k.lower() for k in hdrs}
        assert hdrs["idempotency-key"] == "idem-key-123"
        assert body["image_url"] == "https://cdn.example.com/f.png"
        assert body["last_image_url"] == "https://cdn.example.com/l.png"
        assert body["video_url"] == "https://cdn.example.com/v.mp4"
        assert sub.poll_cursor["status_url"] == "https://api.higgsfield.ai/requests/hf-req-1/status"
        assert sub.poll_cursor["cancel_url"] == "https://api.higgsfield.ai/requests/hf-req-1/cancel"

        p1 = await hf.poll_job(sub)
        assert p1.status == "succeeded" and p1.download_url == "https://cdn.higgsfield.ai/v1.mp4"
        p2 = await hf.poll_job(sub)
        assert (
            p2.status == "succeeded"
            and p2.download_url == "https://cdn.higgsfield.ai/v2.mp4"
            and p2.actual_cost_usd is None
        )
        p3 = await hf.poll_job(sub)
        assert (
            p3.status == "succeeded"
            and p3.download_url == "https://cdn.higgsfield.ai/v3.mp4"
            and p3.actual_cost_usd is None
        )
        assert (await hf.poll_job(sub)).status == "cancelled"
        p5 = await hf.poll_job(sub)
        assert p5.status == "nsfw_blocked" and p5.actual_cost_usd is None
        assert (await hf.poll_job(sub)).status == "failed"
        assert (await hf.poll_job(sub)).status == "cancelled"
        assert (await hf.poll_job(sub)).download_url == "https://cdn.higgsfield.ai/p.mp4"
        assert (await hf.poll_job(sub)).download_url == "https://cdn.higgsfield.ai/top.mp4"
        assert await hf.cancel_job(sub) is True
    finally:
        await client.aclose()

    # 3. Evil status_url rejected by allowlist
    c_evil = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                201,
                json={
                    "request_id": "hf-evil",
                    "status_url": "https://evil.example/requests/hf-evil/status",
                },
            )
        )
    )
    try:
        hf_evil = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg, http_client=c_evil)
        with pytest.raises(SecurityViolationError):
            await hf_evil.submit_job(VideoGenRequest(prompt="x", mode="t2v", duration_sec=5.0))
    finally:
        await c_evil.aclose()

    # 4. Scoped legacy polling for pre-cutover platform.higgsfield.ai/v1/jobs/{id}
    polled_urls: list[str] = []

    def _legacy_hf_handler(request: httpx.Request) -> httpx.Response:
        polled_urls.append(str(request.url))
        return httpx.Response(
            200, json={"status": "completed", "video": {"url": "https://cdn.higgsfield.ai/ok.mp4"}}
        )

    c_leg = httpx.AsyncClient(transport=httpx.MockTransport(_legacy_hf_handler))
    try:
        hf_leg = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg, http_client=c_leg)
        leg_job = SubmittedJob(
            provider_id="higgsfield",
            remote_job_id="legacy-42",
            poll_cursor={"status_url": "https://platform.higgsfield.ai/v1/jobs/legacy-42"},
        )
        assert (await hf_leg.poll_job(leg_job)).status == "succeeded"
        assert polled_urls == ["https://platform.higgsfield.ai/v1/jobs/legacy-42"]

        for bad_cursor in (
            "https://platform.higgsfield.ai/v1/jobs/other-id",
            "https://platform.higgsfield.ai/v1/admin",
            "https://platform.higgsfield.ai/v1/jobs/legacy-42?x=1",
        ):
            with pytest.raises(SecurityViolationError):
                await hf_leg.poll_job(
                    SubmittedJob(
                        provider_id="higgsfield",
                        remote_job_id="legacy-42",
                        poll_cursor={"status_url": bad_cursor},
                    )
                )
    finally:
        await c_leg.aclose()


@pytest.mark.asyncio
async def test_runpod_comfy_unconfigured_batch_guard_ssrf_v5_images_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RunPod null base_url, expanded batch guard, SSRF, v5 input/output images & cancel edges."""
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_secret_123")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Unconfigured base_url fails cleanly without placeholder fallback
    rp_unconf = RunpodComfyVideoProvider(cat.providers["runpod_comfy"], cfg)
    assert rp_unconf.effective_base_url() is None
    assert rp_unconf.is_configured() is False
    l1_unconf = await rp_unconf.probe_l1()
    assert l1_unconf.ok is False and l1_unconf.configured is False
    with pytest.raises(RuntimeError, match="base_url"):
        await rp_unconf.submit_job(
            VideoGenRequest(
                prompt="test",
                mode="t2v",
                duration_sec=5.0,
                provider_params={"workflow": {"1": {"class_type": "KSampler", "inputs": {}}}},
            )
        )
    assert (
        await rp_unconf.cancel_job(
            SubmittedJob(provider_id="runpod_comfy", remote_job_id="rp-unconf", poll_cursor={})
        )
        is False
    )

    # 2. Expanded batch guard blocks multi-batch keys/nodes & NaN; allows utility nodes
    blocked_workflows: list[dict[str, Any]] = [
        {},
        {"1": {"class_type": "CustomNode", "inputs": {"batch_size": 2}}},
        {"1": {"class_type": "CustomNode", "inputs": {"num_samples": 3}}},
        {"1": {"class_type": "CustomNode", "inputs": {"num_videos": 2}}},
        {"1": {"class_type": "CustomNode", "inputs": {"batch_count": True}}},
        {"1": {"class_type": "WanImageToVideo", "inputs": {"batch_size": 2}}},
        {"1": {"class_type": "WanFirstLastFrameToVideo", "inputs": {"batch": 2}}},
        {"1": {"class_type": "WanAnimateToVideo", "inputs": {"count": 2}}},
        {"1": {"class_type": "WanVaceToVideo", "inputs": {"amount": 2}}},
        {"1": {"class_type": "HunyuanImageToVideo", "inputs": {"repeat": 2}}},
        {"1": {"class_type": "HunyuanVideo15ImageToVideo", "inputs": {"batch_size": ["5", 0]}}},
        {"1": {"class_type": "LTXVImgToVideo", "inputs": {"amount": 2}}},
        {"1": {"class_type": "Kandinsky5ImageToVideo", "inputs": {"batch": 2}}},
        {"1": {"class_type": "RepeatImageBatch", "inputs": {"amount": 4}}},
        {"1": {"class_type": "RebatchImages", "inputs": {"batch_size": 2}}},
        {"1": {"class_type": "CustomOp", "inputs": {"samples": ["2", 0], "repeat": 2}}},
        {"1": {"class_type": "CustomOp", "inputs": {"images": ["2", 0], "count": 3}}},
        {"1": {"class_type": "CustomOp", "inputs": {"latent": ["2", 0], "amount": 2}}},
        {"1": {"class_type": "KSampler", "inputs": {"denoise": float("nan")}}},
    ]
    for bad_wf in blocked_workflows:
        with pytest.raises(SecurityViolationError):
            validate_comfyui_workflow_single_batch(bad_wf)

    valid_wf = {
        "1": {"class_type": "WanImageToVideo", "inputs": {"batch_size": 1, "amount": 1}},
        "2": {"class_type": "MathMultiplier", "inputs": {"amount": 4, "count": 3}},
    }
    assert len(validate_comfyui_workflow_single_batch(valid_wf)) == 64

    # Legacy v1 workflow hash diverges from JCS v2 hash on integral float (cfg: 7.0 vs 7)
    wf_float = {"1": {"class_type": "KSampler", "inputs": {"cfg": 7.0, "batch_size": 1}}}
    assert validate_comfyui_workflow_single_batch(
        wf_float
    ) != compute_legacy_comfyui_workflow_hash_v1(wf_float)

    # 3. Omitted/empty workflow rejection, SSRF across conditioning/params, v5 images & cancel
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/ep-test"}
    )
    sent_bodies: list[dict[str, Any]] = []
    poll_returns = iter(
        [
            {
                "status": "COMPLETED",
                "output": {
                    "images": [
                        {
                            "filename": "clip_0001.mp4",
                            "type": "s3_url",
                            "data": "https://s3.runpod.net/clip_0001.mp4",
                        }
                    ]
                },
            },
            {
                "status": "COMPLETED",
                "output": {
                    "images": [{"filename": "clip_b64.mp4", "type": "base64", "data": "AAAA"}]
                },
            },
            {
                "status": "COMPLETED",
                "output": {
                    "images": [
                        {"filename": "thumb.png", "type": "s3_url", "data": "https://s3/t.png"},
                        {"filename": "final.mp4", "type": "s3_url", "data": "https://s3/f.mp4"},
                    ]
                },
            },
            {
                "status": "COMPLETED",
                "output": {"images": ["https://s3.runpod.net/plain.mp4"]},
            },
            {"status": "COMPLETED", "output": "non-dict-output"},
        ]
    )

    def _rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/run"):
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "rp-v5-1"})
        if request.method == "POST" and "/cancel/" in request.url.path:
            return httpx.Response(200, json={"status": "CANCELLED"})
        if request.method == "GET" and request.url.path == "/v2/ep-test/status/rp-v5-1":
            return httpx.Response(200, json=next(poll_returns))
        return httpx.Response(404)

    start_png = b"\x89PNG\r\n\x1a\nSTART_FRAME_BYTES"
    end_png = b"\x89PNG\r\n\x1a\nEND_FRAME_BYTES"

    def _img_fetch_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start.png":
            return httpx.Response(200, content=start_png)
        if request.url.path == "/end.png":
            return httpx.Response(200, content=end_png)
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_rp_handler))
    try:
        rp = RunpodComfyVideoProvider(
            rp_cfg,
            cfg,
            http_client=client,
            resolver=lambda h: ["10.0.0.5"] if "private" in h else ["93.184.216.34"],
            image_transport=httpx.MockTransport(_img_fetch_handler),
        )
        est = await rp.estimate_l2(VideoGenRequest(prompt="quote only", mode="t2v", duration_sec=5))
        assert est.estimated_credits > 0

        with pytest.raises(SecurityViolationError, match="workflow"):
            await rp.submit_job(VideoGenRequest(prompt="no wf", mode="t2v", duration_sec=5))
        with pytest.raises(SecurityViolationError, match="workflow"):
            await rp.submit_job(
                VideoGenRequest(
                    prompt="empty wf", mode="t2v", duration_sec=5, provider_params={"workflow": {}}
                )
            )

        for role in ("first_frame", "reference_image", "last_frame", "source_video"):
            with pytest.raises(SecurityViolationError):
                rp.validate_request(
                    VideoGenRequest(
                        prompt="ssrf",
                        mode="i2v" if role != "source_video" else "v2v",
                        duration_sec=5,
                        conditioning=[
                            ConditioningInput(
                                role=role,  # type: ignore[arg-type]
                                ref="https://private.internal.example/a.png",
                                mime_type="image/png",
                            )
                        ],
                        provider_params={"workflow": valid_wf},
                    )
                )
        with pytest.raises(SecurityViolationError):
            rp.validate_request(
                VideoGenRequest(
                    prompt="bad param url",
                    mode="t2v",
                    duration_sec=5.0,
                    provider_params={"image_url": "http://127.0.0.1/a.png"},
                )
            )

        sub = await rp.submit_job(
            VideoGenRequest(
                prompt="runpod v5",
                mode="i2v",
                duration_sec=5,
                conditioning=[
                    ConditioningInput(
                        role="first_frame",
                        ref="https://cdn.example.com/start.png",
                        mime_type="image/png",
                    ),
                    ConditioningInput(
                        role="last_frame",
                        ref="https://cdn.example.com/end.png",
                        mime_type="image/png",
                    ),
                ],
                provider_params={"workflow": valid_wf},
            )
        )
        sent_input = sent_bodies[0]["input"]
        assert sent_input["mode"] == "i2v"
        assert isinstance(sent_input["images"], list) and len(sent_input["images"]) == 2
        assert base64.b64decode(sent_input["images"][0]["image"], validate=True) == start_png
        assert base64.b64decode(sent_input["images"][1]["image"], validate=True) == end_png
        assert sent_input["image_url"] == "https://cdn.example.com/start.png"
        assert sent_input["tail_image_url"] == "https://cdn.example.com/end.png"

        p_s3 = await rp.poll_job(sub)
        assert p_s3.status == "succeeded" and p_s3.download_url == "https://s3.runpod.net/clip_0001.mp4"
        p_b64 = await rp.poll_job(sub)
        assert p_b64.status == "succeeded" and p_b64.download_url is None
        assert p_b64.raw_metadata["output_images"][0]["type"] == "base64"
        assert (await rp.poll_job(sub)).download_url == "https://s3/f.mp4"
        assert (await rp.poll_job(sub)).download_url == "https://s3.runpod.net/plain.mp4"
        assert (await rp.poll_job(sub)).download_url is None

        # Cancel fallback URL when poll_cursor omits cancel_url
        assert (
            await rp.cancel_job(
                SubmittedJob(provider_id="runpod_comfy", remote_job_id="rp-e1", poll_cursor={})
            )
            is True
        )
    finally:
        await client.aclose()
