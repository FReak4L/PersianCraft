"""Higgsfield and RunPod ComfyUI provider adapters, deadlines, batch guard, and V2V checks."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.security import SecurityViolationError
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest
from persiancraft.providers.video_gen.providers.higgsfield import HiggsfieldVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    RUNPOD_POLL_CAP_S,
    RUNPOD_QUEUE_DEADLINE_S,
    RunpodComfyVideoProvider,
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
        assert (await hf.estimate_l2(req)).estimated_usd == Decimal("0.400000")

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
        assert poll.actual_cost_usd == Decimal("0.060000")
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

    jenca_two = cat.providers["jenca"].model_copy(
        update={
            "default_model": "jenca-v2-new",
            "pricing": {
                "jenca-v1-old": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.04"), supported_modes=["t2v"]
                ),
                "jenca-v2-new": VideoProviderModelPricing(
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
                requested_provider="jenca",
            )
        ],
        policy=cat.routing_policy,
        providers={**cat.providers, "jenca": jenca_two},
    )
    assert decs_m[0].model_id == "jenca-v2-new"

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
