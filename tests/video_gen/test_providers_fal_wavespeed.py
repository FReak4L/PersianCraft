"""Fal.ai and WaveSpeed provider adapters plus shared cloud adapter error-path tests."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.plugins import MediaProvider
from persiancraft.providers.video_gen.base import VideoGenProvider
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.higgsfield import HiggsfieldVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import RunpodComfyVideoProvider
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    route_manifest_beats,
)

from ._helpers import isolated_settings


@pytest.mark.asyncio
async def test_fal_adapter_key_auth_poll_cursor_and_l1_l2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAL_KEY", "fal_id_123456:fal_secret_abcdef")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    seen_auth: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        if request.url.path == "/v1/models/pricing":
            return httpx.Response(
                200,
                json={"prices": [{"unit_price": "0.07", "unit": "second"}]},
            )
        if request.url.path == "/v1/models/requests":
            return httpx.Response(200, json={"items": []})
        if request.method == "POST" and request.url.host == "queue.fal.run":
            return httpx.Response(
                202,
                json={
                    "request_id": "fal-req-77",
                    "status_url": "https://queue.fal.run/m/requests/fal-req-77/status",
                    "response_url": "https://queue.fal.run/m/requests/fal-req-77",
                    "cancel_url": "https://queue.fal.run/m/requests/fal-req-77/cancel",
                },
            )
        if request.url.path.endswith("/status"):
            return httpx.Response(200, json={"status": "COMPLETED"})
        if request.url.path.endswith("/fal-req-77"):
            return httpx.Response(
                200,
                json={"video": {"url": "https://v3.fal.media/files/out.mp4"}},
            )
        if request.method == "PUT" and request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={"cancelled": True})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=client)
        assert isinstance(fal, MediaProvider)
        assert isinstance(fal, VideoGenProvider)
        assert fal.config.retention_ttl_s == 3600

        l1 = await fal.probe_l1()
        assert l1.ok is True and l1.auth_verified is True and l1.credits_spent == 0
        assert all(a == "Key fal_id_123456:fal_secret_abcdef" for a in seen_auth)

        req = VideoGenRequest(
            prompt="turboprop blades rotating",
            mode="i2v",
            duration_sec=5.0,
            generate_audio=True,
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
        )
        l2 = await fal.estimate_l2(req, live_estimate=True)
        assert l2.source == "live_estimate_api"
        assert l2.estimated_usd == Decimal("0.350000")

        sub = await fal.submit_job(req)
        assert sub.poll_cursor["status_url"].endswith("/status")
        assert sub.poll_cursor["response_url"].endswith("/fal-req-77")

        # Restart-safe poll from serialized SubmittedJob
        rehydrated = sub.model_validate_json(sub.model_dump_json())
        poll = await fal.poll_job(rehydrated)
        assert poll.status == "succeeded"
        assert poll.download_url == "https://v3.fal.media/files/out.mp4"
        assert poll.download_url_expires_at is not None
        assert await fal.cancel_job(rehydrated) is True
    finally:
        await client.aclose()

    # Fal /v1/models/pricing is key-enforced: 200 verifies auth; 401 rejects cleanly
    c_ok = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"prices": []}))
    )
    c_401 = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(401)))
    try:
        f2 = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_ok)
        res2 = await f2.probe_l1()
        assert res2.ok is True and res2.auth_verified is True

        f3 = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_401)
        res3 = await f3.probe_l1()
        assert res3.ok is False and res3.auth_verified is False

        # Fal T2V selects supported text-to-video model; rejects I2V-only model without image
        t2v_est = await f2.estimate_l2(
            VideoGenRequest(prompt="engine cutaway", mode="t2v", duration_sec=5.0),
            live_estimate=False,
        )
        assert t2v_est.model_id == "fal-ai/kling-video/v2.1/master/text-to-video"
        with pytest.raises(ValueError, match="does not support mode"):
            await f2.estimate_l2(
                VideoGenRequest(
                    prompt="bad",
                    mode="t2v",
                    model_id="fal-ai/kling-video/v2.1/standard/image-to-video",
                    duration_sec=5.0,
                )
            )
    finally:
        await c_ok.aclose()
        await c_401.aclose()

    # Fal live pricing rejects non-USD currency, unknown units, and NaN -> falls back to rate card
    t2v_mid = "fal-ai/kling-video/v2.1/master/text-to-video"
    for bad_price_row in (
        {"endpoint_id": t2v_mid, "unit_price": "0.10", "unit": "second", "currency": "EUR"},
        {"endpoint_id": t2v_mid, "unit_price": "0.10", "unit": "megapixel", "currency": "USD"},
        {"endpoint_id": t2v_mid, "unit_price": "NaN", "unit": "second", "currency": "USD"},
    ):
        pricing_hits: list[str] = []

        def _bp_handler(
            r: httpx.Request,
            row: dict[str, Any] = bad_price_row,
            hits: list[str] = pricing_hits,
        ) -> httpx.Response:
            hits.append(f"{r.url.path}?{r.url.query.decode()}")
            return httpx.Response(200, json={"prices": [row]})

        c_badp = httpx.AsyncClient(transport=httpx.MockTransport(_bp_handler))
        try:
            f_bp = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_badp)
            est_bp = await f_bp.estimate_l2(
                VideoGenRequest(prompt="test", mode="t2v", duration_sec=5.0),
                live_estimate=True,
            )
            assert est_bp.source == "rate_card"
            assert len(pricing_hits) == 1
            assert "/v1/models/pricing" in pricing_hits[0]
            assert "text-to-video" in pricing_hits[0]
        finally:
            await c_badp.aclose()


@pytest.mark.asyncio
async def test_wavespeed_adapter_balance_fallback_and_zero_post_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-wavespeed-" + "00000000")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    post_attempts = [0]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v3/balance":
            return httpx.Response(200, json={"data": {"balance": "42.50"}})
        if request.method == "POST":
            post_attempts[0] += 1
            if "fail503" in request.content.decode():
                return httpx.Response(503, text="upstream busy")
            return httpx.Response(
                201,
                json={
                    "data": {
                        "id": "ws-pred-11",
                        "urls": {"get": "https://api.wavespeed.ai/api/v3/predictions/ws-pred-11/result"},
                    }
                },
            )
        if request.url.path.endswith("/result"):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "outputs": ["https://cdn.wavespeed.ai/out.mp4"],
                        "cost_usd": "0.25",
                    }
                },
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=client)
        assert ws.config.retention_ttl_s == 86400
        l1 = await ws.probe_l1()
        assert l1.ok is True and l1.auth_verified is True
        assert l1.details["balance"] == "42.50"

        req = VideoGenRequest(prompt="cutaway battery cell", mode="t2v", duration_sec=5.0)
        l2 = await ws.estimate_l2(req)
        assert l2.model_id == "wavespeed-ai/wan-2.2/t2v-720p"
        assert l2.estimated_usd == Decimal("0.300000")

        # Validate WaveSpeed Wan 2.2 constraints: duration in {5, 8} and image required for I2V
        with pytest.raises(ValueError, match="5 or 8"):
            await ws.estimate_l2(
                VideoGenRequest(prompt="bad dur", mode="t2v", duration_sec=6.0)
            )
        with pytest.raises(ValueError, match="requires a first_frame"):
            await ws.estimate_l2(
                VideoGenRequest(
                    prompt="missing img",
                    mode="i2v",
                    model_id="wavespeed-ai/wan-2.2/i2v-720p",
                    duration_sec=5.0,
                )
            )

        # Non-idempotent POST MUST NOT auto-retry on 503!
        with pytest.raises(RuntimeError, match="HTTP 503"):
            await ws.submit_job(
                VideoGenRequest(prompt="fail503 trigger", mode="t2v", duration_sec=5.0)
            )
        assert post_attempts[0] == 1

        sub = await ws.submit_job(req)
        poll = await ws.poll_job(sub)
        assert poll.status == "succeeded"
        assert poll.download_url == "https://cdn.wavespeed.ai/out.mp4"
        assert poll.actual_cost_usd == Decimal("0.25")
    finally:
        await client.aclose()

    # /api/v3/balance 404 -> public /api/v3/models fallback with auth_verified=False
    c_fb = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(404)
            if r.url.path == "/api/v3/balance"
            else httpx.Response(200, json={"models": []})
        )
    )
    try:
        ws_fb = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_fb)
        res_fb = await ws_fb.probe_l1()
        assert res_fb.ok is True and res_fb.auth_verified is False
    finally:
        await c_fb.aclose()


@pytest.mark.asyncio
async def test_goal2_adapter_error_paths_unconfigured_and_local_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Clear all 4 cloud keys BEFORE constructing Settings -> L1 returns configured=False
    for env_k in ("FAL_KEY", "WAVESPEED_API_KEY", "HIGGSFIELD_API_KEY", "RUNPOD_API_KEY"):
        monkeypatch.delenv(env_k, raising=False)
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/comfyui"}
    )
    offline_resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    req = VideoGenRequest(
        prompt="cutaway test",
        mode="i2v",
        duration_sec=5.0,
        negative_prompt="blurry",
        seed=9,
        conditioning=[
            ConditioningInput(
                role="first_frame",
                ref="https://cdn.example.com/f.png",
                mime_type="image/png",
            ),
            ConditioningInput(
                role="source_video",
                ref="https://cdn.example.com/s.mp4",
                mime_type="video/mp4",
            ),
        ],
    )
    req_rp = req.model_copy(
        update={
            "provider_params": {
                "workflow": {"1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}}
            }
        }
    )

    for cls, pid in (
        (FalVideoProvider, "fal"),
        (WavespeedVideoProvider, "wavespeed"),
        (HiggsfieldVideoProvider, "higgsfield"),
        (RunpodComfyVideoProvider, "runpod_comfy"),
    ):
        adapter = cls(cat.providers[pid], cfg)
        l1 = await adapter.probe_l1()
        assert l1.ok is False and l1.configured is False and l1.credits_spent == 0
        with pytest.raises(RuntimeError, match="not configured"):
            await adapter.submit_job(req)

    # Exercise 401/500/fallback/in-progress branches on Fal, Wavespeed, Higgsfield, RunPod
    monkeypatch.setenv("FAL_KEY", "test-fal-id:" + "00000000")
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-ws-" + "11111111")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-id:test-hf-" + "11111111")
    monkeypatch.setenv("RUNPOD_API_KEY", "test-rp-" + "11111111")
    cfg_authed = isolated_settings(tmp_path)

    # 401 auth failures across all 4 providers
    c401 = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(401)))
    try:
        for cls, pcfg, kw in (
            (FalVideoProvider, cat.providers["fal"], {}),
            (WavespeedVideoProvider, cat.providers["wavespeed"], {}),
            (HiggsfieldVideoProvider, cat.providers["higgsfield"], {}),
            (RunpodComfyVideoProvider, rp_cfg, {"resolver": offline_resolver}),
        ):
            ad = cls(pcfg, cfg_authed, http_client=c401, **kw)
            r = await ad.probe_l1()
            assert r.ok is False and r.auth_verified is False
    finally:
        await c401.aclose()

    # 500 server error & fallback branches
    c500 = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(500)))
    try:
        for cls, pcfg, kw, submit_r in (
            (FalVideoProvider, cat.providers["fal"], {}, req),
            (WavespeedVideoProvider, cat.providers["wavespeed"], {}, req),
            (HiggsfieldVideoProvider, cat.providers["higgsfield"], {}, req),
            (RunpodComfyVideoProvider, rp_cfg, {"resolver": offline_resolver}, req_rp),
        ):
            ad = cls(pcfg, cfg_authed, http_client=c500, **kw)
            ad._timeout_profile = ad._timeout_profile.__class__(
                retry_max_attempts=0, retry_base_s=0.001, retry_cap_s=0.001
            )
            r = await ad.probe_l1()
            assert r.ok is False
            with pytest.raises(RuntimeError):
                await ad.submit_job(submit_r)
        fal_500 = FalVideoProvider(cat.providers["fal"], cfg_authed, http_client=c500)
        fal_500._timeout_profile = fal_500._timeout_profile.__class__(
            retry_max_attempts=0, retry_base_s=0.001, retry_cap_s=0.001
        )
        est_fb = await fal_500.estimate_l2(req, live_estimate=True)
        assert est_fb.source == "rate_card"
    finally:
        await c500.aclose()

    # Higgsfield L1 404 -> public /v1/models fallback + nested moderation.nsfw=True + submit/poll
    def _hf_fb(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/jobs" and request.method == "GET":
            return httpx.Response(404)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/requests/mod-nsfw/status":
            return httpx.Response(200, json={"status": "completed", "moderation": {"nsfw": True}})
        if request.url.path == "/requests/inprog/status":
            return httpx.Response(200, json={"status": "in_progress"})
        return httpx.Response(404)

    c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_hf_fb))
    try:
        hf = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg_authed, http_client=c_hf)
        l1_fb = await hf.probe_l1()
        assert l1_fb.ok is True and l1_fb.auth_verified is False
        from persiancraft.providers.video_gen.models import SubmittedJob

        p_nsfw = await hf.poll_job(
            SubmittedJob(
                provider_id="higgsfield",
                remote_job_id="mod-nsfw",
                poll_cursor={"status_url": "https://api.higgsfield.ai/requests/mod-nsfw/status"},
            )
        )
        assert p_nsfw.status == "nsfw_blocked"
        p_run = await hf.poll_job(
            SubmittedJob(
                provider_id="higgsfield",
                remote_job_id="inprog",
                poll_cursor={"status_url": "https://api.higgsfield.ai/requests/inprog/status"},
            )
        )
        assert p_run.status == "running"
    finally:
        await c_hf.aclose()

    # Fal IN_PROGRESS poll & RunPod estimate_l2 workflow check & videos list extraction
    def _fal_run(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/pricing":
            return httpx.Response(401)
        return httpx.Response(200, json={"status": "IN_PROGRESS"})

    c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_run))
    try:
        f_ad = FalVideoProvider(cat.providers["fal"], cfg_authed, http_client=c_fal)
        l1_401 = await f_ad.probe_l1()
        assert l1_401.ok is False and "401" in (l1_401.error or "")
        from persiancraft.providers.video_gen.models import SubmittedJob

        pr = await f_ad.poll_job(
            SubmittedJob(
                provider_id="fal",
                remote_job_id="r1",
                poll_cursor={"status_url": "https://queue.fal.run/m/requests/r1/status"},
            )
        )
        assert pr.status == "running"
    finally:
        await c_fal.aclose()

    # RunPod estimate_l2 validates workflow & poll extracts output.videos[0].url
    rp_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "output": {"videos": [{"url": "https://cdn.runpod.net/list.mp4"}]},
                },
            )
        )
    )
    try:
        rp = RunpodComfyVideoProvider(
            rp_cfg, cfg_authed, http_client=rp_client, resolver=offline_resolver
        )
        est_rp = await rp.estimate_l2(
            VideoGenRequest(
                prompt="ok",
                mode="t2v",
                duration_sec=4.0,
                provider_params={
                    "workflow": {
                        "1": {"class_type": "EmptyLatentImage", "inputs": {"batch_size": 1}}
                    }
                },
            )
        )
        assert est_rp.estimated_credits > 0
        from persiancraft.providers.video_gen.models import SubmittedJob

        p_list = await rp.poll_job(
            SubmittedJob(
                provider_id="runpod_comfy",
                remote_job_id="rp2",
                poll_cursor={"status_url": "https://api.runpod.ai/v2/comfyui/status/rp2"},
            )
        )
        assert p_list.download_url == "https://cdn.runpod.net/list.mp4"
    finally:
        await rp_client.aclose()

    # router_policy free_local passthrough
    local_dec = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="b_loc",
                request=VideoGenRequest(prompt="blender plate", mode="t2v", duration_sec=4.0),
                requested_provider="blender_local",
            )
        ],
        policy=cat.routing_policy,
        providers=cat.providers,
    )
    assert local_dec[0].assigned_provider == "blender_local"
    assert local_dec[0].consumes_ai_quota is False
