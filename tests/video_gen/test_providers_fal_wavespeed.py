"""Fal.ai and WaveSpeed Dec-2026 provider adapters, audio-off enforcement, clamping & keyframes."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.plugins import MediaProvider
from persiancraft.core.security import SecurityViolationError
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
    seen_payloads: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        if request.url.path == "/v1/models/pricing":
            return httpx.Response(
                200,
                json={"prices": [{"unit_price": "0.07", "unit": "second"}]},
            )
        if request.method == "POST" and request.url.host == "queue.fal.run":
            seen_payloads.append((request.url.path, json.loads(request.content.decode("utf-8"))))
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

        # Audio-on I2V resolves Kling 2.6 Pro ($0.14/s rate card; live response omits audio price)
        # -> MUST keep audio-inclusive rate-card estimate ($0.70), never base-only $0.35!
        req_audio = VideoGenRequest(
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
        l2 = await fal.estimate_l2(req_audio, live_estimate=True)
        assert l2.source == "rate_card"
        assert l2.model_id == "fal-ai/kling-video/v2.6/pro/image-to-video"
        assert l2.estimated_usd == Decimal("0.700000")  # 5s * $0.14/s audio-inclusive card
        assert any("audio" in w.lower() for w in l2.warnings)
        l2_card = await fal.estimate_l2(req_audio, live_estimate=False)
        assert l2_card.estimated_usd == Decimal("0.700000")  # 5s * $0.14/s with audio
        l2_silent_live = await fal.estimate_l2(
            req_audio.model_copy(
                update={
                    "model_id": "fal-ai/kling-video/v2.6/pro/image-to-video",
                    "generate_audio": False,
                }
            ),
            live_estimate=True,
        )
        assert l2_silent_live.source == "live_estimate_api"
        assert l2_silent_live.estimated_usd == Decimal("0.350000")

        sub = await fal.submit_job(req_audio)
        assert sub.poll_cursor["status_url"].endswith("/status")
        assert sub.poll_cursor["response_url"].endswith("/fal-req-77")
        assert seen_payloads[-1][1]["generate_audio"] is True

        # CRITICAL: Silent Kling 2.6 Pro T2V MUST explicitly send generate_audio: False
        # and clamp <= 5.5s (5.3s) to "5" (never "10")!
        req_silent_53 = VideoGenRequest(
            prompt="silent turbine cutaway",
            mode="t2v",
            duration_sec=5.3,
            generate_audio=False,
        )
        est_53 = await fal.estimate_l2(req_silent_53, live_estimate=False)
        assert est_53.model_id == "fal-ai/kling-video/v2.6/pro/text-to-video"
        assert est_53.estimated_usd == Decimal("0.350000")  # 5 * $0.07/s (NOT 10s!)
        await fal.submit_job(req_silent_53)
        t2v_path, t2v_body = seen_payloads[-1]
        assert t2v_path.endswith("/fal-ai/kling-video/v2.6/pro/text-to-video")
        assert t2v_body["duration"] == "5"
        assert "generate_audio" in t2v_body and t2v_body["generate_audio"] is False

        # Silent Kling 2.6 Pro I2V explicitly sends generate_audio: False
        await fal.submit_job(
            VideoGenRequest(
                prompt="silent pro i2v",
                mode="i2v",
                model_id="fal-ai/kling-video/v2.6/pro/image-to-video",
                duration_sec=5.0,
                generate_audio=False,
                conditioning=[
                    ConditioningInput(
                        role="first_frame",
                        ref="https://cdn.example.com/start.png",
                        mime_type="image/png",
                    )
                ],
            )
        )
        assert seen_payloads[-1][1]["generate_audio"] is False

        # Silent default Fal I2V uses Kling 2.5 Turbo ($0.042/s)
        est_turbo = await fal.estimate_l2(
            VideoGenRequest(
                prompt="turbo i2v",
                mode="i2v",
                duration_sec=5.3,
                generate_audio=False,
                conditioning=[
                    ConditioningInput(
                        role="first_frame",
                        ref="https://cdn.example.com/start.png",
                        mime_type="image/png",
                    )
                ],
            ),
            live_estimate=False,
        )
        assert est_turbo.model_id == "fal-ai/kling-video/v2.5-turbo/standard/image-to-video"
        assert est_turbo.estimated_usd == Decimal("0.210000")  # 5 * $0.042/s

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

        # Fal T2V selects Kling 2.6 Pro T2V; rejects I2V-only model for T2V & >10s duration
        t2v_est = await f2.estimate_l2(
            VideoGenRequest(prompt="engine cutaway", mode="t2v", duration_sec=5.0),
            live_estimate=False,
        )
        assert t2v_est.model_id == "fal-ai/kling-video/v2.6/pro/text-to-video"
        with pytest.raises(ValueError, match="does not support mode"):
            await f2.estimate_l2(
                VideoGenRequest(
                    prompt="bad",
                    mode="t2v",
                    model_id="fal-ai/kling-video/v2.5-turbo/standard/image-to-video",
                    duration_sec=5.0,
                )
            )
        with pytest.raises(ValueError, match="5 or 10"):
            await f2.estimate_l2(
                VideoGenRequest(prompt="too long", mode="t2v", duration_sec=12.0)
            )
    finally:
        await c_ok.aclose()
        await c_401.aclose()

    # Fal live pricing rejects non-USD currency, unknown units, and NaN -> falls back to rate card
    t2v_mid = "fal-ai/kling-video/v2.6/pro/text-to-video"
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
async def test_wavespeed_adapter_wan22_ultrafast_wan26_audio_off_and_zero_post_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-wavespeed-" + "00000000")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    post_attempts = [0]
    sent_requests: list[tuple[str, dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v3/balance":
            return httpx.Response(200, json={"data": {"balance": "42.50"}})
        if request.method == "POST":
            post_attempts[0] += 1
            body_json = json.loads(request.content.decode("utf-8"))
            sent_requests.append((request.url.path, body_json))
            if "fail503" in body_json.get("prompt", ""):
                return httpx.Response(503, text="upstream busy")
            return httpx.Response(
                201,
                json={
                    "data": {
                        "id": "ws-pred-11",
                        "urls": {
                            "get": "https://api.wavespeed.ai/api/v3/predictions/ws-pred-11/result"
                        },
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
                        "cost_usd": "0.10",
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

        # Default T2V uses Wan 2.2 ultra-fast ($0.02/s), clamps 5.3s -> 5s, sends size "720*1280"
        req_t2v = VideoGenRequest(
            prompt="cutaway battery cell", mode="t2v", duration_sec=5.3, width=1080, height=1920
        )
        l2 = await ws.estimate_l2(req_t2v)
        assert l2.model_id == "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
        assert l2.estimated_usd == Decimal("0.100000")

        # Validate WaveSpeed Wan 2.2 max duration (>8s rejected) and image required for I2V
        with pytest.raises(ValueError, match="5 or 8"):
            await ws.estimate_l2(
                VideoGenRequest(prompt="bad dur", mode="t2v", duration_sec=9.0)
            )
        with pytest.raises(ValueError, match="requires a first_frame"):
            await ws.estimate_l2(
                VideoGenRequest(
                    prompt="missing img",
                    mode="i2v",
                    model_id="wavespeed-ai/wan-2.2/i2v-720p-ultra-fast",
                    duration_sec=5.0,
                )
            )

        # Non-idempotent POST MUST NOT auto-retry on 503!
        with pytest.raises(RuntimeError, match="HTTP 503"):
            await ws.submit_job(
                VideoGenRequest(prompt="fail503 trigger", mode="t2v", duration_sec=5.0)
            )
        assert post_attempts[0] == 1

        sub = await ws.submit_job(req_t2v)
        t2v_path, t2v_body = sent_requests[-1]
        assert t2v_path.endswith("/api/v3/wavespeed-ai/wan-2.2/t2v-720p-ultra-fast")
        assert t2v_body["size"] == "720*1280"
        assert t2v_body["duration"] == 5

        # I2V Wan 2.2 ultra-fast omits "size"
        await ws.submit_job(
            VideoGenRequest(
                prompt="i2v battery cell",
                mode="i2v",
                duration_sec=5.0,
                conditioning=[
                    ConditioningInput(
                        role="first_frame",
                        ref="https://cdn.example.com/k.png",
                        mime_type="image/png",
                    )
                ],
            )
        )
        i2v_path, i2v_body = sent_requests[-1]
        assert i2v_path.endswith("/api/v3/wavespeed-ai/wan-2.2/i2v-720p-ultra-fast")
        assert "size" not in i2v_body
        assert i2v_body["image"] == "https://cdn.example.com/k.png"

        # CRITICAL: Odd duration (3s, 6s, 7s, 9s) I2V resolves alibaba/wan-2.6/image-to-video-flash
        # ($0.025/s audio-off) and ALWAYS explicitly sends "generate_audio": False!
        req_odd = VideoGenRequest(
            prompt="odd duration kinetic zoom",
            mode="i2v",
            duration_sec=6.0,
            generate_audio=False,
            conditioning=[
                ConditioningInput(
                    role="first_frame",
                    ref="https://cdn.example.com/k.png",
                    mime_type="image/png",
                )
            ],
        )
        l2_odd = await ws.estimate_l2(req_odd)
        assert l2_odd.model_id == "alibaba/wan-2.6/image-to-video-flash"
        assert l2_odd.estimated_usd == Decimal("0.150000")  # 6 * $0.025/s
        await ws.submit_job(req_odd)
        odd_path, odd_body = sent_requests[-1]
        assert odd_path.endswith("/api/v3/alibaba/wan-2.6/image-to-video-flash")
        assert "size" not in odd_body
        assert odd_body["duration"] == 6
        assert "generate_audio" in odd_body and odd_body["generate_audio"] is False

        # Audio-on Wan 2.6 Flash bills $0.075/s and sends generate_audio: True
        l2_odd_aud = await ws.estimate_l2(req_odd.model_copy(update={"generate_audio": True}))
        assert l2_odd_aud.estimated_usd == Decimal("0.450000")  # 6 * $0.075/s
        l2_5s_aud = await ws.estimate_l2(
            req_odd.model_copy(
                update={
                    "model_id": "alibaba/wan-2.6/image-to-video-flash",
                    "duration_sec": 5.0,
                    "generate_audio": True,
                }
            )
        )
        assert l2_5s_aud.estimated_usd == Decimal("0.375000")  # 5 * $0.075/s
        l2_5s_silent = await ws.estimate_l2(
            req_odd.model_copy(
                update={
                    "model_id": "alibaba/wan-2.6/image-to-video-flash",
                    "duration_sec": 5.0,
                    "generate_audio": False,
                }
            )
        )
        assert l2_5s_silent.estimated_usd == Decimal("0.125000")  # 5 * $0.025/s

        # Wan 2.6 Flash rejects out-of-range duration (<2s or >15s)
        with pytest.raises(ValueError, match="2-15"):
            await ws.estimate_l2(
                req_odd.model_copy(
                    update={
                        "model_id": "alibaba/wan-2.6/image-to-video-flash",
                        "duration_sec": 16.0,
                    }
                )
            )

        poll = await ws.poll_job(sub)
        assert poll.status == "succeeded"
        assert poll.download_url == "https://cdn.wavespeed.ai/out.mp4"
        assert poll.actual_cost_usd == Decimal("0.10")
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
async def test_generate_keyframe_fal_and_wavespeed_offline_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FLUX Schnell keyframe generation works offline on both Fal (sync+queued) and WaveSpeed."""
    monkeypatch.setenv("FAL_KEY", "fal_kf_id:fal_kf_secret")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_kf_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Fal sync + queued response_url keyframe generation
    fal_calls: list[tuple[str, str]] = []

    def _fal_kf_handler(request: httpx.Request) -> httpx.Response:
        fal_calls.append((request.method, request.url.path))
        if request.method == "POST" and "queued-kf" in request.content.decode("utf-8"):
            return httpx.Response(
                202,
                json={
                    "request_id": "kf-q-1",
                    "response_url": "https://queue.fal.run/fal-ai/flux/requests/kf-q-1",
                },
            )
        if request.method == "GET" and request.url.path.endswith("/kf-q-1/status"):
            return httpx.Response(200, json={"status": "COMPLETED"})
        if request.method == "GET" and request.url.path.endswith("/kf-q-1"):
            return httpx.Response(
                200, json={"images": [{"url": "https://v3.fal.media/kf_queued.png"}]}
            )
        return httpx.Response(200, json={"images": [{"url": "https://v3.fal.media/kf_sync.png"}]})

    c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_kf_handler))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_fal)
        kf_sync = await fal.generate_keyframe("hero watch macro", aspect_ratio="9:16", seed=17)
        assert kf_sync["provider_id"] == "fal"
        assert kf_sync["model_id"] == "fal-ai/flux/schnell"
        assert kf_sync["image_url"] == "https://v3.fal.media/kf_sync.png"
        assert kf_sync["cost_usd"] == Decimal("0.003")
        assert kf_sync["seed"] == 17

        kf_q = await fal.generate_keyframe("queued-kf hero frame", aspect_ratio="16:9")
        assert kf_q["image_url"] == "https://v3.fal.media/kf_queued.png"

        with pytest.raises(ValueError, match="non-empty"):
            await fal.generate_keyframe("   ")
    finally:
        await c_fal.aclose()

    # 2. WaveSpeed sync + polled keyframe generation
    def _ws_kf_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "polled-kf" in request.content.decode("utf-8"):
            return httpx.Response(
                201,
                json={
                    "data": {
                        "id": "ws-kf-1",
                        "urls": {
                            "get": "https://api.wavespeed.ai/api/v3/predictions/ws-kf-1/result"
                        },
                    }
                },
            )
        if request.method == "GET" and request.url.path.endswith("/ws-kf-1/result"):
            return httpx.Response(
                200, json={"data": {"outputs": ["https://cdn.wavespeed.ai/kf_polled.png"]}}
            )
        return httpx.Response(
            200, json={"data": {"outputs": ["https://cdn.wavespeed.ai/kf_sync.png"]}}
        )

    c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_kf_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_ws)
        ws_sync = await ws.generate_keyframe("studio bottle shot", width=1080, height=1920, seed=5)
        assert ws_sync["provider_id"] == "wavespeed"
        assert ws_sync["image_url"] == "https://cdn.wavespeed.ai/kf_sync.png"
        assert ws_sync["cost_usd"] == Decimal("0.003")

        ws_poll = await ws.generate_keyframe("polled-kf bottle shot", width=1920, height=1080)
        assert ws_poll["image_url"] == "https://cdn.wavespeed.ai/kf_polled.png"

        with pytest.raises(ValueError, match="non-empty"):
            await ws.generate_keyframe("")
    finally:
        await c_ws.aclose()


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


@pytest.mark.asyncio
async def test_wave4_fal_wavespeed_and_base_edge_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover extra audio pricing, keyframe error shapes, poll fallbacks, and base helpers."""
    from persiancraft.providers.video_gen.models import SubmittedJob, VideoProviderModelPricing

    monkeypatch.setenv("FAL_KEY", "fal_edge:secret")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_edge_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Fal extra audio_usd_per_second & audio_price_multipliers + live audio surcharge
    custom_fal_cfg = cat.providers["fal"].model_copy(
        update={
            "pricing": {
                "fal-ai/custom-aud": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.05"),
                    supported_modes=["t2v"],
                    supports_native_audio=True,
                ),
                "fal-ai/custom-mult": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.05"),
                    supported_modes=["t2v"],
                    supports_native_audio=True,
                ),
            },
            "extra": {
                **cat.providers["fal"].extra,
                "audio_usd_per_second": {"fal-ai/custom-aud": "0.10"},
                "audio_price_multipliers": {"fal-ai/custom-mult": "1.5"},
            },
        }
    )

    def _fal_edge_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/pricing":
            ep = request.url.params.get("endpoint_id", "")
            if ep == "fal-ai/custom-aud":
                return httpx.Response(
                    200,
                    json={
                        "prices": [
                            {
                                "endpoint_id": "fal-ai/custom-aud",
                                "unit_price": "0.05",
                                "unit_price_with_audio": "0.11",
                                "unit": "second",
                                "currency": "USD",
                            }
                        ]
                    },
                )
            if ep == "fal-ai/custom-mult":
                return httpx.Response(
                    200, json={"prices": [{"endpoint_id": "other/model", "unit_price": "0.05"}]}
                )
            raise httpx.ConnectError("pricing down")
        if request.method == "POST" and "bad-kf-missing" in request.content.decode("utf-8"):
            return httpx.Response(200, json={"images": []})
        if request.method == "POST" and "kf-by-reqid" in request.content.decode("utf-8"):
            return httpx.Response(202, json={"request_id": "kf-id-9"})
        if request.method == "GET" and request.url.path.endswith("/kf-id-9/status"):
            return httpx.Response(200, json={"status": "COMPLETED"})
        if request.method == "GET" and request.url.path.endswith("/kf-id-9"):
            return httpx.Response(500)
        if request.url.path.endswith("/status-500"):
            return httpx.Response(500)
        if request.url.path.endswith("/status-ok"):
            return httpx.Response(200, json={"status": "COMPLETED"})
        if request.url.path.endswith("/resp-500"):
            return httpx.Response(500)
        if request.url.path.endswith("/resp-vurl"):
            return httpx.Response(200, json={"video_url": "https://v3.fal.media/alt.mp4"})
        return httpx.Response(404)

    c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_edge_handler))
    try:
        fal_e = FalVideoProvider(custom_fal_cfg, cfg, http_client=c_fal)
        fal_e._timeout_profile = fal_e._timeout_profile.__class__(
            retry_max_attempts=0, retry_base_s=0.001, retry_cap_s=0.001
        )
        req_aud = VideoGenRequest(
            prompt="audio test", mode="t2v", model_id="fal-ai/custom-aud", duration_sec=4.0,
            generate_audio=True,
        )
        est_card_aud = await fal_e.estimate_l2(req_aud, live_estimate=False)
        assert est_card_aud.estimated_usd == Decimal("0.400000")
        est_live_aud = await fal_e.estimate_l2(req_aud, live_estimate=True)
        assert est_live_aud.source == "live_estimate_api"
        assert est_live_aud.estimated_usd == Decimal("0.440000")

        req_mult = VideoGenRequest(
            prompt="mult test", mode="t2v", model_id="fal-ai/custom-mult", duration_sec=4.0,
            generate_audio=True,
        )
        est_mult = await fal_e.estimate_l2(req_mult, live_estimate=True)
        assert est_mult.source == "rate_card"
        assert est_mult.estimated_usd == Decimal("0.300000")

        assert await fal_e.prepare_submission(req_aud) is req_aud
        assert fal_e._parse_non_negative_decimal(True) is None
        assert fal_e._parse_non_negative_decimal("bad") is None
        assert fal_e._extract_keyframe_image_url({"images": ["https://v3.fal.media/a.png"]}) == (
            "https://v3.fal.media/a.png"
        )
        assert (
            fal_e._extract_keyframe_image_url({"image": {"url": "https://v3.fal.media/b.png"}})
            == "https://v3.fal.media/b.png"
        )
        assert fal_e._extract_keyframe_image_url({"image_url": "https://v3.fal.media/c.png"}) == (
            "https://v3.fal.media/c.png"
        )

        with pytest.raises(RuntimeError, match="missing HTTPS image url"):
            await fal_e.generate_keyframe("bad-kf-missing")
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await fal_e.generate_keyframe("kf-by-reqid")

        with pytest.raises(RuntimeError, match="missing status_url"):
            await fal_e.poll_job(SubmittedJob(provider_id="fal", remote_job_id="x"))
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await fal_e.poll_job(
                SubmittedJob(
                    provider_id="fal",
                    remote_job_id="x",
                    poll_cursor={"status_url": "https://queue.fal.run/m/status-500"},
                )
            )
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await fal_e.poll_job(
                SubmittedJob(
                    provider_id="fal",
                    remote_job_id="x",
                    poll_cursor={
                        "status_url": "https://queue.fal.run/m/status-ok",
                        "response_url": "https://queue.fal.run/m/resp-500",
                    },
                )
            )
        p_vurl = await fal_e.poll_job(
            SubmittedJob(
                provider_id="fal",
                remote_job_id="x",
                poll_cursor={
                    "status_url": "https://queue.fal.run/m/status-ok",
                    "response_url": "https://queue.fal.run/m/resp-vurl",
                },
            )
        )
        assert p_vurl.download_url == "https://v3.fal.media/alt.mp4"
        assert await fal_e.cancel_job(SubmittedJob(provider_id="fal", remote_job_id="x")) is False
    finally:
        await c_fal.aclose()

    # 2. WaveSpeed non-audio rejection, custom model size, output dict extraction, keyframe errors
    def _ws_edge_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and "kf-empty" in request.content.decode("utf-8"):
            return httpx.Response(200, json={"data": {}})
        if request.method == "POST" and "kf-poll-500" in request.content.decode("utf-8"):
            return httpx.Response(201, json={"data": {"id": "k500"}})
        if request.url.path.endswith("/k500/result"):
            return httpx.Response(500)
        if request.method == "POST" and "missing-id" in request.content.decode("utf-8"):
            return httpx.Response(200, json={"data": {}})
        if request.url.path.endswith("/poll-dict/result"):
            return httpx.Response(
                200,
                json={"data": {"status": "completed", "output": {"video_url": "https://cdn.wavespeed.ai/d.mp4"}}},
            )
        return httpx.Response(500)

    c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_edge_handler))
    try:
        ws_e = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_ws)
        ws_e._timeout_profile = ws_e._timeout_profile.__class__(
            retry_max_attempts=0, retry_base_s=0.001, retry_cap_s=0.001
        )
        with pytest.raises(ValueError, match="native audio"):
            ws_e.validate_request(
                VideoGenRequest(
                    prompt="bad aud",
                    mode="t2v",
                    model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
                    duration_sec=5.0,
                    generate_audio=True,
                )
            )
        with pytest.raises(RuntimeError, match="missing HTTPS image url"):
            await ws_e.generate_keyframe("kf-empty")
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await ws_e.generate_keyframe("kf-poll-500")
        with pytest.raises(RuntimeError, match="missing prediction id"):
            await ws_e.submit_job(
                VideoGenRequest(prompt="missing-id", mode="t2v", duration_sec=5.0)
            )
        p_dict = await ws_e.poll_job(
            SubmittedJob(
                provider_id="wavespeed",
                remote_job_id="poll-dict",
                poll_cursor={"status_url": "https://api.wavespeed.ai/api/v3/predictions/poll-dict/result"},
            )
        )
        assert p_dict.download_url == "https://cdn.wavespeed.ai/d.mp4"
        with pytest.raises(RuntimeError, match="HTTP 500"):
            await ws_e.poll_job(SubmittedJob(provider_id="wavespeed", remote_job_id="k500"))
    finally:
        await c_ws.aclose()


@pytest.mark.asyncio
async def test_r4a_b2_keyframe_url_ssrf_rejection_fal_and_wavespeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B2: Fal & WaveSpeed generate_keyframe() MUST SSRF-validate returned image_url."""
    monkeypatch.setenv("FAL_KEY", "fal_b2:secret")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_b2_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    bad_urls = [
        "https://169.254.169.254/latest/meta-data",
        "https://127.0.0.1/secret.png",
        "https://10.0.0.5/internal.png",
        "https://[::1]/secret.png",
        "https://[::ffff:127.0.0.1]/secret.png",
        "https://[fe80::1%25eth0]/secret.png",
        "https://cdn.fal.ai:8443/kf.png",
        "https://user:pass@cdn.fal.ai/kf.png",
        "https://localhost/kf.png",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://2130706433/kf.png",
        "http://v3.fal.media/kf.png",
    ]

    for bad_url in bad_urls:
        c_fal = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r, u=bad_url: httpx.Response(200, json={"images": [{"url": u}]})
            )
        )
        c_ws = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _r, u=bad_url: httpx.Response(200, json={"data": {"outputs": [u]}})
            )
        )
        try:
            fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_fal)
            ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_ws)
            with pytest.raises(SecurityViolationError):
                await fal.generate_keyframe("ssrf probe")
            with pytest.raises(SecurityViolationError):
                await ws.generate_keyframe("ssrf probe")
        finally:
            await c_fal.aclose()
            await c_ws.aclose()

    # DNS resolution to private/metadata IP is rejected via resolver hook as well
    c_fal_dns = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, json={"images": [{"url": "https://rebind.example.com/kf.png"}]}
            )
        )
    )
    c_ws_dns = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200, json={"data": {"outputs": ["https://rebind.example.com/kf.png"]}}
            )
        )
    )
    try:
        fal_dns = FalVideoProvider(
            cat.providers["fal"],
            cfg,
            http_client=c_fal_dns,
            resolver=lambda _h: ["169.254.169.254"],
        )
        ws_dns = WavespeedVideoProvider(
            cat.providers["wavespeed"],
            cfg,
            http_client=c_ws_dns,
            resolver=lambda _h: ["127.0.0.1"],
        )
        with pytest.raises(SecurityViolationError):
            await fal_dns.generate_keyframe("dns rebind")
        with pytest.raises(SecurityViolationError):
            await ws_dns.generate_keyframe("dns rebind")
    finally:
        await c_fal_dns.aclose()
        await c_ws_dns.aclose()


@pytest.mark.asyncio
async def test_r4a_b4_keyframe_async_queue_polling_fal_and_wavespeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B4: Fal & WaveSpeed generate_keyframe() poll status_url until terminal state."""
    monkeypatch.setenv("FAL_KEY", "fal_b4:secret")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_b4_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Fal polls IN_QUEUE -> IN_PROGRESS -> COMPLETED before calling GET response_url
    fal_seq = iter(["IN_QUEUE", "IN_PROGRESS", "COMPLETED"])
    fal_events: list[str] = []

    def _fal_poll_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            p = body["prompt"]
            if p == "evil-status-url":
                return httpx.Response(
                    202,
                    json={
                        "request_id": "kf-evil",
                        "status_url": "https://evil.example.com/status",
                        "response_url": "https://queue.fal.run/fal-ai/flux/requests/kf-evil",
                    },
                )
            if p == "fail-status":
                return httpx.Response(
                    202,
                    json={
                        "request_id": "kf-fail",
                        "status_url": "https://queue.fal.run/fal-ai/flux/requests/kf-fail/status",
                        "response_url": "https://queue.fal.run/fal-ai/flux/requests/kf-fail",
                    },
                )
            if p == "timeout-status":
                return httpx.Response(
                    202,
                    json={
                        "request_id": "kf-to",
                        "status_url": "https://queue.fal.run/fal-ai/flux/requests/kf-to/status",
                        "response_url": "https://queue.fal.run/fal-ai/flux/requests/kf-to",
                    },
                )
            fal_events.append("POST")
            return httpx.Response(
                202,
                json={
                    "request_id": "kf-async-1",
                    "status_url": "https://queue.fal.run/fal-ai/flux/requests/kf-async-1/status",
                    "response_url": "https://queue.fal.run/fal-ai/flux/requests/kf-async-1",
                },
            )
        if request.url.path.endswith("/kf-async-1/status"):
            st = next(fal_seq)
            fal_events.append(f"STATUS:{st}")
            return httpx.Response(200, json={"status": st})
        if request.url.path.endswith("/kf-async-1"):
            fal_events.append("RESPONSE")
            return httpx.Response(
                200, json={"images": [{"url": "https://v3.fal.media/kf_async_done.png"}]}
            )
        if request.url.path.endswith("/kf-fail/status"):
            return httpx.Response(200, json={"status": "FAILED", "error": "nsfw rejected"})
        if request.url.path.endswith("/kf-to/status"):
            return httpx.Response(200, json={"status": "IN_PROGRESS"})
        return httpx.Response(404)

    c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_poll_handler))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_fal)
        res = await fal.generate_keyframe(
            "async queued frame", poll_interval_s=0.001, max_poll_attempts=5
        )
        assert res["image_url"] == "https://v3.fal.media/kf_async_done.png"
        assert fal_events == [
            "POST",
            "STATUS:IN_QUEUE",
            "STATUS:IN_PROGRESS",
            "STATUS:COMPLETED",
            "RESPONSE",
        ]

        with pytest.raises(SecurityViolationError):
            await fal.generate_keyframe("evil-status-url", poll_interval_s=0.001)
        with pytest.raises(RuntimeError, match="FAILED"):
            await fal.generate_keyframe("fail-status", poll_interval_s=0.001)
        with pytest.raises(TimeoutError):
            await fal.generate_keyframe(
                "timeout-status", poll_interval_s=0.001, max_poll_attempts=2
            )
    finally:
        await c_fal.aclose()

    # 2. WaveSpeed polls created -> processing -> completed; fails cleanly on failed & timeout
    ws_seq = iter(
        [
            {"data": {"status": "created"}},
            {"data": {"status": "processing"}},
            {
                "data": {
                    "status": "completed",
                    "outputs": ["https://cdn.wavespeed.ai/kf_async_done.png"],
                }
            },
        ]
    )
    ws_polls = [0]

    def _ws_poll_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            p = json.loads(request.content.decode("utf-8"))["prompt"]
            if p == "ws-fail":
                return httpx.Response(
                    201,
                    json={
                        "data": {
                            "id": "ws-kf-fail",
                            "urls": {
                                "get": (
                                    "https://api.wavespeed.ai/api/v3/predictions/"
                                    "ws-kf-fail/result"
                                )
                            },
                        }
                    },
                )
            if p == "ws-timeout":
                return httpx.Response(
                    201,
                    json={
                        "data": {
                            "id": "ws-kf-to",
                            "urls": {
                                "get": (
                                    "https://api.wavespeed.ai/api/v3/predictions/"
                                    "ws-kf-to/result"
                                )
                            },
                        }
                    },
                )
            return httpx.Response(
                201,
                json={
                    "data": {
                        "id": "ws-kf-async",
                        "urls": {
                            "get": (
                                "https://api.wavespeed.ai/api/v3/predictions/"
                                "ws-kf-async/result"
                            )
                        },
                    }
                },
            )
        if request.url.path.endswith("/ws-kf-async/result"):
            ws_polls[0] += 1
            return httpx.Response(200, json=next(ws_seq))
        if request.url.path.endswith("/ws-kf-fail/result"):
            return httpx.Response(
                200, json={"data": {"status": "failed", "error": "model error"}}
            )
        if request.url.path.endswith("/ws-kf-to/result"):
            return httpx.Response(200, json={"data": {"status": "processing"}})
        return httpx.Response(404)

    c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_poll_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_ws)
        ws_res = await ws.generate_keyframe(
            "ws async frame", poll_interval_s=0.001, max_poll_attempts=5
        )
        assert ws_res["image_url"] == "https://cdn.wavespeed.ai/kf_async_done.png"
        assert ws_polls[0] == 3

        with pytest.raises(RuntimeError, match="failed"):
            await ws.generate_keyframe("ws-fail", poll_interval_s=0.001)
        with pytest.raises(TimeoutError):
            await ws.generate_keyframe(
                "ws-timeout", poll_interval_s=0.001, max_poll_attempts=2
            )
    finally:
        await c_ws.aclose()


@pytest.mark.asyncio
async def test_r4a_m1_wavespeed_unlisted_model_emits_generate_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m1: Unlisted custom WaveSpeed model emits generate_audio=True when requested."""
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_m1_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    sent_bodies: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            201,
            json={
                "data": {
                    "id": "ws-custom-1",
                    "urls": {
                        "get": "https://api.wavespeed.ai/api/v3/predictions/ws-custom-1/result"
                    },
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=client)
        await ws.submit_job(
            VideoGenRequest(
                prompt="custom model with audio",
                mode="t2v",
                model_id="custom-vendor/nextgen-t2v-audio",
                duration_sec=5.0,
                generate_audio=True,
            )
        )
        assert sent_bodies[-1].get("generate_audio") is True

        await ws.submit_job(
            VideoGenRequest(
                prompt="custom model silent",
                mode="t2v",
                model_id="custom-vendor/nextgen-t2v-audio",
                duration_sec=5.0,
                generate_audio=False,
            )
        )
        assert "generate_audio" not in sent_bodies[-1]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_r4a_m4_base_run_l1_probe_catches_invalid_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """m4: _run_l1_probe wraps _base_url() so allowlist violations return ProbeResult(ok=False)."""
    monkeypatch.setenv("FAL_KEY", "fal_m4:secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    bad_fal_cfg = cat.providers["fal"].model_copy(
        update={"base_url": "https://not-allowlisted.example.com"}
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        fal = FalVideoProvider(bad_fal_cfg, cfg, http_client=client)
        l0 = fal.probe_l0()
        assert l0.ok is False and l0.error is not None

        l1 = await fal.probe_l1()
        assert l1.ok is False
        assert l1.configured is True
        assert l1.auth_verified is False
        assert l1.error is not None
        assert "not-allowlisted.example.com" in l1.error
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_pr47_fix_a_fal_wavespeed_and_base_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for Fal req-id polling/response_url/1e30, WS PNG/status, base model norm."""
    from persiancraft.providers.video_gen.base import resolve_config_model_id
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing

    monkeypatch.setenv("FAL_KEY", "fal_pr47:secret")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_pr47_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Fal request_id-only 202 derives owner/app status_url & polls before fetching result;
    #    completed status response_url overrides synthesized fallback & is allowlist-validated;
    #    live pricing unit_price="1e30" falls back cleanly to rate card.
    reqid_seq = iter(["IN_QUEUE", "COMPLETED"])
    fal_events: list[str] = []

    def _fal_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/pricing":
            return httpx.Response(
                200,
                json={
                    "prices": [
                        {
                            "endpoint_id": "fal-ai/kling-video/v2.6/pro/text-to-video",
                            "unit_price": "1e30",
                            "unit": "second",
                            "currency": "USD",
                        }
                    ]
                },
            )
        if request.method == "POST":
            prompt = json.loads(request.content.decode("utf-8"))["prompt"]
            fal_events.append(f"POST:{prompt}")
            if prompt == "reqid-only":
                return httpx.Response(202, json={"request_id": "kf-only-1"})
            if prompt == "custom-resp-url":
                return httpx.Response(
                    202,
                    json={
                        "request_id": "kf-custom-2",
                        "status_url": "https://queue.fal.run/fal-ai/flux/requests/kf-custom-2/status",
                    },
                )
            if prompt == "evil-resp-url":
                return httpx.Response(
                    202,
                    json={
                        "request_id": "kf-evil-3",
                        "status_url": "https://queue.fal.run/fal-ai/flux/requests/kf-evil-3/status",
                    },
                )
        if request.url.path == "/fal-ai/flux/requests/kf-only-1/status":
            st = next(reqid_seq)
            fal_events.append(f"STATUS:{st}")
            return httpx.Response(202 if st == "IN_QUEUE" else 200, json={"status": st})
        if request.url.path == "/fal-ai/flux/requests/kf-only-1":
            fal_events.append("RESULT:fallback")
            return httpx.Response(
                200, json={"images": [{"url": "https://v3.fal.media/from_reqid.png"}]}
            )
        if request.url.path == "/fal-ai/flux/requests/kf-custom-2/status":
            fal_events.append("STATUS:custom")
            return httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "response_url": "https://queue.fal.run/fal-ai/flux/requests/authoritative-2",
                },
            )
        if request.url.path == "/fal-ai/flux/requests/authoritative-2":
            fal_events.append("RESULT:authoritative")
            return httpx.Response(
                200, json={"images": [{"url": "https://v3.fal.media/authoritative.png"}]}
            )
        if request.url.path == "/fal-ai/flux/requests/kf-evil-3/status":
            return httpx.Response(
                200,
                json={
                    "status": "COMPLETED",
                    "response_url": "https://evil.example.com/steal-key",
                },
            )
        return httpx.Response(404)

    c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_handler))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_fal)
        est_overflow = await fal.estimate_l2(
            VideoGenRequest(prompt="overflow price", mode="t2v", duration_sec=5.0),
            live_estimate=True,
        )
        assert est_overflow.source == "rate_card"
        assert any("unquantizable" in w for w in est_overflow.warnings)

        res_reqid = await fal.generate_keyframe("reqid-only", poll_interval_s=0.001)
        assert res_reqid["image_url"] == "https://v3.fal.media/from_reqid.png"
        assert fal_events == [
            "POST:reqid-only",
            "STATUS:IN_QUEUE",
            "STATUS:COMPLETED",
            "RESULT:fallback",
        ]

        fal_events.clear()
        res_custom = await fal.generate_keyframe("custom-resp-url", poll_interval_s=0.001)
        assert res_custom["image_url"] == "https://v3.fal.media/authoritative.png"
        assert fal_events == [
            "POST:custom-resp-url",
            "STATUS:custom",
            "RESULT:authoritative",
        ]

        with pytest.raises(SecurityViolationError):
            await fal.generate_keyframe("evil-resp-url", poll_interval_s=0.001)
    finally:
        await c_fal.aclose()

    # 2. WaveSpeed keyframe sends output_format="png" & enforces status on submit response
    ws_payloads: list[dict[str, Any]] = []
    ws_poll_hits = [0]

    def _ws_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            ws_payloads.append(body)
            prompt = body["prompt"]
            if prompt == "submit-failed-with-output":
                return httpx.Response(
                    200,
                    json={
                        "data": {
                            "status": "failed",
                            "error": "nsfw",
                            "outputs": ["https://cdn.wavespeed.ai/bad.png"],
                        }
                    },
                )
            if prompt == "submit-pending-with-preview":
                return httpx.Response(
                    201,
                    json={
                        "data": {
                            "id": "ws-pend-1",
                            "status": "processing",
                            "outputs": ["https://cdn.wavespeed.ai/preview.png"],
                            "urls": {
                                "get": (
                                    "https://api.wavespeed.ai/api/v3/predictions/"
                                    "ws-pend-1/result"
                                )
                            },
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "outputs": ["https://cdn.wavespeed.ai/final.png"],
                    }
                },
            )
        if request.url.path.endswith("/ws-pend-1/result"):
            ws_poll_hits[0] += 1
            return httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "outputs": ["https://cdn.wavespeed.ai/after_poll.png"],
                    }
                },
            )
        return httpx.Response(404)

    c_ws = httpx.AsyncClient(transport=httpx.MockTransport(_ws_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_ws)
        ok_kf = await ws.generate_keyframe("normal png frame", poll_interval_s=0.001)
        assert ok_kf["image_url"] == "https://cdn.wavespeed.ai/final.png"
        assert ws_payloads[-1]["output_format"] == "png"

        with pytest.raises(RuntimeError, match="failed"):
            await ws.generate_keyframe("submit-failed-with-output", poll_interval_s=0.001)

        pend_kf = await ws.generate_keyframe("submit-pending-with-preview", poll_interval_s=0.001)
        assert ws_poll_hits[0] == 1
        assert pend_kf["image_url"] == "https://cdn.wavespeed.ai/after_poll.png"

        # 3. Leading-slash WaveSpeed model_id prices canonical row ($0.125 silent / $0.375 audio)
        img_cond = [
            ConditioningInput(
                role="first_frame",
                ref="https://cdn.example.com/start.png",
                mime_type="image/png",
            )
        ]
        est_slash_silent = await ws.estimate_l2(
            VideoGenRequest(
                prompt="slash silent",
                mode="i2v",
                model_id="/alibaba/wan-2.6/image-to-video-flash",
                duration_sec=5.0,
                generate_audio=False,
                conditioning=img_cond,
            )
        )
        assert est_slash_silent.model_id == "alibaba/wan-2.6/image-to-video-flash"
        assert est_slash_silent.estimated_usd == Decimal("0.125000")
        assert not any("fallback pricing" in w for w in est_slash_silent.warnings)

        est_slash_audio = await ws.estimate_l2(
            VideoGenRequest(
                prompt="slash audio",
                mode="i2v",
                model_id="/alibaba/wan-2.6/image-to-video-flash",
                duration_sec=5.0,
                generate_audio=True,
                conditioning=img_cond,
            )
        )
        assert est_slash_audio.model_id == "alibaba/wan-2.6/image-to-video-flash"
        assert est_slash_audio.estimated_usd == Decimal("0.375000")
    finally:
        await c_ws.aclose()

    # 4. resolve_config_model_id picks qualifying non-native alternate over incompatible 8s default
    custom_cfg = cat.providers["wavespeed"].model_copy(
        update={
            "default_model": "short-8s-t2v",
            "pricing": {
                "short-8s-t2v": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.02"),
                    min_duration_sec=5.0,
                    max_duration_sec=8.0,
                    duration_buckets_sec=[5, 8],
                    supported_modes=["t2v"],
                ),
                "long-10s-t2v": VideoProviderModelPricing(
                    usd_per_second=Decimal("0.04"),
                    min_duration_sec=5.0,
                    max_duration_sec=10.0,
                    duration_buckets_sec=[5, 10],
                    supported_modes=["t2v"],
                ),
            },
            "extra": {"t2v_default_model": "short-8s-t2v"},
        }
    )
    resolved_9s = resolve_config_model_id(
        custom_cfg, VideoGenRequest(prompt="9s t2v", mode="t2v", duration_sec=9.0)
    )
    assert resolved_9s == "long-10s-t2v"
    # Native-fit default (5s) still wins first
    resolved_5s = resolve_config_model_id(
        custom_cfg, VideoGenRequest(prompt="5s t2v", mode="t2v", duration_sec=5.0)
    )
    assert resolved_5s == "short-8s-t2v"


@pytest.mark.asyncio
async def test_pr47_r2_a_fal_audio_live_pricing_overflow_and_wavespeed_keyframe_usd_flat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 Minor #13 (Fal base-only audio fallback), Fal 1e1000000 Overflow, WS keyframe usd_flat."""
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing

    monkeypatch.setenv("FAL_KEY", "fal_r2a:secret")
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_r2a_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    kling_t2v = "fal-ai/kling-video/v2.6/pro/text-to-video"
    mode_ref = ["base_only"]

    def _fal_pricing_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/pricing":
            if mode_ref[0] == "base_only":
                return httpx.Response(
                    200,
                    json={
                        "prices": [
                            {
                                "endpoint_id": kling_t2v,
                                "unit_price": "0.07",
                                "unit": "second",
                                "currency": "USD",
                            }
                        ]
                    },
                )
            if mode_ref[0] == "with_audio":
                return httpx.Response(
                    200,
                    json={
                        "prices": [
                            {
                                "endpoint_id": kling_t2v,
                                "unit_price": "0.07",
                                "unit_price_with_audio": "0.15",
                                "unit": "second",
                                "currency": "USD",
                            }
                        ]
                    },
                )
            if mode_ref[0] == "overflow":
                return httpx.Response(
                    200,
                    json={
                        "prices": [
                            {
                                "endpoint_id": kling_t2v,
                                "unit_price": "1e1000000",
                                "unit": "second",
                                "currency": "USD",
                            }
                        ]
                    },
                )
        return httpx.Response(404)

    c_fal = httpx.AsyncClient(transport=httpx.MockTransport(_fal_pricing_handler))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_fal)
        req_audio = VideoGenRequest(
            prompt="turbine audio quote",
            mode="t2v",
            model_id=kling_t2v,
            duration_sec=5.0,
            generate_audio=True,
        )

        # Base-only live row with generate_audio=True keeps audio-inclusive rate card ($0.70)
        mode_ref[0] = "base_only"
        est_base_only = await fal.estimate_l2(req_audio, live_estimate=True)
        assert est_base_only.source == "rate_card"
        assert est_base_only.estimated_usd == Decimal("0.700000")
        assert any("audio" in w.lower() for w in est_base_only.warnings)

        # Explicit live audio price is honored when present
        mode_ref[0] = "with_audio"
        est_live_aud = await fal.estimate_l2(req_audio, live_estimate=True)
        assert est_live_aud.source == "live_estimate_api"
        assert est_live_aud.estimated_usd == Decimal("0.750000")

        # Extreme unit_price="1e1000000" triggers decimal.Overflow -> falls back cleanly to card
        mode_ref[0] = "overflow"
        est_ov = await fal.estimate_l2(
            req_audio.model_copy(update={"generate_audio": False}),
            live_estimate=True,
        )
        assert est_ov.source == "rate_card"
        assert est_ov.estimated_usd == Decimal("0.350000")
        assert any("unquantizable" in w for w in est_ov.warnings)
    finally:
        await c_fal.aclose()

    # WaveSpeed keyframe settles at selected model row's configured usd_flat ($0.02) over extra
    ws_kf_cfg = cat.providers["wavespeed"].model_copy(
        update={
            "pricing": {
                **cat.providers["wavespeed"].pricing,
                "wavespeed-ai/flux-schnell": VideoProviderModelPricing(
                    usd_per_second=Decimal("0"),
                    usd_flat=Decimal("0.02"),
                    supported_modes=[],
                    is_keyframe_model=True,
                ),
            },
            "extra": {
                **cat.providers["wavespeed"].extra,
                "keyframe_model": "wavespeed-ai/flux-schnell",
                "keyframe_cost_usd": "0.003",
            },
        }
    )
    c_ws = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "outputs": ["https://cdn.wavespeed.ai/kf_priced.png"],
                    }
                },
            )
        )
    )
    try:
        ws_priced = WavespeedVideoProvider(ws_kf_cfg, cfg, http_client=c_ws)
        kf_res = await ws_priced.generate_keyframe("priced keyframe", poll_interval_s=0.001)
        assert kf_res["model_id"] == "wavespeed-ai/flux-schnell"
        assert kf_res["cost_usd"] == Decimal("0.02")

        # Fallback to extra.keyframe_cost_usd when model row supplies no positive usd_flat
        ws_fallback = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=c_ws)
        kf_fb = await ws_fallback.generate_keyframe("fallback keyframe", poll_interval_s=0.001)
        assert kf_fb["cost_usd"] == Decimal("0.003")
    finally:
        await c_ws.aclose()


@pytest.mark.asyncio
async def test_pr47_r3_a_wavespeed_keyframe_price_router_and_settlement_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 MAJOR #14: Router quote & WaveSpeed settlement share resolve_keyframe_cost_usd."""
    from persiancraft.providers.video_gen.base import resolve_keyframe_cost_usd
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing

    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_r3a_kf_price_secret")
    cfg = isolated_settings(tmp_path, synthesis_kill_switch=True)
    cat = load_video_providers_catalog(cfg)

    # extra.keyframe_model points to a pricing row with usd_flat="0.02" and is_keyframe_model=False
    ws_cfg = cat.providers["wavespeed"].model_copy(
        update={
            "pricing": {
                **cat.providers["wavespeed"].pricing,
                "wavespeed-ai/flux-schnell": VideoProviderModelPricing(
                    usd_per_second=Decimal("0"),
                    usd_flat=Decimal("0.02"),
                    supported_modes=[],
                    is_keyframe_model=False,
                ),
            },
            "extra": {
                **cat.providers["wavespeed"].extra,
                "keyframe_model": "wavespeed-ai/flux-schnell",
                "keyframe_cost_usd": "0.003",
            },
        }
    )
    assert resolve_keyframe_cost_usd(ws_cfg, "wavespeed-ai/flux-schnell") == Decimal("0.02")

    # Router quotes $0.02 keyframe + $0.10 (5s Wan 2.2 I2V) = $0.120000 (NOT $0.103000!)
    routed = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="kf_i2v_pin",
                request=VideoGenRequest(
                    prompt="keyframe quote settlement alignment",
                    mode="t2v",
                    duration_sec=5.0,
                    model_id="wavespeed-ai/wan-2.2/i2v-720p-ultra-fast",
                ),
            )
        ],
        policy=cat.routing_policy,
        providers={"blender_local": cat.providers["blender_local"], "wavespeed": ws_cfg},
        configured_providers={"wavespeed"},
    )
    assert len(routed) == 1
    assert routed[0].assigned_provider == "wavespeed"
    assert routed[0].keyframe_provider_id == "wavespeed"
    assert routed[0].keyframe_model_id == "wavespeed-ai/flux-schnell"
    assert routed[0].keyframe_cost_usd == Decimal("0.02")
    assert routed[0].estimated_usd == Decimal("0.120000")

    # WaveSpeed generate_keyframe settles at the exact same $0.02 cost
    c_ws = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "outputs": ["https://cdn.wavespeed.ai/kf_r3a.png"],
                    }
                },
            )
        )
    )
    try:
        ws_provider = WavespeedVideoProvider(ws_cfg, cfg, http_client=c_ws)
        kf_res = await ws_provider.generate_keyframe("aligned keyframe", poll_interval_s=0.001)
        assert kf_res["model_id"] == "wavespeed-ai/flux-schnell"
        assert kf_res["cost_usd"] == routed[0].keyframe_cost_usd == Decimal("0.02")
    finally:
        await c_ws.aclose()

    # Fallback precedence: row usd_flat=0 -> positive extra.keyframe_cost_usd -> default $0.003
    ws_zero_row = ws_cfg.model_copy(
        update={
            "pricing": {
                **ws_cfg.pricing,
                "wavespeed-ai/flux-schnell": VideoProviderModelPricing(
                    usd_per_second=Decimal("0"),
                    usd_flat=Decimal("0"),
                    supported_modes=[],
                    is_keyframe_model=False,
                ),
            },
            "extra": {**ws_cfg.extra, "keyframe_cost_usd": "0.007"},
        }
    )
    assert resolve_keyframe_cost_usd(ws_zero_row, "wavespeed-ai/flux-schnell") == Decimal("0.007")
    ws_zero_extra = ws_zero_row.model_copy(
        update={"extra": {**ws_zero_row.extra, "keyframe_cost_usd": "0"}}
    )
    assert resolve_keyframe_cost_usd(ws_zero_extra, "wavespeed-ai/flux-schnell") == Decimal("0")
    ws_bad_extra = ws_zero_row.model_copy(
        update={"extra": {**ws_zero_row.extra, "keyframe_cost_usd": "-1"}}
    )
    assert resolve_keyframe_cost_usd(ws_bad_extra, "wavespeed-ai/flux-schnell") == Decimal("0.003")


@pytest.mark.asyncio
async def test_fal_poll_202_base_fallback_first_frame_leading_slash_and_queue_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fal HTTP 202 polling, base {owner}/{app} fallback, first_frame, audio guard & queue-only."""
    from persiancraft.providers.video_gen.models import VideoProviderModelPricing

    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    assert "_resolve_model_id" not in FalVideoProvider.__dict__
    assert "_resolve_model_id" not in WavespeedVideoProvider.__dict__

    sent_payloads: list[dict[str, Any]] = []
    poll_calls = [0]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.host == "queue.fal.run":
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(202, json={"request_id": "fal-202-id"})
        if request.url.path == "/fal-ai/kling-video/requests/fal-202-id/status":
            poll_calls[0] += 1
            if poll_calls[0] == 1:
                return httpx.Response(202, json={"status": "IN_QUEUE"})
            if poll_calls[0] == 2:
                return httpx.Response(202, json={"status": "IN_PROGRESS"})
            return httpx.Response(200, json={"status": "COMPLETED"})
        if request.url.path == "/fal-ai/kling-video/requests/fal-202-id":
            return httpx.Response(
                200, json={"video": {"url": "https://v3.fal.media/files/kling.mp4"}}
            )
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=client)

        # Kling clamps 7.0s -> 10.0s & prices leading-slash model_id identically
        est_10 = await fal.estimate_l2(
            VideoGenRequest(prompt="cutaway", mode="t2v", duration_sec=7.0), live_estimate=False
        )
        assert est_10.details["billed_duration_sec"] == 10.0

        est_plain = await fal.estimate_l2(
            VideoGenRequest(
                prompt="pro rate check",
                mode="t2v",
                model_id="fal-ai/kling-video/v2.6/pro/text-to-video",
                duration_sec=5.0,
            ),
            live_estimate=False,
        )
        est_slash = await fal.estimate_l2(
            VideoGenRequest(
                prompt="pro rate check",
                mode="t2v",
                model_id="/fal-ai/kling-video/v2.6/pro/text-to-video",
                duration_sec=5.0,
            ),
            live_estimate=False,
        )
        assert est_slash.estimated_usd == est_plain.estimated_usd == Decimal("0.350000")
        assert est_slash.estimated_credits == est_plain.estimated_credits

        # first_frame outranks reference_image + base {owner}/{app} fallback URLs + HTTP 202 polls
        req = VideoGenRequest(
            prompt="cutaway gearbox",
            mode="i2v",
            model_id="fal-ai/kling-video/v2.6/pro/image-to-video",
            duration_sec=10.0,
            generate_audio=True,
            conditioning=[
                ConditioningInput(
                    role="reference_image",
                    ref="https://cdn.example.com/ref.png",
                    mime_type="image/png",
                ),
                ConditioningInput(
                    role="first_frame",
                    ref="https://cdn.example.com/first.png",
                    mime_type="image/png",
                ),
            ],
        )
        sub = await fal.submit_job(req)
        assert sent_payloads[0]["image_url"] == "https://cdn.example.com/first.png"
        assert sent_payloads[0]["duration"] == "10"
        assert sub.poll_cursor["status_url"] == (
            "https://queue.fal.run/fal-ai/kling-video/requests/fal-202-id/status"
        )
        assert sub.poll_cursor["response_url"] == (
            "https://queue.fal.run/fal-ai/kling-video/requests/fal-202-id"
        )
        assert sub.poll_cursor["cancel_url"] == (
            "https://queue.fal.run/fal-ai/kling-video/requests/fal-202-id/cancel"
        )

        assert (await fal.poll_job(sub)).status == "queued"
        assert (await fal.poll_job(sub)).status == "running"
        p3 = await fal.poll_job(sub)
        assert p3.status == "succeeded" and p3.download_url == "https://v3.fal.media/files/kling.mp4"

        # Audio-incapable model rejects generate_audio=True
        no_audio_cfg = cat.providers["fal"].model_copy(
            update={
                "pricing": {
                    "fal-ai/silent-model": VideoProviderModelPricing(
                        usd_per_second=Decimal("0.05"),
                        supported_modes=["t2v"],
                        supports_native_audio=False,
                    )
                }
            }
        )
        fal_silent = FalVideoProvider(no_audio_cfg, cfg, http_client=client)
        with pytest.raises(ValueError, match="audio"):
            fal_silent.validate_request(
                VideoGenRequest(
                    prompt="test",
                    mode="t2v",
                    model_id="fal-ai/silent-model",
                    duration_sec=5.0,
                    generate_audio=True,
                )
            )
    finally:
        await client.aclose()

    # prepare_submission works with queue-only base_url_allowlist even when api.fal.ai is blocked
    fal_q = FalVideoProvider(
        cat.providers["fal"].model_copy(
            update={"base_url_allowlist": ["queue.fal.run"], "base_url": "https://api.fal.ai"}
        ),
        cfg,
    )
    with pytest.raises(SecurityViolationError, match="base_url_allowlist"):
        fal_q._base_url()
    prepped = await fal_q.prepare_submission(
        VideoGenRequest(prompt="queue only", mode="t2v", duration_sec=5.0)
    )
    assert prepped.prompt == "queue only"


@pytest.mark.asyncio
async def test_wavespeed_landscape_size_first_frame_precedence_and_dict_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """WaveSpeed landscape 1280*720 sizing, first_frame/last_frame precedence & dict outputs."""
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_secret_test")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    sent_payloads: list[dict[str, Any]] = []
    poll_queue = iter(
        [
            {"data": {"status": "completed", "outputs": [{"url": "https://cdn.ws.ai/dict.mp4"}]}},
            {"data": {"status": "failed", "error": "oom"}},
            {"data": {"status": "cancelled"}},
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(201, json={"data": {"id": f"ws-{len(sent_payloads)}"}})
        return httpx.Response(200, json=next(poll_queue))

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=client)
        await ws.submit_job(
            VideoGenRequest(
                prompt="landscape", mode="t2v", width=1920, height=1080, duration_sec=8
            )
        )
        assert sent_payloads[-1]["size"] == "1280*720"

        sub = await ws.submit_job(
            VideoGenRequest(
                prompt="i2v",
                mode="i2v",
                duration_sec=5,
                conditioning=[
                    ConditioningInput(
                        role="reference_image",
                        ref="https://cdn.example.com/ref.png",
                        mime_type="image/png",
                    ),
                    ConditioningInput(
                        role="first_frame",
                        ref="https://cdn.example.com/first.png",
                        mime_type="image/png",
                    ),
                    ConditioningInput(
                        role="last_frame",
                        ref="https://cdn.example.com/last.png",
                        mime_type="image/png",
                    ),
                ],
            )
        )
        assert "size" not in sent_payloads[-1]
        assert sent_payloads[-1]["image"] == "https://cdn.example.com/first.png"
        assert sent_payloads[-1]["last_image"] == "https://cdn.example.com/last.png"

        p_dict = await ws.poll_job(sub)
        assert p_dict.status == "succeeded" and p_dict.download_url == "https://cdn.ws.ai/dict.mp4"
        assert (await ws.poll_job(sub)).status == "failed"
        assert (await ws.poll_job(sub)).status == "cancelled"
    finally:
        await client.aclose()
