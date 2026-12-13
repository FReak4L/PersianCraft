"""Goal 2 TDD verification: fal, wavespeed, higgsfield, runpod_comfy, routing & reconcile API."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.plugins import MediaProvider
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.providers.video_gen.base import VideoGenProvider
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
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


@pytest.fixture(autouse=True)
def _isolate_systemd_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent host systemd CREDENTIALS_DIRECTORY from overriding test provider keys."""
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)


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


def _valid_mp4() -> bytes:
    return (24).to_bytes(4, "big") + b"ftypisom\x00\x00\x02\x00iso2mp41" + b"\x00" * 32


# ---------------------------------------------------------------------------
# 1. Fal.ai adapter (Authorization: Key, poll_cursor, L1/L2, cancel)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fal_adapter_key_auth_poll_cursor_and_l1_l2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAL_KEY", "fal_id_123456:fal_secret_abcdef")
    cfg = _settings(tmp_path)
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


# ---------------------------------------------------------------------------
# 2. Wavespeed adapter (L1 /api/v3/balance, non-idempotent POST zero retry, 24h TTL)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wavespeed_adapter_balance_fallback_and_zero_post_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WAVESPEED_API_KEY", "test-wavespeed-" + "00000000")
    cfg = _settings(tmp_path)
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


# ---------------------------------------------------------------------------
# 3. Higgsfield adapter (L1 /v1/jobs?limit=1, HTTP 200 status=="nsfw", 7d TTL)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_higgsfield_adapter_l1_and_http_200_nsfw_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "test-hf-id:test-hf-secret-" + "00000000")
    cfg = _settings(tmp_path)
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


# ---------------------------------------------------------------------------
# 4. RunPod ComfyUI adapter (L1 /health, single-batch guard, 15m TTL)
# ---------------------------------------------------------------------------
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
    cfg = _settings(tmp_path)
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


# ---------------------------------------------------------------------------
# 5. Hybrid Cost-Routing Policy & /reconcile-unknown Operator Route
# ---------------------------------------------------------------------------
def test_hybrid_cost_routing_policy_and_reconcile_unknown_route(tmp_path: Path) -> None:
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    assert set(cat.providers) == {
        "blender_local",
        "jenca",
        "fal",
        "wavespeed",
        "higgsfield",
        "runpod_comfy",
    }

    cas = VideoContentAddressableStore(tmp_path / "video_cas")
    cached_req = VideoGenRequest(prompt="cached beat prompt", mode="t2v", duration_sec=5.0)
    fal_t2v_model = str(cat.providers["fal"].extra["t2v_default_model"])
    cached_key, _ = compute_video_cas_key(
        provider="fal",
        model_id=fal_t2v_model,
        req=cached_req,
    )
    src = tmp_path / "c.mp4"
    src.write_bytes(_valid_mp4())
    cas.put_file(cached_key, src)

    candidates = [
        BeatRoutingCandidate(
            beat_id="b_body1",
            request=VideoGenRequest(prompt="body 1", mode="t2v", duration_sec=5.0),
            requested_provider="jenca",
            scene_role="body",
        ),
        BeatRoutingCandidate(
            beat_id="b_cached",
            request=cached_req,
            requested_provider="fal",
            scene_role="body",
        ),
        BeatRoutingCandidate(
            beat_id="b_hook",
            request=VideoGenRequest(prompt="hook opening", mode="t2v", duration_sec=5.0),
            requested_provider="higgsfield",
            is_hook=True,
        ),
        BeatRoutingCandidate(
            beat_id="b_climax",
            request=VideoGenRequest(prompt="climax cutaway", mode="t2v", duration_sec=5.0),
            requested_provider="wavespeed",
            scene_role="climax",
        ),
        BeatRoutingCandidate(
            beat_id="b_hero",
            request=VideoGenRequest(prompt="hero reveal", mode="t2v", duration_sec=5.0),
            requested_provider="jenca",
            scene_role="hero",
        ),
        BeatRoutingCandidate(
            beat_id="b_overflow",
            request=VideoGenRequest(prompt="body 2 overflow", mode="t2v", duration_sec=5.0),
            requested_provider="jenca",
            scene_role="body",
        ),
    ]
    decisions = route_manifest_beats(
        candidates,
        policy=cat.routing_policy,
        providers=cat.providers,
        cas=cas,
    )
    by_id = {d.beat_id: d for d in decisions}

    # CAS hit keeps cloud provider at 0 cr & does NOT consume the 3-beat AI quota
    assert by_id["b_cached"].assigned_provider == "fal"
    assert by_id["b_cached"].cas_hit is True
    assert by_id["b_cached"].consumes_ai_quota is False

    # Priority order: hook (1), climax (2), hero (3) win the 3 AI slots
    assert by_id["b_hook"].assigned_provider == "higgsfield"
    assert by_id["b_climax"].assigned_provider == "wavespeed"
    assert by_id["b_hero"].assigned_provider == "jenca"
    assert sum(1 for d in decisions if d.consumes_ai_quota) == 3

    # Remaining beats route to blender_local (0 cr)
    assert by_id["b_body1"].assigned_provider == "blender_local"
    assert by_id["b_overflow"].assigned_provider == "blender_local"

    # API test: quote-manifest with apply_routing_policy=True + POST /reconcile-unknown
    app = create_app(cfg)
    with TestClient(app) as client:
        # Catalog lists all 6 providers
        cat_resp = client.get("/api/v1/video-providers/catalog")
        assert cat_resp.status_code == 200
        assert cat_resp.json()["count"] == 6

        # Quote-manifest with 5 cloud beats & routing policy caps paid beats at 3
        qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-hybrid",
                "audio_credits": 100,
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": f"b{i}",
                        "provider_id": "jenca",
                        "is_hook": i == 0,
                        "scene_role": "hero" if i in {1, 2} else "body",
                        "request": {"prompt": f"shot {i}", "mode": "t2v", "duration_sec": 5.0},
                    }
                    for i in range(5)
                ],
            },
        )
        assert qm.status_code == 200
        qm_data = qm.json()
        assert qm_data["uncached_paid_beats"] == 3
        local_beats = [b for b in qm_data["beats"] if b["provider_id"] == "blender_local"]
        assert len(local_beats) == 2

        # Reconcile UNKNOWN_OUTCOME via HTTP API
        ledger = app.state.container.ledger
        res_id = ledger.reserve_with_intent("p-op", "h-op", "fal", "m1", 2500)
        ledger.mark_unknown_outcome(res_id, reason="worker_oom")

        rec = client.post(
            "/api/v1/video-providers/reconcile-unknown",
            json={
                "step_id": f"vg:{res_id}",
                "resolution": "release",
                "evidence_ref": "fal-dashboard-empty-2026-12-13",
            },
        )
        assert rec.status_code == 200
        assert rec.json()["status"] == "RELEASED"
        assert rec.json()["actual_credits"] == 0

        # Second attempt on already-released row -> 409 Conflict
        rec2 = client.post(
            "/api/v1/video-providers/reconcile-unknown",
            json={
                "step_id": res_id,
                "resolution": "commit",
                "evidence_ref": "dup",
                "actual_usd": "0.15",
            },
        )
        assert rec2.status_code == 409

        # Unknown reservation -> 404
        rec404 = client.post(
            "/api/v1/video-providers/reconcile-unknown",
            json={
                "step_id": "res_does_not_exist",
                "resolution": "release",
                "evidence_ref": "check",
            },
        )
        assert rec404.status_code == 404


@pytest.mark.asyncio
async def test_goal2_adapter_error_paths_unconfigured_and_local_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Clear all 4 cloud keys BEFORE constructing Settings -> L1 returns configured=False
    for env_k in ("FAL_KEY", "WAVESPEED_API_KEY", "HIGGSFIELD_API_KEY", "RUNPOD_API_KEY"):
        monkeypatch.delenv(env_k, raising=False)
    cfg = _settings(tmp_path)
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
    cfg_authed = _settings(tmp_path)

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


def test_foreman_audit_hardening_quote_manifest_422_url_allowlist_and_model_id(
    tmp_path: Path,
) -> None:
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    fal = FalVideoProvider(cat.providers["fal"], cfg)

    # _validate_base_url_allowlist rejects userinfo, % zone-ID, and non-443 ports
    for bad_url in (
        "https://user:pass@api.fal.ai/v1/models",
        "https://api.fal.ai:8443/v1/models",
        "https://api.fal.ai%2500/v1/models",
    ):
        with pytest.raises(SecurityViolationError):
            fal._validate_base_url_allowlist(bad_url)

    # _validate_url_path_model_id rejects traversal, query/fragment injection, whitespace
    for bad_mid in ("../evil", "fal-ai/kling?x=1", "fal-ai/kling#frag", "fal ai/bad"):
        with pytest.raises(SecurityViolationError):
            fal._validate_url_path_model_id(bad_mid)

    app = create_app(cfg)
    with TestClient(app) as client:
        # Invalid RunPod workflow in /quote-manifest returns 422 (never HTTP 500)
        r422 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-bad-wf",
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "runpod_comfy",
                        "request": {
                            "prompt": "bad batch",
                            "mode": "t2v",
                            "duration_sec": 4.0,
                            "provider_params": {
                                "workflow": {
                                    "1": {
                                        "class_type": "EmptyLatentImage",
                                        "inputs": {"batch_size": 4},
                                    }
                                }
                            },
                        },
                    }
                ],
            },
        )
        assert r422.status_code == 422

        # Duplicate beat_id items do not overwrite each other under apply_routing_policy=True
        r_dup = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-dup-id",
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "same_id",
                        "provider_id": "jenca",
                        "is_hook": i == 0,
                        "request": {"prompt": f"shot {i}", "mode": "t2v", "duration_sec": 3.0},
                    }
                    for i in range(4)
                ],
            },
        )
        assert r_dup.status_code == 200
        assigned = [b["provider_id"] for b in r_dup.json()["beats"]]
        assert assigned.count("jenca") == 3
        assert assigned.count("blender_local") == 1

    # Routing rejects paid fallback_provider & honors custom priority_order
    bad_policy = cat.routing_policy.model_copy(
        update={"max_ai_beats_per_project": 0, "fallback_provider": "jenca"}
    )
    with pytest.raises(ValueError, match="free_local"):
        route_manifest_beats(
            [
                BeatRoutingCandidate(
                    beat_id="b1",
                    request=VideoGenRequest(prompt="x", mode="t2v", duration_sec=5.0),
                    requested_provider="jenca",
                )
            ],
            policy=bad_policy,
            providers=cat.providers,
        )

    custom_policy = cat.routing_policy.model_copy(
        update={
            "max_ai_beats_per_project": 1,
            "priority_order": ["hero_or_climax", "is_hook", "explicit"],
        }
    )
    custom_decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="hook_first",
                request=VideoGenRequest(prompt="h", mode="t2v", duration_sec=5.0),
                requested_provider="jenca",
                is_hook=True,
            ),
            BeatRoutingCandidate(
                beat_id="hero_second",
                request=VideoGenRequest(prompt="c", mode="t2v", duration_sec=5.0),
                requested_provider="jenca",
                scene_role="hero",
            ),
        ],
        policy=custom_policy,
        providers=cat.providers,
    )
    custom_map = {d.beat_id: d for d in custom_decs}
    assert custom_map["hero_second"].assigned_provider == "jenca"
    assert custom_map["hook_first"].assigned_provider == "blender_local"

    # Tiny-duration uncached paid beat still triggers video_budget_enabled=False 402 preflight
    cfg_disabled = _settings(tmp_path / "budget_off", video_budget_enabled=False)
    app_off = create_app(cfg_disabled)
    with TestClient(app_off) as c_off:
        r_tiny = c_off.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-tiny",
                "beats": [
                    {
                        "beat_id": "b_tiny",
                        "provider_id": "jenca",
                        "request": {"prompt": "tiny", "mode": "t2v", "duration_sec": 0.000001},
                    }
                ],
            },
        )
        assert r_tiny.status_code == 402


@pytest.mark.asyncio
async def test_goal2_runpod_policy_deadline_and_v2v_conditioning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RunPod rejects null execution_deadline_s in preflight and sends executionTimeout + v2v."""
    import json as _json

    monkeypatch.setenv("RUNPOD_API_KEY", "test-rp-policy-" + "00000000")
    cfg = _settings(tmp_path / "rp_pol")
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
    cfg_ws = _settings(tmp_path / "ws_term")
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
    app_wf = create_app(_settings(tmp_path / "wf_hash"))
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

