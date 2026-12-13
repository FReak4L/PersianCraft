"""Track A Domains 3.3, 4 & 5 acceptance tests (VideoGen core, resilience, CAS, guard, adapters)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.container import build_container
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.providers.video_gen import plate_bridge as pb
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.cas import compute_video_cas_key
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.guard import (
    VideoDownloadError,
    download_video_with_expiry_retry,
)
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    RoutingPolicyConfig,
    SubmittedJob,
    VideoGenRequest,
    VideoProviderModelPricing,
)
from persiancraft.providers.video_gen.plate_bridge import (
    PlateBridgeOptions,
    _build_shot_request,
    _poll_until_terminal,
    materialize_shot_manifest_plates,
)
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.higgsfield import HiggsfieldVideoProvider
from persiancraft.providers.video_gen.providers.jenca import JencaVideoProvider
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    RunpodComfyVideoProvider,
    validate_comfyui_workflow_single_batch,
)
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider
from persiancraft.providers.video_gen.resilience import (
    CircuitBreakerOpenError,
    SlidingWindowCircuitBreaker,
    SlidingWindowRateLimiter,
    VideoGenBulkheads,
)

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    repo_cfg = Path(__file__).resolve().parents[1] / "config"
    defaults: dict[str, Any] = {
        "env": "test",
        "data_dir": tmp_path / "data",
        "assets_dir": tmp_path / "assets",
        "backups_dir": tmp_path / "backups",
        "db_path": tmp_path / "data" / "studio.db",
        "config_dir": repo_cfg,
        "auth_disabled_in_tests": True,
        "video_budget_enabled": True,
        "video_max_credits_per_job": 25000,
        "video_daily_credit_cap": 100000,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _valid_mp4() -> bytes:
    return (24).to_bytes(4, "big") + b"ftypisom\x00\x00\x02\x00iso2mp41" + b"\x00" * 32


def _gen_moving_mp4(dest: Path, duration_s: float = 2.0) -> Path:
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=360x640:rate=30:duration={duration_s}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-t",
        str(duration_s),
        str(dest),
    ]
    proc = subprocess.run(  # noqa: S603 - fixed local ffmpeg test fixture
        cmd, capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    return dest


# ---------------------------------------------------------------------------
# Domain 3.3 — SlidingWindowRateLimiter OrderedDict LRU + TTL eviction
# ---------------------------------------------------------------------------
def test_rate_limiter_lru_ttl_memory_bound() -> None:
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=2,
        window_s=10.0,
        max_keys=4,
        clock=lambda: now[0],
    )
    assert limiter.max_keys == 4
    # Fill 4 keys
    for k in ("k1", "k2", "k3", "k4"):
        assert limiter.check(k) == (True, 0)
    assert len(limiter._buckets) == 4

    # Touch k1 -> moves to MRU tail, so k2 becomes LRU head
    assert limiter.check("k1") == (True, 0)
    assert limiter.check("k1")[0] is False  # 3rd hit within window denied

    # Insert k5 -> evicts LRU head k2, keeping k1 intact and bounding memory at max_keys=4
    assert limiter.check("k5") == (True, 0)
    assert len(limiter._buckets) == 4
    assert "k2" not in limiter._buckets
    assert "k1" in limiter._buckets

    # Advance past window_s -> amortized O(1) LRU-head TTL eviction reclaims expired keys
    now[0] += 15.0
    assert limiter.check("fresh") == (True, 0)
    assert list(limiter._buckets.keys()) == ["fresh"]


# ---------------------------------------------------------------------------
# Domain 4.1 — Fail-closed allowlist, override URL/allowlist validation,
#              follow_redirects=False, strict _validate_url_path_model_id
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_empty_allowlist_and_queue_url_override_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # 1. Empty base_url_allowlist on any paid_cloud provider MUST fail closed
    empty_allowlist_cfg = cat.providers["fal"].model_copy(update={"base_url_allowlist": []})
    fal_empty = FalVideoProvider(empty_allowlist_cfg, cfg)
    with pytest.raises(SecurityViolationError, match="allowlist"):
        fal_empty._validate_base_url_allowlist("https://api.fal.ai/v1/models/pricing")

    # 2. Override validation rejects unsafe extra.*_url (incl. queue_base_url) & bad allowlist hosts
    bad_overrides = [
        {"providers": {"fal": {"extra": {"queue_base_url": "http://queue.fal.run"}}}},
        {"providers": {"fal": {"extra": {"queue_base_url": "https://127.0.0.1"}}}},
        {"providers": {"fal": {"extra": {"queue_base_url": "https://queue.fal.run:8443"}}}},
        {"providers": {"fal": {"extra": {"webhook_base_url": "https://169.254.169.254"}}}},
        {"providers": {"fal": {"base_url_allowlist": ["127.0.0.1"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["169.254.169.254"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["localhost"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["api.fal.ai:8443"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["user@api.fal.ai"]}}},
        {"providers": {"fal": {"base_url_allowlist": ["api.fal.ai/path"]}}},
    ]
    for bad in bad_overrides:
        with pytest.raises(SecurityViolationError):
            load_video_providers_catalog(
                cfg,
                override_raw=json.dumps(bad),
                resolver=lambda _h: ["93.184.216.34"],
            )

    # Valid override with public queue_base_url and public allowlist host passes
    good_override = {
        "providers": {
            "fal": {
                "base_url_allowlist": ["api.fal.ai", "alt-queue.fal.run"],
                "extra": {"queue_base_url": "https://alt-queue.fal.run"},
            }
        }
    }
    ok_cat = load_video_providers_catalog(
        cfg,
        override_raw=json.dumps(good_override),
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert ok_cat.providers["fal"].extra["queue_base_url"] == "https://alt-queue.fal.run"

    # 3. Control-plane requests MUST NOT follow HTTP redirects (follow_redirects=False)
    seen_hosts: list[str] = []

    def _redir_handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        if request.url.host == "api.fal.ai":
            return httpx.Response(
                302, headers={"Location": "https://evil.attacker.example/steal-key"}
            )
        return httpx.Response(200, json={"stolen": True})

    # Even if caller passes a client with follow_redirects=True, base.py enforces False per call!
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(_redir_handler),
        follow_redirects=True,
    )
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=client)
        resp = await fal._request_control_plane(
            "GET",
            "https://api.fal.ai/v1/models/pricing",
            headers={"Authorization": "Key fal_id:fal_secret"},
        )
        assert resp.status_code == 302
        assert seen_hosts == ["api.fal.ai"]
    finally:
        await client.aclose()

    # 4. _validate_url_path_model_id rejects %, ., .., empty segments, 0x7F; preserves v2.1/wan-2.2
    assert (
        BaseVideoGenAdapter._validate_url_path_model_id(
            "fal-ai/kling-video/v2.1/standard/image-to-video"
        )
        == "fal-ai/kling-video/v2.1/standard/image-to-video"
    )
    assert (
        BaseVideoGenAdapter._validate_url_path_model_id("wavespeed-ai/wan-2.2/t2v-720p")
        == "wavespeed-ai/wan-2.2/t2v-720p"
    )
    for bad_mid in (
        "fal-ai/%2e%2e/admin",
        "fal-ai/kling%2fvideo",
        ".",
        "..",
        "./kling",
        "fal-ai/./kling",
        "fal-ai//kling",
        "fal-ai/kling/",
        "//evil.example/kling",
        "fal-ai/kling\x7fvideo",
    ):
        with pytest.raises(SecurityViolationError):
            BaseVideoGenAdapter._validate_url_path_model_id(bad_mid)


# ---------------------------------------------------------------------------
# Domain 4.2 — Epoch-safe Circuit Breaker, fail-closed half-open, open immunity
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_circuit_breaker_ignores_stale_epoch_and_open_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    cb = SlidingWindowCircuitBreaker(
        window_s=180.0,
        min_samples=2,
        failure_threshold=0.5,
        open_cooldown_s=30.0,
        half_open_successes=1,
        clock=lambda: now[0],
    )
    assert cb.generation == 0
    assert cb.remaining_cooldown_s() == 0.0

    # Admit an in-flight closed request at generation 0
    ok0, tok0, gen0 = cb.acquire_request_context()
    assert ok0 is True and tok0 is None and gen0 == 0

    # Trip closed -> open (generation 1)
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "open"
    assert cb.generation == 1
    assert cb.remaining_cooldown_s() == pytest.approx(30.0)

    # Failures while OPEN MUST NOT extend _opened_at
    now[0] += 20.0
    cb.record_failure()
    cb.record_success()
    assert cb.remaining_cooldown_s() == pytest.approx(10.0)

    # Advance 11s -> total 31s from original open -> open -> half_open (generation 2)
    now[0] += 11.0
    allowed, probe_tok, gen_ho = cb.acquire_request_context()
    assert allowed is True and isinstance(probe_tok, int) and gen_ho == 2
    assert cb.state == "half_open"

    # half_open MUST fail closed when probe_token is None or mismatched
    cb.release_half_open_probe(None)
    cb.record_success(probe_token=None)
    cb.record_failure(probe_token=None)
    cb.record_failure(probe_token=probe_tok + 1)
    assert cb.state == "half_open"
    assert cb.allow_request() is False  # probe slot still held by probe_tok!

    # Valid probe success -> half_open -> closed (generation 3)
    cb.record_success(probe_token=probe_tok, generation=gen_ho)
    assert cb.state == "closed"
    assert cb.generation == 3

    # Stale failure from generation 0 MUST be completely ignored in generation 3
    cb.record_failure(probe_token=tok0, generation=gen0)
    cb.record_failure(probe_token=tok0, generation=gen0)
    assert cb.state == "closed"
    assert cb.generation == 3

    # Verify CircuitBreakerOpenError carries retry_after_s from base.py
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=client)
        for _ in range(5):
            fal.circuit_breaker.record_failure()
        with pytest.raises(CircuitBreakerOpenError) as exc_info:
            await fal._request_control_plane("GET", "https://api.fal.ai/v1/models/pricing")
        assert exc_info.value.retry_after_s is not None
        assert exc_info.value.retry_after_s > 0
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# Domain 4.3 — RFC 8785 (JCS) CAS key binding aspect_ratio, audio & params
# ---------------------------------------------------------------------------
def test_cas_key_jcs_separates_audio_aspect_and_params() -> None:
    from persiancraft.providers.video_gen.cas import _jcs_canonicalize

    # RFC 8785 UTF-16-BE key sort: U+1F600 (0xD83D 0xDE00) sorts BEFORE U+FB33 (0xFB33)
    jcs_unicode = _jcs_canonicalize({"\uFB33": 1, "\U0001F600": 2})
    assert jcs_unicode == '{"\U0001F600":2,"\uFB33":1}'

    # RFC 8785 number canonicalization: -0.0 -> 0, integral finite float -> int, reject NaN/Inf
    assert _jcs_canonicalize({"neg_zero": -0.0, "whole": 5.0, "frac": 1.5}) == (
        '{"frac":1.5,"neg_zero":0,"whole":5}'
    )
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="[Ff]inite|NaN|JCS"):
            _jcs_canonicalize({"bad": non_finite})

    base_req = VideoGenRequest(prompt="gearbox cutaway", mode="t2v", duration_sec=5.0, seed=42)
    k_base, _ = compute_video_cas_key(provider="fal", model_id="m1", req=base_req)

    # Distinct aspect_ratio produces distinct key
    k_aspect, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"aspect_ratio": "16:9"}),
    )
    assert k_aspect != k_base

    # generate_audio separates key
    k_audio, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"generate_audio": True}),
    )
    assert k_audio != k_base

    # audio_prompt separates key & normalizes NFC == NFD
    k_ap_nfc, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"generate_audio": True, "audio_prompt": "caf\u00e9 hum"}),
    )
    k_ap_nfd, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(
            update={"generate_audio": True, "audio_prompt": "cafe\u0301 hum"}
        ),
    )
    assert k_ap_nfc == k_ap_nfd
    assert k_ap_nfc != k_audio

    # Non-workflow provider_params separate keys; JCS unifies 1.0 == 1 and -0.0 == 0
    k_p1, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"provider_params": {"cfg_scale": 1.0, "shift": -0.0}}),
    )
    k_p2, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"provider_params": {"cfg_scale": 1, "shift": 0}}),
    )
    k_p3, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"provider_params": {"cfg_scale": 2}}),
    )
    assert k_p1 == k_p2
    assert k_p1 != k_p3 and k_p1 != k_base

    # "workflow" key in provider_params is excluded so hash-only /quote lookup still matches
    k_wf_full, _ = compute_video_cas_key(
        provider="runpod_comfy",
        model_id="m1",
        req=base_req.model_copy(update={"provider_params": {"workflow": {"1": {"a": 1}}}}),
        workflow_hash="deadbeef",
    )
    k_wf_hash_only, _ = compute_video_cas_key(
        provider="runpod_comfy",
        model_id="m1",
        req=base_req,
        workflow_hash="deadbeef",
    )
    assert k_wf_full == k_wf_hash_only


# ---------------------------------------------------------------------------
# Domain 4.4 — Guard single outer deadline & heartbeat_lease background task
# ---------------------------------------------------------------------------
class _SlowChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], delay_s: float) -> None:
        self._chunks = chunks
        self._delay_s = delay_s

    async def __aiter__(self):  # type: ignore[override]
        for chunk in self._chunks:
            await asyncio.sleep(self._delay_s)
            yield chunk


@pytest.mark.asyncio
async def test_cdn_retry_respects_single_outer_deadline_and_heartbeat_lease(
    tmp_path: Path,
) -> None:
    mp4 = _valid_mp4()
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    # 1. Single outer deadline bounds retries strictly (total < 0.35s even with multiple 503s)
    class _Slow503Transport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.08)
            return httpx.Response(503, content=b"busy")

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/slow.mp4",
            tmp_path / "timeout.mp4",
            total_timeout_s=0.15,
            resolver=resolver,
            transport=_Slow503Transport(),
            backoffs_s=(0.05, 0.05, 0.05, 0.05),
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.45

    # 2. Heartbeat lease ticks during download & cancels cleanly in finally
    hb_ticks = [0]

    async def _healthy_lease() -> bool:
        hb_ticks[0] += 1
        return True

    class _SlowOkTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                stream=_SlowChunkStream([mp4[:12], mp4[12:]], delay_s=0.04),
            )

    ok_out = tmp_path / "leased_ok.mp4"
    dl = await download_video_with_expiry_retry(
        "https://cdn.example.com/ok.mp4",
        ok_out,
        total_timeout_s=5.0,
        resolver=resolver,
        transport=_SlowOkTransport(),
        heartbeat_lease=_healthy_lease,
        heartbeat_interval_s=0.025,
    )
    assert dl["container"] == "mp4"
    ticks_at_finish = hb_ticks[0]
    assert ticks_at_finish >= 1
    await asyncio.sleep(0.06)
    assert hb_ticks[0] == ticks_at_finish  # background task cancelled cleanly!

    # 3. Lease returning False aborts in-flight download promptly & cleans .part files
    async def _lost_lease() -> bool:
        return False

    class _VerySlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                stream=_SlowChunkStream([mp4[:12], mp4[12:]], delay_s=2.0),
            )

    lost_out = tmp_path / "lost_lease.mp4"
    t1 = time.monotonic()
    with pytest.raises(VideoDownloadError, match="lease"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/slow2.mp4",
            lost_out,
            total_timeout_s=10.0,
            resolver=resolver,
            transport=_VerySlowTransport(),
            heartbeat_lease=_lost_lease,
            heartbeat_interval_s=0.02,
        )
    assert (time.monotonic() - t1) < 1.0
    assert not lost_out.exists()
    assert not list(tmp_path.glob(f".{lost_out.name}.*.part"))

    # 4. Lease raising error also aborts download cleanly
    async def _error_lease() -> bool:
        raise RuntimeError("db unavailable")

    err_out = tmp_path / "err_lease.mp4"
    with pytest.raises(VideoDownloadError, match="lease"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/slow3.mp4",
            err_out,
            total_timeout_s=10.0,
            resolver=resolver,
            transport=_VerySlowTransport(),
            heartbeat_lease=_error_lease,
            heartbeat_interval_s=0.02,
        )
    assert not err_out.exists()


# ---------------------------------------------------------------------------
# Domain 4.5 — Catalog defaults, modes cleanup, RunPod null base_url
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_container_bulkheads_singleton_and_catalog_modes_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_key_test")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    assert cat.routing_policy.default_cloud_provider == "fal"
    assert RoutingPolicyConfig().default_cloud_provider == "fal"
    assert "v2v" not in cat.providers["fal"].supported_modes
    assert "v2v" not in cat.providers["wavespeed"].supported_modes
    assert cat.providers["runpod_comfy"].base_url is None
    assert cat.providers["higgsfield"].base_url == "https://api.higgsfield.ai"
    assert cat.providers["higgsfield"].base_url_allowlist == ["api.higgsfield.ai"]
    assert cat.providers["jenca"].extra.get("contract_status") == "unverified_private"
    assert cat.providers["jenca"].extra.get("allow_unverified_contract") is False

    # Unconfigured RunPod base_url fails clearly without falling back to placeholder URL
    rp = RunpodComfyVideoProvider(cat.providers["runpod_comfy"], cfg)
    assert rp.effective_base_url() is None
    assert rp.is_configured() is False
    l1 = await rp.probe_l1()
    assert l1.ok is False and l1.configured is False
    with pytest.raises(RuntimeError, match="base_url"):
        await rp.submit_job(
            VideoGenRequest(
                prompt="test",
                mode="t2v",
                duration_sec=5.0,
                provider_params={"workflow": {"1": {"class_type": "KSampler", "inputs": {}}}},
            )
        )


# ---------------------------------------------------------------------------
# Domain 5.1 — Fal HTTP 202, base {owner}/{app} fallback, Kling dur, audio, first_frame
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_fal_poll_202_pricing_auth_kling_and_first_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # Subclass inherits BaseVideoGenAdapter._resolve_model_id (no redundant override)
    assert "_resolve_model_id" not in FalVideoProvider.__dict__

    sent_payloads: list[dict[str, Any]] = []
    poll_calls = [0]

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models/pricing":
            return httpx.Response(
                200,
                json={
                    "prices": [
                        {
                            "endpoint_id": "fal-ai/kling-video/v2.1/standard/image-to-video",
                            "unit_price": "0.07",
                            "unit_price_with_audio": "0.14",
                            "unit": "second",
                            "currency": "USD",
                        }
                    ]
                },
            )
        if request.method == "POST" and request.url.host == "queue.fal.run":
            sent_payloads.append(json.loads(request.content.decode("utf-8")))
            # Omit status_url/response_url/cancel_url to verify base {owner}/{app} fallback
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

        # Kling v2.1 rejects durations outside {"5", "10"}
        for bad_dur in (3.0, 6.0, 8.0, 12.0):
            with pytest.raises(ValueError, match="5 or 10"):
                fal.validate_request(
                    VideoGenRequest(prompt="cutaway", mode="t2v", duration_sec=bad_dur)
                )

        # first_frame MUST outrank reference_image even when reference_image appears first
        req = VideoGenRequest(
            prompt="cutaway gearbox",
            mode="i2v",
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
        # Live pricing with audio unit_price_with_audio
        est_audio = await fal.estimate_l2(req, live_estimate=True)
        assert est_audio.source == "live_estimate_api"
        assert est_audio.estimated_usd == Decimal("1.400000")

        sub = await fal.submit_job(req)
        assert sent_payloads[0]["image_url"] == "https://cdn.example.com/first.png"
        assert sent_payloads[0]["duration"] == "10"
        # Fallback URLs use base {owner}/{app} ONLY (never subpath!)
        assert sub.poll_cursor["status_url"] == (
            "https://queue.fal.run/fal-ai/kling-video/requests/fal-202-id/status"
        )
        assert sub.poll_cursor["response_url"] == (
            "https://queue.fal.run/fal-ai/kling-video/requests/fal-202-id"
        )
        assert sub.poll_cursor["cancel_url"] == (
            "https://queue.fal.run/fal-ai/kling-video/requests/fal-202-id/cancel"
        )

        # poll_job accepts HTTP 202 for IN_QUEUE / IN_PROGRESS, then 200 COMPLETED
        p1 = await fal.poll_job(sub)
        p2 = await fal.poll_job(sub)
        p3 = await fal.poll_job(sub)
        assert p1.status == "queued"
        assert p2.status == "running"
        assert p3.status == "succeeded"
        assert p3.download_url == "https://v3.fal.media/files/kling.mp4"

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


# ---------------------------------------------------------------------------
# Domain 5.2 — WaveSpeed Wan 2.2 T2V size normalization, I2V omit size/last_image,
#              dict/str outputs, inherited _resolve_model_id
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wavespeed_v3_states_wan720_outputs_and_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WAVESPEED_API_KEY", "ws_secret_test")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    assert "_resolve_model_id" not in WavespeedVideoProvider.__dict__

    sent_payloads: list[tuple[str, dict[str, Any]]] = []
    poll_queue = iter(
        [
            {"data": {"status": "completed", "outputs": [{"url": "https://cdn.ws.ai/dict.mp4"}]}},
            {"data": {"status": "completed", "outputs": ["https://cdn.ws.ai/str.mp4"]}},
            {"data": {"status": "failed", "error": "oom"}},
            {"data": {"status": "cancelled"}},
            {"data": {"status": "timeout"}},
            {"data": {"status": "deleted"}},
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            sent_payloads.append((request.url.path, json.loads(request.content.decode("utf-8"))))
            return httpx.Response(201, json={"data": {"id": f"ws-{len(sent_payloads)}"}})
        return httpx.Response(200, json=next(poll_queue))

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        ws = WavespeedVideoProvider(cat.providers["wavespeed"], cfg, http_client=client)

        # T2V portrait (default 1080x1920) -> "720*1280"
        await ws.submit_job(
            VideoGenRequest(prompt="portrait", mode="t2v", width=1080, height=1920, duration_sec=5)
        )
        assert sent_payloads[-1][0].endswith("/wavespeed-ai/wan-2.2/t2v-720p")
        assert sent_payloads[-1][1]["size"] == "720*1280"

        # T2V landscape (1920x1080) -> "1280*720"
        await ws.submit_job(
            VideoGenRequest(
                prompt="landscape", mode="t2v", width=1920, height=1080, duration_sec=8
            )
        )
        assert sent_payloads[-1][1]["size"] == "1280*720"

        # I2V omits "size", prioritizes first_frame over reference_image, maps last_frame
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
        assert sent_payloads[-1][0].endswith("/wavespeed-ai/wan-2.2/i2v-720p")
        assert "size" not in sent_payloads[-1][1]
        assert sent_payloads[-1][1]["image"] == "https://cdn.example.com/first.png"
        assert sent_payloads[-1][1]["last_image"] == "https://cdn.example.com/last.png"

        # Both dict and str outputs + all 5 terminal states
        p_dict = await ws.poll_job(sub)
        p_str = await ws.poll_job(sub)
        p_fail = await ws.poll_job(sub)
        p_cancel = await ws.poll_job(sub)
        p_timeout = await ws.poll_job(sub)
        p_deleted = await ws.poll_job(sub)
        assert p_dict.status == "succeeded" and p_dict.download_url == "https://cdn.ws.ai/dict.mp4"
        assert p_str.status == "succeeded" and p_str.download_url == "https://cdn.ws.ai/str.mp4"
        assert p_fail.status == "failed"
        assert p_cancel.status == "cancelled"
        assert p_timeout.status == "failed"
        assert p_deleted.status == "cancelled"
    finally:
        await client.aclose()


# ---------------------------------------------------------------------------
# Domain 5.3 — Higgsfield api.higgsfield.ai, Key auth, cancel_job, jobs[], Decimal
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_higgsfield_migrated_api_auth_jobs_and_decimal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf_id_123:hf_secret_456")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    seen_headers: list[dict[str, str]] = []
    seen_paths: list[tuple[str, str]] = []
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
        ]
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(request.headers))
        seen_paths.append((request.method, f"{request.url.host}{request.url.path}"))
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

        # Rejects traversal / percent-encoded model_id
        with pytest.raises(SecurityViolationError):
            await hf.submit_job(
                VideoGenRequest(prompt="x", mode="t2v", model_id="../evil", duration_sec=5.0)
            )

        sub = await hf.submit_job(VideoGenRequest(prompt="kinetic", mode="t2v", duration_sec=5.0))
        assert seen_paths[0] == ("POST", "api.higgsfield.ai/higgsfield-dop-standard")
        assert seen_headers[0]["authorization"] == "Key hf_id_123:hf_secret_456"
        assert "x-higgsfield-key" not in {k.lower() for k in seen_headers[0]}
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

        p4 = await hf.poll_job(sub)
        assert p4.status == "cancelled"

        p5 = await hf.poll_job(sub)
        assert p5.status == "nsfw_blocked" and p5.actual_cost_usd is None

        assert await hf.cancel_job(sub) is True
    finally:
        await client.aclose()

    # Evil status_url returned by Higgsfield MUST be rejected by allowlist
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


# ---------------------------------------------------------------------------
# Domain 5.4 — RunPod batch guard expansion, empty workflow, SSRF, images, exec deadline
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_runpod_comfy_batch_empty_ssrf_and_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_secret_123")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/ep-test"}
    )

    # 1. Expanded batch guard blocks ALL-node batch keys & scoped media/repeat classes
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
        # Arbitrary node referencing "samples" / "images" / "latent"
        {"1": {"class_type": "CustomOp", "inputs": {"samples": ["2", 0], "repeat": 2}}},
        {"1": {"class_type": "CustomOp", "inputs": {"images": ["2", 0], "count": 3}}},
        {"1": {"class_type": "CustomOp", "inputs": {"latent": ["2", 0], "amount": 2}}},
    ]
    for bad_wf in blocked_workflows:
        with pytest.raises(SecurityViolationError):
            validate_comfyui_workflow_single_batch(bad_wf)

    # Legitimate utility node with amount/count > 1 is NOT blocked
    valid_wf = {
        "1": {"class_type": "WanImageToVideo", "inputs": {"batch_size": 1, "amount": 1}},
        "2": {"class_type": "MathMultiplier", "inputs": {"amount": 4, "count": 3}},
    }
    assert len(validate_comfyui_workflow_single_batch(valid_wf)) == 64

    # 2. submit_job rejects omitted or empty {} workflow; estimate_l2 allows omitted workflow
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
                    "images": [
                        {"filename": "clip_b64.mp4", "type": "base64", "data": "AAAA"}
                    ]
                },
            },
        ]
    )

    def _rp_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/run"):
            sent_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "rp-v5-1"})
        if request.url.path.endswith("/status/rp-v5-1"):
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
        # estimate_l2 allows omitted workflow for hash-only /quote
        est = await rp.estimate_l2(VideoGenRequest(prompt="quote only", mode="t2v", duration_sec=5))
        assert est.estimated_credits > 0

        # submit_job rejects omitted & empty workflows
        with pytest.raises(SecurityViolationError, match="workflow"):
            await rp.submit_job(VideoGenRequest(prompt="no wf", mode="t2v", duration_sec=5))
        with pytest.raises(SecurityViolationError, match="workflow"):
            await rp.submit_job(
                VideoGenRequest(
                    prompt="empty wf", mode="t2v", duration_sec=5, provider_params={"workflow": {}}
                )
            )

        # SSRF validation applies to ALL conditioning media URLs (image_url, tail_image_url, etc.)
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

        # Valid submit populates input.images alongside compat fields + parses v5.0 output.images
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
        assert isinstance(sent_input["images"], list) and len(sent_input["images"]) == 2
        assert base64.b64decode(sent_input["images"][0]["image"], validate=True) == start_png
        assert base64.b64decode(sent_input["images"][1]["image"], validate=True) == end_png
        assert sent_input["image_url"] == "https://cdn.example.com/start.png"
        assert sent_input["tail_image_url"] == "https://cdn.example.com/end.png"
        assert sent_input["mode"] == "i2v"

        p_s3 = await rp.poll_job(sub)
        assert p_s3.status == "succeeded"
        assert p_s3.download_url == "https://s3.runpod.net/clip_0001.mp4"

        p_b64 = await rp.poll_job(sub)
        assert p_b64.status == "succeeded"
        assert p_b64.download_url is None
        assert p_b64.raw_metadata["output_images"][0]["type"] == "base64"
    finally:
        await client.aclose()

    # 3. _poll_until_terminal enforces execution_deadline_s and cancels remote job
    container = build_container(cfg)
    try:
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
            job = SubmittedJob(
                provider_id="runpod_comfy",
                remote_job_id="rp-exec-hang",
                poll_cursor={
                    "status_url": "https://api.runpod.ai/v2/ep-test/status/rp-exec-hang",
                    "cancel_url": "https://api.runpod.ai/v2/ep-test/cancel/rp-exec-hang",
                    "execution_deadline_s": 0.04,
                },
            )
            with pytest.raises(TimeoutError, match="execution_deadline_s"):
                await _poll_until_terminal(
                    rp_exec,
                    job,
                    container=container,
                    reservation_id=res_id,
                    poll_timeout_s=5.0,
                    poll_base_s=0.01,
                    heartbeat_interval_s=10.0,
                )
            assert cancelled_jobs == ["rp-exec-hang"]
        finally:
            await c_exec.aclose()
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# Domain 5.5 — Jenca gated by default + pre-dispatch upload error releases credits
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_jenca_gated_and_upload_error_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-gate-0000")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    net_calls = [0]

    def _block_net(_r: httpx.Request) -> httpx.Response:
        net_calls[0] += 1
        return httpx.Response(200, json={})

    c_block = httpx.AsyncClient(transport=httpx.MockTransport(_block_net))
    try:
        jenca_default = JencaVideoProvider(cat.providers["jenca"], cfg, http_client=c_block)
        l1_gated = await jenca_default.probe_l1()
        assert l1_gated.ok is False and l1_gated.auth_verified is False
        assert net_calls[0] == 0

        req = VideoGenRequest(prompt="test", mode="t2v", duration_sec=5.0)
        with pytest.raises(RuntimeError, match="unverified_private|allow_unverified_contract"):
            await jenca_default.prepare_submission(req)
        with pytest.raises(RuntimeError, match="unverified_private|allow_unverified_contract"):
            await jenca_default.submit_job(req)
        assert net_calls[0] == 0
    finally:
        await c_block.aclose()

    # When opted in, a /v1/media/upload failure in plate_bridge.py MUST release reservation!
    container = build_container(cfg)
    try:
        jenca = container.registry.get("jenca")
        assert isinstance(jenca, JencaVideoProvider)
        jenca.config.extra["allow_unverified_contract"] = True

        upload_attempts = [0]
        job_posts = [0]

        def _upload_500_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/media/upload":
                upload_attempts[0] += 1
                return httpx.Response(500, text="upload service down")
            if request.url.path == "/v1/jobs":
                job_posts[0] += 1
                return httpx.Response(202, json={"job_id": "should-never-happen"})
            return httpx.Response(404)

        c_up = httpx.AsyncClient(transport=httpx.MockTransport(_upload_500_handler))
        jenca.set_http_client(c_up, allow_in_test=True)
        try:
            ref_img = tmp_path / "start.png"
            ref_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
            with pytest.raises(RuntimeError, match="upload"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "up_err",
                        "fps": 30,
                        "resolution": [360, 640],
                        "shots": [
                            {
                                "id": "s_up",
                                "duration_s": 2.0,
                                "mode": "i2v",
                                "provider_id": "jenca",
                                "prompt": "upload fail test",
                                "conditioning": [
                                    {
                                        "role": "first_frame",
                                        "ref": str(ref_img),
                                        "mime_type": "image/png",
                                    }
                                ],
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
            assert upload_attempts[0] == 1
            assert job_posts[0] == 0
            # Credits MUST be RELEASED (NOT UNKNOWN_OUTCOME!)
            with container.db.read_connection() as conn:
                rows = conn.execute(
                    "SELECT status FROM credit_ledger WHERE project_id = ?",
                    ("proj-up-err",),
                ).fetchall()
            assert len(rows) == 1 and rows[0]["status"] == "RELEASED"
        finally:
            await c_up.aclose()
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# Domain 5.6 — plate_bridge: download heartbeat, container_hint, atomic no-QA,
#              UUID-safe staging sidecar recovery, transient poll retry,
#              audio forwarding & container.video_bulkheads singleton
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="ffmpeg/ffprobe required")
@pytest.mark.asyncio
async def test_plate_bridge_heartbeat_atomic_no_qa_uuid_cas_bulkheads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = _settings(tmp_path)
    container = build_container(cfg)
    moving_src = _gen_moving_mp4(tmp_path / "moving.mp4", duration_s=2.0)
    moving_bytes = moving_src.read_bytes()
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    try:
        # 1. _build_shot_request forwards generate_audio & audio_prompt
        req_audio = _build_shot_request(
            {
                "id": "s_aud",
                "duration_s": 5.0,
                "prompt": "turbine spool",
                "generate_audio": True,
                "audio_prompt": "deep jet turbine hum",
            },
            width=1080,
            height=1920,
            fps=30,
        )
        assert req_audio.generate_audio is True
        assert req_audio.audio_prompt == "deep jet turbine hum"

        # 2. Container video_bulkheads singleton is used when present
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

        # 3. Transient poll errors retried until succeeded + container_hint forwarded
        #    + UUID-safe staging sidecar preserves remote_job_id, settled_credits & container!
        fal = container.registry.get("fal")
        assert isinstance(fal, FalVideoProvider)
        # Allow 2s duration in test via custom model pricing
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
                        "status_url": "https://queue.fal.run/fal-ai/test-fast/requests/fal-transient-1/status",
                        "response_url": "https://queue.fal.run/fal-ai/test-fast/requests/fal-transient-1",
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

        # Fail CAS put_file once to verify UUID-safe staging sidecar recovery!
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
        assert poll_hits[0] == 3  # survived 2 transient 503 poll errors!
        assert captured_bh == []  # used container.video_bulkheads singleton!

        # Verify UUID-safe sidecar exists in staging dir
        sidecars = list((out_dir / ".videogen_staging").glob("*.meta.json"))
        assert len(sidecars) == 1
        sc_data = json.loads(sidecars[0].read_text(encoding="utf-8"))
        assert sc_data["remote_job_id"] == "fal-transient-1"
        assert sc_data["container"] == "mp4"
        assert sc_data["settled_credits"] > 0

        # Second run recovers from UUID-safe staging & preserves full metadata in CAS!
        res_rec = await materialize_shot_manifest_plates(
            manifest, container, opts, resolver=resolver, cdn_transport=cdn_ok
        )
        assert res_rec["shots"][0]["cas_hit"] is True
        assert res_rec["shots"][0]["qa_verdict"] == "PASS"
        assert (out_dir / "s_v6.qa.json").is_file()
        assert seen_hints[-1] == "mp4"
        cas_meta = container.video_cas.read_metadata(res_rec["shots"][0]["cas_key"])
        assert cas_meta is not None
        assert cas_meta["remote_job_id"] == "fal-transient-1"
        assert cas_meta["settled_credits"] == sc_data["settled_credits"]
        assert cas_meta["container"] == "mp4"
        assert not list((out_dir / ".videogen_staging").glob("*.meta.json"))

        # 4. Subsequent run with run_qa=False MUST atomically publish & unlink stale qa_json!
        opts_noqa = PlateBridgeOptions(
            project_id="proj-v6",
            output_dir=out_dir,
            run_qa=False,
            poll_base_s=0.005,
        )
        res_noqa = await materialize_shot_manifest_plates(
            manifest, container, opts_noqa, resolver=resolver, cdn_transport=cdn_ok
        )
        assert res_noqa["shots"][0]["qa_receipt"] is None
        assert not (out_dir / "s_v6.qa.json").exists()
        assert (out_dir / "s_v6.mp4").is_file()
        assert (out_dir / "s_v6_anchors.json").is_file()

        # 5. Atomic rollback on run_qa=False preserves prior plate + anchors + qa_json on error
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

        # 6. Unconditional download heartbeat lease aborts download when reservation loses RESERVED!
        class _SlowDownloadTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    200,
                    stream=_SlowChunkStream([moving_bytes[:16], moving_bytes[16:]], delay_s=0.2),
                )

        # Force reservation to become UNKNOWN_OUTCOME on first lease tick!
        lease_checked = [0]
        orig_get_res = container.ledger.get_reservation

        def _revoke_on_download(rid: str) -> dict[str, Any] | None:
            row = orig_get_res(rid)
            if row is not None and poll_hits[0] >= 4:
                lease_checked[0] += 1
                if lease_checked[0] >= 1:
                    return {**row, "status": "UNKNOWN_OUTCOME"}
            return row

        monkeypatch.setattr(container.ledger, "get_reservation", _revoke_on_download)
        # Also if A1's refresh_reserved_heartbeat is present, simulate it returning False
        if hasattr(container.ledger, "refresh_reserved_heartbeat"):
            monkeypatch.setattr(
                container.ledger,
                "refresh_reserved_heartbeat",
                lambda *_a, **_kw: False,
            )

        manifest_dl = {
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
        }
        with pytest.raises(VideoDownloadError, match="lease"):
            await materialize_shot_manifest_plates(
                manifest_dl,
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
        with container.db.read_connection() as conn:
            dl_rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-dl-hb",),
            ).fetchall()
        assert len(dl_rows) == 1 and dl_rows[0]["status"] == "UNKNOWN_OUTCOME"
        await c_fal.aclose()
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# Edge-case branch coverage across JCS, guard, Fal, Higgsfield, RunPod, Jenca & poller
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_track_a_videogen_edge_branches_and_error_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.video_gen.cas import _jcs_canonicalize

    # 1. JCS float/Decimal/error edges
    assert _jcs_canonicalize(1e-6) == "0.000001"
    assert _jcs_canonicalize(1e-7) == "1e-7"
    assert _jcs_canonicalize(1e21) == "1e+21"
    assert _jcs_canonicalize(-1e-7) == "-1e-7"
    assert _jcs_canonicalize(Decimal("2.50")) == "2.5"
    assert _jcs_canonicalize([None, True, False, (1, 2)]) == "[null,true,false,[1,2]]"
    with pytest.raises(ValueError, match="Non-finite Decimal"):
        _jcs_canonicalize(Decimal("NaN"))
    with pytest.raises(TypeError, match="strings"):
        _jcs_canonicalize({1: "bad_key"})
    with pytest.raises(TypeError, match="JSON-serializable"):
        _jcs_canonicalize(object())

    # 2. guard.py validation & transient ConnectError retry -> success
    with pytest.raises(ValueError, match="total_timeout_s"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/v.mp4",
            tmp_path / "x.mp4",
            total_timeout_s=0,
        )
    with pytest.raises(ValueError, match="heartbeat_interval_s"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/v.mp4", tmp_path / "x.mp4", heartbeat_interval_s=0
        )
    conn_attempts = [0]

    def _conn_then_ok(_r: httpx.Request) -> httpx.Response:
        conn_attempts[0] += 1
        if conn_attempts[0] == 1:
            raise httpx.ConnectError("transient dns/tcp reset")
        return httpx.Response(200, content=_valid_mp4())

    dl_conn = await download_video_with_expiry_retry(
        "https://cdn.example.com/retry.mp4",
        tmp_path / "conn_ok.mp4",
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(_conn_then_ok),
        backoffs_s=(0.005, 0.005),
    )
    assert conn_attempts[0] == 2 and dl_conn["container"] == "mp4"

    # 3. Fal audio_usd_per_second, audio_price_multipliers & live row without audio surcharge
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf_id:hf_sec")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_key")
    monkeypatch.setenv("JENCA_API_KEY", "jenca_key")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    fal_aud_rate_cfg = cat.providers["fal"].model_copy(
        update={
            "extra": {
                **cat.providers["fal"].extra,
                "audio_usd_per_second": {
                    "fal-ai/kling-video/v2.1/master/text-to-video": "0.35"
                },
            }
        }
    )
    fal_r = FalVideoProvider(fal_aud_rate_cfg, cfg)
    est_rate = await fal_r.estimate_l2(
        VideoGenRequest(prompt="a", mode="t2v", duration_sec=5.0, generate_audio=True),
        live_estimate=False,
    )
    assert est_rate.estimated_usd == Decimal("1.750000")

    fal_mult_cfg = cat.providers["fal"].model_copy(
        update={
            "extra": {
                **cat.providers["fal"].extra,
                "audio_price_multipliers": {
                    "fal-ai/kling-video/v2.1/master/text-to-video": "1.5"
                },
            }
        }
    )
    fal_m = FalVideoProvider(fal_mult_cfg, cfg)
    est_mult = await fal_m.estimate_l2(
        VideoGenRequest(prompt="a", mode="t2v", duration_sec=5.0, generate_audio=True),
        live_estimate=False,
    )
    assert est_mult.estimated_usd == Decimal("2.100000")

    # 4. Higgsfield Idempotency-Key, conditioning, nested jobs[] failed/canceled & payload URLs
    seen_hf_req: list[tuple[dict[str, str], dict[str, Any]]] = []
    hf_polls = iter(
        [
            {"jobs": [{"status": "failed"}], "error": "bad frame"},
            {"jobs": [{"status": "canceled"}]},
            {"status": "completed", "payload": {"video_url": "https://cdn.higgsfield.ai/p.mp4"}},
            {"status": "completed", "video_url": "https://cdn.higgsfield.ai/top.mp4"},
        ]
    )

    def _hf_edge_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen_hf_req.append(
                (dict(request.headers), json.loads(request.content.decode("utf-8")))
            )
            return httpx.Response(201, json={"request_id": "hf-edge-1"})
        return httpx.Response(200, json=next(hf_polls))

    c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_hf_edge_handler))
    try:
        hf = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg, http_client=c_hf)
        sub_hf = await hf.submit_job(
            VideoGenRequest(
                prompt="hf edge",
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
        assert seen_hf_req[0][0]["idempotency-key"] == "idem-key-123"
        assert seen_hf_req[0][1]["image_url"] == "https://cdn.example.com/f.png"
        assert seen_hf_req[0][1]["last_image_url"] == "https://cdn.example.com/l.png"
        assert seen_hf_req[0][1]["video_url"] == "https://cdn.example.com/v.mp4"
        assert (await hf.poll_job(sub_hf)).status == "failed"
        assert (await hf.poll_job(sub_hf)).status == "cancelled"
        p_pv = await hf.poll_job(sub_hf)
        assert p_pv.download_url == "https://cdn.higgsfield.ai/p.mp4"
        p_tv = await hf.poll_job(sub_hf)
        assert p_tv.download_url == "https://cdn.higgsfield.ai/top.mp4"
    finally:
        await c_hf.aclose()

    # 5. RunPod provider_params media URL SSRF, mixed output.images preferring video, cancel edges
    rp_cfg = cat.providers["runpod_comfy"].model_copy(
        update={"base_url": "https://api.runpod.ai/v2/ep-edge"}
    )
    rp_polls = iter(
        [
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
        ]
    )
    c_rp = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"status": "CANCELLED"})
            if r.method == "POST"
            else httpx.Response(200, json=next(rp_polls))
        )
    )
    try:
        rp = RunpodComfyVideoProvider(
            rp_cfg, cfg, http_client=c_rp, resolver=lambda _h: ["93.184.216.34"]
        )
        with pytest.raises(SecurityViolationError):
            validate_comfyui_workflow_single_batch(
                {"1": {"class_type": "KSampler", "inputs": {"denoise": float("nan")}}}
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
        job_rp = SubmittedJob(provider_id="runpod_comfy", remote_job_id="rp-e1", poll_cursor={})
        p_mix = await rp.poll_job(job_rp)
        assert p_mix.download_url == "https://s3/f.mp4"
        p_plain = await rp.poll_job(job_rp)
        assert p_plain.download_url == "https://s3.runpod.net/plain.mp4"
        assert await rp.cancel_job(job_rp) is True

        rp_unconf = RunpodComfyVideoProvider(cat.providers["runpod_comfy"], cfg, http_client=c_rp)
        assert await rp_unconf.cancel_job(job_rp) is False
    finally:
        await c_rp.aclose()

    # 6. Jenca probe_l0 unverified warning, gated live estimate fallback, prepare_submission edges
    jenca_default = JencaVideoProvider(cat.providers["jenca"], cfg)
    l0 = jenca_default.probe_l0()
    assert l0.details["contract_status"] == "unverified_private"
    assert any("unverified_private" in w for w in l0.warnings)
    est_gated = await jenca_default.estimate_l2(
        VideoGenRequest(prompt="test", mode="t2v", duration_sec=5.0),
        live_estimate=True,
    )
    assert est_gated.source == "rate_card"
    assert any("unverified_private" in w for w in est_gated.warnings)

    # 7. _poll_until_terminal permanent HTTP 401 fails fast without retrying
    container = build_container(cfg)
    try:
        poll_401_calls = [0]

        def _401_poll(_r: httpx.Request) -> httpx.Response:
            poll_401_calls[0] += 1
            return httpx.Response(401)

        c_401 = httpx.AsyncClient(transport=httpx.MockTransport(_401_poll))
        try:
            fal_401 = FalVideoProvider(cat.providers["fal"], cfg, http_client=c_401)
            res_id = container.ledger.reserve_with_intent(
                "proj-401", "b" * 64, "fal", "m1", 100
            )
            with pytest.raises(RuntimeError, match="HTTP 401"):
                await _poll_until_terminal(
                    fal_401,
                    SubmittedJob(
                        provider_id="fal",
                        remote_job_id="f-401",
                        poll_cursor={
                            "status_url": "https://queue.fal.run/fal-ai/kling-video/requests/f-401/status"
                        },
                    ),
                    container=container,
                    reservation_id=res_id,
                    poll_timeout_s=5.0,
                    poll_base_s=0.01,
                    heartbeat_interval_s=10.0,
                )
            assert poll_401_calls[0] == 1  # permanent 401 did NOT retry!
        finally:
            await c_401.aclose()
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_stage4_jenca_ssrf_token_higgsfield_mixed_jobs_and_allowlist_brackets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage-4 blockers #3 & #4 + minors #2 & #3 regressions."""
    from persiancraft.providers.video_gen.providers.higgsfield import (
        _extract_higgsfield_raw_status,
    )

    # 1. Higgsfield mixed jobs[] ([completed, in_progress]) MUST NOT report completed!
    mixed_status = _extract_higgsfield_raw_status(
        {"jobs": [{"status": "completed"}, {"status": "in_progress"}]}
    )
    assert mixed_status == "in_progress"
    assert (
        _extract_higgsfield_raw_status(
            {"jobs": [{"status": "completed"}, {"status": "succeeded"}]}
        )
        == "completed"
    )

    # 2. Jenca direct submit_job() ignores caller-injected _jenca_prepared_image_refs SSRF bypass
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-stage4-key")
    cfg = _settings(tmp_path / "s4_jenca")
    cat = load_video_providers_catalog(cfg)
    j_cfg = cat.providers["jenca"].model_copy(
        update={"extra": {**cat.providers["jenca"].extra, "allow_unverified_contract": True}}
    )
    jenca = JencaVideoProvider(j_cfg, cfg)
    bad_req = VideoGenRequest(
        prompt="ssrf bypass attempt",
        mode="i2v",
        duration_sec=3.0,
        conditioning=[
            ConditioningInput(
                role="first_frame",
                ref="http://169.254.169.254/latest/meta-data/",
                mime_type="image/png",
            )
        ],
        provider_params={
            "_jenca_prepared_image_refs": ["http://169.254.169.254/latest/meta-data/"],
            "_jenca_prepared_token": "forged_token",
        },
    )
    with pytest.raises((SecurityViolationError, ValueError)):
        await jenca.submit_job(bad_req)

    # 3. Malformed bracketed IPv4 allowlist entry raises SecurityViolationError (not raw ValueError)
    with pytest.raises(SecurityViolationError):
        load_video_providers_catalog(
            cfg,
            override_raw=json.dumps(
                {"providers": {"fal": {"base_url_allowlist": ["[127.0.0.1]"]}}}
            ),
        )

    # 4. Explicit transient poll error allowlist rejects permanent HTTP 405 immediately
    assert pb._is_transient_poll_error(RuntimeError("HTTP 405 Method Not Allowed")) is False
    assert pb._is_transient_poll_error(RuntimeError("HTTP 503 Service Unavailable")) is True


# ---------------------------------------------------------------------------
# PR #38 CodeRabbit Remediation Regressions (Arch-2, Arch-3, #9, #14-#26)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_pr38_guard_dual_stack_fallback_higgsfield_legacy_poll_and_missing_child_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 #9, #14, #19: guard IPv6 candidate fallback, Higgsfield legacy poll & child status."""
    from persiancraft.providers.video_gen.guard import download_video_ssrf_safe
    from persiancraft.providers.video_gen.providers.higgsfield import (
        _extract_higgsfield_raw_status,
    )

    # #9: download_video_ssrf_safe falls back from unreachable IPv4 to reachable IPv6
    attempted_hosts: list[str] = []

    def _v4_fail_v6_ok(request: httpx.Request) -> httpx.Response:
        attempted_hosts.append(str(request.url.host))
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("ipv4 blackholed", request=request)
        return httpx.Response(200, content=_valid_mp4())

    dl = await download_video_ssrf_safe(
        "https://dual-cdn.example.com/clip.mp4",
        tmp_path / "dual_ok.mp4",
        resolver=lambda _h: ["2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34"],
        transport=httpx.MockTransport(_v4_fail_v6_ok),
    )
    assert dl["container"] == "mp4"
    assert attempted_hosts == ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    # #19: Higgsfield job set with a child missing status MUST stay nonterminal
    assert _extract_higgsfield_raw_status(
        {"jobs": [{"status": "completed"}, {"id": "child-2"}]}
    ) == "running"
    assert _extract_higgsfield_raw_status(
        {"jobs": [{"status": "completed"}, {"status": ""}]}
    ) == "running"
    assert _extract_higgsfield_raw_status(
        {"jobs": [{"status": "completed"}, {"status": "completed"}]}
    ) == "completed"

    # #14: Scoped legacy polling for pre-cutover platform.higgsfield.ai/v1/jobs/{id}
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf_id:hf_sec")
    cfg = _settings(tmp_path / "hf_leg")
    cat = load_video_providers_catalog(cfg)
    polled_urls: list[str] = []

    def _legacy_hf_handler(request: httpx.Request) -> httpx.Response:
        polled_urls.append(str(request.url))
        return httpx.Response(
            200, json={"status": "completed", "video": {"url": "https://cdn.higgsfield.ai/ok.mp4"}}
        )

    c_hf = httpx.AsyncClient(transport=httpx.MockTransport(_legacy_hf_handler))
    try:
        hf = HiggsfieldVideoProvider(cat.providers["higgsfield"], cfg, http_client=c_hf)
        leg_job = SubmittedJob(
            provider_id="higgsfield",
            remote_job_id="legacy-42",
            poll_cursor={"status_url": "https://platform.higgsfield.ai/v1/jobs/legacy-42"},
        )
        res = await hf.poll_job(leg_job)
        assert res.status == "succeeded"
        assert polled_urls == ["https://platform.higgsfield.ai/v1/jobs/legacy-42"]

        # Mismatched job ID or non-/v1/jobs path on legacy host MUST still be blocked
        for bad_cursor in (
            "https://platform.higgsfield.ai/v1/jobs/other-id",
            "https://platform.higgsfield.ai/v1/admin",
            "https://platform.higgsfield.ai/v1/jobs/legacy-42?x=1",
        ):
            with pytest.raises(SecurityViolationError):
                await hf.poll_job(
                    SubmittedJob(
                        provider_id="higgsfield",
                        remote_job_id="legacy-42",
                        poll_cursor={"status_url": bad_cursor},
                    )
                )
    finally:
        await c_hf.aclose()


@pytest.mark.asyncio
async def test_pr38_routing_eligibility_cas_idempotency_and_v1_cutover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 #15, #17, #18 (Arch-3): implicit eligibility, idempotency_key, v1 cutover."""
    from fastapi.testclient import TestClient

    from persiancraft.api.app import create_app
    from persiancraft.providers.video_gen.cas import (
        VideoContentAddressableStore,
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v1,
    )
    from persiancraft.providers.video_gen.router_policy import (
        BeatRoutingCandidate,
        route_manifest_beats,
    )

    cfg = _settings(tmp_path / "rt_cas")
    cat = load_video_providers_catalog(cfg)
    cas = VideoContentAddressableStore(tmp_path / "rt_cas" / "assets" / "video_cas")

    # #15: Implicit incompatible shots (2s t2v, v2v, imageless i2v) route to fallback without
    # consuming AI quota; compatible 5s t2v uses Fal; explicit provider is NEVER rerouted.
    decs = route_manifest_beats(
        [
            BeatRoutingCandidate(
                beat_id="imp_2s",
                request=VideoGenRequest(prompt="short", mode="t2v", duration_sec=2.0),
                requested_provider=None,
            ),
            BeatRoutingCandidate(
                beat_id="imp_v2v",
                request=VideoGenRequest(prompt="v2v", mode="v2v", duration_sec=5.0),
                requested_provider=None,
            ),
            BeatRoutingCandidate(
                beat_id="imp_5s_ok",
                request=VideoGenRequest(prompt="ok", mode="t2v", duration_sec=5.0),
                requested_provider=None,
            ),
            BeatRoutingCandidate(
                beat_id="exp_2s_fal",
                request=VideoGenRequest(prompt="explicit", mode="t2v", duration_sec=2.0),
                requested_provider="fal",
            ),
        ],
        policy=cat.routing_policy,
        providers=cat.providers,
        cas=cas,
    )
    by_id = {d.beat_id: d for d in decs}
    assert by_id["imp_2s"].assigned_provider == "blender_local"
    assert by_id["imp_2s"].consumes_ai_quota is False
    assert by_id["imp_v2v"].assigned_provider == "blender_local"
    assert by_id["imp_5s_ok"].assigned_provider == "fal"
    assert by_id["imp_5s_ok"].consumes_ai_quota is True
    assert by_id["exp_2s_fal"].assigned_provider == "fal"  # explicit NOT silently rerouted

    # #17: provider_params.idempotency_key excluded from render identity
    req_idem_1 = VideoGenRequest(
        prompt="turbine", mode="t2v", duration_sec=5.0, seed=7,
        provider_params={"idempotency_key": "req-1", "cfg_scale": 5},
    )
    req_idem_2 = VideoGenRequest(
        prompt="turbine", mode="t2v", duration_sec=5.0, seed=7,
        provider_params={"idempotency_key": "req-2", "cfg_scale": 5},
    )
    k1, _ = compute_video_cas_key(provider="higgsfield", model_id="m1", req=req_idem_1)
    k2, _ = compute_video_cas_key(provider="higgsfield", model_id="m1", req=req_idem_2)
    assert k1 == k2

    # #18 (Arch-3): Verifiable v1 entry migrates cleanly at 0 cr; unverified v1 requires opt-in
    clip_file = tmp_path / "legacy_clip.mp4"
    clip_file.write_bytes(_valid_mp4())

    req_ver = VideoGenRequest(prompt="verifiable legacy", mode="t2v", duration_sec=5.0, seed=11)
    v1_ver, _ = compute_legacy_video_cas_key_v1(
        provider="fal", model_id="fal-ai/kling-video/v2.1/master/text-to-video", req=req_ver
    )
    v2_ver, _ = compute_video_cas_key(
        provider="fal", model_id="fal-ai/kling-video/v2.1/master/text-to-video", req=req_ver
    )
    assert v1_ver != v2_ver
    cas.put_file(
        v1_ver,
        clip_file,
        metadata={"provider": "fal", **build_video_cas_input_fingerprint(req_ver)},
    )
    mig_path, mig_status = cas.lookup_or_migrate_v1(
        v2_ver,
        legacy_v1_key=v1_ver,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_ver),
    )
    assert mig_path is not None and mig_status == "migrated_v1"
    assert cas.lookup(v2_ver) is not None

    # Unverified v1 entry (missing v2 fields) is NOT silently reused and blocks accidental spend
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_sec")
    cfg_api = _settings(tmp_path / "v1_unver")
    app = create_app(cfg_api)
    with TestClient(app) as client:
        req_unv = VideoGenRequest(prompt="unverified legacy", mode="t2v", duration_sec=5.0, seed=12)
        v1_unv, _ = compute_legacy_video_cas_key_v1(
            provider="fal", model_id="fal-ai/kling-video/v2.1/master/text-to-video", req=req_unv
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

        # plate_bridge blocks silent regeneration without allow_legacy_cas_regeneration=True
        with pytest.raises(RuntimeError, match="allow_legacy_cas_regeneration"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "v1_block",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s1",
                            "duration_s": 5.0,
                            "provider_id": "fal",
                            "prompt": "unverified legacy",
                            "seed": 12,
                        }
                    ],
                },
                app.state.container,
                PlateBridgeOptions(
                    project_id="proj-v1-block",
                    output_dir=tmp_path / "out_v1_block",
                    run_qa=False,
                ),
            )
        assert (
            app.state.container.ledger.project_spent_or_reserved(
                "proj-v1-block", spend_category="video_gen"
            )
            == 0
        )


@pytest.mark.asyncio
async def test_pr38_fal_unconfigured_release_jenca_bool_optin_and_no_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 #16, #24, #25: unconfigured Fal releases, Jenca strict bool True, >64 prep safe."""
    # #16: Unconfigured implicit Fal shot releases credits cleanly (NOT UNKNOWN_OUTCOME)
    for var in ("FAL_KEY", "PERSIANCRAFT_FAL_API_KEY", "CREDENTIALS_DIRECTORY"):
        monkeypatch.delenv(var, raising=False)
    cfg = _settings(tmp_path / "fal_unconf")
    container = build_container(cfg)
    try:
        with pytest.raises(RuntimeError, match="not configured"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "fal_no_key",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [{"id": "s1", "duration_s": 5.0, "prompt": "implicit fal no key"}],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-fal-unconf",
                    output_dir=tmp_path / "out_fal_unconf",
                    run_qa=False,
                ),
            )
        with container.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT status FROM credit_ledger WHERE project_id = ?",
                ("proj-fal-unconf",),
            ).fetchall()
        assert len(rows) == 1 and rows[0]["status"] == "RELEASED"
    finally:
        await container.aclose()

    # #24: Jenca requires Boolean True (string "false" MUST stay disabled!)
    monkeypatch.setenv("JENCA_API_KEY", "jenca_test_bool_key")
    cfg_j = _settings(tmp_path / "jenca_bool")
    cat_j = load_video_providers_catalog(cfg_j)
    j_str_false_cfg = cat_j.providers["jenca"].model_copy(
        update={"extra": {**cat_j.providers["jenca"].extra, "allow_unverified_contract": "false"}}
    )
    j_false = JencaVideoProvider(j_str_false_cfg, cfg_j)
    assert j_false._contract_verified_or_opted_in() is False
    l0_bad = j_false.probe_l0()
    assert l0_bad.details["allow_unverified_contract"] is False
    assert any("non-boolean" in w for w in l0_bad.warnings)
    with pytest.raises(RuntimeError, match="allow_unverified_contract"):
        await j_false.prepare_submission(VideoGenRequest(prompt="x", mode="t2v", duration_sec=3.0))

    # #25: Opted-in Jenca prepared upload survives >64 concurrent preparations without re-upload
    upload_calls = [0]
    submitted_refs: list[list[str]] = []

    def _jenca_many_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/media/upload":
            upload_calls[0] += 1
            return httpx.Response(200, json={"url": f"https://cdn.jenca.ai/u{upload_calls[0]}.png"})
        if request.url.path == "/v1/jobs":
            body = json.loads(request.content.decode("utf-8"))
            submitted_refs.append(list(body.get("image_refs") or []))
            return httpx.Response(202, json={"job_id": "jc-many-1"})
        return httpx.Response(404)

    j_true_cfg = cat_j.providers["jenca"].model_copy(
        update={"extra": {**cat_j.providers["jenca"].extra, "allow_unverified_contract": True}}
    )
    img_path = tmp_path / "frame.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    c_j = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_many_handler))
    try:
        j_ok = JencaVideoProvider(j_true_cfg, cfg_j, http_client=c_j)
        req_first = VideoGenRequest(
            prompt="first",
            mode="i2v",
            duration_sec=3.0,
            conditioning=[
                ConditioningInput(role="first_frame", ref=str(img_path), mime_type="image/png")
            ],
        )
        prepared_first = await j_ok.prepare_submission(req_first)
        assert upload_calls[0] == 1
        # Prepare 70 other requests (> old 64-entry store limit)
        for i in range(70):
            await j_ok.prepare_submission(
                VideoGenRequest(prompt=f"other {i}", mode="t2v", duration_sec=3.0)
            )
        # First prepared request MUST submit with its original uploaded ref & ZERO re-upload!
        await j_ok.submit_job(prepared_first)
        assert upload_calls[0] == 1
        assert submitted_refs == [["https://cdn.jenca.ai/u1.png"]]
    finally:
        await c_j.aclose()


@pytest.mark.asyncio
async def test_pr38_plate_bridge_cancel_unknown_claim_race_exec_deadline_and_commit_reserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 Arch-2, #20, #21, #22, #23: cancelled->UNKNOWN, post-prep claim, poll dl, settle."""
    monkeypatch.setenv("HIGGSFIELD_API_KEY", "hf_id:hf_sec")
    monkeypatch.setenv("FAL_KEY", "fal_id:fal_sec")
    monkeypatch.setenv("RUNPOD_API_KEY", "rp_key_late")
    cfg = _settings(tmp_path / "pb_pr38")
    container = build_container(cfg)
    try:
        # #20: Higgsfield "canceled" without billing evidence marks UNKNOWN_OUTCOME (NOT RELEASED)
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

        # #21 (Arch-2): If reservation is taken out of RESERVED during prepare_submission,
        # plate_bridge aborts BEFORE dispatch_started & sends ZERO submit_job calls!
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

        async def _prep_that_loses_reservation(req: VideoGenRequest) -> VideoGenRequest:
            res = await orig_prep(req)
            with container.db.read_connection() as conn:
                rid = conn.execute(
                    "SELECT reservation_id FROM credit_ledger WHERE project_id = ?",
                    ("proj-claim-race",),
                ).fetchone()["reservation_id"]
            container.ledger.mark_unknown_outcome(rid, reason="reaped_during_prep")
            return res

        monkeypatch.setattr(fal, "prepare_submission", _prep_that_loses_reservation)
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

        # #22: _poll_until_terminal applies execution_deadline_s to an in-flight slow poll_job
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
                    await asyncio.sleep(0.25)  # exceeds execution_deadline_s=0.05 mid-poll!
                except asyncio.CancelledError:
                    second_poll_cancelled[0] = True
                    raise
                return httpx.Response(
                    200, json={"status": "COMPLETED", "output": {"video_url": "https://cdn/v.mp4"}}
                )

        cat = load_video_providers_catalog(cfg)
        rp_cfg = cat.providers["runpod_comfy"].model_copy(
            update={"base_url": "https://api.runpod.ai/v2/ep-late"}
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
                            "status_url": "https://api.runpod.ai/v2/ep-late/status/late-1",
                            "cancel_url": "https://api.runpod.ai/v2/ep-late/cancel/late-1",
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
            assert second_poll_started[0] is True
            assert second_poll_cancelled[0] is True
            assert cancelled_late == ["late-1"]
        finally:
            await c_late.aclose()

        # #23 (Arch-2): commit_reserved requires live RESERVED lease in the settlement tx;
        # UNKNOWN_OUTCOME cannot be committed by live-download settlement!
        from persiancraft.core.ledger import CreditGovernorError

        res_settle = container.ledger.reserve_with_intent(
            "proj-settle-lease", "e" * 64, "fal", "kling", 150
        )
        container.ledger.mark_unknown_outcome(res_settle, reason="lease_lost_before_commit")
        with pytest.raises(CreditGovernorError, match="RESERVED"):
            container.ledger.commit_reserved(res_settle, 150)
        # Reconciliation via commit() remains separate and still works
        container.ledger.commit(res_settle, 150)
        assert container.ledger.get_reservation(res_settle)["status"] == "COMMITTED"  # type: ignore[index]
    finally:
        await container.aclose()


async def test_round2_videogen_guard_cas_router_providers_and_plate_bridge_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 Round 2: guard staging, bool generate_audio, v1 staged block, router, fal/jenca."""
    from persiancraft.providers.render.plate_mux import validate_shot_manifest
    from persiancraft.providers.video_gen.cas import (
        VideoContentAddressableStore,
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v1,
        compute_video_cas_key,
    )
    from persiancraft.providers.video_gen.guard import (
        VideoDownloadError,
        download_video_with_expiry_retry,
    )
    from persiancraft.providers.video_gen.plate_bridge import (
        PlateBridgeOptions,
        _acquire_download_slot_with_heartbeat,
        _build_shot_request,
        materialize_shot_manifest_plates,
    )
    from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
    from persiancraft.providers.video_gen.providers.jenca import JencaVideoProvider
    from persiancraft.providers.video_gen.router_policy import (
        BeatRoutingCandidate,
        _is_implicit_provider_eligible,
        route_manifest_beats,
    )

    monkeypatch.setenv("FAL_KEY", "fal-test")
    monkeypatch.setenv("JENCA_API_KEY", "jenca-test")
    cfg = _settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    mp4_bytes = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64

    # 1. Inline #11: heartbeat failure in download_video_with_expiry_retry preserves target_path
    existing_target = tmp_path / "existing_plate.mp4"
    existing_target.write_bytes(b"precious-existing-content")

    class _SlowCdnTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0.2)
            return httpx.Response(200, content=mp4_bytes, headers={"Content-Type": "video/mp4"})

    async def _lost_lease() -> bool:
        return False

    with pytest.raises(VideoDownloadError, match="lease lost"):
        await download_video_with_expiry_retry(
            "https://cdn.example/clip.mp4",
            existing_target,
            resolver=lambda _h: ["93.184.216.34"],
            transport=_SlowCdnTransport(),
            heartbeat_lease=_lost_lease,
            heartbeat_interval_s=0.01,
        )
    assert existing_target.read_bytes() == b"precious-existing-content"

    # 2. Inline #12: strict bool generate_audio in validate_shot_manifest & _build_shot_request
    bad_manifest = {
        "subject_id": "strict_bool",
        "fps": 30,
        "resolution": [1080, 1920],
        "shots": [{"id": "s1", "duration_s": 5.0, "generate_audio": "false"}],
    }
    with pytest.raises(ValueError, match="generate_audio must be a boolean"):
        validate_shot_manifest(bad_manifest)
    with pytest.raises(ValueError, match="generate_audio must be a boolean"):
        _build_shot_request(
            {"id": "s1", "duration_s": 5.0, "generate_audio": "false"},
            width=1080,
            height=1920,
            fps=30,
        )

    # 3. Additional #9: CAS v1 migration rejects non-bool generate_audio ("false")
    cas = VideoContentAddressableStore(tmp_path / "r2_cas")
    src_mp4 = tmp_path / "src_r2.mp4"
    src_mp4.write_bytes(mp4_bytes)
    req_audio_false = VideoGenRequest(
        prompt="brass gear",
        mode="t2v",
        duration_sec=5.0,
        aspect_ratio="9:16",
        generate_audio=False,
    )
    v2_k, _ = compute_video_cas_key(
        provider="fal", model_id="kling", req=req_audio_false
    )
    v1_k, _ = compute_legacy_video_cas_key_v1(
        provider="fal", model_id="kling", req=req_audio_false
    )
    cas.put_file(
        v1_k,
        src_mp4,
        ext="mp4",
        metadata={
            "aspect_ratio": "9:16",
            "generate_audio": "false",
            "audio_prompt_nfc": "",
            "provider_params": {},
        },
    )
    path_mig, status_mig = cas.lookup_or_migrate_v1(
        v2_k,
        legacy_v1_key=v1_k,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_audio_false),
    )
    assert path_mig is None and status_mig == "legacy_v1_unverified"

    # 4. Inline #14 & Outside-diff #1 & Addl #7: router CAS-first, fallback v1, slash model_id
    jenca_req = VideoGenRequest(prompt="cached jenca beat", mode="t2v", duration_sec=5.0)
    jenca_model = cat.providers["jenca"].default_model or "jenca-video-v1"
    jenca_key, _ = compute_video_cas_key(
        provider="jenca", model_id=jenca_model, req=jenca_req
    )
    cas.put_file(jenca_key, src_mp4, ext="mp4", metadata={"provider": "jenca"})

    # Also store verified legacy v1 clip for blender_local fallback on beat 2
    overflow_req = VideoGenRequest(prompt="overflow beat", mode="t2v", duration_sec=5.0)
    fb_model = cat.providers["blender_local"].default_model or "blender_4_5_cutaway"
    fb_v1, _ = compute_legacy_video_cas_key_v1(
        provider="blender_local", model_id=fb_model, req=overflow_req
    )
    cas.put_file(
        fb_v1,
        src_mp4,
        ext="mp4",
        metadata=build_video_cas_input_fingerprint(overflow_req),
    )

    policy_jenca_default = cat.routing_policy.model_copy(
        update={"default_cloud_provider": "jenca", "max_ai_beats_per_project": 0}
    )
    routed = route_manifest_beats(
        [
            BeatRoutingCandidate(beat_id="b_cached_jenca", request=jenca_req),
            BeatRoutingCandidate(
                beat_id="b_overflow", request=overflow_req, requested_provider="fal"
            ),
        ],
        policy=policy_jenca_default,
        providers=cat.providers,
        cas=cas,
    )
    # Cached Jenca clip is reused at 0 credits even with allow_unverified_contract=False!
    assert routed[0].assigned_provider == "jenca"
    assert routed[0].cas_hit is True
    assert routed[0].consumes_ai_quota is False
    # Quota-overflow fallback beat finds & migrates verified v1 blender_local CAS clip!
    assert routed[1].assigned_provider == "blender_local"
    assert routed[1].cas_hit is True

    # Additional #7 & Round 3: leading-slash pricing mode check, Fal validator & pricing parity
    fal_cfg = cat.providers["fal"]
    req_5s_t2v_with_img = VideoGenRequest(
        prompt="five sec t2v with first frame",
        mode="t2v",
        duration_sec=5.0,
        conditioning=[
            ConditioningInput(
                role="first_frame",
                ref="https://cdn.example/frame.png",
                mime_type="image/png",
            )
        ],
    )
    # 5s + first_frame passes Kling duration & image checks -> ONLY pricing row's mode fails!
    assert (
        _is_implicit_provider_eligible(
            fal_cfg, "/fal-ai/kling-video/v2.1/standard/image-to-video", req_5s_t2v_with_img
        )
        is False
    )
    assert _is_implicit_provider_eligible(fal_cfg, "/../escape", req_audio_false) is False
    assert (
        _is_implicit_provider_eligible(fal_cfg, "org/model?variant=x", req_audio_false) is False
    )

    # Round 3 Inline #10: Fal estimate_l2 prices leading-slash master model identically ($1.40)
    fal_est_provider = FalVideoProvider(fal_cfg, cfg)
    est_plain = await fal_est_provider.estimate_l2(
        VideoGenRequest(
            prompt="master rate check",
            mode="t2v",
            model_id="fal-ai/kling-video/v2.1/master/text-to-video",
            duration_sec=5.0,
        ),
        live_estimate=False,
    )
    est_slash = await fal_est_provider.estimate_l2(
        VideoGenRequest(
            prompt="master rate check",
            mode="t2v",
            model_id="/fal-ai/kling-video/v2.1/master/text-to-video",
            duration_sec=5.0,
        ),
        live_estimate=False,
    )
    assert est_slash.estimated_usd == est_plain.estimated_usd == Decimal("1.400000")
    assert est_slash.estimated_credits == est_plain.estimated_credits

    # 5. Additional #5 & Round 3: Fal prepare_submission works with queue-only base_url_allowlist
    fal_queue_only_cfg = fal_cfg.model_copy(
        update={
            "base_url_allowlist": ["queue.fal.run"],
            "base_url": "https://api.fal.ai",
        }
    )
    fal_q = FalVideoProvider(fal_queue_only_cfg, cfg)
    with pytest.raises(SecurityViolationError, match="base_url_allowlist"):
        fal_q._api_base()
    prepped_fal = await fal_q.prepare_submission(
        VideoGenRequest(prompt="queue only", mode="t2v", duration_sec=5.0)
    )
    assert prepped_fal.prompt == "queue only"

    # 6. Additional #8: Jenca submit_job ignores stale _prepared_context after conditioning mutation
    img_a = tmp_path / "img_a.png"
    img_b = tmp_path / "img_b.png"
    img_a.write_bytes(b"\x89PNG\r\n\x1a\nAAAA")
    img_b.write_bytes(b"\x89PNG\r\n\x1a\nBBBB")
    jenca_uploads: list[str] = []
    submitted_payloads: list[dict[str, Any]] = []

    def _jenca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/media/upload"):
            body_text = request.content.decode("latin1")
            tag = "img_b" if "BBBB" in body_text else "img_a"
            jenca_uploads.append(tag)
            return httpx.Response(200, json={"url": f"https://cdn.jenca.ai/{tag}.png"})
        if request.url.path.endswith("/v1/jobs"):
            submitted_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(201, json={"job_id": "jc-r2-1"})
        return httpx.Response(404)

    jenca_cfg = cat.providers["jenca"].model_copy(
        update={"extra": {**cat.providers["jenca"].extra, "allow_unverified_contract": True}}
    )
    c_jenca = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_handler))
    try:
        jenca_p = JencaVideoProvider(jenca_cfg, cfg, http_client=c_jenca)
        j_req = VideoGenRequest(
            prompt="mutated cond",
            mode="i2v",
            duration_sec=5.0,
            conditioning=[
                ConditioningInput(role="first_frame", ref=str(img_a), mime_type="image/png")
            ],
        )
        prepared_j = await jenca_p.prepare_submission(j_req)
        assert jenca_uploads == ["img_a"]
        # Mutate conditioning AFTER prepare_submission -> submit_job MUST re-upload img_b!
        prepared_j.conditioning = [
            ConditioningInput(role="first_frame", ref=str(img_b), mime_type="image/png")
        ]
        await jenca_p.submit_job(prepared_j)
        assert jenca_uploads == ["img_a", "img_b"]
        assert submitted_payloads[-1]["image_refs"] == ["https://cdn.jenca.ai/img_b.png"]
    finally:
        await c_jenca.aclose()

    # 7. Arch-R2-#2 & Round 3: event-driven download-slot heartbeat + Arch-R3-#4 no double release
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

    # Arch-R3-#4: simultaneous slot acquire + heartbeat failure releases permit ONCE (never 2x!)
    sem_race = asyncio.Semaphore(1)
    await sem_race.acquire()
    release_calls = [0]
    orig_release = sem_race.release

    def _counting_release() -> None:
        release_calls[0] += 1
        orig_release()

    monkeypatch.setattr(sem_race, "release", _counting_release)

    async def _release_then_fail_hb() -> bool:
        # Release the semaphore right before reporting lease loss so both tasks finish together
        orig_release()
        await asyncio.sleep(0)
        return False

    with pytest.raises(VideoDownloadError, match="lease lost"):
        async with _acquire_download_slot_with_heartbeat(
            sem_race, heartbeat_lease=_release_then_fail_hb, heartbeat_interval_s=0.001
        ):
            pass
    assert release_calls[0] <= 1
    assert sem_race._value == 1

    # Round 3 Inline #7 & #8: parent cancellation during hb_task teardown propagates without publish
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
    assert yielded_cancelled[0] is False
    assert sem_cancel._value == 1

    guard_target = tmp_path / "guard_cancel_target.mp4"
    guard_target.write_bytes(b"original-untouched")
    ghb_ready = asyncio.Event()
    ghb_in_cleanup = asyncio.Event()
    ghb_allow_exit = asyncio.Event()

    async def _guard_slow_hb() -> bool:
        ghb_ready.set()
        try:
            await asyncio.sleep(10.0)
        finally:
            ghb_in_cleanup.set()
            await ghb_allow_exit.wait()
        return True

    class _SyncCdnTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            await ghb_ready.wait()
            return httpx.Response(200, content=mp4_bytes, headers={"Content-Type": "video/mp4"})

    async def _run_guard_cancel() -> dict[str, Any]:
        return await download_video_with_expiry_retry(
            "https://cdn.example/clip.mp4",
            guard_target,
            resolver=lambda _h: ["93.184.216.34"],
            transport=_SyncCdnTransport(),
            heartbeat_lease=_guard_slow_hb,
            heartbeat_interval_s=0.001,
        )

    guard_cancel_task = asyncio.create_task(_run_guard_cancel())
    await asyncio.wait_for(ghb_in_cleanup.wait(), timeout=2.0)
    guard_cancel_task.cancel()
    ghb_allow_exit.set()
    with pytest.raises(asyncio.CancelledError):
        await guard_cancel_task
    assert guard_target.read_bytes() == b"original-untouched"

    # 8. Inline #13 & Arch-R2-#1 + Arch-R2-#3: sidecar-free v1 staged clip blocks regeneration;
    #    lost reservation before prepare_submission blocks Jenca local upload inside bulkheads.jobs
    container = build_container(cfg)
    try:
        out_staged = tmp_path / "out_v1_staged"
        staging_dir = out_staged / ".videogen_staging"
        staging_dir.mkdir(parents=True, exist_ok=True)
        shot_req = VideoGenRequest(
            prompt="pre-cutover staged",
            mode="t2v",
            duration_sec=5.0,
            aspect_ratio="9:16",
            width=1080,
            height=1920,
            fps=30,
        )
        fal_model = (
            cat.providers["fal"].default_model
            or "fal-ai/kling-video/v2.1/standard/text-to-video"
        )
        v1_staged_key, _ = compute_legacy_video_cas_key_v1(
            provider="fal", model_id=fal_model, req=shot_req
        )
        res_old = container.ledger.reserve_with_intent(
            "proj-v1-staged", v1_staged_key, "fal", fal_model, 100
        )
        container.ledger.commit(res_old, 100)
        # Write sidecar-free committed v1 staged file: <v1_key>.<res_id>.mp4
        (staging_dir / f"{v1_staged_key}.{res_old}.mp4").write_bytes(mp4_bytes)

        with pytest.raises(RuntimeError, match="Unverified pre-v2 staged clip"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "v1_staged_guard",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s_v1",
                            "duration_s": 5.0,
                            "provider_id": "fal",
                            "model_id": fal_model,
                            "prompt": "pre-cutover staged",
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-v1-staged-run",
                    output_dir=out_staged,
                    run_qa=False,
                    allow_legacy_cas_regeneration=False,
                ),
            )

        # Arch-R2-#3: If pre-prep claim fails, prepare_submission is NEVER called (0 media uploads)
        fal_inst = container.registry.get("fal")
        assert isinstance(fal_inst, FalVideoProvider)
        prep_called = [0]
        orig_claim = container.ledger.claim_reserved_dispatch

        def _deny_claim(_rid: str) -> bool:
            return False

        async def _spy_prep(r: VideoGenRequest) -> VideoGenRequest:
            prep_called[0] += 1
            return r

        monkeypatch.setattr(container.ledger, "claim_reserved_dispatch", _deny_claim)
        monkeypatch.setattr(fal_inst, "prepare_submission", _spy_prep)
        try:
            with pytest.raises(RuntimeError, match="no longer RESERVED before preparation"):
                await materialize_shot_manifest_plates(
                    {
                        "subject_id": "pre_prep_claim",
                        "fps": 30,
                        "resolution": [1080, 1920],
                        "shots": [
                            {
                                "id": "s_pre",
                                "duration_s": 5.0,
                                "provider_id": "fal",
                                "prompt": "abort before upload",
                            }
                        ],
                    },
                    container,
                    PlateBridgeOptions(
                        project_id="proj-pre-prep-claim",
                        output_dir=tmp_path / "out_pre_prep",
                        run_qa=False,
                    ),
                )
            assert prep_called[0] == 0
        finally:
            monkeypatch.setattr(container.ledger, "claim_reserved_dispatch", orig_claim)

        # Round 3 Inline #9: pre-v2 RunPod workflow hash (`cfg: 7.0`) finds pre-v2 clip & blocks
        from persiancraft.providers.video_gen.providers.runpod_comfy import (
            compute_legacy_comfyui_workflow_hash_v1,
            validate_comfyui_workflow_single_batch,
        )

        wf_float = {"1": {"class_type": "KSampler", "inputs": {"cfg": 7.0, "batch_size": 1}}}
        v2_wf_hash = validate_comfyui_workflow_single_batch(wf_float)
        v1_wf_hash = compute_legacy_comfyui_workflow_hash_v1(wf_float)
        assert v2_wf_hash != v1_wf_hash  # JCS writes `7`, pre-v2 json.dumps writes `7.0`
        rp_model = cat.providers["runpod_comfy"].default_model or "comfyui-wan22-l40s"
        rp_req_float = VideoGenRequest(
            prompt="runpod pre-v2 float cfg",
            mode="t2v",
            model_id=rp_model,
            duration_sec=5.0,
            aspect_ratio="9:16",
            width=1080,
            height=1920,
            fps=30,
            provider_params={"workflow": wf_float},
        )
        v1_rp_key, _ = compute_legacy_video_cas_key_v1(
            provider="runpod_comfy",
            model_id=rp_model,
            req=rp_req_float,
            workflow_hash=v1_wf_hash,
        )
        # Put an unverified pre-v2 CAS entry under the pre-JCS workflow hash key
        container.video_cas.put_file(
            v1_rp_key, src_mp4, ext="mp4", metadata={"provider": "runpod_comfy"}
        )
        with pytest.raises(RuntimeError, match="Unverified pre-v2 Video CAS entry"):
            await materialize_shot_manifest_plates(
                {
                    "subject_id": "rp_pre_v2_float",
                    "fps": 30,
                    "resolution": [1080, 1920],
                    "shots": [
                        {
                            "id": "s_rp_float",
                            "duration_s": 5.0,
                            "provider_id": "runpod_comfy",
                            "model_id": rp_model,
                            "prompt": "runpod pre-v2 float cfg",
                            "provider_params": {"workflow": wf_float},
                        }
                    ],
                },
                container,
                PlateBridgeOptions(
                    project_id="proj-rp-pre-v2-float",
                    output_dir=tmp_path / "out_rp_float",
                    run_qa=False,
                    allow_legacy_cas_regeneration=False,
                ),
            )
    finally:
        await container.aclose()


