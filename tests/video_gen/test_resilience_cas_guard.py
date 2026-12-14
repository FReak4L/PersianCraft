"""Circuit breaker, token bucket, bulkheads, Video CAS, download guard, and hardening."""

from __future__ import annotations

import asyncio
import errno
import gzip
import json
import os
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.container import build_container
from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import (
    SecurityViolationError,
    redact_value,
    validate_external_url,
)
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    _jcs_canonicalize,
    build_video_cas_input_fingerprint,
    compute_legacy_video_cas_key_v1,
    compute_normalized_plate_key,
    compute_video_cas_key,
    materialize_plate,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.guard import (
    VideoDownloadError,
    download_video_ssrf_safe,
    download_video_with_expiry_retry,
)
from persiancraft.providers.video_gen.models import VideoGenRequest
from persiancraft.providers.video_gen.providers.blender_local import BlenderLocalVideoProvider
from persiancraft.providers.video_gen.providers.fal import FalVideoProvider
from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.video_gen.resilience import (
    AsyncTokenBucket,
    CircuitBreakerOpenError,
    SlidingWindowCircuitBreaker,
    SlidingWindowRateLimiter,
    VideoGenBulkheads,
    decorrelated_jitter_sleep,
    interruptible_sleep,
)

from ._helpers import SlowChunkStream, isolated_settings, valid_mp4_bytes


@pytest.mark.asyncio
async def test_resilience_circuit_breaker_token_bucket_jitter_and_shutdown() -> None:
    now = [100.0]
    cb = SlidingWindowCircuitBreaker(
        window_s=180.0,
        min_samples=5,
        failure_threshold=0.5,
        open_cooldown_s=30.0,
        half_open_successes=2,
        clock=lambda: now[0],
    )
    for _ in range(4):
        cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()  # 5th sample -> 100% >= 50% -> open
    assert cb.state == "open"
    assert not hasattr(cb, "allow_request")
    assert not hasattr(cb, "acquire_request_token")
    assert cb.acquire_request_context()[0] is False

    now[0] += 31.0
    allowed1, tok1, gen1 = cb.acquire_request_context()
    assert allowed1 is True and tok1 is not None
    assert cb.state == "half_open"
    cb.record_success(probe_token=tok1, generation=gen1)
    assert cb.state == "half_open"
    allowed2, tok2, gen2 = cb.acquire_request_context()
    assert allowed2 is True and tok2 is not None
    cb.record_success(probe_token=tok2, generation=gen2)
    assert cb.state == "closed"

    # Re-open from half_open on failure
    for _ in range(5):
        cb.record_failure()
    now[0] += 31.0
    allowed3, tok3, gen3 = cb.acquire_request_context()
    assert allowed3 is True and tok3 is not None
    cb.record_failure(probe_token=tok3, generation=gen3)
    assert cb.state == "open"

    # Token bucket & shutdown-interruptible sleep
    tb = AsyncTokenBucket(limit=10, window_s=10.0, clock=lambda: now[0])
    assert tb.capacity == 5.0
    assert abs(tb.rate - 0.85) < 1e-6
    for _ in range(5):
        assert tb.try_acquire()[0] is True
    allowed, retry_s = tb.try_acquire()
    assert allowed is False and retry_s > 0

    evt = asyncio.Event()
    evt.set()
    assert await interruptible_sleep(10.0, shutdown_event=evt) is True
    assert await tb.acquire(1.0, shutdown_event=evt) is False
    assert 0.5 <= decorrelated_jitter_sleep(1.0, base_s=0.5, cap_s=8.0) <= 8.0

    limiter = SlidingWindowRateLimiter(max_requests=2, window_s=60.0, clock=lambda: now[0])
    assert limiter.check("op:probe") == (True, 0)
    assert limiter.check("op:probe") == (True, 0)
    ok, retry_after = limiter.check("op:probe")
    assert ok is False and retry_after >= 1

    bh = VideoGenBulkheads()
    assert bh.max_concurrent_jobs == 3
    assert bh.max_concurrent_downloads == 2
    assert bh.max_concurrent_ffprobe == 2


def test_video_cas_nfc_key_atomic_0444_and_exdev_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cas = VideoContentAddressableStore(tmp_path / "video_cas")
    req_nfc = VideoGenRequest(
        prompt="caf\u00e9 \u06a9\u0627\u0641\u0647\u200c\u06cc مدرن",
        mode="t2v",
        duration_sec=5.0,
    )
    req_nfd = VideoGenRequest(
        prompt="  cafe\u0301   \t\n  \u06a9\u0627\u0641\u0647\u200c\u06cc   مدرن  ",
        mode="t2v",
        duration_sec=5.3,
        width=720,
        height=1280,
        fps=24,
    )
    assert req_nfc.prompt != req_nfd.prompt
    key1, seed1 = compute_video_cas_key(
        provider="wavespeed", model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast", req=req_nfc
    )
    key2, seed2 = compute_video_cas_key(
        provider="wavespeed", model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast", req=req_nfd
    )
    assert key1 == key2 and seed1 == seed2
    assert cas.get_key_lock(key1) is cas.get_key_lock(key1)

    src = tmp_path / "raw.mp4"
    src.write_bytes(valid_mp4_bytes())
    stored = cas.put_file(key1, src, metadata={"provider": "wavespeed"})
    assert stored.is_file()
    assert (os.stat(stored).st_mode & 0o777) == 0o444
    assert cas.lookup(key1) == stored
    assert cas.read_metadata(key1)["provider"] == "wavespeed"

    # Hardlink materialization
    plate1 = tmp_path / "plates" / "s01.mp4"
    cas.materialize_plate(key1, plate1)
    assert plate1.read_bytes() == src.read_bytes()

    # EXDEV fallback materialization
    def _raise_exdev(_src: Any, _dst: Any) -> None:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", _raise_exdev)
    plate2 = tmp_path / "plates" / "s02.mp4"
    cas.materialize_plate(key1, plate2)
    assert plate2.read_bytes() == src.read_bytes()


@pytest.mark.asyncio
async def test_guard_ssrf_download_redirects_gzip_size_and_expiry_retry(tmp_path: Path) -> None:
    mp4_data = valid_mp4_bytes()
    seen_requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        host_hdr = request.headers.get("host", "")
        if request.url.path == "/hop1":
            return httpx.Response(302, headers={"Location": "/hop2"})
        if request.url.path == "/hop2":
            return httpx.Response(
                302, headers={"Location": "https://cdn2.example.com/final.mp4"}
            )
        if request.url.path == "/downgrade":
            return httpx.Response(302, headers={"Location": "http://cdn2.example.com/final.mp4"})
        if request.url.path == "/loop":
            return httpx.Response(302, headers={"Location": "/loop"})
        if request.url.path == "/gzip":
            return httpx.Response(
                200,
                headers={"Content-Encoding": "gzip"},
                content=gzip.compress(mp4_data),
            )
        if request.url.path == "/toobig":
            return httpx.Response(200, content=mp4_data + b"\x00" * 2048)
        if request.url.path == "/notvideo":
            return httpx.Response(200, content=b"<html>not a video</html>")
        assert host_hdr in {"cdn1.example.com", "cdn2.example.com"}
        assert "authorization" not in {k.lower() for k in request.headers}
        assert request.headers.get("accept-encoding") == "identity"
        assert request.extensions.get("sni_hostname") in {"cdn1.example.com", "cdn2.example.com"}
        return httpx.Response(200, content=mp4_data)

    transport = httpx.MockTransport(_handler)
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    out = tmp_path / "dl.mp4"
    info = await download_video_ssrf_safe(
        "https://cdn1.example.com/hop1",
        out,
        resolver=resolver,
        transport=transport,
    )
    assert info["container"] == "mp4"
    assert info["redirects"] == 2
    assert out.read_bytes() == mp4_data

    # Reject HTTP downgrade, >3 redirects, gzip encoding, >max_bytes, invalid container
    for bad_path, kw in [
        ("/downgrade", {}),
        ("/loop", {"max_redirects": 3}),
        ("/gzip", {}),
        ("/toobig", {"max_bytes": 512}),
        ("/notvideo", {}),
    ]:
        bad_out = tmp_path / f"bad_{bad_path.strip('/')}.mp4"
        with pytest.raises(SecurityViolationError):
            await download_video_ssrf_safe(
                f"https://cdn1.example.com{bad_path}",
                bad_out,
                resolver=resolver,
                transport=transport,
                **kw,
            )
        assert not bad_out.exists()
        assert not list(tmp_path.glob(f".{bad_out.name}.*.part"))

    # Transient 502 retry before expiry succeeds at 0 credits
    attempts = [0]

    def _flaky_handler(_req: httpx.Request) -> httpx.Response:
        attempts[0] += 1
        if attempts[0] == 1:
            return httpx.Response(502, content=b"bad gateway")
        return httpx.Response(200, content=mp4_data)

    flaky_out = tmp_path / "flaky.mp4"
    res = await download_video_with_expiry_retry(
        "https://cdn1.example.com/final.mp4",
        flaky_out,
        download_url_expires_at=(datetime.now(UTC) + timedelta(seconds=300)).isoformat(),
        resolver=resolver,
        transport=httpx.MockTransport(_flaky_handler),
        backoffs_s=(0.01, 0.01),
    )
    assert attempts[0] == 2
    assert res["container"] == "mp4"

    # Non-200 permanent error raises VideoDownloadError
    with pytest.raises(VideoDownloadError):
        await download_video_with_expiry_retry(
            "https://cdn1.example.com/final.mp4",
            tmp_path / "err404.mp4",
            resolver=resolver,
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
            backoffs_s=(0.01,),
        )


@pytest.mark.asyncio
async def test_goal1_coderabbit_hardening_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for non-ASCII headers, port 0, half-open CB, shutdown TB, CWE-201 & CAS."""
    raw_hdrs = httpx.Headers(
        [(b"x-opaque", b"\xff\xfe"), (b"authorization", b"Bearer secret_tok_99")]
    )
    redacted_hdrs = redact_value(raw_hdrs)
    assert isinstance(redacted_hdrs, str) and "secret_tok_99" not in redacted_hdrs

    with pytest.raises(SecurityViolationError, match="Port 0"):
        validate_external_url(
            "https://cdn.example.com:0/v.mp4",
            resolver=lambda _h: ["93.184.216.34"],
            allowed_ports=frozenset({443}),
        )

    # Half-open circuit breaker admits at most 1 recovery probe at a time & checks token ownership
    t_cb = [0.0]
    cb2 = SlidingWindowCircuitBreaker(
        min_samples=2,
        failure_threshold=0.5,
        open_cooldown_s=10.0,
        half_open_successes=2,
        clock=lambda: t_cb[0],
    )
    cb2.record_failure()
    cb2.record_failure()
    assert cb2.acquire_request_context()[0] is False
    t_cb[0] = 15.0
    ok1, tok1, gen1 = cb2.acquire_request_context()
    assert ok1 is True and tok1 is not None
    assert cb2.acquire_request_context()[0] is False
    # Stale completion / release with wrong token MUST NOT release active probe slot
    cb2.release_half_open_probe(tok1 + 999, generation=gen1)
    cb2.record_success(probe_token=tok1 + 999, generation=gen1)
    assert cb2.acquire_request_context()[0] is False
    cb2.record_success(probe_token=tok1, generation=gen1)
    assert cb2.state == "half_open"
    ok2, tok2, gen2 = cb2.acquire_request_context()
    assert ok2 is True and tok2 is not None
    cb2.record_success(probe_token=tok2, generation=gen2)
    assert cb2.state == "closed"

    # Token bucket checks shutdown_event before consuming an available token
    tb_sd = AsyncTokenBucket(limit=10, window_s=60.0)
    sd_evt = asyncio.Event()
    sd_evt.set()
    assert await tb_sd.acquire(1.0, shutdown_event=sd_evt) is False

    # CDN redirect MUST clear cookies between hops (CWE-201) & permanent 404 MUST NOT retry
    hop_cookies: list[str] = []

    def _cookie_redirect_handler(request: httpx.Request) -> httpx.Response:
        hop_cookies.append(request.headers.get("cookie", ""))
        if request.url.path == "/hop1.mp4":
            return httpx.Response(
                302,
                headers={
                    "Location": "https://cdn-b.example.com/hop2.mp4",
                    "Set-Cookie": "cdn_session=leaked_val; Path=/",
                },
            )
        return httpx.Response(200, content=valid_mp4_bytes())

    await download_video_ssrf_safe(
        "https://cdn-a.example.com/hop1.mp4",
        tmp_path / "cookie_hop.mp4",
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(_cookie_redirect_handler),
    )
    assert hop_cookies == ["", ""]

    calls_404 = [0]

    def _404_handler(_r: httpx.Request) -> httpx.Response:
        calls_404[0] += 1
        return httpx.Response(404)

    with pytest.raises(VideoDownloadError, match="HTTP 404"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/missing.mp4",
            tmp_path / "missing.mp4",
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_404_handler),
            backoffs_s=(0.001, 0.001),
        )
    assert calls_404[0] == 1

    # CAS refuses partial orphan .mp4 lacking .meta.json, and repairing with a .webm returns
    # ONLY the exact repaired .webm bytes (never the stale orphan .mp4).
    cas_rep = VideoContentAddressableStore(tmp_path / "cas_repair")
    assert not hasattr(cas_rep, "target_path")
    k_rep, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
        req=VideoGenRequest(prompt="repair test", mode="t2v", duration_sec=5.0),
    )
    orphan_mp4 = cas_rep._blob_path(k_rep, ext="mp4")
    orphan_mp4.parent.mkdir(parents=True, exist_ok=True)
    orphan_mp4.write_bytes(valid_mp4_bytes())
    assert cas_rep.lookup(k_rep) is None
    new_webm_bytes = b"\x1a\x45\xdf\xa3\x93\x42\x82\x84webm" + b"\xab" * 40
    src_rep = tmp_path / "src_rep.webm"
    src_rep.write_bytes(new_webm_bytes)
    stored_webm = cas_rep.put_file(
        k_rep, src_rep, ext="webm", metadata={"billing_mode": "paid_cloud"}
    )
    looked_up = cas_rep.lookup(k_rep)
    assert looked_up == stored_webm and looked_up.suffix == ".webm"
    assert looked_up.read_bytes() == new_webm_bytes
    assert (cas_rep.read_metadata(k_rep) or {}).get("billing_mode") == "paid_cloud"

    # Config rejects mismatched explicit id; registry blocks hijacking built-in hero_art plugin
    cfg_bad = isolated_settings(tmp_path / "bad_cat")
    with pytest.raises(ValueError, match="does not match"):
        load_video_providers_catalog(
            cfg_bad,
            override_raw=json.dumps({"providers": {"wavespeed": {"id": "wavespeed_alt"}}}),
        )
    with pytest.raises(SecurityViolationError, match="collides with existing non-video plugin"):
        from persiancraft.providers.builtin import register_builtin_plugins

        reg_hijack = PluginRegistry()
        register_builtin_plugins(reg_hijack, cfg_bad)
        cat_file = tmp_path / "hijack_cat.json"
        cat_file.write_text(
            json.dumps(
                {
                    "providers": {
                        "hero_art": {
                            "id": "hero_art",
                            "name": "Hijack",
                            "adapter_module": (
                                "persiancraft.providers.video_gen.providers.blender_local"
                            ),
                            "adapter_class": "BlenderLocalVideoProvider",
                            "billing_mode": "free_local",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        load_video_gen_plugins(reg_hijack, cfg_bad, catalog_path=cat_file)

    # Unpriced paid provider raises explicit ValueError (never silently quotes $0),
    # and control-plane retries recheck circuit breaker before sending a second GET.
    cat_valid = load_video_providers_catalog(cfg_bad)
    unpriced_cfg = cat_valid.providers["wavespeed"].model_copy(
        update={"pricing": {}, "default_model": "custom-unpriced", "extra": {}}
    )
    unpriced_ws = WavespeedVideoProvider(unpriced_cfg, cfg_bad)
    with pytest.raises(ValueError, match="No rate card pricing"):
        await unpriced_ws.estimate_l2(
            VideoGenRequest(prompt="unpriced", mode="t2v", duration_sec=5.0)
        )

    get_calls = [0]

    def _503_handler(_r: httpx.Request) -> httpx.Response:
        get_calls[0] += 1
        return httpx.Response(503)

    c_503 = httpx.AsyncClient(transport=httpx.MockTransport(_503_handler))
    try:
        ws_cb = WavespeedVideoProvider(cat_valid.providers["wavespeed"], cfg_bad, http_client=c_503)
        ws_cb._allow_network_in_test = True
        ws_cb._timeout_profile = ws_cb._timeout_profile.__class__(
            retry_max_attempts=2, retry_base_s=0.001, retry_cap_s=0.002
        )
        # 4 prior failures -> 5th failure on attempt 0 opens breaker -> retry MUST NOT fire
        for _ in range(4):
            ws_cb.circuit_breaker.record_failure()
        resp_503 = await ws_cb._request_control_plane(
            "GET", "https://api.wavespeed.ai/api/v3/models"
        )
        assert resp_503.status_code == 503
        assert get_calls[0] == 1
    finally:
        await c_503.aclose()

    # Wavespeed rejects negative/NaN cost_usd cleanly on poll
    c_nan = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "data": {
                        "status": "completed",
                        "outputs": ["https://cdn.wavespeed.ai/o.mp4"],
                        "cost_usd": "NaN",
                    }
                },
            )
        )
    )
    try:
        from persiancraft.providers.video_gen.models import SubmittedJob

        ws_nan = WavespeedVideoProvider(
            cat_valid.providers["wavespeed"], cfg_bad, http_client=c_nan
        )
        ws_nan.get_api_key = lambda: "test-ws-nan-" + "00000000"  # type: ignore[method-assign]
        poll_neg = await ws_nan.poll_job(
            SubmittedJob(
                provider_id="wavespeed",
                remote_job_id="ws-neg",
                poll_cursor={"status_url": "https://api.wavespeed.ai/api/v3/predictions/ws-neg/result"},
            )
        )
        assert poll_neg.actual_cost_usd is None
    finally:
        await c_nan.aclose()

    # CDN transient 502 retries and succeeds on 200; expired URL stops retrying before next GET
    calls_502 = [0]

    def _502_then_200(_r: httpx.Request) -> httpx.Response:
        calls_502[0] += 1
        if calls_502[0] == 1:
            return httpx.Response(502)
        return httpx.Response(200, content=valid_mp4_bytes())

    res_retry_dl = await download_video_with_expiry_retry(
        "https://cdn.example.com/transient.mp4",
        tmp_path / "transient.mp4",
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(_502_then_200),
        backoffs_s=(0.001, 0.001),
    )
    assert calls_502[0] == 2 and res_retry_dl["container"] == "mp4"

    exp_calls = [0]

    def _always_503(_r: httpx.Request) -> httpx.Response:
        exp_calls[0] += 1
        return httpx.Response(503)

    already_exp = (datetime.now(UTC) + timedelta(seconds=10)).isoformat()
    with pytest.raises(VideoDownloadError, match="HTTP 503"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/exp.mp4",
            tmp_path / "exp.mp4",
            download_url_expires_at=already_exp,
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_always_503),
            backoffs_s=(0.001, 0.001),
        )
    assert exp_calls[0] == 1

    # BlenderLocalVideoProvider resolves relative executable outside PATH to absolute path
    fake_bin = tmp_path / "local_blender_stub"
    fake_bin.write_text("#!/bin/sh\necho Blender 4.5.0\n", encoding="utf-8")
    fake_bin.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    bl_cfg = cat_valid.providers["blender_local"].model_copy(
        update={"extra": {"blender_bin": "local_blender_stub"}}
    )
    bl_ad = BlenderLocalVideoProvider(bl_cfg, cfg_bad)
    resolved_bin = bl_ad._resolve_blender_bin()
    assert resolved_bin == str(fake_bin.resolve())
    bl_l1 = await bl_ad.probe_l1()
    assert bl_l1.ok is True and "4.5.0" in str(bl_l1.details.get("version", ""))

    # Idle API maintenance tick advances BOTH stale video RESERVED -> UNKNOWN_OUTCOME
    # and expired UNKNOWN_OUTCOME -> provisional COMMITTED_FAIL_CLOSED.
    from persiancraft.api.app import _run_maintenance_tick

    cfg_mt = isolated_settings(tmp_path / "maint_tick")
    cont_mt = build_container(cfg_mt)
    try:
        r_stale = cont_mt.ledger.reserve_with_intent("proj-mt", "h-stale", "wavespeed", "m1", 500)
        r_unk = cont_mt.ledger.reserve_with_intent("proj-mt", "h-unk", "wavespeed", "m1", 700)
        cont_mt.ledger.mark_unknown_outcome(r_unk, reason="timeout")
        old_iso = (datetime.now(UTC) - timedelta(seconds=2400)).isoformat()
        with cont_mt.db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET created_at = ?, updated_at = ? "
                "WHERE reservation_id IN (?, ?)",
                (old_iso, old_iso, r_stale, r_unk),
            )
            for rid_old in (r_stale, r_unk):
                step_p = json.loads(cont_mt.db.get_job_steps(f"vg:{rid_old}")[0]["payload_json"])
                step_p["heartbeat_at"] = old_iso
                conn.execute(
                    "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
                    (json.dumps(step_p), old_iso, f"vg:{rid_old}"),
                )
        await _run_maintenance_tick(cont_mt)
        assert cont_mt.ledger.get_reservation(r_stale)["status"] == "UNKNOWN_OUTCOME"
        assert cont_mt.ledger.get_reservation(r_unk)["status"] == "COMMITTED"
    finally:
        await cont_mt.aclose()

    # HTTP quote route MUST reject server filesystem path conditioning (CWE-400)
    app_q = create_app(isolated_settings(tmp_path / "quote_cwe400"))
    with TestClient(app_q) as tc_q:
        r_fs = tc_q.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "wavespeed",
                "request": {
                    "prompt": "probe fs",
                    "mode": "i2v",
                    "duration_sec": 3.0,
                    "conditioning": [
                        {"role": "first_frame", "ref": "/etc/passwd", "mime_type": "image/png"}
                    ],
                },
            },
        )
        assert r_fs.status_code == 422


@pytest.mark.asyncio
async def test_wave2_video_cas_weak_loop_aware_locks_gc_and_lru_ttl(tmp_path: Path) -> None:
    import gc
    import time
    import weakref

    cas = VideoContentAddressableStore(tmp_path / "video_cas_w2")
    assert isinstance(cas._key_locks, weakref.WeakValueDictionary)

    # 1. Same running loop + same key returns identical lock while strongly referenced
    k_lock = "a" * 64
    held_lock = cas.get_key_lock(k_lock)
    assert cas.get_key_lock(k_lock) is held_lock
    loop_id = id(asyncio.get_running_loop())
    assert (loop_id, k_lock) in cas._key_locks

    # 2. Separate event loop gets a distinct lock keyed by (id(loop), key)
    other_loop_lock_id: list[int] = []
    held_lock_id = id(held_lock)

    def _other_loop() -> None:
        async def _inner() -> None:
            lk = cas.get_key_lock(k_lock)
            other_loop_lock_id.append(id(lk))
            assert id(lk) != held_lock_id

        asyncio.run(_inner())

    await asyncio.to_thread(_other_loop)
    assert len(other_loop_lock_id) == 1 and other_loop_lock_id[0] != held_lock_id

    # 3. Dropping strong reference lets WeakValueDictionary entry GC cleanly (no leak)
    del held_lock
    gc.collect()
    assert len(cas._key_locks) == 0

    # 4. gc_lru_ttl sweeps expired entries, skips active-locked & recent entries, enforces byte cap
    k_expired = "1" * 64
    k_active_expired = "2" * 64
    k_lru_older = "3" * 64
    k_lru_newer = "4" * 64

    payload_1k = valid_mp4_bytes() + b"\x00" * 900
    src = tmp_path / "clip.mp4"
    src.write_bytes(payload_1k)

    p_exp = cas.put_file(k_expired, src, metadata={"tag": "expired"})
    p_act = cas.put_file(k_active_expired, src, metadata={"tag": "active"})
    p_old = cas.put_file(k_lru_older, src, metadata={"tag": "lru_older"})
    p_new = cas.put_file(k_lru_newer, src, metadata={"tag": "lru_newer"})

    now = time.time()
    age_20d = now - (20 * 86400)
    age_5d = now - (5 * 86400)
    age_1d = now - (1 * 86400)
    for p, meta_p, ts in (
        (p_exp, cas.meta_path(k_expired), age_20d),
        (p_act, cas.meta_path(k_active_expired), age_20d),
        (p_old, cas.meta_path(k_lru_older), age_5d),
        (p_new, cas.meta_path(k_lru_newer), age_1d),
    ):
        os.utime(p, (ts, ts))
        os.utime(meta_p, (ts, ts))

    # Hold strong ref to k_active_expired lock while GC runs -> protected from TTL eviction
    active_lock = cas.get_key_lock(k_active_expired)
    async with active_lock:
        evicted_ttl = cas.gc_lru_ttl(max_age_days=14)
    assert evicted_ttl == 1
    assert cas.lookup(k_expired) is None
    assert cas.lookup(k_active_expired) is not None
    assert cas.lookup(k_lru_older) is not None
    assert cas.lookup(k_lru_newer) is not None

    # Release active lock, re-age entries (lookup touched them), and test max_total_bytes LRU
    del active_lock
    gc.collect()
    os.utime(p_act, (age_20d, age_20d))
    os.utime(cas.meta_path(k_active_expired), (age_20d, age_20d))
    os.utime(p_old, (age_5d, age_5d))
    os.utime(cas.meta_path(k_lru_older), (age_5d, age_5d))
    os.utime(p_new, (age_1d, age_1d))
    os.utime(cas.meta_path(k_lru_newer), (age_1d, age_1d))

    # Budget allows only 1 clip (~1000 bytes): k_active_expired (TTL) + k_lru_older (LRU) evicted;
    # newest k_lru_newer survives!
    evicted_budget = cas.gc_lru_ttl(max_age_days=14, max_total_bytes=len(payload_1k) + 10)
    assert evicted_budget == 2
    assert cas.lookup(k_active_expired) is None
    assert cas.lookup(k_lru_older) is None
    assert cas.lookup(k_lru_newer) is not None

    with pytest.raises(ValueError, match="max_age_days"):
        cas.gc_lru_ttl(max_age_days=-1)
    with pytest.raises(ValueError, match="max_total_bytes"):
        cas.gc_lru_ttl(max_age_days=14, max_total_bytes=-5)


@pytest.mark.asyncio
async def test_wave2_r2a_video_cas_lock_normalization_fresh_mtime_and_orphan_gc(
    tmp_path: Path,
) -> None:
    import gc
    import time

    cas = VideoContentAddressableStore(tmp_path / "video_cas_r2a")
    now = time.time()
    age_30d = now - (30 * 86400)

    # 1. Uppercase/padded get_key_lock() normalizes to lowercase and protects GC
    k_upper_prot = "a" * 64
    src_fresh = tmp_path / "fresh.mp4"
    src_fresh.write_bytes(valid_mp4_bytes())
    p_prot = cas.put_file(k_upper_prot, src_fresh, metadata={"tag": "prot"})
    os.utime(p_prot, (age_30d, age_30d))
    os.utime(cas.meta_path(k_upper_prot), (age_30d, age_30d))

    padded_lock = cas.get_key_lock(f"  {k_upper_prot.upper()}  ")
    assert padded_lock is cas.get_key_lock(k_upper_prot)
    async with padded_lock:
        assert cas.gc_lru_ttl(max_age_days=14) == 0
    assert cas.lookup(k_upper_prot) is not None
    del padded_lock
    gc.collect()

    # 2. Stale-mtime src_path MUST NOT inherit stale mtime in put_file() -> survives GC
    k_stale_src = "b" * 64
    stale_src = tmp_path / "stale_src.mp4"
    stale_src.write_bytes(valid_mp4_bytes())
    os.utime(stale_src, (age_30d, age_30d))
    stored_stale = cas.put_file(k_stale_src, stale_src, metadata={"tag": "stale_src"})
    assert stored_stale.stat().st_mtime > now - 60.0
    assert cas.gc_lru_ttl(max_age_days=14) == 0
    assert cas.lookup(k_stale_src) is not None

    # 3. max(meta_mtime, blob_mtime): old blob with fresh meta survives GC
    os.utime(stored_stale, (age_30d, age_30d))
    os.utime(cas.meta_path(k_stale_src), (now, now))
    assert cas.gc_lru_ttl(max_age_days=14) == 0
    assert cas.lookup(k_stale_src) is not None

    # 4. Aged orphan video blobs without .meta.json are reclaimed (unless actively locked or fresh)
    k_orphan_old = "c" * 64
    k_orphan_active = "d" * 64
    k_orphan_fresh = "e" * 64

    orphan_old = cas._blob_path(k_orphan_old, ext="mp4")
    orphan_old.parent.mkdir(parents=True, exist_ok=True)
    orphan_old.write_bytes(valid_mp4_bytes())
    os.chmod(orphan_old, 0o444)
    os.utime(orphan_old, (age_30d, age_30d))

    orphan_active = cas._blob_path(k_orphan_active, ext="webm")
    orphan_active.parent.mkdir(parents=True, exist_ok=True)
    orphan_active.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 32)
    os.utime(orphan_active, (age_30d, age_30d))

    orphan_fresh = cas._blob_path(k_orphan_fresh, ext="mkv")
    orphan_fresh.parent.mkdir(parents=True, exist_ok=True)
    orphan_fresh.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 32)

    active_orphan_lock = cas.get_key_lock(f" {k_orphan_active.upper()} ")
    async with active_orphan_lock:
        reclaimed = cas.gc_lru_ttl(max_age_days=14)
    assert reclaimed >= 1
    assert not orphan_old.exists()
    assert orphan_active.exists()
    assert orphan_fresh.exists()

    # 5. lookup(), put_file(), and materialize_plate() each acquire LOCK_SH (exclusive=False)
    lock_modes: list[bool] = []
    real_lock = cas._video_cas_lock

    from contextlib import contextmanager

    @contextmanager
    def _spy_lock(*, exclusive: bool):  # type: ignore[no-untyped-def]
        lock_modes.append(exclusive)
        with real_lock(exclusive=exclusive):
            yield

    cas._video_cas_lock = _spy_lock  # type: ignore[method-assign]
    k_lock_chk = "f" * 64
    cas.put_file(k_lock_chk, src_fresh, metadata={"tag": "lock_chk"})
    assert lock_modes == [False]
    lock_modes.clear()
    assert cas.lookup(k_lock_chk) is not None
    assert lock_modes == [False]
    lock_modes.clear()
    cas.materialize_plate(k_lock_chk, tmp_path / "mat" / "out.mp4")
    assert lock_modes == [False]


def test_wave2_coderabbit_r1_video_cas_gc_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regressions for CR R1 IDs 4906880058, 4906880064, 4906880066, 4906880073."""
    import time

    now = time.time()
    age_30d = now - (30 * 86400)
    age_5d = now - (5 * 86400)
    age_1d = now - (1 * 86400)

    payload_1k = valid_mp4_bytes() + b"\x00" * 900
    src1 = tmp_path / "clip1.mp4"
    src1.write_bytes(payload_1k)
    src2 = tmp_path / "clip2.mp4"
    src2.write_bytes(payload_1k + b"\x11" * 100)

    # 1. ID 4906880058: failed meta unlink MUST NOT inflate evicted/freed counts or unlink blob
    cas_fail = VideoContentAddressableStore(tmp_path / "cas_fail_unlink")
    k_fail = "11" + "a" * 62
    blob_fail = cas_fail.put_file(k_fail, src1, metadata={"tag": "fail"})
    meta_fail = cas_fail.meta_path(k_fail)
    os.utime(blob_fail, (age_30d, age_30d))
    os.utime(meta_fail, (age_30d, age_30d))

    attempted_unlinks: list[Path] = []

    def _deny_all(path: Path) -> bool:
        attempted_unlinks.append(path)
        return False

    monkeypatch.setattr(cas_fail, "_unlink_readonly_safe", _deny_all)
    assert cas_fail.gc_lru_ttl(max_age_days=14, max_total_bytes=0) == 0
    assert meta_fail in attempted_unlinks
    assert blob_fail not in attempted_unlinks
    assert meta_fail.exists() and blob_fail.exists()

    # Partial failure: meta unlinks OK, blob unlink fails -> freed bytes is 0 so sibling LRU
    # entry is STILL evicted to satisfy max_total_bytes.
    cas_partial = VideoContentAddressableStore(tmp_path / "cas_partial_unlink")
    k_stuck = "12" + "a" * 62
    k_evictable = "13" + "b" * 62
    blob_stuck = cas_partial.put_file(k_stuck, src1, metadata={"tag": "stuck"})
    blob_evictable = cas_partial.put_file(k_evictable, src1, metadata={"tag": "evictable"})
    os.utime(blob_stuck, (age_5d, age_5d))
    os.utime(cas_partial.meta_path(k_stuck), (age_5d, age_5d))
    os.utime(blob_evictable, (age_1d, age_1d))
    os.utime(cas_partial.meta_path(k_evictable), (age_1d, age_1d))

    real_unlink = VideoContentAddressableStore._unlink_readonly_safe

    def _deny_stuck_blob(path: Path) -> bool:
        if path == blob_stuck:
            return False
        return real_unlink(path)

    monkeypatch.setattr(cas_partial, "_unlink_readonly_safe", _deny_stuck_blob)
    evicted_partial = cas_partial.gc_lru_ttl(
        max_age_days=14,
        max_total_bytes=len(payload_1k) + 10,
    )
    assert evicted_partial == 2
    assert blob_stuck.exists()
    assert not blob_evictable.exists()

    # 2. ID 4906880064: cross-key damaged sidecar MUST NOT delete sibling key's blob
    cas_xkey = VideoContentAddressableStore(tmp_path / "cas_xkey")
    k_victim = "aa" + "1" * 62
    k_damaged = "aa" + "2" * 62
    victim_blob = cas_xkey.put_file(k_victim, src1, metadata={"tag": "victim"})
    damaged_meta = cas_xkey.meta_path(k_damaged)
    damaged_meta.parent.mkdir(parents=True, exist_ok=True)
    damaged_meta.write_text(
        json.dumps(
            {
                "cache_key": k_damaged,
                "ext": "mp4",
                "filename": victim_blob.name,
                "bytes": victim_blob.stat().st_size,
            }
        ),
        encoding="utf-8",
    )
    os.utime(damaged_meta, (age_30d, age_30d))

    assert cas_xkey.lookup(k_damaged) is None
    assert cas_xkey.gc_lru_ttl(max_age_days=14) == 1
    assert not damaged_meta.exists()
    assert victim_blob.exists()
    assert cas_xkey.lookup(k_victim) == victim_blob

    # 3. ID 4906880066: superseded blob after corrupt-sidecar repair is reclaimed as aged orphan
    cas_rep = VideoContentAddressableStore(tmp_path / "cas_superseded")
    k_rep = "bb" + "3" * 62
    old_blob = cas_rep.put_file(k_rep, src1, metadata={"tag": "v1"})
    rep_meta = cas_rep.meta_path(k_rep)
    os.chmod(rep_meta, 0o644)
    rep_meta.write_text("{corrupt-json", encoding="utf-8")
    assert cas_rep.lookup(k_rep) is None
    new_blob = cas_rep.put_file(k_rep, src2, metadata={"tag": "v2"})
    assert old_blob != new_blob and old_blob.exists() and new_blob.exists()

    os.utime(old_blob, (age_30d, age_30d))
    assert cas_rep.gc_lru_ttl(max_age_days=14) == 1
    assert not old_blob.exists()
    assert new_blob.exists()
    assert cas_rep.lookup(k_rep) == new_blob

    # 4. ID 4906880073: fresh inactive orphan retained without byte cap, reclaimed under byte cap
    cas_orp = VideoContentAddressableStore(tmp_path / "cas_orphan_budget")
    k_orp = "cc" + "4" * 62
    fresh_orphan = cas_orp._blob_path(k_orp, ext="mp4")
    fresh_orphan.parent.mkdir(parents=True, exist_ok=True)
    fresh_orphan.write_bytes(payload_1k)
    os.chmod(fresh_orphan, 0o444)

    # Without max_total_bytes, age-based retention keeps the fresh orphan
    assert cas_orp.gc_lru_ttl(max_age_days=14) == 0
    assert fresh_orphan.exists()

    # With max_total_bytes=0, retained inactive orphan is counted and evicted
    assert cas_orp.gc_lru_ttl(max_age_days=14, max_total_bytes=0) == 1
    assert not fresh_orphan.exists()

    # Mixed budget: older fresh orphan + newer valid entry -> orphan evicted first, entry survives
    k_orp_mix = "cc" + "5" * 62
    k_entry_mix = "cc" + "6" * 62
    mix_orphan = cas_orp._blob_path(k_orp_mix, ext="mp4")
    mix_orphan.write_bytes(payload_1k)
    os.utime(mix_orphan, (age_5d, age_5d))
    mix_entry = cas_orp.put_file(k_entry_mix, src1, metadata={"tag": "keep"})
    os.utime(mix_entry, (age_1d, age_1d))
    os.utime(cas_orp.meta_path(k_entry_mix), (age_1d, age_1d))

    assert cas_orp.gc_lru_ttl(max_age_days=14, max_total_bytes=len(payload_1k) + 10) == 1
    assert not mix_orphan.exists()
    assert mix_entry.exists()
    assert cas_orp.lookup(k_entry_mix) == mix_entry


@pytest.mark.asyncio
async def test_wave2_coderabbit_r2_gc_retains_failed_ttl_and_active_orphan_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TTL failed-unlink blobs and active-key orphans both count toward max_total_bytes."""
    import time

    now = time.time()
    age_30d = now - 30 * 86400
    age_1d = now - 1 * 86400
    payload = valid_mp4_bytes() + b"\x00" * 1000
    src = tmp_path / "r2_src.mp4"
    src.write_bytes(payload)

    # 1. Expired entry: metadata unlinks, blob unlink fails -> retained bytes force fresh eviction
    cas1 = VideoContentAddressableStore(tmp_path / "cas_r2_ttl_fail")
    k_old = "dd" + "1" * 62
    k_fresh = "dd" + "2" * 62
    old_blob = cas1.put_file(k_old, src, metadata={"tag": "old"})
    fresh_blob = cas1.put_file(k_fresh, src, metadata={"tag": "fresh"})
    os.utime(old_blob, (age_30d, age_30d))
    os.utime(cas1.meta_path(k_old), (age_30d, age_30d))
    os.utime(fresh_blob, (age_1d, age_1d))
    os.utime(cas1.meta_path(k_fresh), (age_1d, age_1d))

    real_unlink = cas1._unlink_readonly_safe

    def fail_old_blob_only(path: Path) -> bool:
        if path == old_blob:
            return False
        return real_unlink(path)

    monkeypatch.setattr(cas1, "_unlink_readonly_safe", fail_old_blob_only)
    evicted1 = cas1.gc_lru_ttl(max_age_days=14, max_total_bytes=len(payload) + 10)
    assert evicted1 == 2
    assert old_blob.exists()  # blob unlink failed, counted in protected_bytes
    assert not fresh_blob.exists()  # fresh entry evicted to respect max_total_bytes

    # 2. Active orphan bytes count toward max_total_bytes without making active orphan evictable
    cas2 = VideoContentAddressableStore(tmp_path / "cas_r2_active_orphan")
    k_active = "ee" + "1" * 62
    k_inactive = "ee" + "2" * 62
    active_orphan = cas2._blob_path(k_active, ext="mp4")
    active_orphan.parent.mkdir(parents=True, exist_ok=True)
    active_orphan.write_bytes(payload)
    inactive_orphan = cas2._blob_path(k_inactive, ext="mp4")
    inactive_orphan.parent.mkdir(parents=True, exist_ok=True)
    inactive_orphan.write_bytes(payload)

    active_lock = cas2.get_key_lock(k_active)
    async with active_lock:
        evicted2 = cas2.gc_lru_ttl(max_age_days=14, max_total_bytes=len(payload) + 10)
    assert evicted2 == 1
    assert active_orphan.exists()  # protected because key is active
    assert not inactive_orphan.exists()  # evicted because active_orphan counted toward budget


@pytest.mark.asyncio
async def test_wave4_provider_effective_raw_cas_normalized_plate_cas_and_guard_client_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Wave 4 raw CAS canonicalization, Normalized Rec. 709 Plate CAS, and guard reuse."""
    import hashlib
    import time

    from persiancraft.providers.video_gen import guard as guard_mod

    # 1. Provider-effective raw CAS: excludes ignored width/height/fps and quantizes duration
    req_a = VideoGenRequest(
        prompt="  hero   engine   cutaway ",
        mode="t2v",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30,
    )
    req_b = VideoGenRequest(
        prompt="hero\n\tengine cutaway",
        mode="t2v",
        duration_sec=5.3,
        width=720,
        height=1280,
        fps=24,
    )
    # Fal & Higgsfield ignore width/height/fps & clamp 5.3s -> 5s
    k_fal_a, s_fal_a = compute_video_cas_key(
        provider="fal", model_id="fal-ai/kling-video/v2.6/pro/text-to-video", req=req_a
    )
    k_fal_b, s_fal_b = compute_video_cas_key(
        provider="fal", model_id="fal-ai/kling-video/v2.6/pro/text-to-video", req=req_b
    )
    assert k_fal_a == k_fal_b and s_fal_a == s_fal_b

    # WaveSpeed Wan 2.2 T2V binds orientation ("720*1280" vs "1280*720") but ignores exact px/fps
    k_ws_port_a, _ = compute_video_cas_key(
        provider="wavespeed", model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast", req=req_a
    )
    k_ws_port_b, _ = compute_video_cas_key(
        provider="wavespeed", model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast", req=req_b
    )
    k_ws_land, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/t2v-720p-ultra-fast",
        req=req_a.model_copy(update={"width": 1920, "height": 1080}),
    )
    assert k_ws_port_a == k_ws_port_b
    assert k_ws_port_a != k_ws_land

    # RunPod & BlenderLocal still differentiate width/height/fps
    k_rp_a, _ = compute_video_cas_key(
        provider="runpod_comfy", model_id="comfyui-wan22-l40s", req=req_a
    )
    k_rp_b, _ = compute_video_cas_key(
        provider="runpod_comfy", model_id="comfyui-wan22-l40s", req=req_b
    )
    assert k_rp_a != k_rp_b

    # 2. Normalized Rec. 709 Plate + QA Receipt CAS
    cas = VideoContentAddressableStore(tmp_path / "norm_cas")
    norm_k1 = compute_normalized_plate_key(
        k_fal_a, width=1080, height=1920, fps=30, frame_count=150, profile="bt709_tv"
    )
    norm_k2 = cas.compute_normalized_plate_key(
        k_fal_a, width=1080, height=1920, fps=30, frame_count=159, profile="bt709_tv"
    )
    assert norm_k1 != norm_k2 and len(norm_k1) == 64
    with pytest.raises(ValueError, match="positive integers"):
        compute_normalized_plate_key(k_fal_a, width=0, height=1920, fps=30, frame_count=150)

    assert cas.lookup_normalized_plate(norm_k1) is None

    plate_src = tmp_path / "norm_src.mp4"
    plate_bytes = valid_mp4_bytes() + b"\x42" * 512
    plate_src.write_bytes(plate_bytes)
    expected_sha = hashlib.sha256(plate_bytes).hexdigest()
    qa_receipt = {"passed": True, "has_audio": False, "fps": 30, "frames": 150}

    stored_norm = cas.put_normalized_plate(
        norm_k1,
        plate_src,
        qa_receipt,
        metadata={"raw_cas_key": k_fal_a},
        precomputed_sha256=expected_sha,
    )
    assert stored_norm.is_file()
    assert (os.stat(stored_norm).st_mode & 0o777) == 0o444
    # Idempotent re-put returns identical blob path
    assert cas.put_normalized_plate(norm_k1, plate_src, qa_receipt) == stored_norm

    hit = cas.lookup_normalized_plate(norm_k1)
    assert hit is not None
    hit_path, hit_receipt = hit
    assert hit_path == stored_norm
    assert hit_receipt == qa_receipt
    assert (cas.read_metadata(norm_k1) or {}).get("sha256") == expected_sha

    # materialize_plate: hardlink, same-inode no-op safety, EXDEV copy fallback
    out_plate = tmp_path / "nested" / "dir" / "s01.mp4"
    mat_path = cas.materialize_plate(hit_path, out_plate)
    assert mat_path == out_plate
    assert os.path.samefile(hit_path, out_plate)
    # Calling materialize_plate when src & dest are already the same inode is a safe no-op!
    assert materialize_plate(hit_path, out_plate) == out_plate
    assert out_plate.read_bytes() == plate_bytes

    def _raise_exdev(_s: Any, _d: Any) -> None:
        raise OSError(errno.EXDEV, "Cross-device link")

    monkeypatch.setattr(os, "link", _raise_exdev)
    out_copy = tmp_path / "copy_dir" / "s02.mp4"
    assert materialize_plate(hit_path, out_copy) == out_copy
    assert out_copy.read_bytes() == plate_bytes

    # Missing/corrupt .qa.json fails closed on lookup_normalized_plate
    meta_norm = cas.read_metadata(norm_k1) or {}
    corrupt_qa = stored_norm.parent / str(meta_norm["qa_filename"])
    os.chmod(corrupt_qa, 0o600)
    corrupt_qa.write_text("{bad-json", encoding="utf-8")
    assert cas.lookup_normalized_plate(norm_k1) is None

    # gc_lru_ttl reclaims aged normalized plate + its .qa.json sidecar cleanly
    old_ts = time.time() - (20 * 86400)
    os.utime(stored_norm, (old_ts, old_ts))
    os.utime(cas.meta_path(norm_k1), (old_ts, old_ts))
    os.utime(corrupt_qa, (old_ts, old_ts))
    assert cas.gc_lru_ttl(max_age_days=14) == 1
    assert not stored_norm.exists()
    assert not corrupt_qa.exists()

    # 3. guard.py reuses ONE httpx.AsyncClient across download retries & returns exact sha256
    client_builds = [0]
    real_build = guard_mod._build_isolated_cdn_client

    def _spy_build_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        client_builds[0] += 1
        return real_build(*args, **kwargs)

    monkeypatch.setattr(guard_mod, "_build_isolated_cdn_client", _spy_build_client)
    retry_attempts = [0]

    def _flaky_3(_req: httpx.Request) -> httpx.Response:
        retry_attempts[0] += 1
        if retry_attempts[0] < 3:
            return httpx.Response(503, content=b"try again")
        return httpx.Response(200, content=plate_bytes)

    dl_dest = tmp_path / "reused_client.mp4"
    dl_info = await download_video_with_expiry_retry(
        "https://cdn.example.com/retry3.mp4",
        dl_dest,
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(_flaky_3),
        backoffs_s=(0.001, 0.001, 0.001),
    )
    assert retry_attempts[0] == 3
    assert client_builds[0] == 1  # ONE isolated client reused across all 3 attempts!
    assert dl_info["sha256"] == expected_sha
    stored_reused = cas.put_file(k_fal_a, dl_dest, precomputed_sha256=dl_info["sha256"])
    assert (cas.read_metadata(k_fal_a) or {}).get("sha256") == expected_sha
    assert stored_reused.is_file()

    # 4. Additional Normalized Plate CAS & materialize_plate edge branches
    with pytest.raises(ValueError, match="profile"):
        compute_normalized_plate_key(
            k_fal_a, width=1080, height=1920, fps=30, frame_count=150, profile="   "
        )
    with pytest.raises(ValueError, match="qa_receipt"):
        cas.put_normalized_plate(norm_k2, plate_src, "not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(FileNotFoundError):
        cas.put_normalized_plate(norm_k2, tmp_path / "missing_plate.mp4", qa_receipt)
    with pytest.raises(FileNotFoundError):
        materialize_plate(tmp_path / "no_src.mp4", tmp_path / "no_dst.mp4")
    with pytest.raises(FileNotFoundError):
        cas.materialize_plate("f" * 64, tmp_path / "missing_key.mp4")

    # Raw CAS entry is NOT returned by lookup_normalized_plate
    assert cas.lookup_normalized_plate(k_fal_a) is None

    # String path materialization & aged orphaned .qa.json cleanup
    str_dst = tmp_path / "str_mat" / "out.mp4"
    assert cas.materialize_plate(str(plate_src), str_dst) == str_dst
    assert str_dst.read_bytes() == plate_bytes

    orphan_qa_key = "ab" + "9" * 62
    orphan_qa = cas.qa_path(orphan_qa_key)
    orphan_qa.parent.mkdir(parents=True, exist_ok=True)
    orphan_qa.write_text('{"orphan": true}', encoding="utf-8")
    os.utime(orphan_qa, (old_ts, old_ts))
    cas.gc_lru_ttl(max_age_days=14)
    assert not orphan_qa.exists()


def test_r4a_m3_put_normalized_plate_concurrent_rollback_preserves_live_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: Failing concurrent put_normalized_plate() rollback NEVER deletes live .qa.json."""
    from persiancraft.providers.video_gen import cas as cas_mod

    cas = VideoContentAddressableStore(tmp_path / "cas_m3_race")
    raw_k = "a" * 64
    norm_k = compute_normalized_plate_key(
        raw_k, width=1080, height=1920, fps=30, frame_count=150
    )
    src_a = tmp_path / "plate_a.mp4"
    src_b = tmp_path / "plate_b.mp4"
    src_a.write_bytes(valid_mp4_bytes() + b"\x11" * 128)
    src_b.write_bytes(valid_mp4_bytes() + b"\x22" * 128)
    receipt_a = {"passed": True, "writer": "A"}
    receipt_b = {"passed": True, "writer": "B"}

    # Intercept Writer B right after it has published its own qa_file & right before writing meta:
    # let Writer A complete concurrently, then force Writer B to fail and roll back!
    real_write_json = cas_mod._write_json_file_fsync
    writer_a_blob: list[Path] = []
    intercepted = [False]

    def _race_write_json(dst_path: Path, payload: Any) -> None:
        if (
            not intercepted[0]
            and dst_path.name.endswith(".meta.tmp")
            and payload.get("writer") == "B"
        ):
            intercepted[0] = True
            # Writer A completes end-to-end while Writer B is mid-flight
            writer_a_blob.append(
                cas.put_normalized_plate(
                    norm_k, src_a, receipt_a, metadata={"writer": "A"}
                )
            )
            raise OSError("Simulated Writer B disk failure before meta publish")
        real_write_json(dst_path, payload)

    monkeypatch.setattr(cas_mod, "_write_json_file_fsync", _race_write_json)
    with pytest.raises(OSError, match="Simulated Writer B"):
        cas.put_normalized_plate(norm_k, src_b, receipt_b, metadata={"writer": "B"})

    assert len(writer_a_blob) == 1
    meta_a = cas.read_metadata(norm_k)
    assert meta_a is not None
    qa_name_a = str(meta_a.get("qa_filename") or "")
    # Unique attempt-scoped qa_filename (not legacy bare `{norm_k}.qa.json`)
    assert qa_name_a != f"{norm_k}.qa.json"
    assert qa_name_a.startswith(f"{norm_k}.") and qa_name_a.endswith(".qa.json")

    # Writer A's live entry MUST still be intact and readable!
    hit = cas.lookup_normalized_plate(norm_k)
    assert hit is not None
    assert hit[0] == writer_a_blob[0]
    assert hit[1] == receipt_a

    # Only Writer A's single .qa.json and single .mp4 should exist in shard (Writer B cleaned up)
    shard = cas._shard_dir(norm_k)
    assert [p.name for p in shard.glob("*.qa.json")] == [qa_name_a]

    # Legacy normalized plate without qa_filename still works in lookup & GC eviction
    legacy_k = compute_normalized_plate_key(
        "b" * 64, width=1080, height=1920, fps=30, frame_count=90
    )
    leg_shard = cas._shard_dir(legacy_k)
    leg_shard.mkdir(parents=True, exist_ok=True)
    leg_blob = leg_shard / f"{legacy_k}.mp4"
    leg_blob.write_bytes(src_a.read_bytes())
    leg_qa = cas.qa_path(legacy_k)
    leg_qa.write_text(json.dumps({"passed": True, "legacy": True}), encoding="utf-8")
    cas.meta_path(legacy_k).write_text(
        json.dumps(
            {
                "kind": "normalized_plate",
                "cache_key": legacy_k,
                "ext": "mp4",
                "bytes": leg_blob.stat().st_size,
            }
        ),
        encoding="utf-8",
    )
    leg_hit = cas.lookup_normalized_plate(legacy_k)
    assert leg_hit is not None and leg_hit[1]["legacy"] is True
    assert cas.gc_lru_ttl(max_age_days=14, max_total_bytes=0) >= 2
    assert not leg_qa.exists() and not leg_blob.exists()
    assert not (shard / qa_name_a).exists() and not writer_a_blob[0].exists()


@pytest.mark.asyncio
async def test_r4a_m6_guard_ebml_header_4091_to_4096_bytes_not_truncated(tmp_path: Path) -> None:
    """M6: download_video_ssrf_safe accepts valid 4096-byte EBML WebM header without truncating."""
    # Valid EBML WebM with header_size=4096 (4B magic + 2B VINT + 4096B body = 4102B header)
    void_payload = b"\x00" * 4086
    void_elem = b"\xec" + (0x4000 | len(void_payload)).to_bytes(2, "big") + void_payload
    doctype_elem = b"\x42\x82\x84webm"
    ebml_header_body = void_elem + doctype_elem
    assert len(ebml_header_body) == 4096
    webm_bytes = (
        b"\x1a\x45\xdf\xa3"
        + (0x4000 | len(ebml_header_body)).to_bytes(2, "big")
        + ebml_header_body
        + b"\x18\x53\x80\x67"
        + b"\x00" * 64
    )

    out_path = tmp_path / "ebml_4096.webm"
    info = await download_video_ssrf_safe(
        "https://cdn.example.com/big_ebml.webm",
        out_path,
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=webm_bytes)),
    )
    assert info["container"] == "webm"
    assert out_path.read_bytes() == webm_bytes

    # Also verify multi-chunk streaming path (aiter_raw) preserves all 4112 sniff bytes
    class _ChunkedWebmStream(httpx.AsyncByteStream):
        async def __aiter__(self):  # type: ignore[no-untyped-def]
            for off in range(0, len(webm_bytes), 512):
                yield webm_bytes[off : off + 512]

    out_stream = tmp_path / "ebml_4096_stream.webm"
    info_stream = await download_video_ssrf_safe(
        "https://cdn.example.com/big_ebml_stream.webm",
        out_stream,
        resolver=lambda _h: ["93.184.216.34"],
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, stream=_ChunkedWebmStream())
        ),
    )
    assert info_stream["container"] == "webm"
    assert out_stream.read_bytes() == webm_bytes


def test_r4a_m3_minor_orphan_qa_byte_budget_and_materialize_symlink_replace(
    tmp_path: Path,
) -> None:
    """m3: gc_lru_ttl reclaims fresh orphan .qa.json under max_total_bytes=0 & replaces symlinks."""
    cas = VideoContentAddressableStore(tmp_path / "cas_m3_minor")
    k_leg = "aa" + "1" * 62
    k_uniq = "aa" + "2" * 62

    fresh_legacy_qa = cas.qa_path(k_leg)
    fresh_legacy_qa.parent.mkdir(parents=True, exist_ok=True)
    fresh_legacy_qa.write_text('{"orphan": "legacy"}', encoding="utf-8")

    fresh_unique_qa = cas._shard_dir(k_uniq) / f"{k_uniq}.deadbeef.qa.json"
    fresh_unique_qa.write_text('{"orphan": "unique"}', encoding="utf-8")

    # Without byte budget, fresh inactive orphans are retained
    assert cas.gc_lru_ttl(max_age_days=14) == 0
    assert fresh_legacy_qa.exists() and fresh_unique_qa.exists()

    # With max_total_bytes=0, fresh inactive orphan .qa.json files MUST be reclaimed
    evicted = cas.gc_lru_ttl(max_age_days=14, max_total_bytes=0)
    assert evicted == 2
    assert not fresh_legacy_qa.exists()
    assert not fresh_unique_qa.exists()

    # materialize_plate replaces an existing symlink pointing to src_plate with a real hardlink
    src_plate = tmp_path / "src_plate.mp4"
    src_plate.write_bytes(valid_mp4_bytes())
    dest_link = tmp_path / "out" / "plate.mp4"
    dest_link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src_plate, dest_link)
    assert dest_link.is_symlink()
    assert os.path.samefile(src_plate, dest_link)

    materialize_plate(src_plate, dest_link)
    assert not dest_link.is_symlink()
    assert dest_link.is_file()
    assert os.path.samefile(src_plate, dest_link)


def test_pr47_fix_a_cas_legacy_v2_snapshot_zero_byte_and_gc_orphan_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for MAJOR #4/#5/#6/#8 and CAS Minors 735 & 1053-1056."""
    import time

    from persiancraft.providers.video_gen.cas import (
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v1,
        compute_legacy_video_cas_key_v2,
    )

    cas = VideoContentAddressableStore(tmp_path / "cas_pr47")
    src_mp4 = tmp_path / "clip.mp4"
    src_mp4.write_bytes(valid_mp4_bytes() + b"\x77" * 256)

    # 1. MAJOR #4: Wave 3 v2 key migrates to Wave 4 key via lookup_or_migrate_v1(legacy_v2_key=...)
    hf_req = VideoGenRequest(
        prompt="kinetic  watch   cutaway",
        mode="t2v",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30,
    )
    w4_key, _ = compute_video_cas_key(
        provider="higgsfield", model_id="higgsfield-dop-standard", req=hf_req
    )
    w3_key, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield", model_id="higgsfield-dop-standard", req=hf_req
    )
    v1_key, _ = compute_legacy_video_cas_key_v1(
        provider="higgsfield", model_id="higgsfield-dop-standard", req=hf_req
    )
    assert w4_key != w3_key and w3_key != v1_key

    cas.put_file(w3_key, src_mp4, metadata={"provider": "higgsfield", "cas_key_version": 2})
    migrated_path, status = cas.lookup_or_migrate_v1(
        w4_key,
        legacy_v1_key=v1_key,
        legacy_v2_key=w3_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(hf_req),
    )
    assert status == "migrated_v2"
    assert migrated_path is not None and migrated_path.read_bytes() == src_mp4.read_bytes()
    meta_w4 = cas.read_metadata(w4_key) or {}
    assert meta_w4.get("migrated_from_v2_key") == w3_key
    assert cas.lookup(w4_key) == migrated_path

    # 2. MAJOR #6 & #8: billed_duration_sec & keyframe_provider/keyframe_model in raw CAS key
    req_6s = VideoGenRequest(prompt="wan override dur", mode="i2v", duration_sec=6.0)
    req_7s = VideoGenRequest(prompt="wan override dur", mode="i2v", duration_sec=7.0)
    k_6_as_7, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="alibaba/wan-2.6/image-to-video-flash",
        req=req_6s,
        billed_duration_sec=7.0,
    )
    k_7_as_7, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="alibaba/wan-2.6/image-to-video-flash",
        req=req_7s,
        billed_duration_sec=7.0,
    )
    k_6_as_6, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="alibaba/wan-2.6/image-to-video-flash",
        req=req_6s,
        billed_duration_sec=6.0,
    )
    assert k_6_as_7 == k_7_as_7
    assert k_6_as_7 != k_6_as_6

    k_no_kf, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/i2v-720p-ultra-fast",
        req=req_6s,
    )
    k_none_kf, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/i2v-720p-ultra-fast",
        req=req_6s,
        keyframe_provider=None,
        keyframe_model=None,
    )
    k_fal_kf, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/i2v-720p-ultra-fast",
        req=req_6s,
        keyframe_provider="fal",
        keyframe_model="fal-ai/flux/schnell",
    )
    k_ws_kf, _ = compute_video_cas_key(
        provider="wavespeed",
        model_id="wavespeed-ai/wan-2.2/i2v-720p-ultra-fast",
        req=req_6s,
        keyframe_provider="wavespeed",
        keyframe_model="wavespeed-ai/flux-schnell",
    )
    assert k_no_kf == k_none_kf
    assert len({k_no_kf, k_fal_kf, k_ws_kf}) == 3

    # 3. MAJOR #5: lookup_normalized_plate resolves blob and QA receipt from ONE metadata snapshot
    norm_k = compute_normalized_plate_key(
        w4_key, width=1080, height=1920, fps=30, frame_count=150
    )
    src_a = tmp_path / "plate_a.mp4"
    src_b = tmp_path / "plate_b.mp4"
    src_a.write_bytes(valid_mp4_bytes() + b"\xaa" * 128)
    src_b.write_bytes(valid_mp4_bytes() + b"\xbb" * 128)
    blob_a = cas.put_normalized_plate(norm_k, src_a, {"passed": True, "pub": "A"})
    meta_a = cas.read_metadata(norm_k)
    assert meta_a is not None
    # Create Publication B files in same shard so a second metadata read would pick B's blob
    shard = cas._shard_dir(norm_k)
    blob_b = shard / f"{norm_k}.bbbbbbbbbbbb.pubb0001.mp4"
    blob_b.write_bytes(src_b.read_bytes())
    qa_b = shard / f"{norm_k}.pubb0001.qa.json"
    qa_b.write_text(json.dumps({"passed": True, "pub": "B"}), encoding="utf-8")
    meta_b = {
        **meta_a,
        "filename": blob_b.name,
        "qa_filename": qa_b.name,
        "bytes": blob_b.stat().st_size,
    }
    read_calls = [0]

    def _racy_read_metadata(k: str) -> dict[str, Any] | None:
        if k == norm_k:
            read_calls[0] += 1
            return meta_a if read_calls[0] == 1 else meta_b
        return VideoContentAddressableStore.read_metadata(cas, k)

    monkeypatch.setattr(cas, "read_metadata", _racy_read_metadata)
    hit_snap = cas.lookup_normalized_plate(norm_k)
    assert hit_snap is not None
    assert read_calls[0] == 1  # single metadata snapshot!
    assert hit_snap[0] == blob_a
    assert hit_snap[1]["pub"] == "A"
    monkeypatch.undo()

    # 4. Minor 735: put_normalized_plate rejects 0-byte file before committing metadata
    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    k_zero = compute_normalized_plate_key(
        "c" * 64, width=1080, height=1920, fps=30, frame_count=90
    )
    with pytest.raises(ValueError, match="empty"):
        cas.put_normalized_plate(k_zero, empty_file, {"passed": True})
    assert cas.lookup_normalized_plate(k_zero) is None
    assert not cas.meta_path(k_zero).exists()
    # Retry with valid non-empty file succeeds
    stored_valid = cas.put_normalized_plate(k_zero, src_a, {"passed": True, "retry": 1})
    assert stored_valid.is_file()
    assert cas.lookup_normalized_plate(k_zero) is not None

    # 5. Minor 1053-1056: deletable orphan QA sibling MUST NOT mask stuck expired blob bytes
    cas_gc = VideoContentAddressableStore(tmp_path / "cas_gc_orphan_qa")
    now = time.time()
    age_30d = now - (30 * 86400)
    age_1d = now - (1 * 86400)
    k_exp = "de" + "1" * 62
    k_fresh = "de" + "2" * 62
    blob_payload = valid_mp4_bytes() + b"\x11" * 1000
    blob_src = tmp_path / "gc_blob.mp4"
    blob_src.write_bytes(blob_payload)

    exp_blob = cas_gc.put_file(k_exp, blob_src, metadata={"tag": "exp"})
    fresh_blob = cas_gc.put_file(k_fresh, blob_src, metadata={"tag": "fresh"})
    # Large fresh orphan QA sibling belonging to the same expired key (5000 bytes > blob size)
    orphan_qa_sib = cas_gc._shard_dir(k_exp) / f"{k_exp}.orphansb.qa.json"
    orphan_qa_sib.write_text('{"pad": "' + ("x" * 5000) + '"}', encoding="utf-8")

    os.utime(exp_blob, (age_30d, age_30d))
    os.utime(cas_gc.meta_path(k_exp), (age_30d, age_30d))
    os.utime(fresh_blob, (age_1d, age_1d))
    os.utime(cas_gc.meta_path(k_fresh), (age_1d, age_1d))

    real_unlink = cas_gc._unlink_readonly_safe

    def _stick_exp_blob(path: Path) -> bool:
        if path == exp_blob:
            return False
        return real_unlink(path)

    monkeypatch.setattr(cas_gc, "_unlink_readonly_safe", _stick_exp_blob)
    evicted_gc = cas_gc.gc_lru_ttl(max_age_days=14, max_total_bytes=len(blob_payload) + 10)
    assert evicted_gc == 2
    assert exp_blob.exists()  # stuck expired blob stayed on disk & counted in protected_bytes
    assert not orphan_qa_sib.exists()  # orphan QA cleaned up, did NOT mask stuck blob bytes
    assert not fresh_blob.exists()  # fresh entry evicted so total bytes obey max_total_bytes!


def test_pr47_r2_a_normalized_plate_read_preserves_hardlink_mtime_and_meta_lru(
    tmp_path: Path,
) -> None:
    """R2 MAJOR #10: Reading normalized plate >1s later leaves hardlinked published mtime intact."""
    import time

    cas = VideoContentAddressableStore(tmp_path / "cas_r2a_norm_mtime")
    plate_bytes = valid_mp4_bytes() + b"\x33" * 512
    src_a = tmp_path / "norm_a.mp4"
    src_b = tmp_path / "norm_b.mp4"
    src_a.write_bytes(plate_bytes)
    src_b.write_bytes(plate_bytes)

    norm_a = compute_normalized_plate_key(
        "a" * 64, width=1080, height=1920, fps=30, frame_count=150
    )
    norm_b = compute_normalized_plate_key(
        "b" * 64, width=1080, height=1920, fps=30, frame_count=150
    )
    receipt = {"passed": True, "has_audio": False, "fps": 30, "frames": 150}

    blob_a = cas.put_normalized_plate(norm_a, src_a, receipt)
    published_a = tmp_path / "published" / "plate_a.mp4"
    cas.materialize_plate(blob_a, published_a)
    assert os.path.samefile(blob_a, published_a)

    meta_a = cas.meta_path(norm_a)
    initial_blob_mtime = published_a.stat().st_mtime
    initial_meta_mtime = meta_a.stat().st_mtime

    # Wait >1s, then read the normalized plate from CAS via both lookup_normalized_plate and lookup
    time.sleep(1.1)
    hit = cas.lookup_normalized_plate(norm_a)
    assert hit is not None and hit[0] == blob_a and hit[1] == receipt
    assert cas.lookup(norm_a) == blob_a

    # Hardlinked published plate's inode mtime MUST remain completely unchanged!
    assert published_a.stat().st_mtime == initial_blob_mtime
    assert blob_a.stat().st_mtime == initial_blob_mtime
    # Metadata sidecar mtime MUST advance to track LRU recency!
    assert meta_a.stat().st_mtime > initial_meta_mtime + 0.5

    # Normalized-entry LRU eviction ordering MUST use metadata sidecar mtime (not blob mtime):
    # backdate norm_a (5d) older than norm_b (2d), read norm_a -> norm_a's blob stays 5d old while
    # norm_a's meta becomes fresh -> GC budget keeps norm_a and evicts norm_b!
    blob_b = cas.put_normalized_plate(norm_b, src_b, receipt)
    qa_a = blob_a.parent / str((cas.read_metadata(norm_a) or {})["qa_filename"])
    qa_b = blob_b.parent / str((cas.read_metadata(norm_b) or {})["qa_filename"])
    meta_b = cas.meta_path(norm_b)

    now = time.time()
    age_5d = now - (5 * 86400)
    age_2d = now - (2 * 86400)
    for p in (blob_a, qa_a, meta_a):
        os.utime(p, (age_5d, age_5d))
    for p in (blob_b, qa_b, meta_b):
        os.utime(p, (age_2d, age_2d))

    assert cas.lookup_normalized_plate(norm_a) is not None
    # norm_a's blob stayed at age_5d (untouched), while its meta_a is now fresh!
    assert abs(published_a.stat().st_mtime - age_5d) < 1e-2
    assert meta_a.stat().st_mtime > now - 5.0

    one_entry_bytes = blob_a.stat().st_size + qa_a.stat().st_size
    evicted = cas.gc_lru_ttl(max_age_days=14, max_total_bytes=one_entry_bytes + 64)
    assert evicted == 1
    assert cas.lookup_normalized_plate(norm_a) is not None
    assert cas.lookup_normalized_plate(norm_b) is None


def test_pr47_r2_a_legacy_v2_billed_duration_migration_guard(tmp_path: Path) -> None:
    """R2 MAJOR #11: 4s Wave 3 clips never migrate into 5s keys; 5s->5s metadata-free migrates."""
    from persiancraft.providers.video_gen.cas import (
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v2,
    )

    cas = VideoContentAddressableStore(tmp_path / "cas_r2a_dur_guard")
    clip_4s = tmp_path / "clip_4s.mp4"
    clip_5s = tmp_path / "clip_5s.mp4"
    clip_4s.write_bytes(valid_mp4_bytes() + b"\x44" * 128)
    clip_5s.write_bytes(valid_mp4_bytes() + b"\x55" * 128)

    req_4s = VideoGenRequest(
        prompt="higgsfield duration guard",
        mode="t2v",
        duration_sec=4.0,
        width=1080,
        height=1920,
        fps=30,
    )
    req_5s = req_4s.model_copy(update={"duration_sec": 5.0})
    w4_5s_key, _ = compute_video_cas_key(
        provider="higgsfield",
        model_id="higgsfield-dop-standard",
        req=req_4s,
        billed_duration_sec=5.0,
    )
    w3_4s_key, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield",
        model_id="higgsfield-dop-standard",
        req=req_4s,
    )
    assert w4_5s_key != w3_4s_key

    # (a) 4s clip rejected when legacy_v2_duration_sec=4.0 vs expected_billed_duration_sec=5.0
    cas.put_file(w3_4s_key, clip_4s, metadata={"provider": "higgsfield", "cas_key_version": 2})
    path_4_vs_5, status_4_vs_5 = cas.lookup_or_migrate_v1(
        w4_5s_key,
        legacy_v2_key=w3_4s_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_4s),
        expected_billed_duration_sec=5.0,
        legacy_v2_duration_sec=4.0,
    )
    assert path_4_vs_5 is None and status_4_vs_5 == "miss"
    assert cas.lookup(w4_5s_key) is None

    # (b) Explicit mismatched or unparseable duration metadata in legacy_meta is rejected
    for idx, bad_meta in enumerate(
        (
            {"provider": "higgsfield", "duration_sec": 4.0},
            {"provider": "higgsfield", "duration_s_3dp": "4.000"},
            {"provider": "higgsfield", "billed_duration_sec": 4.0},
            {"provider": "higgsfield", "duration_sec": "not-a-number"},
        )
    ):
        req_m = req_5s.model_copy(update={"prompt": f"mismatched meta {idx}"})
        k_w4, _ = compute_video_cas_key(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_m,
            billed_duration_sec=5.0,
        )
        k_w3, _ = compute_legacy_video_cas_key_v2(
            provider="higgsfield",
            model_id="higgsfield-dop-standard",
            req=req_m,
        )
        cas.put_file(k_w3, clip_4s, metadata=bad_meta)
        p_bad, st_bad = cas.lookup_or_migrate_v1(
            k_w4,
            legacy_v2_key=k_w3,
            expected_v2_inputs=build_video_cas_input_fingerprint(req_m),
            expected_billed_duration_sec=5.0,
            legacy_v2_duration_sec=5.0,
        )
        assert p_bad is None and st_bad == "miss"
        assert cas.lookup(k_w4) is None

    # (c) Real Wave 3 metadata-free 5s -> 5s clip migrates cleanly
    w3_5s_key, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield",
        model_id="higgsfield-dop-standard",
        req=req_5s,
    )
    cas.put_file(w3_5s_key, clip_5s, metadata={"provider": "higgsfield", "cas_key_version": 2})
    migrated_5s, status_5s = cas.lookup_or_migrate_v1(
        w4_5s_key,
        legacy_v2_key=w3_5s_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_5s),
        expected_billed_duration_sec=5.0,
        legacy_v2_duration_sec=5.0,
    )
    assert status_5s == "migrated_v2"
    assert migrated_5s is not None and migrated_5s.read_bytes() == clip_5s.read_bytes()
    assert (cas.read_metadata(w4_5s_key) or {}).get("billed_duration_sec") == 5.0


def test_pr47_r3_a_normalized_plate_digest_verification_and_replacement(tmp_path: Path) -> None:
    """R3 MAJOR #9: Same-size corrupted normalized blob misses PASS lookup and is replaceable."""
    import hashlib

    cas = VideoContentAddressableStore(tmp_path / "cas_r3a_norm_digest")
    norm_k = compute_normalized_plate_key(
        "d" * 64, width=1080, height=1920, fps=30, frame_count=150
    )

    bytes_v1 = valid_mp4_bytes() + b"\x10" * 256
    sha_v1 = hashlib.sha256(bytes_v1).hexdigest()
    src_v1 = tmp_path / "norm_v1.mp4"
    src_v1.write_bytes(bytes_v1)
    receipt_v1 = {
        "verdict": "PASS",
        "artifact": {"path": str(src_v1), "sha256": sha_v1, "bytes": len(bytes_v1)},
    }

    stored_v1 = cas.put_normalized_plate(norm_k, src_v1, receipt_v1, precomputed_sha256=sha_v1)
    hit_ok = cas.lookup_normalized_plate(norm_k)
    assert hit_ok is not None and hit_ok[0] == stored_v1 and hit_ok[1] == receipt_v1

    # Corrupt cached normalized blob in-place WITHOUT changing byte size (flip last byte)
    corrupted_bytes = bytes_v1[:-1] + bytes([bytes_v1[-1] ^ 0xFF])
    assert len(corrupted_bytes) == len(bytes_v1)
    os.chmod(stored_v1, 0o600)
    stored_v1.write_bytes(corrupted_bytes)
    os.chmod(stored_v1, 0o444)

    # Default digest-verified lookup MUST fail closed (return None), not return stale PASS receipt
    assert cas.lookup_normalized_plate(norm_k) is None
    # Explicit verify_qa_digest=False still allows non-QA callers to inspect the entry
    assert cas.lookup_normalized_plate(norm_k, verify_qa_digest=False) is not None

    # Putting a fresh valid plate automatically replaces the corrupted entry (even overwrite=False)
    bytes_v2 = valid_mp4_bytes() + b"\x20" * 256
    sha_v2 = hashlib.sha256(bytes_v2).hexdigest()
    src_v2 = tmp_path / "norm_v2.mp4"
    src_v2.write_bytes(bytes_v2)
    receipt_v2 = {
        "verdict": "PASS",
        "artifact": {"path": str(src_v2), "sha256": sha_v2, "bytes": len(bytes_v2)},
    }
    stored_v2 = cas.put_normalized_plate(norm_k, src_v2, receipt_v2, precomputed_sha256=sha_v2)
    assert stored_v2 != stored_v1
    hit_v2 = cas.lookup_normalized_plate(norm_k)
    assert hit_v2 is not None and hit_v2[0] == stored_v2 and hit_v2[1] == receipt_v2
    assert hit_v2[0].read_bytes() == bytes_v2

    # Explicit overwrite=True also replaces an existing valid entry cleanly
    bytes_v3 = valid_mp4_bytes() + b"\x30" * 256
    sha_v3 = hashlib.sha256(bytes_v3).hexdigest()
    src_v3 = tmp_path / "norm_v3.mp4"
    src_v3.write_bytes(bytes_v3)
    receipt_v3 = {
        "verdict": "PASS",
        "artifact": {"path": str(src_v3), "sha256": sha_v3, "bytes": len(bytes_v3)},
    }
    stored_v3 = cas.put_normalized_plate(
        norm_k, src_v3, receipt_v3, precomputed_sha256=sha_v3, overwrite=True
    )
    assert stored_v3 != stored_v2
    hit_v3 = cas.lookup_normalized_plate(norm_k)
    assert hit_v3 is not None and hit_v3[0] == stored_v3 and hit_v3[1] == receipt_v3

    # Malformed non-64-hex sha256 in a PASS receipt also fails closed
    bad_norm_k = compute_normalized_plate_key(
        "e" * 64, width=1080, height=1920, fps=30, frame_count=150
    )
    cas.put_normalized_plate(
        bad_norm_k,
        src_v3,
        {"verdict": "PASS", "artifact": {"sha256": "not-a-valid-sha256"}},
    )
    assert cas.lookup_normalized_plate(bad_norm_k) is None


def test_pr47_r3_a_overflow_duration_and_seed_safe_v2_reuse(tmp_path: Path) -> None:
    """R3 Minor #10 & MAJOR #11: Reject overflowing durations; never migrate mismatched seeds."""
    from persiancraft.providers.video_gen.cas import (
        build_video_cas_input_fingerprint,
        compute_legacy_video_cas_key_v2,
    )

    cas = VideoContentAddressableStore(tmp_path / "cas_r3a_seed_overflow")
    clip_old = tmp_path / "clip_old.mp4"
    clip_old.write_bytes(valid_mp4_bytes() + b"\x61" * 128)

    # 1. R3 Minor #10: JSON integer >= 10**309 overflows float() -> treated as incompatible miss
    req_ov = VideoGenRequest(prompt="overflow duration sidecar", mode="t2v", duration_sec=5.0)
    k_ov_w4, _ = compute_video_cas_key(
        provider="higgsfield",
        model_id="higgsfield-dop-standard",
        req=req_ov,
        billed_duration_sec=5.0,
    )
    k_ov_w3, _ = compute_legacy_video_cas_key_v2(
        provider="higgsfield",
        model_id="higgsfield-dop-standard",
        req=req_ov,
    )
    for field_name in ("duration_sec", "billed_duration_sec"):
        cas_ov = VideoContentAddressableStore(tmp_path / f"cas_ov_{field_name}")
        cas_ov.put_file(k_ov_w3, clip_old, metadata={"provider": "higgsfield", field_name: 10**309})
        p_ov, st_ov = cas_ov.lookup_or_migrate_v1(
            k_ov_w4,
            legacy_v2_key=k_ov_w3,
            expected_v2_inputs=build_video_cas_input_fingerprint(req_ov),
            expected_billed_duration_sec=5.0,
            legacy_v2_duration_sec=5.0,
        )
        assert p_ov is None and st_ov == "miss"
        assert cas_ov.lookup(k_ov_w4) is None

    # 2. R3 MAJOR #11: WaveSpeed Wan 2.2 T2V omitted-seed clip has different derived seed in W4
    #    vs W3 -> MUST return ("legacy_v2_hit") WITHOUT writing old-seed clip into new-seed key!
    ws_model = "wavespeed-ai/wan-2.2/t2v-720p-ultra-fast"
    req_omitted = VideoGenRequest(
        prompt="seed safe wavespeed t2v clip",
        mode="t2v",
        duration_sec=5.0,
        width=1080,
        height=1920,
        fps=30,
        seed=None,
    )
    w4_key, w4_seed = compute_video_cas_key(
        provider="wavespeed",
        model_id=ws_model,
        req=req_omitted,
        billed_duration_sec=5.0,
    )
    w3_key, w3_seed = compute_legacy_video_cas_key_v2(
        provider="wavespeed",
        model_id=ws_model,
        req=req_omitted,
    )
    assert w3_key != w4_key
    assert w3_seed != w4_seed

    w3_stored = cas.put_file(
        w3_key, clip_old, metadata={"provider": "wavespeed", "cas_key_version": 2}
    )

    # Omitted-seed request reuses Wave 3 clip at 0 credits as "legacy_v2_hit" without migrating
    hit_path, hit_status = cas.lookup_or_migrate_v1(
        w4_key,
        legacy_v2_key=w3_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_omitted),
        expected_billed_duration_sec=5.0,
        legacy_v2_duration_sec=5.0,
        expected_seed=w4_seed,
        legacy_v2_seed=w3_seed,
    )
    assert hit_status == "legacy_v2_hit"
    assert hit_path == w3_stored
    assert cas.lookup(w4_key) is None  # new-seed key MUST NOT be polluted!

    # Explicit request asking for w4_seed MUST MISS (not receive the w3_seed clip!)
    req_explicit_w4 = req_omitted.model_copy(update={"seed": w4_seed})
    exp_key, exp_seed = compute_video_cas_key(
        provider="wavespeed",
        model_id=ws_model,
        req=req_explicit_w4,
        billed_duration_sec=5.0,
    )
    exp_w3_key, exp_w3_seed = compute_legacy_video_cas_key_v2(
        provider="wavespeed",
        model_id=ws_model,
        req=req_explicit_w4,
    )
    assert exp_key == w4_key and exp_seed == w4_seed
    assert exp_w3_key != w3_key
    exp_path, exp_status = cas.lookup_or_migrate_v1(
        exp_key,
        legacy_v2_key=exp_w3_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_explicit_w4),
        expected_billed_duration_sec=5.0,
        legacy_v2_duration_sec=5.0,
        expected_seed=exp_seed,
        legacy_v2_seed=exp_w3_seed,
    )
    assert exp_path is None and exp_status == "miss"

    # When seeds DO agree (explicit seed=42), migration into w4_key proceeds as "migrated_v2"
    req_same_seed = req_omitted.model_copy(update={"seed": 42})
    same_w4_key, same_w4_seed = compute_video_cas_key(
        provider="wavespeed",
        model_id=ws_model,
        req=req_same_seed,
        billed_duration_sec=5.0,
    )
    same_w3_key, same_w3_seed = compute_legacy_video_cas_key_v2(
        provider="wavespeed",
        model_id=ws_model,
        req=req_same_seed,
    )
    assert same_w4_seed == same_w3_seed == 42
    assert same_w4_key != same_w3_key
    cas.put_file(same_w3_key, clip_old, metadata={"provider": "wavespeed", "cas_key_version": 2})
    mig_path, mig_status = cas.lookup_or_migrate_v1(
        same_w4_key,
        legacy_v2_key=same_w3_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_same_seed),
        expected_billed_duration_sec=5.0,
        legacy_v2_duration_sec=5.0,
        expected_seed=same_w4_seed,
        legacy_v2_seed=same_w3_seed,
    )
    assert mig_status == "migrated_v2"
    assert mig_path is not None and cas.lookup(same_w4_key) == mig_path


def test_rate_limiter_lru_ttl_memory_bound() -> None:
    """SlidingWindowRateLimiter bounds buckets via OrderedDict LRU + amortized TTL eviction."""
    now = [100.0]
    limiter = SlidingWindowRateLimiter(
        max_requests=2,
        window_s=10.0,
        max_keys=4,
        clock=lambda: now[0],
    )
    assert limiter.max_keys == 4
    for k in ("k1", "k2", "k3", "k4"):
        assert limiter.check(k) == (True, 0)
    assert len(limiter._buckets) == 4

    # Touch k1 -> moves to MRU tail, so k2 becomes LRU head
    assert limiter.check("k1") == (True, 0)
    assert limiter.check("k1")[0] is False

    # Insert k5 -> evicts LRU head k2 while keeping k1 intact
    assert limiter.check("k5") == (True, 0)
    assert len(limiter._buckets) == 4
    assert "k2" not in limiter._buckets and "k1" in limiter._buckets

    # Advance past window_s -> amortized O(1) LRU-head TTL eviction reclaims expired keys
    now[0] += 15.0
    assert limiter.check("fresh") == (True, 0)
    assert list(limiter._buckets.keys()) == ["fresh"]


@pytest.mark.asyncio
async def test_circuit_breaker_ignores_stale_epoch_and_open_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Epoch-safe circuit breaker ignores stale generations, OPEN noise, and exposes retry_after."""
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

    ok0, tok0, gen0 = cb.acquire_request_context()
    assert ok0 is True and tok0 is None and gen0 == 0

    cb.record_failure()
    cb.record_failure()
    assert cb.state == "open" and cb.generation == 1
    assert cb.remaining_cooldown_s() == pytest.approx(30.0)

    # Failures/successes while OPEN MUST NOT extend _opened_at
    now[0] += 20.0
    cb.record_failure()
    cb.record_success()
    assert cb.remaining_cooldown_s() == pytest.approx(10.0)

    # Cooldown elapses -> open -> half_open (generation 2); fail-closed on missing/wrong token
    now[0] += 11.0
    allowed, probe_tok, gen_ho = cb.acquire_request_context()
    assert allowed is True and isinstance(probe_tok, int) and gen_ho == 2
    assert cb.state == "half_open"
    cb.release_half_open_probe(None)
    cb.record_success(probe_token=None)
    cb.record_failure(probe_token=None)
    cb.record_failure(probe_token=probe_tok + 1)
    assert cb.state == "half_open"
    assert cb.acquire_request_context()[0] is False

    # Valid probe closes breaker (generation 3); stale gen-0 failures are ignored
    cb.record_success(probe_token=probe_tok, generation=gen_ho)
    assert cb.state == "closed" and cb.generation == 3
    cb.record_failure(probe_token=tok0, generation=gen0)
    cb.record_failure(probe_token=tok0, generation=gen0)
    assert cb.state == "closed" and cb.generation == 3

    monkeypatch.setenv("FAL_KEY", "fal_id:fal_secret")
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200)))
    try:
        fal = FalVideoProvider(cat.providers["fal"], cfg, http_client=client)
        for _ in range(5):
            fal.circuit_breaker.record_failure()
        with pytest.raises(CircuitBreakerOpenError) as exc_info:
            await fal._request_control_plane("GET", "https://api.fal.ai/v1/models/pricing")
        assert exc_info.value.retry_after_s is not None and exc_info.value.retry_after_s > 0
    finally:
        await client.aclose()


def test_cas_key_jcs_audio_aspect_params_idempotency_and_v1_cutover(tmp_path: Path) -> None:
    """RFC 8785 JCS edge cases, CAS key separation, idempotency_key exclusion & v1 migration."""
    # 1. RFC 8785 UTF-16-BE key sort, float/Decimal canonicalization & error rejection
    assert _jcs_canonicalize({"\uFB33": 1, "\U0001F600": 2}) == '{"\U0001F600":2,"\uFB33":1}'
    assert _jcs_canonicalize({"neg_zero": -0.0, "whole": 5.0, "frac": 1.5}) == (
        '{"frac":1.5,"neg_zero":0,"whole":5}'
    )
    assert _jcs_canonicalize(1e-6) == "0.000001"
    assert _jcs_canonicalize(1e-7) == "1e-7"
    assert _jcs_canonicalize(1e21) == "1e+21"
    assert _jcs_canonicalize(-1e-7) == "-1e-7"
    assert _jcs_canonicalize(Decimal("2.50")) == "2.5"
    assert _jcs_canonicalize([None, True, False, (1, 2)]) == "[null,true,false,[1,2]]"
    for non_finite in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="[Ff]inite|NaN|JCS"):
            _jcs_canonicalize({"bad": non_finite})
    with pytest.raises(ValueError, match="Non-finite Decimal"):
        _jcs_canonicalize(Decimal("NaN"))
    with pytest.raises(TypeError, match="strings"):
        _jcs_canonicalize({1: "bad_key"})
    with pytest.raises(TypeError, match="JSON-serializable"):
        _jcs_canonicalize(object())

    # 2. CAS key binds aspect_ratio, generate_audio, NFC audio_prompt & params; excludes workflow
    base_req = VideoGenRequest(prompt="gearbox cutaway", mode="t2v", duration_sec=5.0, seed=42)
    k_base, _ = compute_video_cas_key(provider="fal", model_id="m1", req=base_req)
    k_aspect, _ = compute_video_cas_key(
        provider="fal", model_id="m1", req=base_req.model_copy(update={"aspect_ratio": "16:9"})
    )
    k_audio, _ = compute_video_cas_key(
        provider="fal", model_id="m1", req=base_req.model_copy(update={"generate_audio": True})
    )
    assert k_aspect != k_base and k_audio != k_base

    k_ap_nfc, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"generate_audio": True, "audio_prompt": "caf\u00e9 hum"}),
    )
    k_ap_nfd, _ = compute_video_cas_key(
        provider="fal",
        model_id="m1",
        req=base_req.model_copy(update={"generate_audio": True, "audio_prompt": "cafe\u0301 hum"}),
    )
    assert k_ap_nfc == k_ap_nfd and k_ap_nfc != k_audio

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
    assert k_p1 == k_p2 and k_p1 != k_p3 and k_p1 != k_base

    k_wf_full, _ = compute_video_cas_key(
        provider="runpod_comfy",
        model_id="m1",
        req=base_req.model_copy(update={"provider_params": {"workflow": {"1": {"a": 1}}}}),
        workflow_hash="deadbeef",
    )
    k_wf_hash_only, _ = compute_video_cas_key(
        provider="runpod_comfy", model_id="m1", req=base_req, workflow_hash="deadbeef"
    )
    assert k_wf_full == k_wf_hash_only

    # provider_params.idempotency_key is excluded from render identity
    k_id1, _ = compute_video_cas_key(
        provider="higgsfield",
        model_id="m1",
        req=base_req.model_copy(
            update={"provider_params": {"idempotency_key": "req-1", "cfg_scale": 5}}
        ),
    )
    k_id2, _ = compute_video_cas_key(
        provider="higgsfield",
        model_id="m1",
        req=base_req.model_copy(
            update={"provider_params": {"idempotency_key": "req-2", "cfg_scale": 5}}
        ),
    )
    assert k_id1 == k_id2

    # 3. Verifiable v1 entry migrates cleanly; non-bool generate_audio stays legacy_v1_unverified
    cas = VideoContentAddressableStore(tmp_path / "cas_v1_mig")
    clip_file = tmp_path / "legacy_clip.mp4"
    clip_file.write_bytes(valid_mp4_bytes())
    model_id = "fal-ai/kling-video/v2.6/pro/text-to-video"

    req_ver = VideoGenRequest(prompt="verifiable legacy", mode="t2v", duration_sec=5.0, seed=11)
    v1_ver, _ = compute_legacy_video_cas_key_v1(provider="fal", model_id=model_id, req=req_ver)
    v2_ver, _ = compute_video_cas_key(provider="fal", model_id=model_id, req=req_ver)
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

    req_bad = VideoGenRequest(
        prompt="brass gear", mode="t2v", duration_sec=5.0, aspect_ratio="9:16", generate_audio=False
    )
    v2_bad, _ = compute_video_cas_key(provider="fal", model_id="kling", req=req_bad)
    v1_bad, _ = compute_legacy_video_cas_key_v1(provider="fal", model_id="kling", req=req_bad)
    cas.put_file(
        v1_bad,
        clip_file,
        ext="mp4",
        metadata={
            "aspect_ratio": "9:16",
            "generate_audio": "false",
            "audio_prompt_nfc": "",
            "provider_params": {},
        },
    )
    path_bad, status_bad = cas.lookup_or_migrate_v1(
        v2_bad,
        legacy_v1_key=v1_bad,
        expected_v2_inputs=build_video_cas_input_fingerprint(req_bad),
    )
    assert path_bad is None and status_bad == "legacy_v1_unverified"


@pytest.mark.asyncio
async def test_guard_outer_deadline_heartbeat_lease_dual_stack_and_cancel_safety(
    tmp_path: Path,
) -> None:
    """Guard parameter checks, IPv6 fallback, ConnectError retry, outer deadline & lease cancel."""
    mp4 = valid_mp4_bytes()
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731

    # 1. Invalid timeout/heartbeat arguments rejected immediately
    with pytest.raises(ValueError, match="total_timeout_s"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/v.mp4", tmp_path / "x.mp4", total_timeout_s=0
        )
    with pytest.raises(ValueError, match="heartbeat_interval_s"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/v.mp4", tmp_path / "x.mp4", heartbeat_interval_s=0
        )

    # 2. Dual-stack IPv4->IPv6 candidate fallback on ConnectError
    attempted_hosts: list[str] = []

    def _v4_fail_v6_ok(request: httpx.Request) -> httpx.Response:
        attempted_hosts.append(str(request.url.host))
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("ipv4 blackholed", request=request)
        return httpx.Response(200, content=mp4)

    dl_dual = await download_video_ssrf_safe(
        "https://dual-cdn.example.com/clip.mp4",
        tmp_path / "dual_ok.mp4",
        resolver=lambda _h: ["2606:2800:220:1:248:1893:25c8:1946", "93.184.216.34"],
        transport=httpx.MockTransport(_v4_fail_v6_ok),
    )
    assert dl_dual["container"] == "mp4"
    assert attempted_hosts == ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"]

    # 3. Transient ConnectError retried in download_video_with_expiry_retry -> succeeds
    conn_attempts = [0]

    def _conn_then_ok(_r: httpx.Request) -> httpx.Response:
        conn_attempts[0] += 1
        if conn_attempts[0] == 1:
            raise httpx.ConnectError("transient dns/tcp reset")
        return httpx.Response(200, content=mp4)

    dl_conn = await download_video_with_expiry_retry(
        "https://cdn.example.com/retry.mp4",
        tmp_path / "conn_ok.mp4",
        resolver=resolver,
        transport=httpx.MockTransport(_conn_then_ok),
        backoffs_s=(0.005, 0.005),
    )
    assert conn_attempts[0] == 2 and dl_conn["container"] == "mp4"

    # 4. Single outer deadline bounds retries strictly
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
    assert (time.monotonic() - t0) < 0.45

    # 5. Heartbeat lease ticks during download & background task cancels cleanly in finally
    hb_ticks = [0]

    async def _healthy_lease() -> bool:
        hb_ticks[0] += 1
        return True

    class _SlowOkTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=SlowChunkStream([mp4[:12], mp4[12:]], delay_s=0.04))

    dl_leased = await download_video_with_expiry_retry(
        "https://cdn.example.com/ok.mp4",
        tmp_path / "leased_ok.mp4",
        total_timeout_s=5.0,
        resolver=resolver,
        transport=_SlowOkTransport(),
        heartbeat_lease=_healthy_lease,
        heartbeat_interval_s=0.025,
    )
    assert dl_leased["container"] == "mp4"
    ticks_at_finish = hb_ticks[0]
    assert ticks_at_finish >= 1
    await asyncio.sleep(0.06)
    assert hb_ticks[0] == ticks_at_finish

    # 6. Lease returning False or raising aborts promptly, cleans .part & preserves target_path
    class _VerySlowTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=SlowChunkStream([mp4[:12], mp4[12:]], delay_s=2.0))

    async def _lost_lease() -> bool:
        return False

    async def _error_lease() -> bool:
        raise RuntimeError("db unavailable")

    lease_dir = tmp_path / "lease_loss_dir"
    lease_dir.mkdir(parents=True, exist_ok=True)
    existing_target = lease_dir / "existing_plate.mp4"
    existing_target.write_bytes(b"precious-existing-content")
    t1 = time.monotonic()
    with pytest.raises(VideoDownloadError, match="lease"):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/slow2.mp4",
            existing_target,
            total_timeout_s=10.0,
            resolver=resolver,
            transport=_VerySlowTransport(),
            heartbeat_lease=_lost_lease,
            heartbeat_interval_s=0.02,
        )
    assert (time.monotonic() - t1) < 1.0
    assert existing_target.read_bytes() == b"precious-existing-content"
    assert list(lease_dir.iterdir()) == [existing_target]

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

    # 7. Parent cancellation during heartbeat teardown propagates without overwriting target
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
            return httpx.Response(200, content=mp4, headers={"Content-Type": "video/mp4"})

    guard_cancel_task = asyncio.create_task(
        download_video_with_expiry_retry(
            "https://cdn.example/clip.mp4",
            guard_target,
            resolver=resolver,
            transport=_SyncCdnTransport(),
            heartbeat_lease=_guard_slow_hb,
            heartbeat_interval_s=0.001,
        )
    )
    await asyncio.wait_for(ghb_in_cleanup.wait(), timeout=2.0)
    guard_cancel_task.cancel()
    ghb_allow_exit.set()
    with pytest.raises(asyncio.CancelledError):
        await guard_cancel_task
    assert guard_target.read_bytes() == b"original-untouched"
