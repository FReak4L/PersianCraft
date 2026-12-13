"""BlenderLocal and Jenca provider adapters plus edge branches across guard and config."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.domain import PluginKind
from persiancraft.core.plugins import MediaProvider
from persiancraft.core.security import SecurityViolationError
from persiancraft.providers.video_gen.base import VideoGenProvider
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.guard import (
    VideoDownloadError,
    download_video_ssrf_safe,
    download_video_with_expiry_retry,
)
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    VideoGenRequest,
    is_pricing_stale,
)
from persiancraft.providers.video_gen.providers.blender_local import BlenderLocalVideoProvider
from persiancraft.providers.video_gen.providers.jenca import (
    JENCA_MAX_IMAGE_UPLOAD_BYTES,
    JencaVideoProvider,
    validate_jenca_conditioning,
)

from ._helpers import ChunkedStream, isolated_settings, valid_mp4_bytes


@pytest.mark.asyncio
async def test_blender_local_and_jenca_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    blender = BlenderLocalVideoProvider(cat.providers["blender_local"], cfg)
    assert isinstance(blender, MediaProvider)
    assert isinstance(blender, VideoGenProvider)
    assert blender.manifest.kind == PluginKind.MEDIA
    assert blender.manifest.enabled is False
    assert blender.manifest.priority >= 60
    assert blender.healthcheck()["billing_mode"] == "free_local"
    assert blender.validate_asset("logo.png", {"size_bytes": 100})["valid"] is True
    assert blender.probe_l0().ok is True

    # L1 when blender binary absent -> clean ok=False
    monkeypatch.setattr(
        "persiancraft.providers.video_gen.providers.blender_local.shutil.which",
        lambda _b: None,
    )
    l1_missing = await blender.probe_l1()
    assert l1_missing.ok is False and l1_missing.credits_spent == 0

    # L2 is always $0 / 0 credits
    req = VideoGenRequest(prompt="3D cutaway jet engine", mode="t2v", duration_sec=5.0)
    est0 = await blender.estimate_l2(req)
    assert est0.estimated_usd == Decimal("0") and est0.estimated_credits == 0
    sub_b = await blender.submit_job(req)
    assert (await blender.poll_job(sub_b)).status == "queued"

    # Jenca adapter L0 / L1 / L2 / conditioning / submit / poll
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-" + "00000000")
    cfg_jenca = isolated_settings(tmp_path)
    jenca_opted_in = cat.providers["jenca"].model_copy(
        update={"extra": {**cat.providers["jenca"].extra, "allow_unverified_contract": True}}
    )

    def _jenca_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": [{"id": "jenca-kling-v2-std"}]})
        if request.url.path == "/v1/account":
            return httpx.Response(200, json={"account_id": "acc_1"})
        if request.url.path == "/v1/jobs/estimate":
            return httpx.Response(200, json={"estimated_usd": "0.30"})
        if request.url.path == "/v1/jobs" and request.method == "POST":
            return httpx.Response(202, json={"job_id": "jc_99"})
        if request.url.path == "/v1/jobs/jc_99":
            return httpx.Response(
                200,
                json={
                    "status": "succeeded",
                    "video_url": "https://cdn.jenca.ai/out.mp4",
                    "actual_cost_usd": "0.315",
                },
            )
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_handler))
    try:
        jenca = JencaVideoProvider(jenca_opted_in, cfg_jenca, http_client=mock_client)
        assert isinstance(jenca, MediaProvider)
        assert isinstance(jenca, VideoGenProvider)
        fixed_now = datetime(2026, 12, 20, tzinfo=UTC)
        assert is_pricing_stale("2025-01-01", now=fixed_now) is True
        assert is_pricing_stale("2026-12-13", now=fixed_now) is False

        l1 = await jenca.probe_l1()
        assert l1.ok is True and l1.auth_verified is True and l1.credits_spent == 0

        l2 = await jenca.estimate_l2(req, live_estimate=True)
        assert l2.source == "live_estimate_api"
        assert l2.estimated_usd == Decimal("0.315000")
        assert l2.estimated_credits == 2100

        job = await jenca.submit_job(req)
        assert job.remote_job_id == "jc_99"
        poll = await jenca.poll_job(job)
        assert poll.status == "succeeded"
        assert poll.download_url == "https://cdn.jenca.ai/out.mp4"
        assert poll.download_url_expires_at is not None
        assert await jenca.cancel_job(job) is False
        assert jenca.parse_webhook({}, b"") is None
    finally:
        await mock_client.aclose()

    # Jenca conditioning: reject non-image upload, >8MB image, and non-HTTPS V2V
    with pytest.raises(SecurityViolationError, match="images only"):
        validate_jenca_conditioning(
            [
                ConditioningInput(
                    role="first_frame",
                    ref=str(tmp_path / "a.mp4"),
                    mime_type="video/mp4",
                )
            ]
        )
    with pytest.raises(SecurityViolationError, match="external HTTPS"):
        validate_jenca_conditioning(
            [
                ConditioningInput(
                    role="source_video",
                    ref=str(tmp_path / "local.mp4"),
                    mime_type="video/mp4",
                )
            ]
        )
    big_img = tmp_path / "big.png"
    big_img.write_bytes(b"\x89PNG" + b"\x00" * JENCA_MAX_IMAGE_UPLOAD_BYTES)
    with pytest.raises(SecurityViolationError, match="8 MB"):
        validate_jenca_conditioning(
            [ConditioningInput(role="first_frame", ref=str(big_img), mime_type="image/png")]
        )
    good_v2v = validate_jenca_conditioning(
        [
            ConditioningInput(
                role="source_video",
                ref="https://cdn.example.com/plate.mp4",
                mime_type="video/mp4",
            )
        ],
        resolver=lambda _h: ["93.184.216.34"],
    )
    assert good_v2v["video_urls"] == ["https://cdn.example.com/plate.mp4"]


@pytest.mark.asyncio
async def test_goal1_edge_branches_blender_jenca_base_guard_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = isolated_settings(tmp_path)
    cat = load_video_providers_catalog(cfg)

    # --- BlenderLocalVideoProvider subprocess ok / nonzero / timeout / poll succeeded ---
    class _FakeProc:
        def __init__(self, rc: int, out: bytes, err: bytes = b"", hang: bool = False) -> None:
            self.returncode: int | None = rc
            self._out = out
            self._err = err
            self._hang = hang
            self.killed = False

        async def communicate(self) -> tuple[bytes, bytes]:
            if self._hang:
                self.returncode = None
                await asyncio.sleep(10.0)
            return self._out, self._err

        def kill(self) -> None:
            self.killed = True
            self.returncode = -9

        async def wait(self) -> int:
            return -9

    blender = BlenderLocalVideoProvider(cat.providers["blender_local"], cfg)
    monkeypatch.setattr(
        "persiancraft.providers.video_gen.providers.blender_local.shutil.which",
        lambda _b: "/usr/bin/blender",
    )

    async def _ok_subproc(*_args: Any, **_kw: Any) -> _FakeProc:
        return _FakeProc(0, b"Blender 4.5.9 LTS\n")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _ok_subproc)
    ok_res = await blender.probe_l1()
    assert ok_res.ok is True and ok_res.auth_verified is True
    assert "4.5.9" in ok_res.details["version"]

    async def _fail_subproc(*_args: Any, **_kw: Any) -> _FakeProc:
        return _FakeProc(1, b"", b"segfault")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fail_subproc)
    fail_res = await blender.probe_l1()
    assert fail_res.ok is False and "segfault" in (fail_res.error or "")

    async def _oserr_subproc(*_args: Any, **_kw: Any) -> _FakeProc:
        raise OSError("exec format error")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _oserr_subproc)
    os_res = await blender.probe_l1()
    assert os_res.ok is False and "exec format error" in (os_res.error or "")

    plate_file = tmp_path / "shot01.mp4"
    plate_file.write_bytes(valid_mp4_bytes())
    sub_b = await blender.submit_job(
        VideoGenRequest(
            prompt="gear",
            mode="t2v",
            duration_sec=3.0,
            provider_params={"plate_path": str(plate_file)},
        )
    )
    poll_b = await blender.poll_job(sub_b)
    assert poll_b.status == "succeeded"

    # --- Jenca L1 error paths, account 404 vs 401, L2 VND + fallback, base.py retries & CB ---
    monkeypatch.setenv("JENCA_API_KEY", "test-jenca-" + "11111111")
    cfg_j = isolated_settings(tmp_path)
    jenca_cfg = cat.providers["jenca"].model_copy(
        update={
            "pricing_updated_at": "2020-01-01",
            "extra": {**cat.providers["jenca"].extra, "allow_unverified_contract": True},
        }
    )
    req = VideoGenRequest(
        prompt="cutaway piston",
        mode="flf2v",  # unsupported mode warning in rate card
        model_id="unknown-model",
        duration_sec=4.0,
        seed=42,
    )

    # 1) Account returns 404 -> ok=True, auth_verified=False; VND estimate works; GET retries on 503
    calls = {"models": 0}

    def _jenca_retry_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            calls["models"] += 1
            if calls["models"] == 1:
                return httpx.Response(503, content=b"temp down")
            return httpx.Response(200, json=[{"id": "m1"}])
        if request.url.path == "/v1/account":
            return httpx.Response(404)
        if request.url.path == "/v1/jobs/estimate":
            return httpx.Response(200, json={"estimated_vnd": 25500})
        if request.url.path == "/v1/jobs" and request.method == "POST":
            return httpx.Response(400, text="bad prompt")
        return httpx.Response(500)

    c1 = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_retry_handler))
    try:
        j1 = JencaVideoProvider(jenca_cfg, cfg_j, http_client=c1)
        j1._timeout_profile = j1._timeout_profile.__class__(
            retry_max_attempts=2, retry_base_s=0.005, retry_cap_s=0.01
        )
        l1 = await j1.probe_l1()
        assert l1.ok is True and l1.auth_verified is False and l1.pricing_stale is True
        assert calls["models"] == 2

        l2_vnd = await j1.estimate_l2(req, live_estimate=True)
        assert l2_vnd.source == "live_estimate_api"
        assert l2_vnd.estimated_usd == Decimal("1.050000")

        with pytest.raises(RuntimeError, match="HTTP 400"):
            await j1.submit_job(VideoGenRequest(prompt="x", mode="t2v", duration_sec=3.0, seed=7))
    finally:
        await c1.aclose()

    # 2) Models 401 & Account 401 & L2 fallback on 500 + circuit breaker open
    def _jenca_401_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/v1/account":
            return httpx.Response(401)
        return httpx.Response(500)

    c2 = httpx.AsyncClient(transport=httpx.MockTransport(_jenca_401_handler))
    try:
        j2 = JencaVideoProvider(jenca_cfg, cfg_j, http_client=c2)
        l1_401 = await j2.probe_l1()
        assert l1_401.ok is False and "401" in (l1_401.error or "")

        l2_fb = await j2.estimate_l2(req, live_estimate=True)
        assert l2_fb.source == "rate_card"
        assert any("HTTP 500" in w for w in l2_fb.warnings)

        # Trip circuit breaker
        for _ in range(5):
            j2.circuit_breaker.record_failure()
        l1_cb = await j2.probe_l1()
        assert l1_cb.ok is False and "Circuit breaker" in (l1_cb.error or "")
    finally:
        await c2.aclose()

    # 3) Allowlist violation on base_url rejected in L0
    bad_host_cfg = jenca_cfg.model_copy(update={"base_url": "https://evil.other.example"})
    j_bad = JencaVideoProvider(bad_host_cfg, cfg_j)
    assert j_bad.probe_l0().ok is False

    # --- guard.py streaming chunks, Content-Length cap, empty body, missing Location, shutdown ---
    mp4_bytes = valid_mp4_bytes()

    def _stream_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/stream":
            return httpx.Response(
                200,
                stream=ChunkedStream([mp4_bytes[:12], mp4_bytes[12:]]),
            )
        if request.url.path == "/stream-big":
            return httpx.Response(
                200,
                stream=ChunkedStream([mp4_bytes, b"\x00" * 512]),
            )
        if request.url.path == "/cl-big":
            return httpx.Response(200, headers={"Content-Length": "999999999"}, content=mp4_bytes)
        if request.url.path == "/empty":
            return httpx.Response(200, content=b"")
        if request.url.path == "/noloc":
            return httpx.Response(302)
        return httpx.Response(503)

    st = httpx.MockTransport(_stream_handler)
    resolver = lambda _h: ["93.184.216.34"]  # noqa: E731
    ok_stream = await download_video_ssrf_safe(
        "https://cdn.example.com/stream",
        tmp_path / "streamed.mp4",
        resolver=resolver,
        transport=st,
    )
    assert ok_stream["container"] == "mp4"

    for p, kw in [
        ("/stream-big", {"max_bytes": 128}),
        ("/cl-big", {"max_bytes": 128}),
        ("/empty", {}),
        ("/noloc", {}),
    ]:
        with pytest.raises(SecurityViolationError):
            await download_video_ssrf_safe(
                f"https://cdn.example.com{p}",
                tmp_path / f"f_{p.strip('/')}.mp4",
                resolver=resolver,
                transport=st,
                **kw,
            )

    # Shutdown event aborts download cleanly
    shut = asyncio.Event()
    shut.set()
    with pytest.raises(VideoDownloadError, match="shutdown"):
        await download_video_ssrf_safe(
            "https://cdn.example.com/stream",
            tmp_path / "shut.mp4",
            resolver=resolver,
            transport=st,
            shutdown_event=shut,
        )

    # Expiry already within 30s buffer stops retry immediately after first 503
    with pytest.raises(VideoDownloadError):
        await download_video_with_expiry_retry(
            "https://cdn.example.com/fail503",
            tmp_path / "exp.mp4",
            download_url_expires_at=(datetime.now(UTC) + timedelta(seconds=10)).isoformat(),
            resolver=resolver,
            transport=st,
            backoffs_s=(1.0, 2.0),
        )

    # --- config.py file-based override + invalid overrides ---
    ov_file = tmp_path / "override.json"
    ov_file.write_text(
        json.dumps({"routing_policy": {"max_ai_beats_per_project": 2}}),
        encoding="utf-8",
    )
    cat_ov = load_video_providers_catalog(cfg, override_raw=str(ov_file))
    assert cat_ov.routing_policy.max_ai_beats_per_project == 2

    with pytest.raises(ValueError, match="does not exist"):
        load_video_providers_catalog(cfg, override_raw=str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="JSON object"):
        load_video_providers_catalog(cfg, override_raw="[]")

    # --- Router error paths: non-video plugin 404, quote-manifest cap overflows ---
    cfg_caps = isolated_settings(
        tmp_path / "caps",
        video_budget_enabled=True,
        video_max_credits_per_job=1000,
        video_daily_credit_cap=1000,
    )
    app = create_app(cfg_caps)
    with TestClient(app) as client:
        assert (
            client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "hero_art", "level": "L0"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/v1/video-providers/quote-manifest",
                json={
                    "project_id": "p-bad",
                    "beats": [
                        {
                            "beat_id": "b1",
                            "provider_id": "missing_prov",
                            "request": {"prompt": "a", "mode": "t2v", "duration_sec": 3.0},
                        }
                    ],
                },
            ).status_code
            == 422
        )
        # Exceeds job cap + daily cap + expected_max_credits -> 402 with all reasons
        r402 = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "p-cap",
                "audio_credits": 200,
                "expected_max_credits": 500,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "jenca",
                        "request": {"prompt": "expensive shot", "mode": "t2v", "duration_sec": 5.0},
                    }
                ],
            },
        )
        assert r402.status_code == 402
        reasons = r402.json()["detail"]["reasons"]
        assert len(reasons) >= 3
