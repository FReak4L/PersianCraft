"""Offline unit tests for v7.2 Phase 1 Hardening & Live Resource Governance."""

from __future__ import annotations

import asyncio
import fcntl
import inspect
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import persiancraft.api.routers.auth as auth_router
import persiancraft.api.routers.health as health_router
from persiancraft.api.app import _run_maintenance_tick, create_app
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.cas import compute_tts_block_char_budgets
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.governor import (
    InsufficientResourcesError,
    ResourceGovernor,
    ResourceSnapshot,
    probe_resources,
)
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend
from persiancraft.providers.video_gen.cas import VideoContentAddressableStore
from persiancraft.providers.video_gen.models import (
    PollResult,
    SubmittedJob,
    VideoProviderConfig,
)
from persiancraft.providers.video_gen.plate_bridge import _poll_until_terminal

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "env": "test",
        "data_dir": tmp_path / "data",
        "assets_dir": tmp_path / "assets",
        "backups_dir": tmp_path / "backups",
        "auth_disabled_in_tests": True,
        "min_free_disk_gib": 0.01,
        "min_free_ram_mib": 1,
        "session_secret": "test-session-secret-0123456789abcdef",
    }
    base.update(overrides)
    return Settings(**base)


def _sample_video_md(project_id: str, title: str = "تحلیل مالی ۱۴۰۵") -> str:
    return (
        "---\n"
        f"id: {project_id}\n"
        f"title: {title}\n"
        "lang: fa\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        "- scene_type: data_kpi_chart\n"
        "- duration_ms: 2600\n"
        '- scene_props: {"kpi_label": "رشد", "kpi_value": "+۴۲٪"}\n'
        "- display: چرا شاخص امسال ۴۲ درصد جهش کرد؟\n"
        "- tts: چرا شاخص امسال چهل و دو درصد جهش کرد؟\n\n"
        "## Beat b2\n"
        "- scene_type: split_compare\n"
        "- duration_ms: 3000\n"
        '- scene_props: {"left": "۱۴۰۴", "right": "۱۴۰۵"}\n'
        "- display: مقایسه دقیق دو فصل نشان می‌دهد سرعت تغییر بالاست.\n"
        "- tts: مقایسه دقیق دو فصل نشان می‌دهد سرعت تغییر بالاست.\n"
    )


def _fake_synth(calls: list[int]) -> Any:
    def _synth(block: Any) -> dict[str, Any]:
        calls.append(int(block.block_index))
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    return _synth


def _make_clean_spec(
    *,
    beats: list[BeatSpec] | None = None,
    hook_variants: list[list[BeatSpec]] | None = None,
    format_profile: str = "shorts",
) -> ProjectSpecV1:
    default_beats = beats or [
        BeatSpec(
            id="b0",
            index=0,
            is_hook=True,
            display_text="تیتر کوتاه",
            tts_text="سلام دوستان این یک تست کوتاه است.",
            target_duration_ms=2200,
        ),
        BeatSpec(
            id="b1",
            index=1,
            display_text="توضیح دوم",
            tts_text="نکته مهم بعدی را همین الان می‌بینیم.",
            target_duration_ms=2600,
        ),
    ]
    return ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_linter_v72",
            title="تست لینتر",
            lang="fa",
            aspect_ratio="16:9" if format_profile == "longform" else "9:16",
            format_profile=format_profile,  # type: ignore[arg-type]
            safe_zone_profile="youtube_16x9" if format_profile == "longform" else "youtube_shorts",
        ),
        beats=default_beats,
        hook_variants=hook_variants or [],
        audio_config=AudioConfigSpec(voice_id="v1", model_id="eleven_v4"),
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            studio_disclosure_confirmed=True,
        ),
    )


# ---------------------------------------------------------------------------
# 1. P0 — MCP render_multi_aspect Hero Approval Bypass
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_render_multi_aspect_hero_approved_true_fails_closed_and_forwards_false(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path))
    synth_calls: list[int] = []
    toolset = PersianCraftMcpToolset(container, synthesizer=_fake_synth(synth_calls))
    try:
        # Public signature keeps hero_approved: bool = False for CI compatibility
        sig = inspect.signature(toolset.render_multi_aspect)
        assert sig.parameters["hero_approved"].default is False

        created = await toolset.project_create_or_update(
            video_md=_sample_video_md("proj_p0_bypass"),
            capsule_id="finance_data",
        )
        assert created["ok"] is True
        assert created["require_hero_approval"] is True

        # (a) Unapproved project + hero_approved=True MUST fail closed (412)
        blocked = await toolset.render_multi_aspect(
            "proj_p0_bypass",
            aspect_ratios=["9:16", "16:9"],
            expected_max_credits=500,
            hero_approved=True,
        )
        assert blocked["ok"] is False
        assert blocked["error"]["status_code"] == 412
        assert blocked["error"]["code"] == "contact_sheet_required"
        assert blocked["error"]["details"]["credits_spent"] == 0
        assert synth_calls == []

        # (b) Approve hero, then mutate spec (stale digest) -> still fails closed with 412
        assert toolset.runner.approve_hero("proj_p0_bypass", note="ok")["ok"] is True
        updated = await toolset.project_create_or_update(
            video_md=_sample_video_md("proj_p0_bypass", title="عنوان تغییر یافته"),
            capsule_id="finance_data",
        )
        assert updated["ok"] is True
        stale_blocked = await toolset.render_multi_aspect(
            "proj_p0_bypass",
            aspect_ratios=["9:16"],
            expected_max_credits=500,
            hero_approved=True,
        )
        assert stale_blocked["ok"] is False
        assert stale_blocked["error"]["status_code"] == 412
        assert stale_blocked["error"]["code"] == "contact_sheet_required"
        assert synth_calls == []

        # (c) Re-approve -> succeeds AND forwards hero_approved=False to PipelineRunOptions
        assert toolset.runner.approve_hero("proj_p0_bypass", note="re-approved")["ok"] is True
        forwarded_flags: list[bool] = []
        orig_run = toolset.runner.run

        async def _spy_run(pid: str, opts: Any, **kw: Any) -> Any:
            forwarded_flags.append(bool(opts.hero_approved))
            return await orig_run(pid, opts, **kw)

        monkeypatch.setattr(toolset.runner, "run", _spy_run)
        ok_res = await toolset.render_multi_aspect(
            "proj_p0_bypass",
            aspect_ratios=["9:16", "16:9"],
            expected_max_credits=500,
            hero_approved=True,
        )
        assert ok_res["ok"] is True
        assert forwarded_flags == [False, False]
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 2. P1 — Reverse-Proxy Auth Rate-Limit, Password Cap & Global HTTP Body Limit
# ---------------------------------------------------------------------------


def test_auth_trusted_proxy_cidrs_and_login_length_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValidationError):
        _make_settings(tmp_path, trusted_proxy_cidrs="not-a-cidr")

    pw_hash = hash_password("ValidPass!2026")

    # (a) Default empty trusted_proxy_cidrs ignores spoofed X-Forwarded-For (fail-closed)
    app_default = create_app(
        _make_settings(
            tmp_path / "default_proxy",
            auth_disabled_in_tests=False,
            admin_password_hash=pw_hash,
        )
    )
    with TestClient(app_default) as client:
        for i in range(10):
            r = client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "wrong"},
                headers={"X-Forwarded-For": f"198.51.100.{i + 1}"},
            )
            assert r.status_code == 401
        r_blocked = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "wrong"},
            headers={"X-Forwarded-For": "198.51.100.99"},
        )
        assert r_blocked.status_code == 429

    # (b) Opt-in trusted proxy resolves right-to-left & stops spoofed leftmost IP
    app_proxy = create_app(
        _make_settings(
            tmp_path / "trusted_proxy",
            auth_disabled_in_tests=False,
            admin_password_hash=pw_hash,
            trusted_proxy_cidrs="127.0.0.1/32,10.0.0.0/8",
        )
    )
    with TestClient(app_proxy, client=("127.0.0.1", 50000)) as client:
        for i in range(10):
            # Attacker rotates spoofed IP; trusted proxy appends real client 203.0.113.10
            r = client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "wrong"},
                headers={"X-Forwarded-For": f"198.51.100.{i + 1}, 203.0.113.10, 10.1.2.3"},
            )
            assert r.status_code == 401
        # Real client 203.0.113.10 is rate-limited
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "wrong"},
                headers={"X-Forwarded-For": "198.51.100.250, 203.0.113.10"},
            ).status_code
            == 429
        )
        # Separate real client 203.0.113.11 behind the same proxy is NOT locked out
        assert (
            client.post(
                "/api/v1/auth/login",
                json={"username": "admin", "password": "ValidPass!2026"},
                headers={"X-Forwarded-For": "203.0.113.11"},
            ).status_code
            == 200
        )

    # (c) Oversized username/password rejected (422) BEFORE Argon2id hashing
    argon_calls: list[str] = []
    monkeypatch.setattr(
        auth_router,
        "verify_password",
        lambda _h, pw: argon_calls.append(pw) or False,
    )
    with TestClient(app_proxy, client=("127.0.0.1", 50001)) as client:
        r_user = client.post(
            "/api/v1/auth/login",
            json={"username": "u" * 129, "password": "ok"},
            headers={"X-Forwarded-For": "203.0.113.50"},
        )
        r_pass = client.post(
            "/api/v1/auth/login",
            json={"username": "admin", "password": "p" * 1025},
            headers={"X-Forwarded-For": "203.0.113.50"},
        )
        assert r_user.status_code == 422
        assert r_pass.status_code == 422
        assert argon_calls == []


@pytest.mark.asyncio
async def test_global_http_body_limit_rejects_content_length_and_chunked_streams(
    tmp_path: Path,
) -> None:
    app = create_app(_make_settings(tmp_path, max_http_body_bytes=2048))

    # (a) Content-Length fast-path rejection -> 413 with security + request-id headers
    with TestClient(app) as client:
        oversized = b'{"x":"' + (b"a" * 3000) + b'"}'
        resp = client.post(
            "/api/v1/auth/login",
            content=oversized,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413
        assert resp.headers.get("x-request-id")
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.json()["max_bytes"] == 2048

    # (b) Chunked stream (NO Content-Length header) -> 413 before JSON parsing
    chunks = [b'{"username":"admin","password":"' + b"a" * 1100, b"b" * 1200 + b'"}']
    chunk_iter = iter(chunks)
    sent_messages: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        try:
            data = next(chunk_iter)
            return {"type": "http.request", "body": data, "more_body": True}
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message: dict[str, Any]) -> None:
        sent_messages.append(message)

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/v1/auth/login",
        "raw_path": b"/api/v1/auth/login",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"transfer-encoding", b"chunked"),
        ],
        "client": ("127.0.0.1", 55555),
        "server": ("testserver", 80),
    }
    await app(scope, _receive, _send)
    starts = [m for m in sent_messages if m.get("type") == "http.response.start"]
    assert starts and starts[0]["status"] == 413


# ---------------------------------------------------------------------------
# 3. P1 — VideoGen Polling Lease Heartbeat, Timeout Cancel & CAS Default Cap
# ---------------------------------------------------------------------------


class _StubPollAdapter:
    def __init__(self, poll_fn: Any) -> None:
        self.config = VideoProviderConfig(
            id="wavespeed",
            name="WaveSpeed Stub",
            adapter_module="persiancraft.providers.video_gen.providers.wavespeed",
            adapter_class="WaveSpeedAdapter",
            base_url="https://api.wavespeed.ai",
            api_key_env="WAVESPEED_API_KEY",
            poll_cap_s=0.05,
        )
        self._poll_fn = poll_fn
        self.cancel_calls: list[str] = []

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        return await self._poll_fn(job)

    async def cancel_job(self, job: SubmittedJob) -> bool:
        self.cancel_calls.append(job.remote_job_id)
        return True


@pytest.mark.asyncio
async def test_videogen_poll_aborts_on_lost_lease_and_cancels_on_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path))
    job = SubmittedJob(
        provider_id="wavespeed",
        model_id="wan2.2-i2v-480p",
        remote_job_id="rem_lease_1",
    )
    try:
        # (a) Lost lease aborts polling immediately via refresh_reserved_heartbeat
        async def _running(j: SubmittedJob) -> PollResult:
            await asyncio.sleep(0.015)
            return PollResult(status="running", remote_job_id=j.remote_job_id)

        adapter_lease = _StubPollAdapter(_running)
        hb_calls: list[str] = []
        monkeypatch.setattr(
            container.ledger,
            "refresh_reserved_heartbeat",
            lambda res_id, **_kw: hb_calls.append(res_id) or False,
        )
        with pytest.raises(RuntimeError, match="heartbeat lease lost"):
            await _poll_until_terminal(
                adapter_lease,  # type: ignore[arg-type]
                job,
                container=container,
                reservation_id="res_lost_01",
                poll_timeout_s=5.0,
                poll_base_s=0.01,
                heartbeat_interval_s=0.005,
            )
        assert hb_calls == ["res_lost_01"]

        # (b) poll_timeout_s expiry paths call _cancel_best_effort() before TimeoutError
        monkeypatch.setattr(
            container.ledger,
            "refresh_reserved_heartbeat",
            lambda _res_id, **_kw: True,
        )
        # Path 1: already expired pre-poll (poll_timeout_s <= 0)
        adapter_p1 = _StubPollAdapter(_running)
        with pytest.raises(TimeoutError):
            await _poll_until_terminal(
                adapter_p1,  # type: ignore[arg-type]
                job,
                container=container,
                reservation_id="res_t1",
                poll_timeout_s=0.0,
                poll_base_s=0.01,
                heartbeat_interval_s=10.0,
            )
        assert adapter_p1.cancel_calls == ["rem_lease_1"]

        # Path 2: transient poll error after deadline
        async def _slow_transient(_j: SubmittedJob) -> PollResult:
            await asyncio.sleep(0.05)
            raise TimeoutError("poll hung")

        adapter_p2 = _StubPollAdapter(_slow_transient)
        with pytest.raises(TimeoutError):
            await _poll_until_terminal(
                adapter_p2,  # type: ignore[arg-type]
                job,
                container=container,
                reservation_id="res_t2",
                poll_timeout_s=0.02,
                poll_base_s=0.01,
                heartbeat_interval_s=10.0,
            )
        assert adapter_p2.cancel_calls == ["rem_lease_1"]

        # Path 3: poll returns running right after deadline
        async def _slow_running(j: SubmittedJob) -> PollResult:
            await asyncio.sleep(0.04)
            return PollResult(status="running", remote_job_id=j.remote_job_id)

        adapter_p3 = _StubPollAdapter(_slow_running)
        with pytest.raises(TimeoutError):
            await _poll_until_terminal(
                adapter_p3,  # type: ignore[arg-type]
                job,
                container=container,
                reservation_id="res_t3",
                poll_timeout_s=0.02,
                poll_base_s=0.01,
                heartbeat_interval_s=10.0,
            )
        assert adapter_p3.cancel_calls == ["rem_lease_1"]
    finally:
        await container.aclose()


@pytest.mark.asyncio
async def test_video_cas_gc_default_2gib_and_maintenance_passes_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sig = inspect.signature(VideoContentAddressableStore.gc_lru_ttl)
    assert sig.parameters["max_total_bytes"].default == 2 * 1024 * 1024 * 1024

    container = build_container(_make_settings(tmp_path, video_cas_max_total_bytes=123_456_789))
    try:
        vcas = container.video_cas
        recorded: list[int | None] = []
        monkeypatch.setattr(
            vcas,
            "gc_lru_ttl",
            lambda *, max_age_days=14, max_total_bytes=None: recorded.append(max_total_bytes) or 0,
        )
        await _run_maintenance_tick(container)
        assert recorded == [123_456_789]
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 4. P1 — Audio CAS Locking, WAL Truncation & Read-Only Ledger Paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_audio_cas_lock_modes_readonly_ledger_and_shutdown_wal_truncate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        # (a) Audio CAS lock modes: put_atomic & set_pinned -> LOCK_EX; has & get_entry -> LOCK_SH
        lock_modes: list[bool] = []
        orig_lock = container.cas._cas_lock

        def _spy_lock(*, exclusive: bool):
            lock_modes.append(exclusive)
            return orig_lock(exclusive=exclusive)

        monkeypatch.setattr(container.cas, "_cas_lock", _spy_lock)
        key = "a" * 32
        container.cas.put_atomic(key, b"fake-audio-payload", {"words": []}, {}, ext="mp3")
        assert lock_modes[-1] is True
        assert container.cas.has(key) is True
        assert lock_modes[-1] is False
        assert container.cas.get_entry(key) is not None
        assert lock_modes[-1] is False
        assert container.cas.set_pinned(key, False) is True
        assert lock_modes[-1] is True

        # (b) Read-only ledger calls do NOT invoke _maybe_reconcile_stale()
        reconcile_calls = 0

        def _count_reconcile() -> int:
            nonlocal reconcile_calls
            reconcile_calls += 1
            return 0

        monkeypatch.setattr(container.ledger, "_maybe_reconcile_stale", _count_reconcile)
        assert container.ledger.daily_spent_or_reserved() == 0
        assert container.ledger.project_spent_or_reserved("p_any") == 0
        assert reconcile_calls == 0

        # /api/v1/credits/summary also stays strictly read-only
        app = create_app(_make_settings(tmp_path / "ro_api"))
        with TestClient(app) as client:
            api_reconcile_calls: list[int] = []
            monkeypatch.setattr(
                app.state.container.ledger,
                "_maybe_reconcile_stale",
                lambda: api_reconcile_calls.append(1) or 0,
            )
            r = client.get("/api/v1/credits/summary")
            assert r.status_code == 200
            assert api_reconcile_calls == []

        # (c) _maybe_reconcile_stale advances _last_reconcile_mono ONLY after success
        ledger = container.ledger
        monkeypatch.undo()
        ledger._last_reconcile_mono = -1e9
        attempts = 0
        orig_reconcile_stale = ledger.reconcile_stale_reservations

        def _fail_once(*args: Any, **kwargs: Any) -> int:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            return orig_reconcile_stale(*args, **kwargs)

        monkeypatch.setattr(ledger, "reconcile_stale_reservations", _fail_once)
        with pytest.raises(sqlite3.OperationalError):
            ledger._maybe_reconcile_stale()
        assert ledger._last_reconcile_mono == -1e9
        assert ledger._maybe_reconcile_stale() == 0
        assert attempts == 2
        assert ledger._last_reconcile_mono > 0.0

        # (d) container.aclose() AND close_sync() run wal_checkpoint("TRUNCATE") before close_all
        wal_events: list[str] = []
        monkeypatch.setattr(
            container.db,
            "wal_checkpoint",
            lambda mode="PASSIVE": wal_events.append(mode) or (0, 0, 0),
        )
        await container.aclose()
        assert wal_events == ["TRUNCATE"]

        sync_container = build_container(_make_settings(tmp_path / "sync_close"))
        sync_wal: list[str] = []
        monkeypatch.setattr(
            sync_container.db,
            "wal_checkpoint",
            lambda mode="PASSIVE": sync_wal.append(mode) or (0, 0, 0),
        )
        sync_container.close_sync()
        assert sync_wal == ["TRUNCATE"]
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 5. P1 — Linter R12 Per-Block Parity & Beat Ordering
# ---------------------------------------------------------------------------


def test_linter_r12_per_block_parity_and_beat_index_ordering() -> None:
    linter = ProjectLinter()

    # (a) Longform total < 25,000, but Hook Block 0 (4 hook beats * ~700 chars > 2,500) -> R12 ERROR
    long_beats = [
        *[
            BeatSpec(
                id=f"h{i}",
                index=i,
                is_hook=True,
                display_text="مقدمه",
                # ~690 chars * 4 beats in block[0] = ~2763 > 2500
                tts_text=("سلامت " * 115).strip(),
                target_duration_ms=2200,
            )
            for i in range(4)
        ],
        BeatSpec(
            id="b4",
            index=4,
            display_text="نتیجه",
            tts_text="نتیجه‌گیری کوتاه و شفاف.",
            target_duration_ms=2600,
        ),
    ]
    lf_spec = _make_clean_spec(beats=long_beats, format_profile="longform")
    budgets = compute_tts_block_char_budgets(lf_spec)
    assert any(label == "block[0]" and chars > 2500 for label, chars in budgets)
    lf_report = linter.lint(lf_spec)
    r12_issues = [i for i in lf_report.issues if i.rule_id == "R12_CHAR_BUDGET_CAP"]
    assert any(i.beat_id == "block[0]" and i.severity == "ERROR" for i in r12_issues)

    # (b) hook_variants exceeding per-block cap (4 beats * ~690 chars > 2500) triggers R12 ERROR
    huge_variant = [
        BeatSpec(
            id=f"hv{i}",
            index=i,
            is_hook=True,
            display_text="هوک جایگزین",
            tts_text=("توضیح " * 115).strip(),
            target_duration_ms=2200,
        )
        for i in range(4)
    ]
    hv_spec = _make_clean_spec(hook_variants=[huge_variant])
    hv_report = linter.lint(hv_spec)
    assert any(
        i.rule_id == "R12_CHAR_BUDGET_CAP"
        and i.severity == "ERROR"
        and i.beat_id == "hook_variant[0]"
        for i in hv_report.issues
    )

    # (c) Out-of-order beats sorted by beat.index before R01 hook check
    unsorted_beats = [
        BeatSpec(
            id="body_first_in_list",
            index=1,
            is_hook=False,
            display_text="بدنه اصلی",
            tts_text="توضیح کامل بدنه اصلی ویدیو.",
            target_duration_ms=4800,  # > 3000ms hook cap, but index=1 is NOT the hook
        ),
        BeatSpec(
            id="real_hook_index_0",
            index=0,
            is_hook=False,
            display_text="هوک اصلی",
            tts_text="هوک کوتاه و سریع.",
            target_duration_ms=2200,
        ),
    ]
    ordered_report = linter.lint(_make_clean_spec(beats=unsorted_beats))
    assert not any(i.rule_id == "R01_HOOK_DURATION" for i in ordered_report.issues)

    unsorted_slow_hook = [
        BeatSpec(
            id="body_first",
            index=1,
            is_hook=False,
            display_text="بدنه",
            tts_text="بدنه کوتاه.",
            target_duration_ms=2200,
        ),
        BeatSpec(
            id="slow_hook_index_0",
            index=0,
            is_hook=False,
            display_text="هوک کند",
            tts_text="این هوک خیلی طولانی است.",
            target_duration_ms=4200,
        ),
    ]
    slow_hook_report = linter.lint(_make_clean_spec(beats=unsorted_slow_hook))
    assert any(
        i.rule_id == "R01_HOOK_DURATION" and i.beat_id == "slow_hook_index_0"
        for i in slow_hook_report.issues
    )


# ---------------------------------------------------------------------------
# 6. P1 — Live Server Resource Governance Hardening
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_governor_psi_cgroup_flock_and_cdp_ffmpeg_profile_cap(tmp_path: Path) -> None:
    # Synthetic /proc/pressure + cgroup v2 hierarchy
    pressure_dir = tmp_path / "pressure"
    pressure_dir.mkdir()
    (pressure_dir / "cpu").write_text("some avg10=12.50 avg60=5.00 avg300=1.00 total=100\n")
    (pressure_dir / "memory").write_text("some avg10=8.25 avg60=2.00 avg300=1.00 total=50\n")
    (pressure_dir / "io").write_text("some avg10=3.75 avg60=1.00 avg300=0.50 total=10\n")

    cg_root = tmp_path / "cgroup"
    cg_leaf = cg_root / "system.slice" / "persiancraft.service"
    cg_leaf.mkdir(parents=True)
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/system.slice/persiancraft.service\n")
    (cg_leaf / "memory.max").write_text(str(2048 * 1024 * 1024))
    (cg_leaf / "memory.high").write_text(str(1536 * 1024 * 1024))
    (cg_leaf / "memory.current").write_text(str(512 * 1024 * 1024))
    (cg_leaf / "memory.swap.current").write_text(str(64 * 1024 * 1024))
    (cg_leaf / "memory.events").write_text("low 0\nhigh 3\nmax 0\noom 0\noom_kill 2\n")

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 4194304 kB\nMemAvailable: 2097152 kB\n")

    snap = probe_resources(
        tmp_path,
        meminfo_path=meminfo,
        proc_cgroup_path=proc_cg,
        cgroup_root=cg_root,
        pressure_dir=pressure_dir,
    )
    assert snap.cpu_count >= 1
    assert snap.load_1m is not None and snap.load_5m is not None
    assert snap.psi_cpu_some_avg10 == 12.5
    assert snap.psi_memory_some_avg10 == 8.25
    assert snap.psi_io_some_avg10 == 3.75
    assert snap.cgroup_memory_high_mib == 1536.0
    assert snap.cgroup_memory_current_mib == 512.0
    assert snap.cgroup_swap_current_mib == 64.0
    assert snap.cgroup_oom_kill_count == 2

    # Cross-process fcntl.flock acquired during acquire_heavy_lock & released on exit
    settings = _make_settings(tmp_path, runtime_profile="4gb_safe", max_psi_memory_avg10=10.0)
    db = Database(settings.resolved_db_path())
    gov = ResourceGovernor(settings, db, snapshot_provider=lambda _p: snap)
    lock_file = settings.resolved_data_dir() / ".heavy_stage.lock"
    async with gov.acquire_heavy_lock("render"):
        assert lock_file.is_file()
        probe_fd = os.open(str(lock_file), os.O_RDWR)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)
    # Released cleanly after exiting context manager
    probe_fd2 = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(probe_fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Cancelling while another process/fd holds flock must NOT leak a locked fd
        waiter = asyncio.create_task(gov.acquire_heavy_lock("render_wait").__aenter__())
        await asyncio.sleep(0.08)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        fcntl.flock(probe_fd2, fcntl.LOCK_UN)
    finally:
        os.close(probe_fd2)

    # Immediately re-acquirable after cancelled waiter exits (no leaked flock fd)
    await asyncio.sleep(0.08)
    probe_fd3 = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(probe_fd3, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe_fd3, fcntl.LOCK_UN)
    finally:
        os.close(probe_fd3)

    # High PSI memory blocks acquire_heavy_lock
    high_psi_snap = ResourceSnapshot(
        total_ram_mib=4096.0,
        free_ram_mib=2048.0,
        free_ram_gib=2.0,
        total_disk_gib=20.0,
        free_disk_gib=10.0,
        probed_path=str(tmp_path),
        captured_at=datetime.now(UTC).isoformat(),
        psi_memory_some_avg10=25.5,
    )
    gov_psi = ResourceGovernor(settings, db, snapshot_provider=lambda _p: high_psi_snap)
    with pytest.raises(InsufficientResourcesError, match="PSI memory"):
        async with gov_psi.acquire_heavy_lock("render"):
            pass
    db.close_all()

    # cdp_ffmpeg caps x264_threads via RUNTIME_PROFILE_LIMITS
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    (cfg_dir / "runtime_profiles.json").write_text(
        '{"profiles":{"4gb_safe":{"x264_threads":8,"x264_rc_lookahead":20}}}',
        encoding="utf-8",
    )
    backend = Chrome158CdpFfmpegBackend(
        _make_settings(tmp_path, config_dir=cfg_dir, runtime_profile="4gb_safe")
    )
    assert backend._load_profile("4gb_safe")["x264_threads"] == 2


def test_health_ready_ram_psi_mounts_and_system_resources_profile_limits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(
        _make_settings(
            tmp_path,
            runtime_profile="4gb_safe",
            min_free_ram_mib=512,
            max_psi_memory_avg10=15.0,
        )
    )
    with TestClient(app) as client:
        app.state.container.binary_locator = lambda name: f"/usr/bin/{name}"

        # /system/resources exposes profile_limits
        res = client.get("/api/v1/system/resources")
        assert res.status_code == 200
        res_body = res.json()
        assert res_body["profile_limits"]["profile"] == "4gb_safe"
        assert res_body["profile_limits"]["ffmpeg_threads"] == 2
        assert res_body["profile_limits"]["max_psi_memory_avg10"] == 15.0

        # Low RAM -> /health/ready returns 503
        low_ram = ResourceSnapshot(
            total_ram_mib=4096.0,
            free_ram_mib=200.0,
            free_ram_gib=0.1953,
            total_disk_gib=20.0,
            free_disk_gib=10.0,
            probed_path=str(tmp_path),
            captured_at=datetime.now(UTC).isoformat(),
            psi_memory_some_avg10=1.0,
        )
        monkeypatch.setattr(health_router, "probe_resources", lambda _p: low_ram)
        r_ram = client.get("/api/v1/health/ready")
        assert r_ram.status_code == 503
        assert r_ram.json()["checks"]["memory"]["ok"] is False

        # High PSI memory -> /health/ready returns 503
        high_psi = ResourceSnapshot(
            total_ram_mib=4096.0,
            free_ram_mib=2048.0,
            free_ram_gib=2.0,
            total_disk_gib=20.0,
            free_disk_gib=10.0,
            probed_path=str(tmp_path),
            captured_at=datetime.now(UTC).isoformat(),
            psi_memory_some_avg10=22.4,
        )
        monkeypatch.setattr(health_router, "probe_resources", lambda _p: high_psi)
        r_psi = client.get("/api/v1/health/ready")
        assert r_psi.status_code == 503
        assert r_psi.json()["checks"]["psi_memory"]["ok"] is False


def test_systemd_units_default_to_4gb_safe_ceilings_and_document_6gb_dropin() -> None:
    api_unit = (REPO_ROOT / "deploy" / "persiancraft-api.service").read_text(encoding="utf-8")
    render_unit = (REPO_ROOT / "deploy" / "persiancraft-render@.service").read_text(
        encoding="utf-8"
    )

    assert "Environment=PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe" in api_unit
    assert "MemoryHigh=700M" in api_unit
    assert "MemoryMax=950M" in api_unit
    assert "6gb_studio" in api_unit and "systemctl edit persiancraft-api.service" in api_unit

    assert "Environment=PERSIANCRAFT_RUNTIME_PROFILE=4gb_safe" in render_unit
    assert "MemoryHigh=1.9G" in render_unit
    assert "MemoryMax=2.3G" in render_unit
    assert "6gb_studio" in render_unit
    assert "systemctl edit persiancraft-render@.service" in render_unit
