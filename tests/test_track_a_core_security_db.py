"""Track A (Domains 1 & 2) acceptance tests: Core Security, Settings, Container, Systemd,
SQLite WAL, WAI CreditLedger, POSIX CAS, Domain Schema, and Migration 0003.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import fcntl
import json
import os
import socket
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from persiancraft.core import security as security_mod
from persiancraft.core.cas import ContentAddressableStore
from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.db import SCHEMA_VERSION, Database, discover_paired_migrations
from persiancraft.core.domain import (
    BeatSpec,
    PluginKind,
    PluginManifest,
    WordTiming,
)
from persiancraft.core.ledger import (
    VIDEO_GEN_INTENT_STAGE,
    CreditLedger,
)
from persiancraft.core.security import (
    SecurityViolationError,
    clear_revoked_tokens,
    clear_runtime_secrets,
    is_token_revoked,
    redact_secrets,
    redact_value,
    resolve_and_pin_external_url,
    revoke_session_token,
    sanitize_exception_message,
    set_revocation_store,
    shutdown_dns_executor,
    sign_session_token,
    ssrf_safe_fetch,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.video_gen.resilience import VideoGenBulkheads

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
MIGRATIONS_DIR = REPO_ROOT / "migrations"


def _parse_unit_sections(unit_path: Path) -> dict[str, dict[str, list[str]]]:
    sections: dict[str, dict[str, list[str]]] = {}
    current: str | None = None
    lines = unit_path.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        while line.endswith("\\") and idx < len(lines):
            line = line[:-1].rstrip() + " " + lines[idx].strip()
            idx += 1
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections.setdefault(current, {})
            continue
        if current is not None and "=" in line:
            k, v = line.split("=", 1)
            sections[current].setdefault(k.strip(), []).append(v.strip())
    return sections


def _isolated_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        auth_disabled_in_tests=True,
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
        **overrides,
    )


# ----------------------------------------------------------------------
# Domain 1.1 — SSRF Dual-Stack IPv4-First Fallback, Port Block, Timeout & DNS Single-Flight
# ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_ssrf_dual_stack_ipv4_fallback_and_port_block() -> None:
    # 1. Default allowed_ports={443} blocks non-443 ports like 8443
    with pytest.raises(SecurityViolationError, match="Port 8443"):
        await ssrf_safe_fetch(
            "https://api.example.com:8443/v1/data",
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b"ok")),
        )

    # 2. resolve_and_pin_external_url orders IPv4 first then IPv6 in pinned_candidates
    pinned = resolve_and_pin_external_url(
        "https://dual.example.com/clip.mp4",
        resolver=lambda _h: [
            "2606:2800:220:1:248:1893:25c8:1946",
            "93.184.216.34",
            "93.184.216.35",
        ],
    )
    assert pinned["pinned_ip"] == "93.184.216.34"
    assert pinned["pinned_url"] == "https://93.184.216.34/clip.mp4"
    assert [c["pinned_ip"] for c in pinned["pinned_candidates"]] == [
        "93.184.216.34",
        "93.184.216.35",
        "[2606:2800:220:1:248:1893:25c8:1946]",
    ]

    # 3. IPv4-first connect fails with ConnectError/OSError -> falls back to IPv6 with Host + SNI
    attempted: list[tuple[str, str, Any]] = []

    def _fallback_handler(request: httpx.Request) -> httpx.Response:
        attempted.append(
            (
                str(request.url),
                request.headers.get("host", ""),
                request.extensions.get("sni_hostname"),
            )
        )
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectError("v4 unreachable", request=request)
        if request.url.host == "93.184.216.35":
            raise OSError("network unreachable")
        return httpx.Response(200, content=b"ipv6-ok")

    res = await ssrf_safe_fetch(
        "https://dual.example.com/clip.mp4",
        resolver=lambda _h: [
            "2606:2800:220:1:248:1893:25c8:1946",
            "93.184.216.34",
            "93.184.216.35",
        ],
        transport=httpx.MockTransport(_fallback_handler),
    )
    assert res["status_code"] == 200
    assert res["content"] == b"ipv6-ok"
    assert res["pinned_ip"] == "[2606:2800:220:1:248:1893:25c8:1946]"
    assert [u for u, _, _ in attempted] == [
        "https://93.184.216.34/clip.mp4",
        "https://93.184.216.35/clip.mp4",
        "https://[2606:2800:220:1:248:1893:25c8:1946]/clip.mp4",
    ]
    assert all(
        host == "dual.example.com" and sni == "dual.example.com" for _, host, sni in attempted
    )

    # 4. NEVER fall back after response headers are received (error mid-stream must surface)
    stream_attempts = 0

    class _MidStreamFail(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            yield b"partial"
            raise OSError("connection reset mid-body")

    def _mid_fail_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal stream_attempts
        stream_attempts += 1
        return httpx.Response(200, stream=_MidStreamFail())

    with pytest.raises(OSError, match="connection reset mid-body"):
        await ssrf_safe_fetch(
            "https://dual.example.com/stream",
            resolver=lambda _h: ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"],
            transport=httpx.MockTransport(_mid_fail_handler),
        )
    assert stream_attempts == 1


@pytest.mark.asyncio
async def test_ssrf_total_timeout_bounds_dns_connect_and_stream() -> None:
    class _SlowDripStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> Any:
            for _ in range(20):
                await asyncio.sleep(0.03)
                yield b"x"

    def _slow_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=_SlowDripStream())

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        await ssrf_safe_fetch(
            "https://drip.example.com/slow",
            timeout=0.08,
            resolver=lambda _h: ["93.184.216.34"],
            transport=httpx.MockTransport(_slow_handler),
        )
    assert (time.monotonic() - t0) < 0.4


@pytest.mark.asyncio
async def test_dns_single_flight_no_starvation(monkeypatch: pytest.MonkeyPatch) -> None:
    shutdown_dns_executor(wait=True)
    assert security_mod._DNS_EXECUTOR_MAX_WORKERS == 8

    slow_entered = threading.Event()
    release_slow = threading.Event()
    calls_by_host: dict[str, int] = {}
    calls_lock = threading.Lock()

    def _fake_getaddrinfo(
        host: str, port: int, *args: Any, **kwargs: Any
    ) -> list[tuple[Any, ...]]:
        with calls_lock:
            calls_by_host[host] = calls_by_host.get(host, 0) + 1
        if host == "slow.example.com":
            slow_entered.set()
            release_slow.wait(timeout=3.0)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.35", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, content=b"ok"))

    try:
        # Fire 12 concurrent requests to slow.example.com (exceeds max_workers=8!)
        slow_tasks = [
            asyncio.create_task(
                ssrf_safe_fetch("https://slow.example.com/a", timeout=5.0, transport=transport)
            )
            for _ in range(12)
        ]
        # Wait until the single-flight leader is inside getaddrinfo
        await asyncio.to_thread(slow_entered.wait, 2.0)
        assert slow_entered.is_set()

        # While all 12 slow requests are blocked, a request to fast.example.com MUST NOT starve!
        t0 = time.monotonic()
        fast_res = await ssrf_safe_fetch(
            "https://fast.example.com/b", timeout=1.0, transport=transport
        )
        assert fast_res["status_code"] == 200
        assert (time.monotonic() - t0) < 0.5

        release_slow.set()
        slow_results = await asyncio.gather(*slow_tasks)
        assert all(r["status_code"] == 200 for r in slow_results)
        # Single-flight: only ONE getaddrinfo call for all 12 concurrent slow requests!
        assert calls_by_host["slow.example.com"] == 1
        assert calls_by_host["fast.example.com"] == 1

        # Subsequent call hits short-TTL cache (still 1 call)
        cached_res = await ssrf_safe_fetch(
            "https://fast.example.com/c", timeout=1.0, transport=transport
        )
        assert cached_res["status_code"] == 200
        assert calls_by_host["fast.example.com"] == 1

        # Custom resolver ALWAYS bypasses cache
        custom_calls = 0

        def _custom_res(_host: str) -> list[str]:
            nonlocal custom_calls
            custom_calls += 1
            return ["93.184.216.36"]

        r1 = await ssrf_safe_fetch(
            "https://fast.example.com/d", resolver=_custom_res, transport=transport
        )
        r2 = await ssrf_safe_fetch(
            "https://fast.example.com/e", resolver=_custom_res, transport=transport
        )
        assert r1["pinned_ip"] == "93.184.216.36"
        assert r2["pinned_ip"] == "93.184.216.36"
        assert custom_calls == 2
    finally:
        release_slow.set()
        shutdown_dns_executor(wait=True)


# ----------------------------------------------------------------------
# Domain 1.2 — Redaction (BaseExceptionGroup, set/frozenset, httpx.Request, 5 video keys)
#              & HMAC-Verified Full-Exp Revocation + DB Expiry Cache
# ----------------------------------------------------------------------
def test_redaction_exception_group_set_and_videogen_keys() -> None:
    clear_runtime_secrets()
    try:
        # 1. Nested BaseExceptionGroup traversal
        inner_err = RuntimeError("jenca_api_key=jenca_secret_111 wavespeed_api_key=ws_secret_222")
        nested_eg = ExceptionGroup(
            "inner-group",
            [
                inner_err,
                ValueError("higgsfield_api_key=hf_secret_333 runpod_comfy_api_key=rp_secret_444"),
            ],
        )
        outer_eg = BaseExceptionGroup(
            "outer-group", [nested_eg, KeyError("fal_api_key=fal_sec_555")]
        )
        sanitized_eg = sanitize_exception_message(outer_eg)
        for leaked in (
            "jenca_secret_111",
            "ws_secret_222",
            "hf_secret_333",
            "rp_secret_444",
            "fal_sec_555",
        ):
            assert leaked not in sanitized_eg
        assert "[REDACTED]" in sanitized_eg
        assert "RuntimeError" in sanitized_eg
        assert "ValueError" in sanitized_eg

        # 2. set and frozenset scrubbing
        redacted_set = redact_value({"Bearer mySecretTok999", "safe_item"})
        assert isinstance(redacted_set, set)
        assert "Bearer [REDACTED]" in redacted_set
        assert "safe_item" in redacted_set
        assert all("mySecretTok999" not in x for x in redacted_set)

        redacted_fset = redact_value(frozenset({"x-jenca-key: jenca_abc99", "ok"}))
        assert isinstance(redacted_fset, frozenset)
        assert all("jenca_abc99" not in x for x in redacted_fset)

        # 3. httpx.Request scrubbing
        req = httpx.Request(
            "POST",
            "https://api.wavespeed.ai/v3/gen?wavespeed_api_key=ws_q_secret&jenca_api_key=jk_q",
            headers={
                "Authorization": "Key hf_id:hf_secret_val",
                "X-Wavespeed-Key": "ws_hdr_secret",
                "Content-Type": "application/json",
            },
        )
        redacted_req = redact_value(req)
        assert isinstance(redacted_req, str)
        assert "POST" in redacted_req
        assert "api.wavespeed.ai" in redacted_req
        for secret in ("ws_q_secret", "jk_q", "hf_id:hf_secret_val", "ws_hdr_secret"):
            assert secret not in redacted_req

        # 4. All 5 video-gen keys in dict keys and free text
        payload = {
            "jenca_api_key": "sec_j",
            "fal_api_key": "sec_f",
            "wavespeed_api_key": "sec_w",
            "higgsfield_api_key": "sec_h",
            "runpod_comfy_api_key": "sec_rc",
            "runpod_api_key": "sec_r",
            "FAL_KEY": "sec_fk",
            "provider_label": "hello",
        }
        redacted_dict = redact_value(payload)
        for k in (
            "jenca_api_key",
            "fal_api_key",
            "wavespeed_api_key",
            "higgsfield_api_key",
            "runpod_comfy_api_key",
            "runpod_api_key",
            "FAL_KEY",
        ):
            assert redacted_dict[k] == "[REDACTED]"
        assert redacted_dict["provider_label"] == "hello"

        text_sample = (
            "x-jenca-key: j1 x-wavespeed-key: w1 x-fal-key: f1 "
            "x-higgsfield-key: h1 x-runpod-api-key: r1 runpod_comfy_api_key=rc1"
        )
        redacted_text = redact_secrets(text_sample)
        for tok in ("j1", "w1", "f1", "h1", "r1", "rc1"):
            assert tok not in redacted_text
    finally:
        clear_runtime_secrets()


def test_revocation_full_exp_verified_only_and_db_cache(tmp_path: Path) -> None:
    clear_revoked_tokens()
    db = Database(tmp_path / "data" / "rev_full.db")
    set_revocation_store(db)
    try:
        secret = "verified-revocation-secret-key-32b!!"
        # 7-day token (exceeds 24h _MAX_REVOCATION_TTL_SECONDS)
        seven_days = 7 * 86_400
        tok_verified = sign_session_token("admin", secret, ttl_seconds=seven_days)
        tok_unverified = sign_session_token("admin", secret, ttl_seconds=seven_days)
        nonce_verified = security_mod._extract_token_nonce_and_exp(tok_verified)
        nonce_unverified = security_mod._extract_token_nonce_and_exp(tok_unverified)
        assert nonce_verified is not None and nonce_unverified is not None

        now = time.time()
        # 1. With secret (HMAC-verified): retains full 7-day exp in DB & memory
        revoke_session_token(tok_verified, secret=secret)
        db_exp = db.get_revoked_token_expiry(nonce_verified[0], now)
        assert db_exp is not None
        assert db_exp > now + (6 * 86_400)
        assert security_mod._REVOKED_TOKENS[nonce_verified[0]] == pytest.approx(
            nonce_verified[1], abs=1.0
        )

        # 2. Without secret (unverified): caps at _MAX_REVOCATION_TTL_SECONDS (24h)
        revoke_session_token(tok_unverified)
        db_exp_unv = db.get_revoked_token_expiry(nonce_unverified[0], now)
        assert db_exp_unv is not None
        assert db_exp_unv <= now + security_mod._MAX_REVOCATION_TTL_SECONDS + 5.0

        # 3. After simulated restart, is_token_revoked() caches persisted 7-day DB expiry (not 24h)
        clear_revoked_tokens()
        assert is_token_revoked(tok_verified) is True
        cached_exp = security_mod._REVOKED_TOKENS[nonce_verified[0]]
        assert cached_exp > now + (6 * 86_400)

        # 4. clear_revocation_store_if_matches only clears matching store
        other_db = Database(tmp_path / "data" / "other.db")
        try:
            security_mod.clear_revocation_store_if_matches(other_db)
            assert security_mod._REVOCATION_STORE is db
            security_mod.clear_revocation_store_if_matches(db)
            assert security_mod._REVOCATION_STORE is None
        finally:
            other_db.close_all()
    finally:
        clear_revoked_tokens()
        set_revocation_store(None)
        db.close_all()


# ----------------------------------------------------------------------
# Domain 1.3 — Settings Precedence ($CREDENTIALS_DIRECTORY > init > env > .env)
# ----------------------------------------------------------------------
def test_settings_cred_precedence_and_dotenv_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in (
        "CREDENTIALS_DIRECTORY",
        "FAL_KEY",
        "PERSIANCRAFT_FAL_API_KEY",
        "WAVESPEED_API_KEY",
        "PERSIANCRAFT_WAVESPEED_API_KEY",
        "HIGGSFIELD_API_KEY",
        "PERSIANCRAFT_HIGGSFIELD_API_KEY",
        "RUNPOD_API_KEY",
        "PERSIANCRAFT_RUNPOD_COMFY_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    # 1. .env populates all 4 active cloud video providers without os.environ
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "FAL_KEY=dotenv_fal",
                "WAVESPEED_API_KEY=dotenv_ws",
                "HIGGSFIELD_API_KEY=dotenv_hf",
                "RUNPOD_API_KEY=dotenv_rp",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    cfg_dotenv = Settings(_env_file=dotenv_path, env="test")  # type: ignore[call-arg]
    assert cfg_dotenv.get_provider_api_key("jenca") is None
    assert cfg_dotenv.get_provider_api_key("fal") == "dotenv_fal"
    assert cfg_dotenv.get_provider_api_key("wavespeed") == "dotenv_ws"
    assert cfg_dotenv.get_provider_api_key("higgsfield") == "dotenv_hf"
    assert cfg_dotenv.get_provider_api_key("runpod_comfy") == "dotenv_rp"

    # 2. Env beats .env (and PERSIANCRAFT_* beats native env)
    monkeypatch.setenv("FAL_KEY", "env_fal_native")
    monkeypatch.setenv("PERSIANCRAFT_WAVESPEED_API_KEY", "env_ws_prefixed")
    monkeypatch.setenv("WAVESPEED_API_KEY", "env_ws_native")
    cfg_env = Settings(_env_file=dotenv_path, env="test")  # type: ignore[call-arg]
    assert cfg_env.get_provider_api_key("fal") == "env_fal_native"
    assert cfg_env.get_provider_api_key("wavespeed") == "env_ws_prefixed"

    # 3. $CREDENTIALS_DIRECTORY beats init kwargs, env, and .env
    cred_dir = tmp_path / "creds"
    cred_dir.mkdir()
    (cred_dir / "fal_api_key").write_text("cred_fal_top\n", encoding="utf-8")
    (cred_dir / "runpod_comfy_api_key").write_text("cred_rp_top\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))
    cfg_cred = Settings(
        _env_file=dotenv_path,  # type: ignore[call-arg]
        env="test",
        fal_api_key=SecretStr("kwarg_fal"),
    )
    assert cfg_cred.get_provider_api_key("fal") == "cred_fal_top"
    assert cfg_cred.get_provider_api_key("runpod_comfy") == "cred_rp_top"

    # 4. get_session_secret() strips whitespace consistently
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
    cfg_padded = _isolated_settings(
        tmp_path,
        session_secret=SecretStr("   trimmed-session-secret-0123456789abcdef   "),
    )
    assert cfg_padded.get_session_secret() == "trimmed-session-secret-0123456789abcdef"


# ----------------------------------------------------------------------
# Domain 1.4 — StudioContainer.aclose() Non-Blocking Drain, Plugin Hooks & Isolation
# ----------------------------------------------------------------------
@pytest.mark.asyncio
async def test_container_aclose_nonblocking_and_clears_revocation(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path)
    container = build_container(cfg)
    assert isinstance(container, StudioContainer)
    assert isinstance(container.video_bulkheads, VideoGenBulkheads)
    assert security_mod._REVOCATION_STORE is container.db

    plugin_closed = False

    class _ClosablePlugin:
        manifest = PluginManifest(
            id="test_closable_plugin",
            kind=PluginKind.EXPORT,
            name="Closable Test Plugin",
        )

        def healthcheck(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            nonlocal plugin_closed
            plugin_closed = True

    class _FailingPlugin:
        manifest = PluginManifest(
            id="test_failing_close_plugin",
            kind=PluginKind.EXPORT,
            name="Failing Close Plugin",
        )

        def healthcheck(self) -> dict[str, Any]:
            return {"ok": True}

        async def aclose(self) -> None:
            raise RuntimeError("plugin close boom")

    container.registry.register(_FailingPlugin(), replace=True)
    container.registry.register(_ClosablePlugin(), replace=True)

    # Submit a slow task to videogen_db_executor and verify event loop keeps ticking during aclose
    worker_started = threading.Event()

    def _slow_db_task() -> None:
        worker_started.set()
        time.sleep(0.15)

    container.videogen_db_executor.submit(_slow_db_task)
    await asyncio.to_thread(worker_started.wait, 2.0)

    # Force http_client.aclose() to fail -> subsequent cleanup MUST STILL execute!
    async def _boom_http_close() -> None:
        raise RuntimeError("http close boom")

    container.http_client.aclose = _boom_http_close  # type: ignore[method-assign]

    ticks = 0

    async def _ticker() -> None:
        nonlocal ticks
        for _ in range(5):
            await asyncio.sleep(0.02)
            ticks += 1

    ticker_task = asyncio.create_task(_ticker())
    await container.aclose()
    await ticker_task

    assert ticks >= 2  # Event loop was NOT blocked while draining videogen_db_executor
    assert plugin_closed is True
    assert container.shutdown_event.is_set() is True
    assert security_mod._REVOCATION_STORE is None
    assert len(container.db._live_holders) == 0


# ----------------------------------------------------------------------
# Domain 1.5 — Hardened Static-User Dual-Unit Systemd Lint
# ----------------------------------------------------------------------
def test_systemd_units_lint() -> None:
    api_unit = DEPLOY_DIR / "persiancraft-api.service"
    render_unit = DEPLOY_DIR / "persiancraft-render@.service"
    old_render_unit = DEPLOY_DIR / "persiancraft-render.service"

    assert api_unit.is_file()
    assert render_unit.is_file()
    assert not old_render_unit.exists()

    api_sections = _parse_unit_sections(api_unit)
    api_svc = api_sections["Service"]
    assert "DynamicUser" not in api_svc
    assert api_svc["User"] == ["persiancraft-api"]
    assert api_svc["Group"] == ["persiancraft-ipc"]
    api_inacc = " ".join(api_svc.get("InaccessiblePaths", []))
    assert "-/opt/persiancraft/.env" in api_inacc
    api_text = api_unit.read_text(encoding="utf-8")
    assert "0700" in api_text and "0750" in api_text and "2770" in api_text
    assert "LoadCredentialEncrypted=" in api_text

    render_sections = _parse_unit_sections(render_unit)
    assert "Install" not in render_sections
    render_svc = render_sections["Service"]
    render_text = render_unit.read_text(encoding="utf-8")
    assert "WantedBy=multi-user.target" not in render_text
    assert "DynamicUser" not in render_svc
    assert render_svc["Type"] == ["oneshot"]
    assert render_svc["User"] == ["persiancraft-render"]
    assert render_svc["Group"] == ["persiancraft-ipc"]
    assert any("%i" in cmd for cmd in render_svc["ExecStart"])
    assert any(
        "/opt/persiancraft/.venv/bin/python -m persiancraft.providers.render.cdp_ffmpeg" in cmd
        and "--bundle /var/lib/persiancraft/queue/%i/bundle.json" in cmd
        and "--output /var/lib/persiancraft/queue/%i/output.mp4" in cmd
        and "--timeout-seconds 855" in cmd
        for cmd in render_svc["ExecStart"]
    )
    assert render_svc["TimeoutStartSec"] == ["900s"]
    assert render_svc["TimeoutStopSec"] == ["45s"]
    assert render_svc["TasksMax"] == ["256"]
    assert render_svc["RestrictAddressFamilies"] == ["AF_UNIX AF_INET AF_INET6 AF_NETLINK"]
    assert "chroot pivot_root unshare setns mount umount2" in render_svc["SystemCallFilter"]


# ----------------------------------------------------------------------
# Domain 2.1 — SQLite autocommit=True, Nested IMMEDIATE-in-DEFERRED Guard & Monotonic updated_at
# ----------------------------------------------------------------------
def test_nested_immediate_inside_deferred_raises_operational_error(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "tx_guard.db")
    try:
        # Opened with Python 3.12+ autocommit=True
        conn = db.connect()
        try:
            assert conn.autocommit is True
        finally:
            conn.close()

        # Nesting IMMEDIATE inside active DEFERRED MUST raise sqlite3.OperationalError
        with (
            db.transaction(immediate=False) as outer,
            pytest.raises(sqlite3.OperationalError, match="DEFERRED"),
            db.transaction(immediate=True),
        ):
            outer.execute("SELECT 1")

        # Nesting IMMEDIATE inside active IMMEDIATE STILL works via SAVEPOINT
        with db.transaction(immediate=True) as outer:
            outer.execute(
                "INSERT INTO system_flags(key, value_json, updated_at) VALUES (?, ?, ?)",
                ("outer_k", '"ok"', "2026-01-01T00:00:00+00:00"),
            )
            with (
                pytest.raises(RuntimeError, match="inner_fail"),
                db.transaction(immediate=True) as inner,
            ):
                inner.execute(
                    "INSERT INTO system_flags(key, value_json, updated_at) VALUES (?, ?, ?)",
                    ("inner_k", '"rollback"', "2026-01-01T00:00:00+00:00"),
                )
                raise RuntimeError("inner_fail")
        assert db.get_flag("outer_k") == "ok"
        assert db.get_flag("inner_k") is None

        # Monotonic updated_at even when live_updated_at is in the future (clock step-back)
        db.upsert_project("p_mono", "Mono", "DRAFT", '{"v": 1}')
        future_ts = (datetime.now(UTC) + timedelta(seconds=60)).isoformat()
        with db.transaction(immediate=True) as c:
            c.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (future_ts, "p_mono"))
        updated = db.update_project_spec_atomic(
            "p_mono",
            lambda row, _now: (row["title"], row["status"], '{"v": 2}', None, None),
            expected_updated_at=future_ts,
        )
        assert updated is not None
        assert updated["updated_at"] > future_ts
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# Domain 2.2 — Thread-Safe Holder RLock Under Concurrent close_all()
# ----------------------------------------------------------------------
def test_close_all_under_concurrent_worker_queries_no_programming_error(tmp_path: Path) -> None:
    db = Database(tmp_path / "data" / "concurrent_close.db")
    db.set_flag("seed", 1)
    stop = threading.Event()
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def _reader_writer(worker_id: int) -> None:
        idx = 0
        while not stop.is_set() and idx < 80:
            try:
                if idx % 3 == 0:
                    db.set_flag(f"k_{worker_id}", idx)
                else:
                    with db.read_connection() as conn:
                        conn.execute(
                            "SELECT value_json FROM system_flags WHERE key = 'seed'"
                        ).fetchone()
            except BaseException as exc:
                with err_lock:
                    errors.append(exc)
                return
            idx += 1

    def _closer() -> None:
        for _ in range(25):
            db.close_all()
            time.sleep(0.002)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            worker_futs = [pool.submit(_reader_writer, i) for i in range(4)]
            close_fut = pool.submit(_closer)
            close_fut.result()
            stop.set()
            for f in worker_futs:
                f.result()
        assert errors == []
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# Domain 2.3 & 2.4 — CreditLedger GLOB, Reserve Guard, Stale TTL, Unknown Reconcile, Heartbeat
# ----------------------------------------------------------------------
def test_spend_category_glob_rejects_underscore_wildcard_and_uppercase_drift(
    tmp_path: Path,
) -> None:
    cfg = _isolated_settings(
        tmp_path,
        video_budget_enabled=True,
        max_credits_per_job=10_000,
        daily_credit_cap=50_000,
        video_max_credits_per_job=50_000,
        video_daily_credit_cap=100_000,
    )
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)
    try:
        # 1. reserve() rejects video_gen: providers (any case/whitespace)
        for bad_prov in ("video_gen:fal", "VIDEO_GEN:fal", " video_gen:jenca "):
            with pytest.raises(ValueError, match="reserve_with_intent"):
                ledger.reserve("p1", "h1", bad_prov, "m1", 10, 10)

        # 2. reserve_with_intent() strips and lowercases provider_id
        res_vg = ledger.reserve_with_intent("p_glob", "h_vg", "  FAL  ", "kling", 1000)
        row_vg = ledger.get_reservation(res_vg)
        assert row_vg is not None and row_vg["provider"] == "video_gen:fal"

        res_vg2 = ledger.reserve_with_intent("p_glob", "h_vg2", "VIDEO_GEN:WaveSpeed ", "wan", 500)
        row_vg2 = ledger.get_reservation(res_vg2)
        assert row_vg2 is not None and row_vg2["provider"] == "video_gen:wavespeed"

        # 3. Insert adversarial provider names that LIKE 'video_gen:%' would falsely match
        now = datetime.now(UTC).isoformat()
        with db.transaction(immediate=True) as conn:
            for idx, prov in enumerate(("videoXgen:fake", "VIDEO_GEN:UPPER")):
                conn.execute(
                    """
                    INSERT INTO credit_ledger(
                        reservation_id, project_id, block_hash, provider, model_id,
                        est_credits, actual_credits, status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
                    """,
                    (f"res_adv_{idx}", "p_glob", f"hb_{idx}", prov, "m", 777, 777, now, now),
                )

        # GLOB 'video_gen:*' counts ONLY exact lowercase literal-underscore video_gen:*
        assert ledger.project_spent_or_reserved("p_glob", spend_category="video_gen") == 1500
        assert ledger.project_spent_or_reserved("p_glob", spend_category="audio_llm") == 1554
    finally:
        db.close_all()


def test_reconcile_stale_honors_video_gen_ttl_less_than_default_ttl(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path, video_budget_enabled=True)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)
    try:
        res_vg = ledger.reserve_with_intent("p_ttl", "h_vg", "fal", "kling", 400)
        res_audio = ledger.reserve("p_ttl", "h_au", "elevenlabs_rest", "eleven_v4", 100, 100)

        age_180 = (datetime.now(UTC) - timedelta(seconds=180)).isoformat()
        with db.transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE credit_ledger SET created_at = ?, updated_at = ? "
                "WHERE reservation_id IN (?, ?)",
                (age_180, age_180, res_vg, res_audio),
            )
            step_payload = json.loads(db.get_job_steps(f"vg:{res_vg}")[0]["payload_json"])
            step_payload["heartbeat_at"] = age_180
            conn.execute(
                "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
                (json.dumps(step_payload), age_180, f"vg:{res_vg}"),
            )

        # ttl_seconds=600 > 180s (audio stays RESERVED); video_gen_stale_ttl_s=60 < 180s (vg reaps)
        reconciled = ledger.reconcile_stale_reservations(
            ttl_seconds=600,
            video_gen_stale_ttl_s=60,
        )
        assert reconciled == 1
        assert ledger.get_reservation(res_vg)["status"] == "UNKNOWN_OUTCOME"  # type: ignore[index]
        assert ledger.get_reservation(res_audio)["status"] == "RESERVED"  # type: ignore[index]
    finally:
        db.close_all()


def test_reconcile_unknown_skips_active_job_and_fresh_heartbeat(tmp_path: Path) -> None:
    cfg = _isolated_settings(tmp_path, video_budget_enabled=True)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)
    try:
        res_active = ledger.reserve_with_intent("p_unk_active", "h1", "fal", "kling", 500)
        res_fresh_hb = ledger.reserve_with_intent("p_unk_hb", "h2", "fal", "kling", 600)
        res_expired = ledger.reserve_with_intent("p_unk_exp", "h3", "fal", "kling", 700)

        for rid in (res_active, res_fresh_hb, res_expired):
            ledger.mark_unknown_outcome(rid, reason="test_unknown")

        old_2000 = (datetime.now(UTC) - timedelta(seconds=2000)).isoformat()
        with db.transaction(immediate=True) as conn:
            for rid in (res_active, res_fresh_hb, res_expired):
                conn.execute(
                    "UPDATE credit_ledger SET updated_at = ? WHERE reservation_id = ?",
                    (old_2000, rid),
                )
                step_payload = json.loads(db.get_job_steps(f"vg:{rid}")[0]["payload_json"])
                step_payload["heartbeat_at"] = old_2000
                conn.execute(
                    "UPDATE job_steps SET payload_json = ?, updated_at = ? WHERE job_id = ?",
                    (json.dumps(step_payload), old_2000, f"vg:{rid}"),
                )

        # Refresh heartbeat ONLY on res_fresh_hb
        ledger.refresh_intent_heartbeat(res_fresh_hb)

        with ledger.track_active_job(res_active):
            committed = ledger.reconcile_unknown_outcomes(ttl_seconds=1800)

        assert committed == 1
        assert ledger.get_reservation(res_active)["status"] == "UNKNOWN_OUTCOME"  # type: ignore[index]
        assert ledger.get_reservation(res_fresh_hb)["status"] == "UNKNOWN_OUTCOME"  # type: ignore[index]
        assert ledger.get_reservation(res_expired)["status"] == "COMMITTED"  # type: ignore[index]

        # Also verify explicit exclude_job_ids skips matching reservation
        committed_excl = ledger.reconcile_unknown_outcomes(
            ttl_seconds=1800,
            exclude_job_ids={res_active},
        )
        assert committed_excl == 0
        assert ledger.get_reservation(res_active)["status"] == "UNKNOWN_OUTCOME"  # type: ignore[index]
    finally:
        db.close_all()


def test_ledger_all_intent_steps_mark_unknown_metadata_and_refresh_reserved_heartbeat(
    tmp_path: Path,
) -> None:
    cfg = _isolated_settings(tmp_path, video_budget_enabled=True)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)
    try:
        res_id = ledger.reserve_with_intent(
            "p_meta", "h_meta", "fal", "kling", 800, step_key="intent"
        )
        # Add a second step row under the same (job_id, stage)
        db.upsert_job_step(
            job_id=f"vg:{res_id}",
            step_key="dispatch",
            stage=VIDEO_GEN_INTENT_STAGE,
            idempotency_key=f"second:{res_id}",
            payload={"status": "DISPATCH_IN_FLIGHT"},
        )

        # refresh_reserved_heartbeat returns True while RESERVED
        assert ledger.refresh_reserved_heartbeat(res_id, remote_job_id="rem-01") is True

        # First mark_unknown_outcome without remote_job_id
        ledger.mark_unknown_outcome(res_id, reason="stale_reap")
        # refresh_reserved_heartbeat returns False once no longer RESERVED!
        assert (
            ledger.refresh_reserved_heartbeat(res_id, remote_job_id="rem-should-not-win") is False
        )

        # Second mark_unknown_outcome with remote_job_id & lower reported_credits persists metadata
        # while preserving effective_est = max(800, 300) == 800
        ledger.mark_unknown_outcome(
            res_id,
            reason="cdn_timeout",
            remote_job_id="rem-999",
            reported_credits=300,
        )
        row = ledger.get_reservation(res_id)
        assert row is not None and row["est_credits"] == 800

        # BOTH step rows for (vg:{res_id}, video_gen_intent) must be updated!
        steps = db.get_job_steps(f"vg:{res_id}")
        assert len(steps) == 2
        for st in steps:
            payload = json.loads(st["payload_json"])
            assert payload["status"] == "UNKNOWN_OUTCOME"
            assert payload["reason"] == "cdn_timeout"
            assert payload["remote_job_id"] == "rem-999"
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# Domain 2.5 — POSIX CAS Permanent .cas.lock, dir fsync & Never Unlink Promoted Blobs
# ----------------------------------------------------------------------
def test_cas_put_atomic_and_gc_flock_never_unlinks_promoted_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = Database(tmp_path / "data" / "cas_flock.db")
    cas = ContentAddressableStore(tmp_path / "assets" / "audio_cas", db)
    try:
        key_fail = "f" * 64
        monkeypatch.setattr(
            db,
            "upsert_media_blob",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("db failed after promote")),
        )
        with pytest.raises(RuntimeError, match="db failed after promote"):
            cas.put_atomic(key_fail, b"fLaC_promoted", {}, {}, ext="flac", pinned=False)
        monkeypatch.undo()

        # Promoted blob MUST NOT be unlinked on DB error, and .cas.lock MUST exist & persist
        assert (cas._shard_dir(key_fail) / f"{key_fail}.flac").is_file()
        lock_file = cas.cas_dir / ".cas.lock"
        assert lock_file.is_file()
        lock_inode_before = lock_file.stat().st_ino

        # Verify LOCK_EX in gc_unreferenced blocks while a LOCK_SH reader/writer holds .cas.lock
        gc_done = threading.Event()
        fd = os.open(str(lock_file), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            gc_thread = threading.Thread(
                target=lambda: (cas.gc_unreferenced(max_age_days=7), gc_done.set())
            )
            gc_thread.start()
            time.sleep(0.08)
            assert not gc_done.is_set()  # GC is waiting for LOCK_EX!
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

        gc_thread.join(timeout=3.0)
        assert gc_done.is_set()
        # Permanent .cas.lock is NEVER unlinked (same inode!)
        assert lock_file.is_file()
        assert lock_file.stat().st_ino == lock_inode_before
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# Domain 2.6 — Migration 0003 Indexes & EXPLAIN QUERY PLAN + Domain Schema Guards
# ----------------------------------------------------------------------
def test_explain_query_plan_uses_0003_partial_and_composite_indexes(tmp_path: Path) -> None:
    assert SCHEMA_VERSION == 3
    discovered = discover_paired_migrations(MIGRATIONS_DIR)
    assert any(m["version"] == 3 and m["name"] == "ledger_and_job_indexes" for m in discovered)

    db = Database(tmp_path / "data" / "plan0003.db")
    try:
        assert db.get_schema_version() == 3
        with db.read_connection() as conn:
            idx_names = {
                str(r["name"])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index'"
                ).fetchall()
            }
            expected = {
                "idx_job_steps_stage_updated",
                "idx_job_steps_job_stage",
                "idx_credit_ledger_unknown_updated",
                "idx_credit_ledger_reserved_created",
                "idx_credit_ledger_proj_status_provider_cov",
            }
            assert expected.issubset(idx_names)

            def _plan(sql: str, params: tuple[Any, ...]) -> str:
                return " ".join(
                    str(r["detail"]) for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)
                )

            assert "idx_job_steps_stage_updated" in _plan(
                "SELECT * FROM job_steps WHERE stage = ? AND updated_at < ? "
                "ORDER BY updated_at ASC, job_id ASC, step_key ASC",
                ("video_gen_intent", "2026-01-01"),
            )
            assert "idx_job_steps_job_stage" in _plan(
                "SELECT step_key, payload_json FROM job_steps WHERE job_id = ? AND stage = ?",
                ("vg:r1", "video_gen_intent"),
            )
            assert "idx_credit_ledger_unknown_updated" in _plan(
                "SELECT reservation_id, project_id, provider, est_credits FROM credit_ledger "
                "WHERE status = 'UNKNOWN_OUTCOME' AND updated_at < ?",
                ("2026-01-01",),
            )
            assert "idx_credit_ledger_reserved_created" in _plan(
                "SELECT reservation_id, project_id, provider, est_credits, created_at "
                "FROM credit_ledger WHERE status = 'RESERVED' AND created_at < ?",
                ("2026-01-01",),
            )
            cov_plan = _plan(
                "SELECT COALESCE(SUM(CASE WHEN status = 'COMMITTED' THEN "
                "COALESCE(actual_credits, est_credits) WHEN status IN "
                "('RESERVED', 'UNKNOWN_OUTCOME') "
                "THEN est_credits ELSE 0 END), 0) FROM credit_ledger "
                "WHERE status IN (?, ?, ?) AND provider GLOB 'video_gen:*' AND project_id = ?",
                ("RESERVED", "COMMITTED", "UNKNOWN_OUTCOME", "p1"),
            )
            assert "idx_credit_ledger_proj_status_provider_cov" in cov_plan
            assert "COVERING INDEX" in cov_plan

        # Paired rollback 3 -> 2 -> 1 and reapply 2 -> 3
        rb3 = db.rollback_paired_migration(3, MIGRATIONS_DIR)
        assert rb3["user_version"] == 2 and db.get_schema_version() == 2
        rb2 = db.rollback_paired_migration(2, MIGRATIONS_DIR)
        assert rb2["user_version"] == 1 and db.get_schema_version() == 1
        ap2 = db.apply_paired_migration(2, MIGRATIONS_DIR)
        assert ap2["user_version"] == 2
        ap3 = db.apply_paired_migration(3, MIGRATIONS_DIR)
        assert ap3["user_version"] == 3 and db.get_schema_version() == 3
    finally:
        db.close_all()


@pytest.mark.parametrize(
    "unsafe_beat_id",
    ["../etc/passwd", "a/b", "a..b", "beat 2", "a.b", "beat:1", "bad\nid", "bad[1]", ""],
)
def test_beat_spec_rejects_path_traversal_id(unsafe_beat_id: str) -> None:
    with pytest.raises(ValidationError):
        BeatSpec(
            id=unsafe_beat_id,
            index=0,
            display_text="سلام",
            tts_text="سلام",
        )


def test_word_timing_rejects_end_before_start() -> None:
    # Equal start_ms and end_ms is valid
    ok = WordTiming(word="سلام", display_word="سلام", start_ms=500, end_ms=500)
    assert ok.start_ms == 500 and ok.end_ms == 500
    # end_ms < start_ms MUST raise ValidationError
    with pytest.raises(ValidationError, match="end_ms"):
        WordTiming(word="سلام", display_word="سلام", start_ms=500, end_ms=499)


@pytest.mark.asyncio
async def test_stage4_dns_shutdown_drains_inflight_and_connect_timeout_ipv6_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage-4 blockers #1, #2 & #5: DNS inflight drain, ConnectTimeout IPv6 fallback, ACL."""
    import concurrent.futures
    import contextlib

    # 1. shutdown_dns_executor(wait=False) MUST fail & clear queued _DNS_INFLIGHT entries
    gate = threading.Event()
    calls = [0]

    def _blocking_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
        calls[0] += 1
        if host.startswith("blocker"):
            gate.wait(timeout=3.0)
        return [(2, 1, 6, "", ("93.184.216.34", 0))]

    security_mod.shutdown_dns_executor(wait=True)
    monkeypatch.setattr(security_mod.socket, "getaddrinfo", _blocking_getaddrinfo)
    try:
        blockers = [
            asyncio.create_task(security_mod._resolve_default_dns_async(f"blocker{i}.example", 443))
            for i in range(security_mod._DNS_EXECUTOR_MAX_WORKERS)
        ]
        await asyncio.sleep(0.05)
        victim = asyncio.create_task(
            security_mod._resolve_default_dns_async("victim.example", 443)
        )
        await asyncio.sleep(0.05)
        security_mod.shutdown_dns_executor(wait=False)
        with pytest.raises(RuntimeError, match="DNS"):
            await asyncio.wait_for(victim, timeout=2.0)
        # Subsequent lookup on the SAME host MUST NOT deadlock on an orphaned future!
        fresh = await asyncio.wait_for(
            security_mod._resolve_default_dns_async("victim.example", 443), timeout=2.0
        )
        assert fresh == ["93.184.216.34"]
    finally:
        gate.set()
        for t in blockers:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(t, timeout=2.0)
        security_mod.shutdown_dns_executor(wait=True)

    # 2. ssrf_safe_fetch MUST fall back from IPv4 ConnectTimeout to IPv6 candidate
    attempted_urls: list[str] = []

    def _timeout_v4_ok_v6(request: httpx.Request) -> httpx.Response:
        attempted_urls.append(str(request.url))
        if "93.184.216.34" in str(request.url):
            raise httpx.ConnectTimeout("simulated blackholed IPv4")
        return httpx.Response(200, content=b"ipv6-ok")

    res = await ssrf_safe_fetch(
        "https://dual.example.com/clip",
        timeout=5.0,
        resolver=lambda _h: ["93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"],
        transport=httpx.MockTransport(_timeout_v4_ok_v6),
    )
    assert res["content"] == b"ipv6-ok"
    assert len(attempted_urls) == 2
    assert "93.184.216.34" in attempted_urls[0]
    assert "2606:2800:220:1:248:1893:25c8:1946" in attempted_urls[1]

    # 3. API systemd unit provisions default group ACL on queue/ for UMask=0027 IPC
    api_unit = (REPO_ROOT / "deploy" / "persiancraft-api.service").read_text(encoding="utf-8")
    assert "setfacl -d -m g:persiancraft-ipc:rwx /var/lib/persiancraft/queue" in api_unit
    assert isinstance(concurrent.futures.Future(), concurrent.futures.Future)


# ----------------------------------------------------------------------
# PR #38 CodeRabbit Remediation Regressions (Arch-1, Arch-4, #5-#8, #10-#13)
# ----------------------------------------------------------------------
def test_pr38_systemd_job_scoped_queue_group_consistency_and_dotenv_masking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Arch-1, #6, #7: job-scoped render queue mount, valid group, masked .env startup."""
    api_unit = DEPLOY_DIR / "persiancraft-api.service"
    render_unit = DEPLOY_DIR / "persiancraft-render@.service"
    api_text = api_unit.read_text(encoding="utf-8")
    api_svc = _parse_unit_sections(api_unit)["Service"]
    render_sections = _parse_unit_sections(render_unit)
    render_unit_sec = render_sections["Unit"]
    render_svc = render_sections["Service"]

    # Arch-1: render unit enforces job-scoped mount authority, not broad /queue RW
    assert render_unit_sec["ConditionPathIsDirectory"] == ["/var/lib/persiancraft/queue/%i"]
    assert render_svc["TemporaryFileSystem"] == ["/var/lib/persiancraft/queue:ro"]
    assert render_svc["BindPaths"] == ["/var/lib/persiancraft/queue/%i"]
    assert render_svc["ReadWritePaths"] == ["/var/lib/persiancraft/queue/%i"]
    assert "/var/lib/persiancraft/queue" not in render_svc["ReadWritePaths"]

    # #6: API unit provisioning never references non-existent group `persiancraft-api`
    assert "-g persiancraft-api" not in api_text
    assert ":persiancraft-api" not in api_text
    assert "-m 0700 -o persiancraft-api -g persiancraft-ipc /var/lib/persiancraft/data" in api_text
    assert (
        "-m 0700 -o persiancraft-api -g persiancraft-ipc /var/lib/persiancraft/backups" in api_text
    )

    # #7: API unit sets PERSIANCRAFT_DISABLE_DOTENV=true & cutover documents removing .env
    assert "PERSIANCRAFT_DISABLE_DOTENV=true" in " ".join(api_svc.get("Environment", []))
    assert "remove or relocate legacy .env" in api_text

    # Settings() MUST start cleanly without opening .env when PERSIANCRAFT_DISABLE_DOTENV=true
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PERSIANCRAFT_PORT=9999\n", encoding="utf-8")
    monkeypatch.setenv("PERSIANCRAFT_DISABLE_DOTENV", "true")
    monkeypatch.setenv("PERSIANCRAFT_ENV", "test")
    cfg_disabled = Settings()
    assert cfg_disabled.port == 8765  # .env ignored completely

    # Even without PERSIANCRAFT_DISABLE_DOTENV, a PermissionError on masked .env MUST NOT crash
    monkeypatch.delenv("PERSIANCRAFT_DISABLE_DOTENV", raising=False)
    from pydantic_settings import DotEnvSettingsSource

    orig_read = DotEnvSettingsSource._read_env_files

    def _masked_dotenv_read(self: Any) -> dict[str, Any]:
        if self.env_file == ".env":
            raise PermissionError(13, "Permission denied", ".env")
        return orig_read(self)

    monkeypatch.setattr(DotEnvSettingsSource, "_read_env_files", _masked_dotenv_read)
    cfg_masked = Settings()
    assert cfg_masked.env == "test"


def test_pr38_settings_custom_api_key_env_and_cred_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 #5: honor non-default configured api_key_env while keeping systemd creds first."""
    for var in ("CREDENTIALS_DIRECTORY", "FAL_KEY", "PERSIANCRAFT_FAL_API_KEY", "CUSTOM_FAL_KEY"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("CUSTOM_FAL_KEY", "custom_env_fal_secret")
    cfg = _isolated_settings(tmp_path)
    assert cfg.get_provider_api_key("fal") is None
    assert cfg.get_provider_api_key("fal", env_var="CUSTOM_FAL_KEY") == "custom_env_fal_secret"

    # Systemd credential still beats custom api_key_env
    cred_dir = tmp_path / "creds_custom"
    cred_dir.mkdir()
    (cred_dir / "fal_api_key").write_text("systemd_fal_wins\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))
    assert cfg.get_provider_api_key("fal", env_var="CUSTOM_FAL_KEY") == "systemd_fal_wins"


@pytest.mark.asyncio
async def test_pr38_dns_cancels_queued_work_when_last_waiter_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #38 #8: cancel unstarted queued DNS work on last-waiter timeout; keep shared active."""
    shutdown_dns_executor(wait=True)
    release_blockers = threading.Event()
    started_hosts: list[str] = []
    started_lock = threading.Lock()
    all_blockers_in = threading.Event()
    blocker_count = [0]

    def _fake_getaddrinfo(
        host: str, port: int, *args: Any, **kwargs: Any
    ) -> list[tuple[Any, ...]]:
        with started_lock:
            started_hosts.append(host)
            if host.startswith("busy"):
                blocker_count[0] += 1
                if blocker_count[0] == security_mod._DNS_EXECUTOR_MAX_WORKERS:
                    all_blockers_in.set()
        if host.startswith("busy"):
            release_blockers.wait(timeout=3.0)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    try:
        # Saturate all 8 DNS worker threads
        busy_tasks = [
            asyncio.create_task(security_mod._resolve_default_dns_async(f"busy{i}.example", 443))
            for i in range(security_mod._DNS_EXECUTOR_MAX_WORKERS)
        ]
        await asyncio.to_thread(all_blockers_in.wait, 2.0)
        assert all_blockers_in.is_set()

        # Queue a single-waiter lookup and time it out BEFORE it starts -> MUST be cancelled
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                security_mod._resolve_default_dns_async("abandoned.example", 443),
                timeout=0.03,
            )

        # Queue a two-waiter lookup; time out waiter 1 while waiter 2 stays active -> MUST survive
        shared_w1 = asyncio.create_task(
            security_mod._resolve_default_dns_async("shared.example", 443)
        )
        shared_w2 = asyncio.create_task(
            security_mod._resolve_default_dns_async("shared.example", 443)
        )
        await asyncio.sleep(0.02)
        shared_w1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await shared_w1

        # Release busy workers -> shared.example resolves, abandoned.example NEVER ran!
        release_blockers.set()
        assert await asyncio.wait_for(shared_w2, timeout=2.0) == ["93.184.216.34"]
        await asyncio.gather(*busy_tasks)
        assert "shared.example" in started_hosts
        assert "abandoned.example" not in started_hosts
    finally:
        release_blockers.set()
        shutdown_dns_executor(wait=True)


def test_pr38_ledger_migration3_legacy_provider_and_idempotency_compat(tmp_path: Path) -> None:
    """PR #38 #10 & #11: migration 3 normalizes VIDEO_GEN:fal; legacy idem keys block repeats."""
    cfg = _isolated_settings(tmp_path, video_budget_enabled=True)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)
    try:
        # Simulate pre-v3 DB with legacy uppercase VIDEO_GEN:fal row & legacy p:FAL:h intent
        db.rollback_paired_migration(3, MIGRATIONS_DIR)
        assert db.get_schema_version() == 2
        now = datetime.now(UTC).isoformat()
        with db.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO credit_ledger(
                    reservation_id, project_id, block_hash, provider, model_id,
                    est_credits, actual_credits, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?, ?)
                """,
                ("res_leg_1", "p_up", "h_leg", "VIDEO_GEN:fal", "m1", 250, 250, now, now),
            )
            conn.execute(
                """
                INSERT INTO credit_ledger(
                    reservation_id, project_id, block_hash, provider, model_id,
                    est_credits, actual_credits, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, 'RESERVED', ?, ?)
                """,
                ("res_idem_old", "p_idem", "h_same", "video_gen:FAL", "m1", 10, now, now),
            )
            conn.execute(
                """
                INSERT INTO job_steps(
                    job_id, step_key, stage, idempotency_key, payload_json, updated_at
                ) VALUES (?, 'intent', ?, ?, ?, ?)
                """,
                (
                    "vg:res_idem_old",
                    VIDEO_GEN_INTENT_STAGE,
                    "p_idem:FAL:h_same",
                    json.dumps({"reservation_id": "res_idem_old", "status": "DISPATCH_IN_FLIGHT"}),
                    now,
                ),
            )

        # Apply Migration 3 -> VIDEO_GEN:fal normalized to video_gen:fal and stays in video quota
        db.apply_paired_migration(3, MIGRATIONS_DIR)
        assert ledger.project_spent_or_reserved("p_up", spend_category="video_gen") == 250
        assert ledger.project_spent_or_reserved("p_up", spend_category="audio_llm") == 0

        # #11: repeat call with "FAL" sees legacy key "p_idem:FAL:h_same" & blocks duplicate!
        from persiancraft.core.ledger import CreditGovernorError

        with pytest.raises(CreditGovernorError, match="p_idem:FAL:h_same"):
            ledger.reserve_with_intent("p_idem", "h_same", "FAL", "m1", 10)

        # Once legacy reservation is RELEASED, retry archives legacy key & writes canonical key
        ledger.release("res_idem_old")
        new_res = ledger.reserve_with_intent("p_idem", "h_same", "FAL", "m1", 10)
        assert new_res != "res_idem_old"
        steps = db.get_job_steps(f"vg:{new_res}")
        assert steps[0]["idempotency_key"] == "p_idem:fal:h_same"
    finally:
        db.close_all()


def test_pr38_legacy_beat_id_readable_and_cas_gc_reclaims_unregistered_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 #12 (Arch-4) & #13: stored legacy beat IDs open; CAS GC reclaims failed promos."""
    from fastapi.testclient import TestClient

    from persiancraft.api.app import create_app

    cfg = _isolated_settings(tmp_path)
    app = create_app(cfg)
    with TestClient(app) as client:
        container = app.state.container
        # 1. Insert a pre-upgrade stored project with legacy space-containing beat ID "beat 2"
        legacy_spec = {
            "schema_version": "1.0",
            "project_meta": {"id": "proj_legacy_beats", "title": "Legacy Beats"},
            "beats": [
                {
                    "id": "beat 2",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "سلام",
                    "tts_text": "سلام",
                    "target_duration_ms": 2000,
                }
            ],
        }
        container.db.upsert_project(
            project_id="proj_legacy_beats",
            title="Legacy Beats",
            status="DRAFT",
            spec_json=json.dumps(legacy_spec),
        )
        # List, GET, compose, and lint all succeed preserving "beat 2"
        r_list = client.get("/api/v1/projects")
        assert r_list.status_code == 200 and r_list.json()["count"] == 1
        r_get = client.get("/api/v1/projects/proj_legacy_beats")
        assert r_get.status_code == 200
        assert r_get.json()["project"]["beats"][0]["id"] == "beat 2"
        r_comp = client.post("/api/v1/projects/proj_legacy_beats/compose")
        assert r_comp.status_code == 200

        # New PUT input with "beat 2" MUST still be rejected with HTTP 422
        r_put = client.put("/api/v1/projects/proj_new_bad", json={
            **legacy_spec,
            "project_meta": {"id": "proj_new_bad", "title": "Bad New"},
        })
        assert r_put.status_code == 422

        # Stored path-traversal beat ID MUST still be rejected even on stored read
        traversal_spec = {
            **legacy_spec,
            "project_meta": {"id": "proj_trav", "title": "Traversal"},
            "beats": [{**legacy_spec["beats"][0], "id": "../etc/passwd"}],
        }
        container.db.upsert_project(
            project_id="proj_trav",
            title="Traversal",
            status="DRAFT",
            spec_json=json.dumps(traversal_spec),
        )
        assert client.get("/api/v1/projects/proj_trav").status_code == 422

        # 2. #13: CAS GC under LOCK_EX reclaims unregistered promoted files from failed DB upsert
        cas = container.cas
        orphan_key = "d" * 64
        monkeypatch.setattr(
            container.db,
            "upsert_media_blob",
            lambda **_kw: (_ for _ in ()).throw(RuntimeError("db write fail")),
        )
        with pytest.raises(RuntimeError, match="db write fail"):
            cas.put_atomic(orphan_key, b"fLaC_unregistered" * 20, {}, {}, ext="flac", pinned=False)
        monkeypatch.undo()
        shard = cas._shard_dir(orphan_key)
        assert (shard / f"{orphan_key}.flac").is_file()
        assert (shard / f"{orphan_key}.alignment.json").is_file()
        assert (shard / f"{orphan_key}.meta.json").is_file()

        # Registered key survives; unregistered orphan + both sidecars are reclaimed by GC!
        valid_key = "c" * 64
        cas.put_atomic(valid_key, b"fLaC_valid", {}, {}, ext="flac", pinned=True)
        cas.gc_unreferenced(max_age_days=30, max_total_bytes=1024)
        assert not (shard / f"{orphan_key}.flac").exists()
        assert not (shard / f"{orphan_key}.alignment.json").exists()
        assert not (shard / f"{orphan_key}.meta.json").exists()
        assert cas.has(valid_key) is True


async def test_round2_dns_no_deadlock_trailing_dot_retired_cache_and_empty_idem_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #38 Round 2: guard/ssrf DNS pool deadlock, trailing dot, retired cache, empty idem key."""
    import httpx

    from persiancraft.providers.video_gen.guard import download_video_ssrf_safe

    mp4_bytes = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64

    # 1. Inline #10: 12 concurrent guard + ssrf_safe_fetch default-resolver calls MUST NOT deadlock
    security_mod.shutdown_dns_executor(wait=False)
    security_mod.clear_dns_cache()
    slow_dns_calls: list[str] = []

    def _slow_getaddrinfo(
        host: str, port: int, *_args: Any, **_kwargs: Any
    ) -> list[tuple[Any, ...]]:
        slow_dns_calls.append(host)
        time.sleep(0.06)
        ip = "93.184.216.34" if not host.endswith(".") else "93.184.216.35"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port)))]

    monkeypatch.setattr(socket, "getaddrinfo", _slow_getaddrinfo)
    cdn_transport = httpx.MockTransport(
        lambda _req: httpx.Response(200, content=mp4_bytes, headers={"Content-Type": "video/mp4"})
    )
    try:
        async with asyncio.timeout(2.5):
            tasks = [
                download_video_ssrf_safe(
                    "https://cdn-pool.example/clip.mp4",
                    tmp_path / f"dl_{i}.mp4",
                    transport=cdn_transport,
                )
                for i in range(6)
            ] + [
                ssrf_safe_fetch(
                    "https://cdn-pool.example/clip.mp4",
                    transport=cdn_transport,
                )
                for _ in range(6)
            ]
            results = await asyncio.gather(*tasks)
        assert len(results) == 12
        # Single-flight coalesced all 12 concurrent calls into 1 getaddrinfo lookup!
        assert slow_dns_calls == ["cdn-pool.example"]

        # 2. Additional #2: trailing-dot hostname uses a distinct cache key from search-relative
        pin_rel = await security_mod._resolve_and_pin_external_url_async(
            "https://dot-sep.example/a"
        )
        pin_abs = await security_mod._resolve_and_pin_external_url_async(
            "https://dot-sep.example./a"
        )
        assert pin_rel["pinned_ip"] == "93.184.216.34"
        assert pin_abs["pinned_ip"] == "93.184.216.35"

        # 3. Additional #3: retired in-flight DNS lookup after shutdown does NOT pollute _DNS_CACHE
        security_mod.clear_dns_cache()
        entered = threading.Event()
        release = threading.Event()

        def _blocking_getaddrinfo(
            host: str, port: int, *_args: Any, **_kwargs: Any
        ) -> list[tuple[Any, ...]]:
            entered.set()
            release.wait(timeout=2.0)
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.99", int(port)))]

        monkeypatch.setattr(socket, "getaddrinfo", _blocking_getaddrinfo)
        inflight_task = asyncio.create_task(
            security_mod._resolve_default_dns_async("retired.example", 443)
        )
        assert await asyncio.to_thread(entered.wait, 1.5)
        with security_mod._DNS_CACHE_LOCK:
            retired_entry = security_mod._DNS_INFLIGHT.get(("retired.example", 443))
        assert retired_entry is not None and retired_entry.exec_future is not None
        retired_exec_fut = retired_entry.exec_future
        security_mod.shutdown_dns_executor(wait=False)
        with pytest.raises(RuntimeError, match="shut down"):
            await inflight_task
        release.set()
        await asyncio.wait_for(asyncio.wrap_future(retired_exec_fut), timeout=2.0)
        with security_mod._DNS_CACHE_LOCK:
            assert ("retired.example", 443) not in security_mod._DNS_CACHE
    finally:
        security_mod.shutdown_dns_executor(wait=False)
        security_mod.clear_dns_cache()

    # 4. Additional #4: reserve_with_intent with idempotency_key="" still finds legacy row
    from persiancraft.core.ledger import CreditGovernorError

    cfg = _isolated_settings(tmp_path, video_budget_enabled=True)
    db = Database(cfg.resolved_db_path())
    ledger = CreditLedger(db, cfg)
    try:
        res_legacy = ledger.reserve_with_intent(
            "proj-empty-idem",
            "h" * 64,
            "FAL",
            "kling",
            100,
            idempotency_key="proj-empty-idem:FAL:" + "h" * 64,
        )
        # Re-reserving with idempotency_key="" MUST find the legacy FAL row and block duplicate!
        with pytest.raises(CreditGovernorError, match="proj-empty-idem:FAL:"):
            ledger.reserve_with_intent(
                "proj-empty-idem", "h" * 64, "FAL", "kling", 100, idempotency_key=""
            )
        # Once released, idempotency_key="" archives the legacy row and reserves cleanly.
        ledger.release(res_legacy)
        res_retry = ledger.reserve_with_intent(
            "proj-empty-idem", "h" * 64, "FAL", "kling", 100, idempotency_key=""
        )
        assert res_retry != res_legacy
    finally:
        db.close_all()


# ----------------------------------------------------------------------
# Wave 2: Strict Loopback Host, Lazy StudioContainer & Core Pruning
# ----------------------------------------------------------------------
def test_wave2_observability_is_loopback_host_strict() -> None:
    from persiancraft.core.observability import is_loopback_host

    for ok_host in (
        "127.0.0.1",
        "127.0.0.42",
        "::1",
        "[::1]",
        "localhost",
        "LOCALHOST",
        "::ffff:127.0.0.1",
    ):
        assert is_loopback_host(ok_host) is True, f"Expected loopback for {ok_host!r}"

    for bad_host in (
        None,
        "",
        "   ",
        "testclient",
        "TESTCLIENT",
        "0.0.0.0",
        "::",
        "10.0.0.1",
        "192.168.1.1",
        "example.com",
        "127.0.0.1, 8.8.8.8",
    ):
        assert is_loopback_host(bad_host) is False, f"Expected non-loopback for {bad_host!r}"


@pytest.mark.asyncio
async def test_wave2_lazy_container_resources_setters_aclose_and_close_sync(
    tmp_path: Path,
) -> None:
    import dataclasses
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    from persiancraft.core.container import StudioContainer, build_container
    from persiancraft.core.domain import PluginKind
    from persiancraft.core.governor import ResourceGovernor
    from persiancraft.core.ledger import CreditLedger
    from persiancraft.providers.video_gen.cas import VideoContentAddressableStore

    # 1. Lazy initialization + runtime_profile propagation + dataclasses.replace + lazy aclose

    cfg_4g = _isolated_settings(tmp_path / "lazy1", runtime_profile="4gb_safe")
    c1 = build_container(cfg_4g)
    assert c1._http_client is None
    assert c1._videogen_db_executor is None
    assert c1._video_cas is None
    assert c1.has_video_cas is False
    c1_copy = dataclasses.replace(
        c1,
        settings=cfg_4g.model_copy(update={"split_render_worker": False}),
    )
    assert c1_copy._http_client is None
    assert c1_copy._video_cas is None
    assert c1_copy._videogen_db_executor is None
    with c1.db.read_connection() as conn:
        assert int(conn.execute("PRAGMA cache_size;").fetchone()[0]) == -4000
        assert int(conn.execute("PRAGMA mmap_size;").fetchone()[0]) == 16_777_216

    await c1.aclose()
    # aclose() must NOT instantiate any lazy resources that were never accessed
    assert c1._http_client is None
    assert c1._videogen_db_executor is None
    assert c1._video_cas is None
    assert c1.has_video_cas is False

    # 2. Accessing properties initializes lazily, wires http_client, and setters work
    cfg_6g = _isolated_settings(tmp_path / "lazy2", runtime_profile="6gb_studio")
    c2 = build_container(cfg_6g)
    try:
        client = c2.http_client
        assert isinstance(client, httpx.AsyncClient)
        assert c2._http_client is client
        voice_plugin = c2.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
        assert getattr(voice_plugin, "_http_client", None) is client

        vcas = c2.video_cas
        assert isinstance(vcas, VideoContentAddressableStore)
        assert c2.has_video_cas is True

        exec_pool = c2.videogen_db_executor
        assert isinstance(exec_pool, ThreadPoolExecutor)
        assert c2._videogen_db_executor is exec_pool

        # Setters allow test injection
        fake_vcas = VideoContentAddressableStore(tmp_path / "custom_vcas")
        c2.video_cas = fake_vcas
        assert c2.video_cas is fake_vcas

        # Running-loop close_sync() fallback closes DB cleanly without raising
        c2.close_sync()
    finally:
        await c2.aclose()
        assert client.is_closed is True

    # 3. Dead wrappers removed across container, governor, ledger, and security
    assert not hasattr(StudioContainer, "overlay_presets_path")
    assert not hasattr(StudioContainer, "runtime_profiles_path")
    assert not hasattr(ResourceGovernor, "unregister_evictable_cache")
    assert not hasattr(ResourceGovernor, "record_job_step")
    assert not hasattr(ResourceGovernor, "get_completed_steps")
    for dead_est in (
        "estimate_tts_credits",
        "estimate_sfx_credits",
        "estimate_music_credits",
        "estimate_scribe_cost_usd",
    ):
        assert not hasattr(CreditLedger, dead_est)
    assert not hasattr(security_mod, "has_spoofed_line_breaks")


def test_wave2_container_close_sync_without_running_loop(tmp_path: Path) -> None:
    from persiancraft.core.container import build_container

    cfg = _isolated_settings(tmp_path / "sync_close")
    c = build_container(cfg)
    client = c.http_client
    assert client.is_closed is False
    c.close_sync()
    assert client.is_closed is True


@pytest.mark.asyncio
async def test_wave2_r2a_container_with_settings_http_wiring_and_close_sync(
    tmp_path: Path,
) -> None:
    from persiancraft.core.domain import AudioBlockSpec, ProjectMeta, ProjectSpecV1
    from persiancraft.pipeline.preview_queue import PreviewQueueWorker
    from persiancraft.pipeline.runner import ModularPipelineRunner
    from persiancraft.providers.video_gen.models import (
        PollResult,
        SubmittedJob,
        VideoGenRequest,
    )
    from persiancraft.providers.video_gen.plate_bridge import (
        PlateBridgeOptions,
        materialize_shot_manifest_plates,
    )
    from persiancraft.providers.video_gen.providers.wavespeed import WavespeedVideoProvider

    # 1. with_settings() preserves uninitialized lazy fields WITHOUT eager init
    cfg_split = _isolated_settings(tmp_path / "ws_lazy", split_render_worker=True)
    c_lazy = build_container(cfg_split)
    try:
        c_lazy_copy = PreviewQueueWorker(c_lazy)._local_container
        assert c_lazy_copy.settings.split_render_worker is False
        assert c_lazy.settings.split_render_worker is True
        assert c_lazy_copy._http_client is None
        assert c_lazy_copy._video_cas is None
        assert c_lazy_copy._videogen_db_executor is None
        assert c_lazy._http_client is None
        assert c_lazy._video_cas is None
        assert c_lazy._videogen_db_executor is None

        # Once initialized, with_settings() preserves exact lazy backing references
        client = c_lazy.http_client
        vcas = c_lazy.video_cas
        db_exec = c_lazy.videogen_db_executor
        c_warm_copy = PreviewQueueWorker(c_lazy)._local_container
        assert c_warm_copy._http_client is client
        assert c_warm_copy._video_cas is vcas
        assert c_warm_copy._videogen_db_executor is db_exec
    finally:
        await c_lazy.aclose()

    # 2. http_client wiring on __init__ AND @http_client.setter
    cfg_wire = _isolated_settings(tmp_path / "ws_wire")
    c_base = build_container(cfg_wire)
    injected_init = httpx.AsyncClient()
    injected_setter = httpx.AsyncClient()
    dedicated_client = httpx.AsyncClient()
    try:
        # __init__ with explicit http_client wires VOICE/MEDIA plugins immediately
        voice_plugin = c_base.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
        assert getattr(voice_plugin, "_http_client", None) is None
        c_init = StudioContainer(
            settings=c_base.settings,
            db=c_base.db,
            registry=c_base.registry,
            hooks=c_base.hooks,
            ledger=c_base.ledger,
            cas=c_base.cas,
            governor=c_base.governor,
            compositor=c_base.compositor,
            linter=c_base.linter,
            http_client=injected_init,
            shutdown_event=c_base.shutdown_event,
            video_rate_limiter=c_base.video_rate_limiter,
            video_bulkheads=c_base.video_bulkheads,
            video_providers_catalog=c_base.video_providers_catalog,
        )
        assert getattr(voice_plugin, "_http_client", None) is injected_init

        # Setter updates plugins wired to previous shared client, but preserves dedicated ones
        ws_plugin = c_base.registry.get("wavespeed")
        ws_plugin.set_http_client(dedicated_client)
        c_init.http_client = injected_setter
        assert getattr(voice_plugin, "_http_client", None) is injected_setter
        assert getattr(ws_plugin, "_http_client", None) is dedicated_client
    finally:
        await injected_init.aclose()
        await injected_setter.aclose()
        await dedicated_client.aclose()
        await c_base.aclose()

    # 3. close_sync() inside running event loop sets shutdown_event and shuts down DNS executor
    cfg_sync = _isolated_settings(tmp_path / "ws_close_sync")
    c_sync = build_container(cfg_sync)
    try:
        _ = security_mod._get_dns_executor()
        assert security_mod._DNS_EXECUTOR is not None
        assert c_sync.shutdown_event.is_set() is False
        c_sync.close_sync()
        assert c_sync.shutdown_event.is_set() is True
        assert security_mod._DNS_EXECUTOR is None
    finally:
        await c_sync.aclose()

    # 4. runner._invoke_synthesizer lazily wires container.http_client before live voice_provider
    cfg_run = _isolated_settings(tmp_path / "ws_runner")
    c_run = build_container(cfg_run)
    try:
        assert c_run._http_client is None
        seen_voice_client: list[Any] = []

        class _StubVoicePlugin:
            manifest = PluginManifest(
                id="stub_cloud_voice",
                kind=PluginKind.VOICE,
                name="Stub Cloud Voice",
            )

            def __init__(self) -> None:
                self._http_client: httpx.AsyncClient | None = None

            def set_http_client(self, client: httpx.AsyncClient | None) -> None:
                self._http_client = client

            async def synthesize(self, _block: Any, **_kwargs: Any) -> dict[str, Any]:
                seen_voice_client.append(self._http_client)
                return {
                    "audio_bytes": b"fLaC_stub",
                    "alignment": {"words": []},
                    "actual_credits": 1,
                    "ext": "flac",
                }

        stub_voice = _StubVoicePlugin()
        c_run.registry.register(stub_voice, replace=True)
        runner = ModularPipelineRunner(c_run)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="p_wire", title="Wire", lang="fa"),
            beats=[
                BeatSpec(
                    id="b0",
                    index=0,
                    is_hook=True,
                    display_text="سلام",
                    tts_text="سلام",
                )
            ],
        )
        block = AudioBlockSpec(
            block_index=0,
            is_hook_block=True,
            beat_ids=["b0"],
            combined_tts_text="سلام",
            speaker_id="narrator",
            voice_id="v1",
            model_id="eleven_v4_turbo",
            cache_key="a" * 64,
        )
        await runner._invoke_synthesizer(block, spec, stub_voice, synthesizer=None)
        assert c_run._http_client is not None
        assert len(seen_voice_client) == 1
        assert seen_voice_client[0] is c_run._http_client
    finally:
        await c_run.aclose()

    # 5. plate_bridge lazily wires container.http_client before live paid_cloud adapter dispatch
    cfg_pb = _isolated_settings(
        tmp_path / "ws_pb",
        video_budget_enabled=True,
        video_max_credits_per_job=100_000,
        video_daily_credit_cap=100_000,
    )
    c_pb = build_container(cfg_pb)
    try:
        assert c_pb._http_client is None
        seen_video_client: list[Any] = []
        ws_cfg = c_pb.video_providers_catalog.providers["wavespeed"]  # type: ignore[union-attr]

        class _StubCloudAdapter(WavespeedVideoProvider):
            async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
                seen_video_client.append(self._http_client)
                return req

            async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
                return SubmittedJob(
                    provider_id=self._config.id,
                    remote_job_id="stub-remote-1",
                )

            async def poll_job(self, job: SubmittedJob) -> PollResult:
                return PollResult(
                    status="failed",
                    remote_job_id=job.remote_job_id,
                    error="intentional_stop_after_wiring_check",
                )

        stub_adapter = _StubCloudAdapter(ws_cfg, cfg_pb)
        c_pb.registry.register(stub_adapter, replace=True)
        manifest = {
            "schema_version": "1.0",
            "subject_id": "subj_wire",
            "fps": 30,
            "resolution": [1080, 1920],
            "shots": [
                {
                    "id": "s01",
                    "duration_s": 5.0,
                    "prompt": "studio cutaway wiring check",
                    "provider_id": "wavespeed",
                    "is_hook": True,
                }
            ],
        }
        with pytest.raises(RuntimeError, match="UNKNOWN_OUTCOME"):
            await materialize_shot_manifest_plates(
                manifest,
                c_pb,
                PlateBridgeOptions(
                    project_id="proj_pb_wire",
                    output_dir=tmp_path / "pb_out",
                    run_qa=False,
                ),
            )
        assert c_pb._http_client is not None
        assert len(seen_video_client) == 1
        assert seen_video_client[0] is c_pb._http_client
    finally:
        await c_pb.aclose()


def test_wave5_m2_container_registers_sfx_decode_cache_with_governor(tmp_path: Path) -> None:
    """M2: build_container wires sfx_decode_cache eviction into ResourceGovernor."""
    from persiancraft.providers.audio import sfx_bus

    cfg = _isolated_settings(tmp_path / "sfx_gov")
    container = build_container(cfg)
    try:
        sfx_bus.clear_sfx_decode_cache()
        cue_wav = tmp_path / "sfx_cue.wav"
        sfx_bus.write_float32_stereo_wav(cue_wav, [(0.2, -0.2)] * 480, sample_rate=48000)
        sfx_bus.mix_sfx_bus(
            [{"path": cue_wav, "beat_start_ms": 0.0}],
            total_duration_ms=20.0,
            output_wav=tmp_path / "sfx_bus_out.wav",
        )
        assert len(sfx_bus._SFX_DECODE_CACHE) == 1

        evicted = container.governor.evict_warm_caches()
        assert "sfx_decode_cache" in evicted
        assert len(sfx_bus._SFX_DECODE_CACHE) == 0
    finally:
        container.close_sync()



