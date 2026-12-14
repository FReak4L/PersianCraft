"""Track A Domain 3 TDD acceptance tests: API control plane, SSE 499, redaction & MCP security."""

from __future__ import annotations

import ast
import asyncio
import inspect
import json
import os
import textwrap
import threading
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field, field_validator
from starlette.requests import ClientDisconnect
from starlette.types import Message

from persiancraft.api.app import _ObservabilityASGIMiddleware, create_app
from persiancraft.core.container import build_container
from persiancraft.core.observability import MetricsRegistry
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import TOOL_NAMES, PersianCraftMcpToolset
from persiancraft.pipeline.media_qa import (
    RECEIPT_SCHEMA,
    _canonical_sha256,
    sha256_file,
    verify_receipt,
    write_receipt,
)
from persiancraft.providers.video_gen.resilience import CircuitBreakerOpenError


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _write_valid_receipt(
    artifact: Path,
    receipt_path: Path,
    *,
    pad_to_bytes: int | None = None,
) -> Path:
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(b"valid-rendered-mp4-bytes")
    st = artifact.stat()
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "verdict": "PASS",
        "artifact": {
            "path": str(artifact.resolve()),
            "bytes": st.st_size,
            "sha256": sha256_file(artifact),
        },
        "checks": [],
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    if pad_to_bytes is None:
        return write_receipt(receipt, receipt_path)

    # Pad inside a valid JSON string field, recompute receipt_sha256, and hit exact byte size
    receipt["note"] = ""
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    base_raw = json.dumps(receipt, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad_len = pad_to_bytes - len(base_raw)
    assert pad_len >= 0
    receipt["note"] = "x" * pad_len
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    final_bytes = json.dumps(receipt, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    assert len(final_bytes) == pad_to_bytes
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(final_bytes)
    return receipt_path


# ---------------------------------------------------------------------------
# Domain 3.1: SSE / Streaming Client Disconnect -> HTTP 499 (4xx), never 500
# ---------------------------------------------------------------------------


async def test_sse_client_disconnect_records_499_not_500(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(_make_settings(tmp_path))
    recorded_statuses: list[tuple[str, int]] = []
    real_record = app.state.metrics.record_http_request

    def _spy_record(
        *,
        method: str,
        path_template: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        recorded_statuses.append((path_template, status_code))
        real_record(
            method=method,
            path_template=path_template,
            status_code=status_code,
            duration_seconds=duration_seconds,
        )

    monkeypatch.setattr(app.state.metrics, "record_http_request", _spy_record)

    chunk_sent = asyncio.Event()

    @app.get("/_test_sse_disconnect")
    async def _sse_disconnect() -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            yield b"event: tick\ndata: 1\n\n"
            chunk_sent.set()
            await asyncio.sleep(30)
            yield b"event: tick\ndata: 2\n\n"

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.get("/_test_sse_server_err")
    async def _sse_server_err() -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            yield b"event: tick\ndata: 1\n\n"
            raise RuntimeError("server-side mid-stream bug")

        return StreamingResponse(_gen(), media_type="text/event-stream")

    # 1. Pure ASGI call simulating client disconnecting mid-SSE stream (ASGI 2.3 style)
    disconnect_scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/_test_sse_disconnect",
        "raw_path": b"/_test_sse_disconnect",
        "query_string": b"",
        "headers": [(b"x-request-id", b"sse-disc-1")],
        "client": ("127.0.0.1", 55001),
        "server": ("127.0.0.1", 8000),
    }
    sent_messages: list[Message] = []
    recv_calls = 0

    async def _disconnect_receive() -> Message:
        nonlocal recv_calls
        recv_calls += 1
        await asyncio.wait_for(chunk_sent.wait(), timeout=2.0)
        return {"type": "http.disconnect"}

    async def _capture_send(msg: Message) -> None:
        sent_messages.append(msg)

    await app(disconnect_scope, _disconnect_receive, _capture_send)

    assert app.state.metrics.active_requests == 0
    assert ("/_test_sse_disconnect", 499) in recorded_statuses
    prom = app.state.metrics.render_prometheus()
    assert 'path_template="/_test_sse_disconnect",status_class="4xx"' in prom
    assert 'path_template="/_test_sse_disconnect",status_class="5xx"' not in prom
    assert 'path_template="/_test_sse_disconnect",status_class="2xx"' not in prom

    # 2. Direct middleware test where downstream raises CancelledError after http.disconnect
    cancelled_statuses: list[int] = []

    class _MetricsStub(MetricsRegistry):
        def record_http_request(
            self,
            *,
            method: str,
            path_template: str,
            status_code: int,
            duration_seconds: float,
        ) -> None:
            cancelled_statuses.append(status_code)
            super().record_http_request(
                method=method,
                path_template=path_template,
                status_code=status_code,
                duration_seconds=duration_seconds,
            )

    async def _cancelled_after_disconnect(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True})
        msg = await receive()
        assert msg["type"] == "http.disconnect"
        raise asyncio.CancelledError()

    metrics_stub = _MetricsStub()
    mw = _ObservabilityASGIMiddleware(_cancelled_after_disconnect, metrics_stub)

    async def _immed_disconnect() -> Message:
        return {"type": "http.disconnect"}

    async def _noop_send(_msg: Message) -> None:
        return None

    with pytest.raises(asyncio.CancelledError):
        await mw(
            {"type": "http", "method": "GET", "headers": []},
            _immed_disconnect,
            _noop_send,
        )
    assert cancelled_statuses == [499]
    assert metrics_stub.active_requests == 0

    # 2b. Client disconnect BEFORE response starts -> 499 (not 500)
    async def _disconnect_before_start(scope: Any, receive: Any, send: Any) -> None:
        msg = await receive()
        assert msg["type"] == "http.disconnect"
        raise asyncio.CancelledError()

    cancelled_statuses.clear()
    mw_pre = _ObservabilityASGIMiddleware(_disconnect_before_start, metrics_stub)
    with pytest.raises(asyncio.CancelledError):
        await mw_pre(
            {"type": "http", "method": "GET", "headers": []},
            _immed_disconnect,
            _noop_send,
        )
    assert cancelled_statuses == [499]
    assert metrics_stub.active_requests == 0

    # 2c. ASGI 2.4+ ClientDisconnect mid-stream -> 499 (not 500)
    async def _asgi24_disconnect(scope: Any, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: 1\n\n", "more_body": True})
        raise ClientDisconnect()

    cancelled_statuses.clear()
    mw_24 = _ObservabilityASGIMiddleware(_asgi24_disconnect, metrics_stub)
    with pytest.raises(ClientDisconnect):
        await mw_24(
            {"type": "http", "method": "GET", "headers": []},
            _immed_disconnect,
            _noop_send,
        )
    assert cancelled_statuses == [499]
    assert metrics_stub.active_requests == 0

    # 3. Server-side mid-stream RuntimeError WITHOUT http.disconnect MUST still record 500 (5xx)
    with TestClient(app, raise_server_exceptions=False) as client:
        client.get("/_test_sse_server_err")

    assert app.state.metrics.active_requests == 0
    assert ("/_test_sse_server_err", 500) in recorded_statuses
    prom2 = app.state.metrics.render_prometheus()
    assert 'path_template="/_test_sse_server_err",status_class="5xx"' in prom2
    assert 'path_template="/_test_sse_server_err",status_class="4xx"' not in prom2

    # 4. Verify finally: inside _ObservabilityASGIMiddleware.__call__ is strictly synchronous
    src = inspect.getsource(_ObservabilityASGIMiddleware.__call__)
    tree = ast.parse(textwrap.dedent(src))
    try_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Try) and node.finalbody]
    assert try_nodes, "Expected try/finally in _ObservabilityASGIMiddleware.__call__"
    for try_node in try_nodes:
        for stmt in try_node.finalbody:
            for child in ast.walk(stmt):
                assert not isinstance(child, (ast.Await, ast.AsyncFor, ast.AsyncWith)), (
                    "finally: block in _ObservabilityASGIMiddleware.__call__ must be synchronous"
                )


# ---------------------------------------------------------------------------
# Domain 3.2 & 3.4: CircuitBreaker 503, ValidationError 422 & Plugin Redaction
# ---------------------------------------------------------------------------


def test_circuit_open_503_validation_422_and_plugin_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app(_make_settings(tmp_path))
    secret_tok = "sk-proj-supersecretvalue9876543210abcdef"
    bearer_tok = "Bearer eyJhbGciOiJIUzI1NiJ9.payload123456.signature789"

    class _StrictPayload(BaseModel):
        api_key: str = Field(min_length=10)

        @field_validator("api_key")
        @classmethod
        def _reject(cls, v: str) -> str:
            raise ValueError(f"Rejected key {v} with token {bearer_tok}")

    class _CircuitOpenWithRetry(CircuitBreakerOpenError):
        def __init__(self, message: str, *, retry_after_s: float) -> None:
            super().__init__(message)
            self.retry_after_s = retry_after_s

    @app.get("/_test_cb_default")
    def _cb_default() -> dict[str, Any]:
        raise CircuitBreakerOpenError(f"Provider circuit open while using {secret_tok}")

    @app.get("/_test_cb_retry_after")
    def _cb_retry_after() -> dict[str, Any]:
        raise _CircuitOpenWithRetry("Provider cooling down", retry_after_s=12.1)

    @app.get("/_test_cb_retry_nan")
    def _cb_retry_nan() -> dict[str, Any]:
        raise _CircuitOpenWithRetry("Provider cooling down", retry_after_s=float("nan"))

    @app.get("/_test_pydantic_val_err")
    def _pydantic_val_err() -> dict[str, Any]:
        _StrictPayload(api_key=secret_tok)
        return {"ok": True}

    with TestClient(app) as client:
        # 1. CircuitBreakerOpenError -> 503 with integer Retry-After, security headers, X-Request-Id
        r_cb1 = client.get("/_test_cb_default", headers={"X-Request-Id": "cb-req-01"})
        assert r_cb1.status_code == 503
        assert r_cb1.headers["Retry-After"] == "1"
        assert r_cb1.headers["X-Request-Id"] == "cb-req-01"
        assert r_cb1.headers["X-Content-Type-Options"] == "nosniff"
        assert r_cb1.headers["X-Frame-Options"] == "DENY"
        assert r_cb1.headers["Referrer-Policy"] == "no-referrer"
        assert secret_tok not in r_cb1.text
        assert r_cb1.json()["request_id"] == "cb-req-01"

        r_cb2 = client.get("/_test_cb_retry_after", headers={"X-Request-Id": "cb-req-02"})
        assert r_cb2.status_code == 503
        assert r_cb2.headers["Retry-After"] == "13"
        assert r_cb2.headers["X-Request-Id"] == "cb-req-02"

        r_cb3 = client.get("/_test_cb_retry_nan", headers={"X-Request-Id": "cb-req-03"})
        assert r_cb3.status_code == 503
        assert r_cb3.headers["Retry-After"] == "1"

        # 2. Unhandled pydantic.ValidationError -> 422 JSON with redacted detail + security headers
        r_val = client.get("/_test_pydantic_val_err", headers={"X-Request-Id": "val-req-01"})
        assert r_val.status_code == 422
        assert r_val.headers["X-Request-Id"] == "val-req-01"
        assert r_val.headers["X-Content-Type-Options"] == "nosniff"
        assert r_val.headers["X-Frame-Options"] == "DENY"
        assert r_val.headers["Referrer-Policy"] == "no-referrer"
        assert secret_tok not in r_val.text
        assert "eyJhbGciOiJIUzI1NiJ9" not in r_val.text
        val_body = r_val.json()
        assert isinstance(val_body["detail"], list) and len(val_body["detail"]) >= 1
        assert val_body["request_id"] == "val-req-01"

        # 3. Plugins routes + audit_log MUST redact secrets in return dicts AND DB audit_log
        patch_resp = client.patch(
            "/api/v1/plugins/gemini_2_5_flash_tts",
            json={
                "enabled": True,
                "config_patch": {
                    "api_key": secret_tok,
                    "custom_note": f"using {bearer_tok}",
                },
            },
        )
        assert patch_resp.status_code == 200
        assert secret_tok not in patch_resp.text
        assert "eyJhbGciOiJIUzI1NiJ9" not in patch_resp.text
        assert patch_resp.json()["plugin"]["config"]["api_key"] == "[REDACTED]"

        # Audit log persisted in SQLite must ALSO be redacted
        container = app.state.container
        with container.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT detail_json FROM audit_log WHERE action = 'configure_plugin' "
                "ORDER BY id DESC LIMIT 1"
            ).fetchall()
        assert rows, "Expected configure_plugin audit_log entry"
        audit_detail_raw = str(rows[0]["detail_json"])
        assert secret_tok not in audit_detail_raw
        assert "eyJhbGciOiJIUzI1NiJ9" not in audit_detail_raw
        assert "[REDACTED]" in audit_detail_raw

        # GET /api/v1/plugins MUST redact plugin manifest configs
        list_resp = client.get("/api/v1/plugins")
        assert list_resp.status_code == 200
        assert secret_tok not in list_resp.text
        assert "eyJhbGciOiJIUzI1NiJ9" not in list_resp.text

        # GET /api/v1/plugins/health MUST redact healthcheck payloads
        real_healthcheck_all = container.registry.healthcheck_all

        def _leaky_healthcheck_all() -> dict[str, dict[str, Any]]:
            data = real_healthcheck_all()
            data["gemini_2_5_flash_tts"] = {
                **data["gemini_2_5_flash_tts"],
                "api_key": secret_tok,
                "detail": f"token={bearer_tok}",
            }
            return data

        monkeypatch.setattr(container.registry, "healthcheck_all", _leaky_healthcheck_all)
        health_resp = client.get("/api/v1/plugins/health")
        assert health_resp.status_code == 200
        assert secret_tok not in health_resp.text
        assert "eyJhbGciOiJIUzI1NiJ9" not in health_resp.text
        assert health_resp.json()["health"]["gemini_2_5_flash_tts"]["api_key"] == "[REDACTED]"

        # 4. registry.configure() raising ValidationError or ValueError -> structured redacted 422
        def _raise_val_err(*_args: Any, **_kwargs: Any) -> Any:
            _StrictPayload(api_key=secret_tok)

        monkeypatch.setattr(container.registry, "configure", _raise_val_err)
        r_p422_val = client.patch("/api/v1/plugins/gemini_2_5_flash_tts", json={"priority": 10})
        assert r_p422_val.status_code == 422
        assert secret_tok not in r_p422_val.text
        assert "eyJhbGciOiJIUzI1NiJ9" not in r_p422_val.text
        assert isinstance(r_p422_val.json()["detail"], list)

        def _raise_value_err(*_args: Any, **_kwargs: Any) -> Any:
            raise ValueError(f"Bad config secret {secret_tok}")

        monkeypatch.setattr(container.registry, "configure", _raise_value_err)
        r_p422_ve = client.patch("/api/v1/plugins/gemini_2_5_flash_tts", json={"priority": 10})
        assert r_p422_ve.status_code == 422
        assert secret_tok not in r_p422_ve.text


# ---------------------------------------------------------------------------
# Domain 3.4: Async video_providers routes offload sync disk I/O via to_thread
# ---------------------------------------------------------------------------


def test_video_providers_async_routes_offload_sync_disk_io_via_to_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from persiancraft.api.routers import video_providers as vp_mod

    app = create_app(_make_settings(tmp_path))
    offloaded_calls: list[tuple[str, bool]] = []
    real_to_thread = asyncio.to_thread

    async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        loop_tid = threading.get_ident()
        func_name = getattr(func, "__name__", repr(func))

        def _wrapped() -> Any:
            ran_off_loop = threading.get_ident() != loop_tid
            offloaded_calls.append((func_name, ran_off_loop))
            return func(*args, **kwargs)

        return await real_to_thread(_wrapped)

    monkeypatch.setattr(vp_mod.asyncio, "to_thread", _spy_to_thread)

    with TestClient(app) as client:
        # 1. /probe L0 -> offloads adapter.probe_l0
        r_probe = client.post(
            "/api/v1/video-providers/probe",
            json={"provider_id": "blender_local", "level": "L0"},
        )
        assert r_probe.status_code == 200, r_probe.text
        assert ("probe_l0", True) in offloaded_calls

        # 2. /quote -> offloads container.video_cas.lookup
        offloaded_calls.clear()
        r_quote = client.post(
            "/api/v1/video-providers/quote",
            json={
                "provider_id": "blender_local",
                "check_cas": True,
                "request": {
                    "prompt": "3D cutaway brass gear",
                    "mode": "t2v",
                    "duration_sec": 3.0,
                },
            },
        )
        assert r_quote.status_code == 200, r_quote.text
        assert ("lookup", True) in offloaded_calls

        # 3. /quote-manifest -> offloads route_manifest_beats AND video_cas.lookup
        offloaded_calls.clear()
        r_qm = client.post(
            "/api/v1/video-providers/quote-manifest",
            json={
                "project_id": "proj_offload_test",
                "check_cas": True,
                "apply_routing_policy": True,
                "beats": [
                    {
                        "beat_id": "b1",
                        "provider_id": "blender_local",
                        "request": {
                            "prompt": "3D cutaway piston assembly",
                            "mode": "t2v",
                            "duration_sec": 3.0,
                        },
                    }
                ],
            },
        )
        assert r_qm.status_code == 200, r_qm.text
        assert ("route_manifest_beats", True) in offloaded_calls
        assert ("lookup", True) in offloaded_calls


# ---------------------------------------------------------------------------
# Domain 3.5: MCP PR #29 Security — Symlinked renders/, allowlist, bounded read
# ---------------------------------------------------------------------------


async def test_studio_health_symlinked_renders_and_bounded_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Locked MCP surface invariant: exactly 11 tools (v7.2 adds rework_beat)
    assert len(TOOL_NAMES) == 11

    settings = _make_settings(tmp_path)
    data_dir = settings.resolved_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)

    # Symlink data_dir/renders -> external volume outside data_dir
    external_renders = tmp_path / "external_nvme_renders"
    external_renders.mkdir(parents=True, exist_ok=True)
    renders_link = data_dir / "renders"
    renders_link.symlink_to(external_renders)

    container = build_container(settings)
    toolset = PersianCraftMcpToolset(container)
    try:
        # 1. _allowed_studio_roots returns deduplicated canonical (data_dir, renders)
        roots = toolset._allowed_studio_roots()
        assert roots == (data_dir.resolve(), external_renders.resolve())

        # 2. Valid qa_receipt.json and *.qa.json inside symlinked renders/ BOTH pass
        artifact = external_renders / "shot_01" / "clip.mp4"
        receipt_1 = _write_valid_receipt(artifact, external_renders / "shot_01" / "qa_receipt.json")
        receipt_2 = _write_valid_receipt(artifact, external_renders / "shot_01" / "b1.qa.json")

        # Via symlinked path under data_dir/renders/...
        res_sym = await toolset.studio_health(
            receipt_path=str(renders_link / "shot_01" / "qa_receipt.json")
        )
        assert res_sym["ok"] is True, res_sym
        assert res_sym["receipt_verification"]["ok"] is True
        assert res_sym["receipt_verification"]["problems"] == []

        # Via canonical external path matching *.qa.json
        res_qa = await toolset.studio_health(receipt_path=str(receipt_2))
        assert res_qa["ok"] is True, res_qa
        assert res_qa["receipt_verification"]["ok"] is True

        # 3. _resolve_contact_sheet_path ALSO supports symlinked renders/ and rejects outside paths
        sheet = external_renders / "sheet_proj" / "contact_sheet.jpg"
        sheet.parent.mkdir(parents=True, exist_ok=True)
        sheet.write_bytes(b"\xff\xd8\xff\xe0jpeg")
        resolved_sheet = toolset._resolve_contact_sheet_path(
            str(renders_link / "sheet_proj" / "contact_sheet.jpg")
        )
        assert Path(resolved_sheet) == sheet.resolve()

        outside_sheet = tmp_path / "outside_sheet.jpg"
        outside_sheet.write_bytes(b"\xff\xd8\xff\xe0jpeg")
        with pytest.raises(Exception, match="contact_sheet_path"):
            toolset._resolve_contact_sheet_path(str(outside_sheet))

        # 4. Path outside BOTH data_dir and symlinked renders/ is REJECTED
        outside_receipt = _write_valid_receipt(artifact, tmp_path / "outside" / "qa_receipt.json")
        res_out = await toolset.studio_health(receipt_path=str(outside_receipt))
        assert res_out["ok"] is False
        assert res_out["error"]["code"] == "invalid_argument"

        # 5. Filename allowlist in studio_health rejects non-receipt filenames inside studio roots
        arbitrary_json = _write_valid_receipt(
            artifact, external_renders / "shot_01" / "secrets.json"
        )
        res_bad_name = await toolset.studio_health(receipt_path=str(arbitrary_json))
        assert res_bad_name["ok"] is False
        assert res_bad_name["error"]["code"] == "invalid_argument"

        # Symlink named qa_receipt.json pointing to non-receipt file inside data_dir MUST fail
        secret_in_data = data_dir / "internal_secret.json"
        secret_in_data.write_text('{"api_key":"secret"}', encoding="utf-8")
        sneaky_link = external_renders / "shot_01" / "qa_receipt_sneaky.json"
        sneaky_link.symlink_to(secret_in_data)
        res_sneaky = await toolset.studio_health(receipt_path=str(sneaky_link))
        assert res_sneaky["ok"] is False
        assert res_sneaky["error"]["code"] == "invalid_argument"

        # Direct verify_receipt() MUST still accept arbitrary filenames (test_media_qa compat)
        assert verify_receipt(arbitrary_json) == (True, [])

        # 6. verify_receipt() raised exception inside studio_health is caught & redacted
        def _boom(_path: Path) -> tuple[bool, list[str]]:
            raise RuntimeError("verify exploded sk-proj-secret0123456789abcdef0123456")

        monkeypatch.setattr("persiancraft.mcp_server.verify_receipt", _boom)
        res_err = await toolset.studio_health(receipt_path=str(receipt_1))
        assert res_err["ok"] is False
        assert "sk-proj-secret0123456789abcdef0123456" not in json.dumps(res_err)

        # 7. Broken symlink data_dir/renders (dangling + loop + file target) handled safely
        renders_link.unlink()
        renders_link.symlink_to(tmp_path / "does_not_exist_target")
        assert toolset._allowed_studio_roots() == (data_dir.resolve(),)

        renders_link.unlink()
        renders_link.symlink_to(renders_link)  # symlink loop!
        assert toolset._allowed_studio_roots() == (data_dir.resolve(),)

        target_file = tmp_path / "plain_file.txt"
        target_file.write_text("not a dir", encoding="utf-8")
        renders_link.unlink()
        renders_link.symlink_to(target_file)
        assert toolset._allowed_studio_roots() == (data_dir.resolve(),)
    finally:
        await container.aclose()


def test_verify_receipt_rejects_fifo_dir_and_oversized_accepts_256kib_boundary(
    tmp_path: Path,
) -> None:
    # 1. FIFO must fail fast (zero hang!) via O_NONBLOCK + S_ISREG
    fifo_path = tmp_path / "qa_receipt.fifo"
    os.mkfifo(fifo_path)
    t0 = time.monotonic()
    ok_fifo, problems_fifo = verify_receipt(fifo_path)
    elapsed = time.monotonic() - t0
    assert ok_fifo is False
    assert elapsed < 1.0, f"FIFO open/read hung for {elapsed:.2f}s"
    assert any("regular file" in p.lower() for p in problems_fifo)

    # 2. Directory must fail cleanly as non-regular file
    dir_path = tmp_path / "qa_dir"
    dir_path.mkdir()
    ok_dir, problems_dir = verify_receipt(dir_path)
    assert ok_dir is False
    assert any("regular file" in p.lower() for p in problems_dir)

    # 3. File > 256 KiB (262_145 bytes) must be rejected
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * 262_145)
    ok_big, problems_big = verify_receipt(oversized)
    assert ok_big is False
    assert any("262144" in p or "limit" in p.lower() for p in problems_big)

    # 4. Valid receipt at exact 256 KiB (262_144 bytes) boundary must pass
    artifact = tmp_path / "render.mp4"
    boundary_receipt = _write_valid_receipt(
        artifact, tmp_path / "exact_256k.json", pad_to_bytes=262_144
    )
    assert boundary_receipt.stat().st_size == 262_144
    assert verify_receipt(boundary_receipt) == (True, [])


async def test_mcp_round2_receipt_artifact_root_containment_and_contact_sheet_image_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #38 Round 2 Arch-4 & Arch-5: studio_health artifact root fence & contact-sheet image."""
    from persiancraft.pipeline import media_qa as mq_mod

    settings = _make_settings(tmp_path)
    data_dir = settings.resolved_data_dir()
    data_dir.mkdir(parents=True, exist_ok=True)
    external_renders = tmp_path / "ext_renders"
    external_renders.mkdir(parents=True, exist_ok=True)
    renders_link = data_dir / "renders"
    renders_link.symlink_to(external_renders)

    outside_secret = tmp_path / "outside_secret.mp4"
    outside_secret.write_bytes(b"sensitive-outside-bytes")

    # 1. Validly-hashed receipt inside symlinked renders/ pointing to an OUTSIDE artifact
    out_artifact_receipt = _write_valid_receipt(
        outside_secret, external_renders / "shot_01" / "qa_receipt_escape.json"
    )
    # 2. Tampered receipt inside renders/ pointing to an OUTSIDE artifact
    tampered_data = json.loads(out_artifact_receipt.read_text(encoding="utf-8"))
    tampered_data["receipt_sha256"] = "0" * 64
    tampered_receipt = external_renders / "shot_01" / "qa_receipt_tampered.json"
    tampered_receipt.write_text(json.dumps(tampered_data), encoding="utf-8")

    hashed_paths: list[Path] = []
    real_sha = mq_mod.sha256_file

    def _spy_sha(p: Path) -> str:
        hashed_paths.append(p)
        return real_sha(p)

    monkeypatch.setattr(mq_mod, "sha256_file", _spy_sha)

    container = build_container(settings)
    toolset = PersianCraftMcpToolset(container)
    try:
        res_escape = await toolset.studio_health(receipt_path=str(out_artifact_receipt))
        assert res_escape["ok"] is True
        assert res_escape["receipt_verification"]["ok"] is False
        assert any(
            "outside allowed studio roots" in p
            for p in res_escape["receipt_verification"]["problems"]
        )
        assert hashed_paths == []  # NEVER hashed outside file!

        res_tampered = await toolset.studio_health(receipt_path=str(tampered_receipt))
        assert res_tampered["ok"] is True
        assert res_tampered["receipt_verification"]["ok"] is False
        assert any(
            "receipt_sha256 mismatch" in p
            for p in res_tampered["receipt_verification"]["problems"]
        )
        assert hashed_paths == []  # Failed fast BEFORE hashing artifact!

        # Arch-5: _resolve_contact_sheet_path rejects non-image & empty files even inside renders/
        non_image = external_renders / "shot_01" / "notes.json"
        non_image.write_text('{"x": 1}', encoding="utf-8")
        with pytest.raises(Exception, match="contact_sheet_path"):
            toolset._resolve_contact_sheet_path(str(non_image))

        empty_jpg = external_renders / "shot_01" / "empty.jpg"
        empty_jpg.write_bytes(b"")
        with pytest.raises(Exception, match="contact_sheet_path"):
            toolset._resolve_contact_sheet_path(str(empty_jpg))

        valid_png = external_renders / "shot_01" / "sheet.png"
        valid_png.write_bytes(b"\x89PNG\r\n\x1a\ncontent")
        assert Path(toolset._resolve_contact_sheet_path(str(valid_png))) == valid_png.resolve()
    finally:
        await container.aclose()

