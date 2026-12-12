"""Wave 3 Track A tests: structured JSON observability, loopback /metrics, evals & RTL/WCAG."""

from __future__ import annotations

import io
import json
import logging
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from evals.harness import (
    _eval_cancelled_error_credit_release,
    _eval_concurrent_credit_ledger_reserve,
    _eval_offline_aligner_real_wav_file,
    run_eval_suite,
)
from evals.harness import main as evals_main
from persiancraft.api.app import create_app
from persiancraft.core import security as security_mod
from persiancraft.core.observability import (
    HTTP_DURATION_BUCKETS,
    JsonLogFormatter,
    MetricsRegistry,
    bind_log_context,
    clear_log_context,
    configure_structured_logging,
    get_log_context,
    is_loopback_client,
    log_structured_event,
    validate_or_generate_request_id,
)
from persiancraft.core.security import hash_password, set_revocation_store
from persiancraft.core.settings import Settings
from persiancraft.web import INDEX_HTML

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CAPTIONS_CSS = _REPO_ROOT / "renderer" / "templates" / "captions_rtl.css"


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


def test_structured_json_logging_contextvars_and_secret_redaction() -> None:
    buf = io.StringIO()
    pkg_logger = logging.getLogger("persiancraft")
    prev_propagate = pkg_logger.propagate
    logger = configure_structured_logging(level=logging.INFO, stream=buf)
    try:
        # Calling configure_structured_logging twice must not duplicate structured handlers.
        logger = configure_structured_logging(level=logging.INFO, stream=buf)
        structured_handlers = [
            h for h in logger.handlers if getattr(h, "_persiancraft_structured", False)
        ]
        assert len(structured_handlers) == 1

        ctx_secret = "sk_" + "live_ctx_dummy_000"
        msg_secret = "sk_" + "live_msg_dummy"
        raw_key = "raw_" + "key_xyz"
        hdr_secret = "el_" + "header_dummy_777"
        kwarg_secret = "kwarg_" + "xi_dummy_888"

        bind_log_context(job_id="job_9001", api_key=ctx_secret)
        assert get_log_context()["job_id"] == "job_9001"
        assert get_log_context()["api_key"] == "[REDACTED]"

        returned = log_structured_event(
            logger,
            logging.INFO,
            f"voice_synth failed for {msg_secret} and xi-api-key={raw_key}",
            stage="tts",
            headers={"xi-api-key": hdr_secret},
            xi_api_key=kwarg_secret,
        )

        raw_lines = [line for line in buf.getvalue().splitlines() if line.strip()]
        assert len(raw_lines) == 1
        parsed = json.loads(raw_lines[0])

        for obj in (returned, parsed):
            assert obj["level"] == "INFO"
            assert obj["logger"] == "persiancraft"
            assert obj["job_id"] == "job_9001"
            assert obj["stage"] == "tts"
            assert obj["headers"]["xi-api-key"] == "[REDACTED]"
            assert obj["xi_api_key"] == "[REDACTED]"
            assert "[REDACTED]" in obj["event"]

        serialized = raw_lines[0] + json.dumps(returned, ensure_ascii=False)
        for leaked in (
            msg_secret,
            ctx_secret,
            raw_key,
            hdr_secret,
            kwarg_secret,
        ):
            assert leaked not in serialized
    finally:
        clear_log_context()
        for handler in list(logger.handlers):
            if getattr(handler, "_persiancraft_structured", False):
                logger.removeHandler(handler)
        logger.propagate = prev_propagate
    assert get_log_context() == {}


def test_metrics_registry_prometheus_format_and_monotonic_buckets() -> None:
    registry = MetricsRegistry()
    registry.inc_active_requests()
    registry.record_http_request(
        method="get",
        path_template="/api/v1/projects/{project_id}",
        status_code=200,
        duration_seconds=0.042,
    )
    registry.record_http_request(
        method="POST",
        path_template='weird"path\nline',
        status_code=503,
        duration_seconds=1.5,
    )
    registry.record_credits_reserved("elevenlabs_rest", 320)
    registry.record_job("completed", 3)
    registry.dec_active_requests()

    output = registry.render_prometheus()
    assert "# HELP persiancraft_http_requests_total" in output
    assert "# TYPE persiancraft_http_requests_total counter" in output
    assert (
        'persiancraft_http_requests_total{method="GET",'
        'path_template="/api/v1/projects/{project_id}",status_class="2xx"} 1'
    ) in output
    assert r'path_template="weird\"path\nline"' in output
    assert "# TYPE persiancraft_http_request_duration_seconds histogram" in output
    assert "persiancraft_active_requests 0" in output
    assert 'persiancraft_credits_reserved_total{provider="elevenlabs_rest"} 320' in output
    assert 'persiancraft_jobs_total{status="completed"} 3' in output

    bucket_values: list[int] = []
    for bound in (*[str(b) for b in HTTP_DURATION_BUCKETS], "+Inf"):
        pattern = (
            rf'persiancraft_http_request_duration_seconds_bucket\{{le="{re.escape(bound)}"\}} (\d+)'
        )
        match = re.search(pattern, output)
        assert match is not None, f"Missing bucket le={bound}"
        bucket_values.append(int(match.group(1)))

    assert bucket_values == sorted(bucket_values), "Histogram buckets must be monotonic"
    assert bucket_values[-1] == 2
    assert "persiancraft_http_request_duration_seconds_count 2" in output


def test_is_loopback_client_strict_validation() -> None:
    for allowed in ("127.0.0.1", "127.0.0.2", "::1", "localhost", "testclient", "::ffff:127.0.0.1"):
        assert is_loopback_client(allowed) is True

    for denied in (
        None,
        "",
        "   ",
        "203.0.113.10",
        "8.8.8.8",
        "192.168.1.1",
        "10.0.0.1",
        "203.0.113.1, 127.0.0.1",
        "127.0.0.1\n203.0.113.1",
        "evil.example.com",
    ):
        assert is_loopback_client(denied) is False


def test_http_middleware_request_id_context_cleanup_and_cardinality_guard(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))
    with TestClient(app) as client:
        # Valid X-Request-Id echoed; invalid X-Request-Id replaced safely
        r_ok = client.get("/api/v1/health", headers={"X-Request-Id": "req-wave3.ok_01"})
        assert r_ok.status_code == 200
        assert r_ok.headers["x-request-id"] == "req-wave3.ok_01"
        assert get_log_context() == {}

        r_bad_id = client.get("/api/v1/health", headers={"X-Request-Id": "bad id with spaces!"})
        assert r_bad_id.status_code == 200
        generated_id = r_bad_id.headers["x-request-id"]
        assert re.match(r"^[A-Za-z0-9._-]{1,64}$", generated_id)
        assert generated_id != "bad id with spaces!"
        assert get_log_context() == {}

        # Hit parameterized project routes and arbitrary unmatched 404 paths
        assert client.get("/api/v1/projects/proj_alpha_unique_001").status_code == 404
        assert client.get("/api/v1/projects/proj_beta_unique_002").status_code == 404
        assert client.get("/random-unmatched-path-alpha-999").status_code == 404
        assert client.get("/random-unmatched-path-beta-888").status_code == 404
        assert get_log_context() == {}

        # /metrics allowed for loopback testclient
        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        assert r_metrics.headers["content-type"].startswith("text/plain; version=0.0.4")
        body = r_metrics.text
        assert 'path_template="/api/v1/projects/{project_id}"' in body
        assert 'path_template="unmatched"' in body
        assert "proj_alpha_unique_001" not in body
        assert "proj_beta_unique_002" not in body
        assert "random-unmatched-path-alpha-999" not in body
        assert "random-unmatched-path-beta-888" not in body

        # Spoofed forwarding headers MUST be rejected with 403
        assert client.get("/metrics", headers={"X-Forwarded-For": "203.0.113.5"}).status_code == 403
        assert (
            client.get(
                "/metrics", headers={"X-Forwarded-For": "203.0.113.5, 127.0.0.1"}
            ).status_code
            == 403
        )
        assert client.get("/metrics", headers={"X-Forwarded-For": "testclient"}).status_code == 403
        assert client.get("/metrics", headers={"X-Real-IP": "198.51.100.9"}).status_code == 403

        # Genuine loopback forwarding headers allowed
        assert client.get("/metrics", headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 200
        assert client.get("/metrics", headers={"X-Forwarded-For": "::1"}).status_code == 200


@pytest.mark.asyncio
async def test_metrics_rejects_direct_non_loopback_client_ip(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    public_transport = httpx.ASGITransport(app=app, client=("203.0.113.77", 51234))
    async with httpx.AsyncClient(
        transport=public_transport, base_url="http://testserver"
    ) as client:
        resp_denied = await client.get("/metrics")
        assert resp_denied.status_code == 403
        assert resp_denied.headers.get("x-content-type-options") == "nosniff"

    loopback_transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 51234))
    async with httpx.AsyncClient(
        transport=loopback_transport, base_url="http://testserver"
    ) as client:
        resp_ok = await client.get("/metrics")
        assert resp_ok.status_code == 200
        assert "persiancraft_http_requests_total" in resp_ok.text

    ipv6_loopback_transport = httpx.ASGITransport(app=app, client=("::1", 51234))
    async with httpx.AsyncClient(
        transport=ipv6_loopback_transport, base_url="http://testserver"
    ) as client:
        resp_v6 = await client.get("/metrics")
        assert resp_v6.status_code == 200


def test_evals_harness_pass_pow_3_and_cli_exit_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = run_eval_suite(trials=3)
    assert report["schema_version"] == "1.0"
    assert report["trials"] == 3
    assert report["total_cases"] == 18
    assert report["pass_at_k"] == 1.0
    assert report["pass_pow_k"] == 1.0
    assert report["all_passed"] is True
    for item in report["results"]:
        assert item["passed_trials"] == 3
        assert item["pass_at_k"] is True
        assert item["pass_pow_k"] is True
        assert item["errors"] == []

    rc = evals_main(["--trials", "3"])
    assert rc == 0
    out = capsys.readouterr().out
    cli_report = json.loads(out)
    assert cli_report["pass_pow_k"] == 1.0
    assert cli_report["total_cases"] == 18

    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "evals.harness", "--trials", "3"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}"
    sub_report = json.loads(proc.stdout)
    assert sub_report["pass_pow_k"] == 1.0
    assert sub_report["total_cases"] == 18


def test_rtl_and_wcag_22_aa_structural_invariants() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    css = _CAPTIONS_CSS.read_text(encoding="utf-8")

    # RTL Persian document + live region + WCAG 2.2 AA semantics
    assert re.search(r'<html\b[^>]*lang="fa"[^>]*dir="rtl"', html) is not None
    assert "aria-live=" in html
    assert 'role="tablist"' in html
    assert 'role="tab"' in html
    assert 'role="tabpanel"' in html
    assert 'role="dialog"' in html
    assert 'aria-modal="true"' in html
    assert ":focus-visible" in html
    assert "<label for=" in html

    # Strict CSP: zero inline <script> blocks
    script_tags = re.findall(r"<script\b([^>]*)>([\s\S]*?)</script>", html, re.IGNORECASE)
    assert len(script_tags) >= 1
    for attrs, body in script_tags:
        assert "src=" in attrs
        assert body.strip() == ""

    # W3C ALREQ cursive group flattening & Vazirmatn ss01 numeral/glyph feature settings
    assert "direction: rtl;" in css
    assert "isolation: isolate;" in css
    assert 'font-feature-settings: "ss01" 1;' in css
    assert "unicode-bidi: isolate;" in css


def test_create_app_initializes_structured_json_logging_once(tmp_path: Path) -> None:
    logger = logging.getLogger("persiancraft")
    saved_handlers = list(logger.handlers)
    prev_propagate = logger.propagate
    for h in list(logger.handlers):
        logger.removeHandler(h)
    try:
        app1 = create_app(_make_settings(tmp_path / "a"))
        app2 = create_app(_make_settings(tmp_path / "b"))
        assert app1 is not None and app2 is not None
        structured = [
            h for h in logger.handlers if getattr(h, "_persiancraft_structured", False)
        ]
        assert len(structured) == 1
        assert isinstance(structured[0].formatter, JsonLogFormatter)
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
        for h in saved_handlers:
            logger.addHandler(h)
        logger.propagate = prev_propagate


def test_request_id_rejects_secret_patterns_and_matches_log_context(tmp_path: Path) -> None:
    secret_like_id = "sk_" + "live_1234567890abcdef"
    resolved = validate_or_generate_request_id(secret_like_id)
    assert resolved != secret_like_id
    assert re.fullmatch(r"[0-9a-f]{16}", resolved)

    buf = io.StringIO()
    pkg_logger = logging.getLogger("persiancraft")
    saved_handlers = list(pkg_logger.handlers)
    prev_propagate = pkg_logger.propagate
    logger = configure_structured_logging(level=logging.INFO, stream=buf)
    try:
        app = create_app(_make_settings(tmp_path))

        @app.get("/_test_log_corr")
        def _log_corr() -> dict[str, str]:
            log_structured_event(logger, logging.INFO, "corr_probe")
            return {"ok": "1"}

        with TestClient(app) as client:
            resp = client.get("/_test_log_corr", headers={"X-Request-Id": secret_like_id})
            assert resp.status_code == 200
            echoed_id = resp.headers["X-Request-Id"]
            assert echoed_id != secret_like_id

        lines = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
        probe = [item for item in lines if item.get("event") == "corr_probe"]
        assert len(probe) == 1
        assert probe[0]["request_id"] == echoed_id
    finally:
        for h in list(logger.handlers):
            logger.removeHandler(h)
        for h in saved_handlers:
            logger.addHandler(h)
        logger.propagate = prev_propagate


def test_streaming_response_keeps_active_requests_until_body_completes(tmp_path: Path) -> None:
    from collections.abc import AsyncIterator

    from fastapi.responses import StreamingResponse

    app = create_app(_make_settings(tmp_path))
    observed_mid_stream: list[int] = []

    @app.get("/_test_stream_obs")
    async def _stream_obs() -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            yield b"chunk-1\n"
            observed_mid_stream.append(app.state.metrics.active_requests)
            yield b"chunk-2\n"

        return StreamingResponse(_gen(), media_type="text/plain")

    with TestClient(app) as client:
        resp = client.get("/_test_stream_obs", headers={"X-Request-Id": "stream-req-1"})
        assert resp.status_code == 200
        assert resp.headers["X-Request-Id"] == "stream-req-1"
        assert resp.text == "chunk-1\nchunk-2\n"

    assert observed_mid_stream == [1]
    assert app.state.metrics.active_requests == 0


def test_unhandled_exception_returns_correlated_500_header_and_metrics(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path))

    @app.get("/_test_boom")
    def _boom() -> dict[str, str]:
        raise RuntimeError("synthetic unhandled failure")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/_test_boom", headers={"X-Request-Id": "err-corr-42"})
        assert resp.status_code == 500
        assert resp.headers["X-Request-Id"] == "err-corr-42"
        body = resp.json()
        assert body["request_id"] == "err-corr-42"

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert 'path_template="/_test_boom"' in metrics_resp.text
        assert 'status_class="5xx"' in metrics_resp.text
        assert "persiancraft_active_requests 1" in metrics_resp.text
    assert app.state.metrics.active_requests == 0


def test_mid_stream_failure_records_5xx_and_decrements_active_requests(tmp_path: Path) -> None:
    from collections.abc import AsyncIterator

    from fastapi.responses import StreamingResponse

    app = create_app(_make_settings(tmp_path))

    @app.get("/_test_stream_fail")
    async def _stream_fail() -> StreamingResponse:
        async def _gen() -> AsyncIterator[bytes]:
            yield b"partial\n"
            raise RuntimeError("mid-stream disconnect")

        return StreamingResponse(_gen(), media_type="text/plain")

    with TestClient(app, raise_server_exceptions=False) as client:
        client.get("/_test_stream_fail")

    assert app.state.metrics.active_requests == 0
    prom = app.state.metrics.render_prometheus()
    assert 'path_template="/_test_stream_fail",status_class="5xx"' in prom
    assert 'path_template="/_test_stream_fail",status_class="2xx"' not in prom


def test_eval_suite_preserves_process_wide_revocation_store() -> None:
    sentinel_store = object()
    with security_mod._REVOKED_TOKENS_LOCK:
        original_store = security_mod._REVOCATION_STORE
    set_revocation_store(sentinel_store)
    try:
        report = run_eval_suite(trials=1)
        assert report["all_passed"] is True
        with security_mod._REVOKED_TOKENS_LOCK:
            assert security_mod._REVOCATION_STORE is sentinel_store
    finally:
        set_revocation_store(original_store)


def test_eval_case_16_handles_zero_cost_and_zero_max_succeeded() -> None:
    ok_zero_cost, reason_zero_cost = _eval_concurrent_credit_ledger_reserve(
        {"daily_cap": 1000, "reservation_cost": 0, "num_threads": 4},
        {},
    )
    assert ok_zero_cost, reason_zero_cost

    ok_zero_cap, reason_zero_cap = _eval_concurrent_credit_ledger_reserve(
        {"daily_cap": 100, "reservation_cost": 300, "num_threads": 4},
        {"max_succeeded": 0, "expected_rejected": 4, "max_daily_spent_or_reserved": 100},
    )
    assert ok_zero_cap, reason_zero_cap


def test_eval_cases_16_and_17_ignore_env_synthesis_kill_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PERSIANCRAFT_SYNTHESIS_KILL_SWITCH", "true")
    monkeypatch.setenv("PERSIANCRAFT_DAILY_CREDIT_CAP", "0")
    monkeypatch.setenv("PERSIANCRAFT_MAX_CREDITS_PER_JOB", "0")

    ok_16, reason_16 = _eval_concurrent_credit_ledger_reserve(
        {"daily_cap": 1000, "reservation_cost": 300, "num_threads": 4},
        {},
    )
    assert ok_16, reason_16

    ok_17, reason_17 = _eval_cancelled_error_credit_release(
        {
            "project_id": "eval_cancel_env_iso",
            "display_text": "سلام رفیق خوش اومدی",
            "tts_text": "سلام رفیق خوش اومدی",
            "expected_max_credits": 500,
        },
        {},
    )
    assert ok_17, reason_17


def test_eval_case_18_scales_timestamps_to_500ms_wav() -> None:
    ok, reason = _eval_offline_aligner_real_wav_file(
        {
            "sample_rate_hz": 16000,
            "num_samples": 8000,
            "display_text": "قیمت ۵۰ دلار است",
            "tts_text": "قیمت پنجاه دلار است",
        },
        {
            "expected_duration_ms": 500,
            "duration_tolerance_ms": 50,
            "expected_display_words": ["قیمت", "۵۰", "دلار", "است"],
            "expected_number_token": "۵۰",
            "expected_spoken_number": "پنجاه",
        },
    )
    assert ok, reason
