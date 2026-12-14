"""Schemathesis v4 ASGI OpenAPI contract fuzzing, negative-auth & CSRF tests (zero spend)."""

from __future__ import annotations

import base64
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import schemathesis
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given
from hypothesis import settings as hypothesis_settings
from pydantic import SecretStr
from schemathesis.core.result import Ok

from persiancraft.api.app import create_app
from persiancraft.api.deps import SESSION_COOKIE_NAME
from persiancraft.core import security as security_mod
from persiancraft.core.security import set_revocation_store
from persiancraft.core.settings import Settings

_SKIPPED_STREAM_PATHS: frozenset[str] = frozenset({"/api/v1/jobs/{job_id}/events"})
_PUBLIC_OPERATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/v1/health"),
        ("GET", "/api/v1/health/ready"),
        ("POST", "/api/v1/auth/login"),
    }
)
_VIDEO_PROVIDER_OPERATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("GET", "/api/v1/video-providers/catalog"),
        ("POST", "/api/v1/video-providers/probe"),
        ("POST", "/api/v1/video-providers/quote"),
        ("POST", "/api/v1/video-providers/quote-manifest"),
        ("POST", "/api/v1/video-providers/reconcile-unknown"),
    }
)
_MUTATING_VIDEO_PROVIDER_OPERATIONS: frozenset[tuple[str, str]] = frozenset(
    (method, path) for method, path in _VIDEO_PROVIDER_OPERATIONS if method != "GET"
)
_PROJECT_MUTATION_OPERATIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("PUT", "/api/v1/projects/{project_id}"),
        ("DELETE", "/api/v1/projects/{project_id}"),
        ("POST", "/api/v1/projects/persian-preview"),
        ("POST", "/api/v1/projects/{project_id}/assets/upload"),
        ("POST", "/api/v1/projects/{project_id}/compose"),
        ("POST", "/api/v1/projects/{project_id}/export-plan"),
        ("POST", "/api/v1/projects/{project_id}/lint"),
        ("POST", "/api/v1/projects/{project_id}/preflight"),
    }
)
_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_PATH_PARAM_RE = re.compile(r"\{[^}]+\}")
_CONTRACT_SESSION_SECRET = "test-session-secret-track-d"


def _snapshot_revocation_store() -> Any:
    with security_mod._REVOKED_TOKENS_LOCK:
        return security_mod._REVOCATION_STORE


@pytest.fixture(autouse=True)
def _isolate_systemd_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent host $CREDENTIALS_DIRECTORY from overriding isolated test Settings."""
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)


def _build_isolated_settings(
    tmp_path: Path,
    *,
    auth_enabled: bool = False,
    admin_credentials: Mapping[str, str] | None = None,
) -> Settings:
    """Create isolated test settings with kill-switch enabled and zero external spend."""
    kwargs: dict[str, Any] = {
        "env": "test",
        "auth_disabled_in_tests": not auth_enabled,
        "data_dir": tmp_path / "data",
        "assets_dir": tmp_path / "assets",
        "backups_dir": tmp_path / "backups",
        "synthesis_kill_switch": True,
        "elevenlabs_api_key": None,
        "daily_credit_cap": 0,
        "video_budget_enabled": False,
        "video_daily_credit_cap": 0,
    }
    if auth_enabled:
        assert admin_credentials is not None, "admin_credentials required when auth_enabled=True"
        kwargs["admin_username"] = admin_credentials["username"]
        kwargs["admin_password_hash"] = admin_credentials["password_hash"]
        kwargs["session_secret"] = SecretStr(_CONTRACT_SESSION_SECRET)
    else:
        kwargs["admin_password_hash"] = ""
    return Settings(**kwargs)


def _fuzz_examples_count() -> int:
    raw = os.environ.get("PERSIANCRAFT_FUZZ_EXAMPLES", "3").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 3


def _collect_operations(schema: Any) -> list[Any]:
    operations: list[Any] = []
    for result in schema.get_all_operations():
        assert isinstance(result, Ok), f"Invalid OpenAPI operation: {result}"
        operations.append(result.ok())
    return operations


def _materialize_path(path_template: str) -> str:
    return _PATH_PARAM_RE.sub("track_d_probe_id", path_template)


def _assert_valid_json_if_json(response: Any) -> None:
    raw_ct = response.headers.get("content-type", "")
    content_type = ",".join(raw_ct) if isinstance(raw_ct, list) else str(raw_ct)
    if "application/json" in content_type.lower():
        response.json()


def test_openapi_schema_loads_via_schemathesis_asgi(tmp_path: Path) -> None:
    app = create_app(_build_isolated_settings(tmp_path))
    schema = schemathesis.openapi.from_asgi("/openapi.json", app)
    ops = _collect_operations(schema)
    assert len(ops) >= 40
    paths = {op.path for op in ops}
    op_pairs = {(op.method.upper(), op.path) for op in ops}
    assert "/api/v1/health" in paths
    assert "/api/v1/projects/{project_id}/compose" in paths
    assert "/api/v1/jobs/{job_id}/events" in paths
    assert _VIDEO_PROVIDER_OPERATIONS.issubset(op_pairs), (
        f"Missing video-providers OpenAPI operations: {_VIDEO_PROVIDER_OPERATIONS - op_pairs}"
    )


@pytest.mark.slow
def test_openapi_contract_fuzz_zero_500_and_valid_json(tmp_path: Path) -> None:
    """Fuzz all non-streaming OpenAPI operations over ASGI with zero HTTP 500 errors."""
    app = create_app(_build_isolated_settings(tmp_path))
    max_examples = _fuzz_examples_count()

    with TestClient(app, raise_server_exceptions=False) as client:
        schema = schemathesis.openapi.from_asgi("/openapi.json", app)
        operations = _collect_operations(schema)
        fuzzed_ops = 0
        fuzzed_pairs: set[tuple[str, str]] = set()

        for operation in operations:
            if operation.path in _SKIPPED_STREAM_PATHS:
                continue

            fuzzed_ops += 1
            fuzzed_pairs.add((operation.method.upper(), operation.path))
            strategy = operation.as_strategy()

            def _make_property_test(op: Any, strat: Any) -> Any:
                @hypothesis_settings(
                    max_examples=max_examples,
                    deadline=None,
                    suppress_health_check=[
                        HealthCheck.too_slow,
                        HealthCheck.filter_too_much,
                    ],
                )
                @given(case=strat)
                def _run_case(case: Any) -> None:
                    response = case.call(session=client)
                    body_preview = response.content[:300].decode("utf-8", errors="replace")
                    assert response.status_code != 500, (
                        f"HTTP 500 on {op.method.upper()} {op.path}: {body_preview}"
                    )
                    assert response.status_code < 500 or response.status_code == 503, (
                        f"Unexpected {response.status_code} on {op.method.upper()} {op.path}"
                    )
                    _assert_valid_json_if_json(response)

                return _run_case

            _make_property_test(operation, strategy)()

        assert fuzzed_ops >= 40
        assert _VIDEO_PROVIDER_OPERATIONS.issubset(fuzzed_pairs), (
            f"Video-providers routes not fuzzed: {_VIDEO_PROVIDER_OPERATIONS - fuzzed_pairs}"
        )


def test_openapi_negative_auth_returns_401_on_protected_routes(
    tmp_path: Path,
    session_argon2_credentials: Mapping[str, str],
) -> None:
    """Unauthenticated requests to every protected OpenAPI route fail closed with HTTP 401."""
    prev_store = _snapshot_revocation_store()
    app = create_app(
        _build_isolated_settings(
            tmp_path,
            auth_enabled=True,
            admin_credentials=session_argon2_credentials,
        )
    )
    max_examples = min(3, _fuzz_examples_count())

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            schema = schemathesis.openapi.from_asgi("/openapi.json", app)
            operations = _collect_operations(schema)
            checked_protected: set[tuple[str, str]] = set()

            for operation in operations:
                pair = (operation.method.upper(), operation.path)
                if pair in _PUBLIC_OPERATIONS:
                    continue

                checked_protected.add(pair)
                target_path = _materialize_path(operation.path)

                # 1. No session cookie -> 401
                client.cookies.clear()
                resp_no_cookie = client.request(operation.method.upper(), target_path)
                assert resp_no_cookie.status_code == 401, (
                    f"Expected 401 without cookie on {pair}, got {resp_no_cookie.status_code}"
                )
                _assert_valid_json_if_json(resp_no_cookie)

                # 2. Forged/invalid session cookie -> 401
                client.cookies.set(SESSION_COOKIE_NAME, "forged.invalid.token")
                resp_forged = client.request(operation.method.upper(), target_path)
                client.cookies.clear()
                assert resp_forged.status_code == 401, (
                    f"Expected 401 with forged cookie on {pair}, got {resp_forged.status_code}"
                )
                _assert_valid_json_if_json(resp_forged)

                # 3. Schemathesis fuzzed payloads against all 5 video-providers routes -> 401
                if pair in _VIDEO_PROVIDER_OPERATIONS:
                    strategy = operation.as_strategy()

                    def _make_unauth_fuzz(op: Any, strat: Any) -> Any:
                        @hypothesis_settings(
                            max_examples=max_examples,
                            deadline=None,
                            suppress_health_check=[
                                HealthCheck.too_slow,
                                HealthCheck.filter_too_much,
                            ],
                        )
                        @given(case=strat)
                        def _run_unauth(case: Any) -> None:
                            client.cookies.clear()
                            case.cookies = {}
                            case.headers = {
                                k: v
                                for k, v in (case.headers or {}).items()
                                if k.lower() != "cookie"
                            }
                            response = case.call(session=client)
                            assert response.status_code == 401, (
                                f"Expected 401 on unauth fuzz {op.method.upper()} {op.path}, "
                                f"got {response.status_code}"
                            )
                            _assert_valid_json_if_json(response)

                        return _run_unauth

                    _make_unauth_fuzz(operation, strategy)()

            assert _VIDEO_PROVIDER_OPERATIONS.issubset(checked_protected)
            assert _PROJECT_MUTATION_OPERATIONS.issubset(checked_protected)
            assert len(checked_protected) >= 40
    finally:
        set_revocation_store(prev_store)


def test_openapi_csrf_returns_403_without_valid_token_and_allows_valid_token(
    tmp_path: Path,
    session_argon2_credentials: Mapping[str, str],
) -> None:
    """Cookie-authenticated mutating routes reject missing/bad CSRF (403) and accept valid CSRF."""
    prev_store = _snapshot_revocation_store()
    app = create_app(
        _build_isolated_settings(
            tmp_path,
            auth_enabled=True,
            admin_credentials=session_argon2_credentials,
        )
    )
    max_examples = min(3, _fuzz_examples_count())

    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            login_resp = client.post(
                "/api/v1/auth/login",
                json={
                    "username": session_argon2_credentials["username"],
                    "password": session_argon2_credentials["password"],
                },
            )
            assert login_resp.status_code == 200
            csrf_token = str(login_resp.json()["csrf_token"])
            assert csrf_token
            assert client.cookies.get(SESSION_COOKIE_NAME)

            # Safe GET routes work with HttpOnly session cookie alone (no CSRF header needed)
            assert client.get("/api/v1/video-providers/catalog").status_code == 200
            assert client.get("/api/v1/projects").status_code == 200

            schema = schemathesis.openapi.from_asgi("/openapi.json", app)
            operations = _collect_operations(schema)
            checked_mutating: set[tuple[str, str]] = set()

            for operation in operations:
                method = operation.method.upper()
                pair = (method, operation.path)
                if (
                    operation.path in _SKIPPED_STREAM_PATHS
                    or pair in _PUBLIC_OPERATIONS
                    or method not in _MUTATING_METHODS
                ):
                    continue

                checked_mutating.add(pair)
                target_path = _materialize_path(operation.path)

                # 1. Missing X-CSRF-Token -> 403
                resp_missing = client.request(method, target_path)
                assert resp_missing.status_code == 403, (
                    f"Expected 403 without CSRF on {pair}, got {resp_missing.status_code}"
                )
                _assert_valid_json_if_json(resp_missing)

                # 2. Mismatched X-CSRF-Token -> 403
                resp_bad = client.request(
                    method,
                    target_path,
                    headers={"X-CSRF-Token": "mismatched-csrf-token-track-d"},
                )
                assert resp_bad.status_code == 403, (
                    f"Expected 403 with mismatched CSRF on {pair}, got {resp_bad.status_code}"
                )
                _assert_valid_json_if_json(resp_bad)

                # 3. Schemathesis fuzzed bodies on mutating video-providers routes -> 403
                if pair in _MUTATING_VIDEO_PROVIDER_OPERATIONS:
                    strategy = operation.as_strategy()

                    def _make_csrf_fuzz(op: Any, strat: Any) -> Any:
                        @hypothesis_settings(
                            max_examples=max_examples,
                            deadline=None,
                            suppress_health_check=[
                                HealthCheck.too_slow,
                                HealthCheck.filter_too_much,
                            ],
                        )
                        @given(case=strat)
                        def _run_csrf_fail(case: Any) -> None:
                            clean_headers = {
                                k: v
                                for k, v in (case.headers or {}).items()
                                if k.lower() not in {"x-csrf-token", "cookie"}
                            }
                            case.cookies = {}
                            case.headers = dict(clean_headers)
                            resp_no_hdr = case.call(session=client)
                            assert resp_no_hdr.status_code == 403, (
                                f"Expected 403 on missing-CSRF fuzz {op.method.upper()} {op.path}, "
                                f"got {resp_no_hdr.status_code}"
                            )
                            _assert_valid_json_if_json(resp_no_hdr)

                            case.headers = {
                                **clean_headers,
                                "X-CSRF-Token": "wrong-csrf-fuzz-token",
                            }
                            resp_bad_hdr = case.call(session=client)
                            assert resp_bad_hdr.status_code == 403, (
                                f"Expected 403 on bad-CSRF fuzz {op.method.upper()} {op.path}, "
                                f"got {resp_bad_hdr.status_code}"
                            )
                            _assert_valid_json_if_json(resp_bad_hdr)

                        return _run_csrf_fail

                    _make_csrf_fuzz(operation, strategy)()

            assert _MUTATING_VIDEO_PROVIDER_OPERATIONS.issubset(checked_mutating)
            assert _PROJECT_MUTATION_OPERATIONS.issubset(checked_mutating)
            assert len(checked_mutating) >= 20

            # 4. Valid X-CSRF-Token passes auth + CSRF cleanly (zero live network / zero spend)
            valid_headers = {"X-CSRF-Token": csrf_token}

            probe_resp = client.post(
                "/api/v1/video-providers/probe",
                json={"provider_id": "blender_local", "level": "L0"},
                headers=valid_headers,
            )
            assert probe_resp.status_code == 200, probe_resp.text
            assert probe_resp.json()["credits_spent"] == 0

            quote_resp = client.post(
                "/api/v1/video-providers/quote",
                json={
                    "provider_id": "fal",
                    "request": {
                        "prompt": "3D mechanical cutaway turbine",
                        "mode": "t2v",
                        "duration_sec": 5.0,
                    },
                    "live_estimate": False,
                },
                headers=valid_headers,
            )
            assert quote_resp.status_code == 200, quote_resp.text
            assert "estimate" in quote_resp.json()

            manifest_resp = client.post(
                "/api/v1/video-providers/quote-manifest",
                json={"project_id": "csrf_proj", "beats": []},
                headers=valid_headers,
            )
            assert manifest_resp.status_code == 200, manifest_resp.text
            assert manifest_resp.json()["ok"] is True

            reconcile_resp = client.post(
                "/api/v1/video-providers/reconcile-unknown",
                json={
                    "step_id": "nonexistent_track_d_step",
                    "resolution": "release",
                    "evidence_ref": "audit-track-d",
                },
                headers=valid_headers,
            )
            assert reconcile_resp.status_code == 404, reconcile_resp.text

            put_resp = client.put(
                "/api/v1/projects/csrf_proj",
                json={
                    "project_meta": {"id": "csrf_proj", "title": "تست CSRF", "lang": "fa"},
                    "beats": [
                        {
                            "id": "b0",
                            "index": 0,
                            "is_hook": True,
                            "display_text": "سلام دنیا",
                            "tts_text": "سلام دنیا",
                            "target_duration_ms": 2000,
                        }
                    ],
                },
                headers=valid_headers,
            )
            assert put_resp.status_code == 200, put_resp.text

            preview_resp = client.post(
                "/api/v1/projects/persian-preview",
                json={"display_text": "سلام دنیا"},
                headers=valid_headers,
            )
            assert preview_resp.status_code == 200, preview_resp.text

            png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16).decode("ascii")
            upload_resp = client.post(
                "/api/v1/projects/csrf_proj/assets/upload",
                json={"filename": "thumb.png", "content_b64": png_b64},
                headers=valid_headers,
            )
            assert upload_resp.status_code == 200, upload_resp.text
            assert upload_resp.json()["mime_type"] == "image/png"

            del_resp = client.delete("/api/v1/projects/csrf_proj", headers=valid_headers)
            assert del_resp.status_code == 200, del_resp.text
    finally:
        set_revocation_store(prev_store)
