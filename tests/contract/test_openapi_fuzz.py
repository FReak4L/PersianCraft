"""Schemathesis v4 ASGI OpenAPI contract fuzzing tests (zero cloud credits spent)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import schemathesis
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given
from hypothesis import settings as hypothesis_settings
from schemathesis.core.result import Ok

from persiancraft.api.app import create_app
from persiancraft.core.settings import Settings

_SKIPPED_STREAM_PATHS: frozenset[str] = frozenset({"/api/v1/jobs/{job_id}/events"})


def _build_isolated_settings(tmp_path: Path) -> Settings:
    """Create isolated test settings with kill-switch enabled and zero external spend."""
    return Settings(
        env="test",
        auth_disabled_in_tests=True,
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        synthesis_kill_switch=True,
        elevenlabs_api_key=None,
        daily_credit_cap=0,
    )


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


def test_openapi_schema_loads_via_schemathesis_asgi(tmp_path: Path) -> None:
    app = create_app(_build_isolated_settings(tmp_path))
    schema = schemathesis.openapi.from_asgi("/openapi.json", app)
    ops = _collect_operations(schema)
    assert len(ops) >= 40
    paths = {op.path for op in ops}
    assert "/api/v1/health" in paths
    assert "/api/v1/projects/{project_id}/compose" in paths
    assert "/api/v1/jobs/{job_id}/events" in paths


def test_openapi_contract_fuzz_zero_500_and_valid_json(tmp_path: Path) -> None:
    """Fuzz all non-streaming OpenAPI operations over ASGI with zero HTTP 500 errors."""
    app = create_app(_build_isolated_settings(tmp_path))
    max_examples = _fuzz_examples_count()

    with TestClient(app, raise_server_exceptions=False) as client:
        schema = schemathesis.openapi.from_asgi("/openapi.json", app)
        operations = _collect_operations(schema)
        fuzzed_ops = 0

        for operation in operations:
            if operation.path in _SKIPPED_STREAM_PATHS:
                continue

            fuzzed_ops += 1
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
                    raw_ct = response.headers.get("content-type", "")
                    content_type = ",".join(raw_ct) if isinstance(raw_ct, list) else str(raw_ct)
                    if "application/json" in content_type.lower():
                        response.json()

                return _run_case

            _make_property_test(operation, strategy)()

        assert fuzzed_ops >= 40
