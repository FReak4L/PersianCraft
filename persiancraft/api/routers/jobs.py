"""Live Pipeline Execution, SQLite WAL Job Steps, and Redacted SSE Event Stream routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Request, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.api.errors import CodedHTTPException
from persiancraft.core.ledger import (
    CreditGovernorError,
    KillSwitchActiveError,
    QuotaCapExceededError,
)
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import redact_secrets, redact_value
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
    PipelineRunResult,
)

router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


def get_pipeline_runner(
    request: Request,
    container: ContainerDep,
) -> ModularPipelineRunner:
    """Return the app-scoped ModularPipelineRunner sharing SSE event history."""
    runner: ModularPipelineRunner | None = getattr(request.app.state, "pipeline_runner", None)
    if runner is None or runner.container is not container:
        runner = ModularPipelineRunner(container)
        request.app.state.pipeline_runner = runner
    return runner


RunnerDep = Annotated[ModularPipelineRunner, Depends(get_pipeline_runner)]


def _decode_step_row(row: dict[str, Any]) -> dict[str, Any]:
    raw_payload = row.get("payload_json")
    parsed_payload: Any = None
    if isinstance(raw_payload, str) and raw_payload.strip():
        try:
            parsed_payload = json.loads(raw_payload)
        except ValueError:
            parsed_payload = raw_payload
    return {
        "job_id": str(row["job_id"]),
        "step_key": str(row["step_key"]),
        "stage": str(row["stage"]),
        "idempotency_key": str(row["idempotency_key"]),
        "payload": redact_value(parsed_payload),
        "updated_at": str(row["updated_at"]),
    }


def _map_pipeline_error_status(exc: PipelineExecutionError) -> int:
    if exc.status_code in {
        status.HTTP_400_BAD_REQUEST,
        status.HTTP_404_NOT_FOUND,
        status.HTTP_408_REQUEST_TIMEOUT,
        status.HTTP_409_CONFLICT,
        status.HTTP_412_PRECONDITION_FAILED,
        status.HTTP_422_UNPROCESSABLE_CONTENT,
        status.HTTP_429_TOO_MANY_REQUESTS,
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        status.HTTP_502_BAD_GATEWAY,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        status.HTTP_504_GATEWAY_TIMEOUT,
    }:
        return exc.status_code
    return status.HTTP_422_UNPROCESSABLE_CONTENT


def _retry_after_headers(status_code: int, details: dict[str, Any]) -> dict[str, str] | None:
    if status_code not in {
        status.HTTP_429_TOO_MANY_REQUESTS,
        status.HTTP_503_SERVICE_UNAVAILABLE,
    }:
        return None
    raw_retry = details.get("retry_after_seconds")
    if isinstance(raw_retry, (int, float)) and not isinstance(raw_retry, bool) and raw_retry > 0:
        return {"Retry-After": str(max(1, int(round(raw_retry))))}
    return None


@router.post("/projects/{project_id}/run", response_model=PipelineRunResult)
async def run_project_pipeline(
    project_id: str,
    runner: RunnerDep,
    _op: OperatorDep,
    options: Annotated[PipelineRunOptions | None, Body()] = None,
) -> PipelineRunResult:
    """Execute the modular 9-contract pipeline for a persisted project."""
    effective_options = options or PipelineRunOptions()
    try:
        return await runner.run(project_id, effective_options)
    except PipelineExecutionError as exc:
        mapped_status = _map_pipeline_error_status(exc)
        details = dict(exc.details)
        raise CodedHTTPException(
            mapped_status,
            exc.code,
            str(exc),
            details,
            headers=_retry_after_headers(mapped_status, details),
        ) from exc
    except KillSwitchActiveError as exc:
        raise CodedHTTPException(
            status.HTTP_409_CONFLICT, "kill_switch_active", str(exc)
        ) from exc
    except QuotaCapExceededError as exc:
        raise CodedHTTPException(
            status.HTTP_409_CONFLICT, "quota_cap_exceeded", str(exc)
        ) from exc
    except ValidationError as exc:
        raise CodedHTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "validation_error", str(exc)
        ) from exc
    except (CreditGovernorError, PluginNotFoundError, ValueError) as exc:
        raise CodedHTTPException(status.HTTP_400_BAD_REQUEST, "invalid_input", str(exc)) from exc


@router.get("/{job_id}/steps")
def get_job_steps(
    job_id: str,
    container: ContainerDep,
    _op: OperatorDep,
) -> dict[str, Any]:
    """Return persisted SQLite WAL job_steps for a job ID."""
    rows = container.db.get_job_steps(job_id)
    steps = [_decode_step_row(row) for row in rows]
    return {
        "job_id": job_id,
        "count": len(steps),
        "steps": steps,
    }


@router.get("/{job_id}/events")
async def stream_job_events(
    job_id: str,
    container: ContainerDep,
    runner: RunnerDep,
    _op: OperatorDep,
) -> StreamingResponse:
    """Stream redacted JSON Server-Sent Events (SSE) for a job ID."""
    def _load_db_step_events() -> list[dict[str, Any]]:
        step_rows = container.db.get_job_steps(job_id)
        return [
            redact_value(
                {
                    "job_id": job_id,
                    "event": f"step.{row['step_key']}",
                    "stage": row["stage"],
                    "timestamp": row["updated_at"],
                    "payload": _decode_step_row(row)["payload"],
                }
            )
            for row in step_rows
        ]

    events = runner.get_job_events(job_id)
    already_redacted = False
    if not events:
        events = await asyncio.to_thread(_load_db_step_events)
        already_redacted = True

    async def _event_stream() -> AsyncIterator[str]:
        for idx, event in enumerate(events, start=1):
            safe_event = event if already_redacted else redact_value(event)
            event_name = (
                redact_secrets(str(safe_event.get("event", "message")))
                .replace("\r", " ")
                .replace("\n", " ")
            )
            data_json = redact_secrets(
                json.dumps(safe_event, ensure_ascii=False, separators=(",", ":"))
            )
            yield f"id: {idx}\nevent: {event_name}\ndata: {data_json}\n\n"

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
