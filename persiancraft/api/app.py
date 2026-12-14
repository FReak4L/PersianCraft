"""FastAPI application factory for PersianCraft Studio Control Plane."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import math
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from persiancraft import __version__
from persiancraft.api.errors import CodedHTTPException, coded_http_exception_handler
from persiancraft.api.routers import (
    audio,
    auth,
    brand_kits,
    campaigns,
    health,
    jobs,
    projects,
    video_providers,
)
from persiancraft.api.routers import (
    plugins as plugins_router,
)
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
    build_container,
)
from persiancraft.core.ledger import CreditGovernorError, QuotaCapExceededError
from persiancraft.core.observability import (
    MetricsRegistry,
    bind_log_context,
    clear_log_context,
    ensure_structured_logging,
    is_loopback_client,
    is_loopback_request_allowed,
    validate_or_generate_request_id,
)
from persiancraft.core.security import SecurityViolationError, redact_secrets, redact_value
from persiancraft.core.settings import Settings
from persiancraft.providers.video_gen.resilience import CircuitBreakerOpenError
from persiancraft.web import INDEX_HTML, STATIC_DIR

logger = logging.getLogger(__name__)


def _resolve_static_dir() -> Path:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    return STATIC_DIR


async def _run_cas_gc(container: StudioContainer) -> None:
    """Invoke audio CAS GC off-loop, passing unpin_hook_after_days=30 when supported."""
    gc_unreferenced = getattr(container.cas, "gc_unreferenced", None)
    if not callable(gc_unreferenced):
        return
    try:
        sig = inspect.signature(gc_unreferenced)
        supports_unpin = "unpin_hook_after_days" in sig.parameters or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        supports_unpin = False
    if supports_unpin:
        await asyncio.to_thread(gc_unreferenced, unpin_hook_after_days=30)
    else:
        await asyncio.to_thread(gc_unreferenced)


async def _run_maintenance_tick(container: StudioContainer) -> None:
    """Run one non-blocking maintenance cycle (CAS/video CAS GC, log prune, reconcile, WAL)."""
    shutdown_evt = getattr(container, "shutdown_event", None)
    shutting_down = shutdown_evt is not None and shutdown_evt.is_set()

    if not shutting_down:
        await _run_cas_gc(container)

        should_gc_video_cas = bool(getattr(container, "has_video_cas", False))
        if not should_gc_video_cas:
            resolved_vcas_dir = getattr(container.settings, "resolved_video_cas_dir", None)
            if callable(resolved_vcas_dir):
                video_cas_dir: Any = resolved_vcas_dir()
                is_dir_fn = getattr(video_cas_dir, "is_dir", None)
                if callable(is_dir_fn):
                    should_gc_video_cas = bool(await asyncio.to_thread(is_dir_fn))
        if should_gc_video_cas:
            gc_video_cas = getattr(container.video_cas, "gc_lru_ttl", None)
            if callable(gc_video_cas):
                vcas_cap = int(
                    getattr(
                        container.settings,
                        "video_cas_max_total_bytes",
                        2 * 1024 * 1024 * 1024,
                    )
                )
                try:
                    sig = inspect.signature(gc_video_cas)
                    accepts_cap = "max_total_bytes" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                except (TypeError, ValueError):
                    accepts_cap = False
                if accepts_cap:
                    await asyncio.to_thread(gc_video_cas, max_total_bytes=vcas_cap)
                else:
                    await asyncio.to_thread(gc_video_cas)

        prune_old_logs = getattr(container.db, "prune_old_logs", None)
        if callable(prune_old_logs):
            await asyncio.to_thread(prune_old_logs)

        reconcile_stale = getattr(container.ledger, "reconcile_stale_reservations", None)
        reconcile_unknown = getattr(container.ledger, "reconcile_unknown_outcomes", None)
        if callable(reconcile_stale) or callable(reconcile_unknown):

            def _reconcile_all() -> None:
                if callable(reconcile_stale):
                    reconcile_stale()
                if callable(reconcile_unknown):
                    reconcile_unknown()

            executor = getattr(container, "_videogen_db_executor", None)
            with contextlib.suppress(RuntimeError):
                if executor is not None:
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(executor, _reconcile_all)
                else:
                    await asyncio.to_thread(_reconcile_all)

    wal_checkpoint = getattr(container.db, "wal_checkpoint", None)
    if callable(wal_checkpoint):
        await asyncio.to_thread(wal_checkpoint, "TRUNCATE")


_DEFAULT_SECURITY_HEADERS: tuple[tuple[bytes, bytes], ...] = (
    (b"x-content-type-options", b"nosniff"),
    (b"x-frame-options", b"DENY"),
    (b"referrer-policy", b"no-referrer"),
)


def _compute_retry_after_seconds(exc: Exception) -> int:
    """Compute RFC 9110 §15.6.4 positive integer Retry-After delay-seconds."""
    raw_retry = getattr(exc, "retry_after_s", None)
    if raw_retry is None or isinstance(raw_retry, bool):
        return 1
    try:
        parsed = float(raw_retry)
    except (TypeError, ValueError):
        return 1
    if not math.isfinite(parsed) or parsed <= 0:
        return 1
    return max(1, math.ceil(parsed))


def _redacted_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    """Serialize Pydantic ValidationError without raw input values and scrub secrets."""
    raw_errors = json.loads(exc.json(include_url=False, include_input=False))
    redacted = redact_value(raw_errors)
    return redacted if isinstance(redacted, list) else []


def _error_response_headers(
    request: Request,
    *,
    extra: dict[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    req_id: Any = getattr(request.state, "request_id", None)
    if not isinstance(req_id, str) or not req_id:
        req_id = validate_or_generate_request_id(request.headers.get("x-request-id"))
    headers: dict[str, str] = {
        "X-Request-Id": req_id,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
    }
    if extra:
        headers.update(extra)
    return req_id, headers


class _RequestBodyTooLargeError(Exception):
    """Raised when a streaming/chunked HTTP request body exceeds max_http_body_bytes."""


class _ObservabilityASGIMiddleware:
    """Pure ASGI middleware for request-ID, global body-size cap, security headers, and metrics.

    Unlike ``BaseHTTPMiddleware``, a pure ASGI wrapper remains active across the
    entire lifetime of a ``StreamingResponse`` (e.g. SSE job-event streams), so
    ``persiancraft_active_requests`` and request duration reflect full body
    completion or stream failure/cancellation.
    """

    def __init__(
        self,
        app: ASGIApp,
        metrics: MetricsRegistry,
        *,
        max_body_bytes: int = 16 * 1024 * 1024,
    ) -> None:
        self.app = app
        self.metrics = metrics
        self.max_body_bytes = max(1024, int(max_body_bytes))

    @staticmethod
    async def _emit_json_error(
        send_fn: Send,
        *,
        status_code: int,
        payload: dict[str, Any],
    ) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        await send_fn(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send_fn({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_req_id: str | None = None
        content_lengths: list[int] = []
        invalid_content_length = False
        for raw_key, raw_val in scope.get("headers") or ():
            low_key = raw_key.lower()
            if low_key == b"x-request-id" and raw_req_id is None:
                raw_req_id = raw_val.decode("latin-1", errors="ignore")
            elif low_key == b"content-length":
                text_val = raw_val.decode("latin-1", errors="ignore").strip()
                try:
                    parsed = int(text_val)
                except ValueError:
                    parsed = -1
                if parsed < 0:
                    invalid_content_length = True
                else:
                    content_lengths.append(parsed)

        request_id = validate_or_generate_request_id(raw_req_id)
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = request_id

        bind_log_context(request_id=request_id)
        self.metrics.inc_active_requests()
        started = time.perf_counter()
        status_code = 500
        response_started = False
        response_completed = False
        client_disconnected = False
        received_bytes = 0
        body_limit_exceeded = False

        async def receive_wrapper() -> Message:
            nonlocal client_disconnected, received_bytes, body_limit_exceeded
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                client_disconnected = True
            elif msg_type == "http.request":
                received_bytes += len(message.get("body") or b"")
                if received_bytes > self.max_body_bytes:
                    body_limit_exceeded = True
                    raise _RequestBodyTooLargeError
            return message

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code, response_started, response_completed
            if body_limit_exceeded:
                return
            msg_type = message.get("type")
            if msg_type == "http.response.start":
                response_started = True
                status_code = int(message.get("status", 500))
                raw_headers = list(message.get("headers") or ())
                filtered = [
                    (k, v) for (k, v) in raw_headers if k.lower() != b"x-request-id"
                ]
                filtered.append((b"x-request-id", request_id.encode("ascii")))
                present_keys = {k.lower() for k, _ in filtered}
                for sec_key, sec_val in _DEFAULT_SECURITY_HEADERS:
                    if sec_key not in present_keys:
                        filtered.append((sec_key, sec_val))
                message = {**message, "headers": filtered}
            elif msg_type == "http.response.body" and not message.get("more_body", False):
                response_completed = True
            await send(message)

        try:
            if invalid_content_length or len(set(content_lengths)) > 1:
                detail = (
                    "Conflicting Content-Length headers"
                    if len(set(content_lengths)) > 1
                    else "Invalid Content-Length header"
                )
                await self._emit_json_error(
                    send_wrapper,
                    status_code=400,
                    payload={"detail": detail, "request_id": request_id},
                )
                return

            if content_lengths and content_lengths[0] > self.max_body_bytes:
                await self._emit_json_error(
                    send_wrapper,
                    status_code=413,
                    payload={
                        "detail": f"Request body exceeds limit of {self.max_body_bytes} bytes",
                        "max_bytes": self.max_body_bytes,
                        "request_id": request_id,
                    },
                )
                return

            try:
                await self.app(scope, receive_wrapper, send_wrapper)
            except _RequestBodyTooLargeError:
                body_limit_exceeded = True

            if body_limit_exceeded and not response_started:
                body_limit_exceeded = False
                await self._emit_json_error(
                    send_wrapper,
                    status_code=413,
                    payload={
                        "detail": f"Request body exceeds limit of {self.max_body_bytes} bytes",
                        "max_bytes": self.max_body_bytes,
                        "request_id": request_id,
                    },
                )
        except BaseException as exc:
            if isinstance(exc, ClientDisconnect):
                client_disconnected = True
            if not response_started or not response_completed:
                if client_disconnected and (not response_started or status_code < 500):
                    status_code = 499
                else:
                    status_code = 500
            raise
        finally:
            if not response_completed:
                if client_disconnected and (not response_started or status_code < 500):
                    status_code = 499
                elif response_started and status_code < 500:
                    status_code = 500
            duration = time.perf_counter() - started
            route = scope.get("route")
            route_path = getattr(route, "path", None)
            path_template = (
                route_path if isinstance(route_path, str) and route_path else "unmatched"
            )
            self.metrics.record_http_request(
                method=str(scope.get("method") or "OTHER"),
                path_template=path_template,
                status_code=status_code,
                duration_seconds=duration,
            )
            self.metrics.dec_active_requests()
            clear_log_context()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a standalone, ML-free (<70 MiB idle) FastAPI control plane."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        ensure_structured_logging()
        container = build_container(cfg)
        app.state.container = container
        await _run_cas_gc(container)

        async def _periodic_maintenance() -> None:
            interval_s = max(5.0, float(getattr(cfg, "maintenance_interval_seconds", 300.0)))
            while True:
                await asyncio.sleep(interval_s)
                try:
                    await _run_maintenance_tick(container)
                except Exception:  # pragma: no cover - defensive background isolation
                    logger.warning("Periodic maintenance tick failed", exc_info=True)

        maintenance_task = asyncio.create_task(
            _periodic_maintenance(),
            name="persiancraft-maintenance",
        )
        app.state.maintenance_task = maintenance_task
        try:
            yield
        finally:
            maintenance_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await maintenance_task
            wal_checkpoint = getattr(container.db, "wal_checkpoint", None)
            if callable(wal_checkpoint):
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(wal_checkpoint, "TRUNCATE")
            await container.aclose()

    is_prod = cfg.env == "production"
    app = FastAPI(
        title=cfg.app_name,
        version=__version__,
        description="Ultra-modular standalone Persian-first Shorts Studio Control Plane",
        lifespan=lifespan,
        docs_url=None if is_prod else "/docs",
        redoc_url=None if is_prod else "/redoc",
        openapi_url=None if is_prod else "/openapi.json",
    )
    ensure_structured_logging()
    app.state.metrics = MetricsRegistry()

    app.add_exception_handler(CodedHTTPException, coded_http_exception_handler)

    @app.exception_handler(SecurityViolationError)
    async def security_violation_handler(
        request: Request,
        exc: SecurityViolationError,
    ) -> Response:
        req_id, headers = _error_response_headers(request)
        detail = redact_secrets(str(exc)) or "Security validation failed"
        return JSONResponse(
            status_code=400,
            content={"detail": detail, "request_id": req_id},
            headers=headers,
        )

    @app.exception_handler(ProjectNotFoundError)
    async def project_not_found_handler(
        request: Request,
        exc: ProjectNotFoundError,
    ) -> Response:
        req_id, headers = _error_response_headers(request)
        detail = redact_secrets(str(exc)) or "Project not found"
        return JSONResponse(
            status_code=404,
            content={"detail": detail, "request_id": req_id},
            headers=headers,
        )

    @app.exception_handler(MissingProjectReferenceError)
    async def missing_project_reference_handler(
        request: Request,
        exc: MissingProjectReferenceError,
    ) -> Response:
        req_id, headers = _error_response_headers(request)
        detail = redact_secrets(str(exc)) or "Referenced project resource not found"
        return JSONResponse(
            status_code=422,
            content={"detail": detail, "request_id": req_id},
            headers=headers,
        )

    @app.exception_handler(CreditGovernorError)
    async def credit_governor_error_handler(
        request: Request,
        exc: CreditGovernorError,
    ) -> Response:
        status_code = 429 if isinstance(exc, QuotaCapExceededError) else 402
        req_id, headers = _error_response_headers(request)
        detail = redact_secrets(str(exc)) or "Credit governor rejected request"
        return JSONResponse(
            status_code=status_code,
            content={"detail": detail, "request_id": req_id},
            headers=headers,
        )

    @app.exception_handler(CircuitBreakerOpenError)
    async def circuit_breaker_open_handler(
        request: Request,
        exc: CircuitBreakerOpenError,
    ) -> Response:
        retry_after_s = _compute_retry_after_seconds(exc)
        req_id, headers = _error_response_headers(
            request,
            extra={"Retry-After": str(retry_after_s)},
        )
        detail = redact_secrets(str(exc)) or "Upstream provider circuit breaker is open"
        return JSONResponse(
            status_code=503,
            content={
                "detail": detail,
                "retry_after_s": retry_after_s,
                "request_id": req_id,
            },
            headers=headers,
        )

    @app.exception_handler(ValidationError)
    async def validation_error_handler(request: Request, exc: ValidationError) -> Response:
        req_id, headers = _error_response_headers(request)
        return JSONResponse(
            status_code=422,
            content={
                "detail": _redacted_validation_errors(exc),
                "request_id": req_id,
            },
            headers=headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, _exc: Exception) -> Response:
        req_id, headers = _error_response_headers(request)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal Server Error", "request_id": req_id},
            headers=headers,
        )

    app.add_middleware(
        _ObservabilityASGIMiddleware,
        metrics=app.state.metrics,
        max_body_bytes=cfg.max_http_body_bytes,
    )

    static_dir = _resolve_static_dir()
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_admin_shell() -> FileResponse:
        return FileResponse(
            INDEX_HTML,
            media_type="text/html; charset=utf-8",
            headers={
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
            },
        )

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics(request: Request) -> Response:
        client_host = request.client.host if request.client else None
        if not is_loopback_client(client_host) or not is_loopback_request_allowed(
            client_host,
            x_forwarded_for=request.headers.get("x-forwarded-for"),
            x_real_ip=request.headers.get("x-real-ip"),
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "Forbidden: /metrics is restricted to loopback clients"},
            )
        return PlainTextResponse(
            app.state.metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(plugins_router.router)
    app.include_router(brand_kits.router)
    app.include_router(campaigns.router)
    app.include_router(projects.router)
    app.include_router(audio.router)
    app.include_router(jobs.router)
    app.include_router(video_providers.router)
    return app
