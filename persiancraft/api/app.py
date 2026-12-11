"""FastAPI application factory for PersianCraft Studio Control Plane."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from persiancraft.api.routers import (
    audio,
    auth,
    brand_kits,
    campaigns,
    health,
    hooks,
    jobs,
    projects,
)
from persiancraft.api.routers import (
    plugins as plugins_router,
)
from persiancraft.core.container import build_container
from persiancraft.core.observability import (
    MetricsRegistry,
    bind_log_context,
    clear_log_context,
    is_loopback_client,
    is_loopback_request_allowed,
    validate_or_generate_request_id,
)
from persiancraft.core.settings import Settings
from persiancraft.web import INDEX_HTML, STATIC_DIR


def _resolve_static_dir() -> Path:
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    return STATIC_DIR


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a standalone, ML-free (<70 MiB idle) FastAPI control plane."""
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        app.state.container = build_container(cfg)
        yield
        app.state.container.db.wal_checkpoint()

    app = FastAPI(
        title=cfg.app_name,
        version="0.1.0",
        description="Ultra-modular standalone Persian-first Shorts Studio Control Plane",
        lifespan=lifespan,
    )
    app.state.metrics = MetricsRegistry()

    @app.middleware("http")
    async def observability_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        metrics: MetricsRegistry = app.state.metrics
        request_id = validate_or_generate_request_id(request.headers.get("x-request-id"))
        bind_log_context(request_id=request_id)
        metrics.inc_active_requests()
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-Id"] = request_id
            return response
        finally:
            duration = time.perf_counter() - started
            route = request.scope.get("route")
            route_path = getattr(route, "path", None)
            path_template = (
                route_path if isinstance(route_path, str) and route_path else "unmatched"
            )
            metrics.record_http_request(
                method=request.method,
                path_template=path_template,
                status_code=status_code,
                duration_seconds=duration,
            )
            metrics.dec_active_requests()
            clear_log_context()

    @app.middleware("http")
    async def add_security_headers(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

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
    app.include_router(hooks.router)
    app.include_router(jobs.router)
    return app


app = create_app()
