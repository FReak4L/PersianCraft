"""FastAPI application factory for PersianCraft Studio Control Plane."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse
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
