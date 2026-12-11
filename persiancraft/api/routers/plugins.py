"""Hot-swappable 9-Contract Plugin Management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from persiancraft.api.deps import get_container, require_operator
from persiancraft.core.container import StudioContainer
from persiancraft.core.domain import PluginKind
from persiancraft.core.plugins import PluginNotFoundError

router = APIRouter(prefix="/api/v1/plugins", tags=["plugins"])


class PluginConfigureRequest(BaseModel):
    enabled: bool | None = None
    priority: int | None = Field(default=None, ge=0, le=1000)
    config_patch: dict[str, Any] | None = None


@router.get("")
def list_plugins(
    kind: PluginKind | None = None,
    enabled_only: bool = False,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    manifests = container.registry.list_manifests(kind=kind, enabled_only=enabled_only)
    return {"count": len(manifests), "plugins": [m.model_dump() for m in manifests]}


@router.get("/health")
def plugins_health(
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    return {"health": container.registry.healthcheck_all()}


@router.patch("/{plugin_id}")
def configure_plugin(
    plugin_id: str,
    body: PluginConfigureRequest,
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
) -> dict:
    try:
        updated = container.registry.configure(
            plugin_id,
            enabled=body.enabled,
            priority=body.priority,
            config_patch=body.config_patch,
        )
    except PluginNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    container.db.append_audit_log(
        operator,
        "configure_plugin",
        target=plugin_id,
        detail=body.model_dump(exclude_none=True),
    )
    return {"plugin": updated.model_dump()}
