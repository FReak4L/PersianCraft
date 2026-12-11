"""Hot-swappable 9-Contract Plugin Management routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.domain import PluginKind
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import redact_secrets

router = APIRouter(prefix="/api/v1/plugins", tags=["plugins"])


class PluginConfigureRequest(BaseModel):
    enabled: bool | None = None
    priority: int | None = Field(default=None, ge=0, le=1000)
    config_patch: dict[str, Any] | None = None
    allow_non_commercial: bool = False


@router.get("")
def list_plugins(
    container: ContainerDep,
    _op: OperatorDep,
    kind: PluginKind | None = None,
    enabled_only: bool = False,
) -> dict:
    manifests = container.registry.list_manifests(kind=kind, enabled_only=enabled_only)
    return {"count": len(manifests), "plugins": [m.model_dump() for m in manifests]}


@router.get("/health")
def plugins_health(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    return {"health": container.registry.healthcheck_all()}


@router.patch("/{plugin_id}")
def configure_plugin(
    plugin_id: str,
    body: PluginConfigureRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    try:
        existing = container.registry.get(plugin_id)
    except PluginNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=redact_secrets(str(exc)),
        ) from exc

    is_non_commercial = existing.manifest.config.get("commercial_safe") is False
    if body.config_patch is not None:
        if is_non_commercial and body.config_patch.get("commercial_safe") is True:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot override commercial_safe=False on a non-commercial plugin",
            )
        if "rules_file" in body.config_patch:
            raw_rules_file = body.config_patch["rules_file"]
            if (
                not isinstance(raw_rules_file, str)
                or not raw_rules_file.strip()
                or "\x00" in raw_rules_file
            ):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="rules_file must be a non-empty relative path",
                )
            config_dir = container.settings.resolved_config_dir().resolve()
            try:
                resolved_rules = (config_dir / raw_rules_file).resolve()
            except (ValueError, OSError) as exc:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="Invalid rules_file path",
                ) from exc
            if not resolved_rules.is_relative_to(config_dir):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail="rules_file must resolve inside the config directory",
                )

    if body.enabled is True and is_non_commercial and not body.allow_non_commercial:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Plugin '{plugin_id}' is marked commercial_safe=False; "
                "pass allow_non_commercial=True to explicitly opt in"
            ),
        )

    try:
        updated = container.registry.configure(
            plugin_id,
            enabled=body.enabled,
            priority=body.priority,
            config_patch=body.config_patch,
        )
    except PluginNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=redact_secrets(str(exc)),
        ) from exc

    container.db.append_audit_log(
        operator,
        "configure_plugin",
        target=plugin_id,
        detail=body.model_dump(exclude_none=True),
    )
    return {"plugin": updated.model_dump()}
