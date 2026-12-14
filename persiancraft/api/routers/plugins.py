"""Hot-swappable 9-Contract Plugin Management routes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field, ValidationError

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core import capsules as capsules_mod
from persiancraft.core.domain import PluginKind
from persiancraft.core.persian_tones import list_tone_presets
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import redact_secrets, redact_value
from persiancraft.core.themes import list_theme_packs

router = APIRouter(prefix="/api/v1/plugins", tags=["plugins"])

_STUDIO_ASPECT_RATIOS: tuple[dict[str, Any], ...] = (
    {
        "id": "9:16",
        "width": 1080,
        "height": 1920,
        "label": "۹:۱۶ عمودی (Shorts/Reels)",
    },
    {
        "id": "16:9",
        "width": 1920,
        "height": 1080,
        "label": "۱۶:۹ افقی (YouTube/Aparat)",
    },
    {
        "id": "1:1",
        "width": 1080,
        "height": 1080,
        "label": "۱:۱ مربعی (Telegram/Feed)",
    },
    {
        "id": "4:5",
        "width": 1080,
        "height": 1350,
        "label": "۴:۵ فید اینستاگرام",
    },
)


def _load_safe_zones_catalog(config_dir: Path) -> dict[str, Any]:
    """Load parsed config/safe_zones.json cleanly with fallback {} if absent or unreadable."""
    resolved_dir = config_dir.resolve()
    candidate = (resolved_dir / "safe_zones.json").resolve()
    if not candidate.is_relative_to(resolved_dir) or not candidate.is_file():
        return {}
    try:
        raw = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


_IMMUTABLE_CONFIG_PATCH_KEYS: frozenset[str] = frozenset(
    {
        "commercial_safe",
        "license",
        "base_url",
        "base_url_allowlist",
        "adapter_module",
        "adapter_class",
        "api_key_env",
    }
)
_NON_COMMERCIAL_LICENSE_RE = re.compile(
    r"(?:^|[\s\-_/])nc(?:$|[\s\-_/])|non[- ]?commercial",
    re.IGNORECASE,
)


def _is_non_commercial_plugin(config: dict[str, Any]) -> bool:
    """Return True if a plugin declares commercial_safe=False or a non-commercial license."""
    if config.get("commercial_safe") is False:
        return True
    if config.get("commercial_safe") is True:
        return False
    raw_license = config.get("license")
    return isinstance(raw_license, str) and bool(_NON_COMMERCIAL_LICENSE_RE.search(raw_license))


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
) -> dict[str, Any]:
    manifests = container.registry.list_manifests(kind=kind, enabled_only=enabled_only)
    redacted: dict[str, Any] = redact_value(
        {"count": len(manifests), "plugins": [m.model_dump() for m in manifests]}
    )
    return redacted


@router.get("/health")
def plugins_health(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict[str, Any]:
    redacted: dict[str, Any] = redact_value({"health": container.registry.healthcheck_all()})
    return redacted


@router.get("/catalog")
def plugins_catalog(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict[str, Any]:
    """Read-only authenticated Studio v2.0 catalog delegating strictly to core modules."""
    config_dir = container.settings.resolved_config_dir()
    catalog: dict[str, Any] = {
        "themes": list_theme_packs(config_dir=config_dir),
        "capsules": capsules_mod.list_genre_capsules(config_dir=config_dir),
        "scenes": sorted(capsules_mod.REGISTERED_SCENE_TYPES),
        "tones": [tone.model_dump(mode="json") for tone in list_tone_presets()],
        "safe_zones": _load_safe_zones_catalog(config_dir),
        "aspect_ratios": [dict(item) for item in _STUDIO_ASPECT_RATIOS],
    }
    redacted: dict[str, Any] = redact_value(catalog)
    return redacted


@router.patch("/{plugin_id}")
def configure_plugin(
    plugin_id: str,
    body: PluginConfigureRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict[str, Any]:
    try:
        existing = container.registry.get(plugin_id)
    except PluginNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=redact_secrets(str(exc)),
        ) from exc

    if body.config_patch is not None:
        forbidden_keys = sorted(
            k for k in body.config_patch if str(k).strip().lower() in _IMMUTABLE_CONFIG_PATCH_KEYS
        )
        if forbidden_keys:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=(
                    f"{', '.join(forbidden_keys)} is immutable and cannot be modified "
                    "via config_patch"
                ),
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

    is_non_commercial = _is_non_commercial_plugin(existing.manifest.config)
    if (
        body.enabled is True
        and is_non_commercial
        and not body.allow_non_commercial
        and not container.settings.unrestricted_licenses
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Plugin '{plugin_id}' uses a non-commercial license and is blocked while "
                "unrestricted_licenses=False; pass allow_non_commercial=True or enable "
                "PERSIANCRAFT_UNRESTRICTED_LICENSES=true to opt in"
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
    except ValidationError as exc:
        raw_errors = json.loads(exc.json(include_url=False, include_input=False))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_value(raw_errors),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc

    # Keep runtime plugin instance permission synchronized with explicit PATCH opt-in/disable.
    if is_non_commercial and hasattr(existing, "allow_unrestricted_licenses"):
        plugin_obj = cast(Any, existing)
        if body.enabled is True and (
            body.allow_non_commercial or container.settings.unrestricted_licenses
        ):
            plugin_obj.allow_unrestricted_licenses = True
        elif body.enabled is False and not container.settings.unrestricted_licenses:
            plugin_obj.allow_unrestricted_licenses = False

    container.db.append_audit_log(
        operator,
        "configure_plugin",
        target=plugin_id,
        detail=redact_value(body.model_dump(exclude_none=True)),
    )
    redacted: dict[str, Any] = redact_value({"plugin": updated.model_dump()})
    return redacted
