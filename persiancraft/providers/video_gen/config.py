"""Declarative catalog loader with SSRF-validated PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from persiancraft.core.security import SecurityViolationError, validate_external_url
from persiancraft.core.settings import Settings
from persiancraft.providers.video_gen.models import VideoProvidersCatalog

OVERRIDE_ENV_VAR = "PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE"
_HTTPS_ONLY_PORTS: frozenset[int] = frozenset({443})


def _deep_merge_dict(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dict(merged[key], val)
        else:
            merged[key] = val
    return merged


def _parse_override_payload(raw_override: str) -> dict[str, Any]:
    cleaned = raw_override.strip()
    if not cleaned:
        return {}
    if cleaned.startswith(("{", "[")):
        parsed = json.loads(cleaned)
    else:
        candidate = Path(cleaned)
        if not candidate.is_file():
            raise ValueError(f"{OVERRIDE_ENV_VAR} file does not exist: {cleaned}")
        parsed = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"{OVERRIDE_ENV_VAR} payload must be a JSON object")
    return parsed


def _validate_override_base_urls(
    override_payload: dict[str, Any],
    *,
    resolver: Callable[[str], Any] | None = None,
) -> None:
    """Enforce strict HTTPS port-443 SSRF validation on every overridden base_url."""
    providers_patch = override_payload.get("providers")
    if not isinstance(providers_patch, dict):
        return
    for provider_id, pdata in providers_patch.items():
        if not isinstance(pdata, dict):
            continue
        raw_base = pdata.get("base_url")
        if raw_base is None:
            continue
        if not isinstance(raw_base, str) or not raw_base.strip():
            raise SecurityViolationError(
                f"Override base_url for provider '{provider_id}' must be a non-empty HTTPS URL"
            )
        validate_external_url(
            raw_base,
            resolver=resolver,
            allowed_ports=_HTTPS_ONLY_PORTS,
        )


def load_video_providers_catalog(
    settings: Settings,
    *,
    catalog_path: Path | None = None,
    override_raw: str | None = None,
    resolver: Callable[[str], Any] | None = None,
) -> VideoProvidersCatalog:
    """Load config/video_providers.json and merge SSRF-validated env overrides."""
    path = catalog_path or (settings.resolved_config_dir() / "video_providers.json")
    raw_data: dict[str, Any] = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("video_providers.json root must be a JSON object")
        raw_data = loaded

    env_override = (
        override_raw if override_raw is not None else os.environ.get(OVERRIDE_ENV_VAR, "")
    )
    if env_override and env_override.strip():
        override_payload = _parse_override_payload(env_override)
        _validate_override_base_urls(override_payload, resolver=resolver)
        raw_data = _deep_merge_dict(raw_data, override_payload)

    # Normalize each provider entry to ensure `id` matches its dict key
    providers_raw = raw_data.get("providers")
    if isinstance(providers_raw, dict):
        normalized_providers: dict[str, Any] = {}
        for pid, pcfg in providers_raw.items():
            if isinstance(pcfg, dict):
                entry = dict(pcfg)
                explicit_id = entry.get("id")
                if explicit_id is not None and str(explicit_id) != pid:
                    raise ValueError(
                        f"Video provider catalog key '{pid}' does not match "
                        f"explicit provider id '{explicit_id}'"
                    )
                entry.setdefault("id", pid)
                normalized_providers[pid] = entry
        raw_data["providers"] = normalized_providers

    return VideoProvidersCatalog.model_validate(raw_data)
