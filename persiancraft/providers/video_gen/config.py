"""Declarative catalog loader with SSRF-validated PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE."""

from __future__ import annotations

import ipaddress
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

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


def _validate_extra_urls(
    provider_id: str,
    mapping: dict[str, Any],
    *,
    resolver: Callable[[str], Any] | None = None,
) -> None:
    """Validate every non-null `*_url` value in an overridden `extra` dict (recursively)."""
    for key, val in mapping.items():
        if isinstance(val, dict):
            _validate_extra_urls(provider_id, val, resolver=resolver)
            continue
        if isinstance(key, str) and key.lower().endswith("_url") and val is not None:
            if not isinstance(val, str) or not val.strip():
                raise SecurityViolationError(
                    f"Override extra.{key} for provider '{provider_id}' must be a non-empty "
                    "HTTPS URL"
                )
            validate_external_url(
                val,
                resolver=resolver,
                allowed_ports=_HTTPS_ONLY_PORTS,
            )


def _validate_allowlist_host(
    provider_id: str,
    host_entry: Any,
    *,
    resolver: Callable[[str], Any] | None = None,
) -> None:
    """Validate a single overridden `base_url_allowlist` host entry via SSRF guard."""
    if not isinstance(host_entry, str) or not host_entry.strip():
        raise SecurityViolationError(
            f"Override base_url_allowlist entry for provider '{provider_id}' must be a "
            "non-empty hostname"
        )
    cleaned = host_entry.strip()
    if (
        "://" in cleaned
        or any(ch in cleaned for ch in ("/", "?", "#", "@", "\\", "%"))
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 0x7F for ch in cleaned)
    ):
        raise SecurityViolationError(
            f"Invalid host '{cleaned}' in overridden base_url_allowlist for '{provider_id}'"
        )
    probe_url: str
    if ":" in cleaned:
        stripped_ip = cleaned.strip("[]")
        try:
            ipaddress.ip_address(stripped_ip)
            probe_url = f"https://[{stripped_ip}]"
        except ValueError:
            # Host with explicit port (e.g. api.fal.ai:8443) is invalid in hostname allowlist
            raise SecurityViolationError(
                f"Port or colon forbidden in overridden base_url_allowlist host '{cleaned}' "
                f"for provider '{provider_id}'"
            ) from None
    else:
        if "[" in cleaned or "]" in cleaned:
            raise SecurityViolationError(
                f"Invalid bracketed host '{cleaned}' in overridden base_url_allowlist "
                f"for provider '{provider_id}'"
            )
        probe_url = f"https://{cleaned}"
    try:
        parsed = urlparse(probe_url)
        parsed_port = parsed.port
    except ValueError as exc:
        raise SecurityViolationError(
            f"Invalid host '{cleaned}' in overridden base_url_allowlist "
            f"for provider '{provider_id}': {exc}"
        ) from exc
    if parsed_port is not None:
        raise SecurityViolationError(
            f"Port forbidden in overridden base_url_allowlist host '{cleaned}' "
            f"for provider '{provider_id}'"
        )
    validate_external_url(
        probe_url,
        resolver=resolver,
        allowed_ports=_HTTPS_ONLY_PORTS,
    )


def _validate_override_base_urls(
    override_payload: dict[str, Any],
    *,
    resolver: Callable[[str], Any] | None = None,
) -> None:
    """Enforce strict HTTPS port-443 SSRF validation on overridden URLs and allowlist hosts."""
    providers_patch = override_payload.get("providers")
    if not isinstance(providers_patch, dict):
        return
    for provider_id, pdata in providers_patch.items():
        if not isinstance(pdata, dict):
            continue
        raw_base = pdata.get("base_url")
        if raw_base is not None:
            if not isinstance(raw_base, str) or not raw_base.strip():
                raise SecurityViolationError(
                    f"Override base_url for provider '{provider_id}' must be a non-empty HTTPS URL"
                )
            validate_external_url(
                raw_base,
                resolver=resolver,
                allowed_ports=_HTTPS_ONLY_PORTS,
            )

        raw_extra = pdata.get("extra")
        if isinstance(raw_extra, dict):
            _validate_extra_urls(provider_id, raw_extra, resolver=resolver)

        if "base_url_allowlist" in pdata and pdata["base_url_allowlist"] is not None:
            raw_allowlist = pdata["base_url_allowlist"]
            if not isinstance(raw_allowlist, list):
                raise SecurityViolationError(
                    f"Override base_url_allowlist for provider '{provider_id}' must be a list"
                )
            for host_entry in raw_allowlist:
                _validate_allowlist_host(provider_id, host_entry, resolver=resolver)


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
