"""Strict allowlisted dynamic registry loader for modular AI Video-Gen adapters."""

from __future__ import annotations

import importlib
import logging
import re
from pathlib import Path
from weakref import WeakKeyDictionary

from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import SecurityViolationError, register_runtime_secret
from persiancraft.core.settings import Settings
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import VideoProviderConfig, VideoProvidersCatalog

logger = logging.getLogger(__name__)

ALLOWED_ADAPTER_MODULE_PREFIX = "persiancraft.providers.video_gen.providers."
_RETIRED_BUILTIN_PROVIDER_IDS: frozenset[str] = frozenset({"jenca"})
_RETIRED_BUILTIN_ADAPTER_MODULES: frozenset[str] = frozenset(
    {"persiancraft.providers.video_gen.providers.jenca"}
)
_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SAFE_MODULE_RE = re.compile(r"^[A-Za-z0-9_.]+$")
_CATALOG_BY_REGISTRY: WeakKeyDictionary[PluginRegistry, VideoProvidersCatalog] = (
    WeakKeyDictionary()
)


def _validate_adapter_path(adapter_module: str, adapter_class: str) -> None:
    if (
        not isinstance(adapter_module, str)
        or not adapter_module.startswith(ALLOWED_ADAPTER_MODULE_PREFIX)
        or ".." in adapter_module
        or not _SAFE_MODULE_RE.fullmatch(adapter_module)
    ):
        raise SecurityViolationError(
            f"Adapter module '{adapter_module}' is outside allowlist "
            f"'{ALLOWED_ADAPTER_MODULE_PREFIX}*'"
        )
    if not isinstance(adapter_class, str) or not _SAFE_IDENT_RE.fullmatch(adapter_class):
        raise SecurityViolationError(f"Invalid adapter class identifier '{adapter_class}'")


def load_video_gen_plugins(
    registry: PluginRegistry,
    settings: Settings,
    *,
    catalog_path: Path | None = None,
) -> list[BaseVideoGenAdapter]:
    """Load declared video_gen adapters from config/video_providers.json and register them."""
    catalog = load_video_providers_catalog(settings, catalog_path=catalog_path)
    loaded: list[BaseVideoGenAdapter] = []
    active_providers: dict[str, VideoProviderConfig] = {}
    skipped_retired_ids: set[str] = set()

    for provider_id, cfg in catalog.providers.items():
        _validate_adapter_path(cfg.adapter_module, cfg.adapter_class)
        if (
            provider_id.strip().lower() in _RETIRED_BUILTIN_PROVIDER_IDS
            or cfg.adapter_module in _RETIRED_BUILTIN_ADAPTER_MODULES
        ):
            skipped_retired_ids.add(provider_id.strip().lower())
            logger.warning(
                "Skipping retired built-in video_gen provider '%s' (module '%s'); "
                "remove this entry from your video_providers catalog or "
                "PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE and replace any stale "
                "routing_policy.default_cloud_provider='%s' reference",
                provider_id,
                cfg.adapter_module,
                provider_id,
            )
            continue
        try:
            existing_plugin = registry.get(provider_id)
        except KeyError:
            existing_plugin = None
        if existing_plugin is not None and not isinstance(existing_plugin, BaseVideoGenAdapter):
            raise SecurityViolationError(
                f"Video provider '{provider_id}' collides with existing non-video plugin"
            )
        module = importlib.import_module(cfg.adapter_module)
        cls = getattr(module, cfg.adapter_class, None)
        if cls is None or not isinstance(cls, type) or not issubclass(cls, BaseVideoGenAdapter):
            raise SecurityViolationError(
                f"Adapter '{cfg.adapter_module}.{cfg.adapter_class}' for '{provider_id}' "
                "must subclass BaseVideoGenAdapter"
            )
        adapter = cls(config=cfg, settings=settings)
        api_key = adapter.get_api_key()
        if api_key:
            register_runtime_secret(api_key)
        registry.register(adapter, replace=True)
        loaded.append(adapter)
        active_providers[provider_id] = cfg

    routing_policy = catalog.routing_policy
    default_cloud = routing_policy.default_cloud_provider.strip()
    if default_cloud not in active_providers and (
        default_cloud.lower() in _RETIRED_BUILTIN_PROVIDER_IDS
        or default_cloud.lower() in skipped_retired_ids
    ):
        enabled_cloud = [
            pid
            for pid, pcfg in active_providers.items()
            if pcfg.billing_mode == "paid_cloud" and pcfg.default_enabled
        ]
        all_cloud = [
            pid for pid, pcfg in active_providers.items() if pcfg.billing_mode == "paid_cloud"
        ]
        if "wavespeed" in enabled_cloud:
            fallback_cloud = "wavespeed"
        elif enabled_cloud:
            fallback_cloud = enabled_cloud[0]
        elif "wavespeed" in all_cloud:
            fallback_cloud = "wavespeed"
        elif all_cloud:
            fallback_cloud = all_cloud[0]
        else:
            fallback_cloud = ""
        logger.warning(
            "Catalog routing_policy.default_cloud_provider references retired built-in "
            "provider '%s'; falling back to '%s'. Replace routing_policy.default_cloud_provider "
            "in your video_providers catalog or PERSIANCRAFT_VIDEO_PROVIDERS_OVERRIDE "
            "(required for static routing when enable_dynamic_cost_routing=False)",
            default_cloud,
            fallback_cloud,
        )
        routing_policy = routing_policy.model_copy(
            update={"default_cloud_provider": fallback_cloud}
        )

    _CATALOG_BY_REGISTRY[registry] = catalog.model_copy(
        update={"providers": active_providers, "routing_policy": routing_policy}
    )
    return loaded


def get_registered_video_catalog(registry: PluginRegistry) -> VideoProvidersCatalog | None:
    """Return the startup-validated VideoProvidersCatalog snapshot attached to a registry."""
    return _CATALOG_BY_REGISTRY.get(registry)
