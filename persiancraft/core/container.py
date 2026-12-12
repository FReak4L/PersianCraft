"""Dependency-injected runtime container assembling all PersianCraft Studio subsystems."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core import security as security_mod
from persiancraft.core.cas import ContentAddressableStore
from persiancraft.core.db import Database
from persiancraft.core.domain import PluginKind
from persiancraft.core.governor import ResourceGovernor
from persiancraft.core.hooks import HookBus, HookEvent
from persiancraft.core.ledger import CreditLedger
from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import (
    SecretRedactingFilter,
    register_runtime_secret,
    set_revocation_store,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.builtin import register_builtin_plugins


def _build_default_http_client() -> httpx.AsyncClient:
    """Create the shared lifespan-managed httpx.AsyncClient connection pool."""
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        timeout=httpx.Timeout(30.0),
    )


@dataclass
class StudioContainer:
    """Single clean composition root for API, CLI, and test suites."""

    settings: Settings
    db: Database
    registry: PluginRegistry
    hooks: HookBus
    ledger: CreditLedger
    cas: ContentAddressableStore
    governor: ResourceGovernor
    compositor: CompositionGraphBuilder
    linter: ProjectLinter
    http_client: httpx.AsyncClient = field(default_factory=_build_default_http_client)

    def safe_zones_path(self) -> Path:
        return self.settings.resolved_config_dir() / "safe_zones.json"

    def overlay_presets_path(self) -> Path:
        return self.settings.resolved_config_dir() / "overlay_presets.json"

    def runtime_profiles_path(self) -> Path:
        return self.settings.resolved_config_dir() / "runtime_profiles.json"

    def load_json_config(self, filename: str) -> dict[str, Any]:
        path = self.settings.resolved_config_dir() / filename
        if not path.is_file():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    async def aclose(self) -> None:
        """Idempotently close shared HTTP pool, DB connections, and DNS executor."""
        if not self.http_client.is_closed:
            await self.http_client.aclose()
        close_all = getattr(self.db, "close_all", None)
        if callable(close_all):
            result = close_all()
            if inspect.isawaitable(result):
                await result
        shutdown_dns = getattr(security_mod, "shutdown_dns_executor", None)
        if callable(shutdown_dns):
            result = shutdown_dns()
            if inspect.isawaitable(result):
                await result


def build_container(settings: Settings | None = None) -> StudioContainer:
    """Instantiate and wire all modular subsystems deterministically."""
    cfg = settings or Settings()

    # Register active secrets with the redactor so they can never leak into logs/SSE.
    api_key = cfg.get_elevenlabs_api_key()
    if api_key:
        register_runtime_secret(api_key)
    session_secret = cfg.get_session_secret()
    if session_secret:
        register_runtime_secret(session_secret)
    admin_password_hash = cfg.get_admin_password_hash()
    if admin_password_hash:
        register_runtime_secret(admin_password_hash)

    # Install secret redaction filter on package, root, uvicorn & httpx loggers AND handlers
    # so propagated or non-propagated records (e.g. uvicorn.access, httpx) are always redacted.
    for logger_name in (
        "persiancraft",
        "",
        "uvicorn",
        "uvicorn.access",
        "uvicorn.error",
        "httpx",
    ):
        target_logger = logging.getLogger(logger_name) if logger_name else logging.getLogger()
        if not any(isinstance(f, SecretRedactingFilter) for f in target_logger.filters):
            target_logger.addFilter(SecretRedactingFilter())
        for handler in target_logger.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
                handler.addFilter(SecretRedactingFilter())

    cfg.resolved_data_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_cas_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_uploads_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_backups_dir().mkdir(parents=True, exist_ok=True)

    db = Database(cfg.resolved_db_path())
    set_revocation_store(db)
    http_client = _build_default_http_client()
    registry = PluginRegistry()
    register_builtin_plugins(registry, cfg)

    # Wire shared lifespan-managed httpx.AsyncClient into supporting voice providers.
    for manifest in registry.list_manifests(kind=PluginKind.VOICE, enabled_only=False):
        plugin = registry.get(manifest.id)
        set_http_client = getattr(plugin, "set_http_client", None)
        if callable(set_http_client):
            set_http_client(http_client)

    hooks = HookBus()
    ledger = CreditLedger(db, cfg)
    cas = ContentAddressableStore(cfg.resolved_cas_dir(), db)
    governor = ResourceGovernor(cfg, db)

    # Wire warm tiny-ava-v2 auto-eviction into ResourceGovernor before any heavy lock.
    for plugin in registry.resolve_chain(PluginKind.VOICE):
        evict_fn = getattr(plugin, "evict", None)
        if callable(evict_fn):
            governor.register_evictable_cache(plugin.manifest.id, evict_fn)

    # Subscribe built-in non-intrusive audit hook on audio commit & composition.
    async def _audit_compose(payload: dict[str, Any]) -> dict[str, Any]:
        project_id = payload.get("project_id")
        if project_id:
            await asyncio.to_thread(
                db.append_audit_log,
                "system",
                "compose_layers",
                target=str(project_id),
                detail={
                    "layer_count": payload.get("layer_count", 0),
                    "paid_placement": bool(payload.get("auto_paid_placement_triggered")),
                },
            )
        return payload

    hooks.subscribe(
        HookEvent.AFTER_COMPOSE_LAYERS,
        "builtin_audit_compose",
        _audit_compose,
        priority=900,
        critical=False,
        description="Records deterministic layer composition audit metadata.",
    )

    linter_rules_path = cfg.resolved_config_dir() / "linter_rules.json"
    linter_rules = (
        json.loads(linter_rules_path.read_text(encoding="utf-8"))
        if linter_rules_path.is_file()
        else None
    )

    return StudioContainer(
        settings=cfg,
        db=db,
        registry=registry,
        hooks=hooks,
        ledger=ledger,
        cas=cas,
        governor=governor,
        compositor=CompositionGraphBuilder(),
        linter=ProjectLinter(rules=linter_rules),
        http_client=http_client,
    )
