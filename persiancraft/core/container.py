"""Dependency-injected runtime container assembling all PersianCraft Studio subsystems."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core import security as security_mod
from persiancraft.core.cas import ContentAddressableStore
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AdCampaignSpec,
    BrandKitSpec,
    PluginKind,
    ProjectSpecV1,
    validate_stored_project_json,
)
from persiancraft.core.governor import ResourceGovernor
from persiancraft.core.hooks import HookBus, HookEvent
from persiancraft.core.ledger import CreditLedger
from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import (
    SecretRedactingFilter,
    clear_revocation_store_if_matches,
    register_runtime_secret,
    sanitize_exception_message,
    set_revocation_store,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.builtin import register_builtin_plugins
from persiancraft.providers.video_gen.cas import VideoContentAddressableStore
from persiancraft.providers.video_gen.models import VideoProvidersCatalog
from persiancraft.providers.video_gen.registry import get_registered_video_catalog
from persiancraft.providers.video_gen.resilience import (
    SlidingWindowRateLimiter,
    VideoGenBulkheads,
)

logger = logging.getLogger(__name__)


class ProjectNotFoundError(LookupError):
    """Raised when a requested project_id does not exist in storage."""


class MissingProjectReferenceError(LookupError):
    """Raised when a project references a missing BrandKit or AdCampaign."""

    def __init__(self, ref_kind: str, ref_id: str) -> None:
        self.ref_kind = ref_kind
        self.ref_id = ref_id
        super().__init__(f"Referenced {ref_kind}_id '{ref_id}' not found")


def _normalize_optional_ref(value: str | None) -> str | None:
    """Normalize empty or whitespace-only reference IDs to None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def normalize_project_references(spec: ProjectSpecV1) -> ProjectSpecV1:
    """Normalize blank/whitespace brand_kit_id and ad_campaign_id references to None."""
    norm_bk_id = _normalize_optional_ref(spec.project_meta.brand_kit_id)
    norm_ad_id = _normalize_optional_ref(spec.project_meta.ad_campaign_id)
    if (
        norm_bk_id == spec.project_meta.brand_kit_id
        and norm_ad_id == spec.project_meta.ad_campaign_id
    ):
        return spec
    return spec.model_copy(
        update={
            "project_meta": spec.project_meta.model_copy(
                update={
                    "brand_kit_id": norm_bk_id,
                    "ad_campaign_id": norm_ad_id,
                }
            )
        }
    )


def _build_default_http_client() -> httpx.AsyncClient:
    """Create the shared lifespan-managed httpx.AsyncClient connection pool."""
    return httpx.AsyncClient(
        limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        timeout=httpx.Timeout(30.0),
    )


def _build_videogen_db_executor() -> ThreadPoolExecutor:
    """Dedicated bounded 2-thread executor for SQLite video_gen ledger/WAI operations."""
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="videogen-db")


def _build_default_video_cas(settings: Settings | None = None) -> VideoContentAddressableStore:
    cfg = settings or Settings()
    return VideoContentAddressableStore(cfg.resolved_video_cas_dir())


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
    video_cas: VideoContentAddressableStore = field(default_factory=_build_default_video_cas)
    shutdown_event: asyncio.Event = field(default_factory=asyncio.Event)
    videogen_db_executor: ThreadPoolExecutor = field(default_factory=_build_videogen_db_executor)
    video_rate_limiter: SlidingWindowRateLimiter = field(
        default_factory=lambda: SlidingWindowRateLimiter(max_requests=30, window_s=60.0)
    )
    video_bulkheads: VideoGenBulkheads = field(default_factory=VideoGenBulkheads)
    video_providers_catalog: VideoProvidersCatalog | None = None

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

    def load_project_context(
        self,
        project_id: str,
        *,
        require_references: bool = True,
    ) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
        """Load and validate a project with its referenced BrandKit and AdCampaign."""
        row = self.db.get_project(project_id)
        if row is None:
            raise ProjectNotFoundError(f"Project '{project_id}' not found")
        spec = normalize_project_references(validate_stored_project_json(row["spec_json"]))

        brand_kit: BrandKitSpec | None = None
        if spec.project_meta.brand_kit_id is not None:
            bk_row = self.db.get_brand_kit(spec.project_meta.brand_kit_id)
            if bk_row is None:
                if require_references:
                    raise MissingProjectReferenceError("brand_kit", spec.project_meta.brand_kit_id)
            else:
                brand_kit = BrandKitSpec.model_validate_json(bk_row["spec_json"])

        ad_campaign: AdCampaignSpec | None = None
        if spec.project_meta.ad_campaign_id is not None:
            ad_row = self.db.get_ad_campaign(spec.project_meta.ad_campaign_id)
            if ad_row is None:
                if require_references:
                    raise MissingProjectReferenceError(
                        "ad_campaign", spec.project_meta.ad_campaign_id
                    )
            else:
                ad_campaign = AdCampaignSpec.model_validate_json(ad_row["spec_json"])

        return spec, brand_kit, ad_campaign

    async def aclose(self) -> None:
        """Idempotently close plugins, HTTP pool, executors, revocation binding, DB, and DNS."""
        try:
            try:
                self.shutdown_event.set()
            except Exception as exc:
                logger.warning(
                    "container.aclose(): shutdown_event.set() failed: %s",
                    sanitize_exception_message(exc),
                )

            try:
                manifests = self.registry.list_manifests(enabled_only=False)
            except Exception as exc:
                logger.warning(
                    "container.aclose(): registry.list_manifests() failed: %s",
                    sanitize_exception_message(exc),
                )
                manifests = []

            for manifest in manifests:
                try:
                    plugin = self.registry.get(manifest.id)
                    plugin_aclose = getattr(plugin, "aclose", None)
                    if callable(plugin_aclose):
                        res = plugin_aclose()
                        if inspect.isawaitable(res):
                            await res
                except Exception as exc:
                    logger.warning(
                        "container.aclose(): plugin '%s' aclose() failed: %s",
                        manifest.id,
                        sanitize_exception_message(exc),
                    )
        finally:
            try:
                if not self.http_client.is_closed:
                    await self.http_client.aclose()
            except Exception as exc:
                logger.warning(
                    "container.aclose(): http_client.aclose() failed: %s",
                    sanitize_exception_message(exc),
                )

            try:
                await asyncio.to_thread(
                    self.videogen_db_executor.shutdown,
                    wait=True,
                    cancel_futures=False,
                )
            except Exception as exc:
                logger.warning(
                    "container.aclose(): videogen_db_executor.shutdown() failed: %s",
                    sanitize_exception_message(exc),
                )

            try:
                clear_revocation_store_if_matches(self.db)
            except Exception as exc:
                logger.warning(
                    "container.aclose(): clear_revocation_store_if_matches() failed: %s",
                    sanitize_exception_message(exc),
                )

            try:
                close_all = getattr(self.db, "close_all", None)
                if callable(close_all):
                    result = close_all()
                    if inspect.isawaitable(result):
                        await result
            except Exception as exc:
                logger.warning(
                    "container.aclose(): db.close_all() failed: %s",
                    sanitize_exception_message(exc),
                )

            try:
                shutdown_dns = getattr(security_mod, "shutdown_dns_executor", None)
                if callable(shutdown_dns):
                    result = shutdown_dns()
                    if inspect.isawaitable(result):
                        await result
            except Exception as exc:
                logger.warning(
                    "container.aclose(): shutdown_dns_executor() failed: %s",
                    sanitize_exception_message(exc),
                )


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
    for video_pid in ("jenca", "fal", "wavespeed", "higgsfield", "runpod_comfy"):
        video_key = cfg.get_provider_api_key(video_pid)
        if video_key:
            register_runtime_secret(video_key)

    # Install secret redaction filter on package, root, uvicorn & httpx loggers AND handlers
    # so propagated or non-propagated records (e.g. uvicorn.access, httpx) are always redacted.
    for logger_name in (
        "persiancraft",
        "",
        "uvicorn",
        "uvicorn.access",
        "uvicorn.error",
        "httpx",
        "httpcore",
    ):
        target_logger = logging.getLogger(logger_name) if logger_name else logging.getLogger()
        if not any(isinstance(f, SecretRedactingFilter) for f in target_logger.filters):
            target_logger.addFilter(SecretRedactingFilter())
        for handler in target_logger.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
                handler.addFilter(SecretRedactingFilter())

    cfg.resolved_data_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_cas_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_video_cas_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_uploads_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_backups_dir().mkdir(parents=True, exist_ok=True)

    db = Database(cfg.resolved_db_path())
    set_revocation_store(db)
    http_client = _build_default_http_client()
    shutdown_event = asyncio.Event()
    videogen_db_executor = _build_videogen_db_executor()
    registry = PluginRegistry()
    register_builtin_plugins(
        registry,
        cfg,
        allow_unrestricted_licenses=cfg.unrestricted_licenses,
    )

    # Wire shared lifespan-managed httpx.AsyncClient (control-plane API calls ONLY) & shutdown_event
    for kind in (PluginKind.VOICE, PluginKind.MEDIA):
        for manifest in registry.list_manifests(kind=kind, enabled_only=False):
            plugin = registry.get(manifest.id)
            set_http_client = getattr(plugin, "set_http_client", None)
            if callable(set_http_client):
                set_http_client(http_client)
            set_shutdown_event = getattr(plugin, "set_shutdown_event", None)
            if callable(set_shutdown_event):
                set_shutdown_event(shutdown_event)
            get_key = getattr(plugin, "get_api_key", None)
            if callable(get_key):
                provider_secret = get_key()
                if isinstance(provider_secret, str) and provider_secret:
                    register_runtime_secret(provider_secret)

    hooks = HookBus()
    ledger = CreditLedger(db, cfg)
    cas = ContentAddressableStore(cfg.resolved_cas_dir(), db)
    video_cas = VideoContentAddressableStore(cfg.resolved_video_cas_dir())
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
        video_cas=video_cas,
        shutdown_event=shutdown_event,
        videogen_db_executor=videogen_db_executor,
        video_providers_catalog=get_registered_video_catalog(registry),
    )
