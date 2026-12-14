"""Dependency-injected runtime container assembling all PersianCraft Studio subsystems."""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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
from persiancraft.providers.audio.sfx_bus import register_sfx_cache_with_governor
from persiancraft.providers.builtin import register_builtin_plugins
from persiancraft.providers.media import adapters as media_adapters_mod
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
    import httpx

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


@dataclass(init=False)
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
    shutdown_event: asyncio.Event
    video_rate_limiter: SlidingWindowRateLimiter
    video_bulkheads: VideoGenBulkheads
    video_providers_catalog: VideoProvidersCatalog | None
    _http_client: httpx.AsyncClient | None = field(default=None, init=False, repr=False)
    _video_cas: VideoContentAddressableStore | None = field(default=None, init=False, repr=False)
    _videogen_db_executor: ThreadPoolExecutor | None = field(default=None, init=False, repr=False)
    _lazy_lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __init__(
        self,
        settings: Settings,
        db: Database,
        registry: PluginRegistry,
        hooks: HookBus,
        ledger: CreditLedger,
        cas: ContentAddressableStore,
        governor: ResourceGovernor,
        compositor: CompositionGraphBuilder,
        linter: ProjectLinter,
        http_client: httpx.AsyncClient | None = None,
        video_cas: VideoContentAddressableStore | None = None,
        shutdown_event: asyncio.Event | None = None,
        videogen_db_executor: ThreadPoolExecutor | None = None,
        video_rate_limiter: SlidingWindowRateLimiter | None = None,
        video_bulkheads: VideoGenBulkheads | None = None,
        video_providers_catalog: VideoProvidersCatalog | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.registry = registry
        self.hooks = hooks
        self.ledger = ledger
        self.cas = cas
        self.governor = governor
        self.compositor = compositor
        self.linter = linter
        self.shutdown_event = shutdown_event if shutdown_event is not None else asyncio.Event()
        self.video_rate_limiter = (
            video_rate_limiter
            if video_rate_limiter is not None
            else SlidingWindowRateLimiter(max_requests=30, window_s=60.0)
        )
        self.video_bulkheads = (
            video_bulkheads if video_bulkheads is not None else VideoGenBulkheads()
        )
        self.video_providers_catalog = video_providers_catalog
        self._http_client = http_client
        self._video_cas = video_cas
        self._videogen_db_executor = videogen_db_executor
        self._lazy_lock = threading.Lock()
        if http_client is not None:
            self._wire_http_client_to_plugins(http_client)

    def with_settings(self, settings: Settings) -> StudioContainer:
        """Return a shallow copy with updated `settings`, preserving lazy backing fields."""
        with self._lazy_lock:
            http_client = self._http_client
            video_cas = self._video_cas
            videogen_db_executor = self._videogen_db_executor
        linter = self.linter
        new_config_dir = settings.resolved_config_dir()
        if (
            new_config_dir != self.settings.resolved_config_dir()
            and isinstance(self.linter, ProjectLinter)
        ):
            linter = copy.copy(self.linter)
            linter.config_dir = new_config_dir
        cloned = StudioContainer(
            settings=settings,
            db=self.db,
            registry=self.registry,
            hooks=self.hooks,
            ledger=self.ledger,
            cas=self.cas,
            governor=self.governor,
            compositor=self.compositor,
            linter=linter,
            shutdown_event=self.shutdown_event,
            video_rate_limiter=self.video_rate_limiter,
            video_bulkheads=self.video_bulkheads,
            video_providers_catalog=self.video_providers_catalog,
        )
        cloned._http_client = http_client
        cloned._video_cas = video_cas
        cloned._videogen_db_executor = videogen_db_executor
        return cloned

    def _wire_http_client_to_plugins(
        self,
        client: httpx.AsyncClient,
        *,
        previous_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Attach shared AsyncClient to VOICE/MEDIA plugins without a custom dedicated client."""
        for kind in (PluginKind.VOICE, PluginKind.MEDIA):
            for manifest in self.registry.list_manifests(kind=kind, enabled_only=False):
                plugin = self.registry.get(manifest.id)
                set_http_client = getattr(plugin, "set_http_client", None)
                if not callable(set_http_client):
                    continue
                current = getattr(plugin, "_http_client", None)
                if current is None or (previous_client is not None and current is previous_client):
                    set_http_client(client)

    @property
    def has_video_cas(self) -> bool:
        """Return True iff the lazy VideoContentAddressableStore has been initialized."""
        return self._video_cas is not None

    @property
    def http_client(self) -> httpx.AsyncClient:
        """Lazily create and wire the shared httpx.AsyncClient connection pool."""
        with self._lazy_lock:
            if self._http_client is None:
                client = _build_default_http_client()
                self._http_client = client
                self._wire_http_client_to_plugins(client)
            return self._http_client

    @http_client.setter
    def http_client(self, value: httpx.AsyncClient | None) -> None:
        with self._lazy_lock:
            prev = self._http_client
            self._http_client = value
            if value is not None:
                self._wire_http_client_to_plugins(value, previous_client=prev)

    @property
    def video_cas(self) -> VideoContentAddressableStore:
        """Lazily create the filesystem-backed VideoContentAddressableStore."""
        with self._lazy_lock:
            if self._video_cas is None:
                self._video_cas = _build_default_video_cas(self.settings)
            return self._video_cas

    @video_cas.setter
    def video_cas(self, value: VideoContentAddressableStore | None) -> None:
        with self._lazy_lock:
            self._video_cas = value

    @property
    def videogen_db_executor(self) -> ThreadPoolExecutor:
        """Lazily create the dedicated 2-thread executor for video_gen DB operations."""
        with self._lazy_lock:
            if self._videogen_db_executor is None:
                self._videogen_db_executor = _build_videogen_db_executor()
            return self._videogen_db_executor

    @videogen_db_executor.setter
    def videogen_db_executor(self, value: ThreadPoolExecutor | None) -> None:
        with self._lazy_lock:
            self._videogen_db_executor = value

    def safe_zones_path(self) -> Path:
        return self.settings.resolved_config_dir() / "safe_zones.json"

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
                if self._http_client is not None and not self._http_client.is_closed:
                    await self._http_client.aclose()
            except Exception as exc:
                logger.warning(
                    "container.aclose(): http_client.aclose() failed: %s",
                    sanitize_exception_message(exc),
                )

            try:
                if self._videogen_db_executor is not None:
                    await asyncio.to_thread(
                        self._videogen_db_executor.shutdown,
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
                wal_checkpoint = getattr(self.db, "wal_checkpoint", None)
                if callable(wal_checkpoint):
                    await asyncio.to_thread(wal_checkpoint, "TRUNCATE")
            except Exception as exc:
                logger.warning(
                    "container.aclose(): db.wal_checkpoint('TRUNCATE') failed: %s",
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

            try:
                media_adapters_mod.shutdown_archival_dns_executor()
            except Exception as exc:
                logger.warning(
                    "container.aclose(): shutdown_archival_dns_executor() failed: %s",
                    sanitize_exception_message(exc),
                )

    def close_sync(self) -> None:
        """Close StudioContainer resources cleanly from synchronous CLI/MCP exit paths."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            with contextlib.suppress(Exception):
                asyncio.run(self.aclose())
            return
        with contextlib.suppress(Exception):
            self.shutdown_event.set()
        if self._videogen_db_executor is not None:
            with contextlib.suppress(Exception):
                self._videogen_db_executor.shutdown(wait=False, cancel_futures=False)
        with contextlib.suppress(Exception):
            clear_revocation_store_if_matches(self.db)
        wal_checkpoint = getattr(self.db, "wal_checkpoint", None)
        if callable(wal_checkpoint):
            with contextlib.suppress(Exception):
                wal_checkpoint("TRUNCATE")
        close_all = getattr(self.db, "close_all", None)
        if callable(close_all):
            with contextlib.suppress(Exception):
                close_all()
        shutdown_dns = getattr(security_mod, "shutdown_dns_executor", None)
        if callable(shutdown_dns):
            with contextlib.suppress(Exception):
                shutdown_dns()
        with contextlib.suppress(Exception):
            media_adapters_mod.shutdown_archival_dns_executor()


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
    for video_pid in ("fal", "wavespeed", "higgsfield", "runpod_comfy"):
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
    cfg.resolved_uploads_dir().mkdir(parents=True, exist_ok=True)
    cfg.resolved_backups_dir().mkdir(parents=True, exist_ok=True)

    db = Database(cfg.resolved_db_path(), runtime_profile=cfg.runtime_profile)
    set_revocation_store(db)
    shutdown_event = asyncio.Event()
    registry = PluginRegistry()
    register_builtin_plugins(
        registry,
        cfg,
        allow_unrestricted_licenses=cfg.unrestricted_licenses,
    )

    # Wire shutdown_event and register provider runtime secrets (http_client is lazy).
    for kind in (PluginKind.VOICE, PluginKind.MEDIA):
        for manifest in registry.list_manifests(kind=kind, enabled_only=False):
            plugin = registry.get(manifest.id)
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
    governor = ResourceGovernor(cfg, db)

    # Wire warm local TTS (tiny-ava-v2, piper-farsi) and SFX decode cache eviction into governor.
    for voice_manifest in registry.list_manifests(kind=PluginKind.VOICE, enabled_only=False):
        plugin = registry.get(voice_manifest.id)
        evict_fn = getattr(plugin, "evict", None)
        if callable(evict_fn):
            governor.register_evictable_cache(plugin.manifest.id, evict_fn)
    register_sfx_cache_with_governor(governor)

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

    config_dir = cfg.resolved_config_dir()
    linter_rules_path = config_dir / "linter_rules.json"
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
        linter=ProjectLinter(rules=linter_rules, config_dir=config_dir),
        shutdown_event=shutdown_event,
        video_providers_catalog=get_registered_video_catalog(registry),
    )
