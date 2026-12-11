"""Hot-swappable 9-Contract Plugin Registry for PersianCraft Studio."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from persiancraft.core.domain import (
    CompositionGraphV1,
    OverlayLayerSpec,
    PluginKind,
    PluginManifest,
    ProjectSpecV1,
    QAReportV1,
    WordTimelineV1,
)


@runtime_checkable
class PersianCraftPlugin(Protocol):
    """Base protocol implemented by every modular plugin across all 9 contracts."""

    manifest: PluginManifest

    def healthcheck(self) -> dict[str, Any]:
        """Return live readiness/availability metadata without mutating state."""
        ...


@runtime_checkable
class DirectorProvider(PersianCraftPlugin, Protocol):
    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]: ...


@runtime_checkable
class VoiceProvider(PersianCraftPlugin, Protocol):
    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int: ...


@runtime_checkable
class AlignerProvider(PersianCraftPlugin, Protocol):
    def align(
        self, audio_path: Path, display_text: str, raw_alignment: dict[str, Any] | None = None
    ) -> WordTimelineV1: ...


@runtime_checkable
class MediaProvider(PersianCraftPlugin, Protocol):
    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]: ...


@runtime_checkable
class OverlayProvider(PersianCraftPlugin, Protocol):
    def supported_layer_types(self) -> list[str]: ...
    def build_render_descriptor(self, layer: OverlayLayerSpec) -> dict[str, Any]: ...


@runtime_checkable
class AudioMasterProvider(PersianCraftPlugin, Protocol):
    def build_master_filtergraph(self, spec: ProjectSpecV1) -> list[str]: ...


@runtime_checkable
class RenderBackend(PersianCraftPlugin, Protocol):
    def build_ffmpeg_args(
        self, graph: CompositionGraphV1, audio_path: Path, output_path: Path
    ) -> list[str]: ...


@runtime_checkable
class QACriticProvider(PersianCraftPlugin, Protocol):
    def evaluate(
        self, spec: ProjectSpecV1, graph: CompositionGraphV1 | None = None
    ) -> QAReportV1: ...


@runtime_checkable
class ExportPublishProvider(PersianCraftPlugin, Protocol):
    def build_export_manifest(
        self, spec: ProjectSpecV1, graph: CompositionGraphV1
    ) -> dict[str, Any]: ...


class PluginNotFoundError(KeyError):
    """Raised when a requested plugin ID or active provider for a kind does not exist."""


class PluginRegistry:
    """Thread-safe in-memory + config-backed registry for hot-swapping all 9 plugin kinds."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._plugins: dict[str, PersianCraftPlugin] = {}

    def register(self, plugin: PersianCraftPlugin, *, replace: bool = False) -> None:
        with self._lock:
            pid = plugin.manifest.id
            if pid in self._plugins and not replace:
                raise ValueError(f"Plugin '{pid}' is already registered")
            self._plugins[pid] = plugin

    def unregister(self, plugin_id: str) -> None:
        with self._lock:
            if plugin_id not in self._plugins:
                raise PluginNotFoundError(plugin_id)
            del self._plugins[plugin_id]

    def get(self, plugin_id: str) -> PersianCraftPlugin:
        with self._lock:
            if plugin_id not in self._plugins:
                raise PluginNotFoundError(f"Plugin '{plugin_id}' not found")
            return self._plugins[plugin_id]

    def list_manifests(
        self, *, kind: PluginKind | None = None, enabled_only: bool = False
    ) -> list[PluginManifest]:
        with self._lock:
            items = [p.manifest for p in self._plugins.values()]
        if kind is not None:
            items = [m for m in items if m.kind == kind]
        if enabled_only:
            items = [m for m in items if m.enabled]
        return sorted(items, key=lambda m: (m.kind.value, m.priority, m.id))

    def resolve(
        self,
        kind: PluginKind,
        preferred_id: str | None = None,
        *,
        strict: bool = True,
    ) -> PersianCraftPlugin:
        """Resolve an enabled plugin by preferred_id or lowest priority number (highest rank)."""
        with self._lock:
            if preferred_id:
                plugin = self._plugins.get(preferred_id)
                if plugin is None:
                    if strict:
                        raise PluginNotFoundError(f"Plugin '{preferred_id}' not found")
                else:
                    if plugin.manifest.kind != kind:
                        raise ValueError(
                            f"Plugin '{preferred_id}' is kind '{plugin.manifest.kind}', "
                            f"expected '{kind}'"
                        )
                    if plugin.manifest.enabled:
                        return plugin
                    if strict:
                        raise PluginNotFoundError(
                            f"Requested plugin '{preferred_id}' for kind '{kind}' is disabled"
                        )
            candidates = [
                p
                for p in self._plugins.values()
                if p.manifest.kind == kind and p.manifest.enabled
            ]
            if not candidates:
                raise PluginNotFoundError(f"No enabled plugin found for kind '{kind}'")
            candidates.sort(key=lambda p: (p.manifest.priority, p.manifest.id))
            return candidates[0]

    def resolve_chain(self, kind: PluginKind) -> list[PersianCraftPlugin]:
        """Return all enabled plugins for a kind ordered by priority (for tiered fallback)."""
        with self._lock:
            candidates = [
                p
                for p in self._plugins.values()
                if p.manifest.kind == kind and p.manifest.enabled
            ]
        return sorted(candidates, key=lambda p: (p.manifest.priority, p.manifest.id))

    def configure(
        self,
        plugin_id: str,
        *,
        enabled: bool | None = None,
        priority: int | None = None,
        config_patch: dict[str, Any] | None = None,
    ) -> PluginManifest:
        """Hot-update plugin state, priority, or config at runtime without restarting."""
        with self._lock:
            plugin = self.get(plugin_id)
            data = plugin.manifest.model_dump()
            if enabled is not None:
                data["enabled"] = enabled
            if priority is not None:
                data["priority"] = priority
            if config_patch:
                merged = dict(data["config"])
                merged.update(config_patch)
                data["config"] = merged
            plugin.manifest = PluginManifest.model_validate(data)
            return plugin.manifest

    def apply_config_file(self, config_path: Path) -> int:
        """Load JSON overrides (enabled, priority, config) from config/plugins.json."""
        if not config_path.is_file():
            return 0
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        overrides = raw.get("plugins", {})
        applied = 0
        with self._lock:
            for pid, patch in overrides.items():
                if pid in self._plugins and isinstance(patch, dict):
                    self.configure(
                        pid,
                        enabled=patch.get("enabled"),
                        priority=patch.get("priority"),
                        config_patch=patch.get("config"),
                    )
                    applied += 1
        return applied

    def healthcheck_all(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            snapshot = [
                (pid, plugin, plugin.manifest) for pid, plugin in sorted(self._plugins.items())
            ]
        results: dict[str, dict[str, Any]] = {}
        for pid, plugin, manifest in snapshot:
            try:
                status = plugin.healthcheck()
            except Exception as exc:  # pragma: no cover - defensive isolation
                status = {"ok": False, "error": type(exc).__name__}
            results[pid] = {
                "kind": manifest.kind.value,
                "enabled": manifest.enabled,
                "priority": manifest.priority,
                **status,
            }
        return results
