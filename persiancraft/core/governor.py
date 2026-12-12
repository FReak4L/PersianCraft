"""VPS Resource Governor: RAM/disk probing, warm-cache eviction, heavy lock, and job resume."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from persiancraft.core.db import Database, utc_now_iso
from persiancraft.core.settings import Settings

logger = logging.getLogger(__name__)

_PROC_MEMINFO_PATH = Path("/proc/meminfo")
_PROC_CGROUP_PATH = Path("/proc/self/cgroup")
_CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_CGROUP_MEM_MAX_PATH = _CGROUP_V2_ROOT / "memory.max"
_CGROUP_MEM_CURRENT_PATH = _CGROUP_V2_ROOT / "memory.current"
_MEMINFO_TARGET_KEYS: frozenset[str] = frozenset({"MemTotal", "MemAvailable", "MemFree"})

RUNTIME_PROFILE_LIMITS: dict[str, dict[str, Any]] = {
    "4gb_safe": {
        "profile": "4gb_safe",
        "max_heavy_concurrency": 1,
        "ffmpeg_threads": 2,
        "default_fps": 30,
        "warm_cache_budget_mib": 256,
        "allow_parallel_renders": False,
    },
    "6gb_studio": {
        "profile": "6gb_studio",
        "max_heavy_concurrency": 1,
        "ffmpeg_threads": 4,
        "default_fps": 60,
        "warm_cache_budget_mib": 768,
        "allow_parallel_renders": False,
    },
}


class ResourceGovernorError(Exception):
    """Base error raised by the VPS ResourceGovernor."""


class InsufficientResourcesError(ResourceGovernorError):
    """Raised when disk space or free RAM falls below configured safety thresholds."""


@dataclass(frozen=True)
class ResourceSnapshot:
    """Point-in-time host memory and disk capacity snapshot."""

    total_ram_mib: float
    free_ram_mib: float
    free_ram_gib: float
    total_disk_gib: float
    free_disk_gib: float
    probed_path: str
    captured_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _read_proc_meminfo(meminfo_path: Path = _PROC_MEMINFO_PATH) -> tuple[float, float]:
    """Return (total_ram_mib, available_ram_mib) from /proc/meminfo with early exit."""
    values_kib: dict[str, int] = {}
    if meminfo_path.is_file():
        with meminfo_path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, rest = line.split(":", 1)
                key = key.strip()
                if key not in _MEMINFO_TARGET_KEYS:
                    continue
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    values_kib[key] = int(parts[0])
                    if len(values_kib) == 3:
                        break

    total_kib = values_kib.get("MemTotal", 0)
    avail_kib = values_kib.get("MemAvailable", values_kib.get("MemFree", 0))
    return total_kib / 1024.0, avail_kib / 1024.0


def _resolve_cgroup_v2_dirs(
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
    cgroup_root: Path = _CGROUP_V2_ROOT,
) -> list[Path]:
    """Return process cgroup v2 directory and every ancestor up to `cgroup_root` (inclusive)."""
    root = Path(cgroup_root)
    rel_path: str | None = None
    try:
        raw = Path(proc_cgroup_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return [root]

    for line in raw.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            rel_path = parts[2].strip()
            break

    if not rel_path:
        return [root]

    cleaned = rel_path.lstrip("/")
    if not cleaned:
        return [root]

    rel_parts = [part for part in Path(cleaned).parts if part not in ("", ".")]
    if any(part == ".." for part in rel_parts):
        return [root]

    dirs: list[Path] = []
    current = root
    for part in rel_parts:
        current = current / part
        dirs.append(current)
    dirs.reverse()
    dirs.append(root)
    return dirs


def _read_single_cgroup_v2_memory(
    max_path: Path,
    current_path: Path,
) -> tuple[float, float] | None:
    """Return (limit_mib, avail_mib) from one cgroup v2 directory when a finite limit is active."""
    try:
        raw_max = Path(max_path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw_max or raw_max == "max" or not raw_max.isdigit():
        return None
    limit_bytes = int(raw_max)
    if limit_bytes <= 0:
        return None

    try:
        raw_current = Path(current_path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw_current or not raw_current.isdigit():
        return None
    current_bytes = int(raw_current)

    mib = float(1024 * 1024)
    limit_mib = limit_bytes / mib
    avail_mib = max(0.0, (limit_bytes - current_bytes) / mib)
    return (limit_mib, avail_mib)


def _read_cgroup_v2_memory(
    max_path: Path | None = None,
    current_path: Path | None = None,
    *,
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
    cgroup_root: Path = _CGROUP_V2_ROOT,
) -> tuple[float, float] | None:
    """Return tightest (limit_mib, avail_mib) across process cgroup v2 hierarchy, or None."""
    if max_path is not None or current_path is not None:
        return _read_single_cgroup_v2_memory(
            max_path if max_path is not None else _CGROUP_MEM_MAX_PATH,
            current_path if current_path is not None else _CGROUP_MEM_CURRENT_PATH,
        )

    tightest_limit: float | None = None
    tightest_avail: float | None = None
    for cg_dir in _resolve_cgroup_v2_dirs(proc_cgroup_path, cgroup_root):
        vals = _read_single_cgroup_v2_memory(cg_dir / "memory.max", cg_dir / "memory.current")
        if vals is None:
            continue
        limit_mib, avail_mib = vals
        tightest_limit = limit_mib if tightest_limit is None else min(tightest_limit, limit_mib)
        tightest_avail = avail_mib if tightest_avail is None else min(tightest_avail, avail_mib)

    if tightest_limit is None or tightest_avail is None:
        return None
    return (tightest_limit, tightest_avail)


def _resolve_existing_dir(path: Path) -> Path:
    candidate = Path(path)
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def probe_resources(
    path: Path,
    *,
    meminfo_path: Path = _PROC_MEMINFO_PATH,
    cgroup_max_path: Path | None = None,
    cgroup_current_path: Path | None = None,
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
    cgroup_root: Path = _CGROUP_V2_ROOT,
) -> ResourceSnapshot:
    """Probe free/total RAM (clamped by cgroup v2 ceiling if active) and disk usage."""
    total_ram_mib, free_ram_mib = _read_proc_meminfo(meminfo_path)
    cg_mem = _read_cgroup_v2_memory(
        cgroup_max_path,
        cgroup_current_path,
        proc_cgroup_path=proc_cgroup_path,
        cgroup_root=cgroup_root,
    )
    if cg_mem is not None:
        cg_limit_mib, cg_avail_mib = cg_mem
        total_ram_mib = min(total_ram_mib, cg_limit_mib)
        free_ram_mib = min(free_ram_mib, cg_avail_mib)
    disk_target = _resolve_existing_dir(path)
    usage = shutil.disk_usage(disk_target)

    gib = float(1024**3)
    return ResourceSnapshot(
        total_ram_mib=round(total_ram_mib, 2),
        free_ram_mib=round(free_ram_mib, 2),
        free_ram_gib=round(free_ram_mib / 1024.0, 4),
        total_disk_gib=round(usage.total / gib, 4),
        free_disk_gib=round(usage.free / gib, 4),
        probed_path=str(disk_target),
        captured_at=utc_now_iso(),
    )


class ResourceGovernor:
    """Enforces VPS RAM/disk gates, warm-cache eviction, single-heavy-stage lock, and resume."""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        snapshot_provider: Callable[[Path], ResourceSnapshot] | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self._snapshot_provider = snapshot_provider or probe_resources
        self._heavy_semaphore = asyncio.Semaphore(1)
        self._evictable_caches: dict[str, Callable[[], None]] = {}
        self._active_stage: str | None = None

    @property
    def profile_limits(self) -> dict[str, Any]:
        """Return runtime limits for the active hardware profile (4gb_safe vs 6gb_studio)."""
        base = dict(RUNTIME_PROFILE_LIMITS[self.settings.runtime_profile])
        base["min_free_ram_mib"] = self.settings.min_free_ram_mib
        base["min_free_disk_gib"] = self.settings.min_free_disk_gib
        base["birefnet_min_free_ram_gib"] = self.settings.birefnet_min_free_ram_gib
        return base

    @property
    def active_stage(self) -> str | None:
        return self._active_stage

    def can_run_birefnet(self, snapshot: ResourceSnapshot) -> bool:
        """Return True ONLY if free_ram_gib meets or exceeds birefnet_min_free_ram_gib."""
        return snapshot.free_ram_gib >= self.settings.birefnet_min_free_ram_gib

    def register_evictable_cache(self, name: str, callback: Callable[[], None]) -> None:
        """Register a warm in-memory model/cache (e.g. tiny-ava-v2) for pre-heavy eviction."""
        if not name:
            raise ValueError("Cache name must be non-empty")
        self._evictable_caches[name] = callback

    def unregister_evictable_cache(self, name: str) -> bool:
        return self._evictable_caches.pop(name, None) is not None

    def evict_warm_caches(self) -> list[str]:
        """Invoke all registered warm-cache eviction callbacks and return evicted names."""
        evicted: list[str] = []
        for name, callback in list(self._evictable_caches.items()):
            try:
                callback()
                evicted.append(name)
            except Exception as exc:  # pragma: no cover - defensive isolation
                logger.warning("Failed to evict warm cache '%s': %s", name, type(exc).__name__)
        return evicted

    @asynccontextmanager
    async def acquire_heavy_lock(
        self,
        stage_name: str,
        *,
        probe_path: Path | None = None,
        snapshot_provider: Callable[[Path], ResourceSnapshot] | None = None,
    ) -> AsyncGenerator[ResourceSnapshot]:
        """Serialize heavy pipeline stages, evict warm caches, and enforce RAM/disk gates."""
        await self._heavy_semaphore.acquire()
        try:
            # Auto-evict warm caches (e.g. tiny-ava-v2) BEFORE probing RAM and running heavy stage
            self.evict_warm_caches()

            target_path = probe_path or self.settings.resolved_data_dir()
            provider = snapshot_provider or self._snapshot_provider
            snapshot = provider(target_path)

            if snapshot.free_disk_gib < self.settings.min_free_disk_gib:
                raise InsufficientResourcesError(
                    f"Stage '{stage_name}' blocked: free disk {snapshot.free_disk_gib:.2f} GiB "
                    f"< required {self.settings.min_free_disk_gib:.2f} GiB"
                )

            if snapshot.free_ram_mib < self.settings.min_free_ram_mib:
                raise InsufficientResourcesError(
                    f"Stage '{stage_name}' blocked: free RAM {snapshot.free_ram_mib:.1f} MiB "
                    f"< required {self.settings.min_free_ram_mib} MiB"
                )

            if "birefnet" in stage_name.lower() and not self.can_run_birefnet(snapshot):
                raise InsufficientResourcesError(
                    f"Stage '{stage_name}' blocked: free RAM {snapshot.free_ram_gib:.2f} GiB "
                    f"< birefnet_min_free_ram_gib ({self.settings.birefnet_min_free_ram_gib:.2f})"
                )

            self._active_stage = stage_name
            yield snapshot
        finally:
            self._active_stage = None
            self._heavy_semaphore.release()

    def record_job_step(
        self,
        job_id: str,
        step_key: str,
        stage: str,
        idempotency_key: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a write-ahead job step to SQLite for crash-proof resume."""
        row = self.db.upsert_job_step(
            job_id=job_id,
            step_key=step_key,
            stage=stage,
            idempotency_key=idempotency_key,
            payload=payload,
        )
        return {
            "job_id": row["job_id"],
            "step_key": row["step_key"],
            "stage": row["stage"],
            "idempotency_key": row["idempotency_key"],
            "payload": json.loads(row["payload_json"]) if row["payload_json"] else None,
            "updated_at": row["updated_at"],
        }

    def get_completed_steps(self, job_id: str) -> dict[str, dict[str, Any]]:
        """Return all persisted steps for `job_id` keyed by `step_key`."""
        rows = self.db.get_job_steps(job_id)
        out: dict[str, dict[str, Any]] = {}
        for row in rows:
            out[str(row["step_key"])] = {
                "job_id": row["job_id"],
                "step_key": row["step_key"],
                "stage": row["stage"],
                "idempotency_key": row["idempotency_key"],
                "payload": json.loads(row["payload_json"]) if row["payload_json"] else None,
                "updated_at": row["updated_at"],
            }
        return out
