"""VPS Resource Governor: RAM/disk probing, warm-cache eviction, heavy lock, and job resume."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import logging
import os
import re
import shutil
import threading
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from persiancraft.core.db import Database, utc_now_iso
from persiancraft.core.settings import Settings

logger = logging.getLogger(__name__)

_PROC_MEMINFO_PATH = Path("/proc/meminfo")
_PROC_CGROUP_PATH = Path("/proc/self/cgroup")
_PROC_PRESSURE_DIR = Path("/proc/pressure")
_CGROUP_V2_ROOT = Path("/sys/fs/cgroup")
_CGROUP_MEM_MAX_PATH = _CGROUP_V2_ROOT / "memory.max"
_CGROUP_MEM_CURRENT_PATH = _CGROUP_V2_ROOT / "memory.current"
_MEMINFO_TARGET_KEYS: frozenset[str] = frozenset({"MemTotal", "MemAvailable", "MemFree"})
_PSI_AVG10_RE = re.compile(r"\bavg10=([0-9]+(?:\.[0-9]+)?)")
_HEAVY_LOCK_FILENAME = ".heavy_stage.lock"

RUNTIME_PROFILE_LIMITS: dict[str, dict[str, Any]] = {
    "4gb_safe": {
        "profile": "4gb_safe",
        "max_heavy_concurrency": 1,
        "ffmpeg_threads": 2,
        "default_fps": 30,
        "warm_cache_budget_mib": 256,
        "max_preview_queue_depth": 4,
        "allow_parallel_renders": False,
    },
    "6gb_studio": {
        "profile": "6gb_studio",
        "max_heavy_concurrency": 1,
        "ffmpeg_threads": 4,
        "default_fps": 60,
        "warm_cache_budget_mib": 768,
        "max_preview_queue_depth": 12,
        "allow_parallel_renders": False,
    },
}


class ResourceGovernorError(Exception):
    """Base error raised by the VPS ResourceGovernor."""


class InsufficientResourcesError(ResourceGovernorError):
    """Raised when disk space or free RAM falls below configured safety thresholds."""


class DegradationTier(StrEnum):
    """Four-rung VPS overload degradation ladder (Plan v4.1 O04)."""

    T0_NOMINAL = "T0_NOMINAL"
    T1_ELEVATED = "T1_ELEVATED"
    T2_PRESSURE = "T2_PRESSURE"
    T3_CRITICAL = "T3_CRITICAL"


@dataclass(frozen=True)
class DegradationDirective:
    """Actionable runtime degradation guidance derived from host telemetry."""

    tier: DegradationTier
    effective_profile: str
    target_fps: int
    eco_stage: bool
    disable_ambient_particles: bool
    force_cut_transitions: bool
    retry_after_seconds: int
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["tier"] = str(self.tier)
        data["reasons"] = list(self.reasons)
        return data


def classify_resource_pressure(
    snapshot: ResourceSnapshot,
    *,
    runtime_profile: str = "6gb_studio",
    frame_ewma_ms: float | None = None,
    baseline_oom_kills: int = 0,
) -> DegradationDirective:
    """Classify host RAM, CPU load, PSI (cpu/memory/io), swap, OOM delta, and EWMA into T0..T3."""
    reasons: list[str] = []
    oom_kills = int(snapshot.cgroup_oom_kill_count or 0)
    norm_baseline = max(0, int(baseline_oom_kills))
    # If cgroup counter dropped below baseline (e.g., container restart/recreation),
    # treat all observed kills as fresh post-reset OOM events rather than hiding them.
    oom_delta = oom_kills if oom_kills < norm_baseline else (oom_kills - norm_baseline)
    if snapshot.free_ram_mib < 400.0:
        reasons.append(f"free_ram_mib={snapshot.free_ram_mib:.1f}<400")
    if oom_delta > 0:
        reasons.append(f"cgroup_oom_kill_delta={oom_delta}")
    if reasons:
        return DegradationDirective(
            tier=DegradationTier.T3_CRITICAL,
            effective_profile="4gb_safe",
            target_fps=12,
            eco_stage=True,
            disable_ambient_particles=True,
            force_cut_transitions=True,
            retry_after_seconds=15,
            reasons=tuple(reasons),
        )

    if snapshot.free_ram_mib < 900.0:
        reasons.append(f"free_ram_mib={snapshot.free_ram_mib:.1f}<900")
    if frame_ewma_ms is not None and frame_ewma_ms > 250.0:
        reasons.append(f"frame_ewma_ms={frame_ewma_ms:.1f}>250")
    if snapshot.psi_memory_some_avg10 is not None and snapshot.psi_memory_some_avg10 >= 45.0:
        reasons.append(f"psi_memory={snapshot.psi_memory_some_avg10:.1f}>=45")
    if snapshot.cgroup_swap_current_mib is not None and snapshot.cgroup_swap_current_mib >= 512.0:
        reasons.append(f"cgroup_swap_mib={snapshot.cgroup_swap_current_mib:.1f}>=512")
    if reasons:
        return DegradationDirective(
            tier=DegradationTier.T2_PRESSURE,
            effective_profile="4gb_safe",
            target_fps=24,
            eco_stage=True,
            disable_ambient_particles=True,
            force_cut_transitions=True,
            retry_after_seconds=5,
            reasons=tuple(reasons),
        )

    cpu_count = max(1, int(snapshot.cpu_count or 1))
    if snapshot.free_ram_mib < 1500.0:
        reasons.append(f"free_ram_mib={snapshot.free_ram_mib:.1f}<1500")
    if snapshot.psi_cpu_some_avg10 is not None and snapshot.psi_cpu_some_avg10 >= 35.0:
        reasons.append(f"psi_cpu={snapshot.psi_cpu_some_avg10:.1f}>=35")
    if snapshot.psi_io_some_avg10 is not None and snapshot.psi_io_some_avg10 >= 40.0:
        reasons.append(f"psi_io={snapshot.psi_io_some_avg10:.1f}>=40")
    if snapshot.load_1m is not None and (snapshot.load_1m / cpu_count) >= 1.5:
        reasons.append(f"load_per_cpu={snapshot.load_1m / cpu_count:.2f}>=1.5")
    if reasons:
        return DegradationDirective(
            tier=DegradationTier.T1_ELEVATED,
            effective_profile="4gb_safe",
            target_fps=30,
            eco_stage=False,
            disable_ambient_particles=False,
            force_cut_transitions=False,
            retry_after_seconds=0,
            reasons=tuple(reasons),
        )

    safe_profile = runtime_profile if runtime_profile in RUNTIME_PROFILE_LIMITS else "4gb_safe"
    return DegradationDirective(
        tier=DegradationTier.T0_NOMINAL,
        effective_profile=safe_profile,
        target_fps=30,
        eco_stage=False,
        disable_ambient_particles=False,
        force_cut_transitions=False,
        retry_after_seconds=0,
        reasons=(),
    )


@dataclass(frozen=True)
class ResourceSnapshot:
    """Point-in-time host memory, load, PSI, cgroup v2, and disk capacity snapshot."""

    total_ram_mib: float
    free_ram_mib: float
    free_ram_gib: float
    total_disk_gib: float
    free_disk_gib: float
    probed_path: str
    captured_at: str
    load_1m: float | None = None
    load_5m: float | None = None
    cpu_count: int = 1
    psi_cpu_some_avg10: float | None = None
    psi_memory_some_avg10: float | None = None
    psi_io_some_avg10: float | None = None
    cgroup_memory_high_mib: float | None = None
    cgroup_memory_current_mib: float | None = None
    cgroup_swap_current_mib: float | None = None
    cgroup_oom_kill_count: int | None = None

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


def _read_load_and_cpus() -> tuple[float | None, float | None, int]:
    """Return (load_1m, load_5m, cpu_count) using os.getloadavg() and os.cpu_count()."""
    cpus = max(1, int(os.cpu_count() or 1))
    try:
        load_1m, load_5m, _ = os.getloadavg()
        return (round(float(load_1m), 3), round(float(load_5m), 3), cpus)
    except (AttributeError, OSError):
        return (None, None, cpus)


def _read_single_psi_some_avg10(path: Path) -> float | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in raw.splitlines():
        if line.startswith("some "):
            match = _PSI_AVG10_RE.search(line)
            if match is not None:
                return round(float(match.group(1)), 2)
    return None


def _read_psi_some_avg10(
    pressure_dir: Path = _PROC_PRESSURE_DIR,
) -> tuple[float | None, float | None, float | None]:
    """Return Linux PSI `some avg10` values for (cpu, memory, io), or None when absent."""
    pdir = Path(pressure_dir)
    return (
        _read_single_psi_some_avg10(pdir / "cpu"),
        _read_single_psi_some_avg10(pdir / "memory"),
        _read_single_psi_some_avg10(pdir / "io"),
    )


def _read_cgroup_int(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw or raw == "max" or not raw.isdigit():
        return None
    return int(raw)


def _read_cgroup_oom_kills(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    for line in raw.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] == "oom_kill" and parts[1].isdigit():
            return int(parts[1])
    return None


def _read_cgroup_v2_extra(
    *,
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
    cgroup_root: Path = _CGROUP_V2_ROOT,
) -> tuple[float | None, float | None, float | None, int | None]:
    """Return (tightest_high_mib, current_mib, swap_current_mib, oom_kill_count) from cgroup v2."""
    mib = float(1024 * 1024)
    tightest_high: float | None = None
    current_mib: float | None = None
    swap_mib: float | None = None
    oom_kills: int | None = None

    for cg_dir in _resolve_cgroup_v2_dirs(proc_cgroup_path, cgroup_root):
        high_bytes = _read_cgroup_int(cg_dir / "memory.high")
        if high_bytes is not None and high_bytes > 0:
            high_val = round(high_bytes / mib, 2)
            tightest_high = high_val if tightest_high is None else min(tightest_high, high_val)
        if current_mib is None:
            cur_bytes = _read_cgroup_int(cg_dir / "memory.current")
            if cur_bytes is not None:
                current_mib = round(cur_bytes / mib, 2)
        if swap_mib is None:
            swap_bytes = _read_cgroup_int(cg_dir / "memory.swap.current")
            if swap_bytes is not None:
                swap_mib = round(swap_bytes / mib, 2)
        if oom_kills is None:
            oom_val = _read_cgroup_oom_kills(cg_dir / "memory.events")
            if oom_val is not None:
                oom_kills = oom_val

    return (tightest_high, current_mib, swap_mib, oom_kills)


def _acquire_flock(lock_path: Path, cancel_event: threading.Event | None = None) -> int:
    """Acquire cancellation-safe exclusive cross-process flock on a permanent lockfile."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("flock acquisition cancelled")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except BlockingIOError:
                if cancel_event is not None:
                    cancel_event.wait(0.05)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    acquired = True
            if acquired:
                if cancel_event is not None and cancel_event.is_set():
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    acquired = False
                    raise InterruptedError("flock acquisition cancelled")
                return fd
    except BaseException:
        if acquired:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)
        raise


def _release_flock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def probe_resources(
    path: Path,
    *,
    meminfo_path: Path = _PROC_MEMINFO_PATH,
    cgroup_max_path: Path | None = None,
    cgroup_current_path: Path | None = None,
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
    cgroup_root: Path = _CGROUP_V2_ROOT,
    pressure_dir: Path = _PROC_PRESSURE_DIR,
) -> ResourceSnapshot:
    """Probe RAM (cgroup v2 clamped), loadavg, Linux PSI, cgroup metrics, and disk usage."""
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
    cg_high_mib, cg_current_mib, cg_swap_mib, cg_oom_kills = _read_cgroup_v2_extra(
        proc_cgroup_path=proc_cgroup_path,
        cgroup_root=cgroup_root,
    )
    load_1m, load_5m, cpu_count = _read_load_and_cpus()
    psi_cpu, psi_mem, psi_io = _read_psi_some_avg10(pressure_dir)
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
        load_1m=load_1m,
        load_5m=load_5m,
        cpu_count=cpu_count,
        psi_cpu_some_avg10=psi_cpu,
        psi_memory_some_avg10=psi_mem,
        psi_io_some_avg10=psi_io,
        cgroup_memory_high_mib=cg_high_mib,
        cgroup_memory_current_mib=cg_current_mib,
        cgroup_swap_current_mib=cg_swap_mib,
        cgroup_oom_kill_count=cg_oom_kills,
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
        max_conc = max(
            1,
            int(RUNTIME_PROFILE_LIMITS[self.settings.runtime_profile]["max_heavy_concurrency"]),
        )
        self._heavy_semaphore = asyncio.Semaphore(max_conc)
        self._evictable_caches: dict[str, Callable[[], None]] = {}
        self._active_stage: str | None = None
        self._last_degradation: DegradationDirective | None = None
        self._baseline_oom_kills: int = 0
        if snapshot_provider is None:
            with contextlib.suppress(Exception):
                boot_snap = self._snapshot_provider(self.settings.resolved_data_dir())
                if boot_snap.cgroup_oom_kill_count is not None:
                    self._baseline_oom_kills = max(0, int(boot_snap.cgroup_oom_kill_count))

    def acknowledge_oom_baseline(self, oom_kill_count: int) -> None:
        """Set OOM counter baseline so historical cgroup v2 oom_kill events do not latch T3."""
        self._baseline_oom_kills = max(0, int(oom_kill_count))

    @property
    def profile_limits(self) -> dict[str, Any]:
        """Return runtime limits for the active hardware profile (4gb_safe vs 6gb_studio)."""
        base = dict(RUNTIME_PROFILE_LIMITS[self.settings.runtime_profile])
        base["min_free_ram_mib"] = self.settings.min_free_ram_mib
        base["min_free_disk_gib"] = self.settings.min_free_disk_gib
        base["birefnet_min_free_ram_gib"] = self.settings.birefnet_min_free_ram_gib
        base["max_psi_memory_avg10"] = self.settings.max_psi_memory_avg10
        if self._last_degradation is not None:
            base["degradation_tier"] = str(self._last_degradation.tier)
        return base

    @property
    def active_stage(self) -> str | None:
        return self._active_stage

    def evaluate_degradation(
        self,
        snapshot: ResourceSnapshot,
        *,
        frame_ewma_ms: float | None = None,
    ) -> DegradationDirective:
        """Evaluate the 4-tier degradation directive (T0..T3) and cache it on the governor."""
        oom_kills = int(snapshot.cgroup_oom_kill_count or 0)
        if oom_kills < self._baseline_oom_kills:
            self._baseline_oom_kills = 0
        directive = classify_resource_pressure(
            snapshot,
            runtime_profile=self.settings.runtime_profile,
            frame_ewma_ms=frame_ewma_ms,
            baseline_oom_kills=self._baseline_oom_kills,
        )
        self._last_degradation = directive
        return directive

    def can_run_birefnet(self, snapshot: ResourceSnapshot) -> bool:
        """Return True ONLY if free_ram_gib meets or exceeds birefnet_min_free_ram_gib."""
        return snapshot.free_ram_gib >= self.settings.birefnet_min_free_ram_gib

    def register_evictable_cache(self, name: str, callback: Callable[[], None]) -> None:
        """Register a warm in-memory model/cache (e.g. tiny-ava-v2) for pre-heavy eviction."""
        if not name:
            raise ValueError("Cache name must be non-empty")
        self._evictable_caches[name] = callback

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
        enforce_t3_circuit_breaker: bool = False,
    ) -> AsyncGenerator[ResourceSnapshot]:
        """Serialize heavy stages across tasks & processes, evict warm caches, and gate RAM/PSI."""
        await self._heavy_semaphore.acquire()
        lock_fd: int | None = None
        cancel_ev = threading.Event()
        try:
            lock_path = self.settings.resolved_data_dir() / _HEAVY_LOCK_FILENAME
            acquire_task: asyncio.Task[int] = asyncio.create_task(
                asyncio.to_thread(_acquire_flock, lock_path, cancel_ev)
            )
            try:
                lock_fd = await asyncio.shield(acquire_task)
            except BaseException:
                cancel_ev.set()
                # Settle shielded thread uninterruptibly so an already-acquired flock FD never leaks
                while not acquire_task.done():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await asyncio.shield(acquire_task)
                if not acquire_task.cancelled() and acquire_task.exception() is None:
                    leaked_fd = acquire_task.result()
                    with contextlib.suppress(OSError):
                        _release_flock(leaked_fd)
                raise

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

            if (
                snapshot.psi_memory_some_avg10 is not None
                and snapshot.psi_memory_some_avg10 > self.settings.max_psi_memory_avg10
            ):
                raise InsufficientResourcesError(
                    f"Stage '{stage_name}' blocked: PSI memory avg10 "
                    f"{snapshot.psi_memory_some_avg10:.2f} > limit "
                    f"{self.settings.max_psi_memory_avg10:.2f}"
                )

            if "birefnet" in stage_name.lower() and not self.can_run_birefnet(snapshot):
                raise InsufficientResourcesError(
                    f"Stage '{stage_name}' blocked: free RAM {snapshot.free_ram_gib:.2f} GiB "
                    f"< birefnet_min_free_ram_gib ({self.settings.birefnet_min_free_ram_gib:.2f})"
                )

            directive = self.evaluate_degradation(snapshot)
            if (
                enforce_t3_circuit_breaker
                and directive.tier is DegradationTier.T3_CRITICAL
            ):
                raise InsufficientResourcesError(
                    f"Stage '{stage_name}' blocked by T3_CRITICAL circuit breaker "
                    f"(retry_after={directive.retry_after_seconds}s): "
                    f"{', '.join(directive.reasons)}"
                )

            self._active_stage = stage_name
            yield snapshot
        finally:
            self._active_stage = None
            try:
                if lock_fd is not None:
                    with contextlib.suppress(OSError):
                        _release_flock(lock_fd)
            finally:
                self._heavy_semaphore.release()
