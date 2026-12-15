"""Health, resource probe, backup, and credit kill-switch routes."""

from __future__ import annotations

import os
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.governor import _resolve_existing_dir, probe_resources

router = APIRouter(prefix="/api/v1", tags=["system"])

_SQLITE_PROBE_TTL_SECONDS = 5.0
_SQLITE_PROBE_LOCK = threading.Lock()
_SQLITE_PROBE_CACHE: dict[tuple[int, int, str], tuple[float, dict[str, Any]]] = {}


class KillSwitchRequest(BaseModel):
    enabled: bool


@router.get("/health")
def health(container: ContainerDep) -> dict:
    return {
        "status": "ok",
        "app": container.settings.app_name,
        "runtime_profile": container.settings.runtime_profile,
        "schema_version": container.db.get_schema_version(),
        "plugin_count": len(container.registry.list_manifests()),
        "kill_switch": container.ledger.is_kill_switch_active(),
    }


def _check_sqlite_read_only(container: ContainerDep) -> dict[str, Any]:
    """Verify SQLite readability and WAL journal mode without acquiring any write lock."""
    conn: sqlite3.Connection | None = None
    try:
        try:
            conn = container.db.connect(read_only=True)
        except TypeError as exc:
            if "read_only" not in str(exc):
                raise
            conn = container.db.connect()
        ping_row = conn.execute("SELECT 1;").fetchone()
        read_ok = ping_row is not None and int(ping_row[0]) == 1
        mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
        journal_mode = str(mode_row[0]).lower() if mode_row else ""
        wal_ok = journal_mode == "wal"
        return {
            "ok": bool(read_ok and wal_ok),
            "journal_mode": journal_mode,
            "readable": bool(read_ok),
            "read_only_probe": True,
        }
    except (sqlite3.Error, OSError) as exc:
        return {
            "ok": False,
            "journal_mode": None,
            "readable": False,
            "read_only_probe": True,
            "error": type(exc).__name__,
        }
    finally:
        if conn is not None:
            conn.close()


def _check_sqlite_wal_write_cached(container: ContainerDep) -> dict[str, Any]:
    """Return TTL-cached read-only SQLite WAL readiness probe (immune to unauth cache-bust)."""
    connect_target = getattr(container.db.connect, "__func__", container.db.connect)
    cache_key = (id(container.db), id(connect_target), str(container.db.db_path))
    now = time.monotonic()
    with _SQLITE_PROBE_LOCK:
        cached = _SQLITE_PROBE_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _SQLITE_PROBE_TTL_SECONDS:
            return dict(cached[1])
        result = _check_sqlite_read_only(container)
        if len(_SQLITE_PROBE_CACHE) >= 64:
            _SQLITE_PROBE_CACHE.clear()
        _SQLITE_PROBE_CACHE[cache_key] = (time.monotonic(), dict(result))
        return result


@router.get("/health/ready")
def health_ready(
    container: ContainerDep,
) -> JSONResponse:
    """Deep readiness probe: read-only SQLite WAL check, ffmpeg+node binaries, and free disk."""
    sqlite_check = _check_sqlite_wal_write_cached(container)

    if container.settings.split_render_worker:
        binaries_check: dict[str, Any] = {
            "ok": True,
            "mode": "delegated_to_render_worker",
            "ffmpeg": None,
            "node": None,
            "missing": [],
        }
    else:
        locator = getattr(container, "binary_locator", shutil.which)
        ffmpeg_ok = bool(locator("ffmpeg"))
        node_ok = bool(locator("node"))
        missing_bins = [
            name for name, present in (("ffmpeg", ffmpeg_ok), ("node", node_ok)) if not present
        ]
        binaries_check = {
            "ok": ffmpeg_ok and node_ok,
            "mode": "local",
            "ffmpeg": ffmpeg_ok,
            "node": node_ok,
            "missing": missing_bins,
        }

    min_gib = float(container.settings.min_free_disk_gib)
    min_ram_mib = float(container.settings.min_free_ram_mib)
    max_psi_mem = float(container.settings.max_psi_memory_avg10)

    candidates: list[tuple[str, Path]] = [
        ("data", container.settings.resolved_data_dir()),
        ("tmp", Path("/tmp")),  # noqa: S108
        ("assets", container.settings.resolved_assets_dir()),
        ("backups", container.settings.resolved_backups_dir()),
    ]
    raw_queue_dir = os.environ.get("PERSIANCRAFT_QUEUE_DIR", "").strip()
    queue_path = Path(raw_queue_dir) if raw_queue_dir else Path("/var/lib/persiancraft/queue")
    if queue_path.exists():
        candidates.append(("queue", queue_path))

    deduped_mounts: list[tuple[list[str], Path]] = []
    seen_devs: dict[int, int] = {}
    for label, candidate in candidates:
        existing = _resolve_existing_dir(candidate)
        try:
            dev_id = os.stat(existing).st_dev
        except OSError:
            deduped_mounts.append(([label], candidate))
            continue
        if dev_id in seen_devs:
            deduped_mounts[seen_devs[dev_id]][0].append(label)
        else:
            seen_devs[dev_id] = len(deduped_mounts)
            deduped_mounts.append(([label], candidate))

    mount_results: list[dict[str, Any]] = []
    primary_snap: Any = None
    min_observed_gib: float | None = None
    all_mounts_ok = True
    try:
        for labels, mount_path in deduped_mounts:
            snap = probe_resources(mount_path)
            if primary_snap is None:
                primary_snap = snap
            free_gib = float(getattr(snap, "free_disk_gib", getattr(snap, "disk_free_gib", 0.0)))
            mount_ok = free_gib >= min_gib
            all_mounts_ok = all_mounts_ok and mount_ok
            min_observed_gib = (
                free_gib if min_observed_gib is None else min(min_observed_gib, free_gib)
            )
            mount_results.append(
                {
                    "labels": labels,
                    "path": str(mount_path),
                    "ok": mount_ok,
                    "free_disk_gib": round(free_gib, 4),
                }
            )
        disk_check: dict[str, Any] = {
            "ok": all_mounts_ok,
            "free_disk_gib": round(min_observed_gib or 0.0, 4),
            "min_free_disk_gib": min_gib,
            "mounts": mount_results,
        }
    except OSError as exc:
        disk_check = {
            "ok": False,
            "free_disk_gib": None,
            "min_free_disk_gib": min_gib,
            "mounts": mount_results,
            "error": type(exc).__name__,
        }

    if primary_snap is not None:
        free_ram_mib = float(getattr(primary_snap, "free_ram_mib", 0.0))
        memory_check: dict[str, Any] = {
            "ok": free_ram_mib >= min_ram_mib,
            "free_ram_mib": round(free_ram_mib, 2),
            "min_free_ram_mib": min_ram_mib,
        }
        psi_mem_val = getattr(primary_snap, "psi_memory_some_avg10", None)
        psi_check: dict[str, Any] = {
            "ok": psi_mem_val is None or float(psi_mem_val) <= max_psi_mem,
            "psi_memory_some_avg10": psi_mem_val,
            "max_psi_memory_avg10": max_psi_mem,
        }
    else:
        memory_check = {
            "ok": False,
            "free_ram_mib": None,
            "min_free_ram_mib": min_ram_mib,
        }
        psi_check = {
            "ok": False,
            "psi_memory_some_avg10": None,
            "max_psi_memory_avg10": max_psi_mem,
        }

    all_ok = bool(
        sqlite_check["ok"]
        and binaries_check["ok"]
        and disk_check["ok"]
        and memory_check["ok"]
        and psi_check["ok"]
    )
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={
            "status": "ready" if all_ok else "not_ready",
            "checks": {
                "sqlite_wal_write": sqlite_check,
                "binaries": binaries_check,
                "disk_space": disk_check,
                "memory": memory_check,
                "psi_memory": psi_check,
            },
        },
    )


@router.get("/system/resources")
def system_resources(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    snap = probe_resources(container.settings.resolved_data_dir())
    degradation = container.governor.evaluate_degradation(snap)
    return {
        "runtime_profile": container.settings.runtime_profile,
        "profile_limits": container.governor.profile_limits,
        "snapshot": snap.to_dict(),
        "degradation": degradation.to_dict(),
        "birefnet_allowed": container.governor.can_run_birefnet(snap),
        "daily_credits_used": container.ledger.daily_spent_or_reserved(),
        "daily_credit_cap": container.settings.daily_credit_cap,
        "kill_switch": container.ledger.is_kill_switch_active(),
    }


@router.post("/system/kill-switch")
def toggle_kill_switch(
    body: KillSwitchRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    container.ledger.set_kill_switch(body.enabled)
    container.db.append_audit_log(
        operator,
        "toggle_kill_switch",
        target="synthesis_kill_switch",
        detail={"enabled": body.enabled},
    )
    return {"kill_switch": container.ledger.is_kill_switch_active()}


@router.post("/system/backup")
def trigger_backup(
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    backup_path = container.db.online_backup(container.settings.resolved_backups_dir())
    container.db.append_audit_log(
        operator,
        "online_backup",
        target=backup_path.name,
        detail={"size_bytes": backup_path.stat().st_size},
    )
    return {"backup_file": backup_path.name, "size_bytes": backup_path.stat().st_size}
