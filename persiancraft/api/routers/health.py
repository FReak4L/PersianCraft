"""Health, resource probe, backup, and credit kill-switch routes."""

from __future__ import annotations

import shutil
import sqlite3
import threading
import time
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.db import utc_now_iso
from persiancraft.core.governor import probe_resources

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


def _check_sqlite_wal_write(container: ContainerDep) -> dict[str, Any]:
    conn: sqlite3.Connection | None = None
    try:
        conn = container.db.connect()
        mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
        journal_mode = str(mode_row[0]).lower() if mode_row else ""
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            INSERT INTO system_flags(key, value_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at
            """,
            ("_readiness_probe", '{"ok":true}', utc_now_iso()),
        )
        conn.execute("ROLLBACK")
        wal_ok = journal_mode == "wal"
        return {
            "ok": wal_ok,
            "journal_mode": journal_mode,
            "writable": True,
        }
    except (sqlite3.Error, OSError) as exc:
        return {
            "ok": False,
            "journal_mode": None,
            "writable": False,
            "error": type(exc).__name__,
        }
    finally:
        if conn is not None:
            try:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            conn.close()


def _check_sqlite_wal_write_cached(
    container: ContainerDep,
    *,
    force: bool = False,
) -> dict[str, Any]:
    connect_target = getattr(container.db.connect, "__func__", container.db.connect)
    cache_key = (id(container.db), id(connect_target), str(container.db.db_path))
    now = time.monotonic()
    with _SQLITE_PROBE_LOCK:
        if not force:
            cached = _SQLITE_PROBE_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _SQLITE_PROBE_TTL_SECONDS:
                return dict(cached[1])
        result = _check_sqlite_wal_write(container)
        if len(_SQLITE_PROBE_CACHE) >= 64:
            _SQLITE_PROBE_CACHE.clear()
        _SQLITE_PROBE_CACHE[cache_key] = (time.monotonic(), dict(result))
        return result


@router.get("/health/ready")
def health_ready(
    container: ContainerDep,
    force: bool = False,
) -> JSONResponse:
    """Deep readiness probe: SQLite WAL write, ffmpeg+node binaries, and free disk space."""
    sqlite_check = _check_sqlite_wal_write_cached(container, force=force)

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
    try:
        snap = probe_resources(container.settings.resolved_data_dir())
        free_gib = float(getattr(snap, "free_disk_gib", getattr(snap, "disk_free_gib", 0.0)))
        disk_check: dict[str, Any] = {
            "ok": free_gib >= min_gib,
            "free_disk_gib": round(free_gib, 4),
            "min_free_disk_gib": min_gib,
        }
    except OSError as exc:
        disk_check = {
            "ok": False,
            "free_disk_gib": None,
            "min_free_disk_gib": min_gib,
            "error": type(exc).__name__,
        }

    all_ok = bool(sqlite_check["ok"] and binaries_check["ok"] and disk_check["ok"])
    return JSONResponse(
        status_code=200 if all_ok else 503,
        content={
            "status": "ready" if all_ok else "not_ready",
            "checks": {
                "sqlite_wal_write": sqlite_check,
                "binaries": binaries_check,
                "disk_space": disk_check,
            },
        },
    )


@router.get("/system/resources")
def system_resources(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    snap = probe_resources(container.settings.resolved_data_dir())
    return {
        "runtime_profile": container.settings.runtime_profile,
        "snapshot": snap.to_dict(),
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
