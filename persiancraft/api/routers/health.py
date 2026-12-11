"""Health, resource probe, backup, and credit kill-switch routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from persiancraft.api.deps import get_container, require_operator
from persiancraft.core.container import StudioContainer
from persiancraft.core.governor import probe_resources

router = APIRouter(prefix="/api/v1", tags=["system"])


class KillSwitchRequest(BaseModel):
    enabled: bool


@router.get("/health")
def health(container: StudioContainer = Depends(get_container)) -> dict:
    return {
        "status": "ok",
        "app": container.settings.app_name,
        "runtime_profile": container.settings.runtime_profile,
        "schema_version": container.db.get_schema_version(),
        "plugin_count": len(container.registry.list_manifests()),
        "kill_switch": container.ledger.is_kill_switch_active(),
    }


@router.get("/system/resources")
def system_resources(
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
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
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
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
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
) -> dict:
    backup_path = container.db.online_backup(container.settings.resolved_backups_dir())
    container.db.append_audit_log(
        operator,
        "online_backup",
        target=backup_path.name,
        detail={"size_bytes": backup_path.stat().st_size},
    )
    return {"backup_file": backup_path.name, "size_bytes": backup_path.stat().st_size}
