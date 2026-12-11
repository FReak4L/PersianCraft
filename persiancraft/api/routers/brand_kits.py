"""Modular Channel BrandKit routes (logo/watermark, voice, fonts, LUT, safe-zone)."""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException, status

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.domain import BrandKitSpec

router = APIRouter(prefix="/api/v1/brand-kits", tags=["brand-kits"])


@router.get("")
def list_brand_kits(
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    rows = container.db.list_brand_kits()
    kits = [json.loads(r["spec_json"]) for r in rows]
    return {"count": len(kits), "brand_kits": kits}


@router.put("/{kit_id}")
def upsert_brand_kit(
    kit_id: str,
    spec: BrandKitSpec,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    if spec.id != kit_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path kit_id must match spec.id",
        )
    container.db.upsert_brand_kit(spec.id, spec.name, spec.model_dump_json())
    container.db.append_audit_log(operator, "upsert_brand_kit", target=spec.id)
    return {"brand_kit": spec.model_dump()}


@router.get("/{kit_id}")
def get_brand_kit(
    kit_id: str,
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    row = container.db.get_brand_kit(kit_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="BrandKit not found")
    return {"brand_kit": json.loads(row["spec_json"])}


@router.delete("/{kit_id}")
def delete_brand_kit(
    kit_id: str,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    deleted = container.db.delete_brand_kit(kit_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="BrandKit not found")
    container.db.append_audit_log(operator, "delete_brand_kit", target=kit_id)
    return {"deleted": True, "id": kit_id}
