"""Modular Ad Campaigns & Reusable Video Overlay Template/Preset routes."""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, status

from persiancraft.api.deps import get_container, require_operator
from persiancraft.core.container import StudioContainer
from persiancraft.core.domain import AdCampaignSpec, OverlayLayerSpec, OverlayLayerType

router = APIRouter(prefix="/api/v1", tags=["campaigns-and-overlays"])


@router.get("/ad-campaigns")
def list_ad_campaigns(
    enabled_only: bool = False,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    rows = container.db.list_ad_campaigns(enabled_only=enabled_only)
    items = [json.loads(r["spec_json"]) for r in rows]
    return {"count": len(items), "ad_campaigns": items}


@router.put("/ad-campaigns/{campaign_id}")
def upsert_ad_campaign(
    campaign_id: str,
    spec: AdCampaignSpec,
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
) -> dict:
    if spec.id != campaign_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path campaign_id must match spec.id",
        )
    container.db.upsert_ad_campaign(
        spec.id, spec.name, spec.sponsor_name, spec.enabled, spec.model_dump_json()
    )
    container.db.append_audit_log(operator, "upsert_ad_campaign", target=spec.id)
    return {"ad_campaign": spec.model_dump()}


@router.get("/ad-campaigns/{campaign_id}")
def get_ad_campaign(
    campaign_id: str,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    row = container.db.get_ad_campaign(campaign_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="AdCampaign not found")
    return {"ad_campaign": json.loads(row["spec_json"])}


@router.delete("/ad-campaigns/{campaign_id}")
def delete_ad_campaign(
    campaign_id: str,
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
) -> dict:
    deleted = container.db.delete_ad_campaign(campaign_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="AdCampaign not found")
    container.db.append_audit_log(operator, "delete_ad_campaign", target=campaign_id)
    return {"deleted": True, "id": campaign_id}


@router.get("/overlay-templates")
def list_overlay_templates(
    layer_type: OverlayLayerType | None = None,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    rows = container.db.list_overlay_templates(
        layer_type=layer_type.value if layer_type else None
    )
    items = [json.loads(r["spec_json"]) for r in rows]
    return {"count": len(items), "overlay_templates": items}


@router.put("/overlay-templates/{template_id}")
def upsert_overlay_template(
    template_id: str,
    spec: OverlayLayerSpec,
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
) -> dict:
    if spec.id != template_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path template_id must match spec.id",
        )
    container.db.upsert_overlay_template(
        spec.id, spec.id, spec.layer_type.value, spec.model_dump_json()
    )
    container.db.append_audit_log(operator, "upsert_overlay_template", target=spec.id)
    return {"overlay_template": spec.model_dump()}


@router.get("/overlay-presets")
def get_overlay_presets(
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    return container.load_json_config("overlay_presets.json")
