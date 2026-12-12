"""Project CRUD, Live Overlay Composition, 16-Rule Linter, Pre-Flight Credits & Export routes."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field, ValidationError

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.cas import build_semantic_audio_blocks
from persiancraft.core.container import StudioContainer
from persiancraft.core.domain import (
    AdCampaignSpec,
    BrandKitSpec,
    OverlayLayerSpec,
    PluginKind,
    ProjectSpecV1,
)
from persiancraft.core.hooks import HookEvent
from persiancraft.core.persian import (
    bind_persian_orphans,
    build_token_crosswalk,
    isolate_bidi_html,
    normalize_persian,
    strip_audio_tags,
    wrap_rtl_caption_lines,
)
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import redact_secrets

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


class PersianPreviewRequest(BaseModel):
    display_text: str = Field(max_length=2500)
    tts_text: str | None = Field(default=None, max_length=2500)
    max_chars_per_line: int = Field(default=22, ge=1, le=120)
    max_lines: int = Field(default=2, ge=1, le=10)


def _load_project_context(
    container: StudioContainer, project_id: str
) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
    row = container.db.get_project(project_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    try:
        spec = ProjectSpecV1.model_validate_json(row["spec_json"])

        brand_kit: BrandKitSpec | None = None
        if spec.project_meta.brand_kit_id:
            bk_row = container.db.get_brand_kit(spec.project_meta.brand_kit_id)
            if bk_row:
                brand_kit = BrandKitSpec.model_validate_json(bk_row["spec_json"])

        ad_campaign: AdCampaignSpec | None = None
        if spec.project_meta.ad_campaign_id:
            ad_row = container.db.get_ad_campaign(spec.project_meta.ad_campaign_id)
            if ad_row:
                ad_campaign = AdCampaignSpec.model_validate_json(ad_row["spec_json"])
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc

    return spec, brand_kit, ad_campaign


@router.get("")
def list_projects(
    container: ContainerDep,
    _op: OperatorDep,
    status_filter: str | None = None,
) -> dict:
    rows = container.db.list_projects(status=status_filter)
    projects = [json.loads(r["spec_json"]) for r in rows]
    return {"count": len(projects), "projects": projects}


@router.put("/{project_id}")
def upsert_project(
    project_id: str,
    spec: ProjectSpecV1,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    if spec.project_meta.id != project_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Path project_id must match spec.project_meta.id",
        )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
        brand_kit_id=spec.project_meta.brand_kit_id,
        ad_campaign_id=spec.project_meta.ad_campaign_id,
    )
    container.db.append_audit_log(operator, "upsert_project", target=project_id)
    return {"project": spec.model_dump()}


@router.get("/{project_id}")
def get_project(
    project_id: str,
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    spec, _, _ = _load_project_context(container, project_id)
    return {"project": spec.model_dump()}


@router.delete("/{project_id}")
def delete_project(
    project_id: str,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    deleted = container.db.delete_project(project_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    container.db.append_audit_log(operator, "delete_project", target=project_id)
    return {"deleted": True, "id": project_id}


@router.post("/{project_id}/compose")
async def compose_project_layers(
    project_id: str,
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    spec, brand_kit, ad_campaign = await asyncio.to_thread(
        _load_project_context, container, project_id
    )
    before_payload, _errs = await container.hooks.emit(
        HookEvent.BEFORE_COMPOSE_LAYERS,
        {
            "project_id": project_id,
            "brand_kit_id": spec.project_meta.brand_kit_id,
            "ad_campaign_id": spec.project_meta.ad_campaign_id,
            "extra_overlays": [],
        },
    )

    raw_extra_overlays = before_payload.get("extra_overlays") or []
    injected_overlays: list[OverlayLayerSpec] = []
    if isinstance(raw_extra_overlays, list):
        try:
            for item in raw_extra_overlays:
                if isinstance(item, OverlayLayerSpec):
                    injected_overlays.append(item)
                elif isinstance(item, dict):
                    injected_overlays.append(OverlayLayerSpec.model_validate(item))
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=redact_secrets(str(exc)),
            ) from exc

    effective_spec = (
        spec.model_copy(update={"custom_overlays": [*spec.custom_overlays, *injected_overlays]})
        if injected_overlays
        else spec
    )

    graph = await asyncio.to_thread(
        container.compositor.compile,
        effective_spec,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        safe_zones_path=container.safe_zones_path(),
    )
    await container.hooks.emit(
        HookEvent.AFTER_COMPOSE_LAYERS,
        {
            "project_id": project_id,
            "layer_count": len(graph.layers),
            "auto_paid_placement_triggered": graph.auto_paid_placement_triggered,
            "injected_overlay_count": len(injected_overlays),
        },
    )
    return {"composition_graph": graph.model_dump()}


@router.post("/{project_id}/lint")
def lint_project(
    project_id: str,
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    spec, brand_kit, ad_campaign = _load_project_context(container, project_id)
    graph = container.compositor.compile(
        spec,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        safe_zones_path=container.safe_zones_path(),
    )
    report = container.linter.lint(
        spec,
        graph=graph,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        safe_zones_path=container.safe_zones_path(),
    )
    return {"qa_report": report.model_dump()}


@router.post("/{project_id}/preflight")
def preflight_estimate(
    project_id: str,
    container: ContainerDep,
    _op: OperatorDep,
    promo_mult: Annotated[float, Query(gt=0.0, le=2.0)] = 1.0,
) -> dict:
    spec, _, _ = _load_project_context(container, project_id)
    container.ledger.reconcile_stale_reservations()
    blocks = build_semantic_audio_blocks(spec)
    cached_keys = {b.cache_key for b in blocks if container.cas.has(b.cache_key)}
    estimate = container.ledger.estimate_project_preflight(
        blocks, cached_keys, promo_mult=promo_mult, project_id=project_id
    )
    return {
        "project_id": project_id,
        "blocks": [b.model_dump() for b in blocks],
        "preflight": estimate,
    }


@router.post("/{project_id}/export-plan")
def build_export_plan(
    project_id: str,
    container: ContainerDep,
    _op: OperatorDep,
) -> dict:
    spec, brand_kit, ad_campaign = _load_project_context(container, project_id)
    graph = container.compositor.compile(
        spec,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        safe_zones_path=container.safe_zones_path(),
    )
    try:
        export_plugin: Any = container.registry.resolve(PluginKind.EXPORT)
    except PluginNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=redact_secrets(str(exc)),
        ) from exc
    manifest = export_plugin.build_export_manifest(spec, graph)
    return {"export_manifest": manifest}


@router.post("/persian-preview")
def persian_preview(
    body: PersianPreviewRequest,
    _op: OperatorDep,
) -> dict:
    norm = normalize_persian(body.display_text)
    stripped, spans = strip_audio_tags(norm)
    bound = bind_persian_orphans(stripped)
    lines = wrap_rtl_caption_lines(
        bound, max_chars_per_line=body.max_chars_per_line, max_lines=body.max_lines
    )
    html_lines = [isolate_bidi_html(line) for line in lines]
    crosswalk = build_token_crosswalk(stripped, normalize_persian(body.tts_text or stripped))
    return {
        "normalized": norm,
        "caption_safe": stripped,
        "stripped_tags": spans,
        "orphan_bound": bound,
        "lines": lines,
        "bidi_html_lines": html_lines,
        "token_crosswalk": crosswalk,
    }
