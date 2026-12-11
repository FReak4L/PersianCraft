"""Project CRUD, Live Overlay Composition, 16-Rule Linter, Pre-Flight Credits & Export routes."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from persiancraft.api.deps import get_container, require_operator
from persiancraft.core.cas import build_semantic_audio_blocks
from persiancraft.core.container import StudioContainer
from persiancraft.core.domain import (
    AdCampaignSpec,
    BrandKitSpec,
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

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


class PersianPreviewRequest(BaseModel):
    display_text: str
    tts_text: str | None = None
    max_chars_per_line: int = 22
    max_lines: int = 2


def _load_project_context(
    container: StudioContainer, project_id: str
) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
    row = container.db.get_project(project_id)
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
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

    return spec, brand_kit, ad_campaign


@router.get("")
def list_projects(
    status_filter: str | None = None,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    rows = container.db.list_projects(status=status_filter)
    projects = [json.loads(r["spec_json"]) for r in rows]
    return {"count": len(projects), "projects": projects}


@router.put("/{project_id}")
def upsert_project(
    project_id: str,
    spec: ProjectSpecV1,
    container: StudioContainer = Depends(get_container),
    operator: str = Depends(require_operator),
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
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    spec, _, _ = _load_project_context(container, project_id)
    return {"project": spec.model_dump()}


@router.post("/{project_id}/compose")
async def compose_project_layers(
    project_id: str,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    spec, brand_kit, ad_campaign = _load_project_context(container, project_id)
    await container.hooks.emit(
        HookEvent.BEFORE_COMPOSE_LAYERS,
        {"project_id": project_id, "brand_kit_id": spec.project_meta.brand_kit_id},
    )
    graph = container.compositor.compile(
        spec,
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
        },
    )
    return {"composition_graph": graph.model_dump()}


@router.post("/{project_id}/lint")
def lint_project(
    project_id: str,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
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
    promo_mult: float = 1.0,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    spec, _, _ = _load_project_context(container, project_id)
    blocks = build_semantic_audio_blocks(spec)
    cached_keys = {b.cache_key for b in blocks if container.cas.has(b.cache_key)}
    estimate = container.ledger.estimate_project_preflight(
        blocks, cached_keys, promo_mult=promo_mult
    )
    return {
        "project_id": project_id,
        "blocks": [b.model_dump() for b in blocks],
        "preflight": estimate,
    }


@router.post("/{project_id}/export-plan")
def build_export_plan(
    project_id: str,
    container: StudioContainer = Depends(get_container),
    _op: str = Depends(require_operator),
) -> dict:
    spec, brand_kit, ad_campaign = _load_project_context(container, project_id)
    graph = container.compositor.compile(
        spec,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        safe_zones_path=container.safe_zones_path(),
    )
    export_plugin: Any = container.registry.resolve(PluginKind.EXPORT)
    manifest = export_plugin.build_export_manifest(spec, graph)
    return {"export_manifest": manifest}


@router.post("/persian-preview")
def persian_preview(
    body: PersianPreviewRequest,
    _op: str = Depends(require_operator),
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
