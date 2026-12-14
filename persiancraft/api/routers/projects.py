"""Project CRUD, Live Overlay Composition, 16-Rule Linter, Pre-Flight Credits & Export routes."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, Field, ValidationError

from persiancraft.api.deps import ContainerDep, OperatorDep
from persiancraft.core.cas import (
    build_semantic_audio_blocks,
    prepare_billable_audio_blocks,
)
from persiancraft.core.container import (
    ProjectNotFoundError,
    StudioContainer,
    normalize_project_references,
)
from persiancraft.core.db import serialize_project_spec_json
from persiancraft.core.domain import (
    AdCampaignSpec,
    BrandKitSpec,
    OverlayLayerSpec,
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
from persiancraft.core.security import (
    SecurityViolationError,
    redact_secrets,
    validate_upload_bytes,
)
from persiancraft.providers.export.adapters import resolve_publish_sheet_exporter

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])

_SAFE_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_ASSET_UPLOAD_BYTES = 10_000_000
_MAX_ASSET_UPLOAD_B64_CHARS = 14_000_000


class PersianPreviewRequest(BaseModel):
    display_text: str = Field(max_length=2500)
    tts_text: str | None = Field(default=None, max_length=2500)
    max_chars_per_line: int = Field(default=22, ge=1, le=120)
    max_lines: int = Field(default=2, ge=1, le=10)


class AssetUploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_b64: str = Field(min_length=1, max_length=_MAX_ASSET_UPLOAD_B64_CHARS)


def _atomic_write_upload_bytes(target_path: Path, raw_bytes: bytes) -> None:
    """Atomically write validated upload bytes via temp sibling + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_project_context(
    container: StudioContainer,
    project_id: str,
    *,
    require_references: bool = True,
) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
    return container.load_project_context(project_id, require_references=require_references)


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
    spec = normalize_project_references(spec)
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=serialize_project_spec_json(spec),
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
    spec, _, _ = _load_project_context(container, project_id, require_references=False)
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
    billable_blocks = prepare_billable_audio_blocks(
        blocks, voice_provider=spec.audio_config.voice_provider
    )
    estimate = container.ledger.estimate_project_preflight(
        billable_blocks, cached_keys, promo_mult=promo_mult, project_id=project_id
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
    export_plugin = resolve_publish_sheet_exporter(container.registry)
    if export_plugin is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No publish-sheet export provider is enabled",
        )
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


@router.post("/{project_id}/assets/upload")
async def upload_project_asset(
    project_id: str,
    body: AssetUploadRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    """Validate uploaded asset bytes (magic bytes + SVG XSS scan) and write atomically."""
    if not _SAFE_PROJECT_ID_RE.fullmatch(project_id):
        raise SecurityViolationError(f"Unsafe project_id rejected: '{project_id}'")

    row = await asyncio.to_thread(container.db.get_project, project_id)
    if row is None:
        raise ProjectNotFoundError(f"Project '{project_id}' not found")

    try:
        raw_bytes = base64.b64decode(body.content_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SecurityViolationError("Invalid base64 upload payload") from exc

    uuid_filename, mime = await asyncio.to_thread(
        validate_upload_bytes,
        body.filename,
        raw_bytes,
        max_bytes=_MAX_ASSET_UPLOAD_BYTES,
    )

    declared_ext = Path(body.filename.strip()).suffix.lower()
    norm_declared = ".jpg" if declared_ext == ".jpeg" else declared_ext
    detected_ext = Path(uuid_filename).suffix.lower()
    norm_detected = ".jpg" if detected_ext == ".jpeg" else detected_ext
    if not norm_declared or norm_declared != norm_detected:
        raise SecurityViolationError(
            f"Declared extension '{declared_ext or '<none>'}' does not match "
            f"detected content type '{mime}'"
        )

    uploads_root = container.settings.resolved_uploads_dir().resolve()
    project_dir = (uploads_root / project_id).resolve()
    if project_dir.parent != uploads_root:
        raise SecurityViolationError("Upload directory escapes studio uploads root")
    target_path = (project_dir / uuid_filename).resolve()
    if target_path.parent != project_dir:
        raise SecurityViolationError("Upload target path escapes project uploads directory")

    await asyncio.to_thread(_atomic_write_upload_bytes, target_path, raw_bytes)

    asset_ref = f"uploads/{project_id}/{uuid_filename}"
    await asyncio.to_thread(
        container.db.append_audit_log,
        operator,
        "upload_project_asset",
        target=asset_ref,
        detail={"mime_type": mime, "bytes": len(raw_bytes)},
    )
    return {
        "asset_ref": asset_ref,
        "filename": uuid_filename,
        "mime_type": mime,
        "bytes": len(raw_bytes),
    }
