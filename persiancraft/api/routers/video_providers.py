"""Authenticated, rate-limited zero-credit Video-Gen API checker & manifest pre-flight routes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from decimal import Decimal
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from persiancraft.api.deps import ContainerDep, OperatorDep, require_operator
from persiancraft.core.domain import PluginKind
from persiancraft.core.ledger import CreditGovernorError, usd_to_canonical_credits
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import SecurityViolationError, redact_secrets, redact_value
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.cas import (
    build_video_cas_input_fingerprint,
    compute_legacy_video_cas_key_v1,
    compute_legacy_video_cas_key_v2,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import (
    CostEstimate,
    ProbeLevel,
    ProbeResult,
    VideoGenRequest,
    VideoProvidersCatalog,
    clamp_billed_duration_sec,
    is_pricing_stale,
)
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    validate_comfyui_workflow_single_batch,
)
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    RoutedBeatDecision,
    route_manifest_beats,
)

router = APIRouter(
    prefix="/api/v1/video-providers",
    tags=["video-providers"],
    dependencies=[Depends(require_operator)],
)


class ProbeProviderRequest(BaseModel):
    provider_id: str = Field(min_length=1, max_length=64)
    level: ProbeLevel = "L0"
    sample_request: VideoGenRequest | None = None


class QuoteProviderRequest(BaseModel):
    provider_id: str = Field(min_length=1, max_length=64)
    request: VideoGenRequest
    check_cas: bool = True
    live_estimate: bool = False
    conditioning_sha256s: list[str] = Field(default_factory=list, max_length=16)
    workflow_hash: str = Field(default="", max_length=128)


class ManifestBeatQuoteItem(BaseModel):
    beat_id: str = Field(min_length=1, max_length=64)
    provider_id: str = Field(min_length=1, max_length=64)
    request: VideoGenRequest
    is_hook: bool = False
    scene_role: str = Field(default="body", max_length=32)
    conditioning_sha256s: list[str] = Field(default_factory=list, max_length=16)
    workflow_hash: str = Field(default="", max_length=128)
    hero_consistency: bool = False


class QuoteManifestRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=128)
    beats: list[ManifestBeatQuoteItem] = Field(default_factory=list, max_length=64)
    audio_credits: int = Field(default=0, ge=0, le=10_000_000)
    expected_max_credits: int | None = Field(default=None, ge=0, le=10_000_000)
    check_cas: bool = True
    apply_routing_policy: bool = False


class ReconcileUnknownRequest(BaseModel):
    step_id: str = Field(min_length=1, max_length=128)
    resolution: Literal["release", "commit"]
    evidence_ref: str = Field(min_length=1, max_length=512)
    actual_usd: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        le=Decimal("10000"),
        allow_inf_nan=False,
    )


def _enforce_rate_limit(container: ContainerDep, operator: str, endpoint: str) -> None:
    allowed, retry_after = container.video_rate_limiter.check(f"{operator}:{endpoint}")
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded for {endpoint}; retry after {retry_after}s",
            headers={"Retry-After": str(int(retry_after))},
        )


def _get_video_adapter(container: ContainerDep, provider_id: str) -> BaseVideoGenAdapter:
    cleaned = provider_id.strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="provider_id must be non-empty",
        )
    try:
        plugin = container.registry.get(cleaned)
    except PluginNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=redact_secrets(str(exc)),
        ) from exc
    if not isinstance(plugin, BaseVideoGenAdapter):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Plugin '{cleaned}' is not a video_gen provider",
        )
    return plugin


def _ensure_cloud_http_client(
    container: ContainerDep,
    adapter: BaseVideoGenAdapter,
) -> None:
    """Lazily wire the shared pooled httpx.AsyncClient before live cloud provider dispatch."""
    if adapter.config.billing_mode == "paid_cloud":
        shared_http = container.http_client
        if getattr(adapter, "_http_client", None) is None:
            adapter.set_http_client(shared_http)


def _get_video_catalog(container: ContainerDep) -> VideoProvidersCatalog:
    """Reuse the startup-validated provider catalog snapshot (zero per-request DNS/disk reload)."""
    if container.video_providers_catalog is not None:
        return container.video_providers_catalog
    return load_video_providers_catalog(container.settings)


def _collect_video_adapters(container: ContainerDep) -> dict[str, BaseVideoGenAdapter]:
    """Return registered `BaseVideoGenAdapter` instances keyed by provider ID."""
    adapters: dict[str, BaseVideoGenAdapter] = {}
    for manifest in container.registry.list_manifests(kind=PluginKind.MEDIA, enabled_only=False):
        plugin = container.registry.get(manifest.id)
        if isinstance(plugin, BaseVideoGenAdapter):
            adapters[plugin.config.id] = plugin
    return adapters


def _validate_http_quote_conditioning(
    req: VideoGenRequest,
    conditioning_sha256s: list[str],
) -> None:
    """Block server-local filesystem path probing via HTTP quote endpoints (CWE-400)."""
    if conditioning_sha256s:
        return
    for item in req.conditioning:
        ref = item.ref.strip()
        if ref.lower().startswith("https://"):
            continue
        if ref.startswith("/") or ".." in ref or "\\" in ref:
            raise SecurityViolationError(
                "HTTP quote conditioning cannot reference server filesystem paths; "
                "supply precomputed conditioning_sha256s or an HTTPS URL"
            )


def _derive_effective_workflow_hash(req: VideoGenRequest, explicit_hash: str) -> str:
    """Derive canonical workflow hash from validated RunPod ComfyUI graph; reject conflicts."""
    cleaned = explicit_hash.strip()
    workflow = req.provider_params.get("workflow")
    if workflow is not None:
        if not isinstance(workflow, Mapping):
            raise SecurityViolationError("provider_params.workflow must be a JSON object")
        derived = validate_comfyui_workflow_single_batch(workflow)
        if cleaned and cleaned != derived:
            raise ValueError(
                "Explicit workflow_hash does not match canonical provider_params.workflow hash"
            )
        return derived
    return cleaned


def _resolve_billed_duration_sec(
    adapter: BaseVideoGenAdapter,
    model_id: str,
    req: VideoGenRequest,
) -> float | None:
    """Resolve billed duration from the adapter's rate card to match provider submission."""
    try:
        norm_mid = BaseVideoGenAdapter._validate_url_path_model_id(model_id)
    except SecurityViolationError:
        norm_mid = model_id.strip().lstrip("/")
    pricing = adapter.config.pricing.get(norm_mid) or adapter.config.pricing.get(model_id)
    if adapter.config.billing_mode == "free_local":
        try:
            billed_dur, _ = clamp_billed_duration_sec(
                req.duration_sec,
                pricing,
                model_id=norm_mid or model_id,
            )
            return billed_dur
        except ValueError:
            return float(req.duration_sec)
    billed_dur, _ = clamp_billed_duration_sec(
        req.duration_sec,
        pricing,
        model_id=norm_mid or model_id,
    )
    return billed_dur


def _is_legacy_duration_compatible(
    requested_duration_sec: float,
    billed_duration_sec: float | None,
) -> bool:
    """Return True iff legacy unquantized duration agrees with current billed duration."""
    if billed_duration_sec is None:
        return True
    return abs(float(requested_duration_sec) - float(billed_duration_sec)) <= 1e-3


def _extract_meta_seed(meta: Mapping[str, Any] | None) -> int | None:
    """Return recorded integer seed (`effective_seed` or `seed`) from CAS metadata if present."""
    if not isinstance(meta, Mapping):
        return None
    for field_name in ("effective_seed", "seed"):
        raw = meta.get(field_name)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    return None


@router.get("/catalog")
def list_video_providers_catalog(
    container: ContainerDep,
    _operator: OperatorDep,
) -> dict[str, Any]:
    """Return redacted video-gen provider catalog, health status, and routing policy (0 network)."""
    catalog = _get_video_catalog(container)
    items: list[dict[str, Any]] = []
    for manifest in container.registry.list_manifests(kind=PluginKind.MEDIA, enabled_only=False):
        plugin = container.registry.get(manifest.id)
        if not isinstance(plugin, BaseVideoGenAdapter):
            continue
        cfg = plugin.config
        items.append(
            {
                "id": cfg.id,
                "name": cfg.name,
                "enabled": manifest.enabled,
                "priority": manifest.priority,
                "billing_mode": cfg.billing_mode,
                "configured": plugin.is_configured(),
                "default_model": cfg.default_model,
                "supported_modes": sorted(plugin.supported_modes),
                "supports_native_audio": plugin.supports_native_audio,
                "pricing_updated_at": cfg.pricing_updated_at,
                "pricing_stale": is_pricing_stale(cfg.pricing_updated_at),
                "retention_ttl_s": cfg.retention_ttl_s,
                "base_url_allowlist": list(cfg.base_url_allowlist),
                "circuit_state": plugin.circuit_breaker.state,
                "models": {
                    m_id: {
                        "usd_per_second": str(m_price.usd_per_second),
                        "usd_flat": str(m_price.usd_flat),
                        "fx_buffer": str(m_price.fx_buffer),
                        "supported_modes": list(m_price.supported_modes),
                        "supports_native_audio": m_price.supports_native_audio,
                    }
                    for m_id, m_price in cfg.pricing.items()
                },
            }
        )
    payload = {
        "schema_version": catalog.schema_version,
        "count": len(items),
        "routing_policy": catalog.routing_policy.model_dump(mode="json"),
        "providers": items,
        "video_budget": {
            "video_budget_enabled": container.settings.video_budget_enabled,
            "video_max_credits_per_job": container.settings.video_max_credits_per_job,
            "video_daily_credit_cap": container.settings.video_daily_credit_cap,
            "allow_manifest_cap_override": container.settings.allow_manifest_cap_override,
        },
    }
    redacted: dict[str, Any] = redact_value(payload)
    return redacted


@router.post("/probe")
async def probe_video_provider(
    body: ProbeProviderRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict[str, Any]:
    """Run a zero-credit L0/L1/L2 health & readiness check for one video provider."""
    _enforce_rate_limit(container, operator, "probe")
    adapter = _get_video_adapter(container, body.provider_id)

    try:
        if body.level == "L0":
            result: ProbeResult = await asyncio.to_thread(adapter.probe_l0)
            return redact_value(result.model_dump(mode="json"))

        if body.level == "L1":
            _ensure_cloud_http_client(container, adapter)
            result = await adapter.probe_l1()
            return redact_value(result.model_dump(mode="json"))

        # L2 zero-credit estimate probe
        req = body.sample_request or VideoGenRequest(
            prompt="3D cutaway mechanical showcase",
            mode="t2v",
            duration_sec=5.0,
        )
        _ensure_cloud_http_client(container, adapter)
        estimate = await adapter.estimate_l2(req, live_estimate=True)
        probe_res = ProbeResult(
            provider_id=adapter.config.id,
            level="L2",
            ok=True,
            configured=adapter.is_configured(),
            auth_verified=estimate.source == "live_estimate_api",
            credits_spent=0,
            pricing_stale=estimate.pricing_stale,
            warnings=list(estimate.warnings),
            details={"estimate": estimate.model_dump(mode="json")},
        )
        return redact_value(probe_res.model_dump(mode="json"))
    except SecurityViolationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc


@router.post("/quote")
async def quote_video_request(
    body: QuoteProviderRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict[str, Any]:
    """Compute a zero-credit CAS-aware cost quote for one video generation request."""
    _enforce_rate_limit(container, operator, "quote")
    adapter = _get_video_adapter(container, body.provider_id)
    model_id = adapter._resolve_model_id(body.request)

    try:
        _validate_http_quote_conditioning(body.request, body.conditioning_sha256s)
        eff_wf_hash = _derive_effective_workflow_hash(body.request, body.workflow_hash)
        billed_dur = _resolve_billed_duration_sec(adapter, model_id, body.request)
        cache_key, effective_seed = compute_video_cas_key(
            provider=adapter.config.id,
            model_id=model_id,
            req=body.request,
            conditioning_sha256s=body.conditioning_sha256s,
            workflow_hash=eff_wf_hash,
            billed_duration_sec=billed_dur,
        )
        cas_path = (
            await asyncio.to_thread(container.video_cas.lookup, cache_key)
            if body.check_cas
            else None
        )
        legacy_cas_unverified = False
        legacy_v1_key: str | None = None
        if cas_path is None and body.check_cas:
            v2_inputs = build_video_cas_input_fingerprint(body.request)
            legacy_v1_candidate_key, _ = compute_legacy_video_cas_key_v1(
                provider=adapter.config.id,
                model_id=model_id,
                req=body.request,
                conditioning_sha256s=body.conditioning_sha256s,
                workflow_hash=eff_wf_hash,
            )
            if _is_legacy_duration_compatible(body.request.duration_sec, billed_dur):
                legacy_v1_key = legacy_v1_candidate_key
                legacy_v2_key, legacy_v2_seed = compute_legacy_video_cas_key_v2(
                    provider=adapter.config.id,
                    model_id=model_id,
                    req=body.request,
                    conditioning_sha256s=body.conditioning_sha256s,
                    workflow_hash=eff_wf_hash,
                )
                cas_path, cas_status = await asyncio.to_thread(
                    container.video_cas.lookup_or_migrate_v1,
                    cache_key,
                    legacy_v1_key=legacy_v1_key,
                    legacy_v2_key=legacy_v2_key,
                    expected_v2_inputs=v2_inputs,
                    expected_billed_duration_sec=billed_dur,
                    legacy_v2_duration_sec=body.request.duration_sec,
                    expected_seed=effective_seed,
                    legacy_v2_seed=legacy_v2_seed,
                )
                if cas_path is not None and cas_status == "legacy_v2_hit":
                    cache_key = legacy_v2_key
                    legacy_meta = await asyncio.to_thread(
                        container.video_cas.read_metadata, legacy_v2_key
                    )
                    meta_seed = _extract_meta_seed(legacy_meta)
                    effective_seed = meta_seed if meta_seed is not None else legacy_v2_seed
                legacy_cas_unverified = cas_status == "legacy_v1_unverified"
            if (
                cas_path is None
                and not legacy_cas_unverified
                and adapter.config.billing_mode == "paid_cloud"
                and legacy_v1_candidate_key != cache_key
            ):
                v1_stored = await asyncio.to_thread(
                    container.video_cas.lookup, legacy_v1_candidate_key
                )
                if v1_stored is not None:
                    v1_meta = await asyncio.to_thread(
                        container.video_cas.read_metadata, legacy_v1_candidate_key
                    )
                    if not container.video_cas._legacy_meta_matches_v2_inputs(
                        v1_meta or {}, v2_inputs
                    ):
                        legacy_cas_unverified = True
                        legacy_v1_key = legacy_v1_candidate_key
        if cas_path is not None:
            estimate = CostEstimate(
                provider_id=adapter.config.id,
                model_id=model_id,
                billing_mode=adapter.config.billing_mode,
                estimated_usd=Decimal("0"),
                estimated_credits=0,
                source="cas_hit",
                pricing_stale=is_pricing_stale(adapter.config.pricing_updated_at),
                details={"cas_key": cache_key, "effective_seed": effective_seed},
            )
            return redact_value(
                {
                    "cas_hit": True,
                    "cas_key": cache_key,
                    "effective_seed": effective_seed,
                    "estimate": estimate.model_dump(mode="json"),
                }
            )

        if body.live_estimate:
            _ensure_cloud_http_client(container, adapter)
        estimate = await adapter.estimate_l2(body.request, live_estimate=body.live_estimate)
        if legacy_cas_unverified and legacy_v1_key is not None:
            estimate = estimate.model_copy(
                update={
                    "warnings": [
                        *estimate.warnings,
                        f"Unverified pre-v2 Video CAS entry '{legacy_v1_key}' exists on disk; "
                        "explicit invalidation/regeneration required before paid dispatch",
                    ]
                }
            )
        payload_out: dict[str, Any] = {
            "cas_hit": False,
            "cas_key": cache_key,
            "effective_seed": effective_seed,
            "estimate": estimate.model_dump(mode="json"),
        }
        if legacy_cas_unverified and legacy_v1_key is not None:
            payload_out["legacy_cas_invalidation_required"] = True
            payload_out["legacy_cas_key"] = legacy_v1_key
        return redact_value(payload_out)
    except SecurityViolationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc


@router.post("/quote-manifest")
async def quote_manifest_preflight(
    body: QuoteManifestRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict[str, Any]:
    """Sum Audio + Uncached Video CAS credits before ANY paid call; fail fast with HTTP 402."""
    _enforce_rate_limit(container, operator, "quote_manifest")

    beat_quotes: list[dict[str, Any]] = []
    total_video_credits = 0
    total_video_usd = Decimal("0")
    cas_hits = 0
    uncached_paid_beats = 0

    routed_decisions: dict[int, RoutedBeatDecision] = {}
    beat_wf_hashes: dict[int, str] = {}
    for idx, item in enumerate(body.beats):
        try:
            _validate_http_quote_conditioning(item.request, item.conditioning_sha256s)
            beat_wf_hashes[idx] = _derive_effective_workflow_hash(item.request, item.workflow_hash)
        except (SecurityViolationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Beat '{item.beat_id}': {redact_secrets(str(exc))}",
            ) from exc

    if body.apply_routing_policy and body.beats:
        catalog = (
            container.video_providers_catalog
            if container.video_providers_catalog is not None
            else await asyncio.to_thread(_get_video_catalog, container)
        )
        candidates = [
            BeatRoutingCandidate(
                beat_id=item.beat_id,
                request=item.request,
                requested_provider=item.provider_id,
                is_hook=item.is_hook,
                scene_role=item.scene_role,
                conditioning_sha256s=tuple(item.conditioning_sha256s),
                workflow_hash=beat_wf_hashes[idx],
                hero_consistency=item.hero_consistency,
            )
            for idx, item in enumerate(body.beats)
        ]
        adapters = _collect_video_adapters(container)
        try:
            decisions = await asyncio.to_thread(
                route_manifest_beats,
                candidates,
                policy=catalog.routing_policy,
                providers=catalog.providers,
                cas=container.video_cas if body.check_cas else None,
                adapters=adapters,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=redact_secrets(str(exc)),
            ) from exc
        for idx, dec in enumerate(decisions):
            routed_decisions[idx] = dec

    resolved_beats: list[
        tuple[
            int,
            ManifestBeatQuoteItem,
            RoutedBeatDecision | None,
            BaseVideoGenAdapter,
            str,
            str | None,
            str,
            int,
            float | None,
        ]
    ] = []
    for idx, item in enumerate(body.beats):
        routed_dec = routed_decisions.get(idx)
        effective_provider_id = routed_dec.assigned_provider if routed_dec else item.provider_id
        try:
            adapter = _get_video_adapter(container, effective_provider_id)
        except HTTPException as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Beat '{item.beat_id}': {exc.detail}",
            ) from exc

        model_id = routed_dec.model_id if routed_dec else adapter._resolve_model_id(item.request)
        routing_reason = routed_dec.reason if routed_dec else None
        eff_mode = (
            routed_dec.effective_mode
            if routed_dec is not None and routed_dec.effective_mode is not None
            else item.request.mode
        )
        cas_req = (
            item.request
            if eff_mode == item.request.mode
            else item.request.model_copy(update={"mode": eff_mode})
        )
        eff_kf_provider = routed_dec.keyframe_provider_id if routed_dec is not None else None
        eff_kf_model = routed_dec.keyframe_model_id if routed_dec is not None else None
        try:
            validated_billed_dur = _resolve_billed_duration_sec(adapter, model_id, cas_req)
            billed_dur = (
                routed_dec.billed_duration_sec
                if (
                    routed_dec is not None
                    and routed_dec.billed_duration_sec is not None
                    and adapter.config.billing_mode == "free_local"
                )
                else validated_billed_dur
            )
            computed_cache_key, effective_seed = compute_video_cas_key(
                provider=adapter.config.id,
                model_id=model_id,
                req=cas_req,
                conditioning_sha256s=item.conditioning_sha256s,
                workflow_hash=beat_wf_hashes[idx],
                billed_duration_sec=billed_dur,
                keyframe_provider=eff_kf_provider,
                keyframe_model=eff_kf_model,
            )
            if routed_dec is not None and (
                routed_dec.billed_duration_sec is None
                or billed_dur is None
                or abs(float(routed_dec.billed_duration_sec) - float(billed_dur)) <= 1e-9
            ):
                cache_key = routed_dec.cas_key
            else:
                cache_key = computed_cache_key
        except (SecurityViolationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Beat '{item.beat_id}': {redact_secrets(str(exc))}",
            ) from exc
        resolved_beats.append(
            (
                idx,
                item,
                routed_dec,
                adapter,
                model_id,
                routing_reason,
                cache_key,
                effective_seed,
                billed_dur,
            )
        )

    # Batch ALL per-beat CAS lookups into ONE thread-pool hop (never N sequential hops).
    cas_outcomes: list[tuple[bool, bool, str | None, str, int]] = [
        (False, False, None, rb[6], rb[7]) for rb in resolved_beats
    ]
    if body.check_cas and resolved_beats:

        def lookup() -> list[tuple[bool, bool, str | None, str, int]]:
            seen_cache: dict[
                tuple[str, str | None, str | None, str | None, float | None, int, int | None],
                tuple[bool, bool, str | None, str, int],
            ] = {}
            out: list[tuple[bool, bool, str | None, str, int]] = []
            for (
                idx,
                item,
                r_dec,
                adapter,
                model_id,
                _routing_reason,
                cache_key,
                b_effective_seed,
                b_billed_dur,
            ) in resolved_beats:
                b_mode = (
                    r_dec.effective_mode
                    if r_dec is not None and r_dec.effective_mode is not None
                    else item.request.mode
                )
                b_req = (
                    item.request
                    if b_mode == item.request.mode
                    else item.request.model_copy(update={"mode": b_mode})
                )
                b_kf_prov = r_dec.keyframe_provider_id if r_dec is not None else None
                b_kf_model = r_dec.keyframe_model_id if r_dec is not None else None
                has_generated_kf = bool(b_kf_prov or b_kf_model)
                dur_compat = _is_legacy_duration_compatible(b_req.duration_sec, b_billed_dur)
                legacy_key: str | None = None
                legacy_v1_candidate: str | None = None
                legacy_v2_key: str | None = None
                legacy_v2_seed: int | None = None
                if not has_generated_kf:
                    legacy_v1_candidate, _ = compute_legacy_video_cas_key_v1(
                        provider=adapter.config.id,
                        model_id=model_id,
                        req=b_req,
                        conditioning_sha256s=item.conditioning_sha256s,
                        workflow_hash=beat_wf_hashes[idx],
                    )
                    if dur_compat:
                        legacy_key = legacy_v1_candidate
                        legacy_v2_key, legacy_v2_seed = compute_legacy_video_cas_key_v2(
                            provider=adapter.config.id,
                            model_id=model_id,
                            req=b_req,
                            conditioning_sha256s=item.conditioning_sha256s,
                            workflow_hash=beat_wf_hashes[idx],
                        )
                memo_key = (
                    cache_key,
                    legacy_v2_key,
                    legacy_key,
                    legacy_v1_candidate,
                    b_billed_dur,
                    b_effective_seed,
                    legacy_v2_seed,
                )
                cached_outcome = seen_cache.get(memo_key)
                if cached_outcome is not None:
                    out.append(cached_outcome)
                    continue
                cas_path = container.video_cas.lookup(cache_key)
                beat_legacy_unverified = False
                beat_legacy_key: str | None = None
                resolved_cas_key = cache_key
                resolved_seed = b_effective_seed
                v2_inputs = build_video_cas_input_fingerprint(b_req)
                if cas_path is None and (legacy_key is not None or legacy_v2_key is not None):
                    beat_legacy_key = legacy_key
                    cas_path, beat_cas_status = container.video_cas.lookup_or_migrate_v1(
                        cache_key,
                        legacy_v1_key=beat_legacy_key,
                        legacy_v2_key=legacy_v2_key,
                        expected_v2_inputs=v2_inputs,
                        expected_billed_duration_sec=b_billed_dur,
                        legacy_v2_duration_sec=b_req.duration_sec,
                        expected_seed=b_effective_seed,
                        legacy_v2_seed=legacy_v2_seed,
                    )
                    if (
                        cas_path is not None
                        and beat_cas_status == "legacy_v2_hit"
                        and legacy_v2_key is not None
                    ):
                        resolved_cas_key = legacy_v2_key
                        legacy_meta = container.video_cas.read_metadata(legacy_v2_key)
                        meta_seed = _extract_meta_seed(legacy_meta)
                        if meta_seed is not None:
                            resolved_seed = meta_seed
                        elif legacy_v2_seed is not None:
                            resolved_seed = legacy_v2_seed
                    beat_legacy_unverified = beat_cas_status == "legacy_v1_unverified"
                if (
                    cas_path is None
                    and not beat_legacy_unverified
                    and adapter.config.billing_mode == "paid_cloud"
                    and legacy_v1_candidate is not None
                    and legacy_v1_candidate != cache_key
                ):
                    v1_stored = container.video_cas.lookup(legacy_v1_candidate)
                    if v1_stored is not None:
                        v1_meta = container.video_cas.read_metadata(legacy_v1_candidate) or {}
                        if not container.video_cas._legacy_meta_matches_v2_inputs(
                            v1_meta, v2_inputs
                        ):
                            beat_legacy_unverified = True
                            beat_legacy_key = legacy_v1_candidate
                result_tuple = (
                    cas_path is not None,
                    beat_legacy_unverified,
                    beat_legacy_key,
                    resolved_cas_key,
                    resolved_seed,
                )
                seen_cache[memo_key] = result_tuple
                out.append(result_tuple)
            return out

        cas_outcomes = await asyncio.to_thread(lookup)

    for (
        _idx,
        item,
        routed_dec,
        adapter,
        model_id,
        routing_reason,
        _orig_cache_key,
        _orig_effective_seed,
        _billed_dur,
    ), (
        is_cas_hit,
        beat_legacy_unverified,
        beat_legacy_key,
        cache_key,
        effective_seed,
    ) in zip(resolved_beats, cas_outcomes, strict=True):
        if is_cas_hit:
            cas_hits += 1
            beat_quotes.append(
                {
                    "beat_id": item.beat_id,
                    "provider_id": adapter.config.id,
                    "model_id": model_id,
                    "billing_mode": adapter.config.billing_mode,
                    "cas_hit": True,
                    "cas_key": cache_key,
                    "effective_seed": effective_seed,
                    "estimated_usd": "0",
                    "estimated_credits": 0,
                    **({"routing_reason": routing_reason} if routing_reason else {}),
                }
            )
            continue

        if routed_dec is not None and routed_dec.deduplicated_of_beat_id is not None:
            beat_quotes.append(
                {
                    "beat_id": item.beat_id,
                    "provider_id": adapter.config.id,
                    "model_id": model_id,
                    "billing_mode": adapter.config.billing_mode,
                    "cas_hit": False,
                    "cas_key": cache_key,
                    "effective_seed": effective_seed,
                    "estimated_usd": "0",
                    "estimated_credits": 0,
                    "deduplicated_of_beat_id": routed_dec.deduplicated_of_beat_id,
                    **({"routing_reason": routing_reason} if routing_reason else {}),
                }
            )
            continue

        if adapter.config.billing_mode == "free_local":
            beat_quotes.append(
                {
                    "beat_id": item.beat_id,
                    "provider_id": adapter.config.id,
                    "model_id": model_id,
                    "billing_mode": "free_local",
                    "cas_hit": False,
                    "cas_key": cache_key,
                    "effective_seed": effective_seed,
                    "estimated_usd": "0",
                    "estimated_credits": 0,
                    **({"routing_reason": routing_reason} if routing_reason else {}),
                }
            )
            continue

        kf_provider_id = routed_dec.keyframe_provider_id if routed_dec else None
        kf_model_id = routed_dec.keyframe_model_id if routed_dec else None
        has_image_cond = any(
            cond.role in {"first_frame", "reference_image"} for cond in item.request.conditioning
        )
        use_kf_arbitrage = bool(kf_provider_id) and not has_image_cond
        routed_mode = (
            routed_dec.effective_mode
            if routed_dec is not None and routed_dec.effective_mode is not None
            else ("i2v" if use_kf_arbitrage else item.request.mode)
        )

        try:
            req_updates: dict[str, Any] = {"model_id": model_id, "mode": routed_mode}
            req_for_est = item.request.model_copy(update=req_updates)
            est = await adapter.estimate_l2(
                req_for_est,
                live_estimate=False,
                has_pending_keyframe=use_kf_arbitrage,
            )
        except (SecurityViolationError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Beat '{item.beat_id}': {redact_secrets(str(exc))}",
            ) from exc

        kf_usd = Decimal("0")
        if use_kf_arbitrage and isinstance(kf_provider_id, str):
            raw_kf_usd = routed_dec.keyframe_cost_usd if routed_dec is not None else Decimal("0")
            if isinstance(raw_kf_usd, Decimal) and raw_kf_usd > Decimal("0"):
                kf_usd = raw_kf_usd.quantize(Decimal("0.000001"))
            else:
                try:
                    kf_adapter = _get_video_adapter(container, kf_provider_id)
                except HTTPException:
                    kf_adapter = None
                kf_pricing = (
                    kf_adapter.config.pricing.get(str(kf_model_id or ""))
                    if kf_adapter is not None and kf_model_id
                    else None
                )
                if kf_pricing is not None:
                    kf_usd = (
                        (kf_pricing.usd_flat + kf_pricing.usd_per_second) * kf_pricing.fx_buffer
                    ).quantize(Decimal("0.000001"))
                elif kf_adapter is not None and kf_adapter.config.extra.get("keyframe_cost_usd"):
                    kf_usd = Decimal(
                        str(kf_adapter.config.extra["keyframe_cost_usd"])
                    ).quantize(Decimal("0.000001"))
                else:
                    kf_usd = Decimal("0.003000")

        combined_usd = (est.estimated_usd + kf_usd).quantize(Decimal("0.000001"))
        combined_credits = (
            usd_to_canonical_credits(combined_usd)
            if kf_usd > Decimal("0")
            else est.estimated_credits
        )
        # Every uncached paid_cloud beat reserves at least 1 credit at execution time.
        reserved_credits = max(1, combined_credits)
        uncached_paid_beats += 1
        total_video_credits += reserved_credits
        total_video_usd += combined_usd
        beat_quotes.append(
            {
                "beat_id": item.beat_id,
                "provider_id": adapter.config.id,
                "model_id": est.model_id,
                "billing_mode": est.billing_mode,
                "cas_hit": False,
                "cas_key": cache_key,
                "effective_seed": effective_seed,
                "estimated_usd": str(combined_usd),
                "estimated_credits": reserved_credits,
                **({"routing_reason": routing_reason} if routing_reason else {}),
                **(
                    {
                        "keyframe_provider_id": kf_provider_id,
                        "keyframe_model_id": kf_model_id,
                        "keyframe_estimated_usd": str(kf_usd),
                    }
                    if use_kf_arbitrage
                    else {}
                ),
                **(
                    {
                        "legacy_cas_invalidation_required": True,
                        "legacy_cas_key": beat_legacy_key,
                    }
                    if beat_legacy_unverified and beat_legacy_key is not None
                    else {}
                ),
            }
        )

    loop = asyncio.get_running_loop()

    def _read_ledger_state() -> tuple[int, int, bool]:
        proj_used = container.ledger.project_spent_or_reserved(
            body.project_id,
            spend_category="video_gen",
        )
        daily_used = container.ledger.daily_spent_or_reserved(spend_category="video_gen")
        ks_active = container.ledger.is_kill_switch_active()
        return proj_used, daily_used, ks_active

    project_video_used, daily_video_used, kill_switch_active = await loop.run_in_executor(
        container.videogen_db_executor,
        _read_ledger_state,
    )

    total_credits = body.audio_credits + total_video_credits
    cfg = container.settings
    summary: dict[str, Any] = {
        "project_id": body.project_id,
        "audio_credits": body.audio_credits,
        "video_credits": total_video_credits,
        "total_credits": total_credits,
        "total_video_usd": str(total_video_usd.quantize(Decimal("0.000001"))),
        "cas_hits": cas_hits,
        "uncached_paid_beats": uncached_paid_beats,
        "beats": beat_quotes,
        "caps": {
            "video_budget_enabled": cfg.video_budget_enabled,
            "video_project_used_credits": project_video_used,
            "video_max_credits_per_job": cfg.video_max_credits_per_job,
            "video_daily_used_credits": daily_video_used,
            "video_daily_credit_cap": cfg.video_daily_credit_cap,
            "expected_max_credits": body.expected_max_credits,
            "kill_switch_active": kill_switch_active,
        },
    }

    block_reasons: list[str] = []
    if body.expected_max_credits is not None and total_credits > body.expected_max_credits:
        block_reasons.append(
            f"Total manifest credits ({total_credits}) exceed expected_max_credits "
            f"({body.expected_max_credits})"
        )
    if uncached_paid_beats > 0 or total_video_credits > 0:
        if kill_switch_active:
            block_reasons.append("Synthesis kill-switch is active for paid cloud video generation")
        if not cfg.video_budget_enabled:
            block_reasons.append(
                "Paid cloud video budget is disabled (video_budget_enabled=False)"
            )
        if project_video_used + total_video_credits > cfg.video_max_credits_per_job:
            block_reasons.append(
                f"Video job credits ({project_video_used} + {total_video_credits}) exceed "
                f"video_max_credits_per_job ({cfg.video_max_credits_per_job})"
            )
        if daily_video_used + total_video_credits > cfg.video_daily_credit_cap:
            block_reasons.append(
                f"Rolling 24h video credits ({daily_video_used} + {total_video_credits}) exceed "
                f"video_daily_credit_cap ({cfg.video_daily_credit_cap})"
            )

    if block_reasons:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=redact_value({"reasons": block_reasons, "preflight": summary}),
        )

    return redact_value({"ok": True, **summary})


@router.post("/reconcile-unknown")
async def reconcile_unknown_outcome_route(
    body: ReconcileUnknownRequest,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict[str, Any]:
    """Operator-audited resolution (release/commit) of an UNKNOWN_OUTCOME video_gen ledger row."""
    _enforce_rate_limit(container, operator, "reconcile_unknown")
    loop = asyncio.get_running_loop()

    def _run_reconcile() -> dict[str, Any]:
        return container.ledger.reconcile_operator_unknown(
            step_id=body.step_id,
            resolution=body.resolution,
            evidence_ref=body.evidence_ref,
            operator_id=operator,
            actual_usd=body.actual_usd,
        )

    try:
        result = await loop.run_in_executor(container.videogen_db_executor, _run_reconcile)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=redact_secrets(str(exc)),
        ) from exc
    except CreditGovernorError as exc:
        msg = redact_secrets(str(exc))
        code = (
            status.HTTP_404_NOT_FOUND
            if "not found" in msg.lower()
            else status.HTTP_409_CONFLICT
        )
        raise HTTPException(status_code=code, detail=msg) from exc

    return redact_value({"ok": True, **result})
