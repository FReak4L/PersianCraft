"""Dec-2026 dynamic cheapest-qualifying cost-per-second video router with CAS & arbitrage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from decimal import Decimal

from persiancraft.core.security import SecurityViolationError
from persiancraft.providers.video_gen.base import (
    DEFAULT_KEYFRAME_COST_USD,
    BaseVideoGenAdapter,
    estimate_gpu_execution_seconds,
    is_gpu_seconds_billed,
    resolve_gpu_usd_per_sec,
    resolve_keyframe_cost_usd,
)
from persiancraft.providers.video_gen.base import (
    resolve_config_model_id as _resolve_config_model_id,
)
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    build_video_cas_input_fingerprint,
    compute_legacy_video_cas_key_v1,
    compute_legacy_video_cas_key_v2,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.models import (
    RoutingPolicyConfig,
    VideoGenMode,
    VideoGenRequest,
    VideoProviderConfig,
    VideoProviderModelPricing,
    clamp_billed_duration_sec,
)
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    RunpodComfyVideoProvider,
    validate_comfyui_workflow_single_batch,
)

DEFAULT_KEYFRAME_MODEL_ID = "fal-ai/flux/schnell"


@dataclass(frozen=True)
class BeatRoutingCandidate:
    """Single beat input to the hybrid cost-routing policy."""

    beat_id: str
    request: VideoGenRequest
    requested_provider: str | None = None
    is_hook: bool = False
    scene_role: str = "body"
    conditioning_sha256s: tuple[str, ...] = ()
    workflow_hash: str = ""
    hero_consistency: bool = False


@dataclass(frozen=True)
class RoutedBeatDecision:
    """Deterministic routing assignment for one beat."""

    beat_id: str
    assigned_provider: str
    model_id: str
    cas_key: str
    cas_hit: bool
    consumes_ai_quota: bool
    reason: str
    billed_duration_sec: float | None = None
    estimated_usd: Decimal | None = None
    effective_mode: VideoGenMode | None = None
    keyframe_provider_id: str | None = None
    keyframe_model_id: str | None = None
    keyframe_cost_usd: Decimal = Decimal("0")
    deduplicated_of_beat_id: str | None = None

    @property
    def keyframe_estimated_usd(self) -> Decimal | None:
        return self.keyframe_cost_usd if self.keyframe_provider_id else None


@dataclass(frozen=True)
class _RouteQuoteOption:
    provider_id: str
    model_id: str
    effective_mode: VideoGenMode
    billed_duration_sec: float
    total_usd: Decimal
    is_native_fit: bool
    provider_priority: int
    keyframe_provider_id: str | None = None
    keyframe_model_id: str | None = None
    keyframe_cost_usd: Decimal = Decimal("0")
    duration_valid: bool = True


def deduplicate_beat_cas_keys(
    entries: Sequence[tuple[str, str]],
) -> tuple[list[str], dict[str, str]]:
    """Deduplicate identical `cas_key` beats BEFORE counting against `max_ai_beats_per_project`.

    Args:
        entries: Ordered sequence of `(beat_id, cas_key)` tuples.
    Returns:
        `(unique_beat_ids, duplicate_to_owner_beat_id)` preserving first-occurrence ownership.
    """
    seen_cas: dict[str, str] = {}
    unique_beats: list[str] = []
    duplicates: dict[str, str] = {}
    for beat_id, cas_key in entries:
        owner = seen_cas.get(cas_key)
        if owner is None:
            seen_cas[cas_key] = beat_id
            unique_beats.append(beat_id)
        else:
            duplicates[beat_id] = owner
    return unique_beats, duplicates


def _matches_priority_bucket(candidate: BeatRoutingCandidate, bucket: str) -> bool:
    norm = bucket.strip().lower()
    if norm == "is_hook":
        return bool(candidate.is_hook)
    if norm == "hero_or_climax":
        return candidate.scene_role.strip().lower() in {"hero", "climax"}
    if norm == "explicit":
        req_prov = (candidate.requested_provider or "").strip().lower()
        return bool(req_prov and req_prov != "auto")
    return False


def _priority_rank(
    candidate: BeatRoutingCandidate,
    priority_order: Sequence[str] = ("is_hook", "hero_or_climax", "explicit"),
) -> tuple[int, str]:
    """Lower rank wins AI quota first according to configured `priority_order`."""
    reason_by_bucket = {
        "is_hook": "ai_quota_hook_priority",
        "hero_or_climax": "ai_quota_hero_or_climax_priority",
        "explicit": "ai_quota_explicit_provider",
    }
    for rank, bucket in enumerate(priority_order):
        if _matches_priority_bucket(candidate, bucket):
            return rank, reason_by_bucket.get(bucket.strip().lower(), "ai_quota_default_cloud")
    return len(priority_order), "ai_quota_default_cloud"


def _is_provider_configured_and_healthy(
    pid: str,
    cfg: VideoProviderConfig,
    *,
    adapters: Mapping[str, BaseVideoGenAdapter] | None,
    configured_providers: AbstractSet[str] | None,
) -> bool:
    if cfg.billing_mode != "paid_cloud":
        return False
    if configured_providers is not None and pid not in configured_providers:
        return False
    if adapters is not None:
        adapter = adapters.get(pid)
        if adapter is None:
            return False
        return adapter.is_configured() and adapter.circuit_breaker.state != "open"
    return bool(cfg.base_url and cfg.base_url.strip())


def _resolve_runpod_min_beats(
    cfg: VideoProviderConfig,
    policy: RoutingPolicyConfig,
) -> int:
    raw_min = cfg.extra.get("warm_batch_min_beats", policy.runpod_warm_batch_min_beats)
    try:
        return max(1, int(raw_min))
    except (TypeError, ValueError):
        return policy.runpod_warm_batch_min_beats


def _is_runpod_warm_or_batched(
    cfg: VideoProviderConfig,
    *,
    policy: RoutingPolicyConfig,
    cloud_batch_size: int,
    runpod_warm: bool,
) -> bool:
    if not cfg.extra.get("require_warm_or_batch", cfg.id == "runpod_comfy"):
        return True
    if runpod_warm:
        return True
    min_beats = _resolve_runpod_min_beats(cfg, policy)
    return cloud_batch_size >= min_beats


def _compute_model_usd(
    mp: VideoProviderModelPricing,
    billed_duration_sec: float,
    *,
    generate_audio: bool,
    cfg: VideoProviderConfig | None = None,
) -> Decimal:
    if cfg is not None and is_gpu_seconds_billed(cfg):
        rate = resolve_gpu_usd_per_sec(cfg, mp, generate_audio=generate_audio)
        billed_units = estimate_gpu_execution_seconds(cfg, billed_duration_sec)
    else:
        rate = (
            mp.audio_usd_per_second
            if (generate_audio and mp.audio_usd_per_second is not None)
            else mp.usd_per_second
        )
        billed_units = Decimal(str(billed_duration_sec))
    raw = mp.usd_flat + (rate * billed_units)
    return (raw * mp.fx_buffer).quantize(Decimal("0.000001"))


def _enumerate_keyframe_sources(
    providers: Mapping[str, VideoProviderConfig],
    *,
    adapters: Mapping[str, BaseVideoGenAdapter] | None,
    configured_providers: AbstractSet[str] | None,
    require_healthy: bool = True,
) -> list[tuple[str, str, Decimal]]:
    """Return sorted `(provider_id, model_id, cost_usd)` keyframe options."""
    options: list[tuple[Decimal, int, str, str]] = []
    for pid, cfg in providers.items():
        if cfg.billing_mode != "paid_cloud":
            continue
        if require_healthy and not _is_provider_configured_and_healthy(
            pid, cfg, adapters=adapters, configured_providers=configured_providers
        ):
            continue
        kf_mid: str | None = None
        for mid, mp in cfg.pricing.items():
            if mp.is_keyframe_model:
                kf_mid = mid
                break
        if kf_mid is None:
            raw_kf = cfg.extra.get("keyframe_model")
            if isinstance(raw_kf, str) and raw_kf.strip():
                kf_mid = raw_kf.strip()
        if kf_mid is not None:
            kf_cost = resolve_keyframe_cost_usd(
                cfg, kf_mid, default_usd=DEFAULT_KEYFRAME_COST_USD
            )
            # Prefer fal-ai/flux/schnell on price ties
            tie_rank = 0 if kf_mid == DEFAULT_KEYFRAME_MODEL_ID else 1
            options.append((kf_cost, tie_rank, pid, kf_mid))
    options.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    return [(pid, mid, cost) for cost, _tie, pid, mid in options]


def _resolve_keyframe_source(
    providers: Mapping[str, VideoProviderConfig],
    *,
    adapters: Mapping[str, BaseVideoGenAdapter] | None,
    configured_providers: AbstractSet[str] | None,
) -> tuple[str, str, Decimal] | None:
    """Return cheapest configured & healthy `(provider_id, model_id, cost_usd)` keyframe option."""
    sources = _enumerate_keyframe_sources(
        providers,
        adapters=adapters,
        configured_providers=configured_providers,
        require_healthy=True,
    )
    return sources[0] if sources else None


def _has_valid_runpod_workflow(req: VideoGenRequest) -> bool:
    """Return True iff `req.provider_params['workflow']` is a non-empty single-batch dict."""
    workflow = req.provider_params.get("workflow")
    if not isinstance(workflow, Mapping) or not workflow:
        return False
    try:
        validate_comfyui_workflow_single_batch(workflow)
    except SecurityViolationError:
        return False
    return True


def _has_valid_runpod_request(req: VideoGenRequest) -> bool:
    """Return True iff `req` satisfies RunPod's zero-spend workflow & deadline contracts."""
    if not _has_valid_runpod_workflow(req):
        return False
    try:
        RunpodComfyVideoProvider._parse_execution_deadline_s(req)
    except ValueError:
        return False
    return True


def _normalize_requested_model_id(raw_model_id: str | None) -> tuple[str, bool]:
    """Normalize an explicit requested model_id via shared validator; `(norm, valid)`."""
    cleaned = (raw_model_id or "").strip()
    if not cleaned:
        return "", True
    try:
        return BaseVideoGenAdapter._validate_url_path_model_id(cleaned), True
    except SecurityViolationError:
        return "", False


def _is_model_option_valid(
    cfg: VideoProviderConfig,
    model_id: str,
    mp: VideoProviderModelPricing,
    req: VideoGenRequest,
    *,
    effective_mode: VideoGenMode,
    has_synthetic_keyframe: bool = False,
) -> tuple[float, bool] | None:
    if cfg.id == "runpod_comfy" and not _has_valid_runpod_request(req):
        return None
    if mp.is_keyframe_model or effective_mode not in mp.supported_modes:
        return None
    if cfg.supported_modes and effective_mode not in cfg.supported_modes:
        return None
    if req.generate_audio and not mp.supports_native_audio:
        return None
    try:
        norm_mid = BaseVideoGenAdapter._validate_url_path_model_id(model_id)
    except SecurityViolationError:
        return None
    low_mid = norm_mid.lower()
    needs_img = (
        effective_mode in {"i2v", "flf2v"}
        or "image-to-video" in low_mid
        or "/i2v" in low_mid
    )
    if needs_img and not has_synthetic_keyframe and not any(
        cond.role in {"first_frame", "reference_image"} for cond in req.conditioning
    ):
        return None
    if effective_mode == "v2v" and not any(
        cond.role == "source_video" for cond in req.conditioning
    ):
        return None
    try:
        return clamp_billed_duration_sec(req.duration_sec, mp, model_id=norm_mid)
    except ValueError:
        return None


def _collect_qualifying_options(
    beat: BeatRoutingCandidate,
    *,
    policy: RoutingPolicyConfig,
    providers: Mapping[str, VideoProviderConfig],
    adapters: Mapping[str, BaseVideoGenAdapter] | None = None,
    configured_providers: AbstractSet[str] | None = None,
    cloud_batch_size: int = 1,
    runpod_warm: bool = False,
    require_healthy: bool = True,
) -> list[_RouteQuoteOption]:
    """Enumerate qualifying direct & Keyframe->I2V route options for a beat."""
    req = beat.request
    requested_model, model_ok = _normalize_requested_model_id(req.model_id)
    if not model_ok:
        return []
    eff_generate_audio = bool(req.generate_audio)
    has_image_cond = any(
        cond.role in {"first_frame", "reference_image"} for cond in req.conditioning
    )
    direct_options: list[_RouteQuoteOption] = []
    keyframe_options: list[_RouteQuoteOption] = []

    kf_sources: list[tuple[str, str, Decimal]] = []
    if policy.enable_keyframe_i2v_arbitrage and req.mode == "t2v" and not has_image_cond:
        all_kf = _enumerate_keyframe_sources(
            providers,
            adapters=adapters,
            configured_providers=configured_providers,
            require_healthy=require_healthy,
        )
        kf_sources = all_kf[:1] if require_healthy else all_kf

    for pid, cfg in providers.items():
        if cfg.billing_mode != "paid_cloud":
            continue
        if require_healthy and not _is_provider_configured_and_healthy(
            pid, cfg, adapters=adapters, configured_providers=configured_providers
        ):
            continue
        if pid == "runpod_comfy":
            if require_healthy and not _is_runpod_warm_or_batched(
                cfg,
                policy=policy,
                cloud_batch_size=cloud_batch_size,
                runpod_warm=runpod_warm,
            ):
                continue
            if not _has_valid_runpod_request(req):
                continue

        for mid, mp in cfg.pricing.items():
            if requested_model and mid != requested_model:
                continue
            # 1. Direct route in req.mode
            direct_dur = _is_model_option_valid(
                cfg, mid, mp, req, effective_mode=req.mode, has_synthetic_keyframe=False
            )
            if direct_dur is not None:
                billed_dur, native_fit = direct_dur
                usd = _compute_model_usd(
                    mp, billed_dur, generate_audio=eff_generate_audio, cfg=cfg
                )
                direct_options.append(
                    _RouteQuoteOption(
                        provider_id=pid,
                        model_id=mid,
                        effective_mode=req.mode,
                        billed_duration_sec=billed_dur,
                        total_usd=usd,
                        is_native_fit=native_fit,
                        provider_priority=cfg.default_priority,
                    )
                )

            # 2. Keyframe -> I2V arbitrage option for T2V beats
            if (
                policy.enable_keyframe_i2v_arbitrage
                and req.mode == "t2v"
                and "i2v" in mp.supported_modes
            ):
                if has_image_cond:
                    i2v_dur = _is_model_option_valid(
                        cfg, mid, mp, req, effective_mode="i2v", has_synthetic_keyframe=False
                    )
                    if i2v_dur is not None:
                        billed_dur, native_fit = i2v_dur
                        i2v_usd = _compute_model_usd(
                            mp, billed_dur, generate_audio=eff_generate_audio, cfg=cfg
                        )
                        keyframe_options.append(
                            _RouteQuoteOption(
                                provider_id=pid,
                                model_id=mid,
                                effective_mode="i2v",
                                billed_duration_sec=billed_dur,
                                total_usd=i2v_usd,
                                is_native_fit=native_fit,
                                provider_priority=cfg.default_priority,
                            )
                        )
                elif kf_sources:
                    i2v_dur = _is_model_option_valid(
                        cfg, mid, mp, req, effective_mode="i2v", has_synthetic_keyframe=True
                    )
                    if i2v_dur is not None:
                        billed_dur, native_fit = i2v_dur
                        i2v_usd = _compute_model_usd(
                            mp, billed_dur, generate_audio=eff_generate_audio, cfg=cfg
                        )
                        for kf_pid, kf_mid, kf_cost in kf_sources:
                            keyframe_options.append(
                                _RouteQuoteOption(
                                    provider_id=pid,
                                    model_id=mid,
                                    effective_mode="i2v",
                                    billed_duration_sec=billed_dur,
                                    total_usd=(i2v_usd + kf_cost).quantize(Decimal("0.000001")),
                                    is_native_fit=native_fit,
                                    provider_priority=cfg.default_priority,
                                    keyframe_provider_id=kf_pid,
                                    keyframe_model_id=kf_mid,
                                    keyframe_cost_usd=kf_cost,
                                )
                            )

    if beat.hero_consistency and keyframe_options:
        return keyframe_options
    return [*direct_options, *keyframe_options]


def select_cheapest_qualifying_route(
    beat: BeatRoutingCandidate,
    *,
    policy: RoutingPolicyConfig,
    providers: Mapping[str, VideoProviderConfig],
    adapters: Mapping[str, BaseVideoGenAdapter] | None = None,
    configured_providers: AbstractSet[str] | None = None,
    cloud_batch_size: int = 1,
    runpod_warm: bool = False,
) -> _RouteQuoteOption | None:
    """Select cheapest qualifying configured & healthy provider/model (with FLUX->I2V arbitrage)."""
    pool = _collect_qualifying_options(
        beat,
        policy=policy,
        providers=providers,
        adapters=adapters,
        configured_providers=configured_providers,
        cloud_batch_size=cloud_batch_size,
        runpod_warm=runpod_warm,
        require_healthy=True,
    )
    if not pool:
        return None

    native_pool = [opt for opt in pool if opt.is_native_fit]
    if native_pool:
        pool = native_pool

    req = beat.request
    pool.sort(
        key=lambda opt: (
            opt.total_usd,
            abs(opt.billed_duration_sec - req.duration_sec),
            1 if opt.keyframe_provider_id is not None else 0,
            opt.provider_priority,
            opt.provider_id,
            opt.model_id,
        )
    )
    return pool[0]


def _is_implicit_provider_eligible(
    cfg: VideoProviderConfig,
    model_id: str,
    req: VideoGenRequest,
) -> bool:
    """Return True iff the implicit default cloud provider can legally execute `req`."""
    if cfg.id == "runpod_comfy" and not _has_valid_runpod_request(req):
        return False
    if cfg.supported_modes and req.mode not in cfg.supported_modes:
        return False
    try:
        norm_mid = BaseVideoGenAdapter._validate_url_path_model_id(model_id)
    except SecurityViolationError:
        return False
    mp = cfg.pricing.get(norm_mid)
    if mp is not None:
        return (
            _is_model_option_valid(cfg, norm_mid, mp, req, effective_mode=req.mode) is not None
        )
    return not (req.generate_audio and not cfg.supports_native_audio)


def _lookup_cas_with_verified_migration(
    cas: VideoContentAddressableStore | None,
    *,
    provider: str,
    model_id: str,
    req: VideoGenRequest,
    conditioning_sha256s: tuple[str, ...],
    workflow_hash: str,
    cas_key: str,
    expected_seed: int | None = None,
    billed_duration_sec: float | None = None,
    allow_legacy: bool = True,
) -> bool:
    if cas is None:
        return False
    if not allow_legacy:
        path, _status = cas.lookup_or_migrate_v1(cas_key)
        return path is not None
    duration_agrees = (
        billed_duration_sec is None
        or abs(float(req.duration_sec) - float(billed_duration_sec)) <= 1e-3
    )
    legacy_v2_key: str | None = None
    legacy_v2_seed: int | None = None
    legacy_v1_key: str | None = None
    if duration_agrees:
        legacy_v2_key, legacy_v2_seed = compute_legacy_video_cas_key_v2(
            provider=provider,
            model_id=model_id,
            req=req,
            conditioning_sha256s=conditioning_sha256s,
            workflow_hash=workflow_hash,
        )
        legacy_v1_key, _ = compute_legacy_video_cas_key_v1(
            provider=provider,
            model_id=model_id,
            req=req,
            conditioning_sha256s=conditioning_sha256s,
            workflow_hash=workflow_hash,
        )
    path, status = cas.lookup_or_migrate_v1(
        cas_key,
        legacy_v1_key=legacy_v1_key,
        legacy_v2_key=legacy_v2_key,
        expected_v2_inputs=build_video_cas_input_fingerprint(req),
        expected_billed_duration_sec=billed_duration_sec,
        legacy_v2_duration_sec=req.duration_sec,
        expected_seed=expected_seed,
        legacy_v2_seed=legacy_v2_seed,
    )
    return path is not None and status in {"v2_hit", "migrated_v2", "legacy_v2_hit", "migrated_v1"}


def _find_cached_dynamic_route(
    beat: BeatRoutingCandidate,
    *,
    policy: RoutingPolicyConfig,
    providers: Mapping[str, VideoProviderConfig],
    cas: VideoContentAddressableStore | None,
) -> tuple[_RouteQuoteOption, str] | None:
    """Check compatible cloud CAS entries BEFORE excluding providers for dispatch readiness."""
    if cas is None:
        return None
    pool = _collect_qualifying_options(
        beat,
        policy=policy,
        providers=providers,
        require_healthy=False,
    )
    if not pool:
        return None
    req = beat.request
    pool.sort(
        key=lambda opt: (
            0 if opt.is_native_fit else 1,
            opt.total_usd,
            abs(opt.billed_duration_sec - req.duration_sec),
            1 if opt.keyframe_provider_id is not None else 0,
            opt.provider_priority,
            opt.provider_id,
            opt.model_id,
            opt.keyframe_provider_id or "",
            opt.keyframe_model_id or "",
        )
    )
    checked: set[tuple[str, str, VideoGenMode, float, str | None, str | None]] = set()
    for opt in pool:
        sig = (
            opt.provider_id,
            opt.model_id,
            opt.effective_mode,
            opt.billed_duration_sec,
            opt.keyframe_provider_id,
            opt.keyframe_model_id,
        )
        if sig in checked:
            continue
        checked.add(sig)
        cas_req = (
            req
            if opt.effective_mode == req.mode
            else req.model_copy(update={"mode": opt.effective_mode})
        )
        cas_key, current_seed = compute_video_cas_key(
            provider=opt.provider_id,
            model_id=opt.model_id,
            req=cas_req,
            conditioning_sha256s=beat.conditioning_sha256s,
            workflow_hash=beat.workflow_hash,
            billed_duration_sec=opt.billed_duration_sec,
            keyframe_provider=opt.keyframe_provider_id,
            keyframe_model=opt.keyframe_model_id,
        )
        if _lookup_cas_with_verified_migration(
            cas,
            provider=opt.provider_id,
            model_id=opt.model_id,
            req=cas_req,
            conditioning_sha256s=beat.conditioning_sha256s,
            workflow_hash=beat.workflow_hash,
            cas_key=cas_key,
            expected_seed=current_seed,
            billed_duration_sec=opt.billed_duration_sec,
            allow_legacy=opt.keyframe_provider_id is None,
        ):
            return opt, cas_key
    return None


def _build_local_fallback_decision(
    beat: BeatRoutingCandidate,
    *,
    fallback_id: str,
    fallback_model: str,
    cas: VideoContentAddressableStore | None,
    reason: str,
) -> RoutedBeatDecision:
    fb_key, fb_seed = compute_video_cas_key(
        provider=fallback_id,
        model_id=fallback_model,
        req=beat.request,
        conditioning_sha256s=beat.conditioning_sha256s,
        workflow_hash=beat.workflow_hash,
    )
    fb_hit = _lookup_cas_with_verified_migration(
        cas,
        provider=fallback_id,
        model_id=fallback_model,
        req=beat.request,
        conditioning_sha256s=beat.conditioning_sha256s,
        workflow_hash=beat.workflow_hash,
        cas_key=fb_key,
        expected_seed=fb_seed,
        billed_duration_sec=beat.request.duration_sec,
    )
    return RoutedBeatDecision(
        beat_id=beat.beat_id,
        assigned_provider=fallback_id,
        model_id=fallback_model,
        cas_key=fb_key,
        cas_hit=fb_hit,
        consumes_ai_quota=False,
        reason=reason,
        billed_duration_sec=beat.request.duration_sec,
        estimated_usd=Decimal("0"),
        effective_mode=beat.request.mode,
    )


def route_manifest_beats(
    beats: Sequence[BeatRoutingCandidate],
    *,
    policy: RoutingPolicyConfig,
    providers: Mapping[str, VideoProviderConfig],
    cas: VideoContentAddressableStore | None = None,
    adapters: Mapping[str, BaseVideoGenAdapter] | None = None,
    configured_providers: AbstractSet[str] | None = None,
    runpod_warm: bool = False,
) -> list[RoutedBeatDecision]:
    """Assign beats to cheapest qualifying cloud vs blender_local obeying cap, CAS & dedup.

    Rules:
    - Free-local beats stay free_local (0 cr, do not consume AI beat cap).
    - Implicit cloud beats (`requested_provider` omitted or `"auto"`) use dynamic
      cheapest-qualifying cost-per-second routing across configured & healthy providers,
      clamping `<= 5.5s` beats to `5s`, enforcing `generate_audio: False` on silent plates,
      and applying FLUX Schnell Keyframe->I2V arbitrage when cheaper or `hero_consistency=True`.
    - Video CAS hits keep their cloud provider at 0 cr and do NOT consume AI quota.
    - Duplicate `cas_key` beats within a manifest are deduplicated BEFORE counting against
      `policy.max_ai_beats_per_project`.
    - Remaining unique uncached beats are prioritized by `policy.priority_order` up to
      `policy.max_ai_beats_per_project`; overflow routes to `policy.fallback_provider`.
    """
    fallback_id = policy.fallback_provider.strip()
    fallback_cfg = providers.get(fallback_id)
    if fallback_cfg is None or fallback_cfg.billing_mode != "free_local":
        raise ValueError(
            f"Routing fallback_provider '{fallback_id}' must resolve to a registered "
            "'free_local' provider"
        )
    fallback_model = fallback_cfg.default_model or "blender_4_5_cutaway"

    runpod_cfg = providers.get("runpod_comfy")
    require_runpod_batch = bool(
        runpod_cfg is not None
        and not runpod_warm
        and runpod_cfg.extra.get("require_warm_or_batch", True)
    )
    runpod_min_beats = (
        _resolve_runpod_min_beats(runpod_cfg, policy)
        if runpod_cfg is not None
        else policy.runpod_warm_batch_min_beats
    )
    is_implicit_flags = [
        (not (b.requested_provider or "").strip())
        or (b.requested_provider or "").strip().lower() == "auto"
        for b in beats
    ]

    def _run_pass(eff_cloud_batch_size: int) -> list[RoutedBeatDecision]:
        decisions: list[RoutedBeatDecision | None] = [None] * len(beats)
        uncached_cloud: list[
            tuple[
                int,
                int,
                str,
                str,
                str,
                str,
                float | None,
                Decimal,
                VideoGenMode,
                str | None,
                str | None,
                Decimal,
            ]
        ] = []

        for idx, beat in enumerate(beats):
            raw_explicit = (beat.requested_provider or "").strip()
            is_implicit = is_implicit_flags[idx]

            if not is_implicit:
                cfg = providers.get(raw_explicit)
                if cfg is None or cfg.billing_mode == "free_local":
                    assigned = raw_explicit if cfg is not None else fallback_id
                    model_id = (
                        _resolve_config_model_id(cfg, beat.request)
                        if cfg is not None
                        else fallback_model
                    )
                    decisions[idx] = _build_local_fallback_decision(
                        beat,
                        fallback_id=assigned,
                        fallback_model=model_id,
                        cas=cas,
                        reason="free_local_selected",
                    )
                    continue

                model_id = _resolve_config_model_id(cfg, beat.request)
                mp = cfg.pricing.get(model_id)
                duration_valid = True
                try:
                    billed_dur, _ = clamp_billed_duration_sec(
                        beat.request.duration_sec, mp, model_id=model_id
                    )
                except ValueError:
                    duration_valid = False
                    billed_dur = beat.request.duration_sec
                est_usd = (
                    _compute_model_usd(
                        mp,
                        billed_dur,
                        generate_audio=bool(beat.request.generate_audio),
                        cfg=cfg,
                    )
                    if (mp is not None and duration_valid)
                    else Decimal("0")
                )
                chosen_opt = _RouteQuoteOption(
                    provider_id=raw_explicit,
                    model_id=model_id,
                    effective_mode=beat.request.mode,
                    billed_duration_sec=billed_dur,
                    total_usd=est_usd,
                    is_native_fit=duration_valid,
                    provider_priority=cfg.default_priority,
                    duration_valid=duration_valid,
                )
            elif policy.enable_dynamic_cost_routing:
                cached_match = _find_cached_dynamic_route(
                    beat,
                    policy=policy,
                    providers=providers,
                    cas=cas,
                )
                if cached_match is not None:
                    cached_opt, cached_key = cached_match
                    decisions[idx] = RoutedBeatDecision(
                        beat_id=beat.beat_id,
                        assigned_provider=cached_opt.provider_id,
                        model_id=cached_opt.model_id,
                        cas_key=cached_key,
                        cas_hit=True,
                        consumes_ai_quota=False,
                        reason="video_cas_hit_zero_credits",
                        billed_duration_sec=cached_opt.billed_duration_sec,
                        estimated_usd=Decimal("0"),
                        effective_mode=cached_opt.effective_mode,
                        keyframe_provider_id=cached_opt.keyframe_provider_id,
                        keyframe_model_id=cached_opt.keyframe_model_id,
                        keyframe_cost_usd=Decimal("0"),
                    )
                    continue
                selected = select_cheapest_qualifying_route(
                    beat,
                    policy=policy,
                    providers=providers,
                    adapters=adapters,
                    configured_providers=configured_providers,
                    cloud_batch_size=eff_cloud_batch_size,
                    runpod_warm=runpod_warm,
                )
                if selected is None:
                    decisions[idx] = _build_local_fallback_decision(
                        beat,
                        fallback_id=fallback_id,
                        fallback_model=fallback_model,
                        cas=cas,
                        reason="no_healthy_cloud_provider_routed_to_local",
                    )
                    continue
                chosen_opt = selected
            else:
                target_id = policy.default_cloud_provider.strip()
                cfg = providers.get(target_id)
                if cfg is None or cfg.billing_mode == "free_local":
                    assigned = target_id if cfg is not None else fallback_id
                    model_id = (
                        _resolve_config_model_id(cfg, beat.request)
                        if cfg is not None
                        else fallback_model
                    )
                    decisions[idx] = _build_local_fallback_decision(
                        beat,
                        fallback_id=assigned,
                        fallback_model=model_id,
                        cas=cas,
                        reason="free_local_selected",
                    )
                    continue
                model_id = _resolve_config_model_id(cfg, beat.request)
                if not _is_implicit_provider_eligible(cfg, model_id, beat.request):
                    decisions[idx] = _build_local_fallback_decision(
                        beat,
                        fallback_id=fallback_id,
                        fallback_model=fallback_model,
                        cas=cas,
                        reason="implicit_default_ineligible_routed_to_local",
                    )
                    continue
                mp = cfg.pricing.get(model_id)
                try:
                    billed_dur, _ = clamp_billed_duration_sec(
                        beat.request.duration_sec, mp, model_id=model_id
                    )
                except ValueError:
                    decisions[idx] = _build_local_fallback_decision(
                        beat,
                        fallback_id=fallback_id,
                        fallback_model=fallback_model,
                        cas=cas,
                        reason="implicit_default_ineligible_routed_to_local",
                    )
                    continue
                static_cas_key, static_seed = compute_video_cas_key(
                    provider=target_id,
                    model_id=model_id,
                    req=beat.request,
                    conditioning_sha256s=beat.conditioning_sha256s,
                    workflow_hash=beat.workflow_hash,
                    billed_duration_sec=billed_dur,
                )
                if _lookup_cas_with_verified_migration(
                    cas,
                    provider=target_id,
                    model_id=model_id,
                    req=beat.request,
                    conditioning_sha256s=beat.conditioning_sha256s,
                    workflow_hash=beat.workflow_hash,
                    cas_key=static_cas_key,
                    expected_seed=static_seed,
                    billed_duration_sec=billed_dur,
                ):
                    decisions[idx] = RoutedBeatDecision(
                        beat_id=beat.beat_id,
                        assigned_provider=target_id,
                        model_id=model_id,
                        cas_key=static_cas_key,
                        cas_hit=True,
                        consumes_ai_quota=False,
                        reason="video_cas_hit_zero_credits",
                        billed_duration_sec=billed_dur,
                        estimated_usd=Decimal("0"),
                        effective_mode=beat.request.mode,
                    )
                    continue
                if (
                    target_id == "runpod_comfy"
                    and not _is_runpod_warm_or_batched(
                        cfg,
                        policy=policy,
                        cloud_batch_size=eff_cloud_batch_size,
                        runpod_warm=runpod_warm,
                    )
                ) or not _is_provider_configured_and_healthy(
                    target_id,
                    cfg,
                    adapters=adapters,
                    configured_providers=configured_providers,
                ):
                    decisions[idx] = _build_local_fallback_decision(
                        beat,
                        fallback_id=fallback_id,
                        fallback_model=fallback_model,
                        cas=cas,
                        reason="no_healthy_cloud_provider_routed_to_local",
                    )
                    continue
                est_usd = (
                    _compute_model_usd(
                        mp,
                        billed_dur,
                        generate_audio=bool(beat.request.generate_audio),
                        cfg=cfg,
                    )
                    if mp is not None
                    else Decimal("0")
                )
                chosen_opt = _RouteQuoteOption(
                    provider_id=target_id,
                    model_id=model_id,
                    effective_mode=beat.request.mode,
                    billed_duration_sec=billed_dur,
                    total_usd=est_usd,
                    is_native_fit=True,
                    provider_priority=cfg.default_priority,
                )

            cas_req = (
                beat.request
                if chosen_opt.effective_mode == beat.request.mode
                else beat.request.model_copy(update={"mode": chosen_opt.effective_mode})
            )
            if not chosen_opt.duration_valid:
                # Explicit paid provider failed duration validation (e.g. 6.0004s rounds to 7s
                # above max_duration_sec=6.5): NEVER build a rounded CAS key, accept a CAS hit,
                # or let AI quota caps replace the invalid explicit request with a local fallback.
                decisions[idx] = RoutedBeatDecision(
                    beat_id=beat.beat_id,
                    assigned_provider=chosen_opt.provider_id,
                    model_id=chosen_opt.model_id,
                    cas_key="",
                    cas_hit=False,
                    consumes_ai_quota=False,
                    reason="explicit_duration_invalid",
                    billed_duration_sec=None,
                    estimated_usd=Decimal("0"),
                    effective_mode=chosen_opt.effective_mode,
                    keyframe_provider_id=chosen_opt.keyframe_provider_id,
                    keyframe_model_id=chosen_opt.keyframe_model_id,
                    keyframe_cost_usd=chosen_opt.keyframe_cost_usd,
                )
                continue
            eff_billed_dur = chosen_opt.billed_duration_sec
            cas_key, current_seed = compute_video_cas_key(
                provider=chosen_opt.provider_id,
                model_id=chosen_opt.model_id,
                req=cas_req,
                conditioning_sha256s=beat.conditioning_sha256s,
                workflow_hash=beat.workflow_hash,
                billed_duration_sec=eff_billed_dur,
                keyframe_provider=chosen_opt.keyframe_provider_id,
                keyframe_model=chosen_opt.keyframe_model_id,
            )
            if _lookup_cas_with_verified_migration(
                cas,
                provider=chosen_opt.provider_id,
                model_id=chosen_opt.model_id,
                req=cas_req,
                conditioning_sha256s=beat.conditioning_sha256s,
                workflow_hash=beat.workflow_hash,
                cas_key=cas_key,
                expected_seed=current_seed,
                billed_duration_sec=eff_billed_dur,
                allow_legacy=chosen_opt.keyframe_provider_id is None,
            ):
                decisions[idx] = RoutedBeatDecision(
                    beat_id=beat.beat_id,
                    assigned_provider=chosen_opt.provider_id,
                    model_id=chosen_opt.model_id,
                    cas_key=cas_key,
                    cas_hit=True,
                    consumes_ai_quota=False,
                    reason="video_cas_hit_zero_credits",
                    billed_duration_sec=eff_billed_dur,
                    estimated_usd=Decimal("0"),
                    effective_mode=chosen_opt.effective_mode,
                    keyframe_provider_id=chosen_opt.keyframe_provider_id,
                    keyframe_model_id=chosen_opt.keyframe_model_id,
                    keyframe_cost_usd=Decimal("0"),
                )
                continue

            rank, rank_reason = _priority_rank(beat, policy.priority_order)
            if (
                chosen_opt.keyframe_provider_id is not None
                and rank_reason == "ai_quota_default_cloud"
            ):
                rank_reason = "ai_quota_keyframe_i2v_arbitrage"
            uncached_cloud.append(
                (
                    rank,
                    idx,
                    chosen_opt.provider_id,
                    chosen_opt.model_id,
                    cas_key,
                    rank_reason,
                    eff_billed_dur,
                    chosen_opt.total_usd,
                    chosen_opt.effective_mode,
                    chosen_opt.keyframe_provider_id,
                    chosen_opt.keyframe_model_id,
                    chosen_opt.keyframe_cost_usd,
                )
            )

        # Stable sort by priority tier, preserving manifest beat order within ties
        uncached_cloud.sort(key=lambda item: (item[0], item[1]))

        # Deduplicate identical cas_key beats BEFORE counting against max_ai_beats_per_project
        dedup_keys_order = [
            (f"{item[1]}:{beats[item[1]].beat_id}", item[4] or f"__invalid_cas__:{item[1]}")
            for item in uncached_cloud
        ]
        _unique_tokens, dup_map = deduplicate_beat_cas_keys(dedup_keys_order)

        ai_slots_used = 0
        allocated_cas_owners: dict[str, str] = {}

        for (
            _rank,
            idx,
            target_id,
            model_id,
            cas_key,
            rank_reason,
            billed_dur,
            est_usd,
            eff_mode,
            kf_pid,
            kf_mid,
            kf_cost,
        ) in uncached_cloud:
            beat = beats[idx]
            token = f"{idx}:{beat.beat_id}"
            if token in dup_map and cas_key in allocated_cas_owners:
                decisions[idx] = RoutedBeatDecision(
                    beat_id=beat.beat_id,
                    assigned_provider=target_id,
                    model_id=model_id,
                    cas_key=cas_key,
                    cas_hit=False,
                    consumes_ai_quota=False,
                    reason="manifest_cas_deduplicated_zero_credits",
                    billed_duration_sec=billed_dur,
                    estimated_usd=Decimal("0"),
                    effective_mode=eff_mode,
                    keyframe_provider_id=kf_pid,
                    keyframe_model_id=kf_mid,
                    keyframe_cost_usd=Decimal("0"),
                    deduplicated_of_beat_id=allocated_cas_owners[cas_key],
                )
                continue

            if token not in dup_map and ai_slots_used < policy.max_ai_beats_per_project:
                ai_slots_used += 1
                allocated_cas_owners[cas_key] = beat.beat_id
                decisions[idx] = RoutedBeatDecision(
                    beat_id=beat.beat_id,
                    assigned_provider=target_id,
                    model_id=model_id,
                    cas_key=cas_key,
                    cas_hit=False,
                    consumes_ai_quota=True,
                    reason=rank_reason,
                    billed_duration_sec=billed_dur,
                    estimated_usd=est_usd,
                    effective_mode=eff_mode,
                    keyframe_provider_id=kf_pid,
                    keyframe_model_id=kf_mid,
                    keyframe_cost_usd=kf_cost,
                )
            else:
                decisions[idx] = _build_local_fallback_decision(
                    beat,
                    fallback_id=fallback_id,
                    fallback_model=fallback_model,
                    cas=cas,
                    reason="ai_beat_cap_exceeded_routed_to_local",
                )

        return [d for d in decisions if d is not None]

    if require_runpod_batch:
        initial_batch = runpod_min_beats if len(beats) >= runpod_min_beats else 0
    else:
        initial_batch = len(beats)
    pass1 = _run_pass(initial_batch)
    if require_runpod_batch and initial_batch >= runpod_min_beats:
        actual_runpod_submissions = sum(
            1
            for d in pass1
            if d.assigned_provider == "runpod_comfy"
            and not d.cas_hit
            and d.deduplicated_of_beat_id is None
            and d.consumes_ai_quota
        )
        has_auto_uncached_runpod = any(
            is_implicit_flags[i] and d.assigned_provider == "runpod_comfy" and not d.cas_hit
            for i, d in enumerate(pass1)
        )
        if actual_runpod_submissions < runpod_min_beats and has_auto_uncached_runpod:
            return _run_pass(0)
    return pass1
