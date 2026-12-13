"""Hybrid cost-routing policy capping paid AI beats per project with 0-cr CAS & local fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.models import (
    RoutingPolicyConfig,
    VideoGenRequest,
    VideoProviderConfig,
)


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


def _matches_priority_bucket(candidate: BeatRoutingCandidate, bucket: str) -> bool:
    norm = bucket.strip().lower()
    if norm == "is_hook":
        return bool(candidate.is_hook)
    if norm == "hero_or_climax":
        return candidate.scene_role.strip().lower() in {"hero", "climax"}
    if norm == "explicit":
        return bool(candidate.requested_provider and candidate.requested_provider.strip())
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


def _resolve_config_model_id(cfg: VideoProviderConfig, req: VideoGenRequest) -> str:
    """Resolve canonical model ID matching adapter default_model-first + mode-aware rules."""
    if req.model_id and req.model_id.strip():
        return req.model_id.strip()
    default_m = cfg.default_model.strip()
    if default_m:
        default_pricing = cfg.pricing.get(default_m)
        if default_pricing is None or req.mode in default_pricing.supported_modes:
            return default_m
    if req.mode == "t2v":
        t2v_default = cfg.extra.get("t2v_default_model")
        if isinstance(t2v_default, str) and t2v_default.strip():
            return t2v_default.strip()
    for mid, mp in cfg.pricing.items():
        if req.mode in mp.supported_modes:
            return mid
    if default_m:
        return default_m
    if cfg.pricing:
        return next(iter(cfg.pricing))
    return "default"


def route_manifest_beats(
    beats: Sequence[BeatRoutingCandidate],
    *,
    policy: RoutingPolicyConfig,
    providers: Mapping[str, VideoProviderConfig],
    cas: VideoContentAddressableStore | None = None,
) -> list[RoutedBeatDecision]:
    """Assign beats to paid AI vs blender_local obeying max_ai_beats_per_project and 0-cr CAS hits.

    Rules:
    - Free-local beats stay free_local (0 cr, do not consume AI beat cap).
    - Video CAS hits keep their requested cloud provider (0 cr, do NOT count against AI cap).
    - Remaining uncached cloud candidates are prioritized:
      `is_hook == True` -> `hero`/`climax` -> explicit cloud provider.
    - At most `policy.max_ai_beats_per_project` uncached beats stay on paid cloud;
      the remainder route to `policy.fallback_provider` (`blender_local`, 0 cr).
    """
    fallback_id = policy.fallback_provider.strip()
    fallback_cfg = providers.get(fallback_id)
    if fallback_cfg is None or fallback_cfg.billing_mode != "free_local":
        raise ValueError(
            f"Routing fallback_provider '{fallback_id}' must resolve to a registered "
            "'free_local' provider"
        )
    fallback_model = fallback_cfg.default_model or "blender_4_5_cutaway"

    decisions: list[RoutedBeatDecision | None] = [None] * len(beats)
    uncached_cloud_indices: list[tuple[int, int, str, str, str, str]] = []

    for idx, beat in enumerate(beats):
        target_id = (beat.requested_provider or policy.default_cloud_provider).strip()
        cfg = providers.get(target_id)
        if cfg is None or cfg.billing_mode == "free_local":
            assigned = target_id if cfg is not None else fallback_id
            model_id = (
                _resolve_config_model_id(cfg, beat.request)
                if cfg is not None
                else fallback_model
            )
            cas_key, _ = compute_video_cas_key(
                provider=assigned,
                model_id=model_id,
                req=beat.request,
                conditioning_sha256s=beat.conditioning_sha256s,
                workflow_hash=beat.workflow_hash,
            )
            hit = cas.lookup(cas_key) is not None if cas is not None else False
            decisions[idx] = RoutedBeatDecision(
                beat_id=beat.beat_id,
                assigned_provider=assigned,
                model_id=model_id,
                cas_key=cas_key,
                cas_hit=hit,
                consumes_ai_quota=False,
                reason="free_local_selected",
            )
            continue

        model_id = _resolve_config_model_id(cfg, beat.request)
        cas_key, _ = compute_video_cas_key(
            provider=target_id,
            model_id=model_id,
            req=beat.request,
            conditioning_sha256s=beat.conditioning_sha256s,
            workflow_hash=beat.workflow_hash,
        )
        if cas is not None and cas.lookup(cas_key) is not None:
            decisions[idx] = RoutedBeatDecision(
                beat_id=beat.beat_id,
                assigned_provider=target_id,
                model_id=model_id,
                cas_key=cas_key,
                cas_hit=True,
                consumes_ai_quota=False,
                reason="video_cas_hit_zero_credits",
            )
            continue

        rank, rank_reason = _priority_rank(beat, policy.priority_order)
        uncached_cloud_indices.append((rank, idx, target_id, model_id, cas_key, rank_reason))

    # Stable sort by priority tier, preserving beat order within ties
    uncached_cloud_indices.sort(key=lambda item: (item[0], item[1]))
    ai_slots_used = 0

    for _rank, idx, target_id, model_id, cas_key, rank_reason in uncached_cloud_indices:
        beat = beats[idx]
        if ai_slots_used < policy.max_ai_beats_per_project:
            ai_slots_used += 1
            decisions[idx] = RoutedBeatDecision(
                beat_id=beat.beat_id,
                assigned_provider=target_id,
                model_id=model_id,
                cas_key=cas_key,
                cas_hit=False,
                consumes_ai_quota=True,
                reason=rank_reason,
            )
        else:
            fb_key, _ = compute_video_cas_key(
                provider=fallback_id,
                model_id=fallback_model,
                req=beat.request,
                conditioning_sha256s=beat.conditioning_sha256s,
                workflow_hash=beat.workflow_hash,
            )
            fb_hit = cas.lookup(fb_key) is not None if cas is not None else False
            decisions[idx] = RoutedBeatDecision(
                beat_id=beat.beat_id,
                assigned_provider=fallback_id,
                model_id=fallback_model,
                cas_key=fb_key,
                cas_hit=fb_hit,
                consumes_ai_quota=False,
                reason="ai_beat_cap_exceeded_routed_to_local",
            )

    return [d for d in decisions if d is not None]
