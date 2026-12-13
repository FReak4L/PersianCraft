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


def _priority_rank(candidate: BeatRoutingCandidate) -> int:
    """Lower rank wins AI quota first: is_hook(0) -> hero/climax(1) -> explicit(2) -> other(3)."""
    if candidate.is_hook:
        return 0
    if candidate.scene_role.strip().lower() in {"hero", "climax"}:
        return 1
    if candidate.requested_provider and candidate.requested_provider.strip():
        return 2
    return 3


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
    fallback_id = policy.fallback_provider
    fallback_cfg = providers.get(fallback_id)
    fallback_model = fallback_cfg.default_model if fallback_cfg else "blender_4_5_cutaway"

    decisions: list[RoutedBeatDecision | None] = [None] * len(beats)
    uncached_cloud_indices: list[tuple[int, int, str, str, str]] = []

    for idx, beat in enumerate(beats):
        target_id = (beat.requested_provider or policy.default_cloud_provider).strip()
        cfg = providers.get(target_id)
        if cfg is None or cfg.billing_mode == "free_local":
            assigned = target_id if cfg is not None else fallback_id
            model_id = (
                beat.request.model_id
                or (cfg.default_model if cfg is not None else fallback_model)
                or "default"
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

        model_id = beat.request.model_id or cfg.default_model or "default"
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

        uncached_cloud_indices.append((_priority_rank(beat), idx, target_id, model_id, cas_key))

    # Stable sort by priority tier, preserving beat order within ties
    uncached_cloud_indices.sort(key=lambda item: (item[0], item[1]))
    ai_slots_used = 0

    for rank, idx, target_id, model_id, cas_key in uncached_cloud_indices:
        beat = beats[idx]
        if ai_slots_used < policy.max_ai_beats_per_project:
            ai_slots_used += 1
            reason_map = {
                0: "ai_quota_hook_priority",
                1: "ai_quota_hero_or_climax_priority",
                2: "ai_quota_explicit_provider",
            }
            decisions[idx] = RoutedBeatDecision(
                beat_id=beat.beat_id,
                assigned_provider=target_id,
                model_id=model_id,
                cas_key=cas_key,
                cas_hit=False,
                consumes_ai_quota=True,
                reason=reason_map.get(rank, "ai_quota_default_cloud"),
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
