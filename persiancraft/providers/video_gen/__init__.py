"""Modular AI Video-Gen package for PersianCraft Studio (2027-ready contracts)."""

from __future__ import annotations

from persiancraft.providers.video_gen.base import (
    BaseVideoGenAdapter,
    VideoGenProvider,
    resolve_config_model_id,
)
from persiancraft.providers.video_gen.cas import (
    VideoContentAddressableStore,
    compute_normalized_plate_key,
    materialize_plate,
)
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.models import (
    BillingMode,
    ConditioningInput,
    ConditioningRole,
    CostEstimate,
    PollResult,
    PollStatus,
    ProbeLevel,
    ProbeResult,
    RoutingPolicyConfig,
    SubmittedJob,
    VideoGenMode,
    VideoGenRequest,
    VideoProviderConfig,
    VideoProviderModelPricing,
    VideoProvidersCatalog,
    clamp_billed_duration_sec,
    is_pricing_stale,
)
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    RoutedBeatDecision,
    deduplicate_beat_cas_keys,
    route_manifest_beats,
    select_cheapest_qualifying_route,
)

__all__ = [
    "BaseVideoGenAdapter",
    "BeatRoutingCandidate",
    "BillingMode",
    "ConditioningInput",
    "ConditioningRole",
    "CostEstimate",
    "PollResult",
    "PollStatus",
    "ProbeLevel",
    "ProbeResult",
    "RoutedBeatDecision",
    "RoutingPolicyConfig",
    "SubmittedJob",
    "VideoContentAddressableStore",
    "VideoGenMode",
    "VideoGenProvider",
    "VideoGenRequest",
    "VideoProviderConfig",
    "VideoProviderModelPricing",
    "VideoProvidersCatalog",
    "clamp_billed_duration_sec",
    "compute_normalized_plate_key",
    "deduplicate_beat_cas_keys",
    "is_pricing_stale",
    "load_video_gen_plugins",
    "load_video_providers_catalog",
    "materialize_plate",
    "resolve_config_model_id",
    "route_manifest_beats",
    "select_cheapest_qualifying_route",
]
