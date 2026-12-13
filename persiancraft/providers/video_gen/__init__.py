"""Modular AI Video-Gen package for PersianCraft Studio (2027-ready contracts)."""

from __future__ import annotations

from persiancraft.providers.video_gen.base import BaseVideoGenAdapter, VideoGenProvider
from persiancraft.providers.video_gen.cas import VideoContentAddressableStore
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
    VideoGenResult,
    VideoProviderConfig,
    VideoProviderModelPricing,
    VideoProvidersCatalog,
    is_pricing_stale,
)
from persiancraft.providers.video_gen.registry import load_video_gen_plugins
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    RoutedBeatDecision,
    route_manifest_beats,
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
    "VideoGenResult",
    "VideoProviderConfig",
    "VideoProviderModelPricing",
    "VideoProvidersCatalog",
    "is_pricing_stale",
    "load_video_gen_plugins",
    "load_video_providers_catalog",
    "route_manifest_beats",
]
