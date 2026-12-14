"""2027-ready typed Pydantic models for modular AI Video-Gen providers."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, field_validator

VideoGenMode = Literal["t2v", "i2v", "v2v", "flf2v", "extend"]
BillingMode = Literal["free_local", "paid_cloud"]
ProbeLevel = Literal["L0", "L1", "L2"]
PollStatus = Literal["queued", "running", "succeeded", "failed", "nsfw_blocked", "cancelled"]
ConditioningRole = Literal[
    "first_frame",
    "last_frame",
    "reference_image",
    "source_video",
    "control_depth",
    "control_pose",
    "audio_guide",
]


class ConditioningInput(BaseModel):
    """Typed multimodal conditioning input (image, video, control map, or audio guide)."""

    role: ConditioningRole
    ref: str = Field(min_length=1, max_length=2048)
    mime_type: str = Field(default="image/png", min_length=3, max_length=128)
    weight: float | None = Field(default=None, ge=0.0, le=2.0, allow_inf_nan=False)


class VideoGenRequest(BaseModel):
    """Provider-agnostic video generation request with 2027-ready conditioning & audio fields."""

    prompt: str = Field(min_length=1, max_length=4000)
    mode: VideoGenMode = "t2v"
    model_id: str | None = Field(default=None, max_length=160)
    duration_sec: float = Field(default=5.0, gt=0.0, le=60.0, allow_inf_nan=False)
    aspect_ratio: str = Field(default="9:16", min_length=3, max_length=16)
    width: int = Field(default=1080, ge=64, le=4096)
    height: int = Field(default=1920, ge=64, le=4096)
    fps: int = Field(default=30, ge=1, le=120)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)
    negative_prompt: str = Field(default="", max_length=2000)
    conditioning: list[ConditioningInput] = Field(default_factory=list, max_length=16)
    generate_audio: bool = False
    audio_prompt: str | None = Field(default=None, max_length=1000)
    webhook_url: str | None = Field(default=None, max_length=2048)
    provider_params: dict[str, Any] = Field(default_factory=dict)
    _prepared_context: Any = PrivateAttr(default=None)


class ProbeResult(BaseModel):
    """Structured zero-credit L0/L1/L2 provider health & readiness result."""

    provider_id: str
    level: ProbeLevel
    ok: bool
    configured: bool
    auth_verified: bool = False
    credits_spent: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    pricing_stale: bool = False
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class CostEstimate(BaseModel):
    """Exact Decimal-backed zero-credit pre-flight quote."""

    provider_id: str
    model_id: str
    billing_mode: BillingMode
    estimated_usd: Decimal = Field(ge=Decimal("0"))
    estimated_credits: int = Field(ge=0)
    currency: str = "USD"
    source: Literal["local_zero", "rate_card", "live_estimate_api", "cas_hit"]
    pricing_stale: bool = False
    warnings: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class SubmittedJob(BaseModel):
    """Restart-safe remote submission handle persisted inside job_steps.payload_json."""

    provider_id: str
    remote_job_id: str = Field(min_length=1, max_length=256)
    poll_cursor: dict[str, Any] = Field(default_factory=dict)
    submitted_at: str = ""
    model_id: str = ""


class PollResult(BaseModel):
    """Normalized status returned by provider poll_job()."""

    status: PollStatus
    remote_job_id: str
    progress_pct: float | None = Field(default=None, ge=0.0, le=100.0)
    download_url: str | None = None
    download_url_expires_at: str | None = None
    actual_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    error: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("actual_cost_usd")
    @classmethod
    def _validate_actual_cost_usd(cls, v: Decimal | None) -> Decimal | None:
        if v is not None and (not v.is_finite() or v < 0):
            raise ValueError("actual_cost_usd must be finite and non-negative")
        return v


def _default_supported_modes() -> list[VideoGenMode]:
    return ["t2v"]


class VideoProviderModelPricing(BaseModel):
    """Exact Decimal rate card entry for one provider model."""

    usd_per_second: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    audio_usd_per_second: Decimal | None = Field(default=None, ge=Decimal("0"))
    usd_flat: Decimal = Field(default=Decimal("0"), ge=Decimal("0"))
    fx_buffer: Decimal = Field(default=Decimal("1.0"), ge=Decimal("1.0"))
    min_duration_sec: float = Field(default=1.0, gt=0.0)
    max_duration_sec: float = Field(default=30.0, gt=0.0)
    duration_buckets_sec: list[int] = Field(default_factory=list)
    supported_modes: list[VideoGenMode] = Field(default_factory=_default_supported_modes)
    supports_native_audio: bool = False
    is_keyframe_model: bool = False

    @field_validator("duration_buckets_sec", mode="before")
    @classmethod
    def _reject_bool_buckets(cls, v: Any) -> Any:
        if isinstance(v, (list, tuple)) and any(isinstance(b, bool) for b in v):
            raise ValueError("duration_buckets_sec entries must be positive integers, not booleans")
        return v

    @field_validator("duration_buckets_sec")
    @classmethod
    def _validate_duration_buckets_sec(cls, v: list[int]) -> list[int]:
        for bucket in v:
            if bucket <= 0:
                raise ValueError(
                    f"duration_buckets_sec entries must be positive integers (got {bucket!r})"
                )
        return v


class VideoProviderConfig(BaseModel):
    """Declarative video-gen provider definition loaded from config/video_providers.json."""

    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=128)
    adapter_module: str = Field(min_length=1, max_length=256)
    adapter_class: str = Field(min_length=1, max_length=128)
    billing_mode: BillingMode = "paid_cloud"
    api_key_env: str | None = None
    default_enabled: bool = False
    default_priority: int = Field(default=60, ge=60, le=1000)
    base_url: str | None = None
    base_url_allowlist: list[str] = Field(default_factory=list)
    default_model: str = ""
    supported_modes: list[VideoGenMode] = Field(default_factory=_default_supported_modes)
    supports_native_audio: bool = False
    pricing: dict[str, VideoProviderModelPricing] = Field(default_factory=dict)
    pricing_updated_at: str = "2026-12-01"
    retention_ttl_s: int | None = Field(default=None, ge=1)
    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_s: float = Field(default=60.0, gt=0.0)
    poll_cap_s: float = Field(default=15.0, gt=0.0)
    commercial_safe: bool = True
    license: str = "Commercial-Cloud-API"
    extra: dict[str, Any] = Field(default_factory=dict)


class RoutingPolicyConfig(BaseModel):
    """Hybrid cost-routing policy bounding paid cloud beats per project."""

    max_ai_beats_per_project: int = Field(default=3, ge=0, le=64)
    fallback_provider: str = "blender_local"
    priority_order: list[str] = Field(
        default_factory=lambda: ["is_hook", "hero_or_climax", "explicit"]
    )
    default_cloud_provider: str = "wavespeed"
    enable_dynamic_cost_routing: bool = True
    enable_keyframe_i2v_arbitrage: bool = True
    runpod_warm_batch_min_beats: int = Field(default=3, ge=1, le=64)


class VideoProvidersCatalog(BaseModel):
    """Top-level declarative catalog schema for config/video_providers.json."""

    schema_version: str = "1.0"
    routing_policy: RoutingPolicyConfig = Field(default_factory=RoutingPolicyConfig)
    providers: dict[str, VideoProviderConfig] = Field(default_factory=dict)


def is_pricing_stale(
    pricing_updated_at: str,
    *,
    max_age_days: int = 30,
    now: datetime | None = None,
) -> bool:
    """Return True if a provider's pricing_updated_at date is older than max_age_days or invalid."""
    if not isinstance(pricing_updated_at, str) or not pricing_updated_at.strip():
        return True
    try:
        parsed = datetime.fromisoformat(pricing_updated_at.strip())
    except ValueError:
        return True
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    ref_now = now or datetime.now(UTC)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=UTC)
    return (ref_now - parsed) > timedelta(days=max_age_days)


_DISCRETE_5S_CLAMP_CEILING_S: float = 5.5


def resolve_discrete_duration_buckets(
    pricing: VideoProviderModelPricing | None,
    model_id: str = "",
) -> tuple[int, ...]:
    """Return sorted discrete duration buckets for a model, or empty tuple if continuous."""
    if pricing is not None and pricing.duration_buckets_sec:
        return tuple(sorted(set(pricing.duration_buckets_sec)))
    low_mid = model_id.strip().lower()
    if "wan-2.2" in low_mid:
        return (5, 8)
    if any(
        tag in low_mid
        for tag in ("kling-video/v2.1", "kling-video/v2.5", "kling-video/v2.6")
    ):
        return (5, 10)
    if "higgsfield-dop" in low_mid:
        return (5,)
    return ()


def clamp_billed_duration_sec(
    duration_sec: float,
    pricing: VideoProviderModelPricing | None = None,
    *,
    model_id: str = "",
) -> tuple[float, bool]:
    """Quantize requested duration into billed model duration and return `(billed_sec, native_fit)`.

    Discrete `{5, 8}` / `{5, 10}` / `{5}` models clamp any beat `<= 5.5s` to `5s` so a
    `5.3s` beat is never bumped into an `8s` or `10s` billing bucket. Continuous models
    enforce `[min_duration_sec, max_duration_sec]`.
    """
    buckets = resolve_discrete_duration_buckets(pricing, model_id)
    if buckets:
        max_bucket = max(buckets)
        if duration_sec <= _DISCRETE_5S_CLAMP_CEILING_S + 1e-6 and 5 in buckets:
            billed = 5.0
            return billed, abs(duration_sec - billed) <= 0.5 + 1e-6
        if duration_sec > max_bucket + 1e-6:
            bucket_label = " or ".join(str(b) for b in buckets)
            raise ValueError(
                f"Model '{model_id or 'default'}' accepts duration {bucket_label} seconds "
                f"(got {duration_sec})"
            )
        chosen = next((b for b in buckets if b >= duration_sec - 1e-6), max_bucket)
        billed = float(chosen)
        return billed, abs(duration_sec - billed) <= 0.5 + 1e-6

    if pricing is not None and (
        duration_sec < pricing.min_duration_sec - 1e-6
        or duration_sec > pricing.max_duration_sec + 1e-6
    ):
        raise ValueError(
            f"Model '{model_id or 'default'}' accepts duration "
            f"{pricing.min_duration_sec:g}-{pricing.max_duration_sec:g} seconds "
            f"(got {duration_sec})"
        )
    if "wan-2.6" in model_id.strip().lower():
        lo = int(math.ceil(pricing.min_duration_sec)) if pricing is not None else 2
        hi = int(math.floor(pricing.max_duration_sec)) if pricing is not None else 15
        billed = max(lo, int(math.ceil(duration_sec - 1e-9)))
        if billed > hi:
            raise ValueError(
                f"Model '{model_id or 'default'}' accepts whole-second durations "
                f"{lo}-{hi} seconds (got {duration_sec})"
            )
        return float(billed), True
    return float(duration_sec), True
