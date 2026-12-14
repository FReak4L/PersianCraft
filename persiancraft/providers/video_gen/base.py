"""Base adapter and VideoGenProvider protocol satisfying PluginKind.MEDIA + 2027 contracts."""

from __future__ import annotations

import asyncio
import base64
import functools
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx

from persiancraft.core import security as security_mod
from persiancraft.core.domain import PluginKind, PluginManifest
from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.core.security import (
    SecurityViolationError,
    redact_secrets,
    sanitize_exception_message,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.media.adapters import UserUploadMediaProvider
from persiancraft.providers.video_gen.models import (
    CostEstimate,
    PollResult,
    PollStatus,
    ProbeResult,
    SubmittedJob,
    VideoGenMode,
    VideoGenRequest,
    VideoProviderConfig,
    VideoProviderModelPricing,
    clamp_billed_duration_sec,
    is_pricing_stale,
    resolve_discrete_duration_buckets,
)
from persiancraft.providers.video_gen.resilience import (
    DEFAULT_TIMEOUT_PROFILE,
    AsyncTokenBucket,
    CircuitBreakerOpenError,
    SlidingWindowCircuitBreaker,
    TimeoutProfile,
    decorrelated_jitter_sleep,
    interruptible_sleep,
)

_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_HTTPS_ONLY_PORTS: frozenset[int] = frozenset({443})
DEFAULT_GPU_SECONDS_PER_VIDEO_SEC: Decimal = Decimal("24.0")
DEFAULT_GPU_RESERVATION_MULTIPLIER: Decimal = Decimal("1.5")
DEFAULT_GPU_USD_PER_SEC: Decimal = Decimal("0.000525")
DEFAULT_KEYFRAME_COST_USD: Decimal = Decimal("0.003")

__all__ = [
    "DEFAULT_GPU_RESERVATION_MULTIPLIER",
    "DEFAULT_GPU_SECONDS_PER_VIDEO_SEC",
    "DEFAULT_GPU_USD_PER_SEC",
    "DEFAULT_KEYFRAME_COST_USD",
    "BaseVideoGenAdapter",
    "VideoGenProvider",
    "clamp_billed_duration_sec",
    "estimate_gpu_execution_seconds",
    "is_gpu_seconds_billed",
    "resolve_config_model_id",
    "resolve_discrete_duration_buckets",
    "resolve_gpu_usd_per_sec",
    "resolve_keyframe_cost_usd",
]


def is_gpu_seconds_billed(cfg: VideoProviderConfig) -> bool:
    """Return True if a provider bills GPU execution seconds rather than output video seconds."""
    raw_unit = str(cfg.extra.get("billing_unit") or "").strip().lower()
    if raw_unit:
        return raw_unit == "gpu_seconds"
    return cfg.id == "runpod_comfy" or cfg.extra.get("gpu_usd_per_sec") is not None


def resolve_gpu_usd_per_sec(
    cfg: VideoProviderConfig,
    pricing: VideoProviderModelPricing | None = None,
    *,
    model_id: str | None = None,
    generate_audio: bool = False,
) -> Decimal:
    """Resolve the canonical USD/GPU-second rate across ranking, reservation, and settlement.

    Precedence:
    1. Explicit positive `cfg.extra["gpu_usd_per_sec"]` operator override.
    2. Model rate card (`audio_usd_per_second` when `generate_audio=True`, else `usd_per_second`).
    3. `DEFAULT_GPU_USD_PER_SEC` fallback for `runpod_comfy` when neither supplies a positive rate
       and no flat model fee is configured.
    """
    extra_gpu_rate = BaseVideoGenAdapter._parse_non_negative_decimal(
        cfg.extra.get("gpu_usd_per_sec")
    )
    if extra_gpu_rate is not None and extra_gpu_rate > 0:
        return extra_gpu_rate

    eff_pricing = pricing
    if eff_pricing is None and cfg.pricing:
        cand_mid = (model_id or "").strip() or cfg.default_model.strip()
        eff_pricing = cfg.pricing.get(cand_mid)
        if eff_pricing is None:
            fallback_mid = cfg.default_model.strip() or next(iter(cfg.pricing))
            eff_pricing = cfg.pricing.get(fallback_mid)

    if eff_pricing is not None:
        model_rate = (
            eff_pricing.audio_usd_per_second
            if (generate_audio and eff_pricing.audio_usd_per_second is not None)
            else eff_pricing.usd_per_second
        )
        if model_rate.is_finite() and model_rate > 0:
            return model_rate
        if eff_pricing.usd_flat.is_finite() and eff_pricing.usd_flat > 0:
            return Decimal("0")

    if cfg.id == "runpod_comfy":
        return DEFAULT_GPU_USD_PER_SEC
    return Decimal("0")


def resolve_keyframe_cost_usd(
    cfg: VideoProviderConfig,
    model_id: str | None = None,
    *,
    default_usd: Decimal = DEFAULT_KEYFRAME_COST_USD,
) -> Decimal:
    """Resolve canonical USD keyframe cost shared across routing and keyframe generation.

    Precedence:
    1. Selected pricing row's positive finite `usd_flat` (regardless of `is_keyframe_model`).
    2. Positive finite `cfg.extra["keyframe_cost_usd"]`.
    3. `default_usd` fallback.
    """
    clean_mid = (model_id or "").strip()
    if clean_mid:
        pricing = cfg.pricing.get(clean_mid)
        if pricing is not None and pricing.usd_flat.is_finite() and pricing.usd_flat > 0:
            return pricing.usd_flat
    parsed_extra = BaseVideoGenAdapter._parse_non_negative_decimal(
        cfg.extra.get("keyframe_cost_usd")
    )
    if parsed_extra is not None:
        return parsed_extra
    return default_usd


def estimate_gpu_execution_seconds(
    cfg: VideoProviderConfig,
    billed_duration_sec: float,
) -> Decimal:
    """Estimate expected GPU execution seconds for a GPU-time-billed provider."""
    raw_mult = cfg.extra.get("estimated_gpu_seconds_per_video_sec")
    if raw_mult is None:
        raw_mult = cfg.extra.get("gpu_execution_multiplier")
    mult = BaseVideoGenAdapter._parse_non_negative_decimal(raw_mult)
    if mult is None or mult <= 0:
        mult = DEFAULT_GPU_SECONDS_PER_VIDEO_SEC
    return Decimal(str(billed_duration_sec)) * mult


def _model_supports_request_natively(
    model_id: str,
    pricing: VideoProviderModelPricing,
    req: VideoGenRequest,
) -> tuple[bool, bool]:
    """Return `(qualifies, native_duration_fit)` for a single catalog pricing entry."""
    if pricing.is_keyframe_model or req.mode not in pricing.supported_modes:
        return False, False
    if req.generate_audio and not pricing.supports_native_audio:
        return False, False
    try:
        _billed, native_fit = clamp_billed_duration_sec(
            req.duration_sec,
            pricing,
            model_id=model_id,
        )
    except ValueError:
        return False, False
    return True, native_fit


def resolve_config_model_id(cfg: VideoProviderConfig, req: VideoGenRequest) -> str:
    """Resolve canonical model ID for `(cfg, req)` respecting mode, audio, and duration fit."""
    if req.model_id and req.model_id.strip():
        raw_explicit = req.model_id.strip()
        if raw_explicit.startswith("/") and not raw_explicit.startswith("//"):
            try:
                return BaseVideoGenAdapter._validate_url_path_model_id(raw_explicit)
            except SecurityViolationError:
                return raw_explicit
        return raw_explicit

    default_m = cfg.default_model.strip()
    default_qualifies = False
    if default_m:
        default_pricing = cfg.pricing.get(default_m)
        if default_pricing is None:
            return default_m
        default_qualifies, native_fit = _model_supports_request_natively(
            default_m, default_pricing, req
        )
        if default_qualifies and native_fit:
            return default_m

    t2v_mid = ""
    t2v_qualifies = False
    if req.mode == "t2v":
        t2v_default = cfg.extra.get("t2v_default_model")
        if isinstance(t2v_default, str) and t2v_default.strip():
            t2v_mid = t2v_default.strip()
            t2v_pricing = cfg.pricing.get(t2v_mid)
            if t2v_pricing is None:
                return t2v_mid
            t2v_qualifies, native_fit = _model_supports_request_natively(
                t2v_mid, t2v_pricing, req
            )
            if t2v_qualifies and native_fit:
                return t2v_mid

    fallback_qualifying: str | None = None
    for mid, mp in cfg.pricing.items():
        qualifies, native_fit = _model_supports_request_natively(mid, mp, req)
        if qualifies and native_fit:
            return mid
        if qualifies and fallback_qualifying is None:
            fallback_qualifying = mid

    # Prefer qualifying non-native-fit models (defaults first) over any incompatible default.
    if default_m and default_qualifies:
        return default_m
    if t2v_mid and t2v_qualifies:
        return t2v_mid
    if fallback_qualifying is not None:
        return fallback_qualifying

    if default_m:
        default_pricing = cfg.pricing.get(default_m)
        if default_pricing is None or (
            not default_pricing.is_keyframe_model
            and req.mode in default_pricing.supported_modes
            and (not req.generate_audio or default_pricing.supports_native_audio)
        ):
            return default_m
    if t2v_mid:
        return t2v_mid
    for mid, mp in cfg.pricing.items():
        if not mp.is_keyframe_model and req.mode in mp.supported_modes:
            return mid
    if default_m:
        return default_m
    if cfg.pricing:
        return next(iter(cfg.pricing))
    return "default"


@runtime_checkable
class VideoGenProvider(Protocol):
    """Runtime-checkable contract for modular video-gen adapters (MediaProvider-compatible)."""

    manifest: PluginManifest

    @property
    def config(self) -> VideoProviderConfig: ...

    @property
    def supported_modes(self) -> frozenset[VideoGenMode]: ...

    @property
    def supports_native_audio(self) -> bool: ...

    def healthcheck(self) -> dict[str, Any]: ...

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]: ...

    def probe_l0(self) -> ProbeResult: ...

    async def probe_l1(self) -> ProbeResult: ...

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
        has_pending_keyframe: bool = False,
    ) -> CostEstimate: ...

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob: ...

    async def poll_job(self, job: SubmittedJob) -> PollResult: ...

    async def cancel_job(self, job: SubmittedJob) -> bool: ...


class BaseVideoGenAdapter(ABC):
    """Abstract base adapter implementing MediaProvider + resilience + hoisted provider helpers."""

    _AUTH_SCHEME: str = "Bearer"
    _DEFAULT_BASE_URL: str | None = None

    def __init__(
        self,
        config: VideoProviderConfig,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
        shutdown_event: asyncio.Event | None = None,
        timeout_profile: TimeoutProfile = DEFAULT_TIMEOUT_PROFILE,
        allow_network_in_test: bool = False,
        resolver: Callable[[str], Iterable[str]] | None = None,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._settings = settings
        self._http_client: httpx.AsyncClient | None = http_client
        self._shutdown_event: asyncio.Event | None = shutdown_event
        self._timeout_profile = timeout_profile
        self._allow_network_in_test = bool(allow_network_in_test or http_client is not None)
        self._url_resolver: Callable[[str], Iterable[str]] | None = resolver
        self._upload_validator = UserUploadMediaProvider()
        self.circuit_breaker = SlidingWindowCircuitBreaker(
            window_s=180.0,
            min_samples=5,
            failure_threshold=0.5,
            open_cooldown_s=30.0,
            half_open_successes=2,
        )
        self.token_bucket = AsyncTokenBucket(
            limit=self._config.rate_limit_requests,
            window_s=self._config.rate_limit_window_s,
        )
        self.manifest = PluginManifest(
            id=self._config.id,
            kind=PluginKind.MEDIA,
            name=self._config.name,
            enabled=self._config.default_enabled,
            priority=max(60, int(self._config.default_priority)),
            ram_budget_mb=64 if self._config.billing_mode == "paid_cloud" else 128,
            capabilities=list(self._config.supported_modes),
            config={
                "role": "video_gen",
                "billing_mode": self._config.billing_mode,
                "commercial_safe": self._config.commercial_safe,
                "license": self._config.license,
                "retention_ttl_s": self._config.retention_ttl_s,
                "pricing_updated_at": self._config.pricing_updated_at,
                "default_model": self._config.default_model,
            },
        )

    @property
    def config(self) -> VideoProviderConfig:
        """Return immutable provider config (never read untrusted base_url from manifest.config)."""
        return self._config

    @property
    def supported_modes(self) -> frozenset[VideoGenMode]:
        return frozenset(self._config.supported_modes)

    @property
    def supports_native_audio(self) -> bool:
        return bool(self._config.supports_native_audio)

    def set_http_client(
        self,
        client: httpx.AsyncClient | None,
        *,
        allow_in_test: bool = False,
    ) -> None:
        """Attach shared control-plane httpx.AsyncClient (NEVER used by guard.py CDN downloads)."""
        self._http_client = client
        if allow_in_test:
            self._allow_network_in_test = True

    def set_shutdown_event(self, event: asyncio.Event | None) -> None:
        self._shutdown_event = event

    def get_api_key(self) -> str | None:
        """Read API key from systemd LoadCredentialEncrypted first, env fallback second."""
        if self._config.billing_mode == "free_local":
            return None
        return self._settings.get_provider_api_key(
            self._config.id,
            self._config.api_key_env,
        )

    def _require_api_key(self) -> str:
        api_key = self.get_api_key()
        if not api_key:
            raise RuntimeError(f"Provider '{self._config.id}' API key is not configured")
        return api_key

    def _auth_headers(self, *, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        """Build standard JSON + Authorization headers using `_AUTH_SCHEME`."""
        api_key = self.get_api_key()
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if api_key:
            headers["Authorization"] = f"{self._AUTH_SCHEME} {api_key}"
        if extra:
            headers.update(extra)
        return headers

    def effective_base_url(self) -> str | None:
        """Return the effective control-plane HTTPS endpoint used for readiness and requests."""
        raw = self._config.base_url or self._DEFAULT_BASE_URL
        return raw.strip().rstrip("/") if isinstance(raw, str) and raw.strip() else None

    def _base_url(self, *, missing_msg: str | None = None) -> str:
        """Resolve and SSRF-allowlist-validate the control-plane base URL."""
        raw = self.effective_base_url()
        if not raw:
            raise RuntimeError(
                missing_msg or f"Provider '{self._config.id}' base_url is not configured"
            )
        self._validate_base_url_allowlist(raw)
        return raw

    def is_configured(self) -> bool:
        if self._config.billing_mode == "free_local":
            return True
        return bool(self.get_api_key() and self.effective_base_url())

    def validate_request(
        self,
        req: VideoGenRequest,
        *,
        has_pending_keyframe: bool = False,
    ) -> None:
        """Pre-dispatch request validation run BEFORE reserving credits or dispatching."""
        _ = has_pending_keyframe
        if self.supported_modes and req.mode not in self.supported_modes:
            raise ValueError(
                f"Provider '{self._config.id}' does not support mode '{req.mode}' "
                f"(supported: {sorted(self.supported_modes)})"
            )

    def _validate_model_pricing_contract(self, req: VideoGenRequest) -> tuple[str, float]:
        """Validate URL-safe model_id, mode, native-audio flag, and duration bounds/clamping."""
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        pricing = self._config.pricing.get(model_id)
        if pricing is not None:
            if pricing.is_keyframe_model or req.mode not in pricing.supported_modes:
                raise ValueError(
                    f"Provider '{self._config.id}' model '{model_id}' does not support mode "
                    f"'{req.mode}' (supported: {pricing.supported_modes})"
                )
            if req.generate_audio and not pricing.supports_native_audio:
                raise ValueError(
                    f"Provider '{self._config.id}' model '{model_id}' does not support "
                    "native audio (generate_audio=True)"
                )
        elif req.generate_audio and not self.supports_native_audio:
            raise ValueError(
                f"Provider '{self._config.id}' model '{model_id}' does not support "
                "native audio (generate_audio=True)"
            )
        billed_dur, _native_fit = clamp_billed_duration_sec(
            req.duration_sec,
            pricing,
            model_id=model_id,
        )
        return model_id, billed_dur

    @staticmethod
    def _extract_conditioning_refs(req: VideoGenRequest) -> dict[str, str]:
        """Extract canonical conditioning refs (`first_frame` outranks `reference_image`)."""
        prepared_map: Mapping[str, str] = {}
        ctx = getattr(req, "_prepared_context", None)
        if isinstance(ctx, Mapping) and isinstance(ctx.get("prepared_conditioning_refs"), Mapping):
            prepared_map = ctx["prepared_conditioning_refs"]

        def _resolve_ref(raw: str) -> str:
            return str(prepared_map.get(raw, raw))

        first_frame_ref: str | None = None
        ref_image_ref: str | None = None
        last_frame_ref: str | None = None
        source_video_ref: str | None = None
        for cond in req.conditioning:
            if cond.role == "first_frame" and first_frame_ref is None:
                first_frame_ref = _resolve_ref(cond.ref)
            elif cond.role == "reference_image" and ref_image_ref is None:
                ref_image_ref = _resolve_ref(cond.ref)
            elif cond.role == "last_frame" and last_frame_ref is None:
                last_frame_ref = _resolve_ref(cond.ref)
            elif cond.role == "source_video" and source_video_ref is None:
                source_video_ref = _resolve_ref(cond.ref)
        refs: dict[str, str] = {}
        primary_image = first_frame_ref if first_frame_ref is not None else ref_image_ref
        if primary_image is not None:
            refs["image"] = primary_image
        if last_frame_ref is not None:
            refs["last_frame"] = last_frame_ref
        if source_video_ref is not None:
            refs["source_video"] = source_video_ref
        return refs

    def _prepare_local_image_conditioning(
        self, req: VideoGenRequest, *, max_bytes: int = 25 * 1024 * 1024
    ) -> VideoGenRequest:
        """Encode local conditioning image files as RFC 2397 data URIs for paid_cloud dispatch."""
        if self._config.billing_mode != "paid_cloud":
            return req
        prepared_refs: dict[str, str] = {}
        for cond in req.conditioning:
            if cond.role not in {"first_frame", "reference_image", "last_frame"}:
                continue
            raw_ref = cond.ref.strip()
            if not raw_ref or raw_ref.lower().startswith(("http://", "https://", "data:")):
                continue
            local_path = Path(raw_ref)
            if not local_path.is_file():
                continue
            size = local_path.stat().st_size
            if size <= 0 or size > max_bytes:
                raise ValueError(
                    f"Local conditioning image '{cond.role}' size {size} exceeds {max_bytes} B cap"
                )
            b64 = base64.b64encode(local_path.read_bytes()).decode("ascii")
            prepared_refs[cond.ref] = f"data:{cond.mime_type};base64,{b64}"
        if not prepared_refs:
            return req
        cloned = req.model_copy()
        existing_ctx = getattr(req, "_prepared_context", None)
        merged_ctx = dict(existing_ctx) if isinstance(existing_ctx, Mapping) else {}
        merged_ctx["prepared_conditioning_refs"] = prepared_refs
        cloned._prepared_context = merged_ctx
        return cloned

    @classmethod
    def _apply_conditioning_to_payload(
        cls,
        payload: dict[str, Any],
        req: VideoGenRequest,
        *,
        image_key: str = "image_url",
        last_frame_key: str | None = None,
        video_key: str | None = None,
    ) -> dict[str, str]:
        """Populate provider JSON payload with canonical conditioning refs and return them."""
        refs = cls._extract_conditioning_refs(req)
        if "image" in refs:
            payload[image_key] = refs["image"]
        if last_frame_key and "last_frame" in refs and last_frame_key not in payload:
            payload[last_frame_key] = refs["last_frame"]
        if video_key and "source_video" in refs and video_key not in payload:
            payload[video_key] = refs["source_video"]
        return refs

    def _require_image_conditioning(self, req: VideoGenRequest, model_id: str) -> None:
        """Require a `first_frame` or `reference_image` conditioning input for I2V/FLF2V models."""
        if "image" not in self._extract_conditioning_refs(req):
            raise ValueError(
                f"Provider '{self._config.id}' model '{model_id}' (mode='{req.mode}') "
                "requires a first_frame or reference_image conditioning input"
            )

    @staticmethod
    def _parse_non_negative_decimal(raw: Any) -> Decimal | None:
        """Parse a finite non-negative Decimal from provider payloads, else return None."""
        if raw is None or isinstance(raw, bool):
            return None
        try:
            parsed = Decimal(str(raw))
        except InvalidOperation:
            return None
        return parsed if parsed.is_finite() and parsed >= 0 else None

    @staticmethod
    def _response_json_dict(resp: httpx.Response) -> dict[str, Any]:
        raw = resp.json()
        return raw if isinstance(raw, dict) else {}

    def _ensure_submit_ok(
        self,
        resp: httpx.Response,
        *,
        action: str = "submit_job",
        accepted_codes: frozenset[int] = frozenset({200, 201, 202}),
    ) -> dict[str, Any]:
        if resp.status_code not in accepted_codes:
            raise RuntimeError(
                f"{self._config.name} {action} failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        return self._response_json_dict(resp)

    def _build_poll_result(
        self,
        job: SubmittedJob,
        *,
        status: PollStatus,
        raw_status: str,
        download_url: str | None = None,
        actual_cost_usd: Decimal | None = None,
        error: Any = None,
        raw_metadata: dict[str, Any] | None = None,
    ) -> PollResult:
        meta: dict[str, Any] = {"provider_status": raw_status}
        if raw_metadata:
            meta.update(raw_metadata)
        return PollResult(
            status=status,
            remote_job_id=job.remote_job_id,
            progress_pct=100.0 if status == "succeeded" else None,
            download_url=download_url,
            download_url_expires_at=self._default_expiry_iso() if download_url else None,
            actual_cost_usd=actual_cost_usd,
            error=redact_secrets(str(error)) if error else None,
            raw_metadata=meta,
        )

    def _make_l1_result(
        self,
        t0: float,
        *,
        ok: bool,
        configured: bool,
        auth_verified: bool,
        stale: bool,
        warnings: list[str] | None = None,
        details: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> ProbeResult:
        return ProbeResult(
            provider_id=self._config.id,
            level="L1",
            ok=ok,
            configured=configured,
            auth_verified=auth_verified,
            credits_spent=0,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            pricing_stale=stale,
            warnings=list(warnings or ()),
            details=dict(details or {}),
            error=error,
        )

    async def _run_l1_probe(
        self,
        *,
        primary_path: str,
        primary_params: dict[str, Any] | None = None,
        fallback_path: str | None = None,
        parse_details: Callable[[httpx.Response], dict[str, Any]] | None = None,
        base_details: dict[str, Any] | None = None,
        missing_base_reason: str = "Skipped live L1 probe (unconfigured or test network guard)",
    ) -> ProbeResult:
        """Shared zero-credit L1 HTTP probe supporting optional public-catalog fallback."""
        t0 = time.monotonic()
        stale = is_pricing_stale(self._config.pricing_updated_at)
        warnings: list[str] = []
        if stale:
            warnings.append(
                f"pricing_updated_at ({self._config.pricing_updated_at}) is older than 30 days"
            )

        api_key = self.get_api_key()
        endpoint_url = self.effective_base_url()
        if not api_key or not endpoint_url or self._outbound_blocked_in_test():
            return self._make_l1_result(
                t0,
                ok=False,
                configured=bool(api_key and endpoint_url),
                auth_verified=False,
                stale=stale,
                warnings=[*warnings, missing_base_reason],
            )

        headers = self._auth_headers()
        try:
            base = self._base_url()
            resp = await self._request_control_plane(
                "GET",
                f"{base}{primary_path}",
                headers=headers,
                params=primary_params,
            )
        except Exception as exc:
            return self._make_l1_result(
                t0,
                ok=False,
                configured=True,
                auth_verified=False,
                stale=stale,
                warnings=warnings,
                error=sanitize_exception_message(exc),
            )

        if resp.status_code == 200:
            details: dict[str, Any] = {
                "retention_ttl_s": self._config.retention_ttl_s,
                **(base_details or {}),
            }
            if parse_details is not None:
                details.update(parse_details(resp))
            return self._make_l1_result(
                t0,
                ok=True,
                configured=True,
                auth_verified=True,
                stale=stale,
                warnings=warnings,
                details=details,
            )

        if resp.status_code in {401, 403}:
            return self._make_l1_result(
                t0,
                ok=False,
                configured=True,
                auth_verified=False,
                stale=stale,
                warnings=warnings,
                error=(
                    f"{self._config.name} authentication rejected on {primary_path} "
                    f"(HTTP {resp.status_code})"
                ),
            )

        if fallback_path:
            warnings.append(
                f"{primary_path} returned HTTP {resp.status_code}; falling back to public catalog"
            )
            try:
                cat_resp = await self._request_control_plane(
                    "GET",
                    f"{base}{fallback_path}",
                    headers=headers,
                )
                ok = cat_resp.status_code == 200
                err = None if ok else f"Catalog fallback returned HTTP {cat_resp.status_code}"
            except Exception as exc:
                ok = False
                err = sanitize_exception_message(exc)
            return self._make_l1_result(
                t0,
                ok=ok,
                configured=True,
                auth_verified=False,
                stale=stale,
                warnings=warnings,
                error=err,
            )

        return self._make_l1_result(
            t0,
            ok=False,
            configured=True,
            auth_verified=False,
            stale=stale,
            warnings=warnings,
            error=f"Unexpected HTTP {resp.status_code} from {primary_path}",
        )

    async def _cancel_via_url(self, method: str, url: str) -> bool:
        self._validate_base_url_allowlist(url)
        resp = await self._request_control_plane(
            method,
            url,
            headers=self._auth_headers(),
            retry_idempotent=False,
        )
        return 200 <= resp.status_code < 300

    def _outbound_blocked_in_test(self) -> bool:
        return (
            self._config.billing_mode == "paid_cloud"
            and self._settings.env == "test"
            and not self._allow_network_in_test
        )

    def _is_mock_http_transport_in_test(self) -> bool:
        return (
            self._settings.env == "test"
            and self._http_client is not None
            and isinstance(getattr(self._http_client, "_transport", None), httpx.MockTransport)
        )

    @staticmethod
    def _offline_mock_dns_resolver(hostname: str) -> list[str]:
        host = hostname.strip().rstrip(".").lower()
        labels = host.split(".")
        if len(labels) < 2 or not any(ch.isalpha() for ch in labels[-1]):
            raise SecurityViolationError(
                f"SSRF blocked: non-FQDN or obfuscated host '{hostname}' rejected"
            )
        return ["93.184.216.34"]

    async def _validate_external_media_url(
        self,
        url: str,
        *,
        resolver: Callable[[str], Iterable[str]] | None = None,
    ) -> str:
        """Validate external HTTPS:443 media URL against SSRF (offline-safe under MockTransport)."""
        eff_resolver = resolver if resolver is not None else self._url_resolver
        if eff_resolver is None and self._is_mock_http_transport_in_test():
            eff_resolver = self._offline_mock_dns_resolver
        if eff_resolver is not None:
            return security_mod.validate_external_url(
                url,
                resolver=eff_resolver,
                allowed_ports=_HTTPS_ONLY_PORTS,
            )
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            security_mod._get_dns_executor(),
            functools.partial(
                security_mod.validate_external_url,
                url,
                resolver=None,
                allowed_ports=_HTTPS_ONLY_PORTS,
            ),
        )

    def _validate_base_url_allowlist(
        self,
        url: str,
        *,
        extra_allowed_hosts: Iterable[str] = (),
    ) -> None:
        """Ensure control-plane URL is HTTPS:443 with no userinfo/zone-ID and allowlisted host."""
        parsed = urlparse(url)
        if parsed.scheme.lower() != "https":
            raise SecurityViolationError(
                f"Provider '{self._config.id}' requires HTTPS base_url"
            )
        if parsed.username is not None or parsed.password is not None:
            raise SecurityViolationError(
                f"Embedded credentials forbidden in URL for provider '{self._config.id}'"
            )
        if "%" in (parsed.netloc or "") or "%" in (parsed.hostname or ""):
            raise SecurityViolationError(
                f"IPv6 zone identifiers/percent-encoded hosts forbidden for '{self._config.id}'"
            )
        try:
            port = parsed.port
        except ValueError as exc:
            raise SecurityViolationError(
                f"Invalid URL port for provider '{self._config.id}'"
            ) from exc
        if port not in {None, 443}:
            raise SecurityViolationError(
                f"Port {port} forbidden for provider '{self._config.id}' (HTTPS port 443 only)"
            )
        host = (parsed.hostname or "").lower().rstrip(".")
        if not host:
            raise SecurityViolationError(
                f"Missing hostname in URL for provider '{self._config.id}'"
            )
        allowlist = [h.lower().rstrip(".") for h in self._config.base_url_allowlist if h.strip()]
        if self._config.billing_mode == "paid_cloud" and not allowlist:
            raise SecurityViolationError(
                f"Provider '{self._config.id}' has empty base_url_allowlist (fail-closed)"
            )
        effective_allowlist = {
            *allowlist,
            *(h.lower().rstrip(".") for h in extra_allowed_hosts if h.strip()),
        }
        if effective_allowlist and host not in effective_allowlist:
            raise SecurityViolationError(
                f"Host '{host}' is not in base_url_allowlist for provider '{self._config.id}'"
            )

    @staticmethod
    def _validate_url_path_model_id(model_id: str) -> str:
        """Reject traversal, percent-encoding, empty/dot segments, query/fragment, or ctrl chars."""
        raw = model_id.strip()
        cleaned = raw[1:] if raw.startswith("/") and not raw.startswith("//") else raw
        segments = cleaned.split("/")
        if (
            not cleaned
            or any(seg in {"", ".", ".."} for seg in segments)
            or any(c in cleaned for c in ("?", "#", "\\", "%", "\x00"))
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 0x7F for ch in cleaned)
        ):
            raise SecurityViolationError(
                f"Unsafe model_id '{redact_secrets(model_id)}' rejected for URL interpolation"
            )
        return cleaned

    def healthcheck(self) -> dict[str, Any]:
        """Synchronous zero-network health check (< 5 ms) required by MediaProvider."""
        stale = is_pricing_stale(self._config.pricing_updated_at)
        configured = self.is_configured()
        return {
            "ok": configured and self.circuit_breaker.state != "open",
            "configured": configured,
            "billing_mode": self._config.billing_mode,
            "pricing_stale": stale,
            "circuit_state": self.circuit_breaker.state,
            "supported_modes": sorted(self.supported_modes),
        }

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        """Delegate synchronous MediaProvider asset validation to UserUploadMediaProvider."""
        return self._upload_validator.validate_asset(asset_ref, metadata)

    def probe_l0(self) -> ProbeResult:
        """Offline L0 probe (< 5 ms, 0 credits): schema, credential presence, pricing staleness."""
        t0 = time.monotonic()
        warnings: list[str] = []
        stale = is_pricing_stale(self._config.pricing_updated_at)
        if stale:
            warnings.append(
                f"pricing_updated_at ({self._config.pricing_updated_at}) is older than 30 days"
            )
        configured = self.is_configured()
        endpoint_url = self.effective_base_url()
        if not configured and self._config.billing_mode == "paid_cloud":
            if not self.get_api_key():
                warnings.append(
                    f"API credential not configured (env: {self._config.api_key_env or 'unset'})"
                )
            elif not endpoint_url:
                warnings.append(f"Provider '{self._config.id}' base_url is not configured")
        if self._config.billing_mode == "paid_cloud" and endpoint_url:
            try:
                self._validate_base_url_allowlist(endpoint_url)
            except SecurityViolationError as exc:
                return ProbeResult(
                    provider_id=self._config.id,
                    level="L0",
                    ok=False,
                    configured=configured,
                    auth_verified=False,
                    credits_spent=0,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    pricing_stale=stale,
                    warnings=warnings,
                    error=redact_secrets(str(exc)),
                )
        return ProbeResult(
            provider_id=self._config.id,
            level="L0",
            ok=configured,
            configured=configured,
            auth_verified=False,
            credits_spent=0,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            pricing_stale=stale,
            warnings=warnings,
            details={
                "billing_mode": self._config.billing_mode,
                "default_model": self._config.default_model,
                "supported_modes": sorted(self.supported_modes),
                "supports_native_audio": self.supports_native_audio,
                "retention_ttl_s": self._config.retention_ttl_s,
                "circuit_state": self.circuit_breaker.state,
            },
        )

    def _resolve_model_id(self, req: VideoGenRequest) -> str:
        """Resolve canonical model ID consistently with router_policy."""
        return resolve_config_model_id(self._config, req)

    def _reservation_gpu_seconds(
        self,
        req: VideoGenRequest,
        billed_duration_sec: float,
        expected_gpu_seconds: Decimal,
    ) -> Decimal:
        """Return conservative GPU-seconds bound for preflight credit reservation."""
        _ = (req, billed_duration_sec)
        custom_cap = self._parse_non_negative_decimal(
            self._config.extra.get("reservation_gpu_seconds")
        )
        if custom_cap is not None and custom_cap > 0:
            return max(expected_gpu_seconds, custom_cap)
        raw_mult = self._parse_non_negative_decimal(
            self._config.extra.get("gpu_reservation_multiplier")
        )
        safety_mult = (
            raw_mult
            if (raw_mult is not None and raw_mult >= Decimal("1.0"))
            else DEFAULT_GPU_RESERVATION_MULTIPLIER
        )
        return expected_gpu_seconds * safety_mult

    def _estimate_from_rate_card(self, req: VideoGenRequest) -> CostEstimate:
        """Exact Decimal cost estimate from declarative catalog rate card (0 credits spent)."""
        raw_model_id = self._resolve_model_id(req)
        model_id = (
            self._validate_url_path_model_id(raw_model_id)
            if self._config.billing_mode == "paid_cloud"
            else raw_model_id
        )
        stale = is_pricing_stale(self._config.pricing_updated_at)
        warnings: list[str] = []
        if stale:
            warnings.append(
                f"Rate card pricing_updated_at ({self._config.pricing_updated_at}) is stale (>30d)"
            )
        if req.mode not in self.supported_modes:
            warnings.append(
                f"Mode '{req.mode}' is not listed in supported_modes for '{self._config.id}'"
            )
        if self._config.billing_mode == "free_local":
            return CostEstimate(
                provider_id=self._config.id,
                model_id=model_id,
                billing_mode="free_local",
                estimated_usd=Decimal("0"),
                estimated_credits=0,
                source="local_zero",
                pricing_stale=stale,
                warnings=warnings,
            )

        pricing = self._config.pricing.get(model_id)
        if pricing is None and self._config.pricing:
            fallback_model = self._config.default_model or next(iter(self._config.pricing))
            pricing = self._config.pricing.get(fallback_model)
            warnings.append(
                f"Model '{model_id}' not in rate card; using fallback pricing '{fallback_model}'"
            )

        if pricing is None:
            raise ValueError(
                f"No rate card pricing configured for paid provider '{self._config.id}' "
                f"(model='{model_id}')"
            )

        try:
            billed_dur, _ = clamp_billed_duration_sec(
                req.duration_sec,
                pricing,
                model_id=model_id,
            )
        except ValueError:
            billed_dur = req.duration_sec
        if is_gpu_seconds_billed(self._config):
            rate = resolve_gpu_usd_per_sec(
                self._config,
                pricing,
                model_id=model_id,
                generate_audio=bool(req.generate_audio),
            )
            expected_gpu_s = estimate_gpu_execution_seconds(self._config, billed_dur)
            reservation_gpu_s = self._reservation_gpu_seconds(req, billed_dur, expected_gpu_s)
            expected_raw_usd = pricing.usd_flat + (rate * expected_gpu_s)
            expected_usd = (expected_raw_usd * pricing.fx_buffer).quantize(Decimal("0.000001"))
            raw_usd = pricing.usd_flat + (rate * reservation_gpu_s)
            effective_usd = (raw_usd * pricing.fx_buffer).quantize(Decimal("0.000001"))
            est_credits = usd_to_canonical_credits(effective_usd)
            details: dict[str, Any] = {
                "raw_usd": str(raw_usd),
                "fx_buffer": str(pricing.fx_buffer),
                "duration_sec": req.duration_sec,
                "billed_duration_sec": billed_dur,
                "generate_audio": bool(req.generate_audio),
                "billing_unit": "gpu_seconds",
                "estimated_gpu_seconds": str(expected_gpu_s),
                "estimated_ranking_usd": str(expected_usd),
                "reservation_gpu_seconds": str(reservation_gpu_s),
            }
        else:
            rate = (
                pricing.audio_usd_per_second
                if (req.generate_audio and pricing.audio_usd_per_second is not None)
                else pricing.usd_per_second
            )
            duration_dec = Decimal(str(billed_dur))
            raw_usd = pricing.usd_flat + (rate * duration_dec)
            effective_usd = (raw_usd * pricing.fx_buffer).quantize(Decimal("0.000001"))
            est_credits = usd_to_canonical_credits(effective_usd)
            details = {
                "raw_usd": str(raw_usd),
                "fx_buffer": str(pricing.fx_buffer),
                "duration_sec": req.duration_sec,
                "billed_duration_sec": billed_dur,
                "generate_audio": bool(req.generate_audio),
            }
        return CostEstimate(
            provider_id=self._config.id,
            model_id=model_id,
            billing_mode=self._config.billing_mode,
            estimated_usd=effective_usd,
            estimated_credits=est_credits,
            source="rate_card",
            pricing_stale=stale,
            warnings=warnings,
            details=details,
        )

    def _default_expiry_iso(self) -> str | None:
        if self._config.retention_ttl_s is None:
            return None
        return (datetime.now(UTC) + timedelta(seconds=self._config.retention_ttl_s)).isoformat()

    async def _request_control_plane(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        files: Any = None,
        params: dict[str, Any] | None = None,
        read_timeout_s: float | None = None,
        retry_idempotent: bool | None = None,
        extra_allowed_hosts: Iterable[str] = (),
    ) -> httpx.Response:
        """Send a control-plane HTTP request with circuit breaker, token bucket & jitter retry."""
        if self._outbound_blocked_in_test():
            raise RuntimeError(
                f"Outbound network disabled in test mode for provider '{self._config.id}'"
            )
        self._validate_base_url_allowlist(url, extra_allowed_hosts=extra_allowed_hosts)

        upper_method = method.strip().upper()
        allow_retry = (upper_method == "GET") if retry_idempotent is None else retry_idempotent
        max_attempts = (
            self._timeout_profile.retry_max_attempts + 1 if allow_retry else 1
        )
        timeout = self._timeout_profile.as_httpx_timeout(read_s=read_timeout_s)

        owns_client = self._http_client is None
        client = (
            self._http_client
            if self._http_client is not None
            else httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        )
        sleep_prev = self._timeout_profile.retry_base_s
        last_exc: Exception | None = None
        last_resp: httpx.Response | None = None

        try:
            for attempt in range(max_attempts):
                acquired = await self.token_bucket.acquire(
                    1.0,
                    shutdown_event=self._shutdown_event,
                )
                if not acquired:
                    raise RuntimeError("Request cancelled due to server shutdown")

                allowed_cb, probe_token, cb_generation = (
                    self.circuit_breaker.acquire_request_context()
                )
                if not allowed_cb:
                    if attempt > 0:
                        if last_resp is not None:
                            return last_resp
                        if last_exc is not None:
                            raise last_exc
                    raise CircuitBreakerOpenError(
                        f"Circuit breaker open for video provider '{self._config.id}'",
                        retry_after_s=self.circuit_breaker.remaining_cooldown_s(),
                    )

                outcome_recorded = False
                resp: httpx.Response | None = None
                try:
                    resp = await client.request(
                        upper_method,
                        url,
                        headers=headers,
                        json=json_body,
                        files=files,
                        params=params,
                        timeout=timeout,
                        follow_redirects=False,
                    )
                except (httpx.HTTPError, TimeoutError) as exc:
                    self.circuit_breaker.record_failure(
                        probe_token=probe_token,
                        generation=cb_generation,
                    )
                    outcome_recorded = True
                    last_exc = RuntimeError(sanitize_exception_message(exc))
                    last_resp = None
                    if attempt + 1 >= max_attempts:
                        raise last_exc from exc
                    sleep_prev = decorrelated_jitter_sleep(
                        sleep_prev,
                        base_s=self._timeout_profile.retry_base_s,
                        cap_s=self._timeout_profile.retry_cap_s,
                    )
                    if await interruptible_sleep(sleep_prev, shutdown_event=self._shutdown_event):
                        raise last_exc from exc
                    continue
                finally:
                    if not outcome_recorded and resp is None and probe_token is not None:
                        # Release half-open probe slot only for its owning probe token & epoch.
                        self.circuit_breaker.release_half_open_probe(
                            probe_token,
                            generation=cb_generation,
                        )

                if resp.status_code in _RETRYABLE_STATUS_CODES:
                    self.circuit_breaker.record_failure(
                        probe_token=probe_token,
                        generation=cb_generation,
                    )
                    last_resp = resp
                    last_exc = None
                    if attempt + 1 < max_attempts:
                        sleep_prev = decorrelated_jitter_sleep(
                            sleep_prev,
                            base_s=self._timeout_profile.retry_base_s,
                            cap_s=self._timeout_profile.retry_cap_s,
                        )
                        if await interruptible_sleep(
                            sleep_prev, shutdown_event=self._shutdown_event
                        ):
                            return resp
                        continue
                    return resp

                if resp.status_code >= 500:
                    self.circuit_breaker.record_failure(
                        probe_token=probe_token,
                        generation=cb_generation,
                    )
                else:
                    self.circuit_breaker.record_success(
                        probe_token=probe_token,
                        generation=cb_generation,
                    )
                return resp
        finally:
            if owns_client:
                await client.aclose()

        if last_resp is not None:
            return last_resp
        assert last_exc is not None
        raise last_exc

    @abstractmethod
    async def probe_l1(self) -> ProbeResult:
        """Zero-credit live probe validating reachability and (where supported) credentials."""

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
        has_pending_keyframe: bool = False,
    ) -> CostEstimate:
        """Zero-credit cost estimate using declarative rate card (subclasses may add live API)."""
        _ = live_estimate
        self.validate_request(req, has_pending_keyframe=has_pending_keyframe)
        return self._estimate_from_rate_card(req)

    async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
        """Pre-dispatch validation & preparation run BEFORE `dispatch_started = True`."""
        if self._config.billing_mode == "paid_cloud":
            self._require_api_key()
            self._base_url()
        self.validate_request(req)
        return self._prepare_local_image_conditioning(req)

    @abstractmethod
    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Submit a non-idempotent generation job and return restart-safe SubmittedJob."""

    @abstractmethod
    async def poll_job(self, job: SubmittedJob) -> PollResult:
        """Poll a previously submitted job using its persisted poll_cursor."""

    async def cancel_job(self, job: SubmittedJob) -> bool:
        """Optional hook to cancel an in-flight remote job (default False)."""
        _ = job
        return False
