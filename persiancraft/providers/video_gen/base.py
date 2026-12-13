"""Base adapter and VideoGenProvider protocol satisfying PluginKind.MEDIA + 2027 contracts."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx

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
    ProbeResult,
    SubmittedJob,
    VideoGenMode,
    VideoGenRequest,
    VideoProviderConfig,
    is_pricing_stale,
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
    ) -> CostEstimate: ...

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob: ...

    async def poll_job(self, job: SubmittedJob) -> PollResult: ...

    async def cancel_job(self, job: SubmittedJob) -> bool: ...

    def parse_webhook(self, headers: Mapping[str, str], body: bytes) -> PollResult | None: ...


class BaseVideoGenAdapter(ABC):
    """Abstract base adapter implementing MediaProvider + resilience + 2027 default hooks."""

    def __init__(
        self,
        config: VideoProviderConfig,
        settings: Settings,
        *,
        http_client: httpx.AsyncClient | None = None,
        shutdown_event: asyncio.Event | None = None,
        timeout_profile: TimeoutProfile = DEFAULT_TIMEOUT_PROFILE,
        allow_network_in_test: bool = False,
    ) -> None:
        self._config = config.model_copy(deep=True)
        self._settings = settings
        self._http_client: httpx.AsyncClient | None = http_client
        self._shutdown_event: asyncio.Event | None = shutdown_event
        self._timeout_profile = timeout_profile
        self._allow_network_in_test = bool(allow_network_in_test or http_client is not None)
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

    def effective_base_url(self) -> str | None:
        """Return the effective control-plane HTTPS endpoint used for readiness and requests."""
        raw = self._config.base_url
        return raw.strip().rstrip("/") if isinstance(raw, str) and raw.strip() else None

    def is_configured(self) -> bool:
        if self._config.billing_mode == "free_local":
            return True
        return bool(self.get_api_key() and self.effective_base_url())

    def validate_request(self, req: VideoGenRequest) -> None:
        """Pre-dispatch request validation run BEFORE reserving credits or dispatching."""
        if self.supported_modes and req.mode not in self.supported_modes:
            raise ValueError(
                f"Provider '{self._config.id}' does not support mode '{req.mode}' "
                f"(supported: {sorted(self.supported_modes)})"
            )

    def _outbound_blocked_in_test(self) -> bool:
        return (
            self._config.billing_mode == "paid_cloud"
            and self._settings.env == "test"
            and not self._allow_network_in_test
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
        if req.model_id and req.model_id.strip():
            return req.model_id.strip()
        default_m = self._config.default_model.strip()
        if default_m:
            default_pricing = self._config.pricing.get(default_m)
            if default_pricing is None or req.mode in default_pricing.supported_modes:
                return default_m
        if req.mode == "t2v":
            t2v_default = self._config.extra.get("t2v_default_model")
            if isinstance(t2v_default, str) and t2v_default.strip():
                return t2v_default.strip()
        for mid, mp in self._config.pricing.items():
            if req.mode in mp.supported_modes:
                return mid
        if default_m:
            return default_m
        if self._config.pricing:
            return next(iter(self._config.pricing))
        return "default"

    def _estimate_from_rate_card(self, req: VideoGenRequest) -> CostEstimate:
        """Exact Decimal cost estimate from declarative catalog rate card (0 credits spent)."""
        model_id = self._resolve_model_id(req)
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

        duration_dec = Decimal(str(req.duration_sec))
        raw_usd = pricing.usd_flat + (pricing.usd_per_second * duration_dec)
        effective_usd = (raw_usd * pricing.fx_buffer).quantize(Decimal("0.000001"))
        est_credits = usd_to_canonical_credits(effective_usd)
        return CostEstimate(
            provider_id=self._config.id,
            model_id=model_id,
            billing_mode=self._config.billing_mode,
            estimated_usd=effective_usd,
            estimated_credits=est_credits,
            source="rate_card",
            pricing_stale=stale,
            warnings=warnings,
            details={
                "raw_usd": str(raw_usd),
                "fx_buffer": str(pricing.fx_buffer),
                "duration_sec": req.duration_sec,
            },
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

    @abstractmethod
    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
    ) -> CostEstimate:
        """Zero-credit cost estimate using live estimate endpoint or declarative rate card."""

    async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
        """Pre-dispatch validation & preparation run BEFORE `dispatch_started = True`.

        Validates credentials, base URL allowlist, and request constraints locally so
        configuration/validation failures release reservations cleanly instead of marking
        UNKNOWN_OUTCOME. Adapters that upload/fetch conditioning assets extend this hook.
        """
        if self._config.billing_mode == "paid_cloud":
            if not self.get_api_key():
                raise RuntimeError(f"Provider '{self._config.id}' API key is not configured")
            base_url = self.effective_base_url()
            if not base_url:
                raise RuntimeError(f"Provider '{self._config.id}' base_url is not configured")
            self._validate_base_url_allowlist(base_url)
        self.validate_request(req)
        return req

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

    def parse_webhook(self, headers: Mapping[str, str], body: bytes) -> PollResult | None:
        """Optional hook to parse an incoming provider webhook payload (default None)."""
        _ = (headers, body)
        return None
