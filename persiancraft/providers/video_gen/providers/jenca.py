"""Jenca Cloud AI Video-Gen adapter (L1 /v1/models, L2 /v1/jobs/estimate +5% VND buffer)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from persiancraft.core.ledger import JENCA_VND_FX_BUFFER, usd_to_canonical_credits
from persiancraft.core.security import (
    SecurityViolationError,
    redact_secrets,
    sanitize_exception_message,
    validate_external_url,
)
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    CostEstimate,
    PollResult,
    PollStatus,
    ProbeResult,
    SubmittedJob,
    VideoGenRequest,
    is_pricing_stale,
)

JENCA_MAX_IMAGE_UPLOAD_BYTES: int = 8 * 1024 * 1024  # 8 MB images-only limit
_ALLOWED_IMAGE_MIMES: frozenset[str] = frozenset(
    {"image/png", "image/jpeg", "image/webp"}
)
_HTTPS_PORTS: frozenset[int] = frozenset({443})
_DEFAULT_VND_PER_USD = Decimal("25500")


def validate_jenca_conditioning(
    conditioning: list[ConditioningInput],
    *,
    resolver: Any = None,
) -> dict[str, list[str]]:
    """Validate Jenca conditioning: /v1/media/upload images<=8MB, external HTTPS video_urls."""
    image_refs: list[str] = []
    video_urls: list[str] = []
    for item in conditioning:
        if item.role == "source_video":
            if not item.ref.lower().startswith("https://"):
                raise SecurityViolationError(
                    "Jenca V2V requires external HTTPS video_urls "
                    "(video files cannot use /v1/media/upload)"
                )
            validate_external_url(item.ref, resolver=resolver, allowed_ports=_HTTPS_PORTS)
            video_urls.append(item.ref)
            continue

        if item.mime_type.lower() not in _ALLOWED_IMAGE_MIMES:
            raise SecurityViolationError(
                f"Jenca /v1/media/upload accepts images only (got mime '{item.mime_type}')"
            )
        if not item.ref.lower().startswith("https://"):
            path = Path(item.ref)
            if not path.is_file():
                raise ValueError(
                    f"Jenca local image conditioning file not found: '{item.ref}'"
                )
            if path.stat().st_size > JENCA_MAX_IMAGE_UPLOAD_BYTES:
                raise SecurityViolationError(
                    f"Jenca image upload exceeds 8 MB limit ({path.stat().st_size} bytes)"
                )
        else:
            validate_external_url(item.ref, resolver=resolver, allowed_ports=_HTTPS_PORTS)
        image_refs.append(item.ref)
    return {"image_refs": image_refs, "video_urls": video_urls}


def _read_bounded_local_image(path: Path) -> bytes:
    """Read a local conditioning image off-loop while enforcing Jenca's 8 MB upload cap."""
    if not path.is_file():
        raise ValueError(f"Jenca local image conditioning file not found: '{path}'")
    size = path.stat().st_size
    if size > JENCA_MAX_IMAGE_UPLOAD_BYTES:
        raise SecurityViolationError(
            f"Jenca image upload exceeds 8 MB limit ({size} bytes)"
        )
    data = path.read_bytes()
    if len(data) > JENCA_MAX_IMAGE_UPLOAD_BYTES:
        raise SecurityViolationError(
            f"Jenca image upload exceeds 8 MB limit ({len(data)} bytes)"
        )
    return data


def _conditioning_signature(
    conditioning: list[ConditioningInput],
) -> tuple[tuple[str, str, str, float | None], ...]:
    """Stable signature binding prepared media handoff to exact request conditioning."""
    return tuple((c.role, c.ref, c.mime_type, c.weight) for c in conditioning)


@dataclass(frozen=True)
class _PreparedJencaSubmission:
    """Call-owned prepared media handoff (immune to bounded-store eviction & JSON forgery)."""

    owner: JencaVideoProvider
    conditioning_sig: tuple[tuple[str, str, str, float | None], ...]
    image_refs: tuple[str, ...]
    video_urls: tuple[str, ...]


class JencaVideoProvider(BaseVideoGenAdapter):
    """Jenca AI Video-Gen REST adapter (unverified private contract gated behind opt-in)."""

    def _contract_verified_or_opted_in(self) -> bool:
        return self._config.extra.get("allow_unverified_contract") is True

    def _require_unverified_contract_opt_in(self, operation: str) -> None:
        if not self._contract_verified_or_opted_in():
            status = str(self._config.extra.get("contract_status") or "unverified_private")
            raise RuntimeError(
                f"Provider '{self._config.id}' has contract_status='{status}' "
                f"and cannot execute live '{operation}' without explicit "
                "extra.allow_unverified_contract=True opt-in"
            )

    def probe_l0(self) -> ProbeResult:
        res = super().probe_l0()
        status = str(self._config.extra.get("contract_status") or "unverified_private")
        raw_opt = self._config.extra.get("allow_unverified_contract", False)
        opted_in = self._contract_verified_or_opted_in()
        details = {
            **res.details,
            "contract_status": status,
            "allow_unverified_contract": opted_in,
        }
        warnings = list(res.warnings)
        if not isinstance(raw_opt, bool):
            warnings.append(
                f"Ignoring non-boolean extra.allow_unverified_contract ({type(raw_opt).__name__}); "
                "boolean true is required"
            )
        if not opted_in:
            warnings.append(
                f"Jenca API contract is '{status}'; live dispatch gated behind "
                "extra.allow_unverified_contract=True"
            )
        return res.model_copy(update={"details": details, "warnings": warnings})

    def effective_base_url(self) -> str | None:
        return (self._config.base_url or "https://api.jenca.ai").strip().rstrip("/")

    def validate_request(self, req: VideoGenRequest) -> None:
        super().validate_request(req)
        validate_jenca_conditioning(req.conditioning)
        if req.webhook_url:
            validate_external_url(req.webhook_url, allowed_ports=_HTTPS_PORTS)

    async def _upload_local_image(self, item: ConditioningInput) -> str:
        """Upload a validated local image (<=8MB) to /v1/media/upload and return provider ref."""
        path = Path(item.ref)
        file_bytes = await asyncio.to_thread(_read_bounded_local_image, path)
        headers: dict[str, str] = {"Accept": "application/json"}
        api_key = self.get_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        resp = await self._request_control_plane(
            "POST",
            f"{self._base_url()}/v1/media/upload",
            headers=headers,
            files={"file": (path.name, file_bytes, item.mime_type)},
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        if resp.status_code not in {200, 201}:
            raise RuntimeError(
                f"Jenca /v1/media/upload failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        body = resp.json() if isinstance(resp.json(), dict) else {}
        uploaded_ref = str(
            body.get("url") or body.get("media_id") or body.get("id") or ""
        ).strip()
        if not uploaded_ref:
            raise RuntimeError("Jenca /v1/media/upload response missing media reference")
        return uploaded_ref

    async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
        """Gate unverified contract & upload local conditioning images BEFORE dispatch_started."""
        self._require_unverified_contract_opt_in("prepare_submission")
        if not self.get_api_key():
            raise RuntimeError("Jenca API key is not configured")
        self._base_url()
        cond_info = validate_jenca_conditioning(req.conditioning)
        if req.webhook_url:
            validate_external_url(req.webhook_url, allowed_ports=_HTTPS_PORTS)
        resolved_image_refs: list[str] = []
        for item in req.conditioning:
            if item.role == "source_video":
                continue
            if item.ref.lower().startswith("https://"):
                resolved_image_refs.append(item.ref)
            else:
                resolved_image_refs.append(await self._upload_local_image(item))
        prepared = req.model_copy(deep=True)
        prepared._prepared_context = _PreparedJencaSubmission(
            owner=self,
            conditioning_sig=_conditioning_signature(req.conditioning),
            image_refs=tuple(resolved_image_refs),
            video_urls=tuple(cond_info["video_urls"]),
        )
        return prepared

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _base_url(self) -> str:
        raw = (self._config.base_url or "https://api.jenca.ai").rstrip("/")
        self._validate_base_url_allowlist(raw)
        return raw

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /v1/models (0 cr); auth_verified=True only if account endpoint returns 200."""
        t0 = time.monotonic()
        stale = is_pricing_stale(self._config.pricing_updated_at)
        warnings: list[str] = []
        if stale:
            warnings.append(
                f"pricing_updated_at ({self._config.pricing_updated_at}) is older than 30 days"
            )

        api_key = self.get_api_key()
        if not self._contract_verified_or_opted_in():
            status = str(self._config.extra.get("contract_status") or "unverified_private")
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=bool(api_key),
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=warnings,
                error=(
                    f"Provider '{self._config.id}' has contract_status='{status}'; "
                    "live probe requires explicit extra.allow_unverified_contract=True opt-in"
                ),
            )
        if not api_key or self._outbound_blocked_in_test():
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=bool(api_key),
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=[
                    *warnings,
                    "Skipped live L1 probe (unconfigured or test network guard active)",
                ],
            )

        base = self._base_url()
        headers = self._auth_headers()
        try:
            models_resp = await self._request_control_plane(
                "GET",
                f"{base}/v1/models",
                headers=headers,
            )
        except Exception as exc:
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=True,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=warnings,
                error=sanitize_exception_message(exc),
            )

        if models_resp.status_code in {401, 403}:
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=True,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=warnings,
                error=f"Authentication rejected on /v1/models (HTTP {models_resp.status_code})",
            )
        if models_resp.status_code != 200:
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=True,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=warnings,
                error=f"Unexpected HTTP {models_resp.status_code} from /v1/models",
            )

        # Public /v1/models alone does not verify credentials -> probe account endpoint
        auth_verified = False
        account_path = str(self._config.extra.get("account_probe_path", "/v1/account"))
        try:
            acct_resp = await self._request_control_plane(
                "GET",
                f"{base}{account_path}",
                headers=headers,
                retry_idempotent=False,
            )
            if acct_resp.status_code == 200:
                auth_verified = True
            elif acct_resp.status_code in {401, 403}:
                return ProbeResult(
                    provider_id=self._config.id,
                    level="L1",
                    ok=False,
                    configured=True,
                    auth_verified=False,
                    credits_spent=0,
                    latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                    pricing_stale=stale,
                    warnings=warnings,
                    error=f"Credential rejected on {account_path} (HTTP {acct_resp.status_code})",
                )
            else:
                warnings.append(
                    f"Account verification endpoint returned HTTP {acct_resp.status_code}; "
                    "auth_verified=False"
                )
        except Exception as exc:
            warnings.append(f"Account check skipped: {sanitize_exception_message(exc)}")

        model_count = 0
        try:
            data = models_resp.json()
            if isinstance(data, dict) and isinstance(data.get("models"), list):
                model_count = len(data["models"])
            elif isinstance(data, list):
                model_count = len(data)
        except ValueError:
            pass

        return ProbeResult(
            provider_id=self._config.id,
            level="L1",
            ok=True,
            configured=True,
            auth_verified=auth_verified,
            credits_spent=0,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            pricing_stale=stale,
            warnings=warnings,
            details={"models_count": model_count, "retention_ttl_s": self._config.retention_ttl_s},
        )

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
    ) -> CostEstimate:
        """L2 POST /v1/jobs/estimate (0 cr, +5% VND FX buffer) with rate-card fallback."""
        fallback = self._estimate_from_rate_card(req)
        if not live_estimate:
            return fallback
        if not self._contract_verified_or_opted_in():
            fallback.warnings.append(
                "Skipped live Jenca /v1/jobs/estimate (contract_status='unverified_private'); "
                "using rate card"
            )
            return fallback
        if not self.get_api_key() or self._outbound_blocked_in_test():
            return fallback

        model_id = self._resolve_model_id(req)
        base = self._base_url()
        payload = {
            "model": model_id,
            "mode": req.mode,
            "duration_sec": req.duration_sec,
            "aspect_ratio": req.aspect_ratio,
            "width": req.width,
            "height": req.height,
            "fps": req.fps,
            "generate_audio": req.generate_audio,
        }
        try:
            resp = await self._request_control_plane(
                "POST",
                f"{base}/v1/jobs/estimate",
                headers=self._auth_headers(),
                json_body=payload,
                retry_idempotent=False,
            )
            if resp.status_code != 200:
                fallback.warnings.append(
                    f"Live /v1/jobs/estimate returned HTTP {resp.status_code}; "
                    "fell back to rate card"
                )
                return fallback
            body = resp.json()
        except Exception as exc:
            fallback.warnings.append(
                f"Live /v1/jobs/estimate failed ({sanitize_exception_message(exc)}); "
                "fell back to rate card"
            )
            return fallback

        raw_usd: Decimal | None = None
        if isinstance(body, dict):
            if body.get("estimated_usd") is not None:
                try:
                    raw_usd = Decimal(str(body["estimated_usd"]))
                except InvalidOperation:
                    raw_usd = None
            elif body.get("estimated_vnd") is not None:
                try:
                    vnd = Decimal(str(body["estimated_vnd"]))
                    raw_rate = self._config.extra.get("vnd_per_usd", _DEFAULT_VND_PER_USD)
                    vnd_rate = Decimal(str(raw_rate))
                    raw_usd = vnd / vnd_rate
                except (InvalidOperation, ZeroDivisionError):
                    raw_usd = None

        if raw_usd is None or not raw_usd.is_finite() or raw_usd < 0:
            fallback.warnings.append("Unparseable live estimate payload; fell back to rate card")
            return fallback

        try:
            buffered_usd = (raw_usd * JENCA_VND_FX_BUFFER).quantize(Decimal("0.000001"))
        except InvalidOperation:
            fallback.warnings.append("Live estimate overflow/non-finite; fell back to rate card")
            return fallback
        return CostEstimate(
            provider_id=self._config.id,
            model_id=model_id,
            billing_mode="paid_cloud",
            estimated_usd=buffered_usd,
            estimated_credits=usd_to_canonical_credits(buffered_usd),
            source="live_estimate_api",
            pricing_stale=is_pricing_stale(self._config.pricing_updated_at),
            details={
                "raw_usd": str(raw_usd),
                "fx_buffer": str(JENCA_VND_FX_BUFFER),
            },
        )

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Submit non-idempotent POST /v1/jobs (zero auto-retry, 30s read timeout)."""
        self._require_unverified_contract_opt_in("submit_job")
        if not self.get_api_key():
            raise RuntimeError("Jenca API key is not configured")
        prep_ctx = req._prepared_context
        current_sig = _conditioning_signature(req.conditioning)
        if (
            isinstance(prep_ctx, _PreparedJencaSubmission)
            and prep_ctx.owner is self
            and prep_ctx.conditioning_sig == current_sig
        ):
            resolved_image_refs = list(prep_ctx.image_refs)
            cond_info = {
                "image_refs": resolved_image_refs,
                "video_urls": list(prep_ctx.video_urls),
            }
        else:
            cond_info = validate_jenca_conditioning(req.conditioning)
            resolved_image_refs = []
            for item in req.conditioning:
                if item.role == "source_video":
                    continue
                if item.ref.lower().startswith("https://"):
                    resolved_image_refs.append(item.ref)
                else:
                    resolved_image_refs.append(await self._upload_local_image(item))
        model_id = self._resolve_model_id(req)
        payload: dict[str, Any] = {
            "model": model_id,
            "mode": req.mode,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "duration_sec": req.duration_sec,
            "aspect_ratio": req.aspect_ratio,
            "fps": req.fps,
            "generate_audio": req.generate_audio,
        }
        if req.seed is not None:
            payload["seed"] = req.seed
        if resolved_image_refs:
            payload["image_refs"] = resolved_image_refs
        if cond_info["video_urls"]:
            payload["video_urls"] = cond_info["video_urls"]
        if req.webhook_url:
            validate_external_url(req.webhook_url, allowed_ports=_HTTPS_PORTS)
            payload["webhook_url"] = req.webhook_url

        resp = await self._request_control_plane(
            "POST",
            f"{self._base_url()}/v1/jobs",
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        if resp.status_code not in {200, 201, 202}:
            raise RuntimeError(
                f"Jenca submit_job failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        body = resp.json()
        remote_id = str(body.get("job_id") or body.get("id") or "").strip()
        if not remote_id:
            raise RuntimeError("Jenca submit_job response missing job_id")
        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=remote_id,
            poll_cursor={"status_url": f"{self._base_url()}/v1/jobs/{remote_id}"},
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=model_id,
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        """Poll GET /v1/jobs/{remote_job_id} using persisted poll_cursor."""
        if not self.get_api_key():
            raise RuntimeError("Jenca API key is not configured")
        status_url = str(
            job.poll_cursor.get("status_url") or f"{self._base_url()}/v1/jobs/{job.remote_job_id}"
        )
        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Jenca poll_job failed with HTTP {resp.status_code}")
        body = resp.json() if isinstance(resp.json(), dict) else {}
        raw_status = str(body.get("status", "queued")).strip().lower()
        status_map: dict[str, PollStatus] = {
            "queued": "queued",
            "pending": "queued",
            "running": "running",
            "processing": "running",
            "completed": "succeeded",
            "succeeded": "succeeded",
            "done": "succeeded",
            "failed": "failed",
            "error": "failed",
            "cancelled": "cancelled",
            "nsfw": "nsfw_blocked",
        }
        norm_status: PollStatus = status_map.get(raw_status, "running")
        actual_usd: Decimal | None = None
        if body.get("actual_cost_usd") is not None:
            try:
                parsed_cost = Decimal(str(body["actual_cost_usd"]))
                if parsed_cost.is_finite() and parsed_cost >= 0:
                    actual_usd = parsed_cost
            except InvalidOperation:
                actual_usd = None
        dl_url = body.get("video_url") or body.get("download_url")
        expires_at = body.get("download_url_expires_at") or (
            self._default_expiry_iso() if dl_url else None
        )
        raw_pct = body.get("progress_pct")
        return PollResult(
            status=norm_status,
            remote_job_id=job.remote_job_id,
            progress_pct=float(raw_pct) if raw_pct is not None else None,
            download_url=str(dl_url) if dl_url else None,
            download_url_expires_at=str(expires_at) if expires_at else None,
            actual_cost_usd=actual_usd,
            error=redact_secrets(str(body["error"])) if body.get("error") else None,
            raw_metadata={"provider_status": raw_status},
        )
