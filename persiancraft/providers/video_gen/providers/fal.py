"""Fal.ai Video-Gen adapter (Authorization: Key, poll_cursor persistence, 1h retention)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.core.security import (
    redact_secrets,
    sanitize_exception_message,
)
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.models import (
    CostEstimate,
    PollResult,
    PollStatus,
    ProbeResult,
    SubmittedJob,
    VideoGenRequest,
    is_pricing_stale,
)


class FalVideoProvider(BaseVideoGenAdapter):
    """Fal.ai queue-based video generation adapter using `Authorization: Key`."""

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Key {api_key}"
        return headers

    def effective_base_url(self) -> str | None:
        return (self._config.base_url or "https://api.fal.ai").strip().rstrip("/")

    def _api_base(self) -> str:
        raw = self.effective_base_url() or "https://api.fal.ai"
        self._validate_base_url_allowlist(raw)
        return raw

    def _queue_base(self) -> str:
        raw = str(self._config.extra.get("queue_base_url", "https://queue.fal.run")).rstrip("/")
        self._validate_base_url_allowlist(raw)
        return raw

    @staticmethod
    def _queue_app_base_path(model_id: str) -> str:
        """Return Fal queue base `{owner}/{app}` without model subpath for fallback URLs."""
        parts = [p for p in model_id.split("/") if p]
        return "/".join(parts[:2]) if len(parts) >= 2 else model_id

    def validate_request(self, req: VideoGenRequest) -> None:
        super().validate_request(req)
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        pricing = self._config.pricing.get(model_id)
        if pricing is not None and req.mode not in pricing.supported_modes:
            raise ValueError(
                f"Fal model '{model_id}' does not support mode '{req.mode}' "
                f"(supported: {pricing.supported_modes})"
            )
        if req.generate_audio and pricing is not None and not pricing.supports_native_audio:
            raise ValueError(
                f"Fal model '{model_id}' does not support native audio (generate_audio=True)"
            )
        low_mid = model_id.lower()
        if "kling-video/v2.1" in low_mid:
            rounded = int(round(req.duration_sec))
            if abs(req.duration_sec - rounded) > 1e-6 or str(rounded) not in {"5", "10"}:
                raise ValueError(
                    f"Fal model '{model_id}' accepts duration 5 or 10 seconds "
                    f"(got {req.duration_sec})"
                )
        needs_image = "image-to-video" in low_mid or req.mode in {"i2v", "flf2v"}
        has_image = any(
            cond.role in {"first_frame", "reference_image"} for cond in req.conditioning
        )
        if needs_image and not has_image:
            raise ValueError(
                f"Fal model '{model_id}' (mode='{req.mode}') requires a first_frame or "
                "reference_image conditioning input"
            )

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /v1/models/pricing (0 cr); auth_verified=True only on key-enforced endpoint."""
        t0 = time.monotonic()
        stale = is_pricing_stale(self._config.pricing_updated_at)
        warnings: list[str] = []
        if stale:
            warnings.append(
                f"pricing_updated_at ({self._config.pricing_updated_at}) is older than 30 days"
            )

        api_key = self.get_api_key()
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
                warnings=[*warnings, "Skipped live L1 probe (unconfigured or test network guard)"],
            )

        base = self._api_base()
        headers = self._auth_headers()
        model_id = self._config.default_model
        try:
            resp = await self._request_control_plane(
                "GET",
                f"{base}/v1/models/pricing",
                headers=headers,
                params={"endpoint_id": model_id} if model_id else None,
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

        if resp.status_code in {401, 403}:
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
                error=(
                    f"Fal authentication rejected on /v1/models/pricing (HTTP {resp.status_code})"
                ),
            )
        if resp.status_code != 200:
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
                error=f"Unexpected HTTP {resp.status_code} from /v1/models/pricing",
            )

        # Fal /v1/models/pricing requires a valid API key, so HTTP 200 proves key validity.
        return ProbeResult(
            provider_id=self._config.id,
            level="L1",
            ok=True,
            configured=True,
            auth_verified=True,
            credits_spent=0,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            pricing_stale=stale,
            warnings=warnings,
            details={"retention_ttl_s": self._config.retention_ttl_s},
        )

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
    ) -> CostEstimate:
        self.validate_request(req)
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        norm_req = (
            req if req.model_id == model_id else req.model_copy(update={"model_id": model_id})
        )
        fallback = self._estimate_from_rate_card(norm_req)
        if req.generate_audio:
            fallback.details["generate_audio"] = True
            audio_rates = self._config.extra.get("audio_usd_per_second")
            audio_mults = self._config.extra.get("audio_price_multipliers")
            if isinstance(audio_rates, dict) and model_id in audio_rates:
                try:
                    aud_rate = Decimal(str(audio_rates[model_id]))
                    if aud_rate.is_finite() and aud_rate >= 0:
                        pricing = self._config.pricing.get(model_id)
                        fx = pricing.fx_buffer if pricing is not None else Decimal("1.0")
                        flat = pricing.usd_flat if pricing is not None else Decimal("0")
                        eff = ((flat + aud_rate * Decimal(str(req.duration_sec))) * fx).quantize(
                            Decimal("0.000001")
                        )
                        fallback = fallback.model_copy(
                            update={
                                "estimated_usd": eff,
                                "estimated_credits": usd_to_canonical_credits(eff),
                                "details": {
                                    **fallback.details,
                                    "audio_usd_per_second": str(aud_rate),
                                },
                            }
                        )
                except InvalidOperation:
                    pass
            elif isinstance(audio_mults, dict) and model_id in audio_mults:
                try:
                    mult = Decimal(str(audio_mults[model_id]))
                    if mult.is_finite() and mult >= Decimal("1"):
                        eff = (fallback.estimated_usd * mult).quantize(Decimal("0.000001"))
                        fallback = fallback.model_copy(
                            update={
                                "estimated_usd": eff,
                                "estimated_credits": usd_to_canonical_credits(eff),
                                "details": {
                                    **fallback.details,
                                    "audio_price_multiplier": str(mult),
                                },
                            }
                        )
                except InvalidOperation:
                    pass
        if not live_estimate or not self.get_api_key() or self._outbound_blocked_in_test():
            return fallback

        try:
            resp = await self._request_control_plane(
                "GET",
                f"{self._api_base()}/v1/models/pricing",
                headers=self._auth_headers(),
                params={"endpoint_id": model_id},
            )
            if resp.status_code != 200:
                fallback.warnings.append(
                    f"Live /v1/models/pricing returned HTTP {resp.status_code}; fell back to card"
                )
                return fallback
            body = resp.json()
        except Exception as exc:
            fallback.warnings.append(
                f"Live /v1/models/pricing failed ({sanitize_exception_message(exc)}); "
                "fell back to card"
            )
            return fallback

        prices = body.get("prices") if isinstance(body, dict) else None
        if isinstance(prices, list) and prices:
            matched_row: dict[str, Any] | None = None
            for item in prices:
                if not isinstance(item, dict):
                    continue
                ep = item.get("endpoint_id")
                if ep is not None:
                    if str(ep).strip() == model_id:
                        matched_row = item
                        break
                elif len(prices) == 1:
                    matched_row = item
                    break
            if matched_row is None:
                fallback.warnings.append(
                    f"Live /v1/models/pricing omitted endpoint '{model_id}'; fell back to card"
                )
                return fallback

            currency = str(matched_row.get("currency") or "USD").strip().upper()
            if currency != "USD":
                fallback.warnings.append(
                    f"Live /v1/models/pricing returned non-USD currency '{currency}'; "
                    "fell back to card"
                )
                return fallback

            unit_price_raw = matched_row.get("unit_price")
            live_warnings: list[str] = []
            if req.generate_audio:
                audio_price_key = next(
                    (
                        k
                        for k in (
                            "unit_price_with_audio",
                            "audio_unit_price",
                            "with_audio_unit_price",
                        )
                        if matched_row.get(k) is not None
                    ),
                    None,
                )
                if audio_price_key is not None:
                    unit_price_raw = matched_row[audio_price_key]
                else:
                    live_warnings.append(
                        "generate_audio=True requested; live Fal pricing row omits separate "
                        "audio surcharge (using base unit_price)"
                    )
            unit = str(matched_row.get("unit") or "").strip().lower()
            per_second_units = {"second", "seconds", "sec", "video_second", "video_seconds"}
            flat_units = {"video", "request", "generation", "job"}
            if unit not in per_second_units and unit not in flat_units:
                fallback.warnings.append(
                    f"Live /v1/models/pricing returned unsupported unit '{unit}'; fell back to card"
                )
                return fallback

            try:
                unit_price = Decimal(str(unit_price_raw))
                if not unit_price.is_finite() or unit_price < 0:
                    fallback.warnings.append(
                        "Live /v1/models/pricing returned invalid unit_price; fell back to card"
                    )
                    return fallback
                raw_usd = (
                    unit_price * Decimal(str(req.duration_sec))
                    if unit in per_second_units
                    else unit_price
                )
                usd = raw_usd.quantize(Decimal("0.000001"))
            except InvalidOperation:
                fallback.warnings.append(
                    "Live /v1/models/pricing returned unparseable unit_price; fell back to card"
                )
                return fallback

            return CostEstimate(
                provider_id=self._config.id,
                model_id=model_id,
                billing_mode="paid_cloud",
                estimated_usd=usd,
                estimated_credits=usd_to_canonical_credits(usd),
                source="live_estimate_api",
                pricing_stale=is_pricing_stale(self._config.pricing_updated_at),
                warnings=live_warnings,
                details={
                    "unit": unit,
                    "unit_price": str(unit_price),
                    "currency": currency,
                    "generate_audio": req.generate_audio,
                },
            )
        return fallback

    async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
        """Validate Fal credentials, queue allowlist, and request BEFORE dispatch_started."""
        if not self.get_api_key():
            raise RuntimeError("Fal API key is not configured")
        self.validate_request(req)
        self._validate_url_path_model_id(self._resolve_model_id(req))
        self._queue_base()
        return req

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Submit non-idempotent Fal queue POST and persist status_url/response_url in cursor."""
        if not self.get_api_key():
            raise RuntimeError("Fal API key is not configured")
        self.validate_request(req)
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        queue_url = f"{self._queue_base()}/{model_id}"
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "duration": str(int(round(req.duration_sec))),
            "aspect_ratio": req.aspect_ratio,
        }
        if req.negative_prompt:
            payload["negative_prompt"] = req.negative_prompt
        if req.seed is not None:
            payload["seed"] = req.seed
        if req.generate_audio:
            payload["generate_audio"] = True
        first_frame_ref: str | None = None
        ref_image_ref: str | None = None
        for cond in req.conditioning:
            if cond.role == "first_frame" and first_frame_ref is None:
                first_frame_ref = cond.ref
            elif cond.role == "reference_image" and ref_image_ref is None:
                ref_image_ref = cond.ref
            elif cond.role == "last_frame" and "tail_image_url" not in payload:
                payload["tail_image_url"] = cond.ref
            elif cond.role == "source_video" and "video_url" not in payload:
                payload["video_url"] = cond.ref
        if first_frame_ref is not None:
            payload["image_url"] = first_frame_ref
        elif ref_image_ref is not None:
            payload["image_url"] = ref_image_ref

        resp = await self._request_control_plane(
            "POST",
            queue_url,
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        if resp.status_code not in {200, 201, 202}:
            raise RuntimeError(
                f"Fal submit_job failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        body = resp.json()
        req_id = str(body.get("request_id") or "").strip()
        if not req_id:
            raise RuntimeError("Fal submit_job response missing request_id")

        app_base = self._queue_app_base_path(model_id)
        status_url = str(
            body.get("status_url") or f"{self._queue_base()}/{app_base}/requests/{req_id}/status"
        )
        response_url = str(
            body.get("response_url") or f"{self._queue_base()}/{app_base}/requests/{req_id}"
        )
        cancel_url = str(
            body.get("cancel_url") or f"{self._queue_base()}/{app_base}/requests/{req_id}/cancel"
        )
        self._validate_base_url_allowlist(status_url)
        self._validate_base_url_allowlist(response_url)
        self._validate_base_url_allowlist(cancel_url)

        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=req_id,
            poll_cursor={
                "status_url": status_url,
                "response_url": response_url,
                "cancel_url": cancel_url,
            },
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=model_id,
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        """Poll Fal using persisted status_url; fetch response_url on COMPLETED."""
        if not self.get_api_key():
            raise RuntimeError("Fal API key is not configured")
        status_url = str(job.poll_cursor.get("status_url") or "").strip()
        response_url = str(job.poll_cursor.get("response_url") or "").strip()
        if not status_url:
            raise RuntimeError("Fal SubmittedJob poll_cursor missing status_url")

        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
        )
        if resp.status_code not in {200, 202}:
            raise RuntimeError(f"Fal poll_job status check failed with HTTP {resp.status_code}")
        body = resp.json() if isinstance(resp.json(), dict) else {}
        raw_status = str(body.get("status", "IN_QUEUE")).strip().upper()
        status_map: dict[str, PollStatus] = {
            "IN_QUEUE": "queued",
            "QUEUED": "queued",
            "IN_PROGRESS": "running",
            "RUNNING": "running",
            "COMPLETED": "succeeded",
            "FAILED": "failed",
            "CANCELLED": "cancelled",
            "CANCELED": "cancelled",
        }
        norm_status: PollStatus = status_map.get(raw_status, "running")
        if norm_status != "succeeded":
            return PollResult(
                status=norm_status,
                remote_job_id=job.remote_job_id,
                error=redact_secrets(str(body["error"])) if body.get("error") else None,
                raw_metadata={"provider_status": raw_status},
            )

        dl_url: str | None = None
        if response_url:
            res_resp = await self._request_control_plane(
                "GET",
                response_url,
                headers=self._auth_headers(),
            )
            if res_resp.status_code != 200:
                raise RuntimeError(
                    f"Fal response_url fetch failed with HTTP {res_resp.status_code}"
                )
            res_body = res_resp.json() if isinstance(res_resp.json(), dict) else {}
            video_obj = res_body.get("video")
            if isinstance(video_obj, dict) and video_obj.get("url"):
                dl_url = str(video_obj["url"])
            elif res_body.get("video_url"):
                dl_url = str(res_body["video_url"])

        return PollResult(
            status="succeeded",
            remote_job_id=job.remote_job_id,
            progress_pct=100.0,
            download_url=dl_url,
            download_url_expires_at=self._default_expiry_iso() if dl_url else None,
            raw_metadata={"provider_status": raw_status},
        )

    async def cancel_job(self, job: SubmittedJob) -> bool:
        cancel_url = str(job.poll_cursor.get("cancel_url") or "").strip()
        if not cancel_url or not self.get_api_key():
            return False
        resp = await self._request_control_plane(
            "PUT",
            cancel_url,
            headers=self._auth_headers(),
            retry_idempotent=False,
        )
        return 200 <= resp.status_code < 300
