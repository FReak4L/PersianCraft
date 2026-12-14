"""Fal.ai Video-Gen adapter (Authorization: Key, poll_cursor, FLUX Schnell keyframes)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation, Overflow
from typing import Any

from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.core.security import redact_secrets, sanitize_exception_message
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
from persiancraft.providers.video_gen.resilience import interruptible_sleep

_FAL_STATUS_MAP: dict[str, PollStatus] = {
    "IN_QUEUE": "queued",
    "QUEUED": "queued",
    "IN_PROGRESS": "running",
    "RUNNING": "running",
    "COMPLETED": "succeeded",
    "FAILED": "failed",
    "CANCELLED": "cancelled",
    "CANCELED": "cancelled",
}

_FAL_ASPECT_TO_IMAGE_SIZE: dict[str, str] = {
    "9:16": "portrait_16_9",
    "16:9": "landscape_16_9",
    "1:1": "square_hd",
    "4:5": "portrait_4_3",
    "3:4": "portrait_4_3",
    "4:3": "landscape_4_3",
}
_FAL_KF_TERMINAL_OK: frozenset[str] = frozenset({"COMPLETED", "SUCCEEDED"})
_FAL_KF_TERMINAL_FAIL: frozenset[str] = frozenset({"FAILED", "ERROR", "CANCELLED", "CANCELED"})


class FalVideoProvider(BaseVideoGenAdapter):
    """Fal.ai queue-based video & keyframe adapter using `Authorization: Key`."""

    _AUTH_SCHEME = "Key"
    _DEFAULT_BASE_URL = "https://api.fal.ai"

    def _queue_base(self) -> str:
        raw = str(self._config.extra.get("queue_base_url", "https://queue.fal.run")).rstrip("/")
        self._validate_base_url_allowlist(raw)
        return raw

    @staticmethod
    def _queue_app_base_path(model_id: str) -> str:
        """Return Fal queue base `{owner}/{app}` without model subpath for fallback URLs."""
        parts = [p for p in model_id.split("/") if p]
        return "/".join(parts[:2]) if len(parts) >= 2 else model_id

    def validate_request(
        self,
        req: VideoGenRequest,
        *,
        has_pending_keyframe: bool = False,
    ) -> None:
        super().validate_request(req, has_pending_keyframe=has_pending_keyframe)
        model_id, _billed_dur = self._validate_model_pricing_contract(req)
        low_mid = model_id.lower()
        if (
            not has_pending_keyframe
            and ("image-to-video" in low_mid or req.mode in {"i2v", "flf2v"})
        ):
            self._require_image_conditioning(req, model_id)

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /v1/models/pricing (0 cr); auth_verified=True only on key-enforced endpoint."""
        model_id = self._config.default_model
        return await self._run_l1_probe(
            primary_path="/v1/models/pricing",
            primary_params={"endpoint_id": model_id} if model_id else None,
        )

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
        has_pending_keyframe: bool = False,
    ) -> CostEstimate:
        self.validate_request(req, has_pending_keyframe=has_pending_keyframe)
        model_id, billed_dur = self._validate_model_pricing_contract(req)
        norm_req = (
            req if req.model_id == model_id else req.model_copy(update={"model_id": model_id})
        )
        fallback = self._estimate_from_rate_card(norm_req)
        if req.generate_audio:
            fallback = self._apply_extra_audio_pricing(fallback, model_id, billed_dur)
        if not live_estimate or not self.get_api_key() or self._outbound_blocked_in_test():
            return fallback

        try:
            resp = await self._request_control_plane(
                "GET",
                f"{self._base_url()}/v1/models/pricing",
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

        return self._parse_live_pricing_response(body, model_id, billed_dur, req, fallback)

    def _apply_extra_audio_pricing(
        self,
        fallback: CostEstimate,
        model_id: str,
        billed_dur: float,
    ) -> CostEstimate:
        fallback.details["generate_audio"] = True
        pricing = self._config.pricing.get(model_id)
        if pricing is not None and pricing.audio_usd_per_second is not None:
            return fallback
        audio_rates = self._config.extra.get("audio_usd_per_second")
        audio_mults = self._config.extra.get("audio_price_multipliers")
        if isinstance(audio_rates, dict) and model_id in audio_rates:
            aud_rate = self._parse_non_negative_decimal(audio_rates[model_id])
            if aud_rate is not None:
                fx = pricing.fx_buffer if pricing is not None else Decimal("1.0")
                flat = pricing.usd_flat if pricing is not None else Decimal("0")
                eff = ((flat + aud_rate * Decimal(str(billed_dur))) * fx).quantize(
                    Decimal("0.000001")
                )
                return fallback.model_copy(
                    update={
                        "estimated_usd": eff,
                        "estimated_credits": usd_to_canonical_credits(eff),
                        "details": {**fallback.details, "audio_usd_per_second": str(aud_rate)},
                    }
                )
        elif isinstance(audio_mults, dict) and model_id in audio_mults:
            mult = self._parse_non_negative_decimal(audio_mults[model_id])
            if mult is not None and mult >= Decimal("1"):
                eff = (fallback.estimated_usd * mult).quantize(Decimal("0.000001"))
                return fallback.model_copy(
                    update={
                        "estimated_usd": eff,
                        "estimated_credits": usd_to_canonical_credits(eff),
                        "details": {**fallback.details, "audio_price_multiplier": str(mult)},
                    }
                )
        return fallback

    def _parse_live_pricing_response(
        self,
        body: Any,
        model_id: str,
        billed_dur: float,
        req: VideoGenRequest,
        fallback: CostEstimate,
    ) -> CostEstimate:
        prices = body.get("prices") if isinstance(body, dict) else None
        if not isinstance(prices, list) or not prices:
            return fallback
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
                f"Live /v1/models/pricing returned non-USD currency '{currency}'; fell back to card"
            )
            return fallback

        unit_price_raw = matched_row.get("unit_price")
        live_warnings: list[str] = []
        if req.generate_audio:
            audio_price_key = next(
                (
                    k
                    for k in ("unit_price_with_audio", "audio_unit_price", "with_audio_unit_price")
                    if matched_row.get(k) is not None
                ),
                None,
            )
            if audio_price_key is not None:
                unit_price_raw = matched_row[audio_price_key]
            else:
                fallback.warnings.append(
                    "generate_audio=True requested; live Fal pricing row omits explicit "
                    "audio price; fell back to audio-inclusive rate card"
                )
                return fallback

        unit = str(matched_row.get("unit") or "").strip().lower()
        per_second_units = {"second", "seconds", "sec", "video_second", "video_seconds"}
        flat_units = {"video", "request", "generation", "job"}
        if unit not in per_second_units and unit not in flat_units:
            fallback.warnings.append(
                f"Live /v1/models/pricing returned unsupported unit '{unit}'; fell back to card"
            )
            return fallback

        unit_price = self._parse_non_negative_decimal(unit_price_raw)
        if unit_price is None:
            fallback.warnings.append(
                "Live /v1/models/pricing returned invalid unit_price; fell back to card"
            )
            return fallback
        try:
            raw_usd = (
                unit_price * Decimal(str(billed_dur)) if unit in per_second_units else unit_price
            )
            usd = raw_usd.quantize(Decimal("0.000001"))
            est_credits = usd_to_canonical_credits(usd)
        except (InvalidOperation, Overflow, OverflowError):
            fallback.warnings.append(
                "Live /v1/models/pricing returned unquantizable unit_price; fell back to card"
            )
            return fallback
        return CostEstimate(
            provider_id=self._config.id,
            model_id=model_id,
            billing_mode="paid_cloud",
            estimated_usd=usd,
            estimated_credits=est_credits,
            source="live_estimate_api",
            pricing_stale=is_pricing_stale(self._config.pricing_updated_at),
            warnings=live_warnings,
            details={
                "unit": unit,
                "unit_price": str(unit_price),
                "currency": currency,
                "generate_audio": req.generate_audio,
                "billed_duration_sec": billed_dur,
            },
        )

    async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
        """Validate Fal credentials, queue allowlist, and request BEFORE dispatch_started."""
        self._require_api_key()
        self.validate_request(req)
        self._queue_base()
        return self._prepare_local_image_conditioning(req)

    async def generate_keyframe(
        self,
        prompt: str,
        *,
        aspect_ratio: str = "9:16",
        width: int = 1080,
        height: int = 1920,
        seed: int | None = None,
        model_id: str | None = None,
        poll_interval_s: float = 0.5,
        max_poll_attempts: int = 60,
        resolver: Callable[[str], Iterable[str]] | None = None,
    ) -> dict[str, Any]:
        """Generate a keyframe image via FLUX Schnell ($0.003) for Keyframe->I2V arbitrage."""
        self._require_api_key()
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Keyframe prompt must be non-empty")
        if max_poll_attempts < 1:
            raise ValueError("max_poll_attempts must be >= 1")
        if poll_interval_s < 0:
            raise ValueError("poll_interval_s must be >= 0")
        kf_model = self._validate_url_path_model_id(
            model_id or str(self._config.extra.get("keyframe_model") or "fal-ai/flux/schnell")
        )
        image_size: Any = _FAL_ASPECT_TO_IMAGE_SIZE.get(
            aspect_ratio.strip(), {"width": int(width), "height": int(height)}
        )
        payload: dict[str, Any] = {
            "prompt": cleaned_prompt,
            "image_size": image_size,
            "num_images": 1,
        }
        if seed is not None:
            payload["seed"] = seed

        resp = await self._request_control_plane(
            "POST",
            f"{self._queue_base()}/{kf_model}",
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        body = self._ensure_submit_ok(resp, action="generate_keyframe")
        image_url = self._extract_keyframe_image_url(body)
        if image_url is None:
            status_url = str(body.get("status_url") or "").strip()
            response_url = str(body.get("response_url") or "").strip()
            req_id = str(body.get("request_id") or "").strip()
            if not status_url and req_id:
                app_base = self._queue_app_base_path(kf_model)
                status_url = f"{self._queue_base()}/{app_base}/requests/{req_id}/status"
            if status_url:
                self._validate_base_url_allowlist(status_url)
                if response_url:
                    self._validate_base_url_allowlist(response_url)
                for attempt in range(max_poll_attempts):
                    st_resp = await self._request_control_plane(
                        "GET", status_url, headers=self._auth_headers()
                    )
                    if st_resp.status_code not in {200, 202}:
                        raise RuntimeError(
                            f"Fal keyframe status poll failed with HTTP {st_resp.status_code}"
                        )
                    st_body = self._response_json_dict(st_resp)
                    raw_status = str(st_body.get("status") or "IN_QUEUE").strip().upper()
                    if raw_status in _FAL_KF_TERMINAL_OK:
                        if (
                            isinstance(st_body.get("response_url"), str)
                            and st_body["response_url"].strip()
                        ):
                            response_url = st_body["response_url"].strip()
                        image_url = self._extract_keyframe_image_url(st_body)
                        break
                    if raw_status in _FAL_KF_TERMINAL_FAIL:
                        err_detail = st_body.get("error") or st_body.get("detail") or raw_status
                        raise RuntimeError(
                            f"Fal generate_keyframe failed with status {raw_status}: "
                            f"{redact_secrets(str(err_detail))}"
                        )
                    if attempt + 1 >= max_poll_attempts:
                        raise TimeoutError(
                            f"Fal generate_keyframe timed out after {max_poll_attempts} "
                            f"poll attempts (last status: {raw_status})"
                        )
                    if poll_interval_s > 0:
                        interrupted = await interruptible_sleep(
                            poll_interval_s, shutdown_event=self._shutdown_event
                        )
                        if interrupted:
                            raise RuntimeError(
                                "Fal generate_keyframe cancelled due to server shutdown"
                            )
            if image_url is None and not response_url and req_id:
                app_base = self._queue_app_base_path(kf_model)
                response_url = f"{self._queue_base()}/{app_base}/requests/{req_id}"
            if image_url is None and response_url:
                self._validate_base_url_allowlist(response_url)
                res_resp = await self._request_control_plane(
                    "GET", response_url, headers=self._auth_headers()
                )
                if res_resp.status_code != 200:
                    raise RuntimeError(
                        f"Fal keyframe response fetch failed with HTTP {res_resp.status_code}"
                    )
                image_url = self._extract_keyframe_image_url(self._response_json_dict(res_resp))
        if not image_url:
            raise RuntimeError("Fal generate_keyframe response missing HTTPS image url")
        image_url = await self._validate_external_media_url(image_url, resolver=resolver)

        pricing = self._config.pricing.get(kf_model)
        if pricing is not None and pricing.usd_flat.is_finite() and pricing.usd_flat > 0:
            cost_usd = pricing.usd_flat
        else:
            parsed_kf_cost = self._parse_non_negative_decimal(
                self._config.extra.get("keyframe_cost_usd", "0.003")
            )
            cost_usd = parsed_kf_cost if parsed_kf_cost is not None else Decimal("0.003")

        return {
            "provider_id": self._config.id,
            "model_id": kf_model,
            "image_url": image_url,
            "cost_usd": cost_usd,
            "seed": seed,
        }

    @staticmethod
    def _extract_keyframe_image_url(body: dict[str, Any]) -> str | None:
        images = body.get("images")
        if isinstance(images, list) and images:
            first = images[0]
            if (
                isinstance(first, dict)
                and isinstance(first.get("url"), str)
                and first["url"].strip()
            ):
                return first["url"].strip()
            if isinstance(first, str) and first.strip():
                return first.strip()
        image_obj = body.get("image")
        if isinstance(image_obj, dict) and isinstance(image_obj.get("url"), str):
            cleaned = image_obj["url"].strip()
            return cleaned or None
        if isinstance(body.get("image_url"), str) and body["image_url"].strip():
            return body["image_url"].strip()
        return None

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Submit non-idempotent Fal queue POST with explicit generate_audio & clamped duration."""
        self._require_api_key()
        self.validate_request(req)
        model_id, billed_dur = self._validate_model_pricing_contract(req)
        queue_url = f"{self._queue_base()}/{model_id}"
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "duration": str(int(round(billed_dur))),
            "aspect_ratio": req.aspect_ratio,
        }
        if req.negative_prompt:
            payload["negative_prompt"] = req.negative_prompt
        if req.seed is not None:
            payload["seed"] = req.seed

        pricing = self._config.pricing.get(model_id)
        is_audio_capable = bool(
            (pricing is not None and pricing.supports_native_audio)
            or "kling-video/v2.6" in model_id.lower()
        )
        if is_audio_capable:
            # Always send explicit bool so audio-capable models never default to 2x audio-on billing
            payload["generate_audio"] = bool(req.generate_audio)
        elif req.generate_audio:
            payload["generate_audio"] = True

        self._apply_conditioning_to_payload(
            payload,
            req,
            image_key="image_url",
            last_frame_key="tail_image_url",
            video_key="video_url",
        )

        resp = await self._request_control_plane(
            "POST",
            queue_url,
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        body = self._ensure_submit_ok(resp)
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
        self._require_api_key()
        status_url = str(job.poll_cursor.get("status_url") or "").strip()
        response_url = str(job.poll_cursor.get("response_url") or "").strip()
        if not status_url:
            raise RuntimeError("Fal SubmittedJob poll_cursor missing status_url")

        resp = await self._request_control_plane(
            "GET", status_url, headers=self._auth_headers()
        )
        if resp.status_code not in {200, 202}:
            raise RuntimeError(f"Fal poll_job status check failed with HTTP {resp.status_code}")
        body = self._response_json_dict(resp)
        raw_status = str(body.get("status", "IN_QUEUE")).strip().upper()
        norm_status: PollStatus = _FAL_STATUS_MAP.get(raw_status, "running")
        if norm_status != "succeeded":
            return self._build_poll_result(
                job, status=norm_status, raw_status=raw_status, error=body.get("error")
            )

        dl_url: str | None = None
        if response_url:
            res_resp = await self._request_control_plane(
                "GET", response_url, headers=self._auth_headers()
            )
            if res_resp.status_code != 200:
                raise RuntimeError(
                    f"Fal response_url fetch failed with HTTP {res_resp.status_code}"
                )
            res_body = self._response_json_dict(res_resp)
            video_obj = res_body.get("video")
            if isinstance(video_obj, dict) and video_obj.get("url"):
                dl_url = str(video_obj["url"])
            elif res_body.get("video_url"):
                dl_url = str(res_body["video_url"])

        return self._build_poll_result(
            job, status="succeeded", raw_status=raw_status, download_url=dl_url
        )

    async def cancel_job(self, job: SubmittedJob) -> bool:
        cancel_url = str(job.poll_cursor.get("cancel_url") or "").strip()
        if not cancel_url or not self.get_api_key():
            return False
        return await self._cancel_via_url("PUT", cancel_url)
