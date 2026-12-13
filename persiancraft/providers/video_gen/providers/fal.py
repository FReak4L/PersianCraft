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

    def _api_base(self) -> str:
        raw = (self._config.base_url or "https://api.fal.ai").rstrip("/")
        self._validate_base_url_allowlist(raw)
        return raw

    def _queue_base(self) -> str:
        raw = str(self._config.extra.get("queue_base_url", "https://queue.fal.run")).rstrip("/")
        self._validate_base_url_allowlist(raw)
        return raw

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

        # Public pricing alone does not prove key validity unless key-enforced endpoint returns 200
        auth_verified = False
        auth_path = str(self._config.extra.get("auth_probe_path", "/v1/models/requests"))
        try:
            auth_resp = await self._request_control_plane(
                "GET",
                f"{base}{auth_path}",
                headers=headers,
                params={"limit": 1},
                retry_idempotent=False,
            )
            if auth_resp.status_code == 200:
                auth_verified = True
            elif auth_resp.status_code in {401, 403}:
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
                    error=f"Fal key rejected on {auth_path} (HTTP {auth_resp.status_code})",
                )
            else:
                warnings.append(
                    f"Key-enforced probe {auth_path} returned HTTP {auth_resp.status_code}; "
                    "auth_verified=False"
                )
        except Exception as exc:
            warnings.append(f"Key-enforced check skipped: {sanitize_exception_message(exc)}")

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
            details={"retention_ttl_s": self._config.retention_ttl_s},
        )

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
    ) -> CostEstimate:
        fallback = self._estimate_from_rate_card(req)
        if not live_estimate or not self.get_api_key() or self._outbound_blocked_in_test():
            return fallback

        model_id = self._resolve_model_id(req)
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
        if isinstance(prices, list) and prices and isinstance(prices[0], dict):
            unit_price_raw = prices[0].get("unit_price")
            unit = str(prices[0].get("unit", "second")).lower()
            try:
                unit_price = Decimal(str(unit_price_raw))
            except InvalidOperation:
                return fallback
            if unit_price < 0:
                return fallback
            usd = (
                unit_price * Decimal(str(req.duration_sec))
                if "sec" in unit
                else unit_price
            ).quantize(Decimal("0.000001"))
            return CostEstimate(
                provider_id=self._config.id,
                model_id=model_id,
                billing_mode="paid_cloud",
                estimated_usd=usd,
                estimated_credits=usd_to_canonical_credits(usd),
                source="live_estimate_api",
                pricing_stale=is_pricing_stale(self._config.pricing_updated_at),
                details={"unit": unit, "unit_price": str(unit_price)},
            )
        return fallback

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Submit non-idempotent Fal queue POST and persist status_url/response_url in cursor."""
        if not self.get_api_key():
            raise RuntimeError("Fal API key is not configured")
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
        for cond in req.conditioning:
            if cond.role in {"first_frame", "reference_image"}:
                payload.setdefault("image_url", cond.ref)
            elif cond.role == "last_frame":
                payload["tail_image_url"] = cond.ref
            elif cond.role == "source_video":
                payload["video_url"] = cond.ref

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

        status_url = str(
            body.get("status_url") or f"{self._queue_base()}/{model_id}/requests/{req_id}/status"
        )
        response_url = str(
            body.get("response_url") or f"{self._queue_base()}/{model_id}/requests/{req_id}"
        )
        cancel_url = str(
            body.get("cancel_url") or f"{self._queue_base()}/{model_id}/requests/{req_id}/cancel"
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
        if resp.status_code != 200:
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
