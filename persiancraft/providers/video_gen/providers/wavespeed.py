"""Wavespeed.ai Video-Gen adapter (L1 /api/v3/balance, non-idempotent POST, 24h retention)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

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


class WavespeedVideoProvider(BaseVideoGenAdapter):
    """Wavespeed.ai REST video adapter (zero auto-retry on POST submit, 24h retention)."""

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def effective_base_url(self) -> str | None:
        return (self._config.base_url or "https://api.wavespeed.ai").strip().rstrip("/")

    def _base_url(self) -> str:
        raw = self.effective_base_url() or "https://api.wavespeed.ai"
        self._validate_base_url_allowlist(raw)
        return raw

    def validate_request(self, req: VideoGenRequest) -> None:
        super().validate_request(req)
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        pricing = self._config.pricing.get(model_id)
        if pricing is not None and req.mode not in pricing.supported_modes:
            raise ValueError(
                f"Wavespeed model '{model_id}' does not support mode '{req.mode}' "
                f"(supported: {pricing.supported_modes})"
            )
        low_mid = model_id.lower()
        if "i2v" in low_mid or req.mode == "i2v":
            has_image = any(
                cond.role in {"first_frame", "reference_image"} for cond in req.conditioning
            )
            if not has_image:
                raise ValueError(
                    f"Wavespeed model '{model_id}' requires a first_frame or "
                    "reference_image conditioning input"
                )
        if "wan-2.2" in low_mid:
            rounded = int(round(req.duration_sec))
            if abs(req.duration_sec - rounded) > 1e-6 or rounded not in {5, 8}:
                raise ValueError(
                    f"Wavespeed model '{model_id}' accepts duration 5 or 8 seconds "
                    f"(got {req.duration_sec})"
                )

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /api/v3/balance (auth_verified=True on 200, else public catalog fallback)."""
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

        base = self._base_url()
        headers = self._auth_headers()
        try:
            bal_resp = await self._request_control_plane(
                "GET",
                f"{base}/api/v3/balance",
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

        if bal_resp.status_code == 200:
            balance_info: dict[str, Any] = {}
            try:
                body = bal_resp.json()
                if isinstance(body, dict):
                    data = body.get("data") if isinstance(body.get("data"), dict) else body
                    if data.get("balance") is not None:
                        balance_info["balance"] = str(data["balance"])
            except ValueError:
                pass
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
                details={**balance_info, "retention_ttl_s": self._config.retention_ttl_s},
            )

        if bal_resp.status_code in {401, 403}:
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
                    "Wavespeed authentication rejected on /api/v3/balance "
                    f"(HTTP {bal_resp.status_code})"
                ),
            )

        # Fallback to public catalog endpoint with auth_verified=False
        warnings.append(
            f"/api/v3/balance returned HTTP {bal_resp.status_code}; falling back to public catalog"
        )
        try:
            cat_resp = await self._request_control_plane(
                "GET",
                f"{base}/api/v3/models",
                headers=headers,
            )
            ok = cat_resp.status_code == 200
            err = None if ok else f"Catalog fallback returned HTTP {cat_resp.status_code}"
        except Exception as exc:
            ok = False
            err = sanitize_exception_message(exc)

        return ProbeResult(
            provider_id=self._config.id,
            level="L1",
            ok=ok,
            configured=True,
            auth_verified=False,
            credits_spent=0,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            pricing_stale=stale,
            warnings=warnings,
            error=err,
        )

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
    ) -> CostEstimate:
        _ = live_estimate
        self.validate_request(req)
        return self._estimate_from_rate_card(req)

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Strictly non-idempotent POST (ZERO auto-retry) returning prediction ID & cursor."""
        if not self.get_api_key():
            raise RuntimeError("Wavespeed API key is not configured")
        self.validate_request(req)
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        low_mid = model_id.lower()
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "duration": int(round(req.duration_sec)),
        }
        if "wan-2.2" in low_mid and "i2v" in low_mid:
            # WaveSpeed wan-2.2/i2v-720p infers output size from input image; omit "size"
            pass
        elif "wan-2.2" in low_mid and "t2v" in low_mid:
            payload["size"] = "1280*720" if req.width > req.height else "720*1280"
        else:
            payload["size"] = f"{req.width}*{req.height}"
        if req.negative_prompt:
            payload["negative_prompt"] = req.negative_prompt
        if req.seed is not None:
            payload["seed"] = req.seed
        first_frame_ref: str | None = None
        ref_image_ref: str | None = None
        for cond in req.conditioning:
            if cond.role == "first_frame" and first_frame_ref is None:
                first_frame_ref = cond.ref
            elif cond.role == "reference_image" and ref_image_ref is None:
                ref_image_ref = cond.ref
            elif cond.role == "last_frame" and "last_image" not in payload:
                payload["last_image"] = cond.ref
            elif cond.role == "source_video" and "video" not in payload:
                payload["video"] = cond.ref
        if first_frame_ref is not None:
            payload["image"] = first_frame_ref
        elif ref_image_ref is not None:
            payload["image"] = ref_image_ref

        resp = await self._request_control_plane(
            "POST",
            f"{self._base_url()}/api/v3/{model_id}",
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        if resp.status_code not in {200, 201, 202}:
            raise RuntimeError(
                f"Wavespeed submit_job failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        body = resp.json()
        raw_data = body.get("data") if isinstance(body, dict) else None
        data: dict[str, Any] = (
            raw_data
            if isinstance(raw_data, dict)
            else (body if isinstance(body, dict) else {})
        )
        pred_id = str(data.get("id") or "").strip()
        if not pred_id:
            raise RuntimeError("Wavespeed submit_job response missing prediction id")

        raw_urls = data.get("urls")
        urls: dict[str, Any] = raw_urls if isinstance(raw_urls, dict) else {}
        status_url = str(
            urls.get("get") or f"{self._base_url()}/api/v3/predictions/{pred_id}/result"
        )
        self._validate_base_url_allowlist(status_url)

        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=pred_id,
            poll_cursor={"status_url": status_url},
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=model_id,
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        if not self.get_api_key():
            raise RuntimeError("Wavespeed API key is not configured")
        status_url = str(
            job.poll_cursor.get("status_url")
            or f"{self._base_url()}/api/v3/predictions/{job.remote_job_id}/result"
        )
        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Wavespeed poll_job failed with HTTP {resp.status_code}")
        raw_body = resp.json()
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
        raw_data = body.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
        raw_status = str(data.get("status", "created")).strip().lower()
        status_map: dict[str, PollStatus] = {
            "created": "queued",
            "queued": "queued",
            "processing": "running",
            "running": "running",
            "completed": "succeeded",
            "succeeded": "succeeded",
            "failed": "failed",
            "timeout": "failed",
            "timed_out": "failed",
            "canceled": "cancelled",
            "cancelled": "cancelled",
            "deleted": "cancelled",
        }
        norm_status: PollStatus = status_map.get(raw_status, "running")
        outputs = data.get("outputs")
        dl_url: str | None = None
        if isinstance(outputs, list) and outputs:
            dl_url = self._extract_output_url(outputs[0])
        elif data.get("output") is not None:
            dl_url = self._extract_output_url(data["output"])

        actual_usd: Decimal | None = None
        if data.get("cost_usd") is not None:
            try:
                parsed_cost = Decimal(str(data["cost_usd"]))
                if parsed_cost.is_finite() and parsed_cost >= 0:
                    actual_usd = parsed_cost
            except InvalidOperation:
                actual_usd = None

        return PollResult(
            status=norm_status,
            remote_job_id=job.remote_job_id,
            progress_pct=100.0 if norm_status == "succeeded" else None,
            download_url=dl_url,
            download_url_expires_at=self._default_expiry_iso() if dl_url else None,
            actual_cost_usd=actual_usd,
            error=redact_secrets(str(data["error"])) if data.get("error") else None,
            raw_metadata={"provider_status": raw_status},
        )

    @staticmethod
    def _extract_output_url(item: Any) -> str | None:
        if isinstance(item, str) and item.strip():
            return item.strip()
        if isinstance(item, dict):
            for key in ("url", "video_url", "output_url"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None
