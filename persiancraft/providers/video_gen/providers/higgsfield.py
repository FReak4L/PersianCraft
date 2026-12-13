"""Higgsfield Video-Gen adapter (api.higgsfield.ai, Authorization: Key, HTTP 200 NSFW, 7d TTL)."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlparse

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


def _is_higgsfield_nsfw(body: dict[str, Any]) -> bool:
    """Detect Higgsfield HTTP 200 JSON NSFW moderation outcomes across top-level and nested jobs."""
    if str(body.get("status", "")).strip().lower() == "nsfw":
        return True
    jobs = body.get("jobs")
    if isinstance(jobs, list):
        for item in jobs:
            if isinstance(item, dict) and str(item.get("status", "")).strip().lower() == "nsfw":
                return True
    moderation = body.get("moderation")
    return bool(isinstance(moderation, dict) and moderation.get("nsfw") is True)


def _extract_higgsfield_video_url(obj: dict[str, Any]) -> str | None:
    """Extract video URL from Higgsfield Dec-2026 response shapes including nested jobs[]."""
    video_obj = obj.get("video")
    if isinstance(video_obj, dict):
        v_url = video_obj.get("url")
        if isinstance(v_url, str) and v_url.strip():
            return v_url.strip()
    payload = obj.get("payload")
    if isinstance(payload, dict):
        p_video = payload.get("video")
        if isinstance(p_video, dict):
            pv_url = p_video.get("url")
            if isinstance(pv_url, str) and pv_url.strip():
                return pv_url.strip()
        p_vurl = payload.get("video_url")
        if isinstance(p_vurl, str) and p_vurl.strip():
            return p_vurl.strip()
    results = obj.get("results")
    if isinstance(results, dict):
        raw_obj = results.get("raw")
        if isinstance(raw_obj, dict):
            r_url = raw_obj.get("url")
            if isinstance(r_url, str) and r_url.strip():
                return r_url.strip()
    top_vurl = obj.get("video_url")
    if isinstance(top_vurl, str) and top_vurl.strip():
        return top_vurl.strip()
    jobs = obj.get("jobs")
    if isinstance(jobs, list):
        for item in jobs:
            if isinstance(item, dict):
                nested = _extract_higgsfield_video_url(item)
                if nested:
                    return nested
    return None


def _extract_higgsfield_raw_status(body: dict[str, Any]) -> str:
    """Extract normalized lowercase raw status from top-level or nested jobs[]."""
    top = body.get("status")
    if isinstance(top, str) and top.strip():
        return top.strip().lower()
    jobs = body.get("jobs")
    if isinstance(jobs, list) and jobs:
        statuses: list[str] = []
        for item in jobs:
            if isinstance(item, dict):
                raw_child = item.get("status")
                child_status = str(raw_child).strip().lower() if raw_child is not None else ""
                statuses.append(child_status or "running")
            else:
                statuses.append("running")
        if any(s in {"failed", "error"} for s in statuses):
            return "failed"
        if any(s in {"canceled", "cancelled"} for s in statuses):
            return "canceled"
        if all(s in {"completed", "succeeded"} for s in statuses):
            return "completed"
        return next((s for s in statuses if s not in {"completed", "succeeded"}), "running")
    return "queued"


class HiggsfieldVideoProvider(BaseVideoGenAdapter):
    """Higgsfield cloud video-gen adapter using `Authorization: Key` & `api.higgsfield.ai`."""

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Key {api_key}"
        return headers

    def effective_base_url(self) -> str | None:
        return (self._config.base_url or "https://api.higgsfield.ai").strip().rstrip("/")

    def _base_url(self) -> str:
        raw = self.effective_base_url() or "https://api.higgsfield.ai"
        self._validate_base_url_allowlist(raw)
        return raw

    def validate_request(self, req: VideoGenRequest) -> None:
        super().validate_request(req)
        model_id = self._validate_url_path_model_id(self._resolve_model_id(req))
        pricing = self._config.pricing.get(model_id)
        if pricing is not None and req.mode not in pricing.supported_modes:
            raise ValueError(
                f"Higgsfield model '{model_id}' does not support mode '{req.mode}' "
                f"(supported: {pricing.supported_modes})"
            )

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /v1/jobs?limit=1 (auth_verified=True on 200, else public catalog fallback)."""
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
            jobs_resp = await self._request_control_plane(
                "GET",
                f"{base}/v1/jobs",
                headers=headers,
                params={"limit": 1},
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

        if jobs_resp.status_code == 200:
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

        if jobs_resp.status_code in {401, 403}:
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
                error=f"Higgsfield auth rejected on /v1/jobs (HTTP {jobs_resp.status_code})",
            )

        warnings.append(
            f"/v1/jobs?limit=1 returned HTTP {jobs_resp.status_code}; "
            "falling back to public catalog"
        )
        try:
            cat_resp = await self._request_control_plane(
                "GET",
                f"{base}/v1/models",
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
        if not self.get_api_key():
            raise RuntimeError("Higgsfield API key is not configured")
        self.validate_request(req)
        model_path = self._validate_url_path_model_id(self._resolve_model_id(req))
        duration_val: int | float = (
            int(round(req.duration_sec))
            if abs(req.duration_sec - round(req.duration_sec)) <= 1e-6
            else req.duration_sec
        )
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "mode": req.mode,
            "duration": duration_val,
            "aspect_ratio": req.aspect_ratio,
        }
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
            elif cond.role == "last_frame" and "last_image_url" not in payload:
                payload["last_image_url"] = cond.ref
            elif cond.role == "source_video" and "video_url" not in payload:
                payload["video_url"] = cond.ref
        if first_frame_ref is not None:
            payload["image_url"] = first_frame_ref
        elif ref_image_ref is not None:
            payload["image_url"] = ref_image_ref

        headers = self._auth_headers()
        raw_idem = req.provider_params.get("idempotency_key")
        if isinstance(raw_idem, str):
            cleaned_idem = raw_idem.strip()
            if cleaned_idem and "\r" not in cleaned_idem and "\n" not in cleaned_idem:
                headers["Idempotency-Key"] = cleaned_idem

        base = self._base_url()
        resp = await self._request_control_plane(
            "POST",
            f"{base}/{model_path}",
            headers=headers,
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        if resp.status_code not in {200, 201, 202}:
            raise RuntimeError(
                f"Higgsfield submit_job failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        raw_body = resp.json()
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
        job_id = str(
            body.get("request_id") or body.get("id") or body.get("job_set_id") or ""
        ).strip()
        if not job_id:
            raise RuntimeError("Higgsfield submit_job response missing job id")

        status_url = str(body.get("status_url") or f"{base}/requests/{job_id}/status").strip()
        cancel_url = str(body.get("cancel_url") or f"{base}/requests/{job_id}/cancel").strip()
        self._validate_base_url_allowlist(status_url)
        self._validate_base_url_allowlist(cancel_url)

        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=job_id,
            poll_cursor={"status_url": status_url, "cancel_url": cancel_url},
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=model_path,
        )

    def _is_scoped_legacy_poll_url(self, status_url: str, remote_job_id: str) -> bool:
        """Allow pre-cutover `https://platform.higgsfield.ai/v1/jobs/{id}` cursors on poll only."""
        allowlist = {h.lower().rstrip(".") for h in self._config.base_url_allowlist if h.strip()}
        if "api.higgsfield.ai" not in allowlist:
            return False
        rid = remote_job_id.strip()
        if (
            not rid
            or "/" in rid
            or "\\" in rid
            or ".." in rid
            or any(c in rid for c in ("?", "#", "%", "\x00"))
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 0x7F for ch in rid)
        ):
            return False
        parsed = urlparse(status_url)
        try:
            port = parsed.port
        except ValueError:
            return False
        host = (parsed.hostname or "").lower().rstrip(".")
        return (
            parsed.scheme.lower() == "https"
            and parsed.username is None
            and parsed.password is None
            and "%" not in (parsed.netloc or "")
            and port in {None, 443}
            and host == "platform.higgsfield.ai"
            and parsed.path == f"/v1/jobs/{rid}"
            and not parsed.query
            and not parsed.fragment
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        """Poll Higgsfield job and explicitly inspect HTTP 200 JSON for `status == 'nsfw'`."""
        if not self.get_api_key():
            raise RuntimeError("Higgsfield API key is not configured")
        cursor_url = str(job.poll_cursor.get("status_url") or "").strip()
        status_url = cursor_url or f"{self._base_url()}/requests/{job.remote_job_id}/status"
        extra_hosts = (
            ("platform.higgsfield.ai",)
            if cursor_url and self._is_scoped_legacy_poll_url(cursor_url, job.remote_job_id)
            else ()
        )
        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
            extra_allowed_hosts=extra_hosts,
        )
        if resp.status_code not in {200, 202}:
            raise RuntimeError(f"Higgsfield poll_job failed with HTTP {resp.status_code}")
        raw_body = resp.json()
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}

        # Explicit HTTP 200 NSFW JSON detection (always unbilled -> actual_cost_usd=None)
        if _is_higgsfield_nsfw(body):
            return PollResult(
                status="nsfw_blocked",
                remote_job_id=job.remote_job_id,
                actual_cost_usd=None,
                error="Provider returned HTTP 200 with status='nsfw' moderation rejection",
                raw_metadata={"provider_status": "nsfw"},
            )

        raw_status = _extract_higgsfield_raw_status(body)
        status_map: dict[str, PollStatus] = {
            "queued": "queued",
            "in_queue": "queued",
            "pending": "queued",
            "in_progress": "running",
            "running": "running",
            "processing": "running",
            "completed": "succeeded",
            "succeeded": "succeeded",
            "failed": "failed",
            "error": "failed",
            "canceled": "cancelled",
            "cancelled": "cancelled",
        }
        norm_status: PollStatus = status_map.get(raw_status, "running")

        dl_url = _extract_higgsfield_video_url(body)

        actual_usd: Decimal | None = None
        if body.get("actual_cost_usd") is not None:
            try:
                parsed_cost = Decimal(str(body["actual_cost_usd"]))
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
            error=redact_secrets(str(body["error"])) if body.get("error") else None,
            raw_metadata={"provider_status": raw_status},
        )

    async def cancel_job(self, job: SubmittedJob) -> bool:
        """Cancel an in-flight Higgsfield job via allowlisted cancel_url."""
        if not self.get_api_key():
            return False
        cancel_url = str(
            job.poll_cursor.get("cancel_url")
            or f"{self._base_url()}/requests/{job.remote_job_id}/cancel"
        ).strip()
        self._validate_base_url_allowlist(cancel_url)
        resp = await self._request_control_plane(
            "POST",
            cancel_url,
            headers=self._auth_headers(),
            retry_idempotent=False,
        )
        return 200 <= resp.status_code < 300
