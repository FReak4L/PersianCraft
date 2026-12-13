"""Higgsfield Video-Gen adapter (L1 /v1/jobs?limit=1, HTTP 200 NSFW detection, 7d retention)."""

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


class HiggsfieldVideoProvider(BaseVideoGenAdapter):
    """Higgsfield cloud video-gen adapter with HTTP 200 NSFW payload inspection & 7d retention."""

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["x-higgsfield-key"] = api_key
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def effective_base_url(self) -> str | None:
        return (self._config.base_url or "https://platform.higgsfield.ai").strip().rstrip("/")

    def _base_url(self) -> str:
        raw = self.effective_base_url() or "https://platform.higgsfield.ai"
        self._validate_base_url_allowlist(raw)
        return raw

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
        return self._estimate_from_rate_card(req)

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        if not self.get_api_key():
            raise RuntimeError("Higgsfield API key is not configured")
        model_id = self._resolve_model_id(req)
        payload: dict[str, Any] = {
            "model": model_id,
            "mode": req.mode,
            "prompt": req.prompt,
            "duration_sec": req.duration_sec,
            "aspect_ratio": req.aspect_ratio,
        }
        if req.negative_prompt:
            payload["negative_prompt"] = req.negative_prompt
        if req.seed is not None:
            payload["seed"] = req.seed
        for cond in req.conditioning:
            if cond.role in {"first_frame", "reference_image"}:
                payload.setdefault("input_image_url", cond.ref)
            elif cond.role == "source_video":
                payload["input_video_url"] = cond.ref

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
                f"Higgsfield submit_job failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        body = resp.json()
        job_id = str(body.get("id") or body.get("job_set_id") or "").strip()
        if not job_id:
            raise RuntimeError("Higgsfield submit_job response missing job id")
        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=job_id,
            poll_cursor={"status_url": f"{self._base_url()}/v1/jobs/{job_id}"},
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=model_id,
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        """Poll Higgsfield job and explicitly inspect HTTP 200 JSON for `status == 'nsfw'`."""
        if not self.get_api_key():
            raise RuntimeError("Higgsfield API key is not configured")
        status_url = str(
            job.poll_cursor.get("status_url") or f"{self._base_url()}/v1/jobs/{job.remote_job_id}"
        )
        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Higgsfield poll_job failed with HTTP {resp.status_code}")
        body = resp.json() if isinstance(resp.json(), dict) else {}

        # Explicit HTTP 200 NSFW JSON detection
        if _is_higgsfield_nsfw(body):
            return PollResult(
                status="nsfw_blocked",
                remote_job_id=job.remote_job_id,
                error="Provider returned HTTP 200 with status='nsfw' moderation rejection",
                raw_metadata={"provider_status": "nsfw"},
            )

        raw_status = str(body.get("status", "queued")).strip().lower()
        status_map: dict[str, PollStatus] = {
            "queued": "queued",
            "pending": "queued",
            "in_progress": "running",
            "running": "running",
            "completed": "succeeded",
            "succeeded": "succeeded",
            "failed": "failed",
            "cancelled": "cancelled",
        }
        norm_status: PollStatus = status_map.get(raw_status, "running")

        dl_url: str | None = None
        results = body.get("results")
        if isinstance(results, dict):
            raw_obj = results.get("raw")
            if isinstance(raw_obj, dict) and raw_obj.get("url"):
                dl_url = str(raw_obj["url"])
        if not dl_url and body.get("video_url"):
            dl_url = str(body["video_url"])

        actual_usd: Decimal | None = None
        if body.get("actual_cost_usd") is not None:
            try:
                actual_usd = Decimal(str(body["actual_cost_usd"]))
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
