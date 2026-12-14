"""Higgsfield Video-Gen adapter (api.higgsfield.ai, Authorization: Key, HTTP 200 NSFW, 7d TTL)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlparse

from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.models import (
    PollResult,
    PollStatus,
    ProbeResult,
    SubmittedJob,
    VideoGenRequest,
)

_HIGGSFIELD_STATUS_MAP: dict[str, PollStatus] = {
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

    _AUTH_SCHEME = "Key"
    _DEFAULT_BASE_URL = "https://api.higgsfield.ai"

    def validate_request(
        self,
        req: VideoGenRequest,
        *,
        has_pending_keyframe: bool = False,
    ) -> None:
        super().validate_request(req, has_pending_keyframe=has_pending_keyframe)
        self._validate_model_pricing_contract(req)

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /v1/jobs?limit=1 (auth_verified=True on 200, else public catalog fallback)."""
        return await self._run_l1_probe(
            primary_path="/v1/jobs",
            primary_params={"limit": 1},
            fallback_path="/v1/models",
        )

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        self._require_api_key()
        self.validate_request(req)
        model_path, billed_dur = self._validate_model_pricing_contract(req)
        duration_val: int | float = (
            int(round(billed_dur))
            if abs(billed_dur - round(billed_dur)) <= 1e-6
            else billed_dur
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
        self._apply_conditioning_to_payload(
            payload,
            req,
            image_key="image_url",
            last_frame_key="last_image_url",
            video_key="video_url",
        )

        extra_headers: dict[str, str] = {}
        raw_idem = req.provider_params.get("idempotency_key")
        if isinstance(raw_idem, str):
            cleaned_idem = raw_idem.strip()
            if cleaned_idem and "\r" not in cleaned_idem and "\n" not in cleaned_idem:
                extra_headers["Idempotency-Key"] = cleaned_idem

        base = self._base_url()
        resp = await self._request_control_plane(
            "POST",
            f"{base}/{model_path}",
            headers=self._auth_headers(extra=extra_headers),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        body = self._ensure_submit_ok(resp)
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
        self._require_api_key()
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
        body = self._response_json_dict(resp)

        # Explicit HTTP 200 NSFW JSON detection (always unbilled -> actual_cost_usd=None)
        if _is_higgsfield_nsfw(body):
            return self._build_poll_result(
                job,
                status="nsfw_blocked",
                raw_status="nsfw",
                actual_cost_usd=None,
                error="Provider returned HTTP 200 with status='nsfw' moderation rejection",
            )

        raw_status = _extract_higgsfield_raw_status(body)
        norm_status: PollStatus = _HIGGSFIELD_STATUS_MAP.get(raw_status, "running")
        dl_url = _extract_higgsfield_video_url(body)
        actual_usd = self._parse_non_negative_decimal(body.get("actual_cost_usd"))
        return self._build_poll_result(
            job,
            status=norm_status,
            raw_status=raw_status,
            download_url=dl_url,
            actual_cost_usd=actual_usd,
            error=body.get("error"),
        )

    async def cancel_job(self, job: SubmittedJob) -> bool:
        """Cancel an in-flight Higgsfield job via allowlisted cancel_url."""
        if not self.get_api_key():
            return False
        cancel_url = str(
            job.poll_cursor.get("cancel_url")
            or f"{self._base_url()}/requests/{job.remote_job_id}/cancel"
        ).strip()
        return await self._cancel_via_url("POST", cancel_url)
