"""Wavespeed.ai Video-Gen adapter (Wan 2.2 ultra-fast, Wan 2.6 Flash audio-off, FLUX keyframes)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import httpx

from persiancraft.core.security import redact_secrets
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.models import (
    PollResult,
    PollStatus,
    ProbeResult,
    SubmittedJob,
    VideoGenRequest,
)
from persiancraft.providers.video_gen.resilience import interruptible_sleep

_WAVESPEED_STATUS_MAP: dict[str, PollStatus] = {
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
_WAVESPEED_KF_PENDING: frozenset[str] = frozenset(
    {"created", "processing", "queued", "in_progress", "pending", "running"}
)
_WAVESPEED_KF_FAILED: frozenset[str] = frozenset(
    {"failed", "error", "timeout", "timed_out", "canceled", "cancelled", "deleted"}
)
_WAVESPEED_KF_SUCCEEDED: frozenset[str] = frozenset({"completed", "succeeded"})


class WavespeedVideoProvider(BaseVideoGenAdapter):
    """Wavespeed.ai REST video adapter (zero auto-retry on POST submit, 24h retention)."""

    _AUTH_SCHEME = "Bearer"
    _DEFAULT_BASE_URL = "https://api.wavespeed.ai"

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
            and ("i2v" in low_mid or "image-to-video" in low_mid or req.mode == "i2v")
        ):
            self._require_image_conditioning(req, model_id)

    @staticmethod
    def _parse_balance_details(resp: httpx.Response) -> dict[str, Any]:
        try:
            body = resp.json()
        except ValueError:
            return {}
        if isinstance(body, dict):
            data = body.get("data") if isinstance(body.get("data"), dict) else body
            if data.get("balance") is not None:
                return {"balance": str(data["balance"])}
        return {}

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /api/v3/balance (auth_verified=True on 200, else public catalog fallback)."""
        return await self._run_l1_probe(
            primary_path="/api/v3/balance",
            fallback_path="/api/v3/models",
            parse_details=self._parse_balance_details,
        )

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
        """Generate a keyframe image via WaveSpeed FLUX Schnell ($0.003) for Keyframe->I2V."""
        _ = aspect_ratio
        self._require_api_key()
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            raise ValueError("Keyframe prompt must be non-empty")
        if max_poll_attempts < 1:
            raise ValueError("max_poll_attempts must be >= 1")
        if poll_interval_s < 0:
            raise ValueError("poll_interval_s must be >= 0")
        kf_model = self._validate_url_path_model_id(
            model_id
            or str(self._config.extra.get("keyframe_model") or "wavespeed-ai/flux-schnell")
        )
        payload: dict[str, Any] = {
            "prompt": cleaned_prompt,
            "size": "1280*720" if width > height else "720*1280",
            "output_format": "png",
        }
        if seed is not None:
            payload["seed"] = seed

        resp = await self._request_control_plane(
            "POST",
            f"{self._base_url()}/api/v3/{kf_model}",
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        body = self._ensure_submit_ok(resp, action="generate_keyframe")
        raw_data = body.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
        raw_post_status = str(data.get("status") or "").strip().lower()
        if raw_post_status in _WAVESPEED_KF_FAILED:
            err_detail = data.get("error") or raw_post_status
            raise RuntimeError(
                f"Wavespeed generate_keyframe failed with status {raw_post_status}: "
                f"{redact_secrets(str(err_detail))}"
            )
        candidate_post_url = self._extract_data_output_url(data)
        image_url: str | None = None
        if raw_post_status in _WAVESPEED_KF_SUCCEEDED or (
            candidate_post_url is not None and raw_post_status not in _WAVESPEED_KF_PENDING
        ):
            image_url = candidate_post_url
        if image_url is None:
            raw_urls = data.get("urls")
            urls: dict[str, Any] = raw_urls if isinstance(raw_urls, dict) else {}
            pred_id = str(data.get("id") or "").strip()
            status_url = str(
                urls.get("get")
                or (f"{self._base_url()}/api/v3/predictions/{pred_id}/result" if pred_id else "")
            ).strip()
            if status_url:
                self._validate_base_url_allowlist(status_url)
                for attempt in range(max_poll_attempts):
                    res_resp = await self._request_control_plane(
                        "GET", status_url, headers=self._auth_headers()
                    )
                    if res_resp.status_code != 200:
                        raise RuntimeError(
                            f"Wavespeed keyframe poll failed with HTTP {res_resp.status_code}"
                        )
                    res_body = self._response_json_dict(res_resp)
                    raw_res_data = res_body.get("data")
                    res_data: dict[str, Any] = (
                        raw_res_data if isinstance(raw_res_data, dict) else res_body
                    )
                    raw_status = str(res_data.get("status") or "").strip().lower()
                    if raw_status in _WAVESPEED_KF_FAILED:
                        err_detail = res_data.get("error") or raw_status
                        raise RuntimeError(
                            f"Wavespeed generate_keyframe failed with status {raw_status}: "
                            f"{redact_secrets(str(err_detail))}"
                        )
                    candidate_url = self._extract_data_output_url(res_data)
                    if raw_status in _WAVESPEED_KF_SUCCEEDED or (
                        candidate_url is not None and raw_status not in _WAVESPEED_KF_PENDING
                    ):
                        image_url = candidate_url
                        break
                    if raw_status in _WAVESPEED_KF_PENDING:
                        if attempt + 1 >= max_poll_attempts:
                            raise TimeoutError(
                                f"Wavespeed generate_keyframe timed out after {max_poll_attempts} "
                                f"poll attempts (last status: {raw_status})"
                            )
                        if poll_interval_s > 0:
                            interrupted = await interruptible_sleep(
                                poll_interval_s, shutdown_event=self._shutdown_event
                            )
                            if interrupted:
                                raise RuntimeError(
                                    "Wavespeed generate_keyframe cancelled due to server shutdown"
                                )
                        continue
                    break
        if not image_url:
            raise RuntimeError("Wavespeed generate_keyframe response missing HTTPS image url")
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

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Strictly non-idempotent POST (ZERO auto-retry) with explicit generate_audio=False."""
        self._require_api_key()
        self.validate_request(req)
        model_id, billed_dur = self._validate_model_pricing_contract(req)
        low_mid = model_id.lower()
        payload: dict[str, Any] = {
            "prompt": req.prompt,
            "duration": int(round(billed_dur)),
        }
        if ("wan-2.2" in low_mid and "i2v" in low_mid) or (
            "wan-2.6" in low_mid and ("i2v" in low_mid or "image-to-video" in low_mid)
        ):
            # I2V models infer dimensions from input image; omit "size"
            pass
        elif "wan-2.2" in low_mid and "t2v" in low_mid:
            payload["size"] = "1280*720" if req.width > req.height else "720*1280"
        else:
            payload["size"] = f"{req.width}*{req.height}"

        pricing = self._config.pricing.get(model_id)
        is_audio_capable = bool(
            (pricing is not None and pricing.supports_native_audio)
            or "wan-2.6" in low_mid
        )
        if is_audio_capable:
            # Always send explicit bool so audio-capable models never default to 2x audio-on billing
            payload["generate_audio"] = bool(req.generate_audio)
        elif req.generate_audio:
            payload["generate_audio"] = True

        if req.negative_prompt:
            payload["negative_prompt"] = req.negative_prompt
        if req.seed is not None:
            payload["seed"] = req.seed
        self._apply_conditioning_to_payload(
            payload,
            req,
            image_key="image",
            last_frame_key="last_image",
            video_key="video",
        )

        resp = await self._request_control_plane(
            "POST",
            f"{self._base_url()}/api/v3/{model_id}",
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        body = self._ensure_submit_ok(resp)
        raw_data = body.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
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
        self._require_api_key()
        status_url = str(
            job.poll_cursor.get("status_url")
            or f"{self._base_url()}/api/v3/predictions/{job.remote_job_id}/result"
        )
        resp = await self._request_control_plane(
            "GET", status_url, headers=self._auth_headers()
        )
        if resp.status_code != 200:
            raise RuntimeError(f"Wavespeed poll_job failed with HTTP {resp.status_code}")
        body = self._response_json_dict(resp)
        raw_data = body.get("data")
        data: dict[str, Any] = raw_data if isinstance(raw_data, dict) else body
        raw_status = str(data.get("status", "created")).strip().lower()
        norm_status: PollStatus = _WAVESPEED_STATUS_MAP.get(raw_status, "running")
        dl_url = self._extract_data_output_url(data)
        actual_usd = self._parse_non_negative_decimal(data.get("cost_usd"))
        return self._build_poll_result(
            job,
            status=norm_status,
            raw_status=raw_status,
            download_url=dl_url,
            actual_cost_usd=actual_usd,
            error=data.get("error"),
        )

    @classmethod
    def _extract_data_output_url(cls, data: dict[str, Any]) -> str | None:
        outputs = data.get("outputs")
        if isinstance(outputs, list) and outputs:
            return cls._extract_output_url(outputs[0])
        if data.get("output") is not None:
            return cls._extract_output_url(data["output"])
        return None

    @staticmethod
    def _extract_output_url(item: Any) -> str | None:
        if isinstance(item, str) and item.strip():
            return item.strip()
        if isinstance(item, dict):
            for key in ("url", "video_url", "output_url", "image_url"):
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None
