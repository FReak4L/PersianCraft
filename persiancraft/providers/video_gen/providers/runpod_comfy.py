"""RunPod ComfyUI serverless Video-Gen adapter (L1 /health, batch guard, 15m retention)."""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from persiancraft.core.security import (
    SecurityViolationError,
    redact_secrets,
    sanitize_exception_message,
    ssrf_safe_fetch,
    validate_external_url,
)
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.cas import _jcs_canonicalize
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

RUNPOD_QUEUE_DEADLINE_S: int = 300
RUNPOD_MIN_EXECUTION_DEADLINE_S: int = 600
RUNPOD_MAX_EXECUTION_DEADLINE_S: int = 900
RUNPOD_POLL_CAP_S: float = 20.0
RUNPOD_MAX_CONDITIONING_IMAGE_BYTES: int = 5 * 1024 * 1024
RUNPOD_MAX_TOTAL_CONDITIONING_BYTES: int = 6 * 1024 * 1024
_HTTPS_ONLY_PORTS: frozenset[int] = frozenset({443})
_EXT_BY_IMAGE_MIME: dict[str, str] = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
}
_GLOBAL_BATCH_KEYS: frozenset[str] = frozenset(
    {"batch_size", "num_samples", "num_videos", "batch_count"}
)
_SCOPED_BATCH_KEYS: frozenset[str] = frozenset({"amount", "repeat", "count", "batch"})
_SCOPED_NODE_SUBSTRINGS: tuple[str, ...] = (
    "latent",
    "image",
    "video",
    "batch",
    "repeat",
    "img",
)
_SCOPED_MEDIA_INPUT_KEYS: frozenset[str] = frozenset({"samples", "images", "latent"})
_VIDEO_FILE_EXTS: tuple[str, ...] = (".mp4", ".webm", ".mkv", ".mov")


def _is_batch_guarded_class(class_type: str, inputs: Mapping[str, Any] | None = None) -> bool:
    low = class_type.strip().lower()
    if low.startswith("empty") or any(sub in low for sub in _SCOPED_NODE_SUBSTRINGS):
        return True
    if inputs is not None:
        return any(str(k).strip().lower() in _SCOPED_MEDIA_INPUT_KEYS for k in inputs)
    return False


def validate_comfyui_workflow_single_batch(workflow: Mapping[str, Any]) -> str:
    """Enforce literal integer 1 across global batch keys & media/repeat node batch keys.

    - Across ALL nodes: rejects non-literal-1 `batch_size`, `num_samples`, `num_videos`,
      `batch_count` (excluding `bool`, floats, strings, and `[node_id, idx]` graph links).
    - Across latent/image/video/batch/repeat node classes (including Wan/Hunyuan/LTXV/
      Kandinsky/RepeatImageBatch/RebatchImages) or nodes referencing `samples`/`images`/
      `latent`: ALSO rejects non-literal-1 `amount`, `repeat`, `count`, `batch`.
    Returns canonical SHA-256 workflow hash.
    """
    if not isinstance(workflow, Mapping) or not workflow:
        raise SecurityViolationError("ComfyUI workflow must be a non-empty JSON object")

    for node_id, node in workflow.items():
        if not isinstance(node, Mapping):
            continue
        class_type = str(node.get("class_type") or "")
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        scoped_node = _is_batch_guarded_class(class_type, inputs)
        for field_name, val in inputs.items():
            norm_key = str(field_name).strip().lower()
            is_guarded_key = norm_key in _GLOBAL_BATCH_KEYS or (
                scoped_node and norm_key in _SCOPED_BATCH_KEYS
            )
            if not is_guarded_key:
                continue
            if type(val) is not int or val != 1:
                raise SecurityViolationError(
                    f"ComfyUI node '{node_id}' ({class_type}) has {field_name}={val!r}; "
                    "only literal integer 1 is permitted"
                )

    try:
        canonical = _jcs_canonicalize(dict(workflow)).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise SecurityViolationError(f"ComfyUI workflow is not canonical JSON: {exc}") from exc
    return hashlib.sha256(canonical).hexdigest()


def compute_legacy_comfyui_workflow_hash_v1(workflow: Mapping[str, Any]) -> str:
    """Compute pre-JCS workflow SHA-256 (stdlib json.dumps, e.g. `7.0`) for v1 CAS lookup."""
    raw = json.dumps(
        dict(workflow),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _conditioning_signature(
    conditioning: list[ConditioningInput],
) -> tuple[tuple[str, str, str, float | None], ...]:
    """Stable signature binding prepared base64 images to exact request conditioning."""
    return tuple((c.role, c.ref, c.mime_type, c.weight) for c in conditioning)


@dataclass(frozen=True)
class _PreparedRunpodSubmission:
    """Call-owned base64 conditioning images fetched via ssrf_safe_fetch before dispatch."""

    owner: RunpodComfyVideoProvider
    conditioning_sig: tuple[tuple[str, str, str, float | None], ...]
    worker_images: tuple[dict[str, str], ...]


class RunpodComfyVideoProvider(BaseVideoGenAdapter):
    """RunPod serverless ComfyUI adapter with strict single-batch workflow guard & 15m TTL."""

    def __init__(
        self,
        *args: Any,
        resolver: Callable[[str], Iterable[str]] | None = None,
        image_transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ) -> None:
        self._allow_image_network_in_test = bool(kwargs.get("allow_network_in_test", False))
        super().__init__(*args, **kwargs)
        self._url_resolver = resolver
        self._image_transport = image_transport

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def effective_base_url(self) -> str | None:
        raw = self._config.base_url
        return raw.strip().rstrip("/") if isinstance(raw, str) and raw.strip() else None

    def _endpoint_base(self) -> str:
        raw = self.effective_base_url()
        if not raw:
            raise RuntimeError(
                "RunPod ComfyUI endpoint base_url is not configured "
                "(configure providers.runpod_comfy.base_url to "
                "https://api.runpod.ai/v2/<endpoint_id>)"
            )
        self._validate_base_url_allowlist(raw)
        return raw

    @staticmethod
    def _parse_execution_deadline_s(req: VideoGenRequest) -> int:
        if "execution_deadline_s" not in req.provider_params:
            return RUNPOD_MIN_EXECUTION_DEADLINE_S
        raw = req.provider_params["execution_deadline_s"]
        if raw is None or isinstance(raw, bool):
            raise ValueError("RunPod execution_deadline_s must be a positive integer")
        if isinstance(raw, int):
            parsed = raw
        elif isinstance(raw, str) and raw.strip().isdigit():
            parsed = int(raw.strip())
        else:
            raise ValueError(
                f"RunPod execution_deadline_s must be a positive integer (got {raw!r})"
            )
        if parsed <= 0:
            raise ValueError("RunPod execution_deadline_s must be > 0")
        return max(
            RUNPOD_MIN_EXECUTION_DEADLINE_S,
            min(RUNPOD_MAX_EXECUTION_DEADLINE_S, parsed),
        )

    def validate_request(
        self,
        req: VideoGenRequest,
        *,
        require_workflow: bool = False,
        resolver: Callable[[str], Iterable[str]] | None = None,
    ) -> None:
        super().validate_request(req)
        eff_resolver = resolver if resolver is not None else self._url_resolver
        workflow = req.provider_params.get("workflow")
        if workflow is None:
            if require_workflow:
                raise SecurityViolationError(
                    "RunPod ComfyUI submit_job requires a non-empty provider_params.workflow"
                )
        else:
            if not isinstance(workflow, Mapping):
                raise SecurityViolationError("provider_params.workflow must be a JSON object")
            validate_comfyui_workflow_single_batch(workflow)
        self._parse_execution_deadline_s(req)
        if req.mode == "v2v":
            source_videos = [c for c in req.conditioning if c.role == "source_video"]
            if not source_videos:
                raise ValueError("RunPod v2v requires a source_video HTTPS conditioning input")
        for cond in req.conditioning:
            validate_external_url(
                cond.ref,
                resolver=eff_resolver,
                allowed_ports=_HTTPS_ONLY_PORTS,
            )
        for media_key in ("source_video", "source_video_url", "image_url", "tail_image_url"):
            raw_val = req.provider_params.get(media_key)
            if isinstance(raw_val, str) and raw_val.strip():
                validate_external_url(
                    raw_val,
                    resolver=eff_resolver,
                    allowed_ports=_HTTPS_ONLY_PORTS,
                )

    async def _fetch_conditioning_images_b64(self, req: VideoGenRequest) -> list[dict[str, str]]:
        """Fetch HTTPS image conditioning via SSRF-pinned fetch and encode as base64 for worker."""
        worker_images: list[dict[str, str]] = []
        total_raw_bytes = 0
        for idx, cond in enumerate(req.conditioning):
            if cond.role not in {"first_frame", "reference_image", "last_frame"}:
                continue
            if (
                self._settings.env == "test"
                and self._image_transport is None
                and not self._allow_image_network_in_test
            ):
                raise RuntimeError(
                    "Outbound conditioning image fetch disabled in test mode for "
                    f"provider '{self._config.id}' (pass image_transport in tests)"
                )
            remaining_budget = RUNPOD_MAX_TOTAL_CONDITIONING_BYTES - total_raw_bytes
            if remaining_budget < 1:
                raise SecurityViolationError(
                    "RunPod conditioning images exceed total payload byte limit "
                    f"({RUNPOD_MAX_TOTAL_CONDITIONING_BYTES} bytes)"
                )
            per_image_cap = min(RUNPOD_MAX_CONDITIONING_IMAGE_BYTES, remaining_budget)
            resp = await ssrf_safe_fetch(
                cond.ref,
                method="GET",
                timeout=self._timeout_profile.submit_read_s,
                max_bytes=per_image_cap,
                resolver=self._url_resolver,
                transport=self._image_transport,
                allowed_ports=_HTTPS_ONLY_PORTS,
            )
            if int(resp["status_code"]) != 200:
                raise RuntimeError(
                    f"RunPod conditioning image fetch failed with HTTP {resp['status_code']} "
                    f"for '{redact_secrets(cond.ref)}'"
                )
            raw_bytes = resp["content"]
            if not isinstance(raw_bytes, (bytes, bytearray)) or not raw_bytes:
                raise RuntimeError(
                    f"RunPod conditioning image response was empty for '{redact_secrets(cond.ref)}'"
                )
            total_raw_bytes += len(raw_bytes)
            if total_raw_bytes > RUNPOD_MAX_TOTAL_CONDITIONING_BYTES:
                raise SecurityViolationError(
                    "RunPod conditioning images exceed total payload byte limit "
                    f"({RUNPOD_MAX_TOTAL_CONDITIONING_BYTES} bytes)"
                )
            ext = _EXT_BY_IMAGE_MIME.get(cond.mime_type.lower(), "png")
            b64_image = base64.b64encode(bytes(raw_bytes)).decode("ascii")
            worker_images.append({"name": f"{cond.role}_{idx}.{ext}", "image": b64_image})
        return worker_images

    async def prepare_submission(self, req: VideoGenRequest) -> VideoGenRequest:
        """Validate credentials, workflow, endpoint & fetch base64 images BEFORE dispatch."""
        if not self.get_api_key():
            raise RuntimeError("RunPod API key is not configured")
        self._endpoint_base()
        self.validate_request(req, require_workflow=True)
        worker_images = await self._fetch_conditioning_images_b64(req)
        prepared = req.model_copy(deep=True)
        prepared._prepared_context = _PreparedRunpodSubmission(
            owner=self,
            conditioning_sig=_conditioning_signature(req.conditioning),
            worker_images=tuple(worker_images),
        )
        return prepared

    async def probe_l1(self) -> ProbeResult:
        """L1 GET /health ONLY (0 cr; auth_verified=True on HTTP 200)."""
        t0 = time.monotonic()
        stale = is_pricing_stale(self._config.pricing_updated_at)
        warnings: list[str] = []
        if stale:
            warnings.append(
                f"pricing_updated_at ({self._config.pricing_updated_at}) is older than 30 days"
            )

        api_key = self.get_api_key()
        endpoint_url = self.effective_base_url()
        if not api_key or not endpoint_url or self._outbound_blocked_in_test():
            reason = (
                "Skipped live L1 probe (unconfigured endpoint base_url or API key or test guard)"
            )
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=bool(api_key and endpoint_url),
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=[*warnings, reason],
            )

        try:
            resp = await self._request_control_plane(
                "GET",
                f"{self._endpoint_base()}/health",
                headers=self._auth_headers(),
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
                error=f"RunPod authentication rejected on /health (HTTP {resp.status_code})",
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
                error=f"Unexpected HTTP {resp.status_code} from RunPod /health",
            )

        details: dict[str, Any] = {
            "retention_ttl_s": self._config.retention_ttl_s,
            "queue_deadline_s": RUNPOD_QUEUE_DEADLINE_S,
            "execution_deadline_s": RUNPOD_MIN_EXECUTION_DEADLINE_S,
            "poll_cap_s": RUNPOD_POLL_CAP_S,
        }
        try:
            body = resp.json()
            if isinstance(body, dict):
                if isinstance(body.get("workers"), dict):
                    details["workers"] = body["workers"]
                if isinstance(body.get("jobs"), dict):
                    details["jobs"] = body["jobs"]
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
            details=details,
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
        """Validate ComfyUI single-batch workflow, then submit non-idempotent POST /run."""
        if not self.get_api_key():
            raise RuntimeError("RunPod API key is not configured")
        endpoint_base = self._endpoint_base()
        self.validate_request(req, require_workflow=True)

        workflow = req.provider_params.get("workflow")
        assert isinstance(workflow, Mapping)
        workflow_hash = validate_comfyui_workflow_single_batch(workflow)

        exec_deadline_s = self._parse_execution_deadline_s(req)

        model_id = self._resolve_model_id(req)
        input_payload: dict[str, Any] = {
            "workflow": dict(workflow),
            "mode": req.mode,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "duration_sec": req.duration_sec,
            "width": req.width,
            "height": req.height,
            "fps": req.fps,
            "seed": req.seed,
        }
        if req.conditioning:
            input_payload["conditioning"] = [
                {
                    "role": c.role,
                    "ref": c.ref,
                    "mime_type": c.mime_type,
                    **({"weight": c.weight} if c.weight is not None else {}),
                }
                for c in req.conditioning
            ]
            first_frame_ref: str | None = None
            ref_image_ref: str | None = None
            for cond in req.conditioning:
                if cond.role == "source_video":
                    input_payload.setdefault("source_video_url", cond.ref)
                elif cond.role == "first_frame":
                    if first_frame_ref is None:
                        first_frame_ref = cond.ref
                elif cond.role == "reference_image":
                    if ref_image_ref is None:
                        ref_image_ref = cond.ref
                elif cond.role == "last_frame":
                    input_payload.setdefault("tail_image_url", cond.ref)
            prep_ctx = req._prepared_context
            current_sig = _conditioning_signature(req.conditioning)
            if (
                isinstance(prep_ctx, _PreparedRunpodSubmission)
                and prep_ctx.owner is self
                and prep_ctx.conditioning_sig == current_sig
            ):
                worker_images = [dict(img) for img in prep_ctx.worker_images]
            else:
                worker_images = await self._fetch_conditioning_images_b64(req)
            if first_frame_ref is not None:
                input_payload["image_url"] = first_frame_ref
            elif ref_image_ref is not None:
                input_payload["image_url"] = ref_image_ref
            if worker_images:
                input_payload["images"] = worker_images

        payload: dict[str, Any] = {
            "input": input_payload,
            "policy": {
                "executionTimeout": exec_deadline_s * 1000,
            },
        }
        resp = await self._request_control_plane(
            "POST",
            f"{endpoint_base}/run",
            headers=self._auth_headers(),
            json_body=payload,
            read_timeout_s=self._timeout_profile.submit_read_s,
            retry_idempotent=False,
        )
        if resp.status_code not in {200, 201, 202}:
            raise RuntimeError(
                f"RunPod submit_job failed with HTTP {resp.status_code}: "
                f"{redact_secrets(resp.text[:200])}"
            )
        body = resp.json()
        job_id = str(body.get("id") or "").strip()
        if not job_id:
            raise RuntimeError("RunPod submit_job response missing id")

        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=job_id,
            poll_cursor={
                "status_url": f"{endpoint_base}/status/{job_id}",
                "cancel_url": f"{endpoint_base}/cancel/{job_id}",
                "queue_deadline_s": RUNPOD_QUEUE_DEADLINE_S,
                "execution_deadline_s": exec_deadline_s,
                "poll_cap_s": RUNPOD_POLL_CAP_S,
                "workflow_hash": workflow_hash,
            },
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=model_id,
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        if not self.get_api_key():
            raise RuntimeError("RunPod API key is not configured")
        cursor_status = str(job.poll_cursor.get("status_url") or "").strip()
        status_url = cursor_status or f"{self._endpoint_base()}/status/{job.remote_job_id}"
        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"RunPod poll_job failed with HTTP {resp.status_code}")
        raw_body = resp.json()
        body: dict[str, Any] = raw_body if isinstance(raw_body, dict) else {}
        raw_status = str(body.get("status", "IN_QUEUE")).strip().upper()
        status_map: dict[str, PollStatus] = {
            "IN_QUEUE": "queued",
            "IN_PROGRESS": "running",
            "COMPLETED": "succeeded",
            "FAILED": "failed",
            "TIMED_OUT": "failed",
            "CANCELLED": "cancelled",
        }
        norm_status: PollStatus = status_map.get(raw_status, "running")

        dl_url: str | None = None
        parsed_images: list[dict[str, Any]] = []
        output = body.get("output")
        if isinstance(output, dict):
            if output.get("video_url"):
                dl_url = str(output["video_url"])
            elif isinstance(output.get("videos"), list) and output["videos"]:
                first = output["videos"][0]
                if isinstance(first, dict) and first.get("url"):
                    dl_url = str(first["url"])
                elif isinstance(first, str):
                    dl_url = first
            if isinstance(output.get("images"), list) and output["images"]:
                preferred_video_url: str | None = None
                fallback_url: str | None = None
                for item in output["images"]:
                    if isinstance(item, dict):
                        filename = str(item.get("filename") or "")
                        item_type = str(item.get("type") or "").strip().lower()
                        raw_data = item.get("data")
                        raw_url = item.get("url")
                        candidate_url: str | None = None
                        if isinstance(raw_url, str) and raw_url.strip():
                            candidate_url = raw_url.strip()
                        elif isinstance(raw_data, str) and (
                            (item_type == "s3_url" and raw_data.strip())
                            or raw_data.strip().lower().startswith("https://")
                        ):
                            candidate_url = raw_data.strip()
                        entry: dict[str, Any] = {
                            "filename": filename,
                            "type": item_type or ("s3_url" if candidate_url else "unknown"),
                        }
                        if candidate_url is not None:
                            entry["url"] = candidate_url
                            if filename.lower().endswith(_VIDEO_FILE_EXTS):
                                if preferred_video_url is None:
                                    preferred_video_url = candidate_url
                            elif fallback_url is None:
                                fallback_url = candidate_url
                        elif item_type == "base64" and isinstance(raw_data, str):
                            entry["data_len"] = len(raw_data)
                        parsed_images.append(entry)
                    elif (
                        isinstance(item, str)
                        and item.strip().lower().startswith("https://")
                        and fallback_url is None
                    ):
                        fallback_url = item.strip()
                if dl_url is None:
                    dl_url = preferred_video_url or fallback_url

        actual_usd: Decimal | None = None
        if body.get("executionTime") is not None:
            try:
                exec_sec = Decimal(str(body["executionTime"])) / Decimal("1000")
                gpu_rate = Decimal(str(self._config.extra.get("gpu_usd_per_sec", "0.0005")))
                if exec_sec.is_finite() and gpu_rate.is_finite() and exec_sec > 0 and gpu_rate > 0:
                    actual_usd = (exec_sec * gpu_rate).quantize(Decimal("0.000001"))
            except InvalidOperation:
                actual_usd = None

        raw_meta: dict[str, Any] = {"provider_status": raw_status}
        if parsed_images:
            raw_meta["output_images"] = parsed_images

        return PollResult(
            status=norm_status,
            remote_job_id=job.remote_job_id,
            progress_pct=100.0 if norm_status == "succeeded" else None,
            download_url=dl_url,
            download_url_expires_at=self._default_expiry_iso() if dl_url else None,
            actual_cost_usd=actual_usd,
            error=redact_secrets(str(body["error"])) if body.get("error") else None,
            raw_metadata=raw_meta,
        )

    async def cancel_job(self, job: SubmittedJob) -> bool:
        if not self.get_api_key():
            return False
        cursor_cancel = str(job.poll_cursor.get("cancel_url") or "").strip()
        if cursor_cancel:
            cancel_url = cursor_cancel
        else:
            endpoint_base = self.effective_base_url()
            if not endpoint_base:
                return False
            self._validate_base_url_allowlist(endpoint_base)
            cancel_url = f"{endpoint_base}/cancel/{job.remote_job_id}"
        resp = await self._request_control_plane(
            "POST",
            cancel_url,
            headers=self._auth_headers(),
            retry_idempotent=False,
        )
        return 200 <= resp.status_code < 300
