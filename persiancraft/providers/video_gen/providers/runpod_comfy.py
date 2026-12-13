"""RunPod ComfyUI serverless Video-Gen adapter (L1 /health, batch guard, 15m retention)."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from persiancraft.core.security import (
    SecurityViolationError,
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

RUNPOD_QUEUE_DEADLINE_S: int = 300
RUNPOD_MIN_EXECUTION_DEADLINE_S: int = 600
RUNPOD_MAX_EXECUTION_DEADLINE_S: int = 900
RUNPOD_POLL_CAP_S: float = 20.0


def _is_batch_guarded_class(class_type: str) -> bool:
    low = class_type.strip().lower()
    return (
        "latent" in low
        or low.startswith("empty")
        or low == "repeatlatentbatch"
    )


def validate_comfyui_workflow_single_batch(workflow: Mapping[str, Any]) -> str:
    """Reject batch_size > 1, amount > 1, or graph-linked batch values across all guarded nodes.

    Covers ALL `*Latent*`, `Empty*`, and `RepeatLatentBatch` ComfyUI nodes to prevent
    silent multi-clip GPU spend multiplication. Returns canonical SHA-256 workflow hash.
    """
    if not isinstance(workflow, Mapping) or not workflow:
        raise SecurityViolationError("ComfyUI workflow must be a non-empty JSON object")

    for node_id, node in workflow.items():
        if not isinstance(node, Mapping):
            continue
        class_type = str(node.get("class_type") or "")
        if not _is_batch_guarded_class(class_type):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        for field_name in ("batch_size", "amount"):
            if field_name not in inputs:
                continue
            val = inputs[field_name]
            if isinstance(val, (list, tuple, dict, bool)):
                raise SecurityViolationError(
                    f"ComfyUI node '{node_id}' ({class_type}) has graph-linked or non-integer "
                    f"'{field_name}' value; only literal 1 is permitted"
                )
            if not isinstance(val, int) or val != 1:
                raise SecurityViolationError(
                    f"ComfyUI node '{node_id}' ({class_type}) has {field_name}={val!r}; "
                    "batch_size/amount > 1 or < 1 is forbidden"
                )

    canonical = json.dumps(
        dict(workflow),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class RunpodComfyVideoProvider(BaseVideoGenAdapter):
    """RunPod serverless ComfyUI adapter with strict single-batch workflow guard & 15m TTL."""

    def _auth_headers(self) -> dict[str, str]:
        api_key = self.get_api_key()
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _endpoint_base(self) -> str:
        raw = (self._config.base_url or "https://api.runpod.ai/v2/comfyui").rstrip("/")
        self._validate_base_url_allowlist(raw)
        return raw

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
        workflow = req.provider_params.get("workflow")
        if workflow is not None:
            if not isinstance(workflow, Mapping):
                raise SecurityViolationError("provider_params.workflow must be a JSON object")
            validate_comfyui_workflow_single_batch(workflow)
        return self._estimate_from_rate_card(req)

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        """Validate ComfyUI single-batch workflow, then submit non-idempotent POST /run."""
        if not self.get_api_key():
            raise RuntimeError("RunPod API key is not configured")

        workflow = req.provider_params.get("workflow")
        workflow_hash = ""
        if workflow is not None:
            if not isinstance(workflow, Mapping):
                raise SecurityViolationError("provider_params.workflow must be a JSON object")
            workflow_hash = validate_comfyui_workflow_single_batch(workflow)

        raw_exec_dl = int(
            req.provider_params.get("execution_deadline_s", RUNPOD_MIN_EXECUTION_DEADLINE_S)
        )
        exec_deadline_s = max(
            RUNPOD_MIN_EXECUTION_DEADLINE_S,
            min(RUNPOD_MAX_EXECUTION_DEADLINE_S, raw_exec_dl),
        )

        model_id = self._resolve_model_id(req)
        payload: dict[str, Any] = {
            "input": {
                "workflow": dict(workflow) if isinstance(workflow, Mapping) else {},
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt,
                "duration_sec": req.duration_sec,
                "width": req.width,
                "height": req.height,
                "fps": req.fps,
                "seed": req.seed,
            }
        }
        resp = await self._request_control_plane(
            "POST",
            f"{self._endpoint_base()}/run",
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
                "status_url": f"{self._endpoint_base()}/status/{job_id}",
                "cancel_url": f"{self._endpoint_base()}/cancel/{job_id}",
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
        status_url = str(
            job.poll_cursor.get("status_url")
            or f"{self._endpoint_base()}/status/{job.remote_job_id}"
        )
        resp = await self._request_control_plane(
            "GET",
            status_url,
            headers=self._auth_headers(),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"RunPod poll_job failed with HTTP {resp.status_code}")
        body = resp.json() if isinstance(resp.json(), dict) else {}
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

        actual_usd: Decimal | None = None
        if body.get("executionTime") is not None:
            try:
                exec_sec = Decimal(str(body["executionTime"])) / Decimal("1000")
                gpu_rate = Decimal(str(self._config.extra.get("gpu_usd_per_sec", "0.0005")))
                if exec_sec > 0 and gpu_rate > 0:
                    actual_usd = (exec_sec * gpu_rate).quantize(Decimal("0.000001"))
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
        cancel_url = str(
            job.poll_cursor.get("cancel_url")
            or f"{self._endpoint_base()}/cancel/{job.remote_job_id}"
        )
        if not self.get_api_key():
            return False
        resp = await self._request_control_plane(
            "POST",
            cancel_url,
            headers=self._auth_headers(),
            retry_idempotent=False,
        )
        return 200 <= resp.status_code < 300
