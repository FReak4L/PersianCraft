"""Zero-cost local offline Blender 3D plate provider adapter."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import shutil
import signal
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from persiancraft.core.security import redact_secrets
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.models import (
    CostEstimate,
    PollResult,
    ProbeResult,
    SubmittedJob,
    VideoGenRequest,
    is_pricing_stale,
)


class BlenderLocalVideoProvider(BaseVideoGenAdapter):
    """Offline headless Blender 3D renderer ($0, bypasses CreditLedger & kill-switch)."""

    def _resolve_blender_bin(self) -> str | None:
        configured_bin = self._config.extra.get("blender_bin")
        if isinstance(configured_bin, str) and configured_bin.strip():
            found = shutil.which(configured_bin.strip())
            if found:
                return found
            candidate = Path(configured_bin.strip())
            if candidate.is_file():
                return str(candidate.resolve())
        return shutil.which("blender")

    async def probe_l1(self) -> ProbeResult:
        """Zero-credit local L1 probe running `blender --version` with a 5s timeout."""
        t0 = time.monotonic()
        stale = is_pricing_stale(self._config.pricing_updated_at)
        blender_bin = self._resolve_blender_bin()
        if not blender_bin:
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=False,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                warnings=["blender binary not found in PATH"],
                error="blender_not_installed",
            )

        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                blender_bin,
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except TimeoutError:
            if proc is not None and proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                with contextlib.suppress(TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=True,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                error="blender --version timed out after 5s",
            )
        except OSError as exc:
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=False,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                error=redact_secrets(str(exc)),
            )

        version_line = (
            stdout_b.decode("utf-8", errors="replace").strip().splitlines()[:1] or [""]
        )[0]
        if proc.returncode != 0:
            err = stderr_b.decode("utf-8", errors="replace").strip()[:200]
            return ProbeResult(
                provider_id=self._config.id,
                level="L1",
                ok=False,
                configured=True,
                auth_verified=False,
                credits_spent=0,
                latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
                pricing_stale=stale,
                error=redact_secrets(err or f"blender exited with code {proc.returncode}"),
            )

        return ProbeResult(
            provider_id=self._config.id,
            level="L1",
            ok=True,
            configured=True,
            auth_verified=True,
            credits_spent=0,
            latency_ms=round((time.monotonic() - t0) * 1000.0, 3),
            pricing_stale=stale,
            details={
                "blender_bin": blender_bin,
                "version": version_line,
                "billing_mode": "free_local",
                "retention_ttl_s": None,
            },
        )

    async def estimate_l2(
        self,
        req: VideoGenRequest,
        *,
        live_estimate: bool = False,
    ) -> CostEstimate:
        _ = live_estimate
        return CostEstimate(
            provider_id=self._config.id,
            model_id=self._resolve_model_id(req),
            billing_mode="free_local",
            estimated_usd=Decimal("0"),
            estimated_credits=0,
            source="local_zero",
            pricing_stale=is_pricing_stale(self._config.pricing_updated_at),
            details={"retention_ttl_s": None, "duration_sec": req.duration_sec},
        )

    async def submit_job(self, req: VideoGenRequest) -> SubmittedJob:
        digest = hashlib.sha256(
            f"{req.prompt}|{req.mode}|{req.duration_sec}|{req.width}x{req.height}@{req.fps}".encode()
        ).hexdigest()[:16]
        plate_path = req.provider_params.get("plate_path")
        cursor: dict[str, object] = {}
        if isinstance(plate_path, str) and plate_path.strip():
            cursor["plate_path"] = plate_path.strip()
        return SubmittedJob(
            provider_id=self._config.id,
            remote_job_id=f"blender_local:{digest}",
            poll_cursor=cursor,
            submitted_at=datetime.now(UTC).isoformat(),
            model_id=self._resolve_model_id(req),
        )

    async def poll_job(self, job: SubmittedJob) -> PollResult:
        raw_plate = job.poll_cursor.get("plate_path")
        if isinstance(raw_plate, str) and raw_plate.strip() and Path(raw_plate).is_file():
            return PollResult(
                status="succeeded",
                remote_job_id=job.remote_job_id,
                progress_pct=100.0,
                actual_cost_usd=Decimal("0"),
                raw_metadata={"local_plate_path": raw_plate},
            )
        return PollResult(
            status="queued",
            remote_job_id=job.remote_job_id,
            progress_pct=0.0,
            actual_cost_usd=Decimal("0"),
            raw_metadata={"note": "Awaiting offline Blender cutaway plate render"},
        )
