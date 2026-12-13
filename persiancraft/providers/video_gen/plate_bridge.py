"""External pre-pipeline plate materializer bridging shot_manifest.json -> Rec. 709 silent plates.

Runs strictly in the offline render worker / CLI context (NEVER imported by FastAPI API routes):
- Validates `shot_manifest.json` via `persiancraft.providers.render.plate_mux`.
- Applies hybrid cost routing (`max_ai_beats_per_project: 3`, CAS hits `$0`, rest `blender_local`).
- Enforces atomic WAI `CreditLedger` + heartbeat polling + `download_video_with_expiry_retry` +
  YouTube synthetic-media disclosure persistence for every `paid_cloud` AI clip.
- Normalizes clips to Rec. 709 silent MP4 (`normalize_video_plate`), writes canonical
  `<shot_id>_anchors.json` (`write_anchors_envelope`), and runs calibrated silent-plate QA
  (`run_silent_plate_qa`) with tamper-evident receipts.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import os
import shutil
import time
import uuid
from collections.abc import Callable, Coroutine, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx

from persiancraft.core.container import StudioContainer
from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.core.security import SecurityViolationError
from persiancraft.pipeline.media_qa import (
    rebind_receipt_artifact,
    run_silent_plate_qa,
    write_receipt,
)
from persiancraft.providers.render.plate_mux import (
    normalize_video_plate,
    validate_shot_manifest,
    write_anchors_envelope,
)
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.cas import (
    compute_conditioning_digests,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import (
    VideoProvidersCatalog,
    load_video_providers_catalog,
)
from persiancraft.providers.video_gen.guard import download_video_with_expiry_retry
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    PollResult,
    SubmittedJob,
    VideoGenMode,
    VideoGenRequest,
)
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    validate_comfyui_workflow_single_batch,
)
from persiancraft.providers.video_gen.resilience import (
    VideoGenBulkheads,
    decorrelated_jitter_sleep,
    interruptible_sleep,
)
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    _resolve_config_model_id,
    route_manifest_beats,
)

HEARTBEAT_INTERVAL_S: float = 60.0
DEFAULT_POLL_TIMEOUT_S: float = 900.0
_RETAINED_CLEANUP_TASKS: set[asyncio.Task[Any]] = set()
_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None


def _spawn_retained_cleanup(coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    """Keep a cleanup task strongly referenced until completion across caller cancellations."""
    task = asyncio.create_task(coro)
    _RETAINED_CLEANUP_TASKS.add(task)
    task.add_done_callback(_RETAINED_CLEANUP_TASKS.discard)
    return task


async def _cleanup_cancelled_reservation(
    reserve_fut: asyncio.Future[str],
    container: StudioContainer,
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Await a pending reservation future and release the row if it completed before dispatch."""
    done_res_id: str | None = None
    with contextlib.suppress(Exception):
        done_res_id = reserve_fut.result() if reserve_fut.done() else await reserve_fut
    if done_res_id:
        with contextlib.suppress(Exception):
            try:
                await loop.run_in_executor(
                    container.videogen_db_executor,
                    functools.partial(container.ledger.release, done_res_id),
                )
            except RuntimeError:
                # Fallback if container.aclose() already shut down the DB executor.
                container.ledger.release(done_res_id)


async def _reconcile_pending_commit(
    commit_fut: asyncio.Future[None],
    *,
    container: StudioContainer,
    loop: asyncio.AbstractEventLoop,
    reservation_id: str,
    err_reason: str,
    remote_job_id: str | None,
    reported_credits: int | None,
) -> None:
    """Await in-flight ledger.commit() worker before deciding whether to mark UNKNOWN_OUTCOME."""
    commit_succeeded = False
    try:
        await commit_fut
        commit_succeeded = True
    except Exception:
        commit_succeeded = False
    if commit_succeeded:
        return

    def _mark_if_not_committed() -> None:
        row = container.ledger.get_reservation(reservation_id)
        if row is not None and row.get("status") == "COMMITTED":
            return
        container.ledger.mark_unknown_outcome(
            reservation_id,
            reason=err_reason,
            remote_job_id=remote_job_id,
            reported_credits=reported_credits,
        )

    with contextlib.suppress(Exception):
        await loop.run_in_executor(container.videogen_db_executor, _mark_if_not_committed)


async def _cleanup_staged_after_futures(
    futs: list[asyncio.Future[Any]],
    paths: tuple[Path, ...],
) -> None:
    """Wait for cancelled worker threads to finish writing before deleting staged outputs."""
    for fut in futs:
        with contextlib.suppress(BaseException):
            await fut
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _publish_artifact_bundle(
    pairs: list[tuple[Path, Path]],
    *,
    lock_path: Path,
) -> None:
    """Atomically swap staged artifacts with backup/rollback and cross-process flock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            backups: list[tuple[Path, Path | None]] = []
            replaced: list[tuple[Path, Path | None]] = []
            keep_backups: set[Path] = set()
            token = uuid.uuid4().hex
            try:
                for _src, dest in pairs:
                    if dest.exists():
                        bak = dest.parent / f".{dest.name}.{token}.bak"
                        try:
                            os.link(dest, bak)
                        except OSError:
                            shutil.copy2(dest, bak)
                        backups.append((dest, bak))
                    else:
                        backups.append((dest, None))
                for (src, dest), (_b_dest, bak) in zip(pairs, backups, strict=True):
                    os.replace(src, dest)
                    replaced.append((dest, bak))
            except BaseException:
                for dest, bak in reversed(replaced):
                    try:
                        if bak is not None and bak.exists():
                            os.replace(bak, dest)
                        elif bak is None:
                            dest.unlink(missing_ok=True)
                    except OSError:
                        if bak is not None:
                            keep_backups.add(bak)
                raise
            finally:
                for _dest, bak in backups:
                    if bak is not None and bak not in keep_backups:
                        with contextlib.suppress(OSError):
                            bak.unlink(missing_ok=True)
        finally:
            if _fcntl is not None:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)


@dataclass(frozen=True)
class PlateBridgeOptions:
    """Configuration for external pre-pipeline plate materialization."""

    project_id: str
    output_dir: Path
    profile: Literal["4gb_safe", "6gb_studio"] = "6gb_studio"
    run_qa: bool = True
    poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S
    poll_base_s: float = 2.0
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None


def _build_shot_request(
    shot: Mapping[str, Any],
    *,
    width: int,
    height: int,
    fps: int,
) -> VideoGenRequest:
    raw_mode = str(shot.get("mode") or "t2v").strip().lower()
    mode: VideoGenMode = (
        raw_mode  # type: ignore[assignment]
        if raw_mode in {"t2v", "i2v", "v2v", "flf2v", "extend"}
        else "t2v"
    )
    prompt = str(shot.get("prompt") or f"3D studio cutaway shot {shot['id']}").strip()
    conditioning_raw = shot.get("conditioning")
    conditioning: list[ConditioningInput] = []
    if isinstance(conditioning_raw, list):
        for item in conditioning_raw:
            if isinstance(item, Mapping):
                conditioning.append(ConditioningInput.model_validate(item))
    aspect = f"{width}:{height}"
    if (width, height) == (1080, 1920):
        aspect = "9:16"
    elif (width, height) == (1920, 1080):
        aspect = "16:9"
    elif width == height:
        aspect = "1:1"
    return VideoGenRequest(
        prompt=prompt,
        mode=mode,
        model_id=str(shot["model_id"]) if shot.get("model_id") else None,
        duration_sec=float(shot["duration_s"]),
        aspect_ratio=aspect,
        width=width,
        height=height,
        fps=fps,
        seed=int(shot["seed"]) if shot.get("seed") is not None else None,
        negative_prompt=str(shot.get("negative_prompt") or ""),
        conditioning=conditioning,
        provider_params=dict(shot.get("provider_params") or {}),
    )


async def _poll_until_terminal(
    adapter: BaseVideoGenAdapter,
    job: SubmittedJob,
    *,
    container: StudioContainer,
    reservation_id: str,
    poll_timeout_s: float,
    poll_base_s: float,
    heartbeat_interval_s: float,
) -> PollResult:
    """Poll provider job under a single monotonic deadline with WAI heartbeats & queue cap."""
    loop = asyncio.get_running_loop()
    started = time.monotonic()
    deadline = started + poll_timeout_s
    last_hb = started
    sleep_s = poll_base_s
    poll_cap = float(adapter.config.poll_cap_s or 15.0)
    raw_q_dl = job.poll_cursor.get("queue_deadline_s")
    queue_deadline_s: float | None = (
        float(raw_q_dl) if isinstance(raw_q_dl, int | float) and raw_q_dl > 0 else None
    )

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded poll timeout ({poll_timeout_s}s)"
            )

        result = await asyncio.wait_for(adapter.poll_job(job), timeout=remaining)
        now = time.monotonic()
        if now > deadline:
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded poll timeout ({poll_timeout_s}s)"
            )

        if (now - last_hb) >= heartbeat_interval_s:
            hb_remaining = max(0.05, deadline - time.monotonic())
            await asyncio.wait_for(
                loop.run_in_executor(
                    container.videogen_db_executor,
                    lambda: container.ledger.refresh_intent_heartbeat(
                        reservation_id,
                        remote_job_id=job.remote_job_id,
                        poll_cursor=job.poll_cursor,
                    ),
                ),
                timeout=hb_remaining,
            )
            last_hb = time.monotonic()

        if result.status in {"succeeded", "failed", "nsfw_blocked", "cancelled"}:
            return result

        if (
            result.status == "queued"
            and queue_deadline_s is not None
            and (now - started) >= queue_deadline_s
        ):
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    adapter.cancel_job(job),
                    timeout=min(10.0, max(1.0, deadline - time.monotonic())),
                )
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"remained queued past queue_deadline_s ({queue_deadline_s}s)"
            )

        sleep_s = decorrelated_jitter_sleep(sleep_s, base_s=poll_base_s, cap_s=poll_cap)
        remaining_after = deadline - time.monotonic()
        if remaining_after <= 0:
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded poll timeout ({poll_timeout_s}s)"
            )
        interrupted = await interruptible_sleep(
            min(sleep_s, remaining_after),
            shutdown_event=container.shutdown_event,
        )
        if interrupted:
            raise RuntimeError("Plate bridge aborted due to server shutdown")


async def _record_unknown_outcome_shielded(
    container: StudioContainer,
    reservation_id: str,
    *,
    reason: str,
    remote_job_id: str | None,
    reported_credits: int | None = None,
) -> None:
    """Persist UNKNOWN_OUTCOME even when the caller task is being cancelled."""
    loop = asyncio.get_running_loop()
    fn = functools.partial(
        container.ledger.mark_unknown_outcome,
        reservation_id,
        reason=reason,
        remote_job_id=remote_job_id,
        reported_credits=reported_credits,
    )
    try:
        await asyncio.shield(loop.run_in_executor(container.videogen_db_executor, fn))
    except asyncio.CancelledError:
        # Ensure synchronous fallback completes if outer cancellation interrupted shield wait.
        with contextlib.suppress(Exception):
            fn()
        raise


def _derive_shot_workflow_hash(shot: Mapping[str, Any], req: VideoGenRequest) -> str:
    """Derive canonical workflow hash from validated ComfyUI graph; reject explicit conflicts."""
    explicit = str(shot.get("workflow_hash") or "").strip()
    workflow = req.provider_params.get("workflow")
    if workflow is not None:
        if not isinstance(workflow, Mapping):
            raise SecurityViolationError("provider_params.workflow must be a JSON object")
        derived = validate_comfyui_workflow_single_batch(workflow)
        if explicit and explicit != derived:
            raise ValueError(
                "Shot explicit workflow_hash does not match canonical provider_params.workflow hash"
            )
        return derived
    return explicit


def _find_recoverable_staged_clip(
    staging_dir: Path,
    cas_key: str,
    container: StudioContainer,
) -> tuple[Path, str, str] | None:
    """Locate a durable reservation-linked download whose ledger settlement already COMMITTED."""
    if not staging_dir.is_dir():
        return None
    for candidate in sorted(staging_dir.glob(f"{cas_key}.*.*")):
        if not candidate.is_file() or candidate.stat().st_size == 0:
            continue
        parts = candidate.name.split(".")
        if len(parts) != 3 or parts[0] != cas_key:
            continue
        staged_res_id, staged_ext = parts[1], parts[2]
        if container.ledger.is_confirmed_committed(staged_res_id):
            return candidate, staged_res_id, staged_ext
    return None


async def _recover_staged_clip_to_cas(
    *,
    staging_dir: Path,
    cas_key: str,
    provider_id: str,
    model_id: str,
    effective_seed: int,
    workflow_hash: str,
    container: StudioContainer,
    loop: asyncio.AbstractEventLoop,
) -> Path | None:
    """Promote a settled (COMMITTED) durable staged download into CAS if present."""
    recovered = await loop.run_in_executor(
        container.videogen_db_executor,
        functools.partial(_find_recoverable_staged_clip, staging_dir, cas_key, container),
    )
    if recovered is None:
        return None
    staged_file, staged_res_id, staged_ext = recovered
    cached = container.video_cas.put_file(
        cas_key,
        staged_file,
        ext=staged_ext,
        metadata={
            "provider": provider_id,
            "model_id": model_id,
            "billing_mode": "paid_cloud",
            "reservation_id": staged_res_id,
            "effective_seed": effective_seed,
            "workflow_hash": workflow_hash,
            "recovered_from_staging": True,
        },
    )
    staged_file.unlink(missing_ok=True)
    return cached


async def _pre_recover_settled_staged_clips(
    candidates: list[BeatRoutingCandidate],
    *,
    staging_dir: Path,
    catalog: VideoProvidersCatalog,
    container: StudioContainer,
    loop: asyncio.AbstractEventLoop,
) -> None:
    """Promote settled paid staged clips into CAS BEFORE paid-slot routing runs."""
    if not staging_dir.is_dir():
        return
    for cand in candidates:
        target_id = (
            cand.requested_provider or catalog.routing_policy.default_cloud_provider
        ).strip()
        cfg = catalog.providers.get(target_id)
        if cfg is None or cfg.billing_mode != "paid_cloud":
            continue
        model_id = _resolve_config_model_id(cfg, cand.request)
        paid_cas_key, eff_seed = compute_video_cas_key(
            provider=target_id,
            model_id=model_id,
            req=cand.request,
            conditioning_sha256s=cand.conditioning_sha256s,
            workflow_hash=cand.workflow_hash,
        )
        key_lock = container.video_cas.get_key_lock(paid_cas_key)
        async with key_lock:
            if container.video_cas.lookup(paid_cas_key) is not None:
                continue
            await _recover_staged_clip_to_cas(
                staging_dir=staging_dir,
                cas_key=paid_cas_key,
                provider_id=target_id,
                model_id=model_id,
                effective_seed=eff_seed,
                workflow_hash=cand.workflow_hash,
                container=container,
                loop=loop,
            )


async def materialize_shot_manifest_plates(
    manifest_input: Path | Mapping[str, Any],
    container: StudioContainer,
    options: PlateBridgeOptions,
    *,
    resolver: Callable[[str], Iterable[str]] | None = None,
    cdn_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Materialize a `shot_manifest.json` into Rec. 709 silent plates, anchors & QA receipts."""
    base_dir: Path | None = None
    if isinstance(manifest_input, Path):
        base_dir = manifest_input.resolve().parent
        raw_manifest = json.loads(manifest_input.read_text(encoding="utf-8"))
    else:
        raw_manifest = manifest_input

    manifest = validate_shot_manifest(raw_manifest, base_dir=base_dir)
    subject_id = str(manifest["subject_id"])
    fps = int(manifest["fps"])
    width, height = int(manifest["resolution"][0]), int(manifest["resolution"][1])
    out_dir = Path(options.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = (
        container.video_providers_catalog
        if container.video_providers_catalog is not None
        else load_video_providers_catalog(container.settings)
    )
    candidates: list[BeatRoutingCandidate] = []
    shot_requests: dict[str, VideoGenRequest] = {}
    shot_cond_digests: dict[str, tuple[str, ...]] = {}
    shot_wf_hashes: dict[str, str] = {}
    shot_by_id: dict[str, dict[str, Any]] = {}

    for shot in manifest["shots"]:
        sid = str(shot["id"])
        req = _build_shot_request(shot, width=width, height=height, fps=fps)
        cond_digests = compute_conditioning_digests(
            req.conditioning,
            allow_local_files=True,
            require_existing_files=True,
        )
        wf_hash = _derive_shot_workflow_hash(shot, req)
        shot_requests[sid] = req
        shot_cond_digests[sid] = cond_digests
        shot_wf_hashes[sid] = wf_hash
        shot_by_id[sid] = shot
        candidates.append(
            BeatRoutingCandidate(
                beat_id=sid,
                request=req,
                requested_provider=str(shot.get("provider_id") or "").strip() or None,
                is_hook=bool(shot.get("is_hook", False)),
                scene_role=str(shot.get("scene_role") or "body"),
                conditioning_sha256s=cond_digests,
                workflow_hash=wf_hash,
            )
        )

    loop = asyncio.get_running_loop()
    staging_dir = out_dir / ".videogen_staging"
    await _pre_recover_settled_staged_clips(
        candidates,
        staging_dir=staging_dir,
        catalog=catalog,
        container=container,
        loop=loop,
    )

    decisions = route_manifest_beats(
        candidates,
        policy=catalog.routing_policy,
        providers=catalog.providers,
        cas=container.video_cas,
    )

    bulkheads = VideoGenBulkheads()
    results: list[dict[str, Any]] = []

    for dec in decisions:
        shot = shot_by_id[dec.beat_id]
        req = shot_requests[dec.beat_id]
        cond_digests = shot_cond_digests[dec.beat_id]
        wf_hash = shot_wf_hashes[dec.beat_id]
        duration_s = float(shot["duration_s"])
        n_frames = max(1, round(duration_s * fps))
        plate_mp4 = out_dir / f"{dec.beat_id}.mp4"
        anchors_json = out_dir / f"{dec.beat_id}_anchors.json"
        qa_json = out_dir / f"{dec.beat_id}.qa.json"

        adapter = container.registry.get(dec.assigned_provider)
        if not isinstance(adapter, BaseVideoGenAdapter):
            raise RuntimeError(
                f"Assigned provider '{dec.assigned_provider}' is not a video_gen adapter"
            )

        # Resolve model & canonical deterministic seed ONCE so CAS key, submission & receipt match
        resolved_model_id = (
            dec.model_id
            if dec.model_id and dec.model_id != "default"
            else adapter._resolve_model_id(req)
        )
        effective_cas_key, eff_seed = compute_video_cas_key(
            provider=adapter.config.id,
            model_id=resolved_model_id,
            req=req,
            conditioning_sha256s=cond_digests,
            workflow_hash=wf_hash,
        )
        submit_req = req.model_copy(
            update={
                "model_id": resolved_model_id,
                "seed": eff_seed,
            }
        )

        raw_source_path: Path | None = None
        cas_hit = False
        credits_spent = 0
        paid_cloud_used = False
        shot_status = "ready"
        shot_error: str | None = None

        # 1. Zero-cost Video CAS lookup (bypasses CreditLedger & kill-switch completely)
        key_lock = container.video_cas.get_key_lock(effective_cas_key)
        async with key_lock:
            cached = container.video_cas.lookup(effective_cas_key)
            if cached is None and adapter.config.billing_mode == "paid_cloud":
                # Recover durable settled download if an earlier CAS publish failed after commit
                cached = await _recover_staged_clip_to_cas(
                    staging_dir=staging_dir,
                    cas_key=effective_cas_key,
                    provider_id=adapter.config.id,
                    model_id=resolved_model_id,
                    effective_seed=eff_seed,
                    workflow_hash=wf_hash,
                    container=container,
                    loop=loop,
                )
            if cached is not None:
                cas_hit = True
                raw_source_path = cached
                cached_meta = container.video_cas.read_metadata(effective_cas_key) or {}
                if cached_meta.get("billing_mode") == "paid_cloud":
                    paid_cloud_used = True
            elif adapter.config.billing_mode == "free_local":
                # Free local bypasses CreditLedger & kill-switch completely
                raw_local = shot.get("source_video") or req.provider_params.get("plate_path")
                if isinstance(raw_local, str) and raw_local.strip():
                    candidate_local = Path(raw_local.strip())
                    if not candidate_local.is_absolute() and base_dir is not None:
                        candidate_local = base_dir / candidate_local
                    if candidate_local.is_file():
                        raw_source_path = candidate_local
                if raw_source_path is None:
                    shot_status = "local_render_required"
                    shot_error = (
                        f"Shot '{dec.beat_id}' routed to '{adapter.config.id}' requires an "
                        "existing local source_video or plate_path before normalization"
                    )
            else:
                # 2. Pre-dispatch validation & L2 estimate BEFORE reserving credits (0 cr on reject)
                adapter.validate_request(submit_req)
                est = await adapter.estimate_l2(submit_req, live_estimate=False)
                est_credits = max(1, est.estimated_credits)
                reserve_fut = loop.run_in_executor(
                    container.videogen_db_executor,
                    functools.partial(
                        container.ledger.reserve_with_intent,
                        options.project_id,
                        effective_cas_key,
                        adapter.config.id,
                        resolved_model_id,
                        est_credits,
                    ),
                )
                try:
                    reservation_id = await asyncio.shield(reserve_fut)
                except asyncio.CancelledError:
                    # Hand reservation future + release to a retained task so a second
                    # cancellation cannot abort cleanup and leak a RESERVED row.
                    _spawn_retained_cleanup(
                        _cleanup_cancelled_reservation(reserve_fut, container, loop)
                    )
                    raise
                submitted: SubmittedJob | None = None
                poll_res: PollResult | None = None
                commit_fut: asyncio.Future[None] | None = None
                dispatch_started = False
                ledger_finalized = False
                dl_tmp = out_dir / f".{dec.beat_id}_{uuid.uuid4().hex}_raw.mp4"
                durable_staged: Path | None = None
                try:
                    # Re-check reservation status immediately before provider dispatch to narrow
                    # the pause-after-reserve / operator-release race window.
                    res_row = await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(container.ledger.get_reservation, reservation_id),
                    )
                    if res_row is None or res_row.get("status") != "RESERVED":
                        ledger_finalized = True
                        raise RuntimeError(
                            f"Reservation '{reservation_id}' is no longer RESERVED "
                            f"(status={res_row.get('status') if res_row else 'missing'}); "
                            "aborting dispatch"
                        )
                    async with bulkheads.jobs:
                        dispatch_started = True
                        submitted = await adapter.submit_job(submit_req)
                    await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(
                            container.ledger.refresh_intent_heartbeat,
                            reservation_id,
                            remote_job_id=submitted.remote_job_id,
                            poll_cursor=submitted.poll_cursor,
                        ),
                    )
                    poll_res = await _poll_until_terminal(
                        adapter,
                        submitted,
                        container=container,
                        reservation_id=reservation_id,
                        poll_timeout_s=options.poll_timeout_s,
                        poll_base_s=options.poll_base_s,
                        heartbeat_interval_s=options.heartbeat_interval_s,
                    )

                    reported_credits: int | None = (
                        usd_to_canonical_credits(poll_res.actual_cost_usd)
                        if poll_res.actual_cost_usd is not None
                        and poll_res.actual_cost_usd > Decimal("0")
                        else None
                    )

                    if poll_res.status != "succeeded":
                        if reported_credits is not None:
                            await _record_unknown_outcome_shielded(
                                container,
                                reservation_id,
                                reason=(
                                    f"terminal_{poll_res.status}_with_reported_cost:"
                                    f"{poll_res.actual_cost_usd}"
                                ),
                                remote_job_id=submitted.remote_job_id,
                                reported_credits=reported_credits,
                            )
                            ledger_finalized = True
                            raise RuntimeError(
                                f"Cloud video job '{submitted.remote_job_id}' ended with status "
                                f"'{poll_res.status}' but reported actual_cost_usd="
                                f"{poll_res.actual_cost_usd}; marked UNKNOWN_OUTCOME"
                            )
                        await loop.run_in_executor(
                            container.videogen_db_executor,
                            functools.partial(container.ledger.release, reservation_id),
                        )
                        ledger_finalized = True
                        raise RuntimeError(
                            f"Cloud video job '{submitted.remote_job_id}' ended with status "
                            f"'{poll_res.status}': {poll_res.error or 'provider reported failure'}"
                        )

                    if not poll_res.download_url:
                        await _record_unknown_outcome_shielded(
                            container,
                            reservation_id,
                            reason="succeeded_missing_download_url",
                            remote_job_id=submitted.remote_job_id,
                            reported_credits=reported_credits,
                        )
                        ledger_finalized = True
                        raise RuntimeError(
                            f"Cloud video job '{submitted.remote_job_id}' succeeded without "
                            "download_url; marked UNKNOWN_OUTCOME for operator reconciliation"
                        )

                    # Persist download_url_expires_at in WAI job_steps before downloading
                    if poll_res.download_url_expires_at:
                        await loop.run_in_executor(
                            container.videogen_db_executor,
                            functools.partial(
                                container.ledger.refresh_intent_heartbeat,
                                reservation_id,
                                remote_job_id=submitted.remote_job_id,
                                poll_cursor=submitted.poll_cursor,
                                extra_updates={
                                    "download_url_expires_at": poll_res.download_url_expires_at
                                },
                            ),
                        )

                    async with bulkheads.downloads:
                        dl_info = await download_video_with_expiry_retry(
                            poll_res.download_url,
                            dl_tmp,
                            download_url_expires_at=poll_res.download_url_expires_at,
                            resolver=resolver,
                            transport=cdn_transport,
                            shutdown_event=container.shutdown_event,
                        )

                    ext_map = {"mp4": "mp4", "webm": "webm", "matroska": "mkv"}
                    cas_ext = ext_map.get(str(dl_info["container"]), "mp4")
                    # Preserve verified download in durable reservation-linked staging BEFORE commit
                    # so CAS publish failures remain recoverable without a second provider dispatch.
                    staging_dir.mkdir(parents=True, exist_ok=True)
                    durable_staged = staging_dir / f"{effective_cas_key}.{reservation_id}.{cas_ext}"
                    os.replace(dl_tmp, durable_staged)

                    actual_usd: Decimal | None = poll_res.actual_cost_usd
                    actual_credits = (
                        usd_to_canonical_credits(actual_usd)
                        if actual_usd is not None
                        else est_credits
                    )
                    # Commit settlement BEFORE publishing into CAS so no clip becomes reusable
                    # without committed accounting and provenance metadata.
                    commit_fut = loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(container.ledger.commit, reservation_id, actual_credits),
                    )
                    await asyncio.shield(commit_fut)
                    ledger_finalized = True

                    raw_source_path = container.video_cas.put_file(
                        effective_cas_key,
                        durable_staged,
                        ext=cas_ext,
                        metadata={
                            "provider": adapter.config.id,
                            "model_id": resolved_model_id,
                            "billing_mode": "paid_cloud",
                            "remote_job_id": submitted.remote_job_id,
                            "reservation_id": reservation_id,
                            "settled_credits": actual_credits,
                            "effective_seed": eff_seed,
                            "workflow_hash": wf_hash,
                            "container": dl_info["container"],
                        },
                    )
                    durable_staged.unlink(missing_ok=True)
                    credits_spent = actual_credits
                    paid_cloud_used = True
                except BaseException as exc:
                    if not ledger_finalized:
                        if not dispatch_started:
                            # Provider submission never began: release instead of UNKNOWN_OUTCOME.
                            done_fut: asyncio.Future[str] = loop.create_future()
                            done_fut.set_result(reservation_id)
                            rel_task = _spawn_retained_cleanup(
                                _cleanup_cancelled_reservation(done_fut, container, loop)
                            )
                            if not isinstance(exc, asyncio.CancelledError):
                                await asyncio.shield(rel_task)
                            raise
                        err_reason = f"{type(exc).__name__}: {str(exc)[:160]}"
                        rem_id = submitted.remote_job_id if submitted else None
                        rep_cr = (
                            usd_to_canonical_credits(poll_res.actual_cost_usd)
                            if poll_res is not None
                            and poll_res.actual_cost_usd is not None
                            and poll_res.actual_cost_usd > Decimal("0")
                            else None
                        )
                        if commit_fut is not None:
                            # Keep durable_staged on disk (gated on COMMITTED in recovery) and
                            # let a retained task await commit_fut before marking UNKNOWN_OUTCOME.
                            reconcile_task = _spawn_retained_cleanup(
                                _reconcile_pending_commit(
                                    commit_fut,
                                    container=container,
                                    loop=loop,
                                    reservation_id=reservation_id,
                                    err_reason=err_reason,
                                    remote_job_id=rem_id,
                                    reported_credits=rep_cr,
                                )
                            )
                            if not isinstance(exc, asyncio.CancelledError):
                                await asyncio.shield(reconcile_task)
                        else:
                            with contextlib.suppress(Exception):
                                await _record_unknown_outcome_shielded(
                                    container,
                                    reservation_id,
                                    reason=err_reason,
                                    remote_job_id=rem_id,
                                    reported_credits=rep_cr,
                                )
                    raise
                finally:
                    dl_tmp.unlink(missing_ok=True)

        # Persist YouTube synthetic-media disclosure while preserving C2PA / EU AI Act flags
        if paid_cloud_used:
            await loop.run_in_executor(
                container.videogen_db_executor,
                functools.partial(
                    container.db.mark_youtube_synthetic_media,
                    options.project_id,
                ),
            )

        # 3. Rec. 709 silent-plate normalization (staged when run_qa=True so failed QA
        # never clobbers a previously passing plate on disk).
        qa_receipt: dict[str, Any] | None = None
        plate_written = False
        anchors_written = False
        qa_written = False
        if raw_source_path is not None and raw_source_path.is_file():
            if options.run_qa:
                staged_mp4 = out_dir / f".{dec.beat_id}.{uuid.uuid4().hex}.qa_staged.mp4"
                staged_anchors = (
                    out_dir / f".{dec.beat_id}.{uuid.uuid4().hex}.qa_staged_anchors.json"
                )
                staged_qa = out_dir / f".{dec.beat_id}.{uuid.uuid4().hex}.qa_staged.json"
                norm_fut: asyncio.Future[Any] | None = None
                qa_fut: asyncio.Future[dict[str, Any]] | None = None
                try:
                    norm_fut = loop.run_in_executor(
                        None,
                        functools.partial(
                            normalize_video_plate,
                            raw_source_path,
                            staged_mp4,
                            fps=fps,
                            width=width,
                            height=height,
                            n_frames=n_frames,
                            profile=options.profile,
                            ffmpeg_bin=options.ffmpeg_bin,
                            ffprobe_bin=options.ffprobe_bin,
                        ),
                    )
                    await asyncio.shield(norm_fut)
                    write_anchors_envelope(
                        staged_anchors,
                        subject_id=subject_id,
                        shot_id=dec.beat_id,
                        fps=fps,
                        width=width,
                        height=height,
                        n_frames=n_frames,
                        telemetry_defaults={
                            "provider_id": dec.assigned_provider,
                            "routing_reason": dec.reason,
                            "cas_hit": cas_hit,
                            "effective_seed": eff_seed,
                        },
                    )
                    async with bulkheads.ffprobe:
                        qa_fut = loop.run_in_executor(
                            None,
                            functools.partial(
                                run_silent_plate_qa,
                                staged_mp4,
                                width=width,
                                height=height,
                                fps=float(fps),
                                duration_s=duration_s,
                                ffmpeg_bin=options.ffmpeg_bin,
                                ffprobe_bin=options.ffprobe_bin,
                            ),
                        )
                        staged_receipt = await asyncio.shield(qa_fut)
                    if staged_receipt.get("verdict") != "PASS":
                        raise RuntimeError(
                            f"Silent-plate QA did not pass for '{dec.beat_id}': "
                            f"verdict={staged_receipt.get('verdict')} "
                            f"failed_ids={staged_receipt.get('failed_ids')}"
                        )
                    # Stage rebound receipt BEFORE touching any final file, then publish
                    # (plate, anchors, receipt) atomically with backup/rollback protection.
                    qa_receipt = rebind_receipt_artifact(staged_receipt, plate_mp4)
                    write_receipt(qa_receipt, staged_qa)
                    _publish_artifact_bundle(
                        [
                            (staged_mp4, plate_mp4),
                            (staged_anchors, anchors_json),
                            (staged_qa, qa_json),
                        ],
                        lock_path=staging_dir / f"{dec.beat_id}.publish.lock",
                    )
                    plate_written = True
                    anchors_written = True
                    qa_written = True
                finally:
                    pending_futs = [f for f in (norm_fut, qa_fut) if f is not None and not f.done()]
                    if pending_futs:
                        _spawn_retained_cleanup(
                            _cleanup_staged_after_futures(
                                pending_futs,
                                (staged_mp4, staged_anchors, staged_qa),
                            )
                        )
                    else:
                        staged_mp4.unlink(missing_ok=True)
                        staged_anchors.unlink(missing_ok=True)
                        staged_qa.unlink(missing_ok=True)
            else:
                await asyncio.to_thread(
                    normalize_video_plate,
                    raw_source_path,
                    plate_mp4,
                    fps=fps,
                    width=width,
                    height=height,
                    n_frames=n_frames,
                    profile=options.profile,
                    ffmpeg_bin=options.ffmpeg_bin,
                    ffprobe_bin=options.ffprobe_bin,
                )
                plate_written = True
                write_anchors_envelope(
                    anchors_json,
                    subject_id=subject_id,
                    shot_id=dec.beat_id,
                    fps=fps,
                    width=width,
                    height=height,
                    n_frames=n_frames,
                    telemetry_defaults={
                        "provider_id": dec.assigned_provider,
                        "routing_reason": dec.reason,
                        "cas_hit": cas_hit,
                        "effective_seed": eff_seed,
                    },
                )
                anchors_written = True

        results.append(
            {
                "shot_id": dec.beat_id,
                "status": shot_status,
                **({"error": shot_error} if shot_error else {}),
                "provider_id": dec.assigned_provider,
                "model_id": resolved_model_id,
                "routing_reason": dec.reason,
                "cas_key": effective_cas_key,
                "cas_hit": cas_hit,
                "effective_seed": eff_seed,
                "credits_spent": credits_spent,
                "plate_mp4": str(plate_mp4) if plate_written else None,
                "anchors_json": str(anchors_json) if anchors_written else None,
                "qa_receipt": str(qa_json) if qa_written else None,
                "qa_verdict": qa_receipt.get("verdict") if qa_receipt else None,
            }
        )

    return {
        "project_id": options.project_id,
        "subject_id": subject_id,
        "fps": fps,
        "resolution": [width, height],
        "shots": results,
    }
