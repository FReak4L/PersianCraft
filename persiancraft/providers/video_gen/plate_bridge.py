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
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx

from persiancraft.core.container import StudioContainer
from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.core.security import (
    SecurityViolationError,
    sanitize_exception_message,
)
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
    build_video_cas_input_fingerprint,
    compute_conditioning_digests,
    compute_legacy_video_cas_key_v1,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.config import (
    VideoProvidersCatalog,
    load_video_providers_catalog,
)
from persiancraft.providers.video_gen.guard import (
    VideoDownloadError,
    download_video_with_expiry_retry,
)
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    PollResult,
    SubmittedJob,
    VideoGenMode,
    VideoGenRequest,
)
from persiancraft.providers.video_gen.providers.runpod_comfy import (
    compute_legacy_comfyui_workflow_hash_v1,
    validate_comfyui_workflow_single_batch,
)
from persiancraft.providers.video_gen.resilience import (
    CircuitBreakerOpenError,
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
    remove_paths: Sequence[Path] = (),
) -> None:
    """Atomically swap staged artifacts & remove stale files with rollback under flock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        if _fcntl is not None:
            _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
        try:
            backups: list[tuple[Path, Path | None]] = []
            remove_backups: list[tuple[Path, Path | None]] = []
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
                for rem in remove_paths:
                    if rem.exists():
                        bak = rem.parent / f".{rem.name}.{token}.rem.bak"
                        try:
                            os.link(rem, bak)
                        except OSError:
                            shutil.copy2(rem, bak)
                        remove_backups.append((rem, bak))
                    else:
                        remove_backups.append((rem, None))
                for (src, dest), (_b_dest, bak) in zip(pairs, backups, strict=True):
                    os.replace(src, dest)
                    replaced.append((dest, bak))
                for rem, bak in remove_backups:
                    if rem.exists():
                        rem.unlink()
                        replaced.append((rem, bak))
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
                for _dest, bak in [*backups, *remove_backups]:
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
    allow_legacy_cas_regeneration: bool = False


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
    raw_generate_audio = shot.get("generate_audio", False)
    if raw_generate_audio is None:
        generate_audio = False
    elif isinstance(raw_generate_audio, bool):
        generate_audio = raw_generate_audio
    else:
        raise ValueError(
            f"Shot '{shot.get('id', '?')}' generate_audio must be a boolean "
            f"(got {type(raw_generate_audio).__name__})"
        )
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
        generate_audio=generate_audio,
        audio_prompt=(
            str(shot["audio_prompt"]) if shot.get("audio_prompt") is not None else None
        ),
        provider_params=dict(shot.get("provider_params") or {}),
    )


def _is_transient_poll_error(exc: Exception) -> bool:
    """Return True if a poll_job exception is explicitly transient and safe to retry."""
    if isinstance(exc, (SecurityViolationError, ValueError)):
        return False
    if isinstance(exc, (httpx.HTTPError, OSError, CircuitBreakerOpenError, TimeoutError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        transient_markers = (
            "http 408",
            "http 429",
            "http 500",
            "http 502",
            "http 503",
            "http 504",
            "timed out",
            "timeout",
            "temporarily unavailable",
            "connection reset",
            "transient",
            "try again",
            "rate limit",
        )
        return any(marker in msg for marker in transient_markers)
    return False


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
    """Poll provider job under monotonic deadlines with WAI heartbeats & transient retry."""
    loop = asyncio.get_running_loop()
    started = time.monotonic()
    deadline = started + poll_timeout_s
    last_hb = started
    running_started: float | None = None
    sleep_s = poll_base_s
    poll_cap = float(adapter.config.poll_cap_s or 15.0)
    raw_q_dl = job.poll_cursor.get("queue_deadline_s")
    queue_deadline_s: float | None = (
        float(raw_q_dl)
        if isinstance(raw_q_dl, int | float) and not isinstance(raw_q_dl, bool) and raw_q_dl > 0
        else None
    )
    raw_exec_dl = job.poll_cursor.get("execution_deadline_s")
    execution_deadline_s: float | None = (
        float(raw_exec_dl)
        if isinstance(raw_exec_dl, int | float)
        and not isinstance(raw_exec_dl, bool)
        and raw_exec_dl > 0
        else None
    )

    async def _maybe_refresh_heartbeat(now_mono: float) -> None:
        nonlocal last_hb
        if (now_mono - last_hb) >= heartbeat_interval_s:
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

    async def _cancel_best_effort() -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                adapter.cancel_job(job),
                timeout=min(10.0, max(1.0, deadline - time.monotonic())),
            )

    while True:
        now_pre = time.monotonic()
        remaining = deadline - now_pre
        if remaining <= 0:
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded poll timeout ({poll_timeout_s}s)"
            )
        active_timeout = remaining
        if running_started is not None and execution_deadline_s is not None:
            exec_remaining = execution_deadline_s - (now_pre - running_started)
            if exec_remaining <= 0:
                await _cancel_best_effort()
                raise TimeoutError(
                    f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                    f"exceeded execution_deadline_s ({execution_deadline_s}s)"
                )
            active_timeout = min(active_timeout, exec_remaining)

        try:
            result = await asyncio.wait_for(adapter.poll_job(job), timeout=active_timeout)
        except Exception as exc:
            if not _is_transient_poll_error(exc):
                raise
            now = time.monotonic()
            if (
                running_started is not None
                and execution_deadline_s is not None
                and (now - running_started) >= execution_deadline_s
            ):
                await _cancel_best_effort()
                raise TimeoutError(
                    f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                    f"exceeded execution_deadline_s ({execution_deadline_s}s)"
                ) from exc
            remaining_after = deadline - now
            if remaining_after <= 0:
                raise TimeoutError(
                    f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                    f"exceeded poll timeout ({poll_timeout_s}s); "
                    f"last poll error: {sanitize_exception_message(exc)}"
                ) from exc
            await _maybe_refresh_heartbeat(now)
            if (
                running_started is None
                and queue_deadline_s is not None
                and (now - started) >= queue_deadline_s
            ):
                await _cancel_best_effort()
                raise TimeoutError(
                    f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                    f"remained queued past queue_deadline_s ({queue_deadline_s}s)"
                ) from exc
            sleep_s = decorrelated_jitter_sleep(sleep_s, base_s=poll_base_s, cap_s=poll_cap)
            cap_sleep = min(sleep_s, deadline - time.monotonic())
            if running_started is not None and execution_deadline_s is not None:
                exec_left = execution_deadline_s - (time.monotonic() - running_started)
                cap_sleep = min(cap_sleep, max(0.0, exec_left))
            interrupted = await interruptible_sleep(
                cap_sleep,
                shutdown_event=container.shutdown_event,
            )
            if interrupted:
                raise RuntimeError("Plate bridge aborted due to server shutdown") from exc
            continue

        now = time.monotonic()
        if (
            running_started is not None
            and execution_deadline_s is not None
            and (now - running_started) >= execution_deadline_s
        ):
            await _cancel_best_effort()
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded execution_deadline_s ({execution_deadline_s}s)"
            )
        if now > deadline:
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded poll timeout ({poll_timeout_s}s)"
            )

        await _maybe_refresh_heartbeat(now)

        if result.status in {"succeeded", "failed", "nsfw_blocked", "cancelled"}:
            return result

        if result.status == "running":
            if running_started is None:
                running_started = now
            if (
                execution_deadline_s is not None
                and (now - running_started) >= execution_deadline_s
            ):
                await _cancel_best_effort()
                raise TimeoutError(
                    f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                    f"exceeded execution_deadline_s ({execution_deadline_s}s)"
                )

        if (
            result.status == "queued"
            and queue_deadline_s is not None
            and (now - started) >= queue_deadline_s
        ):
            await _cancel_best_effort()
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
        next_sleep = min(sleep_s, remaining_after)
        if running_started is not None and execution_deadline_s is not None:
            exec_left = execution_deadline_s - (time.monotonic() - running_started)
            if exec_left <= 0:
                await _cancel_best_effort()
                raise TimeoutError(
                    f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                    f"exceeded execution_deadline_s ({execution_deadline_s}s)"
                )
            next_sleep = min(next_sleep, exec_left)
        interrupted = await interruptible_sleep(
            next_sleep,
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


def _derive_legacy_shot_workflow_hash_v1(
    req: VideoGenRequest,
    *,
    v2_workflow_hash: str,
) -> str:
    """Derive pre-v2 (stdlib json.dumps) workflow hash for legacy v1 CAS & staging lookups."""
    workflow = req.provider_params.get("workflow")
    if isinstance(workflow, Mapping):
        return compute_legacy_comfyui_workflow_hash_v1(workflow)
    return v2_workflow_hash


def _write_staged_sidecar_atomic(meta_path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a staging `.meta.json` sidecar holding full CAS provenance metadata."""
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_meta = meta_path.parent / f".{meta_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_meta.write_text(
            json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_meta, meta_path)
    finally:
        tmp_meta.unlink(missing_ok=True)


def _find_recoverable_staged_clip(
    staging_dir: Path,
    cas_key: str,
    container: StudioContainer,
) -> tuple[Path, Path | None, str, str, dict[str, Any]] | None:
    """Locate a durable staged download whose ledger settlement already COMMITTED.

    Supports UUID-safe `<cas_key>.<uuid>.<ext>` + `<cas_key>.<uuid>.meta.json` sidecars
    (preserving full CAS metadata) with backward-compatible fallback for legacy 3-part
    `<cas_key>.<reservation_id>.<ext>` files.
    """
    if not staging_dir.is_dir():
        return None
    for candidate in sorted(staging_dir.glob(f"{cas_key}.*.*")):
        if (
            candidate.name.endswith(".meta.json")
            or candidate.name.endswith(".tmp")
            or not candidate.is_file()
            or candidate.stat().st_size == 0
        ):
            continue
        parts = candidate.name.split(".")
        if len(parts) != 3 or parts[0] != cas_key or parts[2] not in {"mp4", "webm", "mkv"}:
            continue
        stage_token, staged_ext = parts[1], parts[2]
        sidecar_path = staging_dir / f"{cas_key}.{stage_token}.meta.json"
        if sidecar_path.is_file():
            try:
                loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(loaded, dict):
                continue
            staged_res_id = str(loaded.get("reservation_id") or "").strip()
            if staged_res_id and container.ledger.is_confirmed_committed(staged_res_id):
                return candidate, sidecar_path, staged_res_id, staged_ext, loaded
            continue
        # Legacy 3-part fallback without sidecar: `<cas_key>.<reservation_id>.<ext>`
        staged_res_id = stage_token
        if container.ledger.is_confirmed_committed(staged_res_id):
            return candidate, None, staged_res_id, staged_ext, {}
    return None


@contextlib.asynccontextmanager
async def _acquire_download_slot_with_heartbeat(
    semaphore: asyncio.Semaphore,
    *,
    heartbeat_lease: Callable[[], Awaitable[bool]],
    heartbeat_interval_s: float,
) -> AsyncGenerator[None]:
    """Acquire `bulkheads.downloads` while refreshing reservation heartbeat during queue wait."""

    async def _wait_heartbeat() -> None:
        while True:
            await asyncio.sleep(heartbeat_interval_s)
            alive = await heartbeat_lease()
            if not alive:
                raise VideoDownloadError(
                    "Download aborted: reservation heartbeat lease lost while waiting "
                    "for download slot"
                )

    acq_task: asyncio.Task[bool] = asyncio.create_task(semaphore.acquire())
    hb_task: asyncio.Task[None] = asyncio.create_task(_wait_heartbeat())
    permit_held = False
    acq_accounted = False

    def _account_acq_once() -> None:
        nonlocal permit_held, acq_accounted
        if acq_accounted or not acq_task.done():
            return
        acq_accounted = True
        if not acq_task.cancelled() and acq_task.exception() is None and bool(acq_task.result()):
            permit_held = True

    def _release_permit_once() -> None:
        nonlocal permit_held
        if permit_held:
            permit_held = False
            semaphore.release()

    try:
        try:
            done, _ = await asyncio.wait(
                {acq_task, hb_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if hb_task in done and not hb_task.cancelled():
                hb_exc = hb_task.exception()
                if not acq_task.done():
                    acq_task.cancel()
                with contextlib.suppress(BaseException):
                    await acq_task
                _account_acq_once()
                _release_permit_once()
                if hb_exc is not None:
                    if isinstance(hb_exc, VideoDownloadError):
                        raise hb_exc
                    raise VideoDownloadError(
                        "Download aborted: heartbeat lease error while waiting for download slot "
                        f"({sanitize_exception_message(hb_exc)})"
                    ) from hb_exc
            else:
                await acq_task
                _account_acq_once()
        except BaseException:
            if not acq_task.done():
                acq_task.cancel()
                with contextlib.suppress(BaseException):
                    await acq_task
            _account_acq_once()
            _release_permit_once()
            raise

        # Stop heartbeat BEFORE yielding; propagate parent cancellation without swallowing it.
        if not hb_task.done():
            hb_task.cancel()
        try:
            await hb_task
        except asyncio.CancelledError:
            cur_task = asyncio.current_task()
            if (not hb_task.cancelled()) or (cur_task is not None and cur_task.cancelling() > 0):
                raise
        except VideoDownloadError:
            raise
        except Exception as hb_exc:
            raise VideoDownloadError(
                "Download aborted: heartbeat lease error while waiting for download slot "
                f"({sanitize_exception_message(hb_exc)})"
            ) from hb_exc

        yield
    finally:
        if not hb_task.done():
            hb_task.cancel()
            with contextlib.suppress(BaseException):
                await hb_task
        if not acq_task.done():
            acq_task.cancel()
            with contextlib.suppress(BaseException):
                await acq_task
        _account_acq_once()
        _release_permit_once()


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
    legacy_v1_key: str | None = None,
    expected_v2_inputs: Mapping[str, Any] | None = None,
) -> tuple[Path | None, str]:
    """Promote a settled (COMMITTED) durable staged download into CAS if present.

    Returns `(cached_path, status)` where `status` is one of:
    - `"recovered_v2"`: v2 staged clip recovered into CAS.
    - `"recovered_v1"`: legacy v1 staged clip verified against `expected_v2_inputs` and promoted.
    - `"legacy_v1_staged_unverified"`: legacy v1 committed staged clip exists without verifiable
      v2 inputs; callers must require explicit `allow_legacy_cas_regeneration` before paid spend.
    - `"miss"`: no matching committed staged clip found.
    """
    recovered = await loop.run_in_executor(
        container.videogen_db_executor,
        functools.partial(_find_recoverable_staged_clip, staging_dir, cas_key, container),
    )
    recovered_from_v1 = False
    if recovered is None and legacy_v1_key and legacy_v1_key != cas_key:
        v1_rec = await loop.run_in_executor(
            container.videogen_db_executor,
            functools.partial(_find_recoverable_staged_clip, staging_dir, legacy_v1_key, container),
        )
        if v1_rec is not None:
            if expected_v2_inputs and container.video_cas._legacy_meta_matches_v2_inputs(
                v1_rec[4], expected_v2_inputs
            ):
                recovered = v1_rec
                recovered_from_v1 = True
            else:
                return None, "legacy_v1_staged_unverified"
    if recovered is None:
        return None, "miss"
    staged_file, sidecar_path, staged_res_id, staged_ext, sidecar_meta = recovered
    merged_meta: dict[str, Any] = {
        "cas_key_version": 2,
        "provider": provider_id,
        "model_id": model_id,
        "billing_mode": "paid_cloud",
        "reservation_id": staged_res_id,
        "effective_seed": effective_seed,
        "workflow_hash": workflow_hash,
    }
    if expected_v2_inputs:
        merged_meta.update(dict(expected_v2_inputs))
    merged_meta.update(sidecar_meta)
    merged_meta["provider"] = str(merged_meta.get("provider") or provider_id)
    merged_meta["model_id"] = str(merged_meta.get("model_id") or model_id)
    merged_meta["billing_mode"] = "paid_cloud"
    merged_meta["reservation_id"] = staged_res_id
    merged_meta["recovered_from_staging"] = True
    if recovered_from_v1 and legacy_v1_key:
        merged_meta["migrated_from_v1_key"] = legacy_v1_key
    cached = container.video_cas.put_file(
        cas_key,
        staged_file,
        ext=staged_ext,
        metadata=merged_meta,
    )
    staged_file.unlink(missing_ok=True)
    if sidecar_path is not None:
        sidecar_path.unlink(missing_ok=True)
    return cached, ("recovered_v1" if recovered_from_v1 else "recovered_v2")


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
        legacy_wf_hash = _derive_legacy_shot_workflow_hash_v1(
            cand.request,
            v2_workflow_hash=cand.workflow_hash,
        )
        legacy_v1_key, _ = compute_legacy_video_cas_key_v1(
            provider=target_id,
            model_id=model_id,
            req=cand.request,
            conditioning_sha256s=cand.conditioning_sha256s,
            workflow_hash=legacy_wf_hash,
        )
        v2_inputs = build_video_cas_input_fingerprint(cand.request)
        key_lock = container.video_cas.get_key_lock(paid_cas_key)
        async with key_lock:
            existing, _ = container.video_cas.lookup_or_migrate_v1(
                paid_cas_key,
                legacy_v1_key=legacy_v1_key,
                expected_v2_inputs=v2_inputs,
            )
            if existing is not None:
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
                legacy_v1_key=legacy_v1_key,
                expected_v2_inputs=v2_inputs,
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

    container_bulkheads: VideoGenBulkheads | None = getattr(container, "video_bulkheads", None)
    bulkheads: VideoGenBulkheads = (
        container_bulkheads if container_bulkheads is not None else VideoGenBulkheads()
    )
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
        raw_container_hint: Literal["mp4", "webm", "matroska"] | None = None
        cas_hit = False
        credits_spent = 0
        paid_cloud_used = False
        shot_status = "ready"
        shot_error: str | None = None

        # 1. Zero-cost Video CAS lookup (bypasses CreditLedger & kill-switch completely)
        legacy_wf_hash = _derive_legacy_shot_workflow_hash_v1(
            req,
            v2_workflow_hash=wf_hash,
        )
        legacy_v1_key, _ = compute_legacy_video_cas_key_v1(
            provider=adapter.config.id,
            model_id=resolved_model_id,
            req=req,
            conditioning_sha256s=cond_digests,
            workflow_hash=legacy_wf_hash,
        )
        v2_inputs = build_video_cas_input_fingerprint(req)
        key_lock = container.video_cas.get_key_lock(effective_cas_key)
        async with key_lock:
            cached, cas_lookup_status = container.video_cas.lookup_or_migrate_v1(
                effective_cas_key,
                legacy_v1_key=legacy_v1_key,
                expected_v2_inputs=v2_inputs,
            )
            staged_status = "miss"
            if cached is None and adapter.config.billing_mode == "paid_cloud":
                # Recover durable settled download if an earlier CAS publish failed after commit
                cached, staged_status = await _recover_staged_clip_to_cas(
                    staging_dir=staging_dir,
                    cas_key=effective_cas_key,
                    provider_id=adapter.config.id,
                    model_id=resolved_model_id,
                    effective_seed=eff_seed,
                    workflow_hash=wf_hash,
                    container=container,
                    loop=loop,
                    legacy_v1_key=legacy_v1_key,
                    expected_v2_inputs=v2_inputs,
                )
            if (
                cached is None
                and (
                    cas_lookup_status == "legacy_v1_unverified"
                    or staged_status == "legacy_v1_staged_unverified"
                )
                and adapter.config.billing_mode == "paid_cloud"
                and not options.allow_legacy_cas_regeneration
            ):
                source_label = (
                    "staged clip"
                    if staged_status == "legacy_v1_staged_unverified"
                    else "Video CAS entry"
                )
                raise RuntimeError(
                    f"Unverified pre-v2 {source_label} '{legacy_v1_key}' exists for shot "
                    f"'{dec.beat_id}'; migrate verified metadata or explicitly set "
                    "allow_legacy_cas_regeneration=True before incurring paid generation"
                )
            if cached is not None:
                cas_hit = True
                raw_source_path = cached
                cached_meta = container.video_cas.read_metadata(effective_cas_key) or {}
                raw_c = cached_meta.get("container")
                if raw_c == "mp4":
                    raw_container_hint = "mp4"
                elif raw_c == "webm":
                    raw_container_hint = "webm"
                elif raw_c == "matroska":
                    raw_container_hint = "matroska"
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
                durable_staged_meta: Path | None = None
                with container.ledger.track_active_job(reservation_id):
                    try:
                        async with bulkheads.jobs:
                            # Atomically claim RESERVED lease BEFORE pre-dispatch preparation
                            # (e.g. local asset upload) so no media leaves the studio without
                            # bulkhead admission and a live lease.
                            pre_claimed = await loop.run_in_executor(
                                container.videogen_db_executor,
                                functools.partial(
                                    container.ledger.claim_reserved_dispatch,
                                    reservation_id,
                                ),
                            )
                            if not pre_claimed:
                                ledger_finalized = True
                                raise RuntimeError(
                                    f"Reservation '{reservation_id}' is no longer RESERVED before "
                                    "preparation; aborting dispatch"
                                )
                            # Run pre-dispatch preparation (e.g. local asset upload / credentials)
                            # BEFORE dispatch_started so failures release credits cleanly.
                            prepared_req = await adapter.prepare_submission(submit_req)
                            # Atomically re-verify & claim RESERVED lease AFTER preparation,
                            # immediately before starting paid provider work.
                            claimed = await loop.run_in_executor(
                                container.videogen_db_executor,
                                functools.partial(
                                    container.ledger.claim_reserved_dispatch,
                                    reservation_id,
                                ),
                            )
                            if not claimed:
                                ledger_finalized = True
                                raise RuntimeError(
                                    f"Reservation '{reservation_id}' is no longer RESERVED after "
                                    "preparation/bulkhead wait; aborting dispatch"
                                )
                            dispatch_started = True
                            submitted = await adapter.submit_job(prepared_req)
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
                            confirmed_zero_spend = (
                                poll_res.actual_cost_usd is not None
                                and poll_res.actual_cost_usd == Decimal("0")
                            )
                            if reported_credits is not None or (
                                poll_res.status == "cancelled" and not confirmed_zero_spend
                            ):
                                reason_str = (
                                    f"terminal_{poll_res.status}_with_reported_cost:"
                                    f"{poll_res.actual_cost_usd}"
                                    if reported_credits is not None
                                    else "terminal_cancelled_without_zero_spend_evidence"
                                )
                                await _record_unknown_outcome_shielded(
                                    container,
                                    reservation_id,
                                    reason=reason_str,
                                    remote_job_id=submitted.remote_job_id,
                                    reported_credits=reported_credits,
                                )
                                ledger_finalized = True
                                raise RuntimeError(
                                    f"Cloud video job '{submitted.remote_job_id}' ended with "
                                    f"status '{poll_res.status}' without confirmed zero spend "
                                    f"(actual_cost_usd={poll_res.actual_cost_usd}); "
                                    "marked UNKNOWN_OUTCOME"
                                )
                            await loop.run_in_executor(
                                container.videogen_db_executor,
                                functools.partial(container.ledger.release, reservation_id),
                            )
                            ledger_finalized = True
                            raise RuntimeError(
                                f"Cloud video job '{submitted.remote_job_id}' ended with status "
                                f"'{poll_res.status}': "
                                f"{poll_res.error or 'provider reported failure'}"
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

                        # Unconditionally refresh WAI intent heartbeat before download
                        dl_extra_updates = (
                            {"download_url_expires_at": poll_res.download_url_expires_at}
                            if poll_res.download_url_expires_at
                            else None
                        )
                        await loop.run_in_executor(
                            container.videogen_db_executor,
                            functools.partial(
                                container.ledger.refresh_intent_heartbeat,
                                reservation_id,
                                remote_job_id=submitted.remote_job_id,
                                poll_cursor=submitted.poll_cursor,
                                extra_updates=dl_extra_updates,
                            ),
                        )

                        def _refresh_download_lease_sync(
                            _res_id: str = reservation_id,
                            _rem_id: str = submitted.remote_job_id,
                            _cursor: dict[str, Any] = submitted.poll_cursor,
                        ) -> bool:
                            refresh_reserved = getattr(
                                container.ledger, "refresh_reserved_heartbeat", None
                            )
                            if callable(refresh_reserved):
                                return bool(
                                    refresh_reserved(
                                        _res_id,
                                        remote_job_id=_rem_id,
                                        poll_cursor=_cursor,
                                    )
                                )
                            row = container.ledger.get_reservation(_res_id)
                            if row is None or row.get("status") != "RESERVED":
                                return False
                            container.ledger.refresh_intent_heartbeat(
                                _res_id,
                                remote_job_id=_rem_id,
                                poll_cursor=_cursor,
                            )
                            return True

                        async def _download_heartbeat_lease() -> bool:
                            return await loop.run_in_executor(
                                container.videogen_db_executor,
                                _refresh_download_lease_sync,
                            )

                        dl_hb_interval_s = min(
                            30.0, max(0.005, float(options.heartbeat_interval_s))
                        )
                        async with _acquire_download_slot_with_heartbeat(
                            bulkheads.downloads,
                            heartbeat_lease=_download_heartbeat_lease,
                            heartbeat_interval_s=dl_hb_interval_s,
                        ):
                            if not await _download_heartbeat_lease():
                                raise VideoDownloadError(
                                    "Download aborted: reservation heartbeat lease lost "
                                    "before transfer"
                                )
                            dl_info = await download_video_with_expiry_retry(
                                poll_res.download_url,
                                dl_tmp,
                                download_url_expires_at=poll_res.download_url_expires_at,
                                resolver=resolver,
                                transport=cdn_transport,
                                shutdown_event=container.shutdown_event,
                                heartbeat_lease=_download_heartbeat_lease,
                                heartbeat_interval_s=dl_hb_interval_s,
                            )

                        dl_container = str(dl_info["container"])
                        if dl_container == "mp4":
                            raw_container_hint = "mp4"
                        elif dl_container == "webm":
                            raw_container_hint = "webm"
                        elif dl_container == "matroska":
                            raw_container_hint = "matroska"
                        ext_map = {"mp4": "mp4", "webm": "webm", "matroska": "mkv"}
                        cas_ext = ext_map.get(dl_container, "mp4")

                        actual_usd: Decimal | None = poll_res.actual_cost_usd
                        actual_credits = (
                            usd_to_canonical_credits(actual_usd)
                            if actual_usd is not None
                            else est_credits
                        )
                        cas_metadata: dict[str, Any] = {
                            "cas_key_version": 2,
                            "provider": adapter.config.id,
                            "model_id": resolved_model_id,
                            "billing_mode": "paid_cloud",
                            "remote_job_id": submitted.remote_job_id,
                            "reservation_id": reservation_id,
                            "settled_credits": actual_credits,
                            "effective_seed": eff_seed,
                            "workflow_hash": wf_hash,
                            "container": dl_container,
                            **v2_inputs,
                        }
                        # Preserve verified download + CAS metadata sidecar in UUID-safe staging
                        # BEFORE commit so CAS publish failures recover provenance at 0 submits.
                        staging_dir.mkdir(parents=True, exist_ok=True)
                        stage_token = uuid.uuid4().hex
                        durable_staged = (
                            staging_dir / f"{effective_cas_key}.{stage_token}.{cas_ext}"
                        )
                        durable_staged_meta = (
                            staging_dir / f"{effective_cas_key}.{stage_token}.meta.json"
                        )
                        os.replace(dl_tmp, durable_staged)
                        _write_staged_sidecar_atomic(durable_staged_meta, cas_metadata)

                        # Atomically require live RESERVED lease & settle BEFORE CAS publish
                        # (keeps UNKNOWN_OUTCOME reconciliation separate from live settlement).
                        commit_fut = loop.run_in_executor(
                            container.videogen_db_executor,
                            functools.partial(
                                container.ledger.commit_reserved,
                                reservation_id,
                                actual_credits,
                            ),
                        )
                        await asyncio.shield(commit_fut)
                        ledger_finalized = True

                        raw_source_path = container.video_cas.put_file(
                            effective_cas_key,
                            durable_staged,
                            ext=cas_ext,
                            metadata=cas_metadata,
                        )
                        durable_staged.unlink(missing_ok=True)
                        durable_staged_meta.unlink(missing_ok=True)
                        credits_spent = actual_credits
                        paid_cloud_used = True
                    except BaseException as exc:
                        if not ledger_finalized:
                            if not dispatch_started:
                                # Provider submission never began: release cleanly.
                                done_fut: asyncio.Future[str] = loop.create_future()
                                done_fut.set_result(reservation_id)
                                rel_task = _spawn_retained_cleanup(
                                    _cleanup_cancelled_reservation(done_fut, container, loop)
                                )
                                if not isinstance(exc, asyncio.CancelledError):
                                    await asyncio.shield(rel_task)
                                raise
                            err_reason = (
                                f"{type(exc).__name__}: {sanitize_exception_message(exc)[:160]}"
                            )
                            rem_id = submitted.remote_job_id if submitted else None
                            rep_cr = (
                                usd_to_canonical_credits(poll_res.actual_cost_usd)
                                if poll_res is not None
                                and poll_res.actual_cost_usd is not None
                                and poll_res.actual_cost_usd > Decimal("0")
                                else None
                            )
                            if commit_fut is not None:
                                # Keep durable_staged on disk (gated on COMMITTED in recovery)
                                # and let a retained task await commit_fut before UNKNOWN_OUTCOME.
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
                            container_hint=raw_container_hint,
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
                staged_mp4 = out_dir / f".{dec.beat_id}.{uuid.uuid4().hex}.noqa_staged.mp4"
                staged_anchors = (
                    out_dir / f".{dec.beat_id}.{uuid.uuid4().hex}.noqa_staged_anchors.json"
                )
                noqa_norm_fut: asyncio.Future[Any] | None = None
                try:
                    noqa_norm_fut = loop.run_in_executor(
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
                            container_hint=raw_container_hint,
                            ffmpeg_bin=options.ffmpeg_bin,
                            ffprobe_bin=options.ffprobe_bin,
                        ),
                    )
                    await asyncio.shield(noqa_norm_fut)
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
                    _publish_artifact_bundle(
                        [
                            (staged_mp4, plate_mp4),
                            (staged_anchors, anchors_json),
                        ],
                        lock_path=staging_dir / f"{dec.beat_id}.publish.lock",
                        remove_paths=(qa_json,),
                    )
                    plate_written = True
                    anchors_written = True
                finally:
                    if noqa_norm_fut is not None and not noqa_norm_fut.done():
                        _spawn_retained_cleanup(
                            _cleanup_staged_after_futures(
                                [noqa_norm_fut],
                                (staged_mp4, staged_anchors),
                            )
                        )
                    else:
                        staged_mp4.unlink(missing_ok=True)
                        staged_anchors.unlink(missing_ok=True)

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
