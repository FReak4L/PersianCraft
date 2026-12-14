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
import hashlib
import hmac
import inspect
import json
import math
import os
import re
import shutil
import stat as stat_mod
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
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from persiancraft.core.container import StudioContainer
from persiancraft.core.domain import CharacterSheetSpec, PluginKind
from persiancraft.core.ledger import QuotaCapExceededError, usd_to_canonical_credits
from persiancraft.core.security import (
    SecurityViolationError,
    redact_secrets,
    sanitize_exception_message,
    validate_external_url,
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
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter, resolve_keyframe_cost_usd
from persiancraft.providers.video_gen.cas import (
    build_video_cas_input_fingerprint,
    compute_conditioning_digests,
    compute_legacy_video_cas_key_v1,
    compute_legacy_video_cas_key_v2,
    compute_normalized_plate_key,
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
    VideoProviderConfig,
    clamp_billed_duration_sec,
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
    RoutedBeatDecision,
    _resolve_config_model_id,
    route_manifest_beats,
)

HEARTBEAT_INTERVAL_S: float = 60.0
DEFAULT_POLL_TIMEOUT_S: float = 900.0
_HTTPS_ONLY_PORTS: frozenset[int] = frozenset({443})
_RETAINED_CLEANUP_TASKS: set[asyncio.Task[Any]] = set()


class _UnexpectedBeatCancellationError(RuntimeError):
    """Raised when a TaskGroup beat child is cancelled without outer task cancellation."""


class _PrimaryBeatDependencyError(RuntimeError):
    """Raised when a deduplicated beat wakes up after its primary beat failed."""


class RunCreditBudgetExceededError(QuotaCapExceededError):
    """Raised when live video dispatch would exceed the operator's remaining run credit limit."""

    def __init__(self, message: str, *, details: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details: dict[str, Any] = dict(details) if details is not None else {}


class _RunCreditBudgetTracker:
    """Atomic lock-protected remaining run-credit ceiling shared across concurrent beats."""

    def __init__(self, max_credits: int) -> None:
        if isinstance(max_credits, bool) or not isinstance(max_credits, int) or max_credits < 0:
            raise ValueError("max_run_credits must be a non-negative integer")
        self._lock = asyncio.Lock()
        self._paid_dispatch_lock = asyncio.Lock()
        self._max_credits = int(max_credits)
        self._reserved_or_committed = 0

    @contextlib.asynccontextmanager
    async def paid_dispatch_slot(self) -> AsyncGenerator[None]:
        """Serialize paid-cloud dispatches under a run credit cap so overages block later beats."""
        async with self._paid_dispatch_lock:
            yield

    async def try_claim(self, credits: int, *, beat_id: str) -> None:
        if credits <= 0:
            return
        async with self._lock:
            projected = self._reserved_or_committed + credits
            if projected > self._max_credits:
                raise RunCreditBudgetExceededError(
                    f"Video beat '{beat_id}' requires {credits} credits "
                    f"(projected {projected} > remaining run limit {self._max_credits})",
                    details={
                        "beat_id": beat_id,
                        "requested_credits": credits,
                        "reserved_or_committed_credits": self._reserved_or_committed,
                        "projected_credits": projected,
                        "max_run_credits": self._max_credits,
                    },
                )
            self._reserved_or_committed = projected

    async def refund_released(self, credits: int) -> None:
        """Refund credits ONLY when a reservation was cleanly RELEASED (never dispatched)."""
        if credits <= 0:
            return
        async with self._lock:
            self._reserved_or_committed = max(0, self._reserved_or_committed - credits)

    async def record_committed_excess(self, claimed_credits: int, actual_credits: int) -> None:
        """Account for any provider-billed overage above estimate; never refund on COMMITTED."""
        excess = actual_credits - claimed_credits
        if excess <= 0:
            return
        async with self._lock:
            self._reserved_or_committed += excess


def _resolve_billed_duration_sec(
    cfg: VideoProviderConfig,
    model_id: str,
    req: VideoGenRequest,
) -> float | None:
    """Resolve billed duration from the provider's rate card to match adapter submission."""
    try:
        norm_mid = BaseVideoGenAdapter._validate_url_path_model_id(model_id)
    except SecurityViolationError:
        norm_mid = model_id.strip().lstrip("/")
    pricing = cfg.pricing.get(norm_mid) or cfg.pricing.get(model_id)
    try:
        billed_dur, _ = clamp_billed_duration_sec(
            req.duration_sec,
            pricing,
            model_id=norm_mid or model_id,
        )
        return billed_dur
    except ValueError:
        return float(req.duration_sec)


def _is_legacy_duration_compatible(
    requested_duration_sec: float,
    billed_duration_sec: float | None,
) -> bool:
    """Return True iff legacy unquantized duration agrees with current billed duration."""
    if billed_duration_sec is None:
        return True
    return abs(float(requested_duration_sec) - float(billed_duration_sec)) <= 1e-3


def _staged_meta_duration_compatible(
    sidecar_meta: Mapping[str, Any],
    expected_billed_duration_sec: float | None,
) -> bool:
    """Reject staged legacy clips whose recorded duration contradicts expected billed duration."""
    if expected_billed_duration_sec is None:
        return True
    try:
        expected = float(expected_billed_duration_sec)
    except (TypeError, ValueError, OverflowError):
        return False
    if not math.isfinite(expected) or expected <= 0:
        return False
    for field_name in ("billed_duration_sec", "duration_sec", "duration_s_3dp"):
        raw_dur = sidecar_meta.get(field_name)
        if raw_dur is None:
            continue
        if isinstance(raw_dur, bool):
            return False
        try:
            recorded = float(raw_dur)
        except (TypeError, ValueError, OverflowError):
            return False
        if not math.isfinite(recorded) or abs(recorded - expected) > 1e-3:
            return False
    return True


def _normalized_receipt_matches_blob(blob_path: Path, receipt: Any) -> bool:
    """Return True iff `receipt` is a PASS QA dict whose `artifact.sha256` matches `blob_path`."""
    if not isinstance(receipt, Mapping) or receipt.get("verdict") != "PASS":
        return False
    artifact = receipt.get("artifact")
    if not isinstance(artifact, Mapping):
        return False
    raw_sha = artifact.get("sha256")
    if not isinstance(raw_sha, str):
        return False
    expected_sha = raw_sha.strip().lower()
    if len(expected_sha) != 64 or any(c not in "0123456789abcdef" for c in expected_sha):
        return False
    try:
        actual_sha = _sha256_file_bytes(blob_path)
    except OSError:
        return False
    return hmac.compare_digest(expected_sha, actual_sha)


def _extract_meta_seed(meta: Mapping[str, Any] | None) -> int | None:
    """Return recorded integer seed (`effective_seed` or `seed`) from metadata if present."""
    if not isinstance(meta, Mapping):
        return None
    for field_name in ("effective_seed", "seed"):
        raw = meta.get(field_name)
        if isinstance(raw, int) and not isinstance(raw, bool):
            return raw
    return None


def _detect_unverified_legacy_v1(
    *,
    container: StudioContainer,
    legacy_v1_key: str | None,
    cas_key: str,
    expected_v2_inputs: Mapping[str, Any],
    staging_dir: Path | None = None,
) -> str | None:
    """Detect an unverified pre-v2 stored or staged entry even when duration blocks migration."""
    if not legacy_v1_key or legacy_v1_key == cas_key:
        return None
    stored_v1 = container.video_cas.lookup(legacy_v1_key)
    if stored_v1 is not None:
        v1_meta = container.video_cas.read_metadata(legacy_v1_key) or {}
        if not container.video_cas._legacy_meta_matches_v2_inputs(v1_meta, expected_v2_inputs):
            return "legacy_v1_unverified"
    if staging_dir is not None and staging_dir.is_dir():
        staged_v1 = _find_recoverable_staged_clip(staging_dir, legacy_v1_key, container)
        if staged_v1 is not None and not container.video_cas._legacy_meta_matches_v2_inputs(
            staged_v1[4], expected_v2_inputs
        ):
            return "legacy_v1_staged_unverified"
    return None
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
    max_run_credits: int | None = None


def _resolve_manifest_local_ref(raw_ref: str, *, base_dir: Path | None) -> str:
    """Resolve manifest-relative local refs against `base_dir`, leaving HTTP(S) URLs untouched."""
    cleaned = raw_ref.strip()
    if not cleaned or cleaned.lower().startswith(("http://", "https://")):
        return cleaned
    if base_dir is not None:
        candidate = Path(cleaned)
        if not candidate.is_absolute():
            return str(base_dir / candidate)
    return cleaned


_CHARACTER_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])@([A-Za-z0-9_-]{1,64})(?![A-Za-z0-9_-])"
)


def _guess_image_mime(ref: str) -> str:
    low = ref.lower().split("?", 1)[0]
    if low.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if low.endswith(".webp"):
        return "image/webp"
    return "image/png"


def _resolve_character_ref_safe(raw_ref: str, *, base_dir: Path | None) -> str:
    cleaned = raw_ref.strip()
    if not cleaned or cleaned.lower().startswith(("http://", "https://")):
        return cleaned
    if base_dir is not None:
        p = Path(cleaned)
        resolved = p.resolve() if p.is_absolute() else (base_dir / p).resolve()
        if not resolved.is_relative_to(base_dir.resolve()):
            raise SecurityViolationError(
                f"Character reference image escapes manifest base_dir: {raw_ref!r}"
            )
        return str(resolved)
    return cleaned


def resolve_character_sheets_for_shot(
    prompt: str,
    *,
    character_sheets: Mapping[str, CharacterSheetSpec | Mapping[str, Any]] | None,
    explicit_character_ids: Sequence[str] = (),
    base_dir: Path | None = None,
    existing_conditioning: Sequence[ConditioningInput] = (),
    negative_prompt: str = "",
) -> tuple[str, list[ConditioningInput], str]:
    """Expand ``@<character_id>`` mentions into consistent descriptors and reference images."""
    conditioning = list(existing_conditioning)
    if not character_sheets:
        return prompt, conditioning, negative_prompt

    sheets: dict[str, CharacterSheetSpec] = {}
    for cid, raw in character_sheets.items():
        if isinstance(raw, CharacterSheetSpec):
            sheets[cid] = raw
        elif isinstance(raw, Mapping):
            payload = dict(raw)
            payload.setdefault("id", str(cid))
            sheets[str(cid)] = CharacterSheetSpec.model_validate(payload)

    ordered_ids: list[str] = []
    for match in _CHARACTER_MENTION_RE.finditer(prompt):
        cid = match.group(1)
        if cid in sheets and cid not in ordered_ids:
            ordered_ids.append(cid)
    for raw_cid in explicit_character_ids:
        cid = str(raw_cid).strip().lstrip("@")
        if cid in sheets and cid not in ordered_ids:
            ordered_ids.append(cid)

    if not ordered_ids:
        return prompt, conditioning, negative_prompt

    def _sheet_descriptor(sheet: CharacterSheetSpec) -> str:
        details: list[str] = [sheet.description]
        if sheet.wardrobe:
            details.append(f"wearing {sheet.wardrobe}")
        if sheet.style_tokens:
            details.append(", ".join(sheet.style_tokens))
        return f"{sheet.name} ({'; '.join(details)})"

    mentioned_in_prompt: set[str] = set()

    def _replace_mention(match: re.Match[str]) -> str:
        cid = match.group(1)
        sheet = sheets.get(cid)
        if sheet is None:
            return match.group(0)
        mentioned_in_prompt.add(cid)
        return _sheet_descriptor(sheet)

    expanded_prompt = _CHARACTER_MENTION_RE.sub(_replace_mention, prompt)
    unmentioned_suffixes = [
        _sheet_descriptor(sheets[cid]) for cid in ordered_ids if cid not in mentioned_in_prompt
    ]
    if unmentioned_suffixes:
        expanded_prompt = f"{expanded_prompt}. Characters: {'; '.join(unmentioned_suffixes)}"

    seen_refs = {(c.role, c.ref) for c in conditioning}
    neg_parts = [negative_prompt.strip()] if negative_prompt.strip() else []
    for cid in ordered_ids:
        sheet = sheets[cid]
        for ref_img in sheet.reference_images:
            resolved_ref = _resolve_character_ref_safe(ref_img, base_dir=base_dir)
            key = ("reference_image", resolved_ref)
            if resolved_ref and key not in seen_refs:
                seen_refs.add(key)
                conditioning.append(
                    ConditioningInput(
                        role="reference_image",
                        ref=resolved_ref,
                        mime_type=_guess_image_mime(resolved_ref),
                    )
                )
        if sheet.negative_prompt and sheet.negative_prompt not in neg_parts:
            neg_parts.append(sheet.negative_prompt)

    return expanded_prompt, conditioning, ", ".join(neg_parts)


def _build_shot_request(
    shot: Mapping[str, Any],
    *,
    width: int,
    height: int,
    fps: int,
    base_dir: Path | None = None,
    character_sheets: Mapping[str, CharacterSheetSpec | Mapping[str, Any]] | None = None,
) -> VideoGenRequest:
    raw_mode = str(shot.get("mode") or "t2v").strip().lower()
    mode: VideoGenMode = (
        raw_mode  # type: ignore[assignment]
        if raw_mode in {"t2v", "i2v", "v2v", "flf2v", "extend"}
        else "t2v"
    )
    prompt = str(shot.get("prompt") or f"3D studio cutaway shot {shot['id']}").strip()
    negative_prompt = str(shot.get("negative_prompt") or "")
    conditioning_raw = shot.get("conditioning")
    conditioning: list[ConditioningInput] = []
    if isinstance(conditioning_raw, list):
        for item in conditioning_raw:
            if isinstance(item, Mapping):
                parsed_item = ConditioningInput.model_validate(item)
                resolved_ref = _resolve_manifest_local_ref(parsed_item.ref, base_dir=base_dir)
                if resolved_ref != parsed_item.ref:
                    parsed_item = parsed_item.model_copy(update={"ref": resolved_ref})
                conditioning.append(parsed_item)
    raw_image_path = shot.get("image_path")
    if (
        isinstance(raw_image_path, str)
        and raw_image_path.strip()
        and not any(c.role in {"first_frame", "reference_image"} for c in conditioning)
    ):
        conditioning.append(
            ConditioningInput(
                role="first_frame",
                ref=_resolve_manifest_local_ref(raw_image_path, base_dir=base_dir),
                mime_type="image/png",
            )
        )
    raw_char_ids = shot.get("character_ids")
    explicit_char_ids = (
        [str(c) for c in raw_char_ids] if isinstance(raw_char_ids, (list, tuple)) else []
    )
    prompt, conditioning, negative_prompt = resolve_character_sheets_for_shot(
        prompt,
        character_sheets=character_sheets,
        explicit_character_ids=explicit_char_ids,
        base_dir=base_dir,
        existing_conditioning=conditioning,
        negative_prompt=negative_prompt,
    )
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
        negative_prompt=negative_prompt,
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

    def _refresh_poll_lease_sync() -> bool:
        refresh_reserved = getattr(container.ledger, "refresh_reserved_heartbeat", None)
        if callable(refresh_reserved):
            return bool(
                refresh_reserved(
                    reservation_id,
                    remote_job_id=job.remote_job_id,
                    poll_cursor=job.poll_cursor,
                )
            )
        get_reservation = getattr(container.ledger, "get_reservation", None)
        if callable(get_reservation):
            row = get_reservation(reservation_id)
            if row is None or row.get("status") != "RESERVED":
                return False
        container.ledger.refresh_intent_heartbeat(
            reservation_id,
            remote_job_id=job.remote_job_id,
            poll_cursor=job.poll_cursor,
        )
        return True

    async def _maybe_refresh_heartbeat(now_mono: float) -> None:
        nonlocal last_hb
        if (now_mono - last_hb) >= heartbeat_interval_s:
            hb_remaining = max(0.05, deadline - time.monotonic())
            lease_ok = await asyncio.wait_for(
                loop.run_in_executor(
                    container.videogen_db_executor,
                    _refresh_poll_lease_sync,
                ),
                timeout=hb_remaining,
            )
            if not lease_ok:
                raise RuntimeError(
                    f"Polling aborted: reservation '{reservation_id}' heartbeat lease lost"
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
            await _cancel_best_effort()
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
                await _cancel_best_effort()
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
            await _cancel_best_effort()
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
            await _cancel_best_effort()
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


def _check_recoverable_staged_clip_status(
    *,
    staging_dir: Path,
    cas_key: str,
    container: StudioContainer,
    legacy_v2_key: str | None = None,
    legacy_v1_key: str | None = None,
    expected_v2_inputs: Mapping[str, Any] | None = None,
    expected_billed_duration_sec: float | None = None,
    legacy_v2_duration_sec: float | None = None,
    expected_seed: int | None = None,
    legacy_v2_seed: int | None = None,
) -> str:
    """Read-only eligibility check matching `_recover_staged_clip_to_cas` for preflight."""
    if not staging_dir.is_dir():
        return "miss"
    if _find_recoverable_staged_clip(staging_dir, cas_key, container) is not None:
        return "recoverable_v2"
    legacy_dur_ok = (
        legacy_v2_duration_sec is None
        or _is_legacy_duration_compatible(legacy_v2_duration_sec, expected_billed_duration_sec)
    )
    if legacy_dur_ok and legacy_v2_key and legacy_v2_key != cas_key:
        v2_rec = _find_recoverable_staged_clip(staging_dir, legacy_v2_key, container)
        if v2_rec is not None and _staged_meta_duration_compatible(
            v2_rec[4], expected_billed_duration_sec
        ):
            sidecar_seed = _extract_meta_seed(v2_rec[4])
            effective_legacy_seed = legacy_v2_seed if legacy_v2_seed is not None else sidecar_seed
            if (
                expected_seed is not None
                and (
                    (effective_legacy_seed is not None and effective_legacy_seed != expected_seed)
                    or (sidecar_seed is not None and sidecar_seed != expected_seed)
                )
            ):
                return "recoverable_legacy_v2_in_place"
            return "recoverable_legacy_v2"
    if legacy_dur_ok and legacy_v1_key and legacy_v1_key not in {cas_key, legacy_v2_key}:
        v1_rec = _find_recoverable_staged_clip(staging_dir, legacy_v1_key, container)
        if v1_rec is not None and _staged_meta_duration_compatible(
            v1_rec[4], expected_billed_duration_sec
        ):
            v1_sidecar_seed = _extract_meta_seed(v1_rec[4])
            v1_seed_ok = expected_seed is None or (
                (legacy_v2_seed is None or legacy_v2_seed == expected_seed)
                and (v1_sidecar_seed is None or v1_sidecar_seed == expected_seed)
            )
            if (
                expected_v2_inputs
                and container.video_cas._legacy_meta_matches_v2_inputs(
                    v1_rec[4], expected_v2_inputs
                )
                and v1_seed_ok
            ):
                return "recoverable_v1"
            return "legacy_v1_staged_unverified"
    return "miss"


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
    legacy_v2_key: str | None = None,
    expected_v2_inputs: Mapping[str, Any] | None = None,
    expected_billed_duration_sec: float | None = None,
    legacy_v2_duration_sec: float | None = None,
    legacy_v2_seed: int | None = None,
) -> tuple[Path | None, str]:
    """Promote a settled (COMMITTED) durable staged download into CAS if present.

    Returns `(cached_path, status)` where `status` is one of:
    - `"recovered_v2"`: v2 staged clip recovered into CAS (including seed-matching Wave 3 v2).
    - `"legacy_v2_hit"`: Wave 3 v2 staged clip with a different derived seed recovered in-place
      under `legacy_v2_key` without copying under `cas_key`.
    - `"recovered_v1"`: legacy v1 staged clip verified against `expected_v2_inputs` and promoted.
    - `"legacy_v1_staged_unverified"`: legacy v1 committed staged clip exists without verifiable
      v2 inputs; callers must require explicit `allow_legacy_cas_regeneration` before paid spend.
    - `"miss"`: no matching committed staged clip found.
    """
    recovered = await loop.run_in_executor(
        container.videogen_db_executor,
        functools.partial(_find_recoverable_staged_clip, staging_dir, cas_key, container),
    )
    recovered_from_legacy_v2 = False
    recovered_from_v1 = False
    legacy_dur_ok = (
        legacy_v2_duration_sec is None
        or _is_legacy_duration_compatible(legacy_v2_duration_sec, expected_billed_duration_sec)
    )
    if recovered is None and legacy_dur_ok and legacy_v2_key and legacy_v2_key != cas_key:
        v2_rec = await loop.run_in_executor(
            container.videogen_db_executor,
            functools.partial(_find_recoverable_staged_clip, staging_dir, legacy_v2_key, container),
        )
        if v2_rec is not None and _staged_meta_duration_compatible(
            v2_rec[4], expected_billed_duration_sec
        ):
            recovered = v2_rec
            recovered_from_legacy_v2 = True
    if (
        recovered is None
        and legacy_dur_ok
        and legacy_v1_key
        and legacy_v1_key not in {cas_key, legacy_v2_key}
    ):
        v1_rec = await loop.run_in_executor(
            container.videogen_db_executor,
            functools.partial(_find_recoverable_staged_clip, staging_dir, legacy_v1_key, container),
        )
        if v1_rec is not None and _staged_meta_duration_compatible(
            v1_rec[4], expected_billed_duration_sec
        ):
            v1_sidecar_seed = _extract_meta_seed(v1_rec[4])
            v1_seed_ok = (legacy_v2_seed is None or legacy_v2_seed == effective_seed) and (
                v1_sidecar_seed is None or v1_sidecar_seed == effective_seed
            )
            if (
                expected_v2_inputs
                and container.video_cas._legacy_meta_matches_v2_inputs(
                    v1_rec[4], expected_v2_inputs
                )
                and v1_seed_ok
            ):
                recovered = v1_rec
                recovered_from_v1 = True
            else:
                return None, "legacy_v1_staged_unverified"
    if recovered is None:
        return None, "miss"
    staged_file, sidecar_path, staged_res_id, staged_ext, sidecar_meta = recovered
    sidecar_seed = _extract_meta_seed(sidecar_meta)
    in_place_legacy_v2 = False
    target_cas_key = cas_key
    target_seed = effective_seed
    if recovered_from_legacy_v2 and legacy_v2_key is not None:
        actual_legacy_seed = sidecar_seed if sidecar_seed is not None else legacy_v2_seed
        if (legacy_v2_seed is not None and legacy_v2_seed != effective_seed) or (
            sidecar_seed is not None and sidecar_seed != effective_seed
        ):
            in_place_legacy_v2 = True
            target_cas_key = legacy_v2_key
            if actual_legacy_seed is not None:
                target_seed = actual_legacy_seed
    merged_meta: dict[str, Any] = {
        "cas_key_version": 2,
        "provider": provider_id,
        "model_id": model_id,
        "billing_mode": "paid_cloud",
        "reservation_id": staged_res_id,
        "effective_seed": target_seed,
        "workflow_hash": workflow_hash,
    }
    if expected_billed_duration_sec is not None:
        merged_meta["billed_duration_sec"] = float(expected_billed_duration_sec)
    if expected_v2_inputs:
        merged_meta.update(dict(expected_v2_inputs))
    merged_meta.update(sidecar_meta)
    merged_meta["provider"] = str(merged_meta.get("provider") or provider_id)
    merged_meta["model_id"] = str(merged_meta.get("model_id") or model_id)
    merged_meta["billing_mode"] = "paid_cloud"
    merged_meta["reservation_id"] = staged_res_id
    merged_meta["recovered_from_staging"] = True
    merged_meta["effective_seed"] = target_seed
    if expected_billed_duration_sec is not None:
        merged_meta["billed_duration_sec"] = float(expected_billed_duration_sec)
    if recovered_from_legacy_v2 and legacy_v2_key and not in_place_legacy_v2:
        merged_meta["migrated_from_v2_key"] = legacy_v2_key
    if recovered_from_v1 and legacy_v1_key:
        merged_meta["migrated_from_v1_key"] = legacy_v1_key
    cached = container.video_cas.put_file(
        target_cas_key,
        staged_file,
        ext=staged_ext,
        metadata=merged_meta,
    )
    staged_file.unlink(missing_ok=True)
    if sidecar_path is not None:
        sidecar_path.unlink(missing_ok=True)
    if in_place_legacy_v2:
        return cached, "legacy_v2_hit"
    return cached, ("recovered_v1" if recovered_from_v1 else "recovered_v2")


def _iter_committed_staged_receipts(
    staging_dir: Path,
    container: StudioContainer,
) -> list[tuple[str, dict[str, Any]]]:
    """Return `(cas_key, sidecar_meta)` pairs for staged `.meta.json` rows confirmed COMMITTED."""
    if not staging_dir.is_dir():
        return []
    committed: list[tuple[str, dict[str, Any]]] = []
    for sidecar in sorted(staging_dir.glob("*.meta.json")):
        if sidecar.name.endswith(".tmp") or not sidecar.is_file():
            continue
        stem = sidecar.name[: -len(".meta.json")]
        parts = stem.split(".")
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        staged_cas_key = parts[0].strip().lower()
        try:
            loaded = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(loaded, dict):
            continue
        staged_res_id = str(loaded.get("reservation_id") or "").strip()
        if staged_res_id and container.ledger.is_confirmed_committed(staged_res_id):
            committed.append((staged_cas_key, loaded))
    return committed


async def _pre_recover_settled_staged_clips(
    candidates: list[BeatRoutingCandidate],
    *,
    staging_dir: Path,
    catalog: VideoProvidersCatalog,
    container: StudioContainer,
    loop: asyncio.AbstractEventLoop,
    adapters: Mapping[str, BaseVideoGenAdapter] | None = None,
) -> None:
    """Promote settled paid staged clips into CAS BEFORE paid-slot routing runs."""
    if not staging_dir.is_dir():
        return

    committed_receipts = await loop.run_in_executor(
        container.videogen_db_executor,
        functools.partial(_iter_committed_staged_receipts, staging_dir, container),
    )
    receipts_by_beat: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    untagged_receipts: list[tuple[str, dict[str, Any]]] = []
    for staged_key, meta in committed_receipts:
        raw_bid = str(meta.get("beat_id") or "").strip()
        if raw_bid:
            receipts_by_beat.setdefault(raw_bid, []).append((staged_key, meta))
        else:
            untagged_receipts.append((staged_key, meta))

    hint_by_idx: dict[int, RoutedBeatDecision] = {}
    if candidates:
        uncapped_policy = catalog.routing_policy.model_copy(
            update={
                "max_ai_beats_per_project": max(
                    catalog.routing_policy.max_ai_beats_per_project,
                    len(candidates),
                )
            }
        )
        with contextlib.suppress(ValueError):
            hint_decisions = route_manifest_beats(
                candidates,
                policy=uncapped_policy,
                providers=catalog.providers,
                cas=None,
                adapters=adapters,
            )
            for idx, h_dec in enumerate(hint_decisions):
                hint_by_idx[idx] = h_dec

    valid_modes: dict[str, VideoGenMode] = {
        "t2v": "t2v",
        "i2v": "i2v",
        "v2v": "v2v",
        "flf2v": "flf2v",
        "extend": "extend",
    }
    attempted_keys: set[str] = set()

    def _append_unique_target(
        targets_list: list[tuple[str, str, VideoGenMode, str | None, str | None]],
        seen_set: set[tuple[str, str, VideoGenMode, str | None, str | None]],
        pid: str,
        mid: str,
        mode: VideoGenMode,
        kf_prov: str | None = None,
        kf_model: str | None = None,
    ) -> None:
        key_t = (pid, mid, mode, kf_prov, kf_model)
        if key_t not in seen_set:
            seen_set.add(key_t)
            targets_list.append(key_t)

    for idx, cand in enumerate(candidates):
        targets: list[tuple[str, str, VideoGenMode, str | None, str | None]] = []
        seen_targets: set[tuple[str, str, VideoGenMode, str | None, str | None]] = set()

        # 1. Dynamic / uncapped routed target (handles provider_id="auto" + Keyframe->I2V mode)
        hint_dec = hint_by_idx.get(idx)
        if hint_dec is not None:
            h_cfg = catalog.providers.get(hint_dec.assigned_provider)
            if h_cfg is not None and h_cfg.billing_mode == "paid_cloud":
                _append_unique_target(
                    targets,
                    seen_targets,
                    hint_dec.assigned_provider,
                    hint_dec.model_id,
                    hint_dec.effective_mode or cand.request.mode,
                    hint_dec.keyframe_provider_id,
                    hint_dec.keyframe_model_id,
                )

        # 2. Explicit provider (or legacy default_cloud_provider when not "auto")
        raw_req_prov = (cand.requested_provider or "").strip()
        if raw_req_prov.lower() != "auto":
            target_id = raw_req_prov or catalog.routing_policy.default_cloud_provider.strip()
            cfg = catalog.providers.get(target_id)
            if cfg is not None and cfg.billing_mode == "paid_cloud":
                _append_unique_target(
                    targets,
                    seen_targets,
                    target_id,
                    _resolve_config_model_id(cfg, cand.request),
                    cand.request.mode,
                )

        # 3. Committed staged `.meta.json` receipts (by beat_id or untagged), verified by CAS key
        cand_receipts = [*receipts_by_beat.get(cand.beat_id, ()), *untagged_receipts]
        for staged_key, meta in cand_receipts:
            r_prov = str(meta.get("provider") or "").strip()
            r_model = str(meta.get("model_id") or "").strip()
            r_cfg = catalog.providers.get(r_prov)
            if r_cfg is None or r_cfg.billing_mode != "paid_cloud" or not r_model:
                continue
            r_kf_prov = str(meta.get("keyframe_provider_id") or "").strip() or None
            r_kf_model = str(meta.get("keyframe_model_id") or "").strip() or None
            raw_eff_mode = str(meta.get("effective_mode") or "").strip().lower()
            candidate_modes: list[VideoGenMode] = []
            mapped_mode = valid_modes.get(raw_eff_mode)
            if mapped_mode is not None:
                candidate_modes.append(mapped_mode)
            else:
                if r_kf_prov:
                    candidate_modes.append("i2v")
                if cand.request.mode not in candidate_modes:
                    candidate_modes.append(cand.request.mode)
                if cand.request.mode == "t2v" and "i2v" not in candidate_modes:
                    candidate_modes.append("i2v")
            for c_mode in candidate_modes:
                c_req = (
                    cand.request
                    if c_mode == cand.request.mode
                    else cand.request.model_copy(update={"mode": c_mode})
                )
                c_billed_dur = _resolve_billed_duration_sec(r_cfg, r_model, c_req)
                c_v2_key, _ = compute_video_cas_key(
                    provider=r_prov,
                    model_id=r_model,
                    req=c_req,
                    conditioning_sha256s=cand.conditioning_sha256s,
                    workflow_hash=cand.workflow_hash,
                    billed_duration_sec=c_billed_dur,
                    keyframe_provider=r_kf_prov,
                    keyframe_model=r_kf_model,
                )
                c_has_kf = bool(r_kf_prov or r_kf_model)
                c_dur_compat = _is_legacy_duration_compatible(c_req.duration_sec, c_billed_dur)
                matching_keys = {c_v2_key}
                if not c_has_kf and c_dur_compat:
                    c_legacy_v2_key, _ = compute_legacy_video_cas_key_v2(
                        provider=r_prov,
                        model_id=r_model,
                        req=c_req,
                        conditioning_sha256s=cand.conditioning_sha256s,
                        workflow_hash=cand.workflow_hash,
                    )
                    c_legacy_wf = _derive_legacy_shot_workflow_hash_v1(
                        c_req,
                        v2_workflow_hash=cand.workflow_hash,
                    )
                    c_v1_key, _ = compute_legacy_video_cas_key_v1(
                        provider=r_prov,
                        model_id=r_model,
                        req=c_req,
                        conditioning_sha256s=cand.conditioning_sha256s,
                        workflow_hash=c_legacy_wf,
                    )
                    matching_keys.add(c_legacy_v2_key)
                    matching_keys.add(c_v1_key)
                if staged_key in matching_keys:
                    _append_unique_target(
                        targets,
                        seen_targets,
                        r_prov,
                        r_model,
                        c_mode,
                        r_kf_prov,
                        r_kf_model,
                    )
                    break

        for target_id, model_id, eff_mode, kf_prov, kf_model in targets:
            eff_req = (
                cand.request
                if eff_mode == cand.request.mode
                else cand.request.model_copy(update={"mode": eff_mode})
            )
            t_cfg = catalog.providers.get(target_id)
            t_billed_dur = (
                _resolve_billed_duration_sec(t_cfg, model_id, eff_req)
                if t_cfg is not None
                else None
            )
            paid_cas_key, eff_seed = compute_video_cas_key(
                provider=target_id,
                model_id=model_id,
                req=eff_req,
                conditioning_sha256s=cand.conditioning_sha256s,
                workflow_hash=cand.workflow_hash,
                billed_duration_sec=t_billed_dur,
                keyframe_provider=kf_prov,
                keyframe_model=kf_model,
            )
            if paid_cas_key in attempted_keys:
                continue
            attempted_keys.add(paid_cas_key)
            has_kf_recipe = bool(kf_prov or kf_model)
            dur_compat = _is_legacy_duration_compatible(eff_req.duration_sec, t_billed_dur)
            legacy_v2_key: str | None = None
            legacy_v2_seed: int | None = None
            legacy_v1_key: str | None = None
            if not has_kf_recipe and dur_compat:
                legacy_v2_key, legacy_v2_seed = compute_legacy_video_cas_key_v2(
                    provider=target_id,
                    model_id=model_id,
                    req=eff_req,
                    conditioning_sha256s=cand.conditioning_sha256s,
                    workflow_hash=cand.workflow_hash,
                )
                legacy_wf_hash = _derive_legacy_shot_workflow_hash_v1(
                    eff_req,
                    v2_workflow_hash=cand.workflow_hash,
                )
                legacy_v1_key, _ = compute_legacy_video_cas_key_v1(
                    provider=target_id,
                    model_id=model_id,
                    req=eff_req,
                    conditioning_sha256s=cand.conditioning_sha256s,
                    workflow_hash=legacy_wf_hash,
                )
            v2_inputs = build_video_cas_input_fingerprint(eff_req)
            key_lock = container.video_cas.get_key_lock(paid_cas_key)
            async with key_lock:
                existing, _ = container.video_cas.lookup_or_migrate_v1(
                    paid_cas_key,
                    legacy_v1_key=legacy_v1_key,
                    legacy_v2_key=legacy_v2_key,
                    expected_v2_inputs=v2_inputs,
                    expected_billed_duration_sec=t_billed_dur,
                    legacy_v2_duration_sec=eff_req.duration_sec,
                    expected_seed=eff_seed,
                    legacy_v2_seed=legacy_v2_seed,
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
                    legacy_v2_key=legacy_v2_key,
                    expected_v2_inputs=v2_inputs,
                    expected_billed_duration_sec=t_billed_dur,
                    legacy_v2_duration_sec=eff_req.duration_sec,
                    legacy_v2_seed=legacy_v2_seed,
                )


def _sha256_file_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _collect_video_adapters(container: StudioContainer) -> dict[str, BaseVideoGenAdapter]:
    """Return registered `BaseVideoGenAdapter` instances keyed by provider ID."""
    adapters: dict[str, BaseVideoGenAdapter] = {}
    for manifest in container.registry.list_manifests(kind=PluginKind.MEDIA, enabled_only=False):
        plugin = container.registry.get(manifest.id)
        if isinstance(plugin, BaseVideoGenAdapter):
            adapters[plugin.config.id] = plugin
    return adapters


def _estimate_keyframe_cost_usd(
    kf_adapter: BaseVideoGenAdapter,
    kf_model_id: str | None,
    dec: RoutedBeatDecision,
) -> Decimal:
    """Estimate 1 MP FLUX Schnell keyframe USD cost from decision, rate card, or safe default."""
    raw_dec_usd = dec.keyframe_cost_usd
    if isinstance(raw_dec_usd, Decimal) and raw_dec_usd.is_finite() and raw_dec_usd > Decimal("0"):
        return raw_dec_usd.quantize(Decimal("0.000001"))
    return resolve_keyframe_cost_usd(kf_adapter.config, kf_model_id).quantize(Decimal("0.000001"))


def _sanitize_persisted_url(raw_url: str | None) -> str:
    """Strip userinfo, query parameters, and fragments and redact secrets before persistence."""
    if not raw_url or not raw_url.strip():
        return ""
    parsed = urlparse(raw_url.strip())
    scheme = (parsed.scheme or "https").lower()
    host = parsed.hostname or ""
    if not host:
        return ""
    host_fmt = f"[{host}]" if ":" in host else host
    port_part = ""
    try:
        if parsed.port is not None and parsed.port != 443:
            port_part = f":{parsed.port}"
    except ValueError:
        port_part = ""
    return redact_secrets(f"{scheme}://{host_fmt}{port_part}{parsed.path or ''}")


def _parse_keyframe_output(
    raw_result: Any,
    *,
    default_cost_usd: Decimal,
    resolver: Callable[[str], Iterable[str]] | None = None,
) -> tuple[str, Decimal, Decimal | None]:
    """Normalize `generate_keyframe()` output to `(image_url, settlement_usd, reported_usd)`.

    `reported_usd` is populated ONLY from explicit actual provider-charge fields
    (`actual_cost_usd` / `reported_cost_usd`), NEVER from local pricing estimates
    (`cost_usd`); `settlement_usd` uses reported -> local estimate -> `default_cost_usd`
    for conservative settlement without fabricating provider-reported reconciliation evidence.
    """
    image_url = ""
    raw_reported_cost: Any = None
    raw_estimated_cost: Any = None
    if isinstance(raw_result, str):
        image_url = raw_result.strip()
    elif isinstance(raw_result, tuple) and len(raw_result) >= 1:
        image_url = str(raw_result[0] or "").strip()
        if len(raw_result) >= 2:
            raw_estimated_cost = raw_result[1]
    elif isinstance(raw_result, Mapping):
        image_url = str(
            raw_result.get("image_url")
            or raw_result.get("url")
            or raw_result.get("image_path")
            or ""
        ).strip()
        raw_reported_cost = raw_result.get("actual_cost_usd")
        if raw_reported_cost is None:
            raw_reported_cost = raw_result.get("reported_cost_usd")
        raw_estimated_cost = raw_result.get("cost_usd")
    else:
        image_url = str(
            getattr(raw_result, "image_url", None)
            or getattr(raw_result, "url", None)
            or getattr(raw_result, "image_path", None)
            or ""
        ).strip()
        raw_reported_cost = getattr(raw_result, "actual_cost_usd", None)
        if raw_reported_cost is None:
            raw_reported_cost = getattr(raw_result, "reported_cost_usd", None)
        raw_estimated_cost = getattr(raw_result, "cost_usd", None)

    if not image_url:
        raise RuntimeError("Keyframe provider generate_keyframe() returned an empty image URL")

    image_url = validate_external_url(
        image_url,
        resolver=resolver,
        allowed_ports=_HTTPS_ONLY_PORTS,
    )

    def _parse_nonneg_usd(raw_val: Any) -> Decimal | None:
        if raw_val is None or isinstance(raw_val, bool):
            return None
        try:
            parsed = Decimal(str(raw_val))
            if parsed.is_finite() and parsed >= Decimal("0"):
                return parsed.quantize(Decimal("0.000001"))
        except (InvalidOperation, DecimalException, ValueError, OverflowError):
            pass
        return None

    reported_usd = _parse_nonneg_usd(raw_reported_cost)
    estimated_usd = _parse_nonneg_usd(raw_estimated_cost)
    settlement_usd = (
        reported_usd
        if reported_usd is not None
        else (estimated_usd if estimated_usd is not None else default_cost_usd)
    )
    return image_url, settlement_usd, reported_usd


async def _invoke_generate_keyframe(
    kf_adapter: BaseVideoGenAdapter,
    req: VideoGenRequest,
    *,
    kf_model_id: str | None,
) -> Any:
    """Invoke `kf_adapter.generate_keyframe(...)` matching its declared parameter signature."""
    gen_fn = getattr(kf_adapter, "generate_keyframe", None)
    if not callable(gen_fn):
        raise RuntimeError(
            f"Keyframe provider '{kf_adapter.config.id}' does not implement generate_keyframe()"
        )
    sig = inspect.signature(gen_fn)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    pos_params = [
        p
        for p in params.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    if pos_params and pos_params[0].name in {"req", "request"}:
        kwargs: dict[str, Any] = {}
        if kf_model_id and ("model_id" in params or has_var_kw):
            kwargs["model_id"] = kf_model_id
        res = gen_fn(req, **kwargs)
    else:
        candidate_kwargs: dict[str, Any] = {
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "width": req.width,
            "height": req.height,
            "aspect_ratio": req.aspect_ratio,
            "seed": req.seed,
        }
        if kf_model_id:
            candidate_kwargs["model_id"] = kf_model_id
        filtered = (
            candidate_kwargs
            if has_var_kw
            else {k: v for k, v in candidate_kwargs.items() if k in params}
        )
        res = gen_fn(**filtered)
    return await res if inspect.isawaitable(res) else res


def _rebind_cas_verified_receipt(
    receipt: Mapping[str, Any],
    *,
    staged_plate: Path,
    final_plate: Path,
) -> dict[str, Any]:
    """Rebind a verified QA receipt to `final_plate`, reconciling CAS LRU `os.utime` bumps."""
    from datetime import UTC, datetime

    updated = dict(receipt)
    try:
        staged_mtime = datetime.fromtimestamp(staged_plate.stat().st_mtime, UTC)
        raw_created = updated.get("created_utc")
        created_dt = (
            datetime.fromisoformat(raw_created) if isinstance(raw_created, str) else None
        )
        if created_dt is not None and created_dt.tzinfo is None:
            created_dt = created_dt.replace(tzinfo=UTC)
        if created_dt is None or staged_mtime > created_dt:
            updated["created_utc"] = staged_mtime.isoformat()
    except (OSError, ValueError):
        pass
    return rebind_receipt_artifact(updated, final_plate)


async def _normalize_and_publish_plate(
    *,
    raw_source_path: Path,
    raw_container_hint: Literal["mp4", "webm", "matroska"] | None,
    norm_raw_key: str,
    beat_id: str,
    subject_id: str,
    provider_id: str,
    routing_reason: str,
    cas_hit: bool,
    effective_seed: int,
    fps: int,
    width: int,
    height: int,
    n_frames: int,
    duration_s: float,
    tail_pad_sec: float = 0.0,
    out_dir: Path,
    staging_dir: Path,
    plate_mp4: Path,
    anchors_json: Path,
    qa_json: Path,
    options: PlateBridgeOptions,
    container: StudioContainer,
    bulkheads: VideoGenBulkheads,
    loop: asyncio.AbstractEventLoop,
) -> tuple[dict[str, Any] | None, bool, bool, bool, bool]:
    """Unified parameterized Rec. 709 plate normalizer, normalized CAS lookup & atomic publisher.

    Handles both `run_qa=True` and `run_qa=False` in one path:
    - Checks normalized Rec. 709 plate CAS BEFORE invoking FFmpeg or ffprobe.
    - On normalized CAS hit: hardlinks via `cas.materialize_plate()` at ZERO FFmpeg CPU.
    - On miss: normalizes, runs silent-plate QA when `run_qa=True`, caches into normalized CAS,
      materializes hardlink, and publishes `(plate, anchors[, qa_receipt])` atomically.
    """
    norm_profile = f"bt709_tv:{options.profile}"
    norm_key = compute_normalized_plate_key(
        norm_raw_key,
        width=width,
        height=height,
        fps=fps,
        frame_count=n_frames,
        profile=norm_profile,
    )
    run_qa = bool(options.run_qa)
    tag = "qa_staged" if run_qa else "noqa_staged"
    token = uuid.uuid4().hex
    staged_mp4 = out_dir / f".{beat_id}.{token}.{tag}.mp4"
    staged_anchors = out_dir / f".{beat_id}.{token}.{tag}_anchors.json"
    staged_qa = out_dir / f".{beat_id}.{token}.{tag}.json"
    staged_paths: tuple[Path, ...] = (
        (staged_mp4, staged_anchors, staged_qa) if run_qa else (staged_mp4, staged_anchors)
    )
    norm_fut: asyncio.Future[Any] | None = None
    qa_fut: asyncio.Future[dict[str, Any]] | None = None
    put_fut: asyncio.Future[Path] | None = None
    mat_futs: list[asyncio.Future[Any]] = []
    qa_receipt: dict[str, Any] | None = None
    normalized_cas_hit = False

    telemetry_defaults: dict[str, Any] = {
        "provider_id": provider_id,
        "routing_reason": routing_reason,
        "cas_hit": cas_hit,
        "effective_seed": effective_seed,
    }

    try:
        norm_lock = container.video_cas.get_key_lock(norm_key)
        async with norm_lock:
            cached_norm = await loop.run_in_executor(
                None,
                functools.partial(container.video_cas.lookup_normalized_plate, norm_key),
            )
            cached_plate_ok = False
            if cached_norm is not None and cached_norm[0].is_file():
                if not run_qa:
                    cached_plate_ok = True
                else:
                    cached_plate_ok = await loop.run_in_executor(
                        None,
                        functools.partial(
                            _normalized_receipt_matches_blob,
                            cached_norm[0],
                            cached_norm[1],
                        ),
                    )
            if cached_plate_ok and cached_norm is not None:
                cached_plate, cached_receipt = cached_norm
                normalized_cas_hit = True
                hit_mat_fut = loop.run_in_executor(
                    None,
                    functools.partial(
                        container.video_cas.materialize_plate,
                        cached_plate,
                        staged_mp4,
                    ),
                )
                mat_futs.append(hit_mat_fut)
                await asyncio.shield(hit_mat_fut)
                if run_qa:
                    qa_receipt = _rebind_cas_verified_receipt(
                        cached_receipt,
                        staged_plate=staged_mp4,
                        final_plate=plate_mp4,
                    )
            else:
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
                        tail_pad_sec=tail_pad_sec,
                        ffmpeg_bin=options.ffmpeg_bin,
                        ffprobe_bin=options.ffprobe_bin,
                    ),
                )
                await asyncio.shield(norm_fut)

                if run_qa:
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
                            f"Silent-plate QA did not pass for '{beat_id}': "
                            f"verdict={staged_receipt.get('verdict')} "
                            f"failed_ids={staged_receipt.get('failed_ids')}"
                        )
                    norm_artifact = staged_receipt.get("artifact")
                    norm_precomputed_sha = (
                        str(norm_artifact.get("sha256")).strip().lower()
                        if isinstance(norm_artifact, Mapping)
                        and isinstance(norm_artifact.get("sha256"), str)
                        else None
                    )
                    local_sha = (
                        norm_precomputed_sha
                        if norm_precomputed_sha and len(norm_precomputed_sha) == 64
                        else await loop.run_in_executor(
                            None, functools.partial(_sha256_file_bytes, staged_mp4)
                        )
                    )
                    put_fut = loop.run_in_executor(
                        None,
                        functools.partial(
                            container.video_cas.put_normalized_plate,
                            norm_key,
                            staged_mp4,
                            staged_receipt,
                            metadata={
                                "raw_cas_key": norm_raw_key,
                                "width": width,
                                "height": height,
                                "fps": fps,
                                "frame_count": n_frames,
                                "profile": norm_profile,
                                "encode_profile": options.profile,
                                "provider_id": provider_id,
                            },
                            precomputed_sha256=local_sha,
                        ),
                    )
                    stored_plate = await asyncio.shield(put_fut)
                    chosen_receipt = staged_receipt
                    materialize_src: Path | None = None
                    if stored_plate.is_file():
                        stored_sha = await loop.run_in_executor(
                            None, functools.partial(_sha256_file_bytes, stored_plate)
                        )
                        if stored_sha == local_sha:
                            materialize_src = stored_plate
                        else:
                            # Another writer published first with different bytes: pair the
                            # winning blob ONLY with its own digest-verified PASS receipt;
                            # otherwise keep our local QA-verified staged_mp4 + receipt pair.
                            winning = await loop.run_in_executor(
                                None,
                                functools.partial(
                                    container.video_cas.lookup_normalized_plate,
                                    norm_key,
                                ),
                            )
                            if (
                                winning is not None
                                and winning[0].is_file()
                                and isinstance(winning[1], dict)
                                and winning[1].get("verdict") == "PASS"
                            ):
                                win_blob, win_receipt = winning
                                win_art = win_receipt.get("artifact")
                                win_rec_sha = (
                                    str(win_art.get("sha256") or "").strip().lower()
                                    if isinstance(win_art, Mapping)
                                    else ""
                                )
                                win_blob_sha = await loop.run_in_executor(
                                    None, functools.partial(_sha256_file_bytes, win_blob)
                                )
                                if win_rec_sha and win_rec_sha == win_blob_sha:
                                    materialize_src = win_blob
                                    chosen_receipt = win_receipt
                    if materialize_src is not None:
                        miss_mat_fut = loop.run_in_executor(
                            None,
                            functools.partial(
                                container.video_cas.materialize_plate,
                                materialize_src,
                                staged_mp4,
                            ),
                        )
                        mat_futs.append(miss_mat_fut)
                        await asyncio.shield(miss_mat_fut)
                    qa_receipt = _rebind_cas_verified_receipt(
                        chosen_receipt,
                        staged_plate=staged_mp4,
                        final_plate=plate_mp4,
                    )

        write_anchors_envelope(
            staged_anchors,
            subject_id=subject_id,
            shot_id=beat_id,
            fps=fps,
            width=width,
            height=height,
            n_frames=n_frames,
            telemetry_defaults=telemetry_defaults,
        )
        publish_pairs: list[tuple[Path, Path]] = [
            (staged_mp4, plate_mp4),
            (staged_anchors, anchors_json),
        ]
        remove_paths: tuple[Path, ...] = ()
        if run_qa and qa_receipt is not None:
            write_receipt(qa_receipt, staged_qa)
            publish_pairs.append((staged_qa, qa_json))
        else:
            remove_paths = (qa_json,)

        _publish_artifact_bundle(
            publish_pairs,
            lock_path=staging_dir / f"{beat_id}.publish.lock",
            remove_paths=remove_paths,
        )
        return qa_receipt, True, True, bool(run_qa and qa_receipt is not None), normalized_cas_hit
    finally:
        pending_futs = [
            f for f in (norm_fut, qa_fut, put_fut, *mat_futs) if f is not None and not f.done()
        ]
        if pending_futs:
            _spawn_retained_cleanup(_cleanup_staged_after_futures(pending_futs, staged_paths))
        else:
            for p in staged_paths:
                p.unlink(missing_ok=True)


async def materialize_shot_manifest_plates(
    manifest_input: Path | Mapping[str, Any],
    container: StudioContainer,
    options: PlateBridgeOptions,
    *,
    manifest_base_dir: Path | None = None,
    resolver: Callable[[str], Iterable[str]] | None = None,
    cdn_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Materialize a `shot_manifest.json` into Rec. 709 silent plates, anchors & QA receipts."""
    run_budget: _RunCreditBudgetTracker | None = (
        _RunCreditBudgetTracker(options.max_run_credits)
        if options.max_run_credits is not None
        else None
    )
    base_dir: Path | None = (
        Path(manifest_base_dir).resolve() if manifest_base_dir is not None else None
    )
    if isinstance(manifest_input, Path):
        if base_dir is None:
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

    raw_manifest_chars = manifest.get("character_sheets")
    manifest_character_sheets = (
        raw_manifest_chars if isinstance(raw_manifest_chars, Mapping) else None
    )

    for shot in manifest["shots"]:
        sid = str(shot["id"])
        req = _build_shot_request(
            shot,
            width=width,
            height=height,
            fps=fps,
            base_dir=base_dir,
            character_sheets=manifest_character_sheets,
        )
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
                hero_consistency=bool(shot.get("hero_consistency", False)),
            )
        )

    loop = asyncio.get_running_loop()
    staging_dir = out_dir / ".videogen_staging"
    video_adapters = _collect_video_adapters(container)
    await _pre_recover_settled_staged_clips(
        candidates,
        staging_dir=staging_dir,
        catalog=catalog,
        container=container,
        loop=loop,
        adapters=video_adapters,
    )

    decisions = route_manifest_beats(
        candidates,
        policy=catalog.routing_policy,
        providers=catalog.providers,
        cas=container.video_cas,
        adapters=video_adapters,
    )
    dup_to_primary: dict[str, str] = {
        dec.beat_id: dec.deduplicated_of_beat_id
        for dec in decisions
        if dec.deduplicated_of_beat_id
    }

    container_bulkheads: VideoGenBulkheads | None = getattr(container, "video_bulkheads", None)
    bulkheads: VideoGenBulkheads = (
        container_bulkheads if container_bulkheads is not None else VideoGenBulkheads()
    )

    primary_ready_events: dict[str, asyncio.Event] = {
        primary_id: asyncio.Event() for primary_id in set(dup_to_primary.values())
    }
    primary_outcomes: dict[str, BaseException | bool] = {}
    ordered_results: list[dict[str, Any] | None] = [None] * len(decisions)
    committed_video_credits = 0
    counted_commit_res_ids: set[str] = set()
    in_flight_commits: list[tuple[asyncio.Future[Any], str, int]] = []
    outer_task = asyncio.current_task()
    any_beat_failed = False

    async def _execute_beat(idx: int, dec: RoutedBeatDecision) -> None:
        nonlocal any_beat_failed
        is_primary = dec.beat_id in primary_ready_events
        try:
            await _execute_beat_inner(idx, dec, is_primary=is_primary)
        except asyncio.CancelledError as cancel_exc:
            if is_primary and dec.beat_id not in primary_outcomes:
                primary_outcomes[dec.beat_id] = cancel_exc
            if (outer_task is None or outer_task.cancelling() == 0) and not any_beat_failed:
                any_beat_failed = True
                raise _UnexpectedBeatCancellationError(
                    f"Video plate beat '{dec.beat_id}' was unexpectedly cancelled"
                ) from cancel_exc
            raise
        except BaseException as beat_exc:
            if is_primary and dec.beat_id not in primary_outcomes:
                primary_outcomes[dec.beat_id] = beat_exc
            any_beat_failed = True
            raise
        finally:
            if is_primary:
                if dec.beat_id not in primary_outcomes:
                    primary_outcomes[dec.beat_id] = RuntimeError(
                        f"Primary beat '{dec.beat_id}' exited without populating Video CAS"
                    )
                primary_ready_events[dec.beat_id].set()

    async def _execute_beat_inner(
        idx: int, dec: RoutedBeatDecision, *, is_primary: bool
    ) -> None:
        nonlocal committed_video_credits
        shot = shot_by_id[dec.beat_id]
        req = shot_requests[dec.beat_id]
        cond_digests = shot_cond_digests[dec.beat_id]
        wf_hash = shot_wf_hashes[dec.beat_id]
        duration_s = float(shot["duration_s"])
        n_frames = max(1, round(duration_s * fps))
        plate_mp4 = out_dir / f"{dec.beat_id}.mp4"
        anchors_json = out_dir / f"{dec.beat_id}_anchors.json"
        qa_json = out_dir / f"{dec.beat_id}.qa.json"

        # If this beat duplicates an identical cas_key primary beat, wait for primary acquisition
        # so we reuse its populated CAS entry at 0 extra cloud calls & 0 extra credits.
        primary_id = dup_to_primary.get(dec.beat_id)
        if primary_id is not None:
            await primary_ready_events[primary_id].wait()
            primary_outcome = primary_outcomes.get(primary_id)
            if primary_outcome is not True:
                if isinstance(primary_outcome, BaseException):
                    raise _PrimaryBeatDependencyError(
                        f"Deduplicated beat '{dec.beat_id}' aborted because primary beat "
                        f"'{primary_id}' failed: {sanitize_exception_message(primary_outcome)}"
                    ) from primary_outcome
                raise _PrimaryBeatDependencyError(
                    f"Deduplicated beat '{dec.beat_id}' aborted because primary beat "
                    f"'{primary_id}' did not populate Video CAS"
                )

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
        if dec.reason == "explicit_duration_invalid":
            raise ValueError(
                f"VideoGen beat '{dec.beat_id}' duration {req.duration_sec:g}s is not supported "
                f"by provider '{adapter.config.id}' model '{dec.model_id}'"
            )

        eff_mode: VideoGenMode = dec.effective_mode or req.mode
        cas_req = req if eff_mode == req.mode else req.model_copy(update={"mode": eff_mode})
        billed_dur = (
            dec.billed_duration_sec
            if (
                dec.model_id
                and resolved_model_id == dec.model_id
                and dec.billed_duration_sec is not None
            )
            else _resolve_billed_duration_sec(adapter.config, resolved_model_id, cas_req)
        )
        computed_cas_key, eff_seed = compute_video_cas_key(
            provider=adapter.config.id,
            model_id=resolved_model_id,
            req=cas_req,
            conditioning_sha256s=cond_digests,
            workflow_hash=wf_hash,
            billed_duration_sec=billed_dur,
            keyframe_provider=dec.keyframe_provider_id,
            keyframe_model=dec.keyframe_model_id,
        )
        effective_cas_key = (
            dec.cas_key
            if (
                dec.model_id
                and resolved_model_id == dec.model_id
                and len(dec.cas_key) == 64
            )
            else computed_cas_key
        )
        submit_req = cas_req.model_copy(
            update={
                "model_id": resolved_model_id,
                "seed": eff_seed,
            }
        )

        kf_provider_id = dec.keyframe_provider_id
        kf_model_id = dec.keyframe_model_id
        has_existing_image = bool(str(shot.get("image_path") or "").strip()) or any(
            c.role in {"first_frame", "reference_image"} for c in submit_req.conditioning
        )
        use_keyframe_arbitrage = bool(kf_provider_id) and not has_existing_image

        raw_source_path: Path | None = None
        raw_container_hint: Literal["mp4", "webm", "matroska"] | None = None
        raw_source_from_cas = False
        cas_hit = False
        credits_spent = 0
        paid_cloud_used = False
        shot_status = "ready"
        shot_error: str | None = None
        keyframe_cost_usd_out: Decimal | None = None
        i2v_cost_usd_out: Decimal | None = None

        # 1. Zero-cost Video CAS lookup (bypasses CreditLedger & kill-switch completely)
        has_kf_recipe = bool(dec.keyframe_provider_id or dec.keyframe_model_id)
        dur_compat = _is_legacy_duration_compatible(cas_req.duration_sec, billed_dur)
        legacy_v2_key: str | None = None
        legacy_v2_seed: int | None = None
        legacy_v1_key: str | None = None
        legacy_v1_candidate_key: str | None = None
        if not has_kf_recipe:
            legacy_wf_hash = _derive_legacy_shot_workflow_hash_v1(
                cas_req,
                v2_workflow_hash=wf_hash,
            )
            legacy_v1_candidate_key, _ = compute_legacy_video_cas_key_v1(
                provider=adapter.config.id,
                model_id=resolved_model_id,
                req=cas_req,
                conditioning_sha256s=cond_digests,
                workflow_hash=legacy_wf_hash,
            )
            if dur_compat:
                legacy_v2_key, legacy_v2_seed = compute_legacy_video_cas_key_v2(
                    provider=adapter.config.id,
                    model_id=resolved_model_id,
                    req=cas_req,
                    conditioning_sha256s=cond_digests,
                    workflow_hash=wf_hash,
                )
                legacy_v1_key = legacy_v1_candidate_key
        v2_inputs = build_video_cas_input_fingerprint(cas_req)
        resolved_cas_key = effective_cas_key
        reported_seed = eff_seed
        key_lock = container.video_cas.get_key_lock(effective_cas_key)
        async with key_lock:
            cached, cas_lookup_status = container.video_cas.lookup_or_migrate_v1(
                effective_cas_key,
                legacy_v1_key=legacy_v1_key,
                legacy_v2_key=legacy_v2_key,
                expected_v2_inputs=v2_inputs,
                expected_billed_duration_sec=billed_dur,
                legacy_v2_duration_sec=cas_req.duration_sec,
                expected_seed=eff_seed,
                legacy_v2_seed=legacy_v2_seed,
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
                    legacy_v2_key=legacy_v2_key,
                    expected_v2_inputs=v2_inputs,
                    expected_billed_duration_sec=billed_dur,
                    legacy_v2_duration_sec=cas_req.duration_sec,
                    legacy_v2_seed=legacy_v2_seed,
                )
            if (
                cached is None
                and adapter.config.billing_mode == "paid_cloud"
                and cas_lookup_status != "legacy_v1_unverified"
                and staged_status != "legacy_v1_staged_unverified"
                and legacy_v1_candidate_key is not None
            ):
                unverified_v1_status = await loop.run_in_executor(
                    container.videogen_db_executor,
                    functools.partial(
                        _detect_unverified_legacy_v1,
                        container=container,
                        legacy_v1_key=legacy_v1_candidate_key,
                        cas_key=effective_cas_key,
                        expected_v2_inputs=v2_inputs,
                        staging_dir=staging_dir,
                    ),
                )
                if unverified_v1_status == "legacy_v1_unverified":
                    cas_lookup_status = "legacy_v1_unverified"
                    legacy_v1_key = legacy_v1_candidate_key
                elif unverified_v1_status == "legacy_v1_staged_unverified":
                    staged_status = "legacy_v1_staged_unverified"
                    legacy_v1_key = legacy_v1_candidate_key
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
            if primary_id is not None and cached is None:
                raise _PrimaryBeatDependencyError(
                    f"Deduplicated beat '{dec.beat_id}' expected CAS entry '{effective_cas_key}' "
                    f"populated by primary beat '{primary_id}', but Video CAS lookup missed"
                )
            if cached is not None:
                cas_hit = True
                raw_source_path = cached
                raw_source_from_cas = True
                is_in_place_legacy_v2 = (
                    cas_lookup_status == "legacy_v2_hit" or staged_status == "legacy_v2_hit"
                ) and legacy_v2_key is not None
                if is_in_place_legacy_v2 and legacy_v2_key is not None:
                    resolved_cas_key = legacy_v2_key
                cached_meta = container.video_cas.read_metadata(resolved_cas_key) or {}
                if is_in_place_legacy_v2:
                    meta_seed = _extract_meta_seed(cached_meta)
                    if meta_seed is not None:
                        reported_seed = meta_seed
                    elif legacy_v2_seed is not None:
                        reported_seed = legacy_v2_seed
                raw_c = cached_meta.get("container")
                if raw_c == "mp4":
                    raw_container_hint = "mp4"
                elif raw_c == "webm":
                    raw_container_hint = "webm"
                elif raw_c == "matroska":
                    raw_container_hint = "matroska"
                if (
                    cached_meta.get("billing_mode") == "paid_cloud"
                    or adapter.config.billing_mode != "free_local"
                ):
                    paid_cloud_used = True
            elif adapter.config.billing_mode == "free_local":
                # Free local bypasses CreditLedger & kill-switch completely
                raw_local = shot.get("source_video") or req.provider_params.get("plate_path")
                if isinstance(raw_local, str) and raw_local.strip():
                    candidate_local = Path(raw_local.strip())
                    if not candidate_local.is_absolute() and base_dir is not None:
                        candidate_local = base_dir / candidate_local
                    try:
                        st_local = candidate_local.stat()
                    except OSError:
                        st_local = None
                    if (
                        st_local is not None
                        and stat_mod.S_ISREG(st_local.st_mode)
                        and st_local.st_size > 0
                    ):
                        raw_source_path = candidate_local
                if raw_source_path is None:
                    shot_status = "local_render_required"
                    shot_error = (
                        f"Shot '{dec.beat_id}' routed to '{adapter.config.id}' requires an "
                        "existing local source_video or plate_path before normalization"
                    )
            else:
                # 2. Pre-dispatch validation & L2 estimate BEFORE reserving credits (0 cr on reject)
                kf_adapter: BaseVideoGenAdapter | None = None
                kf_est_usd = Decimal("0")
                if use_keyframe_arbitrage:
                    raw_kf_adapter = container.registry.get(str(kf_provider_id))
                    if not isinstance(raw_kf_adapter, BaseVideoGenAdapter) or not callable(
                        getattr(raw_kf_adapter, "generate_keyframe", None)
                    ):
                        raise RuntimeError(
                            f"Keyframe provider '{kf_provider_id}' is not a video_gen adapter "
                            "supporting generate_keyframe()"
                        )
                    kf_adapter = raw_kf_adapter
                    kf_est_usd = _estimate_keyframe_cost_usd(
                        kf_adapter,
                        str(kf_model_id) if kf_model_id else None,
                        dec,
                    )
                    preflight_i2v_req = submit_req.model_copy(update={"mode": "i2v"})
                    validate_fn: Any = adapter.validate_request
                    val_kwargs: dict[str, Any] = {"has_pending_keyframe": True}
                    if resolver is not None and "resolver" in inspect.signature(
                        validate_fn
                    ).parameters:
                        val_kwargs["resolver"] = resolver
                    validate_fn(preflight_i2v_req, **val_kwargs)
                    est = await adapter.estimate_l2(
                        preflight_i2v_req,
                        live_estimate=False,
                        has_pending_keyframe=True,
                    )
                    combined_est_usd = (kf_est_usd + est.estimated_usd).quantize(
                        Decimal("0.000001")
                    )
                    est_credits = max(1, usd_to_canonical_credits(combined_est_usd))
                else:
                    validate_fn = adapter.validate_request
                    if resolver is not None and "resolver" in inspect.signature(
                        validate_fn
                    ).parameters:
                        plain_val_kwargs: dict[str, Any] = {"resolver": resolver}
                        validate_fn(submit_req, **plain_val_kwargs)
                    else:
                        adapter.validate_request(submit_req)
                    est = await adapter.estimate_l2(submit_req, live_estimate=False)
                    est_credits = max(1, est.estimated_credits)

                async with (
                    run_budget.paid_dispatch_slot()
                    if run_budget is not None
                    else contextlib.nullcontext()
                ):
                    budget_claimed = 0
                    if run_budget is not None:
                        await run_budget.try_claim(est_credits, beat_id=dec.beat_id)
                        budget_claimed = est_credits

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
                    except Exception:
                        if run_budget is not None and budget_claimed > 0:
                            await run_budget.refund_released(budget_claimed)
                            budget_claimed = 0
                        raise
                    submitted: SubmittedJob | None = None
                    poll_res: PollResult | None = None
                    commit_fut: asyncio.Future[None] | None = None
                    dispatch_started = False
                    ledger_finalized = False
                    kf_settlement_usd: Decimal | None = None
                    kf_reported_usd: Decimal | None = None
                    kf_image_url: str | None = None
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
                                        f"Reservation '{reservation_id}' is no longer RESERVED "
                                        "before preparation; aborting dispatch"
                                    )
                                # Wire shared pooled httpx.AsyncClient before live cloud calls.
                                if getattr(adapter, "_http_client", None) is None:
                                    shared_client = container.http_client
                                    if getattr(adapter, "_http_client", None) is None:
                                        adapter.set_http_client(shared_client)
                                if kf_adapter is not None:
                                    if getattr(kf_adapter, "_http_client", None) is None:
                                        shared_client = container.http_client
                                        if getattr(kf_adapter, "_http_client", None) is None:
                                            kf_adapter.set_http_client(shared_client)
                                    # Keyframe generation is a paid cloud call: claim & mark
                                    # dispatch_started BEFORE calling generate_keyframe().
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
                                            f"Reservation '{reservation_id}' is no longer RESERVED "
                                            "before keyframe generation; aborting dispatch"
                                        )
                                    dispatch_started = True
                                    raw_kf = await _invoke_generate_keyframe(
                                        kf_adapter,
                                        submit_req,
                                        kf_model_id=str(kf_model_id) if kf_model_id else None,
                                    )
                                    (
                                        kf_image_url,
                                        kf_settlement_usd,
                                        kf_reported_usd,
                                    ) = await loop.run_in_executor(
                                        None,
                                        functools.partial(
                                            _parse_keyframe_output,
                                            raw_kf,
                                            default_cost_usd=kf_est_usd,
                                            resolver=resolver,
                                        ),
                                    )
                                    i2v_req = submit_req.model_copy(
                                        update={
                                            "mode": "i2v",
                                            "conditioning": [
                                                *submit_req.conditioning,
                                                ConditioningInput(
                                                    role="first_frame",
                                                    ref=kf_image_url,
                                                    mime_type="image/png",
                                                ),
                                            ],
                                        }
                                    )
                                    prepared_req = await adapter.prepare_submission(i2v_req)
                                    # Atomically re-verify & claim RESERVED lease AFTER keyframe +
                                    # preparation so a reaped reservation cannot send a paid POST.
                                    i2v_claimed = await loop.run_in_executor(
                                        container.videogen_db_executor,
                                        functools.partial(
                                            container.ledger.claim_reserved_dispatch,
                                            reservation_id,
                                        ),
                                    )
                                    if not i2v_claimed:
                                        ledger_finalized = True
                                        raise RuntimeError(
                                            f"Reservation '{reservation_id}' is no longer RESERVED "
                                            "before I2V submission; aborting dispatch"
                                        )
                                    submitted = await adapter.submit_job(prepared_req)
                                else:
                                    # Run pre-dispatch preparation (e.g. local asset upload/creds)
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
                                            f"Reservation '{reservation_id}' is no longer RESERVED "
                                            "after preparation/bulkhead wait; aborting dispatch"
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

                            def _combined_reported_credits(
                                p_res: PollResult | None,
                                kf_usd_val: Decimal | None,
                            ) -> int | None:
                                total_rep = Decimal("0")
                                has_any = False
                                if kf_usd_val is not None and kf_usd_val > Decimal("0"):
                                    total_rep += kf_usd_val
                                    has_any = True
                                if (
                                    p_res is not None
                                    and p_res.actual_cost_usd is not None
                                    and p_res.actual_cost_usd > Decimal("0")
                                ):
                                    total_rep += p_res.actual_cost_usd
                                    has_any = True
                                return usd_to_canonical_credits(total_rep) if has_any else None

                            reported_credits = _combined_reported_credits(
                                poll_res, kf_reported_usd
                            )

                            if poll_res.status != "succeeded":
                                reason_str = (
                                    f"terminal_{poll_res.status}_with_reported_cost:"
                                    f"{poll_res.actual_cost_usd}"
                                    if poll_res.actual_cost_usd is not None
                                    else f"terminal_{poll_res.status}_without_cost_evidence"
                                )
                                await _record_unknown_outcome_shielded(
                                    container,
                                    reservation_id,
                                    reason=reason_str,
                                    remote_job_id=submitted.remote_job_id,
                                    reported_credits=reported_credits,
                                )
                                if (
                                    run_budget is not None
                                    and budget_claimed > 0
                                    and reported_credits is not None
                                ):
                                    await run_budget.record_committed_excess(
                                        budget_claimed, reported_credits
                                    )
                                ledger_finalized = True
                                raise RuntimeError(
                                    f"Cloud video job '{submitted.remote_job_id}' ended with "
                                    f"status '{poll_res.status}' "
                                    f"(actual_cost_usd={poll_res.actual_cost_usd}); "
                                    "marked UNKNOWN_OUTCOME for operator reconciliation"
                                )

                            if not poll_res.download_url:
                                await _record_unknown_outcome_shielded(
                                    container,
                                    reservation_id,
                                    reason="succeeded_missing_download_url",
                                    remote_job_id=submitted.remote_job_id,
                                    reported_credits=reported_credits,
                                )
                                if (
                                    run_budget is not None
                                    and budget_claimed > 0
                                    and reported_credits is not None
                                ):
                                    await run_budget.record_committed_excess(
                                        budget_claimed, reported_credits
                                    )
                                ledger_finalized = True
                                raise RuntimeError(
                                    f"Cloud video job '{submitted.remote_job_id}' succeeded "
                                    "without download_url; marked UNKNOWN_OUTCOME for operator "
                                    "reconciliation"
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

                            if kf_settlement_usd is not None:
                                i2v_actual_usd = (
                                    poll_res.actual_cost_usd
                                    if poll_res.actual_cost_usd is not None
                                    else est.estimated_usd
                                )
                                combined_actual_usd = (
                                    kf_settlement_usd + i2v_actual_usd
                                ).quantize(Decimal("0.000001"))
                                actual_credits = max(
                                    1, usd_to_canonical_credits(combined_actual_usd)
                                )
                                keyframe_cost_usd_out = kf_settlement_usd
                                i2v_cost_usd_out = i2v_actual_usd
                            else:
                                actual_usd: Decimal | None = poll_res.actual_cost_usd
                                actual_credits = (
                                    usd_to_canonical_credits(actual_usd)
                                    if actual_usd is not None
                                    else est_credits
                                )

                            cas_metadata: dict[str, Any] = {
                                "cas_key_version": 2,
                                "beat_id": dec.beat_id,
                                "provider": adapter.config.id,
                                "model_id": resolved_model_id,
                                "effective_mode": eff_mode,
                                "billing_mode": "paid_cloud",
                                "remote_job_id": submitted.remote_job_id,
                                "reservation_id": reservation_id,
                                "settled_credits": actual_credits,
                                "effective_seed": eff_seed,
                                "workflow_hash": wf_hash,
                                "container": dl_container,
                                **(
                                    {"billed_duration_sec": float(billed_dur)}
                                    if billed_dur is not None
                                    else {}
                                ),
                                **v2_inputs,
                            }
                            if kf_settlement_usd is not None:
                                cas_metadata["keyframe_provider_id"] = str(kf_provider_id)
                                cas_metadata["keyframe_model_id"] = (
                                    str(kf_model_id) if kf_model_id else ""
                                )
                                cas_metadata["keyframe_url"] = _sanitize_persisted_url(
                                    kf_image_url
                                )
                                cas_metadata["keyframe_cost_usd"] = str(kf_settlement_usd)
                                cas_metadata["i2v_cost_usd"] = str(i2v_cost_usd_out)

                            # Preserve verified download + CAS metadata sidecar in UUID-safe
                            # staging BEFORE commit so CAS publish failures recover at 0 submits.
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
                            # (keeps UNKNOWN_OUTCOME reconciliation separate from settlement).
                            commit_fut = loop.run_in_executor(
                                container.videogen_db_executor,
                                functools.partial(
                                    container.ledger.commit_reserved,
                                    reservation_id,
                                    actual_credits,
                                ),
                            )
                            in_flight_commits.append((commit_fut, reservation_id, actual_credits))
                            await asyncio.shield(commit_fut)
                            ledger_finalized = True
                            credits_spent = actual_credits
                            if reservation_id not in counted_commit_res_ids:
                                counted_commit_res_ids.add(reservation_id)
                                committed_video_credits += actual_credits
                            if run_budget is not None and budget_claimed > 0:
                                await run_budget.record_committed_excess(
                                    budget_claimed, actual_credits
                                )

                            dl_sha256 = dl_info.get("sha256")
                            raw_source_path = container.video_cas.put_file(
                                effective_cas_key,
                                durable_staged,
                                ext=cas_ext,
                                metadata=cas_metadata,
                                precomputed_sha256=(
                                    dl_sha256 if isinstance(dl_sha256, str) else None
                                ),
                            )
                            raw_source_from_cas = True
                            durable_staged.unlink(missing_ok=True)
                            durable_staged_meta.unlink(missing_ok=True)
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
                                        if run_budget is not None and budget_claimed > 0:
                                            rel_row = await loop.run_in_executor(
                                                container.videogen_db_executor,
                                                functools.partial(
                                                    container.ledger.get_reservation,
                                                    reservation_id,
                                                ),
                                            )
                                            if (
                                                rel_row is not None
                                                and rel_row.get("status") == "RELEASED"
                                            ):
                                                await run_budget.refund_released(budget_claimed)
                                                budget_claimed = 0
                                    raise
                                err_reason = (
                                    f"{type(exc).__name__}: {sanitize_exception_message(exc)[:160]}"
                                )
                                rem_id = submitted.remote_job_id if submitted else None
                                rep_total = Decimal("0")
                                has_rep = False
                                if kf_reported_usd is not None and kf_reported_usd > Decimal("0"):
                                    rep_total += kf_reported_usd
                                    has_rep = True
                                if (
                                    poll_res is not None
                                    and poll_res.actual_cost_usd is not None
                                    and poll_res.actual_cost_usd > Decimal("0")
                                ):
                                    rep_total += poll_res.actual_cost_usd
                                    has_rep = True
                                rep_cr = usd_to_canonical_credits(rep_total) if has_rep else None
                                if commit_fut is not None:
                                    # Keep durable_staged on disk (gated on COMMITTED in recovery)
                                    # and let a retained task await commit_fut before UNKNOWN.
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

        # Wake any deduplicated sibling beats sharing this primary's CAS key immediately after
        # raw clip CAS population completes.
        if is_primary:
            if raw_source_from_cas:
                primary_outcomes[dec.beat_id] = True
            else:
                primary_outcomes[dec.beat_id] = RuntimeError(
                    f"Primary beat '{dec.beat_id}' did not populate Video CAS"
                )
            primary_ready_events[dec.beat_id].set()

        # Persist YouTube synthetic-media disclosure while preserving C2PA / EU AI Act flags
        if paid_cloud_used:
            await loop.run_in_executor(
                container.videogen_db_executor,
                functools.partial(
                    container.db.mark_youtube_synthetic_media,
                    options.project_id,
                ),
            )

        # 3. Unified Rec. 709 silent-plate normalization + Normalized Plate CAS + atomic publish.
        qa_receipt: dict[str, Any] | None = None
        plate_written = False
        anchors_written = False
        qa_written = False
        normalized_cas_hit = False
        if raw_source_path is not None and raw_source_path.is_file():
            raw_blob_sha: str | None = None
            if raw_source_from_cas:
                raw_meta = await loop.run_in_executor(
                    None,
                    functools.partial(container.video_cas.read_metadata, resolved_cas_key),
                )
                if isinstance(raw_meta, Mapping):
                    meta_fname = str(raw_meta.get("filename") or "").strip()
                    meta_sha = raw_meta.get("sha256")
                    if (
                        (not meta_fname or meta_fname == raw_source_path.name)
                        and isinstance(meta_sha, str)
                        and len(meta_sha.strip()) == 64
                        and all(c in "0123456789abcdef" for c in meta_sha.strip().lower())
                    ):
                        raw_blob_sha = meta_sha.strip().lower()
            if raw_blob_sha is None:
                raw_blob_sha = await loop.run_in_executor(
                    None, functools.partial(_sha256_file_bytes, raw_source_path)
                )
            norm_raw_key = hashlib.sha256(
                f"{resolved_cas_key}:{raw_blob_sha}".encode()
            ).hexdigest()
            discrete_tail_pad_sec = (
                round(min(0.6, (duration_s - billed_dur) + 0.05), 3)
                if (
                    billed_dur is not None
                    and duration_s > billed_dur + 1e-6
                    and (duration_s - billed_dur) <= 0.55 + 1e-6
                )
                else 0.0
            )
            (
                qa_receipt,
                plate_written,
                anchors_written,
                qa_written,
                normalized_cas_hit,
            ) = await _normalize_and_publish_plate(
                raw_source_path=raw_source_path,
                raw_container_hint=raw_container_hint,
                norm_raw_key=norm_raw_key,
                beat_id=dec.beat_id,
                subject_id=subject_id,
                provider_id=dec.assigned_provider,
                routing_reason=dec.reason,
                cas_hit=cas_hit,
                effective_seed=reported_seed,
                fps=fps,
                width=width,
                height=height,
                n_frames=n_frames,
                duration_s=duration_s,
                tail_pad_sec=discrete_tail_pad_sec,
                out_dir=out_dir,
                staging_dir=staging_dir,
                plate_mp4=plate_mp4,
                anchors_json=anchors_json,
                qa_json=qa_json,
                options=options,
                container=container,
                bulkheads=bulkheads,
                loop=loop,
            )

        shot_out: dict[str, Any] = {
            "shot_id": dec.beat_id,
            "status": shot_status,
            **({"error": shot_error} if shot_error else {}),
            "provider_id": dec.assigned_provider,
            "model_id": resolved_model_id,
            "routing_reason": dec.reason,
            "cas_key": resolved_cas_key,
            "cas_hit": cas_hit,
            "normalized_cas_hit": normalized_cas_hit,
            "effective_seed": reported_seed,
            "credits_spent": credits_spent,
            "cloud_generated": bool(paid_cloud_used),
            "plate_mp4": str(plate_mp4) if plate_written else None,
            "anchors_json": str(anchors_json) if anchors_written else None,
            "qa_receipt": str(qa_json) if qa_written else None,
            "qa_verdict": qa_receipt.get("verdict") if qa_receipt else None,
        }
        if keyframe_cost_usd_out is not None:
            shot_out["keyframe_provider_id"] = str(kf_provider_id)
            shot_out["keyframe_model_id"] = str(kf_model_id) if kf_model_id else None
            shot_out["keyframe_cost_usd"] = str(keyframe_cost_usd_out)
            shot_out["i2v_cost_usd"] = str(i2v_cost_usd_out)
        ordered_results[idx] = shot_out

    def _on_primary_task_done(task: asyncio.Task[None], *, bid: str) -> None:
        if bid not in primary_outcomes:
            if task.cancelled():
                primary_outcomes[bid] = asyncio.CancelledError(
                    f"Primary beat '{bid}' was cancelled before populating Video CAS"
                )
            else:
                t_exc = task.exception()
                primary_outcomes[bid] = (
                    t_exc
                    if t_exc is not None
                    else RuntimeError(
                        f"Primary beat '{bid}' exited without populating Video CAS"
                    )
                )
        primary_ready_events[bid].set()

    try:
        async with asyncio.TaskGroup() as tg:
            for idx, dec in enumerate(decisions):
                beat_task = tg.create_task(_execute_beat(idx, dec))
                if dec.beat_id in primary_ready_events:
                    beat_task.add_done_callback(
                        functools.partial(_on_primary_task_done, bid=dec.beat_id)
                    )
    except ExceptionGroup as eg:
        pending_cancel: asyncio.CancelledError | None = None
        for pending_fut, pending_res_id, pending_cr in list(in_flight_commits):
            if pending_res_id in counted_commit_res_ids:
                continue
            commit_ok = False
            while True:
                try:
                    await asyncio.shield(pending_fut)
                    commit_ok = True
                    break
                except asyncio.CancelledError as cancel_err:
                    pending_cancel = cancel_err
                    if pending_fut.done():
                        commit_ok = not pending_fut.cancelled() and pending_fut.exception() is None
                        break
                except Exception as commit_err:
                    # Failed commits remain handled by _reconcile_pending_commit.
                    _ = commit_err
                    break
            if commit_ok and pending_res_id not in counted_commit_res_ids:
                counted_commit_res_ids.add(pending_res_id)
                committed_video_credits += pending_cr
        if pending_cancel is not None:
            if committed_video_credits > 0:
                video_spent_attr = "video_credits_spent"
                with contextlib.suppress(AttributeError, TypeError):
                    setattr(pending_cancel, video_spent_attr, committed_video_credits)
            raise pending_cancel from None
        flat_excs: list[BaseException] = []
        stack: list[BaseException] = list(reversed(eg.exceptions))
        while stack:
            item = stack.pop()
            if isinstance(item, BaseExceptionGroup) and item.exceptions:
                stack.extend(reversed(item.exceptions))
            else:
                flat_excs.append(item)
        primary_excs = [e for e in flat_excs if not isinstance(e, _PrimaryBeatDependencyError)]
        chosen_exc = primary_excs[0] if primary_excs else flat_excs[0]
        if committed_video_credits > 0:
            video_spent_attr = "video_credits_spent"
            with contextlib.suppress(AttributeError, TypeError):
                setattr(chosen_exc, video_spent_attr, committed_video_credits)
            if isinstance(chosen_exc, RunCreditBudgetExceededError):
                chosen_exc.details = {
                    **chosen_exc.details,
                    "video_credits_spent": committed_video_credits,
                }
        raise chosen_exc from None

    results: list[dict[str, Any]] = []
    missing_beats: list[str] = []
    for dec, res in zip(decisions, ordered_results, strict=True):
        if res is None:
            missing_beats.append(dec.beat_id)
        else:
            results.append(res)
    if missing_beats or len(results) != len(decisions):
        incomplete_err = RuntimeError(
            f"Video plate materialization incomplete; dropped or cancelled beats: {missing_beats}"
        )
        if committed_video_credits > 0:
            video_spent_attr = "video_credits_spent"
            setattr(incomplete_err, video_spent_attr, committed_video_credits)
        raise incomplete_err
    return {
        "project_id": options.project_id,
        "subject_id": subject_id,
        "fps": fps,
        "resolution": [width, height],
        "shots": results,
    }
