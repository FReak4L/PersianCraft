"""Zero-Trust file-based cross-unit IPC queue for split_render_worker preview renders.

Bridges credential-holding API/MCP units (which block Chromium/FFmpeg via
InaccessiblePaths and run with ``split_render_worker=True``) to an isolated
``persiancraft preview-worker`` unit that renders frames under
``ResourceGovernor`` admission control.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import fcntl
import hashlib
import inspect
import json
import logging
import math
import os
import re
import secrets
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any

from persiancraft.compositor.graph import resolve_effective_spec, resolve_safe_area_rect
from persiancraft.core.capsules import resolve_project_render_profile
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
    normalize_project_references,
)
from persiancraft.core.domain import (
    AdCampaignSpec,
    AspectRatio,
    BrandKitSpec,
    PluginKind,
    ProjectSpecV1,
    RectPx,
    validate_stored_project_json,
)
from persiancraft.core.governor import InsufficientResourcesError, ResourceGovernorError
from persiancraft.core.security import redact_secrets, redact_value
from persiancraft.core.themes import (
    DEFAULT_STYLE_PACK_ID,
    RenderProfileSpec,
    resolve_theme_tokens,
)
from persiancraft.pipeline.runner import (
    _HERO_APPROVAL_EXTENSION_KEYS,
    ModularPipelineRunner,
    PipelineExecutionError,
    _apply_aspect_ratio_override,
    _normalize_order_sensitive_for_digest,
    _run_in_thread_held_until_settled,
)
from persiancraft.providers.render.cdp_ffmpeg import (
    compute_beat_midpoint_timestamps,
    derive_preview_output_paths,
)

logger = logging.getLogger(__name__)

JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

DEFAULT_DISPATCH_TIMEOUT_SECONDS = 45.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.15
DEFAULT_STALE_MAX_AGE_SECONDS = 3600.0
DEFAULT_PROCESSING_STALE_SECONDS = 330.0
DEFAULT_MAX_QUEUE_DEPTH = 12
DEFAULT_RETRY_AFTER_SECONDS = 5
MAX_QUEUE_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB hard safety cap
MAX_WORKER_TIMEOUT_SECONDS = 300.0
_PUBLISH_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (0.05, 0.15)

_QUEUE_SUBDIRS: tuple[str, str, str] = ("requests", "responses", "processing")
_VALID_KINDS: frozenset[str] = frozenset({"frame", "contact_sheet"})
_VALID_FORMATS: frozenset[str] = frozenset({"jpeg", "png"})
_PREVIEW_IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


class PreviewQueueError(PipelineExecutionError):
    """Structured IPC error raised by FileQueuePreviewDispatcher / PreviewQueueWorker."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        code: str = "preview_queue_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, code=code, details=details)


class PreviewQueueTimeoutError(PreviewQueueError):
    """Raised when the split preview worker does not reply within the bounded deadline."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 504,
        code: str = "preview_queue_timeout",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, code=code, details=details)


class PreviewQueueSecurityError(PreviewQueueError):
    """Raised on invalid IDs, symlink attacks, or path containment violations."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str = "preview_queue_security_violation",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, code=code, details=details)


class PreviewQueueOverloadedError(PreviewQueueError):
    """Raised with HTTP 429 when preview queue depth reaches the backpressure cap."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: int = DEFAULT_RETRY_AFTER_SECONDS,
        details: dict[str, Any] | None = None,
    ) -> None:
        merged = dict(details or {})
        merged["retry_after_seconds"] = max(1, int(retry_after_seconds))
        super().__init__(
            message,
            status_code=429,
            code="preview_queue_overloaded",
            details=merged,
        )


def _enqueue_request_under_cap(
    queue_dir: Path,
    req_path: Path,
    request_payload: dict[str, Any],
    *,
    max_queue_depth: int,
    retry_after_seconds: int,
    project_id: str,
    cancel_event: threading.Event | None = None,
) -> None:
    """Atomically verify queue depth and publish request JSON under a cancellable advisory flock."""
    requests_dir, _responses_dir, processing_dir = _ensure_queue_dirs(queue_dir)
    lock_path = _safe_child(queue_dir, ".enqueue.lock")
    open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(lock_path), open_flags, 0o600)
    locked = False
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Preview queue enqueue flock cancelled")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError:
                if cancel_event is not None:
                    cancel_event.wait(0.01)
                else:
                    time.sleep(0.01)
        active_depth = _count_active_queue_depth(requests_dir, processing_dir)
        if active_depth >= max_queue_depth:
            raise PreviewQueueOverloadedError(
                f"Preview queue overloaded ({active_depth}/{max_queue_depth} pending/active); "
                f"retry after {retry_after_seconds}s.",
                retry_after_seconds=retry_after_seconds,
                details={
                    "project_id": project_id,
                    "queue_depth": active_depth,
                    "max_queue_depth": max_queue_depth,
                },
            )
        _write_json_atomic_secure(req_path, request_payload)
    finally:
        if locked:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(fd)


def _count_active_queue_depth(requests_dir: Path, processing_dir: Path) -> int:
    """Count unique regular JSON request files currently pending or actively processing."""
    seen: set[str] = set()
    for d in (requests_dir, processing_dir):
        if not d.exists() or d.is_symlink() or not d.is_dir():
            continue
        for entry in d.iterdir():
            name = entry.name
            if name.startswith(".") or not name.endswith(".json") or entry.is_symlink():
                continue
            try:
                if stat.S_ISREG(entry.lstat().st_mode):
                    seen.add(name)
            except OSError:
                continue
    return len(seen)


def _require_regex_id(
    value: Any,
    pattern: re.Pattern[str],
    *,
    code: str,
    message: str,
) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise PreviewQueueSecurityError(message, code=code)
    return value


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _safe_child(base: Path, name: str) -> Path:
    """Resolve a strictly single-level, non-symlink child path contained inside ``base``."""
    if (
        not isinstance(name, str)
        or not name
        or "\x00" in name
        or "/" in name
        or "\\" in name
        or name in {".", ".."}
        or ".." in name
        or Path(name).name != name
    ):
        raise PreviewQueueSecurityError(
            f"Unsafe preview queue filename rejected: {name!r}",
            code="unsafe_queue_filename",
        )
    if base.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing symlink queue directory: {base}",
            code="symlink_not_allowed",
        )
    base_resolved = base.resolve()
    candidate = base / name
    if candidate.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing symlink inside preview queue: {name!r}",
            code="symlink_not_allowed",
        )
    cand_resolved = candidate.resolve(strict=False)
    if cand_resolved.parent != base_resolved:
        raise PreviewQueueSecurityError(
            f"Path escapes preview queue directory: {name!r}",
            code="path_traversal_blocked",
        )
    return candidate


def _ensure_queue_dirs(queue_dir: Path) -> tuple[Path, Path, Path]:
    """Create and verify non-symlink ``requests/``, ``responses/``, ``processing/`` subdirs."""
    root = Path(queue_dir)
    if root.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing symlink preview queue root: {root}",
            code="symlink_not_allowed",
        )
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise PreviewQueueSecurityError(
            f"Preview queue root must be a real directory: {root}",
            code="invalid_queue_root",
        )

    dirs: list[Path] = []
    for sub in _QUEUE_SUBDIRS:
        sub_path = _safe_child(root, sub)
        sub_path.mkdir(parents=True, exist_ok=True)
        if sub_path.is_symlink() or not sub_path.is_dir():
            raise PreviewQueueSecurityError(
                f"Preview queue subdirectory must be a real directory: {sub_path}",
                code="symlink_not_allowed",
            )
        dirs.append(sub_path)
    return dirs[0], dirs[1], dirs[2]


def _write_json_atomic_secure(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write redacted JSON with 0o600 permissions via temp + fsync + os.replace."""
    parent = target_path.parent
    if parent.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing write into symlink directory: {parent}",
            code="symlink_not_allowed",
        )
    parent.mkdir(parents=True, exist_ok=True)
    if target_path.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing overwrite of symlink target: {target_path.name}",
            code="symlink_not_allowed",
        )

    safe_payload = redact_value(payload)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            if hasattr(os, "fchmod"):
                os.fchmod(handle.fileno(), 0o600)
            json.dump(safe_payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        if target_path.is_symlink():
            raise PreviewQueueSecurityError(
                f"Refusing overwrite of symlink target: {target_path.name}",
                code="symlink_not_allowed",
            )
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def _read_json_nofollow(path: Path) -> dict[str, Any]:
    """Read and parse a regular JSON file with ``O_NOFOLLOW | O_NONBLOCK`` and byte-size cap."""
    if path.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing to read symlink file: {path.name}",
            code="symlink_not_allowed",
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PreviewQueueSecurityError(
                f"Refusing symlink detected via O_NOFOLLOW: {path.name}",
                code="symlink_not_allowed",
            ) from exc
        if exc.errno == errno.ENXIO:
            raise PreviewQueueSecurityError(
                f"Refusing non-regular queue file: {path.name}",
                code="invalid_queue_file",
            ) from exc
        raise

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PreviewQueueSecurityError(
                f"Refusing non-regular queue file: {path.name}",
                code="invalid_queue_file",
            )
        if st.st_size > MAX_QUEUE_PAYLOAD_BYTES:
            raise PreviewQueueSecurityError(
                f"Queue payload exceeds {MAX_QUEUE_PAYLOAD_BYTES} bytes: {path.name}",
                code="queue_payload_too_large",
            )
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1  # Ownership transferred to file object
            data = json.load(handle)
    except json.JSONDecodeError as exc:
        raise PreviewQueueError(
            f"Malformed JSON in preview queue file '{path.name}': {exc}",
            status_code=400,
            code="invalid_queue_json",
        ) from exc
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)

    if not isinstance(data, dict):
        raise PreviewQueueError(
            f"Preview queue file '{path.name}' must contain a JSON object.",
            status_code=400,
            code="invalid_queue_json",
        )
    return data


def _safe_unlink(path: Path) -> None:
    """Unlink a regular queue file without following symlinks."""
    if path.is_symlink():
        raise PreviewQueueSecurityError(
            f"Refusing to unlink symlink: {path.name}",
            code="symlink_not_allowed",
        )
    path.unlink(missing_ok=True)


def _validate_contained_path(raw_path: Any, allowed_roots: Sequence[Path]) -> Path:
    """Verify an output path is absolute, symlink-free, and strictly inside ``allowed_roots``."""
    if not isinstance(raw_path, (str, Path)):
        raise PreviewQueueSecurityError(
            "Preview output_path must be a string path.",
            code="invalid_preview_path",
        )
    raw_str = str(raw_path)
    if not raw_str.strip() or "\x00" in raw_str:
        raise PreviewQueueSecurityError(
            "Preview output_path is empty or contains NUL bytes.",
            code="invalid_preview_path",
        )
    candidate = Path(raw_str)
    if not candidate.is_absolute():
        raise PreviewQueueSecurityError(
            "Preview output_path must be an absolute path.",
            code="invalid_preview_path",
        )
    if candidate.is_symlink():
        raise PreviewQueueSecurityError(
            "Refusing symlink preview output_path.",
            code="symlink_not_allowed",
        )

    cand_resolved = candidate.resolve(strict=False)
    for root in allowed_roots:
        root_path = Path(root)
        root_resolved = root_path.resolve()
        if not cand_resolved.is_relative_to(root_resolved):
            continue
        # Walk every component strictly below the allowed root on both the raw candidate
        # (if syntactically rooted under root/root_resolved) and the resolved path to reject
        # intermediate symlinks.
        for base_root in (root_path, root_resolved):
            if candidate.is_relative_to(base_root):
                cur_raw = base_root
                for part in candidate.relative_to(base_root).parts:
                    cur_raw = cur_raw / part
                    if cur_raw.is_symlink():
                        raise PreviewQueueSecurityError(
                            f"Refusing symlink component in preview output_path: {part!r}",
                            code="symlink_not_allowed",
                        )
        rel_parts = cand_resolved.relative_to(root_resolved).parts
        cur = root_resolved
        for part in rel_parts:
            cur = cur / part
            if cur.is_symlink():
                raise PreviewQueueSecurityError(
                    f"Refusing symlink component in preview output_path: {part!r}",
                    code="symlink_not_allowed",
                )
        return cand_resolved

    raise PreviewQueueSecurityError(
        "Preview output_path escapes allowed worker data directory.",
        code="invalid_preview_path",
    )


def _validate_preview_output_target(
    raw_output: Any,
    allowed_roots: Sequence[Path],
    *,
    kind: str,
    preview_frames: Sequence[int] | None,
    contact_sheet: str | tuple[int, int] | None,
    frame_format: str,
) -> Path:
    """Validate preview output_path and derived filenames against CWE-61 symlink traversal."""
    validated_output = _validate_contained_path(raw_output, allowed_roots)
    default_ext = ".png" if frame_format == "png" else ".jpg"
    is_sheet = kind == "contact_sheet" or contact_sheet is not None

    if validated_output.is_dir():
        for entry in validated_output.iterdir():
            if entry.is_symlink():
                raise PreviewQueueSecurityError(
                    f"Refusing symlink inside preview output directory: {entry.name!r}",
                    code="symlink_not_allowed",
                )
        default_name = f"contact_sheet{default_ext}" if is_sheet else f"preview{default_ext}"
        concrete_target = validated_output / default_name
        derived_names: set[str] = {
            default_name,
            "preview_bundle.json",
            "contact_sheet.jpg",
            "contact_sheet.jpeg",
            "contact_sheet.png",
            "preview.jpg",
            "preview.jpeg",
            "preview.png",
            "preview_000.jpg",
            "preview_000.jpeg",
            "preview_000.png",
            f"{concrete_target.stem}_preview{default_ext}",
        }
        if is_sheet:
            derived_names.update(
                {
                    f"{default_name}.meta.json",
                    "contact_sheet.jpg.meta.json",
                    "contact_sheet.jpeg.meta.json",
                    "contact_sheet.png.meta.json",
                }
            )
        for derived in derive_preview_output_paths(
            concrete_target,
            preview_frames=preview_frames,
            has_contact_sheet=is_sheet,
            frame_format=frame_format,
        ):
            derived_names.add(derived.name)
        for name in sorted(derived_names):
            derived_path = validated_output / name
            if derived_path.is_symlink():
                raise PreviewQueueSecurityError(
                    f"Refusing symlink derived preview output: {name!r}",
                    code="symlink_not_allowed",
                )
            _validate_contained_path(derived_path, allowed_roots)
        return concrete_target

    target_dir = validated_output.parent
    _validate_contained_path(target_dir, allowed_roots)
    out_ext = validated_output.suffix.lower()
    effective_ext = out_ext if out_ext in _PREVIEW_IMAGE_EXTS else default_ext
    stem = validated_output.stem

    derived_paths: list[Path] = [
        target_dir / "preview_bundle.json",
        target_dir / f"{stem}_preview{effective_ext}",
        *derive_preview_output_paths(
            validated_output,
            preview_frames=preview_frames,
            has_contact_sheet=is_sheet,
            frame_format=frame_format,
        ),
    ]
    if validated_output.suffix != effective_ext and preview_frames:
        alt_target = target_dir / f"{stem}{effective_ext}"
        derived_paths.extend(
            derive_preview_output_paths(
                alt_target,
                preview_frames=preview_frames,
                has_contact_sheet=is_sheet,
                frame_format=frame_format,
            )
        )
    if out_ext not in _PREVIEW_IMAGE_EXTS:
        for candidate_name in (
            f"contact_sheet{default_ext}",
            f"preview{default_ext}",
            f"preview_000{default_ext}",
        ):
            derived_paths.append(target_dir / candidate_name)
    if is_sheet:
        derived_paths.append(validated_output.with_name(f"{validated_output.name}.meta.json"))
        if validated_output.suffix != effective_ext:
            derived_paths.append(target_dir / f"{stem}{effective_ext}.meta.json")
        derived_paths.append(target_dir / f"contact_sheet{default_ext}.meta.json")

    seen_derived: set[Path] = set()
    for derived_path in derived_paths:
        if derived_path in seen_derived:
            continue
        seen_derived.add(derived_path)
        if derived_path.is_symlink():
            raise PreviewQueueSecurityError(
                f"Refusing symlink derived preview output: {derived_path.name!r}",
                code="symlink_not_allowed",
            )
        _validate_contained_path(derived_path, allowed_roots)

    return validated_output


def _enum_str(value: Any) -> str:
    if isinstance(value, Enum):
        return str(value.value)
    return str(value or "")


def _canonical_sha256(payload: dict[str, Any]) -> str:
    normalized = _normalize_order_sensitive_for_digest(payload)
    canonical = json.dumps(normalized, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _project_beat_for_digest(beat: Any) -> dict[str, Any]:
    fields_set = getattr(beat, "model_fields_set", ())
    scene_type_explicit = "scene_type" in fields_set
    beat_dict: dict[str, Any] = {
        "id": str(beat.id),
        "index": int(beat.index),
        "is_hook": bool(beat.is_hook),
        "display_text": str(beat.display_text),
        "tts_text": str(beat.tts_text),
        "target_duration_ms": int(beat.target_duration_ms),
        "visual_mode": _enum_str(beat.visual_mode),
        "scene_type_explicit": scene_type_explicit,
        "scene_props": dict(beat.scene_props),
        "asset_refs": list(beat.asset_refs),
        "camera_preset": str(beat.camera_preset),
        "puppet_state": dict(beat.puppet_state),
        "beat_overlays": [ov.model_dump(mode="json") for ov in beat.beat_overlays],
        "transition_in": _enum_str(beat.transition_in),
        "transition_ms": int(beat.transition_ms),
    }
    if scene_type_explicit:
        beat_dict["scene_type"] = str(beat.scene_type).strip()
    speaker_val = str(beat.speaker_id).strip()
    if speaker_val and speaker_val != "narrator":
        beat_dict["speaker_id"] = speaker_val
    if beat.tone_tag is not None:
        beat_dict["tone_tag"] = beat.tone_tag
    raw_voff = getattr(beat, "visual_offset_ms", 0)
    if isinstance(raw_voff, int) and not isinstance(raw_voff, bool) and raw_voff != 0:
        beat_dict["visual_offset_ms"] = raw_voff
    raw_world = getattr(beat, "world_id", None)
    if isinstance(raw_world, str) and raw_world.strip():
        beat_dict["world_id"] = raw_world.strip()
    return beat_dict


def compute_project_revision_digest(spec: ProjectSpecV1) -> str:
    """Compute a deterministic SHA-256 revision digest covering all render-affecting inputs."""
    spec = normalize_project_references(spec)
    meta = spec.project_meta
    beats_projection = [_project_beat_for_digest(beat) for beat in spec.beats]
    hook_variants_projection = [
        [_project_beat_for_digest(beat) for beat in variant]
        for variant in (spec.hook_variants or [])
    ]
    disclosure_payload = spec.disclosure.model_dump(mode="json")
    if (
        hasattr(spec.disclosure, "model_fields_set")
        and "voice_provenance" not in spec.disclosure.model_fields_set
        and isinstance(disclosure_payload, dict)
    ):
        disclosure_payload.pop("voice_provenance", None)
    filtered_extensions = {
        k: v
        for k, v in (spec.extensions or {}).items()
        if k not in _HERO_APPROVAL_EXTENSION_KEYS
    }
    return _canonical_sha256(
        {
            "project_id": str(meta.id),
            "lang": str(meta.lang),
            "brand_kit_id": meta.brand_kit_id,
            "ad_campaign_id": meta.ad_campaign_id,
            "style_pack_id": str(meta.style_pack_id),
            "typography_pack_id": str(meta.typography_pack_id),
            "safe_zone_profile": str(meta.safe_zone_profile),
            "aspect_ratio": str(meta.aspect_ratio),
            "format_profile": str(meta.format_profile),
            "duration_band": str(meta.duration_band),
            "fps": int(meta.fps),
            "width": int(meta.width),
            "height": int(meta.height),
            "clean_plate_export": bool(meta.clean_plate_export),
            "custom_overlays": [ov.model_dump(mode="json") for ov in spec.custom_overlays],
            "disclosure": disclosure_payload,
            "extensions": filtered_extensions,
            "beats": beats_projection,
            "hook_variants": hook_variants_projection,
        }
    )


def compute_bundle_revision_digest(bundle_payload: dict[str, Any]) -> str | None:
    """Extract the canonical project revision digest embedded in a preview bundle payload.

    Returns ``None`` when the bundle lacks an explicit revision digest so the worker fails closed
    and rebuilds from the live project spec rather than reusing a potentially stale bundle.
    """
    for key in ("project_spec_digest", "spec_digest"):
        raw = bundle_payload.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def compute_legacy_project_revision_digest(spec: ProjectSpecV1) -> str:
    """Compute the pre-Wave-5 legacy revision digest for backwards-compatible queue pinning."""
    spec = normalize_project_references(spec)
    beats_projection = [
        {
            "id": str(beat.id),
            "index": int(beat.index),
            "is_hook": bool(beat.is_hook),
            "display_text": str(beat.display_text),
            "tts_text": str(beat.tts_text),
            "target_duration_ms": int(beat.target_duration_ms),
            "visual_mode": _enum_str(beat.visual_mode),
            "scene_type": str(beat.scene_type).strip(),
        }
        for beat in spec.beats
    ]
    return _canonical_sha256(
        {
            "project_id": str(spec.project_meta.id),
            "lang": str(spec.project_meta.lang),
            "style_pack_id": str(spec.project_meta.style_pack_id),
            "typography_pack_id": str(spec.project_meta.typography_pack_id),
            "fps": int(spec.project_meta.fps),
            "beats": beats_projection,
        }
    )


def compute_legacy_bundle_revision_digest(bundle_payload: Mapping[str, Any]) -> str | None:
    """Compute the legacy revision digest from a digest-less bundle carrying beats/canvas metadata.

    Returns ``None`` for minimal synthetic payloads that omit beats or canvas FPS metadata.
    """
    project_id = bundle_payload.get("project_id")
    raw_beats = bundle_payload.get("beats")
    raw_canvas = bundle_payload.get("canvas")
    if (
        not isinstance(project_id, str)
        or not isinstance(raw_beats, list)
        or not isinstance(raw_canvas, dict)
        or "fps" not in raw_canvas
    ):
        return None

    fps_raw = raw_canvas.get("fps")
    if isinstance(fps_raw, bool) or not isinstance(fps_raw, int):
        return None

    beats_projection: list[dict[str, Any]] = []
    for raw_beat in raw_beats:
        if not isinstance(raw_beat, dict):
            return None
        beat_id = raw_beat.get("id")
        beat_index = raw_beat.get("index")
        target_ms = raw_beat.get("target_duration_ms")
        if (
            not isinstance(beat_id, str)
            or isinstance(beat_index, bool)
            or not isinstance(beat_index, int)
            or isinstance(target_ms, bool)
            or not isinstance(target_ms, int)
        ):
            return None
        beats_projection.append(
            {
                "id": beat_id,
                "index": beat_index,
                "is_hook": bool(raw_beat.get("is_hook", False)),
                "display_text": str(raw_beat.get("display_text", "")),
                "tts_text": str(raw_beat.get("tts_text", "")),
                "target_duration_ms": target_ms,
                "visual_mode": _enum_str(raw_beat.get("visual_mode", "")),
                "scene_type": str(raw_beat.get("scene_type", "")).strip(),
            }
        )

    return _canonical_sha256(
        {
            "project_id": project_id,
            "lang": str(bundle_payload.get("lang", "")),
            "style_pack_id": str(bundle_payload.get("style_pack_id", "")),
            "typography_pack_id": str(bundle_payload.get("typography_pack_id", "")),
            "fps": fps_raw,
            "beats": beats_projection,
        }
    )


def compute_effective_composition_digest(
    spec: ProjectSpecV1,
    *,
    brand_kit: BrandKitSpec | None = None,
    ad_campaign: AdCampaignSpec | None = None,
    campaign_active: bool | None = None,
    theme_pack: Mapping[str, Any] | None = None,
    render_profile: RenderProfileSpec | Mapping[str, Any] | None = None,
    safe_area: RectPx | Mapping[str, Any] | None = None,
    safe_zones_path: Path | None = None,
    now: datetime | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest of the effective resolved preview composition.

    Incorporates the normalized project spec, live resolved ``BrandKit``, live resolved
    ``AdCampaign`` (including its schedule window and active status at ``now``), resolved
    ``theme_pack``, resolved ``render_profile``, and clamped effective ``safe_area`` rectangle
    so in-place edits, safe-zone updates, or campaign start/expiry transitions invalidate
    prebuilt bundle reuse cleanly.
    """
    normalized = normalize_project_references(spec)
    spec_digest = compute_project_revision_digest(normalized)
    bk_payload = brand_kit.model_dump(mode="json") if brand_kit is not None else None
    ad_payload = ad_campaign.model_dump(mode="json") if ad_campaign is not None else None
    eff_campaign_active = (
        bool(campaign_active)
        if campaign_active is not None
        else (ad_campaign is not None and ad_campaign.is_active_at(now))
    )
    rp_payload: dict[str, Any] | None
    if isinstance(render_profile, RenderProfileSpec):
        rp_payload = render_profile.model_dump(mode="json")
    elif isinstance(render_profile, Mapping):
        rp_payload = dict(render_profile)
    else:
        rp_payload = None
    tp_payload = dict(theme_pack) if isinstance(theme_pack, Mapping) else None
    sa_payload: dict[str, Any]
    if isinstance(safe_area, RectPx):
        sa_payload = safe_area.model_dump(mode="json")
    elif isinstance(safe_area, Mapping):
        sa_payload = dict(safe_area)
    else:
        sa_payload = resolve_safe_area_rect(
            normalized, safe_zones_path=safe_zones_path
        ).model_dump(mode="json")
    return _canonical_sha256(
        {
            "schema_version": 1,
            "project_spec_digest": spec_digest,
            "brand_kit": bk_payload,
            "ad_campaign": ad_payload,
            "ad_campaign_active": eff_campaign_active,
            "theme_pack": tp_payload,
            "render_profile": rp_payload,
            "safe_area": sa_payload,
        }
    )


def compute_live_effective_composition_digest(
    container: StudioContainer,
    spec: ProjectSpecV1,
    *,
    brand_kit: BrandKitSpec | None = None,
    ad_campaign: AdCampaignSpec | None = None,
    campaign_active: bool | None = None,
    theme_pack: Mapping[str, Any] | None = None,
    render_profile: RenderProfileSpec | Mapping[str, Any] | None = None,
    safe_area: RectPx | Mapping[str, Any] | None = None,
    aspect_ratio: AspectRatio | None = None,
    now: datetime | None = None,
) -> str:
    """Resolve theme_pack/render_profile/safe_area identically to runner and compute digest."""
    normalized = normalize_project_references(spec)
    effective_spec = resolve_effective_spec(normalized, brand_kit)
    if aspect_ratio is not None:
        effective_spec = _apply_aspect_ratio_override(effective_spec, aspect_ratio)
    config_dir = container.settings.resolved_config_dir()
    resolved_theme_pack: Mapping[str, Any]
    if isinstance(theme_pack, Mapping):
        resolved_theme_pack = theme_pack
    else:
        raw_theme_pack_id = (
            effective_spec.extensions.get("theme_pack")
            or effective_spec.project_meta.style_pack_id
            or DEFAULT_STYLE_PACK_ID
        )
        theme_pack_id = str(raw_theme_pack_id).strip() or DEFAULT_STYLE_PACK_ID
        resolved_theme_pack = resolve_theme_tokens(theme_pack_id, config_dir=config_dir)
    resolved_render_profile: RenderProfileSpec | Mapping[str, Any]
    if render_profile is not None:
        resolved_render_profile = render_profile
    else:
        resolved_render_profile, _ = resolve_project_render_profile(
            effective_spec,
            theme_pack=resolved_theme_pack,
            config_dir=config_dir,
        )
    resolved_safe_area = (
        safe_area
        if safe_area is not None
        else resolve_safe_area_rect(
            effective_spec, safe_zones_path=container.safe_zones_path()
        )
    )
    return compute_effective_composition_digest(
        normalized,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        campaign_active=campaign_active,
        theme_pack=resolved_theme_pack,
        render_profile=resolved_render_profile,
        safe_area=resolved_safe_area,
        now=now,
    )


def compute_bundle_composition_digest(bundle_payload: dict[str, Any]) -> str | None:
    """Extract the effective composition digest embedded in a preview bundle payload."""
    for key in ("effective_composition_digest", "composition_digest"):
        raw = bundle_payload.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


async def _await_uninterruptibly[T](task: asyncio.Task[T]) -> T:
    """Await a Task to completion even if repeated CancelledError arrives."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


def _coerce_optional_aspect_ratio(value: Any) -> AspectRatio | None:
    if value is None:
        return None
    if value == "9:16":
        return "9:16"
    if value == "16:9":
        return "16:9"
    if value == "1:1":
        return "1:1"
    if value == "4:5":
        return "4:5"
    raise PreviewQueueError(
        f"Unsupported aspect_ratio in preview request: {value!r}",
        status_code=400,
        code="invalid_preview_options",
    )


def _parse_preview_frames(value: Any) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise PreviewQueueError(
            "preview_frames must be a list of non-negative integers.",
            status_code=400,
            code="invalid_preview_options",
        )
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise PreviewQueueError(
                f"Invalid timestamp in preview_frames: {item!r}",
                status_code=400,
                code="invalid_preview_options",
            )
        out.append(item)
    return out


def plan_contact_sheet_timestamps(
    bundle_payload: dict[str, Any],
    contact_sheet: str | tuple[int, int] | list[int],
) -> list[int]:
    """Compute beat-midpoint contact-sheet timestamps matching cdp_pipe.mjs."""
    if isinstance(contact_sheet, str):
        parts = contact_sheet.lower().split("x", 1)
        if len(parts) != 2:
            raise ValueError(f"Unsupported contact_sheet specification: {contact_sheet!r}")
        cols, rows = int(parts[0].strip()), int(parts[1].strip())
    elif isinstance(contact_sheet, (tuple, list)) and len(contact_sheet) == 2:
        cols, rows = int(contact_sheet[0]), int(contact_sheet[1])
    else:
        raise ValueError(f"Unsupported contact_sheet specification: {contact_sheet!r}")
    raw_comp_graph = bundle_payload.get("composition_graph")
    raw_graph = bundle_payload.get("graph")
    raw_canvas = bundle_payload.get("canvas")
    if isinstance(raw_comp_graph, dict) and raw_comp_graph:
        effective_graph: dict[str, Any] = raw_comp_graph
        total_ms = effective_graph.get("total_duration_ms") or None
    elif isinstance(raw_graph, dict) and raw_graph:
        effective_graph = raw_graph
        total_ms = effective_graph.get("total_duration_ms") or None
    elif isinstance(raw_canvas, dict) and raw_canvas:
        effective_graph = raw_canvas
        total_ms = (
            effective_graph.get("total_duration_ms")
            or bundle_payload.get("total_duration_ms")
            or None
        )
    else:
        effective_graph = bundle_payload
        total_ms = effective_graph.get("total_duration_ms") or None
    raw_fps = effective_graph.get("fps")
    fps = int(raw_fps) if raw_fps else 60
    return compute_beat_midpoint_timestamps(
        bundle_payload.get("beats"),
        max(1, cols * rows),
        total_duration_ms=total_ms,
        fps=fps,
    )


def _parse_contact_sheet(value: Any) -> str | tuple[int, int] | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise PreviewQueueError(
                "contact_sheet string must be non-empty.",
                status_code=400,
                code="invalid_preview_options",
            )
        return cleaned
    if isinstance(value, (list, tuple)) and len(value) == 2:
        cols, rows = value
        if (
            isinstance(cols, bool)
            or isinstance(rows, bool)
            or not isinstance(cols, int)
            or not isinstance(rows, int)
            or cols < 1
            or rows < 1
        ):
            raise PreviewQueueError(
                "contact_sheet dimensions must be positive integers.",
                status_code=400,
                code="invalid_preview_options",
            )
        return (cols, rows)
    raise PreviewQueueError(
        f"Unsupported contact_sheet specification: {value!r}",
        status_code=400,
        code="invalid_preview_options",
    )


def purge_stale_files(
    queue_dir: Path,
    *,
    max_age_seconds: float = DEFAULT_STALE_MAX_AGE_SECONDS,
    processing_max_age_seconds: float | None = None,
    now: float | None = None,
) -> dict[str, int]:
    """Delete stale regular files older than ``max_age_seconds`` across queue subdirectories.

    Never follows symlinks; symlinks are skipped and counted in ``skipped_symlinks``.
    """
    if (
        isinstance(max_age_seconds, bool)
        or not math.isfinite(float(max_age_seconds))
        or max_age_seconds < 0
    ):
        raise ValueError(f"max_age_seconds must be finite and >= 0, got {max_age_seconds!r}")
    if processing_max_age_seconds is not None and (
        isinstance(processing_max_age_seconds, bool)
        or not math.isfinite(float(processing_max_age_seconds))
        or processing_max_age_seconds < 0
    ):
        raise ValueError(
            "processing_max_age_seconds must be finite and >= 0, "
            f"got {processing_max_age_seconds!r}"
        )
    reference_now = time.time() if now is None else float(now)
    default_cutoff = reference_now - float(max_age_seconds)
    processing_cutoff = (
        reference_now - float(processing_max_age_seconds)
        if processing_max_age_seconds is not None
        else default_cutoff
    )

    counts: dict[str, int] = {
        "requests": 0,
        "responses": 0,
        "processing": 0,
        "total": 0,
        "skipped_symlinks": 0,
    }
    root = Path(queue_dir)
    if not root.exists() or root.is_symlink():
        return counts

    for sub in _QUEUE_SUBDIRS:
        sub_dir = root / sub
        if not sub_dir.exists() or sub_dir.is_symlink() or not sub_dir.is_dir():
            continue
        sub_cutoff = processing_cutoff if sub == "processing" else default_cutoff
        for entry in list(sub_dir.iterdir()):
            try:
                if entry.is_symlink():
                    counts["skipped_symlinks"] += 1
                    continue
                lstat_res = entry.lstat()
                if not stat.S_ISREG(lstat_res.st_mode):
                    continue
                if lstat_res.st_mtime <= sub_cutoff:
                    entry.unlink(missing_ok=True)
                    counts[sub] += 1
                    counts["total"] += 1
            except OSError:
                continue
    return counts


class FileQueuePreviewDispatcher:
    """Atomic file-queue dispatcher for ``ModularPipelineRunner``'s ``preview_dispatcher`` seam."""

    def __init__(
        self,
        queue_dir: Path,
        *,
        timeout_seconds: float = DEFAULT_DISPATCH_TIMEOUT_SECONDS,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        max_queue_depth: int = DEFAULT_MAX_QUEUE_DEPTH,
        retry_after_seconds: int = DEFAULT_RETRY_AFTER_SECONDS,
    ) -> None:
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")
        if isinstance(poll_interval_seconds, bool) or poll_interval_seconds <= 0:
            raise ValueError(
                f"poll_interval_seconds must be > 0, got {poll_interval_seconds!r}"
            )
        if isinstance(max_queue_depth, bool) or max_queue_depth < 1:
            raise ValueError(f"max_queue_depth must be >= 1, got {max_queue_depth!r}")
        if isinstance(retry_after_seconds, bool) or retry_after_seconds < 1:
            raise ValueError(f"retry_after_seconds must be >= 1, got {retry_after_seconds!r}")
        self.queue_dir = Path(queue_dir)
        self.timeout_seconds = float(timeout_seconds)
        self.poll_interval_seconds = float(poll_interval_seconds)
        self.max_queue_depth = int(max_queue_depth)
        self.retry_after_seconds = int(retry_after_seconds)
        self._enqueue_lock = asyncio.Lock()
        _ensure_queue_dirs(self.queue_dir)

    async def __call__(
        self,
        *,
        bundle_payload: dict[str, Any],
        bundle_path: Path | None = None,
        output_path: Path | None = None,
        preview_frames: Sequence[int] | None = None,
        contact_sheet: str | tuple[int, int] | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = 85,
        aspect_ratio: str | None = None,
        timeout_seconds: float | None = None,
        job_id: str | None = None,
        expected_spec_digest: str | None = None,
        expected_composition_digest: str | None = None,
    ) -> dict[str, Any]:
        """Enqueue a preview request atomically and await the worker's response JSON."""
        if not isinstance(bundle_payload, dict):
            raise PreviewQueueError(
                "bundle_payload must be a dictionary.",
                status_code=400,
                code="invalid_preview_options",
            )
        project_id = _require_regex_id(
            bundle_payload.get("project_id"),
            PROJECT_ID_RE,
            code="invalid_project_id",
            message="Invalid project_id for preview queue request.",
        )
        resolved_job_id = (
            _require_regex_id(
                job_id,
                JOB_ID_RE,
                code="invalid_job_id",
                message=(
                    "Invalid preview queue job_id; expected 8-64 ASCII [A-Za-z0-9_-] characters."
                ),
            )
            if job_id is not None
            else f"pq_{uuid.uuid4().hex[:20]}"
        )
        attempt_id = secrets.token_hex(12)
        kind = "contact_sheet" if contact_sheet is not None else "frame"

        if timeout_seconds is not None:
            if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
                raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")
            effective_timeout = min(self.timeout_seconds, float(timeout_seconds))
        else:
            effective_timeout = self.timeout_seconds

        serialized_sheet: str | list[int] | None
        if isinstance(contact_sheet, tuple) and len(contact_sheet) == 2:
            serialized_sheet = [int(contact_sheet[0]), int(contact_sheet[1])]
        else:
            serialized_sheet = contact_sheet

        resolved_spec_digest = (
            expected_spec_digest.strip()
            if isinstance(expected_spec_digest, str) and expected_spec_digest.strip()
            else compute_bundle_revision_digest(bundle_payload)
        )
        resolved_legacy_spec_digest = (
            None
            if resolved_spec_digest is not None
            else compute_legacy_bundle_revision_digest(bundle_payload)
        )
        resolved_comp_digest = (
            expected_composition_digest.strip()
            if isinstance(expected_composition_digest, str) and expected_composition_digest.strip()
            else compute_bundle_composition_digest(bundle_payload)
        )

        requests_dir, responses_dir, _processing_dir = await asyncio.to_thread(
            _ensure_queue_dirs, self.queue_dir
        )
        req_path = _safe_child(requests_dir, f"{resolved_job_id}.json")
        resp_path = _safe_child(responses_dir, f"{resolved_job_id}.json")

        # Per-attempt isolation: remove any stale pre-existing response for a reused job_id.
        if resp_path.is_symlink():
            raise PreviewQueueSecurityError(
                f"Refusing symlink response for preview job '{resolved_job_id}'.",
                code="symlink_not_allowed",
            )
        await asyncio.to_thread(_safe_unlink, resp_path)

        now_utc = datetime.now(UTC)
        expires_at_utc = now_utc + timedelta(seconds=effective_timeout)
        request_payload: dict[str, Any] = {
            "schema_version": 1,
            "job_id": resolved_job_id,
            "attempt_id": attempt_id,
            "kind": kind,
            "project_id": project_id,
            "bundle_path": str(bundle_path) if bundle_path is not None else None,
            "output_path": str(output_path) if output_path is not None else None,
            "params": {
                "preview_frames": list(preview_frames) if preview_frames is not None else None,
                "contact_sheet": serialized_sheet,
                "frame_format": frame_format,
                "jpeg_quality": int(jpeg_quality),
                "aspect_ratio": aspect_ratio,
                "timeout_seconds": effective_timeout,
            },
            "created_at_utc": now_utc.isoformat(),
            "expires_at_utc": expires_at_utc.isoformat(),
        }
        if resolved_spec_digest is not None:
            request_payload["expected_spec_digest"] = resolved_spec_digest
        elif resolved_legacy_spec_digest is not None:
            request_payload["expected_legacy_spec_digest"] = resolved_legacy_spec_digest
        if resolved_comp_digest is not None:
            request_payload["expected_composition_digest"] = resolved_comp_digest

        async with self._enqueue_lock:
            cancel_ev = threading.Event()
            enqueue_task: asyncio.Task[None] = asyncio.create_task(
                asyncio.to_thread(
                    _enqueue_request_under_cap,
                    self.queue_dir,
                    req_path,
                    request_payload,
                    max_queue_depth=self.max_queue_depth,
                    retry_after_seconds=self.retry_after_seconds,
                    project_id=project_id,
                    cancel_event=cancel_ev,
                )
            )
            try:
                await asyncio.shield(enqueue_task)
            except asyncio.CancelledError:
                cancel_ev.set()
                # Settle the shielded write thread first so it cannot publish an orphaned
                # request file after cleanup unlinks req_path.
                with contextlib.suppress(BaseException):
                    await _await_uninterruptibly(enqueue_task)
                with contextlib.suppress(OSError, PreviewQueueSecurityError):
                    await _await_uninterruptibly(
                        asyncio.create_task(asyncio.to_thread(_safe_unlink, req_path))
                    )
                raise

        deadline = time.monotonic() + effective_timeout
        current_poll = self.poll_interval_seconds
        max_poll = min(0.5, max(self.poll_interval_seconds, self.poll_interval_seconds * 2.0))
        try:
            while True:
                if resp_path.is_symlink():
                    raise PreviewQueueSecurityError(
                        f"Refusing symlink response for preview job '{resolved_job_id}'.",
                        code="symlink_not_allowed",
                    )
                if resp_path.exists():
                    resp_payload = await asyncio.to_thread(_read_json_nofollow, resp_path)
                    with contextlib.suppress(OSError, PreviewQueueSecurityError):
                        await asyncio.to_thread(_safe_unlink, resp_path)
                    return self._unwrap_response(
                        resolved_job_id,
                        project_id,
                        resp_payload,
                        expected_attempt_id=attempt_id,
                    )

                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    with contextlib.suppress(OSError, PreviewQueueSecurityError):
                        await asyncio.to_thread(_safe_unlink, req_path)
                    raise PreviewQueueTimeoutError(
                        f"Preview worker timed out after {effective_timeout:.2f}s waiting "
                        f"for job '{resolved_job_id}'.",
                        status_code=504,
                        code="preview_queue_timeout",
                        details={
                            "job_id": resolved_job_id,
                            "project_id": project_id,
                            "timeout_seconds": effective_timeout,
                        },
                    )
                jitter = (secrets.randbelow(101) / 1000.0) * current_poll
                await asyncio.sleep(min(current_poll + jitter, remaining))
                current_poll = min(max_poll, current_poll * 1.15)
        except asyncio.CancelledError:
            with contextlib.suppress(OSError, PreviewQueueSecurityError):
                await _await_uninterruptibly(
                    asyncio.create_task(asyncio.to_thread(_safe_unlink, req_path))
                )
            raise

    @staticmethod
    def _unwrap_response(
        expected_job_id: str,
        project_id: str,
        resp_payload: dict[str, Any],
        *,
        expected_attempt_id: str | None = None,
    ) -> dict[str, Any]:
        if resp_payload.get("job_id") != expected_job_id:
            raise PreviewQueueError(
                "Preview worker response job_id mismatch.",
                status_code=502,
                code="preview_dispatch_invalid_response",
                details={"job_id": expected_job_id, "project_id": project_id},
            )
        if resp_payload.get("project_id") != project_id:
            raise PreviewQueueError(
                "Preview worker response project_id mismatch.",
                status_code=502,
                code="preview_dispatch_invalid_response",
                details={"job_id": expected_job_id, "project_id": project_id},
            )
        if (
            expected_attempt_id is not None
            and resp_payload.get("attempt_id") != expected_attempt_id
        ):
            raise PreviewQueueError(
                "Preview worker response attempt_id mismatch.",
                status_code=502,
                code="preview_dispatch_invalid_response",
                details={"job_id": expected_job_id, "project_id": project_id},
            )

        if resp_payload.get("ok") is True:
            result = resp_payload.get("result")
            if not isinstance(result, dict):
                raise PreviewQueueError(
                    "Preview worker returned ok=True without a result dictionary.",
                    status_code=502,
                    code="preview_dispatch_invalid_response",
                    details={"job_id": expected_job_id, "project_id": project_id},
                )
            normalized = dict(result)
            normalized["ok"] = True
            return redact_value(normalized)

        raw_err = resp_payload.get("error")
        err_dict = raw_err if isinstance(raw_err, dict) else {}
        err_code = str(err_dict.get("code") or "preview_worker_error")
        err_msg = redact_secrets(
            str(err_dict.get("message") or "Preview worker failed to render preview.")
        )
        raw_status = err_dict.get("status_code")
        err_status = (
            int(raw_status)
            if isinstance(raw_status, int) and not isinstance(raw_status, bool)
            and 400 <= raw_status <= 599
            else 502
        )
        raw_details = err_dict.get("details")
        err_details = dict(raw_details) if isinstance(raw_details, dict) else {}
        err_details.setdefault("job_id", expected_job_id)
        err_details.setdefault("project_id", project_id)
        raise PreviewQueueError(
            err_msg,
            status_code=err_status,
            code=err_code,
            details=err_details,
        )


class PreviewQueueWorker:
    """Isolated worker claiming preview requests atomically and executing local renders."""

    def __init__(
        self,
        container: StudioContainer,
        *,
        queue_dir: Path | None = None,
        runner: ModularPipelineRunner | None = None,
        allowed_output_roots: Sequence[Path] | None = None,
    ) -> None:
        self.container = container
        self.queue_dir = (
            Path(queue_dir)
            if queue_dir is not None
            else (container.settings.resolved_data_dir() / "preview_queue")
        )
        self._local_container = (
            container.with_settings(
                container.settings.model_copy(update={"split_render_worker": False})
            )
            if container.settings.split_render_worker
            else container
        )
        self._uses_default_runner = runner is None
        self._runner = runner or ModularPipelineRunner(self._local_container)
        roots = allowed_output_roots or (container.settings.resolved_data_dir(),)
        self._allowed_output_roots: tuple[Path, ...] = tuple(Path(r) for r in roots)
        _ensure_queue_dirs(self.queue_dir)

    def _claim_next_request(self) -> tuple[str, Path] | None:
        """Atomically claim one pending request via ``os.replace(req_path, proc_path)``."""
        requests_dir, _responses_dir, processing_dir = _ensure_queue_dirs(self.queue_dir)

        candidates: list[tuple[float, str, Path]] = []
        for entry in requests_dir.iterdir():
            name = entry.name
            if name.startswith(".") or not name.endswith(".json"):
                continue
            if entry.is_symlink():
                continue
            stem = entry.stem
            if not JOB_ID_RE.fullmatch(stem):
                continue
            try:
                st = entry.lstat()
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            candidates.append((st.st_mtime, name, entry))

        candidates.sort(key=lambda item: (item[0], item[1]))

        for _mtime, name, _entry in candidates:
            job_id = name[:-5]
            try:
                req_path = _safe_child(requests_dir, name)
                proc_path = _safe_child(processing_dir, name)
            except PreviewQueueSecurityError:
                continue
            if proc_path.exists() or proc_path.is_symlink():
                continue
            try:
                os.replace(req_path, proc_path)
            except FileNotFoundError:
                # Another concurrent worker claimed this file first.
                continue
            except OSError:
                continue
            return job_id, proc_path
        return None

    async def _execute_request(
        self,
        claimed_job_id: str,
        req_data: dict[str, Any],
    ) -> tuple[dict[str, Any], str | None]:
        payload_job_id = _require_regex_id(
            req_data.get("job_id"),
            JOB_ID_RE,
            code="invalid_job_id",
            message="Invalid preview queue job_id; expected 8-64 ASCII [A-Za-z0-9_-] characters.",
        )
        if payload_job_id != claimed_job_id:
            raise PreviewQueueSecurityError(
                "Preview request job_id does not match queue filename.",
                code="job_id_mismatch",
            )
        kind = req_data.get("kind")
        if not isinstance(kind, str) or kind not in _VALID_KINDS:
            raise PreviewQueueError(
                f"Invalid preview request kind: {kind!r}",
                status_code=400,
                code="invalid_preview_options",
            )
        project_id = _require_regex_id(
            req_data.get("project_id"),
            PROJECT_ID_RE,
            code="invalid_project_id",
            message="Invalid project_id for preview queue request.",
        )

        raw_expires = req_data.get("expires_at_utc")
        expires_dt: datetime | None = None
        remaining_until_expiry: float | None = None
        if isinstance(raw_expires, str) and raw_expires.strip():
            try:
                expires_dt = datetime.fromisoformat(raw_expires.strip())
                if expires_dt.tzinfo is None:
                    expires_dt = expires_dt.replace(tzinfo=UTC)
            except ValueError:
                expires_dt = None
            if expires_dt is not None:
                remaining_until_expiry = (expires_dt - datetime.now(UTC)).total_seconds()
                if remaining_until_expiry < 1.0:
                    raise PreviewQueueError(
                        f"Preview request '{claimed_job_id}' already expired before "
                        "Chromium launch.",
                        status_code=408,
                        code="preview_request_expired",
                        details={"job_id": claimed_job_id, "expires_at_utc": raw_expires},
                    )

        raw_params = req_data.get("params")
        if not isinstance(raw_params, dict):
            raise PreviewQueueError(
                "Preview request missing 'params' object.",
                status_code=400,
                code="invalid_preview_options",
            )

        preview_frames = _parse_preview_frames(raw_params.get("preview_frames"))
        contact_sheet = _parse_contact_sheet(raw_params.get("contact_sheet"))
        if kind == "contact_sheet" and contact_sheet is None:
            raise PreviewQueueError(
                "contact_sheet request missing contact_sheet parameter.",
                status_code=400,
                code="invalid_preview_options",
            )
        if kind == "frame" and not preview_frames:
            raise PreviewQueueError(
                "frame request missing preview_frames timestamps.",
                status_code=400,
                code="invalid_preview_options",
            )

        raw_format = raw_params.get("frame_format", "jpeg")
        if not isinstance(raw_format, str) or raw_format.lower() not in _VALID_FORMATS:
            raise PreviewQueueError(
                f"Unsupported frame_format: {raw_format!r}",
                status_code=400,
                code="invalid_preview_options",
            )
        frame_format = raw_format.lower()

        raw_output = req_data.get("output_path")
        validated_output: Path | None = None
        if raw_output is not None:
            validated_output = _validate_preview_output_target(
                raw_output,
                self._allowed_output_roots,
                kind=kind,
                preview_frames=preview_frames,
                contact_sheet=contact_sheet,
                frame_format=frame_format,
            )

        raw_quality = raw_params.get("jpeg_quality", 85)
        if (
            isinstance(raw_quality, bool)
            or not isinstance(raw_quality, int)
            or not (1 <= raw_quality <= 100)
        ):
            raise PreviewQueueError(
                f"jpeg_quality must be an integer in 1..100, got {raw_quality!r}",
                status_code=400,
                code="invalid_preview_options",
            )

        aspect_ratio = _coerce_optional_aspect_ratio(raw_params.get("aspect_ratio"))

        raw_timeout = raw_params.get("timeout_seconds", DEFAULT_DISPATCH_TIMEOUT_SECONDS)
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or raw_timeout <= 0
        ):
            raise PreviewQueueError(
                f"timeout_seconds must be > 0, got {raw_timeout!r}",
                status_code=400,
                code="invalid_preview_options",
            )
        timeout_seconds = min(float(raw_timeout), MAX_WORKER_TIMEOUT_SECONDS)
        if remaining_until_expiry is not None:
            timeout_seconds = max(1.0, min(timeout_seconds, remaining_until_expiry))

        raw_expected_digest = req_data.get("expected_spec_digest")
        expected_spec_digest: str | None = None
        if raw_expected_digest is not None:
            if not isinstance(raw_expected_digest, str) or not raw_expected_digest.strip():
                raise PreviewQueueError(
                    "expected_spec_digest must be a non-empty string when provided.",
                    status_code=400,
                    code="invalid_preview_options",
                )
            expected_spec_digest = raw_expected_digest.strip()

        raw_expected_legacy_digest = req_data.get("expected_legacy_spec_digest")
        expected_legacy_spec_digest: str | None = None
        if raw_expected_legacy_digest is not None:
            if (
                not isinstance(raw_expected_legacy_digest, str)
                or not raw_expected_legacy_digest.strip()
            ):
                raise PreviewQueueError(
                    "expected_legacy_spec_digest must be a non-empty string when provided.",
                    status_code=400,
                    code="invalid_preview_options",
                )
            expected_legacy_spec_digest = raw_expected_legacy_digest.strip()

        raw_expected_comp_digest = req_data.get("expected_composition_digest")
        expected_composition_digest: str | None = None
        if raw_expected_comp_digest is not None:
            if (
                not isinstance(raw_expected_comp_digest, str)
                or not raw_expected_comp_digest.strip()
            ):
                raise PreviewQueueError(
                    "expected_composition_digest must be a non-empty string when provided.",
                    status_code=400,
                    code="invalid_preview_options",
                )
            expected_composition_digest = raw_expected_comp_digest.strip()

        current_spec: ProjectSpecV1 | None = None
        current_spec_digest: str | None = None
        current_composition_digest: str | None = None
        project_row = await asyncio.to_thread(self._local_container.db.get_project, project_id)
        if project_row is None:
            if (
                expected_spec_digest is not None
                or expected_legacy_spec_digest is not None
                or expected_composition_digest is not None
            ):
                raise ProjectNotFoundError(project_id)
        else:
            current_spec = normalize_project_references(
                validate_stored_project_json(project_row["spec_json"])
            )
            current_spec_digest = compute_project_revision_digest(current_spec)
            if expected_spec_digest is not None and current_spec_digest != expected_spec_digest:
                raise PreviewQueueError(
                    f"Project '{project_id}' spec revision changed before preview worker "
                    "executed the queued request.",
                    status_code=409,
                    code="preview_project_revision_mismatch",
                    details={
                        "project_id": project_id,
                        "expected_spec_digest": expected_spec_digest,
                        "actual_spec_digest": current_spec_digest,
                    },
                )
            if expected_legacy_spec_digest is not None:
                current_legacy_digest = compute_legacy_project_revision_digest(current_spec)
                if current_legacy_digest != expected_legacy_spec_digest:
                    raise PreviewQueueError(
                        f"Project '{project_id}' spec revision changed before preview worker "
                        "executed the queued request.",
                        status_code=409,
                        code="preview_project_revision_mismatch",
                        details={
                            "project_id": project_id,
                            "expected_legacy_spec_digest": expected_legacy_spec_digest,
                            "actual_legacy_spec_digest": current_legacy_digest,
                            "actual_spec_digest": current_spec_digest,
                        },
                    )

            def _resolve_live_comp_digest(live_spec: ProjectSpecV1) -> str | None:
                bk_obj: BrandKitSpec | None = None
                if live_spec.project_meta.brand_kit_id is not None:
                    bk_row = self._local_container.db.get_brand_kit(
                        live_spec.project_meta.brand_kit_id
                    )
                    if bk_row is None:
                        return None
                    bk_obj = BrandKitSpec.model_validate_json(bk_row["spec_json"])

                ad_obj: AdCampaignSpec | None = None
                if live_spec.project_meta.ad_campaign_id is not None:
                    ad_row = self._local_container.db.get_ad_campaign(
                        live_spec.project_meta.ad_campaign_id
                    )
                    if ad_row is None:
                        return None
                    ad_obj = AdCampaignSpec.model_validate_json(ad_row["spec_json"])

                return compute_live_effective_composition_digest(
                    self._local_container,
                    live_spec,
                    brand_kit=bk_obj,
                    ad_campaign=ad_obj,
                    aspect_ratio=aspect_ratio,
                    now=datetime.now(UTC),
                )

            current_composition_digest = await asyncio.to_thread(
                _resolve_live_comp_digest, current_spec
            )

        # Reuse the pre-built preview_bundle.json written by the API dispatcher so split-preview
        # never compiles the composition graph and builds the render bundle twice, ONLY when the
        # live project row exists and its full effective resolved composition still matches.
        raw_bundle_path = req_data.get("bundle_path")
        if (
            self._uses_default_runner
            and current_spec is not None
            and current_spec_digest is not None
            and current_composition_digest is not None
            and isinstance(raw_bundle_path, str)
            and raw_bundle_path.strip()
        ):
            validated_bundle_path = _validate_contained_path(
                raw_bundle_path, self._allowed_output_roots
            )
            if validated_bundle_path.is_file():
                prebuilt_bundle: dict[str, Any] | None = None
                try:
                    prebuilt_bundle = await asyncio.to_thread(
                        _read_json_nofollow, validated_bundle_path
                    )
                except PreviewQueueSecurityError as exc:
                    if exc.code == "queue_payload_too_large":
                        logger.info(
                            "Prebuilt preview bundle %s exceeds %d-byte queue cap; "
                            "rebuilding via runner.",
                            validated_bundle_path.name,
                            MAX_QUEUE_PAYLOAD_BYTES,
                        )
                        prebuilt_bundle = None
                    else:
                        raise
                except OSError as exc:
                    logger.info(
                        "Prebuilt preview bundle %s is unreadable (%s); rebuilding via runner.",
                        validated_bundle_path.name,
                        redact_secrets(str(exc)),
                    )
                    prebuilt_bundle = None
                if prebuilt_bundle is not None:
                    bundle_digest = compute_bundle_revision_digest(prebuilt_bundle)
                    bundle_comp_digest = compute_bundle_composition_digest(prebuilt_bundle)
                    raw_canvas = prebuilt_bundle.get("canvas")
                    canvas_obj: dict[str, Any] = raw_canvas if isinstance(raw_canvas, dict) else {}
                    bundle_ar = canvas_obj.get("aspect_ratio")
                    digest_ok = (
                        bundle_digest is not None
                        and bundle_digest == current_spec_digest
                        and bundle_comp_digest is not None
                        and bundle_comp_digest == current_composition_digest
                        and (
                            expected_composition_digest is None
                            or bundle_comp_digest == expected_composition_digest
                        )
                    )
                    expected_ar = aspect_ratio or current_spec.project_meta.aspect_ratio
                    ar_ok = bundle_ar is not None and bundle_ar == expected_ar
                    if prebuilt_bundle.get("project_id") == project_id and digest_ok and ar_ok:
                        raw_attempt = req_data.get("attempt_id")
                        result = await self._execute_prebuilt_bundle(
                            project_id,
                            prebuilt_bundle,
                            bundle_path=validated_bundle_path,
                            preview_frames=preview_frames,
                            contact_sheet=contact_sheet,
                            aspect_ratio=aspect_ratio,
                            output_path=validated_output,
                            frame_format=frame_format,
                            jpeg_quality=raw_quality,
                            timeout_seconds=timeout_seconds,
                            attempt_id=raw_attempt if isinstance(raw_attempt, str) else None,
                            expires_dt=expires_dt,
                        )
                        return result, current_spec_digest

        if expires_dt is not None:
            rem_fallback = (expires_dt - datetime.now(UTC)).total_seconds()
            if rem_fallback < 1.0:
                raise PreviewQueueError(
                    f"Preview request '{claimed_job_id}' expired before fallback render.",
                    status_code=408,
                    code="preview_request_expired",
                    details={"job_id": claimed_job_id, "expires_at_utc": expires_dt.isoformat()},
                )
            timeout_seconds = max(1.0, min(timeout_seconds, rem_fallback))

        result = await _call_with_supported_kwargs(
            self._runner.generate_preview_frames,
            project_id,
            preview_frames=preview_frames,
            contact_sheet=contact_sheet,
            aspect_ratio=aspect_ratio,
            output_path=validated_output,
            frame_format=frame_format,
            jpeg_quality=raw_quality,
            timeout_seconds=timeout_seconds,
            expected_spec_digest=expected_spec_digest,
            expected_legacy_spec_digest=expected_legacy_spec_digest,
        )
        rendered_spec_digest: str | None = current_spec_digest
        if isinstance(result, dict):
            raw_res_digest = result.get("project_spec_digest")
            if isinstance(raw_res_digest, str) and raw_res_digest.strip():
                rendered_spec_digest = raw_res_digest.strip()
        if (
            expected_spec_digest is not None
            and rendered_spec_digest is not None
            and rendered_spec_digest != expected_spec_digest
        ):
            raise PreviewQueueError(
                f"Project '{project_id}' spec revision changed before fallback preview render "
                "completed.",
                status_code=409,
                code="preview_project_revision_mismatch",
                details={
                    "project_id": project_id,
                    "expected_spec_digest": expected_spec_digest,
                    "actual_spec_digest": rendered_spec_digest,
                },
            )
        return result, rendered_spec_digest

    async def _execute_prebuilt_bundle(
        self,
        project_id: str,
        bundle_payload: dict[str, Any],
        *,
        bundle_path: Path,
        preview_frames: Sequence[int] | None,
        contact_sheet: str | tuple[int, int] | None,
        aspect_ratio: AspectRatio | None,
        output_path: Path | None,
        frame_format: str,
        jpeg_quality: int,
        timeout_seconds: float,
        attempt_id: str | None = None,
        expires_dt: datetime | None = None,
    ) -> dict[str, Any]:
        """Render a pre-built preview bundle directly under ResourceGovernor without rebuilding."""
        render_plugin: Any = self._local_container.registry.resolve(PluginKind.RENDER)
        exec_preview_fn = getattr(render_plugin, "execute_preview_frames", None)
        if not callable(exec_preview_fn):
            raise PipelineExecutionError(
                f"Active render plugin '{render_plugin.manifest.id}' does not expose "
                "execute_preview_frames()",
                status_code=400,
                code="preview_render_unavailable",
            )

        if output_path is None:
            default_ext = ".png" if frame_format == "png" else ".jpg"
            default_name = (
                f"contact_sheet{default_ext}"
                if contact_sheet is not None
                else f"preview{default_ext}"
            )
            derived_kind = "contact_sheet" if contact_sheet is not None else "frame"
            # Verify containment of bundle_path.parent without scanning unrelated sibling entries
            # (symlink & derived-output checks apply strictly to our exclusive attempt directory).
            validated_parent = _validate_contained_path(
                bundle_path.parent, self._allowed_output_roots
            )
            raw_aid = (
                re.sub(r"[^A-Za-z0-9_-]", "", attempt_id.strip())[:32]
                if isinstance(attempt_id, str)
                else ""
            )
            safe_attempt = raw_aid or uuid.uuid4().hex[:12]
            attempt_dir: Path | None = None
            for _ in range(8):
                candidate_dir = validated_parent / f"attempt_{safe_attempt}_{secrets.token_hex(6)}"
                try:
                    await asyncio.to_thread(candidate_dir.mkdir, mode=0o750, exist_ok=False)
                    attempt_dir = candidate_dir
                    break
                except FileExistsError:
                    continue
            if attempt_dir is None:
                raise PreviewQueueSecurityError(
                    "Failed to allocate exclusive preview attempt directory.",
                    code="invalid_preview_path",
                )
            target_output = _validate_preview_output_target(
                attempt_dir / default_name,
                self._allowed_output_roots,
                kind=derived_kind,
                preview_frames=preview_frames,
                contact_sheet=contact_sheet,
                frame_format=frame_format,
            )
        else:
            target_output = output_path

        with tempfile.TemporaryDirectory(prefix="pc_pq_bundle_") as tmp_dir:
            staged_bundle_path = Path(tmp_dir) / bundle_path.name
            await _run_in_thread_held_until_settled(
                _write_json_atomic_secure, staged_bundle_path, bundle_payload
            )
            try:
                async with self._local_container.governor.acquire_heavy_lock("preview_render"):
                    eff_timeout = timeout_seconds
                    if expires_dt is not None:
                        rem_after_lock = (expires_dt - datetime.now(UTC)).total_seconds()
                        if rem_after_lock < 1.0:
                            raise PreviewQueueError(
                                f"Preview request for '{project_id}' expired while waiting on "
                                "heavy lock.",
                                status_code=408,
                                code="preview_request_expired",
                                details={
                                    "project_id": project_id,
                                    "expires_at_utc": expires_dt.isoformat(),
                                },
                            )
                        eff_timeout = max(1.0, min(eff_timeout, rem_after_lock))
                    preview_res = await _run_in_thread_held_until_settled(
                        _call_with_supported_kwargs,
                        exec_preview_fn,
                        bundle_payload,
                        target_output,
                        preview_frames=preview_frames,
                        contact_sheet=contact_sheet,
                        bundle_path=staged_bundle_path,
                        assets_root=self._local_container.settings.resolved_assets_dir(),
                        frame_format=frame_format,
                        jpeg_quality=jpeg_quality,
                        timeout_seconds=eff_timeout,
                    )
            except PreviewQueueError:
                raise
            except InsufficientResourcesError as exc:
                raise PipelineExecutionError(
                    str(exc),
                    status_code=503,
                    code="insufficient_resources",
                ) from exc
            except ResourceGovernorError as exc:
                raise PipelineExecutionError(
                    str(exc),
                    status_code=503,
                    code="resource_admission_denied",
                ) from exc
            except ValueError as exc:
                raise PipelineExecutionError(
                    f"Invalid preview render options: {exc}",
                    status_code=400,
                    code="invalid_preview_options",
                ) from exc
            except RuntimeError as exc:
                raise PipelineExecutionError(
                    f"Preview frame rendering failed: {exc}",
                    status_code=422,
                    code="preview_render_failed",
                ) from exc

        res_dict = preview_res if isinstance(preview_res, dict) else {}
        images = [str(p) for p in (res_dict.get("images") or [])]
        resolved_contact_sheet_path = None
        if contact_sheet is not None:
            raw_sheet_path = res_dict.get("contact_sheet_path") or res_dict.get("output_path")
            if isinstance(raw_sheet_path, str) and raw_sheet_path.strip():
                resolved_contact_sheet_path = raw_sheet_path
            elif images:
                resolved_contact_sheet_path = images[-1]

        raw_canvas_out = bundle_payload.get("canvas")
        canvas_obj: dict[str, Any] = raw_canvas_out if isinstance(raw_canvas_out, dict) else {}
        bundle_spec_digest = compute_bundle_revision_digest(bundle_payload)
        bundle_comp_digest = compute_bundle_composition_digest(bundle_payload)
        resolved_ar = aspect_ratio or canvas_obj.get("aspect_ratio")
        if (
            contact_sheet is not None
            and resolved_contact_sheet_path is not None
            and bundle_comp_digest is not None
        ):
            sheet_p = Path(resolved_contact_sheet_path)
            if not sheet_p.is_symlink() and sheet_p.is_file():
                meta_p = sheet_p.with_name(f"{sheet_p.name}.meta.json")
                await _run_in_thread_held_until_settled(
                    _write_json_atomic_secure,
                    meta_p,
                    {
                        "schema_version": 1,
                        "project_id": project_id,
                        "aspect_ratio": resolved_ar,
                        "project_spec_digest": bundle_spec_digest,
                        "effective_composition_digest": bundle_comp_digest,
                        "generated_at_utc": datetime.now(UTC).isoformat(),
                    },
                )
        out_payload: dict[str, Any] = {
            "ok": True,
            "mode": "rendered",
            "project_id": project_id,
            "aspect_ratio": resolved_ar,
            "width": canvas_obj.get("width"),
            "height": canvas_obj.get("height"),
            "images": images,
            "contact_sheet_path": resolved_contact_sheet_path,
            "elapsed_ms": res_dict.get("elapsed_ms"),
            "credits_spent": 0,
        }
        if bundle_spec_digest is not None:
            out_payload["project_spec_digest"] = bundle_spec_digest
        if bundle_comp_digest is not None:
            out_payload["effective_composition_digest"] = bundle_comp_digest
        return redact_value(out_payload)

    @staticmethod
    def _exception_to_error_payload(exc: Exception) -> dict[str, Any]:
        if isinstance(exc, PipelineExecutionError):
            return {
                "code": exc.code,
                "status_code": exc.status_code,
                "message": redact_secrets(str(exc)),
                "details": redact_value(exc.details),
            }
        if isinstance(exc, ProjectNotFoundError):
            return {
                "code": "project_not_found",
                "status_code": 404,
                "message": redact_secrets(str(exc)),
                "details": {},
            }
        if isinstance(exc, MissingProjectReferenceError):
            return {
                "code": "missing_project_reference",
                "status_code": 404,
                "message": redact_secrets(str(exc)),
                "details": {"ref_kind": exc.ref_kind, "ref_id": exc.ref_id},
            }
        if isinstance(exc, ValueError):
            return {
                "code": "invalid_preview_options",
                "status_code": 400,
                "message": redact_secrets(str(exc)),
                "details": {},
            }
        return {
            "code": "preview_worker_error",
            "status_code": 500,
            "message": redact_secrets(f"{type(exc).__name__}: {exc}"),
            "details": {},
        }

    async def _publish_response_with_retry(
        self,
        resp_path: Path,
        response_payload: dict[str, Any],
        *,
        job_id: str,
    ) -> bool:
        """Publish response JSON atomically with bounded backoff retries on transient OSError."""
        max_attempts = len(_PUBLISH_RETRY_BACKOFF_SECONDS) + 1
        for attempt in range(max_attempts):
            try:
                await asyncio.to_thread(_write_json_atomic_secure, resp_path, response_payload)
                return True
            except OSError as exc:
                if attempt < len(_PUBLISH_RETRY_BACKOFF_SECONDS):
                    logger.warning(
                        "Transient OSError publishing preview response for job '%s' "
                        "(attempt %d/%d): %s",
                        job_id,
                        attempt + 1,
                        max_attempts,
                        redact_secrets(str(exc)),
                    )
                    await asyncio.sleep(_PUBLISH_RETRY_BACKOFF_SECONDS[attempt])
                    continue
                logger.warning(
                    "Failed to publish preview response for job '%s' after %d attempts; "
                    "preserving processing claim: %s",
                    job_id,
                    max_attempts,
                    redact_secrets(str(exc)),
                )
                return False
        return False

    async def process_once(self) -> bool:
        """Atomically claim and process at most one queued preview request.

        Publishes the response before releasing the ``processing/`` claim so transient
        publication errors never lose a completed render. Returns ``True`` if a job was
        claimed and its response was published, ``False`` if the queue was empty or
        response publication failed after retries.
        """
        claimed = await asyncio.to_thread(self._claim_next_request)
        if claimed is None:
            return False

        job_id, proc_path = claimed
        _requests_dir, responses_dir, _processing_dir = await asyncio.to_thread(
            _ensure_queue_dirs, self.queue_dir
        )
        resp_path = _safe_child(responses_dir, f"{job_id}.json")

        req_data: dict[str, Any] | None = None
        spec_digest: str | None = None
        try:
            req_data = await asyncio.to_thread(_read_json_nofollow, proc_path)
            result, spec_digest = await self._execute_request(job_id, req_data)
            response_payload: dict[str, Any] = {
                "schema_version": 1,
                "job_id": job_id,
                "project_id": req_data.get("project_id"),
                "ok": True,
                "result": result,
                "completed_at_utc": datetime.now(UTC).isoformat(),
            }
        except Exception as exc:
            error_payload = self._exception_to_error_payload(exc)
            actual_digest = error_payload.get("details", {}).get("actual_spec_digest")
            if isinstance(actual_digest, str) and actual_digest.strip():
                spec_digest = actual_digest.strip()
            response_payload = {
                "schema_version": 1,
                "job_id": job_id,
                "ok": False,
                "error": error_payload,
                "completed_at_utc": datetime.now(UTC).isoformat(),
            }
            if isinstance(req_data, dict) and isinstance(req_data.get("project_id"), str):
                response_payload["project_id"] = req_data["project_id"]

        if isinstance(req_data, dict) and isinstance(req_data.get("attempt_id"), str):
            response_payload["attempt_id"] = req_data["attempt_id"]
        if spec_digest is not None:
            response_payload["spec_digest"] = spec_digest

        published = await self._publish_response_with_retry(
            resp_path, response_payload, job_id=job_id
        )
        if not published:
            return False

        with contextlib.suppress(OSError, PreviewQueueSecurityError):
            await asyncio.to_thread(_safe_unlink, proc_path)
        return True

    async def run_forever(
        self,
        *,
        poll_ms: int = 150,
        max_jobs: int | None = None,
        purge_stale_seconds: float | None = DEFAULT_STALE_MAX_AGE_SECONDS,
        stop_event: asyncio.Event | None = None,
    ) -> int:
        """Poll the preview queue until ``stop_event`` is set or ``max_jobs`` are processed."""
        if isinstance(poll_ms, bool) or poll_ms < 10:
            raise ValueError(f"poll_ms must be >= 10, got {poll_ms!r}")
        if max_jobs is not None and (isinstance(max_jobs, bool) or max_jobs < 1):
            raise ValueError(f"max_jobs must be >= 1 when specified, got {max_jobs!r}")
        if purge_stale_seconds is not None and (
            isinstance(purge_stale_seconds, bool)
            or not math.isfinite(float(purge_stale_seconds))
            or purge_stale_seconds < 0
        ):
            raise ValueError(
                "purge_stale_seconds must be finite and >= 0 when specified, "
                f"got {purge_stale_seconds!r}"
            )

        poll_sec = poll_ms / 1000.0
        processed = 0
        last_purge_at = 0.0
        eff_proc_stale = (
            min(float(purge_stale_seconds), DEFAULT_PROCESSING_STALE_SECONDS)
            if purge_stale_seconds is not None
            else 0.0
        )
        purge_interval = (
            max(30.0, min(float(purge_stale_seconds), eff_proc_stale) / 4.0)
            if purge_stale_seconds is not None
            else 0.0
        )

        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_jobs is not None and processed >= max_jobs:
                break

            now_mono = time.monotonic()
            if purge_stale_seconds is not None and (
                last_purge_at == 0.0 or (now_mono - last_purge_at) >= purge_interval
            ):
                try:
                    await asyncio.to_thread(
                        purge_stale_files,
                        self.queue_dir,
                        max_age_seconds=purge_stale_seconds,
                        processing_max_age_seconds=min(
                            float(purge_stale_seconds), DEFAULT_PROCESSING_STALE_SECONDS
                        ),
                    )
                except OSError as exc:
                    logger.warning(
                        "PreviewQueueWorker stale-file purge encountered OSError: %s",
                        redact_secrets(str(exc)),
                    )
                last_purge_at = now_mono

            try:
                did_work = await self.process_once()
            except (OSError, PreviewQueueSecurityError) as exc:
                logger.warning(
                    "PreviewQueueWorker iteration encountered %s; continuing loop: %s",
                    type(exc).__name__,
                    redact_secrets(str(exc)),
                )
                did_work = False

            if did_work:
                processed += 1
                continue

            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=poll_sec)
                    break
                except TimeoutError:
                    continue
            else:
                await asyncio.sleep(poll_sec)

        return processed
