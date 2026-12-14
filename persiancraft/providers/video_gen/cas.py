"""Content-Addressed Video Store (assets/video_cas/) with Raw + Normalized Rec. 709 Plate CAS."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import threading
import time
import unicodedata
import uuid
import weakref
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from decimal import Decimal
from pathlib import Path
from typing import Any

from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    VideoGenRequest,
    clamp_billed_duration_sec,
)

_ALLOWED_VIDEO_EXTS: tuple[str, ...] = ("mp4", "webm", "mkv")
_SAFE_BLOB_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_WS_COLLAPSE_RE = re.compile(r"\s+")
_CAS_EXCLUDED_PROVIDER_PARAMS: frozenset[str] = frozenset({"workflow", "idempotency_key"})
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")
_STALE_VIDEO_TMP_MAX_AGE_SECONDS: float = 3600.0
_COPY_CHUNK_BYTES: int = 65536


def canonicalize_cas_prompt(text: str | None) -> str:
    """Normalize text to Unicode NFC and collapse runs of whitespace (preserving Persian ZWNJ)."""
    if not text:
        return ""
    return _WS_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def extract_render_provider_params(provider_params: Mapping[str, Any]) -> dict[str, Any]:
    """Return render-affecting provider_params, excluding workflow and transport-only metadata."""
    return {
        k: v
        for k, v in provider_params.items()
        if k not in _CAS_EXCLUDED_PROVIDER_PARAMS and not k.startswith("_")
    }


def build_video_cas_input_fingerprint(req: VideoGenRequest) -> dict[str, Any]:
    """Return the v2 render-identity fields bound beyond legacy v1 Video CAS keys."""
    return {
        "aspect_ratio": req.aspect_ratio.strip(),
        "generate_audio": bool(req.generate_audio),
        "audio_prompt_nfc": canonicalize_cas_prompt(req.audio_prompt),
        "provider_params": extract_render_provider_params(req.provider_params),
    }


def _format_jcs_float(val: float) -> str:
    """Format a finite IEEE-754 float per RFC 8785 (JCS) / ES6 Number serialization."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float not permitted in RFC 8785 JCS: {val!r}")
    if val == 0.0:
        return "0"
    if val.is_integer() and abs(val) < 1e21:
        return str(int(val))
    dec = Decimal(repr(val))
    sign = "-" if dec.is_signed() else ""
    abs_dec = abs(dec)
    if Decimal("1e-6") <= abs_dec < Decimal("1e21"):
        text = format(abs_dec, "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return f"{sign}{text}"
    exp = abs_dec.adjusted()
    mantissa = abs_dec.scaleb(-exp)
    m_text = format(mantissa, "f")
    if "." in m_text:
        m_text = m_text.rstrip("0").rstrip(".")
    exp_sign = "+" if exp >= 0 else "-"
    return f"{sign}{m_text}e{exp_sign}{abs(exp)}"


def _jcs_canonicalize(value: Any) -> str:
    """Serialize JSON value canonically per RFC 8785 (JCS) using stdlib only."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_jcs_float(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal not permitted in RFC 8785 JCS: {value!r}")
        return _format_jcs_float(float(value))
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_jcs_canonicalize(item) for item in value) + "]"
    if isinstance(value, Mapping):
        for k in value:
            if not isinstance(k, str):
                raise TypeError(
                    f"RFC 8785 JCS object keys must be strings (got {type(k).__name__})"
                )
        sorted_items = sorted(value.items(), key=lambda kv: kv[0].encode("utf-16-be"))
        parts = [
            f"{json.dumps(k, ensure_ascii=False, allow_nan=False)}:{_jcs_canonicalize(v)}"
            for k, v in sorted_items
        ]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Value of type {type(value).__name__!r} is not JSON-serializable for JCS")


def derive_deterministic_seed(
    *,
    provider: str,
    model_id: str,
    mode: str,
    prompt_nfc: str,
    neg_prompt_nfc: str,
    width: int,
    height: int,
    fps: int,
    duration_s_3dp: str,
) -> int:
    """Derive a stable 31-bit integer seed when the caller omits `seed`."""
    payload = json.dumps(
        {
            "provider": provider,
            "model_id": model_id,
            "mode": mode,
            "prompt_nfc": prompt_nfc,
            "neg_prompt_nfc": neg_prompt_nfc,
            "width": width,
            "height": height,
            "fps": fps,
            "duration_s_3dp": duration_s_3dp,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFF_FFFF


def _effective_cas_duration_and_dims(
    provider: str,
    model_id: str,
    req: VideoGenRequest,
    *,
    billed_duration_sec: float | None = None,
) -> tuple[str, dict[str, Any], int, int, int]:
    """Quantize billed duration and exclude provider-ignored width/height/fps from raw CAS keys."""
    pid = provider.strip().lower()
    low_mid = model_id.strip().lower()
    if billed_duration_sec is not None:
        billed_dur = float(billed_duration_sec)
        if not math.isfinite(billed_dur) or billed_dur <= 0:
            raise ValueError(f"billed_duration_sec must be finite and > 0 (got {billed_dur!r})")
    else:
        try:
            billed_dur, _ = clamp_billed_duration_sec(req.duration_sec, model_id=model_id)
        except ValueError:
            billed_dur = req.duration_sec
    duration_s_3dp = f"{billed_dur:.3f}"

    if pid in {"fal", "higgsfield"}:
        return duration_s_3dp, {}, 0, 0, 0
    if pid == "wavespeed":
        if ("wan-2.2" in low_mid and "i2v" in low_mid) or (
            "wan-2.6" in low_mid and ("i2v" in low_mid or "image-to-video" in low_mid)
        ):
            return duration_s_3dp, {}, 0, 0, 0
        if "wan-2.2" in low_mid and "t2v" in low_mid:
            eff_size = "1280*720" if req.width > req.height else "720*1280"
            eff_w, eff_h = (1280, 720) if req.width > req.height else (720, 1280)
            return duration_s_3dp, {"effective_size": eff_size}, eff_w, eff_h, 0
        eff_size = f"{int(req.width)}*{int(req.height)}"
        return duration_s_3dp, {"effective_size": eff_size}, int(req.width), int(req.height), 0

    dims = {
        "width": int(req.width),
        "height": int(req.height),
        "fps": int(req.fps),
    }
    return duration_s_3dp, dims, int(req.width), int(req.height), int(req.fps)


MAX_CONDITIONING_HASH_BYTES: int = 25 * 1024 * 1024  # 25 MiB offline hash bound


def compute_conditioning_digests(
    conditioning: Sequence[ConditioningInput],
    *,
    allow_local_files: bool = False,
    require_existing_files: bool = False,
    max_file_bytes: int = MAX_CONDITIONING_HASH_BYTES,
) -> tuple[str, ...]:
    """Derive deterministic, role- and order-preserving digests for conditioning inputs."""
    digests: list[str] = []
    for idx, item in enumerate(conditioning):
        raw_ref = item.ref.strip()
        weight_part = "" if item.weight is None else f":w={item.weight:.4f}"
        if raw_ref.lower().startswith(("https://", "http://")):
            url_hash = hashlib.sha256(raw_ref.encode("utf-8")).hexdigest()
            digests.append(f"{idx}:{item.role}:url:{url_hash}:{item.mime_type}{weight_part}")
        elif allow_local_files:
            candidate = Path(raw_ref)
            if candidate.is_file():
                size = candidate.stat().st_size
                if size > max_file_bytes:
                    raise ValueError(
                        f"Conditioning input '{item.role}' exceeds {max_file_bytes} byte cap "
                        f"({size} bytes)"
                    )
                file_hash = _sha256_file(candidate)
                digests.append(f"{idx}:{item.role}:file:{file_hash}:{item.mime_type}{weight_part}")
            elif require_existing_files:
                raise ValueError(
                    f"Conditioning input '{item.role}' local file not found: {raw_ref}"
                )
            else:
                path_hash = hashlib.sha256(raw_ref.encode("utf-8")).hexdigest()
                digests.append(
                    f"{idx}:{item.role}:unverified:{path_hash}:{item.mime_type}{weight_part}"
                )
        else:
            ref_hash = hashlib.sha256(raw_ref.encode("utf-8")).hexdigest()
            digests.append(f"{idx}:{item.role}:ref:{ref_hash}:{item.mime_type}{weight_part}")
    return tuple(digests)


def compute_character_reference_digests(
    character_sheets: Sequence[Any] | Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    require_existing_files: bool = True,
    max_file_bytes: int = MAX_CONDITIONING_HASH_BYTES,
) -> tuple[str, ...]:
    """Hash character sheet reference image bytes deterministically for Video CAS keys."""
    if isinstance(character_sheets, Mapping):
        ordered_items = [(str(k), v) for k, v in sorted(character_sheets.items())]
    else:
        ordered_items = [
            (str(getattr(s, "id", None) or (s.get("id") if isinstance(s, Mapping) else i)), s)
            for i, s in enumerate(character_sheets)
        ]

    conds: list[ConditioningInput] = []
    for _cid, sheet in ordered_items:
        raw_refs = (
            sheet.get("reference_images", [])
            if isinstance(sheet, Mapping)
            else getattr(sheet, "reference_images", [])
        )
        for raw_ref in raw_refs or []:
            cleaned = str(raw_ref).strip()
            if not cleaned:
                continue
            if not cleaned.lower().startswith(("http://", "https://")) and base_dir is not None:
                p = Path(cleaned)
                if not p.is_absolute():
                    cleaned = str((base_dir / p).resolve())
            low = cleaned.lower()
            mime = (
                "image/jpeg"
                if low.endswith((".jpg", ".jpeg"))
                else "image/webp"
                if low.endswith(".webp")
                else "image/png"
            )
            conds.append(ConditioningInput(role="reference_image", ref=cleaned, mime_type=mime))
    return compute_conditioning_digests(
        conds,
        allow_local_files=True,
        require_existing_files=require_existing_files,
        max_file_bytes=max_file_bytes,
    )


def compute_video_cas_key(
    *,
    provider: str,
    model_id: str,
    req: VideoGenRequest,
    conditioning_sha256s: Sequence[str] = (),
    workflow_hash: str = "",
    billed_duration_sec: float | None = None,
    keyframe_provider: str | None = None,
    keyframe_model: str | None = None,
    allow_local_conditioning_files: bool = False,
) -> tuple[str, int]:
    """Compute provider-effective SHA-256 Raw Video CAS key and deterministic seed.

    - Canonicalizes prompts with Unicode NFC + whitespace collapse.
    - Quantizes billed duration (`<= 5.5s -> 5s` on discrete buckets, or uses resolved
      `billed_duration_sec` when provided).
    - Excludes provider-ignored `width`/`height`/`fps` so minor re-timings or
      target-plate resolution changes hit the raw cloud clip at 0 credits.
    - Binds `keyframe_provider`/`keyframe_model` when a generated keyframe recipe is used.
    """
    prompt_nfc = canonicalize_cas_prompt(req.prompt)
    neg_prompt_nfc = canonicalize_cas_prompt(req.negative_prompt)
    audio_prompt_nfc = canonicalize_cas_prompt(req.audio_prompt)
    duration_s_3dp, eff_dims, eff_w, eff_h, eff_fps = _effective_cas_duration_and_dims(
        provider,
        model_id,
        req,
        billed_duration_sec=billed_duration_sec,
    )
    effective_conditioning = (
        [str(x) for x in conditioning_sha256s]
        if conditioning_sha256s
        else list(
            compute_conditioning_digests(
                req.conditioning,
                allow_local_files=allow_local_conditioning_files,
                require_existing_files=allow_local_conditioning_files,
            )
        )
    )
    effective_seed = (
        req.seed
        if req.seed is not None
        else derive_deterministic_seed(
            provider=provider,
            model_id=model_id,
            mode=req.mode,
            prompt_nfc=prompt_nfc,
            neg_prompt_nfc=neg_prompt_nfc,
            width=eff_w,
            height=eff_h,
            fps=eff_fps,
            duration_s_3dp=duration_s_3dp,
        )
    )
    non_workflow_params = extract_render_provider_params(req.provider_params)
    canonical_obj: dict[str, Any] = {
        "provider": provider,
        "model_id": model_id,
        "mode": req.mode,
        "prompt_nfc": prompt_nfc,
        "neg_prompt_nfc": neg_prompt_nfc,
        "aspect_ratio": req.aspect_ratio.strip(),
        "generate_audio": bool(req.generate_audio),
        "audio_prompt_nfc": audio_prompt_nfc,
        "seed": effective_seed,
        "duration_s_3dp": duration_s_3dp,
        "conditioning_sha256s": effective_conditioning,
        "workflow_hash": str(workflow_hash),
        "provider_params": non_workflow_params,
        **eff_dims,
    }
    kf_prov = str(keyframe_provider).strip() if keyframe_provider is not None else ""
    kf_mod = str(keyframe_model).strip() if keyframe_model is not None else ""
    if kf_prov or kf_mod:
        canonical_obj["keyframe_provider"] = kf_prov
        canonical_obj["keyframe_model"] = kf_mod
    raw = _jcs_canonicalize(canonical_obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), effective_seed


def compute_legacy_video_cas_key_v2(
    *,
    provider: str,
    model_id: str,
    req: VideoGenRequest,
    conditioning_sha256s: Sequence[str] = (),
    workflow_hash: str = "",
) -> tuple[str, int]:
    """Compute Wave 3 v2 Video CAS key byte-for-byte for verified migration to Wave 4 keys."""
    prompt_nfc = unicodedata.normalize("NFC", req.prompt.strip())
    neg_prompt_nfc = unicodedata.normalize("NFC", req.negative_prompt.strip())
    audio_prompt_nfc = (
        unicodedata.normalize("NFC", req.audio_prompt.strip())
        if req.audio_prompt
        else ""
    )
    duration_s_3dp = f"{req.duration_sec:.3f}"
    effective_conditioning = (
        [str(x) for x in conditioning_sha256s]
        if conditioning_sha256s
        else list(compute_conditioning_digests(req.conditioning, allow_local_files=False))
    )
    effective_seed = (
        req.seed
        if req.seed is not None
        else derive_deterministic_seed(
            provider=provider,
            model_id=model_id,
            mode=req.mode,
            prompt_nfc=prompt_nfc,
            neg_prompt_nfc=neg_prompt_nfc,
            width=req.width,
            height=req.height,
            fps=req.fps,
            duration_s_3dp=duration_s_3dp,
        )
    )
    non_workflow_params = extract_render_provider_params(req.provider_params)
    canonical_obj = {
        "provider": provider,
        "model_id": model_id,
        "mode": req.mode,
        "prompt_nfc": prompt_nfc,
        "neg_prompt_nfc": neg_prompt_nfc,
        "aspect_ratio": req.aspect_ratio.strip(),
        "generate_audio": bool(req.generate_audio),
        "audio_prompt_nfc": audio_prompt_nfc,
        "seed": effective_seed,
        "width": int(req.width),
        "height": int(req.height),
        "fps": int(req.fps),
        "duration_s_3dp": duration_s_3dp,
        "conditioning_sha256s": effective_conditioning,
        "workflow_hash": str(workflow_hash),
        "provider_params": non_workflow_params,
    }
    raw = _jcs_canonicalize(canonical_obj).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), effective_seed


def compute_legacy_video_cas_key_v1(
    *,
    provider: str,
    model_id: str,
    req: VideoGenRequest,
    conditioning_sha256s: Sequence[str] = (),
    workflow_hash: str = "",
) -> tuple[str, int]:
    """Compute pre-V6 v1 Video CAS key solely for verified cutover detection & migration."""
    prompt_nfc = unicodedata.normalize("NFC", req.prompt.strip())
    neg_prompt_nfc = unicodedata.normalize("NFC", req.negative_prompt.strip())
    duration_s_3dp = f"{req.duration_sec:.3f}"
    effective_conditioning = (
        [str(x) for x in conditioning_sha256s]
        if conditioning_sha256s
        else list(compute_conditioning_digests(req.conditioning, allow_local_files=False))
    )
    effective_seed = (
        req.seed
        if req.seed is not None
        else derive_deterministic_seed(
            provider=provider,
            model_id=model_id,
            mode=req.mode,
            prompt_nfc=prompt_nfc,
            neg_prompt_nfc=neg_prompt_nfc,
            width=req.width,
            height=req.height,
            fps=req.fps,
            duration_s_3dp=duration_s_3dp,
        )
    )
    effective_wf_hash = str(workflow_hash)
    raw_wf = req.provider_params.get("workflow")
    if effective_wf_hash and isinstance(raw_wf, Mapping):
        try:
            jcs_wf_bytes = _jcs_canonicalize(dict(raw_wf)).encode("utf-8")
            jcs_wf_hash = hashlib.sha256(jcs_wf_bytes).hexdigest()
            if effective_wf_hash == jcs_wf_hash:
                effective_wf_hash = hashlib.sha256(
                    json.dumps(
                        dict(raw_wf),
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode("utf-8")
                ).hexdigest()
        except (TypeError, ValueError):
            pass
    canonical_obj = {
        "provider": provider,
        "model_id": model_id,
        "mode": req.mode,
        "prompt_nfc": prompt_nfc,
        "neg_prompt_nfc": neg_prompt_nfc,
        "seed": effective_seed,
        "width": int(req.width),
        "height": int(req.height),
        "fps": int(req.fps),
        "duration_s_3dp": duration_s_3dp,
        "conditioning_sha256s": effective_conditioning,
        "workflow_hash": effective_wf_hash,
    }
    raw = json.dumps(
        canonical_obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), effective_seed


def _validate_sha256_hex(cache_key: str) -> str:
    cleaned = cache_key.strip().lower()
    if len(cleaned) != 64 or any(c not in _HEX_CHARS for c in cleaned):
        raise ValueError("Invalid SHA-256 Video CAS key")
    return cleaned


def compute_normalized_plate_key(
    raw_cas_key: str,
    *,
    width: int,
    height: int,
    fps: int,
    frame_count: int,
    profile: str = "bt709_tv",
) -> str:
    """Compute canonical SHA-256 key for the secondary Normalized Rec. 709 Plate + QA CAS."""
    norm_raw_key = _validate_sha256_hex(raw_cas_key)
    clean_profile = profile.strip()
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or isinstance(fps, bool)
        or isinstance(frame_count, bool)
        or width < 1
        or height < 1
        or fps < 1
        or frame_count < 1
    ):
        raise ValueError("width, height, fps, and frame_count must be positive integers")
    if not clean_profile:
        raise ValueError("profile must be a non-empty string")
    payload = _jcs_canonicalize(
        {
            "kind": "normalized_plate_v1",
            "raw_cas_key": norm_raw_key,
            "width": int(width),
            "height": int(height),
            "fps": int(fps),
            "frame_count": int(frame_count),
            "profile": clean_profile,
        }
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def materialize_plate(src_plate: Path, dest_path: Path) -> Path:
    """Hardlink (with safe copy fallback on EXDEV/OS errors) `src_plate` atomically to `dest_path`.

    Creates parent directories as needed and is a safe no-op when `src_plate` and `dest_path`
    already refer to the same inode.
    """
    src = Path(src_plate)
    if not src.is_file():
        raise FileNotFoundError(f"Source plate not found: {src}")
    dest = Path(dest_path)
    if dest.exists() and not dest.is_symlink():
        with suppress(OSError):
            if os.path.samefile(src, dest):
                return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        try:
            os.link(src, tmp_dest)
        except OSError as exc:
            if exc.errno not in {
                errno.EXDEV,
                errno.EPERM,
                errno.EACCES,
                errno.EMLINK,
                errno.EOPNOTSUPP,
                errno.EROFS,
            }:
                raise
            shutil.copy2(src, tmp_dest)
        os.replace(tmp_dest, dest)
    except BaseException:
        tmp_dest.unlink(missing_ok=True)
        raise
    return dest


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_COPY_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _copy_and_hash_with_fsync(
    src_path: Path,
    dst_path: Path,
    *,
    precomputed_sha256: str | None = None,
) -> tuple[int, str]:
    """Copy `src_path` -> `dst_path` with `fsync`, hashing in one pass unless sha256 is known."""
    known_sha: str | None = None
    if isinstance(precomputed_sha256, str):
        cand = precomputed_sha256.strip().lower()
        if len(cand) == 64 and all(c in _HEX_CHARS for c in cand):
            known_sha = cand

    hasher = None if known_sha is not None else hashlib.sha256()
    total_bytes = 0
    with src_path.open("rb") as src_fh, dst_path.open("wb") as dst_fh:
        while chunk := src_fh.read(_COPY_CHUNK_BYTES):
            dst_fh.write(chunk)
            total_bytes += len(chunk)
            if hasher is not None:
                hasher.update(chunk)
        dst_fh.flush()
        os.fsync(dst_fh.fileno())
    if known_sha is not None:
        return total_bytes, known_sha
    assert hasher is not None
    return total_bytes, hasher.hexdigest()


def _write_json_file_fsync(dst_path: Path, payload: Mapping[str, Any]) -> None:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8")
    with dst_path.open("wb") as fh:
        fh.write(encoded)
        fh.flush()
        os.fsync(fh.fileno())


def _fsync_directory(dir_path: Path) -> None:
    with suppress(OSError):
        dir_fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


class VideoContentAddressableStore:
    """Filesystem-backed content-addressed store under assets/video_cas/."""

    compute_normalized_plate_key = staticmethod(compute_normalized_plate_key)

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._key_locks_guard = threading.Lock()
        self._key_locks: weakref.WeakValueDictionary[tuple[int, str], asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._gc_thread_lock = threading.Lock()
        self._gc_lock_path = self.root_dir / ".video_cas.lock"
        self._lock_local = threading.local()

    def get_key_lock(self, cache_key: str) -> asyncio.Lock:
        """Return a loop-aware weak-referenced asyncio.Lock to deduplicate concurrent renders."""
        key = cache_key.strip().lower()
        try:
            loop_id = id(asyncio.get_running_loop())
        except RuntimeError:
            loop_id = 0
        lock_key = (loop_id, key)
        with self._key_locks_guard:
            lock = self._key_locks.get(lock_key)
            if lock is None:
                lock = asyncio.Lock()
                self._key_locks[lock_key] = lock
            return lock

    @contextmanager
    def _video_cas_lock(self, *, exclusive: bool) -> Generator[None]:
        if not exclusive:
            depth = int(getattr(self._lock_local, "shared_depth", 0))
            if depth > 0:
                self._lock_local.shared_depth = depth + 1
                try:
                    yield
                finally:
                    self._lock_local.shared_depth = depth
                return
        self.root_dir.mkdir(parents=True, exist_ok=True)
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fd = os.open(str(self._gc_lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, mode)
            if not exclusive:
                self._lock_local.shared_depth = 1
            try:
                yield
            finally:
                if not exclusive:
                    self._lock_local.shared_depth = 0
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _active_lock_keys(self) -> set[str]:
        with self._key_locks_guard:
            return {cas_key for (_loop_id, cas_key) in list(self._key_locks.keys())}

    def _validate_key(self, cache_key: str) -> str:
        return _validate_sha256_hex(cache_key)

    def _shard_dir(self, cache_key: str) -> Path:
        return self.root_dir / cache_key[:2]

    def _blob_path(self, cache_key: str, *, ext: str = "mp4") -> Path:
        key = self._validate_key(cache_key)
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in _ALLOWED_VIDEO_EXTS:
            raise ValueError(f"Unsupported video CAS extension: {ext!r}")
        return self._shard_dir(key) / f"{key}.{clean_ext}"

    def meta_path(self, cache_key: str) -> Path:
        key = self._validate_key(cache_key)
        return self._shard_dir(key) / f"{key}.meta.json"

    def qa_path(self, norm_key: str) -> Path:
        key = self._validate_key(norm_key)
        return self._shard_dir(key) / f"{key}.qa.json"

    @staticmethod
    def _candidate_matches_meta(candidate: Path, meta: dict[str, Any]) -> bool:
        if not candidate.is_file():
            return False
        actual_size = candidate.stat().st_size
        if actual_size <= 0:
            return False
        expected_bytes = meta.get("bytes")
        if expected_bytes is None:
            return True
        return (
            isinstance(expected_bytes, int)
            and not isinstance(expected_bytes, bool)
            and expected_bytes >= 0
            and actual_size == expected_bytes
        )

    def _resolve_blob_from_meta(
        self,
        key: str,
        meta: dict[str, Any],
        *,
        touch_mtime: bool = True,
    ) -> Path | None:
        """Resolve exact media file described by a loaded `.meta.json` snapshot."""
        shard = self._shard_dir(key)
        meta_file = self.meta_path(key)
        raw_filename = meta.get("filename")
        if isinstance(raw_filename, str) and raw_filename.strip():
            fname = raw_filename.strip()
            if self._blob_belongs_to_key(fname, key):
                candidate = shard / fname
                if self._candidate_matches_meta(candidate, meta):
                    if touch_mtime:
                        with suppress(OSError):
                            os.utime(meta_file, None)
                        if meta.get("kind") != "normalized_plate":
                            with suppress(OSError):
                                os.utime(candidate, None)
                    return candidate
            return None
        raw_ext = str(meta.get("ext") or "").lstrip(".").lower()
        if raw_ext in _ALLOWED_VIDEO_EXTS:
            candidate = shard / f"{key}.{raw_ext}"
            if self._candidate_matches_meta(candidate, meta):
                if touch_mtime:
                    with suppress(OSError):
                        os.utime(meta_file, None)
                    if meta.get("kind") != "normalized_plate":
                        with suppress(OSError):
                            os.utime(candidate, None)
                return candidate
        return None

    def _lookup_unlocked(self, cache_key: str) -> Path | None:
        """Return ONLY the exact media file described by valid `.meta.json` (caller holds lock)."""
        key = self._validate_key(cache_key)
        meta = self.read_metadata(key)
        if meta is None:
            return None
        return self._resolve_blob_from_meta(key, meta, touch_mtime=True)

    def _lookup_in_locked_op(self, key: str) -> Path | None:
        if "lookup" in self.__dict__:
            return self.lookup(key)
        return self._lookup_unlocked(key)

    def lookup(self, cache_key: str) -> Path | None:
        """Return ONLY the exact media file described by valid `.meta.json`, else None."""
        key = self._validate_key(cache_key)
        with self._video_cas_lock(exclusive=False):
            return self._lookup_unlocked(key)

    def read_metadata(self, cache_key: str) -> dict[str, Any] | None:
        path = self.meta_path(cache_key)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return loaded if isinstance(loaded, dict) else None

    def _resolve_qa_path(self, key: str, meta: Mapping[str, Any] | None) -> Path | None:
        """Resolve owned `.qa.json` path from `meta['qa_filename']` or legacy `{key}.qa.json`."""
        shard = self._shard_dir(key)
        if meta is not None:
            raw_qa = meta.get("qa_filename")
            if isinstance(raw_qa, str) and raw_qa.strip():
                qa_name = raw_qa.strip()
                if self._qa_belongs_to_key(qa_name, key):
                    return shard / qa_name
                return None
        return self.qa_path(key)

    @staticmethod
    def _normalized_blob_matches_qa_receipt(
        blob: Path,
        receipt: Mapping[str, Any],
    ) -> bool:
        """Verify normalized blob SHA-256 against a PASS QA receipt's `artifact.sha256`."""
        if receipt.get("verdict") != "PASS":
            return True
        artifact = receipt.get("artifact")
        if not isinstance(artifact, Mapping):
            return False
        raw_sha = artifact.get("sha256")
        if not isinstance(raw_sha, str):
            return False
        expected_sha = raw_sha.strip().lower()
        if len(expected_sha) != 64 or any(c not in _HEX_CHARS for c in expected_sha):
            return False
        try:
            actual_sha = _sha256_file(blob)
        except OSError:
            return False
        return hmac.compare_digest(expected_sha, actual_sha)

    def _lookup_normalized_plate_unlocked(
        self,
        key: str,
        *,
        verify_qa_digest: bool = True,
    ) -> tuple[Path, dict[str, Any]] | None:
        meta = self.read_metadata(key)
        if meta is None or meta.get("kind") != "normalized_plate":
            return None
        blob = self._resolve_blob_from_meta(key, meta, touch_mtime=False)
        if blob is None:
            return None
        qa_file = self._resolve_qa_path(key, meta)
        if qa_file is None or not qa_file.is_file() or qa_file.is_symlink():
            return None
        try:
            receipt = json.loads(qa_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(receipt, dict):
            return None
        if verify_qa_digest and not self._normalized_blob_matches_qa_receipt(blob, receipt):
            return None
        with suppress(OSError):
            os.utime(self.meta_path(key), None)
        return blob, receipt

    def lookup_normalized_plate(
        self,
        norm_key: str,
        *,
        verify_qa_digest: bool = True,
    ) -> tuple[Path, dict[str, Any]] | None:
        """Look up a normalized Rec. 709 plate and its QA receipt under shared flock."""
        validated_norm_key = self._validate_key(norm_key)
        with self._video_cas_lock(exclusive=False):
            return self._lookup_normalized_plate_unlocked(
                validated_norm_key,
                verify_qa_digest=verify_qa_digest,
            )

    def put_normalized_plate(
        self,
        norm_key: str,
        src_plate: Path,
        qa_receipt: dict[str, Any],
        *,
        metadata: dict[str, Any] | None = None,
        precomputed_sha256: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Atomically store a normalized Rec. 709 plate + QA receipt under flock + fsync."""
        key = self._validate_key(norm_key)
        if not isinstance(qa_receipt, dict):
            raise ValueError("qa_receipt must be a JSON object dict")
        src = Path(src_plate)
        if not src.is_file():
            raise FileNotFoundError(f"Normalized plate source not found: {src}")

        with self._video_cas_lock(exclusive=False):
            existing = (
                None
                if overwrite
                else self._lookup_normalized_plate_unlocked(key, verify_qa_digest=True)
            )
            if existing is not None and not (
                qa_receipt.get("verdict") == "PASS" and existing[1].get("verdict") != "PASS"
            ):
                return existing[0]

            shard = self._shard_dir(key)
            shard.mkdir(parents=True, exist_ok=True)
            attempt_id = uuid.uuid4().hex[:8]
            tmp_video = shard / f".{key}.{uuid.uuid4().hex}.tmp"
            tmp_qa = shard / f".{key}.{uuid.uuid4().hex}.qa.tmp"
            tmp_meta = shard / f".{key}.{uuid.uuid4().hex}.meta.tmp"
            qa_name = f"{key}.{attempt_id}.qa.json"
            qa_file = shard / qa_name
            meta_file = self.meta_path(key)
            blob_target: Path | None = None
            qa_published = False
            meta_published = False
            try:
                file_bytes, file_sha256 = _copy_and_hash_with_fsync(
                    src, tmp_video, precomputed_sha256=precomputed_sha256
                )
                if file_bytes <= 0:
                    raise ValueError(f"Normalized plate source is empty (0 bytes): {src}")
                os.utime(tmp_video, None)
                os.chmod(tmp_video, 0o444)
                blob_name = f"{key}.{file_sha256[:12]}.{attempt_id}.mp4"
                blob_target = shard / blob_name
                os.replace(tmp_video, blob_target)

                _write_json_file_fsync(tmp_qa, qa_receipt)
                os.utime(tmp_qa, None)
                os.chmod(tmp_qa, 0o444)
                os.replace(tmp_qa, qa_file)
                qa_published = True

                meta_payload: dict[str, Any] = dict(metadata or {})
                meta_payload["kind"] = "normalized_plate"
                meta_payload["cache_key"] = key
                meta_payload["ext"] = "mp4"
                meta_payload["filename"] = blob_name
                meta_payload["qa_filename"] = qa_name
                meta_payload["bytes"] = file_bytes
                meta_payload["sha256"] = file_sha256

                _write_json_file_fsync(tmp_meta, meta_payload)
                os.chmod(tmp_meta, 0o444)
                os.replace(tmp_meta, meta_file)
                meta_published = True
                _fsync_directory(shard)
            except BaseException:
                tmp_meta.unlink(missing_ok=True)
                tmp_qa.unlink(missing_ok=True)
                tmp_video.unlink(missing_ok=True)
                if not meta_published:
                    if qa_published:
                        self._unlink_readonly_safe(qa_file)
                    if blob_target is not None:
                        self._unlink_readonly_safe(blob_target)
                raise
            return blob_target

    @staticmethod
    def _legacy_meta_matches_v2_inputs(
        meta: Mapping[str, Any],
        expected_v2_inputs: Mapping[str, Any],
    ) -> bool:
        """Return True iff legacy `.meta.json` explicitly records matching v2 render inputs."""
        required = ("aspect_ratio", "generate_audio", "audio_prompt_nfc", "provider_params")
        if any(field not in meta for field in required):
            return False
        raw_aspect = meta.get("aspect_ratio")
        raw_gen_audio = meta.get("generate_audio")
        raw_audio_prompt = meta.get("audio_prompt_nfc")
        raw_params = meta.get("provider_params")
        if (
            not isinstance(raw_aspect, str)
            or not isinstance(raw_gen_audio, bool)
            or not isinstance(raw_audio_prompt, str)
            or not isinstance(raw_params, Mapping)
        ):
            return False
        recorded = {
            "aspect_ratio": raw_aspect.strip(),
            "generate_audio": raw_gen_audio,
            "audio_prompt_nfc": canonicalize_cas_prompt(raw_audio_prompt),
            "provider_params": extract_render_provider_params(raw_params),
        }
        try:
            return _jcs_canonicalize(recorded) == _jcs_canonicalize(dict(expected_v2_inputs))
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _parse_duration_sec(raw: Any) -> float | None:
        """Parse a finite positive duration in seconds from metadata/arguments, else None."""
        if raw is None or isinstance(raw, bool):
            return None
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return None
        return val if math.isfinite(val) and val > 0 else None

    @classmethod
    def _legacy_duration_matches_expected(
        cls,
        meta: Mapping[str, Any],
        *,
        expected_billed_duration_sec: float | None,
        legacy_v2_duration_sec: float | None = None,
    ) -> bool:
        """Verify legacy entry duration matches `expected_billed_duration_sec` within 1e-3s."""
        if expected_billed_duration_sec is None:
            return True
        expected = cls._parse_duration_sec(expected_billed_duration_sec)
        if expected is None:
            return False
        if legacy_v2_duration_sec is not None:
            legacy_dur = cls._parse_duration_sec(legacy_v2_duration_sec)
            if legacy_dur is None or abs(legacy_dur - expected) > 1e-3:
                return False
        if "billed_duration_sec" in meta and meta["billed_duration_sec"] is not None:
            recorded = cls._parse_duration_sec(meta["billed_duration_sec"])
            return recorded is not None and abs(recorded - expected) <= 1e-3
        for field_name in ("duration_sec", "duration_s_3dp"):
            if field_name in meta and meta[field_name] is not None:
                recorded = cls._parse_duration_sec(meta[field_name])
                if recorded is None or abs(recorded - expected) > 1e-3:
                    return False
        return True

    @staticmethod
    def _legacy_seed_matches_expected(
        meta: Mapping[str, Any],
        *,
        expected_seed: int | None,
        legacy_seed: int | None,
    ) -> bool:
        """Return True iff the legacy clip's seed agrees with `expected_seed` (or is unsplit)."""
        if expected_seed is None:
            return True
        if legacy_seed is not None and int(legacy_seed) != int(expected_seed):
            return False
        raw_meta_seed = meta.get("seed")
        return not (
            isinstance(raw_meta_seed, int)
            and not isinstance(raw_meta_seed, bool)
            and raw_meta_seed != int(expected_seed)
        )

    def lookup_or_migrate_v1(
        self,
        cache_key: str,
        *,
        legacy_v1_key: str | None = None,
        legacy_v2_key: str | None = None,
        expected_v2_inputs: Mapping[str, Any] | None = None,
        expected_billed_duration_sec: float | None = None,
        legacy_v2_duration_sec: float | None = None,
        expected_seed: int | None = None,
        legacy_v2_seed: int | None = None,
    ) -> tuple[Path | None, str]:
        """Look up CAS key; migrate exact Wave 3 v2 entry or verified legacy v1 entry."""
        key = self._validate_key(cache_key)
        with self._video_cas_lock(exclusive=False):
            v2_hit = self._lookup_in_locked_op(key)
            if v2_hit is not None:
                return v2_hit, "v2_hit"
            if legacy_v2_key:
                v2_legacy_key = self._validate_key(legacy_v2_key)
                if v2_legacy_key != key:
                    legacy_v2_path = self._lookup_in_locked_op(v2_legacy_key)
                    if legacy_v2_path is not None:
                        legacy_v2_meta = self.read_metadata(v2_legacy_key) or {}
                        if self._legacy_duration_matches_expected(
                            legacy_v2_meta,
                            expected_billed_duration_sec=expected_billed_duration_sec,
                            legacy_v2_duration_sec=legacy_v2_duration_sec,
                        ):
                            if not self._legacy_seed_matches_expected(
                                legacy_v2_meta,
                                expected_seed=expected_seed,
                                legacy_seed=legacy_v2_seed,
                            ):
                                return legacy_v2_path, "legacy_v2_hit"
                            raw_ext = str(
                                legacy_v2_meta.get("ext")
                                or legacy_v2_path.suffix.lstrip(".")
                                or "mp4"
                            )
                            migrated_v2_meta: dict[str, Any] = {
                                **legacy_v2_meta,
                                **(dict(expected_v2_inputs) if expected_v2_inputs else {}),
                                "cas_key_version": 2,
                                "migrated_from_v2_key": legacy_v2_key,
                            }
                            if expected_billed_duration_sec is not None:
                                migrated_v2_meta["billed_duration_sec"] = float(
                                    expected_billed_duration_sec
                                )
                            migrated_v2_path = self._put_file_unlocked(
                                key,
                                legacy_v2_path,
                                ext=raw_ext,
                                metadata=migrated_v2_meta,
                            )
                            return migrated_v2_path, "migrated_v2"
            if not legacy_v1_key:
                return None, "miss"
            legacy_key = self._validate_key(legacy_v1_key)
            if legacy_key == key:
                return None, "miss"
            legacy_path = self._lookup_in_locked_op(legacy_key)
            if legacy_path is None:
                return None, "miss"
            legacy_meta = self.read_metadata(legacy_key) or {}
            if not self._legacy_duration_matches_expected(
                legacy_meta,
                expected_billed_duration_sec=expected_billed_duration_sec,
                legacy_v2_duration_sec=legacy_v2_duration_sec,
            ):
                return None, "miss"
            if (
                expected_v2_inputs is not None
                and self._legacy_meta_matches_v2_inputs(legacy_meta, expected_v2_inputs)
                and self._legacy_seed_matches_expected(
                    legacy_meta,
                    expected_seed=expected_seed,
                    legacy_seed=legacy_v2_seed,
                )
            ):
                raw_ext = str(legacy_meta.get("ext") or legacy_path.suffix.lstrip(".") or "mp4")
                migrated_meta = {
                    **legacy_meta,
                    **dict(expected_v2_inputs),
                    "cas_key_version": 2,
                    "migrated_from_v1_key": legacy_v1_key,
                }
                if expected_billed_duration_sec is not None:
                    migrated_meta["billed_duration_sec"] = float(expected_billed_duration_sec)
                migrated_path = self._put_file_unlocked(
                    key,
                    legacy_path,
                    ext=raw_ext,
                    metadata=migrated_meta,
                )
                return migrated_path, "migrated_v1"
            return None, "legacy_v1_unverified"

    def _put_file_unlocked(
        self,
        key: str,
        src_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        ext: str = "mp4",
        precomputed_sha256: str | None = None,
    ) -> Path:
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in _ALLOWED_VIDEO_EXTS:
            raise ValueError(f"Unsupported video CAS extension: {ext!r}")
        shard = self._shard_dir(key)
        shard.mkdir(parents=True, exist_ok=True)

        existing = self._lookup_in_locked_op(key)
        if existing is not None:
            return existing

        tmp_video = shard / f".{key}.{uuid.uuid4().hex}.tmp"
        meta_file = self.meta_path(key)
        tmp_meta = shard / f".{key}.{uuid.uuid4().hex}.meta.tmp"
        blob_target: Path | None = None
        try:
            file_bytes, file_sha256 = _copy_and_hash_with_fsync(
                src_path, tmp_video, precomputed_sha256=precomputed_sha256
            )
            os.utime(tmp_video, None)
            os.chmod(tmp_video, 0o444)
            attempt_id = uuid.uuid4().hex[:8]
            blob_name = f"{key}.{file_sha256[:12]}.{attempt_id}.{clean_ext}"
            blob_target = shard / blob_name

            # 1. Stage content-addressed blob first (invisible to lookup() until .meta.json commits)
            os.replace(tmp_video, blob_target)

            meta_payload: dict[str, Any] = dict(metadata or {})
            meta_payload["cache_key"] = key
            meta_payload["ext"] = clean_ext
            meta_payload["filename"] = blob_name
            meta_payload["bytes"] = file_bytes
            meta_payload["sha256"] = file_sha256

            _write_json_file_fsync(tmp_meta, meta_payload)
            os.chmod(tmp_meta, 0o444)
            # 2. Atomically publish `.meta.json` pointing to the exact completed blob.
            os.replace(tmp_meta, meta_file)
            _fsync_directory(shard)
        except BaseException:
            tmp_meta.unlink(missing_ok=True)
            tmp_video.unlink(missing_ok=True)
            if blob_target is not None:
                self._unlink_readonly_safe(blob_target)
            raise

        return blob_target

    def put_file(
        self,
        cache_key: str,
        src_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        ext: str = "mp4",
        precomputed_sha256: str | None = None,
    ) -> Path:
        """Atomically store `src_path` into CAS as read-only (0444) alongside `.meta.json`."""
        key = self._validate_key(cache_key)
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in _ALLOWED_VIDEO_EXTS:
            raise ValueError(f"Unsupported video CAS extension: {ext!r}")
        with self._video_cas_lock(exclusive=False):
            return self._put_file_unlocked(
                key,
                src_path,
                metadata=metadata,
                ext=clean_ext,
                precomputed_sha256=precomputed_sha256,
            )

    def materialize_plate(self, src_plate: Path | str, dest_path: Path) -> Path:
        """Hardlink (or copy on EXDEV/OS errors) a cached plate Path or CAS key into `dest_path`."""
        with self._video_cas_lock(exclusive=False):
            if isinstance(src_plate, Path):
                return materialize_plate(src_plate, dest_path)
            cleaned = src_plate.strip().lower()
            if len(cleaned) == 64 and all(c in _HEX_CHARS for c in cleaned):
                cached = self._lookup_in_locked_op(cleaned)
                if cached is None:
                    raise FileNotFoundError(f"Video CAS entry not found for key '{src_plate}'")
                return materialize_plate(cached, dest_path)
            return materialize_plate(Path(src_plate), dest_path)

    @staticmethod
    def _unlink_readonly_safe(path: Path) -> bool:
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError:
            with suppress(OSError):
                os.chmod(path, 0o600)
                path.unlink(missing_ok=True)
                return True
        except OSError:
            pass
        return False

    @staticmethod
    def _blob_belongs_to_key(blob_name: str, key: str) -> bool:
        """Return True iff `blob_name` is an owned video blob filename for `key`."""
        if (
            not blob_name
            or "/" in blob_name
            or "\\" in blob_name
            or ".." in blob_name
            or blob_name != blob_name.strip()
        ):
            return False
        prefix = f"{key}."
        if not blob_name.startswith(prefix):
            return False
        rest = blob_name[len(prefix) :]
        parts = rest.split(".")
        if not (1 <= len(parts) <= 3):
            return False
        if parts[-1].lower() not in _ALLOWED_VIDEO_EXTS:
            return False
        return all(bool(_SAFE_BLOB_TAG_RE.fullmatch(tag)) for tag in parts[:-1])

    @staticmethod
    def _qa_belongs_to_key(qa_name: str, key: str) -> bool:
        """Return True iff `qa_name` is an owned `.qa.json` filename for `key`."""
        if (
            not qa_name
            or "/" in qa_name
            or "\\" in qa_name
            or ".." in qa_name
            or qa_name != qa_name.strip()
        ):
            return False
        if qa_name == f"{key}.qa.json":
            return True
        prefix = f"{key}."
        suffix = ".qa.json"
        if not qa_name.startswith(prefix) or not qa_name.endswith(suffix):
            return False
        mid = qa_name[len(prefix) : -len(suffix)]
        if not mid:
            return False
        parts = mid.split(".")
        if not (1 <= len(parts) <= 2):
            return False
        return all(bool(_SAFE_BLOB_TAG_RE.fullmatch(tag)) for tag in parts)

    def _evict_entry(
        self,
        shard: Path,
        key: str,
        meta_path: Path,
        blob_path: Path | None,
        *,
        qa_path: Path | None = None,
        expected_blob_bytes: int = 0,
        expected_qa_bytes: int = 0,
    ) -> tuple[bool, int, set[Path]]:
        """Unlink `.meta.json` first so concurrent lookup() immediately misses, then owned files.

        Returns `(meta_existed, referenced_freed_bytes, unlinked_orphan_siblings)` so orphan
        sibling cleanups never mask a failed unlink of the entry's own referenced blob/QA files.
        """
        existed = meta_path.exists()
        if existed and not self._unlink_readonly_safe(meta_path):
            return (False, 0, set())

        referenced_freed_bytes = 0
        unlinked_siblings: set[Path] = set()
        handled_paths: set[Path] = set()
        if (
            qa_path is not None
            and self._qa_belongs_to_key(qa_path.name, key)
            and not qa_path.is_symlink()
        ):
            handled_paths.add(qa_path)
            if not qa_path.exists():
                referenced_freed_bytes += max(0, expected_qa_bytes)
            else:
                try:
                    qa_size = int(qa_path.stat().st_size)
                except OSError:
                    qa_size = max(0, expected_qa_bytes)
                if self._unlink_readonly_safe(qa_path):
                    referenced_freed_bytes += qa_size

        if blob_path is not None and self._blob_belongs_to_key(blob_path.name, key):
            handled_paths.add(blob_path)
            if not blob_path.exists():
                referenced_freed_bytes += max(0, expected_blob_bytes)
            else:
                try:
                    blob_size = int(blob_path.stat().st_size)
                except OSError:
                    blob_size = max(0, expected_blob_bytes)
                if self._unlink_readonly_safe(blob_path):
                    referenced_freed_bytes += blob_size

        prefix = f"{key}."
        try:
            for sibling in shard.iterdir():
                if (
                    sibling in handled_paths
                    or sibling == meta_path
                    or not sibling.name.startswith(prefix)
                    or sibling.is_symlink()
                    or not sibling.is_file()
                ):
                    continue
                if not (
                    self._blob_belongs_to_key(sibling.name, key)
                    or self._qa_belongs_to_key(sibling.name, key)
                ):
                    continue
                if self._unlink_readonly_safe(sibling):
                    unlinked_siblings.add(sibling)
                    handled_paths.add(sibling)
        except OSError:
            pass
        return (existed, referenced_freed_bytes, unlinked_siblings)

    DEFAULT_MAX_TOTAL_BYTES: int = 2 * 1024 * 1024 * 1024

    def gc_lru_ttl(
        self,
        *,
        max_age_days: int = 14,
        max_total_bytes: int | None = DEFAULT_MAX_TOTAL_BYTES,
    ) -> int:
        """Sweep expired or over-budget unreferenced Raw + Normalized Video CAS entries."""
        if (
            isinstance(max_age_days, bool)
            or not isinstance(max_age_days, int)
            or max_age_days < 0
        ):
            raise ValueError("max_age_days must be a non-negative integer")
        if max_total_bytes is not None and (
            isinstance(max_total_bytes, bool)
            or not isinstance(max_total_bytes, int)
            or max_total_bytes < 0
        ):
            raise ValueError("max_total_bytes must be a non-negative integer or None")

        with self._gc_thread_lock, self._video_cas_lock(exclusive=True):
            now = time.time()
            cutoff_ts = now - (max_age_days * 86400.0)
            stale_tmp_cutoff = now - _STALE_VIDEO_TMP_MAX_AGE_SECONDS
            active_keys = self._active_lock_keys()

            entries: list[
                tuple[float, str, int, int, int, Path, Path, Path | None, Path | None, bool]
            ] = []
            orphan_blobs: list[Path] = []
            protected_bytes = 0
            for shard in self.root_dir.iterdir():
                if (
                    not shard.is_dir()
                    or shard.is_symlink()
                    or len(shard.name) != 2
                    or any(c not in _HEX_CHARS for c in shard.name)
                ):
                    continue
                referenced_blob_paths: set[Path] = set()
                referenced_qa_paths: set[Path] = set()
                shard_candidates: list[Path] = []
                qa_candidates: list[Path] = []
                for child in list(shard.iterdir()):
                    if child.is_symlink() or not child.is_file():
                        continue
                    name = child.name
                    if (name.startswith(".") and name.endswith(".tmp")) or name.startswith(
                        ".tmp_"
                    ):
                        try:
                            if child.stat().st_mtime < stale_tmp_cutoff:
                                self._unlink_readonly_safe(child)
                        except OSError:
                            continue
                        continue
                    if name.endswith(".lock") or name.startswith("."):
                        continue
                    if name.endswith(".qa.json"):
                        qa_candidates.append(child)
                        continue
                    if not name.endswith(".meta.json"):
                        shard_candidates.append(child)
                        continue
                    key = name[: -len(".meta.json")]
                    if (
                        len(key) != 64
                        or key[:2] != shard.name
                        or any(c not in _HEX_CHARS for c in key)
                    ):
                        continue
                    try:
                        meta_mtime = child.stat().st_mtime
                    except OSError:
                        continue

                    meta = self.read_metadata(key) or {}
                    blob_path: Path | None = None
                    raw_filename = meta.get("filename")
                    has_foreign_filename = False
                    if isinstance(raw_filename, str) and raw_filename.strip():
                        fname = raw_filename.strip()
                        if self._blob_belongs_to_key(fname, key):
                            cand = shard / fname
                            if cand.is_file() and not cand.is_symlink():
                                blob_path = cand
                        else:
                            has_foreign_filename = True
                    if blob_path is None and not has_foreign_filename:
                        raw_ext = str(meta.get("ext") or "").lstrip(".").lower()
                        if raw_ext in _ALLOWED_VIDEO_EXTS:
                            cand = shard / f"{key}.{raw_ext}"
                            if cand.is_file() and not cand.is_symlink():
                                blob_path = cand

                    qa_path: Path | None = None
                    raw_qa_filename = meta.get("qa_filename")
                    has_foreign_qa_filename = False
                    if isinstance(raw_qa_filename, str) and raw_qa_filename.strip():
                        qname = raw_qa_filename.strip()
                        if self._qa_belongs_to_key(qname, key):
                            qcand = shard / qname
                            if qcand.is_file() and not qcand.is_symlink():
                                qa_path = qcand
                        else:
                            has_foreign_qa_filename = True
                    if qa_path is None and not has_foreign_qa_filename:
                        legacy_qa = shard / f"{key}.qa.json"
                        if legacy_qa.is_file() and not legacy_qa.is_symlink():
                            qa_path = legacy_qa

                    blob_size_bytes = 0
                    qa_size_bytes = 0
                    is_normalized = meta.get("kind") == "normalized_plate"
                    last_used_ts = meta_mtime
                    if blob_path is not None:
                        try:
                            blob_stat = blob_path.stat()
                            blob_size_bytes = int(blob_stat.st_size)
                            if not is_normalized:
                                last_used_ts = max(last_used_ts, blob_stat.st_mtime)
                            referenced_blob_paths.add(blob_path)
                        except OSError:
                            blob_path = None
                    if qa_path is not None:
                        try:
                            qa_stat = qa_path.stat()
                            qa_size_bytes = int(qa_stat.st_size)
                            if not is_normalized:
                                last_used_ts = max(last_used_ts, qa_stat.st_mtime)
                            referenced_qa_paths.add(qa_path)
                        except OSError:
                            qa_path = None
                    size_bytes = blob_size_bytes + qa_size_bytes

                    entries.append(
                        (
                            last_used_ts,
                            key,
                            size_bytes,
                            blob_size_bytes,
                            qa_size_bytes,
                            shard,
                            child,
                            blob_path,
                            qa_path,
                            key in active_keys,
                        )
                    )

                for qa_cand in qa_candidates:
                    if qa_cand in referenced_qa_paths:
                        continue
                    key_prefix = qa_cand.name.split(".", 1)[0]
                    if (
                        len(key_prefix) != 64
                        or key_prefix[:2] != shard.name
                        or any(c not in _HEX_CHARS for c in key_prefix)
                        or not self._qa_belongs_to_key(qa_cand.name, key_prefix)
                    ):
                        continue
                    if key_prefix in active_keys:
                        with suppress(OSError):
                            protected_bytes += int(qa_cand.stat().st_size)
                        continue
                    orphan_blobs.append(qa_cand)

                for cand_blob in shard_candidates:
                    if cand_blob in referenced_blob_paths:
                        continue
                    cand_ext = cand_blob.suffix.lstrip(".").lower()
                    if cand_ext not in _ALLOWED_VIDEO_EXTS:
                        continue
                    key_prefix = cand_blob.name.split(".", 1)[0]
                    if (
                        len(key_prefix) != 64
                        or key_prefix[:2] != shard.name
                        or any(c not in _HEX_CHARS for c in key_prefix)
                        or not self._blob_belongs_to_key(cand_blob.name, key_prefix)
                    ):
                        continue
                    if key_prefix in active_keys:
                        with suppress(OSError):
                            protected_bytes += int(cand_blob.stat().st_size)
                        continue
                    orphan_blobs.append(cand_blob)

            evicted = 0
            retained_orphans: list[tuple[float, str, int, Path]] = []
            for orphan_path in orphan_blobs:
                try:
                    orphan_stat = orphan_path.stat()
                except OSError:
                    continue
                orphan_mtime = orphan_stat.st_mtime
                orphan_size = int(orphan_stat.st_size)
                if orphan_mtime < cutoff_ts:
                    if self._unlink_readonly_safe(orphan_path):
                        evicted += 1
                    else:
                        retained_orphans.append(
                            (orphan_mtime, orphan_path.name, orphan_size, orphan_path)
                        )
                else:
                    retained_orphans.append(
                        (orphan_mtime, orphan_path.name, orphan_size, orphan_path)
                    )

            surviving: list[
                tuple[float, str, int, int, int, Path, Path, Path | None, Path | None, bool]
            ] = []
            for entry in entries:
                (
                    last_used_ts,
                    key,
                    size_b,
                    blob_size_b,
                    qa_size_b,
                    shard,
                    meta_path,
                    blob_path,
                    qa_path,
                    is_active,
                ) = entry
                if not is_active and last_used_ts < cutoff_ts:
                    evicted_ok, freed_b, _unlinked_sibs = self._evict_entry(
                        shard,
                        key,
                        meta_path,
                        blob_path,
                        qa_path=qa_path,
                        expected_blob_bytes=blob_size_b,
                        expected_qa_bytes=qa_size_b,
                    )
                    remaining_b = max(0, size_b - freed_b)
                    if evicted_ok:
                        evicted += 1
                        if remaining_b > 0:
                            protected_bytes += remaining_b
                    else:
                        surviving.append(
                            (
                                last_used_ts,
                                key,
                                remaining_b,
                                0 if remaining_b == 0 else blob_size_b,
                                0 if remaining_b == 0 else qa_size_b,
                                shard,
                                meta_path,
                                None if remaining_b == 0 else blob_path,
                                None if remaining_b == 0 else qa_path,
                                is_active,
                            )
                        )
                else:
                    surviving.append(entry)

            if max_total_bytes is not None:
                live_orphans = [item for item in retained_orphans if item[3].exists()]
                live_orphan_sizes: dict[Path, int] = {o[3]: o[2] for o in live_orphans}
                total_bytes = (
                    protected_bytes
                    + sum(e[2] for e in surviving)
                    + sum(live_orphan_sizes.values())
                )
                if total_bytes > max_total_bytes:
                    lru_candidates: list[tuple[float, str, str, Any]] = [
                        (e[0], e[1], "entry", e) for e in surviving if not e[9]
                    ]
                    lru_candidates.extend((o[0], o[1], "orphan", o) for o in live_orphans)
                    lru_candidates.sort(key=lambda item: (item[0], item[1]))
                    for _ts, _sort_key, kind, payload in lru_candidates:
                        if total_bytes <= max_total_bytes:
                            break
                        if kind == "entry":
                            (
                                _e_ts,
                                key,
                                _size_b,
                                blob_size_b,
                                qa_size_b,
                                shard,
                                meta_path,
                                blob_path,
                                qa_path,
                                _act,
                            ) = payload
                            evicted_ok, freed_b, unlinked_sibs = self._evict_entry(
                                shard,
                                key,
                                meta_path,
                                blob_path,
                                qa_path=qa_path,
                                expected_blob_bytes=blob_size_b,
                                expected_qa_bytes=qa_size_b,
                            )
                            if evicted_ok:
                                evicted += 1
                            orphan_freed_b = sum(
                                live_orphan_sizes.pop(sib, 0) for sib in unlinked_sibs
                            )
                            total_bytes = max(0, total_bytes - freed_b - orphan_freed_b)
                        else:
                            _o_ts, _o_name, o_size, orphan_path = payload
                            if orphan_path not in live_orphan_sizes or not orphan_path.exists():
                                continue
                            if self._unlink_readonly_safe(orphan_path):
                                evicted += 1
                                total_bytes = max(
                                    0, total_bytes - live_orphan_sizes.pop(orphan_path, o_size)
                                )

            return evicted
