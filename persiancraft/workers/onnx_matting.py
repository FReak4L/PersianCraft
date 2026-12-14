"""Isolated still-only CPU ONNX subject matting worker (zero new core pip deps).

Strictly restricted to still/keyframe portrait images (PNG, JPEG, WebP) — NEVER video frames.
Enforces RAM-tiered technical model selection via ``CommercialMattingProvider`` (MODNet,
BiRefNet-lite, BEN2, RMBG-2.0 INT8), disables ONNX CPU memory arena & pattern growth
(``enable_cpu_mem_arena=False``, ``enable_mem_pattern=False``), guards against decompression
bombs (>4096px or >25 MiB) using pure-stdlib header probing, and caches RGBA PNG cutouts in a
deterministic Content-Addressed Storage (CAS) directory keyed by ``(image_sha256, model_id)``
with zero-copy ``os.link`` materialization.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import errno
import gc
import hashlib
import importlib
import io
import json
import os
import re
import stat
import struct
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from persiancraft.core.governor import InsufficientResourcesError, ResourceGovernor
from persiancraft.core.settings import Settings
from persiancraft.providers.media import matting as matting_mod
from persiancraft.providers.media.matting import (
    ALLOWED_MATTING_MODELS,
    CommercialMattingProvider,
    resolve_matting_model_id,
)

ALLOWED_STILL_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_DISALLOWED_VIDEO_EXTS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".mkv", ".webm", ".gif", ".avi", ".m4v", ".ts", ".flv"}
)
MAX_INPUT_IMAGE_BYTES: int = 25 * 1024 * 1024
MAX_IMAGE_DIMENSION: int = 4096

_PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"
_SAFE_MODEL_ID_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]|\.(?=[a-z0-9])){0,63}$")
_JPEG_SOF_MARKERS: frozenset[int] = frozenset(
    {
        0xC0,
        0xC1,
        0xC2,
        0xC3,
        0xC5,
        0xC6,
        0xC7,
        0xC9,
        0xCA,
        0xCB,
        0xCD,
        0xCE,
        0xCF,
    }
)
_JPEG_STANDALONE_MARKERS: frozenset[int] = frozenset(
    {0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8}
)
_FALLBACK_GUIDANCE_MSG = (
    "ONNX runtime or model weights unavailable; "
    "fall back to pre-cut alpha PNG upload for depth_cutout scene."
)
_IN_SUBPROCESS_ENV = "PERSIANCRAFT_MATTING_IN_SUBPROCESS"
CAS_BLOB_MODE: int = 0o400
_PREPROCESS_REV: str = "pp1"
_CHECKPOINT_HASH_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_AUTO_MATTE_TIERS: tuple[str, ...] = ("rmbg-2.0", "birefnet-general-lite", "ben2", "modnet")


class MattingRuntimeUnavailableError(RuntimeError):
    """Raised when optional ONNX runtime, Pillow/NumPy, or model weights are unavailable."""


class MattingValidationError(ValueError):
    """Raised when a matting input file, path, format, dimension, or model fails validation."""


def probe_still_image_dimensions(image_bytes: bytes) -> tuple[int, int] | None:
    """Probe ``(width, height)`` of PNG, JPEG, or still WebP bytes using pure stdlib ``struct``.

    Returns ``None`` for video containers, animated GIF/WebP, or malformed/truncated headers.
    """
    if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
        return None
    data = bytes(image_bytes)
    n = len(data)
    if n < 12:
        return None

    # 1. PNG: 8-byte signature + IHDR chunk length (4) + "IHDR" (4) + width (4) + height (4)
    if data[:8] == _PNG_SIGNATURE:
        if n >= 24 and data[12:16] == b"IHDR":
            width, height = struct.unpack(">II", data[16:24])
            if width > 0 and height > 0:
                return (int(width), int(height))
        return None

    # 2. JPEG: SOI (0xFFD8) followed by marker segments until SOF0..SOF15
    if data[:2] == b"\xff\xd8":
        pos = 2
        while pos < n:
            if data[pos] != 0xFF:
                return None
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                return None
            marker = data[pos]
            pos += 1
            if marker in _JPEG_STANDALONE_MARKERS:
                continue
            if marker in (0xD9, 0xDA):  # EOI or SOS (scan data reached without SOF)
                return None
            if pos + 2 > n:
                return None
            seg_len = struct.unpack(">H", data[pos : pos + 2])[0]
            if seg_len < 2 or pos + seg_len > n:
                return None
            if marker in _JPEG_SOF_MARKERS:
                if seg_len < 7:
                    return None
                height, width = struct.unpack(">HH", data[pos + 3 : pos + 7])
                if width > 0 and height > 0:
                    return (int(width), int(height))
                return None
            pos += seg_len
        return None

    # 3. WebP: RIFF....WEBP followed by VP8 / VP8L / VP8X (still only; animated VP8X rejected)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and n >= 25:
        chunk = data[12:16]
        if chunk == b"VP8 " and n >= 30:
            if data[23:26] != b"\x9d\x01\x2a":
                return None
            w_raw, h_raw = struct.unpack("<HH", data[26:30])
            width = w_raw & 0x3FFF
            height = h_raw & 0x3FFF
            return (width, height) if width > 0 and height > 0 else None
        if chunk == b"VP8L" and n >= 25:
            if data[20] != 0x2F:
                return None
            bits = struct.unpack("<I", data[21:25])[0]
            width = (bits & 0x3FFF) + 1
            height = ((bits >> 14) & 0x3FFF) + 1
            return (width, height) if width > 0 and height > 0 else None
        if chunk == b"VP8X" and n >= 30:
            flags = data[20]
            if flags & 0x02:  # Animation flag — still images only
                return None
            width = int.from_bytes(data[24:27], "little") + 1
            height = int.from_bytes(data[27:30], "little") + 1
            return (width, height) if width > 0 and height > 0 else None
        return None

    return None


def _trim_process_memory() -> bool:
    """Run Python GC and best-effort glibc malloc_trim(0) after ONNX session unload."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = getattr(libc, "malloc_trim", None)
        if trim_fn is not None:
            return bool(trim_fn(0))
    except (OSError, AttributeError):
        pass
    return False


def _model_env_key(model_id: str) -> str:
    """Return uppercase alphanumeric/underscore suffix for per-model env overrides."""
    canonical = resolve_matting_model_id(model_id)
    return re.sub(r"[^A-Z0-9]+", "_", canonical.upper()).strip("_")


def compute_checkpoint_fingerprint(model_path: Path | None) -> str | None:
    """Return a 16-hex SHA-256 content fingerprint for a resolved ONNX checkpoint file."""
    if model_path is None:
        return None
    try:
        resolved = Path(model_path).resolve(strict=True)
        st = resolved.stat()
        if not stat.S_ISREG(st.st_mode):
            return None
    except OSError:
        return None
    stat_key = (
        str(resolved),
        int(st.st_dev),
        int(st.st_ino),
        int(st.st_size),
        int(st.st_mtime_ns),
    )
    cached = _CHECKPOINT_HASH_CACHE.get(stat_key)
    if cached is not None:
        return cached
    hasher = hashlib.sha256()
    try:
        with resolved.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                hasher.update(chunk)
    except OSError:
        return None
    digest = hasher.hexdigest()[:16]
    if len(_CHECKPOINT_HASH_CACHE) >= 256:
        _CHECKPOINT_HASH_CACHE.clear()
    _CHECKPOINT_HASH_CACHE[stat_key] = digest
    return digest


def _build_preprocess_signature(model_info: dict[str, Any]) -> str:
    """Return a deterministic short digest of model input size and normalization parameters."""
    model_id = resolve_matting_model_id(str(model_info.get("model_id", "")))
    catalog_meta = ALLOWED_MATTING_MODELS.get(model_id, {})
    default_size = 512 if model_id == "modnet" else 1024
    input_size = int(model_info.get("input_size") or catalog_meta.get("input_size") or default_size)
    default_mean = catalog_meta.get(
        "norm_mean", (0.5, 0.5, 0.5) if model_id == "modnet" else (0.485, 0.456, 0.406)
    )
    default_std = catalog_meta.get(
        "norm_std", (0.5, 0.5, 0.5) if model_id == "modnet" else (0.229, 0.224, 0.225)
    )
    raw_mean = model_info.get("norm_mean", default_mean)
    raw_std = model_info.get("norm_std", default_std)
    norm_mean = tuple(round(float(x), 6) for x in raw_mean)
    norm_std = tuple(round(float(x), 6) for x in raw_std)
    spec = f"{_PREPROCESS_REV}:{input_size}:{norm_mean}:{norm_std}"
    return hashlib.sha256(spec.encode("utf-8")).hexdigest()[:8]


def compute_matting_cache_key(
    image_bytes: bytes,
    model_id: str,
    *,
    checkpoint_fingerprint: str | None = None,
    preprocess_signature: str | None = None,
) -> str:
    """Return deterministic CAS cache key ``matting_<model_id>_<sha256>``."""
    normalized_model = resolve_matting_model_id(model_id) if isinstance(model_id, str) else ""
    if not _SAFE_MODEL_ID_RE.match(normalized_model):
        raise MattingValidationError(f"Invalid model_id for cache key: {model_id!r}")
    if checkpoint_fingerprint is None and preprocess_signature is None:
        digest = hashlib.sha256(image_bytes).hexdigest()
        return f"matting_{normalized_model}_{digest}"
    hasher = hashlib.sha256()
    hasher.update(image_bytes)
    hasher.update(b"\x00ckpt=")
    hasher.update((checkpoint_fingerprint or "").encode("utf-8"))
    hasher.update(b"\x00pp=")
    hasher.update((preprocess_signature or "").encode("utf-8"))
    return f"matting_{normalized_model}_{hasher.hexdigest()}"


def _validate_target_output_path(output_path: Path) -> Path:
    raw_str = str(output_path)
    if not raw_str or "\x00" in raw_str:
        raise MattingValidationError("Invalid output_path: empty or contains NUL byte")
    path = Path(output_path)
    if any(part == ".." for part in path.parts):
        raise MattingValidationError(f"Path traversal '..' rejected in output_path: {raw_str!r}")
    if path.is_symlink():
        raise MattingValidationError(f"Refusing to overwrite symlink output_path: {raw_str!r}")
    return path


def _atomic_write_bytes(target: Path, data: bytes, *, mode: int = 0o600) -> None:
    """Atomically write ``data`` to ``target`` and apply ``mode`` before replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tmp_{uuid.uuid4().hex}_{target.name}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd: int | None = None
    try:
        fd = os.open(tmp_path, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fd = None
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        if fd is not None:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise


def _extract_relative_parts_under_root(
    path: Path,
    allowed_root: Path,
    resolved_root: Path,
) -> tuple[str, ...]:
    """Extract literal path segments under ``allowed_root`` without following symlinks."""
    raw_root = Path(allowed_root)
    raw_root_abs = raw_root if raw_root.is_absolute() else (Path.cwd() / raw_root)

    if path.is_absolute():
        if path.is_relative_to(resolved_root):
            rel_path = path.relative_to(resolved_root)
        elif path.is_relative_to(raw_root_abs):
            rel_path = path.relative_to(raw_root_abs)
        else:
            raise MattingValidationError(
                f"Input path escapes allowed_root '{resolved_root}': {str(path)!r}"
            )
    else:
        cwd_candidate = Path.cwd() / path
        if cwd_candidate.is_relative_to(resolved_root):
            rel_path = cwd_candidate.relative_to(resolved_root)
        elif cwd_candidate.is_relative_to(raw_root_abs):
            rel_path = cwd_candidate.relative_to(raw_root_abs)
        else:
            rel_path = path

    parts = rel_path.parts
    if not parts or any(
        part in ("", ".", "..") or "/" in part or "\x00" in part for part in parts
    ):
        raise MattingValidationError(
            f"Input path must resolve to a file inside allowed_root '{resolved_root}': "
            f"{str(path)!r}"
        )
    return parts


def _open_file_via_dir_fd_walk(
    resolved_root: Path,
    rel_parts: tuple[str, ...],
    raw_display: str,
) -> int:
    """Walk ``rel_parts`` from ``resolved_root`` using ``dir_fd`` + ``O_NOFOLLOW`` at every step."""
    dir_flags = os.O_RDONLY
    if hasattr(os, "O_DIRECTORY"):
        dir_flags |= os.O_DIRECTORY
    if hasattr(os, "O_CLOEXEC"):
        dir_flags |= os.O_CLOEXEC

    step_dir_flags = dir_flags
    if hasattr(os, "O_NOFOLLOW"):
        step_dir_flags |= os.O_NOFOLLOW

    leaf_flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        leaf_flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        leaf_flags |= os.O_CLOEXEC
    if hasattr(os, "O_NONBLOCK"):
        leaf_flags |= os.O_NONBLOCK

    try:
        cur_fd = os.open(str(resolved_root), dir_flags)
    except OSError as exc:
        raise MattingValidationError(
            f"Cannot open allowed_root directory '{resolved_root}': {exc}"
        ) from exc

    try:
        for segment in rel_parts[:-1]:
            try:
                next_fd = os.open(segment, step_dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    raise MattingValidationError(
                        f"Symlink directory component rejected in input path: {raw_display!r}"
                    ) from exc
                if exc.errno == errno.ENOTDIR:
                    try:
                        seg_st = os.lstat(segment, dir_fd=cur_fd)
                    except OSError:
                        seg_st = None
                    if seg_st is not None and stat.S_ISLNK(seg_st.st_mode):
                        raise MattingValidationError(
                            f"Symlink directory component rejected in input path: {raw_display!r}"
                        ) from exc
                    raise MattingValidationError(
                        f"Matting input directory component is not a directory: {raw_display!r}"
                    ) from exc
                if exc.errno == errno.ENOENT:
                    raise MattingValidationError(
                        f"Matting input directory component invalid or missing: {raw_display!r}"
                    ) from exc
                raise MattingValidationError(
                    f"Cannot safely traverse matting input path {raw_display!r}: {exc}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd

        leaf_name = rel_parts[-1]
        try:
            leaf_fd = os.open(leaf_name, leaf_flags, dir_fd=cur_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise MattingValidationError(
                    f"Symlink matting input rejected: {raw_display!r}"
                ) from exc
            if exc.errno in (errno.ENOTDIR, errno.ENOENT):
                raise MattingValidationError(
                    f"Matting input image not accessible: {raw_display!r}"
                ) from exc
            raise MattingValidationError(
                f"Cannot safely open still image {raw_display!r}: {exc}"
            ) from exc
        return leaf_fd
    finally:
        os.close(cur_fd)


def _read_fd_regular_bounded(fd: int, max_bytes: int, display_path: str) -> bytes:
    """Validate an open fd is a regular file within ``max_bytes`` and read it (closes ``fd``)."""
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MattingValidationError(
                f"Matting input must be a regular file: {display_path}"
            )
        if st.st_size <= 0:
            raise MattingValidationError(f"Matting input image is empty: {display_path}")
        if st.st_size > max_bytes:
            raise MattingValidationError(
                f"Matting input exceeds max size ({st.st_size} > {max_bytes} bytes)"
            )
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            raw = fh.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)

    if not raw:
        raise MattingValidationError(f"Matting input image is empty: {display_path}")
    if len(raw) > max_bytes:
        raise MattingValidationError(
            f"Matting input exceeds max size ({len(raw)} > {max_bytes} bytes)"
        )
    return raw


def _read_regular_file_bounded(
    path: Path,
    max_bytes: int,
    *,
    allowed_root: Path | None = None,
) -> tuple[Path, bytes]:
    """Read a regular non-symlink file bounded to ``max_bytes`` (CWE-367 TOCTOU-free)."""
    raw_display = str(path)
    if any(part == ".." for part in path.parts):
        raise MattingValidationError(f"Path traversal '..' rejected: {raw_display!r}")

    if allowed_root is not None:
        root_str = str(allowed_root)
        if not root_str or "\x00" in root_str:
            raise MattingValidationError("allowed_root is empty or contains NUL bytes")
        try:
            resolved_root = Path(allowed_root).resolve(strict=True)
        except (OSError, ValueError) as exc:
            raise MattingValidationError(
                f"allowed_root is not accessible: {root_str!r}"
            ) from exc

        rel_parts = _extract_relative_parts_under_root(path, Path(allowed_root), resolved_root)
        leaf_fd = _open_file_via_dir_fd_walk(resolved_root, rel_parts, raw_display)
        raw = _read_fd_regular_bounded(leaf_fd, max_bytes, raw_display)

        canonical = resolved_root.joinpath(*rel_parts)
        try:
            resolved = canonical.resolve(strict=True)
        except OSError as exc:
            raise MattingValidationError(
                f"Matting input image not accessible: {raw_display!r}"
            ) from exc
        if not resolved.is_relative_to(resolved_root):
            raise MattingValidationError(
                f"Input path escapes allowed_root '{resolved_root}': {raw_display!r}"
            )
        return resolved, raw

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MattingValidationError(
                f"Symlink matting input rejected: {raw_display!r}"
            ) from exc
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            raise MattingValidationError(
                f"Matting input image not accessible: {raw_display!r}"
            ) from exc
        raise MattingValidationError(f"Cannot safely open still image '{path}': {exc}") from exc

    raw = _read_fd_regular_bounded(fd, max_bytes, raw_display)
    return path.resolve(), raw


def _materialize_cas_output(
    cached_png: Path,
    target: Path,
    *,
    png_bytes: bytes | None = None,
    mode: int = CAS_BLOB_MODE,
) -> None:
    """Materialize a private read-only CAS PNG to ``target`` via ``os.link`` with copy fallback."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Never hard-link a writable or group/world-readable legacy blob without hardening it first.
    can_hardlink = True
    try:
        src_mode = stat.S_IMODE(cached_png.stat().st_mode)
        if src_mode != mode:
            os.chmod(cached_png, mode)
    except OSError:
        can_hardlink = False

    if can_hardlink:
        try:
            if target.exists() and os.path.samefile(cached_png, target):
                return
        except OSError:
            pass
        tmp_link = target.parent / f".tmp_link_{uuid.uuid4().hex}_{target.name}"
        try:
            os.link(cached_png, tmp_link)
            try:
                os.replace(tmp_link, target)
            finally:
                # POSIX rename(2) is a no-op if both names already link the same inode;
                # always unlink any residual temporary link name.
                tmp_link.unlink(missing_ok=True)
            return
        except OSError as exc:
            tmp_link.unlink(missing_ok=True)
            if exc.errno not in {
                errno.EXDEV,
                errno.EPERM,
                errno.EACCES,
                errno.EMLINK,
                getattr(errno, "EOPNOTSUPP", errno.ENOTSUP),
                getattr(errno, "ENOTSUP", errno.EPERM),
            }:
                raise
    data = png_bytes if png_bytes is not None else cached_png.read_bytes()
    _atomic_write_bytes(target, data, mode=mode)


class StillOnnxMattingWorker:
    """Still-only CPU ONNX foreground matting worker with CAS caching and ResourceGovernor lock."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        provider: CommercialMattingProvider | None = None,
        runtime_profile: str = "4gb_safe",
        inference_fn: Callable[[bytes, dict[str, Any]], bytes] | None = None,
        session_factory: Callable[..., Any] | None = None,
        model_path_resolver: Callable[[str], Path | None] | None = None,
        allow_unrestricted_licenses: bool = True,
        available_ram_gib: float | None = None,
        bria_min_free_ram_gib: float | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        _in_subprocess: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.provider = provider or CommercialMattingProvider()
        self.runtime_profile = runtime_profile
        self._inference_fn = inference_fn
        self._session_factory = session_factory
        self._model_path_resolver = model_path_resolver
        self.allow_unrestricted_licenses = bool(allow_unrestricted_licenses)
        self.available_ram_gib = available_ram_gib
        self._bria_min_free_ram_explicit = bria_min_free_ram_gib is not None
        self.bria_min_free_ram_gib = (
            3.5 if bria_min_free_ram_gib is None else bria_min_free_ram_gib
        )
        self._subprocess_runner = subprocess_runner
        self._in_subprocess = bool(_in_subprocess)

    def _select_model_checked(
        self,
        requested_model: str | None = None,
        *,
        allow_4gb_override: bool = False,
        allow_unrestricted_licenses: bool | None = None,
        available_ram_gib: float | None = None,
        bria_min_free_ram_gib: float | None = None,
    ) -> dict[str, Any]:
        eff_unrestricted = (
            self.allow_unrestricted_licenses
            if allow_unrestricted_licenses is None
            else bool(allow_unrestricted_licenses)
        )
        eff_ram = self.available_ram_gib if available_ram_gib is None else available_ram_gib
        eff_min_ram = (
            self.bria_min_free_ram_gib
            if bria_min_free_ram_gib is None
            else bria_min_free_ram_gib
        )
        try:
            return self.provider.select_model(
                runtime_profile=self.runtime_profile,
                requested_model=requested_model,
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=eff_unrestricted,
                available_ram_gib=eff_ram,
                bria_min_free_ram_gib=eff_min_ram,
            )
        except ValueError as exc:
            raise MattingValidationError(str(exc)) from exc

    def validate_still_input(
        self,
        image_path: Path,
        *,
        allowed_root: Path | None = None,
    ) -> tuple[Path, bytes]:
        """Validate path safety, still-only extension, byte cap, and decompression-bomb bounds."""
        raw_str = str(image_path)
        if not raw_str or "\x00" in raw_str:
            raise MattingValidationError("Input image path is empty or contains NUL bytes")

        path = Path(image_path)
        if any(part == ".." for part in path.parts):
            raise MattingValidationError(f"Path traversal '..' rejected: {raw_str!r}")

        ext = path.suffix.lower()
        if ext in _DISALLOWED_VIDEO_EXTS:
            raise MattingValidationError(
                f"Non-still video/animated extension {ext!r} is forbidden; "
                f"still-only matting accepts {sorted(ALLOWED_STILL_EXTS)}"
            )
        if ext not in ALLOWED_STILL_EXTS:
            raise MattingValidationError(
                f"Unsupported extension {ext!r}; "
                f"still-only matting accepts {sorted(ALLOWED_STILL_EXTS)}"
            )

        resolved, raw_bytes = _read_regular_file_bounded(
            path,
            MAX_INPUT_IMAGE_BYTES,
            allowed_root=allowed_root,
        )
        dims = probe_still_image_dimensions(raw_bytes)
        if dims is None:
            raise MattingValidationError(
                "Input bytes do not match a valid still PNG, JPEG, or WebP header"
            )
        width, height = dims
        if width <= 0 or height <= 0 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise MattingValidationError(
                f"Image dimensions {width}x{height} exceed maximum allowed "
                f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}"
            )
        return resolved, raw_bytes

    def _try_read_cas_hit(
        self,
        cache_key: str,
        model_info: dict[str, Any],
        output_path: Path | None,
    ) -> dict[str, Any] | None:
        cached_png = self.cache_dir / f"{cache_key}.png"
        if not cached_png.is_file() or cached_png.is_symlink():
            return None
        try:
            st = cached_png.stat()
            if st.st_size <= len(_PNG_SIGNATURE):
                return None
            with cached_png.open("rb") as fh:
                header = fh.read(len(_PNG_SIGNATURE))
        except OSError:
            return None
        if header != _PNG_SIGNATURE:
            return None

        cached_meta = self.cache_dir / f"{cache_key}.json"
        if cached_meta.is_file() and not cached_meta.is_symlink():
            try:
                meta = json.loads(cached_meta.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = None
            if isinstance(meta, dict):
                expected_bytes = meta.get("output_bytes")
                if (
                    isinstance(expected_bytes, int)
                    and not isinstance(expected_bytes, bool)
                    and int(st.st_size) != expected_bytes
                ):
                    return None
                expected_sha = meta.get("output_sha256")
                if isinstance(expected_sha, str) and expected_sha:
                    try:
                        actual_sha = hashlib.sha256(cached_png.read_bytes()).hexdigest()
                    except OSError:
                        return None
                    if actual_sha != expected_sha:
                        return None

        final_path = cached_png
        if output_path is not None:
            final_path = _validate_target_output_path(output_path)
            _materialize_cas_output(cached_png, final_path, mode=CAS_BLOB_MODE)

        return {
            "ok": True,
            "cache_hit": True,
            "cache_key": cache_key,
            "model_id": model_info["model_id"],
            "license": model_info["license"],
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "cutout_path": str(final_path),
            "bytes": int(st.st_size),
        }

    def _resolve_model_weights_path(self, model_id: str) -> Path | None:
        canonical = resolve_matting_model_id(model_id)
        if self._model_path_resolver is not None:
            candidate = self._model_path_resolver(canonical)
            if candidate is None and canonical != model_id:
                candidate = self._model_path_resolver(model_id)
            return Path(candidate) if candidate is not None else None

        # Model-specific env override (e.g. PERSIANCRAFT_MATTING_MODEL_PATH_BIREFNET_GENERAL_LITE)
        specific_env = os.environ.get(
            f"PERSIANCRAFT_MATTING_MODEL_PATH_{_model_env_key(canonical)}", ""
        ).strip()
        if specific_env:
            cand_specific = Path(specific_env)
            if cand_specific.is_file() and not cand_specific.is_symlink():
                return cand_specific

        # Single-path env override applies ONLY when explicitly bound to this canonical model ID.
        env_model_file = os.environ.get("PERSIANCRAFT_MATTING_MODEL_PATH", "").strip()
        env_model_bound = os.environ.get("PERSIANCRAFT_MATTING_MODEL_ID", "").strip()
        if (
            env_model_file
            and env_model_bound
            and resolve_matting_model_id(env_model_bound) == canonical
        ):
            cand_file = Path(env_model_file)
            if cand_file.is_file() and not cand_file.is_symlink():
                return cand_file

        weight_file = str(ALLOWED_MATTING_MODELS.get(canonical, {}).get("weight_file") or "")
        candidate_names: list[str] = [f"{canonical}.onnx"]
        if weight_file and weight_file not in candidate_names:
            candidate_names.append(weight_file)
        if model_id != canonical and f"{model_id}.onnx" not in candidate_names:
            candidate_names.append(f"{model_id}.onnx")

        search_dirs: list[Path] = []
        env_dir = os.environ.get("PERSIANCRAFT_MATTING_MODELS_DIR", "").strip()
        if env_dir:
            search_dirs.append(Path(env_dir))
        search_dirs.append(self.cache_dir / "models")

        for base_dir in search_dirs:
            for fname in candidate_names:
                cand = base_dir / fname
                if cand.is_file():
                    return cand
        return None

    def _run_real_onnx_still_inference(
        self,
        image_bytes: bytes,
        model_info: dict[str, Any],
        *,
        resolved_model_path: Path | None = None,
    ) -> bytes:
        ort: Any = None
        try:
            if self._session_factory is None:
                ort = importlib.import_module("onnxruntime")
            else:
                try:
                    ort = importlib.import_module("onnxruntime")
                except ImportError:
                    ort = None
            pil_image_mod = importlib.import_module("PIL.Image")
            np = importlib.import_module("numpy")
        except ImportError as exc:
            raise MattingRuntimeUnavailableError(_FALLBACK_GUIDANCE_MSG) from exc

        model_id = resolve_matting_model_id(str(model_info["model_id"]))
        model_path = (
            resolved_model_path
            if resolved_model_path is not None
            else self._resolve_model_weights_path(model_id)
        )
        if model_path is None or not model_path.is_file():
            raise MattingRuntimeUnavailableError(_FALLBACK_GUIDANCE_MSG)

        sess_options = self.provider.build_onnx_session_options(ort)
        if not isinstance(sess_options, dict):
            sess_options.enable_cpu_mem_arena = False
            sess_options.enable_mem_pattern = False
            sess_options.intra_op_num_threads = 2
            sess_options.inter_op_num_threads = 1

        session: Any = None
        try:
            if self._session_factory is not None:
                session = self._session_factory(
                    str(model_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
            elif ort is not None:
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
            else:
                raise MattingRuntimeUnavailableError(_FALLBACK_GUIDANCE_MSG)
            with pil_image_mod.open(io.BytesIO(image_bytes)) as src_img:
                rgb_img = src_img.convert("RGB")
                orig_w, orig_h = rgb_img.size
                default_size = 512 if model_id == "modnet" else 1024
                target_size = int(model_info.get("input_size") or default_size)
                resized = rgb_img.resize((target_size, target_size))
                arr = np.asarray(resized, dtype=np.float32) / 255.0
                catalog_meta = ALLOWED_MATTING_MODELS.get(model_id, {})
                default_mean = catalog_meta.get(
                    "norm_mean", (0.5, 0.5, 0.5) if model_id == "modnet" else (0.485, 0.456, 0.406)
                )
                default_std = catalog_meta.get(
                    "norm_std", (0.5, 0.5, 0.5) if model_id == "modnet" else (0.229, 0.224, 0.225)
                )
                mean = np.array(model_info.get("norm_mean", default_mean), dtype=np.float32)
                std = np.array(model_info.get("norm_std", default_std), dtype=np.float32)
                arr = (arr - mean) / std
                tensor = np.transpose(arr, (2, 0, 1))[None, ...]
                input_name = session.get_inputs()[0].name
                outputs = session.run(None, {input_name: tensor})
                matte = np.squeeze(outputs[0]).astype(np.float32)
                if model_id != "modnet" and (float(matte.min()) < 0.0 or float(matte.max()) > 1.0):
                    matte = 1.0 / (1.0 + np.exp(-np.clip(matte, -30.0, 30.0)))
                matte = np.clip(matte, 0.0, 1.0)
                alpha_img = pil_image_mod.fromarray((matte * 255.0).astype(np.uint8), mode="L")
                alpha_full = alpha_img.resize((orig_w, orig_h))
                rgba_img = rgb_img.convert("RGBA")
                rgba_img.putalpha(alpha_full)
                buf = io.BytesIO()
                rgba_img.save(buf, format="PNG")
                return buf.getvalue()
        except MattingRuntimeUnavailableError:
            raise
        except Exception as exc:
            raise MattingRuntimeUnavailableError(
                f"{_FALLBACK_GUIDANCE_MSG} ({type(exc).__name__}: {exc})"
            ) from exc
        finally:
            session = None
            _trim_process_memory()

    def build_subprocess_cmd(
        self,
        image_path: Path,
        *,
        model_id: str,
        model_path: Path | None = None,
        allow_4gb_override: bool = False,
        allow_unrestricted_licenses: bool = True,
        bria_min_free_ram_gib: float | None = None,
        allowed_root: Path | None = None,
        output_path: Path | None = None,
    ) -> list[str]:
        """Build shell=False argv for isolated short-lived >150 MB matting worker subprocess."""
        cmd = [
            sys.executable,
            "-m",
            "persiancraft.workers.onnx_matting",
            "--input",
            str(image_path),
            "--cache-dir",
            str(self.cache_dir),
            "--model",
            model_id,
            "--profile",
            self.runtime_profile,
            "--in-subprocess",
        ]
        if model_path is not None:
            cmd.extend(["--model-path", str(model_path)])
        if allow_4gb_override:
            cmd.append("--allow-4gb-override")
        if allow_unrestricted_licenses:
            cmd.append("--allow-unrestricted-licenses")
        else:
            cmd.append("--no-allow-unrestricted-licenses")
        if bria_min_free_ram_gib is not None:
            cmd.extend(["--bria-min-free-ram-gib", str(bria_min_free_ram_gib)])
        if allowed_root is not None:
            cmd.extend(["--allowed-root", str(allowed_root)])
        if output_path is not None:
            cmd.extend(["--output", str(output_path)])
        return cmd

    def _compute_effective_cache_key(
        self,
        raw_bytes: bytes,
        model_info: dict[str, Any],
    ) -> tuple[str | None, Path | None, str | None, str | None]:
        """Compute cache key incorporating checkpoint fingerprint + preprocessing revision."""
        model_id = str(model_info["model_id"])
        if self._inference_fn is not None:
            return compute_matting_cache_key(raw_bytes, model_id), None, None, None
        resolved_model = self._resolve_model_weights_path(model_id)
        ckpt_fp = compute_checkpoint_fingerprint(resolved_model)
        if ckpt_fp is None:
            # Never return an image-only cache key for real inference when checkpoint identity
            # cannot be established (prevents serving a stale cutout from a different checkpoint).
            return None, resolved_model, None, None
        pp_sig = _build_preprocess_signature(model_info)
        cache_key = compute_matting_cache_key(
            raw_bytes,
            model_id,
            checkpoint_fingerprint=ckpt_fp,
            preprocess_signature=pp_sig,
        )
        return cache_key, resolved_model, ckpt_fp, pp_sig

    def _lookup_effective_cas_hit(
        self,
        raw_bytes: bytes,
        model_info: dict[str, Any],
        output_path: Path | None,
    ) -> dict[str, Any] | None:
        """Resolve checkpoint fingerprint and check CAS off the event loop."""
        cache_key, _, _, _ = self._compute_effective_cache_key(raw_bytes, model_info)
        if cache_key is None:
            return None
        return self._try_read_cas_hit(cache_key, model_info, output_path)

    def _select_auto_model_preferring_available_weights(
        self,
        *,
        allow_4gb_override: bool,
        allow_unrestricted_licenses: bool | None,
        available_ram_gib: float | None,
        bria_min_free_ram_gib: float,
        birefnet_allowed: bool = True,
    ) -> dict[str, Any]:
        """Select highest-tier auto model that passes RAM/license AND has local weights if any."""
        primary = self._select_model_checked(
            requested_model=None,
            allow_4gb_override=allow_4gb_override,
            allow_unrestricted_licenses=allow_unrestricted_licenses,
            available_ram_gib=available_ram_gib,
            bria_min_free_ram_gib=bria_min_free_ram_gib,
        )
        if primary["model_id"] == "birefnet-general-lite" and not birefnet_allowed:
            primary = self._select_model_checked(
                requested_model="modnet",
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=allow_unrestricted_licenses,
                available_ram_gib=available_ram_gib,
                bria_min_free_ram_gib=bria_min_free_ram_gib,
            )
        raw_6gb = str(self.provider.manifest.config.get("default_6gb_model") or "auto").strip()
        norm_6gb = resolve_matting_model_id(raw_6gb) if raw_6gb else "auto"
        if (
            self._inference_fn is not None
            or self.runtime_profile != "6gb_studio"
            or norm_6gb != "auto"
        ):
            return primary
        primary_weights = self._resolve_model_weights_path(str(primary["model_id"]))
        if primary_weights is not None and primary_weights.is_file():
            return primary
        for cand_id in _AUTO_MATTE_TIERS:
            if cand_id == "birefnet-general-lite" and not birefnet_allowed:
                continue
            cand_weights = self._resolve_model_weights_path(cand_id)
            if cand_weights is None or not cand_weights.is_file():
                continue
            try:
                return self._select_model_checked(
                    requested_model=cand_id,
                    allow_4gb_override=allow_4gb_override,
                    allow_unrestricted_licenses=allow_unrestricted_licenses,
                    available_ram_gib=available_ram_gib,
                    bria_min_free_ram_gib=bria_min_free_ram_gib,
                )
            except MattingValidationError:
                continue
        return primary

    def build_subprocess_env(
        self,
        *,
        model_id: str,
        resolved_model_path: Path | None = None,
    ) -> dict[str, str]:
        """Return memory-safe ORT CPU thread env vars for isolated matting subprocess."""
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA"] = "1"
        env[_IN_SUBPROCESS_ENV] = "1"
        canonical = resolve_matting_model_id(model_id)
        resolved_model = resolved_model_path
        if resolved_model is None and self._model_path_resolver is not None:
            resolved_model = self._resolve_model_weights_path(canonical)
        if resolved_model is not None and resolved_model.is_file():
            env["PERSIANCRAFT_MATTING_MODEL_PATH"] = str(resolved_model)
            env["PERSIANCRAFT_MATTING_MODEL_ID"] = canonical
            env[f"PERSIANCRAFT_MATTING_MODEL_PATH_{_model_env_key(canonical)}"] = str(
                resolved_model
            )
            env["PERSIANCRAFT_MATTING_MODELS_DIR"] = str(resolved_model.parent)
        return env

    def _run_isolated_subprocess(
        self,
        resolved_path: Path,
        *,
        raw_bytes: bytes,
        cache_key: str,
        model_info: dict[str, Any],
        allow_4gb_override: bool,
        allow_unrestricted_licenses: bool,
        bria_min_free_ram_gib: float,
        allowed_root: Path | None,
        output_path: Path | None,
        resolved_model_path: Path | None = None,
        timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        """Execute >150 MB ONNX matting in an isolated subprocess on the validated snapshot."""
        _ = allowed_root  # Parent already validated containment; child uses private staged dir.
        model_id = str(model_info["model_id"])
        resolved_model: Path | None = None
        if resolved_model_path is not None and resolved_model_path.is_file():
            resolved_model = resolved_model_path
        elif self._model_path_resolver is not None:
            cand_model = self._resolve_model_weights_path(model_id)
            if cand_model is not None and cand_model.is_file():
                resolved_model = cand_model

        stage_ext = (
            resolved_path.suffix.lower()
            if resolved_path.suffix.lower() in ALLOWED_STILL_EXTS
            else ".png"
        )
        with tempfile.TemporaryDirectory(prefix="persiancraft_matte_stage_") as stage_dir:
            stage_root = Path(stage_dir)
            staged_input = stage_root / f"input{stage_ext}"
            _atomic_write_bytes(staged_input, raw_bytes, mode=0o600)

            cmd = self.build_subprocess_cmd(
                staged_input,
                model_id=model_id,
                model_path=resolved_model,
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=allow_unrestricted_licenses,
                bria_min_free_ram_gib=bria_min_free_ram_gib,
                allowed_root=stage_root,
                output_path=output_path,
            )
            sub_env = self.build_subprocess_env(
                model_id=model_id,
                resolved_model_path=resolved_model,
            )
            exec_fn = (
                self._subprocess_runner if self._subprocess_runner is not None else subprocess.run
            )
            try:
                proc = exec_fn(  # noqa: S603
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    shell=False,
                    timeout=timeout_s,
                    env=sub_env,
                )
            except subprocess.TimeoutExpired as exc:
                raise MattingRuntimeUnavailableError(
                    f"Isolated matting subprocess timed out after {timeout_s:.0f}s for '{model_id}'"
                ) from exc

        detail = (proc.stderr or proc.stdout or "").strip()
        if proc.returncode == 2:
            raise MattingValidationError(detail or f"Matting subprocess rejected '{model_id}'")
        if proc.returncode == 3:
            raise MattingRuntimeUnavailableError(detail or _FALLBACK_GUIDANCE_MSG)
        if proc.returncode != 0:
            raise MattingRuntimeUnavailableError(
                f"Matting subprocess failed (exit {proc.returncode}) for '{model_id}': {detail}"
            )

        cached_png = self.cache_dir / f"{cache_key}.png"
        payload: dict[str, Any] | None = None
        stdout_text = (proc.stdout or "").strip()
        if stdout_text:
            try:
                parsed = json.loads(stdout_text)
                if isinstance(parsed, dict) and parsed.get("ok") is True:
                    payload = parsed
            except json.JSONDecodeError:
                payload = None

        if payload is not None:
            got_key = payload.get("cache_key")
            got_model = resolve_matting_model_id(str(payload.get("model_id", "")))
            if got_key != cache_key or got_model != model_id:
                raise MattingRuntimeUnavailableError(
                    "Matting subprocess cache_key/model mismatch: "
                    f"got ({got_key!r}, {got_model!r}), expected ({cache_key!r}, {model_id!r})"
                )
            if output_path is not None and cached_png.is_file():
                _materialize_cas_output(cached_png, output_path, mode=CAS_BLOB_MODE)
            return payload

        if cached_png.is_file():
            try:
                with cached_png.open("rb") as fh:
                    if fh.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
                        raise MattingRuntimeUnavailableError(
                            f"Matting subprocess wrote invalid PNG to '{cached_png}'"
                        )
            except OSError as exc:
                raise MattingRuntimeUnavailableError(
                    f"Matting subprocess output unreadable at '{cached_png}': {exc}"
                ) from exc
            if output_path is not None:
                _materialize_cas_output(cached_png, output_path, mode=CAS_BLOB_MODE)
            final_path = output_path if output_path is not None else cached_png
            return {
                "ok": True,
                "cache_hit": False,
                "cache_key": cache_key,
                "model_id": model_id,
                "license": model_info["license"],
                "onnx_cpu_mem_arena": False,
                "onnx_mem_pattern": False,
                "cutout_path": str(final_path),
                "bytes": int(cached_png.stat().st_size),
            }
        raise MattingRuntimeUnavailableError(
            f"Matting subprocess exited 0 but did not emit valid output for '{model_id}'"
        )

    def matte_still(
        self,
        image_path: Path,
        *,
        requested_model: str | None = None,
        allow_4gb_override: bool = False,
        allow_unrestricted_licenses: bool | None = None,
        available_ram_gib: float | None = None,
        bria_min_free_ram_gib: float | None = None,
        allowed_root: Path | None = None,
        output_path: Path | None = None,
        _prevalidated_bytes: bytes | None = None,
        _prevalidated_path: Path | None = None,
    ) -> dict[str, Any]:
        """Run still-only subject matting with RAM guards, single-read IO & os.link CAS."""
        eff_unrestricted = (
            self.allow_unrestricted_licenses
            if allow_unrestricted_licenses is None
            else bool(allow_unrestricted_licenses)
        )
        eff_min_ram = (
            self.bria_min_free_ram_gib
            if bria_min_free_ram_gib is None
            else float(bria_min_free_ram_gib)
        )
        is_auto_select = (
            requested_model is None or resolve_matting_model_id(requested_model) == "auto"
        )
        if is_auto_select:
            model_info = self._select_auto_model_preferring_available_weights(
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=eff_unrestricted,
                available_ram_gib=available_ram_gib,
                bria_min_free_ram_gib=eff_min_ram,
            )
        else:
            model_info = self._select_model_checked(
                requested_model=requested_model,
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=eff_unrestricted,
                available_ram_gib=available_ram_gib,
                bria_min_free_ram_gib=eff_min_ram,
            )
        if _prevalidated_bytes is not None:
            resolved_path = (
                _prevalidated_path if _prevalidated_path is not None else Path(image_path)
            )
            raw_bytes = _prevalidated_bytes
        else:
            resolved_path, raw_bytes = self.validate_still_input(
                image_path, allowed_root=allowed_root
            )
        validated_output = _validate_target_output_path(output_path) if output_path else None

        model_id = str(model_info["model_id"])
        cache_key, resolved_model, ckpt_fp, pp_sig = self._compute_effective_cache_key(
            raw_bytes, model_info
        )
        if cache_key is None:
            raise MattingRuntimeUnavailableError(
                f"ONNX matting checkpoint for model '{model_id}' is missing or unreadable "
                f"(resolved_model={resolved_model}). {_FALLBACK_GUIDANCE_MSG}"
            )
        cached_hit = self._try_read_cas_hit(cache_key, model_info, validated_output)
        if cached_hit is not None:
            return cached_hit

        requires_subprocess = bool(model_info.get("requires_subprocess", False))
        already_in_subprocess = (
            self._in_subprocess or os.environ.get(_IN_SUBPROCESS_ENV) == "1"
        )
        if (
            requires_subprocess
            and self._inference_fn is None
            and self._session_factory is None
            and not already_in_subprocess
        ):
            return self._run_isolated_subprocess(
                resolved_path,
                raw_bytes=raw_bytes,
                cache_key=cache_key,
                model_info=model_info,
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=eff_unrestricted,
                bria_min_free_ram_gib=eff_min_ram,
                allowed_root=allowed_root,
                output_path=validated_output,
                resolved_model_path=resolved_model,
            )

        run_info: dict[str, Any] = {
            **model_info,
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "intra_op_num_threads": 2,
            "inter_op_num_threads": 1,
        }
        if self._inference_fn is not None:
            raw_out = self._inference_fn(raw_bytes, run_info)
        else:
            raw_out = self._run_real_onnx_still_inference(
                raw_bytes, run_info, resolved_model_path=resolved_model
            )

        if not isinstance(raw_out, (bytes, bytearray)):
            raise MattingRuntimeUnavailableError("Matting inference did not return PNG bytes")
        png_bytes = bytes(raw_out)
        if len(png_bytes) <= len(_PNG_SIGNATURE) or not png_bytes.startswith(_PNG_SIGNATURE):
            raise MattingRuntimeUnavailableError(
                "Matting inference output is missing a valid PNG header signature"
            )

        cached_png = self.cache_dir / f"{cache_key}.png"
        cached_meta = self.cache_dir / f"{cache_key}.json"
        _atomic_write_bytes(cached_png, png_bytes, mode=CAS_BLOB_MODE)
        meta_payload = {
            "cache_key": cache_key,
            "model_id": model_id,
            "license": model_info["license"],
            "runtime_profile": model_info["runtime_profile"],
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "intra_op_num_threads": 2,
            "inter_op_num_threads": 1,
            "input_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "output_sha256": hashlib.sha256(png_bytes).hexdigest(),
            "output_bytes": len(png_bytes),
            "checkpoint_fingerprint": ckpt_fp,
            "preprocess_signature": pp_sig,
        }
        _atomic_write_bytes(
            cached_meta,
            json.dumps(meta_payload, ensure_ascii=False, sort_keys=True).encode("utf-8"),
            mode=0o600,
        )

        final_path = cached_png
        if validated_output is not None:
            final_path = validated_output
            _materialize_cas_output(
                cached_png, final_path, png_bytes=png_bytes, mode=CAS_BLOB_MODE
            )

        return {
            "ok": True,
            "cache_hit": False,
            "cache_key": cache_key,
            "model_id": model_id,
            "license": model_info["license"],
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
            "cutout_path": str(final_path),
            "bytes": len(png_bytes),
        }

    async def matte_still_governed(
        self,
        image_path: Path,
        *,
        governor: ResourceGovernor | None = None,
        requested_model: str | None = None,
        allow_4gb_override: bool = False,
        allow_unrestricted_licenses: bool | None = None,
        available_ram_gib: float | None = None,
        bria_min_free_ram_gib: float | None = None,
        allowed_root: Path | None = None,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        """Async governor-guarded matting: single disk read, CAS bypass, cancel-safe lock."""
        eff_ram = self.available_ram_gib if available_ram_gib is None else available_ram_gib
        eff_min_ram = (
            bria_min_free_ram_gib
            if bria_min_free_ram_gib is not None
            else (
                float(governor.settings.bria_min_free_ram_gib)
                if governor is not None and not self._bria_min_free_ram_explicit
                else self.bria_min_free_ram_gib
            )
        )

        if isinstance(requested_model, str) and requested_model.strip().lower() == "auto":
            requested_model = None
        raw_6gb_default = str(
            self.provider.manifest.config.get("default_6gb_model") or "auto"
        ).strip()
        norm_6gb_default = resolve_matting_model_id(raw_6gb_default) if raw_6gb_default else "auto"
        is_auto_select = (
            requested_model is None
            and self.runtime_profile == "6gb_studio"
            and norm_6gb_default == "auto"
        )

        # When a governor is supplied and a fixed model (explicit or named default) is selected
        # without explicit RAM, check profile/model/license validity pre-lock (so valid CAS hits
        # bypass the heavy lock) and enforce live RAM against the governor's post-eviction
        # snapshot on cache miss below.
        if governor is not None and eff_ram is None and not is_auto_select:
            pre_lock_ram: float | None = max(
                eff_min_ram, 2.5, matting_mod._detect_available_ram_gib()
            )
        else:
            pre_lock_ram = eff_ram
        if is_auto_select:
            model_info = self._select_auto_model_preferring_available_weights(
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=allow_unrestricted_licenses,
                available_ram_gib=pre_lock_ram,
                bria_min_free_ram_gib=eff_min_ram,
            )
        else:
            model_info = self._select_model_checked(
                requested_model=requested_model,
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=allow_unrestricted_licenses,
                available_ram_gib=pre_lock_ram,
                bria_min_free_ram_gib=eff_min_ram,
            )
        resolved_path, raw_bytes = self.validate_still_input(image_path, allowed_root=allowed_root)
        validated_output = _validate_target_output_path(output_path) if output_path else None

        async def _run_settled_thread(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
            thread_future = asyncio.ensure_future(asyncio.to_thread(func, *args, **kwargs))
            try:
                return await asyncio.shield(thread_future)
            except asyncio.CancelledError:
                while not thread_future.done():
                    try:
                        await asyncio.shield(thread_future)
                    except asyncio.CancelledError:
                        continue
                    except Exception:
                        break
                raise

        model_id = str(model_info["model_id"])
        cached_hit = await _run_settled_thread(
            self._lookup_effective_cas_hit, raw_bytes, model_info, validated_output
        )
        if cached_hit is not None:
            return cached_hit

        async def _run_in_worker_thread_settled(
            *,
            admitted_ram_gib: float | None,
            admitted_model: str | None = requested_model,
        ) -> dict[str, Any]:
            return await _run_settled_thread(
                self.matte_still,
                resolved_path,
                requested_model=admitted_model,
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=allow_unrestricted_licenses,
                available_ram_gib=admitted_ram_gib,
                bria_min_free_ram_gib=eff_min_ram,
                allowed_root=allowed_root,
                output_path=validated_output,
                _prevalidated_bytes=raw_bytes,
                _prevalidated_path=resolved_path,
            )

        if governor is None:
            return await _run_in_worker_thread_settled(
                admitted_ram_gib=eff_ram,
                admitted_model=model_id,
            )

        def _stage_name_for(mid: str) -> str:
            if mid == "rmbg-2.0":
                return "onnx_still_matting_rmbg"
            if mid == "birefnet-general-lite":
                return "onnx_still_matting_birefnet"
            if mid == "ben2":
                return "onnx_still_matting_ben2"
            return "onnx_still_matting"

        if not is_auto_select:
            stage_name = _stage_name_for(model_id)
            async with governor.acquire_heavy_lock(stage_name) as snapshot:
                live_ram_gib = snapshot.free_ram_gib
                effective_live_ram = (
                    min(live_ram_gib, eff_ram) if eff_ram is not None else live_ram_gib
                )
                if (
                    model_id == "birefnet-general-lite"
                    and effective_live_ram < governor.settings.birefnet_min_free_ram_gib
                ):
                    raise InsufficientResourcesError(
                        f"Stage '{stage_name}' blocked: free RAM {effective_live_ram:.2f} GiB "
                        f"< birefnet_min_free_ram_gib "
                        f"({governor.settings.birefnet_min_free_ram_gib:.2f})"
                    )
                required_ram = float(model_info.get("min_free_ram_gib", 0.0))
                if required_ram > 0.0 and effective_live_ram < required_ram:
                    raise InsufficientResourcesError(
                        f"ram_insufficient_for_{model_id}: Stage '{stage_name}' blocked: "
                        f"free RAM {effective_live_ram:.2f} GiB "
                        f"< required ({required_ram:.2f} GiB)"
                    )
                return await _run_in_worker_thread_settled(
                    admitted_ram_gib=effective_live_ram,
                    admitted_model=model_id,
                )

        # Automatic selection on 6gb_studio: acquire generic lock first (evicts warm caches),
        # select from the post-eviction snapshot, enforce governor model limits, and pass that
        # exact admitted model into matte_still so it cannot reselect a different model.
        async with governor.acquire_heavy_lock("onnx_still_matting") as snapshot:
            live_ram_gib = snapshot.free_ram_gib
            effective_live_ram = (
                min(live_ram_gib, eff_ram) if eff_ram is not None else live_ram_gib
            )
            birefnet_ok = (
                governor.can_run_birefnet(snapshot)
                and effective_live_ram >= governor.settings.birefnet_min_free_ram_gib
            )
            selected_info = self._select_auto_model_preferring_available_weights(
                allow_4gb_override=allow_4gb_override,
                allow_unrestricted_licenses=allow_unrestricted_licenses,
                available_ram_gib=effective_live_ram,
                bria_min_free_ram_gib=eff_min_ram,
                birefnet_allowed=birefnet_ok,
            )
            selected_model_id = str(selected_info["model_id"])
            post_hit = await _run_settled_thread(
                self._lookup_effective_cas_hit,
                raw_bytes,
                selected_info,
                validated_output,
            )
            if post_hit is not None:
                return post_hit
            governor._active_stage = _stage_name_for(selected_model_id)
            return await _run_in_worker_thread_settled(
                admitted_ram_gib=effective_live_ram,
                admitted_model=selected_model_id,
            )

    matte_still_async = matte_still_governed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m persiancraft.workers.onnx_matting",
        description="Isolated still-only CPU ONNX subject matting worker",
    )
    parser.add_argument("--input", required=True, help="Still portrait image path (PNG/JPEG/WebP)")
    parser.add_argument("--output", default=None, help="Optional target cutout PNG path")
    parser.add_argument(
        "--cache-dir",
        default="data/matting_cache",
        help="Deterministic CAS cache directory for RGBA PNG cutouts",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Matting model ID ('modnet', 'birefnet-general-lite', 'ben2', 'rmbg-2.0')",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional exact path to the resolved ONNX model weight file",
    )
    parser.add_argument(
        "--profile",
        default="4gb_safe",
        choices=("4gb_safe", "6gb_studio"),
        help="Runtime RAM profile (default: 4gb_safe)",
    )
    parser.add_argument(
        "--allow-4gb-override",
        action="store_true",
        help="Allow heavy >150 MB models (birefnet-general-lite, ben2, rmbg-2.0) on 4gb_safe",
    )
    parser.add_argument(
        "--allow-unrestricted-licenses",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Allow non-commercial matting models such as rmbg-2.0 "
            "(defaults to Settings().unrestricted_licenses)"
        ),
    )
    parser.add_argument(
        "--bria-min-free-ram-gib",
        type=float,
        default=None,
        help=(
            "Minimum free RAM in GiB required for rmbg-2.0 "
            "(default: Settings().bria_min_free_ram_gib)"
        ),
    )
    parser.add_argument(
        "--allowed-root",
        default=None,
        help="Optional containment root directory for the input image",
    )
    parser.add_argument(
        "--in-subprocess",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: exits 0 on success, 2 on validation/license error, 3 on missing runtime."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    os.environ.setdefault("PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA", "1")
    settings = Settings()
    bria_min_ram = (
        float(args.bria_min_free_ram_gib)
        if args.bria_min_free_ram_gib is not None
        else float(settings.bria_min_free_ram_gib)
    )
    eff_unrestricted = (
        bool(settings.unrestricted_licenses)
        if args.allow_unrestricted_licenses is None
        else bool(args.allow_unrestricted_licenses)
    )
    explicit_model_resolver: Callable[[str], Path | None] | None = None
    if args.model_path:
        raw_mp = str(args.model_path)
        mp = Path(raw_mp)
        if "\x00" in raw_mp or any(part == ".." for part in mp.parts) or mp.is_symlink():
            print(f"ERROR: Invalid --model-path: {raw_mp!r}", file=sys.stderr)
            return 2
        bound_cli_model = resolve_matting_model_id(str(args.model)) if args.model else ""
        if (
            not bound_cli_model
            or bound_cli_model == "auto"
            or bound_cli_model not in ALLOWED_MATTING_MODELS
        ):
            print(
                "ERROR: --model-path requires an explicit known --model ID (not 'auto')",
                file=sys.stderr,
            )
            return 2

        def _resolve_fixed_model(requested_mid: str) -> Path | None:
            return mp if resolve_matting_model_id(requested_mid) == bound_cli_model else None

        explicit_model_resolver = _resolve_fixed_model
    live_free_ram_gib = matting_mod._detect_available_ram_gib()
    worker = StillOnnxMattingWorker(
        cache_dir=Path(args.cache_dir),
        runtime_profile=args.profile,
        model_path_resolver=explicit_model_resolver,
        allow_unrestricted_licenses=eff_unrestricted,
        available_ram_gib=live_free_ram_gib,
        bria_min_free_ram_gib=bria_min_ram,
        _in_subprocess=True,
    )
    try:
        result = worker.matte_still(
            Path(args.input),
            requested_model=args.model,
            allow_4gb_override=bool(args.allow_4gb_override),
            allow_unrestricted_licenses=eff_unrestricted,
            available_ram_gib=live_free_ram_gib,
            bria_min_free_ram_gib=bria_min_ram,
            allowed_root=Path(args.allowed_root) if args.allowed_root else None,
            output_path=Path(args.output) if args.output else None,
        )
    except (MattingValidationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except MattingRuntimeUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
