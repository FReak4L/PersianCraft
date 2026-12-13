"""Content-Addressed Video Store (assets/video_cas/) with per-key locks & atomic 0444 writes."""

from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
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

from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest

_ALLOWED_VIDEO_EXTS: tuple[str, ...] = ("mp4", "webm", "mkv")
_SAFE_BLOB_TAG_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_CAS_EXCLUDED_PROVIDER_PARAMS: frozenset[str] = frozenset({"workflow", "idempotency_key"})
_HEX_CHARS: frozenset[str] = frozenset("0123456789abcdef")
_STALE_VIDEO_TMP_MAX_AGE_SECONDS: float = 3600.0


def extract_render_provider_params(provider_params: Mapping[str, Any]) -> dict[str, Any]:
    """Return render-affecting provider_params, excluding workflow and transport-only metadata."""
    return {
        k: v
        for k, v in provider_params.items()
        if k not in _CAS_EXCLUDED_PROVIDER_PARAMS and not k.startswith("_")
    }


def build_video_cas_input_fingerprint(req: VideoGenRequest) -> dict[str, Any]:
    """Return the v2 render-identity fields bound beyond legacy v1 Video CAS keys."""
    audio_prompt_nfc = (
        unicodedata.normalize("NFC", req.audio_prompt.strip()) if req.audio_prompt else ""
    )
    return {
        "aspect_ratio": req.aspect_ratio.strip(),
        "generate_audio": bool(req.generate_audio),
        "audio_prompt_nfc": audio_prompt_nfc,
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
    """Serialize JSON value canonically per RFC 8785 (JCS) using stdlib only.

    - Keys sorted lexicographically by UTF-16-BE code units (RFC 8785 §3.2.3).
    - Rejects non-finite floats/Decimals (`allow_nan=False`).
    - Normalizes `-0.0 -> 0` and finite integral floats -> `int`.
    """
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


MAX_CONDITIONING_HASH_BYTES: int = 25 * 1024 * 1024  # 25 MiB offline hash bound


def compute_conditioning_digests(
    conditioning: Sequence[ConditioningInput],
    *,
    allow_local_files: bool = False,
    require_existing_files: bool = False,
    max_file_bytes: int = MAX_CONDITIONING_HASH_BYTES,
) -> tuple[str, ...]:
    """Derive deterministic, role- and order-preserving digests for conditioning inputs.

    By default (`allow_local_files=False`), NEVER opens local files on disk so HTTP quote
    routes cannot be used to read or hash arbitrary server files (CWE-400). Offline render
    workers opt in via `allow_local_files=True` with an explicit byte size cap.
    """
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
            # Never touch filesystem in HTTP quote context; bind canonical ref string only.
            ref_hash = hashlib.sha256(raw_ref.encode("utf-8")).hexdigest()
            digests.append(f"{idx}:{item.role}:ref:{ref_hash}:{item.mime_type}{weight_part}")
    return tuple(digests)


def compute_video_cas_key(
    *,
    provider: str,
    model_id: str,
    req: VideoGenRequest,
    conditioning_sha256s: Sequence[str] = (),
    workflow_hash: str = "",
) -> tuple[str, int]:
    """Compute canonical SHA-256 Video CAS key and effective deterministic seed.

    Intentionally excludes narration, captions, and shot_id so script/subtitle
    re-renders achieve 0-credit CAS hits. Always binds effective conditioning
    inputs without touching the local filesystem.
    """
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


class VideoContentAddressableStore:
    """Filesystem-backed content-addressed store under assets/video_cas/."""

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
        cleaned = cache_key.strip().lower()
        if len(cleaned) != 64 or any(c not in "0123456789abcdef" for c in cleaned):
            raise ValueError("Invalid SHA-256 Video CAS key")
        return cleaned

    def _shard_dir(self, cache_key: str) -> Path:
        return self.root_dir / cache_key[:2]

    def target_path(self, cache_key: str, *, ext: str = "mp4") -> Path:
        key = self._validate_key(cache_key)
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in _ALLOWED_VIDEO_EXTS:
            raise ValueError(f"Unsupported video CAS extension: {ext!r}")
        return self._shard_dir(key) / f"{key}.{clean_ext}"

    def meta_path(self, cache_key: str) -> Path:
        key = self._validate_key(cache_key)
        return self._shard_dir(key) / f"{key}.meta.json"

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

    def _lookup_unlocked(self, cache_key: str) -> Path | None:
        """Return ONLY the exact media file described by valid `.meta.json` (caller holds lock)."""
        key = self._validate_key(cache_key)
        meta = self.read_metadata(key)
        if meta is None:
            return None
        shard = self._shard_dir(key)
        meta_file = self.meta_path(key)
        raw_filename = meta.get("filename")
        if isinstance(raw_filename, str) and raw_filename.strip():
            fname = raw_filename.strip()
            if self._blob_belongs_to_key(fname, key):
                candidate = shard / fname
                if self._candidate_matches_meta(candidate, meta):
                    with suppress(OSError):
                        os.utime(meta_file, None)
                    with suppress(OSError):
                        os.utime(candidate, None)
                    return candidate
            return None
        raw_ext = str(meta.get("ext") or "").lstrip(".").lower()
        if raw_ext in _ALLOWED_VIDEO_EXTS:
            candidate = shard / f"{key}.{raw_ext}"
            if self._candidate_matches_meta(candidate, meta):
                with suppress(OSError):
                    os.utime(meta_file, None)
                with suppress(OSError):
                    os.utime(candidate, None)
                return candidate
        return None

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
        if not path.is_file():
            return None
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return loaded if isinstance(loaded, dict) else None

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
            "audio_prompt_nfc": unicodedata.normalize("NFC", raw_audio_prompt.strip()),
            "provider_params": extract_render_provider_params(raw_params),
        }
        try:
            return _jcs_canonicalize(recorded) == _jcs_canonicalize(dict(expected_v2_inputs))
        except (TypeError, ValueError):
            return False

    def lookup_or_migrate_v1(
        self,
        cache_key: str,
        *,
        legacy_v1_key: str | None = None,
        expected_v2_inputs: Mapping[str, Any] | None = None,
    ) -> tuple[Path | None, str]:
        """Look up v2 CAS key; migrate legacy v1 entry ONLY if its render inputs are verified.

        Returns `(path, status)` where `status` is one of:
        - `"v2_hit"`: found under canonical v2 key.
        - `"migrated_v1"`: legacy v1 clip verified against `expected_v2_inputs` and promoted to v2.
        - `"legacy_v1_unverified"`: legacy v1 clip exists on disk without verifiable v2 inputs;
          NEVER silently reused so callers can require explicit invalidation/regeneration.
        - `"miss"`: no matching v2 or v1 clip exists.
        """
        key = self._validate_key(cache_key)
        with self._video_cas_lock(exclusive=False):
            v2_hit = self._lookup_in_locked_op(key)
            if v2_hit is not None:
                return v2_hit, "v2_hit"
            if not legacy_v1_key:
                return None, "miss"
            legacy_key = self._validate_key(legacy_v1_key)
            if legacy_key == key:
                return None, "miss"
            legacy_path = self._lookup_in_locked_op(legacy_key)
            if legacy_path is None:
                return None, "miss"
            legacy_meta = self.read_metadata(legacy_key) or {}
            if expected_v2_inputs is not None and self._legacy_meta_matches_v2_inputs(
                legacy_meta, expected_v2_inputs
            ):
                raw_ext = str(legacy_meta.get("ext") or legacy_path.suffix.lstrip(".") or "mp4")
                migrated_meta = {
                    **legacy_meta,
                    **dict(expected_v2_inputs),
                    "cas_key_version": 2,
                    "migrated_from_v1_key": legacy_v1_key,
                }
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
            shutil.copyfile(src_path, tmp_video)
            os.utime(tmp_video, None)
            os.chmod(tmp_video, 0o444)
            file_bytes = tmp_video.stat().st_size
            file_sha256 = _sha256_file(tmp_video)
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

            tmp_meta.write_text(
                json.dumps(meta_payload, sort_keys=True, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.chmod(tmp_meta, 0o444)
            # 2. Atomically publish `.meta.json` pointing to the exact completed blob.
            os.replace(tmp_meta, meta_file)
        except BaseException:
            tmp_meta.unlink(missing_ok=True)
            tmp_video.unlink(missing_ok=True)
            if blob_target is not None:
                blob_target.unlink(missing_ok=True)
            raise

        return blob_target

    def put_file(
        self,
        cache_key: str,
        src_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
        ext: str = "mp4",
    ) -> Path:
        """Atomically store `src_path` into CAS as read-only (0444) alongside `.meta.json`."""
        key = self._validate_key(cache_key)
        clean_ext = ext.lstrip(".").lower()
        if clean_ext not in _ALLOWED_VIDEO_EXTS:
            raise ValueError(f"Unsupported video CAS extension: {ext!r}")
        with self._video_cas_lock(exclusive=False):
            return self._put_file_unlocked(key, src_path, metadata=metadata, ext=clean_ext)

    def materialize_plate(self, cache_key: str, dest_path: Path) -> Path:
        """Hardlink (or copy on EXDEV) a cached video atomically into `dest_path`."""
        key = self._validate_key(cache_key)
        with self._video_cas_lock(exclusive=False):
            cached = self._lookup_in_locked_op(key)
            if cached is None:
                raise FileNotFoundError(f"Video CAS entry not found for key '{cache_key}'")
            dest = Path(dest_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
            try:
                try:
                    os.link(cached, tmp_dest)
                except OSError as exc:
                    if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK}:
                        raise
                    shutil.copy2(cached, tmp_dest)
                os.replace(tmp_dest, dest)
            except BaseException:
                tmp_dest.unlink(missing_ok=True)
                raise
            return dest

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
        """Return True iff `blob_name` is an owned video blob filename for `key`.

        Accepts `<key>.<ext>`, `<key>.<tag>.<ext>`, and `<key>.<sha12>.<attempt8>.<ext>`
        where `<ext>` is in `_ALLOWED_VIDEO_EXTS` and each tag matches `[A-Za-z0-9_-]+`.
        """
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

    def _evict_entry(
        self,
        shard: Path,
        key: str,
        meta_path: Path,
        blob_path: Path | None,
        *,
        expected_blob_bytes: int = 0,
    ) -> tuple[bool, int]:
        """Unlink `.meta.json` first so concurrent lookup() immediately misses, then owned blobs.

        Returns `(evicted, actually_freed_blob_bytes)`. If `.meta.json` exists and cannot be
        unlinked, stops immediately and returns `(False, 0)` without unlinking any blob.
        """
        existed = meta_path.exists()
        if existed and not self._unlink_readonly_safe(meta_path):
            return (False, 0)

        freed_bytes = 0
        handled_paths: set[Path] = set()
        if blob_path is not None and self._blob_belongs_to_key(blob_path.name, key):
            handled_paths.add(blob_path)
            if not blob_path.exists():
                freed_bytes += max(0, expected_blob_bytes)
            else:
                try:
                    blob_size = int(blob_path.stat().st_size)
                except OSError:
                    blob_size = max(0, expected_blob_bytes)
                if self._unlink_readonly_safe(blob_path):
                    freed_bytes += blob_size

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
                if not self._blob_belongs_to_key(sibling.name, key):
                    continue
                try:
                    sib_size = int(sibling.stat().st_size)
                except OSError:
                    sib_size = 0
                if self._unlink_readonly_safe(sibling):
                    freed_bytes += sib_size
                    handled_paths.add(sibling)
        except OSError:
            pass
        return (existed, freed_bytes)

    def gc_lru_ttl(
        self,
        *,
        max_age_days: int = 14,
        max_total_bytes: int | None = None,
    ) -> int:
        """Sweep expired or over-budget unreferenced Video CAS entries under lock."""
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

            entries: list[tuple[float, str, int, Path, Path, Path | None, bool]] = []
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
                shard_candidates: list[Path] = []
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

                    size_bytes = 0
                    last_used_ts = meta_mtime
                    if blob_path is not None:
                        try:
                            blob_stat = blob_path.stat()
                            size_bytes = int(blob_stat.st_size)
                            last_used_ts = max(meta_mtime, blob_stat.st_mtime)
                            referenced_blob_paths.add(blob_path)
                        except OSError:
                            blob_path = None

                    entries.append(
                        (last_used_ts, key, size_bytes, shard, child, blob_path, key in active_keys)
                    )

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

            surviving: list[tuple[float, str, int, Path, Path, Path | None, bool]] = []
            for entry in entries:
                last_used_ts, key, size_b, shard, meta_path, blob_path, is_active = entry
                if not is_active and last_used_ts < cutoff_ts:
                    evicted_ok, freed_b = self._evict_entry(
                        shard,
                        key,
                        meta_path,
                        blob_path,
                        expected_blob_bytes=size_b,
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
                                shard,
                                meta_path,
                                None if remaining_b == 0 else blob_path,
                                is_active,
                            )
                        )
                else:
                    surviving.append(entry)

            if max_total_bytes is not None:
                live_orphans = [item for item in retained_orphans if item[3].exists()]
                total_bytes = (
                    protected_bytes
                    + sum(e[2] for e in surviving)
                    + sum(o[2] for o in live_orphans)
                )
                if total_bytes > max_total_bytes:
                    lru_candidates: list[tuple[float, str, str, Any]] = [
                        (e[0], e[1], "entry", e) for e in surviving if not e[6]
                    ]
                    lru_candidates.extend((o[0], o[1], "orphan", o) for o in live_orphans)
                    lru_candidates.sort(key=lambda item: (item[0], item[1]))
                    for _ts, _sort_key, kind, payload in lru_candidates:
                        if total_bytes <= max_total_bytes:
                            break
                        if kind == "entry":
                            _e_ts, key, size_b, shard, meta_path, blob_path, _act = payload
                            evicted_ok, freed_b = self._evict_entry(
                                shard,
                                key,
                                meta_path,
                                blob_path,
                                expected_blob_bytes=size_b,
                            )
                            if evicted_ok:
                                evicted += 1
                            total_bytes = max(0, total_bytes - freed_b)
                        else:
                            _o_ts, _o_name, o_size, orphan_path = payload
                            if not orphan_path.exists():
                                continue
                            if self._unlink_readonly_safe(orphan_path):
                                evicted += 1
                                total_bytes = max(0, total_bytes - o_size)

            return evicted
