"""Content-Addressed Video Store (assets/video_cas/) with per-key locks & atomic 0444 writes."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import math
import os
import shutil
import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest

_ALLOWED_VIDEO_EXTS: tuple[str, ...] = ("mp4", "webm", "mkv")
_CAS_EXCLUDED_PROVIDER_PARAMS: frozenset[str] = frozenset({"workflow", "idempotency_key"})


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
        self._key_locks: dict[str, asyncio.Lock] = {}

    def get_key_lock(self, cache_key: str) -> asyncio.Lock:
        """Return a per-key asyncio.Lock to deduplicate concurrent in-flight renders."""
        lock = self._key_locks.get(cache_key)
        if lock is None:
            lock = asyncio.Lock()
            self._key_locks[cache_key] = lock
        return lock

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

    def lookup(self, cache_key: str) -> Path | None:
        """Return ONLY the exact media file described by valid `.meta.json`, else None."""
        key = self._validate_key(cache_key)
        meta = self.read_metadata(key)
        if meta is None:
            return None
        shard = self._shard_dir(key)
        raw_filename = meta.get("filename")
        if isinstance(raw_filename, str) and raw_filename.strip():
            fname = raw_filename.strip()
            if "/" not in fname and "\\" not in fname and ".." not in fname:
                candidate = shard / fname
                if self._candidate_matches_meta(candidate, meta):
                    return candidate
            return None
        raw_ext = str(meta.get("ext") or "").lstrip(".").lower()
        if raw_ext in _ALLOWED_VIDEO_EXTS:
            candidate = shard / f"{key}.{raw_ext}"
            if self._candidate_matches_meta(candidate, meta):
                return candidate
        return None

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
        v2_hit = self.lookup(cache_key)
        if v2_hit is not None:
            return v2_hit, "v2_hit"
        if not legacy_v1_key or legacy_v1_key == cache_key:
            return None, "miss"
        legacy_path = self.lookup(legacy_v1_key)
        if legacy_path is None:
            return None, "miss"
        legacy_meta = self.read_metadata(legacy_v1_key) or {}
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
            migrated_path = self.put_file(
                cache_key,
                legacy_path,
                ext=raw_ext,
                metadata=migrated_meta,
            )
            return migrated_path, "migrated_v1"
        return None, "legacy_v1_unverified"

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
        shard = self._shard_dir(key)
        shard.mkdir(parents=True, exist_ok=True)

        existing = self.lookup(key)
        if existing is not None:
            return existing

        tmp_video = shard / f".{key}.{uuid.uuid4().hex}.tmp"
        meta_file = self.meta_path(key)
        tmp_meta = shard / f".{key}.{uuid.uuid4().hex}.meta.tmp"
        blob_target: Path | None = None
        try:
            shutil.copy2(src_path, tmp_video)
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

    def materialize_plate(self, cache_key: str, dest_path: Path) -> Path:
        """Hardlink (or copy on EXDEV) a cached video atomically into `dest_path`."""
        cached = self.lookup(cache_key)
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
