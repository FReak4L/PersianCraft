"""Content-Addressed Video Store (assets/video_cas/) with per-key locks & atomic 0444 writes."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import shutil
import unicodedata
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from persiancraft.providers.video_gen.models import ConditioningInput, VideoGenRequest

_ALLOWED_VIDEO_EXTS: tuple[str, ...] = ("mp4", "webm", "mkv")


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


def compute_conditioning_digests(
    conditioning: Sequence[ConditioningInput],
    *,
    require_existing_files: bool = False,
) -> tuple[str, ...]:
    """Derive deterministic, role- and order-preserving digests for conditioning inputs."""
    digests: list[str] = []
    for idx, item in enumerate(conditioning):
        raw_ref = item.ref.strip()
        weight_part = "" if item.weight is None else f":w={item.weight:.4f}"
        if raw_ref.lower().startswith(("https://", "http://")):
            url_hash = hashlib.sha256(raw_ref.encode("utf-8")).hexdigest()
            digests.append(f"{idx}:{item.role}:url:{url_hash}:{item.mime_type}{weight_part}")
        else:
            candidate = Path(raw_ref)
            if candidate.is_file():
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
    inputs (role, order, and content/URL digest) into the key.
    """
    prompt_nfc = unicodedata.normalize("NFC", req.prompt.strip())
    neg_prompt_nfc = unicodedata.normalize("NFC", req.negative_prompt.strip())
    duration_s_3dp = f"{req.duration_sec:.3f}"
    effective_conditioning = (
        [str(x) for x in conditioning_sha256s]
        if conditioning_sha256s
        else list(compute_conditioning_digests(req.conditioning, require_existing_files=False))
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
        "workflow_hash": str(workflow_hash),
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

    def lookup(self, cache_key: str) -> Path | None:
        """Return cached video path only when both media file and valid `.meta.json` exist."""
        key = self._validate_key(cache_key)
        if self.read_metadata(key) is None:
            return None
        shard = self._shard_dir(key)
        for ext in _ALLOWED_VIDEO_EXTS:
            candidate = shard / f"{key}.{ext}"
            if candidate.is_file() and candidate.stat().st_size > 0:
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
        target = self.target_path(key, ext=ext)
        target.parent.mkdir(parents=True, exist_ok=True)

        existing = self.lookup(key)
        if existing is not None:
            return existing

        tmp_video = target.parent / f".{key}.{uuid.uuid4().hex}.tmp"
        meta_file = self.meta_path(key)
        tmp_meta = meta_file.parent / f".{key}.{uuid.uuid4().hex}.meta.tmp"
        try:
            shutil.copy2(src_path, tmp_video)
            os.chmod(tmp_video, 0o444)

            meta_payload: dict[str, Any] = dict(metadata or {})
            meta_payload.setdefault("cache_key", key)
            meta_payload.setdefault("ext", ext.lstrip(".").lower())
            meta_payload.setdefault("bytes", tmp_video.stat().st_size)
            meta_payload.setdefault("sha256", _sha256_file(tmp_video))

            tmp_meta.write_text(
                json.dumps(meta_payload, sort_keys=True, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.chmod(tmp_meta, 0o444)
            # Publish provenance sidecar BEFORE exposing the video file so lookup() can
            # never observe a cached clip lacking synthetic-media provenance metadata.
            os.replace(tmp_meta, meta_file)
            os.replace(tmp_video, target)
        except BaseException:
            tmp_meta.unlink(missing_ok=True)
            tmp_video.unlink(missing_ok=True)
            raise

        return target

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
