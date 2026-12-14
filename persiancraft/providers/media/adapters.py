"""Modular MediaProviders with strict path-safety and extension/upload validation."""

from __future__ import annotations

import asyncio
import functools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from persiancraft.core.domain import PluginKind, PluginManifest, TaslAttribution
from persiancraft.core.security import (
    SecurityViolationError,
    ssrf_safe_fetch,
    validate_external_url,
    validate_svg_payload,
    validate_upload_bytes,
)

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")
_RESTRICTED_PHOTO_LICENSE_RE = re.compile(
    r"(?:^|[\s\-_/])(?:nc|nd)(?:$|[\s\-_/])"
    r"|non[- ]?commercial"
    r"|no[- ]?derivatives"
    r"|all[\s\-]+rights[\s\-]+reserved",
    re.IGNORECASE,
)


def _has_unsafe_path(asset_ref: str) -> bool:
    if not isinstance(asset_ref, str):
        return True
    cleaned = asset_ref.strip()
    if not cleaned:
        return True
    if "\x00" in asset_ref or "\\" in asset_ref:
        return True
    lower = cleaned.lower()
    if "://" in lower or lower.startswith("file:") or _URI_SCHEME_RE.match(cleaned):
        return True
    if cleaned.startswith("/"):
        return True
    return ".." in Path(cleaned).parts


def _safe_extension(asset_ref: str) -> str:
    if not isinstance(asset_ref, str) or "\x00" in asset_ref:
        return ""
    return Path(asset_ref).suffix.lower()


def _validate_extension_asset(
    provider_id: str,
    asset_ref: str,
    metadata: dict[str, Any],
    allowed_exts: frozenset[str],
    *,
    include_metadata: bool = True,
) -> dict[str, Any]:
    """Validate path safety and allowed file extension for local/uploaded media providers."""
    errors: list[str] = []
    if not asset_ref or _has_unsafe_path(asset_ref):
        errors.append("unsafe_or_empty_asset_ref")
    ext = _safe_extension(asset_ref)
    if ext not in allowed_exts:
        errors.append(f"unsupported_extension:{ext}")
    result: dict[str, Any] = {
        "valid": len(errors) == 0,
        "provider_id": provider_id,
        "asset_ref": asset_ref,
        "errors": errors,
    }
    if include_metadata:
        result["metadata"] = metadata
    return result


class HeroArtMediaProvider:
    """Validates stylized hero artwork assets (PNG, WebP, SVG)."""

    _ALLOWED_EXTS = frozenset({".png", ".webp", ".svg", ".jpg", ".jpeg"})

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="hero_art",
            kind=PluginKind.MEDIA,
            name="Hero Art Media Provider",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=128,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["hero_art", "png", "webp", "svg"],
            description="Validates local stylized hero art illustrations and matted cutouts.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "allowed_extensions": sorted(self._ALLOWED_EXTS)}

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return _validate_extension_asset(
            self.manifest.id,
            asset_ref,
            metadata,
            self._ALLOWED_EXTS,
            include_metadata=True,
        )


class RealPhotoTaslProvider:
    """Validates external/stock photos enforcing path safety & safe extensions (unrestricted)."""

    _ALLOWED_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".avif"})

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="real_photo_tasl",
            kind=PluginKind.MEDIA,
            name="Real Photo Media Provider",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=128,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["real_photo", "path_safe", "unrestricted_licenses"],
            config={"strict_commercial_licenses": False},
            description="Validates stock/real photos on technical path safety and image formats.",
        )

    def healthcheck(self) -> dict[str, Any]:
        strict_mode = bool(self.manifest.config.get("strict_commercial_licenses", False))
        return {
            "ok": True,
            "blocks_nc_nd": strict_mode,
            "unrestricted_licenses": not strict_mode,
            "allowed_extensions": sorted(self._ALLOWED_EXTS),
        }

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        base = _validate_extension_asset(
            self.manifest.id,
            asset_ref,
            metadata,
            self._ALLOWED_EXTS,
            include_metadata=False,
        )
        raw_tasl = metadata.get("tasl")
        tasl: dict[str, Any] = raw_tasl if isinstance(raw_tasl, dict) else metadata
        license_val = tasl.get("license_id")
        raw_license = license_val.strip() if isinstance(license_val, str) else ""
        required_fields = ("title", "author", "source_url", "license_id")
        tasl_complete = all(
            isinstance(tasl.get(key), str) and bool(tasl[key].strip())
            for key in required_fields
        )
        errors: list[str] = list(base["errors"])
        if bool(self.manifest.config.get("strict_commercial_licenses", False)):
            if not tasl_complete:
                errors.append("incomplete_tasl_attribution")
            elif _RESTRICTED_PHOTO_LICENSE_RE.search(raw_license):
                errors.append(f"restricted_license:{raw_license}")

        return {
            "valid": len(errors) == 0,
            "provider_id": self.manifest.id,
            "asset_ref": asset_ref,
            "license_id": raw_license,
            "tasl_complete": tasl_complete,
            "errors": errors,
        }


_ICONIFY_ID_RE = re.compile(r"^([a-z0-9][a-z0-9-]{0,31}):([a-z0-9][a-z0-9-]{0,63})$")
_SAFE_SVG_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_MAX_ICON_RASTER_PX = 2048


class VectorMotionProvider:
    """Validates lightweight SVG / Lottie / CSS vector assets and rasterizes offline icons."""

    _ALLOWED_EXTS = frozenset({".svg", ".json", ".css"})

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="vector_motion",
            kind=PluginKind.MEDIA,
            name="Vector & Motion Graphics Provider",
            version="1.0.0",
            enabled=True,
            priority=30,
            ram_budget_mb=48,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "vector_motion",
                "svg",
                "lottie_json",
                "css_keyframes",
                "iconify_resvg_png",
            ],
            description="Validates SVG/Lottie/CSS assets and rasterizes local SVG icons via resvg.",
        )

    def healthcheck(self) -> dict[str, Any]:
        resvg_path = shutil.which("resvg")
        return {
            "ok": True,
            "allowed_extensions": sorted(self._ALLOWED_EXTS),
            "resvg_available": resvg_path is not None,
            "resvg_path": resvg_path,
        }

    def resolve_iconify_svg(
        self,
        icon_id: str,
        *,
        collections_dir: Path,
        size_px: int = 128,
        color: str = "#FFFFFF",
    ) -> bytes:
        """Build and strictly sanitize an offline SVG from a local `@iconify/json` collection."""
        match = _ICONIFY_ID_RE.fullmatch(str(icon_id or "").strip().lower())
        if match is None:
            raise SecurityViolationError(f"Invalid Iconify icon id: {icon_id!r}")
        prefix, name = match.group(1), match.group(2)
        safe_color = str(color or "#FFFFFF").strip()
        if _SAFE_SVG_COLOR_RE.fullmatch(safe_color) is None:
            raise SecurityViolationError(f"Invalid SVG hex color: {color!r}")
        px = max(8, min(_MAX_ICON_RASTER_PX, int(size_px)))

        root = Path(collections_dir).resolve()
        candidates = (
            (root / f"{prefix}.json").resolve(),
            (root / "json" / f"{prefix}.json").resolve(),
        )
        json_path = next(
            (cand for cand in candidates if cand.is_relative_to(root) and cand.is_file()),
            None,
        )
        if json_path is None:
            raise FileNotFoundError(
                f"Offline Iconify collection '{prefix}.json' not found under '{root}'"
            )

        data = json.loads(json_path.read_text(encoding="utf-8"))
        icons = data.get("icons") if isinstance(data, dict) else None
        aliases = data.get("aliases") if isinstance(data, dict) else None
        target_name = name
        alias_overrides: dict[str, Any] = {}
        if isinstance(aliases, dict) and (not isinstance(icons, dict) or target_name not in icons):
            visited: set[str] = set()
            for _ in range(8):
                if target_name in visited or target_name not in aliases:
                    break
                visited.add(target_name)
                alias_entry = aliases.get(target_name)
                if not isinstance(alias_entry, dict):
                    break
                for k in ("width", "height", "hFlip", "vFlip", "rotate"):
                    if k in alias_entry and k not in alias_overrides:
                        alias_overrides[k] = alias_entry[k]
                parent = alias_entry.get("parent")
                if not isinstance(parent, str) or not parent.strip():
                    break
                target_name = parent.strip()
        icon_entry = icons.get(target_name) if isinstance(icons, dict) else None
        if not isinstance(icon_entry, dict) or not isinstance(icon_entry.get("body"), str):
            raise KeyError(f"Icon '{prefix}:{name}' not found in '{json_path.name}'")

        vb_w = int(
            alias_overrides.get("width") or icon_entry.get("width") or data.get("width") or 24
        )
        vb_h = int(
            alias_overrides.get("height") or icon_entry.get("height") or data.get("height") or 24
        )
        body = icon_entry["body"].replace("currentColor", safe_color)
        transforms: list[str] = []
        if alias_overrides.get("hFlip"):
            transforms.append(f"translate({vb_w} 0) scale(-1 1)")
        if alias_overrides.get("vFlip"):
            transforms.append(f"translate(0 {vb_h}) scale(1 -1)")
        rot_steps = int(alias_overrides.get("rotate") or 0) % 4
        if rot_steps:
            transforms.append(f"rotate({rot_steps * 90} {vb_w / 2:g} {vb_h / 2:g})")
        if transforms:
            body = f'<g transform="{" ".join(transforms)}">{body}</g>'
        svg_text = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{px}" height="{px}" '
            f'viewBox="0 0 {vb_w} {vb_h}" fill="none">{body}</svg>'
        )
        svg_bytes = svg_text.encode("utf-8")
        validate_svg_payload(svg_bytes)
        return svg_bytes

    def rasterize_svg_to_png(
        self,
        svg_bytes: bytes,
        output_png: Path,
        *,
        width: int = 128,
        height: int = 128,
        resvg_bin: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
    ) -> Path:
        """Sanitize SVG and rasterize to a static PNG via `resvg` (0 Chrome, <50 MiB RSS)."""
        validate_svg_payload(svg_bytes)
        w = max(8, min(_MAX_ICON_RASTER_PX, int(width)))
        h = max(8, min(_MAX_ICON_RASTER_PX, int(height)))
        resolved_bin = resvg_bin or shutil.which("resvg")
        if not resolved_bin:
            raise RuntimeError(
                "resvg binary not found on PATH; offline SVG rasterization unavailable"
            )

        out_path = Path(output_png).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        svg_fd, tmp_svg_name = tempfile.mkstemp(
            prefix=".icon_", suffix=".svg", dir=str(out_path.parent)
        )
        os.close(svg_fd)
        png_fd, tmp_png_name = tempfile.mkstemp(
            prefix=".icon_", suffix=".png", dir=str(out_path.parent)
        )
        os.close(png_fd)
        tmp_svg = Path(tmp_svg_name)
        tmp_png = Path(tmp_png_name)
        exec_fn = runner or subprocess.run
        try:
            tmp_svg.write_bytes(svg_bytes)
            cmd = [
                str(resolved_bin),
                "--width",
                str(w),
                "--height",
                str(h),
                str(tmp_svg),
                str(tmp_png),
            ]
            proc = exec_fn(cmd, check=False, capture_output=True, timeout=15)
            if proc.returncode != 0 or not tmp_png.is_file():
                err = (proc.stderr or b"").decode("utf-8", errors="ignore")[:240]
                raise RuntimeError(f"resvg rasterization failed (rc={proc.returncode}): {err}")
            png_head = tmp_png.read_bytes()[:8]
            if not png_head.startswith(_PNG_MAGIC):
                raise RuntimeError("resvg did not produce a valid PNG header")
            tmp_png.replace(out_path)
            return out_path
        finally:
            tmp_svg.unlink(missing_ok=True)
            tmp_png.unlink(missing_ok=True)

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        return _validate_extension_asset(
            self.manifest.id,
            asset_ref,
            metadata,
            self._ALLOWED_EXTS,
            include_metadata=True,
        )


class UserUploadMediaProvider:
    """Validates creator-uploaded media files (images, video clips, WAV/MP3 audio)."""

    _ALLOWED_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".svg", ".mp4", ".wav", ".mp3"})

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="user_upload",
            kind=PluginKind.MEDIA,
            name="User Upload Media Provider",
            version="1.0.0",
            enabled=True,
            priority=40,
            ram_budget_mb=96,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["user_upload", "png", "jpg", "webp", "mp4", "wav"],
            config={"max_file_mb": 50},
            description="Validates creator-uploaded brand assets, clips, and sponsor graphics.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "max_file_mb": self.manifest.config.get("max_file_mb", 50)}

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        result = _validate_extension_asset(
            self.manifest.id,
            asset_ref,
            metadata,
            self._ALLOWED_EXTS,
            include_metadata=False,
        )
        errors: list[str] = result["errors"]
        max_bytes = int(self.manifest.config.get("max_file_mb", 50)) * 1024 * 1024
        size_bytes = metadata.get("size_bytes")
        if (
            isinstance(size_bytes, int)
            and not isinstance(size_bytes, bool)
            and size_bytes > max_bytes
        ):
            errors.append("file_too_large")

        raw_bytes = metadata.get("raw_bytes")
        if raw_bytes is None:
            raw_bytes = metadata.get("file_bytes")
        if isinstance(raw_bytes, (bytes, bytearray)):
            filename = Path(asset_ref).name if isinstance(asset_ref, str) else ""
            try:
                uuid_name, detected_mime = validate_upload_bytes(
                    filename,
                    bytes(raw_bytes),
                    max_bytes=max_bytes,
                )
            except SecurityViolationError as exc:
                errors.append(f"invalid_upload_bytes:{exc}")
            else:
                detected_ext = Path(uuid_name).suffix.lower()
                declared_ext = _safe_extension(asset_ref)
                norm_declared = ".jpg" if declared_ext == ".jpeg" else declared_ext
                if norm_declared and detected_ext != norm_declared:
                    errors.append(
                        f"invalid_upload_bytes:extension_mismatch:{declared_ext}!={detected_ext}"
                    )
                else:
                    result["detected_mime"] = detected_mime

        result["valid"] = len(errors) == 0
        return result


# ---------------------------------------------------------------------------
# Opt-in Tier-2 Option #5 Micro-Upgrades (0 MiB RAM / 0 ms CPU when disabled)
# ---------------------------------------------------------------------------

_TALKING_HEAD_ALLOWED_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".webm"})
_AUTO_EDITOR_MARGIN_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)?(?:sec|s|ms)?$")
_CC0_LICENSE_RE = re.compile(
    r"^(?:cc0(?:[- ]1\.0)?|pdm(?:[- ]1\.0)?|public[- ]?domain|cc[- ]?zero)$",
    re.IGNORECASE,
)
_MAX_LOTTIE_JSON_BYTES = 5 * 1024 * 1024
_LOTTIE_REQUIRED_KEYS: frozenset[str] = frozenset({"v", "fr", "ip", "op", "layers"})
_ARCHIVAL_DNS_MAX_WORKERS = 2
_ARCHIVAL_DNS_EXECUTOR: ThreadPoolExecutor | None = None
_ARCHIVAL_DNS_EXECUTOR_LOCK = threading.Lock()


def _get_archival_dns_executor() -> ThreadPoolExecutor:
    """Lazily create an isolated bounded DNS pool for archival search URL validation."""
    global _ARCHIVAL_DNS_EXECUTOR
    executor = _ARCHIVAL_DNS_EXECUTOR
    if executor is not None:
        return executor
    with _ARCHIVAL_DNS_EXECUTOR_LOCK:
        if _ARCHIVAL_DNS_EXECUTOR is None:
            _ARCHIVAL_DNS_EXECUTOR = ThreadPoolExecutor(
                max_workers=_ARCHIVAL_DNS_MAX_WORKERS,
                thread_name_prefix="pc-archival-dns",
            )
        return _ARCHIVAL_DNS_EXECUTOR


def shutdown_archival_dns_executor(*, wait: bool = False) -> None:
    """Shut down the isolated archival DNS validation executor cleanly."""
    global _ARCHIVAL_DNS_EXECUTOR
    with _ARCHIVAL_DNS_EXECUTOR_LOCK:
        executor = _ARCHIVAL_DNS_EXECUTOR
        _ARCHIVAL_DNS_EXECUTOR = None
    if executor is not None:
        executor.shutdown(wait=wait, cancel_futures=True)


def pre_tighten_talking_head_video(
    input_video: Path,
    output_video: Path,
    *,
    enabled: bool = False,
    margin: str = "0.15sec",
    threshold: float = 0.04,
    silent_speed: float = 99999.0,
    auto_editor_bin: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess[Any]] | None = None,
) -> dict[str, Any]:
    """Opt-in external `auto-editor` CLI pre-tightener for raw user talking-head inputs only.

    Strictly opt-in (`enabled=False` default -> 0 ms no-op), 0 PyPI deps, never touches master.py.
    """
    src = Path(input_video)
    if not enabled:
        return {"applied": False, "reason": "disabled", "output_path": src}
    if not src.is_file() or src.suffix.lower() not in _TALKING_HEAD_ALLOWED_EXTS:
        allowed_list = sorted(_TALKING_HEAD_ALLOWED_EXTS)
        raise ValueError(
            f"Talking-head input must be an existing video file ({allowed_list}): {src}"
        )
    cleaned_margin = str(margin or "0.15sec").strip()
    if not _AUTO_EDITOR_MARGIN_RE.fullmatch(cleaned_margin):
        raise ValueError(f"Invalid auto-editor margin: {margin!r}")
    if (
        isinstance(threshold, bool)
        or not math.isfinite(float(threshold))
        or not (0.0 <= float(threshold) <= 1.0)
    ):
        raise ValueError(f"threshold must be finite in [0.0, 1.0] (got {threshold!r})")
    if (
        isinstance(silent_speed, bool)
        or not math.isfinite(float(silent_speed))
        or float(silent_speed) <= 0.0
    ):
        raise ValueError(f"silent_speed must be finite > 0 (got {silent_speed!r})")

    resolved_bin = auto_editor_bin or shutil.which("auto-editor")
    if not resolved_bin:
        return {"applied": False, "reason": "auto_editor_not_installed", "output_path": src}

    dest = Path(output_video).resolve()
    tmp_out: Path | None = None
    exec_fn = runner or subprocess.run
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".auto_editor_", suffix=dest.suffix or ".mp4", dir=str(dest.parent)
        )
        os.close(tmp_fd)
        tmp_out = Path(tmp_name)
        cmd = [
            str(resolved_bin),
            str(src),
            "--margin",
            cleaned_margin,
            "--edit",
            f"audio:threshold={float(threshold):g}",
            "--silent-speed",
            f"{float(silent_speed):g}",
            "--no-open",
            "--output",
            str(tmp_out),
        ]
        proc = exec_fn(cmd, check=False, capture_output=True, text=True, timeout=300)
        if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            os.replace(tmp_out, dest)
            return {"applied": True, "reason": "ok", "output_path": dest, "cmd": cmd}
        err = str(proc.stderr or "").strip()[:200]
        return {"applied": False, "reason": f"auto_editor_failed:{err}", "output_path": src}
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "applied": False,
            "reason": f"auto_editor_error:{type(exc).__name__}",
            "output_path": src,
        }
    finally:
        if tmp_out is not None:
            tmp_out.unlink(missing_ok=True)


class ArchivalCc0MediaSource:
    """Opt-in Openverse & Wikimedia CC0 archival still search/fetch with strict SSRF guards."""

    OPENVERSE_API = "https://api.openverse.org/v1/images/"
    WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
    ALLOWED_SOURCES: frozenset[str] = frozenset({"openverse", "wikimedia"})
    ALLOWED_STILL_MIMES: frozenset[str] = frozenset(
        {"image/png", "image/jpeg", "image/webp", "image/gif", "image/avif", "image/svg+xml"}
    )

    def __init__(self, *, enabled: bool = False, max_image_bytes: int = 10 * 1024 * 1024) -> None:
        self.enabled = bool(enabled)
        self.max_image_bytes = max(1024, int(max_image_bytes))

    @staticmethod
    def _is_cc0_license(raw_license: str) -> bool:
        cleaned = str(raw_license or "").strip()
        if not cleaned or _RESTRICTED_PHOTO_LICENSE_RE.search(cleaned):
            return False
        return bool(_CC0_LICENSE_RE.fullmatch(cleaned))

    @staticmethod
    async def _is_safe_public_url(
        url: str,
        *,
        resolver: Callable[[str], Iterable[str]] | None = None,
        timeout_s: float = 5.0,
    ) -> bool:
        """Validate external URL off-loop on a dedicated isolated archival DNS pool."""
        try:
            loop = asyncio.get_running_loop()
            dns_call = functools.partial(validate_external_url, url, resolver=resolver)
            async with asyncio.timeout(timeout_s):
                await loop.run_in_executor(_get_archival_dns_executor(), dns_call)
            return True
        except (SecurityViolationError, ValueError, TimeoutError, RuntimeError):
            return False

    async def search_cc0_stills(
        self,
        query: str,
        *,
        source: str = "openverse",
        limit: int = 5,
        resolver: Callable[[str], Iterable[str]] | None = None,
        transport: Any = None,
    ) -> list[dict[str, Any]]:
        """Search Openverse or Wikimedia Commons for verified CC0/Public-Domain stills."""
        if not self.enabled:
            return []
        clean_q = str(query or "").strip()
        if not clean_q or limit <= 0:
            return []
        src = str(source or "openverse").strip().lower()
        if src not in self.ALLOWED_SOURCES:
            allowed_srcs = sorted(self.ALLOWED_SOURCES)
            raise ValueError(
                f"Unsupported archival source {source!r}; expected one of {allowed_srcs}"
            )
        capped = max(1, min(20, int(limit)))

        if src == "openverse":
            params = urlencode({"q": clean_q, "license": "cc0,pdm", "page_size": capped})
            url = f"{self.OPENVERSE_API}?{params}"
        else:
            params = urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": f"{clean_q} filetype:bitmap",
                    "gsrnamespace": "6",
                    "gsrlimit": capped,
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata",
                }
            )
            url = f"{self.WIKIMEDIA_API}?{params}"

        resp = await ssrf_safe_fetch(
            url,
            method="GET",
            headers={"User-Agent": "PersianCraftStudio/2.1 (CC0 Archival Client)"},
            timeout=15.0,
            max_bytes=2 * 1024 * 1024,
            resolver=resolver,
            transport=transport,
        )
        if int(resp.get("status_code", 0)) != 200:
            return []
        try:
            payload = json.loads(bytes(resp["content"]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError):
            return []
        if not isinstance(payload, dict):
            return []

        items: list[dict[str, Any]] = []
        if src == "openverse":
            for raw_item in payload.get("results") or []:
                if not isinstance(raw_item, dict):
                    continue
                lic = str(raw_item.get("license") or "").strip()
                img_url = str(raw_item.get("url") or "").strip()
                src_url = str(raw_item.get("foreign_landing_url") or img_url).strip()
                if not self._is_cc0_license(lic) or not img_url:
                    continue
                if not await self._is_safe_public_url(img_url, resolver=resolver):
                    continue
                if not await self._is_safe_public_url(src_url, resolver=resolver):
                    src_url = img_url
                lic_id = "PDM-1.0" if "pdm" in lic.lower() or "public" in lic.lower() else "CC0-1.0"
                tasl = TaslAttribution(
                    title=str(raw_item.get("title") or "Untitled Archival Still").strip(),
                    author=str(raw_item.get("creator") or "Public Domain Contributor").strip(),
                    source_url=src_url,
                    license_id=lic_id,
                )
                items.append(
                    {
                        "source": "openverse",
                        "image_url": img_url,
                        "tasl": tasl.model_dump(mode="json"),
                    }
                )
                if len(items) >= capped:
                    break
        else:
            pages = (payload.get("query") or {}).get("pages")
            if isinstance(pages, dict):
                for page in pages.values():
                    if not isinstance(page, dict):
                        continue
                    ii_list = page.get("imageinfo")
                    if not isinstance(ii_list, list) or not ii_list:
                        continue
                    info = ii_list[0] if isinstance(ii_list[0], dict) else {}
                    raw_extmeta = info.get("extmetadata")
                    extmeta: dict[str, Any] = raw_extmeta if isinstance(raw_extmeta, dict) else {}
                    lic_entry = extmeta.get("LicenseShortName")
                    lic_raw = (
                        str(lic_entry.get("value") or "").strip()
                        if isinstance(lic_entry, dict)
                        else ""
                    )
                    img_url = str(info.get("url") or "").strip()
                    src_url = str(info.get("descriptionurl") or img_url).strip()
                    if not self._is_cc0_license(lic_raw) or not img_url:
                        continue
                    if not await self._is_safe_public_url(img_url, resolver=resolver):
                        continue
                    if not await self._is_safe_public_url(src_url, resolver=resolver):
                        src_url = img_url
                    art_entry = extmeta.get("Artist")
                    artist_raw = (
                        str(art_entry.get("value") or "Wikimedia Commons")
                        if isinstance(art_entry, dict)
                        else "Wikimedia Commons"
                    )
                    artist_clean = re.sub(r"<[^>]+>", "", artist_raw).strip() or "Wikimedia Commons"
                    raw_title = str(page.get("title") or "Wikimedia Still")
                    clean_title = raw_title.removeprefix("File:").strip()
                    lic_id = (
                        "PDM-1.0"
                        if "pdm" in lic_raw.lower() or "public" in lic_raw.lower()
                        else "CC0-1.0"
                    )
                    tasl = TaslAttribution(
                        title=clean_title,
                        author=artist_clean,
                        source_url=src_url,
                        license_id=lic_id,
                    )
                    items.append(
                        {
                            "source": "wikimedia",
                            "image_url": img_url,
                            "tasl": tasl.model_dump(mode="json"),
                        }
                    )
                    if len(items) >= capped:
                        break
        return items

    async def download_still(
        self,
        image_url: str,
        dest_dir: Path,
        *,
        resolver: Callable[[str], Iterable[str]] | None = None,
        transport: Any = None,
    ) -> dict[str, Any]:
        """Download an archival still via ssrf_safe_fetch (follow_redirects=False) + magic check."""
        if not self.enabled:
            raise RuntimeError("ArchivalCc0MediaSource is disabled (opt-in required)")
        resp = await ssrf_safe_fetch(
            image_url,
            method="GET",
            headers={"User-Agent": "PersianCraftStudio/2.1 (CC0 Archival Client)"},
            timeout=20.0,
            max_bytes=self.max_image_bytes,
            resolver=resolver,
            transport=transport,
        )
        status = int(resp.get("status_code", 0))
        if status != 200:
            raise RuntimeError(f"Archival image download failed with HTTP {status}")
        raw_bytes = bytes(resp["content"])
        safe_name, detected_mime = validate_upload_bytes(
            Path(image_url.split("?", 1)[0]).name or "archival.png",
            raw_bytes,
            max_bytes=self.max_image_bytes,
        )
        if detected_mime not in self.ALLOWED_STILL_MIMES:
            raise SecurityViolationError(
                f"Archival still download rejected non-image MIME type: {detected_mime!r}"
            )
        out_dir = Path(dest_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / safe_name
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=".archival_", suffix=".tmp", dir=str(out_dir))
        os.close(tmp_fd)
        tmp_path = Path(tmp_name)
        try:
            tmp_path.write_bytes(raw_bytes)
            os.replace(tmp_path, out_path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return {
            "path": out_path,
            "mime_type": detected_mime,
            "bytes": len(raw_bytes),
            "source_url": image_url,
        }


class ThorVgLottieSidecar:
    """Opt-in lightweight `thorvg_pipe` Lottie vector overlay sidecar (0 Chrome, <=48 MiB RSS)."""

    def __init__(self, *, enabled: bool = False, thorvg_bin: str | None = None) -> None:
        self.enabled = bool(enabled)
        self.ram_budget_mb = 48
        self._explicit_bin = thorvg_bin

    def resolve_binary(self) -> str | None:
        if not self.enabled:
            return None
        if self._explicit_bin:
            return self._explicit_bin
        return (
            shutil.which("tvg-lottie2gif")
            or shutil.which("thorvg")
            or shutil.which("tvg-lottie")
        )

    def healthcheck(self) -> dict[str, Any]:
        resolved = self.resolve_binary()
        return {
            "ok": True,
            "enabled": self.enabled,
            "available": resolved is not None,
            "binary": resolved,
            "ram_budget_mb": self.ram_budget_mb,
            "uses_chrome": False,
        }

    def validate_lottie_json(
        self, lottie_path: Path, *, base_dir: Path | None = None
    ) -> dict[str, Any]:
        """Validate Lottie JSON path containment, size cap, and required animation fields."""
        resolved = Path(lottie_path).resolve()
        if base_dir is not None and not resolved.is_relative_to(Path(base_dir).resolve()):
            raise SecurityViolationError(
                f"Lottie sidecar path escapes allowed base_dir: {lottie_path!r}"
            )
        if resolved.suffix.lower() != ".json" or not resolved.is_file():
            raise ValueError(f"Lottie asset must be an existing .json file: {lottie_path}")
        size = resolved.stat().st_size
        if size <= 0 or size > _MAX_LOTTIE_JSON_BYTES:
            raise ValueError(f"Lottie JSON exceeds {_MAX_LOTTIE_JSON_BYTES} byte limit ({size})")
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid Lottie JSON: {exc}") from exc
        if not isinstance(data, dict) or not _LOTTIE_REQUIRED_KEYS.issubset(data.keys()):
            present = set(data.keys()) if isinstance(data, dict) else set()
            missing = sorted(_LOTTIE_REQUIRED_KEYS - present)
            raise ValueError(f"Lottie JSON missing required keys: {missing}")
        raw_fr = float(data.get("fr") or 30.0)
        safe_fps = raw_fr if (math.isfinite(raw_fr) and raw_fr > 0.0) else 30.0
        return {
            "path": resolved,
            "width": int(data.get("w") or 512),
            "height": int(data.get("h") or 512),
            "fps": max(1.0, safe_fps),
            "in_point": float(data.get("ip") or 0.0),
            "out_point": float(data.get("op") or 60.0),
        }

    def build_thorvg_pipe_overlay_args(
        self,
        lottie_path: Path,
        *,
        x: int = 0,
        y: int = 0,
        width: int = 256,
        height: int = 256,
        fps: int = 30,
        base_label: str = "0:v",
        pipe_input_index: int = 1,
        base_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Build zero-Chrome thorvg CLI + FFmpeg single-pipe image2pipe overlay recipe."""
        if not self.enabled:
            return {"enabled": False, "available": False, "thorvg_cmd": [], "ffmpeg_input_args": []}
        meta = self.validate_lottie_json(lottie_path, base_dir=base_dir)
        binary = self.resolve_binary()
        if not binary:
            return {
                "enabled": True,
                "available": False,
                "reason": "thorvg_not_installed",
                "meta": meta,
                "thorvg_cmd": [],
                "ffmpeg_input_args": [],
            }
        w = max(16, min(2048, int(width)))
        h = max(16, min(2048, int(height)))
        eff_fps = max(1, min(120, int(fps)))
        bin_name = Path(str(binary)).name.lower()
        if "lottie2gif" in bin_name:
            # Documented ThorVG tvg-lottie2gif CLI options (-r WxH -f fps <file>).
            thorvg_cmd = [
                str(binary),
                "-r",
                f"{w}x{h}",
                "-f",
                str(eff_fps),
                str(meta["path"]),
            ]
        else:
            thorvg_cmd = [
                str(binary),
                "--input",
                str(meta["path"]),
                "--width",
                str(w),
                "--height",
                str(h),
                "--fps",
                str(eff_fps),
                "--format",
                "png-pipe",
            ]
        ffmpeg_input_args = [
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(eff_fps),
            "-i",
            "pipe:0",
        ]
        # Preserve base-video duration after short animation EOF (never truncate with shortest=1).
        overlay_filter = (
            f"[{base_label}][{int(pipe_input_index)}:v]"
            f"overlay=x={int(x)}:y={int(y)}:shortest=0:eof_action=pass[vtvg]"
        )
        return {
            "enabled": True,
            "available": True,
            "meta": meta,
            "thorvg_cmd": thorvg_cmd,
            "ffmpeg_input_args": ffmpeg_input_args,
            "overlay_filter": overlay_filter,
            "output_label": "vtvg",
        }
