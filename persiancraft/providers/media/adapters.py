"""Modular MediaProviders with strict path-safety and extension/upload validation."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest
from persiancraft.core.security import (
    SecurityViolationError,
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
