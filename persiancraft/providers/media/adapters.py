"""Modular MediaProviders with strict TASL commercial-license and path-safety checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest
from persiancraft.core.security import SecurityViolationError, validate_upload_bytes

_ALLOWED_TASL_LICENSES = frozenset(
    {
        "CC0",
        "CC0-1.0",
        "CC-BY",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "PEXELS",
        "PIXABAY",
        "UNSPLASH",
        "PUBLIC-DOMAIN",
    }
)
_FORBIDDEN_LICENSE_TOKEN_RE = re.compile(r"(?:^|[^A-Z0-9])(NC|ND)(?:$|[^A-Z0-9])")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*:")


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
    """Validates external/stock photos enforcing complete TASL and CC0/CC-BY (rejects NC/ND)."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="real_photo_tasl",
            kind=PluginKind.MEDIA,
            name="Real Photo TASL Compliance Provider",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=128,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["real_photo", "tasl_enforced", "cc0", "cc_by", "blocks_nc_nd"],
            config={"strict_commercial_licenses": True},
            description="Enforces mandatory TASL attribution and CC0/CC-BY; rejects NC/ND.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "blocks_nc_nd": True}

    def validate_asset(self, asset_ref: str, metadata: dict[str, Any]) -> dict[str, Any]:
        errors: list[str] = []
        if not asset_ref or _has_unsafe_path(asset_ref):
            errors.append("unsafe_or_empty_asset_ref")

        raw_tasl = metadata.get("tasl")
        tasl: dict[str, Any] = raw_tasl if isinstance(raw_tasl, dict) else metadata
        required_fields = ("title", "author", "source_url", "license_id")
        for key in required_fields:
            if not str(tasl.get(key, "")).strip():
                errors.append(f"missing_tasl_field:{key}")

        raw_license = str(tasl.get("license_id", "")).strip()
        norm_license = raw_license.upper().replace(" ", "-")
        if norm_license:
            if _FORBIDDEN_LICENSE_TOKEN_RE.search(norm_license) or (
                "ALL-RIGHTS-RESERVED" in norm_license
            ):
                errors.append(f"forbidden_noncommercial_or_nd_license:{raw_license}")
            elif norm_license not in _ALLOWED_TASL_LICENSES and not norm_license.startswith(
                ("CC0", "CC-BY")
            ):
                errors.append(f"unapproved_license:{raw_license}")

        return {
            "valid": len(errors) == 0,
            "provider_id": self.manifest.id,
            "asset_ref": asset_ref,
            "license_id": raw_license,
            "tasl_complete": not any(e.startswith("missing_tasl_field:") for e in errors),
            "errors": errors,
        }


class VectorMotionProvider:
    """Validates lightweight SVG / Lottie / CSS vector motion assets."""

    _ALLOWED_EXTS = frozenset({".svg", ".json", ".css"})

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="vector_motion",
            kind=PluginKind.MEDIA,
            name="Vector & Motion Graphics Provider",
            version="1.0.0",
            enabled=True,
            priority=30,
            ram_budget_mb=64,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["vector_motion", "svg", "lottie_json", "css_keyframes"],
            description="Validates SVG/Lottie/CSS procedural motion graphics.",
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
