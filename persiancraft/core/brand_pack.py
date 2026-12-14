"""Portable Brand-Variable .zip Theme Pack import/export with Zero-Trust archive guards."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import zipfile
import zlib
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from persiancraft.core.capsules import GenreCapsuleV1, load_genre_capsule
from persiancraft.core.domain import BrandKitSpec
from persiancraft.core.security import (
    SecurityViolationError,
    reject_line_break_spoofing,
    validate_upload_bytes,
)
from persiancraft.core.themes import (
    _HEX_COLOR_RE,
    RenderProfileSpec,
    _hex_to_dtcg_color,
    _px_to_dtcg_dimension,
    _resolve_style_packs_dir,
    load_theme_pack,
    validate_theme_pack,
)

BRAND_PACK_SCHEMA_VERSION = "1.0"
BRAND_PACK_MANIFEST_FILENAME = "manifest.json"
MAX_BRAND_PACK_ARCHIVE_BYTES = 25 * 1024 * 1024
MAX_BRAND_PACK_FILES = 64
MAX_MEMBER_UNCOMPRESSED_BYTES = 10 * 1024 * 1024
MAX_TOTAL_UNCOMPRESSED_BYTES = 32 * 1024 * 1024
MAX_DECOMPRESSION_RATIO = 50.0
ALLOWED_BRAND_PACK_EXTS: frozenset[str] = frozenset(
    {".json", ".png", ".jpg", ".jpeg", ".webp", ".svg"}
)

_STREAM_CHUNK_BYTES = 64 * 1024
_RATIO_MIN_BYTES = 4096
_MAX_TOTAL_ARCHIVE_ENTRIES = MAX_BRAND_PACK_FILES * 4
_DETERMINISTIC_ZIP_DATE_TIME: tuple[int, int, int, int, int, int] = (2026, 1, 1, 0, 0, 0)

_SAFE_PACK_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_SAFE_ASSET_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_SEMVER_PATTERN = r"^[0-9]+\.[0-9]+\.[0-9]+(?:-[a-z0-9.]+)?$"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class BrandPackSecurityError(SecurityViolationError):
    """Raised when a brand pack archive or payload violates Zero-Trust security guards."""


class BrandPackValidationError(ValueError):
    """Raised when a brand pack archive or manifest fails structural or schema validation."""


def _validate_archive_member_path(raw_name: str, *, allow_dir: bool = True) -> tuple[str, bool]:
    """Validate and normalize a zip member path against CWE-22 traversal and bad extensions."""
    if not isinstance(raw_name, str) or not raw_name:
        raise BrandPackSecurityError("Empty archive entry path rejected")

    if "\x00" in raw_name:
        raise BrandPackSecurityError("NUL byte in archive entry path rejected")

    if "\\" in raw_name:
        raise BrandPackSecurityError(f"Backslash in archive entry path rejected: {raw_name!r}")

    if raw_name.startswith("/"):
        raise BrandPackSecurityError(f"Absolute archive entry path rejected: {raw_name!r}")

    if _WINDOWS_DRIVE_RE.match(raw_name):
        raise BrandPackSecurityError(f"Drive-prefixed archive entry path rejected: {raw_name!r}")

    for ch in raw_name:
        code = ord(ch)
        if code < 32 or code == 127:
            raise BrandPackSecurityError(
                f"Control character U+{code:04X} in archive entry path rejected: {raw_name!r}"
            )

    try:
        reject_line_break_spoofing(raw_name)
    except SecurityViolationError as exc:
        raise BrandPackSecurityError(f"Unsafe Unicode in archive entry path: {exc}") from exc

    is_dir = raw_name.endswith("/")
    if is_dir and not allow_dir:
        raise BrandPackSecurityError(f"Directory path not allowed here: {raw_name!r}")

    stripped = raw_name[:-1] if is_dir else raw_name
    if not stripped:
        raise BrandPackSecurityError(f"Empty normalized archive path rejected: {raw_name!r}")

    if "//" in stripped:
        raise BrandPackSecurityError(f"Empty path segment in archive entry rejected: {raw_name!r}")

    raw_segments = stripped.split("/")
    for seg in raw_segments:
        if seg in ("", ".", ".."):
            raise BrandPackSecurityError(
                f"Path traversal or dot segment rejected in archive entry: {raw_name!r}"
            )
        if _WINDOWS_DRIVE_RE.match(seg):
            raise BrandPackSecurityError(
                f"Drive-prefixed segment rejected in archive entry: {raw_name!r}"
            )

    posix = PurePosixPath(stripped)
    if posix.is_absolute() or not posix.parts:
        raise BrandPackSecurityError(f"Invalid archive entry path rejected: {raw_name!r}")
    if any(part in ("", ".", "..") for part in posix.parts):
        raise BrandPackSecurityError(f"Path traversal after normalization rejected: {raw_name!r}")

    normalized = posix.as_posix()
    if normalized != stripped or tuple(raw_segments) != posix.parts:
        raise BrandPackSecurityError(
            f"Non-canonical archive entry path rejected: {raw_name!r}"
        )

    if not is_dir:
        ext = posix.suffix.lower()
        if ext not in ALLOWED_BRAND_PACK_EXTS:
            raise BrandPackSecurityError(
                f"Disallowed file extension {ext!r} in archive entry: {raw_name!r}"
            )

    return normalized, is_dir


def _validate_media_member_bytes(
    normalized: str,
    raw_bytes: bytes,
    *,
    max_bytes: int = MAX_MEMBER_UNCOMPRESSED_BYTES,
) -> None:
    """Validate non-JSON archive media bytes via core.security.validate_upload_bytes."""
    posix = PurePosixPath(normalized)
    declared_ext = posix.suffix.lower().lstrip(".")
    if declared_ext == "json":
        return

    expected_ext = "jpg" if declared_ext == "jpeg" else declared_ext
    try:
        uuid_name, _mime = validate_upload_bytes(
            posix.name,
            raw_bytes,
            max_bytes=max_bytes,
        )
    except SecurityViolationError as exc:
        raise BrandPackSecurityError(
            f"Archive member '{normalized}' failed upload validation: {exc}"
        ) from exc

    detected_ext = PurePosixPath(uuid_name).suffix.lower().lstrip(".")
    if detected_ext != expected_ext:
        raise BrandPackSecurityError(
            f"Archive member '{normalized}' magic bytes detected as '.{detected_ext}', "
            f"expected '.{expected_ext}'"
        )


def validate_svg_bytes(data: bytes) -> None:
    """Validate SVG bytes via centralized core.security.validate_upload_bytes."""
    _validate_media_member_bytes("asset.svg", data, max_bytes=MAX_MEMBER_UNCOMPRESSED_BYTES)


def _check_zip_info_unix_mode(info: zipfile.ZipInfo, *, is_dir: bool) -> None:
    """Reject symlinks, FIFOs, sockets, and block/char device entries (CWE-59)."""
    unix_mode = info.external_attr >> 16
    if unix_mode == 0:
        return

    if (
        stat.S_ISLNK(unix_mode)
        or stat.S_ISFIFO(unix_mode)
        or stat.S_ISBLK(unix_mode)
        or stat.S_ISCHR(unix_mode)
        or stat.S_ISSOCK(unix_mode)
    ):
        raise BrandPackSecurityError(
            f"Symlink or special file entry rejected: {info.filename!r}"
        )

    file_type = stat.S_IFMT(unix_mode)
    if file_type != 0:
        if is_dir and not stat.S_ISDIR(unix_mode):
            raise BrandPackSecurityError(
                f"Symlink or special file entry rejected: {info.filename!r}"
            )
        if not is_dir and not stat.S_ISREG(unix_mode):
            raise BrandPackSecurityError(
                f"Symlink or special file entry rejected: {info.filename!r}"
            )


def validate_and_read_zip_member_bytes(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_member_bytes: int = MAX_MEMBER_UNCOMPRESSED_BYTES,
    remaining_total_bytes: int = MAX_TOTAL_UNCOMPRESSED_BYTES,
    max_decompression_ratio: float = MAX_DECOMPRESSION_RATIO,
) -> bytes:
    """Validate ZipInfo guards and stream-read member bytes with live zip-bomb protection."""
    if info.flag_bits & 0x1:
        raise BrandPackSecurityError(f"Encrypted zip entry rejected: {info.filename!r}")

    normalized, is_dir = _validate_archive_member_path(info.filename, allow_dir=True)
    _check_zip_info_unix_mode(info, is_dir=is_dir)

    if is_dir:
        if info.file_size > 0 or info.compress_size > 0:
            raise BrandPackSecurityError(
                f"Directory entry with non-empty payload rejected: {info.filename!r}"
            )
        return b""

    if info.file_size > max_member_bytes:
        raise BrandPackSecurityError(
            f"Archive member '{normalized}' declared size ({info.file_size}) "
            f"exceeds limit ({max_member_bytes})"
        )
    if info.file_size > remaining_total_bytes:
        raise BrandPackSecurityError(
            f"Archive total uncompressed size exceeds limit ({MAX_TOTAL_UNCOMPRESSED_BYTES})"
        )
    if info.compress_size == 0 and info.file_size > 0:
        raise BrandPackSecurityError(
            f"Decompression ratio exceeds safety ceiling (zip bomb rejected) for '{normalized}'"
        )

    buf = bytearray()
    member_bytes = 0
    try:
        with zf.open(info, "r") as stream:
            while True:
                chunk = stream.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                member_bytes += len(chunk)
                if member_bytes > max_member_bytes:
                    raise BrandPackSecurityError(
                        f"Archive member '{normalized}' exceeds max uncompressed size "
                        f"({max_member_bytes} bytes)"
                    )
                if member_bytes > remaining_total_bytes:
                    raise BrandPackSecurityError(
                        f"Archive total uncompressed size exceeds limit "
                        f"({MAX_TOTAL_UNCOMPRESSED_BYTES} bytes)"
                    )
                if member_bytes > 0 and info.compress_size == 0:
                    raise BrandPackSecurityError(
                        f"Decompression ratio exceeds safety ceiling (zip bomb rejected) "
                        f"for '{normalized}'"
                    )
                if info.compress_type != zipfile.ZIP_STORED and member_bytes > _RATIO_MIN_BYTES:
                    ratio = member_bytes / max(1, info.compress_size)
                    if ratio > max_decompression_ratio:
                        raise BrandPackSecurityError(
                            f"Decompression ratio ({ratio:.1f}x) exceeds safety ceiling "
                            f"({max_decompression_ratio:.1f}x) for '{normalized}' "
                            "(zip bomb rejected)"
                        )
                buf.extend(chunk)
    except BrandPackSecurityError:
        raise
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        zlib.error,
        EOFError,
        NotImplementedError,
        struct.error,
        OSError,
        ValueError,
    ) as exc:
        raise BrandPackValidationError(
            f"Corrupt or unsupported zip member '{normalized}': {exc}"
        ) from exc
    except RuntimeError as exc:
        msg = str(exc)
        if "encrypted" in msg.lower() or "password" in msg.lower():
            raise BrandPackSecurityError(
                f"Encrypted zip entry rejected: {normalized!r}"
            ) from exc
        raise BrandPackValidationError(f"Unsupported zip member '{normalized}': {msg}") from exc

    if member_bytes > 0 and info.compress_size == 0:
        raise BrandPackSecurityError(
            f"Decompression ratio exceeds safety ceiling (zip bomb rejected) for '{normalized}'"
        )
    if info.compress_type != zipfile.ZIP_STORED and member_bytes > _RATIO_MIN_BYTES:
        ratio = member_bytes / max(1, info.compress_size)
        if ratio > max_decompression_ratio:
            raise BrandPackSecurityError(
                f"Decompression ratio ({ratio:.1f}x) exceeds safety ceiling "
                f"({max_decompression_ratio:.1f}x) for '{normalized}' (zip bomb rejected)"
            )

    raw_bytes = bytes(buf)
    if PurePosixPath(normalized).suffix.lower() != ".json":
        _validate_media_member_bytes(normalized, raw_bytes, max_bytes=max_member_bytes)
    return raw_bytes


class BrandPackManifestV1(BaseModel):
    """Portable Brand Pack manifest contract (schema v1.0)."""

    schema_version: Literal["1.0"] = BRAND_PACK_SCHEMA_VERSION
    id: str = Field(min_length=1, max_length=64, pattern=_SAFE_PACK_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    version: str = Field(default="1.0.0", pattern=_SEMVER_PATTERN)
    description: str = Field(default="", max_length=1000)
    theme_pack_file: str = "theme_pack.json"
    brand_kit_file: str | None = None
    genre_capsule_file: str | None = None
    assets: dict[str, str] = Field(default_factory=dict)
    sha256_manifest: dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        try:
            reject_line_break_spoofing(value)
        except SecurityViolationError as exc:
            raise BrandPackSecurityError(str(exc)) from exc
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("name must not be blank")
        return cleaned

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str) -> str:
        try:
            reject_line_break_spoofing(value)
        except SecurityViolationError as exc:
            raise BrandPackSecurityError(str(exc)) from exc
        return value

    @field_validator("theme_pack_file")
    @classmethod
    def _validate_theme_pack_file(cls, value: str) -> str:
        normalized, _ = _validate_archive_member_path(value, allow_dir=False)
        if PurePosixPath(normalized).suffix.lower() != ".json":
            raise ValueError("theme_pack_file must be a .json relative path")
        if normalized == BRAND_PACK_MANIFEST_FILENAME:
            raise ValueError("theme_pack_file cannot point to manifest.json")
        return normalized

    @field_validator("brand_kit_file", "genre_capsule_file")
    @classmethod
    def _validate_optional_json_file(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized, _ = _validate_archive_member_path(value, allow_dir=False)
        if PurePosixPath(normalized).suffix.lower() != ".json":
            raise ValueError("Manifest JSON reference must have a .json extension")
        if normalized == BRAND_PACK_MANIFEST_FILENAME:
            raise ValueError("Manifest JSON reference cannot point to manifest.json")
        return normalized

    @field_validator("assets")
    @classmethod
    def _validate_assets(cls, value: dict[str, str]) -> dict[str, str]:
        normalized_map: dict[str, str] = {}
        for key, rel_path in value.items():
            if not isinstance(key, str) or ".." in key or not _SAFE_ASSET_KEY_RE.match(key):
                raise BrandPackSecurityError(f"Unsafe or invalid asset key: {key!r}")
            normalized, _ = _validate_archive_member_path(rel_path, allow_dir=False)
            parts = PurePosixPath(normalized).parts
            if len(parts) < 2 or parts[0] != "assets":
                raise BrandPackSecurityError(
                    f"Asset path must live strictly under 'assets/': {rel_path!r}"
                )
            normalized_map[key] = normalized
        return normalized_map

    @field_validator("sha256_manifest")
    @classmethod
    def _validate_sha256_manifest(cls, value: dict[str, str]) -> dict[str, str]:
        normalized_hashes: dict[str, str] = {}
        for rel_path, digest in value.items():
            normalized, _ = _validate_archive_member_path(rel_path, allow_dir=False)
            if normalized == BRAND_PACK_MANIFEST_FILENAME:
                raise ValueError("sha256_manifest cannot contain manifest.json")
            if not isinstance(digest, str) or not _SHA256_HEX_RE.match(digest.lower()):
                raise ValueError(f"Invalid SHA-256 hex digest for '{normalized}'")
            normalized_hashes[normalized] = digest.lower()
        return normalized_hashes


def _parse_json_object(raw_bytes: bytes, label: str) -> dict[str, Any]:
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BrandPackValidationError(f"'{label}' is not valid UTF-8: {exc}") from exc
    try:
        parsed = json.loads(decoded)
    except json.JSONDecodeError as exc:
        raise BrandPackValidationError(f"'{label}' is not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise BrandPackValidationError(f"'{label}' must be a JSON object")
    return parsed


def _validate_theme_dict_strict(raw_theme: dict[str, Any]) -> dict[str, Any]:
    """Validate theme pack via persiancraft.core.themes, escalating CSS injection to security."""
    try:
        validated = validate_theme_pack(raw_theme)
    except ValueError as exc:
        msg = str(exc)
        if "Unsafe CSS token rejected" in msg:
            raise BrandPackSecurityError(msg) from exc
        raise BrandPackValidationError(f"Invalid theme pack: {msg}") from exc

    try:
        reject_line_break_spoofing(str(validated.get("name", "")))
        reject_line_break_spoofing(str(validated.get("description", "")))
    except SecurityViolationError as exc:
        raise BrandPackSecurityError(str(exc)) from exc

    return validated


def _normalized_theme_to_dtcg_v2(normalized: dict[str, Any]) -> dict[str, Any]:
    """Convert a normalized load_theme_pack() dict into a canonical W3C DTCG v2.0 payload."""
    palette = normalized.get("palette")
    if not isinstance(palette, dict):
        raise BrandPackValidationError("Normalized theme pack missing 'palette' object")

    raw_css_vars = normalized.get("css_vars")
    css_vars: dict[str, Any] = raw_css_vars if isinstance(raw_css_vars, dict) else {}
    raw_captions = normalized.get("captions")
    captions_in: dict[str, Any] = raw_captions if isinstance(raw_captions, dict) else {}
    raw_motion = normalized.get("motion")
    motion_in: dict[str, Any] = raw_motion if isinstance(raw_motion, dict) else {}

    def _color_tok(val: Any, field_name: str) -> dict[str, Any]:
        s_val = str(val).strip()
        if _HEX_COLOR_RE.match(s_val):
            try:
                return {"$value": _hex_to_dtcg_color(s_val, field_name), "$type": "color"}
            except ValueError as exc:
                raise BrandPackValidationError(str(exc)) from exc
        return {"$value": s_val, "$type": "color"}

    radius_val = captions_in.get("radius_md_px", css_vars.get("--sc-radius-md", 12))
    try:
        radius_dtcg = _px_to_dtcg_dimension(radius_val, "semantic.radius_md")
    except ValueError as exc:
        raise BrandPackValidationError(str(exc)) from exc

    semantic: dict[str, Any] = {
        "bg": _color_tok(palette["background"], "semantic.bg"),
        "bg_end": _color_tok(palette["background_end"], "semantic.bg_end"),
        "surface": _color_tok(palette["surface"], "semantic.surface"),
        "elevated": _color_tok(palette["elevated"], "semantic.elevated"),
        "primary": _color_tok(palette["primary"], "semantic.primary"),
        "accent": _color_tok(palette["accent"], "semantic.accent"),
        "text_primary": _color_tok(palette["text_primary"], "semantic.text_primary"),
        "text_muted": _color_tok(palette["text_muted"], "semantic.text_muted"),
        "active_word": _color_tok(palette["active_word"], "semantic.active_word"),
        "active_ink": _color_tok(palette["active_ink"], "semantic.active_ink"),
        "border": _color_tok(css_vars.get("--sc-border", palette["border"]), "semantic.border"),
        "border_hex": _color_tok(palette["border"], "semantic.border_hex"),
        "radius_md": {"$value": radius_dtcg, "$type": "dimension"},
    }
    bg_css = css_vars.get("--sc-bg")
    if isinstance(bg_css, str) and bg_css and bg_css != palette["background"]:
        semantic["bg_css"] = _color_tok(bg_css, "semantic.bg_css")

    try:
        grain_opacity = float(css_vars.get("--sc-grain-opacity", 0.08))
        vignette = float(css_vars.get("--sc-vignette", 0.25))
    except (TypeError, ValueError) as exc:
        raise BrandPackValidationError(f"Invalid canvas effect token: {exc}") from exc

    payload: dict[str, Any] = {
        "schema_version": "2.0",
        "id": normalized["id"],
        "name": normalized.get("name", normalized["id"]),
        "description": normalized.get("description", ""),
        "family": normalized.get("family", "custom_v2"),
        "semantic": semantic,
        "canvas_effects": {
            "grain_opacity": grain_opacity,
            "vignette": vignette,
        },
        "motion": dict(motion_in),
        "captions": {
            "font_headline": captions_in.get("font_headline", "Lalezar, Vazirmatn, sans-serif"),
            "font_caption": captions_in.get("font_caption", "Vazirmatn, sans-serif"),
            "style": captions_in.get("style", "pill_highlight"),
        },
    }
    if "render_profile" in normalized and normalized["render_profile"] is not None:
        try:
            validated_rp = RenderProfileSpec.model_validate(normalized["render_profile"])
        except (ValidationError, ValueError) as exc:
            raise BrandPackValidationError(f"Invalid render_profile: {exc}") from exc
        payload["render_profile"] = validated_rp.model_dump()
    if (
        "default_beat_duration_ms" in normalized
        and normalized["default_beat_duration_ms"] is not None
    ):
        payload["default_beat_duration_ms"] = normalized["default_beat_duration_ms"]
    return payload


_ORDER_SENSITIVE_JSON_KEYS: frozenset[str] = frozenset({"prop_scene_routes"})


def _sort_json_preserving_order_sensitive(value: Any, *, preserve_order: bool = False) -> Any:
    """Recursively sort mapping keys except inside order-sensitive maps like `prop_scene_routes`."""
    if isinstance(value, Mapping):
        items = (
            value.items()
            if preserve_order
            else sorted(value.items(), key=lambda kv: str(kv[0]))
        )
        return {
            k: _sort_json_preserving_order_sensitive(
                v,
                preserve_order=(k in _ORDER_SENSITIVE_JSON_KEYS),
            )
            for k, v in items
        }
    if isinstance(value, list):
        return [_sort_json_preserving_order_sensitive(item) for item in value]
    return value


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    canonical = _sort_json_preserving_order_sensitive(payload)
    return (json.dumps(canonical, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode(
        "utf-8"
    )


def import_brand_pack_zip(
    zip_path: Path,
    target_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate a portable brand-pack .zip with Zero-Trust guards and atomically commit it."""
    archive_path = Path(zip_path)
    if archive_path.is_symlink():
        raise BrandPackSecurityError(f"Symlink archive path rejected: {archive_path}")
    if not archive_path.exists():
        raise BrandPackValidationError(f"Brand pack archive not found: {archive_path}")
    if not archive_path.is_file():
        raise BrandPackValidationError(f"Brand pack path is not a regular file: {archive_path}")

    archive_size = archive_path.stat().st_size
    if archive_size == 0:
        raise BrandPackValidationError("Brand pack archive is empty")
    if archive_size > MAX_BRAND_PACK_ARCHIVE_BYTES:
        raise BrandPackSecurityError(
            f"Brand pack archive size ({archive_size} bytes) exceeds limit "
            f"({MAX_BRAND_PACK_ARCHIVE_BYTES} bytes)"
        )

    member_files: dict[str, bytes] = {}
    seen_paths: set[str] = set()
    seen_lower_paths: set[str] = set()
    non_dir_count = 0
    total_bytes = 0

    try:
        zf_ctx = zipfile.ZipFile(archive_path, "r")
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        struct.error,
        NotImplementedError,
        OSError,
        ValueError,
    ) as exc:
        raise BrandPackValidationError(f"Invalid zip archive: {exc}") from exc

    with zf_ctx as zf:
        infos = zf.infolist()
        if not infos:
            raise BrandPackValidationError("Brand pack archive contains no entries")
        if len(infos) > _MAX_TOTAL_ARCHIVE_ENTRIES:
            raise BrandPackSecurityError(
                f"Archive entry count ({len(infos)}) exceeds safety limit "
                f"({_MAX_TOTAL_ARCHIVE_ENTRIES})"
            )

        for info in infos:
            normalized, is_dir = _validate_archive_member_path(info.filename, allow_dir=True)
            _check_zip_info_unix_mode(info, is_dir=is_dir)

            lower_norm = normalized.lower()
            if normalized in seen_paths or lower_norm in seen_lower_paths:
                raise BrandPackSecurityError(
                    f"Duplicate archive entry rejected: {normalized!r}"
                )
            seen_paths.add(normalized)
            seen_lower_paths.add(lower_norm)

            if is_dir:
                if info.file_size > 0 or info.compress_size > 0:
                    raise BrandPackSecurityError(
                        f"Directory entry with non-empty payload rejected: {info.filename!r}"
                    )
                continue

            non_dir_count += 1
            if non_dir_count > MAX_BRAND_PACK_FILES:
                raise BrandPackSecurityError(
                    f"Archive file count exceeds limit ({MAX_BRAND_PACK_FILES})"
                )

            remaining = MAX_TOTAL_UNCOMPRESSED_BYTES - total_bytes
            data = validate_and_read_zip_member_bytes(
                zf,
                info,
                max_member_bytes=MAX_MEMBER_UNCOMPRESSED_BYTES,
                remaining_total_bytes=remaining,
                max_decompression_ratio=MAX_DECOMPRESSION_RATIO,
            )
            total_bytes += len(data)
            member_files[normalized] = data

    # Validate manifest.json
    if BRAND_PACK_MANIFEST_FILENAME not in member_files:
        raise BrandPackValidationError(
            f"Brand pack archive is missing required '{BRAND_PACK_MANIFEST_FILENAME}'"
        )

    raw_manifest = _parse_json_object(
        member_files[BRAND_PACK_MANIFEST_FILENAME], BRAND_PACK_MANIFEST_FILENAME
    )
    try:
        manifest = BrandPackManifestV1.model_validate(raw_manifest)
    except BrandPackSecurityError:
        raise
    except ValidationError as exc:
        raise BrandPackValidationError(f"Invalid brand pack manifest: {exc}") from exc

    # Validate all other JSON entries are at least valid UTF-8 JSON
    for rel_path, raw_data in member_files.items():
        if rel_path == BRAND_PACK_MANIFEST_FILENAME:
            continue
        if PurePosixPath(rel_path).suffix.lower() == ".json":
            try:
                json.loads(raw_data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BrandPackValidationError(
                    f"Malformed JSON file '{rel_path}': {exc}"
                ) from exc

    # Validate theme_pack.json through persiancraft.core.themes
    if manifest.theme_pack_file not in member_files:
        raise BrandPackValidationError(
            f"Manifest references missing theme_pack_file '{manifest.theme_pack_file}'"
        )
    raw_theme = _parse_json_object(
        member_files[manifest.theme_pack_file], manifest.theme_pack_file
    )
    validated_theme = _validate_theme_dict_strict(raw_theme)

    # Validate optional brand_kit.json
    validated_brand_kit: BrandKitSpec | None = None
    if manifest.brand_kit_file is not None:
        if manifest.brand_kit_file not in member_files:
            raise BrandPackValidationError(
                f"Manifest references missing brand_kit_file '{manifest.brand_kit_file}'"
            )
        raw_bk = _parse_json_object(member_files[manifest.brand_kit_file], manifest.brand_kit_file)
        try:
            validated_brand_kit = BrandKitSpec.model_validate(raw_bk)
        except ValidationError as exc:
            raise BrandPackValidationError(f"Invalid brand kit: {exc}") from exc

    # Validate optional genre_capsule.json
    validated_genre_capsule: GenreCapsuleV1 | None = None
    if manifest.genre_capsule_file is not None:
        if manifest.genre_capsule_file not in member_files:
            raise BrandPackValidationError(
                f"Manifest references missing genre_capsule_file '{manifest.genre_capsule_file}'"
            )
        raw_cap = _parse_json_object(
            member_files[manifest.genre_capsule_file], manifest.genre_capsule_file
        )
        try:
            validated_genre_capsule = GenreCapsuleV1.model_validate(raw_cap)
        except ValidationError as exc:
            raise BrandPackValidationError(f"Invalid genre capsule: {exc}") from exc

    # Verify all declared assets exist
    for asset_key, asset_rel_path in manifest.assets.items():
        if asset_rel_path not in member_files:
            raise BrandPackValidationError(
                f"Manifest asset '{asset_key}' references missing file '{asset_rel_path}'"
            )

    # Compute SHA-256 digests for all non-manifest files and verify sha256_manifest if provided
    computed_hashes: dict[str, str] = {
        rel_path: hashlib.sha256(member_files[rel_path]).hexdigest()
        for rel_path in sorted(member_files)
        if rel_path != BRAND_PACK_MANIFEST_FILENAME
    }

    if manifest.sha256_manifest:
        for rel_path, expected_digest in manifest.sha256_manifest.items():
            actual_digest = computed_hashes.get(rel_path)
            if actual_digest is None:
                raise BrandPackSecurityError(
                    f"SHA-256 manifest references missing archive entry '{rel_path}'"
                )
            if not hmac.compare_digest(actual_digest, expected_digest):
                raise BrandPackSecurityError(
                    f"SHA-256 integrity mismatch for '{rel_path}'"
                )
        for rel_path in computed_hashes:
            if rel_path not in manifest.sha256_manifest:
                raise BrandPackSecurityError(
                    f"Unverified archive entry '{rel_path}' missing from sha256_manifest"
                )

    # Atomic stage-then-commit extraction
    target_root = Path(target_dir)
    if target_root.is_symlink():
        raise BrandPackSecurityError(
            f"Target directory must not be a symlink: {target_root}"
        )
    target_root.mkdir(parents=True, exist_ok=True)
    resolved_target = target_root.resolve()
    pack_dir = resolved_target / manifest.id
    if pack_dir.is_symlink():
        raise BrandPackSecurityError(
            f"Destination pack path must not be a symlink: {pack_dir.name}"
        )
    resolved_pack_dir = pack_dir.resolve()
    if (
        not resolved_pack_dir.is_relative_to(resolved_target)
        or resolved_pack_dir == resolved_target
    ):
        raise BrandPackSecurityError(f"Pack destination escapes target_dir: {manifest.id!r}")
    pack_dir = resolved_pack_dir

    if pack_dir.exists() and not overwrite:
        raise FileExistsError(f"Brand pack '{manifest.id}' already exists at {pack_dir}")

    stage_dir = Path(tempfile.mkdtemp(prefix=".brand_pack_stage_", dir=resolved_target.parent))
    committed = False
    try:
        stage_root = stage_dir.resolve()
        for rel_path in sorted(member_files):
            dest = (stage_root / rel_path).resolve()
            if not dest.is_relative_to(stage_root) or dest == stage_root:
                raise BrandPackSecurityError(
                    f"Staged target escapes staging directory: {rel_path!r}"
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(member_files[rel_path])

        if pack_dir.is_symlink():
            raise BrandPackSecurityError(
                f"Destination pack path must not be a symlink: {pack_dir.name}"
            )
        if pack_dir.exists():
            if not overwrite:
                raise FileExistsError(f"Brand pack '{manifest.id}' already exists at {pack_dir}")
            backup_dir = Path(
                tempfile.mkdtemp(prefix=".brand_pack_backup_", dir=resolved_target.parent)
            )
            backup_dir.rmdir()
            moved_existing = False
            try:
                pack_dir.rename(backup_dir)
                moved_existing = True
                stage_dir.rename(pack_dir)
                committed = True
            except Exception:
                if moved_existing and backup_dir.exists() and not pack_dir.exists():
                    backup_dir.rename(pack_dir)
                raise
            finally:
                if committed and backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            stage_dir.rename(pack_dir)
            committed = True
    finally:
        if not committed and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return {
        "ok": True,
        "id": manifest.id,
        "name": manifest.name,
        "version": manifest.version,
        "pack_dir": str(pack_dir),
        "theme_pack_id": str(validated_theme["id"]),
        "has_brand_kit": validated_brand_kit is not None,
        "has_genre_capsule": validated_genre_capsule is not None,
        "asset_count": len(manifest.assets),
        "total_bytes": total_bytes,
        "sha256_manifest": computed_hashes,
    }


def export_brand_pack_zip(
    output_zip: Path,
    *,
    pack_id: str,
    name: str,
    theme_pack: dict[str, Any] | str,
    config_dir: Path | None = None,
    brand_kit: BrandKitSpec | None = None,
    genre_capsule: GenreCapsuleV1 | str | None = None,
    assets: dict[str, Path] | None = None,
    version: str = "1.0.0",
    description: str = "",
) -> dict[str, Any]:
    """Export a deterministic, SHA-256 verified portable brand pack .zip atomically."""
    # Resolve and validate theme_pack
    if isinstance(theme_pack, str):
        load_theme_pack(theme_pack, config_dir=config_dir, fallback_default=False)
        style_dir = _resolve_style_packs_dir(config_dir)
        resolved_dir = style_dir.resolve()
        theme_file = (style_dir / f"{theme_pack}.json").resolve()
        if not theme_file.is_relative_to(resolved_dir) or not theme_file.is_file():
            raise FileNotFoundError(f"Style pack not found: {theme_pack}")
        raw_theme_obj = _parse_json_object(theme_file.read_bytes(), theme_file.name)
        _validate_theme_dict_strict(raw_theme_obj)
        theme_payload = raw_theme_obj
    elif isinstance(theme_pack, dict):
        schema_ver = str(theme_pack.get("schema_version", "1.0")).strip()
        if (
            schema_ver == "2.0"
            and "semantic" not in theme_pack
            and isinstance(theme_pack.get("palette"), dict)
        ):
            converted = _normalized_theme_to_dtcg_v2(theme_pack)
            _validate_theme_dict_strict(converted)
            theme_payload = converted
        else:
            _validate_theme_dict_strict(theme_pack)
            theme_payload = theme_pack
    else:
        raise BrandPackValidationError("theme_pack must be a theme ID string or dict")

    archive_files: dict[str, bytes] = {
        "theme_pack.json": _canonical_json_bytes(theme_payload),
    }

    brand_kit_file: str | None = None
    if brand_kit is not None:
        try:
            validated_bk = BrandKitSpec.model_validate(brand_kit)
        except ValidationError as exc:
            raise BrandPackValidationError(f"Invalid brand_kit: {exc}") from exc
        brand_kit_file = "brand_kit.json"
        archive_files[brand_kit_file] = _canonical_json_bytes(validated_bk.model_dump(mode="json"))

    genre_capsule_file: str | None = None
    if genre_capsule is not None:
        if isinstance(genre_capsule, str):
            validated_cap = load_genre_capsule(genre_capsule, config_dir=config_dir)
        elif isinstance(genre_capsule, GenreCapsuleV1):
            validated_cap = GenreCapsuleV1.model_validate(genre_capsule)
        else:
            raise BrandPackValidationError(
                "genre_capsule must be a GenreCapsuleV1 instance or capsule ID string"
            )
        genre_capsule_file = "genre_capsule.json"
        archive_files[genre_capsule_file] = _canonical_json_bytes(
            validated_cap.model_dump(mode="json")
        )

    manifest_assets: dict[str, str] = {}
    if assets:
        for asset_key in sorted(assets):
            if not isinstance(asset_key, str) or ".." in asset_key or not _SAFE_ASSET_KEY_RE.match(
                asset_key
            ):
                raise BrandPackSecurityError(f"Unsafe or invalid asset key: {asset_key!r}")
            src_path = Path(assets[asset_key])
            if src_path.is_symlink():
                raise BrandPackSecurityError(f"Symlink asset rejected: {src_path}")
            if not src_path.exists():
                raise FileNotFoundError(f"Asset file not found: {src_path}")
            if not src_path.is_file():
                raise BrandPackValidationError(f"Asset path is not a regular file: {src_path}")

            ext = src_path.suffix.lower()
            if ext not in ALLOWED_BRAND_PACK_EXTS:
                raise BrandPackSecurityError(
                    f"Disallowed asset extension {ext!r} for '{asset_key}'"
                )

            size = src_path.stat().st_size
            if size > MAX_MEMBER_UNCOMPRESSED_BYTES:
                raise BrandPackSecurityError(
                    f"Asset '{asset_key}' ({size} bytes) exceeds member limit "
                    f"({MAX_MEMBER_UNCOMPRESSED_BYTES} bytes)"
                )

            raw_asset = src_path.read_bytes()
            filename = asset_key if asset_key.lower().endswith(ext) else f"{asset_key}{ext}"
            rel_path = f"assets/{filename}"
            normalized_rel, _ = _validate_archive_member_path(rel_path, allow_dir=False)
            if ext != ".json":
                _validate_media_member_bytes(
                    normalized_rel,
                    raw_asset,
                    max_bytes=MAX_MEMBER_UNCOMPRESSED_BYTES,
                )
            if normalized_rel in archive_files:
                raise BrandPackSecurityError(f"Duplicate archive asset path: {normalized_rel!r}")

            archive_files[normalized_rel] = raw_asset
            manifest_assets[asset_key] = normalized_rel

    if len(archive_files) + 1 > MAX_BRAND_PACK_FILES:
        raise BrandPackSecurityError(
            f"Export file count ({len(archive_files) + 1}) exceeds limit ({MAX_BRAND_PACK_FILES})"
        )

    sha256_manifest = {
        rel_path: hashlib.sha256(archive_files[rel_path]).hexdigest()
        for rel_path in sorted(archive_files)
    }

    try:
        manifest = BrandPackManifestV1(
            schema_version=BRAND_PACK_SCHEMA_VERSION,
            id=pack_id,
            name=name,
            version=version,
            description=description,
            theme_pack_file="theme_pack.json",
            brand_kit_file=brand_kit_file,
            genre_capsule_file=genre_capsule_file,
            assets=manifest_assets,
            sha256_manifest=sha256_manifest,
        )
    except BrandPackSecurityError:
        raise
    except ValidationError as exc:
        raise BrandPackValidationError(f"Invalid brand pack manifest fields: {exc}") from exc

    archive_files[BRAND_PACK_MANIFEST_FILENAME] = _canonical_json_bytes(
        manifest.model_dump(mode="json")
    )

    total_uncompressed = sum(len(content) for content in archive_files.values())
    if total_uncompressed > MAX_TOTAL_UNCOMPRESSED_BYTES:
        raise BrandPackSecurityError(
            f"Export total uncompressed bytes ({total_uncompressed}) exceeds limit "
            f"({MAX_TOTAL_UNCOMPRESSED_BYTES})"
        )

    out_path = Path(output_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=".brand_pack_export_",
        suffix=".tmp",
        dir=out_path.parent,
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        with zipfile.ZipFile(
            tmp_path,
            "w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=6,
        ) as zf:
            for rel_path in sorted(archive_files):
                raw_bytes = archive_files[rel_path]
                compress_type = zipfile.ZIP_DEFLATED
                if len(raw_bytes) > _RATIO_MIN_BYTES:
                    compressor = zlib.compressobj(
                        level=zlib.Z_DEFAULT_COMPRESSION,
                        wbits=-zlib.MAX_WBITS,
                    )
                    deflated_bytes = compressor.compress(raw_bytes) + compressor.flush()
                    compressed_size = len(deflated_bytes)
                    if len(raw_bytes) / max(1, compressed_size) > MAX_DECOMPRESSION_RATIO:
                        compress_type = zipfile.ZIP_STORED

                zi = zipfile.ZipInfo(
                    filename=rel_path,
                    date_time=_DETERMINISTIC_ZIP_DATE_TIME,
                )
                zi.compress_type = compress_type
                zi.create_system = 3
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
                zf.writestr(zi, raw_bytes)

        zip_bytes_data = tmp_path.read_bytes()
        zip_bytes = len(zip_bytes_data)
        if zip_bytes > MAX_BRAND_PACK_ARCHIVE_BYTES:
            raise BrandPackSecurityError(
                f"Exported archive ({zip_bytes} bytes) exceeds max archive size "
                f"({MAX_BRAND_PACK_ARCHIVE_BYTES} bytes)"
            )
        zip_sha256 = hashlib.sha256(zip_bytes_data).hexdigest()
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "ok": True,
        "zip_path": str(out_path),
        "id": manifest.id,
        "file_count": len(archive_files),
        "zip_bytes": zip_bytes,
        "sha256": zip_sha256,
    }
