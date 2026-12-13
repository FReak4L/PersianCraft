"""Chrome 158 Headless CDP + FFmpeg libx264 deterministic vertical video render backend."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from persiancraft.core.domain import (
    CompositionGraphV1,
    OverlayLayerType,
    PluginKind,
    PluginManifest,
)
from persiancraft.core.security import redact_secrets
from persiancraft.core.settings import Settings
from persiancraft.providers.media.adapters import UserUploadMediaProvider
from persiancraft.providers.render.ass_captions import (
    build_ass_subtitles,
    escape_ffmpeg_ass_path,
    sanitize_ass_overlay_text,
    write_ass_subtitles,
)
from persiancraft.providers.render.plate_mux import (
    HARDENED_FFMPEG_GLOBAL_ARGS,
    hardened_video_input_args,
)

_DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "4gb_safe": {
        "x264_threads": 2,
        "x264_rc_lookahead": 20,
        "x264_preset": "veryfast",
    },
    "6gb_studio": {
        "x264_threads": 3,
        "x264_rc_lookahead": 30,
        "x264_preset": "faster",
    },
}

_ALLOWED_FRAME_FORMATS: frozenset[str] = frozenset({"jpeg", "png"})
_FRAME_FORMAT_TO_VCODEC: dict[str, str] = {
    "jpeg": "mjpeg",
    "png": "png",
}
_ALLOWED_X264_PRESETS: frozenset[str] = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium"}
)
_DEFAULT_PRESET_BY_PROFILE: dict[str, str] = {
    "4gb_safe": "veryfast",
    "6gb_studio": "faster",
}
_DEFAULT_JPEG_QUALITY = 92
_MIN_JPEG_QUALITY = 60
_MAX_JPEG_QUALITY = 100
_DEFAULT_RENDER_TIMEOUT_SECONDS = 300.0
_MAX_RENDER_TIMEOUT_SECONDS = 3600.0
_DEFAULT_PREVIEW_TIMEOUT_SECONDS = 120.0
_GRACEFUL_TERMINATE_WAIT_SECONDS = 3.0
_FFMPEG_GRACEFUL_TERMINATE_SECONDS = 0.8
_FFMPEG_POST_KILL_WAIT_SECONDS = 0.5
_FFMPEG_GROUP_SETTLE_SECONDS = 0.5
_POST_KILL_WAIT_SECONDS = 2.0
_POST_KILL_DRAIN_TIMEOUT_SECONDS = 1.0
_GROUP_SETTLE_WAIT_SECONDS = 1.0
_MAX_PREVIEW_FRAMES = 16
_MAX_CONTACT_SHEET_DIM = 6
_MAX_CONTACT_SHEET_CELLS = 24
_CONTACT_SHEET_RE = re.compile(r"^\s*([1-9]\d?)\s*[xX]\s*([1-9]\d?)\s*$")
_PLAYWRIGHT_REVISION_RE = re.compile(r"chromium[^0-9]*(\d+)")
_PLAYWRIGHT_SYSTEM_CACHE_ROOT = Path("/root/.cache/ms-playwright")
_PREVIEW_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_SKIA_VERSION_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?")
HudMode = Literal["ass_only", "pictex_png", "skia_pipe", "cdp_transparent"]
_ALLOWED_HUD_MODES: frozenset[str] = frozenset(
    {"auto", "ass_only", "pictex_png", "skia_pipe", "cdp_transparent"}
)
_PLATE_ALLOWED_EXTS: frozenset[str] = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".webp"})
_HUD_PNG_ALLOWED_EXTS: frozenset[str] = frozenset({".png", ".webp"})


class VideoPlateRenderError(ValueError):
    """Structured error raised on invalid or failed video_plate render inputs."""

    def __init__(self, message: str, *, code: str = "video_plate_invalid") -> None:
        super().__init__(message)
        self.code = code


def is_skia_version_supported(version_str: str | None) -> bool:
    """Return True only for skia-python >= 144.1 (reject <=138.0 and 144.0)."""
    if not version_str or not isinstance(version_str, str):
        return False
    match = _SKIA_VERSION_RE.match(version_str)
    if match is None:
        return False
    major = int(match.group(1))
    minor = int(match.group(2) or 0)
    return (major, minor) >= (144, 1)


def _installed_package_version(pkg_name: str) -> str | None:
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def resolve_hud_mode(
    requested: str = "auto",
    *,
    skia_available: bool = False,
    skia_version: str | None = None,
    pictex_available: bool = False,
    chrome_available: bool = False,
    has_hud_overlays: bool = True,
) -> HudMode:
    """Resolve effective 2D HUD compositor mode without silent invalid-version fallback."""
    mode = str(requested or "auto").strip().lower()
    if mode not in _ALLOWED_HUD_MODES:
        raise VideoPlateRenderError(
            f"Unsupported hud_mode {requested!r}; expected one of: {sorted(_ALLOWED_HUD_MODES)}",
            code="video_plate_invalid",
        )
    skia_ok = skia_available and (skia_version is None or is_skia_version_supported(skia_version))
    if mode == "skia_pipe":
        if not skia_ok:
            raise VideoPlateRenderError(
                f"hud_mode='skia_pipe' requires skia-python >= 144.1 (got {skia_version!r})",
                code="video_plate_invalid",
            )
        return "skia_pipe"
    if mode == "pictex_png":
        return "pictex_png"
    if mode == "cdp_transparent":
        if not chrome_available:
            raise VideoPlateRenderError(
                "hud_mode='cdp_transparent' requires a Chromium/Chrome binary",
                code="video_plate_invalid",
            )
        return "cdp_transparent"
    if mode == "ass_only":
        return "ass_only"

    if skia_ok:
        return "skia_pipe"
    if pictex_available:
        return "pictex_png"
    if chrome_available and has_hud_overlays:
        return "cdp_transparent"
    return "ass_only"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def ensure_bottom_gradient_scrim_png(
    width: int,
    height: int,
    cache_dir: Path,
    *,
    max_alpha: int = 155,
    scrim_height: int | None = None,
) -> Path:
    """Generate and cache a deterministic static RGBA PNG bottom gradient scrim (stdlib-only)."""
    if width < 2 or height < 16:
        raise ValueError(f"Invalid scrim canvas dimensions: {width}x{height}")
    clamped_alpha = max(0, min(255, int(max_alpha)))
    raw_h = int(scrim_height) if scrim_height is not None else max(16, round(height * 0.38))
    eff_h = max(16, min(height, raw_h))
    if eff_h % 2 != 0 and eff_h < height:
        eff_h += 1

    target_dir = Path(cache_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"bottom_scrim_{int(width)}x{int(eff_h)}_a{clamped_alpha}.png"
    try:
        if out_path.is_file() and out_path.stat().st_size > 32:
            with out_path.open("rb") as fh:
                if fh.read(8) == b"\x89PNG\r\n\x1a\n":
                    return out_path
    except OSError:
        pass

    rows: list[bytes] = []
    denom = float(max(1, eff_h - 1))
    for y in range(eff_h):
        t = y / denom
        if y == 0:
            alpha = 0
        elif y == eff_h - 1:
            alpha = clamped_alpha
        else:
            alpha = int(round(clamped_alpha * (t**1.6)))
        rows.append(b"\x00" + bytes((0, 0, 0, alpha)) * int(width))
    compressed = zlib.compress(b"".join(rows), level=6)
    ihdr = struct.pack(">IIBBBBB", int(width), int(eff_h), 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    staged = target_dir / f".{out_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        staged.write_bytes(png_bytes)
        os.replace(staged, out_path)
    finally:
        staged.unlink(missing_ok=True)
    return out_path


def build_video_plate_ffmpeg_args(
    plate_segments: list[dict[str, Any]],
    output_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    audio_path: Path | None = None,
    audio_stream_copy: bool = False,
    ass_path: Path | None = None,
    fonts_dir: Path | None = None,
    hud_overlays: list[dict[str, Any]] | None = None,
    hud_pipe_input: bool = False,
    hud_pipe_pix_fmt: Literal["rgba", "png"] = "rgba",
    profile: str = "6gb_studio",
    preset: str | None = None,
    bottom_scrim_path: Path | None = None,
    enable_bottom_scrim: bool = False,
    scrim_cache_dir: Path | None = None,
) -> list[str]:
    """Build single-pass Rec. 709 FFmpeg args for video-plate compositing + ASS/HUD."""
    if not plate_segments:
        raise VideoPlateRenderError("At least one video_plate segment is required")
    if width <= 0 or height <= 0 or fps <= 0:
        raise VideoPlateRenderError(f"Invalid canvas geometry {width}x{height}@{fps}")

    prof = _DEFAULT_PROFILES.get(profile, _DEFAULT_PROFILES["6gb_studio"])
    effective_preset = _resolve_x264_preset(profile, prof, preset)
    threads = int(prof.get("x264_threads", 3))
    rc_lookahead = int(prof.get("x264_rc_lookahead", 30))
    keyint = 30 if fps == 60 else (15 if fps == 30 else max(1, fps // 2))
    x264_params = (
        f"threads={threads}:lookahead_threads=1:rc-lookahead={rc_lookahead}:"
        f"keyint={keyint}:min-keyint={keyint}:scenecut=0:ref=3:bframes=2:open-gop=0"
    )

    args: list[str] = ["ffmpeg", "-y", "-xerror", *HARDENED_FFMPEG_GLOBAL_ARGS]
    filter_parts: list[str] = []
    input_idx = 0
    total_dur_ms = 0
    cum_ms = 0
    emitted_frames = 0

    seg_labels: list[str] = []
    for idx, seg in enumerate(plate_segments):
        seg_path = Path(seg["path"])
        seg_dur_ms = max(1, int(seg["duration_ms"]))
        total_dur_ms += seg_dur_ms
        cum_ms += seg_dur_ms
        target_end = round(cum_ms * fps / 1000.0)
        seg_frames = max(1, target_end - emitted_frames)
        emitted_frames += seg_frames
        seg_dur_s = seg_dur_ms / 1000.0
        min_feed_s = max(seg_dur_s, (seg_frames + 1) / fps)
        in_ms = max(0, int(seg.get("in_ms", 0) or 0))
        raw_out_ms = seg.get("out_ms")
        out_ms = int(raw_out_ms) if raw_out_ms is not None else None
        if out_ms is not None and out_ms <= in_ms:
            raise VideoPlateRenderError(
                f"plate_out_ms ({out_ms}) must be > plate_in_ms ({in_ms})",
                code="video_plate_invalid",
            )
        loop_flag = bool(seg.get("loop", True))
        is_image = seg_path.suffix.lower() in _PREVIEW_IMAGE_EXTS

        if is_image:
            args.extend(
                [
                    "-protocol_whitelist",
                    "file,pipe",
                    "-probesize",
                    "2000000",
                    "-analyzeduration",
                    "2000000",
                    "-f",
                    "image2",
                    "-pattern_type",
                    "none",
                    "-framerate",
                    str(fps),
                ]
            )
        else:
            args.extend(hardened_video_input_args(seg_path, default_container="mp4"))
        if in_ms > 0 and not is_image:
            args.extend(["-ss", f"{in_ms / 1000.0:.3f}"])
        if is_image:
            # Always loop still images so loop=False never produces a single 1-frame clip.
            args.extend(["-loop", "1", "-t", f"{min_feed_s:.3f}"])
            needs_pad = False
        elif out_ms is not None:
            window_ms = min(seg_dur_ms, out_ms - in_ms)
            args.extend(["-t", f"{window_ms / 1000.0:.3f}"])
            needs_pad = True
        elif loop_flag:
            args.extend(["-stream_loop", "-1", "-t", f"{min_feed_s:.3f}"])
            needs_pad = False
        else:
            args.extend(["-t", f"{seg_dur_s:.3f}"])
            needs_pad = True
        args.extend(["-i", str(seg_path)])

        pad_dur_s = max(seg_dur_s, seg_frames / fps)
        pad_filter = f",tpad=stop_mode=clone:stop_duration={pad_dur_s:.3f}" if needs_pad else ""
        label = f"[vseg{idx}]"
        filter_parts.append(
            f"[{input_idx}:v]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps={fps}{pad_filter},"
            f"trim=end_frame={seg_frames},setpts=PTS-STARTPTS{label}"
        )
        seg_labels.append(label)
        input_idx += 1

    total_dur_s = max(0.1, total_dur_ms / 1000.0)
    if len(seg_labels) > 1:
        filter_parts.append(f"{''.join(seg_labels)}concat=n={len(seg_labels)}:v=1:a=0[vbase]")
        cur_v = "[vbase]"
    else:
        cur_v = seg_labels[0]

    eff_scrim_path = bottom_scrim_path
    if eff_scrim_path is None and enable_bottom_scrim:
        eff_scrim_path = ensure_bottom_gradient_scrim_png(
            width,
            height,
            scrim_cache_dir or (Path(output_mp4).parent / ".scrim_cache"),
        )
    if eff_scrim_path is not None:
        args.extend(
            [
                "-protocol_whitelist",
                "file,pipe",
                "-probesize",
                "2000000",
                "-analyzeduration",
                "2000000",
                "-f",
                "image2",
                "-pattern_type",
                "none",
                "-framerate",
                "1",
                "-loop",
                "1",
                "-i",
                str(eff_scrim_path),
            ]
        )
        filter_parts.append(
            f"{cur_v}[{input_idx}:v]overlay=0:H-h:format=auto:shortest=1[vscrim]"
        )
        cur_v = "[vscrim]"
        input_idx += 1

    for idx, overlay in enumerate(hud_overlays or ()):
        png_path = Path(overlay["path"])
        start_s = max(0.0, float(overlay.get("start_ms", 0)) / 1000.0)
        end_s = max(start_s + 0.01, float(overlay.get("end_ms", total_dur_ms)) / 1000.0)
        args.extend(
            [
                "-protocol_whitelist",
                "file,pipe",
                "-probesize",
                "2000000",
                "-analyzeduration",
                "2000000",
                "-f",
                "image2",
                "-pattern_type",
                "none",
                "-framerate",
                "1",
                "-loop",
                "1",
                "-i",
                str(png_path),
            ]
        )
        scaled_hud = f"[vhud_s{idx}]"
        next_v = f"[vhud{idx}]"
        filter_parts.append(f"[{input_idx}:v]scale={width}:{height}{scaled_hud}")
        filter_parts.append(
            f"{cur_v}{scaled_hud}overlay=0:0:enable='between(t,{start_s:.3f},{end_s:.3f})':"
            f"shortest=1{next_v}"
        )
        cur_v = next_v
        input_idx += 1

    if hud_pipe_input:
        args.extend(["-protocol_whitelist", "file,pipe"])
        if hud_pipe_pix_fmt == "rgba":
            args.extend(
                [
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgba",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                ]
            )
        else:
            args.extend(
                [
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-framerate",
                    str(fps),
                    "-i",
                    "pipe:0",
                ]
            )
        filter_parts.append(f"{cur_v}[{input_idx}:v]overlay=0:0:shortest=1[vpipe]")
        cur_v = "[vpipe]"
        input_idx += 1

    if ass_path is not None:
        ass_opt = f"ass=filename={escape_ffmpeg_ass_path(ass_path)}:shaping=complex"
        if fonts_dir is not None:
            ass_opt += f":fontsdir={escape_ffmpeg_ass_path(fonts_dir)}"
        filter_parts.append(f"{cur_v}{ass_opt}[vass]")
        cur_v = "[vass]"

    filter_parts.append(
        f"{cur_v}scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709[vout]"
    )

    audio_idx = input_idx
    if audio_path is not None:
        args.extend(
            [
                "-protocol_whitelist",
                "file,pipe",
                "-probesize",
                "2000000",
                "-analyzeduration",
                "2000000",
            ]
        )
        audio_demuxer = _infer_audio_demuxer(audio_path)
        if audio_demuxer is not None:
            args.extend(["-f", audio_demuxer])
            if audio_demuxer == "mov,mp4,m4a,3gp,3g2,mj2":
                args.extend(["-enable_drefs", "0"])
        args.extend(["-i", str(audio_path)])
    else:
        args.extend(
            [
                "-f",
                "lavfi",
                "-t",
                f"{total_dur_s:.3f}",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
            ]
        )

    copy_audio = bool(
        audio_path is not None
        and audio_stream_copy
        and Path(audio_path).suffix.lower() in {".m4a", ".aac"}
    )
    args.extend(
        ["-filter_complex", ";".join(filter_parts), "-map", "[vout]", "-map", f"{audio_idx}:a"]
    )
    args.extend(
        [
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            effective_preset,
            "-crf",
            "20",
            "-g",
            str(keyint),
            "-keyint_min",
            str(keyint),
            "-sc_threshold",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-x264-params",
            x264_params,
            "-maxrate",
            "8M",
            "-bufsize",
            "8M",
        ]
    )
    if copy_audio:
        args.extend(["-c:a", "copy"])
    else:
        args.extend(
            [
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-af",
                "aresample=async=1:first_pts=0,apad",
            ]
        )
    if audio_path is None:
        args.extend(["-t", f"{total_dur_s:.3f}"])
    args.extend(["-movflags", "+faststart", "-shortest", str(output_mp4)])
    return args


def _resolve_and_validate_plate_asset(
    raw_ref: Any,
    *,
    assets_root: Path,
    validator: UserUploadMediaProvider,
    allowed_exts: frozenset[str],
    label: str,
) -> Path:
    if not isinstance(raw_ref, str) or not raw_ref.strip():
        raise VideoPlateRenderError(
            f"Missing required {label} path for video_plate beat",
            code="video_plate_invalid",
        )
    cleaned = raw_ref.strip()
    if cleaned.startswith("/assets/"):
        cleaned = cleaned[len("/assets/") :]
    pre_check = validator.validate_asset(cleaned, {})
    if not pre_check.get("valid"):
        raise VideoPlateRenderError(
            f"Invalid {label} reference {raw_ref!r}: {pre_check.get('errors')}",
            code="video_plate_invalid",
        )
    ext = Path(cleaned).suffix.lower()
    if ext not in allowed_exts:
        raise VideoPlateRenderError(
            f"Unsupported extension {ext!r} for {label}; allowed: {sorted(allowed_exts)}",
            code="video_plate_invalid",
        )
    candidate = (assets_root / cleaned).resolve()
    if not candidate.is_relative_to(assets_root):
        raise VideoPlateRenderError(
            f"{label} escapes assets root: {raw_ref!r}",
            code="video_plate_invalid",
        )
    if not candidate.is_file():
        raise VideoPlateRenderError(
            f"{label} file not found on disk: {cleaned}",
            code="video_plate_invalid",
        )
    size_bytes = candidate.stat().st_size
    if size_bytes <= 0:
        raise VideoPlateRenderError(
            f"{label} file is empty: {cleaned}",
            code="video_plate_invalid",
        )
    size_check = validator.validate_asset(cleaned, {"size_bytes": size_bytes})
    if not size_check.get("valid"):
        raise VideoPlateRenderError(
            f"Invalid {label} file {cleaned}: {size_check.get('errors')}",
            code="video_plate_invalid",
        )
    return candidate


def _coerce_non_neg_ms(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise VideoPlateRenderError(
            f"{label} must be a non-negative number", code="video_plate_invalid"
        )
    val = int(value)
    if val < 0:
        raise VideoPlateRenderError(f"{label} must be >= 0, got {val}", code="video_plate_invalid")
    return val


def _probe_media_duration_ms(
    media_path: Path,
    ffprobe_bin: str | None = None,
    *,
    timeout_seconds: float = 15.0,
) -> int | None:
    ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not ffprobe:
        return None
    if timeout_seconds <= 0:
        raise VideoPlateRenderError(
            f"Timed out before probing duration for '{media_path.name}'",
            code="video_plate_render_failed",
        )
    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffprobe,
                "-v",
                "error",
                *HARDENED_FFMPEG_GLOBAL_ARGS,
                *hardened_video_input_args(media_path, default_container="mp4"),
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=float(timeout_seconds),
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise VideoPlateRenderError(
            f"Failed probing duration for '{media_path.name}': {exc}",
            code="video_plate_invalid",
        ) from exc
    if proc.returncode != 0:
        return None
    raw_val = (proc.stdout or "").strip()
    try:
        dur_s = float(raw_val)
    except ValueError:
        return None
    if dur_s <= 0.0:
        return None
    return int(round(dur_s * 1000.0))


def _skia_snapshot_to_unpremul_rgba(skia: Any, img: Any, width: int, height: int) -> bytes:
    """Convert a Skia image snapshot to unpremultiplied RGBA_8888 bytes when supported."""
    image_info_cls = getattr(skia, "ImageInfo", None)
    color_type = getattr(getattr(skia, "ColorType", None), "kRGBA_8888_ColorType", None)
    alpha_type = getattr(getattr(skia, "AlphaType", None), "kUnpremul_AlphaType", None)
    if (
        image_info_cls is not None
        and color_type is not None
        and alpha_type is not None
        and hasattr(img, "readPixels")
    ):
        make_info = getattr(image_info_cls, "Make", None)
        info = make_info(width, height, color_type, alpha_type) if callable(make_info) else None
        if info is not None:
            buf = bytearray(width * height * 4)
            if img.readPixels(info, buf, width * 4, 0, 0):
                return bytes(buf)
    if hasattr(img, "makeRasterImage"):
        raster = img.makeRasterImage()
        if raster is not None and hasattr(raster, "tobytes"):
            return bytes(raster.tobytes())
    return bytes(img.tobytes())


def _stream_skia_hud_frames(
    stdin_pipe: Any,
    *,
    width: int,
    height: int,
    fps: int,
    total_duration_ms: int,
    beats: Sequence[dict[str, Any]],
    hud_anchors: list[dict[str, Any]] | None = None,
    skia_mod: Any | None = None,
) -> int:
    """Render deterministic unpremultiplied RGBA HUD frames with skia-python to FFmpeg stdin."""
    skia = skia_mod if skia_mod is not None else importlib.import_module("skia")
    frame_count = max(1, math.ceil((max(1, total_duration_ms) / 1000.0) * max(1, fps)))
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    paint = skia.Paint(AntiAlias=True)
    paint.setColor(0xE6D93829)
    paint.setStrokeWidth(3.0)
    expected_bytes = width * height * 4

    for frame_idx in range(frame_count):
        time_ms = (frame_idx / float(max(1, fps))) * 1000.0
        canvas.clear(0x00000000)
        for anchor in hud_anchors or ():
            a_start = float(anchor.get("start_ms", 0))
            a_end = float(anchor.get("end_ms", total_duration_ms))
            if a_start <= time_ms <= a_end:
                x = float(anchor.get("x_px", width * 0.5))
                y = float(anchor.get("y_px", height * 0.4))
                canvas.drawRect(skia.Rect.MakeXYWH(x - 40.0, y - 16.0, 80.0, 32.0), paint)
        for beat in beats:
            b_start = float(beat.get("start_ms", 0))
            b_end = float(beat.get("end_ms", total_duration_ms))
            if b_start <= time_ms <= b_end:
                props = beat.get("scene_props") or {}
                if isinstance(props, dict) and props.get("highlight_part"):
                    canvas.drawRect(skia.Rect.MakeXYWH(48.0, 140.0, 12.0, 48.0), paint)
                break
        img = surface.makeImageSnapshot()
        raw = _skia_snapshot_to_unpremul_rgba(skia, img, width, height)
        if len(raw) > expected_bytes:
            raw = raw[:expected_bytes]
        elif len(raw) < expected_bytes:
            raw = raw + b"\x00" * (expected_bytes - len(raw))
        stdin_pipe.write(raw)

    stdin_pipe.flush()
    stdin_pipe.close()
    return frame_count


def _finite_ms_value(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _positive_int_value(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val > 0 else None
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            return None
        ival = int(val)
        return ival if ival > 0 else None
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned:
            return None
        try:
            fval = float(cleaned)
        except ValueError:
            return None
        if not math.isfinite(fval) or not fval.is_integer():
            return None
        ival = int(fval)
        return ival if ival > 0 else None
    return None


def _resolve_bundle_canvas(bundle_payload: Mapping[str, Any]) -> tuple[int, int, int]:
    """Resolve (width, height, fps) once with precedence composition_graph > graph > canvas."""
    sources: list[Mapping[str, Any]] = []
    for key in ("composition_graph", "graph", "canvas"):
        raw = bundle_payload.get(key)
        if isinstance(raw, Mapping):
            sources.append(raw)

    def _pick(field: str, default: int) -> int:
        for src in sources:
            val = _positive_int_value(src.get(field))
            if val is not None:
                return val
        return default

    return _pick("width", 1080), _pick("height", 1920), _pick("fps", 60)


def _resolve_video_plate_beat_interval(
    beat: Mapping[str, Any],
    beat_cursor_ms: int,
) -> tuple[int, int, int]:
    """Resolve (start_ms, end_ms, next_cursor_ms) using video_plate renderer field precedence."""
    raw_start = _finite_ms_value(beat.get("start_ms"))
    start_ms = max(0, int(round(raw_start))) if raw_start is not None else beat_cursor_ms
    raw_end = _finite_ms_value(beat.get("end_ms"))
    raw_dur = _finite_ms_value(beat.get("duration_ms"))
    if raw_dur is None or raw_dur <= 0:
        raw_dur = _finite_ms_value(beat.get("target_duration_ms"))
    if raw_end is not None and raw_end > start_ms:
        end_ms = int(round(raw_end))
    elif raw_dur is not None and raw_dur > 0:
        end_ms = start_ms + int(round(raw_dur))
    else:
        end_ms = start_ms + 2500
    return start_ms, end_ms, max(beat_cursor_ms, end_ms)


def _compute_video_plate_segment_durations(beats: Sequence[Any] | None) -> list[int]:
    """Compute concatenated video_plate segment durations (ms) matching renderer timing."""
    durations: list[int] = []
    beat_cursor_ms = 0
    for beat in beats or ():
        if not isinstance(beat, Mapping):
            continue
        start_ms, end_ms, beat_cursor_ms = _resolve_video_plate_beat_interval(beat, beat_cursor_ms)
        durations.append(max(1, end_ms - start_ms))
    return durations


def _plan_video_plate_contact_sheet_timestamps(
    segment_durations_ms: Sequence[int],
    tile_count: int,
    *,
    fps: int,
    fallback_total_ms: float | int | None = None,
) -> list[int]:
    """Plan contact-sheet seek timestamps from concatenated video_plate segments."""
    concat_beats: list[dict[str, int]] = []
    cum_ms = 0
    for dur in segment_durations_ms:
        seg_dur = max(1, int(dur))
        concat_beats.append({"start_ms": cum_ms, "end_ms": cum_ms + seg_dur})
        cum_ms += seg_dur
    planned_total = cum_ms if cum_ms > 0 else fallback_total_ms
    return compute_beat_midpoint_timestamps(
        concat_beats or None,
        tile_count,
        total_duration_ms=planned_total,
        fps=fps,
    )


def validate_video_plate_beats(
    beats: Sequence[dict[str, Any]],
    *,
    assets_root: Path,
    composition_layers: Sequence[dict[str, Any]] | None = None,
    require_local_hud_runtime: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], HudMode]:
    """Validate beats, plate files, trim windows, and HUD/overlay layers pre-TTS/FFmpeg."""
    if not beats:
        raise VideoPlateRenderError("Render bundle contains no beats", code="video_plate_invalid")
    resolved_assets = Path(assets_root).resolve()
    validator = UserUploadMediaProvider()
    plate_segments: list[dict[str, Any]] = []
    hud_overlays: list[dict[str, Any]] = []
    requested_hud_mode = "auto"
    ffprobe_bin = shutil.which("ffprobe")
    total_dur_ms = 0
    beat_cursor_ms = 0

    for beat in beats:
        visual_mode = str(beat.get("visual_mode") or "").strip()
        if visual_mode != "video_plate":
            raise VideoPlateRenderError(
                f"beat '{beat.get('id', '?')}' has visual_mode={visual_mode!r}; "
                "all beats must use 'video_plate' for video_plate rendering",
                code="video_plate_invalid",
            )
        raw_props = beat.get("scene_props")
        props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
        if props.get("hud_mode"):
            requested_hud_mode = str(props["hud_mode"])
        raw_refs = beat.get("asset_refs")
        asset_refs: list[Any] = raw_refs if isinstance(raw_refs, list) else []
        raw_plate = props.get("video_plate_url") or (asset_refs[0] if asset_refs else None)
        plate_path = _resolve_and_validate_plate_asset(
            raw_plate,
            assets_root=resolved_assets,
            validator=validator,
            allowed_exts=_PLATE_ALLOWED_EXTS,
            label=f"beat '{beat.get('id', '?')}' video_plate_url",
        )
        in_ms = (
            _coerce_non_neg_ms(props["plate_in_ms"], "plate_in_ms")
            if props.get("plate_in_ms") is not None
            else 0
        )
        out_ms: int | None = None
        if props.get("plate_out_ms") is not None:
            out_ms = _coerce_non_neg_ms(props["plate_out_ms"], "plate_out_ms")
            if out_ms <= in_ms:
                beat_id = beat.get("id", "?")
                raise VideoPlateRenderError(
                    f"beat '{beat_id}' plate_out_ms ({out_ms}) must be > plate_in_ms ({in_ms})",
                    code="video_plate_invalid",
                )
        loop_flag = bool(props.get("plate_loop", True))
        if (
            in_ms > 0
            and (not loop_flag or out_ms is not None)
            and ffprobe_bin is not None
            and plate_path.suffix.lower() not in _PREVIEW_IMAGE_EXTS
        ):
            src_dur_ms = _probe_media_duration_ms(plate_path, ffprobe_bin)
            if src_dur_ms is not None and in_ms >= src_dur_ms:
                raise VideoPlateRenderError(
                    f"beat '{beat.get('id', '?')}' plate_in_ms ({in_ms}) >= "
                    f"source duration ({src_dur_ms}ms)",
                    code="video_plate_invalid",
                )

        start_ms, end_ms, beat_cursor_ms = _resolve_video_plate_beat_interval(beat, beat_cursor_ms)
        seg_dur_ms = max(1, end_ms - start_ms)
        total_dur_ms += seg_dur_ms
        plate_segments.append(
            {
                "path": plate_path,
                "duration_ms": seg_dur_ms,
                "in_ms": in_ms,
                "out_ms": out_ms,
                "loop": loop_flag,
            }
        )
        if props.get("hud_png_ref") is not None:
            hud_path = _resolve_and_validate_plate_asset(
                props["hud_png_ref"],
                assets_root=resolved_assets,
                validator=validator,
                allowed_exts=_HUD_PNG_ALLOWED_EXTS,
                label=f"beat '{beat.get('id', '?')}' hud_png_ref",
            )
            hud_overlays.append({"path": hud_path, "start_ms": start_ms, "end_ms": end_ms})

    has_non_image_overlay = False
    has_required_disclosure = False
    for layer in composition_layers or ():
        if not isinstance(layer, dict) or not bool(layer.get("enabled", True)):
            continue
        layer_id = str(layer.get("id") or "")
        layer_type = str(layer.get("layer_type") or layer.get("type") or "")
        if layer_id == "system_rtl_captions" or layer_type == "system_rtl_captions":
            continue
        raw_img = (
            layer.get("image_path")
            or layer.get("asset_path")
            or layer.get("png_path")
            or layer.get("src")
        )
        if isinstance(raw_img, str) and raw_img.strip():
            ov_path = _resolve_and_validate_plate_asset(
                raw_img,
                assets_root=resolved_assets,
                validator=validator,
                allowed_exts=_HUD_PNG_ALLOWED_EXTS,
                label=f"overlay layer '{layer_id or layer_type}' image",
            )
            tw = layer.get("time_window") or {}
            l_start = int(tw.get("start_ms", 0)) if isinstance(tw, dict) else 0
            l_end = (
                int(tw.get("end_ms", max(total_dur_ms, l_start + 1)))
                if isinstance(tw, dict)
                else max(total_dur_ms, 1)
            )
            hud_overlays.append({"path": ov_path, "start_ms": l_start, "end_ms": l_end})
        else:
            has_non_image_overlay = True
            layer_type_norm = layer_type.strip().lower()
            if (
                "disclosure" in layer_id.lower()
                or "disclosure" in layer_type_norm
                or layer_type_norm == OverlayLayerType.SPONSOR_BANNER.value
                or bool(layer.get("required"))
                or bool(layer.get("is_paid_promotion"))
            ):
                has_required_disclosure = True

    req_norm = str(requested_hud_mode or "auto").strip().lower()
    skia_ver = _installed_package_version("skia-python")
    chrome_ok = resolve_chrome_binary() is not None
    if require_local_hud_runtime:
        if has_non_image_overlay and req_norm == "auto" and chrome_ok:
            hud_mode: HudMode = "cdp_transparent"
        else:
            hud_mode = resolve_hud_mode(
                req_norm,
                skia_available=skia_ver is not None,
                skia_version=skia_ver,
                pictex_available=bool(hud_overlays),
                chrome_available=chrome_ok,
                has_hud_overlays=bool(hud_overlays) or has_non_image_overlay,
            )
        if has_required_disclosure and hud_mode != "cdp_transparent":
            raise VideoPlateRenderError(
                "Required non-image ad_disclosure overlay layer requires cdp_transparent "
                "(Chromium/Chrome) or an image asset",
                code="video_plate_invalid",
            )
    else:
        if has_non_image_overlay and req_norm == "auto":
            hud_mode = "cdp_transparent"
        else:
            hud_mode = resolve_hud_mode(
                req_norm,
                skia_available=req_norm == "skia_pipe",
                skia_version=None,
                pictex_available=bool(hud_overlays),
                chrome_available=(req_norm == "cdp_transparent") or has_non_image_overlay,
                has_hud_overlays=bool(hud_overlays) or has_non_image_overlay,
            )
        if has_required_disclosure and hud_mode != "cdp_transparent":
            raise VideoPlateRenderError(
                "Required non-image ad_disclosure overlay layer requires cdp_transparent "
                "(Chromium/Chrome) or an image asset",
                code="video_plate_invalid",
            )
    return plate_segments, hud_overlays, hud_mode


def _is_executable_file(candidate: Path) -> bool:
    try:
        return candidate.is_file() and os.access(candidate, os.X_OK)
    except OSError:
        return False


def _resolve_candidate_binary(raw: str | None) -> Path | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    path = Path(cleaned)
    if _is_executable_file(path):
        return path.resolve()
    if "/" not in cleaned and "\\" not in cleaned:
        found = shutil.which(cleaned)
        if found:
            found_path = Path(found)
            if _is_executable_file(found_path):
                return found_path.resolve()
    return None


def _playwright_revision_sort_key(path: Path) -> tuple[int, str]:
    match = _PLAYWRIGHT_REVISION_RE.search(str(path))
    rev = int(match.group(1)) if match else -1
    return (rev, str(path))


def resolve_chrome_binary(explicit: str | None = None) -> Path | None:
    """Discover a real executable Chromium/Chrome binary across env, PATH, and Playwright cache."""
    # 1. Explicit override, PERSIANCRAFT_CHROME_BIN, CHROME_PATH
    for raw in (
        explicit,
        os.environ.get("PERSIANCRAFT_CHROME_BIN"),
        os.environ.get("CHROME_PATH"),
    ):
        resolved = _resolve_candidate_binary(raw)
        if resolved is not None:
            return resolved

    # 2. Standard system binaries on PATH
    for name in ("chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            candidate = Path(found)
            if _is_executable_file(candidate):
                return candidate.resolve()

    # 3. Playwright browser cache globs (newest revision wins)
    cache_roots: list[Path] = []
    home_cache = Path.home() / ".cache" / "ms-playwright"
    cache_roots.append(home_cache)
    if home_cache != _PLAYWRIGHT_SYSTEM_CACHE_ROOT:
        cache_roots.append(_PLAYWRIGHT_SYSTEM_CACHE_ROOT)

    for root in cache_roots:
        if not root.is_dir():
            continue
        try:
            matches = list(root.glob("chromium*/chrome-linux*/chrome"))
        except OSError:
            continue
        for match in sorted(matches, key=_playwright_revision_sort_key, reverse=True):
            if _is_executable_file(match):
                return match.resolve()

    return None


def _validate_preview_timestamps(
    preview_frames: Sequence[int] | str | None,
) -> list[int]:
    """Validate preview frame timestamps (non-negative integer milliseconds)."""
    if preview_frames is None:
        return []

    raw_items: list[Any]
    if isinstance(preview_frames, str):
        stripped = preview_frames.strip()
        if not stripped:
            return []
        raw_items = [part.strip() for part in stripped.split(",")]
    else:
        raw_items = list(preview_frames)

    if len(raw_items) > _MAX_PREVIEW_FRAMES:
        raise ValueError(
            f"Too many preview_frames ({len(raw_items)}); maximum allowed is {_MAX_PREVIEW_FRAMES}"
        )

    validated: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid preview frame timestamp: {item!r}")
        if isinstance(item, int):
            ms = item
        elif isinstance(item, str):
            if not re.fullmatch(r"\d+", item):
                raise ValueError(
                    f"Invalid preview frame timestamp {item!r}; expected non-negative integer ms"
                )
            ms = int(item)
        else:
            raise ValueError(
                f"Invalid preview frame timestamp {item!r}; expected non-negative integer ms"
            )
        if ms < 0:
            raise ValueError(f"Preview frame timestamp must be >= 0, got {ms}")
        validated.append(ms)
    return validated


def compute_beat_midpoint_timestamps(
    beats: Sequence[Mapping[str, Any]] | None,
    tile_count: int,
    *,
    total_duration_ms: float | int | None = None,
    fps: int = 60,
) -> list[int]:
    """Compute exact tile_count contact-sheet capture timestamps matching cdp_pipe.mjs."""
    safe_count = max(1, int(tile_count))
    safe_fps = max(1, int(fps or 60))
    frame_step_ms = 1000.0 / float(safe_fps)
    beat_list = [b for b in (beats or ()) if isinstance(b, Mapping)]

    if (
        isinstance(total_duration_ms, (int, float))
        and not isinstance(total_duration_ms, bool)
        and math.isfinite(total_duration_ms)
        and total_duration_ms > 0
    ):
        safe_total = float(total_duration_ms)
    else:
        est_cursor = 0.0
        for b in beat_list:
            rs = b.get("start_ms")
            re_ms = b.get("end_ms")
            rd = b.get("duration_ms")
            if (
                isinstance(rs, (int, float))
                and not isinstance(rs, bool)
                and isinstance(re_ms, (int, float))
                and not isinstance(re_ms, bool)
                and math.isfinite(rs)
                and math.isfinite(re_ms)
                and re_ms > rs
                and rs >= 0
            ):
                est_cursor = max(est_cursor + (float(re_ms) - float(rs)), float(re_ms))
            elif (
                isinstance(rd, (int, float))
                and not isinstance(rd, bool)
                and math.isfinite(rd)
                and rd > 0
            ):
                est_cursor += float(rd)
        safe_total = est_cursor if est_cursor > 0 else 5000.0

    # Mirror renderer/scenes/registry.mjs:normalizeBeats for interval inference.
    raw_midpoints: list[int] = []
    cursor_ms = 0.0
    for idx, beat in enumerate(beat_list):
        raw_start = beat.get("start_ms")
        raw_end = beat.get("end_ms")
        start_ms = (
            max(0.0, float(raw_start))
            if (
                isinstance(raw_start, (int, float))
                and not isinstance(raw_start, bool)
                and math.isfinite(raw_start)
            )
            else cursor_ms
        )
        raw_dur = beat.get("duration_ms")
        if (
            isinstance(raw_end, (int, float))
            and not isinstance(raw_end, bool)
            and math.isfinite(raw_end)
            and float(raw_end) > start_ms
        ):
            end_ms = float(raw_end)
        elif (
            isinstance(raw_dur, (int, float))
            and not isinstance(raw_dur, bool)
            and math.isfinite(raw_dur)
            and float(raw_dur) > 0
        ):
            end_ms = start_ms + float(raw_dur)
        else:
            remaining = max(500.0, safe_total - start_ms)
            remaining_count = max(1, len(beat_list) - idx)
            end_ms = start_ms + float(math.floor(remaining / remaining_count + 0.5))
        cursor_ms = end_ms
        raw_midpoints.append(math.floor(start_ms + 0.5 * (end_ms - start_ms) + 0.5))

    max_capture_ms = max(0.0, safe_total - frame_step_ms)
    max_cap_int = max(0, int(max_capture_ms))

    unique_mids: list[int] = []
    seen_mids: set[int] = set()
    for mid in raw_midpoints:
        clamped = min(max_cap_int, max(0, int(mid)))
        if clamped not in seen_mids:
            seen_mids.add(clamped)
            unique_mids.append(clamped)

    if not unique_mids:
        if safe_count == 1:
            return [math.floor(max_capture_ms * 0.5 + 0.5)]
        return [
            math.floor((idx / float(safe_count - 1)) * max_capture_ms + 0.5)
            for idx in range(safe_count)
        ]

    if len(unique_mids) == safe_count:
        return unique_mids

    if len(unique_mids) > safe_count:
        if safe_count == 1:
            return [unique_mids[len(unique_mids) // 2]]
        last_idx = len(unique_mids) - 1
        return [
            unique_mids[math.floor(idx * last_idx / float(safe_count - 1) + 0.5)]
            for idx in range(safe_count)
        ]

    chosen: set[int] = set(unique_mids)
    for grid_n in (safe_count, safe_count * 2, safe_count * 4):
        if len(chosen) >= safe_count:
            break
        for idx in range(grid_n):
            cand = math.floor((idx / float(max(1, grid_n - 1))) * max_capture_ms + 0.5)
            if cand not in chosen:
                chosen.add(cand)
                if len(chosen) >= safe_count:
                    break
    out = sorted(chosen)
    while len(out) < safe_count:
        out.append(out[-1] if out else 0)
        out.sort()
    return out[:safe_count]


def _validate_contact_sheet(contact_sheet: str | tuple[int, int] | None) -> str | None:
    """Validate contact-sheet grid specification (`<cols>x<rows>`)."""
    if contact_sheet is None:
        return None

    if isinstance(contact_sheet, tuple):
        if len(contact_sheet) != 2:
            raise ValueError(
                f"Invalid contact_sheet tuple {contact_sheet!r}; expected (cols, rows)"
            )
        cols, rows = contact_sheet
        if (
            isinstance(cols, bool)
            or isinstance(rows, bool)
            or not isinstance(cols, int)
            or not isinstance(rows, int)
        ):
            raise ValueError(
                f"Invalid contact_sheet dimensions {contact_sheet!r}; expected positive integers"
            )
    elif isinstance(contact_sheet, str):
        match = _CONTACT_SHEET_RE.fullmatch(contact_sheet)
        if not match:
            raise ValueError(
                f"Invalid contact_sheet {contact_sheet!r}; expected '<cols>x<rows>' (e.g. '3x2')"
            )
        cols, rows = int(match.group(1)), int(match.group(2))
    else:
        raise ValueError(f"Invalid contact_sheet type: {type(contact_sheet).__name__}")

    if not (1 <= cols <= _MAX_CONTACT_SHEET_DIM and 1 <= rows <= _MAX_CONTACT_SHEET_DIM):
        raise ValueError(
            f"contact_sheet dimensions {cols}x{rows} out of bounds "
            f"(1..{_MAX_CONTACT_SHEET_DIM} per axis)"
        )
    if cols * rows > _MAX_CONTACT_SHEET_CELLS:
        raise ValueError(
            f"contact_sheet cell count {cols * rows} exceeds maximum {_MAX_CONTACT_SHEET_CELLS}"
        )
    return f"{cols}x{rows}"


def _write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON payload via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def _compute_render_timeout(
    bundle_payload: dict[str, Any],
    timeout_seconds: float | None,
) -> float:
    """Determine subprocess timeout (default 300s, scaled up for longform videos)."""
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")
        return float(timeout_seconds)

    raw_dur: Any = None
    graph = bundle_payload.get("composition_graph")
    if isinstance(graph, dict):
        raw_dur = graph.get("total_duration_ms")
    if raw_dur is None:
        canvas = bundle_payload.get("canvas")
        if isinstance(canvas, dict):
            raw_dur = canvas.get("total_duration_ms")
    if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool) and raw_dur > 60_000:
        scaled = (float(raw_dur) / 1000.0) * 5.0 + 120.0
        return min(_MAX_RENDER_TIMEOUT_SECONDS, max(_DEFAULT_RENDER_TIMEOUT_SECONDS, scaled))
    return _DEFAULT_RENDER_TIMEOUT_SECONDS


def _build_chrome_subprocess_env(chrome_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    chrome_str = str(chrome_path)
    env["PERSIANCRAFT_CHROME_BIN"] = chrome_str
    env["CHROME_BIN"] = chrome_str
    geteuid = getattr(os, "geteuid", None)
    if callable(geteuid) and geteuid() == 0:
        env.setdefault("PERSIANCRAFT_CHROME_NO_SANDBOX", "1")
    return env


def _signal_proc_tree(proc: subprocess.Popen[Any], sig: int) -> None:
    """Signal isolated POSIX process group; fall back to direct signal only if group fails."""
    group_signaled = False
    if os.name == "posix":
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            try:
                os.killpg(pid, sig)
                group_signaled = True
            except OSError:
                pass
    if group_signaled and sig == signal.SIGTERM:
        return
    with contextlib.suppress(OSError):
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()


def _wait_for_proc_group_exit(pid: int | None, timeout_seconds: float) -> None:
    """Bounded poll until POSIX process group ``pid`` has no surviving descendants."""
    if os.name != "posix" or not isinstance(pid, int) or pid <= 0:
        return
    deadline = time.monotonic() + max(0.0, float(timeout_seconds))
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
        except OSError:
            return
        time.sleep(0.05)


def _close_proc_pipes(proc: subprocess.Popen[Any]) -> None:
    for pipe in (
        getattr(proc, "stdin", None),
        getattr(proc, "stdout", None),
        getattr(proc, "stderr", None),
    ):
        if pipe is not None:
            with contextlib.suppress(OSError, ValueError):
                pipe.close()


def _run_cdp_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_seconds: float,
    timeout_label: str,
) -> subprocess.CompletedProcess[str]:
    """Run cdp_pipe.mjs with process-group SIGTERM -> 3s wait -> SIGKILL & bounded drain."""
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": env,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
    raw_pid = getattr(proc, "pid", None)
    pid = raw_pid if isinstance(raw_pid, int) and raw_pid > 0 else None
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _signal_proc_tree(proc, signal.SIGTERM)
        try:
            stdout_tail, stderr_tail = proc.communicate(timeout=_GRACEFUL_TERMINATE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            _signal_proc_tree(proc, signal.SIGKILL)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=_POST_KILL_WAIT_SECONDS)
            _wait_for_proc_group_exit(pid, _GROUP_SETTLE_WAIT_SECONDS)
            try:
                stdout_tail, stderr_tail = proc.communicate(
                    timeout=_POST_KILL_DRAIN_TIMEOUT_SECONDS
                )
            except subprocess.TimeoutExpired:
                _close_proc_pipes(proc)
                stdout_tail, stderr_tail = "", ""
        _wait_for_proc_group_exit(pid, _GROUP_SETTLE_WAIT_SECONDS)
        detail = redact_secrets((stderr_tail or stdout_tail or "").strip()[-800:])
        msg = redact_secrets(f"{timeout_label} timed out after {timeout_seconds:.1f}s")
        if detail:
            msg = f"{msg}: {detail}"
        raise RuntimeError(msg) from exc
    except BaseException:
        _signal_proc_tree(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=_GRACEFUL_TERMINATE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            _signal_proc_tree(proc, signal.SIGKILL)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=_POST_KILL_WAIT_SECONDS)
        _wait_for_proc_group_exit(pid, _GROUP_SETTLE_WAIT_SECONDS)
        _close_proc_pipes(proc)
        raise
    return subprocess.CompletedProcess(
        args=cmd,
        returncode=int(proc.returncode if proc.returncode is not None else 1),
        stdout=stdout or "",
        stderr=stderr or "",
    )


def _run_ffmpeg_subprocess(
    cmd: list[str],
    *,
    timeout_seconds: float,
    label: str,
) -> tuple[int, str, str]:
    """Run FFmpeg with process-group cleanup on timeout/cancellation and bounded pipe drain."""
    if timeout_seconds <= 0:
        raise VideoPlateRenderError(
            f"{label} timed out before launch (remaining budget <= 0s)",
            code="video_plate_render_failed",
        )
    popen_kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    proc = subprocess.Popen(cmd, **popen_kwargs)  # noqa: S603
    raw_pid = getattr(proc, "pid", None)
    pid = raw_pid if isinstance(raw_pid, int) and raw_pid > 0 else None
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _signal_proc_tree(proc, signal.SIGTERM)
        try:
            stdout_tail, stderr_tail = proc.communicate(
                timeout=_FFMPEG_GRACEFUL_TERMINATE_SECONDS
            )
        except subprocess.TimeoutExpired:
            _signal_proc_tree(proc, signal.SIGKILL)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=_FFMPEG_POST_KILL_WAIT_SECONDS)
            _wait_for_proc_group_exit(pid, _FFMPEG_GROUP_SETTLE_SECONDS)
            try:
                stdout_tail, stderr_tail = proc.communicate(
                    timeout=_FFMPEG_POST_KILL_WAIT_SECONDS
                )
            except subprocess.TimeoutExpired:
                _close_proc_pipes(proc)
                stdout_tail, stderr_tail = "", ""
        _wait_for_proc_group_exit(pid, _FFMPEG_GROUP_SETTLE_SECONDS)
        detail = redact_secrets((stderr_tail or stdout_tail or "").strip()[-800:])
        msg = redact_secrets(f"{label} timed out after {timeout_seconds:.1f}s")
        if detail:
            msg = f"{msg}: {detail}"
        raise VideoPlateRenderError(msg, code="video_plate_render_failed") from exc
    except BaseException:
        _signal_proc_tree(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=_FFMPEG_GRACEFUL_TERMINATE_SECONDS)
        except subprocess.TimeoutExpired:
            _signal_proc_tree(proc, signal.SIGKILL)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=_FFMPEG_POST_KILL_WAIT_SECONDS)
        _wait_for_proc_group_exit(pid, _FFMPEG_GROUP_SETTLE_SECONDS)
        _close_proc_pipes(proc)
        raise
    return (
        int(proc.returncode if proc.returncode is not None else 1),
        stdout or "",
        stderr or "",
    )


def _collect_preview_images(output_path: Path, stdout_text: str) -> list[Path]:
    """Collect non-empty generated preview/contact-sheet image paths from disk & stdout JSON."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            return
        if resolved not in seen and resolved.is_file() and resolved.stat().st_size > 0:
            seen.add(resolved)
            candidates.append(resolved)

    if output_path.is_file():
        _add(output_path)
    elif output_path.is_dir():
        for child in sorted(output_path.iterdir()):
            if child.suffix.lower() in _PREVIEW_IMAGE_EXTS:
                _add(child)

    if stdout_text.strip():
        try:
            parsed = json.loads(stdout_text.strip().splitlines()[-1])
        except ValueError:
            try:
                parsed = json.loads(stdout_text)
            except ValueError:
                parsed = None
        if isinstance(parsed, dict):
            for key in ("output_path", "contact_sheet", "contact_sheet_path"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    _add(Path(val))
            for key in ("images", "frames", "output_paths", "preview_paths"):
                seq = parsed.get(key)
                if isinstance(seq, list):
                    for item in seq:
                        if isinstance(item, str) and item.strip():
                            _add(Path(item))
                        elif isinstance(item, dict):
                            for subk in ("path", "output_path", "file"):
                                subval = item.get(subk)
                                if isinstance(subval, str) and subval.strip():
                                    _add(Path(subval))
    return candidates


def _validate_frame_format(frame_format: str) -> str:
    if not isinstance(frame_format, str) or frame_format not in _ALLOWED_FRAME_FORMATS:
        raise ValueError(
            f"Unsupported frame_format {frame_format!r}; expected one of: jpeg, png"
        )
    return frame_format


def _validate_jpeg_quality(jpeg_quality: int) -> int:
    if (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not (_MIN_JPEG_QUALITY <= jpeg_quality <= _MAX_JPEG_QUALITY)
    ):
        raise ValueError(
            f"Invalid jpeg_quality {jpeg_quality!r}; expected integer in "
            f"{_MIN_JPEG_QUALITY}..{_MAX_JPEG_QUALITY}"
        )
    return jpeg_quality


def _resolve_x264_preset(profile: str, prof: dict[str, Any], preset: str | None) -> str:
    candidate = (
        preset
        if preset is not None
        else prof.get("x264_preset", _DEFAULT_PRESET_BY_PROFILE.get(profile, "faster"))
    )
    if not isinstance(candidate, str) or candidate not in _ALLOWED_X264_PRESETS:
        raise ValueError(
            f"Unsupported x264 preset {candidate!r}; expected one of: "
            "ultrafast, superfast, veryfast, faster, fast, medium"
        )
    return candidate


_AUDIO_DEMUXER_BY_EXT: dict[str, str] = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".opus": "ogg",
    ".aac": "aac",
    ".flac": "flac",
    ".m4a": "mov,mp4,m4a,3gp,3g2,mj2",
    ".mp4": "mov,mp4,m4a,3gp,3g2,mj2",
    ".webm": "matroska,webm",
    ".mkv": "matroska,webm",
}


def _infer_audio_demuxer(audio_path: Path) -> str | None:
    """Infer an explicit FFmpeg demuxer name from an audio file suffix."""
    return _AUDIO_DEMUXER_BY_EXT.get(Path(audio_path).suffix.lower())


class Chrome158CdpFfmpegBackend:
    """Deterministic BeginFrame Chrome 158 CDP + FFmpeg libx264 BT.709 render backend."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.manifest = PluginManifest(
            id="chrome158_cdp_ffmpeg",
            kind=PluginKind.RENDER,
            name="Chrome 158 CDP + FFmpeg x264 Backend",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=1700,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "cdp_begin_frame",
                "1080x1920",
                "30fps",
                "60fps",
                "libx264_bt709",
                "hook_ab_gop_splice",
            ],
            config={
                "default_profile": self._settings.runtime_profile,
                "maxrate": "8M",
                "bufsize": "8M",
            },
            description="Renders deterministic frames via Chrome CDP and encodes MP4 via FFmpeg.",
        )

    def _resolve_cdp_pipe_script(self) -> Path:
        primary = self._settings.base_dir / "renderer" / "engine" / "cdp_pipe.mjs"
        if primary.is_file():
            return primary
        fallback = Path(__file__).resolve().parents[3] / "renderer" / "engine" / "cdp_pipe.mjs"
        return fallback if fallback.is_file() else primary

    def healthcheck(self) -> dict[str, Any]:
        node_bin = shutil.which("node")
        ffmpeg_bin = shutil.which("ffmpeg")
        cdp_pipe_path = self._resolve_cdp_pipe_script()
        chrome_path = resolve_chrome_binary()

        node_ok = node_bin is not None
        ffmpeg_ok = ffmpeg_bin is not None
        cdp_pipe_ok = cdp_pipe_path.is_file()
        chrome_ok = chrome_path is not None

        return {
            "ok": bool(node_ok and ffmpeg_ok),
            "default_profile": self.manifest.config.get("default_profile", "6gb_studio"),
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "requires_subprocess": True,
            "live_render_ready": bool(node_ok and ffmpeg_ok and cdp_pipe_ok and chrome_ok),
            "chromium_available": chrome_ok,
            "chromium_path": str(chrome_path) if chrome_path else None,
            "node_available": node_ok,
            "ffmpeg_available": ffmpeg_ok,
            "cdp_pipe_available": cdp_pipe_ok,
        }

    def _load_profile(self, profile: str) -> dict[str, Any]:
        cfg_path = self._settings.resolved_config_dir() / "runtime_profiles.json"
        if cfg_path.is_file():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                profiles = raw.get("profiles", raw)
                if isinstance(profiles, dict) and isinstance(profiles.get(profile), dict):
                    return profiles[profile]
            except (OSError, ValueError):
                pass
        return _DEFAULT_PROFILES.get(profile, _DEFAULT_PROFILES["6gb_studio"])

    def build_ffmpeg_args(
        self,
        graph: CompositionGraphV1,
        audio_path: Path,
        output_path: Path,
        *,
        profile: str = "6gb_studio",
        audio_stream_copy: bool = False,
        frame_format: str = "jpeg",
        preset: str | None = None,
        source_width: int | None = None,
        source_height: int | None = None,
    ) -> list[str]:
        """Build shell=False FFmpeg args with closed 0.5s GOP, BT.709, 48kHz AAC, NO editlist 0."""
        validated_format = _validate_frame_format(frame_format)
        vcodec = _FRAME_FORMAT_TO_VCODEC[validated_format]
        prof = self._load_profile(profile)
        effective_preset = _resolve_x264_preset(profile, prof, preset)
        threads = int(prof.get("x264_threads", 3))
        rc_lookahead = int(prof.get("x264_rc_lookahead", 30))

        # 0.5-second closed GOP: 30 frames @60fps, 15 frames @30fps
        keyint = 30 if graph.fps == 60 else (15 if graph.fps == 30 else max(1, graph.fps // 2))
        x264_params = (
            f"threads={threads}:lookahead_threads=1:rc-lookahead={rc_lookahead}:"
            f"keyint={keyint}:min-keyint={keyint}:scenecut=0:ref=3:bframes=2:open-gop=0"
        )

        # Skip redundant Lanczos resize when CDP viewport matches output dimensions.
        eff_src_w = source_width if source_width is not None else graph.width
        eff_src_h = source_height if source_height is not None else graph.height
        if eff_src_w != graph.width or eff_src_h != graph.height:
            vf_filter = (
                f"scale={graph.width}:{graph.height}:flags=lanczos:"
                "out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
            )
        else:
            vf_filter = (
                "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
            )

        # IMPORTANT: STRICTLY NO "-use_editlist 0" so AAC priming delay stays in sync!
        # Stdin video format matches renderer/engine/cdp_pipe.mjs (`image2pipe` + `mjpeg`|`png`).
        # Lock protocol_whitelist to file,pipe before each input and pin audio demuxer.
        args: list[str] = [
            "ffmpeg",
            "-y",
            *HARDENED_FFMPEG_GLOBAL_ARGS,
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "image2pipe",
            "-vcodec",
            vcodec,
            "-framerate",
            str(graph.fps),
            "-i",
            "pipe:0",
            "-protocol_whitelist",
            "file,pipe",
        ]
        audio_demuxer = _infer_audio_demuxer(audio_path)
        if audio_demuxer is not None:
            args.extend(["-f", audio_demuxer])

        copy_audio = (
            audio_stream_copy and Path(audio_path).suffix.lower() in {".m4a", ".aac"}
        )
        args.extend(
            [
                "-i",
                str(audio_path),
                "-vf",
                vf_filter,
                "-c:v",
                "libx264",
                "-preset",
                effective_preset,
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-x264-params",
                x264_params,
                "-maxrate",
                "8M",
                "-bufsize",
                "8M",
            ]
        )
        if copy_audio:
            args.extend(["-c:a", "copy"])
        else:
            args.extend(
                [
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-af",
                    "aresample=async=1:first_pts=0,apad",
                ]
            )
        args.extend(
            [
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_path),
            ]
        )
        return args

    def build_cdp_pipe_cli_args(
        self,
        bundle_path: Path,
        output_path: Path,
        *,
        profile: str | None = None,
        audio_path: Path | None = None,
        assets_root: Path | None = None,
        audio_stream_copy: bool = False,
        frame_format: str = "jpeg",
        jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
        preset: str | None = None,
        port: int = 0,
        dry_run: bool = False,
    ) -> list[str]:
        """Build validated CLI arguments for invoking renderer/engine/cdp_pipe.mjs."""
        effective_profile = profile or self._settings.runtime_profile
        prof = self._load_profile(effective_profile)
        validated_format = _validate_frame_format(frame_format)
        validated_quality = _validate_jpeg_quality(jpeg_quality)
        effective_preset = _resolve_x264_preset(effective_profile, prof, preset)

        cli_args: list[str] = [
            "--bundle",
            str(bundle_path),
            "--output",
            str(output_path),
            "--profile",
            effective_profile,
            "--frame-format",
            validated_format,
            "--jpeg-quality",
            str(validated_quality),
            "--preset",
            effective_preset,
        ]
        if port > 0:
            cli_args.extend(["--port", str(port)])
        if audio_path is not None:
            cli_args.extend(["--audio", str(audio_path)])
        if assets_root is not None:
            cli_args.extend(["--assets-root", str(assets_root)])
        if audio_stream_copy:
            cli_args.append("--audio-copy-verified")
        if dry_run:
            cli_args.append("--dry-run")
        return cli_args

    def execute_render_bundle(
        self,
        bundle_payload: dict[str, Any],
        output_mp4: Path,
        *,
        bundle_path: Path | None = None,
        audio_path: Path | None = None,
        assets_root: Path | None = None,
        profile: str | None = None,
        audio_stream_copy: bool = False,
        frame_format: str = "jpeg",
        jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
        preset: str | None = None,
        port: int = 0,
        chrome_bin: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Atomically persist bundle JSON and execute live CDP -> FFmpeg MP4 render."""
        effective_timeout = _compute_render_timeout(bundle_payload, timeout_seconds)
        node_bin = shutil.which("node")
        if not node_bin:
            raise RuntimeError("Node.js binary ('node') is required for live CDP rendering")

        cdp_pipe_path = self._resolve_cdp_pipe_script()
        if not cdp_pipe_path.is_file():
            raise RuntimeError(f"CDP render script not found: {cdp_pipe_path}")

        chrome_path = resolve_chrome_binary(chrome_bin)
        if chrome_path is None:
            raise RuntimeError(
                "No executable Chromium/Chrome binary found. Install Chromium or set "
                "PERSIANCRAFT_CHROME_BIN / CHROME_PATH."
            )

        resolved_output = Path(output_mp4).resolve()
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        resolved_bundle = (
            Path(bundle_path).resolve()
            if bundle_path is not None
            else (resolved_output.parent / "render_bundle.json")
        )
        _write_json_atomic(resolved_bundle, bundle_payload)

        cli_args = self.build_cdp_pipe_cli_args(
            resolved_bundle,
            resolved_output,
            profile=profile,
            audio_path=audio_path,
            assets_root=assets_root,
            audio_stream_copy=audio_stream_copy,
            frame_format=frame_format,
            jpeg_quality=jpeg_quality,
            preset=preset,
            port=port,
            dry_run=False,
        )
        cmd = [node_bin, str(cdp_pipe_path), *cli_args]
        env = _build_chrome_subprocess_env(chrome_path)

        t0 = time.monotonic()
        proc = _run_cdp_subprocess(
            cmd,
            env=env,
            timeout_seconds=effective_timeout,
            timeout_label=f"Live CDP render for {resolved_output}",
        )
        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))

        if proc.returncode != 0:
            stderr_tail = redact_secrets((proc.stderr or proc.stdout or "").strip()[-1500:])
            raise RuntimeError(
                f"Live CDP render failed with exit code {proc.returncode}: {stderr_tail}"
            )

        if not resolved_output.is_file() or resolved_output.stat().st_size <= 0:
            raise RuntimeError(
                f"Live CDP render exited 0 but produced missing/empty MP4: {resolved_output}"
            )

        return {
            "output_mp4": str(resolved_output),
            "bundle_path": str(resolved_bundle),
            "bytes": resolved_output.stat().st_size,
            "elapsed_ms": elapsed_ms,
            "chrome_path": str(chrome_path),
        }

    def execute_preview_frames(
        self,
        bundle_payload: dict[str, Any],
        output_path: Path,
        *,
        preview_frames: Sequence[int] | str | None = None,
        contact_sheet: str | tuple[int, int] | None = None,
        bundle_path: Path | None = None,
        assets_root: Path | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
        port: int = 0,
        chrome_bin: str | None = None,
        timeout_seconds: float = _DEFAULT_PREVIEW_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Render selected preview frames and/or a contact-sheet image via cdp_pipe.mjs."""
        validated_timestamps = _validate_preview_timestamps(preview_frames)
        validated_sheet = _validate_contact_sheet(contact_sheet)
        if not validated_timestamps and validated_sheet is None:
            raise ValueError("At least one of preview_frames or contact_sheet must be provided")

        validated_format = _validate_frame_format(frame_format)
        validated_quality = _validate_jpeg_quality(jpeg_quality)
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")

        node_bin = shutil.which("node")
        if not node_bin:
            raise RuntimeError("Node.js binary ('node') is required for preview frame rendering")

        cdp_pipe_path = self._resolve_cdp_pipe_script()
        if not cdp_pipe_path.is_file():
            raise RuntimeError(f"CDP render script not found: {cdp_pipe_path}")

        chrome_path = resolve_chrome_binary(chrome_bin)
        if chrome_path is None:
            raise RuntimeError(
                "No executable Chromium/Chrome binary found. Install Chromium or set "
                "PERSIANCRAFT_CHROME_BIN / CHROME_PATH."
            )

        resolved_output = Path(output_path).resolve()
        if resolved_output.is_dir():
            default_ext = ".png" if validated_format == "png" else ".jpg"
            default_name = (
                f"contact_sheet{default_ext}"
                if validated_sheet is not None
                else f"preview{default_ext}"
            )
            target_file = resolved_output / default_name
        else:
            resolved_output.parent.mkdir(parents=True, exist_ok=True)
            target_file = resolved_output

        resolved_bundle = (
            Path(bundle_path).resolve()
            if bundle_path is not None
            else (target_file.parent / "preview_bundle.json")
        )
        _write_json_atomic(resolved_bundle, bundle_payload)

        # cdp_pipe.mjs keeps --preview-frames and --contact-sheet separate per invocation.
        invocations: list[tuple[list[str], Path]] = []
        base_args: list[str] = [
            "--bundle",
            str(resolved_bundle),
            "--frame-format",
            validated_format,
            "--jpeg-quality",
            str(validated_quality),
        ]
        if port > 0:
            base_args.extend(["--port", str(port)])
        if assets_root is not None:
            base_args.extend(["--assets-root", str(assets_root)])

        if validated_timestamps and validated_sheet is not None:
            preview_ext = target_file.suffix or (".png" if validated_format == "png" else ".jpg")
            preview_target = target_file.with_name(f"{target_file.stem}_preview{preview_ext}")
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(preview_target),
                        "--preview-frames",
                        ",".join(str(ms) for ms in validated_timestamps),
                    ],
                    preview_target,
                )
            )
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(target_file),
                        "--contact-sheet",
                        validated_sheet,
                    ],
                    target_file,
                )
            )
        elif validated_timestamps:
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(target_file),
                        "--preview-frames",
                        ",".join(str(ms) for ms in validated_timestamps),
                    ],
                    target_file,
                )
            )
        else:
            assert validated_sheet is not None
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(target_file),
                        "--contact-sheet",
                        validated_sheet,
                    ],
                    target_file,
                )
            )

        env = _build_chrome_subprocess_env(chrome_path)
        t0 = time.monotonic()
        deadline = t0 + float(timeout_seconds)
        generated_images: list[Path] = []
        seen_images: set[Path] = set()

        stdout_timestamps: list[int] | None = None
        for inv_idx, (cli_args, inv_output) in enumerate(invocations):
            inv_timeout = float(timeout_seconds) if inv_idx == 0 else (deadline - time.monotonic())
            if inv_timeout <= 0:
                raise RuntimeError(
                    f"Preview render for {inv_output} timed out after {float(timeout_seconds):.1f}s"
                )
            is_delegated_video_plate = (
                bundle_payload.get("render_backend") == "video_plate"
                and "--contact-sheet" in cli_args
            )
            inv_args = (
                [*cli_args, "--timeout-seconds", f"{inv_timeout:.3f}"]
                if is_delegated_video_plate
                else list(cli_args)
            )
            cmd = [node_bin, str(cdp_pipe_path), *inv_args]
            proc = _run_cdp_subprocess(
                cmd,
                env=env,
                timeout_seconds=inv_timeout,
                timeout_label=f"Preview render for {inv_output}",
            )

            if proc.returncode != 0:
                stderr_tail = redact_secrets((proc.stderr or proc.stdout or "").strip()[-1500:])
                raise RuntimeError(
                    f"Preview render failed with exit code {proc.returncode}: {stderr_tail}"
                )

            out_text = proc.stdout or ""
            for img in _collect_preview_images(inv_output, out_text):
                if img not in seen_images:
                    seen_images.add(img)
                    generated_images.append(img)
            if (
                validated_sheet is not None
                and "--contact-sheet" in cli_args
                and stdout_timestamps is None
                and out_text.strip()
            ):
                with contextlib.suppress(ValueError):
                    parsed_out = json.loads(out_text.strip().splitlines()[-1])
                    raw_ts = (
                        parsed_out.get("timestamps_ms") if isinstance(parsed_out, dict) else None
                    )
                    if (
                        isinstance(raw_ts, list)
                        and raw_ts
                        and all(isinstance(v, int) and not isinstance(v, bool) for v in raw_ts)
                    ):
                        stdout_timestamps = list(raw_ts)

        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))

        if not generated_images:
            raise RuntimeError(
                f"Preview render exited 0 but produced no image files at {target_file}"
            )

        total_bytes = sum(img.stat().st_size for img in generated_images)
        sheet_timestamps: list[int] | None = stdout_timestamps
        if validated_sheet is not None and sheet_timestamps is None:
            cols_s, rows_s = (int(p) for p in validated_sheet.split("x", 1))
            canvas = bundle_payload.get("canvas") or {}
            comp_g = bundle_payload.get("composition_graph") or {}
            raw_tot = canvas.get("total_duration_ms") or comp_g.get("total_duration_ms")
            raw_fps = canvas.get("fps") or comp_g.get("fps") or 60
            sheet_timestamps = compute_beat_midpoint_timestamps(
                bundle_payload.get("beats"),
                cols_s * rows_s,
                total_duration_ms=raw_tot,
                fps=int(raw_fps),
            )
        return {
            "output_path": str(target_file),
            "bundle_path": str(resolved_bundle),
            "images": [str(img) for img in generated_images],
            "bytes": total_bytes,
            "preview_frames": validated_timestamps,
            "contact_sheet": validated_sheet,
            "contact_sheet_timestamps_ms": sheet_timestamps,
            "elapsed_ms": elapsed_ms,
            "chrome_path": str(chrome_path),
        }

    def execute_video_plate_render(
        self,
        bundle_payload: dict[str, Any],
        output_mp4: Path,
        *,
        bundle_path: Path | None = None,
        audio_path: Path | None = None,
        assets_root: Path | None = None,
        profile: str | None = None,
        audio_stream_copy: bool = False,
        fonts_dir: Path | None = None,
        preset: str | None = None,
        timeout_seconds: float | None = None,
        enable_bottom_scrim: bool | None = None,
    ) -> dict[str, Any]:
        """Validate video_plate beats/HUD refs, burn RTL ASS captions, and mux Rec. 709 MP4."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise VideoPlateRenderError(
                "FFmpeg binary ('ffmpeg') is required for video_plate rendering",
                code="video_plate_render_failed",
            )
        resolved_assets = (
            Path(assets_root).resolve()
            if assets_root is not None
            else self._settings.resolved_assets_dir().resolve()
        )
        resolved_output = Path(output_mp4).resolve()
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        resolved_bundle = (
            Path(bundle_path).resolve()
            if bundle_path is not None
            else (resolved_output.parent / "render_bundle.json")
        )
        _write_json_atomic(resolved_bundle, bundle_payload)

        width, height, fps = _resolve_bundle_canvas(bundle_payload)
        canvas = bundle_payload.get("canvas") or {}
        beats = bundle_payload.get("beats") or []
        if not isinstance(beats, list):
            raise VideoPlateRenderError(
                "Render bundle 'beats' must be a list", code="video_plate_invalid"
            )
        comp_graph = bundle_payload.get("composition_graph") or {}
        comp_layers = (
            comp_graph.get("layers")
            if isinstance(comp_graph, dict) and comp_graph.get("layers") is not None
            else bundle_payload.get("layers")
        )
        plate_segments, hud_overlays, hud_mode = validate_video_plate_beats(
            beats,
            assets_root=resolved_assets,
            composition_layers=comp_layers if isinstance(comp_layers, list) else None,
        )

        def _beat_has_callout_or_badge(beat_obj: Any) -> bool:
            if not isinstance(beat_obj, Mapping):
                return False
            raw_p = beat_obj.get("scene_props") or beat_obj.get("props")
            props_m = raw_p if isinstance(raw_p, Mapping) else {}
            for key in ("callout_title", "badge"):
                val = props_m.get(key) or beat_obj.get(key)
                if sanitize_ass_overlay_text(val) is not None:
                    return True
            return False

        ass_path: Path | None = None
        timeline = bundle_payload.get("word_timeline") or bundle_payload.get("timeline") or {}
        has_words = isinstance(timeline, dict) and bool(timeline.get("words"))
        has_ass_callouts = hud_mode == "ass_only" and any(
            _beat_has_callout_or_badge(b) for b in beats
        )
        if has_words or has_ass_callouts:
            raw_graph = bundle_payload.get("composition_graph") or bundle_payload.get("graph")
            if isinstance(raw_graph, Mapping):
                graph_dict: dict[str, Any] = {
                    **dict(raw_graph),
                    "width": width,
                    "height": height,
                    "fps": fps,
                }
            else:
                graph_dict = {
                    **(dict(canvas) if isinstance(canvas, Mapping) else {}),
                    "width": width,
                    "height": height,
                    "fps": fps,
                }
            ass_beats: list[Any] | None = None
            if hud_mode == "ass_only":
                ass_beats = []
                seg_cursor = 0
                for b_idx, beat_obj in enumerate(beats):
                    seg_dur = (
                        int(plate_segments[b_idx]["duration_ms"])
                        if b_idx < len(plate_segments)
                        else 2500
                    )
                    seg_start = seg_cursor
                    seg_end = seg_cursor + seg_dur
                    seg_cursor = seg_end
                    if isinstance(beat_obj, Mapping):
                        ass_beats.append(
                            {**dict(beat_obj), "start_ms": seg_start, "end_ms": seg_end}
                        )
                    else:
                        ass_beats.append(beat_obj)
            ass_text = build_ass_subtitles(
                timeline if isinstance(timeline, dict) else {"words": []},
                graph_dict,
                bundle_payload.get("theme_pack"),
                fonts_dir=fonts_dir,
                beats=ass_beats,
            )
            ass_path = write_ass_subtitles(ass_text, resolved_output.parent / "captions.ass")

        eff_fonts_dir = fonts_dir
        if eff_fonts_dir is None:
            candidate_fonts = resolved_assets / "fonts"
            if candidate_fonts.is_dir():
                eff_fonts_dir = candidate_fonts

        raw_theme = bundle_payload.get("theme_pack")
        theme_captions = raw_theme.get("captions") if isinstance(raw_theme, dict) else None
        theme_caption_style = (
            str(theme_captions.get("style") or "").strip().lower()
            if isinstance(theme_captions, dict)
            else ""
        )
        use_bottom_scrim = (
            bool(enable_bottom_scrim)
            if enable_bottom_scrim is not None
            else (ass_path is not None and theme_caption_style == "bold_outline")
        )
        bottom_scrim_path = (
            ensure_bottom_gradient_scrim_png(width, height, resolved_output.parent / ".scrim_cache")
            if use_bottom_scrim
            else None
        )

        use_pipe = hud_mode in ("skia_pipe", "cdp_transparent")
        pipe_pix_fmt: Literal["rgba", "png"] = "rgba" if hud_mode == "skia_pipe" else "png"
        cmd = build_video_plate_ffmpeg_args(
            plate_segments,
            resolved_output,
            width=width,
            height=height,
            fps=fps,
            audio_path=audio_path,
            audio_stream_copy=audio_stream_copy,
            ass_path=ass_path,
            fonts_dir=eff_fonts_dir,
            hud_overlays=hud_overlays or None,
            hud_pipe_input=use_pipe,
            hud_pipe_pix_fmt=pipe_pix_fmt,
            profile=profile or self._settings.runtime_profile,
            preset=preset,
            bottom_scrim_path=bottom_scrim_path,
        )
        cmd[0] = ffmpeg_bin
        effective_timeout = _compute_render_timeout(bundle_payload, timeout_seconds)
        t0 = time.monotonic()

        def _drain_stream(pipe: Any, sink: list[bytes]) -> None:
            if pipe is None:
                return
            try:
                while True:
                    chunk = pipe.read(65536)
                    if not chunk:
                        break
                    sink.append(chunk)
            finally:
                with contextlib.suppress(Exception):
                    pipe.close()

        def _reap_proc(proc_obj: subprocess.Popen[Any] | None) -> None:
            if proc_obj is None:
                return
            with contextlib.suppress(Exception):
                if proc_obj.poll() is None:
                    _signal_proc_tree(proc_obj, signal.SIGTERM)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc_obj.wait(timeout=_FFMPEG_GRACEFUL_TERMINATE_SECONDS)
                if proc_obj.poll() is None:
                    _signal_proc_tree(proc_obj, signal.SIGKILL)
                proc_obj.wait(timeout=_FFMPEG_POST_KILL_WAIT_SECONDS)

        if hud_mode == "cdp_transparent":
            node_bin = shutil.which("node")
            cdp_script = self._resolve_cdp_pipe_script()
            if not node_bin or not cdp_script.is_file():
                raise VideoPlateRenderError(
                    "Node.js and renderer/engine/cdp_pipe.mjs are required for cdp_transparent HUD",
                    code="video_plate_render_failed",
                )
            cdp_bundle_path = resolved_bundle
            if ass_path is not None:
                # Captions burn via libass; strip system_rtl_captions from browser bundle.
                def _is_sys_captions(layer: Any) -> bool:
                    return isinstance(layer, dict) and (
                        layer.get("id") == "system_rtl_captions"
                        or layer.get("layer_type") == "system_rtl_captions"
                        or layer.get("type") == "system_rtl_captions"
                    )

                cdp_bundle = dict(bundle_payload)
                raw_graph = cdp_bundle.get("composition_graph")
                if isinstance(raw_graph, dict) and isinstance(raw_graph.get("layers"), list):
                    cdp_graph = dict(raw_graph)
                    cdp_graph["layers"] = [
                        ly for ly in raw_graph["layers"] if not _is_sys_captions(ly)
                    ]
                    cdp_bundle["composition_graph"] = cdp_graph
                if isinstance(cdp_bundle.get("layers"), list):
                    cdp_bundle["layers"] = [
                        ly for ly in cdp_bundle["layers"] if not _is_sys_captions(ly)
                    ]
                cdp_bundle_path = resolved_output.parent / f"{resolved_bundle.stem}_cdp_hud.json"
                _write_json_atomic(cdp_bundle_path, cdp_bundle)
            cdp_cmd = [
                node_bin,
                str(cdp_script),
                "--bundle",
                str(cdp_bundle_path),
                "--output",
                "-",
                "--transparent",
                "--assets-root",
                str(resolved_assets),
            ]
            cdp_env = dict(os.environ)
            resolved_chrome = resolve_chrome_binary()
            if resolved_chrome is not None:
                cdp_env["CHROME_PATH"] = str(resolved_chrome)
                cdp_env["PERSIANCRAFT_CHROME_BIN"] = str(resolved_chrome)
            cdp_proc: subprocess.Popen[bytes] | None = None
            ff_proc: subprocess.Popen[bytes] | None = None
            cdp_err_chunks: list[bytes] = []
            ff_err_chunks: list[bytes] = []
            try:
                cdp_proc = subprocess.Popen(  # noqa: S603
                    cdp_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=cdp_env,
                )
                ff_proc = subprocess.Popen(  # noqa: S603
                    cmd,
                    stdin=cdp_proc.stdout,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                if cdp_proc.stdout is not None:
                    cdp_proc.stdout.close()
                cdp_err_t = threading.Thread(
                    target=_drain_stream, args=(cdp_proc.stderr, cdp_err_chunks), daemon=True
                )
                ff_err_t = threading.Thread(
                    target=_drain_stream, args=(ff_proc.stderr, ff_err_chunks), daemon=True
                )
                cdp_err_t.start()
                ff_err_t.start()
                ff_proc.wait(timeout=effective_timeout)
                cdp_proc.wait(timeout=30)
                ff_err_t.join(timeout=5.0)
                cdp_err_t.join(timeout=5.0)
            except BaseException as exc:
                _reap_proc(ff_proc)
                _reap_proc(cdp_proc)
                if isinstance(exc, Exception):
                    raise VideoPlateRenderError(
                        f"cdp_transparent pipe render failed: {exc}",
                        code="video_plate_render_failed",
                    ) from exc
                raise
            if cdp_proc.returncode != 0:
                cdp_tail = redact_secrets(
                    b"".join(cdp_err_chunks).decode("utf-8", errors="replace").strip()[-1500:]
                )
                raise VideoPlateRenderError(
                    f"cdp_pipe.mjs --transparent failed ({cdp_proc.returncode}): {cdp_tail}",
                    code="video_plate_render_failed",
                )
            returncode = int(ff_proc.returncode or 0)
            stderr_raw = b"".join(ff_err_chunks).decode("utf-8", errors="replace")
        elif hud_mode == "skia_pipe":
            total_ms = sum(int(seg["duration_ms"]) for seg in plate_segments)
            collected_anchors: list[dict[str, Any]] = []
            raw_top_anchors = bundle_payload.get("hud_anchors")
            if isinstance(raw_top_anchors, list):
                collected_anchors.extend(a for a in raw_top_anchors if isinstance(a, dict))
            cur_beat_ms = 0
            for idx, beat in enumerate(beats):
                seg_dur = (
                    int(plate_segments[idx]["duration_ms"])
                    if idx < len(plate_segments)
                    else int(beat.get("target_duration_ms", 2500))
                )
                b_start_ms = (
                    int(beat["start_ms"]) if beat.get("start_ms") is not None else cur_beat_ms
                )
                b_end_ms = (
                    int(beat["end_ms"])
                    if beat.get("end_ms") is not None
                    else (b_start_ms + seg_dur)
                )
                cur_beat_ms = max(cur_beat_ms + seg_dur, b_end_ms)
                props = beat.get("scene_props") or {}
                if not isinstance(props, dict):
                    continue
                if isinstance(props.get("hud_anchors"), list):
                    for a in props["hud_anchors"]:
                        if isinstance(a, dict):
                            item = dict(a)
                            if item.get("start_ms") is None:
                                item["start_ms"] = b_start_ms
                            if item.get("end_ms") is None:
                                item["end_ms"] = b_end_ms
                            collected_anchors.append(item)
                raw_anchor_ref = props.get("hud_anchors_json")
                if isinstance(raw_anchor_ref, str) and raw_anchor_ref.strip():
                    cleaned_a = raw_anchor_ref.strip().removeprefix("/assets/")
                    a_path = (resolved_assets / cleaned_a).resolve()
                    if a_path.is_relative_to(resolved_assets) and a_path.is_file():
                        with contextlib.suppress(Exception):
                            parsed_a = json.loads(a_path.read_text(encoding="utf-8"))
                            if isinstance(parsed_a, list):
                                collected_anchors.extend(
                                    a for a in parsed_a if isinstance(a, dict)
                                )
                            elif isinstance(parsed_a, dict) and isinstance(
                                parsed_a.get("frames"), list
                            ):
                                b_start = float(b_start_ms)
                                for fr in parsed_a["frames"]:
                                    if isinstance(fr, dict) and isinstance(fr.get("anchors"), list):
                                        t_off = b_start + float(fr.get("time_s", 0.0)) * 1000.0
                                        for a in fr["anchors"]:
                                            if isinstance(a, dict):
                                                collected_anchors.append(
                                                    {**a, "start_ms": t_off, "end_ms": t_off + 35.0}
                                                )

            ff_proc_s: subprocess.Popen[bytes] | None = None
            ff_err_chunks_s: list[bytes] = []
            feed_errors: list[Exception] = []
            try:
                ff_proc_s = subprocess.Popen(  # noqa: S603
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                ff_err_t_s = threading.Thread(
                    target=_drain_stream, args=(ff_proc_s.stderr, ff_err_chunks_s), daemon=True
                )
                ff_err_t_s.start()

                def _feed_skia() -> None:
                    try:
                        _stream_skia_hud_frames(
                            ff_proc_s.stdin,
                            width=width,
                            height=height,
                            fps=fps,
                            total_duration_ms=total_ms,
                            beats=beats,
                            hud_anchors=collected_anchors or None,
                        )
                    except Exception as exc:  # pragma: no cover - defensive cleanup
                        feed_errors.append(exc)
                        with contextlib.suppress(Exception):
                            if ff_proc_s.stdin is not None:
                                ff_proc_s.stdin.close()

                feeder = threading.Thread(target=_feed_skia, daemon=True)
                feeder.start()
                feeder.join(timeout=effective_timeout)
                if feeder.is_alive():
                    raise TimeoutError("skia_pipe feeder thread timed out")
                ff_proc_s.wait(timeout=effective_timeout)
                ff_err_t_s.join(timeout=5.0)
            except BaseException as exc:
                _reap_proc(ff_proc_s)
                if isinstance(exc, Exception):
                    raise VideoPlateRenderError(
                        f"skia_pipe HUD streaming failed: {exc}",
                        code="video_plate_render_failed",
                    ) from exc
                raise
            if feed_errors:
                raise VideoPlateRenderError(
                    f"skia_pipe HUD streaming failed: {feed_errors[0]}",
                    code="video_plate_render_failed",
                ) from feed_errors[0]
            returncode = int(ff_proc_s.returncode or 0)
            stderr_raw = b"".join(ff_err_chunks_s).decode("utf-8", errors="replace")
        else:
            returncode, ff_stdout, ff_stderr = _run_ffmpeg_subprocess(
                cmd,
                timeout_seconds=effective_timeout,
                label="FFmpeg video_plate render",
            )
            stderr_raw = ff_stderr or ff_stdout

        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
        if returncode != 0:
            stderr_tail = redact_secrets(stderr_raw.strip()[-1500:])
            raise VideoPlateRenderError(
                f"FFmpeg video_plate render failed with exit code {returncode}: {stderr_tail}",
                code="video_plate_render_failed",
            )
        if not resolved_output.is_file() or resolved_output.stat().st_size <= 0:
            raise VideoPlateRenderError(
                f"FFmpeg exited 0 but output MP4 missing/empty: {resolved_output}",
                code="video_plate_render_failed",
            )
        return {
            "output_mp4": str(resolved_output),
            "bundle_path": str(resolved_bundle),
            "bytes": resolved_output.stat().st_size,
            "elapsed_ms": elapsed_ms,
            "hud_mode": hud_mode,
            "ass_path": str(ass_path) if ass_path is not None else None,
            "chrome_path": None,
            "segment_durations_ms": [int(seg["duration_ms"]) for seg in plate_segments],
        }

    def execute_video_plate_contact_sheet(
        self,
        bundle_payload: dict[str, Any],
        output_path: Path,
        *,
        contact_sheet: str | tuple[int, int],
        bundle_path: Path | None = None,
        assets_root: Path | None = None,
        profile: str | None = None,
        fonts_dir: Path | None = None,
        frame_format: str = "jpeg",
        preset: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Render a beat-midpoint tiled contact sheet from a video_plate render bundle."""
        validated_sheet = _validate_contact_sheet(contact_sheet)
        assert validated_sheet is not None
        validated_format = _validate_frame_format(frame_format)
        cols_s, rows_s = validated_sheet.split("x", 1)
        cols, rows = int(cols_s), int(rows_s)
        tile_count = cols * rows

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise VideoPlateRenderError(
                "FFmpeg binary ('ffmpeg') is required for video_plate contact sheets",
                code="video_plate_render_failed",
            )

        width, height, fps = _resolve_bundle_canvas(bundle_payload)
        comp_graph = bundle_payload.get("composition_graph")
        graph_obj = bundle_payload.get("graph")
        canvas = bundle_payload.get("canvas")
        raw_tot = (
            (comp_graph.get("total_duration_ms") if isinstance(comp_graph, Mapping) else None)
            or (graph_obj.get("total_duration_ms") if isinstance(graph_obj, Mapping) else None)
            or (canvas.get("total_duration_ms") if isinstance(canvas, Mapping) else None)
        )
        beats = bundle_payload.get("beats") or []

        resolved_output = Path(output_path).resolve()
        out_ext = resolved_output.suffix.lower()
        if out_ext in {".jpg", ".jpeg"}:
            actual_format = "jpeg"
            stage_ext = out_ext
        elif out_ext == ".png":
            actual_format = "png"
            stage_ext = ".png"
        elif not out_ext:
            actual_format = validated_format
            stage_ext = ".png" if validated_format == "png" else ".jpg"
        else:
            raise ValueError(
                f"Unsupported contact-sheet output extension {out_ext!r}; "
                "expected .jpg, .jpeg, or .png"
            )
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        caller_bundle_path = str(Path(bundle_path).resolve()) if bundle_path is not None else None
        t0 = time.monotonic()
        effective_timeout = _compute_render_timeout(bundle_payload, timeout_seconds)
        deadline = t0 + effective_timeout

        resolved_canvas = {
            **(dict(canvas) if isinstance(canvas, Mapping) else {}),
            "width": width,
            "height": height,
            "fps": fps,
        }
        render_bundle = dict(bundle_payload)
        render_bundle["canvas"] = resolved_canvas

        with tempfile.TemporaryDirectory(prefix="pc_vp_sheet_") as tmp_dir:
            tmp_mp4 = Path(tmp_dir) / "sheet_source.mp4"
            tmp_bundle = Path(tmp_dir) / "sheet_bundle.json"
            render_res = self.execute_video_plate_render(
                render_bundle,
                tmp_mp4,
                bundle_path=tmp_bundle,
                audio_path=None,
                assets_root=assets_root,
                profile=profile,
                fonts_dir=fonts_dir,
                preset=preset or "ultrafast",
                timeout_seconds=effective_timeout,
            )
            raw_seg_durs = render_res.get("segment_durations_ms")
            if (
                isinstance(raw_seg_durs, list)
                and raw_seg_durs
                and all(
                    isinstance(v, int) and not isinstance(v, bool) and v > 0
                    for v in raw_seg_durs
                )
            ):
                seg_durs: list[int] = list(raw_seg_durs)
            else:
                seg_durs = _compute_video_plate_segment_durations(
                    beats if isinstance(beats, list) else None
                )
            planned_timestamps_ms = _plan_video_plate_contact_sheet_timestamps(
                seg_durs,
                tile_count,
                fps=fps,
                fallback_total_ms=raw_tot,
            )
            fallback_dur_ms = (
                sum(seg_durs)
                if seg_durs
                else (int(raw_tot) if isinstance(raw_tot, (int, float)) and raw_tot > 0 else 5000)
            )
            probe_remaining = deadline - time.monotonic()
            if probe_remaining <= 0:
                raise VideoPlateRenderError(
                    f"FFmpeg video_plate contact-sheet timed out after {effective_timeout:.1f}s",
                    code="video_plate_render_failed",
                )
            probed_dur_ms: int | None = None
            try:
                probed_dur_ms = _probe_media_duration_ms(
                    tmp_mp4, timeout_seconds=min(15.0, probe_remaining)
                )
            except VideoPlateRenderError:
                if deadline - time.monotonic() <= 0:
                    raise VideoPlateRenderError(
                        "FFmpeg video_plate contact-sheet timed out during duration probe "
                        f"after {effective_timeout:.1f}s",
                        code="video_plate_render_failed",
                    ) from None
                probed_dur_ms = None
            actual_dur_ms = probed_dur_ms or fallback_dur_ms
            max_seek_s = max(0.0, (actual_dur_ms / 1000.0) - (1.5 / max(1, fps)))
            raw_tile_w = min(360, max(64, width))
            tile_w = max(64, raw_tile_w - (raw_tile_w % 2))

            cmd: list[str] = [ffmpeg_bin, "-y", "-xerror", *HARDENED_FFMPEG_GLOBAL_ARGS]
            filter_parts: list[str] = []
            tile_labels: list[str] = []
            effective_timestamps_ms: list[int] = []
            for idx, ts_ms in enumerate(planned_timestamps_ms):
                seek_s = max(0.0, min(ts_ms / 1000.0, max_seek_s))
                eff_ms = int(round(seek_s * 1000.0))
                effective_timestamps_ms.append(eff_ms)
                cmd.extend(
                    [
                        *hardened_video_input_args(tmp_mp4, container_hint="mp4"),
                        "-ss",
                        f"{eff_ms / 1000.0:.3f}",
                        "-i",
                        str(tmp_mp4),
                    ]
                )
                lbl = f"[t{idx}]"
                filter_parts.append(
                    f"[{idx}:v]trim=end_frame=1,setpts=PTS-STARTPTS,"
                    f"scale={tile_w}:-2:flags=lanczos{lbl}"
                )
                tile_labels.append(lbl)

            if tile_count > 1:
                filter_parts.append(
                    f"{''.join(tile_labels)}concat=n={tile_count}:v=1:a=0,"
                    f"tile={cols}x{rows}:padding=8:margin=8:color=0x0f172a[sheet]"
                )
            else:
                filter_parts.append(
                    f"{tile_labels[0]}tile=1x1:padding=8:margin=8:color=0x0f172a[sheet]"
                )

            cmd.extend(
                ["-filter_complex", ";".join(filter_parts), "-map", "[sheet]", "-frames:v", "1"]
            )
            if actual_format == "jpeg":
                cmd.extend(["-q:v", "3"])
            staged_sheet = (
                resolved_output.parent / f".{resolved_output.name}.{uuid.uuid4().hex}{stage_ext}"
            )
            cmd.append(str(staged_sheet))

            remaining_timeout = deadline - time.monotonic()
            try:
                sheet_rc, sheet_stdout, sheet_stderr = _run_ffmpeg_subprocess(
                    cmd,
                    timeout_seconds=remaining_timeout,
                    label="FFmpeg video_plate contact-sheet",
                )
                if (
                    sheet_rc != 0
                    or not staged_sheet.is_file()
                    or staged_sheet.stat().st_size <= 0
                ):
                    detail = redact_secrets((sheet_stderr or sheet_stdout or "").strip()[-1200:])
                    raise VideoPlateRenderError(
                        f"FFmpeg video_plate contact-sheet failed (rc={sheet_rc}): {detail}",
                        code="video_plate_render_failed",
                    )
                os.replace(staged_sheet, resolved_output)
            finally:
                with contextlib.suppress(OSError):
                    staged_sheet.unlink(missing_ok=True)

        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
        return {
            "dry_run": False,
            "mode": "contact_sheet",
            "render_backend": "video_plate",
            "output_path": str(resolved_output),
            "bundle_path": caller_bundle_path,
            "cols": cols,
            "rows": rows,
            "tile_count": tile_count,
            "timestamps_ms": effective_timestamps_ms,
            "frame_format": actual_format,
            "bytes": resolved_output.stat().st_size,
            "elapsed_ms": elapsed_ms,
            "hud_mode": render_res.get("hud_mode"),
        }

    def build_chrome_sandbox_flags(self, render_port: int) -> list[str]:
        """Build hardened headless Chrome 158 flags pinned to localhost render server only."""
        return [
            "--headless=new",
            "--enable-begin-frame-control",
            "--disable-dev-shm-usage",
            "--renderer-process-limit=1",
            "--disable-gpu",
            "--disable-background-networking",
            "--disable-extensions",
            "--mute-audio",
            "--hide-scrollbars",
            "--proxy-server=http://127.0.0.1:0",
            f"--proxy-bypass-list=127.0.0.1:{render_port}",
        ]

    def format_concat_manifest(self, hook_path: Path, body_path: Path) -> str:
        """Format FFmpeg concat demuxer manifest lines for GOP-aligned Hook A/B splicing."""
        def _escape(p: Path) -> str:
            return str(p).replace("'", "'\\''")

        return f"file '{_escape(hook_path)}'\nfile '{_escape(body_path)}'\n"

    def build_hook_ab_splice_args(
        self,
        hook_path: Path,
        body_path: Path,
        output_path: Path,
        *,
        concat_list_path: Path | None = None,
    ) -> list[str]:
        """Build lossless GOP-boundary -c copy concat args for 10%-cost Hook A/B variants."""
        _ = (hook_path, body_path)
        manifest_path = concat_list_path or output_path.with_suffix(".concat.txt")
        return [
            "ffmpeg",
            "-y",
            *HARDENED_FFMPEG_GLOBAL_ARGS,
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]


def _validate_cli_audio_path(raw_audio: Any) -> Path | None:
    """Validate optional CLI/bundle audio_path against traversal, schemes, and missing files."""
    if raw_audio is None:
        return None
    if isinstance(raw_audio, Path):
        raw_str = str(raw_audio)
    elif isinstance(raw_audio, str):
        raw_str = raw_audio.strip()
    else:
        raise VideoPlateRenderError(
            f"Invalid audio_path type: {type(raw_audio).__name__}",
            code="video_plate_invalid",
        )
    if not raw_str:
        return None
    lower = raw_str.lower()
    if any(ch in raw_str for ch in ("\x00", "\r", "\n", "\\")):
        raise VideoPlateRenderError(
            f"Unsafe characters in audio_path: {raw_str!r}",
            code="video_plate_invalid",
        )
    if lower.startswith("file:") or "://" in lower:
        raise VideoPlateRenderError(
            f"Unsupported URI scheme in audio_path: {raw_str!r}",
            code="video_plate_invalid",
        )
    if ".." in Path(raw_str).parts:
        raise VideoPlateRenderError(
            f"Path traversal blocked in audio_path: {raw_str!r}",
            code="video_plate_invalid",
        )
    resolved = Path(raw_str).resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise VideoPlateRenderError(
            f"audio_path file not found or empty: {raw_str!r}",
            code="video_plate_invalid",
        )
    return resolved


def _main_cli(argv: list[str] | None = None) -> int:
    """CLI entrypoint delegating video_plate render bundles directly from worker/render service."""
    parser = argparse.ArgumentParser(description="Execute PersianCraft video_plate FFmpeg render.")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio", type=str, default=None)
    parser.add_argument("--assets-root", type=Path, default=None)
    parser.add_argument("--audio-copy-verified", action="store_true")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--preset", type=str, default=None)
    parser.add_argument("--contact-sheet", type=str, default=None)
    parser.add_argument("--frame-format", type=str, default="jpeg")
    parser.add_argument("--timeout-seconds", type=float, default=None)
    ns = parser.parse_args(argv)
    validated_format = _validate_frame_format(ns.frame_format)
    if ns.timeout_seconds is not None and (
        not math.isfinite(ns.timeout_seconds) or ns.timeout_seconds <= 0
    ):
        raise ValueError(f"timeout_seconds must be finite and > 0, got {ns.timeout_seconds!r}")

    bundle_payload = json.loads(ns.bundle.read_text(encoding="utf-8"))
    if not isinstance(bundle_payload, dict):
        raise VideoPlateRenderError(
            "Render bundle JSON must be an object", code="video_plate_invalid"
        )
    env_assets = os.environ.get("PERSIANCRAFT_ASSETS_ROOT", "").strip()
    eff_assets = ns.assets_root or (Path(env_assets) if env_assets else (Path.cwd() / "assets"))
    settings = Settings.model_construct(
        base_dir=Path.cwd(),
        assets_dir=eff_assets,
        runtime_profile=ns.profile or "6gb_studio",
    )
    backend = Chrome158CdpFfmpegBackend(settings=settings)
    prev_sigterm: Any = None
    installed_sigterm = False
    if hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit(143)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        installed_sigterm = True
    try:
        if ns.contact_sheet:
            result = backend.execute_video_plate_contact_sheet(
                bundle_payload,
                ns.output,
                contact_sheet=ns.contact_sheet,
                bundle_path=ns.bundle,
                assets_root=eff_assets,
                profile=ns.profile,
                frame_format=validated_format,
                preset=ns.preset,
                timeout_seconds=ns.timeout_seconds,
            )
        else:
            raw_audio = ns.audio if ns.audio is not None else bundle_payload.get("audio_path")
            validated_audio = _validate_cli_audio_path(raw_audio)
            result = backend.execute_video_plate_render(
                bundle_payload,
                ns.output,
                bundle_path=ns.bundle,
                audio_path=validated_audio,
                assets_root=eff_assets,
                profile=ns.profile,
                audio_stream_copy=ns.audio_copy_verified,
                preset=ns.preset,
                timeout_seconds=ns.timeout_seconds,
            )
    finally:
        if installed_sigterm:
            signal.signal(signal.SIGTERM, prev_sigterm)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - worker CLI entry
    raise SystemExit(_main_cli())
