"""Chrome 158 Headless CDP + FFmpeg libx264 deterministic vertical video render backend."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import stat as stat_mod
import struct
import subprocess
import tempfile
import threading
import time
import uuid
import zlib
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from persiancraft.core.domain import (
    CompositionGraphV1,
    OverlayLayerType,
    PluginKind,
    PluginManifest,
)
from persiancraft.core.governor import RUNTIME_PROFILE_LIMITS
from persiancraft.core.security import redact_secrets
from persiancraft.core.settings import Settings
from persiancraft.providers.media.adapters import UserUploadMediaProvider
from persiancraft.providers.render.ass_captions import (
    _select_persian_font,
    build_ass_subtitles,
    escape_ffmpeg_ass_path,
    format_ass_timestamp,
    sanitize_ass_overlay_text,
    wrap_rtl_bidi_line,
    write_ass_subtitles,
)
from persiancraft.providers.render.ffmpeg_spec import (
    ALLOWED_FRAME_FORMATS as _ALLOWED_FRAME_FORMATS,
)
from persiancraft.providers.render.ffmpeg_spec import (
    BT709_TAIL_FILTER,
    HARDENED_FFMPEG_GLOBAL_ARGS,
    STATIC_IMAGE_INPUT_ARGS,
    VIDEO_TRACK_TIMESCALE,
    build_bt709_vf,
    build_direct_seek_contact_sheet_cmd,
    build_h264_broadcast_encode_args,
    build_hybrid_concat_copy_cmd,
    build_hybrid_xfade_cmd,
    format_concat_manifest,
    hardened_audio_input_args,
    hardened_video_input_args,
)
from persiancraft.providers.render.ffmpeg_spec import (
    DEFAULT_ENCODE_PROFILES as _DEFAULT_PROFILES,
)
from persiancraft.providers.render.ffmpeg_spec import (
    FRAME_FORMAT_TO_VCODEC as _FRAME_FORMAT_TO_VCODEC,
)
from persiancraft.providers.render.ffmpeg_spec import (
    IMAGE_EXTS as _PREVIEW_IMAGE_EXTS,
)
from persiancraft.providers.render.ffmpeg_spec import (
    resolve_x264_preset as _resolve_x264_preset,
)

_DEFAULT_JPEG_QUALITY = 92
_MIN_JPEG_QUALITY = 60
_MAX_JPEG_QUALITY = 100
_DEFAULT_RENDER_TIMEOUT_SECONDS = 300.0
_MAX_RENDER_TIMEOUT_SECONDS = 3600.0
RENDER_TIERS: dict[str, dict[str, Any]] = {
    "draft_360p12": {
        "scale_factor": 1.0 / 3.0,
        "fps": 12,
        "jpeg_quality": 78,
        "preset": "ultrafast",
    },
    "preview_540p24": {
        "scale_factor": 0.5,
        "fps": 24,
        "jpeg_quality": 86,
        "preset": "veryfast",
    },
    "studio_1080p30": {
        "scale_factor": 1.0,
        "fps": 30,
        "jpeg_quality": 92,
        "preset": "faster",
    },
}


def validate_render_tier(render_tier: str | None) -> str | None:
    """Validate optional 3-tier progressive render tier name."""
    if render_tier is None:
        return None
    key = str(render_tier).strip().lower()
    if key not in RENDER_TIERS:
        raise ValueError(
            f"Invalid render_tier {render_tier!r}; allowed: {sorted(RENDER_TIERS)}"
        )
    return key


def _round_tier_even(value: float) -> int:
    """Match JS `Math.max(64, Math.round(value / 2) * 2)` across non-negative IEEE-754 floats."""
    if not math.isfinite(value) or value <= 0.0:
        return 64
    half = value / 2.0
    frac, whole = math.modf(half)
    rounded = int(whole) + (1 if frac >= 0.5 else 0)
    return max(64, rounded * 2)


def resolve_render_tier_canvas(
    width: int,
    height: int,
    fps: int,
    render_tier: str | None,
) -> tuple[int, int, int]:
    """Resolve effective `(output_width, output_height, effective_fps)` matching `cdp_pipe.mjs`."""
    validated_tier = validate_render_tier(render_tier)
    src_w = int(width)
    src_h = int(height)
    src_fps = int(fps)
    if validated_tier is None:
        return (src_w, src_h, src_fps)
    tier_cfg = RENDER_TIERS[validated_tier]
    sf = float(tier_cfg["scale_factor"])
    out_w = _round_tier_even(src_w * sf)
    out_h = _round_tier_even(src_h * sf)
    out_fps = min(src_fps, int(tier_cfg["fps"]))
    return (out_w, out_h, out_fps)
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
HudMode = Literal["ass_only", "pictex_png", "cdp_transparent"]
_ALLOWED_HUD_MODES: frozenset[str] = frozenset(
    {"auto", "ass_only", "pictex_png", "cdp_transparent"}
)
_PLATE_ALLOWED_EXTS: frozenset[str] = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".webp"})
_HUD_PNG_ALLOWED_EXTS: frozenset[str] = frozenset({".png", ".webp"})
_RTL_SCRIPT_RE = re.compile(r"[\u0590-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


class VideoPlateRenderError(ValueError):
    """Structured error raised on invalid or failed video_plate render inputs."""

    def __init__(self, message: str, *, code: str = "video_plate_invalid") -> None:
        super().__init__(message)
        self.code = code


def resolve_hud_mode(
    requested: str = "auto",
    *,
    pictex_available: bool = False,
    chrome_available: bool = False,
    has_hud_overlays: bool = False,
    has_browser_only_overlays: bool = False,
) -> HudMode:
    """Resolve effective 2D HUD compositor mode without escalating video_plate to Chrome."""
    _ = has_hud_overlays  # Text/disclosure/callout layers render natively via libass/PNG.
    mode = str(requested or "auto").strip().lower()
    if mode not in _ALLOWED_HUD_MODES:
        raise VideoPlateRenderError(
            f"Unsupported hud_mode {requested!r}; expected one of: {sorted(_ALLOWED_HUD_MODES)}",
            code="video_plate_invalid",
        )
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

    if has_browser_only_overlays and chrome_available:
        return "cdp_transparent"
    if pictex_available:
        return "pictex_png"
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


def _compute_plate_segment_frames(
    plate_segments: Sequence[Mapping[str, Any]],
    *,
    fps: int,
) -> tuple[list[int], int]:
    """Compute per-segment frame counts (honoring explicit n_frames) and total duration."""
    seg_frames_list: list[int] = []
    total_dur_ms = 0
    cum_ms = 0
    dur_cum_frames = 0
    for seg in plate_segments:
        seg_dur_ms = max(1, int(seg["duration_ms"]))
        total_dur_ms += seg_dur_ms
        cum_ms += seg_dur_ms
        target_end = round(cum_ms * fps / 1000.0)
        dur_seg_frames = max(1, target_end - dur_cum_frames)
        dur_cum_frames += dur_seg_frames
        raw_n_frames = seg.get("n_frames")
        if (
            isinstance(raw_n_frames, int)
            and not isinstance(raw_n_frames, bool)
            and raw_n_frames > 0
        ):
            seg_frames = raw_n_frames
        else:
            seg_frames = dur_seg_frames
        seg_frames_list.append(seg_frames)
    return seg_frames_list, total_dur_ms


def build_video_plate_ffmpeg_args(
    plate_segments: list[dict[str, Any]],
    output_mp4: Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    audio_path: Path | None = None,
    audio_stream_copy: bool = False,
    no_audio: bool = False,
    ass_path: Path | None = None,
    fonts_dir: Path | None = None,
    hud_overlays: list[dict[str, Any]] | None = None,
    hud_pipe_input: bool = False,
    hud_pipe_pix_fmt: Literal["rgba", "png"] = "png",
    hud_pipe_x: int = 0,
    hud_pipe_y: int = 0,
    profile: str = "6gb_studio",
    preset: str | None = None,
    bottom_scrim_path: Path | None = None,
    enable_bottom_scrim: bool = False,
    scrim_cache_dir: Path | None = None,
) -> list[str]:
    """Build single-pass Rec. 709 FFmpeg args for video-plate compositing + ASS/PNG overlays."""
    if not plate_segments:
        raise VideoPlateRenderError("At least one video_plate segment is required")
    if width <= 0 or height <= 0 or fps <= 0:
        raise VideoPlateRenderError(f"Invalid canvas geometry {width}x{height}@{fps}")

    encode_args = build_h264_broadcast_encode_args(
        fps=fps,
        profile=profile,
        preset=preset,
        crf=20,
        video_track_timescale=VIDEO_TRACK_TIMESCALE,
    )

    args: list[str] = ["ffmpeg", "-y", "-xerror", *HARDENED_FFMPEG_GLOBAL_ARGS]
    filter_parts: list[str] = []
    input_idx = 0
    seg_frames_list, total_dur_ms = _compute_plate_segment_frames(plate_segments, fps=fps)

    seg_labels: list[str] = []
    for idx, (seg, seg_frames) in enumerate(zip(plate_segments, seg_frames_list, strict=True)):
        seg_path = Path(seg["path"])
        seg_dur_ms = max(1, int(seg["duration_ms"]))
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
            args.extend([*STATIC_IMAGE_INPUT_ARGS, "-framerate", str(fps)])
        else:
            args.extend(hardened_video_input_args(seg_path, default_container="mp4"))
        if in_ms > 0 and not is_image:
            args.extend(["-ss", f"{in_ms / 1000.0:.3f}"])
        if is_image:
            # Still image base plates repeat cleanly across the beat duration.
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

    # Single-frame static RGBA PNG scrim via eof_action=repeat (NEVER -loop 1).
    eff_scrim_path = bottom_scrim_path
    if eff_scrim_path is None and enable_bottom_scrim:
        eff_scrim_path = ensure_bottom_gradient_scrim_png(
            width,
            height,
            scrim_cache_dir or (Path(output_mp4).parent / ".scrim_cache"),
        )
    if eff_scrim_path is not None:
        args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(eff_scrim_path)])
        filter_parts.append(
            f"{cur_v}[{input_idx}:v]overlay=0:H-h:format=auto:eof_action=repeat[vscrim]"
        )
        cur_v = "[vscrim]"
        input_idx += 1

    # Single-frame static RGBA PNG HUD overlays via eof_action=repeat (NEVER -loop 1).
    for idx, overlay in enumerate(hud_overlays or ()):
        png_path = Path(overlay["path"])
        start_s = max(0.0, float(overlay.get("start_ms", 0)) / 1000.0)
        end_s = max(start_s + 0.01, float(overlay.get("end_ms", total_dur_ms)) / 1000.0)
        args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(png_path)])
        scaled_hud = f"[vhud_s{idx}]"
        next_v = f"[vhud{idx}]"
        filter_parts.append(f"[{input_idx}:v]scale={width}:{height}{scaled_hud}")
        filter_parts.append(
            f"{cur_v}{scaled_hud}overlay=0:0:format=auto:eof_action=repeat:"
            f"enable='between(t,{start_s:.3f},{end_s:.3f})'{next_v}"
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
        filter_parts.append(
            f"{cur_v}[{input_idx}:v]overlay={int(hud_pipe_x)}:{int(hud_pipe_y)}:shortest=1[vpipe]"
        )
        cur_v = "[vpipe]"
        input_idx += 1

    if ass_path is not None:
        ass_opt = f"ass=filename={escape_ffmpeg_ass_path(ass_path)}:shaping=complex"
        if fonts_dir is not None:
            ass_opt += f":fontsdir={escape_ffmpeg_ass_path(fonts_dir)}"
        filter_parts.append(f"{cur_v}{ass_opt}[vass]")
        cur_v = "[vass]"

    filter_parts.append(f"{cur_v}setsar=1,{BT709_TAIL_FILTER}[vout]")

    if no_audio:
        args.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
        args.extend(encode_args)
        args.extend(["-an", "-movflags", "+faststart", str(output_mp4)])
        return args

    audio_idx = input_idx
    if audio_path is not None:
        args.extend([*hardened_audio_input_args(audio_path), "-i", str(audio_path)])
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
    args.extend(encode_args)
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


def _parse_probe_duration_s(raw_val: Any) -> float | None:
    """Parse a positive finite duration in seconds from ffprobe numeric or HH:MM:SS.fff text."""
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    if isinstance(raw_val, (int, float)):
        fval = float(raw_val)
        return fval if math.isfinite(fval) and fval > 0.0 else None
    if not isinstance(raw_val, str):
        return None
    cleaned = raw_val.strip()
    if not cleaned or cleaned.upper() == "N/A":
        return None
    try:
        fval = float(cleaned)
    except ValueError:
        parts = cleaned.split(":")
        if len(parts) != 3:
            return None
        try:
            hours = float(parts[0])
            minutes = float(parts[1])
            seconds = float(parts[2])
        except ValueError:
            return None
        fval = hours * 3600.0 + minutes * 60.0 + seconds
    return fval if math.isfinite(fval) and fval > 0.0 else None


def _extract_video_stream_duration_s(stream: Mapping[str, Any]) -> float | None:
    """Extract duration in seconds for a single decodable video stream."""
    direct = _parse_probe_duration_s(stream.get("duration"))
    if direct is not None:
        return direct
    raw_dur_ts = stream.get("duration_ts")
    raw_tb = stream.get("time_base")
    if (
        isinstance(raw_dur_ts, (int, float))
        and not isinstance(raw_dur_ts, bool)
        and raw_dur_ts > 0
        and isinstance(raw_tb, str)
    ):
        num_s, sep, den_s = raw_tb.strip().partition("/")
        try:
            tb_val = float(num_s) / float(den_s) if sep else float(num_s)
        except (ValueError, ZeroDivisionError):
            tb_val = 0.0
        if math.isfinite(tb_val) and tb_val > 0.0:
            dur_s = float(raw_dur_ts) * tb_val
            if math.isfinite(dur_s) and dur_s > 0.0:
                return dur_s
    tags = stream.get("tags")
    if isinstance(tags, Mapping):
        for k, v in tags.items():
            if str(k).strip().lower() == "duration":
                tag_dur = _parse_probe_duration_s(v)
                if tag_dur is not None:
                    return tag_dur
    raw_nb_frames = stream.get("nb_frames")
    if raw_nb_frames is not None and not isinstance(raw_nb_frames, bool):
        try:
            nb_frames = int(str(raw_nb_frames).strip())
        except ValueError:
            nb_frames = 0
        if nb_frames > 0:
            fps_val = _parse_probe_ratio_fps(
                stream.get("avg_frame_rate")
            ) or _parse_probe_ratio_fps(stream.get("r_frame_rate"))
            if fps_val is not None and fps_val > 0.0:
                dur_s = nb_frames / fps_val
                if math.isfinite(dur_s) and dur_s > 0.0:
                    return dur_s
    return None


def _probe_media_duration_ms(
    media_path: Path,
    ffprobe_bin: str | None = None,
    *,
    timeout_seconds: float = 15.0,
) -> int | None:
    """Probe the decodable video stream's duration in ms (excluding attached cover art)."""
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
                "-select_streams",
                "v",
                "-show_entries",
                "stream=codec_type,duration,duration_ts,time_base,nb_frames,"
                "avg_frame_rate,r_frame_rate:stream_disposition=attached_pic:"
                "stream_tags=DURATION:format=duration",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=float(timeout_seconds),
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoPlateRenderError(
            f"Timed out probing duration for '{media_path.name}': {exc}",
            code="video_plate_render_failed",
        ) from exc
    except OSError as exc:
        raise VideoPlateRenderError(
            f"Failed probing duration for '{media_path.name}': {exc}",
            code="video_plate_invalid",
        ) from exc
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout or "")
    except ValueError:
        return None
    if not isinstance(parsed, Mapping):
        return None
    streams = parsed.get("streams")
    has_decodable_video = False
    if isinstance(streams, list):
        for stream in streams:
            if not isinstance(stream, Mapping) or stream.get("codec_type") != "video":
                continue
            disp = stream.get("disposition")
            if isinstance(disp, Mapping):
                try:
                    if int(disp.get("attached_pic") or 0) == 1:
                        continue
                except (TypeError, ValueError):
                    pass
            has_decodable_video = True
            stream_dur_s = _extract_video_stream_duration_s(stream)
            if stream_dur_s is not None:
                return max(1, int(round(stream_dur_s * 1000.0)))
    if not has_decodable_video:
        return None
    fmt = parsed.get("format")
    if isinstance(fmt, Mapping):
        fmt_dur_s = _parse_probe_duration_s(fmt.get("duration"))
        if fmt_dur_s is not None:
            return max(1, int(round(fmt_dur_s * 1000.0)))
    return None


def _parse_probe_ratio_fps(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) and 0.0 < fval <= 240.0 else None
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned or cleaned in {"0/0", "N/A"}:
        return None
    num_s, sep, den_s = cleaned.partition("/")
    try:
        val = float(num_s) / float(den_s) if sep else float(num_s)
    except (ValueError, ZeroDivisionError):
        return None
    return val if math.isfinite(val) and 0.0 < val <= 240.0 else None


def _probe_media_video_fps(
    media_path: Path,
    ffprobe_bin: str | None = None,
    *,
    timeout_seconds: float = 15.0,
) -> float | None:
    """Probe the decodable video stream's effective FPS (excluding attached cover art)."""
    ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not ffprobe or timeout_seconds <= 0:
        return None
    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffprobe,
                "-v",
                "error",
                *HARDENED_FFMPEG_GLOBAL_ARGS,
                *hardened_video_input_args(media_path, default_container="mp4"),
                "-select_streams",
                "v",
                "-show_entries",
                "stream=codec_type,avg_frame_rate,r_frame_rate:stream_disposition=attached_pic",
                "-of",
                "json",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=float(timeout_seconds),
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout or "")
    except ValueError:
        return None
    streams = parsed.get("streams") if isinstance(parsed, dict) else None
    if not isinstance(streams, list):
        return None
    for stream in streams:
        if not isinstance(stream, Mapping) or stream.get("codec_type") != "video":
            continue
        disp = stream.get("disposition")
        if isinstance(disp, Mapping):
            try:
                if int(disp.get("attached_pic") or 0) == 1:
                    continue
            except (TypeError, ValueError):
                pass
        fps_val = _parse_probe_ratio_fps(stream.get("avg_frame_rate")) or _parse_probe_ratio_fps(
            stream.get("r_frame_rate")
        )
        if fps_val is not None:
            return fps_val
    return None


def _probe_video_frame_timestamps_ms(
    media_path: Path,
    *,
    start_ms: int,
    end_ms: int | None = None,
    ffprobe_bin: str | None = None,
    timeout_seconds: float = 5.0,
) -> list[int] | None:
    """Probe sorted packet timestamps (rel ms) inside ``[start_ms, end_ms)`` without decoding."""
    ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not ffprobe or timeout_seconds <= 0:
        return None
    deadline = time.monotonic() + float(timeout_seconds)
    # Determine the video stream's start_time so late-start timecode offsets (e.g. +5.0s)
    # align with FFmpeg's relative input seek / trim coordinates.
    stream_start_s = 0.0
    try:
        start_proc = subprocess.run(  # noqa: S603
            [
                ffprobe,
                "-v",
                "error",
                *HARDENED_FFMPEG_GLOBAL_ARGS,
                *hardened_video_input_args(media_path, default_container="mp4"),
                "-select_streams",
                "V:0",
                "-show_entries",
                "stream=start_time",
                "-of",
                "default=nw=1:nk=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=max(0.1, min(float(timeout_seconds), deadline - time.monotonic())),
        )
        if start_proc.returncode == 0:
            raw_start = (start_proc.stdout or "").strip().splitlines()
            if raw_start and raw_start[0].strip() not in ("", "N/A"):
                parsed_start = float(raw_start[0].strip())
                if math.isfinite(parsed_start) and parsed_start > 0.0:
                    stream_start_s = parsed_start
    except (subprocess.TimeoutExpired, OSError, ValueError):
        stream_start_s = 0.0

    rem = deadline - time.monotonic()
    if rem <= 0:
        return None
    safe_start = max(0, int(start_ms))
    read_start_s = max(0.0, stream_start_s + (safe_start / 1000.0) - 0.5)
    safe_end: int | None
    if end_ms is not None:
        safe_end = max(safe_start + 1, int(end_ms))
        read_end_s = stream_start_s + (safe_end / 1000.0) + 0.5
        read_interval = f"{read_start_s:.3f}%{read_end_s:.3f}"
    else:
        safe_end = None
        read_interval = f"{read_start_s:.3f}%+5.000"
    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffprobe,
                "-v",
                "error",
                *HARDENED_FFMPEG_GLOBAL_ARGS,
                *hardened_video_input_args(media_path, default_container="mp4"),
                "-select_streams",
                "V:0",
                "-read_intervals",
                read_interval,
                "-show_entries",
                "packet=pts_time,dts_time",
                "-of",
                "csv=p=0",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=max(0.1, rem),
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0:
        return None
    matched: set[int] = set()
    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        ts_s: float | None = None
        for field_val in parts:
            if not field_val or field_val == "N/A":
                continue
            try:
                parsed = float(field_val)
            except ValueError:
                continue
            if math.isfinite(parsed):
                ts_s = parsed
                break
        if ts_s is None:
            continue
        ts_ms_f = (ts_s - stream_start_s) * 1000.0
        if ts_ms_f < float(safe_start) - 1e-6:
            continue
        if safe_end is not None and ts_ms_f >= float(safe_end) - 1e-6:
            continue
        clamped_ms = max(safe_start, int(math.floor(ts_ms_f + 1e-6)))
        if safe_end is not None and clamped_ms >= safe_end:
            clamped_ms = max(safe_start, safe_end - 1)
        matched.add(clamped_ms)
    return sorted(matched)


def _is_assetless_qr_promo_layer(layer: Mapping[str, Any]) -> bool:
    """Return True iff an enabled layer is an assetless ``qr_promo`` with ``qr_target_url``."""
    if not bool(layer.get("enabled", True)):
        return False
    raw_img = (
        layer.get("image_path")
        or layer.get("asset_path")
        or layer.get("asset_ref")
        or layer.get("png_path")
        or layer.get("src")
    )
    if isinstance(raw_img, str) and raw_img.strip():
        return False
    layer_type_norm = str(layer.get("layer_type") or layer.get("type") or "").strip().lower()
    if layer_type_norm != OverlayLayerType.QR_PROMO.value:
        return False
    raw_layer_props = layer.get("props")
    layer_props: Mapping[str, Any] = (
        raw_layer_props if isinstance(raw_layer_props, Mapping) else {}
    )
    raw_qr_url = layer.get("qr_target_url") or layer_props.get("qr_target_url")
    return isinstance(raw_qr_url, str) and bool(raw_qr_url.strip())


def _inspect_browser_only_overlays(
    composition_layers: Sequence[Any] | None,
) -> tuple[bool, bool]:
    """Return ``(has_browser_only_overlay, has_required_browser_overlay)``."""
    has_browser_only = False
    has_required = False
    for layer in composition_layers or ():
        if not isinstance(layer, Mapping) or not bool(layer.get("enabled", True)):
            continue
        layer_id = str(layer.get("id") or "")
        layer_type = str(layer.get("layer_type") or layer.get("type") or "")
        if layer_id == "system_rtl_captions" or layer_type == "system_rtl_captions":
            continue
        raw_img = (
            layer.get("image_path")
            or layer.get("asset_path")
            or layer.get("asset_ref")
            or layer.get("png_path")
            or layer.get("src")
        )
        if isinstance(raw_img, str) and raw_img.strip():
            continue
        layer_type_norm = layer_type.strip().lower()
        raw_layer_props = layer.get("props")
        layer_props: Mapping[str, Any] = (
            raw_layer_props if isinstance(raw_layer_props, Mapping) else {}
        )
        is_custom_html = (
            layer_type_norm == OverlayLayerType.CUSTOM_HTML.value
            or bool(layer.get("html"))
            or bool(layer_props.get("html"))
        )
        if is_custom_html:
            has_browser_only = True
            if bool(layer.get("required")) or bool(layer_props.get("required")):
                has_required = True
    return has_browser_only, has_required


def is_video_plate_bundle(bundle_payload: Mapping[str, Any]) -> bool:
    """Return True iff the bundle should run strictly on the Python video_plate backend."""
    raw_backend = bundle_payload.get("render_backend")
    if isinstance(raw_backend, str) and raw_backend.strip():
        backend_norm = raw_backend.strip().lower()
        if backend_norm == "video_plate":
            return True
        if backend_norm in {"cdp_pipe", "hybrid", "cdp"}:
            return False
    beats = bundle_payload.get("beats")
    if isinstance(beats, list) and beats:
        return all(
            isinstance(beat, Mapping)
            and str(beat.get("visual_mode") or "").strip() == "video_plate"
            for beat in beats
        )
    return False


def _extract_ass_pill_events(
    composition_layers: Sequence[Any] | None,
    *,
    total_dur_ms: int,
    lang: str = "fa",
    lifted_ids_out: set[str] | None = None,
) -> tuple[list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Extract disclosure/sponsor & overlay badge pill events for zero-Chrome libass rendering."""
    disclosures: list[tuple[int, int, str]] = []
    badges: list[tuple[int, int, str]] = []
    safe_total = max(100, int(total_dur_ms))
    for layer in composition_layers or ():
        if not isinstance(layer, Mapping) or not bool(layer.get("enabled", True)):
            continue
        layer_id = str(layer.get("id") or "")
        layer_type = str(layer.get("layer_type") or layer.get("type") or "")
        layer_type_norm = layer_type.strip().lower()
        if layer_id == "system_rtl_captions" or layer_type_norm in {
            "system_rtl_captions",
            OverlayLayerType.RTL_CAPTIONS.value,
            OverlayLayerType.PROGRESS_BAR.value,
            OverlayLayerType.SAFE_ZONE_MASK.value,
            OverlayLayerType.QR_PROMO.value,
        }:
            continue
        raw_img = (
            layer.get("image_path")
            or layer.get("asset_path")
            or layer.get("asset_ref")
            or layer.get("png_path")
            or layer.get("src")
        )
        if isinstance(raw_img, str) and raw_img.strip():
            continue
        if layer_type_norm == OverlayLayerType.CUSTOM_HTML.value or bool(layer.get("html")):
            continue
        tw = layer.get("time_window")
        l_start = max(0, int(tw.get("start_ms", 0))) if isinstance(tw, Mapping) else 0
        raw_end = tw.get("end_ms") if isinstance(tw, Mapping) else None
        l_end = (
            max(l_start + 50, int(raw_end))
            if isinstance(raw_end, (int, float)) and not isinstance(raw_end, bool)
            else max(safe_total, l_start + 50)
        )
        raw_props = layer.get("props") if isinstance(layer.get("props"), Mapping) else {}
        raw_text = (
            layer.get("text")
            or layer.get("label")
            or layer.get("title")
            or layer.get("content")
            or layer.get("disclosure_label")
            or layer.get("sponsor_name")
            or layer.get("headline")
            or layer.get("cta_text")
            or raw_props.get("text")
            or raw_props.get("disclosure_text")
            or raw_props.get("disclosure_label")
            or raw_props.get("sponsor_name")
            or raw_props.get("headline")
            or raw_props.get("cta_text")
            or raw_props.get("label")
            or raw_props.get("title")
        )
        is_disclosure = (
            "disclosure" in layer_id.lower()
            or "disclosure" in layer_type_norm
            or layer_type_norm == OverlayLayerType.SPONSOR_BANNER.value
            or bool(layer.get("required"))
            or bool(layer.get("is_paid_promotion"))
        )
        cleaned = sanitize_ass_overlay_text(raw_text)
        if cleaned is None:
            if is_disclosure:
                is_fa = str(lang).lower().startswith("fa")
                cleaned = "محتوای حمایتی" if is_fa else "Paid Promotion"
            else:
                cleaned = sanitize_ass_overlay_text(layer_id.replace("_", " "))
        if not cleaned:
            continue
        formatted = wrap_rtl_bidi_line(cleaned) if _RTL_SCRIPT_RE.search(cleaned) else cleaned
        if lifted_ids_out is not None and layer_id:
            lifted_ids_out.add(layer_id)
        if is_disclosure:
            disclosures.append((l_start, l_end, formatted))
        else:
            badges.append((l_start, l_end, formatted))
    return disclosures, badges


def _append_ass_pill_overlays(
    ass_text: str,
    *,
    width: int,
    height: int,
    font_name: str,
    disclosures: Sequence[tuple[int, int, str]],
    badges: Sequence[tuple[int, int, str]],
) -> str:
    """Inject libass BorderStyle=3 pill-box styles and timed events into an ASS script."""
    if not disclosures and not badges:
        return ass_text
    pill_size = max(24, min(42, round(min(width, height) * 0.032)))
    margin_x = max(24, min(width // 6, 48))
    margin_top = max(32, min(height // 6, 96))
    style_lines: list[str] = []
    event_lines: list[str] = []
    if disclosures:
        # BorderStyle=3 renders a clean rounded-edge opaque pill box behind text (zero Chrome!).
        style_lines.append(
            f"Style: DisclosurePill,{font_name},{pill_size},&H00F8FAFC,&H003CA9E5,"
            f"&H640F172A,&H640F172A,-1,0,0,0,100,100,0,0,3,10,0,9,{margin_x},{margin_x},"
            f"{margin_top},1"
        )
        for s_ms, e_ms, txt in disclosures:
            event_lines.append(
                f"Dialogue: 3,{format_ass_timestamp(s_ms)},{format_ass_timestamp(e_ms)},"
                f"DisclosurePill,,0,0,0,,{txt}"
            )
    if badges:
        badge_top = margin_top + (pill_size + 24 if disclosures else 0)
        style_lines.append(
            f"Style: OverlayPill,{font_name},{pill_size},&H00E2E8F0,&H003CA9E5,"
            f"&H781E293B,&H781E293B,-1,0,0,0,100,100,0,0,3,9,0,7,{margin_x},{margin_x},"
            f"{badge_top},1"
        )
        for s_ms, e_ms, txt in badges:
            event_lines.append(
                f"Dialogue: 3,{format_ass_timestamp(s_ms)},{format_ass_timestamp(e_ms)},"
                f"OverlayPill,,0,0,0,,{txt}"
            )

    lines = ass_text.splitlines()
    out: list[str] = []
    inserted_styles = False
    for line in lines:
        if not inserted_styles and line.strip() == "[Events]":
            out.extend(style_lines)
            out.append("")
            inserted_styles = True
        out.append(line)
    if not inserted_styles:
        out.extend(style_lines)
    out.extend(event_lines)
    return "\n".join(out) + "\n"


def _build_video_plate_ass_file(
    bundle_payload: Mapping[str, Any],
    plate_segments: Sequence[Mapping[str, Any]],
    *,
    width: int,
    height: int,
    fps: int,
    hud_mode: HudMode,
    fonts_dir: Path | None,
    ass_out_path: Path,
    force_ass_overlays: bool = False,
    lifted_layer_ids_out: set[str] | None = None,
    include_captions: bool = True,
) -> Path | None:
    """Compile ASS captions, beat callouts/badges, and zero-Chrome disclosure/overlay pills."""
    beats = bundle_payload.get("beats") or []
    canvas = bundle_payload.get("canvas") or {}
    comp_graph = bundle_payload.get("composition_graph") or bundle_payload.get("graph") or {}
    comp_layers = (
        comp_graph.get("layers")
        if isinstance(comp_graph, Mapping) and comp_graph.get("layers") is not None
        else bundle_payload.get("layers")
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

    timeline = (
        bundle_payload.get("word_timeline") or bundle_payload.get("timeline") or {}
        if include_captions
        else {}
    )
    has_words = isinstance(timeline, Mapping) and bool(timeline.get("words"))
    use_ass_overlays = force_ass_overlays or hud_mode != "cdp_transparent"
    has_ass_callouts = use_ass_overlays and any(_beat_has_callout_or_badge(b) for b in beats)
    total_dur_ms = sum(int(seg["duration_ms"]) for seg in plate_segments) or 1000
    disclosures, pill_badges = (
        _extract_ass_pill_events(
            comp_layers if isinstance(comp_layers, Sequence) else None,
            total_dur_ms=total_dur_ms,
            lang=str(bundle_payload.get("lang") or "fa"),
            lifted_ids_out=lifted_layer_ids_out,
        )
        if use_ass_overlays
        else ([], [])
    )
    if not (has_words or has_ass_callouts or disclosures or pill_badges):
        return None
    if lifted_layer_ids_out is not None and has_words:
        lifted_layer_ids_out.add("system_rtl_captions")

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
    if use_ass_overlays and isinstance(beats, Sequence):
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
                ass_beats.append({**dict(beat_obj), "start_ms": seg_start, "end_ms": seg_end})
            else:
                ass_beats.append(beat_obj)

    ass_text = build_ass_subtitles(
        dict(timeline) if isinstance(timeline, Mapping) else {"words": []},
        graph_dict,
        bundle_payload.get("theme_pack"),
        fonts_dir=fonts_dir,
        beats=ass_beats,
    )
    raw_theme = bundle_payload.get("theme_pack")
    theme_caps = raw_theme.get("captions") if isinstance(raw_theme, Mapping) else None
    raw_font_chain = (
        str(theme_caps.get("font_caption") or "Vazirmatn")
        if isinstance(theme_caps, Mapping)
        else "Vazirmatn"
    )
    font_name = (
        sanitize_ass_overlay_text(_select_persian_font(raw_font_chain, default="Vazirmatn"))
        or "Vazirmatn"
    )
    ass_text = _append_ass_pill_overlays(
        ass_text,
        width=width,
        height=height,
        font_name=font_name,
        disclosures=disclosures,
        badges=pill_badges,
    )
    return write_ass_subtitles(ass_text, ass_out_path)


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
    chrome_bin: str | None = None,
    timeout_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], HudMode]:
    """Validate beats, plate files, trim windows, and HUD/overlay layers pre-TTS/FFmpeg."""
    if not beats:
        raise VideoPlateRenderError("Render bundle contains no beats", code="video_plate_invalid")
    deadline: float | None = None
    if timeout_seconds is not None:
        if (
            isinstance(timeout_seconds, bool)
            or not math.isfinite(float(timeout_seconds))
            or float(timeout_seconds) <= 0
        ):
            raise VideoPlateRenderError(
                f"Timed out before validating video_plate beats ({timeout_seconds!r})",
                code="video_plate_render_failed",
            )
        deadline = time.monotonic() + float(timeout_seconds)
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
            probe_timeout = 15.0
            if deadline is not None:
                probe_remaining = deadline - time.monotonic()
                if probe_remaining <= 0:
                    raise VideoPlateRenderError(
                        f"Timed out before probing duration for '{plate_path.name}'",
                        code="video_plate_render_failed",
                    )
                probe_timeout = min(15.0, probe_remaining)
            src_dur_ms = _probe_media_duration_ms(
                plate_path, ffprobe_bin, timeout_seconds=probe_timeout
            )
            if src_dur_ms is not None and in_ms >= src_dur_ms:
                raise VideoPlateRenderError(
                    f"beat '{beat.get('id', '?')}' plate_in_ms ({in_ms}) >= "
                    f"source duration ({src_dur_ms}ms)",
                    code="video_plate_invalid",
                )

        start_ms, end_ms, beat_cursor_ms = _resolve_video_plate_beat_interval(beat, beat_cursor_ms)
        seg_dur_ms = max(1, end_ms - start_ms)
        total_dur_ms += seg_dur_ms
        seg_entry: dict[str, Any] = {
            "path": plate_path,
            "duration_ms": seg_dur_ms,
            "in_ms": in_ms,
            "out_ms": out_ms,
            "loop": loop_flag,
        }
        raw_target_frames = beat.get("target_frames")
        if (
            isinstance(raw_target_frames, int)
            and not isinstance(raw_target_frames, bool)
            and raw_target_frames > 0
        ):
            seg_entry["n_frames"] = raw_target_frames
        plate_segments.append(seg_entry)
        if props.get("hud_png_ref") is not None:
            hud_path = _resolve_and_validate_plate_asset(
                props["hud_png_ref"],
                assets_root=resolved_assets,
                validator=validator,
                allowed_exts=_HUD_PNG_ALLOWED_EXTS,
                label=f"beat '{beat.get('id', '?')}' hud_png_ref",
            )
            hud_overlays.append({"path": hud_path, "start_ms": start_ms, "end_ms": end_ms})

    has_browser_only_overlay = False
    has_required_custom_html = False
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
            or layer.get("asset_ref")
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
            tw = layer.get("time_window")
            raw_l_start = tw.get("start_ms") if isinstance(tw, Mapping) else None
            l_start = (
                max(0, int(raw_l_start))
                if isinstance(raw_l_start, (int, float))
                and not isinstance(raw_l_start, bool)
                and math.isfinite(float(raw_l_start))
                else 0
            )
            raw_l_end = tw.get("end_ms") if isinstance(tw, Mapping) else None
            l_end = (
                max(l_start + 1, int(raw_l_end))
                if isinstance(raw_l_end, (int, float))
                and not isinstance(raw_l_end, bool)
                and math.isfinite(float(raw_l_end))
                else max(total_dur_ms, l_start + 1)
            )
            ov_entry: dict[str, Any] = {"path": ov_path, "start_ms": l_start, "end_ms": l_end}
            if layer_id:
                ov_entry["layer_id"] = layer_id
            hud_overlays.append(ov_entry)
        else:
            # Disclosures, sponsor banners, watermarks, lower thirds, and callouts render via
            # zero-Chrome libass BorderStyle=1/3 pill boxes; assetless qr_promo layers are
            # rejected explicitly because the browser HUD only draws a decorative 7x7 hash
            # (not a real scannable QR code); custom_html requires browser DOM via cdp_transparent.
            if _is_assetless_qr_promo_layer(layer):
                raise VideoPlateRenderError(
                    "Assetless qr_promo layer requires a pre-rendered QR PNG image asset "
                    "(browser HUD does not encode scannable QR codes)",
                    code="video_plate_invalid",
                )
            is_br_ly, is_req_ly = _inspect_browser_only_overlays([layer])
            if is_br_ly:
                has_browser_only_overlay = True
                if is_req_ly:
                    has_required_custom_html = True

    req_norm = str(requested_hud_mode or "auto").strip().lower()
    if require_local_hud_runtime:
        needs_chrome_probe = req_norm == "cdp_transparent" or (
            req_norm == "auto" and has_browser_only_overlay
        )
        chrome_ok = (
            _resolve_chrome_binary_compat(chrome_bin) is not None
            if needs_chrome_probe
            else False
        )
        hud_mode = resolve_hud_mode(
            req_norm,
            pictex_available=bool(hud_overlays),
            chrome_available=chrome_ok,
            has_browser_only_overlays=has_browser_only_overlay,
        )
    else:
        hud_mode = resolve_hud_mode(
            req_norm,
            pictex_available=bool(hud_overlays),
            chrome_available=(req_norm == "cdp_transparent") or has_browser_only_overlay,
            has_browser_only_overlays=has_browser_only_overlay,
        )
    if has_required_custom_html and hud_mode != "cdp_transparent":
        raise VideoPlateRenderError(
            "Required custom_html overlay layer requires cdp_transparent (Chromium/Chrome)",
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


def _resolve_chrome_binary_compat(chrome_bin: str | None = None) -> Path | None:
    """Call ``resolve_chrome_binary`` preserving 0-arg monkeypatches when ``chrome_bin`` is None."""
    if chrome_bin is not None:
        return resolve_chrome_binary(chrome_bin)
    return resolve_chrome_binary()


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
        try:
            if not root.is_dir():
                continue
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


@contextlib.contextmanager
def _prepare_render_bundle_file(
    bundle_payload: dict[str, Any],
    bundle_path: Path | None,
    default_path: Path,
) -> Generator[tuple[Path, Path]]:
    """Yield ``(reported_bundle_path, exec_bundle_path)`` without clobbering existing files.

    When a caller passes an existing ``bundle_path`` (such as a producer-owned ``bundle.json``
    in a cross-user systemd IPC queue), never atomically replace that file (which would overwrite
    its owner/mode/inode with a worker-owned ``0600`` temp file). Instead, stage a private
    worker-owned copy cleaned up on exit.
    """
    if bundle_path is not None:
        resolved_caller = Path(bundle_path).resolve()
        if resolved_caller.exists():
            with tempfile.TemporaryDirectory(prefix="pc_bundle_") as tmp_dir:
                staged_bundle = Path(tmp_dir) / resolved_caller.name
                _write_json_atomic(staged_bundle, bundle_payload)
                yield resolved_caller, staged_bundle
            return
        _write_json_atomic(resolved_caller, bundle_payload)
        yield resolved_caller, resolved_caller
        return

    resolved_default = Path(default_path).resolve()
    _write_json_atomic(resolved_default, bundle_payload)
    yield resolved_default, resolved_default


def derive_preview_frame_target(
    target_file: Path,
    *,
    frame_format: str = "jpeg",
    has_contact_sheet: bool = False,
) -> Path:
    """Return the ``--output`` path passed to cdp_pipe.mjs for ``--preview-frames``."""
    if not has_contact_sheet:
        return target_file
    default_ext = ".png" if frame_format == "png" else ".jpg"
    preview_ext = target_file.suffix or default_ext
    return target_file.with_name(f"{target_file.stem}_preview{preview_ext}")


def derive_preview_output_paths(
    target_file: Path,
    *,
    preview_frames: Sequence[int] | None = None,
    has_contact_sheet: bool = False,
    frame_format: str = "jpeg",
) -> list[Path]:
    """Enumerate every concrete output file path written by preview/contact-sheet rendering.

    Shared between ``Chrome158CdpFfmpegBackend.execute_preview_frames`` and
    ``preview_queue._validate_preview_output_target`` so CWE-61 containment/symlink checks
    always match every file emitted by Python and ``renderer/engine/cdp_pipe.mjs``.
    """
    default_ext = ".png" if frame_format == "png" else ".jpg"
    paths: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        if p not in seen:
            seen.add(p)
            paths.append(p)

    _add(target_file)
    base_ext = target_file.suffix or default_ext
    if preview_frames:
        frame_base = derive_preview_frame_target(
            target_file,
            frame_format=frame_format,
            has_contact_sheet=has_contact_sheet,
        )
        frame_ext = frame_base.suffix or default_ext
        _add(frame_base)
        for ms in preview_frames:
            _add(frame_base.with_name(f"{frame_base.stem}_f{str(ms).zfill(4)}ms{frame_ext}"))
            _add(target_file.with_name(f"{target_file.stem}_f{str(ms).zfill(4)}ms{base_ext}"))
    elif has_contact_sheet:
        _add(
            derive_preview_frame_target(
                target_file,
                frame_format=frame_format,
                has_contact_sheet=True,
            )
        )
    return paths


def _should_strip_browser_hud_layer(
    layer_obj: Any,
    *,
    strip_sys_captions: bool,
    ffmpeg_owned_layer_ids: set[str],
) -> bool:
    """Return True if a layer is already owned by libass or FFmpeg static PNG overlays."""
    if not isinstance(layer_obj, Mapping):
        return False
    layer_id = str(layer_obj.get("id") or layer_obj.get("layer_id") or "")
    layer_type = str(layer_obj.get("layer_type") or layer_obj.get("type") or "")
    if strip_sys_captions and (
        layer_id == "system_rtl_captions" or layer_type == "system_rtl_captions"
    ):
        return True
    if layer_id and layer_id in ffmpeg_owned_layer_ids:
        return True
    if not layer_id:
        raw_img = (
            layer_obj.get("image_path")
            or layer_obj.get("asset_path")
            or layer_obj.get("asset_ref")
            or layer_obj.get("png_path")
            or layer_obj.get("src")
        )
        if isinstance(raw_img, str) and raw_img.strip():
            return True
    return False


def _compute_render_timeout(
    bundle_payload: dict[str, Any],
    timeout_seconds: float | None,
) -> float:
    """Determine subprocess timeout (default 300s, scaled by frame count and duration)."""
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")
        return float(timeout_seconds)

    raw_dur: Any = None
    raw_fps: Any = None
    raw_frames: Any = None
    graph = bundle_payload.get("composition_graph")
    if isinstance(graph, dict):
        raw_dur = graph.get("total_duration_ms")
        raw_fps = graph.get("fps")
    canvas = bundle_payload.get("canvas")
    if isinstance(canvas, dict):
        if raw_dur is None:
            raw_dur = canvas.get("total_duration_ms")
        if raw_fps is None:
            raw_fps = canvas.get("fps")
        raw_frames = canvas.get("total_frames")

    dur_ms = (
        float(raw_dur)
        if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool) and raw_dur > 0
        else 0.0
    )
    fps = (
        max(1.0, min(120.0, float(raw_fps)))
        if isinstance(raw_fps, (int, float)) and not isinstance(raw_fps, bool) and raw_fps > 0
        else 30.0
    )
    if isinstance(raw_frames, (int, float)) and not isinstance(raw_frames, bool) and raw_frames > 0:
        frame_count = int(raw_frames)
    elif dur_ms > 0:
        frame_count = max(1, math.ceil((dur_ms / 1000.0) * fps))
    else:
        frame_count = 0

    candidates = [_DEFAULT_RENDER_TIMEOUT_SECONDS]
    if frame_count > 400:
        # Budget ~0.45s/frame + 120s margin so 60s @ 30fps (1800f -> 930s) never times out on CPU
        candidates.append(frame_count * 0.45 + 120.0)
    if dur_ms > 60_000:
        candidates.append((dur_ms / 1000.0) * 5.0 + 120.0)
    return min(_MAX_RENDER_TIMEOUT_SECONDS, max(candidates))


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


def _canonicalize_hybrid_allowed_roots(
    allowed_roots: Sequence[Path] | None,
) -> tuple[Path, ...] | None:
    if allowed_roots is None:
        return None
    roots = tuple(Path(r).resolve() for r in allowed_roots)
    if not roots:
        raise VideoPlateRenderError(
            "allowed_roots must not be empty when specified",
            code="video_plate_invalid",
        )
    return roots


def _validate_hybrid_input_file(
    raw_path: Path | str,
    *,
    label: str,
    canonical_roots: tuple[Path, ...] | None = None,
) -> Path:
    raw_str = os.fspath(raw_path)
    if not raw_str or "\x00" in raw_str:
        raise VideoPlateRenderError(
            f"{label} path is invalid: {raw_path!r}",
            code="video_plate_invalid",
        )
    candidate = Path(raw_str)
    if candidate.is_symlink():
        raise VideoPlateRenderError(
            f"{label} symlink is not allowed: {candidate}",
            code="video_plate_invalid",
        )
    try:
        st = os.lstat(candidate)
    except OSError:
        raise VideoPlateRenderError(
            f"{label} missing or empty: {candidate}",
            code="video_plate_invalid",
        ) from None
    if stat_mod.S_ISLNK(st.st_mode):
        raise VideoPlateRenderError(
            f"{label} symlink is not allowed: {candidate}",
            code="video_plate_invalid",
        )
    if not stat_mod.S_ISREG(st.st_mode) or st.st_size <= 0:
        raise VideoPlateRenderError(
            f"{label} missing, non-regular, or empty: {candidate}",
            code="video_plate_invalid",
        )
    resolved = candidate.resolve()
    if canonical_roots is not None and not any(
        resolved.is_relative_to(root) for root in canonical_roots
    ):
        raise VideoPlateRenderError(
            f"{label} resides outside allowed roots: {resolved}",
            code="video_plate_invalid",
        )
    return resolved


def _validate_hybrid_output_path(
    raw_path: Path | str,
    *,
    canonical_roots: tuple[Path, ...] | None = None,
) -> Path:
    raw_str = os.fspath(raw_path)
    if not raw_str or "\x00" in raw_str:
        raise VideoPlateRenderError(
            f"Output path is invalid: {raw_path!r}",
            code="video_plate_invalid",
        )
    candidate = Path(raw_str)
    if candidate.is_symlink():
        raise VideoPlateRenderError(
            f"Output path symlink is not allowed: {candidate}",
            code="video_plate_invalid",
        )
    if candidate.exists() and not candidate.is_file():
        raise VideoPlateRenderError(
            f"Output path is not a regular file: {candidate}",
            code="video_plate_invalid",
        )
    resolved = candidate.resolve()
    if canonical_roots is not None and not any(
        resolved.is_relative_to(root) for root in canonical_roots
    ):
        raise VideoPlateRenderError(
            f"Output path resides outside allowed roots: {resolved}",
            code="video_plate_invalid",
        )
    return resolved


def _validate_hybrid_optional_dir(
    raw_path: Path | str,
    *,
    label: str,
    canonical_roots: tuple[Path, ...] | None = None,
) -> Path:
    raw_str = os.fspath(raw_path)
    if not raw_str or "\x00" in raw_str:
        raise VideoPlateRenderError(
            f"{label} path is invalid: {raw_path!r}",
            code="video_plate_invalid",
        )
    candidate = Path(raw_str)
    if candidate.is_symlink():
        raise VideoPlateRenderError(
            f"{label} symlink is not allowed: {candidate}",
            code="video_plate_invalid",
        )
    resolved = candidate.resolve()
    if not resolved.is_dir():
        raise VideoPlateRenderError(
            f"{label} directory missing: {resolved}",
            code="video_plate_invalid",
        )
    if canonical_roots is not None and not any(
        resolved.is_relative_to(root) for root in canonical_roots
    ):
        raise VideoPlateRenderError(
            f"{label} resides outside allowed roots: {resolved}",
            code="video_plate_invalid",
        )
    return resolved


def assemble_hybrid_segments_concat_copy(
    segment_paths: Sequence[Path | str],
    mastered_audio_path: Path | str | None,
    output_path: Path | str,
    *,
    audio_stream_copy: bool = True,
    ffmpeg_bin: str | None = None,
    timeout_seconds: float = _DEFAULT_RENDER_TIMEOUT_SECONDS,
    allowed_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Pattern A: lossless concat-copy of identical silent BT.709/90k/0.5s-GOP segments + audio."""
    if not segment_paths:
        raise VideoPlateRenderError(
            "At least one rendered segment is required for hybrid concat copy",
            code="video_plate_invalid",
        )
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise VideoPlateRenderError(
            "FFmpeg binary ('ffmpeg') is required for hybrid concat assembly",
            code="video_plate_render_failed",
        )
    canonical_roots = _canonicalize_hybrid_allowed_roots(allowed_roots)
    resolved_segments: list[Path] = [
        _validate_hybrid_input_file(
            raw_seg,
            label=f"Hybrid concat segment[{idx}]",
            canonical_roots=canonical_roots,
        )
        for idx, raw_seg in enumerate(segment_paths)
    ]

    resolved_audio: Path | None = None
    if mastered_audio_path is not None:
        resolved_audio = _validate_hybrid_input_file(
            mastered_audio_path,
            label="Mastered audio file",
            canonical_roots=canonical_roots,
        )

    resolved_output = _validate_hybrid_output_path(
        output_path,
        canonical_roots=canonical_roots,
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    staged = resolved_output.parent / f".{resolved_output.stem}.{uuid.uuid4().hex}.tmp.mp4"
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="pc_hybrid_concat_") as tmp_dir:
            manifest_path = Path(tmp_dir) / "segments.concat.txt"
            manifest_path.write_text(
                format_concat_manifest(resolved_segments),
                encoding="utf-8",
            )
            cmd = build_hybrid_concat_copy_cmd(
                manifest_path,
                staged,
                audio_path=resolved_audio,
                audio_stream_copy=audio_stream_copy,
                ffmpeg_bin=resolved_ffmpeg,
            )
            rc, stdout_s, stderr_s = _run_ffmpeg_subprocess(
                cmd,
                timeout_seconds=timeout_seconds,
                label="FFmpeg hybrid concat copy",
            )
            if rc != 0 or not staged.is_file() or staged.stat().st_size <= 0:
                detail = redact_secrets((stderr_s or stdout_s or "").strip()[-1500:])
                raise VideoPlateRenderError(
                    f"FFmpeg hybrid concat copy failed (rc={rc}): {detail}",
                    code="video_plate_render_failed",
                )
        os.replace(staged, resolved_output)
    finally:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)

    elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
    return {
        "output_mp4": str(resolved_output),
        "mode": "hybrid_concat_copy",
        "segment_count": len(resolved_segments),
        "audio_stream_copy": bool(
            resolved_audio is not None
            and audio_stream_copy
            and resolved_audio.suffix.lower() in {".m4a", ".aac"}
        ),
        "bytes": resolved_output.stat().st_size,
        "elapsed_ms": elapsed_ms,
    }


def assemble_hybrid_segments_xfade(
    segment_specs: Sequence[Mapping[str, Any]],
    mastered_audio_path: Path | str | None,
    output_path: Path | str,
    *,
    ass_path: Path | str | None = None,
    scrim_png_path: Path | str | None = None,
    fonts_dir: Path | str | None = None,
    hud_overlays: Sequence[Mapping[str, Any]] | None = None,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    default_transition: str = "fade",
    default_transition_duration_ms: int = 250,
    audio_stream_copy: bool = True,
    profile: str = "6gb_studio",
    preset: str | None = None,
    ffmpeg_bin: str | None = None,
    timeout_seconds: float = _DEFAULT_RENDER_TIMEOUT_SECONDS,
    allowed_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Pattern B: single-pass xfade + static PNG scrim + global ASS -> single libx264 + copy."""
    if not segment_specs:
        raise VideoPlateRenderError(
            "At least one segment_spec is required for hybrid xfade assembly",
            code="video_plate_invalid",
        )
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise VideoPlateRenderError(
            "FFmpeg binary ('ffmpeg') is required for hybrid xfade assembly",
            code="video_plate_render_failed",
        )
    canonical_roots = _canonicalize_hybrid_allowed_roots(allowed_roots)
    normalized_specs: list[dict[str, Any]] = []
    for idx, seg in enumerate(segment_specs):
        if not isinstance(seg, Mapping) or "path" not in seg:
            raise VideoPlateRenderError(
                f"Hybrid xfade segment[{idx}] must be a mapping with 'path'",
                code="video_plate_invalid",
            )
        seg_p = _validate_hybrid_input_file(
            seg["path"],
            label=f"Hybrid xfade segment[{idx}]",
            canonical_roots=canonical_roots,
        )
        normalized_specs.append({**dict(seg), "path": seg_p})

    resolved_audio: Path | None = None
    if mastered_audio_path is not None:
        resolved_audio = _validate_hybrid_input_file(
            mastered_audio_path,
            label="Mastered audio file",
            canonical_roots=canonical_roots,
        )

    resolved_ass: Path | None = None
    if ass_path is not None:
        resolved_ass = _validate_hybrid_input_file(
            ass_path,
            label="ASS subtitle file",
            canonical_roots=canonical_roots,
        )

    resolved_scrim: Path | None = None
    if scrim_png_path is not None:
        resolved_scrim = _validate_hybrid_input_file(
            scrim_png_path,
            label="Scrim PNG file",
            canonical_roots=canonical_roots,
        )

    resolved_fonts_dir: Path | None = None
    if fonts_dir is not None:
        resolved_fonts_dir = _validate_hybrid_optional_dir(
            fonts_dir,
            label="Fonts directory",
            canonical_roots=canonical_roots,
        )

    normalized_hud_overlays: list[dict[str, Any]] = []
    for idx, raw_ov in enumerate(hud_overlays or ()):
        if not isinstance(raw_ov, Mapping) or "path" not in raw_ov:
            raise VideoPlateRenderError(
                f"Hybrid xfade hud_overlays[{idx}] must be a mapping with 'path'",
                code="video_plate_invalid",
            )
        ov_path = _validate_hybrid_input_file(
            raw_ov["path"],
            label=f"Hybrid xfade hud_overlays[{idx}]",
            canonical_roots=canonical_roots,
        )
        normalized_hud_overlays.append({**dict(raw_ov), "path": ov_path})

    resolved_output = _validate_hybrid_output_path(
        output_path,
        canonical_roots=canonical_roots,
    )
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    staged = resolved_output.parent / f".{resolved_output.stem}.{uuid.uuid4().hex}.tmp.mp4"
    t0 = time.monotonic()
    try:
        cmd = build_hybrid_xfade_cmd(
            normalized_specs,
            staged,
            width=width,
            height=height,
            fps=fps,
            audio_path=resolved_audio,
            audio_stream_copy=audio_stream_copy,
            ass_path=resolved_ass,
            fonts_dir=resolved_fonts_dir,
            scrim_png_path=resolved_scrim,
            hud_overlays=normalized_hud_overlays or None,
            default_transition=default_transition,
            default_transition_duration_ms=default_transition_duration_ms,
            profile=profile,
            preset=preset,
            ffmpeg_bin=resolved_ffmpeg,
        )
        rc, stdout_s, stderr_s = _run_ffmpeg_subprocess(
            cmd,
            timeout_seconds=timeout_seconds,
            label="FFmpeg hybrid xfade assembly",
        )
        if rc != 0 or not staged.is_file() or staged.stat().st_size <= 0:
            detail = redact_secrets((stderr_s or stdout_s or "").strip()[-1500:])
            raise VideoPlateRenderError(
                f"FFmpeg hybrid xfade assembly failed (rc={rc}): {detail}",
                code="video_plate_render_failed",
            )
        os.replace(staged, resolved_output)
    finally:
        with contextlib.suppress(OSError):
            staged.unlink(missing_ok=True)

    elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
    return {
        "output_mp4": str(resolved_output),
        "mode": "hybrid_xfade",
        "segment_count": len(normalized_specs),
        "audio_stream_copy": bool(
            resolved_audio is not None
            and audio_stream_copy
            and resolved_audio.suffix.lower() in {".m4a", ".aac"}
        ),
        "ass_path": str(resolved_ass) if resolved_ass is not None else None,
        "scrim_png_path": str(resolved_scrim) if resolved_scrim is not None else None,
        "bytes": resolved_output.stat().st_size,
        "elapsed_ms": elapsed_ms,
    }


def build_static_icon_overlay_filter(
    icon_overlays: Sequence[Mapping[str, Any]],
    *,
    base_label: str = "0:v",
    first_input_index: int = 1,
) -> tuple[list[str], str, str]:
    """Build zero-Chrome FFmpeg input args + timed overlay chain for rasterized PNG icons."""
    input_args: list[str] = []
    filter_parts: list[str] = []
    cur_label = base_label
    inp_idx = int(first_input_index)

    for idx, item in enumerate(icon_overlays):
        raw_path = str(item.get("png_path") or "").strip()
        if not raw_path:
            continue
        png_path = Path(raw_path)
        if png_path.suffix.lower() != ".png":
            raise VideoPlateRenderError(f"Static icon overlay must be a .png file: {raw_path!r}")
        x_px = int(item.get("x", 0))
        y_px = int(item.get("y", 0))
        start_s = max(0.0, float(item.get("start_s", 0.0)))
        end_s = float(item.get("end_s", start_s + 2.0))
        if not (math.isfinite(start_s) and math.isfinite(end_s) and end_s > start_s):
            raise VideoPlateRenderError(
                f"Static icon overlay requires finite end_s > start_s (got {start_s}..{end_s})"
            )
        input_args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(png_path)])
        out_label = f"icv{idx}"
        filter_parts.append(
            f"[{cur_label}][{inp_idx}:v]overlay=x={x_px}:y={y_px}:"
            f"enable='between(t,{start_s:.3f},{end_s:.3f})'[{out_label}]"
        )
        cur_label = out_label
        inp_idx += 1

    return input_args, ";".join(filter_parts), cur_label


def resolve_caption_renderer(
    requested: str | None = None,
    *,
    skia_available: bool | None = None,
) -> Literal["ass", "pictex_pill"]:
    """Resolve opt-in caption renderer (default 'ass' with 0 MiB / 0 ms Tier-2 overhead)."""
    mode = str(requested or "ass").strip().lower()
    if mode == "ass":
        return "ass"
    if mode != "pictex_pill":
        raise VideoPlateRenderError(
            f"Unsupported caption_renderer {requested!r}; expected 'ass' or 'pictex_pill'",
            code="video_plate_invalid",
        )
    if skia_available is None:
        skia_available = importlib.util.find_spec("skia") is not None
    if not skia_available:
        raise VideoPlateRenderError(
            "caption_renderer='pictex_pill' requires optional extra 'cutaway' (skia-python>=144.1)",
            code="video_plate_invalid",
        )
    return "pictex_pill"


def build_pictex_pill_ffmpeg_args(
    plate_segments: list[dict[str, Any]],
    output_mp4: Path,
    *,
    band_rect: Mapping[str, int],
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    audio_path: Path | None = None,
    audio_stream_copy: bool = False,
    no_audio: bool = False,
    profile: str = "6gb_studio",
    preset: str | None = None,
) -> list[str]:
    """Build single-pipe image2pipe FFmpeg args for tight-cropped pictex_pill captions."""
    band_x = max(0, int(band_rect.get("x", 0)))
    band_y = max(0, int(band_rect.get("y", 0)))
    return build_video_plate_ffmpeg_args(
        plate_segments,
        output_mp4,
        width=width,
        height=height,
        fps=fps,
        audio_path=audio_path,
        audio_stream_copy=audio_stream_copy,
        no_audio=no_audio,
        ass_path=None,
        hud_pipe_input=True,
        hud_pipe_pix_fmt="png",
        hud_pipe_x=band_x,
        hud_pipe_y=band_y,
        profile=profile,
        preset=preset,
    )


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
        resolved: dict[str, Any] | None = None
        cfg_path = self._settings.resolved_config_dir() / "runtime_profiles.json"
        if cfg_path.is_file():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                profiles = raw.get("profiles", raw)
                if isinstance(profiles, dict) and isinstance(profiles.get(profile), dict):
                    resolved = dict(profiles[profile])
            except (OSError, ValueError):
                pass
        if resolved is None:
            resolved = dict(_DEFAULT_PROFILES.get(profile, _DEFAULT_PROFILES["6gb_studio"]))
        gov_limits = RUNTIME_PROFILE_LIMITS.get(profile)
        if gov_limits is not None:
            max_threads = int(gov_limits["ffmpeg_threads"])
            raw_threads = resolved.get("x264_threads", max_threads)
            try:
                parsed_threads = int(raw_threads)
            except (TypeError, ValueError):
                parsed_threads = max_threads
            resolved["x264_threads"] = max(1, min(parsed_threads, max_threads))
        return resolved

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
        vf_filter = build_bt709_vf(
            width=graph.width,
            height=graph.height,
            source_width=source_width,
            source_height=source_height,
            scale_mode="lanczos",
            include_setsar=False,
        )
        encode_args = build_h264_broadcast_encode_args(
            fps=graph.fps,
            profile=profile,
            profile_overrides=prof,
            preset=preset,
            crf=20,
            video_track_timescale=None,
            emit_r=False,
            emit_gop_flags=False,
        )

        # IMPORTANT: STRICTLY NO "-use_editlist 0" so AAC priming delay stays in sync!
        # Stdin video format matches renderer/engine/cdp_pipe.mjs (`image2pipe` + `mjpeg`|`png`).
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
            *hardened_audio_input_args(audio_path, include_probe_caps=False),
            "-i",
            str(audio_path),
            "-vf",
            vf_filter,
            *encode_args,
        ]
        copy_audio = (
            audio_stream_copy and Path(audio_path).suffix.lower() in {".m4a", ".aac"}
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
        args.extend(["-movflags", "+faststart", "-shortest", str(output_path)])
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
        jpeg_quality: int | None = None,
        preset: str | None = None,
        port: int = 0,
        dry_run: bool = False,
        render_tier: str | None = None,
    ) -> list[str]:
        """Build validated CLI arguments for invoking renderer/engine/cdp_pipe.mjs."""
        effective_profile = profile or self._settings.runtime_profile
        prof = self._load_profile(effective_profile)
        validated_format = _validate_frame_format(frame_format)
        validated_tier = validate_render_tier(render_tier)
        if jpeg_quality is not None:
            validated_quality: int | None = _validate_jpeg_quality(jpeg_quality)
        elif validated_tier is None:
            validated_quality = _validate_jpeg_quality(_DEFAULT_JPEG_QUALITY)
        else:
            validated_quality = None

        if preset is not None or validated_tier is None:
            effective_preset: str | None = _resolve_x264_preset(effective_profile, prof, preset)
        else:
            effective_preset = None

        cli_args: list[str] = [
            "--bundle",
            str(bundle_path),
            "--output",
            str(output_path),
            "--profile",
            effective_profile,
            "--frame-format",
            validated_format,
        ]
        if validated_quality is not None:
            cli_args.extend(["--jpeg-quality", str(validated_quality)])
        if effective_preset is not None:
            cli_args.extend(["--preset", effective_preset])
        if validated_tier is not None:
            cli_args.extend(["--render-tier", validated_tier])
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
        jpeg_quality: int | None = None,
        preset: str | None = None,
        port: int = 0,
        chrome_bin: str | None = None,
        timeout_seconds: float | None = None,
        render_tier: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist bundle JSON and execute live CDP -> FFmpeg MP4 render."""
        validated_tier = validate_render_tier(render_tier)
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
        with _prepare_render_bundle_file(
            bundle_payload,
            bundle_path,
            resolved_output.parent / "render_bundle.json",
        ) as (reported_bundle, exec_bundle):
            cli_args = self.build_cdp_pipe_cli_args(
                exec_bundle,
                resolved_output,
                profile=profile,
                audio_path=audio_path,
                assets_root=assets_root,
                audio_stream_copy=audio_stream_copy,
                frame_format=frame_format,
                jpeg_quality=jpeg_quality,
                preset=preset,
                port=port,
                render_tier=validated_tier,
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
            "bundle_path": str(reported_bundle),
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

        with _prepare_render_bundle_file(
            bundle_payload,
            bundle_path,
            target_file.parent / "preview_bundle.json",
        ) as (reported_bundle, exec_bundle):
            # Direct Python dispatch for video_plate contact sheets (no Node hop).
            is_plate_bundle = is_video_plate_bundle(bundle_payload)
            if is_plate_bundle and validated_sheet is not None and not validated_timestamps:
                try:
                    sheet_res = self.execute_video_plate_contact_sheet(
                        bundle_payload,
                        target_file,
                        contact_sheet=validated_sheet,
                        bundle_path=reported_bundle,
                        assets_root=assets_root,
                        frame_format=validated_format,
                        chrome_bin=chrome_bin,
                        timeout_seconds=float(timeout_seconds),
                    )
                except VideoPlateRenderError as exc:
                    if exc.code == "video_plate_render_failed":
                        raise RuntimeError(str(exc)) from exc
                    raise
                return {
                    "output_path": str(target_file),
                    "bundle_path": str(reported_bundle),
                    "images": [str(target_file)],
                    "contact_sheet_path": str(target_file),
                    "bytes": int(sheet_res["bytes"]),
                    "preview_frames": [],
                    "contact_sheet": validated_sheet,
                    "contact_sheet_timestamps_ms": sheet_res["timestamps_ms"],
                    "elapsed_ms": int(sheet_res["elapsed_ms"]),
                    "chrome_path": sheet_res.get("chrome_path"),
                    "render_backend": "video_plate",
                }

            node_bin = shutil.which("node")
            if not node_bin:
                raise RuntimeError(
                    "Node.js binary ('node') is required for preview frame rendering"
                )

            cdp_pipe_path = self._resolve_cdp_pipe_script()
            if not cdp_pipe_path.is_file():
                raise RuntimeError(f"CDP render script not found: {cdp_pipe_path}")

            chrome_path = resolve_chrome_binary(chrome_bin)
            if chrome_path is None:
                raise RuntimeError(
                    "No executable Chromium/Chrome binary found. Install Chromium or set "
                    "PERSIANCRAFT_CHROME_BIN / CHROME_PATH."
                )

            # cdp_pipe.mjs keeps --preview-frames and --contact-sheet separate per invocation.
            # For video_plate bundles requesting BOTH preview_frames and contact_sheet, run frame
            # capture via cdp_pipe.mjs and execute the contact sheet directly in Python.
            run_python_plate_sheet = bool(
                is_plate_bundle and validated_sheet is not None and validated_timestamps
            )
            invocations: list[tuple[list[str], Path]] = []
            base_args: list[str] = [
                "--bundle",
                str(exec_bundle),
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
                preview_target = derive_preview_frame_target(
                    target_file,
                    frame_format=validated_format,
                    has_contact_sheet=True,
                )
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
                if not run_python_plate_sheet:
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
                inv_timeout = (
                    float(timeout_seconds) if inv_idx == 0 else (deadline - time.monotonic())
                )
                if inv_timeout <= 0:
                    raise RuntimeError(
                        f"Preview render for {inv_output} timed out after "
                        f"{float(timeout_seconds):.1f}s"
                    )
                cmd = [node_bin, str(cdp_pipe_path), *cli_args]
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
                            parsed_out.get("timestamps_ms")
                            if isinstance(parsed_out, dict)
                            else None
                        )
                        if (
                            isinstance(raw_ts, list)
                            and raw_ts
                            and all(
                                isinstance(v, int) and not isinstance(v, bool) for v in raw_ts
                            )
                        ):
                            stdout_timestamps = list(raw_ts)

            if run_python_plate_sheet:
                assert validated_sheet is not None
                remaining_sheet_timeout = deadline - time.monotonic()
                if remaining_sheet_timeout <= 0:
                    raise RuntimeError(
                        f"Preview render for {target_file} timed out after "
                        f"{float(timeout_seconds):.1f}s"
                    )
                try:
                    sheet_res = self.execute_video_plate_contact_sheet(
                        bundle_payload,
                        target_file,
                        contact_sheet=validated_sheet,
                        bundle_path=reported_bundle,
                        assets_root=assets_root,
                        frame_format=validated_format,
                        chrome_bin=chrome_bin,
                        timeout_seconds=remaining_sheet_timeout,
                    )
                except VideoPlateRenderError as exc:
                    if exc.code == "video_plate_render_failed":
                        raise RuntimeError(str(exc)) from exc
                    raise
                resolved_sheet_img = target_file.resolve()
                if (
                    resolved_sheet_img not in seen_images
                    and resolved_sheet_img.is_file()
                    and resolved_sheet_img.stat().st_size > 0
                ):
                    seen_images.add(resolved_sheet_img)
                    generated_images.append(resolved_sheet_img)
                raw_sheet_ts = sheet_res.get("timestamps_ms")
                if isinstance(raw_sheet_ts, list) and raw_sheet_ts:
                    stdout_timestamps = [int(v) for v in raw_sheet_ts]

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
            "bundle_path": str(reported_bundle),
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
        no_audio: bool = False,
        fonts_dir: Path | None = None,
        preset: str | None = None,
        chrome_bin: str | None = None,
        timeout_seconds: float | None = None,
        enable_bottom_scrim: bool | None = None,
        render_tier: str | None = None,
    ) -> dict[str, Any]:
        """Validate video_plate beats/HUD refs, burn RTL ASS captions, and mux Rec. 709 MP4."""
        validated_tier = validate_render_tier(render_tier)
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
        effective_timeout = _compute_render_timeout(bundle_payload, timeout_seconds)
        t0 = time.monotonic()
        deadline = t0 + effective_timeout

        with _prepare_render_bundle_file(
            bundle_payload,
            bundle_path,
            resolved_output.parent / "render_bundle.json",
        ) as (reported_bundle, exec_bundle):
            width, height, fps = _resolve_bundle_canvas(bundle_payload)
            width, height, fps = resolve_render_tier_canvas(width, height, fps, validated_tier)
            effective_preset = preset
            if validated_tier is not None and effective_preset is None:
                effective_preset = str(RENDER_TIERS[validated_tier]["preset"])
            beats = bundle_payload.get("beats") or []
            if not isinstance(beats, list):
                raise VideoPlateRenderError(
                    "Render bundle 'beats' must be a list", code="video_plate_invalid"
                )
            comp_graph = (
                bundle_payload.get("composition_graph") or bundle_payload.get("graph") or {}
            )
            comp_layers = (
                comp_graph.get("layers")
                if isinstance(comp_graph, dict) and comp_graph.get("layers") is not None
                else bundle_payload.get("layers")
            )
            validate_remaining = deadline - time.monotonic()
            plate_segments, hud_overlays, hud_mode = validate_video_plate_beats(
                beats,
                assets_root=resolved_assets,
                composition_layers=comp_layers if isinstance(comp_layers, list) else None,
                chrome_bin=chrome_bin,
                timeout_seconds=validate_remaining,
            )

            eff_fonts_dir = fonts_dir
            if eff_fonts_dir is None:
                candidate_fonts = resolved_assets / "fonts"
                if candidate_fonts.is_dir():
                    eff_fonts_dir = candidate_fonts

            raw_theme = bundle_payload.get("theme_pack")
            req_caption_renderer = bundle_payload.get("caption_renderer")
            caption_renderer = resolve_caption_renderer(
                str(req_caption_renderer) if req_caption_renderer is not None else "ass"
            )
            pill_plan: dict[str, Any] | None = None
            ass_path: Path | None = None
            if caption_renderer == "pictex_pill" and hud_mode != "cdp_transparent":
                from persiancraft.providers.render.pictex_pill import (
                    build_pictex_pill_stream_plan,
                    stream_pictex_pill_png_pipe,
                )

                raw_graph = bundle_payload.get("composition_graph") or bundle_payload.get("graph")
                raw_canvas = bundle_payload.get("canvas")
                pill_graph: dict[str, Any] = (
                    {**dict(raw_graph), "width": width, "height": height, "fps": fps}
                    if isinstance(raw_graph, Mapping)
                    else {
                        **(dict(raw_canvas) if isinstance(raw_canvas, Mapping) else {}),
                        "width": width,
                        "height": height,
                        "fps": fps,
                    }
                )
                if (
                    "safe_area" not in pill_graph
                    and isinstance(raw_canvas, Mapping)
                    and isinstance(raw_canvas.get("safe_area"), Mapping)
                ):
                    pill_graph["safe_area"] = raw_canvas["safe_area"]
                seg_frames_list, plate_total_ms = _compute_plate_segment_frames(
                    plate_segments, fps=fps
                )
                plate_total_frames = sum(seg_frames_list)
                pill_graph["total_duration_ms"] = max(
                    int(pill_graph.get("total_duration_ms") or 0), plate_total_ms
                )
                raw_tl = bundle_payload.get("word_timeline") or bundle_payload.get("timeline")
                pill_tl = raw_tl if isinstance(raw_tl, Mapping) else {"words": []}
                pill_plan = build_pictex_pill_stream_plan(
                    pill_tl,
                    pill_graph,
                    fps=fps,
                    theme_pack=raw_theme if isinstance(raw_theme, Mapping) else None,
                    min_total_frames=plate_total_frames,
                )
                hud_mode = "pictex_png"
                # Keep non-caption ASS overlays (disclosures, watermarks, badges, beat callouts)
                # while suppressing ASS captions so pill captions are not duplicated.
                ass_path = _build_video_plate_ass_file(
                    bundle_payload,
                    plate_segments,
                    width=width,
                    height=height,
                    fps=fps,
                    hud_mode=hud_mode,
                    fonts_dir=eff_fonts_dir,
                    ass_out_path=resolved_output.parent / "captions.ass",
                    include_captions=False,
                )
            else:
                ass_path = _build_video_plate_ass_file(
                    bundle_payload,
                    plate_segments,
                    width=width,
                    height=height,
                    fps=fps,
                    hud_mode=hud_mode,
                    fonts_dir=eff_fonts_dir,
                    ass_out_path=resolved_output.parent / "captions.ass",
                )

            theme_captions = raw_theme.get("captions") if isinstance(raw_theme, dict) else None
            theme_caption_style = (
                str(theme_captions.get("style") or "").strip().lower()
                if isinstance(theme_captions, dict)
                else ""
            )
            use_bottom_scrim = (
                bool(enable_bottom_scrim)
                if enable_bottom_scrim is not None
                else (
                    pill_plan is None
                    and ass_path is not None
                    and theme_caption_style == "bold_outline"
                )
            )
            bottom_scrim_path = (
                ensure_bottom_gradient_scrim_png(
                    width, height, resolved_output.parent / ".scrim_cache"
                )
                if use_bottom_scrim
                else None
            )

            effective_no_audio = bool(no_audio or bundle_payload.get("no_audio") is True)
            use_pipe = (hud_mode == "cdp_transparent") or (pill_plan is not None)
            pipe_x = int(pill_plan["band_rect"]["x"]) if pill_plan is not None else 0
            pipe_y = int(pill_plan["band_rect"]["y"]) if pill_plan is not None else 0
            cmd = build_video_plate_ffmpeg_args(
                plate_segments,
                resolved_output,
                width=width,
                height=height,
                fps=fps,
                audio_path=None if effective_no_audio else audio_path,
                audio_stream_copy=False if effective_no_audio else audio_stream_copy,
                no_audio=effective_no_audio,
                ass_path=ass_path,
                fonts_dir=eff_fonts_dir,
                hud_overlays=hud_overlays or None,
                hud_pipe_input=use_pipe,
                hud_pipe_pix_fmt="png",
                hud_pipe_x=pipe_x,
                hud_pipe_y=pipe_y,
                profile=profile or self._settings.runtime_profile,
                preset=effective_preset,
                bottom_scrim_path=bottom_scrim_path,
            )
            cmd[0] = ffmpeg_bin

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

            render_remaining = deadline - time.monotonic()
            if render_remaining <= 0:
                raise VideoPlateRenderError(
                    f"FFmpeg video_plate render timed out after {effective_timeout:.1f}s",
                    code="video_plate_render_failed",
                )

            if hud_mode == "cdp_transparent":
                node_bin = shutil.which("node")
                cdp_script = self._resolve_cdp_pipe_script()
                if not node_bin or not cdp_script.is_file():
                    raise VideoPlateRenderError(
                        "Node.js and renderer/engine/cdp_pipe.mjs are required for "
                        "cdp_transparent HUD",
                        code="video_plate_hud_unavailable",
                    )
                ffmpeg_owned_layer_ids = {
                    str(ov.get("layer_id") or "")
                    for ov in hud_overlays
                    if isinstance(ov, Mapping) and str(ov.get("layer_id") or "")
                }
                need_hud_filter = bool(ass_path is not None or ffmpeg_owned_layer_ids)
                with contextlib.ExitStack() as hud_stack:
                    cdp_bundle_path = exec_bundle
                    if need_hud_filter:
                        hud_tmp = hud_stack.enter_context(
                            tempfile.TemporaryDirectory(prefix="pc_vp_hud_")
                        )
                        cdp_bundle = dict(bundle_payload)
                        for graph_key in ("composition_graph", "graph"):
                            raw_graph = cdp_bundle.get(graph_key)
                            if isinstance(raw_graph, dict) and isinstance(
                                raw_graph.get("layers"), list
                            ):
                                cdp_graph = dict(raw_graph)
                                cdp_graph["layers"] = [
                                    ly
                                    for ly in raw_graph["layers"]
                                    if not _should_strip_browser_hud_layer(
                                        ly,
                                        strip_sys_captions=ass_path is not None,
                                        ffmpeg_owned_layer_ids=ffmpeg_owned_layer_ids,
                                    )
                                ]
                                cdp_bundle[graph_key] = cdp_graph
                        if isinstance(cdp_bundle.get("layers"), list):
                            cdp_bundle["layers"] = [
                                ly
                                for ly in cdp_bundle["layers"]
                                if not _should_strip_browser_hud_layer(
                                    ly,
                                    strip_sys_captions=ass_path is not None,
                                    ffmpeg_owned_layer_ids=ffmpeg_owned_layer_ids,
                                )
                            ]
                        if isinstance(cdp_bundle.get("overlay_descriptors"), list):
                            cdp_bundle["overlay_descriptors"] = [
                                ly
                                for ly in cdp_bundle["overlay_descriptors"]
                                if not _should_strip_browser_hud_layer(
                                    ly,
                                    strip_sys_captions=ass_path is not None,
                                    ffmpeg_owned_layer_ids=ffmpeg_owned_layer_ids,
                                )
                            ]
                        cdp_bundle_path = Path(hud_tmp) / f"{reported_bundle.stem}_cdp_hud.json"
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
                    if validated_tier is not None:
                        cdp_cmd.extend(["--render-tier", validated_tier])
                    cdp_env = dict(os.environ)
                    resolved_chrome = _resolve_chrome_binary_compat(chrome_bin)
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
                            target=_drain_stream,
                            args=(cdp_proc.stderr, cdp_err_chunks),
                            daemon=True,
                        )
                        ff_err_t = threading.Thread(
                            target=_drain_stream,
                            args=(ff_proc.stderr, ff_err_chunks),
                            daemon=True,
                        )
                        cdp_err_t.start()
                        ff_err_t.start()
                        ff_proc.wait(timeout=render_remaining)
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
                            b"".join(cdp_err_chunks)
                            .decode("utf-8", errors="replace")
                            .strip()[-1500:]
                        )
                        raise VideoPlateRenderError(
                            f"cdp_pipe.mjs --transparent failed ({cdp_proc.returncode}): "
                            f"{cdp_tail}",
                            code="video_plate_render_failed",
                        )
                    returncode = int(ff_proc.returncode or 0)
                    stderr_raw = b"".join(ff_err_chunks).decode("utf-8", errors="replace")
            elif pill_plan is not None:
                ff_proc = None
                ff_err_chunks = []
                writer_stop = threading.Event()
                writer_error: list[BaseException] = []
                writer_t: threading.Thread | None = None
                ff_err_t: threading.Thread | None = None

                def _feed_pill_stdin(proc_stdin: IO[bytes], plan: Mapping[str, Any]) -> None:
                    try:
                        stream_pictex_pill_png_pipe(
                            plan["frame_spans"],
                            total_frames=int(plan["total_frames"]),
                            empty_png=plan["empty_png"],
                            stream=proc_stdin,
                            stop_event=writer_stop,
                        )
                    except (BrokenPipeError, OSError):
                        pass
                    except BaseException as exc:
                        writer_error.append(exc)
                    finally:
                        with contextlib.suppress(Exception):
                            proc_stdin.close()

                try:
                    ff_proc = subprocess.Popen(  # noqa: S603
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                    )
                    ff_err_t = threading.Thread(
                        target=_drain_stream,
                        args=(ff_proc.stderr, ff_err_chunks),
                        daemon=True,
                    )
                    ff_err_t.start()
                    if ff_proc.stdin is not None:
                        writer_t = threading.Thread(
                            target=_feed_pill_stdin,
                            args=(ff_proc.stdin, pill_plan),
                            daemon=True,
                        )
                        writer_t.start()
                        write_remaining = deadline - time.monotonic()
                        if write_remaining <= 0:
                            raise subprocess.TimeoutExpired(cmd, effective_timeout)
                        writer_t.join(timeout=write_remaining)
                        if writer_t.is_alive():
                            writer_stop.set()
                            raise subprocess.TimeoutExpired(cmd, effective_timeout)
                    if writer_error:
                        raise writer_error[0]
                    if ff_proc.poll() is None:
                        wait_remaining = deadline - time.monotonic()
                        if wait_remaining <= 0:
                            raise subprocess.TimeoutExpired(cmd, effective_timeout)
                        ff_proc.wait(timeout=wait_remaining)
                    ff_err_t.join(timeout=5.0)
                except BaseException as exc:
                    writer_stop.set()
                    _reap_proc(ff_proc)
                    if writer_t is not None and writer_t.is_alive():
                        writer_t.join(timeout=2.0)
                    if ff_err_t is not None and ff_err_t.is_alive():
                        ff_err_t.join(timeout=2.0)
                    if isinstance(exc, Exception):
                        raise VideoPlateRenderError(
                            f"pictex_pill pipe render failed: {exc}",
                            code="video_plate_render_failed",
                        ) from exc
                    raise
                returncode = int(ff_proc.returncode or 0)
                stderr_raw = b"".join(ff_err_chunks).decode("utf-8", errors="replace")
            else:
                returncode, ff_stdout, ff_stderr = _run_ffmpeg_subprocess(
                    cmd,
                    timeout_seconds=render_remaining,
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
            "bundle_path": str(reported_bundle),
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
        chrome_bin: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Direct-seek contact sheet (-ss BEFORE -i, PTS-shifted ASS, tile, 0 temp MP4)."""
        _ = (profile, preset)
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

        resolved_assets = (
            Path(assets_root).resolve()
            if assets_root is not None
            else self._settings.resolved_assets_dir().resolve()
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
        if not isinstance(beats, list):
            raise VideoPlateRenderError(
                "Render bundle 'beats' must be a list", code="video_plate_invalid"
            )
        comp_layers = (
            comp_graph.get("layers")
            if isinstance(comp_graph, Mapping) and comp_graph.get("layers") is not None
            else bundle_payload.get("layers")
        )
        validate_remaining = deadline - time.monotonic()
        if validate_remaining <= 0:
            raise VideoPlateRenderError(
                f"FFmpeg video_plate contact-sheet timed out after {effective_timeout:.1f}s",
                code="video_plate_render_failed",
            )
        plate_segments, hud_overlays, hud_mode = validate_video_plate_beats(
            beats,
            assets_root=resolved_assets,
            composition_layers=comp_layers if isinstance(comp_layers, list) else None,
            chrome_bin=chrome_bin,
            timeout_seconds=validate_remaining,
        )

        seg_durs = [int(seg["duration_ms"]) for seg in plate_segments]
        seek_timestamps_ms = _plan_video_plate_contact_sheet_timestamps(
            seg_durs,
            tile_count,
            fps=fps,
            fallback_total_ms=raw_tot,
        )

        # Probe each unique video plate duration & FPS once within the remaining sheet deadline.
        probed_dur_by_path: dict[Path, int | None] = {}
        probed_fps_by_path: dict[Path, float | None] = {}
        for seg in plate_segments:
            seg_path = Path(seg["path"])
            if seg_path in probed_dur_by_path or seg_path.suffix.lower() in _PREVIEW_IMAGE_EXTS:
                continue
            probe_remaining = deadline - time.monotonic()
            if probe_remaining <= 0:
                raise VideoPlateRenderError(
                    f"FFmpeg video_plate contact-sheet timed out after {effective_timeout:.1f}s",
                    code="video_plate_render_failed",
                )
            try:
                probed_dur_by_path[seg_path] = _probe_media_duration_ms(
                    seg_path, timeout_seconds=min(15.0, probe_remaining)
                )
            except VideoPlateRenderError:
                if deadline - time.monotonic() <= 0:
                    raise VideoPlateRenderError(
                        "FFmpeg video_plate contact-sheet timed out during duration probe "
                        f"after {effective_timeout:.1f}s",
                        code="video_plate_render_failed",
                    ) from None
                probed_dur_by_path[seg_path] = None
            fps_remaining = deadline - time.monotonic()
            if probed_dur_by_path[seg_path] is not None and fps_remaining > 0:
                probed_fps_by_path[seg_path] = _probe_media_video_fps(
                    seg_path, timeout_seconds=min(15.0, fps_remaining)
                )
            else:
                probed_fps_by_path[seg_path] = None

        # Map each global timestamp to its owning plate segment and exact local seek offset.
        seg_windows: list[tuple[int, int, dict[str, Any]]] = []
        cursor_ms = 0
        for seg in plate_segments:
            seg_dur = max(1, int(seg["duration_ms"]))
            seg_windows.append((cursor_ms, cursor_ms + seg_dur, seg))
            cursor_ms += seg_dur

        probed_frames_by_trim: dict[tuple[Path, int, int | None], list[int] | None] = {}
        tile_specs: list[dict[str, Any]] = []
        effective_timestamps_ms: list[int] = []
        for ts_ms in seek_timestamps_ms:
            owner_start, _owner_end, owner_seg = seg_windows[-1]
            for w_start, w_end, candidate_seg in seg_windows:
                if ts_ms < w_end:
                    owner_start, _owner_end, owner_seg = w_start, w_end, candidate_seg
                    break
            seg_path = Path(owner_seg["path"])
            offset_ms = max(0, int(ts_ms) - owner_start)
            in_ms = max(0, int(owner_seg.get("in_ms", 0) or 0))
            out_ms = owner_seg.get("out_ms")
            out_int: int | None = int(out_ms) if out_ms is not None else None
            loop_flag = bool(owner_seg.get("loop", True))
            is_image = seg_path.suffix.lower() in _PREVIEW_IMAGE_EXTS
            src_dur_ms = probed_dur_by_path.get(seg_path)
            src_fps = probed_fps_by_path.get(seg_path)
            decode_fps = (
                float(src_fps)
                if (src_fps is not None and src_fps > 0.0)
                else float(fps)
            )
            frame_period_ms = 1000.0 / max(1.0, decode_fps)
            safe_guard_ms = int(math.ceil(1.5 * frame_period_ms))
            safe_last_ms: int | None = (
                max(0, int(src_dur_ms) - safe_guard_ms)
                if (src_dur_ms is not None and src_dur_ms > 0)
                else None
            )

            verified_frames: list[int] | None = None
            if not is_image:
                tight_trim = out_int is not None and (out_int - in_ms) <= max(
                    100, int(math.ceil(3.0 * frame_period_ms))
                )
                near_eof_in = (
                    in_ms > 0
                    and src_dur_ms is not None
                    and src_dur_ms > 0
                    and in_ms >= max(0, int(src_dur_ms) - int(math.ceil(2.0 * frame_period_ms)))
                )
                if tight_trim or near_eof_in:
                    trim_key = (seg_path, in_ms, out_int)
                    if trim_key not in probed_frames_by_trim:
                        frame_probe_rem = deadline - time.monotonic()
                        if frame_probe_rem <= 0:
                            raise VideoPlateRenderError(
                                "FFmpeg video_plate contact-sheet timed out before frame probe "
                                f"after {effective_timeout:.1f}s",
                                code="video_plate_render_failed",
                            )
                        probed_frames_by_trim[trim_key] = _probe_video_frame_timestamps_ms(
                            seg_path,
                            start_ms=in_ms,
                            end_ms=out_int,
                            timeout_seconds=min(5.0, frame_probe_rem),
                        )
                    verified_frames = probed_frames_by_trim[trim_key]
                    if verified_frames is not None and not verified_frames:
                        if out_int is not None:
                            raise VideoPlateRenderError(
                                f"video_plate trim [{in_ms}ms, {out_int}ms) contains no "
                                "decodable video frame",
                                code="video_plate_invalid",
                            )
                        raise VideoPlateRenderError(
                            f"video_plate plate_in_ms ({in_ms}ms) has no decodable video "
                            f"frame at or after {in_ms}ms",
                            code="video_plate_invalid",
                        )

            eff_global_ms = int(ts_ms)
            if is_image:
                local_seek_ms = 0
            elif verified_frames:
                if out_int is None and loop_flag and src_dur_ms and src_dur_ms > in_ms:
                    target_local = in_ms + (offset_ms % (src_dur_ms - in_ms))
                else:
                    target_local = in_ms + offset_ms
                chosen_ms = verified_frames[0]
                for f_ms in verified_frames:
                    if f_ms <= target_local:
                        chosen_ms = f_ms
                    else:
                        break
                local_seek_ms = chosen_ms
            elif out_int is not None:
                safe_out_max = max(0, out_int - safe_guard_ms)
                max_local = safe_out_max if safe_out_max >= in_ms else max(in_ms, out_int - 1)
                if safe_last_ms is not None and safe_last_ms >= in_ms:
                    max_local = min(max_local, safe_last_ms)
                max_local = max(in_ms, min(max(in_ms, out_int - 1), max_local))
                local_seek_ms = max(in_ms, min(in_ms + offset_ms, max_local))
            elif loop_flag and src_dur_ms and src_dur_ms > 0:
                if in_ms > 0 and src_dur_ms > in_ms:
                    wrapped = in_ms + (offset_ms % (src_dur_ms - in_ms))
                else:
                    wrapped = offset_ms % src_dur_ms
                max_local = (
                    safe_last_ms
                    if (safe_last_ms is not None and safe_last_ms >= in_ms)
                    else max(in_ms, src_dur_ms - 1)
                )
                local_seek_ms = max(in_ms, min(wrapped, max_local))
            else:
                raw_local = in_ms + offset_ms
                if safe_last_ms is not None and safe_last_ms >= in_ms:
                    local_seek_ms = max(in_ms, min(raw_local, safe_last_ms))
                elif src_dur_ms is not None and src_dur_ms > 0:
                    local_seek_ms = max(in_ms, min(raw_local, max(in_ms, src_dur_ms - 1)))
                else:
                    local_seek_ms = raw_local

            active_huds = [
                ov
                for ov in hud_overlays
                if int(ov.get("start_ms", 0)) <= eff_global_ms <= int(ov.get("end_ms", cursor_ms))
            ]
            effective_timestamps_ms.append(eff_global_ms)
            tile_specs.append(
                {
                    "path": seg_path,
                    "local_seek_s": local_seek_ms / 1000.0,
                    "global_ts_s": eff_global_ms / 1000.0,
                    "hud_overlays": active_huds,
                }
            )

        eff_fonts_dir = fonts_dir
        if eff_fonts_dir is None:
            candidate_fonts = resolved_assets / "fonts"
            if candidate_fonts.is_dir():
                eff_fonts_dir = candidate_fonts

        raw_theme = bundle_payload.get("theme_pack")
        theme_captions = raw_theme.get("captions") if isinstance(raw_theme, Mapping) else None
        theme_caption_style = (
            str(theme_captions.get("style") or "").strip().lower()
            if isinstance(theme_captions, Mapping)
            else ""
        )

        has_browser_only_overlay, has_required_browser_overlay = _inspect_browser_only_overlays(
            comp_layers if isinstance(comp_layers, list) else None
        )
        need_cdp_browser_hud = bool(
            hud_mode == "cdp_transparent"
            and (has_required_browser_overlay or has_browser_only_overlay)
        )

        used_chrome_path: Path | None = None
        with tempfile.TemporaryDirectory(prefix="pc_vp_sheet_") as tmp_dir:
            ass_path = _build_video_plate_ass_file(
                bundle_payload,
                plate_segments,
                width=width,
                height=height,
                fps=fps,
                hud_mode=hud_mode,
                fonts_dir=eff_fonts_dir,
                ass_out_path=Path(tmp_dir) / "sheet_captions.ass",
                force_ass_overlays=not need_cdp_browser_hud,
            )
            if need_cdp_browser_hud:
                node_bin = shutil.which("node")
                cdp_script = self._resolve_cdp_pipe_script()
                chrome_path = _resolve_chrome_binary_compat(chrome_bin)
                if not node_bin or not cdp_script.is_file() or chrome_path is None:
                    raise VideoPlateRenderError(
                        "video_plate contact sheet with browser-only overlays "
                        "(custom_html) requires Node.js, renderer/engine/cdp_pipe.mjs, "
                        "and Chromium/Chrome",
                        code="video_plate_unsupported_preview",
                    )
                used_chrome_path = chrome_path
                cdp_remaining = deadline - time.monotonic()
                if cdp_remaining <= 0:
                    raise VideoPlateRenderError(
                        "FFmpeg video_plate contact-sheet timed out before transparent HUD "
                        f"capture after {effective_timeout:.1f}s",
                        code="video_plate_render_failed",
                    )

                ffmpeg_owned_layer_ids = {
                    str(ov.get("layer_id") or "")
                    for ov in hud_overlays
                    if isinstance(ov, Mapping) and str(ov.get("layer_id") or "")
                }
                strip_captions = ass_path is not None

                cdp_bundle = dict(bundle_payload)
                raw_cg = cdp_bundle.get("composition_graph")
                cg_copy: dict[str, Any] = dict(raw_cg) if isinstance(raw_cg, Mapping) else {}
                cg_copy["width"] = width
                cg_copy["height"] = height
                cg_copy["fps"] = fps
                cg_copy["total_duration_ms"] = max(
                    1, int(cg_copy.get("total_duration_ms") or cursor_ms)
                )
                raw_cg_layers = cg_copy.get("layers")
                if not isinstance(raw_cg_layers, list):
                    raw_cg_layers = list(comp_layers) if isinstance(comp_layers, list) else []
                cg_copy["layers"] = [
                    ly
                    for ly in raw_cg_layers
                    if not _should_strip_browser_hud_layer(
                        ly,
                        strip_sys_captions=strip_captions,
                        ffmpeg_owned_layer_ids=ffmpeg_owned_layer_ids,
                    )
                ]
                if isinstance(cdp_bundle.get("layers"), list):
                    cdp_bundle["layers"] = [
                        ly
                        for ly in cdp_bundle["layers"]
                        if not _should_strip_browser_hud_layer(
                            ly,
                            strip_sys_captions=strip_captions,
                            ffmpeg_owned_layer_ids=ffmpeg_owned_layer_ids,
                        )
                    ]
                if isinstance(cdp_bundle.get("overlay_descriptors"), list):
                    cdp_bundle["overlay_descriptors"] = [
                        ly
                        for ly in cdp_bundle["overlay_descriptors"]
                        if not _should_strip_browser_hud_layer(
                            ly,
                            strip_sys_captions=strip_captions,
                            ffmpeg_owned_layer_ids=ffmpeg_owned_layer_ids,
                        )
                    ]
                cdp_bundle["composition_graph"] = cg_copy
                cdp_hud_bundle_path = Path(tmp_dir) / "sheet_cdp_hud.json"
                _write_json_atomic(cdp_hud_bundle_path, cdp_bundle)

                unique_ts = list(dict.fromkeys(effective_timestamps_ms))
                hud_by_ts: dict[int, Path] = {}
                cdp_env = _build_chrome_subprocess_env(chrome_path)
                for chunk_idx in range(0, len(unique_ts), _MAX_PREVIEW_FRAMES):
                    ts_chunk = unique_ts[chunk_idx : chunk_idx + _MAX_PREVIEW_FRAMES]
                    chunk_remaining = deadline - time.monotonic()
                    if chunk_remaining <= 0:
                        raise VideoPlateRenderError(
                            "FFmpeg video_plate contact-sheet timed out before transparent HUD "
                            f"capture after {effective_timeout:.1f}s",
                            code="video_plate_render_failed",
                        )
                    batch_num = chunk_idx // _MAX_PREVIEW_FRAMES
                    cdp_hud_out = Path(tmp_dir) / (
                        "cdp_hud_tile.png"
                        if batch_num == 0
                        else f"cdp_hud_tile_b{batch_num}.png"
                    )
                    cdp_cmd = [
                        node_bin,
                        str(cdp_script),
                        "--bundle",
                        str(cdp_hud_bundle_path),
                        "--output",
                        str(cdp_hud_out),
                        "--transparent",
                        "--preview-frames",
                        ",".join(str(ts) for ts in ts_chunk),
                        "--frame-format",
                        "png",
                        "--assets-root",
                        str(resolved_assets),
                    ]
                    try:
                        cdp_proc = _run_cdp_subprocess(
                            cdp_cmd,
                            env=cdp_env,
                            timeout_seconds=chunk_remaining,
                            timeout_label="Transparent CDP HUD contact-sheet capture",
                        )
                    except RuntimeError as exc:
                        raise VideoPlateRenderError(
                            f"Transparent CDP HUD contact-sheet capture failed: {exc}",
                            code="video_plate_render_failed",
                        ) from exc
                    if cdp_proc.returncode != 0:
                        cdp_tail = redact_secrets(
                            (cdp_proc.stderr or cdp_proc.stdout or "").strip()[-1200:]
                        )
                        raise VideoPlateRenderError(
                            f"Transparent CDP HUD contact-sheet capture failed "
                            f"(rc={cdp_proc.returncode}): {cdp_tail}",
                            code="video_plate_render_failed",
                        )
                    if cdp_proc.stdout and cdp_proc.stdout.strip():
                        with contextlib.suppress(ValueError):
                            parsed_cdp = json.loads(cdp_proc.stdout.strip().splitlines()[-1])
                            raw_out_paths = (
                                parsed_cdp.get("output_paths")
                                if isinstance(parsed_cdp, Mapping)
                                else None
                            )
                            if isinstance(raw_out_paths, list) and len(raw_out_paths) == len(
                                ts_chunk
                            ):
                                for ts_val, raw_p in zip(ts_chunk, raw_out_paths, strict=True):
                                    if isinstance(raw_p, str) and raw_p.strip():
                                        hud_by_ts[ts_val] = Path(raw_p)
                    for ts_val in ts_chunk:
                        cand = hud_by_ts.get(ts_val) or (
                            cdp_hud_out
                            if len(ts_chunk) == 1
                            else cdp_hud_out.with_name(
                                f"{cdp_hud_out.stem}_f{str(ts_val).zfill(4)}ms.png"
                            )
                        )
                        if not cand.is_file() or cand.stat().st_size <= 0:
                            raise VideoPlateRenderError(
                                f"Transparent CDP HUD capture missing PNG for timestamp "
                                f"{ts_val}ms",
                                code="video_plate_render_failed",
                            )
                        hud_by_ts[ts_val] = cand
                for tile_spec, eff_ts in zip(tile_specs, effective_timestamps_ms, strict=True):
                    tile_spec["hud_overlays"] = [
                        *list(tile_spec.get("hud_overlays") or ()),
                        {"path": hud_by_ts[eff_ts]},
                    ]

            scrim_path = (
                ensure_bottom_gradient_scrim_png(
                    width, height, resolved_output.parent / ".scrim_cache"
                )
                if (ass_path is not None and theme_caption_style == "bold_outline")
                else None
            )
            staged_sheet = (
                resolved_output.parent / f".{resolved_output.name}.{uuid.uuid4().hex}{stage_ext}"
            )
            cmd = build_direct_seek_contact_sheet_cmd(
                tile_specs,
                staged_sheet,
                cols=cols,
                rows=rows,
                width=width,
                height=height,
                ass_path=ass_path,
                fonts_dir=eff_fonts_dir,
                scrim_png_path=scrim_path,
                frame_format=actual_format,
                ffmpeg_bin=ffmpeg_bin,
            )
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
            "hud_mode": hud_mode,
            "chrome_path": str(used_chrome_path) if used_chrome_path is not None else None,
        }

    assemble_hybrid_segments_concat_copy = staticmethod(assemble_hybrid_segments_concat_copy)
    assemble_hybrid_segments_xfade = staticmethod(assemble_hybrid_segments_xfade)

    def format_concat_manifest(self, hook_path: Path, body_path: Path) -> str:
        """Format FFmpeg concat demuxer manifest lines for GOP-aligned Hook A/B splicing."""
        return format_concat_manifest([hook_path, body_path])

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
    """Universal isolated worker CLI dispatching pure video_plate and CDP render bundles."""
    parser = argparse.ArgumentParser(
        description="Execute PersianCraft video_plate FFmpeg or CDP render bundle."
    )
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
    env_profile = os.environ.get("PERSIANCRAFT_RUNTIME_PROFILE", "").strip()
    eff_profile = ns.profile or (
        env_profile if env_profile in {"4gb_safe", "6gb_studio"} else "6gb_studio"
    )
    settings = Settings.model_construct(
        base_dir=Path.cwd(),
        config_dir=None,
        assets_dir=eff_assets,
        runtime_profile=eff_profile,
    )
    backend = Chrome158CdpFfmpegBackend(settings=settings)
    plate_bundle = is_video_plate_bundle(bundle_payload)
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
            if plate_bundle:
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
                result = backend.execute_preview_frames(
                    bundle_payload,
                    ns.output,
                    contact_sheet=ns.contact_sheet,
                    bundle_path=ns.bundle,
                    assets_root=eff_assets,
                    frame_format=validated_format,
                    timeout_seconds=(
                        ns.timeout_seconds
                        if ns.timeout_seconds is not None
                        else _DEFAULT_PREVIEW_TIMEOUT_SECONDS
                    ),
                )
        else:
            raw_audio = ns.audio if ns.audio is not None else bundle_payload.get("audio_path")
            validated_audio = _validate_cli_audio_path(raw_audio)
            if plate_bundle:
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
            else:
                result = backend.execute_render_bundle(
                    bundle_payload,
                    ns.output,
                    bundle_path=ns.bundle,
                    audio_path=validated_audio,
                    assets_root=eff_assets,
                    profile=ns.profile,
                    audio_stream_copy=ns.audio_copy_verified,
                    frame_format=validated_format,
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
