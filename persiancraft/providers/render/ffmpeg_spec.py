"""Pure-stdlib FFmpeg 8.0 BT.709 specification, container sniffer, and command builders.

Single source of truth shared by ``cdp_ffmpeg.py``, ``plate_mux.py``, and pipeline runners.
STRICTLY PURE-STDLIB ONLY (zero third-party imports) so ``plate_mux.py`` can be loaded
directly inside Blender's bundled Python (``python -S`` / ``python -I``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

VideoContainerKind = Literal[
    "mp4", "webm", "matroska", "avi", "ogg", "flv", "mpegts", "mpeg", "asf", "mxf"
]

HARDENED_FFMPEG_GLOBAL_ARGS: tuple[str, ...] = ("-max_alloc", "67108864")
VIDEO_TRACK_TIMESCALE: int = 90000
BROADCAST_BT709_COLOR_FLAGS: tuple[str, ...] = (
    "-colorspace",
    "bt709",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-color_range",
    "tv",
)
BT709_TAIL_FILTER: str = (
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
    "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
)
STATIC_IMAGE_INPUT_ARGS: tuple[str, ...] = (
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
)

DEFAULT_ENCODE_PROFILES: dict[str, dict[str, Any]] = {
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
DEFAULT_PRESET_BY_PROFILE: dict[str, str] = {
    "4gb_safe": "veryfast",
    "6gb_studio": "faster",
}
ALLOWED_X264_PRESETS: frozenset[str] = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium"}
)
ALLOWED_FRAME_FORMATS: frozenset[str] = frozenset({"jpeg", "png"})
FRAME_FORMAT_TO_VCODEC: dict[str, str] = {
    "jpeg": "mjpeg",
    "png": "png",
}
IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
ALLOWED_XFADE_TRANSITIONS: frozenset[str] = frozenset(
    {
        "none",
        "fade",
        "fadeblack",
        "fadewhite",
        "dissolve",
        "wipeleft",
        "wiperight",
        "wipeup",
        "wipedown",
        "slideleft",
        "slideright",
        "slideup",
        "slidedown",
        "smoothleft",
        "smoothright",
        "smoothup",
        "smoothdown",
        "circleopen",
        "circleclose",
        "horzopen",
        "horzclose",
        "vertopen",
        "vertclose",
        "pixelize",
        "radial",
        "hblur",
        "zoomin",
    }
)

_ISOBMFF_BRANDS: frozenset[bytes] = frozenset(
    {
        b"isom",
        b"iso2",
        b"iso5",
        b"iso6",
        b"mp41",
        b"mp42",
        b"avc1",
        b"M4V ",
        b"qt  ",
        b"3gp4",
        b"3gp5",
        b"3gp6",
        b"3g2a",
    }
)
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"
_ASF_MAGIC = b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"
_MXF_PARTITION_PACK_PREFIX = b"\x06\x0e\x2b\x34\x02\x05\x01\x01\x0d\x01\x02\x01\x01"

VIDEO_CONTAINER_TO_DEMUXER: dict[str, str] = {
    "mp4": "mov,mp4,m4a,3gp,3g2,mj2",
    "webm": "matroska,webm",
    "matroska": "matroska,webm",
    "avi": "avi",
    "ogg": "ogg",
    "flv": "flv",
    "mpegts": "mpegts",
    "mpeg": "mpeg",
    "asf": "asf",
    "mxf": "mxf",
}
VIDEO_SUFFIX_TO_CONTAINER: dict[str, VideoContainerKind] = {
    ".mp4": "mp4",
    ".mov": "mp4",
    ".m4v": "mp4",
    ".3gp": "mp4",
    ".3g2": "mp4",
    ".webm": "webm",
    ".mkv": "matroska",
    ".avi": "avi",
    ".ogv": "ogg",
    ".ogg": "ogg",
    ".flv": "flv",
    ".ts": "mpegts",
    ".m2ts": "mpegts",
    ".mts": "mpegts",
    ".mpg": "mpeg",
    ".mpeg": "mpeg",
    ".wmv": "asf",
    ".asf": "asf",
    ".mxf": "mxf",
}
AUDIO_DEMUXER_BY_EXT: dict[str, str] = {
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

__all__ = [
    "ALLOWED_FRAME_FORMATS",
    "ALLOWED_X264_PRESETS",
    "ALLOWED_XFADE_TRANSITIONS",
    "AUDIO_DEMUXER_BY_EXT",
    "BROADCAST_BT709_COLOR_FLAGS",
    "BT709_TAIL_FILTER",
    "DEFAULT_ENCODE_PROFILES",
    "DEFAULT_PRESET_BY_PROFILE",
    "FRAME_FORMAT_TO_VCODEC",
    "HARDENED_FFMPEG_GLOBAL_ARGS",
    "IMAGE_EXTS",
    "STATIC_IMAGE_INPUT_ARGS",
    "VIDEO_CONTAINER_TO_DEMUXER",
    "VIDEO_SUFFIX_TO_CONTAINER",
    "VIDEO_TRACK_TIMESCALE",
    "VideoContainerKind",
    "build_bt709_vf",
    "build_chrome_sandbox_flags",
    "build_direct_seek_contact_sheet_cmd",
    "build_h264_broadcast_encode_args",
    "build_hybrid_concat_copy_cmd",
    "build_hybrid_xfade_cmd",
    "compute_closed_gop_keyint",
    "detect_video_container",
    "escape_ffmpeg_ass_path",
    "format_concat_manifest",
    "hardened_audio_input_args",
    "hardened_video_input_args",
    "infer_audio_demuxer",
    "resolve_x264_preset",
]


def _sniff_container_kind(media_path: Path) -> VideoContainerKind | None:
    """Sniff video container kind from magic bytes without third-party dependencies."""
    try:
        with Path(media_path).open("rb") as fh:
            head = fh.read(4112)
    except OSError:
        return None
    if len(head) >= 16 and head[4:8] == b"ftyp":
        box_size = int.from_bytes(head[0:4], "big")
        if 16 <= box_size <= 4096 and len(head) >= box_size:
            if head[8:12] in _ISOBMFF_BRANDS:
                return "mp4"
            for off in range(16, box_size - 3, 4):
                if head[off : off + 4] in _ISOBMFF_BRANDS:
                    return "mp4"
    if head.startswith(_EBML_MAGIC):
        if b"webm" in head[:128]:
            return "webm"
        if b"matroska" in head[:128]:
            return "matroska"
    if len(head) >= 12 and head[0:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "avi"
    if head.startswith(b"OggS"):
        return "ogg"
    if len(head) >= 4 and head[0:4] == b"FLV\x01":
        return "flv"
    if head.startswith(_ASF_MAGIC):
        return "asf"
    if (len(head) >= 377 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47) or (
        len(head) >= 389 and head[4] == 0x47 and head[196] == 0x47 and head[388] == 0x47
    ):
        return "mpegts"
    if head.startswith(b"\x00\x00\x01\xba"):
        return "mpeg"
    if _MXF_PARTITION_PACK_PREFIX in head:
        return "mxf"
    return None


def detect_video_container(
    media_path: Path | str,
    *,
    container_hint: VideoContainerKind | None = None,
) -> VideoContainerKind | None:
    """Detect container via magic bytes when the file exists, falling back to container_hint."""
    path = Path(media_path)
    if path.is_file():
        sniffed = _sniff_container_kind(path)
        if sniffed is not None:
            return sniffed
    return container_hint


def hardened_video_input_args(
    path: Path | str,
    *,
    container_hint: VideoContainerKind | None = None,
    default_container: VideoContainerKind | None = None,
) -> list[str]:
    """Build hardened per-input FFmpeg/ffprobe args with magic-byte-pinned demuxer."""
    detected = detect_video_container(path, container_hint=container_hint)
    if detected is None:
        detected = VIDEO_SUFFIX_TO_CONTAINER.get(Path(path).suffix.lower()) or default_container
    args: list[str] = [
        "-protocol_whitelist",
        "file,pipe",
        "-probesize",
        "2000000",
        "-analyzeduration",
        "2000000",
    ]
    if detected is not None:
        demuxer = VIDEO_CONTAINER_TO_DEMUXER.get(detected)
        if demuxer is not None:
            args.extend(["-f", demuxer])
        if detected == "mp4":
            args.extend(["-enable_drefs", "0"])
    return args


def infer_audio_demuxer(audio_path: Path | str) -> str | None:
    """Infer an explicit FFmpeg demuxer name from an audio file suffix."""
    return AUDIO_DEMUXER_BY_EXT.get(Path(audio_path).suffix.lower())


def hardened_audio_input_args(
    audio_path: Path | str,
    *,
    include_probe_caps: bool = True,
) -> list[str]:
    """Build hardened per-input audio flags with protocol whitelist & explicit demuxer."""
    args: list[str] = ["-protocol_whitelist", "file,pipe"]
    if include_probe_caps:
        args.extend(["-probesize", "2000000", "-analyzeduration", "2000000"])
    demuxer = infer_audio_demuxer(audio_path)
    if demuxer is not None:
        args.extend(["-f", demuxer])
        if include_probe_caps and demuxer == "mov,mp4,m4a,3gp,3g2,mj2":
            args.extend(["-enable_drefs", "0"])
    return args


def escape_ffmpeg_ass_path(path: Path | str) -> str:
    """Two-level backslash escape for FFmpeg ``ass=filename=...:fontsdir=...`` options."""
    raw = str(path)
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValueError("ASS filter path contains forbidden control characters")
    level2 = raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return (
        level2.replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace(" ", "\\ ")
    )


def format_concat_manifest(paths: Sequence[Path | str]) -> str:
    """Format FFmpeg concat demuxer manifest lines with safe single-quote escaping."""
    if not paths:
        raise ValueError("At least one path is required for concat manifest")
    lines: list[str] = []
    for p in paths:
        raw = str(p)
        if any(ch in raw for ch in ("\x00", "\r", "\n")):
            raise ValueError("Concat manifest path contains forbidden control characters")
        escaped = raw.replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    return "\n".join(lines) + "\n"


def build_chrome_sandbox_flags(render_port: int) -> list[str]:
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
        f"--proxy-bypass-list=127.0.0.1:{int(render_port)}",
    ]


def resolve_x264_preset(
    profile: str,
    prof: Mapping[str, Any] | None = None,
    preset: str | None = None,
) -> str:
    """Validate and resolve the libx264 preset for a runtime profile."""
    profile_map = prof if prof is not None else DEFAULT_ENCODE_PROFILES.get(profile, {})
    candidate = (
        preset
        if preset is not None
        else profile_map.get("x264_preset", DEFAULT_PRESET_BY_PROFILE.get(profile, "faster"))
    )
    if not isinstance(candidate, str) or candidate not in ALLOWED_X264_PRESETS:
        raise ValueError(
            f"Unsupported x264 preset {candidate!r}; expected one of: "
            "ultrafast, superfast, veryfast, faster, fast, medium"
        )
    return candidate


def compute_closed_gop_keyint(fps: int) -> int:
    """Compute exact 0.5-second closed-GOP keyint (30 @ 60fps, 15 @ 30fps)."""
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"fps must be a positive integer, got {fps!r}")
    if fps == 60:
        return 30
    if fps == 30:
        return 15
    return max(1, fps // 2)


def _validate_even_dims(width: int, height: int) -> tuple[int, int]:
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width <= 0
        or height <= 0
        or width % 2 != 0
        or height % 2 != 0
    ):
        raise ValueError(f"width and height must be positive even integers, got {width}x{height}")
    return width, height


def build_bt709_vf(
    *,
    width: int | None = None,
    height: int | None = None,
    fps: int | None = None,
    source_width: int | None = None,
    source_height: int | None = None,
    scale_mode: Literal["none", "lanczos", "cover"] = "none",
    include_setsar: bool = True,
) -> str:
    """Build canonical FFmpeg 8.0 BT.709 limited-range yuv420p video filter string."""
    if fps is not None and (isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0):
        raise ValueError(f"fps must be a positive integer, got {fps!r}")

    if scale_mode == "cover":
        if width is None or height is None:
            raise ValueError("width and height are required for scale_mode='cover'")
        w, h = _validate_even_dims(width, height)
        parts = [
            f"scale={w}:{h}:force_original_aspect_ratio=increase",
            f"crop={w}:{h}",
        ]
        if fps is not None:
            parts.append(f"fps={fps}")
        if include_setsar:
            parts.append("setsar=1")
        parts.append(BT709_TAIL_FILTER)
        return ",".join(parts)

    if scale_mode == "lanczos":
        if width is None or height is None:
            raise ValueError("width and height are required for scale_mode='lanczos'")
        w, h = _validate_even_dims(width, height)
        eff_src_w = source_width if source_width is not None else w
        eff_src_h = source_height if source_height is not None else h
        needs_resize = eff_src_w != w or eff_src_h != h
        if needs_resize:
            if not include_setsar and fps is None:
                return (
                    f"scale={w}:{h}:flags=lanczos:out_color_matrix=bt709:out_range=tv,"
                    "format=yuv420p,"
                    "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
                )
            parts = [f"scale={w}:{h}:flags=lanczos"]
            if fps is not None:
                parts.append(f"fps={fps}")
            if include_setsar:
                parts.append("setsar=1")
            parts.append(BT709_TAIL_FILTER)
            return ",".join(parts)

    parts = []
    if fps is not None:
        parts.append(f"fps={fps}")
    if include_setsar:
        parts.append("setsar=1")
    parts.append(BT709_TAIL_FILTER)
    return ",".join(parts)


def build_h264_broadcast_encode_args(
    *,
    fps: int,
    profile: str = "6gb_studio",
    profile_overrides: Mapping[str, Any] | None = None,
    preset: str | None = None,
    crf: int = 20,
    maxrate: str | None = "8M",
    bufsize: str | None = "8M",
    video_track_timescale: int | None = VIDEO_TRACK_TIMESCALE,
    emit_r: bool = True,
    emit_gop_flags: bool = True,
    emit_threads_flag: bool = False,
    x264_params_override: str | None = None,
) -> list[str]:
    """Build canonical H.264 BT.709 closed-0.5s-GOP broadcast encode arguments."""
    keyint = compute_closed_gop_keyint(fps)
    prof = (
        dict(profile_overrides)
        if profile_overrides is not None
        else DEFAULT_ENCODE_PROFILES.get(profile, DEFAULT_ENCODE_PROFILES["6gb_studio"])
    )
    effective_preset = resolve_x264_preset(profile, prof, preset)
    threads = int(prof.get("x264_threads", 3))
    rc_lookahead = int(prof.get("x264_rc_lookahead", 30))

    x264_params = (
        x264_params_override
        if x264_params_override is not None
        else (
            f"threads={threads}:lookahead_threads=1:rc-lookahead={rc_lookahead}:"
            f"keyint={keyint}:min-keyint={keyint}:scenecut=0:ref=3:bframes=2:open-gop=0"
        )
    )

    args: list[str] = []
    if emit_r:
        args.extend(["-r", str(fps)])
    args.extend(
        [
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-preset",
            effective_preset,
            "-crf",
            str(int(crf)),
        ]
    )
    if emit_threads_flag:
        args.extend(["-threads", str(threads)])
    if emit_gop_flags:
        args.extend(["-g", str(keyint), "-keyint_min", str(keyint), "-sc_threshold", "0"])
    args.extend(["-pix_fmt", "yuv420p", *BROADCAST_BT709_COLOR_FLAGS])
    if video_track_timescale is not None:
        args.extend(["-video_track_timescale", str(int(video_track_timescale))])
    args.extend(["-x264-params", x264_params])
    if maxrate is not None and bufsize is not None:
        args.extend(["-maxrate", maxrate, "-bufsize", bufsize])
    return args


def build_hybrid_concat_copy_cmd(
    concat_manifest_path: Path | str,
    output_path: Path | str,
    *,
    audio_path: Path | str | None = None,
    audio_stream_copy: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Pattern A: lossless concat-copy of identical silent BT.709/90k/0.5s-GOP segments + audio."""
    args: list[str] = [
        ffmpeg_bin,
        "-y",
        "-xerror",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        "-protocol_whitelist",
        "file,pipe",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_manifest_path),
    ]
    if audio_path is not None:
        args.extend([*hardened_audio_input_args(audio_path), "-i", str(audio_path)])
        args.extend(["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"])
        copy_audio = bool(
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
        args.extend(
            [
                "-video_track_timescale",
                str(VIDEO_TRACK_TIMESCALE),
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_path),
            ]
        )
    else:
        args.extend(
            [
                "-an",
                "-c:v",
                "copy",
                "-video_track_timescale",
                str(VIDEO_TRACK_TIMESCALE),
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        )
    return args


def build_hybrid_xfade_cmd(
    segment_specs: Sequence[Mapping[str, Any]],
    output_path: Path | str,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    audio_path: Path | str | None = None,
    audio_stream_copy: bool = True,
    ass_path: Path | str | None = None,
    fonts_dir: Path | str | None = None,
    scrim_png_path: Path | str | None = None,
    hud_overlays: Sequence[Mapping[str, Any]] | None = None,
    default_transition: str = "fade",
    default_transition_duration_ms: int = 250,
    profile: str = "6gb_studio",
    preset: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Pattern B: single-pass filter_complex xfade + static PNG scrim + global ASS -> libx264."""
    if not segment_specs:
        raise ValueError("At least one segment_spec is required for hybrid xfade assembly")
    w, h = _validate_even_dims(width, height)
    compute_closed_gop_keyint(fps)

    norm_default_trans = str(default_transition or "fade").strip().lower()
    if norm_default_trans not in ALLOWED_XFADE_TRANSITIONS:
        raise ValueError(f"Unsupported xfade transition: {default_transition!r}")

    args: list[str] = [ffmpeg_bin, "-y", "-xerror", *HARDENED_FFMPEG_GLOBAL_ARGS]
    filter_parts: list[str] = []
    input_idx = 0
    seg_labels: list[str] = []
    seg_durs_s: list[float] = []
    transitions_in: list[tuple[str, float]] = []

    cum_ms = 0
    emitted_frames = 0
    for idx, seg in enumerate(segment_specs):
        seg_path = Path(seg["path"])
        raw_dur = seg.get("duration_ms")
        if (
            isinstance(raw_dur, bool)
            or not isinstance(raw_dur, (int, float))
            or not math.isfinite(float(raw_dur))
            or raw_dur <= 0
        ):
            raise ValueError(
                f"segment_specs[{idx}].duration_ms must be finite and > 0, got {raw_dur!r}"
            )
        seg_dur_ms = max(1, int(round(float(raw_dur))))
        cum_ms += seg_dur_ms
        target_end = round(cum_ms * fps / 1000.0)
        seg_frames = max(1, target_end - emitted_frames)
        emitted_frames += seg_frames
        seg_dur_s = seg_frames / float(fps)
        min_feed_s = max(seg_dur_ms / 1000.0, (seg_frames + 1) / float(fps))

        in_ms = max(0, int(seg.get("in_ms", 0) or 0))
        raw_out_ms = seg.get("out_ms")
        out_ms = int(raw_out_ms) if raw_out_ms is not None else None
        if out_ms is not None and out_ms <= in_ms:
            raise ValueError(f"segment_specs[{idx}] out_ms ({out_ms}) must be > in_ms ({in_ms})")

        loop_flag = bool(seg.get("loop", True))
        is_image = seg_path.suffix.lower() in IMAGE_EXTS
        if is_image:
            args.extend(
                [
                    *STATIC_IMAGE_INPUT_ARGS,
                    "-framerate",
                    str(fps),
                    "-loop",
                    "1",
                    "-t",
                    f"{min_feed_s:.3f}",
                    "-i",
                    str(seg_path),
                ]
            )
            needs_pad = False
        else:
            args.extend(hardened_video_input_args(seg_path, default_container="mp4"))
            if in_ms > 0:
                args.extend(["-ss", f"{in_ms / 1000.0:.3f}"])
            if out_ms is not None:
                window_ms = min(seg_dur_ms, out_ms - in_ms)
                args.extend(["-t", f"{window_ms / 1000.0:.3f}"])
                needs_pad = True
            elif loop_flag:
                args.extend(["-stream_loop", "-1", "-t", f"{min_feed_s:.3f}"])
                needs_pad = False
            else:
                args.extend(["-t", f"{seg_dur_ms / 1000.0:.3f}"])
                needs_pad = True
            args.extend(["-i", str(seg_path)])

        pad_filter = f",tpad=stop_mode=clone:stop_duration={seg_dur_s:.3f}" if needs_pad else ""
        lbl = f"[xs{idx}]"
        filter_parts.append(
            f"[{input_idx}:v]scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1,fps={fps}{pad_filter},"
            f"trim=end_frame={seg_frames},setpts=PTS-STARTPTS,settb=1/{fps},format=yuv420p{lbl}"
        )
        seg_labels.append(lbl)
        seg_durs_s.append(seg_dur_s)

        raw_trans = str(seg.get("transition") or norm_default_trans).strip().lower()
        if raw_trans not in ALLOWED_XFADE_TRANSITIONS:
            raise ValueError(f"Unsupported xfade transition: {raw_trans!r}")
        raw_trans_ms = seg.get("transition_duration_ms", default_transition_duration_ms)
        if raw_trans_ms is None:
            trans_s = 0.0
        elif (
            isinstance(raw_trans_ms, bool)
            or not isinstance(raw_trans_ms, (int, float))
            or not math.isfinite(float(raw_trans_ms))
            or raw_trans_ms < 0
        ):
            raise ValueError(
                f"segment_specs[{idx}].transition_duration_ms must be finite and >= 0, "
                f"got {raw_trans_ms!r}"
            )
        else:
            trans_s = float(raw_trans_ms) / 1000.0
        transitions_in.append((raw_trans, trans_s))
        input_idx += 1

    cur_v = seg_labels[0]
    running_s = seg_durs_s[0]
    for idx in range(1, len(seg_labels)):
        trans_name, req_trans_s = transitions_in[idx]
        max_trans_s = min(running_s * 0.45, seg_durs_s[idx] * 0.45)
        eff_trans_s = min(req_trans_s, max_trans_s)
        eff_trans_frames = int(round(eff_trans_s * fps))
        if trans_name == "none" or eff_trans_frames <= 0:
            next_v = f"[xf{idx}]"
            filter_parts.append(
                f"{cur_v}{seg_labels[idx]}concat=n=2:v=1:a=0,"
                f"settb=1/{fps},setpts=N{next_v}"
            )
            running_s += seg_durs_s[idx]
            cur_v = next_v
        else:
            snapped_trans_s = eff_trans_frames / float(fps)
            offset_s = max(0.0, running_s - snapped_trans_s)
            next_v = f"[xf{idx}]"
            filter_parts.append(
                f"{cur_v}{seg_labels[idx]}"
                f"xfade=transition={trans_name}:duration={snapped_trans_s:.6f}:"
                f"offset={offset_s:.6f}{next_v}"
            )
            running_s = offset_s + seg_durs_s[idx]
            cur_v = next_v

    total_dur_ms = max(1, int(round(running_s * 1000.0)))

    # Static RGBA PNG scrim: single frame read ONCE, repeated via eof_action=repeat (NEVER -loop 1).
    if scrim_png_path is not None:
        args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(scrim_png_path)])
        filter_parts.append(
            f"{cur_v}[{input_idx}:v]overlay=0:H-h:format=auto:eof_action=repeat[vscrim]"
        )
        cur_v = "[vscrim]"
        input_idx += 1

    # Static RGBA HUD overlays: single frame read ONCE, repeated via eof_action=repeat.
    for idx, overlay in enumerate(hud_overlays or ()):
        png_path = Path(overlay["path"])
        start_s = max(0.0, float(overlay.get("start_ms", 0)) / 1000.0)
        end_s = max(start_s + 0.01, float(overlay.get("end_ms", total_dur_ms)) / 1000.0)
        args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(png_path)])
        scaled_hud = f"[vhud_s{idx}]"
        next_v = f"[vhud{idx}]"
        filter_parts.append(f"[{input_idx}:v]scale={w}:{h}{scaled_hud}")
        filter_parts.append(
            f"{cur_v}{scaled_hud}overlay=0:0:format=auto:eof_action=repeat:"
            f"enable='between(t,{start_s:.3f},{end_s:.3f})'{next_v}"
        )
        cur_v = next_v
        input_idx += 1

    if ass_path is not None:
        ass_opt = f"ass=filename={escape_ffmpeg_ass_path(ass_path)}:shaping=complex"
        if fonts_dir is not None:
            ass_opt += f":fontsdir={escape_ffmpeg_ass_path(fonts_dir)}"
        filter_parts.append(f"{cur_v}{ass_opt}[vass]")
        cur_v = "[vass]"

    filter_parts.append(f"{cur_v}setsar=1,{BT709_TAIL_FILTER}[vout]")

    audio_idx: int | None = None
    if audio_path is not None:
        audio_idx = input_idx
        args.extend([*hardened_audio_input_args(audio_path), "-i", str(audio_path)])

    args.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]"])
    if audio_idx is not None:
        args.extend(["-map", f"{audio_idx}:a:0"])
    else:
        args.append("-an")

    args.extend(
        build_h264_broadcast_encode_args(
            fps=fps,
            profile=profile,
            preset=preset,
            crf=20,
            video_track_timescale=VIDEO_TRACK_TIMESCALE,
        )
    )

    if audio_path is not None:
        copy_audio = bool(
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
    else:
        args.extend(["-movflags", "+faststart", str(output_path)])
    return args


def build_direct_seek_contact_sheet_cmd(
    tile_specs: Sequence[Mapping[str, Any]],
    output_path: Path | str,
    *,
    cols: int,
    rows: int,
    width: int,
    height: int,
    tile_width: int | None = None,
    ass_path: Path | str | None = None,
    fonts_dir: Path | str | None = None,
    scrim_png_path: Path | str | None = None,
    frame_format: str = "jpeg",
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Direct-seek contact sheet (-ss BEFORE -i, PTS shift for ASS, concat -> tile, 0 temp MP4)."""
    if not tile_specs:
        raise ValueError("At least one tile spec is required for direct-seek contact sheet")
    if cols < 1 or rows < 1:
        raise ValueError(f"cols and rows must be >= 1, got {cols}x{rows}")
    w, h = _validate_even_dims(width, height)
    if frame_format not in ALLOWED_FRAME_FORMATS:
        raise ValueError(f"Unsupported frame_format: {frame_format!r}")

    raw_tile_w = tile_width if tile_width is not None else min(360, max(64, w))
    eff_tile_w = max(64, int(raw_tile_w) - (int(raw_tile_w) % 2))
    tile_count = len(tile_specs)

    args: list[str] = [ffmpeg_bin, "-y", "-xerror", *HARDENED_FFMPEG_GLOBAL_ARGS]
    filter_parts: list[str] = []
    input_idx = 0

    tile_input_indices: list[int] = []
    for spec in tile_specs:
        src_path = Path(spec["path"])
        is_image = src_path.suffix.lower() in IMAGE_EXTS
        local_seek_s = max(0.0, float(spec.get("local_seek_s", 0.0)))
        if is_image:
            args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(src_path)])
        else:
            # Fast keyframe seek strictly BEFORE -i (zero full-clip decode, zero temp MP4).
            args.extend(
                [
                    *hardened_video_input_args(src_path, default_container="mp4"),
                    "-ss",
                    f"{local_seek_s:.3f}",
                    "-i",
                    str(src_path),
                ]
            )
        tile_input_indices.append(input_idx)
        input_idx += 1

    scrim_pads: list[str] = []
    if scrim_png_path is not None:
        scrim_idx = input_idx
        args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(scrim_png_path)])
        input_idx += 1
        if tile_count > 1:
            scrim_pads = [f"[sc{k}]" for k in range(tile_count)]
            filter_parts.append(f"[{scrim_idx}:v]split={tile_count}{''.join(scrim_pads)}")
        else:
            scrim_pads = [f"[{scrim_idx}:v]"]

    # Add unique active static HUD PNG inputs once (single frame, NO -loop 1) and split if reused.
    hud_path_refs: dict[Path, list[tuple[int, int]]] = {}
    for tile_idx, spec in enumerate(tile_specs):
        raw_huds = spec.get("hud_overlays") or ()
        for h_ord, raw_hud in enumerate(raw_huds):
            p = Path(raw_hud["path"]) if isinstance(raw_hud, Mapping) else Path(raw_hud)
            hud_path_refs.setdefault(p, []).append((tile_idx, h_ord))

    tile_hud_ordered: dict[int, list[tuple[int, str]]] = {k: [] for k in range(tile_count)}
    for hud_idx, (hud_path, uses) in enumerate(hud_path_refs.items()):
        h_in = input_idx
        args.extend([*STATIC_IMAGE_INPUT_ARGS, "-i", str(hud_path)])
        input_idx += 1
        scaled_lbl = f"[hs{hud_idx}]"
        filter_parts.append(f"[{h_in}:v]scale={w}:{h}{scaled_lbl}")
        if len(uses) > 1:
            split_lbls = [f"[hs{hud_idx}_{u}]" for u in range(len(uses))]
            filter_parts.append(f"{scaled_lbl}split={len(uses)}{''.join(split_lbls)}")
            for (tile_idx, h_ord), pad_lbl in zip(uses, split_lbls, strict=True):
                tile_hud_ordered[tile_idx].append((h_ord, pad_lbl))
        else:
            tile_idx, h_ord = uses[0]
            tile_hud_ordered[tile_idx].append((h_ord, scaled_lbl))

    tile_hud_pads: dict[int, list[str]] = {
        k: [pad_lbl for _ord, pad_lbl in sorted(items, key=lambda pair: pair[0])]
        for k, items in tile_hud_ordered.items()
    }

    ass_filter: str | None = None
    if ass_path is not None:
        ass_filter = f"ass=filename={escape_ffmpeg_ass_path(ass_path)}:shaping=complex"
        if fonts_dir is not None:
            ass_filter += f":fontsdir={escape_ffmpeg_ass_path(fonts_dir)}"

    tile_labels: list[str] = []
    for k, spec in enumerate(tile_specs):
        in_i = tile_input_indices[k]
        global_ts_s = max(0.0, float(spec.get("global_ts_s", 0.0)))
        if not math.isfinite(global_ts_s):
            global_ts_s = 0.0

        base_lbl = f"[b{k}]"
        filter_parts.append(
            f"[{in_i}:v]trim=end_frame=1,"
            f"scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1{base_lbl}"
        )
        cur = base_lbl

        if scrim_pads:
            sc_out = f"[bs{k}]"
            filter_parts.append(
                f"{cur}{scrim_pads[k]}overlay=0:H-h:format=auto:eof_action=repeat{sc_out}"
            )
            cur = sc_out

        for h_k, hud_pad in enumerate(tile_hud_pads[k]):
            hv_out = f"[bh{k}_{h_k}]"
            filter_parts.append(
                f"{cur}{hud_pad}overlay=0:0:format=auto:eof_action=repeat{hv_out}"
            )
            cur = hv_out

        tile_lbl = f"[t{k}]"
        if ass_filter is not None:
            filter_parts.append(
                f"{cur}settb=1/1000,setpts=PTS-STARTPTS+{global_ts_s:.3f}/TB,"
                f"{ass_filter},"
                f"setpts=PTS-STARTPTS,scale={eff_tile_w}:-2:flags=lanczos{tile_lbl}"
            )
        else:
            filter_parts.append(
                f"{cur}setpts=PTS-STARTPTS,scale={eff_tile_w}:-2:flags=lanczos{tile_lbl}"
            )
        tile_labels.append(tile_lbl)

    if tile_count > 1:
        filter_parts.append(
            f"{''.join(tile_labels)}concat=n={tile_count}:v=1:a=0,"
            f"tile={cols}x{rows}:padding=8:margin=8:color=0x0f172a[sheet]"
        )
    else:
        filter_parts.append(
            f"{tile_labels[0]}tile=1x1:padding=8:margin=8:color=0x0f172a[sheet]"
        )

    args.extend(
        ["-filter_complex", ";".join(filter_parts), "-map", "[sheet]", "-frames:v", "1"]
    )
    if frame_format == "jpeg":
        args.extend(["-q:v", "3"])
    args.append(str(output_path))
    return args
