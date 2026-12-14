"""Shared Rec. 709 plate normalizer, PNG-sequence muxer, manifest validator & anchors envelope.

Used by both `persiancraft/providers/video_gen/plate_bridge.py` and
`scripts/blender_cutaway/render_cutaway_manifest.py` (no package inversion).
Runs strictly in render worker / offline CLI contexts (never imported by API routers).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALLOWED_FPS = frozenset({24, 25, 30, 50, 60})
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
VideoContainerKind = Literal[
    "mp4", "webm", "matroska", "avi", "ogg", "flv", "mpegts", "mpeg", "asf", "mxf"
]
HARDENED_FFMPEG_GLOBAL_ARGS: tuple[str, ...] = ("-max_alloc", "67108864")
_CONTAINER_TO_DEMUXER: dict[str, str] = {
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
_SUFFIX_TO_CONTAINER: dict[str, VideoContainerKind] = {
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


def _sniff_container_kind(media_path: Path) -> VideoContainerKind | None:
    """Pure-stdlib container sniff so Blender's bundled Python needs zero app dependencies."""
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
    """Build hardened per-input FFmpeg/ffprobe args with magic-byte-pinned demuxer.

    - Locks ``-protocol_whitelist file,pipe`` and caps ``-probesize`` / ``-analyzeduration``.
    - Pins ``-f <demuxer>`` from magic bytes first (never overridden by extension/hint), falling
      back to ``container_hint``, allowed video suffix, or ``default_container`` so spoofed
      ``ffconcat`` payloads fail closed instead of auto-selecting FFmpeg's ``concat`` demuxer.
    - Emits ``-enable_drefs 0`` ONLY for MP4/ISOBMFF containers (never WebM/Matroska).
    """
    detected = detect_video_container(path, container_hint=container_hint)
    if detected is None:
        detected = _SUFFIX_TO_CONTAINER.get(Path(path).suffix.lower()) or default_container
    args: list[str] = [
        "-protocol_whitelist",
        "file,pipe",
        "-probesize",
        "2000000",
        "-analyzeduration",
        "2000000",
    ]
    if detected is not None:
        demuxer = _CONTAINER_TO_DEMUXER.get(detected)
        if demuxer is not None:
            args.extend(["-f", demuxer])
        if detected == "mp4":
            args.extend(["-enable_drefs", "0"])
    return args

# Profile-aware libx264 caps matching persiancraft/providers/render/cdp_ffmpeg.py:32-43
_PLATE_ENCODE_PROFILES: dict[str, dict[str, Any]] = {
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

__all__ = [
    "HARDENED_FFMPEG_GLOBAL_ARGS",
    "build_plate_mux_ffmpeg_args",
    "build_video_plate_normalize_ffmpeg_args",
    "detect_video_container",
    "hardened_video_input_args",
    "mux_frames_to_mp4",
    "normalize_video_plate",
    "probe_video_plate",
    "resolve_safe_asset_path",
    "safe_ffprobe_args",
    "validate_shot_manifest",
    "write_anchors_envelope",
]


def resolve_safe_asset_path(raw_path: str, *, base_dir: Path) -> Path:
    """Resolve an asset path strictly inside ``base_dir``, blocking path traversal."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError(f"Invalid manifest asset_path: {raw_path!r}")
    root = base_dir.resolve()
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise ValueError(
            f"Manifest asset_path must be relative, got absolute path: {raw_path!r}"
        )
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Manifest asset_path escapes base directory '{root}': {raw_path!r}")
    return resolved


def validate_shot_manifest(
    manifest: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate and normalize a ``shot_manifest.json`` mapping (preserving all PR #36 fields)."""
    if not isinstance(manifest, Mapping):
        raise ValueError("shot_manifest must be a JSON object")

    subject_id = str(manifest.get("subject_id") or "").strip()
    if not _SAFE_ID_RE.fullmatch(subject_id):
        raise ValueError(
            f"Invalid subject_id {subject_id!r}: must match ^[A-Za-z0-9_-]{{1,64}}$"
        )

    fps = manifest.get("fps", 60)
    if isinstance(fps, bool) or not isinstance(fps, int) or fps not in _ALLOWED_FPS:
        raise ValueError(
            f"Invalid manifest fps {fps!r}; expected one of {sorted(_ALLOWED_FPS)}"
        )

    raw_res = manifest.get("resolution", [1080, 1920])
    if isinstance(raw_res, list | tuple) and len(raw_res) == 2:
        width, height = int(raw_res[0]), int(raw_res[1])
    elif isinstance(raw_res, Mapping):
        width = int(raw_res.get("width", 1080))
        height = int(raw_res.get("height", 1920))
    else:
        raise ValueError(f"Invalid manifest resolution: {raw_res!r}")
    if not (16 <= width <= 4096 and 16 <= height <= 4096):
        raise ValueError(f"Manifest resolution out of bounds: {width}x{height}")
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            f"Manifest resolution must have even dimensions for yuv420p: {width}x{height}"
        )

    raw_manifest_asset = manifest.get("asset_path")
    safe_manifest_asset: str | None = None
    if raw_manifest_asset is not None and str(raw_manifest_asset).strip():
        raw_manifest_asset_str = str(raw_manifest_asset).strip()
        if base_dir is not None:
            resolve_safe_asset_path(raw_manifest_asset_str, base_dir=base_dir)
        elif (
            Path(raw_manifest_asset_str).is_absolute()
            or ".." in Path(raw_manifest_asset_str).parts
        ):
            raise ValueError(f"Unsafe manifest asset_path: {raw_manifest_asset_str!r}")
        safe_manifest_asset = raw_manifest_asset_str

    raw_shots = manifest.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError("Manifest 'shots' must be a non-empty list")

    validated_shots: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw_shot in enumerate(raw_shots):
        if not isinstance(raw_shot, Mapping):
            raise ValueError(f"shots[{idx}] must be an object")
        shot_id = str(raw_shot.get("id") or "").strip()
        if not _SAFE_ID_RE.fullmatch(shot_id):
            raise ValueError(
                f"shots[{idx}].id {shot_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$"
            )
        if shot_id in seen_ids:
            raise ValueError(f"Duplicate shot id in manifest: {shot_id!r}")
        seen_ids.add(shot_id)

        raw_dur = raw_shot.get("duration_s", 0.0)
        if isinstance(raw_dur, bool) or not isinstance(raw_dur, int | float):
            raise ValueError(f"shots[{idx}].duration_s must be numeric, got {raw_dur!r}")
        duration_s = float(raw_dur)
        if not math.isfinite(duration_s) or duration_s <= 0.0 or duration_s > 300.0:
            raise ValueError(
                f"shots[{idx}].duration_s must be finite in (0, 300], got {duration_s}"
            )

        raw_cut = raw_shot.get("cutaway_plane_pct", 50.0)
        if isinstance(raw_cut, bool) or not isinstance(raw_cut, int | float):
            raise ValueError(
                f"shots[{idx}].cutaway_plane_pct must be numeric, got {raw_cut!r}"
            )
        cutaway_pct = float(raw_cut)
        if not math.isfinite(cutaway_pct) or not (0.0 <= cutaway_pct <= 100.0):
            raise ValueError(
                f"shots[{idx}].cutaway_plane_pct must be finite in [0, 100], got {cutaway_pct}"
            )

        raw_cut_end = raw_shot.get("cutaway_plane_pct_end")
        cutaway_pct_end: float | None = None
        if raw_cut_end is not None:
            if isinstance(raw_cut_end, bool) or not isinstance(raw_cut_end, int | float):
                raise ValueError(
                    f"shots[{idx}].cutaway_plane_pct_end must be numeric, got {raw_cut_end!r}"
                )
            cutaway_pct_end = float(raw_cut_end)
            if not math.isfinite(cutaway_pct_end) or not (0.0 <= cutaway_pct_end <= 100.0):
                raise ValueError(
                    f"shots[{idx}].cutaway_plane_pct_end must be finite in [0, 100], "
                    f"got {cutaway_pct_end}"
                )

        raw_asset = raw_shot.get("asset_path")
        safe_asset: str | None = None
        if raw_asset is not None and str(raw_asset).strip():
            raw_asset_str = str(raw_asset).strip()
            if base_dir is not None:
                resolve_safe_asset_path(raw_asset_str, base_dir=base_dir)
            elif Path(raw_asset_str).is_absolute() or ".." in Path(raw_asset_str).parts:
                raise ValueError(f"Unsafe shots[{idx}].asset_path: {raw_asset_str!r}")
            safe_asset = raw_asset_str

        anchors = raw_shot.get("anchors", [])
        if not isinstance(anchors, list):
            raise ValueError(f"shots[{idx}].anchors must be a list")

        part_transforms = raw_shot.get("part_transforms", [])
        if not isinstance(part_transforms, list):
            raise ValueError(f"shots[{idx}].part_transforms must be a list")

        camera_track = raw_shot.get("camera_track", {})
        if not isinstance(camera_track, Mapping | list):
            raise ValueError(f"shots[{idx}].camera_track must be an object or list")

        visible_objects = raw_shot.get("visible_objects", [])
        if not isinstance(visible_objects, list) or not all(
            isinstance(v, str) for v in visible_objects
        ):
            raise ValueError(f"shots[{idx}].visible_objects must be a list of strings")

        hidden_objects = raw_shot.get("hidden_objects", [])
        if not isinstance(hidden_objects, list) or not all(
            isinstance(v, str) for v in hidden_objects
        ):
            raise ValueError(f"shots[{idx}].hidden_objects must be a list of strings")

        geonodes_params = raw_shot.get("geonodes_params", [])
        if not isinstance(geonodes_params, list) or not all(
            isinstance(item, Mapping) for item in geonodes_params
        ):
            raise ValueError(f"shots[{idx}].geonodes_params must be a list of objects")

        plate_loop = raw_shot.get("plate_loop", False)
        if not isinstance(plate_loop, bool):
            raise ValueError(f"shots[{idx}].plate_loop must be a boolean")

        raw_generate_audio = raw_shot.get("generate_audio")
        if raw_generate_audio is not None and not isinstance(raw_generate_audio, bool):
            raise ValueError(f"shots[{idx}].generate_audio must be a boolean")

        shot_copy = dict(raw_shot)
        shot_copy["id"] = shot_id
        shot_copy["duration_s"] = duration_s
        shot_copy["cutaway_plane_pct"] = cutaway_pct
        shot_copy["cutaway_plane_pct_end"] = cutaway_pct_end
        shot_copy["asset_path"] = safe_asset
        shot_copy["anchors"] = list(anchors)
        shot_copy["part_transforms"] = list(part_transforms)
        shot_copy["visible_objects"] = list(visible_objects)
        shot_copy["hidden_objects"] = list(hidden_objects)
        shot_copy["geonodes_params"] = [dict(gp) for gp in geonodes_params]
        shot_copy["plate_loop"] = plate_loop
        validated_shots.append(shot_copy)

    normalized = dict(manifest)
    normalized["subject_id"] = subject_id
    normalized["fps"] = fps
    normalized["resolution"] = [width, height]
    if safe_manifest_asset is not None:
        normalized["asset_path"] = safe_manifest_asset
    normalized["shots"] = validated_shots
    return normalized


def build_plate_mux_ffmpeg_args(
    frames_pattern: Path,
    output_mp4: Path,
    *,
    fps: int,
    width: int,
    height: int,
    n_frames: int | None = None,
    input_fps: float | None = None,
) -> list[str]:
    """Build Rec. 709 FFmpeg command muxing rendered PNG sequences to silent plate MP4.

    Keeps ``-framerate`` strictly before ``-i`` for image2 PNG sequences only.
    Enforces ``bt709``, ``yuv420p``, closed 0.5s GOP, ``+faststart``, no ``-use_editlist 0``.
    """
    gop_frames = max(1, int(fps) // 2)
    eff_in_fps = float(fps) if input_fps is None else float(input_fps)
    in_fps_str = str(int(eff_in_fps)) if eff_in_fps.is_integer() else f"{eff_in_fps:.6g}"
    frame_limit_args = ["-frames:v", str(int(n_frames))] if n_frames is not None else []
    return [
        "ffmpeg",
        "-y",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        "-protocol_whitelist",
        "file,pipe",
        "-framerate",
        in_fps_str,
        "-i",
        str(frames_pattern),
        *frame_limit_args,
        "-an",
        "-vf",
        f"scale={int(width)}:{int(height)}:flags=lanczos:"
        "out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-r",
        str(int(fps)),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-g",
        str(gop_frames),
        "-keyint_min",
        str(gop_frames),
        "-sc_threshold",
        "0",
        "-x264-params",
        "open-gop=0",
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
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]


def build_video_plate_normalize_ffmpeg_args(
    input_video: Path,
    output_mp4: Path,
    *,
    fps: int,
    width: int,
    height: int,
    n_frames: int | None = None,
    profile: Literal["4gb_safe", "6gb_studio"] = "6gb_studio",
    container_hint: VideoContainerKind | None = None,
    tail_pad_sec: float = 0.0,
) -> list[str]:
    """Build Rec. 709 FFmpeg command normalizing an existing video file into a silent plate MP4.

    - Strictly NEVER passes ``-framerate`` on video inputs (fixes frame-rate corruption bug).
    - Passes explicit ``-an`` to guarantee a silent plate.
    - Applies profile-aware ``threads`` and ``rc-lookahead`` matching ``cdp_ffmpeg.py:32-43``.
    - Passes ``-enable_drefs 0`` ONLY for ``mp4`` containers; NEVER ``-allowed_extensions NONE``.
    - Enforces ``bt709``, ``yuv420p``, closed 0.5s GOP (``open-gop=0``), ``+faststart``,
      and strictly avoids ``-use_editlist 0``.
    """
    if profile not in _PLATE_ENCODE_PROFILES:
        raise ValueError(f"Unsupported plate encode profile: {profile!r}")
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"width and height must be positive even integers, got {width}x{height}")

    prof = _PLATE_ENCODE_PROFILES[profile]
    threads = int(prof["x264_threads"])
    rc_lookahead = int(prof["x264_rc_lookahead"])
    preset = str(prof["x264_preset"])
    gop_frames = max(1, int(fps) // 2)

    pre_input: list[str] = [
        "ffmpeg",
        "-y",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(
            input_video,
            container_hint=container_hint,
            default_container="mp4",
        ),
    ]

    frame_limit_args = ["-frames:v", str(int(n_frames))] if n_frames is not None else []
    clamped_pad = min(0.6, max(0.0, float(tail_pad_sec))) if tail_pad_sec > 0.0 else 0.0
    pad_filter = (
        f",tpad=stop_mode=clone:stop_duration={clamped_pad:.3f}" if clamped_pad > 0.0 else ""
    )
    vf = (
        f"scale={int(width)}:{int(height)}:force_original_aspect_ratio=increase,"
        f"crop={int(width)}:{int(height)},"
        f"fps={int(fps)}{pad_filter},"
        "setsar=1,"
        "scale=out_color_matrix=bt709:out_range=tv,"
        "format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    return [
        *pre_input,
        "-i",
        str(input_video),
        *frame_limit_args,
        "-an",
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        "18",
        "-threads",
        str(threads),
        "-g",
        str(gop_frames),
        "-keyint_min",
        str(gop_frames),
        "-sc_threshold",
        "0",
        "-x264-params",
        f"open-gop=0:rc-lookahead={rc_lookahead}",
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
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]


def safe_ffprobe_args(
    media_path: Path,
    *,
    ffprobe_bin: str = "ffprobe",
    container_hint: VideoContainerKind | None = None,
) -> list[str]:
    """Build hardened ffprobe argv: -max_alloc, -protocol_whitelist, probe caps & MP4-only drefs."""
    return [
        ffprobe_bin,
        "-v",
        "error",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(
            media_path,
            container_hint=container_hint,
            default_container="mp4",
        ),
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(media_path),
    ]


def probe_video_plate(
    media_path: Path,
    *,
    ffprobe_bin: str | None = None,
    container_hint: VideoContainerKind | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Probe a video plate with hardened ffprobe flags and return parsed JSON."""
    resolved_ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not resolved_ffprobe:
        raise RuntimeError("ffprobe binary is required to probe video plates")
    cmd = safe_ffprobe_args(
        media_path,
        ffprobe_bin=resolved_ffprobe,
        container_hint=container_hint,
    )
    proc = subprocess.run(  # noqa: S603 - fixed argv, shell=False
        cmd,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed (rc={proc.returncode}): {(proc.stderr or '').strip()[:400]}"
        )
    try:
        parsed = json.loads(proc.stdout or "")
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid ffprobe JSON output: {exc}") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError("Invalid ffprobe JSON payload: expected JSON object")
    return parsed


def _count_staged_video_frames(
    staged_mp4: Path,
    *,
    ffprobe_bin: str | None = None,
    timeout_s: int = 30,
) -> int | None:
    """Count decoded video frames in a staged MP4 via hardened ffprobe."""
    resolved_ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not resolved_ffprobe:
        return None
    cmd = [
        resolved_ffprobe,
        "-v",
        "error",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(staged_mp4, container_hint="mp4"),
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=nb_frames,nb_read_frames",
        "-of",
        "json",
        str(staged_mp4),
    ]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, shell=False
            cmd,
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        data = json.loads(proc.stdout or "")
    except json.JSONDecodeError:
        return None
    streams = data.get("streams") if isinstance(data, dict) else None
    if not isinstance(streams, list) or not streams or not isinstance(streams[0], dict):
        return None
    vstream = streams[0]
    for key in ("nb_read_frames", "nb_frames"):
        raw = vstream.get(key)
        if raw is not None and str(raw).strip().isdigit():
            return int(str(raw).strip())
    return None


def _parse_ffmpeg_encoded_frames(stderr: str) -> int | None:
    """Fallback frame-count parser from FFmpeg's own encoder summary line."""
    matches = re.findall(r"frame=\s*(\d+)", stderr or "")
    if not matches:
        return None
    return int(matches[-1])


def _run_ffmpeg_atomic(
    cmd: list[str],
    output_mp4: Path,
    *,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    expected_n_frames: int | None = None,
    timeout_s: int = 300,
) -> Path:
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise RuntimeError("FFmpeg binary is required for plate mux/normalization")
    dest = Path(output_mp4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged = dest.parent / f".{dest.stem}.{uuid.uuid4().hex}.tmp.mp4"
    exec_cmd = [resolved_ffmpeg, *cmd[1:-1], str(staged)]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, shell=False
            exec_cmd,
            capture_output=True,
            text=True,
            check=False,
            shell=False,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed (rc={proc.returncode}): {(proc.stderr or '').strip()[:400]}"
            )
        if expected_n_frames is not None and expected_n_frames > 0:
            actual_frames = _count_staged_video_frames(
                staged,
                ffprobe_bin=ffprobe_bin,
                timeout_s=min(30, timeout_s),
            )
            if actual_frames is None:
                actual_frames = _parse_ffmpeg_encoded_frames(proc.stderr or "")
            if actual_frames is None:
                raise RuntimeError(
                    f"Unable to verify frame count for staged plate "
                    f"(expected {expected_n_frames} frames)"
                )
            if actual_frames < expected_n_frames:
                raise ValueError(
                    f"Normalized plate is shorter than requested "
                    f"({actual_frames} frames < {expected_n_frames} required)"
                )
        os.replace(staged, dest)
        return dest
    finally:
        staged.unlink(missing_ok=True)


def mux_frames_to_mp4(
    frames_pattern: Path,
    output_mp4: Path,
    *,
    fps: int,
    width: int,
    height: int,
    n_frames: int | None = None,
    input_fps: float | None = None,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    timeout_s: int = 300,
) -> Path:
    """Atomically mux a PNG frame sequence into a Rec. 709 silent plate MP4."""
    cmd = build_plate_mux_ffmpeg_args(
        frames_pattern,
        output_mp4,
        fps=fps,
        width=width,
        height=height,
        n_frames=n_frames,
        input_fps=input_fps,
    )
    return _run_ffmpeg_atomic(
        cmd,
        output_mp4,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        expected_n_frames=n_frames,
        timeout_s=timeout_s,
    )


def normalize_video_plate(
    input_video: Path,
    output_mp4: Path,
    *,
    fps: int,
    width: int,
    height: int,
    n_frames: int | None = None,
    profile: Literal["4gb_safe", "6gb_studio"] = "6gb_studio",
    container_hint: VideoContainerKind | None = None,
    tail_pad_sec: float = 0.0,
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    timeout_s: int = 300,
) -> Path:
    """Atomically normalize an input video clip into a Rec. 709 silent plate MP4."""
    cmd = build_video_plate_normalize_ffmpeg_args(
        input_video,
        output_mp4,
        fps=fps,
        width=width,
        height=height,
        n_frames=n_frames,
        profile=profile,
        container_hint=container_hint,
        tail_pad_sec=tail_pad_sec,
    )
    return _run_ffmpeg_atomic(
        cmd,
        output_mp4,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        expected_n_frames=n_frames,
        timeout_s=timeout_s,
    )


def write_anchors_envelope(
    anchors_path: Path,
    *,
    subject_id: str,
    shot_id: str,
    fps: int,
    width: int,
    height: int,
    n_frames: int | None = None,
    frames: list[dict[str, Any]] | None = None,
    telemetry_defaults: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write the canonical `<shot_id>_anchors.json` envelope.

    Schema invariant: `"anchors"` ALWAYS lives per-frame inside `"frames"`, NEVER top-level.
    """
    if frames is not None:
        frame_rows = list(frames)
    else:
        count = max(1, int(n_frames or 1))
        base_tel = dict(telemetry_defaults or {})
        frame_rows = [
            {
                "frame": idx,
                "time_s": round((idx - 1) / float(fps), 4),
                "telemetry": dict(base_tel),
                "anchors": [],
            }
            for idx in range(1, count + 1)
        ]

    payload = {
        "subject_id": str(subject_id),
        "shot_id": str(shot_id),
        "fps": int(fps),
        "resolution": [int(width), int(height)],
        "frames": frame_rows,
    }
    dest = Path(anchors_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staged = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.tmp"
    try:
        staged.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(staged, dest)
    finally:
        staged.unlink(missing_ok=True)
    return dest
