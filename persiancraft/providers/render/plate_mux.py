"""Shared Rec. 709 plate normalizer, PNG-sequence muxer, manifest validator & anchors envelope.

Used by both `persiancraft/providers/video_gen/plate_bridge.py` and
`scripts/blender_cutaway/render_cutaway_manifest.py` (no package inversion).
Runs strictly in render worker / offline CLI contexts (never imported by API routers).
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

try:
    from persiancraft.providers.render.ffmpeg_spec import (
        DEFAULT_ENCODE_PROFILES as _PLATE_ENCODE_PROFILES,
    )
    from persiancraft.providers.render.ffmpeg_spec import (
        HARDENED_FFMPEG_GLOBAL_ARGS,
        VIDEO_SUFFIX_TO_CONTAINER,
        VIDEO_TRACK_TIMESCALE,
        VideoContainerKind,
        build_bt709_vf,
        build_h264_broadcast_encode_args,
        detect_video_container,
        hardened_video_input_args,
    )
except ImportError:  # pragma: no cover - standalone Blender python -S loader
    _fs_spec = importlib.util.spec_from_file_location(
        "_persiancraft_ffmpeg_spec",
        Path(__file__).with_name("ffmpeg_spec.py"),
    )
    if _fs_spec is None or _fs_spec.loader is None:
        raise
    _fs_mod = importlib.util.module_from_spec(_fs_spec)
    sys.modules[_fs_spec.name] = _fs_mod
    _fs_spec.loader.exec_module(_fs_mod)
    HARDENED_FFMPEG_GLOBAL_ARGS = _fs_mod.HARDENED_FFMPEG_GLOBAL_ARGS
    VIDEO_SUFFIX_TO_CONTAINER = _fs_mod.VIDEO_SUFFIX_TO_CONTAINER
    VIDEO_TRACK_TIMESCALE = _fs_mod.VIDEO_TRACK_TIMESCALE
    VideoContainerKind = _fs_mod.VideoContainerKind
    _PLATE_ENCODE_PROFILES = _fs_mod.DEFAULT_ENCODE_PROFILES
    build_bt709_vf = _fs_mod.build_bt709_vf
    build_h264_broadcast_encode_args = _fs_mod.build_h264_broadcast_encode_args
    detect_video_container = _fs_mod.detect_video_container
    hardened_video_input_args = _fs_mod.hardened_video_input_args

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALLOWED_FPS = frozenset({24, 25, 30, 50, 60})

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
    Enforces ``bt709``, ``yuv420p``, ``setsar=1``, 90k timescale, closed 0.5s GOP, ``+faststart``,
    no ``-use_editlist 0``.
    """
    eff_in_fps = float(fps) if input_fps is None else float(input_fps)
    in_fps_str = str(int(eff_in_fps)) if eff_in_fps.is_integer() else f"{eff_in_fps:.6g}"
    frame_limit_args = ["-frames:v", str(int(n_frames))] if n_frames is not None else []
    vf = build_bt709_vf(
        width=int(width),
        height=int(height),
        source_width=0,
        source_height=0,
        scale_mode="lanczos",
        include_setsar=True,
    )
    encode_args = build_h264_broadcast_encode_args(
        fps=int(fps),
        preset="medium",
        crf=16,
        maxrate=None,
        bufsize=None,
        video_track_timescale=VIDEO_TRACK_TIMESCALE,
        emit_r=True,
        emit_gop_flags=True,
        x264_params_override="open-gop=0:scenecut=0",
    )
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
        vf,
        *encode_args,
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
    - Applies profile-aware ``threads`` and ``rc-lookahead`` via ``ffmpeg_spec``.
    - Passes ``-enable_drefs 0`` ONLY for ``mp4`` containers; NEVER ``-allowed_extensions NONE``.
    - Enforces ``bt709``, ``yuv420p``, ``setsar=1``, 90k timescale, closed 0.5s GOP, ``+faststart``,
      and strictly avoids ``-use_editlist 0``.
    """
    if profile not in _PLATE_ENCODE_PROFILES:
        raise ValueError(f"Unsupported plate encode profile: {profile!r}")
    if fps <= 0:
        raise ValueError("fps must be > 0")

    prof = _PLATE_ENCODE_PROFILES[profile]
    rc_lookahead = int(prof["x264_rc_lookahead"])
    vf = build_bt709_vf(
        width=int(width),
        height=int(height),
        fps=int(fps),
        scale_mode="cover",
        include_setsar=True,
    )
    clamped_pad = min(0.6, max(0.0, float(tail_pad_sec))) if tail_pad_sec > 0.0 else 0.0
    if clamped_pad > 0.0:
        vf = vf.replace(
            f"fps={int(fps)},",
            f"fps={int(fps)},tpad=stop_mode=clone:stop_duration={clamped_pad:.3f},",
            1,
        )
    encode_args = build_h264_broadcast_encode_args(
        fps=int(fps),
        profile=profile,
        crf=18,
        maxrate=None,
        bufsize=None,
        video_track_timescale=VIDEO_TRACK_TIMESCALE,
        emit_r=True,
        emit_gop_flags=True,
        emit_threads_flag=True,
        x264_params_override=f"open-gop=0:rc-lookahead={rc_lookahead}",
    )

    frame_limit_args = ["-frames:v", str(int(n_frames))] if n_frames is not None else []
    return [
        "ffmpeg",
        "-y",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(
            input_video,
            container_hint=container_hint,
            default_container="mp4",
        ),
        "-i",
        str(input_video),
        *frame_limit_args,
        "-an",
        "-vf",
        vf,
        *encode_args,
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
    stream_index: int | None = None,
) -> int | None:
    """Count decoded video frames in a staged MP4 via hardened ffprobe."""
    resolved_ffprobe = ffprobe_bin or shutil.which("ffprobe")
    if not resolved_ffprobe:
        return None
    select_spec = (
        str(stream_index)
        if (
            isinstance(stream_index, int)
            and not isinstance(stream_index, bool)
            and stream_index >= 0
        )
        else "v:0"
    )
    cmd = [
        resolved_ffprobe,
        "-v",
        "error",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(staged_mp4, container_hint="mp4"),
        "-select_streams",
        select_spec,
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


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        s = value.strip()
        if s.isdigit():
            parsed = int(s)
            return parsed if parsed > 0 else None
    return None


def _parse_positive_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0.0 else None


def _parse_ratio_fps(value: Any) -> float | None:
    if not isinstance(value, str):
        return _parse_positive_float(value)
    s = value.strip()
    if not s or s in {"0/0", "N/A"}:
        return None
    num_s, sep, den_s = s.partition("/")
    try:
        val = float(num_s) / float(den_s) if sep else float(num_s)
    except (ValueError, ZeroDivisionError):
        return None
    return val if math.isfinite(val) and 0.0 < val <= 240.0 else None


def _is_decodable_video_stream(stream: Any) -> bool:
    """Return True for genuine video streams, excluding attached-picture cover art."""
    if not isinstance(stream, Mapping) or stream.get("codec_type") != "video":
        return False
    disp = stream.get("disposition")
    if isinstance(disp, Mapping):
        try:
            if int(disp.get("attached_pic") or 0) == 1:
                return False
        except (TypeError, ValueError):
            pass
    return True


def _verify_deferred_plate_sufficiency(
    raw_src: Path,
    *,
    video_stream: Mapping[str, Any],
    probed: Mapping[str, Any],
    fps: int,
    n_frames: int,
    ffprobe_bin: str | None,
    timeout_s: int,
) -> None:
    _ = probed
    src_dur_s = _parse_positive_float(video_stream.get("duration"))
    src_nb_frames = _parse_positive_int(video_stream.get("nb_frames")) or _parse_positive_int(
        video_stream.get("nb_read_frames")
    )
    src_fps = _parse_ratio_fps(video_stream.get("avg_frame_rate")) or _parse_ratio_fps(
        video_stream.get("r_frame_rate")
    )
    if src_dur_s is None and src_nb_frames is not None and src_fps is not None:
        src_dur_s = src_nb_frames / src_fps
    if src_dur_s is None and src_nb_frames is None:
        raw_stream_idx = video_stream.get("index")
        stream_idx = (
            raw_stream_idx
            if isinstance(raw_stream_idx, int)
            and not isinstance(raw_stream_idx, bool)
            and raw_stream_idx >= 0
            else None
        )
        src_nb_frames = _count_staged_video_frames(
            raw_src,
            ffprobe_bin=ffprobe_bin,
            timeout_s=timeout_s,
            stream_index=stream_idx,
        )
        if src_nb_frames is not None and src_fps is not None:
            src_dur_s = src_nb_frames / src_fps
    if src_dur_s is None and src_nb_frames is None:
        raise RuntimeError(
            f"Unable to verify frame/duration sufficiency for deferred plate "
            f"(expected {n_frames} frames @ {fps}fps): {raw_src}"
        )
    required_dur_s = n_frames / float(fps)
    if src_dur_s is not None and src_dur_s + (0.5 / float(fps)) < required_dur_s:
        raise ValueError(
            f"Deferred plate is shorter than requested ({src_dur_s:.3f}s < "
            f"{required_dur_s:.3f}s for {n_frames} frames @ {fps}fps)"
        )
    if (
        src_nb_frames is not None
        and (src_dur_s is None or (src_fps is not None and abs(src_fps - float(fps)) <= 0.5))
        and src_nb_frames < n_frames
    ):
        raise ValueError(
            f"Deferred plate is shorter than requested "
            f"({src_nb_frames} frames < {n_frames} required)"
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
    defer_encode: bool = False,
) -> Path:
    """Atomically normalize an input video clip into a Rec. 709 silent plate MP4.

    When ``defer_encode=True`` (single-pass final render target rather than ``-c copy`` concat),
    validates the clip via hardened ``ffprobe`` and materializes the source atomically without
    running an intermediate ``libx264 -crf 18`` encode.
    """
    if defer_encode:
        raw_src = Path(input_video)
        dest = Path(output_mp4)
        if raw_src.is_symlink():
            raise ValueError(f"Deferred plate input_video symlink is not allowed: {raw_src}")
        if dest.is_symlink():
            raise ValueError(f"Deferred plate output_mp4 symlink is not allowed: {dest}")
        if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
            raise ValueError(f"fps must be a positive integer, got {fps!r}")
        probed = probe_video_plate(
            raw_src,
            ffprobe_bin=ffprobe_bin,
            container_hint=container_hint,
            timeout_s=min(30, timeout_s),
        )
        streams = probed.get("streams")
        video_stream = (
            next(
                (s for s in streams if isinstance(s, dict) and _is_decodable_video_stream(s)),
                None,
            )
            if isinstance(streams, list)
            else None
        )
        if video_stream is None:
            raise RuntimeError(
                f"Deferred plate source has no decodable video stream: {input_video}"
            )
        v_w = _parse_positive_int(video_stream.get("width"))
        v_h = _parse_positive_int(video_stream.get("height"))
        if v_w is None or v_h is None:
            raise RuntimeError(
                f"Deferred plate source has invalid video dimensions "
                f"({video_stream.get('width')!r}x{video_stream.get('height')!r}): {input_video}"
            )
        dest_container = VIDEO_SUFFIX_TO_CONTAINER.get(dest.suffix.lower())
        if dest_container is None:
            raise ValueError(
                f"Unsupported deferred plate destination extension: {dest.suffix!r}"
            )
        src_container = detect_video_container(raw_src, container_hint=container_hint)
        if src_container is None:
            src_container = VIDEO_SUFFIX_TO_CONTAINER.get(raw_src.suffix.lower())
        if src_container != dest_container:
            raise ValueError(
                f"Incompatible container for defer_encode=True: source container "
                f"{src_container!r} cannot be copied to {dest.suffix!r} ({dest_container!r})"
            )
        if n_frames is not None and n_frames > 0:
            _verify_deferred_plate_sufficiency(
                raw_src,
                video_stream=video_stream,
                probed=probed,
                fps=fps,
                n_frames=n_frames,
                ffprobe_bin=ffprobe_bin,
                timeout_s=min(30, timeout_s),
            )
        src = raw_src.resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src == dest.resolve():
            return dest
        staged = dest.parent / f".{dest.stem}.{uuid.uuid4().hex}.tmp{dest.suffix}"
        try:
            shutil.copy2(src, staged)
            os.replace(staged, dest)
            return dest
        finally:
            staged.unlink(missing_ok=True)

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
