"""Post-render media QA and a tamper-evident QA receipt (``persiancraft.qa_receipt.v1``).

The linter and QA critic check the *plan*. This module checks the *file*: frame size, fps,
duration, audio presence, black or frozen stretches and loudness, measured with ffprobe and
ffmpeg. The result is a receipt written by the tool, never by a model. Each receipt carries
the artifact's sha256 and its own ``receipt_sha256``, so a report that quotes a receipt can be
checked with :func:`verify_receipt`.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import stat as stat_mod
import struct
import subprocess
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

RECEIPT_SCHEMA = "persiancraft.qa_receipt.v1"
_TIMEOUT_S = 180
MAX_RECEIPT_BYTES = 256 * 1024
_MAX_RECEIPT_BYTES = MAX_RECEIPT_BYTES  # 256 KiB cap for receipt JSON reads
_SHA256_HEX_RE = re.compile(r"\A[0-9a-f]{64}\Z", re.ASCII)

# Thresholds (kept small and explicit so a reviewer can reason about them).
FPS_TOLERANCE = 0.5
DURATION_TOLERANCE_S = 0.5
DURATION_TOLERANCE_RATIO = 0.03
MAX_BLACK_SEGMENT_S = 1.0
MAX_BLACK_RATIO = 0.2
WARN_FREEZE_S = 3.0
LUFS_TOLERANCE = 2.0
MAX_TRUE_PEAK_DBTP = -1.0
SILENCE_NOISE_DB = -50.0
MAX_SILENCE_SEGMENT_S = 1.20
MAX_AV_DURATION_DELTA_S = 0.25
CAPTION_EOF_TOLERANCE_S = 0.15

_BLACK_RE = re.compile(r"black_start:\s*([0-9.]+)\s+black_end:\s*([0-9.]+)")
_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([0-9.]+)")
_SILENCE_START_RE = re.compile(
    r"silence_start:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)"
)
_SILENCE_DUR_RE = re.compile(
    r"silence_duration:\s*([-+]?[0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)"
)
_I_RE = re.compile(r"^\s*I:\s*([-+]?[0-9.]+|-?inf|nan)\s*LUFS", re.MULTILINE | re.IGNORECASE)
_LRA_RE = re.compile(r"^\s*LRA:\s*([-+]?[0-9.]+|-?inf|nan)\s*LU\b", re.MULTILINE | re.IGNORECASE)
_PEAK_RE = re.compile(r"^\s*Peak:\s*([-+]?[0-9.]+|-?inf|nan)\s*dBFS", re.MULTILINE | re.IGNORECASE)


@dataclass(frozen=True)
class MediaExpectations:
    """What the rendered file must look like."""

    width: int
    height: int
    fps: float
    duration_s: float
    target_lufs: float | None = -14.0
    require_audio: bool = True
    forbid_audio: bool = False
    duration_tolerance_s: float | None = None
    freeze_threshold_s: float | None = None
    freeze_is_error: bool = False
    timeout_s: int = _TIMEOUT_S
    expected_vcodec: str | None = "h264"
    expected_pix_fmt: str | None = "yuv420p"
    require_bt709: bool = True
    expected_acodec: str | None = "aac"
    expected_sample_rate: int | None = 48000
    expected_channels: int | None = 2
    max_silence_s: float | None = MAX_SILENCE_SEGMENT_S
    allowed_tail_silence_from_s: float | None = None
    max_av_delta_s: float | None = MAX_AV_DURATION_DELTA_S
    min_bytes: int | None = 1
    max_bytes: int | None = None
    caption_end_s: float | None = None
    caption_eof_tolerance_s: float = CAPTION_EOF_TOLERANCE_S
    caption_bboxes: Sequence[dict[str, Any]] | None = None
    hud_bboxes: Sequence[dict[str, Any]] | None = None
    face_bboxes: Sequence[dict[str, Any]] | None = None
    min_chin_clearance_px: int = 24
    safe_zone_rect: dict[str, int] | None = None
    check_scene_pacing: bool = False
    max_static_shot_s: float = 4.0
    min_cuts_per_minute: float | None = None
    check_tts_stutter: bool = False
    tts_stutter_audio_path: Path | str | None = None
    min_motion_yavg: float | None = None
    min_poster_luma: float | None = None


def build_silent_plate_expectations(
    *,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
) -> MediaExpectations:
    """Calibrated silent-plate QA profile (acodec None, tight duration, hard freeze error, 30s)."""
    safe_fps = max(1.0, float(fps))
    safe_dur = max(0.05, float(duration_s))
    return MediaExpectations(
        width=int(width),
        height=int(height),
        fps=safe_fps,
        duration_s=safe_dur,
        target_lufs=None,
        require_audio=False,
        forbid_audio=True,
        duration_tolerance_s=max(2.0 / safe_fps, 0.05),
        freeze_threshold_s=min(1.5, 0.5 * safe_dur),
        freeze_is_error=True,
        timeout_s=30,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_DEFAULT_SHA256_FILE = sha256_file


def _sha256_fd(fd: int) -> str:
    digest = hashlib.sha256()
    while True:
        chunk = os.read(fd, 1 << 20)
        if not chunk:
            break
        digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    raw = json.dumps(
        body, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _run(cmd: list[str], *, timeout_s: int = _TIMEOUT_S) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(  # noqa: S603 - fixed argv, no shell
            cmd, capture_output=True, text=True, check=False, shell=False, timeout=timeout_s
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=124,
            stdout="",
            stderr=f"command timed out after {timeout_s}s",
        )
    except OSError as exc:
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=1,
            stdout="",
            stderr=str(exc),
        )


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _ratio(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    num, _, den = value.partition("/")
    try:
        out = float(num) / float(den) if den else float(num)
    except (ValueError, ZeroDivisionError):
        return 0.0
    return out if math.isfinite(out) else 0.0


def probe_media(
    path: Path,
    ffprobe_bin: str,
    *,
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    """Return basic stream facts via ffprobe, or {"error": ...} if the file is unreadable."""
    cmd = [ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    proc = _run(cmd) if timeout_s == _TIMEOUT_S else _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffprobe exited {proc.returncode}").strip()[:300]}
    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        return {"error": f"invalid ffprobe JSON: {exc}"[:300]}
    if not isinstance(data, dict):
        return {"error": "invalid ffprobe JSON: expected object"}
    streams = data.get("streams") or []
    video = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), None
    )
    audio = next(
        (s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"), None
    )
    if video is None:
        return {"error": "no video stream"}
    fmt = data.get("format") if isinstance(data.get("format"), dict) else {}
    duration = _safe_float(fmt.get("duration")) or _safe_float(video.get("duration"))
    video_duration = _safe_float(video.get("duration")) or duration
    video_start_s = _safe_float(video.get("start_time"))
    fps = _ratio(video.get("avg_frame_rate"))
    if fps <= 0.0:
        nb_frames = _safe_int(video.get("nb_frames"))
        if nb_frames > 0 and video_duration > 0.0:
            fps = nb_frames / video_duration
        else:
            r_fps = _ratio(video.get("r_frame_rate"))
            fps = r_fps if r_fps <= 240.0 else 0.0
    audio_duration = _safe_float(audio.get("duration")) if audio else 0.0
    audio_start_s = _safe_float(audio.get("start_time")) if audio else None
    return {
        "width": _safe_int(video.get("width")),
        "height": _safe_int(video.get("height")),
        "fps": round(fps, 3),
        "duration_s": round(duration, 3),
        "video_duration_s": video_duration,
        "video_start_s": video_start_s,
        "vcodec": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"),
        "color_space": video.get("color_space"),
        "color_primaries": video.get("color_primaries"),
        "color_transfer": video.get("color_transfer"),
        "has_audio": audio is not None,
        "acodec": audio.get("codec_name") if audio else None,
        "sample_rate": _safe_int(audio.get("sample_rate")) if audio else None,
        "channels": _safe_int(audio.get("channels")) if audio else None,
        "audio_duration_s": audio_duration if audio and audio_duration > 0.0 else None,
        "audio_start_s": audio_start_s,
    }


def measure_video(
    path: Path,
    ffmpeg_bin: str,
    duration_s: float,
    *,
    start_s: float = 0.0,
    freeze_threshold_s: float = WARN_FREEZE_S,
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    """Black and frozen stretches in one decode pass."""
    if duration_s <= 0:
        return {"error": "non-positive duration_s"}
    video_filters = (
        f"freezedetect=n=0.001:d={freeze_threshold_s},"
        "tpad=stop_mode=add:stop=1:color=white,"
        "blackdetect=d=0:pic_th=0.98:pix_th=0.10"
    )
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostats", "-xerror", "-i", str(path), "-an",
        "-vf", video_filters,
        "-f", "null", "-",
    ]  # fmt: skip
    proc = _run(cmd) if timeout_s == _TIMEOUT_S else _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffmpeg exited {proc.returncode}").strip()[:300]}
    text = proc.stderr or ""
    end_s = start_s + duration_s
    blacks = [
        (clipped_a, clipped_b)
        for a_raw, b_raw in _BLACK_RE.findall(text)
        for clipped_a, clipped_b in [(max(start_s, float(a_raw)), min(float(b_raw), end_s))]
        if clipped_b > clipped_a
    ]
    black_total = sum(b - a for a, b in blacks)
    freezes = [float(d) for d in _FREEZE_DUR_RE.findall(text)]
    starts = [float(s) for s in _FREEZE_START_RE.findall(text)]
    if len(starts) > len(freezes):  # frozen until the end: no duration line is printed
        freezes.append(max(0.0, end_s - starts[-1]))
    return {
        "black_longest_s": round(max((b - a for a, b in blacks), default=0.0), 3),
        "black_ratio": round(min(1.0, black_total / duration_s), 4),
        "freeze_longest_s": round(max(freezes, default=0.0), 3),
    }


def _parse_loudness_stderr(text: str) -> dict[str, Any]:
    summary = text[text.rfind("Summary:") :] if "Summary:" in text else ""

    def _num(regex: re.Pattern[str]) -> float | None:
        match = regex.search(summary)
        if match is None:
            return None
        try:
            val = float(match.group(1))
        except ValueError:
            return None
        return val if math.isfinite(val) else None

    return {"lufs_i": _num(_I_RE), "lra": _num(_LRA_RE), "true_peak_dbtp": _num(_PEAK_RE)}


def _parse_silence_stderr(
    text: str,
    *,
    min_duration_s: float = MAX_SILENCE_SEGMENT_S,
    duration_s: float | None = None,
    start_s: float = 0.0,
    ignore_tail_after_s: float | None = None,
) -> dict[str, Any]:
    raw_durs = [float(d) for d in _SILENCE_DUR_RE.findall(text)]
    starts = [float(s) for s in _SILENCE_START_RE.findall(text)]
    segments: list[tuple[float | None, float, bool]] = []
    for idx, dur in enumerate(raw_durs):
        s_start = starts[idx] if idx < len(starts) else None
        segments.append((s_start, dur, False))
    if len(starts) > len(raw_durs):
        eof_start = starts[-1]
        if duration_s is not None and duration_s > 0.0:
            end_s = start_s + duration_s
            eof_dur = max(min_duration_s, end_s - eof_start)
        else:
            eof_dur = min_duration_s
        segments.append((eof_start, eof_dur, True))

    tail_start: float | None = (
        start_s + float(ignore_tail_after_s)
        if ignore_tail_after_s is not None
        and math.isfinite(float(ignore_tail_after_s))
        and float(ignore_tail_after_s) > 0.0
        else None
    )
    silences: list[float] = []
    for s_start, dur, is_eof_tail in segments:
        if tail_start is not None and s_start is not None:
            reaches_eof = is_eof_tail or (
                duration_s is not None
                and duration_s > 0.0
                and (s_start + dur) >= (start_s + duration_s) - 0.05
            )
            # Exclude only intentional post-content tail padding; an all-silent file
            # (silent from start_s to EOF) and any mid-clip silence still fail normally.
            if reaches_eof and s_start > start_s + 0.05:
                active_dur = max(0.0, tail_start - s_start)
                if active_dur >= min_duration_s:
                    silences.append(active_dur)
                continue
        silences.append(dur)
    return {
        "silence_longest_s": round(max(silences, default=0.0), 3),
        "silence_count": len(silences),
    }


def measure_loudness(
    path: Path,
    ffmpeg_bin: str,
    *,
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostats", "-xerror", "-i", str(path), "-vn",
        "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-",
    ]  # fmt: skip
    proc = _run(cmd) if timeout_s == _TIMEOUT_S else _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffmpeg exited {proc.returncode}").strip()[:300]}
    return _parse_loudness_stderr(proc.stderr or "")


def measure_audio_silence(
    path: Path,
    ffmpeg_bin: str,
    *,
    noise_db: float = SILENCE_NOISE_DB,
    min_duration_s: float = MAX_SILENCE_SEGMENT_S,
    duration_s: float | None = None,
    start_s: float = 0.0,
    ignore_tail_after_s: float | None = None,
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    """Detect dead-air silence segments >= min_duration_s below noise_db via silencedetect."""
    filter_arg = f"silencedetect=n={noise_db:g}dB:d={min_duration_s:.12g}"
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostats", "-xerror", "-i", str(path), "-vn",
        "-map", "0:a:0", "-af", filter_arg, "-f", "null", "-",
    ]  # fmt: skip
    proc = _run(cmd) if timeout_s == _TIMEOUT_S else _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffmpeg exited {proc.returncode}").strip()[:300]}
    return _parse_silence_stderr(
        proc.stderr or "",
        min_duration_s=min_duration_s,
        duration_s=duration_s,
        start_s=start_s,
        ignore_tail_after_s=ignore_tail_after_s,
    )


def measure_audio_qa(
    path: Path,
    ffmpeg_bin: str,
    *,
    noise_db: float = SILENCE_NOISE_DB,
    min_duration_s: float = MAX_SILENCE_SEGMENT_S,
    duration_s: float | None = None,
    start_s: float = 0.0,
    ignore_tail_after_s: float | None = None,
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    """Single-pass audio QA chaining silencedetect BEFORE ebur128=peak=true."""
    filter_arg = f"silencedetect=n={noise_db:g}dB:d={min_duration_s:.12g},ebur128=peak=true"
    cmd = [
        ffmpeg_bin, "-hide_banner", "-nostats", "-xerror", "-i", str(path), "-vn",
        "-map", "0:a:0", "-af", filter_arg, "-f", "null", "-",
    ]  # fmt: skip
    proc = _run(cmd) if timeout_s == _TIMEOUT_S else _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffmpeg exited {proc.returncode}").strip()[:300]}
    text = proc.stderr or ""
    silence_res = _parse_silence_stderr(
        text,
        min_duration_s=min_duration_s,
        duration_s=duration_s,
        start_s=start_s,
        ignore_tail_after_s=ignore_tail_after_s,
    )
    loudness_res = _parse_loudness_stderr(text)
    return {**silence_res, **loudness_res}


_DEFAULT_MEASURE_LOUDNESS = measure_loudness
_DEFAULT_MEASURE_AUDIO_SILENCE = measure_audio_silence


def _coerce_bbox(raw: dict[str, Any]) -> tuple[float, float, float, float] | None:
    try:
        x = float(raw["x"])
        y = float(raw["y"])
        w = float(raw["width"])
        h = float(raw["height"])
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    return (x, y, x + w, y + h)


def _time_windows_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return True
    a_start = a.get("start_s")
    a_end = a.get("end_s")
    b_start = b.get("start_s")
    b_end = b.get("end_s")
    if a_start is None or a_end is None or b_start is None or b_end is None:
        return True
    try:
        a0, a1, b0, b1 = float(a_start), float(a_end), float(b_start), float(b_end)
    except (TypeError, ValueError):
        return True
    if not all(math.isfinite(v) for v in (a0, a1, b0, b1)) or a1 <= a0 or b1 <= b0:
        return True
    return a0 < b1 and b0 < a1


def evaluate_caption_hud_layout(
    caption_bboxes: Sequence[dict[str, Any]] | None,
    hud_bboxes: Sequence[dict[str, Any]] | None,
    *,
    safe_zone_rect: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Deterministically verify ASS/HUD safe-zone containment and 2D BBox non-overlap."""
    safe_violations: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []
    sz = _coerce_bbox(safe_zone_rect) if isinstance(safe_zone_rect, dict) else None

    cap_list = list(caption_bboxes or ())
    hud_list = list(hud_bboxes or ())

    if sz is not None:
        sx0, sy0, sx1, sy1 = sz
        for kind_name, boxes in (("caption", cap_list), ("hud", hud_list)):
            for idx, box in enumerate(boxes):
                rect = _coerce_bbox(box)
                if rect is None:
                    continue
                x0, y0, x1, y1 = rect
                if x0 < sx0 or y0 < sy0 or x1 > sx1 or y1 > sy1:
                    safe_violations.append(
                        {
                            "kind": kind_name,
                            "id": str(box.get("id") or f"{kind_name}_{idx}"),
                            "rect": [x0, y0, x1, y1],
                            "safe_zone": [sx0, sy0, sx1, sy1],
                        }
                    )

    for c_idx, c_box in enumerate(cap_list):
        c_rect = _coerce_bbox(c_box)
        if c_rect is None:
            continue
        cx0, cy0, cx1, cy1 = c_rect
        for h_idx, h_box in enumerate(hud_list):
            if not _time_windows_overlap(c_box, h_box):
                continue
            h_rect = _coerce_bbox(h_box)
            if h_rect is None:
                continue
            hx0, hy0, hx1, hy1 = h_rect
            ix = min(cx1, hx1) - max(cx0, hx0)
            iy = min(cy1, hy1) - max(cy0, hy0)
            if ix > 0.0 and iy > 0.0:
                overlaps.append(
                    {
                        "caption_id": str(c_box.get("id") or f"caption_{c_idx}"),
                        "hud_id": str(h_box.get("id") or f"hud_{h_idx}"),
                        "overlap_area_px": round(ix * iy, 2),
                    }
                )

    return {
        "safe_zone_ok": len(safe_violations) == 0,
        "safe_zone_violations": safe_violations,
        "overlap_ok": len(overlaps) == 0,
        "overlaps": overlaps,
    }


def measure_scene_pacing(
    video_path: Path,
    *,
    threshold: float = 27.0,
    duration_s: float | None = None,
    scenedetect_module: Any = None,
) -> dict[str, Any]:
    """Opt-in PySceneDetect shot-pacing audit; skips gracefully when scenedetect is absent."""
    sd = scenedetect_module
    if sd is None:
        if importlib.util.find_spec("scenedetect") is None:
            return {"skipped": True, "reason": "scenedetect_not_installed"}
        try:
            sd = importlib.import_module("scenedetect")
        except ImportError:
            return {"skipped": True, "reason": "scenedetect_not_installed"}

    try:
        detect_fn = getattr(sd, "detect", None)
        detector_cls = getattr(sd, "ContentDetector", None)
        if not callable(detect_fn) or detector_cls is None:
            return {"skipped": True, "reason": "scenedetect_api_unavailable"}
        scenes = list(detect_fn(str(video_path), detector_cls(threshold=float(threshold))))
    except Exception as exc:
        return {"error": f"scenedetect_failed:{type(exc).__name__}:{exc}"}

    spans_s: list[float] = []
    for item in scenes:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            start_tc, end_tc = item[0], item[1]
            s_val = (
                float(start_tc.get_seconds())
                if hasattr(start_tc, "get_seconds")
                else float(start_tc)
            )
            e_val = (
                float(end_tc.get_seconds())
                if hasattr(end_tc, "get_seconds")
                else float(end_tc)
            )
            if math.isfinite(s_val) and math.isfinite(e_val) and e_val > s_val:
                spans_s.append(e_val - s_val)

    total_dur = (
        float(duration_s)
        if (duration_s is not None and math.isfinite(float(duration_s)) and float(duration_s) > 0)
        else sum(spans_s)
    )
    if not spans_s:
        longest_shot = round(max(0.0, total_dur), 4)
        cut_count = 0
        scene_count = 1 if total_dur > 0 else 0
    else:
        longest_shot = round(max(spans_s), 4)
        scene_count = len(spans_s)
        cut_count = max(0, scene_count - 1)
    cpm = round((cut_count / total_dur) * 60.0, 2) if total_dur > 0 else 0.0
    return {
        "skipped": False,
        "scene_count": scene_count,
        "cut_count": cut_count,
        "longest_shot_s": longest_shot,
        "cuts_per_minute": cpm,
    }


_SIGNALSTATS_YAVG_RE = re.compile(r"lavfi\.signalstats\.YAVG=([0-9]+(?:\.[0-9]+)?)")
MIN_POSTER_LUMA: float = 24.0


def _load_audio_samples_for_stutter(
    source: Sequence[float] | bytes | bytearray | Path,
    sample_rate: int,
) -> tuple[list[float], int]:
    """Decode mono float samples + sample rate from float sequence, PCM16 bytes, or WAV path."""
    if isinstance(source, Path):
        with wave.open(str(source), "rb") as wf:
            sr = int(wf.getframerate())
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            raw = wf.readframes(wf.getnframes())
        if sampwidth != 2:
            raise ValueError(
                f"Only 16-bit PCM WAV is supported for stutter scan (got {sampwidth * 8}-bit)"
            )
        n_total = len(raw) // 2
        ints = struct.unpack(f"<{n_total}h", raw[: n_total * 2])
        if channels <= 1:
            return [v / 32768.0 for v in ints], sr
        mono: list[float] = []
        for idx in range(0, len(ints) - channels + 1, channels):
            mono.append(sum(ints[idx : idx + channels]) / (32768.0 * channels))
        return mono, sr

    if isinstance(source, (bytes, bytearray)):
        if len(source) % 2 != 0:
            raise ValueError("PCM16 byte buffer must have an even byte length")
        n_samples = len(source) // 2
        ints = struct.unpack(f"<{n_samples}h", source)
        return [v / 32768.0 for v in ints], sample_rate

    return [float(x) for x in source], sample_rate


def detect_tts_stutter_ncc(
    samples: Sequence[float] | bytes | bytearray | Path,
    *,
    sample_rate: int = 16000,
    window_ms: int = 160,
    threshold: float = 0.97,
) -> list[dict[str, Any]]:
    """Zero-model neural-TTS stutter detector (kadr/ttsqc spectral-envelope NCC).

    Computes 4 Goertzel vocal-band log-energies (220, 480, 1100, 2400 Hz) over 10 ms frames
    and correlates adjacent ``window_ms`` windows after mean-centering each band independently
    across time (preventing cross-band DC leakage false positives on stationary envelopes).
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(window_ms, bool) or window_ms < 40:
        raise ValueError("window_ms must be >= 40")
    if not math.isfinite(threshold) or not (0.0 < threshold <= 1.0):
        raise ValueError("threshold must be in (0.0, 1.0]")

    floats, eff_sr = _load_audio_samples_for_stutter(samples, sample_rate)
    if isinstance(eff_sr, bool) or eff_sr <= 0:
        raise ValueError(f"Audio sample_rate must be a positive integer (got {eff_sr!r})")
    hop = max(1, eff_sr // 100)  # 10 ms frames
    n_frames = len(floats) // hop
    win_f = max(8, window_ms // 10)
    if n_frames < 2 * win_f:
        return []

    band_freqs = (220.0, 480.0, 1100.0, 2400.0)
    nyquist = eff_sr * 0.5
    coeffs = [
        2.0 * math.cos(2.0 * math.pi * min(f, nyquist * 0.92) / float(eff_sr))
        for f in band_freqs
    ]

    spec: list[list[float]] = []
    for f_idx in range(n_frames):
        seg = floats[f_idx * hop : (f_idx + 1) * hop]
        row: list[float] = []
        for coeff in coeffs:
            s1 = 0.0
            s2 = 0.0
            for x in seg:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            power = max(1e-12, s1 * s1 + s2 * s2 - coeff * s1 * s2)
            row.append(math.log(power))
        spec.append(row)

    raw_hits: list[tuple[int, int, float]] = []
    n_bands = len(coeffs)
    for f_idx in range(0, n_frames - 2 * win_f + 1, 2):
        num = 0.0
        den_a = 0.0
        den_b = 0.0
        for b in range(n_bands):
            col_a = [spec[f_idx + k][b] for k in range(win_f)]
            col_b = [spec[f_idx + win_f + k][b] for k in range(win_f)]
            mean_a = sum(col_a) / win_f
            mean_b = sum(col_b) / win_f
            for xa, xb in zip(col_a, col_b, strict=True):
                da = xa - mean_a
                db = xb - mean_b
                num += da * db
                den_a += da * da
                den_b += db * db
        if den_a < 1.0 or den_b < 1.0:
            continue
        ncc = num / math.sqrt(den_a * den_b)
        if ncc >= threshold:
            raw_hits.append((f_idx * 10, (f_idx + 2 * win_f) * 10, round(ncc, 4)))

    # Coalesce overlapping detections into distinct stutter spans keeping max NCC score.
    merged: list[dict[str, Any]] = []
    for start_ms, end_ms, score in raw_hits:
        if merged and start_ms <= int(merged[-1]["end_ms"]):
            merged[-1]["end_ms"] = max(int(merged[-1]["end_ms"]), end_ms)
            merged[-1]["ncc"] = max(float(merged[-1]["ncc"]), score)
        else:
            merged.append({"start_ms": start_ms, "end_ms": end_ms, "ncc": score})
    return merged


def measure_plate_motion_yavg(
    video_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    """Zero-model dead-plate motion detector via FFmpeg ``tblend=all_mode=difference`` (PeakCut)."""
    cmd = [
        ffmpeg_bin,
        "-v",
        "info",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(video_path),
        "-vf",
        "scale=160:-2,tblend=all_mode=difference,signalstats,metadata=print:file=-",
        "-f",
        "null",
        "-",
    ]
    proc = _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffmpeg exited {proc.returncode}").strip()[:300]}
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    vals = [float(m.group(1)) for m in _SIGNALSTATS_YAVG_RE.finditer(combined)]
    if not vals:
        return {"mean_yavg": 0.0, "max_yavg": 0.0, "frames": 0}
    return {
        "mean_yavg": round(sum(vals) / len(vals), 4),
        "max_yavg": round(max(vals), 4),
        "frames": len(vals),
    }


def measure_poster_luma(
    video_path: Path,
    *,
    ffmpeg_bin: str = "ffmpeg",
    timestamp_s: float = 0.0,
    timeout_s: int = _TIMEOUT_S,
) -> dict[str, Any]:
    """Measure first/poster-frame luma YAVG to catch black-frame thumbnails (kinocut >= 24)."""
    safe_ts = max(0.0, float(timestamp_s)) if math.isfinite(float(timestamp_s)) else 0.0
    cmd = [
        ffmpeg_bin,
        "-v",
        "info",
        "-protocol_whitelist",
        "file,pipe",
        "-ss",
        f"{safe_ts:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        "signalstats,metadata=print:file=-",
        "-f",
        "null",
        "-",
    ]
    proc = _run(cmd, timeout_s=timeout_s)
    if proc.returncode != 0:
        return {"error": (proc.stderr or f"ffmpeg exited {proc.returncode}").strip()[:300]}
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    match = _SIGNALSTATS_YAVG_RE.search(combined)
    if match is None:
        return {"error": "signalstats_yavg_not_found"}
    return {"poster_luma": round(float(match.group(1)), 4)}


def _check(
    check_id: str, value: Any, threshold: Any, op: str, passed: bool, severity: str = "error"
) -> dict[str, Any]:
    return {
        "id": check_id,
        "value": value,
        "threshold": threshold,
        "op": op,
        "pass": bool(passed),
        "severity": severity,
    }


def run_media_qa(
    video_path: Path,
    expect: MediaExpectations,
    *,
    spec_sha256: str | None = None,
    tool_version: str = "",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    precomputed_sha256: str | None = None,
) -> dict[str, Any]:
    """Measure the rendered file and return a signed receipt (verdict PASS/FAIL/UNVERIFIED)."""
    if precomputed_sha256 is not None and (
        not isinstance(precomputed_sha256, str)
        or _SHA256_HEX_RE.fullmatch(precomputed_sha256) is None
    ):
        raise ValueError("precomputed_sha256 must be a 64-character lowercase ASCII hex digest")
    ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
    ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")
    path = Path(video_path)
    checks: list[dict[str, Any]] = []
    probe: dict[str, Any] = {}
    artifact: dict[str, Any] = {"path": str(path)}
    with contextlib.suppress(OSError, RuntimeError):
        artifact["path"] = str(path.resolve())

    file_ok = False
    try:
        if path.is_file():
            stat = path.stat()
            artifact.update(
                sha256=precomputed_sha256 if precomputed_sha256 is not None else sha256_file(path),
                bytes=stat.st_size,
                mtime_utc=datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
            )
            file_ok = stat.st_size > 0
    except OSError:
        file_ok = False

    if not file_ok:
        checks.append(_check("file_exists", False, True, "==", False))

    verdict_override: str | None = None
    if file_ok:
        if not ffmpeg_bin or not ffprobe_bin:
            verdict_override = "UNVERIFIED"
        else:
            probe = (
                probe_media(path, ffprobe_bin)
                if expect.timeout_s == _TIMEOUT_S
                else probe_media(path, ffprobe_bin, timeout_s=expect.timeout_s)
            )
            if "error" in probe:
                checks.append(_check("readable", probe["error"], "decodable", "==", False))
            else:
                file_bytes = artifact.get("bytes")
                checks.extend(
                    _measure_checks(
                        path,
                        probe,
                        expect,
                        ffmpeg_bin,
                        file_bytes=file_bytes if isinstance(file_bytes, int) else None,
                    )
                )

    errors = [c["id"] for c in checks if c["severity"] == "error" and not c["pass"]]
    warnings = [c["id"] for c in checks if c["severity"] == "warn" and not c["pass"]]
    verdict = verdict_override or ("FAIL" if errors else "PASS")
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "tool_version": tool_version,
        "created_utc": datetime.now(UTC).isoformat(),
        "spec_sha256": spec_sha256,
        "expect": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in expect.__dict__.items()
        },
        "artifact": artifact,
        "probe": probe,
        "checks": checks,
        "verdict": verdict,
        "failed_ids": errors,
        "warning_ids": warnings,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return receipt


def run_silent_plate_qa(
    plate_mp4: Path,
    *,
    width: int,
    height: int,
    fps: float,
    duration_s: float,
    spec_sha256: str | None = None,
    tool_version: str = "plate_bridge",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
    precomputed_sha256: str | None = None,
) -> dict[str, Any]:
    """Run calibrated post-normalization silent-plate QA returning a signed receipt."""
    expect = build_silent_plate_expectations(
        width=width,
        height=height,
        fps=fps,
        duration_s=duration_s,
    )
    return run_media_qa(
        plate_mp4,
        expect,
        spec_sha256=spec_sha256,
        tool_version=tool_version,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
        precomputed_sha256=precomputed_sha256,
    )


def _measure_checks(
    path: Path,
    probe: dict[str, Any],
    expect: MediaExpectations,
    ffmpeg_bin: str,
    *,
    file_bytes: int | None = None,
) -> list[dict[str, Any]]:
    checks = [
        _check(
            "dims",
            f"{probe['width']}x{probe['height']}",
            f"{expect.width}x{expect.height}",
            "==",
            (probe["width"], probe["height"]) == (expect.width, expect.height),
        ),
        _check(
            "fps",
            probe["fps"],
            expect.fps,
            "~=",
            abs(probe["fps"] - expect.fps) <= FPS_TOLERANCE,
        ),
    ]
    if expect.expected_vcodec is not None:
        checks.append(
            _check(
                "vcodec",
                probe.get("vcodec"),
                expect.expected_vcodec,
                "==",
                probe.get("vcodec") == expect.expected_vcodec,
            )
        )
    if expect.expected_pix_fmt is not None:
        checks.append(
            _check(
                "pix_fmt",
                probe.get("pix_fmt"),
                expect.expected_pix_fmt,
                "==",
                probe.get("pix_fmt") == expect.expected_pix_fmt,
            )
        )
    if expect.require_bt709:
        color_tags = {
            "color_space": probe.get("color_space"),
            "color_primaries": probe.get("color_primaries"),
            "color_transfer": probe.get("color_transfer"),
        }
        checks.append(
            _check(
                "color_bt709",
                color_tags,
                "bt709",
                "==",
                all(val == "bt709" for val in color_tags.values()),
            )
        )
    if file_bytes is not None:
        if expect.min_bytes is not None:
            checks.append(
                _check(
                    "file_size_min_bytes",
                    file_bytes,
                    expect.min_bytes,
                    ">=",
                    file_bytes >= expect.min_bytes,
                )
            )
        if expect.max_bytes is not None:
            checks.append(
                _check(
                    "file_size_max_bytes",
                    file_bytes,
                    expect.max_bytes,
                    "<=",
                    file_bytes <= expect.max_bytes,
                )
            )
    tolerance = (
        expect.duration_tolerance_s
        if expect.duration_tolerance_s is not None
        else max(DURATION_TOLERANCE_S, expect.duration_s * DURATION_TOLERANCE_RATIO)
    )
    checks.append(
        _check(
            "duration_s",
            probe["duration_s"],
            f"{expect.duration_s:.3f}±{tolerance:.2f}",
            "~=",
            probe["duration_s"] > 0 and abs(probe["duration_s"] - expect.duration_s) <= tolerance,
        )
    )
    video_dur = float(probe.get("video_duration_s") or probe["duration_s"])
    checks.append(
        _check(
            "video_duration_s",
            video_dur,
            f"{expect.duration_s:.3f}±{tolerance:.2f}",
            "~=",
            video_dur > 0 and abs(video_dur - expect.duration_s) <= tolerance,
        )
    )
    freeze_limit = (
        expect.freeze_threshold_s
        if expect.freeze_threshold_s is not None
        else WARN_FREEZE_S
    )
    video_kwargs: dict[str, Any] = {"start_s": float(probe.get("video_start_s") or 0.0)}
    if expect.freeze_threshold_s is not None:
        video_kwargs["freeze_threshold_s"] = freeze_limit
    if expect.timeout_s != _TIMEOUT_S:
        video_kwargs["timeout_s"] = expect.timeout_s
    video = measure_video(path, ffmpeg_bin, video_dur, **video_kwargs)
    if "error" in video:
        checks.append(_check("video_decode", video["error"], "decodable", "==", False))
    else:
        checks.append(
            _check(
                "black_longest_s",
                video["black_longest_s"],
                MAX_BLACK_SEGMENT_S,
                "<",
                video["black_longest_s"] < MAX_BLACK_SEGMENT_S,
            )
        )
        checks.append(
            _check(
                "black_ratio",
                video["black_ratio"],
                MAX_BLACK_RATIO,
                "<",
                video["black_ratio"] < MAX_BLACK_RATIO,
            )
        )
        checks.append(
            _check(
                "freeze_longest_s",
                video["freeze_longest_s"],
                freeze_limit,
                "<",
                video["freeze_longest_s"] < freeze_limit,
                severity="error" if expect.freeze_is_error else "warn",
            )
        )
    has_audio = bool(probe.get("has_audio")) or (probe.get("acodec") is not None)
    if expect.forbid_audio:
        audio_actual = probe.get("acodec") or ("audio_stream_present" if has_audio else None)
        checks.append(
            _check("audio_stream_forbidden", audio_actual, None, "==", not has_audio)
        )
    if expect.require_audio:
        checks.append(_check("audio_stream", has_audio, True, "==", has_audio))
    if has_audio and not expect.forbid_audio:
        if expect.expected_acodec is not None:
            checks.append(
                _check(
                    "acodec",
                    probe.get("acodec"),
                    expect.expected_acodec,
                    "==",
                    probe.get("acodec") == expect.expected_acodec,
                )
            )
        if expect.expected_sample_rate is not None:
            checks.append(
                _check(
                    "sample_rate",
                    probe.get("sample_rate"),
                    expect.expected_sample_rate,
                    "==",
                    probe.get("sample_rate") == expect.expected_sample_rate,
                )
            )
        if expect.expected_channels is not None:
            checks.append(
                _check(
                    "channels",
                    probe.get("channels"),
                    expect.expected_channels,
                    "==",
                    probe.get("channels") == expect.expected_channels,
                )
            )
        raw_audio_dur = probe.get("audio_duration_s")
        valid_audio_dur = (
            isinstance(raw_audio_dur, (int, float))
            and not isinstance(raw_audio_dur, bool)
            and math.isfinite(float(raw_audio_dur))
            and float(raw_audio_dur) > 0.0
        )
        if expect.max_av_delta_s is not None:
            if not valid_audio_dur or video_dur <= 0.0:
                checks.append(
                    _check("av_duration_delta_s", None, expect.max_av_delta_s, "<=", False)
                )
            else:
                audio_dur = float(raw_audio_dur)  # type: ignore[arg-type]
                raw_vstart = probe.get("video_start_s")
                raw_astart = probe.get("audio_start_s")
                video_start_s = (
                    float(raw_vstart)
                    if isinstance(raw_vstart, (int, float))
                    and not isinstance(raw_vstart, bool)
                    and math.isfinite(float(raw_vstart))
                    else 0.0
                )
                audio_start_s = (
                    float(raw_astart)
                    if isinstance(raw_astart, (int, float))
                    and not isinstance(raw_astart, bool)
                    and math.isfinite(float(raw_astart))
                    else 0.0
                )
                start_delta = abs(video_start_s - audio_start_s)
                dur_delta = abs(video_dur - audio_dur)
                end_delta = abs((video_start_s + video_dur) - (audio_start_s + audio_dur))
                raw_av_delta = max(start_delta, dur_delta, end_delta)
                av_ok = raw_av_delta <= expect.max_av_delta_s + 1e-9
                av_delta = round(raw_av_delta, 3)
                if not av_ok and av_delta <= expect.max_av_delta_s:
                    av_delta = round(raw_av_delta, 6)
                checks.append(
                    _check(
                        "av_duration_delta_s",
                        av_delta,
                        expect.max_av_delta_s,
                        "<=",
                        av_ok,
                    )
                )
        fused_loud: dict[str, Any] | None = None
        if expect.max_silence_s is not None:
            sil_dur = (
                float(raw_audio_dur)  # type: ignore[arg-type]
                if valid_audio_dur
                else video_dur
            )
            sil_kwargs: dict[str, Any] = {
                "min_duration_s": expect.max_silence_s,
                "duration_s": sil_dur,
                "start_s": float(probe.get("audio_start_s") or 0.0),
            }
            if expect.allowed_tail_silence_from_s is not None:
                sil_kwargs["ignore_tail_after_s"] = expect.allowed_tail_silence_from_s
            if expect.timeout_s != _TIMEOUT_S:
                sil_kwargs["timeout_s"] = expect.timeout_s
            use_fused_audio = (
                expect.target_lufs is not None
                and measure_audio_silence is _DEFAULT_MEASURE_AUDIO_SILENCE
                and measure_loudness is _DEFAULT_MEASURE_LOUDNESS
            )
            if use_fused_audio:
                audio_res = measure_audio_qa(path, ffmpeg_bin, **sil_kwargs)
                sil = audio_res
                fused_loud = audio_res
            else:
                sil = measure_audio_silence(path, ffmpeg_bin, **sil_kwargs)
            if "error" in sil:
                checks.append(
                    _check("audio_silence_decode", sil["error"], "decodable", "==", False)
                )
            else:
                sil_ok = (
                    sil["silence_count"] == 0
                    and sil["silence_longest_s"] < expect.max_silence_s
                )
                checks.append(
                    _check(
                        "silence_longest_s",
                        sil["silence_longest_s"],
                        expect.max_silence_s,
                        "<",
                        sil_ok,
                    )
                )
    else:
        fused_loud = None
    if has_audio and expect.target_lufs is not None:
        if fused_loud is not None:
            loud = fused_loud
        else:
            loud = (
                measure_loudness(path, ffmpeg_bin)
                if expect.timeout_s == _TIMEOUT_S
                else measure_loudness(path, ffmpeg_bin, timeout_s=expect.timeout_s)
            )
        if "error" in loud:
            checks.append(_check("audio_decode", loud["error"], "decodable", "==", False))
        else:
            lufs = loud["lufs_i"]
            peak = loud["true_peak_dbtp"]
            checks.append(
                _check(
                    "lufs_i",
                    lufs,
                    f"{expect.target_lufs}±{LUFS_TOLERANCE}",
                    "~=",
                    lufs is not None and abs(lufs - expect.target_lufs) <= LUFS_TOLERANCE,
                )
            )
            checks.append(
                _check(
                    "true_peak_dbtp",
                    peak,
                    MAX_TRUE_PEAK_DBTP,
                    "<=",
                    peak is not None and peak <= MAX_TRUE_PEAK_DBTP,
                )
            )
    if expect.caption_end_s is not None:
        cap_end = float(expect.caption_end_s)
        tol = max(0.0, float(expect.caption_eof_tolerance_s))
        eof_limit = round(video_dur + tol, 6)
        checks.append(
            _check(
                "caption_eof_overrun",
                round(cap_end, 6),
                eof_limit,
                "<=",
                math.isfinite(cap_end) and cap_end <= eof_limit,
            )
        )
    if expect.caption_bboxes is not None or expect.hud_bboxes is not None:
        layout = evaluate_caption_hud_layout(
            expect.caption_bboxes,
            expect.hud_bboxes,
            safe_zone_rect=expect.safe_zone_rect,
        )
        if expect.safe_zone_rect is not None:
            checks.append(
                _check(
                    "caption_hud_safe_zone",
                    len(layout["safe_zone_violations"]),
                    0,
                    "==",
                    layout["safe_zone_ok"],
                )
            )
        if expect.caption_bboxes is not None and expect.hud_bboxes is not None:
            checks.append(
                _check(
                    "caption_hud_bbox_overlap",
                    len(layout["overlaps"]),
                    0,
                    "==",
                    layout["overlap_ok"],
                )
            )
    if expect.face_bboxes is not None and expect.caption_bboxes is not None:
        from persiancraft.providers.media.reframe import check_face_caption_collision

        face_qa = check_face_caption_collision(
            expect.face_bboxes,
            expect.caption_bboxes,
            frame_height=max(1, int(expect.height)),
            min_chin_clearance_px=max(0, int(expect.min_chin_clearance_px)),
        )
        checks.append(
            _check(
                "face_caption_collision",
                len(face_qa["collisions"]),
                0,
                "==",
                face_qa["ok"],
            )
        )
    if expect.check_scene_pacing:
        pacing = measure_scene_pacing(path, duration_s=video_dur)
        if pacing.get("skipped"):
            checks.append(
                _check(
                    "scene_pacing",
                    f"skipped:{pacing.get('reason', 'unavailable')}",
                    "optional",
                    "==",
                    True,
                    severity="warn",
                )
            )
        elif "error" in pacing:
            checks.append(
                _check("scene_pacing", pacing["error"], "measurable", "==", False, severity="warn")
            )
        else:
            longest_s = float(pacing["longest_shot_s"])
            checks.append(
                _check(
                    "scene_pacing_max_shot_s",
                    longest_s,
                    float(expect.max_static_shot_s),
                    "<=",
                    longest_s <= float(expect.max_static_shot_s),
                )
            )
            if expect.min_cuts_per_minute is not None:
                cpm = float(pacing["cuts_per_minute"])
                checks.append(
                    _check(
                        "scene_pacing_min_cpm",
                        cpm,
                        float(expect.min_cuts_per_minute),
                        ">=",
                        cpm >= float(expect.min_cuts_per_minute),
                    )
                )
    if expect.min_motion_yavg is not None:
        motion = measure_plate_motion_yavg(
            path, ffmpeg_bin=ffmpeg_bin, timeout_s=expect.timeout_s
        )
        if "error" in motion:
            checks.append(
                _check("plate_motion_yavg", motion["error"], "measurable", "==", False)
            )
        else:
            mean_yavg = float(motion["mean_yavg"])
            checks.append(
                _check(
                    "plate_motion_yavg",
                    mean_yavg,
                    float(expect.min_motion_yavg),
                    ">=",
                    mean_yavg >= float(expect.min_motion_yavg),
                )
            )
    if expect.min_poster_luma is not None:
        poster = measure_poster_luma(
            path, ffmpeg_bin=ffmpeg_bin, timeout_s=expect.timeout_s
        )
        if "error" in poster:
            checks.append(
                _check("poster_luma", poster["error"], "measurable", "==", False)
            )
        else:
            luma_val = float(poster["poster_luma"])
            checks.append(
                _check(
                    "poster_luma",
                    luma_val,
                    float(expect.min_poster_luma),
                    ">=",
                    luma_val >= float(expect.min_poster_luma),
                )
            )
    if expect.check_tts_stutter and expect.tts_stutter_audio_path is not None:
        try:
            stutter_hits = detect_tts_stutter_ncc(Path(expect.tts_stutter_audio_path))
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            checks.append(
                _check("tts_stutter_hits", str(exc)[:200], "measurable", "==", False)
            )
        else:
            checks.append(
                _check(
                    "tts_stutter_hits",
                    len(stutter_hits),
                    0,
                    "==",
                    len(stutter_hits) == 0,
                )
            )
    return checks


def rebind_receipt_artifact(receipt: dict[str, Any], final_artifact: Path) -> dict[str, Any]:
    """Re-point a staged QA receipt to its published `final_artifact` path and refresh hash."""
    updated = dict(receipt)
    art = dict(updated.get("artifact") or {})
    art["path"] = str(Path(final_artifact).resolve())
    updated["artifact"] = art
    updated["receipt_sha256"] = _canonical_sha256(updated)
    return updated


def write_receipt(receipt: dict[str, Any], receipt_path: Path) -> Path:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    try:
        tmp.write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        tmp.replace(receipt_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return receipt_path


def verify_receipt(
    receipt_path: Path,
    *,
    expected_artifact: Path | None = None,
    allowed_artifact_roots: Sequence[Path] | None = None,
) -> tuple[bool, list[str]]:
    """Re-check a receipt: verdict==PASS, its canonical hash, and matching artifact on disk.

    ALWAYS re-hashes the open ``O_NOFOLLOW`` artifact descriptor from disk unconditionally so
    same-size/mtime-restored in-place tampering cannot bypass verification.
    """
    problems: list[str] = []
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    rfd = -1
    try:
        raw_receipt_path = os.fspath(Path(receipt_path))
        if "\x00" in raw_receipt_path:
            return False, ["unreadable receipt: path contains embedded NUL byte"]
        rfd = os.open(raw_receipt_path, open_flags)
        rstat = os.fstat(rfd)
        if not stat_mod.S_ISREG(rstat.st_mode):
            return False, ["unreadable receipt: path is not a regular file"]
        if rstat.st_size > MAX_RECEIPT_BYTES:
            return False, [
                f"unreadable receipt: exceeds {MAX_RECEIPT_BYTES} byte limit "
                f"({rstat.st_size} bytes)"
            ]
        chunks: list[bytes] = []
        total_read = 0
        max_read = MAX_RECEIPT_BYTES + 1
        while total_read < max_read:
            chunk = os.read(rfd, min(65_536, max_read - total_read))
            if not chunk:
                break
            chunks.append(chunk)
            total_read += len(chunk)
        if total_read > MAX_RECEIPT_BYTES:
            return False, [f"unreadable receipt: exceeds {MAX_RECEIPT_BYTES} byte limit"]
        raw_bytes = b"".join(chunks)
        receipt = json.loads(raw_bytes.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, [f"unreadable receipt: {exc}"]
    finally:
        if rfd >= 0:
            with contextlib.suppress(OSError):
                os.close(rfd)
    if not isinstance(receipt, dict):
        return False, ["receipt JSON must be an object"]
    if receipt.get("schema") != RECEIPT_SCHEMA:
        problems.append("unknown receipt schema")
    verdict = receipt.get("verdict")
    if verdict != "PASS":
        problems.append(f"receipt verdict is not PASS (got {verdict!r})")
    try:
        expected_receipt_sha = _canonical_sha256(receipt)
    except (TypeError, ValueError) as exc:
        problems.append(f"invalid receipt payload: {exc}")
        if allowed_artifact_roots is not None:
            return False, problems
    else:
        recorded_receipt_sha = receipt.get("receipt_sha256")
        if (
            not isinstance(recorded_receipt_sha, str)
            or _SHA256_HEX_RE.fullmatch(recorded_receipt_sha) is None
            or not hmac.compare_digest(recorded_receipt_sha, expected_receipt_sha)
        ):
            problems.append("receipt_sha256 mismatch (receipt was edited)")
            if allowed_artifact_roots is not None:
                return False, problems
    artifact = receipt.get("artifact")
    if not isinstance(artifact, dict):
        problems.append("invalid artifact block")
        return False, problems
    raw_artifact_path = artifact.get("path")
    if not isinstance(raw_artifact_path, str) or not raw_artifact_path.strip():
        problems.append("missing artifact path")
        return False, problems
    if "\x00" in raw_artifact_path:
        problems.append("invalid artifact path: contains embedded NUL byte")
        return False, problems
    artifact_path = Path(raw_artifact_path)
    if not artifact_path.is_absolute():
        problems.append("artifact path must be absolute")
        if allowed_artifact_roots is not None:
            return False, problems
    afd = -1
    try:
        resolved_artifact = artifact_path.resolve()
        canonical_roots: tuple[Path, ...] | None = (
            tuple(Path(r).resolve() for r in allowed_artifact_roots)
            if allowed_artifact_roots is not None
            else None
        )
        if canonical_roots is not None and not any(
            resolved_artifact.is_relative_to(root) for root in canonical_roots
        ):
            problems.append("artifact path resides outside allowed studio roots")
            return False, problems
        if expected_artifact is not None:
            if "\x00" in os.fspath(Path(expected_artifact)):
                problems.append("invalid expected artifact path: contains embedded NUL byte")
                return False, problems
            if resolved_artifact != expected_artifact.resolve():
                problems.append("artifact path does not match expected artifact")
        try:
            afd = os.open(os.fspath(artifact_path), open_flags)
        except FileNotFoundError:
            problems.append("artifact missing")
            return not problems, problems
        if canonical_roots is not None:
            proc_fd = Path(f"/proc/self/fd/{afd}")
            if proc_fd.exists():
                bound_path = proc_fd.resolve()
                if not any(bound_path.is_relative_to(root) for root in canonical_roots):
                    problems.append("artifact path resides outside allowed studio roots")
                    return False, problems
        stat = os.fstat(afd)
        if not stat_mod.S_ISREG(stat.st_mode):
            problems.append("artifact is not a regular file")
            return not problems, problems
        actual_sha = _sha256_fd(afd)
    except (OSError, RuntimeError, ValueError) as exc:
        problems.append(f"unreadable artifact: {exc}")
        return not problems, problems
    finally:
        if afd >= 0:
            with contextlib.suppress(OSError):
                os.close(afd)
    expected_bytes = artifact.get("bytes")
    if (
        isinstance(expected_bytes, bool)
        or not isinstance(expected_bytes, int)
        or stat.st_size != expected_bytes
    ):
        problems.append("artifact size mismatch (file changed after QA)")
    created_raw = receipt.get("created_utc")
    if not isinstance(created_raw, str):
        problems.append("invalid created_utc timestamp")
    else:
        try:
            created_dt = datetime.fromisoformat(created_raw)
            if created_dt.tzinfo is None:
                created_dt = created_dt.replace(tzinfo=UTC)
        except ValueError:
            problems.append("invalid created_utc timestamp")
        else:
            actual_mtime = datetime.fromtimestamp(stat.st_mtime, UTC)
            if actual_mtime - created_dt > timedelta(seconds=1):
                problems.append("artifact modified after QA receipt (mtime_utc > created_utc)")
    recorded_artifact_sha = artifact.get("sha256")
    if (
        not isinstance(recorded_artifact_sha, str)
        or _SHA256_HEX_RE.fullmatch(recorded_artifact_sha) is None
        or not hmac.compare_digest(recorded_artifact_sha, actual_sha)
    ):
        problems.append("artifact sha256 mismatch (file changed after QA)")
    return not problems, problems
