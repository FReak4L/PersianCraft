"""ReelRemixer: adaptive viral-Reel DNA deconstruction & original PersianCraft synthesis."""

from __future__ import annotations

import json
import math
import re
import shutil
import stat
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    PluginKind,
    PluginManifest,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.persian import normalize_persian
from persiancraft.core.security import reject_line_break_spoofing
from persiancraft.core.settings import Settings
from persiancraft.core.themes import (
    DEFAULT_STYLE_PACK_ID,
    ScdetProbeResult,
    probe_adaptive_scdet_cuts,
)
from persiancraft.providers.audio.master import MASTERING_PROFILES
from persiancraft.providers.native_accel import compute_rms_envelope, resolve_native_binary
from persiancraft.providers.render.ffmpeg_spec import (
    HARDENED_FFMPEG_GLOBAL_ARGS,
    detect_video_container,
    hardened_video_input_args,
)

_PAN_GRID_W = 32
_PAN_GRID_H = 18
_PAN_FPS = 2
_PAN_FRAME_BYTES = _PAN_GRID_W * _PAN_GRID_H
_PAN_MAX_SHIFT = 8
_MAX_ANALYSIS_SECONDS = 180
_AUDIO_SAMPLE_RATE = 8000
_AUDIO_WINDOW_MS = 100
_VIDEO_DIMS_RE = re.compile(r"Video:.*?,\s*(\d{2,4})x(\d{2,4})(?:\s|\[|,|$)")

_FALLBACK_HOOK_IDS: tuple[str, ...] = (
    "H01",
    "H02",
    "H03",
    "H04",
    "H05",
    "H06",
    "H07",
    "H08",
    "H09",
    "H10",
    "H11",
    "H12",
)
_FALLBACK_BODY_IDS: tuple[str, ...] = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08")
_FALLBACK_ENDING_IDS: tuple[str, ...] = ("E01", "E02", "E03", "E04", "E05", "E06")

_SETUP_CAMERA_CYCLE: tuple[str, ...] = ("ms", "dolly_push", "cu")
_SETUP_COPY_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "نکته کلیدی اول",
        "اولین نکته مهم درباره {topic} همین جزئیات پنهان است.",
    ),
    (
        "اشتباه رایج چیست؟",
        "بیشتر افراد در برخورد با {topic} همین‌جا خطا می‌کنند.",
    ),
    (
        "لایه بعدی ماجرا",
        "حالا سازوکار واقعی {topic} را دقیق‌تر ببینیم.",
    ),
    (
        "تفاوت اصلی اینجاست",
        "تفاوت نتیجه حرفه‌ای در {topic} از همین تغییر شروع می‌شود.",
    ),
)
_MAX_SYNTHESIZED_BEATS = 14


def _truncate_persian_words(text: str, max_chars: int) -> str:
    """Trim Persian text cleanly on word boundaries without splitting ZWNJ or words."""
    clean = normalize_persian(text).strip()
    if len(clean) <= max_chars:
        return clean
    parts = clean.split()
    acc = ""
    for word in parts:
        cand = f"{acc} {word}".strip() if acc else word
        if len(cand) > max_chars:
            break
        acc = cand
    return acc or clean[:max_chars].rstrip("\u200c ")


def _merge_grouped_beats(
    left: tuple[ReelCutBeat, list[int]],
    right: tuple[ReelCutBeat, list[int]],
) -> tuple[ReelCutBeat, list[int]]:
    """Merge two adjacent grouped beats with weighted pan/audio averages."""
    b1, cuts1 = left
    b2, cuts2 = right
    w1 = max(1, len(cuts1))
    w2 = max(1, len(cuts2))
    total_w = w1 + w2
    if b1.act == b2.act:
        act = b1.act
    elif "climax" in (b1.act, b2.act):
        act = "climax"
    elif "payoff" in (b1.act, b2.act):
        act = "payoff"
    else:
        act = b1.act
    merged = ReelCutBeat(
        index=b1.index,
        start_ms=b1.start_ms,
        end_ms=b2.end_ms,
        duration_ms=max(1, b2.end_ms - b1.start_ms),
        act=act,
        pan_velocity=round((b1.pan_velocity * w1 + b2.pan_velocity * w2) / total_w, 4),
        audio_energy=round((b1.audio_energy * w1 + b2.audio_energy * w2) / total_w, 4),
        pattern_interrupt=b1.pattern_interrupt or b2.pattern_interrupt,
    )
    return merged, [*cuts1, *cuts2]


def _coalesce_story_beats(
    cut_beats: list[ReelCutBeat],
    *,
    max_beats: int = _MAX_SYNTHESIZED_BEATS,
) -> list[tuple[ReelCutBeat, list[int]]]:
    """Coalesce dense pan cuts (> max_beats) in two passes until len(grouped) <= max_beats."""
    if max_beats < 1:
        raise ValueError(f"max_beats must be >= 1, got {max_beats}")
    if len(cut_beats) <= max_beats:
        return [(b, [b.start_ms]) for b in cut_beats]

    # Pass 1: preserve readable <=3.4s cadence groups across adjacent same-act beats.
    grouped: list[tuple[ReelCutBeat, list[int]]] = []
    idx = 0
    total = len(cut_beats)
    while idx < total:
        first = cut_beats[idx]
        if idx == 0:
            grouped.append((first, [first.start_ms]))
            idx += 1
            continue
        sub_cuts = [first.start_ms]
        end_ms = first.end_ms
        pan_sum = first.pan_velocity
        audio_sum = first.audio_energy
        interrupt = first.pattern_interrupt
        count = 1
        while (
            idx + 1 < total
            and cut_beats[idx + 1].act == first.act
            and (end_ms - first.start_ms) < 3400
            and (len(grouped) + (total - idx - 1)) >= max_beats
        ):
            nxt = cut_beats[idx + 1]
            sub_cuts.append(nxt.start_ms)
            end_ms = nxt.end_ms
            pan_sum += nxt.pan_velocity
            audio_sum += nxt.audio_energy
            interrupt = interrupt or nxt.pattern_interrupt
            count += 1
            idx += 1
        merged = ReelCutBeat(
            index=len(grouped),
            start_ms=first.start_ms,
            end_ms=end_ms,
            duration_ms=max(1, end_ms - first.start_ms),
            act=first.act,
            pan_velocity=round(pan_sum / count, 4),
            audio_energy=round(audio_sum / count, 4),
            pattern_interrupt=interrupt,
        )
        grouped.append((merged, sub_cuts))
        idx += 1

    # Pass 2: relax the 3400ms ceiling when long/dense videos still exceed max_beats.
    while len(grouped) > max_beats:
        same_act_pairs = [
            i
            for i in range(1, len(grouped) - 1)
            if grouped[i][0].act == grouped[i + 1][0].act
        ]
        if same_act_pairs:
            merge_idx = min(
                same_act_pairs,
                key=lambda i: grouped[i + 1][0].end_ms - grouped[i][0].start_ms,
            )
        elif len(grouped) > 2:
            merge_idx = min(
                range(1, len(grouped) - 1),
                key=lambda i: grouped[i + 1][0].end_ms - grouped[i][0].start_ms,
            )
        else:
            merge_idx = 0
        grouped[merge_idx : merge_idx + 2] = [
            _merge_grouped_beats(grouped[merge_idx], grouped[merge_idx + 1])
        ]

    return [
        (beat.model_copy(update={"index": new_idx}), cuts)
        for new_idx, (beat, cuts) in enumerate(grouped)
    ]

ReelAct = Literal["hook", "setup", "climax", "payoff"]


class ReelCutBeat(BaseModel):
    """Single structural pacing beat extracted from a reference short without copying media."""

    index: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    duration_ms: int = Field(gt=0)
    act: ReelAct
    pan_velocity: float = Field(default=0.0, ge=0.0)
    audio_energy: float = Field(default=0.0, ge=0.0, le=1.0)
    pattern_interrupt: bool = False


class AudioEnergyProfile(BaseModel):
    """Summary RMS energy DNA extracted from reference audio without copying waveforms."""

    mean_rms: float = Field(ge=0.0, le=1.0)
    peak_rms: float = Field(ge=0.0, le=1.0)
    silence_ratio: float = Field(ge=0.0, le=1.0)
    energy_peaks_ms: list[int] = Field(default_factory=list)
    window_ms: int = Field(default=_AUDIO_WINDOW_MS, gt=0)


class SemanticBlueprintV1(BaseModel):
    """Zero-media-copy structural blueprint distilled from a viral reference Reel."""

    schema_version: Literal["1.0"] = "1.0"
    source_duration_ms: int = Field(gt=0)
    aspect_ratio: str = "9:16"
    scdet_threshold_used: float
    scdet_fallback_triggered: bool
    median_shot_ms: int = Field(gt=0)
    hook_archetype_id: str
    body_structure_id: str
    ending_structure_id: str
    audio_profile: AudioEnergyProfile
    beats: list[ReelCutBeat] = Field(min_length=1)
    source_media_copied: Literal[False] = False


class RemixOptions(BaseModel):
    """Unified Deep Module configuration for ReelRemixer deconstruction and synthesis."""

    project_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    style_pack_id: str = DEFAULT_STYLE_PACK_ID
    rig_mode: Literal["stickman", "stickman_3d"] = "stickman"
    include_3d_climax: bool = True
    audio_profile: Literal["reels_shorts_competitive", "studio_documentary"] = (
        "reels_shorts_competitive"
    )
    adaptive_scdet_min: float = Field(default=6.0, gt=0.0, le=100.0)
    adaptive_scdet_max: float = Field(default=30.0, gt=0.0, le=100.0)

    @model_validator(mode="after")
    def _validate_scdet_bounds(self) -> RemixOptions:
        if not (
            math.isfinite(self.adaptive_scdet_min)
            and math.isfinite(self.adaptive_scdet_max)
        ):
            raise ValueError("adaptive_scdet_min and adaptive_scdet_max must be finite")
        if self.adaptive_scdet_min > self.adaptive_scdet_max:
            raise ValueError(
                "adaptive_scdet_min must be <= adaptive_scdet_max "
                f"({self.adaptive_scdet_min} > {self.adaptive_scdet_max})"
            )
        return self


def _resolve_remix_options(
    options: RemixOptions | None,
    *,
    project_id: str | None,
    title: str | None,
    topic: str | None,
    style_pack_id: str,
    rig_mode: Literal["stickman", "stickman_3d"],
    include_3d_climax: bool,
    audio_profile: Literal["reels_shorts_competitive", "studio_documentary"],
    adaptive_scdet_min: float = 6.0,
    adaptive_scdet_max: float = 30.0,
) -> RemixOptions:
    if options is not None:
        return options
    if project_id is None or title is None or topic is None:
        raise ValueError("Either options or (project_id, title, topic) must be provided")
    return RemixOptions(
        project_id=project_id,
        title=title,
        topic=topic,
        style_pack_id=style_pack_id,
        rig_mode=rig_mode,
        include_3d_climax=include_3d_climax,
        audio_profile=audio_profile,
        adaptive_scdet_min=adaptive_scdet_min,
        adaptive_scdet_max=adaptive_scdet_max,
    )


def _resolve_adaptive_scdet_thresholds(
    adaptive_scdet_min: float,
    adaptive_scdet_max: float,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    """Build deterministic initial + low/high scdet thresholds clamped to [min, max]."""
    low_bound = float(adaptive_scdet_min)
    high_bound = float(adaptive_scdet_max)
    if (
        isinstance(adaptive_scdet_min, bool)
        or isinstance(adaptive_scdet_max, bool)
        or not math.isfinite(low_bound)
        or not math.isfinite(high_bound)
        or low_bound <= 0.0
        or high_bound > 100.0
        or low_bound > high_bound
    ):
        raise ValueError(
            "Invalid adaptive scdet bounds: "
            f"min={adaptive_scdet_min!r}, max={adaptive_scdet_max!r}"
        )

    initial_threshold = min(max(14.0, low_bound), high_bound)

    low_list = [t for t in (9.0, 6.0) if low_bound <= t < initial_threshold]
    if low_bound < initial_threshold and low_bound not in low_list:
        low_list.append(low_bound)
    low_thresholds = tuple(sorted(set(low_list), reverse=True))

    high_list = [t for t in (22.0, 30.0) if initial_threshold < t <= high_bound]
    if high_bound > initial_threshold and high_bound not in high_list:
        high_list.append(high_bound)
    high_thresholds = tuple(sorted(set(high_list)))

    return initial_threshold, low_thresholds, high_thresholds


def _validate_regular_no_symlink(path: Path) -> Path:
    """Reject leaf symlinks and non-regular files (FIFOs, sockets, devices, dirs) safely."""
    raw_path = Path(path)
    try:
        lst = raw_path.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"Reference video not found: {raw_path}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError(f"Symlink reference video is not allowed: {raw_path}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Reference video must be a regular file: {raw_path}")
    resolved = raw_path.resolve()
    try:
        st = resolved.stat()
    except OSError as exc:
        raise FileNotFoundError(f"Reference video not found: {resolved}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Reference video must be a regular file: {resolved}")
    return resolved


def _validate_reference_video_path(video_path: Path) -> Path:
    resolved = _validate_regular_no_symlink(video_path)
    if detect_video_container(resolved) is None:
        raise ValueError(f"Unsupported or invalid reference video magic header: {resolved}")
    return resolved


def _infer_aspect_ratio_from_stderr(stderr_text: str) -> str:
    match = _VIDEO_DIMS_RE.search(stderr_text)
    if match is None:
        return "9:16"
    width = int(match.group(1))
    height = int(match.group(2))
    if width <= 0 or height <= 0:
        return "9:16"
    ratio = width / height
    if ratio < 0.7:
        return "9:16"
    if ratio < 0.9:
        return "4:5"
    if ratio <= 1.15:
        return "1:1"
    return "16:9"


def _compute_pan_velocities(raw_gray: bytes) -> list[tuple[int, float]]:
    n_frames = len(raw_gray) // _PAN_FRAME_BYTES
    if n_frames < 2:
        return []

    projections: list[list[float]] = []
    norms: list[float] = []
    mv = memoryview(raw_gray)
    for f_idx in range(n_frames):
        base = f_idx * _PAN_FRAME_BYTES
        cols = [0.0] * _PAN_GRID_W
        for y in range(_PAN_GRID_H):
            row_off = base + y * _PAN_GRID_W
            for x in range(_PAN_GRID_W):
                cols[x] += mv[row_off + x]
        mean_val = sum(cols) / (_PAN_GRID_W * _PAN_GRID_H)
        centered = [(c / _PAN_GRID_H) - mean_val for c in cols]
        norm = math.sqrt(sum(v * v for v in centered))
        projections.append(centered)
        norms.append(norm)

    frame_step_ms = 1000 // _PAN_FPS
    samples: list[tuple[int, float]] = []
    for f_idx in range(1, n_frames):
        n0 = norms[f_idx - 1]
        n1 = norms[f_idx]
        if n0 < 1e-4 or n1 < 1e-4:
            samples.append((f_idx * frame_step_ms, 0.0))
            continue
        p0 = projections[f_idx - 1]
        p1 = projections[f_idx]
        best_corr = -1.0
        best_dx = 0
        denom = n0 * n1
        for dx in range(-_PAN_MAX_SHIFT, _PAN_MAX_SHIFT + 1):
            x_start = max(0, -dx)
            x_end = min(_PAN_GRID_W, _PAN_GRID_W - dx)
            dot = sum(p0[x] * p1[x + dx] for x in range(x_start, x_end))
            corr = dot / denom
            if corr > best_corr:
                best_corr = corr
                best_dx = dx
        velocity = 0.0 if best_corr < 0.2 else (abs(best_dx) / _PAN_GRID_W) * _PAN_FPS
        samples.append((f_idx * frame_step_ms, round(velocity, 4)))
    return samples


def _probe_motion_pan_scores(
    resolved_video: Path,
    ffmpeg_bin: str,
) -> tuple[list[tuple[int, float]], str]:
    """Sample 32x18 gray frames at 2fps to estimate horizontal pan velocity per timestamp."""
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(resolved_video),
        "-t",
        str(_MAX_ANALYSIS_SECONDS),
        "-i",
        str(resolved_video),
        "-an",
        "-vf",
        f"fps={_PAN_FPS},scale={_PAN_GRID_W}:{_PAN_GRID_H}:flags=area",
        "-frames:v",
        str(_MAX_ANALYSIS_SECONDS * _PAN_FPS),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "pipe:1",
    ]
    try:
        res = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return [], "9:16"

    stderr_text = (res.stderr or b"").decode("utf-8", errors="replace")
    aspect_ratio = _infer_aspect_ratio_from_stderr(stderr_text)
    if res.returncode != 0 or not res.stdout:
        return [], aspect_ratio
    return _compute_pan_velocities(res.stdout), aspect_ratio


def _probe_audio_energy_profile(
    resolved_video: Path,
    ffmpeg_bin: str,
) -> tuple[AudioEnergyProfile, list[float]]:
    """Extract 8kHz mono PCM16 pipe and analyze RMS energy DNA via native_accel."""
    silent = AudioEnergyProfile(
        mean_rms=0.0,
        peak_rms=0.0,
        silence_ratio=1.0,
        energy_peaks_ms=[],
        window_ms=_AUDIO_WINDOW_MS,
    )
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(resolved_video),
        "-t",
        str(_MAX_ANALYSIS_SECONDS),
        "-i",
        str(resolved_video),
        "-vn",
        "-t",
        str(_MAX_ANALYSIS_SECONDS),
        "-ac",
        "1",
        "-ar",
        str(_AUDIO_SAMPLE_RATE),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        res = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return silent, []

    if res.returncode != 0 or not res.stdout:
        return silent, []

    env = compute_rms_envelope(
        res.stdout,
        sample_rate=_AUDIO_SAMPLE_RATE,
        window_ms=_AUDIO_WINDOW_MS,
    )
    profile = AudioEnergyProfile(
        mean_rms=float(env.get("mean_rms", 0.0)),
        peak_rms=float(env.get("peak_rms", 0.0)),
        silence_ratio=float(env.get("silence_ratio", 1.0)),
        energy_peaks_ms=[int(p) for p in env.get("energy_peaks_ms", [])],
        window_ms=int(env.get("window_ms", _AUDIO_WINDOW_MS)),
    )
    window_rms = [float(v) for v in env.get("window_rms", [])]
    return profile, window_rms


def _load_playbook_catalog(config_dir: Path | None) -> dict[str, tuple[str, ...]]:
    resolved_cfg = Path(config_dir) if config_dir is not None else Settings().resolved_config_dir()
    playbook_path = resolved_cfg / "shorts_playbook.json"
    if playbook_path.is_file():
        try:
            raw = json.loads(playbook_path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping):
                hooks = tuple(
                    str(item["id"])
                    for item in raw.get("hooks", [])
                    if isinstance(item, Mapping) and item.get("id")
                )
                bodies = tuple(
                    str(item["id"])
                    for item in raw.get("body_structures", [])
                    if isinstance(item, Mapping) and item.get("id")
                )
                endings = tuple(
                    str(item["id"])
                    for item in raw.get("endings", [])
                    if isinstance(item, Mapping) and item.get("id")
                )
                if hooks and bodies and endings:
                    return {"hooks": hooks, "bodies": bodies, "endings": endings}
        except (OSError, ValueError):
            pass
    return {
        "hooks": _FALLBACK_HOOK_IDS,
        "bodies": _FALLBACK_BODY_IDS,
        "endings": _FALLBACK_ENDING_IDS,
    }


def _pick_catalog_id(candidate: str, allowed: tuple[str, ...]) -> str:
    return candidate if candidate in allowed else allowed[0]


def _build_cut_windows(
    scdet: ScdetProbeResult,
) -> tuple[int, list[tuple[int, int]]]:
    max_duration_ms = _MAX_ANALYSIS_SECONDS * 1000
    if scdet.total_duration_s is not None and scdet.total_duration_s > 0.0:
        source_duration_ms = max(1200, int(round(scdet.total_duration_s * 1000.0)))
    elif scdet.cut_times_s:
        est_s = scdet.cut_times_s[-1] + (scdet.median_shot_ms / 1000.0)
        source_duration_ms = max(1200, int(round(est_s * 1000.0)))
    else:
        source_duration_ms = max(3000, scdet.median_shot_ms)
    source_duration_ms = min(source_duration_ms, max_duration_ms)

    raw_cuts_ms = [
        int(round(t * 1000.0))
        for t in scdet.cut_times_s
        if 400 <= int(round(t * 1000.0)) <= source_duration_ms - 400
    ]
    boundaries = sorted({0, *raw_cuts_ms, source_duration_ms})

    merged: list[tuple[int, int]] = []
    for start_ms, end_ms in zip(boundaries, boundaries[1:], strict=False):
        if end_ms - start_ms < 400 and merged:
            prev_s, _ = merged[-1]
            merged[-1] = (prev_s, end_ms)
        elif end_ms > start_ms:
            merged.append((start_ms, end_ms))
    if not merged:
        merged = [(0, source_duration_ms)]

    # Split overly long shots so hook stays <= 3000ms and every beat honors 2.2-4.0s cadence.
    windows: list[tuple[int, int]] = []
    for idx, (start_ms, end_ms) in enumerate(merged):
        dur = end_ms - start_ms
        max_len = 3000 if idx == 0 and start_ms == 0 else 4000
        if dur <= max_len:
            windows.append((start_ms, end_ms))
            continue
        if idx == 0 and start_ms == 0:
            hook_end = min(end_ms - 400, 2600) if dur >= 3400 else min(end_ms, 3000)
            if hook_end > start_ms:
                windows.append((start_ms, hook_end))
                start_ms = hook_end
                dur = end_ms - start_ms
        if dur <= 0:
            continue
        parts = max(1, math.ceil(dur / 3000.0))
        step = dur / parts
        for p_idx in range(parts):
            seg_s = start_ms + int(round(p_idx * step))
            seg_e = end_ms if p_idx == parts - 1 else start_ms + int(round((p_idx + 1) * step))
            if seg_e > seg_s:
                windows.append((seg_s, seg_e))

    return source_duration_ms, windows


def _assign_cinematic_acts(
    windows: list[tuple[int, int]],
    source_duration_ms: int,
) -> list[ReelAct]:
    n = len(windows)
    if n == 1:
        return ["hook"]
    if n == 2:
        return ["hook", "payoff"]
    if n == 3:
        return ["hook", "climax", "payoff"]

    payoff_cutoff = int(round(source_duration_ms * 0.85))
    acts: list[ReelAct] = []
    for idx, (start_ms, end_ms) in enumerate(windows):
        if idx == 0:
            acts.append("hook")
            continue
        if idx == n - 1 or start_ms >= payoff_cutoff:
            acts.append("payoff")
            continue
        midpoint_pct = ((start_ms + end_ms) * 0.5) / source_duration_ms
        if 0.45 <= midpoint_pct <= 0.55:
            acts.append("climax")
        elif end_ms <= 3000 and idx == 1 and n >= 6:
            acts.append("hook")
        else:
            acts.append("setup")

    if "climax" not in acts:
        mid_candidates = [i for i in range(1, n - 1) if acts[i] == "setup"]
        if mid_candidates:
            best_idx = min(
                mid_candidates,
                key=lambda i: abs(
                    (((windows[i][0] + windows[i][1]) * 0.5) / source_duration_ms) - 0.5
                ),
            )
            acts[best_idx] = "climax"

    if "setup" not in acts and n >= 4:
        for idx in range(1, n - 1):
            if acts[idx] != "climax":
                acts[idx] = "setup"
                break

    return acts


def _window_mean_pan(
    pan_samples: list[tuple[int, float]],
    start_ms: int,
    end_ms: int,
) -> float:
    vals = [vel for t_ms, vel in pan_samples if start_ms <= t_ms <= end_ms]
    if not vals:
        return 0.0
    return round(sum(vals) / len(vals), 4)


def _window_mean_audio(
    window_rms: list[float],
    window_ms: int,
    start_ms: int,
    end_ms: int,
) -> float:
    if not window_rms or window_ms <= 0:
        return 0.0
    i0 = max(0, start_ms // window_ms)
    i1 = min(len(window_rms), max(i0 + 1, math.ceil(end_ms / window_ms)))
    slice_vals = window_rms[i0:i1]
    if not slice_vals:
        return 0.0
    return round(min(1.0, max(0.0, sum(slice_vals) / len(slice_vals))), 4)


def deconstruct_reference_reel(
    video_path: Path,
    *,
    ffmpeg_bin: str | None = None,
    config_dir: Path | None = None,
    adaptive_scdet_min: float = 6.0,
    adaptive_scdet_max: float = 30.0,
) -> SemanticBlueprintV1:
    """Deconstruct a reference Reel into a zero-media-copy SemanticBlueprintV1."""
    resolved_video = _validate_reference_video_path(video_path)
    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise FileNotFoundError("ffmpeg executable is required for deconstruct_reference_reel")

    init_threshold, low_thresholds, high_thresholds = _resolve_adaptive_scdet_thresholds(
        adaptive_scdet_min,
        adaptive_scdet_max,
    )

    scdet = probe_adaptive_scdet_cuts(
        resolved_video,
        resolved_ffmpeg,
        initial_threshold=init_threshold,
        fallback_low_thresholds=low_thresholds,
        fallback_high_thresholds=high_thresholds,
    )
    pan_samples, aspect_ratio = _probe_motion_pan_scores(resolved_video, resolved_ffmpeg)
    audio_profile, window_rms = _probe_audio_energy_profile(resolved_video, resolved_ffmpeg)

    source_duration_ms, windows = _build_cut_windows(scdet)
    acts = _assign_cinematic_acts(windows, source_duration_ms)

    beats: list[ReelCutBeat] = []
    ms_since_interrupt = 0
    peaks_set = audio_profile.energy_peaks_ms
    for idx, ((start_ms, end_ms), act) in enumerate(zip(windows, acts, strict=True)):
        duration_ms = end_ms - start_ms
        pan_vel = _window_mean_pan(pan_samples, start_ms, end_ms)
        audio_en = _window_mean_audio(window_rms, audio_profile.window_ms, start_ms, end_ms)
        has_audio_peak = any(start_ms <= p < end_ms for p in peaks_set)
        is_interrupt = (
            idx == 0
            or act == "climax"
            or ms_since_interrupt >= 2200
            or pan_vel >= 0.25
            or has_audio_peak
        )
        ms_since_interrupt = 0 if is_interrupt else ms_since_interrupt + duration_ms
        beats.append(
            ReelCutBeat(
                index=idx,
                start_ms=start_ms,
                end_ms=end_ms,
                duration_ms=duration_ms,
                act=act,
                pan_velocity=pan_vel,
                audio_energy=audio_en,
                pattern_interrupt=is_interrupt,
            )
        )

    catalog = _load_playbook_catalog(config_dir)
    mean_pan = sum(b.pan_velocity for b in beats) / len(beats)
    hook_pan = beats[0].pan_velocity
    last_energy = beats[-1].audio_energy

    if hook_pan >= 0.25 or scdet.fallback_triggered:
        hook_cand = "H05"
    elif scdet.median_shot_ms <= 1600 and audio_profile.peak_rms >= 0.35:
        hook_cand = "H01"
    elif audio_profile.mean_rms < 0.08:
        hook_cand = "H02"
    else:
        hook_cand = "H08"

    if mean_pan >= 0.20 or scdet.fallback_triggered:
        body_cand = "B08"
    elif scdet.median_shot_ms <= 2000:
        body_cand = "B05"
    elif audio_profile.peak_rms >= 0.35 and audio_profile.silence_ratio >= 0.2:
        body_cand = "B01"
    else:
        body_cand = "B02"

    if scdet.median_shot_ms <= 2200:
        ending_cand = "E01"
    elif last_energy >= max(0.15, audio_profile.mean_rms * 1.2):
        ending_cand = "E03"
    else:
        ending_cand = "E02"

    return SemanticBlueprintV1(
        schema_version="1.0",
        source_duration_ms=source_duration_ms,
        aspect_ratio=aspect_ratio,
        scdet_threshold_used=scdet.threshold_used,
        scdet_fallback_triggered=scdet.fallback_triggered,
        median_shot_ms=scdet.median_shot_ms,
        hook_archetype_id=_pick_catalog_id(hook_cand, catalog["hooks"]),
        body_structure_id=_pick_catalog_id(body_cand, catalog["bodies"]),
        ending_structure_id=_pick_catalog_id(ending_cand, catalog["endings"]),
        audio_profile=audio_profile,
        beats=beats,
        source_media_copied=False,
    )


def synthesize_remixed_project_spec(
    blueprint: SemanticBlueprintV1,
    *,
    options: RemixOptions | None = None,
    project_id: str | None = None,
    title: str | None = None,
    topic: str | None = None,
    style_pack_id: str = DEFAULT_STYLE_PACK_ID,
    rig_mode: Literal["stickman", "stickman_3d"] = "stickman",
    include_3d_climax: bool = True,
    audio_profile: Literal["reels_shorts_competitive", "studio_documentary"] = (
        "reels_shorts_competitive"
    ),
) -> ProjectSpecV1:
    """Synthesize a 100% original Persian ProjectSpecV1 from a SemanticBlueprintV1."""
    opts = _resolve_remix_options(
        options,
        project_id=project_id,
        title=title,
        topic=topic,
        style_pack_id=style_pack_id,
        rig_mode=rig_mode,
        include_3d_climax=include_3d_climax,
        audio_profile=audio_profile,
    )
    safe_title = normalize_persian(reject_line_break_spoofing(opts.title).strip())
    safe_topic = normalize_persian(reject_line_break_spoofing(opts.topic).strip())
    if not safe_title:
        raise ValueError("title must be non-empty")
    if not safe_topic:
        raise ValueError("topic must be non-empty")
    if opts.audio_profile not in MASTERING_PROFILES:
        raise ValueError(f"Unsupported audio_profile: {opts.audio_profile!r}")

    short_topic = _truncate_persian_words(safe_topic, 22)
    profile_cfg = MASTERING_PROFILES[opts.audio_profile]
    world_id = f"{opts.project_id}_world"

    story_beats = _coalesce_story_beats(blueprint.beats, max_beats=_MAX_SYNTHESIZED_BEATS)
    beats: list[BeatSpec] = []
    setup_idx = 0
    climax_idx = 0
    payoff_idx = 0

    for idx, (cut_beat, sub_cuts_ms) in enumerate(story_beats):
        is_primary_hook = idx == 0
        if is_primary_hook:
            target_ms = max(1600, min(3000, cut_beat.duration_ms))
            display_text = _truncate_persian_words(f"راز {short_topic} چیست؟", 22)
            tts_text = normalize_persian(
                f"تا حالا فکر کردی راز اصلی {short_topic} از کجا شروع می‌شود؟"
            )
            speaker_id = "host"
            camera_preset = "cu"
            transition_in = "cut"
            transition_ms = 0
            scene_props: dict[str, Any] = {
                "act": "hook",
                "rig_mode": opts.rig_mode,
                "choreography_mode": "hook_fast",
                "text_fx": {"id": "T01"},
                "puppet": {"acting_macros": [{"macro": "double_take", "at": 0.2}]},
                "hook_archetype_id": blueprint.hook_archetype_id,
                "pattern_interrupt": True,
                "sub_cuts_ms": sub_cuts_ms,
            }
        elif cut_beat.act == "climax":
            target_ms = max(1800, min(4200, cut_beat.duration_ms))
            if climax_idx == 0:
                display_text = normalize_persian("نقطه عطف ماجرا")
                tts_text = normalize_persian(
                    f"اینجا همان نقطه عطفی است که معادله {short_topic} را عوض می‌کند."
                )
            else:
                display_text = normalize_persian("این الگو کلیدی است")
                tts_text = normalize_persian(
                    f"با دیدن این الگو در {short_topic}، نتیجه کاملاً تغییر می‌کند."
                )
            climax_idx += 1
            speaker_id = "host"
            camera_preset = "dolly_push"
            transition_in = "zoom_punch_beat"
            transition_ms = 260
            if opts.include_3d_climax:
                scene_props = {
                    "act": "climax",
                    "rig_mode": "stickman_3d",
                    "stage_3d": "chart_arena_3d",
                    "polytope_4d": {"preset": "tesseract_8cell"},
                    "time_sculpt": {"mode": "bullet_time", "orbit_deg": 72},
                    "vfx_preset": {"preset": "flying_bills", "count": 48},
                    "puppet": {"acting_macros": [{"macro": "eureka_jump", "at": 0.15}]},
                    "choreography_mode": "staged_5",
                    "pattern_interrupt": True,
                    "sub_cuts_ms": sub_cuts_ms,
                }
            else:
                scene_props = {
                    "act": "climax",
                    "rig_mode": opts.rig_mode,
                    "puppet": {"acting_macros": [{"macro": "eureka_jump", "at": 0.15}]},
                    "choreography_mode": "staged_5",
                    "pattern_interrupt": True,
                    "sub_cuts_ms": sub_cuts_ms,
                }
        elif cut_beat.act == "payoff":
            target_ms = max(1800, min(4200, cut_beat.duration_ms))
            if payoff_idx == 0:
                display_text = normalize_persian("جمع‌بندی طلایی")
                tts_text = normalize_persian(
                    f"همین یک اصل ساده درباره {short_topic} را به خاطر بسپار."
                )
            else:
                display_text = normalize_persian("بازگشت به نقطه شروع")
                tts_text = normalize_persian(
                    "برای همین از ثانیه اول به این نشانه دقیق توجه کن."
                )
            payoff_idx += 1
            speaker_id = "host"
            camera_preset = "ms"
            transition_in = "camera_flow"
            transition_ms = 240
            scene_props = {
                "act": "payoff",
                "rig_mode": opts.rig_mode,
                "puppet": {"acting_macros": [{"macro": "mic_drop", "at": 0.35}]},
                "ending_structure_id": blueprint.ending_structure_id,
                "seamless_loop_ready": True,
                "loop_crossfade_ms": 60,
                "sub_cuts_ms": sub_cuts_ms,
            }
        else:
            target_ms = max(1800, min(4200, cut_beat.duration_ms))
            disp_tpl, tts_tpl = _SETUP_COPY_TEMPLATES[setup_idx % len(_SETUP_COPY_TEMPLATES)]
            display_text = _truncate_persian_words(disp_tpl.format(topic=short_topic), 22)
            tts_text = normalize_persian(tts_tpl.format(topic=short_topic))
            stage_formation = "duo_dialogue" if setup_idx % 2 == 0 else "ots_pair"
            speaker_id = "host" if setup_idx % 2 == 0 else "skeptic"
            skeptic_pose = "shrug_confused" if setup_idx % 2 == 0 else "thinking_chin"
            setup_macro = "desk_slam_reveal" if setup_idx % 2 == 0 else "nervous_glance"
            setup_macros = [{"macro": setup_macro, "at": 0.25}]
            camera_preset = _SETUP_CAMERA_CYCLE[setup_idx % len(_SETUP_CAMERA_CYCLE)]
            if cut_beat.pattern_interrupt:
                transition_in = "whip_pan_rtl" if cut_beat.pan_velocity >= 0.2 else "camera_flow"
                transition_ms = 240
            else:
                transition_in = "cut"
                transition_ms = 0
            stage_index = min(5, setup_idx + 1)
            setup_idx += 1
            scene_props = {
                "act": "setup",
                "rig_mode": opts.rig_mode,
                "stage_formation": stage_formation,
                "choreography_mode": "staged_5",
                "stage_index": stage_index,
                "puppet": {"acting_macros": [dict(m) for m in setup_macros]},
                "actors": [
                    {
                        "id": "host",
                        "speaker_id": "host",
                        "role": "presenter",
                        "pose": "explain_open",
                        "acting_macros": [dict(m) for m in setup_macros],
                    },
                    {
                        "id": "skeptic",
                        "speaker_id": "skeptic",
                        "role": "challenger",
                        "pose": skeptic_pose,
                    },
                ],
                "pan_velocity": cut_beat.pan_velocity,
                "pattern_interrupt": cut_beat.pattern_interrupt,
                "sub_cuts_ms": sub_cuts_ms,
            }

        beats.append(
            BeatSpec(
                id=f"b{idx + 1}",
                index=idx,
                is_hook=is_primary_hook,
                display_text=display_text,
                tts_text=tts_text,
                speaker_id=speaker_id,
                visual_mode="vector_motion",
                target_duration_ms=target_ms,
                asset_refs=[],
                camera_preset=camera_preset,
                scene_type="blueprint_puppet",
                scene_props=scene_props,
                transition_in=transition_in,
                transition_ms=transition_ms,
                world_id=world_id,
            )
        )

    duration_band: Literal["fast_viral", "deep_explainer"] = (
        "deep_explainer" if blueprint.source_duration_ms >= 40_000 else "fast_viral"
    )
    meta = ProjectMeta(
        id=opts.project_id,
        title=safe_title,
        lang="fa",
        style_pack_id=opts.style_pack_id,
        aspect_ratio="9:16",
        format_profile="shorts",
        duration_band=duration_band,
        fps=30 if blueprint.source_duration_ms > 20_000 else 60,
    )
    audio_config = AudioConfigSpec(target_lufs=profile_cfg["target_lufs"])
    extensions: dict[str, Any] = {
        "source_media_copied": False,
        "blueprint_summary": {
            "schema_version": blueprint.schema_version,
            "source_duration_ms": blueprint.source_duration_ms,
            "aspect_ratio": blueprint.aspect_ratio,
            "scdet_threshold_used": blueprint.scdet_threshold_used,
            "scdet_fallback_triggered": blueprint.scdet_fallback_triggered,
            "median_shot_ms": blueprint.median_shot_ms,
            "hook_archetype_id": blueprint.hook_archetype_id,
            "body_structure_id": blueprint.body_structure_id,
            "ending_structure_id": blueprint.ending_structure_id,
            "beat_count": len(blueprint.beats),
            "audio_mean_rms": blueprint.audio_profile.mean_rms,
            "audio_peak_rms": blueprint.audio_profile.peak_rms,
            "audio_silence_ratio": blueprint.audio_profile.silence_ratio,
        },
        "audio_master_profile": {
            "profile_id": opts.audio_profile,
            "target_lufs": profile_cfg["target_lufs"],
            "true_peak_dbtp": profile_cfg["true_peak_dbtp"],
            "lra": profile_cfg["lra"],
        },
        "mastering_profile": opts.audio_profile,
    }
    return ProjectSpecV1(
        project_meta=meta,
        beats=beats,
        audio_config=audio_config,
        extensions=extensions,
    )


class ReelRemixer:
    """High-level facade for zero-media-copy Reel deconstruction and original synthesis."""

    def __init__(
        self,
        *,
        ffmpeg_bin: str | None = None,
        config_dir: Path | None = None,
    ) -> None:
        self._ffmpeg_bin = ffmpeg_bin
        self._config_dir = config_dir

    def deconstruct(
        self,
        video_path: Path,
        *,
        adaptive_scdet_min: float = 6.0,
        adaptive_scdet_max: float = 30.0,
    ) -> SemanticBlueprintV1:
        return deconstruct_reference_reel(
            video_path,
            ffmpeg_bin=self._ffmpeg_bin,
            config_dir=self._config_dir,
            adaptive_scdet_min=adaptive_scdet_min,
            adaptive_scdet_max=adaptive_scdet_max,
        )

    def synthesize(
        self,
        blueprint: SemanticBlueprintV1,
        *,
        options: RemixOptions | None = None,
        project_id: str | None = None,
        title: str | None = None,
        topic: str | None = None,
        style_pack_id: str = DEFAULT_STYLE_PACK_ID,
        rig_mode: Literal["stickman", "stickman_3d"] = "stickman",
        include_3d_climax: bool = True,
        audio_profile: Literal["reels_shorts_competitive", "studio_documentary"] = (
            "reels_shorts_competitive"
        ),
    ) -> ProjectSpecV1:
        return synthesize_remixed_project_spec(
            blueprint,
            options=options,
            project_id=project_id,
            title=title,
            topic=topic,
            style_pack_id=style_pack_id,
            rig_mode=rig_mode,
            include_3d_climax=include_3d_climax,
            audio_profile=audio_profile,
        )

    def remix(
        self,
        video_path: Path,
        *,
        options: RemixOptions | None = None,
        project_id: str | None = None,
        title: str | None = None,
        topic: str | None = None,
        style_pack_id: str = DEFAULT_STYLE_PACK_ID,
        rig_mode: Literal["stickman", "stickman_3d"] = "stickman",
        include_3d_climax: bool = True,
        audio_profile: Literal["reels_shorts_competitive", "studio_documentary"] = (
            "reels_shorts_competitive"
        ),
        adaptive_scdet_min: float = 6.0,
        adaptive_scdet_max: float = 30.0,
    ) -> tuple[SemanticBlueprintV1, ProjectSpecV1]:
        opts = _resolve_remix_options(
            options,
            project_id=project_id,
            title=title,
            topic=topic,
            style_pack_id=style_pack_id,
            rig_mode=rig_mode,
            include_3d_climax=include_3d_climax,
            audio_profile=audio_profile,
            adaptive_scdet_min=adaptive_scdet_min,
            adaptive_scdet_max=adaptive_scdet_max,
        )
        blueprint = self.deconstruct(
            video_path,
            adaptive_scdet_min=opts.adaptive_scdet_min,
            adaptive_scdet_max=opts.adaptive_scdet_max,
        )
        spec = self.synthesize(blueprint, options=opts)
        return blueprint, spec


class ReelRemixerDirector:
    """DirectorProvider plugin turning viral Reel pacing DNA into original PersianCraft specs."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="reel_remixer_director",
            kind=PluginKind.DIRECTOR,
            name="Reel Remixer Director",
            version="1.0.0",
            enabled=False,
            priority=40,
            ram_budget_mb=64,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "reel_deconstruct",
                "adaptive_scdet",
                "zero_media_copy",
                "semantic_blueprint",
                "fa",
            ],
            config={
                "adaptive_scdet_min": 6.0,
                "adaptive_scdet_max": 30.0,
                "zero_media_copy": True,
            },
            description=(
                "Deconstructs viral Reels pacing DNA into original PersianCraft stickman "
                "stories with zero copied media."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "mode": "reel_remixer_director",
            "ffmpeg_available": bool(shutil.which("ffmpeg")),
            "native_accel_available": resolve_native_binary() is not None,
            "zero_media_copy": bool(self.manifest.config.get("zero_media_copy", True)),
        }

    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]:
        return {
            "mode": "reel_remixer_director",
            "provider_id": self.manifest.id,
            "schema_version": spec.schema_version,
            "project_id": spec.project_meta.id,
            "title": spec.project_meta.title,
            "beat_count": len(spec.beats),
            "total_target_duration_ms": spec.total_target_duration_ms(),
            "blueprint_summary": spec.extensions.get("blueprint_summary"),
            "audio_master_profile": spec.extensions.get("audio_master_profile"),
            "source_media_copied": False,
        }

    def remix_reel(
        self,
        video_path: Path,
        *,
        options: RemixOptions | None = None,
        project_id: str | None = None,
        title: str | None = None,
        topic: str | None = None,
        ffmpeg_bin: str | None = None,
        config_dir: Path | None = None,
        style_pack_id: str = DEFAULT_STYLE_PACK_ID,
        rig_mode: Literal["stickman", "stickman_3d"] = "stickman",
        include_3d_climax: bool = True,
        audio_profile: Literal["reels_shorts_competitive", "studio_documentary"] = (
            "reels_shorts_competitive"
        ),
    ) -> tuple[SemanticBlueprintV1, ProjectSpecV1]:
        scdet_min = float(self.manifest.config.get("adaptive_scdet_min", 6.0))
        scdet_max = float(self.manifest.config.get("adaptive_scdet_max", 30.0))
        opts = _resolve_remix_options(
            options,
            project_id=project_id,
            title=title,
            topic=topic,
            style_pack_id=style_pack_id,
            rig_mode=rig_mode,
            include_3d_climax=include_3d_climax,
            audio_profile=audio_profile,
            adaptive_scdet_min=scdet_min,
            adaptive_scdet_max=scdet_max,
        )
        blueprint = deconstruct_reference_reel(
            video_path,
            ffmpeg_bin=ffmpeg_bin,
            config_dir=config_dir,
            adaptive_scdet_min=opts.adaptive_scdet_min,
            adaptive_scdet_max=opts.adaptive_scdet_max,
        )
        spec = synthesize_remixed_project_spec(blueprint, options=opts)
        return blueprint, spec
