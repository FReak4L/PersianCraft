"""Deterministic offline procedural foley synthesizer & 48-SFX manifest registry.

Zero cloud credits, zero external network calls, zero third-party dependencies.
Synthesizes 48 kHz stereo PCM16 WAV assets from ``config/sfx_manifest.json``
using a deterministic SplitMix32 PRNG and 7 pure-Python DSP engines:
``whoosh``, ``pop_click``, ``footstep``, ``impact_boom``, ``cash_chime``,
``ui_glitch_beep``, and ``paper_rustle``.
"""

from __future__ import annotations

import copy
import functools
import json
import math
import os
import re
import stat
import struct
import tempfile
import wave
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from persiancraft.providers.audio.sfx_vault import validate_audio_asset_id

FOLEY_SAMPLE_RATE_HZ: int = 48000
FOLEY_CHANNELS: int = 2
SUPPORTED_SYNTH_KINDS: tuple[str, ...] = (
    "whoosh",
    "pop_click",
    "footstep",
    "impact_boom",
    "cash_chime",
    "ui_glitch_beep",
    "paper_rustle",
)
_SUPPORTED_SYNTH_KIND_SET: frozenset[str] = frozenset(SUPPORTED_SYNTH_KINDS)
_DEFAULT_MANIFEST_PATH: Path = (
    Path(__file__).resolve().parents[3] / "config" / "sfx_manifest.json"
)
_TARGET_PEAK_LEVEL: float = 0.88

__all__ = [
    "FOLEY_CHANNELS",
    "FOLEY_SAMPLE_RATE_HZ",
    "SUPPORTED_SYNTH_KINDS",
    "SplitMix32",
    "compute_footfall_plants_ms",
    "get_sfx_manifest_entry",
    "load_sfx_manifest",
    "synthesize_foley_wav",
]


class SplitMix32:
    """Deterministic 32-bit SplitMix PRNG producing identical outputs across platforms."""

    __slots__ = ("_state",)

    def __init__(self, seed: int = 42) -> None:
        if isinstance(seed, bool):
            raise ValueError(f"seed must be an integer, got boolean {seed!r}")
        self._state = int(seed) & 0xFFFFFFFF

    def next_u32(self) -> int:
        self._state = (self._state + 0x9E3779B9) & 0xFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
        z = ((z ^ (z >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
        return (z ^ (z >> 16)) & 0xFFFFFFFF

    def next_bipolar(self) -> float:
        """Return a deterministic float in ``[-1.0, 1.0]``."""
        return (self.next_u32() / 2147483647.5) - 1.0


def _clamp_param(
    params: Mapping[str, Any],
    key: str,
    low: float,
    high: float,
    default: float,
) -> float:
    raw = params.get(key, default)
    if isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val):
        return default
    return max(low, min(high, val))


_JS_DEC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$", re.ASCII)
_JS_HEX_RE = re.compile(r"^0[xX][0-9a-fA-F]+$", re.ASCII)
_JS_BIN_RE = re.compile(r"^0[bB][01]+$", re.ASCII)
_JS_OCT_RE = re.compile(r"^0[oO][0-7]+$", re.ASCII)


def _finite_clamp_js(value: Any, low: float, high: float, fallback: float) -> float:
    """Mirror ``renderer/engine/safe_props.mjs:finiteClamp`` exactly."""
    if isinstance(value, bool):
        return fallback
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        trimmed = value.strip()
        if not trimmed or "_" in trimmed:
            return fallback
        try:
            if _JS_DEC_RE.fullmatch(trimmed):
                num = float(trimmed)
            elif _JS_HEX_RE.fullmatch(trimmed):
                num = float(int(trimmed, 16))
            elif _JS_BIN_RE.fullmatch(trimmed):
                num = float(int(trimmed, 2))
            elif _JS_OCT_RE.fullmatch(trimmed):
                num = float(int(trimmed, 8))
            else:
                return fallback
        except (ValueError, OverflowError):
            return fallback
    else:
        return fallback
    if not math.isfinite(num):
        return fallback
    if num < low:
        return low
    if num > high:
        return high
    return num


def _js_round(value: float) -> int:
    """Mirror JavaScript ``Math.round`` (half toward +Infinity) for non-negative values."""
    return int(math.floor(value + 0.5))


def _locomotion_ramp_js(t: float, a: float, b: float, r: float = 0.14) -> float:
    """Mirror ``renderer/engine/char_keyframes.mjs:locomotionRamp``."""
    if b <= a:
        return 1.0
    u = _finite_clamp_js((t - a) / (b - a), 0.0, 1.0, 0.0)
    rr = _finite_clamp_js(r, 0.05, 0.45, 0.14)
    if u < rr:
        return (u * u) / (2.0 * rr * (1.0 - rr))
    if u > 1.0 - rr:
        return 1.0 - ((1.0 - u) * (1.0 - u)) / (2.0 * rr * (1.0 - rr))
    return (u - rr * 0.5) / (1.0 - rr)


def compute_footfall_plants_ms(
    start_ms: int | float,
    end_ms: int | float,
    step_count: int = 4,
    fps: int | float = 30,
) -> list[int]:
    """Compute exact heel-strike timestamps (ms) matching JS ``computeFootfallPlantsMs``."""
    s = max(0.0, _finite_clamp_js(start_ms, 0.0, 3_600_000.0, 0.0))
    e = max(s + 1.0, _finite_clamp_js(end_ms, s + 1.0, 3_600_000.0, s + 1000.0))
    safe_fps = _finite_clamp_js(fps, 10.0, 60.0, 30.0)
    frame_ms = 1000.0 / safe_fps
    n = max(1, _js_round(_finite_clamp_js(step_count, 1.0, 40.0, 4.0)))
    plants: list[int] = []
    prev_step = -1
    t = s
    while t <= e:
        u = _locomotion_ramp_js(t, s, e)
        if 0.0 < u < 1.0:
            q = u * n
            step_idx = min(n - 1, math.floor(q))
            if step_idx != prev_step:
                if prev_step >= 0:
                    plants.append(_js_round(t))
                prev_step = step_idx
        t += frame_ms
    return plants


@functools.lru_cache(maxsize=16)
def _load_manifest_and_index_cached(
    resolved_path: Path,
    mtime_ns: int,
    file_size: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    _ = (mtime_ns, file_size)
    raw = json.loads(resolved_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"SFX manifest must be a JSON object: {resolved_path}")
    items = raw.get("items")
    if not isinstance(items, list):
        raise ValueError(f"SFX manifest 'items' must be a list: {resolved_path}")
    index: dict[str, dict[str, Any]] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        item_id = entry.get("id")
        if isinstance(item_id, str) and item_id:
            validate_audio_asset_id(item_id)
            if item_id in index:
                raise ValueError(f"Duplicate SFX manifest id: {item_id!r}")
            index[item_id] = entry
    return raw, index


def _load_manifest_and_index(
    resolved_path: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    try:
        st = resolved_path.stat()
    except FileNotFoundError:
        raise FileNotFoundError(f"SFX manifest not found: {resolved_path}") from None
    if not stat.S_ISREG(st.st_mode):
        raise FileNotFoundError(f"SFX manifest not found: {resolved_path}")
    return _load_manifest_and_index_cached(resolved_path, st.st_mtime_ns, st.st_size)


def load_sfx_manifest(path: Path | None = None) -> dict[str, Any]:
    """Load and cache the offline SFX foley manifest (defaults to ``config/sfx_manifest.json``)."""
    resolved = (path if path is not None else _DEFAULT_MANIFEST_PATH).resolve()
    manifest, _index = _load_manifest_and_index(resolved)
    return copy.deepcopy(manifest)


def get_sfx_manifest_entry(
    sfx_id: str,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return a manifest entry dict for ``sfx_id`` if registered, else ``None``."""
    if not isinstance(sfx_id, str):
        return None
    try:
        clean_id = validate_audio_asset_id(sfx_id)
    except ValueError:
        return None
    resolved = (manifest_path if manifest_path is not None else _DEFAULT_MANIFEST_PATH).resolve()
    try:
        _manifest, index = _load_manifest_and_index(resolved)
    except (FileNotFoundError, ValueError, OSError):
        return None
    entry = index.get(clean_id)
    return copy.deepcopy(entry) if entry is not None else None


def _derive_seed(sfx_id: str, seed: int) -> int:
    if isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got boolean {seed!r}")
    crc = zlib.crc32(sfx_id.encode("utf-8")) & 0xFFFFFFFF
    return (crc ^ (int(seed) & 0xFFFFFFFF) ^ 0xA5A55A5A) & 0xFFFFFFFF


def _tail_fade(i: int, n_frames: int, fade_frames: int) -> float:
    rem = n_frames - 1 - i
    if rem < fade_frames and fade_frames > 0:
        return rem / float(fade_frames)
    return 1.0


def _synth_whoosh(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """Bandpass-swept filtered noise burst with shaped apex at ``peak_idx``."""
    start_hz = _clamp_param(params, "start_hz", 80.0, 4000.0, 300.0)
    peak_hz = _clamp_param(params, "peak_hz", 200.0, 9000.0, 2200.0)
    end_hz = _clamp_param(params, "end_hz", 80.0, 4000.0, 260.0)
    q_val = _clamp_param(params, "q", 0.7, 8.0, 2.4)
    rise_curve = _clamp_param(params, "rise_curve", 0.8, 4.5, 2.2)
    stereo_spread = _clamp_param(params, "stereo_spread", 0.0, 0.6, 0.25)

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    damp = 1.0 / q_val
    peak_s = peak_idx * inv_sr
    tail_len = max(1, n_frames - peak_idx)
    fade_frames = min(int(sr * 0.005), max(1, n_frames // 10))
    crest_sigma = max(0.004, min(0.012, (n_frames * inv_sr) * 0.04))
    inv_crest_sigma2 = 1.0 / (crest_sigma * crest_sigma)

    lp_l = bp_l = 0.0
    lp_r = bp_r = 0.0
    left = [0.0] * n_frames
    right = [0.0] * n_frames
    peak_f = max(1.0, float(peak_idx))
    tail_f = float(tail_len)

    for i in range(n_frames):
        t = i * inv_sr
        if i <= peak_idx:
            u = i / peak_f
            freq = start_hz + (peak_hz - start_hz) * (u ** 1.4)
            base_env = u ** rise_curve
        else:
            v = (i - peak_idx) / tail_f
            freq = peak_hz + (end_hz - peak_hz) * (v ** 0.85)
            base_env = math.exp(-3.6 * v) * (1.0 - v)

        dt = t - peak_s
        crest = 0.62 + 0.38 * math.exp(-(dt * dt) * inv_crest_sigma2)
        env = base_env * crest * _tail_fade(i, n_frames, fade_frames)

        f_coeff = min(0.85, 2.0 * math.sin(math.pi * min(freq, sr * 0.42) * inv_sr))
        core_noise = rng.next_bipolar()
        side_noise = rng.next_bipolar()
        in_l = core_noise + stereo_spread * side_noise
        in_r = core_noise - stereo_spread * side_noise

        hp_l = in_l - lp_l - damp * bp_l
        bp_l += f_coeff * hp_l
        lp_l += f_coeff * bp_l

        hp_r = in_r - lp_r - damp * bp_r
        bp_r += f_coeff * hp_r
        lp_r += f_coeff * bp_r

        # Gentle air-body harmonic ensures dense energy right on the crest apex.
        air = 0.12 * math.sin(two_pi * min(freq * 0.25, 420.0) * t)
        left[i] = (math.tanh(bp_l * 1.9) + air) * env
        right[i] = (math.tanh(bp_r * 1.9) + air) * env

    return left, right


def _synth_pop_click(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """Pitch-dropped sine chirp + short click impulse peaking at ``peak_idx``."""
    start_hz = _clamp_param(params, "start_hz", 180.0, 5000.0, 720.0)
    end_hz = _clamp_param(params, "end_hz", 80.0, 4000.0, 240.0)
    click_mix = _clamp_param(params, "click_mix", 0.0, 0.85, 0.2)
    decay_ms = _clamp_param(params, "decay_ms", 8.0, 400.0, 45.0)
    harmonic_mix = _clamp_param(params, "harmonic_mix", 0.0, 0.6, 0.2)

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    tau = decay_ms / 1000.0
    click_tau = max(0.0008, min(0.004, tau * 0.12))
    fade_frames = min(int(sr * 0.004), max(1, n_frames // 10))
    pre_denom = max(1.0, float(peak_idx))

    left = [0.0] * n_frames
    right = [0.0] * n_frames
    phase_l = 0.0
    phase_r = 0.0

    for i in range(n_frames):
        if i < peak_idx:
            u = i / pre_denom
            env = 0.45 * (u * u)
            freq = start_hz
            click_val = 0.0
        else:
            dt = (i - peak_idx) * inv_sr
            env = math.exp(-dt / tau) * _tail_fade(i, n_frames, fade_frames)
            glide = math.exp(-dt / max(0.006, tau * 0.55))
            freq = end_hz + (start_hz - end_hz) * glide
            click_env = math.exp(-dt / click_tau)
            # Cosine impulse anchored at dt=0 guarantees instantaneous peak right at peak_idx.
            click_val = click_env * (
                0.7 * math.cos(two_pi * min(3800.0, start_hz * 1.8) * dt)
                + 0.3 * rng.next_bipolar()
            )

        # Cosine phase starting at 0 at peak_idx keeps main chirp peak aligned to transient_peak.
        tone_l = math.cos(phase_l) + harmonic_mix * math.cos(2.0 * phase_l)
        tone_r = math.cos(phase_r) + harmonic_mix * math.cos(2.0 * phase_r)
        left[i] = (tone_l * (1.0 - 0.5 * click_mix)) * env + click_mix * click_val
        right[i] = (tone_r * (1.0 - 0.5 * click_mix)) * env + click_mix * click_val

        if i >= peak_idx:
            phase_l += two_pi * freq * inv_sr
            phase_r += two_pi * (freq * 1.003) * inv_sr
        else:
            phase_l = -two_pi * start_hz * ((peak_idx - i) * inv_sr)
            phase_r = phase_l

    return left, right


def _synth_footstep(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """Low-passed heel-strike thump + surface-grit transient."""
    thump_hz = _clamp_param(params, "thump_hz", 45.0, 220.0, 110.0)
    grit_hz = _clamp_param(params, "grit_hz", 600.0, 6000.0, 1900.0)
    grit_mix = _clamp_param(params, "grit_mix", 0.05, 0.8, 0.35)
    decay_ms = _clamp_param(params, "decay_ms", 25.0, 260.0, 58.0)
    hardness = _clamp_param(params, "hardness", 0.1, 1.0, 0.6)

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    tau = decay_ms / 1000.0
    grit_tau = max(0.004, tau * (0.28 + 0.25 * (1.0 - hardness)))
    fade_frames = min(int(sr * 0.005), max(1, n_frames // 8))
    pre_denom = max(1.0, float(peak_idx))

    f_grit = min(0.82, 2.0 * math.sin(math.pi * min(grit_hz, sr * 0.4) * inv_sr))
    damp = 0.45
    lp_g = bp_g = 0.0
    lp_body = 0.0
    lp_alpha = min(0.9, two_pi * (thump_hz * (2.2 + 2.0 * hardness)) * inv_sr)

    left = [0.0] * n_frames
    right = [0.0] * n_frames
    phase = 0.0

    for i in range(n_frames):
        n_l = rng.next_bipolar()
        n_r = rng.next_bipolar()
        hp_g = n_l - lp_g - damp * bp_g
        bp_g += f_grit * hp_g
        lp_g += f_grit * bp_g

        if i < peak_idx:
            u = i / pre_denom
            pre_env = 0.32 * (u * u)
            sig_l = pre_env * (0.4 * math.tanh(bp_g) + 0.3 * n_l)
            sig_r = pre_env * (0.4 * math.tanh(bp_g) + 0.3 * n_r)
        else:
            dt = (i - peak_idx) * inv_sr
            body_env = math.exp(-dt / tau) * _tail_fade(i, n_frames, fade_frames)
            grit_env = math.exp(-dt / grit_tau) * _tail_fade(i, n_frames, fade_frames)
            freq = thump_hz * (0.68 + 0.92 * math.exp(-dt / max(0.008, tau * 0.35)))
            raw_body = math.cos(phase) * body_env
            lp_body += lp_alpha * (raw_body - lp_body)
            smack = (
                (0.45 + 0.55 * hardness)
                * math.exp(-dt / 0.0022)
                * math.cos(two_pi * 620.0 * dt)
            )
            grit_s = math.tanh(bp_g * 1.8) * grit_env * grit_mix
            core = 0.72 * lp_body + 0.38 * raw_body + 0.45 * smack
            sig_l = core + grit_s + 0.08 * n_l * grit_env * grit_mix
            sig_r = core + grit_s + 0.08 * n_r * grit_env * grit_mix
            phase += two_pi * freq * inv_sr

        left[i] = math.tanh(sig_l * (1.1 + 0.5 * hardness))
        right[i] = math.tanh(sig_r * (1.1 + 0.5 * hardness))

    return left, right


def _synth_impact_boom(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """Sub-bass pitch drop + punch transient + soft-clip saturation."""
    sub_start_hz = _clamp_param(params, "sub_start_hz", 60.0, 400.0, 145.0)
    sub_end_hz = _clamp_param(params, "sub_end_hz", 24.0, 160.0, 36.0)
    punch_hz = _clamp_param(params, "punch_hz", 120.0, 1500.0, 300.0)
    punch_mix = _clamp_param(params, "punch_mix", 0.1, 1.0, 0.55)
    drive = _clamp_param(params, "drive", 1.0, 4.0, 2.0)
    decay_ms = _clamp_param(params, "decay_ms", 60.0, 1000.0, 350.0)
    wobble_hz = _clamp_param(params, "wobble_hz", 0.0, 24.0, 0.0)

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    tau = decay_ms / 1000.0
    punch_tau = max(0.004, min(0.035, tau * 0.14))
    fade_frames = min(int(sr * 0.008), max(1, n_frames // 8))
    pre_denom = max(1.0, float(peak_idx))

    left = [0.0] * n_frames
    right = [0.0] * n_frames
    sub_phase = 0.0
    punch_phase = 0.0

    for i in range(n_frames):
        if i < peak_idx:
            u = i / pre_denom
            pre_env = 0.28 * (u * u * u)
            noise = rng.next_bipolar()
            left[i] = pre_env * (0.6 * math.cos(two_pi * sub_start_hz * i * inv_sr) + 0.4 * noise)
            right[i] = pre_env * (0.6 * math.cos(two_pi * sub_start_hz * i * inv_sr) - 0.4 * noise)
        else:
            dt = (i - peak_idx) * inv_sr
            tail = _tail_fade(i, n_frames, fade_frames)
            sub_env = math.exp(-dt / tau) * tail
            punch_env = math.exp(-dt / punch_tau) * tail
            glide = math.exp(-dt / max(0.025, tau * 0.35))
            vib = (
                1.0 + 0.24 * math.sin(two_pi * wobble_hz * dt) * math.exp(-dt / (tau * 0.9))
                if wobble_hz > 0.0
                else 1.0
            )
            sub_freq = (sub_end_hz + (sub_start_hz - sub_end_hz) * glide) * vib
            p_freq = punch_hz * (0.45 + 0.55 * math.exp(-dt / max(0.005, punch_tau * 0.6)))

            sub_sig = math.cos(sub_phase) * sub_env
            punch_sig = math.cos(punch_phase) * punch_env * punch_mix
            burst_l = rng.next_bipolar() * math.exp(-dt / 0.004) * 0.35 * punch_mix
            burst_r = rng.next_bipolar() * math.exp(-dt / 0.004) * 0.35 * punch_mix

            # Preserve crisp peak dominance right at transient_peak_offset_ms even after soft-clip.
            apex = 1.0 + 0.35 * math.exp(-dt / 0.003)
            raw_l = (sub_sig + punch_sig + burst_l) * apex
            raw_r = (sub_sig + punch_sig + burst_r) * apex
            left[i] = math.tanh(raw_l * drive) * (0.78 + 0.22 * math.exp(-dt / 0.006))
            right[i] = math.tanh(raw_r * drive) * (0.78 + 0.22 * math.exp(-dt / 0.006))

            sub_phase += two_pi * sub_freq * inv_sr
            punch_phase += two_pi * p_freq * inv_sr

    return left, right


def _synth_cash_chime(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """Harmonic/metallic FM bell & chime partials with crisp initial attack."""
    base_hz = _clamp_param(params, "base_hz", 300.0, 4200.0, 1500.0)
    ratio_2 = _clamp_param(params, "ratio_2", 1.1, 4.0, 2.0)
    ratio_3 = _clamp_param(params, "ratio_3", 1.5, 6.0, 3.01)
    fm_index = _clamp_param(params, "fm_index", 0.1, 5.0, 1.8)
    decay_ms = _clamp_param(params, "decay_ms", 60.0, 850.0, 280.0)
    sparkle_steps = max(1, min(4, int(round(_clamp_param(params, "sparkle_steps", 1.0, 4.0, 1.0)))))

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    tau = decay_ms / 1000.0
    fade_frames = min(int(sr * 0.008), max(1, n_frames // 8))
    pre_denom = max(1.0, float(peak_idx))

    # Build primary strike at peak_idx + strictly lower-amplitude arpeggio sparkles afterward.
    step_offsets_s = [k * 0.068 for k in range(sparkle_steps)]
    step_ratios = [1.0, 1.25, 1.5, 2.0][:sparkle_steps]
    step_gains = [1.0, 0.52, 0.36, 0.25][:sparkle_steps]

    left = [0.0] * n_frames
    right = [0.0] * n_frames

    for i in range(n_frames):
        tail = _tail_fade(i, n_frames, fade_frames)
        if i < peak_idx:
            u = i / pre_denom
            pre_env = 0.25 * (u * u)
            t = i * inv_sr
            tone = math.cos(two_pi * base_hz * t)
            left[i] = pre_env * tone
            right[i] = pre_env * tone
            continue

        dt0 = (i - peak_idx) * inv_sr
        acc_l = 0.0
        acc_r = 0.0
        for s_idx in range(sparkle_steps):
            dt = dt0 - step_offsets_s[s_idx]
            if dt < 0.0:
                continue
            f0 = base_hz * step_ratios[s_idx]
            g = step_gains[s_idx]
            env_body = math.exp(-dt / tau)
            env_hi = math.exp(-dt / (tau * 0.42))
            mod_env = fm_index * math.exp(-dt / (tau * 0.25))
            mod_sig = mod_env * math.sin(two_pi * (f0 * ratio_2) * dt)

            p1_l = math.cos(two_pi * f0 * dt + mod_sig)
            p1_r = math.cos(two_pi * (f0 * 1.0025) * dt + mod_sig)
            p2 = 0.42 * math.cos(two_pi * (f0 * ratio_2) * dt) * env_hi
            p3 = 0.24 * math.cos(two_pi * (f0 * ratio_3) * dt) * env_hi
            acc_l += g * (0.65 * p1_l * env_body + p2 + p3)
            acc_r += g * (0.65 * p1_r * env_body + p2 + p3)

        # Crisp metallic striker click right at dt0 == 0 anchors peak to transient_peak_offset_ms.
        striker = 0.35 * math.exp(-dt0 / 0.002) * (0.7 + 0.3 * rng.next_bipolar())
        left[i] = (acc_l + striker) * tail
        right[i] = (acc_r + striker) * tail

    return left, right


def _synth_ui_glitch_beep(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """Quantized digital FM tone + controlled sample-and-hold bit-crush burst."""
    carrier_hz = _clamp_param(params, "carrier_hz", 120.0, 4500.0, 1200.0)
    mod_hz = _clamp_param(params, "mod_hz", 10.0, 600.0, 140.0)
    bit_depth = max(2, min(10, int(round(_clamp_param(params, "bit_depth", 2.0, 10.0, 5.0)))))
    sample_hold = max(1, min(48, int(round(_clamp_param(params, "sample_hold", 1.0, 48.0, 10.0)))))
    glitch_mix = _clamp_param(params, "glitch_mix", 0.05, 0.95, 0.5)
    decay_ms = _clamp_param(params, "decay_ms", 25.0, 600.0, 110.0)

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    tau = decay_ms / 1000.0
    levels = float(1 << (bit_depth - 1))
    fade_frames = min(int(sr * 0.005), max(1, n_frames // 10))
    pre_denom = max(1.0, float(peak_idx))

    left = [0.0] * n_frames
    right = [0.0] * n_frames
    held_l = 0.0
    held_r = 0.0

    for i in range(n_frames):
        t = i * inv_sr
        tail = _tail_fade(i, n_frames, fade_frames)
        if i < peak_idx:
            u = i / pre_denom
            env = 0.55 * (u ** 1.8)
        else:
            dt = (i - peak_idx) * inv_sr
            env = (0.72 * math.exp(-dt / tau) + 0.28 * math.exp(-dt / 0.004)) * tail

        step_mod = 1.0 + 0.35 * (1.0 if math.sin(two_pi * mod_hz * t) >= 0.0 else -1.0)
        tone_l = math.cos(two_pi * carrier_hz * step_mod * (t - peak_idx * inv_sr))
        tone_r = math.cos(two_pi * carrier_hz * 1.004 * step_mod * (t - peak_idx * inv_sr))

        if i % sample_hold == 0 or i == peak_idx:
            raw_g_l = 0.55 * tone_l + 0.45 * rng.next_bipolar()
            raw_g_r = 0.55 * tone_r + 0.45 * rng.next_bipolar()
            held_l = round(raw_g_l * levels) / levels
            held_r = round(raw_g_r * levels) / levels

        sig_l = (1.0 - glitch_mix) * tone_l + glitch_mix * held_l
        sig_r = (1.0 - glitch_mix) * tone_r + glitch_mix * held_r
        left[i] = max(-1.0, min(1.0, sig_l)) * env
        right[i] = max(-1.0, min(1.0, sig_r)) * env

    return left, right


def _synth_paper_rustle(
    n_frames: int,
    peak_idx: int,
    sr: int,
    params: Mapping[str, Any],
    rng: SplitMix32,
) -> tuple[list[float], list[float]]:
    """High-passed & flutter-modulated noise texture for paper/pen/chalk foley."""
    hp_hz = _clamp_param(params, "hp_hz", 500.0, 5000.0, 1500.0)
    bp_hz = _clamp_param(params, "bp_hz", 1200.0, 9000.0, 3600.0)
    flutter_hz = _clamp_param(params, "flutter_hz", 6.0, 60.0, 20.0)
    flutter_depth = _clamp_param(params, "flutter_depth", 0.05, 0.8, 0.45)
    crispness = _clamp_param(params, "crispness", 0.1, 1.0, 0.75)
    rise_curve = _clamp_param(params, "rise_curve", 0.8, 3.5, 1.6)

    inv_sr = 1.0 / float(sr)
    two_pi = 2.0 * math.pi
    peak_s = peak_idx * inv_sr
    peak_f = max(1.0, float(peak_idx))
    tail_f = float(max(1, n_frames - peak_idx))
    fade_frames = min(int(sr * 0.006), max(1, n_frames // 8))
    crest_sigma = max(0.005, min(0.014, (n_frames * inv_sr) * 0.045))
    inv_crest_sigma2 = 1.0 / (crest_sigma * crest_sigma)

    # 1-pole high-pass coefficient + 2-pole SVF bandpass for crisp paper texture.
    rc = 1.0 / (two_pi * hp_hz)
    hp_alpha = rc / (rc + inv_sr)
    f_bp = min(0.84, 2.0 * math.sin(math.pi * min(bp_hz, sr * 0.42) * inv_sr))
    damp = 0.35 + 0.35 * (1.0 - crispness)

    prev_in_l = prev_hp_l = 0.0
    prev_in_r = prev_hp_r = 0.0
    lp_l = bp_l = 0.0
    lp_r = bp_r = 0.0
    left = [0.0] * n_frames
    right = [0.0] * n_frames

    for i in range(n_frames):
        t = i * inv_sr
        if i <= peak_idx:
            u = i / peak_f
            base_env = u ** rise_curve
        else:
            v = (i - peak_idx) / tail_f
            base_env = math.exp(-3.2 * v) * (1.0 - v)

        # Flutter peaks cleanly at t == peak_s (cos(0) = 1.0) so texture reinforces apex.
        dt = t - peak_s
        flutter = (1.0 - flutter_depth) + flutter_depth * (
            0.5 + 0.5 * math.cos(two_pi * flutter_hz * dt)
        )
        crest = 0.60 + 0.40 * math.exp(-(dt * dt) * inv_crest_sigma2)
        env = base_env * flutter * crest * _tail_fade(i, n_frames, fade_frames)

        raw_c = rng.next_bipolar()
        raw_s = rng.next_bipolar()
        in_l = raw_c + 0.22 * raw_s
        in_r = raw_c - 0.22 * raw_s

        hp_l = hp_alpha * (prev_hp_l + in_l - prev_in_l)
        prev_in_l = in_l
        prev_hp_l = hp_l

        hp_r = hp_alpha * (prev_hp_r + in_r - prev_in_r)
        prev_in_r = in_r
        prev_hp_r = hp_r

        svf_h_l = hp_l - lp_l - damp * bp_l
        bp_l += f_bp * svf_h_l
        lp_l += f_bp * bp_l

        svf_h_r = hp_r - lp_r - damp * bp_r
        bp_r += f_bp * svf_h_r
        lp_r += f_bp * bp_r

        tex_l = (1.0 - crispness) * bp_l + crispness * hp_l
        tex_r = (1.0 - crispness) * bp_r + crispness * hp_r
        left[i] = math.tanh(tex_l * 2.1) * env
        right[i] = math.tanh(tex_r * 2.1) * env

    return left, right


def _normalize_and_measure_pcm16(
    left: list[float],
    right: list[float],
    sr: int,
) -> tuple[bytes, int]:
    """Normalize stereo floats to ``_TARGET_PEAK_LEVEL``, pack PCM16, and measure peak ms."""
    n_frames = len(left)
    max_abs = 0.0
    for i in range(n_frames):
        lv = abs(left[i])
        rv = abs(right[i])
        if lv > max_abs:
            max_abs = lv
        if rv > max_abs:
            max_abs = rv

    scale = (_TARGET_PEAK_LEVEL / max_abs) if max_abs > 1e-9 else 0.0
    pcm_ints: list[int] = [0] * (n_frames * 2)
    peak_sample_idx = 0
    best_pcm_abs = -1

    for i in range(n_frames):
        sl = max(-32767, min(32767, int(round(left[i] * scale * 32767.0))))
        sr_val = max(-32767, min(32767, int(round(right[i] * scale * 32767.0))))
        pcm_ints[i * 2] = sl
        pcm_ints[i * 2 + 1] = sr_val
        mag = max(abs(sl), abs(sr_val))
        if mag > best_pcm_abs:
            best_pcm_abs = mag
            peak_sample_idx = i

    measured_peak_ms = int(round((peak_sample_idx * 1000.0) / float(sr)))
    pcm_bytes = struct.pack(f"<{len(pcm_ints)}h", *pcm_ints)
    return pcm_bytes, measured_peak_ms


def _write_pcm16_stereo_wav_atomic(output_wav: Path, pcm_bytes: bytes, sr: int) -> Path:
    if output_wav.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {output_wav}")
    parent_dir = output_wav.parent.resolve()
    out_path = parent_dir / output_wav.name
    if out_path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink output path: {out_path}")
    parent_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(
        prefix=f".{out_path.stem}_",
        suffix=".wav",
        dir=str(parent_dir),
    )
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(FOLEY_CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_bytes)
        os.replace(tmp_path, out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _parse_manifest_int(
    entry: Mapping[str, Any],
    key: str,
    default: int,
    sfx_id: str,
) -> int:
    if key not in entry:
        return default
    raw = entry[key]
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Invalid {key}={raw!r} for {sfx_id!r}")
    if isinstance(raw, float) and not math.isfinite(raw):
        raise ValueError(f"Invalid {key}={raw!r} for {sfx_id!r}")
    try:
        return int(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {key}={raw!r} for {sfx_id!r}") from exc


_SYNTH_DISPATCH = {
    "whoosh": _synth_whoosh,
    "pop_click": _synth_pop_click,
    "footstep": _synth_footstep,
    "impact_boom": _synth_impact_boom,
    "cash_chime": _synth_cash_chime,
    "ui_glitch_beep": _synth_ui_glitch_beep,
    "paper_rustle": _synth_paper_rustle,
}


def synthesize_foley_wav(
    sfx_id: str,
    output_wav: Path | str,
    *,
    seed: int = 42,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministically synthesize a 48 kHz stereo PCM16 WAV for a manifest ``sfx_id``."""
    clean_id = validate_audio_asset_id(sfx_id)
    entry = get_sfx_manifest_entry(clean_id, manifest_path=manifest_path)
    if entry is None:
        raise ValueError(f"Unknown SFX manifest id: {clean_id!r}")

    synth_kind = str(entry.get("synth_kind", "")).strip()
    if synth_kind not in _SUPPORTED_SYNTH_KIND_SET:
        raise ValueError(
            f"Unsupported synth_kind {synth_kind!r} for {clean_id!r}; "
            f"expected one of {SUPPORTED_SYNTH_KINDS}"
        )

    duration_ms = _parse_manifest_int(entry, "duration_ms", 200, clean_id)
    if not (60 <= duration_ms <= 1400):
        raise ValueError(f"Invalid duration_ms={duration_ms} for {clean_id!r} (expected 60..1400)")

    transient_peak_offset_ms = _parse_manifest_int(entry, "transient_peak_offset_ms", 0, clean_id)
    if transient_peak_offset_ms < 0 or transient_peak_offset_ms >= duration_ms:
        raise ValueError(
            f"Invalid transient_peak_offset_ms={transient_peak_offset_ms} for {clean_id!r}"
        )

    raw_params = entry.get("params")
    params: Mapping[str, Any] = raw_params if isinstance(raw_params, Mapping) else {}

    sr = FOLEY_SAMPLE_RATE_HZ
    n_frames = max(1, int(round((duration_ms / 1000.0) * sr)))
    peak_idx = max(0, min(n_frames - 1, int(round((transient_peak_offset_ms / 1000.0) * sr))))
    rng = SplitMix32(_derive_seed(clean_id, seed))

    synth_fn = _SYNTH_DISPATCH[synth_kind]
    left, right = synth_fn(n_frames, peak_idx, sr, params, rng)
    pcm_bytes, measured_peak_ms = _normalize_and_measure_pcm16(left, right, sr)
    written_path = _write_pcm16_stereo_wav_atomic(Path(output_wav), pcm_bytes, sr)

    return {
        "path": str(written_path),
        "sfx_id": clean_id,
        "category": str(entry.get("category", "")),
        "synth_kind": synth_kind,
        "sample_rate": sr,
        "channels": FOLEY_CHANNELS,
        "duration_ms": duration_ms,
        "transient_peak_offset_ms": transient_peak_offset_ms,
        "measured_peak_offset_ms": measured_peak_ms,
    }
