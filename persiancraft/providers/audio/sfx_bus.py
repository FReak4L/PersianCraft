"""Pure-Python / optional-NumPy 48 kHz IEEE float32 SFX stem bus mixer."""

from __future__ import annotations

import importlib
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from array import array
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_np: Any = None
try:
    _np = importlib.import_module("numpy")
except ImportError:  # pragma: no cover - optional extra
    _np = None

__all__ = ["decode_audio_to_stereo_f32", "mix_sfx_bus", "write_float32_stereo_wav"]


def _read_wav_stereo_f32_native(path: Path, target_sr: int) -> list[tuple[float, float]] | None:
    """Decode standard PCM16 or IEEE float32 WAV at target_sr without spawning FFmpeg."""
    data = path.read_bytes()
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    pos = 12
    fmt_tag = channels = sr = bits = 0
    raw_audio = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csize = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        cbody = data[pos + 8 : pos + 8 + csize]
        if cid == b"fmt " and len(cbody) >= 16:
            fmt_tag, channels, sr, _br, _ba, bits = struct.unpack("<HHIIHH", cbody[:16])
        elif cid == b"data":
            raw_audio = cbody
            break
        pos += 8 + csize + (csize & 1)

    if sr != target_sr or channels not in (1, 2) or not raw_audio:
        return None

    out: list[tuple[float, float]] = []
    if fmt_tag == 1 and bits == 16:
        step = 2 * channels
        usable = (len(raw_audio) // step) * step
        scale = 1.0 / 32768.0
        if channels == 1:
            for (mono,) in struct.iter_unpack("<h", raw_audio[:usable]):
                v = mono * scale
                out.append((v, v))
        else:
            for left_s, right_s in struct.iter_unpack("<hh", raw_audio[:usable]):
                out.append((left_s * scale, right_s * scale))
        return out

    if fmt_tag == 3 and bits == 32:
        step = 4 * channels
        usable = (len(raw_audio) // step) * step
        if channels == 1:
            for (mono,) in struct.iter_unpack("<f", raw_audio[:usable]):
                out.append((float(mono), float(mono)))
        else:
            for left_f, right_f in struct.iter_unpack("<ff", raw_audio[:usable]):
                out.append((float(left_f), float(right_f)))
        return out

    # Also try wave stdlib for uncompressed PCM 24/32 if needed
    if fmt_tag == 1 and bits in (8, 32):
        with wave.open(str(path), "rb") as wf:
            n_frames = wf.getnframes()
            frames = wf.readframes(n_frames)
        if bits == 8:
            if channels == 1:
                for b in frames:
                    v = (b - 128) / 128.0
                    out.append((v, v))
            else:
                for idx in range(0, len(frames) - 1, 2):
                    out.append(((frames[idx] - 128) / 128.0, (frames[idx + 1] - 128) / 128.0))
            return out
        if bits == 32:
            scale32 = 1.0 / 2147483648.0
            step = 4 * channels
            usable = (len(frames) // step) * step
            if channels == 1:
                for (mono,) in struct.iter_unpack("<i", frames[:usable]):
                    v = mono * scale32
                    out.append((v, v))
            else:
                for left_i, right_i in struct.iter_unpack("<ii", frames[:usable]):
                    out.append((left_i * scale32, right_i * scale32))
            return out

    return None


def decode_audio_to_stereo_f32(
    path: str | Path,
    *,
    sample_rate: int = 48000,
) -> list[tuple[float, float]]:
    """Decode any audio file to normalized stereo float32 samples at ``sample_rate``."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"SFX cue audio file not found: {src}")

    native = _read_wav_stereo_f32_native(src, sample_rate)
    if native is not None:
        return native

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"FFmpeg is required to resample/decode '{src.name}' to {sample_rate}Hz stereo float32"
        )
    proc = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(src),
            "-ar",
            str(sample_rate),
            "-ac",
            "2",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed decoding SFX cue '{src}': {err}")
    raw = proc.stdout
    usable = (len(raw) // 8) * 8
    return [(float(l_v), float(r_v)) for l_v, r_v in struct.iter_unpack("<ff", raw[:usable])]


def write_float32_stereo_wav(
    output_wav: str | Path,
    samples: list[tuple[float, float]] | array[float] | Any,
    *,
    sample_rate: int = 48000,
) -> Path:
    """Atomically write a 2-channel IEEE float32 WAV (``format_tag=3``) at ``sample_rate``."""
    out_path = Path(output_wav).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    channels = 2
    bits_per_sample = 32
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sample_rate * block_align

    if isinstance(samples, array):
        if sys.byteorder != "little":
            tmp_arr = array("f", samples)
            tmp_arr.byteswap()
            pcm_bytes = tmp_arr.tobytes()
        else:
            pcm_bytes = samples.tobytes()
    elif _np is not None:
        arr = _np.asarray(samples, dtype="<f4")
        pcm_bytes = b"" if arr.size == 0 else arr.reshape(-1, 2).tobytes()
    else:
        buf = bytearray(len(samples) * 8)
        for idx, (left_v, right_v) in enumerate(samples):
            struct.pack_into("<ff", buf, idx * 8, float(left_v), float(right_v))
        pcm_bytes = bytes(buf)

    data_size = len(pcm_bytes)
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        3,  # WAVE_FORMAT_IEEE_FLOAT
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    fd, tmp_str = tempfile.mkstemp(
        prefix=f".{out_path.stem}_", suffix=".wav", dir=str(out_path.parent)
    )
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(header)
            fh.write(pcm_bytes)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return out_path


def _extract_cue_field(cue: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(cue, Mapping):
        return cue.get(key, default)
    return getattr(cue, key, default)


def mix_sfx_bus(
    cues: Iterable[Mapping[str, Any] | Any],
    *,
    total_duration_ms: float | int,
    output_wav: str | Path,
    post_atempo: float = 1.0,
    sample_rate: int = 48000,
    fade_ms: float = 3.0,
    limiter_ceiling: float = 0.95,
) -> Path:
    """Mix SFX cues onto a 48 kHz float32 bus with atempo timing, de-click, pan, and limiter."""
    atempo = max(0.25, float(post_atempo))
    effective_total_ms = max(1.0, float(total_duration_ms) / atempo)
    total_frames = max(1, int(round((effective_total_ms / 1000.0) * sample_rate)))

    bus = array("f", [0.0]) * (total_frames * 2)
    fade_frames_target = max(0, int(round((max(0.0, float(fade_ms)) / 1000.0) * sample_rate)))
    cache: dict[Path, list[tuple[float, float]]] = {}

    for cue in cues:
        raw_path = _extract_cue_field(cue, "path")
        if raw_path is None:
            continue
        cue_path = Path(raw_path)
        if cue_path not in cache:
            cache[cue_path] = decode_audio_to_stereo_f32(cue_path, sample_rate=sample_rate)
        cue_samples = cache[cue_path]
        n_cue = len(cue_samples)
        if n_cue == 0:
            continue

        beat_start_ms = float(_extract_cue_field(cue, "beat_start_ms", 0.0) or 0.0)
        offset_ms = float(_extract_cue_field(cue, "offset_ms", 0.0) or 0.0)
        gain_db = float(_extract_cue_field(cue, "gain_db", 0.0) or 0.0)
        pan = float(_extract_cue_field(cue, "pan", 0.0) or 0.0)
        pan = max(-1.0, min(1.0, pan))

        effective_start_ms = (beat_start_ms + offset_ms) / atempo
        start_idx = int(round((effective_start_ms / 1000.0) * sample_rate))
        if start_idx >= total_frames or start_idx + n_cue <= 0:
            continue

        gain_lin = math.pow(10.0, gain_db / 20.0)
        # Constant-power pan law: -1 -> (1, 0), 0 -> (sqrt(2)/2, sqrt(2)/2), +1 -> (0, 1)
        theta = (pan + 1.0) * (math.pi * 0.25)
        gain_l = gain_lin * math.cos(theta)
        gain_r = gain_lin * math.sin(theta)

        fade_len = min(fade_frames_target, n_cue // 2)

        lo = max(0, -start_idx)
        hi = min(n_cue, total_frames - start_idx)
        for i in range(lo, hi):
            env = 1.0
            if fade_len > 0:
                if i < fade_len:
                    env = (i + 1) / float(fade_len)
                elif i >= n_cue - fade_len:
                    env = (n_cue - i) / float(fade_len)
            s_l, s_r = cue_samples[i]
            base = (start_idx + i) * 2
            bus[base] += s_l * env * gain_l
            bus[base + 1] += s_r * env * gain_r

    ceiling = max(0.05, float(limiter_ceiling))
    inv_ceiling = 1.0 / ceiling
    for idx in range(len(bus)):
        bus[idx] = ceiling * math.tanh(bus[idx] * inv_ceiling)
    return write_float32_stereo_wav(output_wav, bus, sample_rate=sample_rate)
