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
import threading
import wave
from array import array
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

_np: Any = None
try:
    _np = importlib.import_module("numpy")
except ImportError:  # pragma: no cover - optional extra
    _np = None

SFX_DECODE_CACHE_MAX_BYTES: int = 64 * 1024 * 1024  # 64 MiB LRU decode cache ceiling
_MAX_LIMITER_CEILING: float = 10.0  # +20 dBFS upper bound; prevents float32 limiter overflow

_SfxCacheKey = tuple[Path, int, int, int, int, int, int]

# Key: (resolved_path, st_dev, st_ino, st_mtime_ns, st_ctime_ns, st_size, sample_rate)
#   -> (interleaved_f32, reached_eof, nbytes)
_SFX_DECODE_CACHE: OrderedDict[_SfxCacheKey, tuple[array[float], bool, int]] = OrderedDict()
_SFX_DECODE_CACHE_BYTES: int = 0
_SFX_DECODE_CACHE_LOCK = threading.Lock()

__all__ = [
    "SFX_DECODE_CACHE_MAX_BYTES",
    "align_and_mix_sfx_bus",
    "align_sfx_cues",
    "clear_sfx_decode_cache",
    "compute_stereo_pan_gains",
    "detect_drum_onsets_pcm16",
    "mix_sfx_bus",
    "pocket_lock_sfx_cues",
    "register_sfx_cache_with_governor",
    "write_float32_stereo_wav",
]


def clear_sfx_decode_cache() -> None:
    """Clear the bounded 64 MiB SFX LRU decode cache."""
    global _SFX_DECODE_CACHE_BYTES
    with _SFX_DECODE_CACHE_LOCK:
        _SFX_DECODE_CACHE.clear()
        _SFX_DECODE_CACHE_BYTES = 0


def register_sfx_cache_with_governor(
    governor: Any,
    *,
    name: str = "sfx_decode_cache",
) -> bool:
    """Register ``clear_sfx_decode_cache`` with a ``ResourceGovernor`` eviction registry."""
    register_fn = getattr(governor, "register_evictable_cache", None)
    if callable(register_fn):
        register_fn(name, clear_sfx_decode_cache)
        return True
    return False


def compute_stereo_pan_gains(pan: float) -> tuple[float, float]:
    """Compute 0 dB center-compensated constant-power stereo balance gains.

    For ``pan`` in ``[-1.0, 1.0]``:
      - ``L = cos(max(0.0, pan) * pi / 2.0)``
      - ``R = cos(max(0.0, -pan) * pi / 2.0)``
    At ``pan == 0.0``, both channels are unity (``1.0, 1.0`` -> 0 dB center).
    """
    val = float(pan)
    if not math.isfinite(val):
        val = 0.0
    clamped = max(-1.0, min(1.0, val))
    if clamped >= 1.0:
        return (0.0, 1.0)
    if clamped <= -1.0:
        return (1.0, 0.0)
    left = math.cos(max(0.0, clamped) * (math.pi * 0.5))
    right = math.cos(max(0.0, -clamped) * (math.pi * 0.5))
    return (left, right)


_IEEE_FLOAT_SUBFORMAT_GUID = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_PCM_SUBFORMAT_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


def _read_wav_interleaved_f32_native(
    path: Path,
    target_sr: int,
    *,
    max_frames: int | None = None,
) -> array[float] | None:
    """Decode standard PCM or IEEE float32 WAV into interleaved float32 array without FFmpeg."""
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
            if fmt_tag == 0xFFFE and len(cbody) >= 40:
                subfmt_guid = cbody[24:40]
                if subfmt_guid == _IEEE_FLOAT_SUBFORMAT_GUID:
                    fmt_tag = 3
                elif subfmt_guid == _PCM_SUBFORMAT_GUID:
                    fmt_tag = 1
        elif cid == b"data":
            raw_audio = cbody
            break
        pos += 8 + csize + (csize & 1)

    if sr != target_sr or channels not in (1, 2) or not raw_audio:
        return None

    out = array("f")
    frame_limit = max(0, int(max_frames)) if max_frames is not None else None
    if frame_limit == 0:
        return out

    if fmt_tag == 1 and bits == 16:
        step = 2 * channels
        if len(raw_audio) % step != 0:
            raise ValueError(
                f"Truncated or misaligned PCM16 WAV frame data in '{path}': "
                f"{len(raw_audio)} bytes is not a multiple of {step}-byte frame"
            )
        usable = len(raw_audio)
        if frame_limit is not None:
            usable = min(usable, frame_limit * step)
        scale = 1.0 / 32768.0
        if channels == 1:
            for (mono,) in struct.iter_unpack("<h", raw_audio[:usable]):
                v = mono * scale
                out.append(v)
                out.append(v)
        else:
            for left_s, right_s in struct.iter_unpack("<hh", raw_audio[:usable]):
                out.append(left_s * scale)
                out.append(right_s * scale)
        return out

    if fmt_tag == 3 and bits == 32:
        step = 4 * channels
        if len(raw_audio) % step != 0:
            raise ValueError(
                f"Truncated or misaligned float32 WAV frame data in '{path}': "
                f"{len(raw_audio)} bytes is not a multiple of {step}-byte frame"
            )
        usable = len(raw_audio)
        if frame_limit is not None:
            usable = min(usable, frame_limit * step)
        if channels == 1:
            for (mono,) in struct.iter_unpack("<f", raw_audio[:usable]):
                v = float(mono)
                out.append(v)
                out.append(v)
        elif sys.byteorder == "little":
            out.frombytes(raw_audio[:usable])
        else:
            for left_f, right_f in struct.iter_unpack("<ff", raw_audio[:usable]):
                out.append(float(left_f))
                out.append(float(right_f))
        return out

    if fmt_tag == 1 and bits in (8, 32):
        step = (bits // 8) * channels
        if len(raw_audio) % step != 0:
            raise ValueError(
                f"Truncated or misaligned PCM{bits} WAV frame data in '{path}': "
                f"{len(raw_audio)} bytes is not a multiple of {step}-byte frame"
            )
        with wave.open(str(path), "rb") as wf:
            n_frames = wf.getnframes()
            if frame_limit is not None:
                n_frames = min(n_frames, frame_limit)
            frames = wf.readframes(n_frames)
        if len(frames) % step != 0:
            raise ValueError(
                f"Truncated or misaligned PCM{bits} WAV read in '{path}': "
                f"{len(frames)} bytes is not a multiple of {step}-byte frame"
            )
        if bits == 8:
            if channels == 1:
                for b in frames:
                    v = (b - 128) / 128.0
                    out.append(v)
                    out.append(v)
            else:
                for idx in range(0, len(frames), 2):
                    out.append((frames[idx] - 128) / 128.0)
                    out.append((frames[idx + 1] - 128) / 128.0)
            return out
        if bits == 32:
            scale32 = 1.0 / 2147483648.0
            if channels == 1:
                for (mono,) in struct.iter_unpack("<i", frames):
                    v = mono * scale32
                    out.append(v)
                    out.append(v)
            else:
                for left_i, right_i in struct.iter_unpack("<ii", frames):
                    out.append(left_i * scale32)
                    out.append(right_i * scale32)
            return out

    return None


def _decode_audio_interleaved_f32(
    path: str | Path,
    *,
    sample_rate: int = 48000,
    max_frames: int | None = None,
) -> array[float]:
    """Decode audio to bounded interleaved float32 array at ``sample_rate``."""
    if isinstance(sample_rate, bool) or int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    sr = int(sample_rate)
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"SFX cue audio file not found: {src}")
    if max_frames is not None and int(max_frames) <= 0:
        return array("f")

    native = _read_wav_interleaved_f32_native(src, sr, max_frames=max_frames)
    if native is not None:
        return native

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"FFmpeg is required to resample/decode '{src.name}' to {sr}Hz stereo float32"
        )
    limit_args: list[str] = []
    if max_frames is not None and max_frames > 0:
        # Pad -t slightly so FFmpeg never stops 1 frame short on non-integer frame durations.
        limit_args = ["-t", f"{(max_frames + 2) / float(sr):.6f}"]
    proc = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(src),
            *limit_args,
            "-ar",
            str(sr),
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
    if len(raw) % 8 != 0:
        raise ValueError(
            f"Misaligned stereo float32 stream decoded from '{src}': "
            f"{len(raw)} bytes is not a multiple of 8"
        )
    usable = len(raw)
    if max_frames is not None:
        usable = min(usable, max(0, int(max_frames)) * 8)
    arr = array("f")
    if sys.byteorder == "little":
        arr.frombytes(raw[:usable])
    else:
        for left_v, right_v in struct.iter_unpack("<ff", raw[:usable]):
            arr.append(float(left_v))
            arr.append(float(right_v))
    return arr


def _get_cached_cue_f32(
    cue_path: Path,
    *,
    sample_rate: int,
    needed_frames: int,
) -> array[float]:
    """Decode or fetch an SFX cue from the 64 MiB LRU decode cache."""
    global _SFX_DECODE_CACHE_BYTES

    st = cue_path.stat()
    cache_key: _SfxCacheKey = (
        cue_path,
        st.st_dev,
        st.st_ino,
        st.st_mtime_ns,
        st.st_ctime_ns,
        st.st_size,
        sample_rate,
    )

    with _SFX_DECODE_CACHE_LOCK:
        cached = _SFX_DECODE_CACHE.get(cache_key)
        if cached is not None:
            cached_arr, reached_eof, _nbytes = cached
            if reached_eof or (len(cached_arr) // 2) >= needed_frames:
                _SFX_DECODE_CACHE.move_to_end(cache_key)
                return cached_arr

    decoded = _decode_audio_interleaved_f32(
        cue_path, sample_rate=sample_rate, max_frames=needed_frames
    )
    if len(decoded) % 2 != 0:
        raise ValueError(
            f"Decoded stereo cue '{cue_path}' has odd interleaved sample count: {len(decoded)}"
        )
    reached_eof = (len(decoded) // 2) < needed_frames
    entry_bytes = len(decoded) * decoded.itemsize
    max_bytes = max(0, int(SFX_DECODE_CACHE_MAX_BYTES))

    with _SFX_DECODE_CACHE_LOCK:
        # Never cache a cue larger than budget, and never pop/evict existing entries for it.
        if entry_bytes <= max_bytes:
            prev = _SFX_DECODE_CACHE.get(cache_key)
            if prev is not None:
                prev_arr, prev_eof, prev_bytes = prev
                prev_frames = len(prev_arr) // 2
                cur_frames = len(decoded) // 2
                if prev_eof or prev_frames >= cur_frames:
                    _SFX_DECODE_CACHE.move_to_end(cache_key)
                    return prev_arr
                _SFX_DECODE_CACHE.pop(cache_key)
                _SFX_DECODE_CACHE_BYTES -= prev_bytes

            while _SFX_DECODE_CACHE and (_SFX_DECODE_CACHE_BYTES + entry_bytes) > max_bytes:
                _evicted_key, (_ev_arr, _ev_eof, ev_bytes) = _SFX_DECODE_CACHE.popitem(last=False)
                _SFX_DECODE_CACHE_BYTES -= ev_bytes
            _SFX_DECODE_CACHE[cache_key] = (decoded, reached_eof, entry_bytes)
            _SFX_DECODE_CACHE_BYTES += entry_bytes

    return decoded


def write_float32_stereo_wav(
    output_wav: str | Path,
    samples: list[tuple[float, float]] | array[float] | Any,
    *,
    sample_rate: int = 48000,
) -> Path:
    """Atomically write a 2-channel IEEE float32 WAV (``format_tag=3``) at ``sample_rate``."""
    if isinstance(sample_rate, bool) or int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    sr = int(sample_rate)
    out_path = Path(output_wav).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    channels = 2
    bits_per_sample = 32
    block_align = channels * (bits_per_sample // 8)
    byte_rate = sr * block_align

    if isinstance(samples, array):
        f32_arr = samples if samples.typecode == "f" else array("f", samples)
        if len(f32_arr) % 2 != 0:
            raise ValueError(
                f"Interleaved stereo float32 array must have even sample count, got {len(f32_arr)}"
            )
        if sys.byteorder != "little":
            tmp_arr = array("f", f32_arr)
            tmp_arr.byteswap()
            pcm_bytes = tmp_arr.tobytes()
        else:
            pcm_bytes = f32_arr.tobytes()
    elif _np is not None:
        try:
            arr = _np.asarray(samples, dtype="<f4")
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Stereo float32 samples must be a valid (N, 2) or even-length numeric sequence"
            ) from exc
        if arr.ndim > 2 or (arr.ndim == 2 and arr.shape[1] != 2) or (arr.size % 2 != 0):
            raise ValueError(
                "Stereo float32 samples must have shape (N, 2) or even interleaved length, "
                f"got shape {getattr(arr, 'shape', None)}"
            )
        pcm_bytes = b"" if arr.size == 0 else arr.reshape(-1, 2).tobytes()
    else:
        seq = list(samples)
        if not seq:
            pcm_bytes = b""
        elif isinstance(seq[0], (int, float)) and not isinstance(seq[0], bool):
            if len(seq) % 2 != 0:
                raise ValueError(
                    f"Interleaved stereo sample sequence must have even length, got {len(seq)}"
                )
            n_frames = len(seq) // 2
            buf = bytearray(n_frames * 8)
            for idx in range(n_frames):
                struct.pack_into(
                    "<ff", buf, idx * 8, float(seq[idx * 2]), float(seq[idx * 2 + 1])
                )
            pcm_bytes = bytes(buf)
        else:
            buf = bytearray(len(seq) * 8)
            for idx, frame in enumerate(seq):
                if isinstance(frame, (str, bytes, bytearray)) or not hasattr(frame, "__len__"):
                    raise ValueError(
                        f"Stereo sample frame at index {idx} must be a (left, right) pair"
                    )
                if len(frame) != 2:
                    raise ValueError(
                        f"Stereo sample frame at index {idx} must have 2 channels, got {len(frame)}"
                    )
                struct.pack_into("<ff", buf, idx * 8, float(frame[0]), float(frame[1]))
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
        sr,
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


def _accumulate_sfx_cue_numpy(
    np_mod: Any,
    bus: Any,
    cached_arr: array[float],
    start_idx: int,
    lo: int,
    play_end: int,
    fade_len: int,
    gain_l: float,
    gain_r: float,
) -> None:
    """Mix a single decoded cue slice into the NumPy float32 bus with NaN/Inf scrubbing."""
    seg_len = play_end - lo
    seg = np_mod.asarray(cached_arr[lo * 2 : play_end * 2], dtype=np_mod.float32).reshape(-1, 2)
    seg = np_mod.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)
    if fade_len > 0:
        env = np_mod.ones(seg_len, dtype=np_mod.float32)
        env[:fade_len] = np_mod.arange(1, fade_len + 1, dtype=np_mod.float32) / np_mod.float32(
            fade_len
        )
        env[seg_len - fade_len :] = np_mod.arange(
            fade_len, 0, -1, dtype=np_mod.float32
        ) / np_mod.float32(fade_len)
        seg = seg * env[:, None]
    gains = np_mod.asarray([gain_l, gain_r], dtype=np_mod.float32)
    dst_start = start_idx + lo
    dst_end = start_idx + play_end
    bus[dst_start:dst_end] += seg * gains


def _finalize_sfx_bus_numpy(np_mod: Any, bus: Any, ceiling: float) -> Any:
    """Scrub non-finite samples and apply in-place float32 tanh soft-limiting (0 extra f64)."""
    inv_ceiling = 1.0 / ceiling
    ndarray_cls = getattr(np_mod, "ndarray", None)
    if ndarray_cls is not None and isinstance(bus, ndarray_cls):
        np_mod.nan_to_num(bus, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        bus *= np_mod.float32(inv_ceiling)
        np_mod.tanh(bus, out=bus)
        bus *= np_mod.float32(ceiling)
        np_mod.nan_to_num(bus, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return bus
    # Lightweight stub NumPy fallback (e.g. unit-test _MiniNdArray without out= ufuncs).
    cleaned = np_mod.nan_to_num(bus, nan=0.0, posinf=0.0, neginf=0.0)
    limited = ceiling * np_mod.tanh(cleaned * inv_ceiling)
    return np_mod.nan_to_num(limited, nan=0.0, posinf=0.0, neginf=0.0)


def _accumulate_sfx_cue_python(
    bus: array[float],
    cached_arr: array[float],
    start_idx: int,
    lo: int,
    play_end: int,
    fade_len: int,
    gain_l: float,
    gain_r: float,
) -> None:
    """Mix a single decoded cue slice into the pure-Python float32 bus."""
    for i in range(lo, play_end):
        env = 1.0
        if fade_len > 0:
            if i < lo + fade_len:
                env = (i - lo + 1) / float(fade_len)
            elif i >= play_end - fade_len:
                env = (play_end - i) / float(fade_len)
        s_l = cached_arr[i * 2]
        s_r = cached_arr[i * 2 + 1]
        if not math.isfinite(s_l):
            s_l = 0.0
        if not math.isfinite(s_r):
            s_r = 0.0
        base = (start_idx + i) * 2
        bus[base] += s_l * env * gain_l
        bus[base + 1] += s_r * env * gain_r


def _finalize_sfx_bus_python(bus: array[float], ceiling: float) -> array[float]:
    """Scrub non-finite samples and apply tanh soft-limiting in float64 before float32 store."""
    inv_ceiling = 1.0 / ceiling
    for idx in range(len(bus)):
        val = bus[idx]
        if not math.isfinite(val):
            val = 0.0
        out_val = ceiling * math.tanh(val * inv_ceiling)
        bus[idx] = out_val if math.isfinite(out_val) else 0.0
        if not math.isfinite(bus[idx]):
            bus[idx] = 0.0
    return bus


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number, got boolean {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def mix_sfx_bus(
    cues: Iterable[Mapping[str, Any] | Any],
    *,
    total_duration_ms: float | int,
    output_wav: str | Path,
    post_atempo: float = 1.0,
    sample_rate: int = 48000,
    fade_ms: float = 3.0,
    limiter_ceiling: float = 0.95,
    governor: Any | None = None,
) -> Path:
    """Mix SFX cues onto a 48 kHz float32 bus with atempo timing, de-click, pan, and limiter."""
    if governor is not None:
        register_sfx_cache_with_governor(governor)
    if isinstance(sample_rate, bool) or int(sample_rate) <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    sr = int(sample_rate)

    raw_atempo = _require_finite_float(post_atempo, "post_atempo")
    if raw_atempo <= 0.0:
        raise ValueError(f"post_atempo must be positive, got {post_atempo!r}")
    atempo = max(0.25, raw_atempo)

    raw_total_ms = _require_finite_float(total_duration_ms, "total_duration_ms")
    if raw_total_ms <= 0.0:
        raise ValueError(f"total_duration_ms must be positive, got {total_duration_ms!r}")
    effective_total_ms = max(1.0, raw_total_ms / atempo)
    total_frames = max(1, int(round((effective_total_ms / 1000.0) * sr)))

    raw_fade_ms = _require_finite_float(fade_ms, "fade_ms")
    if raw_fade_ms < 0.0:
        raise ValueError(f"fade_ms must be non-negative, got {fade_ms!r}")
    fade_frames_target = max(0, int(round((raw_fade_ms / 1000.0) * sr)))

    raw_ceiling = _require_finite_float(limiter_ceiling, "limiter_ceiling")
    if raw_ceiling <= 0.0 or raw_ceiling > _MAX_LIMITER_CEILING:
        raise ValueError(
            f"limiter_ceiling must be in (0, {_MAX_LIMITER_CEILING}], got {limiter_ceiling!r}"
        )
    ceiling = max(0.05, raw_ceiling)

    # First pass: validate lightweight cue timing/gain metadata only (zero audio buffers held).
    cue_specs: list[tuple[Path, int, int, float, float]] = []
    max_needed_by_path: dict[Path, int] = {}

    for cue in cues:
        raw_path = _extract_cue_field(cue, "path")
        if raw_path is None:
            continue
        raw_beat_start = _extract_cue_field(cue, "beat_start_ms", 0.0)
        beat_start_ms = _require_finite_float(
            0.0 if raw_beat_start is None else raw_beat_start, "beat_start_ms"
        )
        raw_offset = _extract_cue_field(cue, "offset_ms", 0.0)
        offset_ms = _require_finite_float(0.0 if raw_offset is None else raw_offset, "offset_ms")
        raw_transient = _extract_cue_field(cue, "transient_peak_offset_ms", 0.0)
        transient_peak_offset_ms = _require_finite_float(
            0.0 if raw_transient is None else raw_transient,
            "transient_peak_offset_ms",
        )
        if transient_peak_offset_ms < 0.0:
            raise ValueError(
                f"transient_peak_offset_ms must be non-negative, got {raw_transient!r}"
            )
        effective_start_ms = (beat_start_ms + offset_ms) / atempo
        if transient_peak_offset_ms > 0.0:
            effective_start_ms = max(0.0, effective_start_ms - transient_peak_offset_ms)
        start_idx = int(round((effective_start_ms / 1000.0) * sr))
        if start_idx >= total_frames:
            continue

        cue_path = Path(raw_path).resolve()
        needed_frames = max(1, total_frames - start_idx)
        prev_max = max_needed_by_path.get(cue_path, 0)
        if needed_frames > prev_max:
            max_needed_by_path[cue_path] = needed_frames

        raw_gain_db = _extract_cue_field(cue, "gain_db", 0.0)
        try:
            gain_db = float(0.0 if raw_gain_db is None else raw_gain_db)
        except (TypeError, ValueError, OverflowError):
            gain_db = 0.0
        if not math.isfinite(gain_db):
            gain_db = 0.0
        gain_db = max(-120.0, min(60.0, gain_db))

        raw_pan = _extract_cue_field(cue, "pan", 0.0)
        pan = float(0.0 if raw_pan is None else raw_pan)
        pan_l, pan_r = compute_stereo_pan_gains(pan)

        gain_lin = math.pow(10.0, gain_db / 20.0)
        gain_l = gain_lin * pan_l
        gain_r = gain_lin * pan_r
        cue_specs.append((cue_path, start_idx, needed_frames, gain_l, gain_r))

    np_mod = _np
    bus: Any = (
        np_mod.zeros((total_frames, 2), dtype=np_mod.float32)
        if np_mod is not None
        else array("f", [0.0]) * (total_frames * 2)
    )
    max_cache_bytes = max(0, int(SFX_DECODE_CACHE_MAX_BYTES))

    # Second pass: decode and immediately mix each cue so superseded/evicted buffers are freed.
    for cue_path, start_idx, needed_frames, gain_l, gain_r in cue_specs:
        # When an asset is reused and its longest needed prefix fits in the LRU budget, decode
        # that prefix once up-front instead of repeatedly decoding growing prefixes.
        shared_max = max_needed_by_path.get(cue_path, needed_frames)
        decode_frames = (
            shared_max
            if shared_max > needed_frames and (shared_max * 8) <= max_cache_bytes
            else needed_frames
        )
        cached_arr: array[float] | None = _get_cached_cue_f32(
            cue_path, sample_rate=sr, needed_frames=decode_frames
        )
        try:
            n_cue = len(cached_arr) // 2
            if n_cue == 0 or start_idx + n_cue <= 0:
                continue
            lo = max(0, -start_idx)
            play_end = min(n_cue, total_frames - start_idx)
            if play_end <= lo:
                continue
            fade_len = min(fade_frames_target, (play_end - lo) // 2)
            if np_mod is not None:
                _accumulate_sfx_cue_numpy(
                    np_mod, bus, cached_arr, start_idx, lo, play_end, fade_len, gain_l, gain_r
                )
            else:
                _accumulate_sfx_cue_python(
                    bus, cached_arr, start_idx, lo, play_end, fade_len, gain_l, gain_r
                )
        finally:
            cached_arr = None

    bus_out = (
        _finalize_sfx_bus_numpy(np_mod, bus, ceiling)
        if np_mod is not None
        else _finalize_sfx_bus_python(bus, ceiling)
    )
    return write_float32_stereo_wav(output_wav, bus_out, sample_rate=sr)


def detect_drum_onsets_pcm16(
    samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int = 48000,
    frame_ms: int = 10,
    min_gap_ms: int = 120,
    sensitivity: float = 1.6,
) -> list[int]:
    """Pure-stdlib 3-band spectral-flux percussive onset detector (kinocut pocket-lock).

    Tracks half-wave rectified positive energy flux across low kick (90 Hz), mid snare
    (800 Hz), and high hi-hat/transient (5000 Hz) Goertzel bands over ``frame_ms`` frames.
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if isinstance(min_gap_ms, bool) or min_gap_ms < 0:
        raise ValueError("min_gap_ms must be non-negative")
    if not math.isfinite(sensitivity) or sensitivity <= 0.0:
        raise ValueError("sensitivity must be a positive finite float")

    if isinstance(samples, (bytes, bytearray)):
        if len(samples) % 2 != 0:
            raise ValueError("PCM16 buffer must have even byte length")
        n = len(samples) // 2
        ints = struct.unpack(f"<{n}h", samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in samples]

    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_frames = len(floats) // hop
    if n_frames < 3:
        return []

    nyquist = sample_rate * 0.5
    band_freqs = (90.0, 800.0, 5000.0)
    coeffs = [
        2.0 * math.cos(2.0 * math.pi * min(f, nyquist * 0.92) / float(sample_rate))
        for f in band_freqs
    ]

    band_energies: list[list[float]] = []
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
            row.append(math.sqrt(max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2)))
        band_energies.append(row)

    flux: list[float] = [0.0]
    for f_idx in range(1, n_frames):
        prev_e = band_energies[f_idx - 1]
        cur_e = band_energies[f_idx]
        flux.append(sum(max(0.0, c - p) for c, p in zip(cur_e, prev_e, strict=True)))

    mean_flux = sum(flux) / len(flux)
    var_flux = sum((v - mean_flux) ** 2 for v in flux) / len(flux)
    threshold = mean_flux + sensitivity * math.sqrt(var_flux)
    if threshold <= 1e-6:
        return []

    onsets_ms: list[int] = []
    last_onset = -min_gap_ms - 1
    for f_idx in range(1, n_frames - 1):
        val = flux[f_idx]
        if val >= threshold and val >= flux[f_idx - 1] and val >= flux[f_idx + 1]:
            ts_ms = round(f_idx * hop * 1000.0 / float(sample_rate))
            if ts_ms - last_onset >= min_gap_ms:
                onsets_ms.append(ts_ms)
                last_onset = ts_ms
    return onsets_ms


def pocket_lock_sfx_cues(
    cues: Sequence[Mapping[str, Any]],
    *,
    beat_onsets_ms: Sequence[int] = (),
    voice_transients_ms: Sequence[int] = (),
    max_window_ms: float = 25.0,
    clearance_ms: float = 12.0,
    max_nudge_ms: float = 15.0,
) -> list[dict[str, Any]]:
    """Pocket-lock SFX cues onto nearby beat onsets and nudge clear of vocal transients (kinocut).

    - Snaps any cue within ``+-max_window_ms`` (default 25 ms) of a drum onset onto the beat.
    - If the resulting cue sits within ``< clearance_ms`` (default 12 ms) of a vocal consonant
      transient, nudges ``offset_ms`` away by up to ``max_nudge_ms`` (default 15 ms).
    """
    if not math.isfinite(max_window_ms) or max_window_ms < 0.0:
        raise ValueError("max_window_ms must be a non-negative finite float")
    if not math.isfinite(clearance_ms) or clearance_ms < 0.0:
        raise ValueError("clearance_ms must be a non-negative finite float")
    if not math.isfinite(max_nudge_ms) or max_nudge_ms < 0.0:
        raise ValueError("max_nudge_ms must be a non-negative finite float")

    sorted_beats = sorted(int(b) for b in beat_onsets_ms)
    sorted_transients = sorted(int(t) for t in voice_transients_ms)

    adjusted: list[dict[str, Any]] = []
    for cue in cues:
        out = dict(cue)
        beat_start = float(out.get("beat_start_ms", 0.0) or 0.0)
        offset = float(out.get("offset_ms", 0.0) or 0.0)
        eff_ms = beat_start + offset

        pocket_locked = False
        if sorted_beats and max_window_ms > 0.0:
            nearest_beat = min(sorted_beats, key=lambda b: abs(b - eff_ms))
            delta = nearest_beat - eff_ms
            if abs(delta) <= max_window_ms:
                offset += delta
                eff_ms = beat_start + offset
                pocket_locked = True

        nudged_ms = 0.0
        if sorted_transients and clearance_ms > 0.0 and max_nudge_ms > 0.0:
            cur_min_dist = min(abs(eff_ms - tr) for tr in sorted_transients)
            if cur_min_dist < clearance_ms:
                lo_pos = max(0.0, eff_ms - max_nudge_ms)
                hi_pos = eff_ms + max_nudge_ms
                candidates: list[float] = [lo_pos, hi_pos]
                for tr in sorted_transients:
                    if tr + clearance_ms < lo_pos or tr - clearance_ms > hi_pos:
                        continue
                    for edge in (tr - clearance_ms, tr + clearance_ms):
                        if lo_pos <= edge <= hi_pos:
                            candidates.append(float(edge))

                # 1. Prefer a candidate clearing ALL transients (>= clearance_ms) with min |shift|.
                clear_cands = [
                    pos
                    for pos in candidates
                    if min(abs(pos - tr) for tr in sorted_transients) >= clearance_ms - 1e-9
                ]
                best_pos: float | None = None
                if clear_cands:
                    best_pos = min(
                        clear_cands, key=lambda pos: (abs(pos - eff_ms), pos < eff_ms)
                    )
                else:
                    # 2. Otherwise pick the nonnegative candidate that strictly increases clearance
                    #    over the original position; never move closer to a transient.
                    improved = [
                        (min(abs(pos - tr) for tr in sorted_transients), -abs(pos - eff_ms), pos)
                        for pos in candidates
                    ]
                    best_dist, _neg_shift, cand_pos = max(improved)
                    if best_dist > cur_min_dist + 1e-9:
                        best_pos = cand_pos

                if best_pos is not None:
                    shift = best_pos - eff_ms
                    offset += shift
                    nudged_ms = round(shift, 3)

        out["offset_ms"] = round(offset, 3)
        out["pocket_locked"] = pocket_locked
        out["nudged_ms"] = nudged_ms
        adjusted.append(out)
    return adjusted


_MAX_RIFF_CHUNKS: int = 64
_WAV_STREAM_BLOCK_BYTES: int = 65_536
_NON_WAV_BGM_EXTS: frozenset[str] = frozenset({".m4a", ".mp3", ".flac", ".ogg", ".aac"})


def _read_wav_mono_pcm16(
    wav_path: Path,
    *,
    max_seconds: float = 180.0,
    target_sr: int = 16000,
) -> tuple[bytes, int] | None:
    """Stream PCM16/PCM24/PCM32 or IEEE float32 WAV into decimated mono PCM16 with bounded RAM."""
    if not wav_path.is_file():
        return None
    if isinstance(max_seconds, bool) or not math.isfinite(float(max_seconds)):
        return None
    max_sec = float(max_seconds)
    if max_sec <= 0.0:
        return None
    if isinstance(target_sr, bool) or int(target_sr) <= 0:
        return None
    safe_target_sr = int(target_sr)

    try:
        with wav_path.open("rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            if file_size < 44:
                return None
            riff = fh.read(12)
            if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
                return None

            fmt_tag = channels = sr = bits = 0
            data_offset: int | None = None
            data_size = 0
            for _ in range(_MAX_RIFF_CHUNKS):
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                cid = hdr[:4]
                csize = struct.unpack("<I", hdr[4:8])[0]
                chunk_start = fh.tell()
                next_pos = chunk_start + csize + (csize & 1)
                if cid == b"fmt ":
                    if csize < 16 or chunk_start + 16 > file_size:
                        return None
                    fmt_bytes = fh.read(min(csize, 64))
                    if len(fmt_bytes) < 16:
                        return None
                    fmt_tag, channels, sr, _br, _ba, bits = struct.unpack("<HHIIHH", fmt_bytes[:16])
                    if fmt_tag == 0xFFFE and len(fmt_bytes) >= 40:
                        subfmt_guid = fmt_bytes[24:40]
                        if subfmt_guid == _IEEE_FLOAT_SUBFORMAT_GUID:
                            fmt_tag = 3
                        elif subfmt_guid == _PCM_SUBFORMAT_GUID:
                            fmt_tag = 1
                elif cid == b"data":
                    avail = max(0, file_size - chunk_start)
                    data_offset = chunk_start
                    data_size = min(csize, avail)
                if fmt_tag != 0 and data_offset is not None:
                    break
                if next_pos > file_size:
                    break
                fh.seek(next_pos)

            if sr <= 0 or channels not in (1, 2) or data_offset is None or data_size <= 0:
                return None
            if (fmt_tag, bits) not in {(1, 16), (1, 24), (1, 32), (3, 32)}:
                return None

            bytes_per_sample = bits // 8
            step = channels * bytes_per_sample
            max_frames = max(1, int(max_sec * sr))
            usable_frames = min(data_size // step, max_frames)
            if usable_frames <= 0:
                return None

            stride = max(1, sr // safe_target_sr)
            out_sr = max(1, int(round(sr / float(stride))))
            group_bytes = step * stride
            block_groups = max(1, _WAV_STREAM_BLOCK_BYTES // group_bytes)
            frames_per_block = block_groups * stride

            fh.seek(data_offset)
            out = array("h")
            remaining_frames = usable_frames
            acc = 0
            acc_count = 0

            while remaining_frames > 0:
                to_read_frames = min(remaining_frames, frames_per_block)
                raw = fh.read(to_read_frames * step)
                n_frames = len(raw) // step
                if n_frames <= 0:
                    break
                chunk = raw[: n_frames * step]
                remaining_frames -= n_frames

                if fmt_tag == 1 and bits == 16:
                    if channels == 1:
                        if stride == 1:
                            for (v,) in struct.iter_unpack("<h", chunk):
                                out.append(v)
                        else:
                            for (v,) in struct.iter_unpack("<h", chunk):
                                acc += v
                                acc_count += 1
                                if acc_count == stride:
                                    out.append(acc // stride)
                                    acc = 0
                                    acc_count = 0
                    elif stride == 1:
                        for l_v, r_v in struct.iter_unpack("<hh", chunk):
                            out.append((l_v + r_v) // 2)
                    else:
                        for l_v, r_v in struct.iter_unpack("<hh", chunk):
                            acc += (l_v + r_v) // 2
                            acc_count += 1
                            if acc_count == stride:
                                out.append(acc // stride)
                                acc = 0
                                acc_count = 0
                elif fmt_tag == 1 and bits == 24:
                    if channels == 1:
                        for off in range(0, len(chunk), 3):
                            s = ((chunk[off + 1] | (chunk[off + 2] << 8)) ^ 0x8000) - 0x8000
                            if stride == 1:
                                out.append(s)
                            else:
                                acc += s
                                acc_count += 1
                                if acc_count == stride:
                                    out.append(acc // stride)
                                    acc = 0
                                    acc_count = 0
                    else:
                        for off in range(0, len(chunk), 6):
                            l16 = ((chunk[off + 1] | (chunk[off + 2] << 8)) ^ 0x8000) - 0x8000
                            r16 = ((chunk[off + 4] | (chunk[off + 5] << 8)) ^ 0x8000) - 0x8000
                            s = (l16 + r16) >> 1
                            if stride == 1:
                                out.append(s)
                            else:
                                acc += s
                                acc_count += 1
                                if acc_count == stride:
                                    out.append(acc // stride)
                                    acc = 0
                                    acc_count = 0
                elif fmt_tag == 1 and bits == 32:
                    if channels == 1:
                        if stride == 1:
                            for (v,) in struct.iter_unpack("<i", chunk):
                                out.append(v >> 16)
                        else:
                            for (v,) in struct.iter_unpack("<i", chunk):
                                acc += v >> 16
                                acc_count += 1
                                if acc_count == stride:
                                    out.append(acc // stride)
                                    acc = 0
                                    acc_count = 0
                    elif stride == 1:
                        for l_v, r_v in struct.iter_unpack("<ii", chunk):
                            out.append((l_v + r_v) >> 17)
                    else:
                        for l_v, r_v in struct.iter_unpack("<ii", chunk):
                            acc += (l_v + r_v) >> 17
                            acc_count += 1
                            if acc_count == stride:
                                out.append(acc // stride)
                                acc = 0
                                acc_count = 0
                else:  # fmt_tag == 3 and bits == 32
                    if channels == 1:
                        for (v,) in struct.iter_unpack("<f", chunk):
                            s = (
                                max(-32768, min(32767, int(round(v * 32767.0))))
                                if math.isfinite(v)
                                else 0
                            )
                            if stride == 1:
                                out.append(s)
                            else:
                                acc += s
                                acc_count += 1
                                if acc_count == stride:
                                    out.append(acc // stride)
                                    acc = 0
                                    acc_count = 0
                    else:
                        for l_v, r_v in struct.iter_unpack("<ff", chunk):
                            s = (
                                max(-32768, min(32767, int(round(((l_v + r_v) * 0.5) * 32767.0))))
                                if (math.isfinite(l_v) and math.isfinite(r_v))
                                else 0
                            )
                            if stride == 1:
                                out.append(s)
                            else:
                                acc += s
                                acc_count += 1
                                if acc_count == stride:
                                    out.append(acc // stride)
                                    acc = 0
                                    acc_count = 0
            if acc_count > 0:
                out.append(acc // acc_count)
    except OSError:
        return None

    if not out:
        return None
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes(), out_sr


def _read_audio_mono_pcm16_ffmpeg(
    audio_path: Path,
    *,
    max_seconds: float = 180.0,
    target_sr: int = 16000,
) -> tuple[bytes, int] | None:
    """Bounded FFmpeg fallback decoding non-WAV/exotic BGM to mono PCM16 for onset detection."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None or not audio_path.is_file():
        return None
    if isinstance(max_seconds, bool) or not math.isfinite(float(max_seconds)):
        return None
    max_sec = min(180.0, max(0.05, float(max_seconds)))
    if isinstance(target_sr, bool) or int(target_sr) <= 0:
        return None
    sr = int(target_sr)
    max_bytes = int(math.ceil(max_sec * sr * 2))
    max_bytes -= max_bytes % 2
    if max_bytes <= 0:
        return None

    try:
        proc = subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-t",
                f"{max_sec:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-ar",
                str(sr),
                "-ac",
                "1",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
            timeout=15,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    raw = proc.stdout[:max_bytes]
    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return None
    return raw[:usable], sr


def align_sfx_cues(
    cues: Iterable[Mapping[str, Any]],
    *,
    total_duration_ms: float | int,
    bgm_wav_path: str | Path | None = None,
    voice_transients_ms: Sequence[int] = (),
    post_atempo: float = 1.0,
    max_window_ms: float = 25.0,
    clearance_ms: float = 12.0,
    max_nudge_ms: float = 15.0,
) -> list[dict[str, Any]]:
    """Detect BGM drum onsets and pocket-lock SFX cues clear of vocal transients.

    Both ``beat_onsets_ms`` (detected from BGM) and ``voice_transients_ms`` are interpreted in
    **final-timeline milliseconds** (post-atempo). When ``post_atempo != 1.0``, cues are
    projected into final-timeline ms for symmetric pocket-locking and vocal-clearance checks
    using the exact ``max_window_ms``, ``clearance_ms``, and ``max_nudge_ms`` tolerances, and
    the resulting shifts are converted back to pre-atempo ``offset_ms`` (``* atempo``).
    """
    raw_atempo = _require_finite_float(post_atempo, "post_atempo")
    if raw_atempo <= 0.0:
        raise ValueError(f"post_atempo must be positive, got {post_atempo!r}")
    atempo = max(0.25, raw_atempo)

    raw_total_ms = _require_finite_float(total_duration_ms, "total_duration_ms")
    if raw_total_ms <= 0.0:
        raise ValueError(f"total_duration_ms must be positive, got {total_duration_ms!r}")

    cue_list: list[dict[str, Any]] = [dict(cue) for cue in cues]
    beat_onsets_ms: list[int] = []
    if bgm_wav_path is not None:
        bgm_path = Path(bgm_wav_path)
        if bgm_path.is_file():
            suffix = bgm_path.suffix.lower()
            max_sec = min(180.0, max(2.0, (raw_total_ms / atempo) / 1000.0 + 1.0))
            decoded_bgm: tuple[bytes, int] | None = None
            if suffix == ".wav":
                decoded_bgm = _read_wav_mono_pcm16(bgm_path, max_seconds=max_sec)
                if decoded_bgm is None:
                    decoded_bgm = _read_audio_mono_pcm16_ffmpeg(bgm_path, max_seconds=max_sec)
            elif suffix in _NON_WAV_BGM_EXTS:
                decoded_bgm = _read_audio_mono_pcm16_ffmpeg(bgm_path, max_seconds=max_sec)
            if decoded_bgm is not None:
                pcm16_bytes, bgm_sr = decoded_bgm
                beat_onsets_ms = detect_drum_onsets_pcm16(pcm16_bytes, sample_rate=bgm_sr)

    if abs(atempo - 1.0) <= 1e-6:
        return pocket_lock_sfx_cues(
            cue_list,
            beat_onsets_ms=beat_onsets_ms,
            voice_transients_ms=voice_transients_ms,
            max_window_ms=max_window_ms,
            clearance_ms=clearance_ms,
            max_nudge_ms=max_nudge_ms,
        )

    # Project cues into final-timeline ms with offset_ms=0 so delta_final has zero round-trip drift.
    proxy_cues: list[dict[str, float]] = []
    orig_offsets: list[float] = []
    for cue in cue_list:
        orig_beat = float(cue.get("beat_start_ms", 0.0) or 0.0)
        orig_off = float(cue.get("offset_ms", 0.0) or 0.0)
        orig_offsets.append(orig_off)
        proxy_cues.append(
            {
                "beat_start_ms": (orig_beat + orig_off) / atempo,
                "offset_ms": 0.0,
            }
        )

    locked_proxies = pocket_lock_sfx_cues(
        proxy_cues,
        beat_onsets_ms=beat_onsets_ms,
        voice_transients_ms=voice_transients_ms,
        max_window_ms=max_window_ms,
        clearance_ms=clearance_ms,
        max_nudge_ms=max_nudge_ms,
    )
    aligned: list[dict[str, Any]] = []
    for orig_cue, orig_off, locked in zip(cue_list, orig_offsets, locked_proxies, strict=True):
        out = dict(orig_cue)
        delta_final = float(locked["offset_ms"])
        out["offset_ms"] = (
            round(orig_off + delta_final * atempo, 3) if delta_final != 0.0 else round(orig_off, 3)
        )
        out["pocket_locked"] = bool(locked["pocket_locked"])
        out["nudged_ms"] = float(locked["nudged_ms"])
        aligned.append(out)
    return aligned


def align_and_mix_sfx_bus(
    cues: Iterable[Mapping[str, Any]],
    *,
    total_duration_ms: float | int,
    output_wav: str | Path,
    bgm_wav_path: str | Path | None = None,
    voice_transients_ms: Sequence[int] = (),
    post_atempo: float = 1.0,
    sample_rate: int = 48000,
    fade_ms: float = 3.0,
    limiter_ceiling: float = 0.95,
    governor: Any | None = None,
    max_window_ms: float = 25.0,
    clearance_ms: float = 12.0,
    max_nudge_ms: float = 15.0,
    mix_fn: Callable[..., Path] | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Detect BGM drum onsets, pocket-lock SFX cues clear of vocal transients, and mix bus.

    Both ``beat_onsets_ms`` (from BGM) and ``voice_transients_ms`` are final-timeline ms.
    """
    aligned_cues = align_sfx_cues(
        cues,
        total_duration_ms=total_duration_ms,
        bgm_wav_path=bgm_wav_path,
        voice_transients_ms=voice_transients_ms,
        post_atempo=post_atempo,
        max_window_ms=max_window_ms,
        clearance_ms=clearance_ms,
        max_nudge_ms=max_nudge_ms,
    )
    mixer = mix_sfx_bus if mix_fn is None else mix_fn
    out_path = mixer(
        aligned_cues,
        total_duration_ms=total_duration_ms,
        output_wav=output_wav,
        post_atempo=post_atempo,
        sample_rate=sample_rate,
        fade_ms=fade_ms,
        limiter_ceiling=limiter_ceiling,
        governor=governor,
    )
    return out_path, aligned_cues
