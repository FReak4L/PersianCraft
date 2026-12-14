"""Isolated CPU ONNX vocal/accompaniment separation worker (htdemucs.onnx, zero PyTorch).

Contract for ``HRSadeghi/demucs-onnx`` (``htdemucs.onnx``):
- Input:  ``mix: float32[1, 2, 343980]`` (44.1 kHz stereo float32 in ``[-1, 1]``, ~7.8s chunk)
- Output: ``stems: float32[1, 4, 2, 343980]`` with stem order
  ``[0]=drums, [1]=bass, [2]=other, [3]=vocals``

Invoked as an isolated subprocess:
    python -m persiancraft.workers.demucs_sep \
        --input <wav> --output-dir <dir> --model <htdemucs.onnx>
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import importlib
import io
import json
import math
import os
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import wave
from pathlib import Path
from typing import Any

DEMUCS_SAMPLE_RATE: int = 44100
DEMUCS_CHANNELS: int = 2
DEMUCS_CHUNK_SAMPLES: int = 343_980
DEMUCS_STEM_ORDER: tuple[str, str, str, str] = ("drums", "bass", "other", "vocals")
DEMUCS_OVERLAP_RATIO: float = 0.25
DEMUCS_MAX_DECODED_FRAMES: int = DEMUCS_SAMPLE_RATE * 300
_MAX_NATIVE_WAV_BYTES: int = 100 * 1024 * 1024

_IEEE_FLOAT_SUBFORMAT_GUID = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_PCM_SUBFORMAT_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"

__all__ = [
    "DEMUCS_CHANNELS",
    "DEMUCS_CHUNK_SAMPLES",
    "DEMUCS_MAX_DECODED_FRAMES",
    "DEMUCS_OVERLAP_RATIO",
    "DEMUCS_SAMPLE_RATE",
    "DEMUCS_STEM_ORDER",
    "DemucsOnnxSeparator",
    "build_demucs_session_options",
    "separate_stereo_array",
]


def _try_import_numpy() -> Any | None:
    try:
        return importlib.import_module("numpy")
    except ImportError:
        return None


def _trim_process_memory() -> bool:
    """Run Python GC and best-effort glibc malloc_trim(0) to return arena pages to OS."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = getattr(libc, "malloc_trim", None)
        if trim_fn is not None:
            return bool(trim_fn(0))
    except (OSError, AttributeError):
        pass
    return False


def _validate_path(
    raw_path: Path | str,
    *,
    label: str,
    allowed_root: Path | None = None,
) -> Path:
    raw_str = str(raw_path)
    if not raw_str.strip() or "\x00" in raw_str:
        raise ValueError(f"{label} path must be non-empty and free of NUL bytes")
    path_obj = Path(raw_str)
    if ".." in path_obj.parts:
        raise ValueError(f"{label} path traversal '..' rejected: {raw_str!r}")
    resolved = path_obj.resolve()
    if allowed_root is not None:
        root_resolved = Path(allowed_root).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"{label} path '{resolved}' escapes allowed root '{root_resolved}'"
            )
    return resolved


def build_demucs_session_options(
    ort_module: Any = None,
    *,
    intra_op_num_threads: int = 2,
) -> Any:
    """Create CPU-safe ONNX SessionOptions (no arena, no mem pattern, <=2 intra threads)."""
    if isinstance(intra_op_num_threads, bool) or not (1 <= int(intra_op_num_threads) <= 2):
        raise ValueError("intra_op_num_threads must be 1 or 2 for VPS CPU ceilings")

    runtime = ort_module
    if runtime is None:
        try:
            runtime = importlib.import_module("onnxruntime")
        except ImportError:
            runtime = None

    threads = int(intra_op_num_threads)
    if runtime is not None and hasattr(runtime, "SessionOptions"):
        opts = runtime.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        return opts

    return {
        "enable_cpu_mem_arena": False,
        "enable_mem_pattern": False,
        "intra_op_num_threads": threads,
        "inter_op_num_threads": 1,
    }


def _clamp_sample(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    if v > 1.0:
        return 1.0
    if v < -1.0:
        return -1.0
    return v


def _validate_max_decoded_frames(max_decoded_frames: int) -> int:
    if (
        isinstance(max_decoded_frames, bool)
        or not isinstance(max_decoded_frames, int)
        or max_decoded_frames <= 0
    ):
        raise ValueError(
            f"max_decoded_frames must be a positive integer, got {max_decoded_frames!r}"
        )
    return max_decoded_frames


def _read_wav_44k_stereo_native(
    path: Path,
    np_mod: Any | None,
    *,
    max_decoded_frames: int = DEMUCS_MAX_DECODED_FRAMES,
) -> Any | None:
    """Decode 44.1 kHz mono/stereo PCM16/PCM32/f32 WAV into (2, T) float32 without FFmpeg."""
    frame_limit = _validate_max_decoded_frames(max_decoded_frames)
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    if st.st_size > _MAX_NATIVE_WAV_BYTES:
        raise ValueError(
            f"WAV file '{path.name}' ({st.st_size} bytes) exceeds "
            f"{_MAX_NATIVE_WAV_BYTES}-byte native read limit"
        )
    with path.open("rb") as fh:
        data = fh.read(_MAX_NATIVE_WAV_BYTES + 1)
    if len(data) > _MAX_NATIVE_WAV_BYTES:
        raise ValueError(
            f"WAV file '{path.name}' ({len(data)} bytes) exceeds "
            f"{_MAX_NATIVE_WAV_BYTES}-byte native read limit"
        )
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
                subfmt = cbody[24:40]
                if subfmt == _IEEE_FLOAT_SUBFORMAT_GUID:
                    fmt_tag = 3
                elif subfmt == _PCM_SUBFORMAT_GUID:
                    fmt_tag = 1
        elif cid == b"data":
            raw_audio = cbody
            break
        pos += 8 + csize + (csize & 1)

    if sr != DEMUCS_SAMPLE_RATE or channels not in (1, 2):
        return None
    if not raw_audio:
        return np_mod.zeros((2, 0), dtype=np_mod.float32) if np_mod is not None else [[], []]

    if (fmt_tag == 1 and bits == 16) or (fmt_tag in (1, 3) and bits == 32):
        bytes_per_sample = bits // 8
        step = bytes_per_sample * channels
        num_frames = len(raw_audio) // step
        if num_frames > frame_limit:
            raise ValueError(
                f"Decoded audio '{path.name}' ({num_frames} frames) exceeds "
                f"max_decoded_frames limit ({frame_limit})"
            )

    if np_mod is not None:
        if fmt_tag == 1 and bits == 16:
            step = 2 * channels
            usable = (len(raw_audio) // step) * step
            arr = (
                np_mod.frombuffer(raw_audio[:usable], dtype="<i2").astype(np_mod.float32)
                / 32768.0
            )
        elif fmt_tag == 3 and bits == 32:
            step = 4 * channels
            usable = (len(raw_audio) // step) * step
            arr = np_mod.frombuffer(raw_audio[:usable], dtype="<f4").astype(np_mod.float32)
        elif fmt_tag == 1 and bits == 32:
            step = 4 * channels
            usable = (len(raw_audio) // step) * step
            arr = (
                np_mod.frombuffer(raw_audio[:usable], dtype="<i4").astype(np_mod.float32)
                / 2147483648.0
            )
        else:
            return None
        stereo = np_mod.stack([arr, arr], axis=0) if channels == 1 else arr.reshape(-1, 2).T
        return np_mod.clip(np_mod.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)

    # Pure-Python decode fallback when NumPy extra is not installed.
    left: list[float] = []
    right: list[float] = []
    if fmt_tag == 1 and bits == 16:
        step = 2 * channels
        usable = (len(raw_audio) // step) * step
        scale = 1.0 / 32768.0
        if channels == 1:
            for (s,) in struct.iter_unpack("<h", raw_audio[:usable]):
                v = _clamp_sample(s * scale)
                left.append(v)
                right.append(v)
        else:
            for s_l, s_r in struct.iter_unpack("<hh", raw_audio[:usable]):
                left.append(_clamp_sample(s_l * scale))
                right.append(_clamp_sample(s_r * scale))
        return [left, right]
    if fmt_tag == 3 and bits == 32:
        step = 4 * channels
        usable = (len(raw_audio) // step) * step
        if channels == 1:
            for (f,) in struct.iter_unpack("<f", raw_audio[:usable]):
                v = _clamp_sample(float(f))
                left.append(v)
                right.append(v)
        else:
            for f_l, f_r in struct.iter_unpack("<ff", raw_audio[:usable]):
                left.append(_clamp_sample(float(f_l)))
                right.append(_clamp_sample(float(f_r)))
        return [left, right]
    if fmt_tag == 1 and bits == 32:
        step = 4 * channels
        usable = (len(raw_audio) // step) * step
        scale32 = 1.0 / 2147483648.0
        if channels == 1:
            for (s,) in struct.iter_unpack("<i", raw_audio[:usable]):
                v = _clamp_sample(s * scale32)
                left.append(v)
                right.append(v)
        else:
            for s_l, s_r in struct.iter_unpack("<ii", raw_audio[:usable]):
                left.append(_clamp_sample(s_l * scale32))
                right.append(_clamp_sample(s_r * scale32))
        return [left, right]
    return None


def _decode_audio_to_44k_stereo_f32(
    path: Path,
    np_mod: Any | None,
    *,
    max_decoded_frames: int = DEMUCS_MAX_DECODED_FRAMES,
    timeout_s: float = 120.0,
) -> Any:
    """Decode any audio file into (2, T) float32 normalized to [-1, 1] at 44.1 kHz."""
    frame_limit = _validate_max_decoded_frames(max_decoded_frames)
    try:
        native = _read_wav_44k_stereo_native(path, np_mod, max_decoded_frames=frame_limit)
    except ValueError as exc:
        if "native read limit" not in str(exc):
            raise
        native = None
    if native is not None:
        return native

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            f"FFmpeg is required to resample '{path.name}' to {DEMUCS_SAMPLE_RATE} Hz stereo"
        )
    frame_bytes = DEMUCS_CHANNELS * 4  # stereo f32le = 8 bytes/frame
    max_raw_bytes = frame_limit * frame_bytes
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-v",
        "error",
        "-max_alloc",
        "67108864",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(path),
        "-ar",
        str(DEMUCS_SAMPLE_RATE),
        "-ac",
        str(DEMUCS_CHANNELS),
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw_buf = bytearray()
    with tempfile.SpooledTemporaryFile(max_size=65536) as stderr_file:
        proc = subprocess.Popen(  # noqa: S603
            cmd,
            stdout=subprocess.PIPE,
            stderr=stderr_file,
            shell=False,
        )
        assert proc.stdout is not None
        deadline = time.monotonic() + float(timeout_s)
        exceeded = False
        timed_out = False
        try:
            stdout_fd: int | None
            try:
                stdout_fd = proc.stdout.fileno()
            except (AttributeError, OSError, io.UnsupportedOperation):
                stdout_fd = None

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                if stdout_fd is not None:
                    ready, _, _ = select.select([stdout_fd], [], [], min(remaining, 0.5))
                    if not ready:
                        if proc.poll() is not None:
                            # Process exited; drain any remaining buffered bytes.
                            chunk = os.read(stdout_fd, 65536)
                            if not chunk:
                                break
                        else:
                            continue
                    else:
                        chunk = os.read(stdout_fd, 65536)
                        if not chunk:
                            break
                else:
                    chunk = proc.stdout.read(65536)
                    if not chunk:
                        break
                raw_buf.extend(chunk)
                if len(raw_buf) > max_raw_bytes:
                    exceeded = True
                    break

            if exceeded or timed_out:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.SubprocessError):
                    proc.wait(timeout=5.0)
            else:
                remaining_wait = max(0.1, deadline - time.monotonic())
                try:
                    proc.wait(timeout=remaining_wait)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    with contextlib.suppress(OSError):
                        proc.kill()
                    with contextlib.suppress(subprocess.SubprocessError):
                        proc.wait(timeout=5.0)
        finally:
            with contextlib.suppress(OSError):
                proc.stdout.close()
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(subprocess.SubprocessError):
                    proc.wait(timeout=5.0)

        if exceeded:
            raise ValueError(
                f"Decoded audio '{path.name}' exceeds max_decoded_frames limit "
                f"({frame_limit} frames / {max_raw_bytes} decoded f32 bytes)"
            )
        if timed_out:
            raise RuntimeError(f"FFmpeg timed out decoding '{path}' after {timeout_s:.0f}s")
        if proc.returncode != 0:
            stderr_file.seek(0)
            err = stderr_file.read(8192).decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"FFmpeg failed decoding '{path}': {err}")

    usable = (len(raw_buf) // frame_bytes) * frame_bytes
    if usable == 0:
        return np_mod.zeros((2, 0), dtype=np_mod.float32) if np_mod is not None else [[], []]
    if np_mod is not None:
        interleaved = np_mod.frombuffer(raw_buf[:usable], dtype="<f4").reshape(-1, 2)
        stereo = interleaved.T.astype(np_mod.float32, copy=True)
        return np_mod.clip(np_mod.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    left: list[float] = []
    right: list[float] = []
    for f_l, f_r in struct.iter_unpack("<ff", raw_buf[:usable]):
        left.append(_clamp_sample(float(f_l)))
        right.append(_clamp_sample(float(f_r)))
    return [left, right]


def _fsync_dir(dir_path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(str(dir_path), flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _encode_stereo_pcm16_wav_bytes(stereo_f32: Any, np_mod: Any | None) -> bytes:
    """Encode a (2, T) float32 stereo array as 44.1 kHz 16-bit PCM RIFF/WAVE bytes."""
    if np_mod is not None:
        arr = np_mod.asarray(stereo_f32, dtype=np_mod.float32)
        if arr.ndim != 2 or arr.shape[0] != 2:
            raise ValueError(f"Expected stereo shape (2, T), got {arr.shape}")
        clipped = np_mod.clip(np_mod.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        pcm_bytes = np_mod.round(clipped.T * 32767.0).astype("<i2").tobytes()
    else:
        if not isinstance(stereo_f32, (list, tuple)) or len(stereo_f32) != 2:
            raise ValueError("Expected stereo sequence of 2 channels [left, right]")
        left_ch, right_ch = stereo_f32[0], stereo_f32[1]
        n = min(len(left_ch), len(right_ch))
        buf_pcm = bytearray(n * 4)
        for i in range(n):
            lv = max(-32768, min(32767, round(_clamp_sample(float(left_ch[i])) * 32767.0)))
            rv = max(-32768, min(32767, round(_clamp_sample(float(right_ch[i])) * 32767.0)))
            struct.pack_into("<hh", buf_pcm, i * 4, lv, rv)
        pcm_bytes = bytes(buf_pcm)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(DEMUCS_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(DEMUCS_SAMPLE_RATE)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _write_stereo_pcm16_wav_atomic(target_path: Path, stereo_f32: Any, np_mod: Any | None) -> Path:
    """Atomically write a (2, T) float32 stereo array as a 44.1 kHz 16-bit PCM WAV file."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _encode_stereo_pcm16_wav_bytes(stereo_f32, np_mod)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}_", suffix=".wav", dir=str(target_path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def _publish_stem_pair_atomic(
    out_dir: Path,
    vocals: Any,
    accompaniment: Any,
    np_mod: Any | None,
) -> tuple[Path, Path, Path]:
    """Publish both stems together via a versioned directory + single atomic manifest switch.

    If writing either stem fails (e.g. ENOSPC), the staging directory is removed and any
    previously published stem pair and manifest in ``out_dir`` remain untouched and coherent.

    Returns ``(vocals_path, accomp_path, manifest_path)``. The manifest identifies the current
    generation; superseded ``run_*`` directories are intentionally retained on commit so concurrent
    readers holding returned paths are never unlinked mid-read, and callers own cleanup of older
    generations once no readers remain.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    generation = uuid.uuid4().hex[:12]
    stage_dir = out_dir / f".stage_{generation}"
    published_dir = out_dir / f"run_{generation}"
    manifest_path = out_dir / "stems_manifest.json"
    promoted = False
    tmp_manifest: Path | None = None
    try:
        stage_dir.mkdir(mode=0o700)
        _write_stereo_pcm16_wav_atomic(stage_dir / "vocals.wav", vocals, np_mod)
        _write_stereo_pcm16_wav_atomic(stage_dir / "accompaniment.wav", accompaniment, np_mod)
        with contextlib.suppress(OSError):
            _fsync_dir(stage_dir)

        os.replace(stage_dir, published_dir)
        promoted = True
        with contextlib.suppress(OSError):
            _fsync_dir(out_dir)

        vocals_path = published_dir / "vocals.wav"
        accomp_path = published_dir / "accompaniment.wav"
        manifest_payload = {
            "generation": generation,
            "vocals_relpath": f"{published_dir.name}/vocals.wav",
            "accompaniment_relpath": f"{published_dir.name}/accompaniment.wav",
            "vocals_path": str(vocals_path),
            "accompaniment_path": str(accomp_path),
        }
        manifest_bytes = json.dumps(
            manifest_payload, sort_keys=True, ensure_ascii=False, indent=2
        ).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=".stems_manifest_", suffix=".json", dir=str(out_dir)
        )
        tmp_manifest = Path(tmp_name)
        with os.fdopen(fd, "wb") as fh:
            fh.write(manifest_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_manifest, manifest_path)
        tmp_manifest = None
        with contextlib.suppress(OSError):
            _fsync_dir(out_dir)
        return vocals_path, accomp_path, manifest_path
    except Exception:
        if tmp_manifest is not None:
            with contextlib.suppress(OSError):
                tmp_manifest.unlink(missing_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
        if promoted:
            shutil.rmtree(published_dir, ignore_errors=True)
        raise


def _build_overlap_window_py(
    chunk_samples: int,
    *,
    fade_samples: int,
    fade_in: bool,
    fade_out: bool,
) -> list[float]:
    window = [1.0] * chunk_samples
    if fade_samples <= 0:
        return window
    eff_fade = min(fade_samples, chunk_samples // 2)
    if eff_fade <= 0:
        return window
    ramp_in = [
        0.5 * (1.0 - math.cos(math.pi * (i + 0.5) / float(eff_fade))) for i in range(eff_fade)
    ]
    if fade_in:
        window[:eff_fade] = ramp_in
    if fade_out:
        window[-eff_fade:] = list(reversed(ramp_in))
    return window


def _build_overlap_window_np(
    chunk_samples: int,
    *,
    fade_samples: int,
    fade_in: bool,
    fade_out: bool,
    np_mod: Any,
) -> Any:
    """Build a unity-interior Hann-tapered overlap-add weight window."""
    window = np_mod.ones((chunk_samples,), dtype=np_mod.float32)
    if fade_samples <= 0:
        return window
    eff_fade = min(fade_samples, chunk_samples // 2)
    if eff_fade <= 0:
        return window
    t = (np_mod.arange(eff_fade, dtype=np_mod.float32) + 0.5) / float(eff_fade)
    ramp_in = 0.5 * (1.0 - np_mod.cos(math.pi * t))
    if fade_in:
        window[:eff_fade] = ramp_in
    if fade_out:
        window[-eff_fade:] = ramp_in[::-1]
    return window


def _resolve_input_name(session: Any) -> str:
    get_inputs = getattr(session, "get_inputs", None)
    if callable(get_inputs):
        with contextlib.suppress(Exception):
            inputs = get_inputs()
            if inputs and getattr(inputs[0], "name", None):
                return str(inputs[0].name)
    return "mix"


def _compute_chunk_starts(total_frames: int, chunk_len: int, hop: int) -> list[int]:
    if total_frames <= chunk_len:
        return [0]
    if hop >= chunk_len:
        return list(range(0, total_frames, hop))
    starts: list[int] = []
    pos = 0
    while pos < total_frames:
        starts.append(pos)
        if pos + chunk_len >= total_frames:
            break
        pos += hop
    return starts


def _check_pre_conversion_frame_limit(mix_stereo_f32: Any, frame_limit: int) -> None:
    """Reject oversized sized stereo inputs BEFORE full-track NumPy/list conversion allocates."""
    raw_shape = getattr(mix_stereo_f32, "shape", None)
    if isinstance(raw_shape, tuple) and len(raw_shape) == 2:
        try:
            n_frames = int(raw_shape[1])
        except (TypeError, ValueError):
            n_frames = -1
        if n_frames > frame_limit:
            raise ValueError(
                f"Input audio length ({n_frames} frames) exceeds "
                f"max_decoded_frames limit ({frame_limit})"
            )
        return
    if isinstance(mix_stereo_f32, (list, tuple)) and len(mix_stereo_f32) == DEMUCS_CHANNELS:
        ch0, ch1 = mix_stereo_f32[0], mix_stereo_f32[1]
        if hasattr(ch0, "__len__") and hasattr(ch1, "__len__"):
            len0 = len(ch0)
            len1 = len(ch1)
            if max(len0, len1) > frame_limit:
                raise ValueError(
                    f"Input audio length ({max(len0, len1)} frames) exceeds "
                    f"max_decoded_frames limit ({frame_limit})"
                )


def separate_stereo_array(
    mix_stereo_f32: Any,
    session: Any,
    *,
    chunk_samples: int = DEMUCS_CHUNK_SAMPLES,
    overlap: float = DEMUCS_OVERLAP_RATIO,
    max_decoded_frames: int = DEMUCS_MAX_DECODED_FRAMES,
) -> tuple[Any, Any, int]:
    """Separate (2, T) 44.1 kHz stereo float32 mix into (vocals, accompaniment, chunks_processed).

    Uses Hann-tapered sliding-window overlap-add across bounded track lengths so both inference
    chunks (343,980 samples ~= 7.8s for htdemucs.onnx) and full-track accumulators stay within
    VPS RAM ceilings.
    """
    if isinstance(chunk_samples, bool) or int(chunk_samples) <= 0:
        raise ValueError(f"chunk_samples must be a positive integer, got {chunk_samples!r}")
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, (int, float))
        or not math.isfinite(float(overlap))
        or not (0.0 <= float(overlap) < 0.5)
    ):
        raise ValueError(f"overlap must be in [0.0, 0.5), got {overlap!r}")
    frame_limit = _validate_max_decoded_frames(max_decoded_frames)
    _check_pre_conversion_frame_limit(mix_stereo_f32, frame_limit)

    np_mod = _try_import_numpy()
    chunk_len = int(chunk_samples)
    hop = max(1, int(round(chunk_len * (1.0 - float(overlap)))))
    fade_samples = max(0, chunk_len - hop)
    input_name = _resolve_input_name(session)

    if np_mod is not None:
        mix = np_mod.asarray(mix_stereo_f32, dtype=np_mod.float32)
        if mix.ndim != 2 or mix.shape[0] != DEMUCS_CHANNELS:
            raise ValueError(f"mix_stereo_f32 must have shape (2, T), got {mix.shape}")
        total_frames = int(mix.shape[1])
        if total_frames > frame_limit:
            raise ValueError(
                f"Input audio length ({total_frames} frames) exceeds "
                f"max_decoded_frames limit ({frame_limit})"
            )
        if total_frames == 0:
            empty = np_mod.zeros((2, 0), dtype=np_mod.float32)
            return empty, empty.copy(), 0

        starts = _compute_chunk_starts(total_frames, chunk_len, hop)
        vocals_acc = np_mod.zeros((2, total_frames), dtype=np_mod.float32)
        accomp_acc = np_mod.zeros((2, total_frames), dtype=np_mod.float32)
        weight_acc = np_mod.zeros((total_frames,), dtype=np_mod.float32)

        for idx, start in enumerate(starts):
            end = min(total_frames, start + chunk_len)
            seg = mix[:, start:end]
            seg_len = seg.shape[1]

            chunk_in = np_mod.zeros((1, DEMUCS_CHANNELS, chunk_len), dtype=np_mod.float32)
            chunk_in[0, :, :seg_len] = seg

            outputs = session.run(None, {input_name: chunk_in})
            if not outputs:
                raise RuntimeError("htdemucs.onnx returned empty outputs")
            stems = np_mod.asarray(outputs[0], dtype=np_mod.float32)
            if (
                stems.ndim != 4
                or stems.shape[0] < 1
                or stems.shape[1] < 4
                or stems.shape[2] < DEMUCS_CHANNELS
                or stems.shape[3] < seg_len
            ):
                raise RuntimeError(
                    f"Unexpected htdemucs.onnx output shape {stems.shape}; "
                    f"expected (>=1, >=4, >={DEMUCS_CHANNELS}, >={seg_len})"
                )

            drums = stems[0, 0, :DEMUCS_CHANNELS, :seg_len]
            bass = stems[0, 1, :DEMUCS_CHANNELS, :seg_len]
            other = stems[0, 2, :DEMUCS_CHANNELS, :seg_len]
            vocals = stems[0, 3, :DEMUCS_CHANNELS, :seg_len]
            accomp = drums + bass + other

            win = _build_overlap_window_np(
                chunk_len,
                fade_samples=fade_samples,
                fade_in=(idx > 0),
                fade_out=(idx < len(starts) - 1),
                np_mod=np_mod,
            )[:seg_len]
            vocals_acc[:, start:end] += vocals * win[None, :]
            accomp_acc[:, start:end] += accomp * win[None, :]
            weight_acc[start:end] += win

        inv_w = 1.0 / np_mod.maximum(weight_acc, np_mod.float32(1e-8))
        vocals_out = np_mod.clip(vocals_acc * inv_w[None, :], -1.0, 1.0)
        accomp_out = np_mod.clip(accomp_acc * inv_w[None, :], -1.0, 1.0)
        return vocals_out, accomp_out, len(starts)

    # Pure-Python overlap-add path when NumPy extra is absent.
    if not isinstance(mix_stereo_f32, (list, tuple)) or len(mix_stereo_f32) != DEMUCS_CHANNELS:
        raise ValueError("mix_stereo_f32 must be a 2-channel sequence [left, right]")
    left_in = [float(x) for x in mix_stereo_f32[0]]
    right_in = [float(x) for x in mix_stereo_f32[1]]
    if len(left_in) != len(right_in):
        raise ValueError("Stereo channels must have matching frame counts")
    total_frames = len(left_in)
    if total_frames > frame_limit:
        raise ValueError(
            f"Input audio length ({total_frames} frames) exceeds "
            f"max_decoded_frames limit ({frame_limit})"
        )
    if total_frames == 0:
        return [[], []], [[], []], 0

    starts = _compute_chunk_starts(total_frames, chunk_len, hop)
    vocals_acc_py = [[0.0] * total_frames, [0.0] * total_frames]
    accomp_acc_py = [[0.0] * total_frames, [0.0] * total_frames]
    weight_acc_py = [0.0] * total_frames

    for idx, start in enumerate(starts):
        end = min(total_frames, start + chunk_len)
        seg_len = end - start
        pad_len = chunk_len - seg_len
        chunk_l = left_in[start:end] + ([0.0] * pad_len)
        chunk_r = right_in[start:end] + ([0.0] * pad_len)
        chunk_in_py = [[chunk_l, chunk_r]]

        outputs = session.run(None, {input_name: chunk_in_py})
        if not outputs:
            raise RuntimeError("htdemucs.onnx returned empty outputs")
        stems_py = outputs[0]
        if (
            not isinstance(stems_py, (list, tuple))
            or len(stems_py) < 1
            or not isinstance(stems_py[0], (list, tuple))
            or len(stems_py[0]) < 4
            or any(
                not isinstance(stems_py[0][s], (list, tuple))
                or len(stems_py[0][s]) < DEMUCS_CHANNELS
                or any(
                    not isinstance(stems_py[0][s][ch], (list, tuple))
                    or len(stems_py[0][s][ch]) < seg_len
                    for ch in range(DEMUCS_CHANNELS)
                )
                for s in range(4)
            )
        ):
            raise RuntimeError(
                f"Unexpected htdemucs.onnx output structure; expected [>=1][>=4][>=2][>={seg_len}]"
            )
        batch0 = stems_py[0]
        win_py = _build_overlap_window_py(
            chunk_len,
            fade_samples=fade_samples,
            fade_in=(idx > 0),
            fade_out=(idx < len(starts) - 1),
        )
        for offset in range(seg_len):
            w = win_py[offset]
            dst = start + offset
            weight_acc_py[dst] += w
            for ch in range(DEMUCS_CHANNELS):
                acc_val = (
                    float(batch0[0][ch][offset])
                    + float(batch0[1][ch][offset])
                    + float(batch0[2][ch][offset])
                )
                voc_val = float(batch0[3][ch][offset])
                accomp_acc_py[ch][dst] += acc_val * w
                vocals_acc_py[ch][dst] += voc_val * w

    for i in range(total_frames):
        inv = 1.0 / max(weight_acc_py[i], 1e-8)
        for ch in range(DEMUCS_CHANNELS):
            vocals_acc_py[ch][i] = _clamp_sample(vocals_acc_py[ch][i] * inv)
            accomp_acc_py[ch][i] = _clamp_sample(accomp_acc_py[ch][i] * inv)
    return vocals_acc_py, accomp_acc_py, len(starts)


class DemucsOnnxSeparator:
    """Isolated CPU ONNX HTDemucs vocal/accompaniment separator (zero PyTorch)."""

    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        ort_module: Any = None,
        intra_op_num_threads: int = 2,
        chunk_samples: int = DEMUCS_CHUNK_SAMPLES,
        overlap: float = DEMUCS_OVERLAP_RATIO,
        max_decoded_frames: int = DEMUCS_MAX_DECODED_FRAMES,
    ) -> None:
        if (
            isinstance(intra_op_num_threads, bool)
            or not isinstance(intra_op_num_threads, int)
            or intra_op_num_threads not in (1, 2)
        ):
            raise ValueError(
                f"intra_op_num_threads must be 1 or 2, got {intra_op_num_threads!r}"
            )
        if (
            isinstance(chunk_samples, bool)
            or not isinstance(chunk_samples, int)
            or chunk_samples <= 0
        ):
            raise ValueError(f"chunk_samples must be a positive integer, got {chunk_samples!r}")
        if (
            isinstance(overlap, bool)
            or not isinstance(overlap, (int, float))
            or not math.isfinite(float(overlap))
            or not (0.0 <= float(overlap) < 0.5)
        ):
            raise ValueError(f"overlap must be in [0.0, 0.5), got {overlap!r}")
        self.max_decoded_frames = _validate_max_decoded_frames(max_decoded_frames)
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self._ort_module = ort_module
        self.intra_op_num_threads = intra_op_num_threads
        self.chunk_samples = chunk_samples
        self.overlap = float(overlap)

    def build_subprocess_cmd(
        self,
        input_wav: Path | str,
        output_dir: Path | str,
        *,
        model_path: Path | str | None = None,
        python_bin: Path | str | None = None,
    ) -> list[str]:
        """Build a shell=False isolated subprocess command for demucs_sep."""
        resolved_model = model_path if model_path is not None else self.model_path
        if resolved_model is None or not str(resolved_model).strip():
            raise ValueError("model_path is required for DemucsOnnxSeparator")
        in_str = str(input_wav)
        out_str = str(output_dir)
        model_str = str(resolved_model)
        for label, raw in (
            ("input_wav", in_str),
            ("output_dir", out_str),
            ("model_path", model_str),
        ):
            if not raw.strip() or "\x00" in raw or ".." in Path(raw).parts:
                raise ValueError(f"Unsafe {label} path rejected: {raw!r}")
        py = str(python_bin) if python_bin is not None else sys.executable
        return [
            py,
            "-m",
            "persiancraft.workers.demucs_sep",
            f"--input={in_str}",
            f"--output-dir={out_str}",
            f"--model={model_str}",
            f"--threads={self.intra_op_num_threads}",
            f"--overlap={self.overlap!r}",
            f"--chunk-samples={self.chunk_samples}",
            f"--max-decoded-frames={self.max_decoded_frames}",
        ]

    def build_subprocess_env(self) -> dict[str, str]:
        """Return memory-safe CPU thread environment variables for isolated worker execution."""
        return {
            "PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA": "1",
            "OMP_NUM_THREADS": str(self.intra_op_num_threads),
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

    def separate_file(
        self,
        input_wav: Path | str,
        output_dir: Path | str,
        *,
        model_path: Path | str | None = None,
        allowed_input_root: Path | None = None,
        allowed_output_root: Path | None = None,
        allowed_model_root: Path | None = None,
    ) -> dict[str, Any]:
        """Separate an audio file into atomic ``vocals.wav`` and ``accompaniment.wav`` outputs."""
        raw_model = model_path if model_path is not None else self.model_path
        if raw_model is None:
            raise ValueError("model_path is required to run Demucs ONNX separation")

        in_path = _validate_path(input_wav, label="input_wav", allowed_root=allowed_input_root)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input audio file not found: {in_path}")
        out_dir = _validate_path(output_dir, label="output_dir", allowed_root=allowed_output_root)
        mdl_path = _validate_path(raw_model, label="model_path", allowed_root=allowed_model_root)
        if not mdl_path.is_file():
            raise FileNotFoundError(f"HTDemucs ONNX model file not found: {mdl_path}")

        np_mod = _try_import_numpy()
        runtime = self._ort_module
        if runtime is None:
            try:
                runtime = importlib.import_module("onnxruntime")
            except ImportError as exc:
                raise RuntimeError(
                    "onnxruntime is required for Demucs ONNX vocal separation (zero PyTorch)"
                ) from exc

        sess_options = build_demucs_session_options(
            ort_module=runtime,
            intra_op_num_threads=self.intra_op_num_threads,
        )
        session: Any = None
        try:
            try:
                session = runtime.InferenceSession(
                    str(mdl_path),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"],
                )
            except TypeError:
                session = runtime.InferenceSession(str(mdl_path), sess_options=sess_options)

            mix = _decode_audio_to_44k_stereo_f32(
                in_path, np_mod, max_decoded_frames=self.max_decoded_frames
            )
            num_frames = int(mix.shape[1]) if np_mod is not None else len(mix[0])
            if num_frames <= 0:
                raise ValueError(f"Decoded input audio '{in_path.name}' contains zero frames")
            vocals, accompaniment, chunks = separate_stereo_array(
                mix,
                session,
                chunk_samples=self.chunk_samples,
                overlap=self.overlap,
                max_decoded_frames=self.max_decoded_frames,
            )
            vocals_path, accomp_path, manifest_path = _publish_stem_pair_atomic(
                out_dir, vocals, accompaniment, np_mod
            )
            return {
                "ok": True,
                "vocals_path": str(vocals_path),
                "accompaniment_path": str(accomp_path),
                "manifest_path": str(manifest_path),
                "sample_rate_hz": DEMUCS_SAMPLE_RATE,
                "channels": DEMUCS_CHANNELS,
                "num_frames": num_frames,
                "chunks_processed": chunks,
                "onnx_cpu_mem_arena": False,
                "intra_op_num_threads": self.intra_op_num_threads,
                "inter_op_num_threads": 1,
            }
        finally:
            session = None
            _trim_process_memory()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m persiancraft.workers.demucs_sep",
        description="Isolated CPU ONNX HTDemucs vocal/accompaniment separator (zero PyTorch)",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input WAV/audio path (resampled to 44.1 kHz stereo)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for atomic vocals.wav & accompaniment.wav outputs",
    )
    parser.add_argument("--model", required=True, help="Path to htdemucs.onnx model file")
    parser.add_argument(
        "--overlap",
        type=float,
        default=DEMUCS_OVERLAP_RATIO,
        help="Sliding-window overlap ratio in [0.0, 0.5) (default: 0.25)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        choices=(1, 2),
        help="ONNX intra_op_num_threads ceiling (1 or 2, default: 2)",
    )
    parser.add_argument(
        "--chunk-samples",
        type=int,
        default=DEMUCS_CHUNK_SAMPLES,
        help=f"Fixed inference chunk size in samples (default: {DEMUCS_CHUNK_SAMPLES})",
    )
    parser.add_argument(
        "--max-decoded-frames",
        type=int,
        default=DEMUCS_MAX_DECODED_FRAMES,
        help=f"Maximum decoded stereo frames allowed (default: {DEMUCS_MAX_DECODED_FRAMES})",
    )
    parser.add_argument(
        "--allowed-input-root",
        default=None,
        help="Optional root directory enforcing input path containment",
    )
    parser.add_argument(
        "--allowed-output-root",
        default=None,
        help="Optional root directory enforcing output directory containment",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA", "1")
    try:
        separator = DemucsOnnxSeparator(
            model_path=Path(args.model),
            intra_op_num_threads=args.threads,
            chunk_samples=args.chunk_samples,
            overlap=args.overlap,
            max_decoded_frames=args.max_decoded_frames,
        )
        in_root = Path(args.allowed_input_root) if args.allowed_input_root else None
        out_root = Path(args.allowed_output_root) if args.allowed_output_root else None
        result = separator.separate_file(
            Path(args.input),
            Path(args.output_dir),
            allowed_input_root=in_root,
            allowed_output_root=out_root,
        )
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
