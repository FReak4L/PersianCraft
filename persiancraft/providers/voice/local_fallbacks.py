"""Offline, zero-credit local VoiceProviders, VAD/DSP helpers, and Gemini Flash TTS backup."""

from __future__ import annotations

import base64
import contextlib
import ctypes
import gc
import importlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import wave
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    PluginKind,
    PluginManifest,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.persian import normalize_persian
from persiancraft.core.security import register_runtime_secret
from persiancraft.core.settings import Settings, _read_systemd_credential


def _trim_process_memory() -> bool:
    """Run Python GC and best-effort glibc malloc_trim(0) to return freed arena pages to OS."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = getattr(libc, "malloc_trim", None)
        if trim_fn is not None:
            return bool(trim_fn(0))
    except (OSError, AttributeError):
        pass
    return False


def create_onnx_session_options(ort_module: Any = None) -> Any:
    """Create ONNX SessionOptions with arena/mem-pattern disabled and 1-thread caps."""
    runtime = ort_module
    if runtime is None:
        try:
            runtime = importlib.import_module("onnxruntime")
        except ImportError:
            runtime = None

    if runtime is not None and hasattr(runtime, "SessionOptions"):
        opts = runtime.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        return opts

    return {
        "enable_cpu_mem_arena": False,
        "enable_mem_pattern": False,
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
    }


def _create_onnx_inference_session(
    model_path: Path,
    session_options: Any,
    ort_module: Any = None,
) -> Any:
    """Instantiate an ONNX InferenceSession when runtime and model file are both available."""
    runtime = ort_module
    if runtime is None:
        try:
            runtime = importlib.import_module("onnxruntime")
        except ImportError:
            return None

    if runtime is None or not hasattr(runtime, "InferenceSession"):
        return None
    if not Path(model_path).is_file():
        return None

    try:
        return runtime.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )
    except TypeError:
        return runtime.InferenceSession(str(model_path), sess_options=session_options)


def _decode_pcm16_or_floats(samples: list[float] | bytes) -> list[float]:
    """Decode signed 16-bit little-endian PCM bytes or float list into normalized floats."""
    if isinstance(samples, (bytes, bytearray, memoryview)):
        raw = bytes(samples)
        if len(raw) % 2 != 0:
            raise ValueError("PCM16 byte buffer length must be an even number of bytes")
        if not raw:
            return []
        count = len(raw) // 2
        ints = struct.unpack(f"<{count}h", raw)
        return [sample / 32768.0 for sample in ints]
    return [float(x) for x in samples]


def _frame_rms(chunk: list[float]) -> float:
    if not chunk:
        return 0.0
    energy = sum(val * val for val in chunk) / len(chunk)
    return math.sqrt(energy)


def _pcm16_frame_is_active(
    int_view: memoryview | None,
    raw_view: memoryview,
    start: int,
    end: int,
    threshold_rms: float,
) -> bool:
    frame_len = end - start
    if frame_len <= 0:
        return False
    if int_view is not None:
        sum_sq = sum(s * s for s in int_view[start:end])
    else:
        sum_sq = sum(
            sample * sample
            for (sample,) in struct.iter_unpack("<h", raw_view[start * 2 : end * 2])
        )
    return (math.sqrt(sum_sq / frame_len) / 32768.0) >= threshold_rms


def _float_frame_is_active(
    samples: Sequence[float],
    start: int,
    end: int,
    threshold_rms: float,
) -> bool:
    frame_len = end - start
    if frame_len <= 0:
        return False
    sum_sq = 0.0
    for idx in range(start, end):
        val = float(samples[idx])
        sum_sq += val * val
    return math.sqrt(sum_sq / frame_len) >= threshold_rms


def trim_silence_edges_binary_search(
    samples: Sequence[float] | bytes | bytearray | memoryview,
    sample_rate: int = 16000,
    *,
    threshold_rms: float = 0.01,
    frame_ms: int = 10,
    pad_ms: int = 20,
) -> tuple[int, int]:
    """Find leading & trailing active-speech sample bounds via early-exit edge scan.

    Scans forward from frame 0 for the first active frame and backward from the final frame
    for the last active frame (avoiding full-buffer float list allocations on PCM16 inputs),
    then applies pad_ms clamped to [0, total_samples].
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if isinstance(pad_ms, bool) or pad_ms < 0:
        raise ValueError("pad_ms must be non-negative")
    if not math.isfinite(threshold_rms) or threshold_rms < 0.0:
        raise ValueError("threshold_rms must be a finite non-negative float")

    frame_len = max(1, round(sample_rate * frame_ms / 1000.0))

    if isinstance(samples, (bytes, bytearray, memoryview)):
        mv = memoryview(samples)
        if not mv.c_contiguous:
            mv = memoryview(mv.tobytes())
        elif mv.ndim != 1 or mv.format != "B":
            try:
                mv = mv.cast("B")
            except TypeError:
                mv = memoryview(mv.tobytes())
        byte_len = len(mv)
        if byte_len % 2 != 0:
            raise ValueError("PCM16 byte buffer length must be an even number of bytes")
        total_samples = byte_len // 2
        if total_samples == 0:
            return (0, 0)

        num_frames = (total_samples + frame_len - 1) // frame_len
        if threshold_rms == 0.0:
            first_frame = 0
            last_frame = num_frames - 1
        else:
            int_view = mv.cast("h") if sys.byteorder == "little" else None
            first_frame = -1
            for idx in range(num_frames):
                start = idx * frame_len
                end = min(total_samples, start + frame_len)
                if _pcm16_frame_is_active(int_view, mv, start, end, threshold_rms):
                    first_frame = idx
                    break
            if first_frame == -1:
                return (0, 0)

            last_frame = first_frame
            for idx in range(num_frames - 1, first_frame, -1):
                start = idx * frame_len
                end = min(total_samples, start + frame_len)
                if _pcm16_frame_is_active(int_view, mv, start, end, threshold_rms):
                    last_frame = idx
                    break
    else:
        seq: Sequence[float] = samples if isinstance(samples, Sequence) else list(samples)
        total_samples = len(seq)
        if total_samples == 0:
            return (0, 0)

        num_frames = (total_samples + frame_len - 1) // frame_len
        if threshold_rms == 0.0:
            first_frame = 0
            last_frame = num_frames - 1
        else:
            first_frame = -1
            for idx in range(num_frames):
                start = idx * frame_len
                end = min(total_samples, start + frame_len)
                if _float_frame_is_active(seq, start, end, threshold_rms):
                    first_frame = idx
                    break
            if first_frame == -1:
                return (0, 0)

            last_frame = first_frame
            for idx in range(num_frames - 1, first_frame, -1):
                start = idx * frame_len
                end = min(total_samples, start + frame_len)
                if _float_frame_is_active(seq, start, end, threshold_rms):
                    last_frame = idx
                    break

    pad_samples = round(sample_rate * pad_ms / 1000.0)
    start_sample = max(0, first_frame * frame_len - pad_samples)
    end_sample = min(total_samples, (last_frame + 1) * frame_len + pad_samples)
    return (start_sample, end_sample)


@contextlib.contextmanager
def preserve_torch_num_threads() -> Generator[None]:
    """Save and restore ``torch.get_num_threads()`` if loaded (zero eager import)."""
    torch_mod = sys.modules.get("torch")
    prev_threads: int | None = None
    if torch_mod is not None and callable(getattr(torch_mod, "get_num_threads", None)):
        try:
            prev_threads = int(torch_mod.get_num_threads())
        except Exception:
            prev_threads = None
    try:
        yield
    finally:
        if (
            prev_threads is not None
            and torch_mod is not None
            and callable(getattr(torch_mod, "set_num_threads", None))
        ):
            with contextlib.suppress(Exception):
                torch_mod.set_num_threads(prev_threads)


def trim_outer_speech_edges(
    samples: Sequence[float] | bytes | bytearray | memoryview,
    sample_rate: int = 16000,
    *,
    threshold_rms: float = 0.01,
    frame_ms: int = 10,
    pad_ms: int = 30,
    edge_merge_gap_ms: int = 350,
    min_outer_speech_ms: int = 80,
) -> tuple[int, int]:
    """Trim ONLY outer leading/trailing silence while ignoring brief edge clicks.

    Combines VideoLingo's outer-edge-only trim (internal pauses stay completely intact)
    with Magerko/SilenceCutter's 350 ms gap-merge and minimum-speech click rejection so
    isolated mic pops at the start/end of a take do not defeat edge trimming.
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if isinstance(pad_ms, bool) or pad_ms < 0:
        raise ValueError("pad_ms must be non-negative")
    if isinstance(edge_merge_gap_ms, bool) or edge_merge_gap_ms < 0:
        raise ValueError("edge_merge_gap_ms must be non-negative")
    if isinstance(min_outer_speech_ms, bool) or min_outer_speech_ms < 0:
        raise ValueError("min_outer_speech_ms must be non-negative")
    if not math.isfinite(threshold_rms) or threshold_rms < 0.0:
        raise ValueError("threshold_rms must be a finite non-negative float")

    if isinstance(samples, (bytes, bytearray, memoryview)):
        floats = _decode_pcm16_or_floats(bytes(samples))
    else:
        floats = _decode_pcm16_or_floats([float(x) for x in samples])
    total_samples = len(floats)
    if total_samples == 0:
        return (0, 0)
    if threshold_rms == 0.0:
        return (0, total_samples)

    frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
    num_frames = (total_samples + frame_len - 1) // frame_len

    # Collect contiguous active-frame runs in frame indices [start_f, end_f).
    runs: list[list[int]] = []
    in_run = False
    run_start = 0
    for idx in range(num_frames):
        s = idx * frame_len
        e = min(total_samples, s + frame_len)
        active = _frame_rms(floats[s:e]) >= threshold_rms
        if active and not in_run:
            in_run = True
            run_start = idx
        elif not active and in_run:
            in_run = False
            runs.append([run_start, idx])
    if in_run:
        runs.append([run_start, num_frames])
    if not runs:
        return (0, 0)

    # Merge nearby runs separated by <= edge_merge_gap_ms (click-immune bridge).
    merge_gap_frames = round(edge_merge_gap_ms / float(frame_ms))
    merged: list[list[int]] = [list(runs[0])]
    for rs, re_idx in runs[1:]:
        if rs - merged[-1][1] <= merge_gap_frames:
            merged[-1][1] = max(merged[-1][1], re_idx)
        else:
            merged.append([rs, re_idx])

    # Drop isolated micro-clicks shorter than min_outer_speech_ms at the edges.
    min_speech_frames = (
        max(1, math.ceil(min_outer_speech_ms / float(frame_ms)))
        if min_outer_speech_ms > 0
        else 1
    )
    valid = [r for r in merged if (r[1] - r[0]) >= min_speech_frames]
    if not valid:
        # Fall back to longest run so genuine quiet short utterances are never dropped completely.
        longest = max(merged, key=lambda r: r[1] - r[0])
        valid = [longest]

    first_frame = valid[0][0]
    last_frame_end = valid[-1][1]
    pad_samples = round(sample_rate * pad_ms / 1000.0)
    start_sample = max(0, first_frame * frame_len - pad_samples)
    end_sample = min(total_samples, last_frame_end * frame_len + pad_samples)
    return (start_sample, end_sample)


def _flatten_floats(val: Any) -> list[float]:
    """Flatten a NumPy ndarray or nested Python sequence into a 1D list of floats."""
    if hasattr(val, "reshape") and hasattr(val, "tolist"):
        flat = val.reshape(-1).tolist()
        return [float(x) for x in flat]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [float(val)]
    out: list[float] = []
    if isinstance(val, (list, tuple)):
        for item in val:
            out.extend(_flatten_floats(item))
    return out


class SileroVadSegmenter:
    """2 MB MIT Silero VAD wrapper enforcing enable_cpu_mem_arena=False with ONNX + RMS fallback."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        ort_module: Any = None,
    ) -> None:
        self.license: str = "MIT"
        self.commercial_safe: bool = True
        self.model_size_mb: float = 2.0
        self.model_path: Path | None = model_path
        self._session_options: Any = create_onnx_session_options(ort_module=ort_module)
        self._session: Any = None
        if model_path is not None:
            self._session = _create_onnx_inference_session(
                model_path,
                self._session_options,
                ort_module=ort_module,
            )

    @property
    def session_options(self) -> Any:
        return self._session_options

    @property
    def session(self) -> Any:
        return self._session

    def close(self) -> None:
        self._session = None
        gc.collect()
        _trim_process_memory()

    def _detect_speech_spans_onnx(
        self,
        floats: list[float],
        *,
        sample_rate: int,
        speech_threshold: float,
        neg_threshold: float | None = None,
    ) -> list[tuple[int, int]] | None:
        """Run genuine stateful snakers4/silero-vad ONNX inference when session exposes .run()."""
        if self._session is None or not callable(getattr(self._session, "run", None)):
            return None
        if sample_rate not in (8000, 16000):
            return None

        try:
            np: Any = importlib.import_module("numpy")
        except ImportError:
            np = None

        frame_samples = 512 if sample_rate == 16000 else 256
        context_samples = 64 if sample_rate == 16000 else 32
        total_samples = len(floats)
        total_ms = round(total_samples * 1000.0 / sample_rate)
        exit_threshold = speech_threshold if neg_threshold is None else float(neg_threshold)

        num_chunks = (total_samples + frame_samples - 1) // frame_samples
        raw_spans: list[tuple[int, int]] = []
        in_speech = False
        span_start_chunk = 0

        if np is not None:
            samples_arr: Any = np.asarray(floats, dtype=np.float32)
            state: Any = np.zeros((2, 1, 128), dtype=np.float32)
            context: Any = np.zeros((context_samples,), dtype=np.float32)
            sr_val: Any = np.array(sample_rate, dtype=np.int64)
        else:
            samples_arr = None
            state = [[[0.0] * 128] for _ in range(2)]
            context = [0.0] * context_samples
            sr_val = int(sample_rate)

        for idx in range(num_chunks):
            start = idx * frame_samples
            x_in: Any
            if np is not None and samples_arr is not None:
                chunk = samples_arr[start : start + frame_samples]
                if chunk.shape[0] < frame_samples:
                    padded = np.zeros((frame_samples,), dtype=np.float32)
                    padded[: chunk.shape[0]] = chunk
                    chunk = padded
                x_in = np.concatenate((context, chunk))[None, :].astype(np.float32, copy=False)
            else:
                chunk_list = floats[start : start + frame_samples]
                if len(chunk_list) < frame_samples:
                    chunk_list = [*chunk_list, *([0.0] * (frame_samples - len(chunk_list)))]
                x_in = [[*context, *chunk_list]]

            outputs = self._session.run(
                None,
                {"input": x_in, "state": state, "sr": sr_val},
            )
            prob_flat = _flatten_floats(outputs[0])
            prob = prob_flat[0] if prob_flat else 0.0
            if len(outputs) >= 2 and outputs[1] is not None:
                state = (
                    np.asarray(outputs[1], dtype=np.float32) if np is not None else outputs[1]
                )
            if np is not None:
                context = np.asarray(x_in[0][-context_samples:], dtype=np.float32).copy()
            else:
                context = list(x_in[0][-context_samples:])

            if not in_speech and prob >= speech_threshold:
                in_speech = True
                span_start_chunk = idx
            elif in_speech and prob < exit_threshold:
                in_speech = False
                seg_start = round(span_start_chunk * frame_samples * 1000.0 / sample_rate)
                seg_end = min(total_ms, round(idx * frame_samples * 1000.0 / sample_rate))
                if seg_end > seg_start:
                    raw_spans.append((seg_start, seg_end))

        if in_speech:
            seg_start = round(span_start_chunk * frame_samples * 1000.0 / sample_rate)
            seg_end = min(total_ms, round(num_chunks * frame_samples * 1000.0 / sample_rate))
            if seg_end > seg_start:
                raw_spans.append((seg_start, seg_end))

        return raw_spans

    def detect_speech_segments(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        threshold_rms: float = 0.015,
        speech_threshold: float = 0.5,
        neg_threshold: float | None = None,
        speech_pad_ms: int = 0,
        max_speech_duration_s: float | None = None,
        min_speech_ms: int = 90,
        min_silence_ms: int = 150,
    ) -> list[dict[str, int]]:
        """Detect non-overlapping speech segments via stateful Silero ONNX or RMS fallback.

        Optional hysteresis (``neg_threshold``), midpoint-reconciled ``speech_pad_ms``, and
        longest-silence ``max_speech_duration_s`` splitting preserve Persian word-final
        voiceless consonants while staying 100% backwards-compatible under default arguments.
        """
        if isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if isinstance(frame_ms, bool) or frame_ms <= 0:
            raise ValueError("frame_ms must be a positive integer")
        if not math.isfinite(threshold_rms) or threshold_rms < 0.0:
            raise ValueError("threshold_rms must be a finite non-negative float")
        if (
            isinstance(speech_threshold, bool)
            or not isinstance(speech_threshold, (int, float))
            or not math.isfinite(float(speech_threshold))
            or not (0.0 <= float(speech_threshold) <= 1.0)
        ):
            raise ValueError("speech_threshold must be a finite float between 0.0 and 1.0")
        if neg_threshold is not None and (
            isinstance(neg_threshold, bool)
            or not isinstance(neg_threshold, (int, float))
            or not math.isfinite(float(neg_threshold))
            or not (0.0 <= float(neg_threshold) <= float(speech_threshold))
        ):
            raise ValueError(
                "neg_threshold must be a finite float in [0.0, speech_threshold]"
            )
        if isinstance(speech_pad_ms, bool) or speech_pad_ms < 0:
            raise ValueError("speech_pad_ms must be non-negative")
        if max_speech_duration_s is not None:
            if (
                isinstance(max_speech_duration_s, bool)
                or not isinstance(max_speech_duration_s, (int, float))
                or not math.isfinite(float(max_speech_duration_s))
                or float(max_speech_duration_s) <= 0.0
            ):
                raise ValueError("max_speech_duration_s must be a positive finite float")
            if round(float(max_speech_duration_s) * 1000.0) < min_speech_ms:
                raise ValueError(
                    "max_speech_duration_s must be >= min_speech_ms when both are set"
                )
        if isinstance(min_speech_ms, bool) or min_speech_ms < 0:
            raise ValueError("min_speech_ms must be non-negative")
        if isinstance(min_silence_ms, bool) or min_silence_ms < 0:
            raise ValueError("min_silence_ms must be non-negative")

        floats = _decode_pcm16_or_floats(pcm16_bytes)
        total_samples = len(floats)
        if total_samples == 0:
            return []
        total_ms = round(total_samples * 1000.0 / sample_rate)

        raw_spans = self._detect_speech_spans_onnx(
            floats,
            sample_rate=sample_rate,
            speech_threshold=float(speech_threshold),
            neg_threshold=float(neg_threshold) if neg_threshold is not None else None,
        )
        if raw_spans is None:
            frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
            num_frames = (total_samples + frame_len - 1) // frame_len
            if neg_threshold is not None and float(speech_threshold) > 0.0:
                exit_rms = threshold_rms * (float(neg_threshold) / float(speech_threshold))
            else:
                exit_rms = threshold_rms

            raw_spans = []
            in_speech = False
            span_start_frame = 0

            for idx in range(num_frames):
                start = idx * frame_len
                end = min(total_samples, start + frame_len)
                rms = _frame_rms(floats[start:end])
                if not in_speech and rms >= threshold_rms:
                    in_speech = True
                    span_start_frame = idx
                elif in_speech and rms < exit_rms:
                    in_speech = False
                    seg_start = span_start_frame * frame_ms
                    seg_end = min(total_ms, idx * frame_ms)
                    if seg_end > seg_start:
                        raw_spans.append((seg_start, seg_end))

            if in_speech:
                seg_start = span_start_frame * frame_ms
                seg_end = min(total_ms, num_frames * frame_ms)
                if seg_end > seg_start:
                    raw_spans.append((seg_start, seg_end))

        if not raw_spans:
            return []

        merged: list[list[int]] = [[raw_spans[0][0], raw_spans[0][1]]]
        for seg_start, seg_end in raw_spans[1:]:
            prev = merged[-1]
            if seg_start - prev[1] < min_silence_ms:
                prev[1] = max(prev[1], seg_end)
            else:
                merged.append([seg_start, seg_end])

        # Optional longest-silence splitting when a speech segment exceeds max_speech_duration_s.
        if max_speech_duration_s is not None:
            min_piece_ms = max(frame_ms, min_speech_ms)
            max_dur_ms = max(min_piece_ms, round(float(max_speech_duration_s) * 1000.0))
            split_merged: list[list[int]] = []
            split_frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
            for seg_start, seg_end in merged:
                cur_s = seg_start
                while (seg_end - cur_s) > max_dur_ms and (seg_end - cur_s) >= 2 * min_piece_ms:
                    win_lo = cur_s + max(min_piece_ms, max_dur_ms // 2)
                    win_hi = min(seg_end - min_piece_ms, cur_s + max_dur_ms)
                    if win_hi < win_lo:
                        # Keep both halves >= min_piece_ms so splitting preserves speech.
                        split_at = seg_end - min_piece_ms
                    elif win_hi == win_lo:
                        split_at = win_lo
                    else:
                        best_ms = win_hi
                        best_rms = float("inf")
                        f_lo = max(0, math.ceil(win_lo * sample_rate / 1000.0 / split_frame_len))
                        f_hi = max(
                            f_lo, math.floor(win_hi * sample_rate / 1000.0 / split_frame_len)
                        )
                        for f_idx in range(f_lo, f_hi + 1):
                            s_off = f_idx * split_frame_len
                            e_off = min(total_samples, s_off + split_frame_len)
                            if e_off <= s_off:
                                break
                            cand_ms = round(s_off * 1000.0 / sample_rate)
                            if cand_ms < win_lo or cand_ms > win_hi:
                                continue
                            val = _frame_rms(floats[s_off:e_off])
                            if val < best_rms:
                                best_rms = val
                                best_ms = cand_ms
                        split_at = best_ms
                    if split_at <= cur_s or split_at >= seg_end:
                        break
                    split_merged.append([cur_s, split_at])
                    cur_s = split_at
                if seg_end > cur_s:
                    split_merged.append([cur_s, seg_end])
            merged = split_merged

        # Optional Silero-style edge padding with midpoint overlap reconciliation.
        if speech_pad_ms > 0:
            padded: list[list[int]] = [
                [max(0, s - speech_pad_ms), min(total_ms, e + speech_pad_ms)]
                for s, e in merged
            ]
            for i in range(1, len(padded)):
                if padded[i - 1][1] > padded[i][0]:
                    mid = (padded[i - 1][1] + padded[i][0]) // 2
                    padded[i - 1][1] = mid
                    padded[i][0] = mid
            merged = padded

        return [
            {"start_ms": start_ms, "end_ms": end_ms}
            for start_ms, end_ms in merged
            if (end_ms - start_ms) >= min_speech_ms
        ]


_TINY_AVA_INLINE_TAG_RE = re.compile(r"\[[^\[\]\n]{1,80}\]")
_TINY_AVA_SAMPLE_RATE_HZ: int = 24000
_WAV_PCM_SUBFORMAT_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_WAV_IEEE_FLOAT_SUBFORMAT_GUID = (
    b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
)

_TINY_AVA_DEFAULT_SYMBOLS: tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    " ",
    # Persian & Arabic letters + ZWNJ + diacritics
    "ا",
    "آ",
    "أ",
    "إ",
    "ب",
    "پ",
    "ت",
    "ث",
    "ج",
    "چ",
    "ح",
    "خ",
    "د",
    "ذ",
    "ر",
    "ز",
    "ژ",
    "س",
    "ش",
    "ص",
    "ض",
    "ط",
    "ظ",
    "ع",
    "غ",
    "ف",
    "ق",
    "ک",
    "گ",
    "ل",
    "م",
    "ن",
    "و",
    "ه",
    "ی",
    "ئ",
    "ؤ",
    "ء",
    "ة",
    "ۀ",
    "ك",
    "ي",
    "\u200c",
    "\u064e",  # fatha
    "\u064f",  # damma
    "\u0650",  # kasra
    "\u0651",  # shadda
    "\u064b",  # fathatan
    "\u064c",  # dammatan
    "\u064d",  # kasratan
    "\u0652",  # sukun
    # Persian, Arabic-Indic & ASCII digits
    *"۰۱۲۳۴۵۶۷۸۹",
    *"٠١٢٣٤٥٦٧٨٩",
    *"0123456789",
    # Distinct Latin uppercase & lowercase letters
    *"ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    *"abcdefghijklmnopqrstuvwxyz",
    # Persian & ASCII punctuation
    ".",
    ",",
    "،",
    "؛",
    "!",
    "?",
    "؟",
    ":",
    ";",
    "-",
    "—",
    "–",
    "'",
    '"',
    "(",
    ")",
    "«",
    "»",
    "/",
    "%",
    "+",
    "=",
    "_",
)
_TINY_AVA_DEFAULT_VOCAB: dict[str, int] = {
    sym: idx for idx, sym in enumerate(_TINY_AVA_DEFAULT_SYMBOLS)
}

# Verified 84-symbol FA+EN IPA vocabulary from mallahyari/tiny-ava (tiny-ava-v2.json).
_TINY_AVA_IPA_SYMBOLS: tuple[str, ...] = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<sp>",
    "<unk>",
    ",",
    ".",
    "?",
    "!",
    ";",
    ":",
    '"',
    "'",
    "(",
    ")",
    "—",
    "…",
    "p",
    "b",
    "t",
    "d",
    "k",
    "ɡ",
    "f",
    "v",
    "θ",
    "ð",
    "s",
    "z",
    "ʃ",
    "ʒ",
    "h",
    "m",
    "n",
    "ŋ",
    "l",
    "ɹ",
    "j",
    "w",
    "tʃ",
    "dʒ",
    "ɾ",
    "ʔ",
    "q",
    "x",
    "r",
    "ə",
    "ɐ",
    "ɚ",
    "ᵻ",
    "ɪ",
    "i",
    "iː",
    "ɛ",
    "æ",
    "ʌ",
    "ɑː",
    "ɔ",
    "ɔː",
    "ʊ",
    "uː",
    "ɜː",
    "eɪ",
    "aɪ",
    "ɔɪ",
    "oʊ",
    "aʊ",
    "iə",
    "oː",
    "ɑːɹ",
    "ɔːɹ",
    "oːɹ",
    "ɪɹ",
    "ɛɹ",
    "ʊɹ",
    "aɪɚ",
    "aɪə",
    "əl",
    "n̩",
    "a",
    "e",
    "o",
    "u",
    "ɑ",
)
_TINY_AVA_IPA_VOCAB: dict[str, int] = {
    sym: idx for idx, sym in enumerate(_TINY_AVA_IPA_SYMBOLS)
}
_TINY_AVA_IPA_VOWELS: frozenset[str] = frozenset(
    {
        "a",
        "e",
        "o",
        "u",
        "i",
        "ɑ",
        "ə",
        "ɐ",
        "ɚ",
        "ᵻ",
        "ɪ",
        "iː",
        "ɛ",
        "æ",
        "ʌ",
        "ɑː",
        "ɔ",
        "ɔː",
        "ʊ",
        "uː",
        "ɜː",
        "eɪ",
        "aɪ",
        "ɔɪ",
        "oʊ",
        "aʊ",
        "iə",
        "oː",
        "ɑːɹ",
        "ɔːɹ",
        "oːɹ",
        "ɪɹ",
        "ɛɹ",
        "ʊɹ",
        "aɪɚ",
        "aɪə",
        "əl",
    }
)
_TINY_AVA_PUNCT_FOLD: dict[str, str] = {
    "،": ",",
    "؟": "?",
    "؛": ";",
    "«": '"',
    "»": '"',
    "–": "—",
    "-": "—",
}
_TINY_AVA_REPR1_DIGRAPHS: dict[str, str] = {
    "ch": "tʃ",
    "sh": "ʃ",
    "zh": "ʒ",
    "kh": "x",
    "gh": "q",
    "aa": "ɑ",
}
_TINY_AVA_REPR1_CHARS: dict[str, str] = {
    "A": "ɑ",
    "S": "ʃ",
    "Z": "ʒ",
    ";": "ʒ",
    "C": "tʃ",
    "j": "dʒ",
    "y": "j",
    "?": "ʔ",
    "g": "ɡ",
    "p": "p",
    "b": "b",
    "t": "t",
    "d": "d",
    "k": "k",
    "f": "f",
    "v": "v",
    "s": "s",
    "z": "z",
    "h": "h",
    "m": "m",
    "n": "n",
    "l": "l",
    "r": "r",
    "w": "v",
    "q": "q",
    "x": "x",
    "a": "a",
    "e": "e",
    "o": "o",
    "u": "u",
    "i": "i",
}
_TINY_AVA_FA_CHAR_TO_IPA: dict[str, tuple[str, ...]] = {
    "آ": ("ɑ",),
    "ا": ("ɑ",),
    "أ": ("ʔ", "a"),
    "إ": ("ʔ", "e"),
    "ب": ("b",),
    "پ": ("p",),
    "ت": ("t",),
    "ث": ("s",),
    "ج": ("dʒ",),
    "چ": ("tʃ",),
    "ح": ("h",),
    "خ": ("x",),
    "د": ("d",),
    "ذ": ("z",),
    "ر": ("r",),
    "ز": ("z",),
    "ژ": ("ʒ",),
    "س": ("s",),
    "ش": ("ʃ",),
    "ص": ("s",),
    "ض": ("z",),
    "ط": ("t",),
    "ظ": ("z",),
    "ع": ("ʔ",),
    "غ": ("q",),
    "ف": ("f",),
    "ق": ("q",),
    "ک": ("k",),
    "ك": ("k",),
    "گ": ("ɡ",),
    "ل": ("l",),
    "م": ("m",),
    "ن": ("n",),
    "و": ("u",),
    "ه": ("h",),
    "ۀ": ("j", "e"),
    "ی": ("i",),
    "ي": ("i",),
    "ئ": ("ʔ", "i"),
    "ؤ": ("ʔ", "o"),
    "ء": ("ʔ",),
    "ة": ("t",),
    "\u064e": ("a",),  # fatha
    "\u064f": ("o",),  # damma
    "\u0650": ("e",),  # kasra
    "\u064b": ("a", "n"),  # fathatan
    "\u064c": ("o", "n"),  # dammatan
    "\u064d": ("e", "n"),  # kasratan
}
_TINY_AVA_FA_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")


def _is_tiny_ava_ipa_vocab(vocab: Mapping[str, int] | None) -> bool:
    """Detect whether ``vocab`` matches Tiny Ava v2's 84-symbol IPA vocabulary."""
    if not vocab:
        return False
    return "ɑ" in vocab and "ʃ" in vocab and "<sp>" in vocab and "ا" not in vocab


def _word_to_tiny_ava_ipa_phonemes(
    word: str, *, is_repr1: bool = False
) -> tuple[list[str], list[int]]:
    """Convert a Persian word or ByT5 repr1 string into Tiny Ava v2 IPA symbols + stress IDs.

    Stress semantics (mallahyari/tiny-ava ``PersianPhonemeMapper.kt``):
      - ``1`` on the last stem vowel (or final symbol when vowel-less).
      - ``2`` on the Ezafe vowel (``-ye`` / ``-e`` suffix in repr1 or trailing kasra/``ۀ``).
    """
    has_ezafe = False
    stem = word
    if is_repr1:
        if stem.endswith("-ye") and len(stem) > 3:
            has_ezafe = True
            stem = stem[:-3]
            ezafe_phones: tuple[str, ...] = ("j", "e")
        elif stem.endswith("-e") and len(stem) > 2:
            has_ezafe = True
            stem = stem[:-2]
            ezafe_phones = ("e",)
        else:
            ezafe_phones = ()
    else:
        # Handle both pre-normalization 'ۀ' (U+06C0) and normalized 'هٔ' (ه + U+0654).
        if stem.endswith("ه\u0654") and len(stem) > 2:
            has_ezafe = True
            stem = stem[:-2] + "ه"
            ezafe_phones = ("j", "e")
        elif stem.endswith("ۀ") and len(stem) > 1:
            has_ezafe = True
            stem = stem[:-1] + "ه"
            ezafe_phones = ("j", "e")
        elif stem.endswith("\u0650") and len(stem) > 1:
            has_ezafe = True
            stem = stem[:-1]
            ezafe_phones = ("e",)
        else:
            ezafe_phones = ()

    phones: list[str] = []
    if not is_repr1 and _TINY_AVA_FA_SCRIPT_RE.search(stem):
        for idx, ch in enumerate(stem):
            if ch in ("\u200c", "\u0651", "\u0652", "\u0654"):
                continue
            if ch in _TINY_AVA_PUNCT_FOLD:
                phones.append(_TINY_AVA_PUNCT_FOLD[ch])
            elif ch == "ه" and idx == len(stem) - 1 and has_ezafe:
                # Word-final silent 'ه' before Ezafe (خانهٔ / خانۀ) is realized as vowel /e/.
                phones.append("e")
            elif ch in _TINY_AVA_FA_CHAR_TO_IPA:
                mapped = _TINY_AVA_FA_CHAR_TO_IPA[ch]
                # Word-initial bare Alif followed by consonant defaults to short /a/ when unmarked.
                if (
                    idx == 0
                    and ch == "ا"
                    and len(stem) > 1
                    and stem[1] not in ("\u064e", "\u064f", "\u0650", "و", "ی")
                ):
                    phones.append("a")
                else:
                    phones.extend(mapped)
            elif ch in _TINY_AVA_IPA_VOCAB:
                phones.append(ch)
            elif ch.lower() in _TINY_AVA_REPR1_CHARS:
                phones.append(_TINY_AVA_REPR1_CHARS[ch.lower()])
    else:
        # Drop word-initial glottal '?' before vowels (matching PersianPhonemeMapper.kt).
        if is_repr1 and stem.startswith("?") and len(stem) > 1 and stem[1] in "aeouiA":
            stem = stem[1:]
        i = 0
        slen = len(stem)
        while i < slen:
            if i + 1 < slen:
                pair = stem[i : i + 2]
                if pair in _TINY_AVA_REPR1_DIGRAPHS:
                    phones.append(_TINY_AVA_REPR1_DIGRAPHS[pair])
                    i += 2
                    continue
                if pair in _TINY_AVA_IPA_VOCAB:
                    phones.append(pair)
                    i += 2
                    continue
            ch = stem[i]
            if ch in _TINY_AVA_PUNCT_FOLD:
                phones.append(_TINY_AVA_PUNCT_FOLD[ch])
            elif is_repr1 and ch in _TINY_AVA_REPR1_CHARS:
                phones.append(_TINY_AVA_REPR1_CHARS[ch])
            elif ch in _TINY_AVA_IPA_VOCAB:
                phones.append(ch)
            elif ch in _TINY_AVA_REPR1_CHARS:
                phones.append(_TINY_AVA_REPR1_CHARS[ch])
            elif ch.lower() in _TINY_AVA_REPR1_CHARS:
                phones.append(_TINY_AVA_REPR1_CHARS[ch.lower()])
            i += 1

    stresses = [0] * len(phones)
    last_vowel_idx = -1
    for idx, ph in enumerate(phones):
        if ph in _TINY_AVA_IPA_VOWELS:
            last_vowel_idx = idx
    if last_vowel_idx >= 0:
        stresses[last_vowel_idx] = 1
    elif phones:
        stresses[-1] = 1

    if has_ezafe and ezafe_phones:
        for ph in ezafe_phones:
            phones.append(ph)
            stresses.append(2 if ph in _TINY_AVA_IPA_VOWELS else 0)

    return phones, stresses


def map_persian_to_tiny_ava_ipa_tokens(
    text: str,
    *,
    vocab: Mapping[str, int] | None = None,
    is_repr1: bool = False,
) -> tuple[list[str], list[int], list[int], list[tuple[int, int]]]:
    """Map Persian or ByT5 repr1 text to Tiny Ava v2's 84-symbol IPA IDs + vowel/Ezafe stress.

    Wraps tokens with ``<bos>`` .. ``<eos>`` and separates words with ``<sp>`` when present in
    ``vocab``, matching ``mallahyari/tiny-ava`` ``models/v2/tiny-ava-v2.json``.
    """
    cleaned = _TINY_AVA_INLINE_TAG_RE.sub("", text or "")
    normalized = cleaned.strip() if is_repr1 else normalize_persian(cleaned)
    words = [tok for tok in normalized.split() if tok]
    if not words:
        return [], [], [], []

    active_vocab = vocab if vocab is not None else _TINY_AVA_IPA_VOCAB
    unk_id = int(active_vocab.get("<unk>", 4))
    bos_id = active_vocab.get("<bos>")
    eos_id = active_vocab.get("<eos>")
    sp_id = active_vocab.get("<sp>")

    token_ids: list[int] = []
    stress_ids: list[int] = []
    word_spans: list[tuple[int, int]] = []

    if bos_id is not None:
        token_ids.append(int(bos_id))
        stress_ids.append(0)

    for w_idx, word in enumerate(words):
        if w_idx > 0 and sp_id is not None:
            token_ids.append(int(sp_id))
            stress_ids.append(0)
        start_idx = len(token_ids)
        phones, stresses = _word_to_tiny_ava_ipa_phonemes(word, is_repr1=is_repr1)
        if not phones:
            token_ids.append(unk_id)
            stress_ids.append(0)
        else:
            for ph, st in zip(phones, stresses, strict=True):
                token_ids.append(int(active_vocab.get(ph, unk_id)))
                stress_ids.append(st)
        word_spans.append((start_idx, len(token_ids)))

    if eos_id is not None:
        token_ids.append(int(eos_id))
        stress_ids.append(0)

    return words, token_ids, stress_ids, word_spans


def _extract_vocab_from_json(payload: Any) -> dict[str, int] | None:
    """Extract a {symbol: int_id} mapping from HuggingFace tokenizer.json or VITS config JSON."""
    if not isinstance(payload, dict):
        return None
    candidates: list[Any] = []
    model_section = payload.get("model")
    if isinstance(model_section, dict) and isinstance(model_section.get("vocab"), dict):
        candidates.append(model_section["vocab"])
    for key in ("vocab", "symbol_to_id", "char_to_id", "token_to_id"):
        if isinstance(payload.get(key), dict):
            candidates.append(payload[key])
    phoneme_map = payload.get("phoneme_id_map")
    if isinstance(phoneme_map, dict):
        flat: dict[str, int] = {}
        for sym, ids in phoneme_map.items():
            if not isinstance(sym, str):
                continue
            if (
                isinstance(ids, list)
                and ids
                and isinstance(ids[0], int)
                and not isinstance(ids[0], bool)
            ):
                flat[sym] = int(ids[0])
            elif isinstance(ids, int) and not isinstance(ids, bool):
                flat[sym] = int(ids)
        if flat:
            candidates.append(flat)
    # Direct flat vocab JSON (e.g., vocab.json: {"ا": 5, "K": 80, ...})
    if payload and all(
        isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
        for k, v in payload.items()
    ):
        candidates.append(payload)

    for raw_map in candidates:
        cleaned = {
            str(k): int(v)
            for k, v in raw_map.items()
            if isinstance(k, str)
            and k
            and isinstance(v, int)
            and not isinstance(v, bool)
            and v >= 0
        }
        if cleaned:
            return cleaned
    return None


def _load_tiny_ava_vocab(
    model_path: Path | None,
    tokenizer_path: Path | None = None,
) -> dict[str, int]:
    """Load Tiny Ava checkpoint tokenizer/vocab JSON if present, else collision-free map."""
    search_paths: list[Path] = []
    if tokenizer_path is not None:
        search_paths.append(Path(tokenizer_path))
    elif model_path is not None:
        parent = Path(model_path).parent
        for name in ("tokenizer.json", "vocab.json", "tokens.json", "config.json"):
            search_paths.append(parent / name)

    for cand in search_paths:
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        extracted = _extract_vocab_from_json(data)
        if extracted:
            return extracted
    return dict(_TINY_AVA_DEFAULT_VOCAB)


def _encode_mono_pcm16_wav(samples: Any, *, sample_rate: int = _TINY_AVA_SAMPLE_RATE_HZ) -> bytes:
    """Encode normalized [-1.0, 1.0] mono float samples into a 16-bit PCM RIFF/WAVE payload."""
    pcm_bytes: bytes
    try:
        np = importlib.import_module("numpy")
    except ImportError:
        np = None

    if np is not None:
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            pcm_bytes = b"\x00\x00"
        else:
            clipped = np.clip(np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
            pcm_bytes = np.round(clipped * 32767.0).astype("<i2").tobytes()
    else:
        vals = list(samples)
        if not vals:
            pcm_bytes = b"\x00\x00"
        else:
            ints = []
            for v in vals:
                fv = float(v)
                clamped = max(-1.0, min(1.0, fv)) if math.isfinite(fv) else 0.0
                ints.append(max(-32768, min(32767, round(clamped * 32767.0))))
            pcm_bytes = struct.pack(f"<{len(ints)}h", *ints)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _tokenize_for_tiny_ava(
    text: str,
    *,
    vocab: dict[str, int] | None = None,
    use_ipa_phonemes: bool | None = None,
    is_repr1: bool = False,
) -> tuple[list[str], list[int], list[int], list[tuple[int, int]]]:
    """Tokenize Persian/Latin text using Tiny Ava IPA (v2) or legacy grapheme vocabulary."""
    active_vocab = vocab if vocab else _TINY_AVA_DEFAULT_VOCAB
    want_ipa = (
        bool(use_ipa_phonemes)
        if use_ipa_phonemes is not None
        else _is_tiny_ava_ipa_vocab(active_vocab)
    )
    if want_ipa:
        ipa_vocab = active_vocab if _is_tiny_ava_ipa_vocab(active_vocab) else _TINY_AVA_IPA_VOCAB
        return map_persian_to_tiny_ava_ipa_tokens(text, vocab=ipa_vocab, is_repr1=is_repr1)

    cleaned = _TINY_AVA_INLINE_TAG_RE.sub("", text or "")
    normalized = normalize_persian(cleaned)
    words = [tok for tok in normalized.split() if tok]
    if not words:
        return [], [], [], []
    unk_id = active_vocab.get(
        "<unk>",
        active_vocab.get("[UNK]", active_vocab.get("unk", 1)),
    )
    max_tok_len = max((len(k) for k in active_vocab if not k.startswith("<")), default=1)
    token_ids: list[int] = []
    stress_ids: list[int] = []
    word_spans: list[tuple[int, int]] = []
    for word in words:
        start_idx = len(token_ids)
        word_toks: list[int] = []
        i = 0
        wlen = len(word)
        while i < wlen:
            matched_id: int | None = None
            matched_len = 1
            if max_tok_len > 1:
                upper = min(max_tok_len, wlen - i)
                for span_len in range(upper, 1, -1):
                    piece = word[i : i + span_len]
                    if piece in active_vocab:
                        matched_id = active_vocab[piece]
                        matched_len = span_len
                        break
            if matched_id is None:
                ch = word[i]
                matched_id = active_vocab.get(ch, active_vocab.get(ch.lower(), unk_id))
                matched_len = 1
            word_toks.append(int(matched_id))
            i += matched_len
        for pos, tid in enumerate(word_toks):
            token_ids.append(tid)
            stress_ids.append(1 if pos == len(word_toks) - 1 else 0)
        word_spans.append((start_idx, len(token_ids)))
    return words, token_ids, stress_ids, word_spans


def _word_timeline_to_char_alignment(timeline: WordTimelineV1) -> dict[str, Any]:
    """Project a WordTimelineV1 into an ElevenLabs-compatible character timestamp dictionary."""
    characters: list[str] = []
    starts: list[float] = []
    ends: list[float] = []
    for word_idx, item in enumerate(timeline.words):
        if word_idx > 0:
            gap_start = timeline.words[word_idx - 1].end_ms / 1000.0
            gap_end = max(gap_start, item.start_ms / 1000.0)
            characters.append(" ")
            starts.append(round(gap_start, 4))
            ends.append(round(gap_end, 4))
        token = item.word
        if not token:
            continue
        w_start = item.start_ms / 1000.0
        w_end = max(w_start, item.end_ms / 1000.0)
        n_chars = len(token)
        span = (w_end - w_start) / float(n_chars)
        for ch_idx, ch in enumerate(token):
            c_start = w_start + ch_idx * span
            c_end = w_end if ch_idx == n_chars - 1 else w_start + (ch_idx + 1) * span
            characters.append(ch)
            starts.append(round(c_start, 4))
            ends.append(round(max(c_start, c_end), 4))
    return {
        "characters": characters,
        "character_start_times_seconds": starts,
        "character_end_times_seconds": ends,
        "total_duration_ms": timeline.total_duration_ms,
        "source_aligner": timeline.source_aligner,
    }


class TinyAvaPreviewProvider:
    """Zero-credit local Persian preview voice with ResourceGovernor eviction support."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self._model_path: Path | None = None
        self._tokenizer_path: Path | None = None
        self._vocab: dict[str, int] | None = None
        self._session: Any = None
        self._session_options: Any = None
        self.manifest = PluginManifest(
            id="tiny_ava_v2",
            kind=PluginKind.VOICE,
            name="Tiny Ava v2 Local Preview",
            version="1.0.0",
            enabled=True,
            priority=50,
            ram_budget_mb=220,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["fa", "local_preview", "zero_credit", "evictable"],
            config={
                "license": "CC-BY-4.0",
                "commercial_safe": True,
                "frame_ms": 10.67,
                "onnx_cpu_mem_arena": False,
                "warm_idle_evict": True,
            },
            description="Ultra-fast 0-credit Persian preview voice; evictable by ResourceGovernor.",
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def session(self) -> Any:
        return self._session

    @property
    def session_options(self) -> Any:
        return self._session_options

    def load(
        self,
        model_path: Path | None = None,
        *,
        ort_module: Any = None,
        tokenizer_path: Path | None = None,
        vocab: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        new_options = create_onnx_session_options(ort_module=ort_module)
        if model_path is None:
            self._model_path = None
            self._tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
            self._vocab = dict(vocab) if vocab else _load_tiny_ava_vocab(None, tokenizer_path)
            self._session_options = new_options
            self._session = None
            self._loaded = True
            return {
                "loaded": True,
                "provider_id": self.manifest.id,
                "model_path": None,
                "session_active": False,
            }

        # Validate & create replacement session BEFORE mutating active state.
        new_session = _create_onnx_inference_session(
            model_path,
            new_options,
            ort_module=ort_module,
        )
        if new_session is None:
            raise RuntimeError(
                f"Failed to load Tiny Ava v2 ONNX model from '{model_path}': "
                "file missing or onnxruntime unavailable"
            )

        loaded_vocab = dict(vocab) if vocab else _load_tiny_ava_vocab(model_path, tokenizer_path)
        self._model_path = model_path
        self._tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self._vocab = loaded_vocab
        self._session_options = new_options
        self._session = new_session
        self._loaded = True
        return {
            "loaded": True,
            "provider_id": self.manifest.id,
            "model_path": str(model_path),
            "session_active": True,
        }

    def evict(self) -> dict[str, Any]:
        """Evict warm preview weights from RAM when ResourceGovernor needs headroom."""
        was_loaded = self._loaded
        self._loaded = False
        self._session = None
        self._model_path = None
        self._tokenizer_path = None
        self._vocab = None
        self._session_options = None
        _trim_process_memory()
        return {
            "evicted": True,
            "was_loaded": was_loaded,
            "freed_budget_mb": self.manifest.ram_budget_mb if was_loaded else 0,
            "provider_id": self.manifest.id,
        }

    def _resolve_configured_model_path(self, model_path: Path | None = None) -> Path | None:
        if model_path is not None:
            return Path(model_path)
        raw_cfg = self.manifest.config.get("model_path")
        if isinstance(raw_cfg, Path):
            return raw_cfg
        if isinstance(raw_cfg, str) and raw_cfg.strip():
            return Path(raw_cfg.strip())
        return None

    def can_synthesize_live(self, *, model_path: Path | None = None) -> bool:
        """Return True iff an ONNX session is loaded or a valid model file + onnxruntime exist."""
        if self._session is not None and callable(getattr(self._session, "run", None)):
            return True
        candidate = self._resolve_configured_model_path(model_path)
        if candidate is None or not candidate.is_file():
            return False
        return importlib.util.find_spec("onnxruntime") is not None

    def durations_to_word_timeline(
        self,
        words: list[str],
        durations_frames: list[float] | list[int],
        *,
        frame_ms: float = 10.67,
    ) -> WordTimelineV1:
        """Convert VITS/ONNX frame durations into a monotonic non-overlapping WordTimelineV1."""
        if len(words) != len(durations_frames):
            raise ValueError(
                f"words length ({len(words)}) must match durations_frames ({len(durations_frames)})"
            )
        if isinstance(frame_ms, bool) or not math.isfinite(frame_ms) or frame_ms <= 0.0:
            raise ValueError("frame_ms must be a finite positive number")

        timings: list[WordTiming] = []
        cursor_ms = 0.0
        prev_end_ms = 0

        for word, frames in zip(words, durations_frames, strict=True):
            if isinstance(frames, bool) or not isinstance(frames, (int, float)):
                raise ValueError(f"Frame duration must be numeric, got {type(frames).__name__}")
            frames_f = float(frames)
            if not math.isfinite(frames_f) or frames_f < 0.0:
                raise ValueError(f"Frame duration must be finite and >= 0, got {frames!r}")

            start_ms = max(prev_end_ms, round(cursor_ms))
            cursor_ms += frames_f * frame_ms
            end_ms = max(start_ms, round(cursor_ms))
            prev_end_ms = end_ms

            token = str(word)
            timings.append(
                WordTiming(
                    word=token,
                    display_word=token,
                    start_ms=start_ms,
                    end_ms=end_ms,
                )
            )

        total_ms = timings[-1].end_ms if timings else 0
        return WordTimelineV1(
            source_aligner="tiny_ava_v2_durations",
            total_duration_ms=total_ms,
            words=timings,
            token_crosswalk=[
                {"tts_index": i, "tts_word": item.word, "display_word": item.display_word}
                for i, item in enumerate(timings)
            ],
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "loaded": self._loaded,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "credit_cost": 0,
            "license": self.manifest.config.get("license", "CC-BY-4.0"),
            "commercial_safe": True,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0

    def _build_scalar_f32(self, np_mod: Any, name: str, value: float) -> Any:
        """Build float32 scalar or 1D tensor matching loaded session input rank when inspectable."""
        get_inputs = getattr(self._session, "get_inputs", None)
        if callable(get_inputs):
            with contextlib.suppress(Exception):
                for inp in get_inputs():
                    if getattr(inp, "name", None) == name:
                        shape = getattr(inp, "shape", None)
                        if isinstance(shape, (list, tuple)) and len(shape) == 1:
                            return np_mod.asarray([float(value)], dtype=np_mod.float32)
        return np_mod.asarray(float(value), dtype=np_mod.float32)

    def synthesize(
        self,
        block: AudioBlockSpec,
        *,
        model_path: Path | None = None,
        ort_module: Any = None,
        tokenizer_path: Path | None = None,
        vocab: dict[str, int] | None = None,
        voice_index: int = 0,
        speed: float = 1.0,
        pitch_shift: float = 0.0,
        pitch_range: float = 1.0,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run zero-credit Tiny Ava v2 ONNX synthesis or dry-run timing-only fallback.

        Live synthesis (``dry_run=False``) strictly requires a loaded ONNX session and never
        emits preview silence as narration.
        """
        eff_model_path = self._resolve_configured_model_path(model_path)
        if eff_model_path is not None and (
            self._session is None or self._model_path != eff_model_path
        ):
            self.load(
                model_path=eff_model_path,
                ort_module=ort_module,
                tokenizer_path=tokenizer_path,
                vocab=vocab,
            )

        active_vocab = (
            dict(vocab)
            if vocab
            else (
                self._vocab
                if self._vocab is not None
                else _load_tiny_ava_vocab(self._model_path, tokenizer_path)
            )
        )
        frame_ms = float(self.manifest.config.get("frame_ms", 10.67))
        words, token_ids, stress_ids, word_spans = _tokenize_for_tiny_ava(
            block.combined_tts_text,
            vocab=active_vocab,
        )

        mode = "offline_fallback"
        audio_bytes: bytes | None
        timeline: WordTimelineV1

        session = self._session
        if session is not None and callable(getattr(session, "run", None)) and token_ids:
            try:
                np: Any = importlib.import_module("numpy")
            except ImportError:
                np = None

            if np is not None:
                feed: dict[str, Any] = {
                    "tokens": np.asarray([token_ids], dtype=np.int64),
                    "stress": np.asarray([stress_ids], dtype=np.int64),
                    "voice": np.asarray([int(voice_index)], dtype=np.int64),
                    "speed": self._build_scalar_f32(np, "speed", speed),
                    "pitch_shift": self._build_scalar_f32(np, "pitch_shift", pitch_shift),
                    "pitch_range": self._build_scalar_f32(np, "pitch_range", pitch_range),
                }
            else:
                feed = {
                    "tokens": [list(token_ids)],
                    "stress": [list(stress_ids)],
                    "voice": [int(voice_index)],
                    "speed": float(speed),
                    "pitch_shift": float(pitch_shift),
                    "pitch_range": float(pitch_range),
                }

            outputs = session.run(None, feed)
            raw_audio_vals: Any
            if np is not None:
                raw_audio_arr = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
                raw_audio_vals = raw_audio_arr
                audio_len = int(raw_audio_arr.size)
            else:
                raw_audio_list = _flatten_floats(outputs[0])
                raw_audio_vals = raw_audio_list
                audio_len = len(raw_audio_list)
            audio_bytes = _encode_mono_pcm16_wav(
                raw_audio_vals, sample_rate=_TINY_AVA_SAMPLE_RATE_HZ
            )

            word_durations: list[float]
            if len(outputs) >= 2 and outputs[1] is not None:
                raw_durs = [
                    d if (math.isfinite(d) and d > 0.0) else 0.0
                    for d in _flatten_floats(outputs[1])
                ]
                if len(raw_durs) == len(words):
                    word_durations = raw_durs
                elif len(raw_durs) == len(token_ids):
                    word_durations = [sum(raw_durs[start:end]) for start, end in word_spans]
                else:
                    total_frames = sum(raw_durs)
                    total_chars = max(1, sum(len(w) for w in words))
                    word_durations = [
                        total_frames * (len(w) / float(total_chars)) for w in words
                    ]
                word_durations = [
                    d if (math.isfinite(d) and d > 0.0) else 0.0 for d in word_durations
                ]
            else:
                total_frames = (audio_len / float(_TINY_AVA_SAMPLE_RATE_HZ)) * (
                    1000.0 / frame_ms
                )
                total_chars = max(1, sum(len(w) for w in words))
                word_durations = [total_frames * (len(w) / float(total_chars)) for w in words]

            timeline = self.durations_to_word_timeline(words, word_durations, frame_ms=frame_ms)
            mode = "onnx"
        elif dry_run:
            fallback_durations = [max(10.0, min(60.0, len(word) * 5.0)) for word in words]
            timeline = self.durations_to_word_timeline(
                words, fallback_durations, frame_ms=frame_ms
            )
            audio_bytes = None
        else:
            raise RuntimeError(
                "Tiny Ava v2 ONNX model is unavailable for live synthesis; "
                "load a valid model_path or pass dry_run=True for timing-only preview"
            )

        alignment = _word_timeline_to_char_alignment(timeline)
        return {
            "audio_bytes": audio_bytes,
            "alignment": alignment,
            "word_timeline": timeline,
            "output_format": "wav",
            "sample_rate_hz": _TINY_AVA_SAMPLE_RATE_HZ,
            "channels": 1,
            "credits_spent": 0,
            "actual_credits": 0,
            "ext": "wav",
            "provider_id": self.manifest.id,
            "mode": mode,
        }


def _is_valid_wav_file(path: Path) -> bool:
    """Validate RIFF/WAVE header, supported PCM/IEEE-float fmt chunk, and >=1 complete frame."""
    try:
        st = path.stat()
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_size < 44:
        return False
    file_size = st.st_size
    try:
        with path.open("rb") as fh:
            header = fh.read(12)
            if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
                return False
            pos = 12
            fmt_ok = False
            frame_bytes = 0
            data_sizes: list[int] = []
            while pos + 8 <= file_size:
                fh.seek(pos)
                chunk_hdr = fh.read(8)
                if len(chunk_hdr) < 8:
                    return False
                cid = chunk_hdr[:4]
                csize = struct.unpack("<I", chunk_hdr[4:8])[0]
                body_end = pos + 8 + csize
                if body_end > file_size:
                    return False
                if cid == b"fmt ":
                    if csize < 16 or csize > 65536:
                        return False
                    cbody = fh.read(csize)
                    if len(cbody) < 16:
                        return False
                    fmt_tag, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack(
                        "<HHIIHH", cbody[:16]
                    )
                    if channels < 1 or channels > 8 or sample_rate <= 0:
                        return False
                    if fmt_tag == 0xFFFE:
                        if len(cbody) < 40:
                            return False
                        subfmt = cbody[24:40]
                        if subfmt == _WAV_PCM_SUBFORMAT_GUID:
                            fmt_tag = 1
                        elif subfmt == _WAV_IEEE_FLOAT_SUBFORMAT_GUID:
                            fmt_tag = 3
                        else:
                            return False
                    if fmt_tag == 1:
                        if bits_per_sample not in (8, 16, 24, 32):
                            return False
                    elif fmt_tag == 3:
                        if bits_per_sample not in (32, 64):
                            return False
                    else:
                        return False
                    frame_bytes = channels * (bits_per_sample // 8)
                    fmt_ok = frame_bytes > 0
                elif cid == b"data":
                    data_sizes.append(csize)
                pos = body_end + (csize & 1)
    except OSError:
        return False

    return (
        fmt_ok
        and frame_bytes > 0
        and bool(data_sizes)
        and all(sz >= frame_bytes and (sz % frame_bytes) == 0 for sz in data_sizes)
    )


def _validate_contained_path(
    raw_path: Path | str,
    *,
    label: str,
    allowed_root: Path | None = None,
) -> Path:
    """Reject NUL bytes, '..' traversal, and paths escaping an optional allowed root."""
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


class HumanDeepFilterProvider:
    """Offline human microphone cleanup pipeline using DeepFilterNet3 (0 cloud credits)."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="human_deepfilter",
            kind=PluginKind.VOICE,
            name="Human Mic + DeepFilterNet3",
            version="1.0.0",
            enabled=True,
            priority=30,
            ram_budget_mb=110,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["fa", "en", "human_mic", "deepfilternet3", "zero_credit"],
            config={
                "attenuation_limit_db": 18,
                "license": "MIT/Apache-2.0",
                "commercial_safe": True,
                "compensate_delay": True,
            },
            description="Creator-recorded voice denoised locally with DeepFilterNet3.",
        )

    def build_deepfilter_cmd(
        self,
        input_wav: Path,
        output_dir: Path,
        *,
        attenuation_limit_db: float | None = None,
        compensate_delay: bool = True,
    ) -> list[str]:
        """Build shell=False deep-filter CLI argv with STFT delay compensation (-D)."""
        raw_atten = (
            self.manifest.config.get("attenuation_limit_db", 18)
            if attenuation_limit_db is None
            else attenuation_limit_db
        )
        if isinstance(raw_atten, bool) or not isinstance(raw_atten, (int, float)):
            raise ValueError("attenuation_limit_db must be numeric")
        atten = float(raw_atten)
        if not math.isfinite(atten) or atten < 0.0 or atten > 100.0:
            raise ValueError("attenuation_limit_db must be finite and between 0 and 100")

        atten_str = str(int(atten)) if atten.is_integer() else f"{atten:g}"
        argv = ["deep-filter"]
        if compensate_delay:
            argv.append("-D")
        argv.extend(["-a", atten_str, "-o", str(output_dir), "--", str(input_wav)])
        return argv

    def resolve_deepfilter_bin(self, deepfilter_bin: str | None = None) -> str:
        """Resolve and validate the deep-filter CLI executable path."""
        raw_bin = (
            str(self.manifest.config.get("deepfilter_bin") or "deep-filter")
            if deepfilter_bin is None
            else deepfilter_bin
        )
        if not isinstance(raw_bin, str) or not raw_bin.strip() or "\x00" in raw_bin:
            raise ValueError("deepfilter_bin must be a non-empty executable name or path")
        cleaned = raw_bin.strip()
        bin_candidate = Path(cleaned)
        if bin_candidate.is_file() and os.access(bin_candidate, os.X_OK):
            return str(bin_candidate.resolve())
        found = shutil.which(cleaned)
        if not found:
            raise FileNotFoundError(
                f"DeepFilterNet3 CLI executable '{cleaned}' not found on PATH"
            )
        return found

    def denoise_wav(
        self,
        input_wav: Path | str,
        output_dir: Path | str,
        *,
        attenuation_limit_db: float | None = None,
        compensate_delay: bool = True,
        deepfilter_bin: str | None = None,
        timeout_s: float = 60.0,
        allowed_input_root: Path | None = None,
        allowed_output_root: Path | None = None,
    ) -> Path:
        """Denoise a WAV recording via shell=False DeepFilterNet3 CLI with path containment."""
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ValueError(f"timeout_s must be a finite positive number, got {timeout_s!r}")

        if deepfilter_bin is not None and (
            not isinstance(deepfilter_bin, str)
            or not deepfilter_bin.strip()
            or "\x00" in deepfilter_bin
        ):
            raise ValueError("deepfilter_bin must be a non-empty executable name or path")

        in_path = _validate_contained_path(
            input_wav, label="input_wav", allowed_root=allowed_input_root
        )
        if not in_path.is_file():
            raise FileNotFoundError(f"Input WAV file not found: {in_path}")
        out_dir = _validate_contained_path(
            output_dir, label="output_dir", allowed_root=allowed_output_root
        )

        resolved_bin = self.resolve_deepfilter_bin(deepfilter_bin)

        out_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".df_run_", dir=str(out_dir)) as tmp_run_str:
            run_dir = Path(tmp_run_str).resolve()
            argv = self.build_deepfilter_cmd(
                in_path,
                run_dir,
                attenuation_limit_db=attenuation_limit_db,
                compensate_delay=compensate_delay,
            )
            argv[0] = resolved_bin

            proc = subprocess.run(  # noqa: S603
                argv,
                capture_output=True,
                text=True,
                check=False,
                timeout=float(timeout_s),
                shell=False,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(f"deep-filter exited with status {proc.returncode}: {err}")

            candidates = (
                run_dir / f"{in_path.stem}_DeepFilterNet3.wav",
                run_dir / in_path.name,
            )
            produced: Path | None = None
            for cand in candidates:
                if cand.is_symlink():
                    continue
                resolved_cand = cand.resolve()
                if (
                    resolved_cand.is_relative_to(run_dir)
                    and resolved_cand.is_file()
                    and _is_valid_wav_file(resolved_cand)
                ):
                    produced = resolved_cand
                    break

            if produced is None:
                raise RuntimeError(
                    f"deep-filter succeeded but produced no valid WAV output in '{out_dir}' "
                    f"for '{in_path.name}'"
                )

            final_dest = (out_dir / produced.name).resolve()
            if not final_dest.is_relative_to(out_dir):
                raise RuntimeError(
                    f"deep-filter output path '{final_dest}' escapes output_dir '{out_dir}'"
                )
            os.replace(produced, final_dest)
            return final_dest

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "credit_cost": 0,
            "license": self.manifest.config.get("license", "MIT/Apache-2.0"),
            "commercial_safe": True,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0


class GeminiFlashTtsProvider:
    """Low-cost commercial cloud TTS backup ($10 / 1M audio output tokens, ~32 tokens/sec)."""

    _COST_PER_1M_AUDIO_TOKENS_USD: float = 10.0
    _AUDIO_TOKENS_PER_SECOND: float = 32.0

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        base_url: str = "https://generativelanguage.googleapis.com",
        model: str = "gemini-2.5-flash-preview-tts",
    ) -> None:
        parsed = urllib.parse.urlparse(base_url.strip() if isinstance(base_url, str) else "")
        if parsed.scheme.lower() != "https" or not parsed.netloc:
            raise ValueError(
                "GeminiFlashTtsProvider requires an HTTPS base_url with a valid host (CWE-319)"
            )
        self._settings = settings or Settings()
        self._base_url = base_url.strip().rstrip("/")
        self._model = model
        self.manifest = PluginManifest(
            id="gemini_2_5_flash_tts",
            kind=PluginKind.VOICE,
            name="Gemini 2.5 Flash TTS Cloud Backup",
            version="1.0.0",
            enabled=False,
            priority=25,
            ram_budget_mb=32,
            requires_network=True,
            requires_subprocess=False,
            capabilities=["fa", "en", "cloud_tts_backup", "low_cost_audio"],
            config={
                "model": model,
                "cost_per_1m_audio_tokens_usd": self._COST_PER_1M_AUDIO_TOKENS_USD,
                "audio_tokens_per_second": int(self._AUDIO_TOKENS_PER_SECOND),
                "commercial_safe": True,
                "license": "Commercial-Cloud-API",
            },
            description="Low-cost Gemini 2.5 Flash TTS backup (~$10 / 1M audio output tokens).",
        )

    def _resolve_api_key(self, api_key: str | None = None) -> str | None:
        resolved: str | None = None
        if isinstance(api_key, str) and api_key.strip():
            resolved = api_key.strip()
        else:
            from_cred = _read_systemd_credential("gemini_api_key")
            if from_cred:
                resolved = from_cred
            else:
                from_env = os.environ.get("PERSIANCRAFT_GEMINI_API_KEY", "").strip()
                resolved = from_env or None
        if resolved:
            register_runtime_secret(resolved)
        return resolved

    def healthcheck(self) -> dict[str, Any]:
        configured = self._resolve_api_key() is not None
        return {
            "ok": configured,
            "configured": configured,
            "commercial_safe": True,
            "model": self._model,
            "ram_budget_mb": self.manifest.ram_budget_mb,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0

    def estimate_audio_cost_usd(self, duration_seconds: float) -> float:
        """Estimate Gemini Flash TTS audio output cost ($10 / 1M tokens @ ~32 tokens/sec)."""
        if (
            isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, (int, float))
            or not math.isfinite(float(duration_seconds))
            or float(duration_seconds) < 0.0
        ):
            raise ValueError("duration_seconds must be a finite non-negative number")
        return (
            float(duration_seconds)
            * self._AUDIO_TOKENS_PER_SECOND
            * self._COST_PER_1M_AUDIO_TOKENS_USD
            / 1_000_000.0
        )

    def build_tts_request_payload(
        self,
        text: str,
        *,
        voice_name: str = "Kore",
        lang: str = "fa",
    ) -> dict[str, Any]:
        """Build Gemini generateContent JSON payload requesting AUDIO modality."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not isinstance(voice_name, str) or not voice_name.strip():
            raise ValueError("voice_name must be a non-empty string")
        if not isinstance(lang, str) or not lang.strip():
            raise ValueError("lang must be a non-empty string")
        return {
            "contents": [
                {
                    "parts": [{"text": text.strip()}],
                }
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": voice_name.strip(),
                        }
                    }
                },
            },
        }

    async def synthesize_text(
        self,
        text: str,
        *,
        voice_name: str = "Kore",
        lang: str = "fa",
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Synthesize speech via Gemini REST API using x-goog-api-key header (never query param)."""
        resolved_key = self._resolve_api_key(api_key)
        if not resolved_key:
            raise ValueError(
                "Gemini API key is not configured "
                "(set $CREDENTIALS_DIRECTORY/gemini_api_key or PERSIANCRAFT_GEMINI_API_KEY)"
            )

        payload = self.build_tts_request_payload(text, voice_name=voice_name, lang=lang)
        encoded_model = urllib.parse.quote(self._model, safe=".-_")
        url = f"{self._base_url}/v1beta/models/{encoded_model}:generateContent"
        headers = {
            "x-goog-api-key": resolved_key,
            "content-type": "application/json",
        }

        if client is not None:
            response = await client.post(url, json=payload, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=30.0) as owned_client:
                response = await owned_client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        body = response.json()

        try:
            inline_data = body["candidates"][0]["content"]["parts"][0]["inlineData"]
            b64_payload = inline_data["data"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Gemini TTS response missing inlineData audio payload") from exc

        if not isinstance(b64_payload, str) or not b64_payload.strip():
            raise ValueError("Gemini TTS response contained empty inlineData.data")

        audio_bytes = base64.b64decode(b64_payload, validate=True)
        mime_type = str(inline_data.get("mimeType", "audio/pcm"))
        return {
            "provider_id": self.manifest.id,
            "model": self._model,
            "voice_name": voice_name.strip(),
            "lang": lang.strip(),
            "mime_type": mime_type,
            "audio_bytes": audio_bytes,
        }

    async def synthesize(
        self,
        block: AudioBlockSpec,
        *,
        audio_config: AudioConfigSpec | None = None,
        lang: str = "fa",
        gemini_api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """PipelineRunner-compatible AudioBlockSpec adapter using Gemini's own credentials.

        Intentionally omits `api_key` from its signature so PipelineRunner's
        `_call_with_supported_kwargs` never forwards an ElevenLabs key to Gemini.
        """
        default_voice = str(self.manifest.config.get("default_voice", "Kore"))
        cfg_voice = audio_config.voice_id.strip() if audio_config is not None else ""
        voice_name = (block.voice_id.strip() or cfg_voice or default_voice).strip()
        res = await self.synthesize_text(
            block.combined_tts_text,
            voice_name=voice_name,
            lang=lang,
            api_key=gemini_api_key,
            client=client,
        )
        mime_lower = str(res.get("mime_type", "audio/pcm")).lower()
        if "wav" in mime_lower:
            ext = "wav"
        elif "mpeg" in mime_lower or "mp3" in mime_lower:
            ext = "mp3"
        elif "opus" in mime_lower or "ogg" in mime_lower:
            ext = "opus"
        elif "flac" in mime_lower:
            ext = "flac"
        else:
            ext = "pcm"
        return {
            "audio_bytes": res["audio_bytes"],
            "alignment": {},
            "actual_credits": 0,
            "ext": ext,
            "meta": {
                "provider_id": res["provider_id"],
                "model": res["model"],
                "voice_name": res["voice_name"],
                "lang": res["lang"],
                "mime_type": res["mime_type"],
            },
        }


_PIPER_DEFAULT_SAMPLE_RATE_HZ: int = 22050
_PIPER_DEFAULT_NOISE_SCALE: float = 0.667
_PIPER_DEFAULT_LENGTH_SCALE: float = 1.0
_PIPER_DEFAULT_NOISE_W: float = 0.8


def _load_piper_config(
    model_path: Path | None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Load optional Piper ``<model>.onnx.json`` config (phoneme_id_map, sample_rate, scales)."""
    candidates: list[Path] = []
    if config_path is not None:
        candidates.append(Path(config_path))
    if model_path is not None:
        mp = Path(model_path)
        candidates.append(Path(f"{mp}.json"))
        candidates.append(mp.with_suffix(".json"))
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            payload = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def _phonemize_espeak_ipa(text: str, *, voice: str = "fa") -> str:
    """Run offline espeak-ng/espeak CLI to produce IPA phonemes for Piper espeak models."""
    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    if not espeak_bin:
        raise RuntimeError(
            "Piper model requires phoneme_type='espeak' but neither 'espeak-ng' nor 'espeak' "
            "is installed on PATH"
        )
    safe_voice = re.sub(r"[^A-Za-z0-9_-]", "", str(voice or "fa")) or "fa"
    proc = subprocess.run(  # noqa: S603
        [espeak_bin, "-v", safe_voice, "--ipa", "-q", text],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"espeak phonemizer exited {proc.returncode}: {(proc.stderr or '').strip()[:160]}"
        )
    return " ".join(proc.stdout.split())


def _text_to_piper_phoneme_ids_detailed(
    text: str,
    phoneme_id_map: dict[str, list[int]] | None,
    *,
    phoneme_type: str = "espeak",
    espeak_voice: str = "fa",
    phonemizer: Callable[[str, str], str] | None = None,
) -> tuple[
    list[str],
    list[int],
    list[tuple[int, int]] | None,
    list[tuple[str, int, int, int]],
]:
    """Map normalized Persian text to Piper VITS phoneme IDs, word spans, and phoneme char spans."""
    cleaned = _TINY_AVA_INLINE_TAG_RE.sub(" ", text or "")
    normalized = normalize_persian(cleaned)
    words = [tok for tok in normalized.split() if tok]
    if not words:
        return [], [], None, []
    if not phoneme_id_map:
        return words, [], None, []

    bos_ids = phoneme_id_map.get("^", [1])
    eos_ids = phoneme_id_map.get("$", [2])
    pad_ids = phoneme_id_map.get("_", [0])

    eff_type = str(phoneme_type or "espeak").strip().lower()
    if eff_type == "espeak":
        phoneme_str = (
            phonemizer(" ".join(words), espeak_voice)
            if phonemizer is not None
            else _phonemize_espeak_ipa(" ".join(words), voice=espeak_voice)
        )
    else:
        phoneme_str = " ".join(words)

    ids: list[int] = list(bos_ids)
    matched_any = False
    group_spans: list[tuple[int, int]] = []
    phoneme_char_spans: list[tuple[str, int, int, int]] = []
    in_group = False
    group_start = len(ids)
    word_group_idx = 0
    for ch in phoneme_str:
        if ch.isspace():
            if in_group:
                group_spans.append((group_start, len(ids)))
                in_group = False
                word_group_idx += 1
            mapped = phoneme_id_map.get(ch)
            if mapped:
                ids.extend(int(x) for x in mapped)
                ids.extend(pad_ids)
                matched_any = True
        else:
            if not in_group:
                group_start = len(ids)
                in_group = True
            mapped = phoneme_id_map.get(ch)
            if mapped:
                ch_start = len(ids)
                ids.extend(int(x) for x in mapped)
                ids.extend(pad_ids)
                phoneme_char_spans.append((ch, ch_start, len(ids), word_group_idx))
                matched_any = True
    if in_group:
        group_spans.append((group_start, len(ids)))
    ids.extend(eos_ids)
    if not matched_any:
        return words, [], None, []

    if len(group_spans) == len(words) and all(e > s for s, e in group_spans):
        word_spans: list[tuple[int, int]] | None = group_spans
    else:
        word_spans = None
    return words, ids, word_spans, phoneme_char_spans


def _text_to_piper_phoneme_ids_with_spans(
    text: str,
    phoneme_id_map: dict[str, list[int]] | None,
    *,
    phoneme_type: str = "espeak",
    espeak_voice: str = "fa",
    phonemizer: Callable[[str, str], str] | None = None,
) -> tuple[list[str], list[int], list[tuple[int, int]] | None]:
    """Map normalized Persian text into Piper VITS phoneme IDs plus exact per-word ID spans.

    Preserves the exact character-by-character ID stream (including repeated spaces/newlines)
    and returns ``word_spans = None`` whenever the frontend splits/merges words so Ceil
    alignment is never mislabeled over proportional splits.
    """
    words, ids, word_spans, _ = _text_to_piper_phoneme_ids_detailed(
        text,
        phoneme_id_map,
        phoneme_type=phoneme_type,
        espeak_voice=espeak_voice,
        phonemizer=phonemizer,
    )
    return words, ids, word_spans


def _text_to_piper_phoneme_ids(
    text: str,
    phoneme_id_map: dict[str, list[int]] | None,
    *,
    phoneme_type: str = "espeak",
    espeak_voice: str = "fa",
    phonemizer: Callable[[str, str], str] | None = None,
) -> tuple[list[str], list[int]]:
    """Map normalized Persian text into Piper VITS phoneme IDs using the configured frontend."""
    words, ids, _ = _text_to_piper_phoneme_ids_with_spans(
        text,
        phoneme_id_map,
        phoneme_type=phoneme_type,
        espeak_voice=espeak_voice,
        phonemizer=phonemizer,
    )
    return words, ids


def plan_piper_alignment_graph_patch(
    graph_nodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Locate the single VITS ``Ceil`` duration op to expose as a 2nd ONNX output (Piper-LCA)."""
    ceil_nodes = [
        node
        for node in graph_nodes
        if str(node.get("op_type") or "").strip() == "Ceil"
    ]
    if len(ceil_nodes) != 1:
        return {
            "patchable": False,
            "ceil_node_count": len(ceil_nodes),
            "alignment_output_name": None,
        }
    outputs = ceil_nodes[0].get("outputs")
    if (
        not isinstance(outputs, (list, tuple))
        or len(outputs) == 0
        or not isinstance(outputs[0], str)
        or not outputs[0].strip()
    ):
        return {
            "patchable": False,
            "ceil_node_count": 1,
            "alignment_output_name": None,
        }
    out_name = outputs[0]
    return {
        "patchable": True,
        "ceil_node_count": 1,
        "alignment_output_name": out_name,
        "output_dtype": "float32",
    }


def extract_piper_word_timings_from_ceil_durations(
    words: Sequence[str],
    word_phoneme_spans: Sequence[tuple[int, int]],
    ceil_durations: Sequence[float],
    *,
    sample_rate_hz: int = _PIPER_DEFAULT_SAMPLE_RATE_HZ,
    hop_length: int = 256,
    total_duration_ms: int | None = None,
) -> list[WordTiming]:
    """Convert patched Piper VITS ``Ceil`` phoneme frame counts into exact ``WordTiming`` spans."""
    if isinstance(sample_rate_hz, bool) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be a positive integer")
    if isinstance(hop_length, bool) or hop_length <= 0:
        raise ValueError("hop_length must be a positive integer")
    if len(words) != len(word_phoneme_spans):
        raise ValueError("words and word_phoneme_spans must have identical length")
    if not words:
        return []

    clean_durs = [
        float(d) if (math.isfinite(float(d)) and float(d) > 0.0) else 0.0
        for d in ceil_durations
    ]
    frame_ms = (float(hop_length) * 1000.0) / float(sample_rate_hz)
    raw_total_ms = sum(clean_durs) * frame_ms
    scale = (
        (float(total_duration_ms) / raw_total_ms)
        if (total_duration_ms is not None and total_duration_ms > 0 and raw_total_ms > 0.0)
        else 1.0
    )

    timings: list[WordTiming] = []
    prev_end = 0
    n_durs = len(clean_durs)
    for word, (pid_s, pid_e) in zip(words, word_phoneme_spans, strict=True):
        s_idx = max(0, min(n_durs, int(pid_s)))
        e_idx = max(s_idx, min(n_durs, int(pid_e)))
        start_ms = max(prev_end, round(sum(clean_durs[:s_idx]) * frame_ms * scale))
        end_ms = max(start_ms, round(sum(clean_durs[:e_idx]) * frame_ms * scale))
        if total_duration_ms is not None and total_duration_ms >= 0:
            start_ms = min(total_duration_ms, start_ms)
            end_ms = min(total_duration_ms, max(start_ms, end_ms))
        prev_end = end_ms
        timings.append(
            WordTiming(word=str(word), display_word=str(word), start_ms=start_ms, end_ms=end_ms)
        )
    return timings


def extract_piper_phoneme_timings_from_ceil_durations(
    phoneme_char_spans: Sequence[tuple[str, int, int, int]],
    ceil_durations: Sequence[float],
    *,
    sample_rate_hz: int = _PIPER_DEFAULT_SAMPLE_RATE_HZ,
    hop_length: int = 256,
    total_duration_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Convert patched Piper VITS ``Ceil`` frame counts into exact IPA phoneme timing dicts."""
    if not phoneme_char_spans or not ceil_durations:
        return []
    clean_durs = [
        float(d) if (math.isfinite(float(d)) and float(d) > 0.0) else 0.0
        for d in ceil_durations
    ]
    frame_ms = (float(hop_length) * 1000.0) / float(sample_rate_hz)
    raw_total_ms = sum(clean_durs) * frame_ms
    scale = (
        (float(total_duration_ms) / raw_total_ms)
        if (total_duration_ms is not None and total_duration_ms > 0 and raw_total_ms > 0.0)
        else 1.0
    )
    n_durs = len(clean_durs)
    out: list[dict[str, Any]] = []
    prev_end = 0
    for ch, pid_s, pid_e, w_idx in phoneme_char_spans:
        s_idx = max(0, min(n_durs, int(pid_s)))
        e_idx = max(s_idx, min(n_durs, int(pid_e)))
        start_ms = max(prev_end, round(sum(clean_durs[:s_idx]) * frame_ms * scale))
        end_ms = max(start_ms, round(sum(clean_durs[:e_idx]) * frame_ms * scale))
        if total_duration_ms is not None and total_duration_ms >= 0:
            start_ms = min(total_duration_ms, start_ms)
            end_ms = min(total_duration_ms, max(start_ms, end_ms))
        if end_ms > start_ms:
            prev_end = end_ms
            out.append(
                {
                    "phoneme": str(ch),
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "word_index": int(w_idx),
                }
            )
    return out


class PiperFarsiProvider:
    """Opt-in zero-cost CPU ONNX Persian TTS (<250 MiB RSS, RTF <= 0.25), governor-evictable."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded: bool = False
        self._model_path: Path | None = None
        self._config_path: Path | None = None
        self._phoneme_id_map: dict[str, list[int]] | None = None
        self._phoneme_type: str = "espeak"
        self._espeak_voice: str = "fa"
        self._sample_rate_hz: int = _PIPER_DEFAULT_SAMPLE_RATE_HZ
        self._noise_scale: float = _PIPER_DEFAULT_NOISE_SCALE
        self._length_scale: float = _PIPER_DEFAULT_LENGTH_SCALE
        self._noise_w: float = _PIPER_DEFAULT_NOISE_W
        self._num_speakers: int = 1
        self._session: Any = None
        self._session_options: Any = None
        self.manifest = PluginManifest(
            id="piper_farsi",
            kind=PluginKind.VOICE,
            name="Piper Farsi Local ONNX TTS",
            version="1.0.0",
            enabled=False,
            priority=45,
            ram_budget_mb=240,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["fa", "local_tts", "zero_credit", "evictable", "piper_onnx"],
            config={
                "license": "MIT",
                "commercial_safe": True,
                "max_rtf": 0.25,
                "onnx_cpu_mem_arena": False,
                "warm_idle_evict": True,
            },
            description=(
                "Opt-in MIT CPU ONNX Persian TTS (<250 MiB RSS, RTF <= 0.25); "
                "evictable by ResourceGovernor."
            ),
        )

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._loaded

    @property
    def session(self) -> Any:
        with self._lock:
            return self._session

    @property
    def session_options(self) -> Any:
        with self._lock:
            return self._session_options

    def _resolve_configured_model_path(self, model_path: Path | None = None) -> Path | None:
        if model_path is not None:
            return Path(model_path)
        raw_cfg = self.manifest.config.get("model_path")
        if isinstance(raw_cfg, Path):
            return raw_cfg
        if isinstance(raw_cfg, str) and raw_cfg.strip():
            return Path(raw_cfg.strip())
        return None

    def load(
        self,
        model_path: Path,
        *,
        config_path: Path | None = None,
        ort_module: Any = None,
    ) -> dict[str, Any]:
        """Lazily load Piper Farsi ONNX model atomically with 1-thread/no-arena options."""
        resolved_model = Path(model_path)
        new_options = create_onnx_session_options(ort_module=ort_module)
        cfg = _load_piper_config(resolved_model, config_path)
        raw_map = cfg.get("phoneme_id_map")
        parsed_map: dict[str, list[int]] | None = None
        if isinstance(raw_map, dict):
            parsed_map = {
                str(sym): [int(v) for v in vals if isinstance(v, int) and not isinstance(v, bool)]
                for sym, vals in raw_map.items()
                if isinstance(sym, str) and isinstance(vals, list) and vals
            }
        # Validate ALL replacement config fields into locals BEFORE instantiating/mutating state.
        raw_audio_cfg = cfg.get("audio")
        audio_cfg: dict[str, Any] = raw_audio_cfg if isinstance(raw_audio_cfg, dict) else {}
        raw_infer_cfg = cfg.get("inference")
        infer_cfg: dict[str, Any] = raw_infer_cfg if isinstance(raw_infer_cfg, dict) else {}
        raw_espeak_cfg = cfg.get("espeak")
        espeak_cfg: dict[str, Any] = raw_espeak_cfg if isinstance(raw_espeak_cfg, dict) else {}

        sr_raw = audio_cfg.get("sample_rate", _PIPER_DEFAULT_SAMPLE_RATE_HZ)
        if isinstance(sr_raw, bool):
            raise ValueError("Piper config audio.sample_rate must be an integer")
        sr = int(sr_raw)
        next_sample_rate = sr if 8000 <= sr <= 48000 else _PIPER_DEFAULT_SAMPLE_RATE_HZ
        next_noise_scale = float(infer_cfg.get("noise_scale", _PIPER_DEFAULT_NOISE_SCALE))
        next_length_scale = float(infer_cfg.get("length_scale", _PIPER_DEFAULT_LENGTH_SCALE))
        next_noise_w = float(infer_cfg.get("noise_w", _PIPER_DEFAULT_NOISE_W))
        for label, val in (
            ("noise_scale", next_noise_scale),
            ("length_scale", next_length_scale),
            ("noise_w", next_noise_w),
        ):
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"Piper config inference.{label} must be finite >= 0 (got {val!r})"
                )
        num_sp_raw = cfg.get("num_speakers", 1)
        if isinstance(num_sp_raw, bool):
            raise ValueError("Piper config num_speakers must be an integer")
        next_num_speakers = max(1, int(num_sp_raw))
        next_phoneme_type = str(cfg.get("phoneme_type") or "espeak").strip().lower()
        next_espeak_voice = str(espeak_cfg.get("voice") or "fa").strip() or "fa"

        new_session = _create_onnx_inference_session(
            resolved_model,
            new_options,
            ort_module=ort_module,
        )
        if new_session is None:
            raise RuntimeError(
                f"Failed to load Piper Farsi ONNX model from '{resolved_model}': "
                "file missing or onnxruntime unavailable"
            )

        with self._lock:
            self._sample_rate_hz = next_sample_rate
            self._noise_scale = next_noise_scale
            self._length_scale = next_length_scale
            self._noise_w = next_noise_w
            self._num_speakers = next_num_speakers
            self._phoneme_type = next_phoneme_type
            self._espeak_voice = next_espeak_voice
            self._model_path = resolved_model
            self._config_path = Path(config_path) if config_path is not None else None
            self._phoneme_id_map = parsed_map
            self._session_options = new_options
            self._session = new_session
            self._loaded = True
        return {
            "loaded": True,
            "provider_id": self.manifest.id,
            "model_path": str(resolved_model),
            "sample_rate_hz": next_sample_rate,
            "phoneme_type": next_phoneme_type,
            "session_active": True,
        }

    def evict(self) -> dict[str, Any]:
        """Evict warm Piper ONNX session from RAM when ResourceGovernor needs headroom."""
        with self._lock:
            was_loaded = self._loaded
            self._loaded = False
            self._session = None
            self._model_path = None
            self._config_path = None
            self._phoneme_id_map = None
            self._session_options = None
        if was_loaded:
            _trim_process_memory()
        return {
            "evicted": True,
            "was_loaded": was_loaded,
            "freed_budget_mb": self.manifest.ram_budget_mb if was_loaded else 0,
            "provider_id": self.manifest.id,
        }

    def healthcheck(self) -> dict[str, Any]:
        with self._lock:
            loaded = self._loaded
        return {
            "ok": True,
            "loaded": loaded,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "credit_cost": 0,
            "license": self.manifest.config.get("license", "MIT"),
            "commercial_safe": True,
            "max_rtf": float(self.manifest.config.get("max_rtf", 0.25)),
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0

    def synthesize(
        self,
        block: AudioBlockSpec,
        *,
        model_path: Path | None = None,
        config_path: Path | None = None,
        ort_module: Any = None,
        noise_scale: float | None = None,
        length_scale: float | None = None,
        noise_w: float | None = None,
        speaker_id: int | None = None,
        phonemizer: Callable[[str, str], str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run zero-cost Piper Farsi ONNX synthesis or dry-run timing-only preview."""
        eff_model_path = self._resolve_configured_model_path(model_path)
        with self._lock:
            if eff_model_path is not None and (
                self._session is None or self._model_path != eff_model_path
            ):
                self.load(
                    eff_model_path,
                    config_path=config_path,
                    ort_module=ort_module,
                )
            # Capture coherent session + config snapshot atomically against concurrent eviction.
            session = self._session
            phoneme_id_map = self._phoneme_id_map
            phoneme_type = self._phoneme_type
            espeak_voice = self._espeak_voice
            sample_rate_hz = self._sample_rate_hz
            cfg_noise = self._noise_scale
            cfg_len = self._length_scale
            cfg_nw = self._noise_w
            num_speakers = self._num_speakers

        max_rtf = float(self.manifest.config.get("max_rtf", 0.25))
        audio_bytes: bytes | None = None
        rtf = 0.0
        mode = "offline_fallback"
        ceil_word_timings: list[WordTiming] | None = None
        ceil_phoneme_timings: list[dict[str, Any]] | None = None

        if session is not None and callable(getattr(session, "run", None)):
            words, phoneme_ids, word_phoneme_spans, phoneme_char_spans = (
                _text_to_piper_phoneme_ids_detailed(
                    block.combined_tts_text,
                    phoneme_id_map,
                    phoneme_type=phoneme_type,
                    espeak_voice=espeak_voice,
                    phonemizer=phonemizer,
                )
            )
            if not phoneme_ids:
                raise RuntimeError(
                    f"Piper Farsi phoneme mapping produced 0 IDs for phoneme_type={phoneme_type!r}"
                )
            try:
                np: Any = importlib.import_module("numpy")
            except ImportError:
                np = None

            eff_noise = cfg_noise if noise_scale is None else float(noise_scale)
            eff_len = cfg_len if length_scale is None else float(length_scale)
            eff_nw = cfg_nw if noise_w is None else float(noise_w)

            if np is not None:
                feed: dict[str, Any] = {
                    "input": np.asarray([phoneme_ids], dtype=np.int64),
                    "input_lengths": np.asarray([len(phoneme_ids)], dtype=np.int64),
                    "scales": np.asarray([eff_noise, eff_len, eff_nw], dtype=np.float32),
                }
                if num_speakers > 1 or speaker_id is not None:
                    feed["sid"] = np.asarray([int(speaker_id or 0)], dtype=np.int64)
            else:
                feed = {
                    "input": [list(phoneme_ids)],
                    "input_lengths": [len(phoneme_ids)],
                    "scales": [eff_noise, eff_len, eff_nw],
                }
                if num_speakers > 1 or speaker_id is not None:
                    feed["sid"] = [int(speaker_id or 0)]

            t0 = time.perf_counter()
            outputs = session.run(None, feed)
            elapsed_s = max(0.0, time.perf_counter() - t0)

            if np is not None:
                raw_arr = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
                raw_audio: Any = raw_arr
                audio_len = int(raw_arr.size)
            else:
                raw_list = _flatten_floats(outputs[0])
                raw_audio = raw_list
                audio_len = len(raw_list)

            audio_bytes = _encode_mono_pcm16_wav(raw_audio, sample_rate=sample_rate_hz)
            audio_dur_s = audio_len / float(sample_rate_hz) if audio_len > 0 else 0.0
            rtf = round(elapsed_s / audio_dur_s, 4) if audio_dur_s > 0.0 else 0.0
            total_ms = max(0, round(audio_dur_s * 1000.0))
            if len(outputs) >= 2 and outputs[1] is not None and word_phoneme_spans is not None:
                raw_ceil = _flatten_floats(outputs[1])
                if (
                    len(raw_ceil) == len(phoneme_ids)
                    and all(math.isfinite(d) and d >= 0.0 for d in raw_ceil)
                    and sum(sum(raw_ceil[s:e]) for s, e in word_phoneme_spans) > 0.0
                ):
                    ceil_word_timings = extract_piper_word_timings_from_ceil_durations(
                        words,
                        word_phoneme_spans,
                        raw_ceil,
                        sample_rate_hz=sample_rate_hz,
                        total_duration_ms=total_ms,
                    )
                    if phoneme_char_spans:
                        ceil_phoneme_timings = extract_piper_phoneme_timings_from_ceil_durations(
                            phoneme_char_spans,
                            raw_ceil,
                            sample_rate_hz=sample_rate_hz,
                            total_duration_ms=total_ms,
                        )
            mode = "onnx"
        elif dry_run:
            cleaned = _TINY_AVA_INLINE_TAG_RE.sub(" ", block.combined_tts_text or "")
            words = [tok for tok in normalize_persian(cleaned).split() if tok]
            total_ms = sum(max(120, min(650, len(w) * 55)) for w in words)
        else:
            raise RuntimeError(
                "Piper Farsi ONNX model is unavailable for live synthesis; "
                "load a valid model_path or pass dry_run=True for timing-only preview"
            )

        if ceil_word_timings is not None:
            timings = ceil_word_timings
            source_aligner = "piper_farsi_ceil_onnx"
            timeline_total_ms = max(total_ms, timings[-1].end_ms if timings else 0)
        else:
            timings = []
            total_chars = max(1, sum(len(w) for w in words))
            cursor_ms = 0.0
            prev_end = 0
            for w in words:
                start_ms = max(prev_end, round(cursor_ms))
                cursor_ms += total_ms * (len(w) / float(total_chars))
                end_ms = max(start_ms, round(cursor_ms))
                prev_end = end_ms
                timings.append(
                    WordTiming(word=w, display_word=w, start_ms=start_ms, end_ms=end_ms)
                )
            source_aligner = "piper_farsi_onnx" if mode == "onnx" else "piper_farsi_dry_run"
            timeline_total_ms = timings[-1].end_ms if timings else 0
        timeline = WordTimelineV1(
            source_aligner=source_aligner,
            total_duration_ms=timeline_total_ms,
            words=timings,
            token_crosswalk=[
                {"tts_index": i, "tts_word": item.word, "display_word": item.display_word}
                for i, item in enumerate(timings)
            ],
        )
        result_payload: dict[str, Any] = {
            "audio_bytes": audio_bytes,
            "alignment": _word_timeline_to_char_alignment(timeline),
            "word_timeline": timeline,
            "output_format": "wav",
            "sample_rate_hz": sample_rate_hz,
            "channels": 1,
            "credits_spent": 0,
            "actual_credits": 0,
            "ext": "wav",
            "provider_id": self.manifest.id,
            "mode": mode,
            "rtf": rtf,
            "rtf_within_budget": rtf <= max_rtf,
        }
        if ceil_phoneme_timings:
            result_payload["phoneme_timings"] = ceil_phoneme_timings
        return result_payload


def split_speech_min_prob_cuts(
    frame_probs: Sequence[float],
    *,
    frame_ms: int = 20,
    limit_s: float = 20.0,
    edge_margin_ratio: float = 0.1,
) -> list[tuple[int, int]]:
    """Iterative minimum-probability splitter for long speech (salute-developers/GigaAM).

    Splits a contiguous speech probability timeline exceeding ``limit_s`` at the lowest-prob
    interior frame preserving minimum partition count and edge margin ``edge_margin_ratio``.
    """
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if not math.isfinite(limit_s) or limit_s <= 0.0:
        raise ValueError("limit_s must be a positive finite float")
    if not math.isfinite(edge_margin_ratio) or not (0.0 <= edge_margin_ratio < 0.45):
        raise ValueError("edge_margin_ratio must be in [0.0, 0.45)")

    probs = [float(p) for p in frame_probs]
    n = len(probs)
    if n == 0:
        return []
    limit_frames = math.floor(limit_s * 1000.0 / float(frame_ms))
    if limit_frames < 1:
        raise ValueError(
            f"limit_s={limit_s} is shorter than a single frame ({frame_ms} ms)"
        )
    if n <= limit_frames:
        return [(0, n * frame_ms)]

    # Iterative stack-based partition producing left-to-right (start_ms, end_ms) spans.
    result: list[tuple[int, int]] = []
    stack: list[tuple[int, int]] = [(0, n)]
    while stack:
        lo, hi = stack.pop()
        length = hi - lo
        if length <= limit_frames:
            result.append((lo * frame_ms, hi * frame_ms))
            continue
        parts = math.ceil(length / float(limit_frames))
        margin = min(max(1, round(limit_frames * edge_margin_ratio)), max(1, (length - 1) // 2))
        candidates: list[int] = []
        for k in range(lo + margin, hi - margin + 1):
            left_parts = math.ceil((k - lo) / float(limit_frames))
            right_parts = math.ceil((hi - k) / float(limit_frames))
            if left_parts + right_parts == parts:
                candidates.append(k)
        cut = lo + (length // 2) if not candidates else min(candidates, key=lambda idx: probs[idx])
        stack.append((cut, hi))
        stack.append((lo, cut))
    return result


def _sigmoid_clamped(val: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, val))))


def _compute_log_mel_features(
    floats: Sequence[float],
    *,
    sample_rate: int,
    n_mels: int = 64,
    win_length: int = 400,
    hop_length: int = 160,
    np_mod: Any = None,
) -> tuple[Any, int]:
    """Compute log-mel spectrogram ``[1, n_mels, n_frames]`` for upstream GigaAMVAD ONNX."""
    n_fft = 1
    while n_fft < win_length:
        n_fft <<= 1
    n_bins = n_fft // 2 + 1
    pad = win_length // 2
    padded = ([0.0] * pad) + [float(x) for x in floats] + ([0.0] * pad)
    n_frames = max(1, 1 + max(0, len(padded) - win_length) // hop_length)

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    lo_mel = _hz_to_mel(0.0)
    hi_mel = _hz_to_mel(float(sample_rate) * 0.5)
    mel_pts = [lo_mel + (hi_mel - lo_mel) * i / float(n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [_mel_to_hz(m) for m in mel_pts]
    bin_pts = [int(math.floor((n_fft + 1) * hz / float(sample_rate))) for hz in hz_pts]

    if np_mod is not None:
        win = np_mod.hanning(win_length).astype(np_mod.float32)
        sig = np_mod.asarray(padded, dtype=np_mod.float32)
        frames = np_mod.zeros((n_frames, n_fft), dtype=np_mod.float32)
        for idx in range(n_frames):
            start = idx * hop_length
            seg = sig[start : start + win_length]
            seg_len = int(seg.shape[0])
            if seg_len > 0:
                frames[idx, :seg_len] = seg * win[:seg_len]
        spec = np_mod.fft.rfft(frames, n=n_fft, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np_mod.float32)
        fb = np_mod.zeros((n_mels, n_bins), dtype=np_mod.float32)
        for m in range(n_mels):
            left, center, right = bin_pts[m], bin_pts[m + 1], bin_pts[m + 2]
            if center > left:
                for b in range(max(0, left), min(n_bins, center)):
                    fb[m, b] = (b - left) / float(center - left)
            if right > center:
                for b in range(max(0, center), min(n_bins, right)):
                    fb[m, b] = (right - b) / float(right - center)
            if left == center == right and 0 <= center < n_bins:
                fb[m, center] = 1.0
        mel_e = fb @ power.T  # [n_mels, n_frames]
        log_mel = np_mod.log(np_mod.maximum(mel_e, 1e-6)).astype(np_mod.float32)
        return log_mel[np_mod.newaxis, :, :], n_frames

    # Pure-Python fallback when numpy is unavailable.
    win_py = [
        0.5 - 0.5 * math.cos(2.0 * math.pi * k / float(max(1, win_length - 1)))
        for k in range(win_length)
    ]
    mel_rows: list[list[float]] = [[0.0] * n_frames for _ in range(n_mels)]
    for t_idx in range(n_frames):
        start = t_idx * hop_length
        seg = padded[start : start + win_length]
        energy = sum((seg[i] * win_py[i]) ** 2 for i in range(len(seg))) / float(max(1, win_length))
        val = math.log(max(energy, 1e-6))
        for m in range(n_mels):
            mel_rows[m][t_idx] = val
    return [mel_rows], n_frames


def _classify_gigaam_session_interface(session: Any) -> tuple[str, dict[str, Any]]:
    """Inspect GigaAMVAD ONNX inputs: ``features_lengths``, ``waveform``, or ``unsupported``."""
    get_inputs = getattr(session, "get_inputs", None)
    if not callable(get_inputs):
        return "waveform", {"audio": "input"}
    try:
        metas = list(get_inputs())
    except Exception:
        return "waveform", {"audio": "input"}
    if not metas:
        return "waveform", {"audio": "input"}

    if len(metas) == 1:
        shape = getattr(metas[0], "shape", None)
        if isinstance(shape, (list, tuple)) and len(shape) >= 3:
            return "unsupported", {}
        name = str(getattr(metas[0], "name", "input") or "input")
        return "waveform", {"audio": name}

    if len(metas) == 2:
        feat_meta: Any = None
        len_meta: Any = None
        for m in metas:
            name = str(getattr(m, "name", "") or "").lower()
            shape = getattr(m, "shape", None)
            if "len" in name:
                len_meta = m
            elif (
                "feat" in name
                or "mel" in name
                or "input" in name
                or (isinstance(shape, (list, tuple)) and len(shape) == 3 and feat_meta is None)
            ):
                feat_meta = m
            elif isinstance(shape, (list, tuple)) and len(shape) == 1 and len_meta is None:
                len_meta = m
        if feat_meta is not None and len_meta is not None and feat_meta is not len_meta:
            feat_shape = getattr(feat_meta, "shape", None)
            model_n_mels: int | None = None
            if (
                isinstance(feat_shape, (list, tuple))
                and len(feat_shape) >= 2
                and isinstance(feat_shape[1], int)
                and feat_shape[1] > 0
            ):
                model_n_mels = int(feat_shape[1])
            return "features_lengths", {
                "features": str(getattr(feat_meta, "name", "features")),
                "lengths": str(getattr(len_meta, "name", "lengths")),
                "n_mels": model_n_mels,
            }
        return "unsupported", {}

    return "unsupported", {}


class GigaAmVadSegmenter:
    """Opt-in 1.33M MIT GigaAMVAD ONNX wrapper (84.9% ESC-50 noise rejection, 0 MiB when off).

    Supports both the upstream ``salute-developers/GigaAM`` ``to_onnx()`` 2-input export
    (``features [1, n_mels, T]`` + ``lengths [1]`` -> ``logits`` + ``sigmoid``) and
    single-input waveform ONNX exports, with exact sample-hop RMS fallback when no model is loaded.
    """

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        ort_module: Any = None,
        n_mels: int = 64,
        win_length: int = 400,
        hop_length: int = 160,
        subsampling_factor: int | None = None,
        step_ms: float | None = None,
    ) -> None:
        if isinstance(n_mels, bool) or int(n_mels) <= 0:
            raise ValueError("n_mels must be a positive integer")
        if isinstance(win_length, bool) or int(win_length) <= 0:
            raise ValueError("win_length must be a positive integer")
        if isinstance(hop_length, bool) or int(hop_length) <= 0:
            raise ValueError("hop_length must be a positive integer")
        if subsampling_factor is not None and (
            isinstance(subsampling_factor, bool) or int(subsampling_factor) <= 0
        ):
            raise ValueError("subsampling_factor must be a positive integer")
        if step_ms is not None and (
            isinstance(step_ms, bool)
            or not math.isfinite(float(step_ms))
            or float(step_ms) <= 0.0
        ):
            raise ValueError("step_ms must be a positive finite float")

        self.license: str = "MIT"
        self.commercial_safe: bool = True
        self.model_params_m: float = 1.33
        self.esc50_rejection_pct: float = 84.9
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self._n_mels: int = int(n_mels)
        self._win_length: int = int(win_length)
        self._hop_length: int = int(hop_length)
        self._subsampling_factor: int | None = (
            int(subsampling_factor) if subsampling_factor is not None else None
        )
        self._step_ms: float | None = float(step_ms) if step_ms is not None else None
        self._session_options: Any = create_onnx_session_options(ort_module=ort_module)
        self._session: Any = None
        self._session_interface: str = "none"
        self._session_binding: dict[str, Any] = {}
        if self.model_path is not None:
            sess = _create_onnx_inference_session(
                self.model_path,
                self._session_options,
                ort_module=ort_module,
            )
            if sess is not None:
                iface, binding = _classify_gigaam_session_interface(sess)
                if iface == "unsupported":
                    raise ValueError(
                        "Unsupported GigaAMVAD ONNX model input signature; expected upstream "
                        "(features, lengths) or a single waveform input"
                    )
                self._session = sess
                self._session_interface = iface
                self._session_binding = binding

    @property
    def session_options(self) -> Any:
        return self._session_options

    @property
    def session(self) -> Any:
        return self._session

    def close(self) -> None:
        self._session = None
        self._session_interface = "none"
        self._session_binding = {}
        gc.collect()
        _trim_process_memory()

    def _predict_frame_probs_onnx(
        self,
        floats: list[float],
        *,
        sample_rate: int,
        frame_ms: int,
    ) -> tuple[list[float], float] | None:
        if self._session is None or not callable(getattr(self._session, "run", None)):
            return None
        try:
            np_mod: Any = importlib.import_module("numpy")
        except ImportError:
            np_mod = None

        iface = self._session_interface
        binding = self._session_binding
        if iface == "none":
            iface, binding = _classify_gigaam_session_interface(self._session)
            if iface == "unsupported":
                raise ValueError(
                    "Unsupported GigaAMVAD ONNX model input signature; expected upstream "
                    "(features, lengths) or a single waveform input"
                )

        out_name = ""
        get_outputs = getattr(self._session, "get_outputs", None)
        if callable(get_outputs):
            with contextlib.suppress(Exception):
                out_metas = list(get_outputs())
                if out_metas and getattr(out_metas[0], "name", None):
                    out_name = str(out_metas[0].name).lower()

        if iface == "features_lengths":
            eff_n_mels = int(binding.get("n_mels") or self._n_mels)
            feat_tensor, n_mel_frames = _compute_log_mel_features(
                floats,
                sample_rate=sample_rate,
                n_mels=eff_n_mels,
                win_length=self._win_length,
                hop_length=self._hop_length,
                np_mod=np_mod,
            )
            len_tensor: Any = (
                np_mod.asarray([n_mel_frames], dtype=np_mod.int64)
                if np_mod is not None
                else [n_mel_frames]
            )
            outputs = self._session.run(
                None,
                {binding["features"]: feat_tensor, binding["lengths"]: len_tensor},
            )
            if not outputs:
                return None
            raw = _flatten_floats(outputs[0])
            if not raw:
                return None
            is_explicit_probs = "prob" in out_name and all(
                math.isfinite(v) and 0.0 <= v <= 1.0 for v in raw
            )
            probs = [
                (
                    max(0.0, min(1.0, v))
                    if is_explicit_probs
                    else _sigmoid_clamped(v)
                )
                if math.isfinite(v)
                else 0.0
                for v in raw
            ]
            if self._step_ms is not None:
                step_ms = self._step_ms
            elif self._subsampling_factor is not None:
                step_ms = (self._subsampling_factor * self._hop_length * 1000.0) / float(
                    sample_rate
                )
            else:
                inferred_sub = max(1, round(n_mel_frames / float(max(1, len(probs)))))
                step_ms = (inferred_sub * self._hop_length * 1000.0) / float(sample_rate)
            return probs, step_ms

        # Single-input waveform ONNX export path
        in_name = str(binding.get("audio") or "input")
        wav_tensor: Any = (
            np_mod.asarray([floats], dtype=np_mod.float32) if np_mod is not None else [floats]
        )
        outputs = self._session.run(None, {in_name: wav_tensor})
        if not outputs:
            return None
        raw = _flatten_floats(outputs[0])
        if not raw:
            return None
        looks_like_logits = "logit" in out_name or any(
            math.isfinite(v) and (v < 0.0 or v > 1.0) for v in raw
        )
        probs = [
            (_sigmoid_clamped(v) if looks_like_logits else max(0.0, min(1.0, v)))
            if math.isfinite(v)
            else 0.0
            for v in raw
        ]
        total_ms = (len(floats) * 1000.0) / float(sample_rate)
        step_ms = (
            self._step_ms
            if self._step_ms is not None
            else (total_ms / float(max(1, len(probs))))
        )
        return probs, step_ms

    def detect_speech_segments(
        self,
        pcm16_bytes: bytes | Sequence[float],
        *,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        speech_threshold: float = 0.5,
        neg_threshold: float = 0.35,
        speech_pad_ms: int = 30,
        min_speech_ms: int = 90,
        min_silence_ms: int = 200,
        max_speech_duration_s: float | None = 20.0,
    ) -> list[dict[str, int]]:
        """Detect speech spans using GigaAMVAD ONNX (or RMS fallback) + min-prob long splitting."""
        if isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if isinstance(frame_ms, bool) or frame_ms <= 0:
            raise ValueError("frame_ms must be a positive integer")
        if (
            isinstance(speech_threshold, bool)
            or isinstance(neg_threshold, bool)
            or not math.isfinite(float(speech_threshold))
            or not math.isfinite(float(neg_threshold))
            or not (0.0 <= float(neg_threshold) <= float(speech_threshold) <= 1.0)
        ):
            raise ValueError("Require finite 0.0 <= neg_threshold <= speech_threshold <= 1.0")
        if isinstance(speech_pad_ms, bool) or speech_pad_ms < 0:
            raise ValueError("speech_pad_ms must be non-negative")
        if isinstance(min_speech_ms, bool) or min_speech_ms < 0:
            raise ValueError("min_speech_ms must be non-negative")
        if isinstance(min_silence_ms, bool) or min_silence_ms < 0:
            raise ValueError("min_silence_ms must be non-negative")
        if max_speech_duration_s is not None and (
            isinstance(max_speech_duration_s, bool)
            or not math.isfinite(float(max_speech_duration_s))
            or float(max_speech_duration_s) <= 0.0
        ):
            raise ValueError("max_speech_duration_s must be a positive finite float")

        floats = (
            _decode_pcm16_or_floats(bytes(pcm16_bytes))
            if isinstance(pcm16_bytes, (bytes, bytearray, memoryview))
            else [float(x) for x in pcm16_bytes]
        )
        total_samples = len(floats)
        if total_samples == 0:
            return []
        total_ms = round(total_samples * 1000.0 / float(sample_rate))

        onnx_pred = self._predict_frame_probs_onnx(
            floats, sample_rate=sample_rate, frame_ms=frame_ms
        )
        if onnx_pred is not None:
            probs, eff_frame_ms = onnx_pred
            rms_hop: int | None = None
        else:
            rms_hop = max(1, round(sample_rate * frame_ms / 1000.0))
            n_frames = (total_samples + rms_hop - 1) // rms_hop
            probs = [
                min(
                    1.0,
                    _frame_rms(floats[i * rms_hop : min(total_samples, (i + 1) * rms_hop)]) / 0.04,
                )
                for i in range(n_frames)
            ]
            eff_frame_ms = (rms_hop * 1000.0) / float(sample_rate)

        def _idx_to_ms(idx: int) -> int:
            if rms_hop is not None:
                samp = min(total_samples, idx * rms_hop)
                return min(total_ms, round(samp * 1000.0 / float(sample_rate)))
            return min(total_ms, round(idx * eff_frame_ms))

        n_probs = len(probs)
        raw_spans: list[tuple[int, int]] = []
        in_speech = False
        start_idx = 0
        for idx, p in enumerate(probs):
            if not in_speech and p >= speech_threshold:
                in_speech = True
                start_idx = idx
            elif in_speech and p < neg_threshold:
                in_speech = False
                s_ms = _idx_to_ms(start_idx)
                e_ms = _idx_to_ms(idx)
                if e_ms > s_ms:
                    raw_spans.append((s_ms, e_ms))
        if in_speech:
            s_ms = _idx_to_ms(start_idx)
            if total_ms > s_ms:
                raw_spans.append((s_ms, total_ms))
        if not raw_spans:
            return []

        merged: list[list[int]] = [[raw_spans[0][0], raw_spans[0][1]]]
        for seg_s, seg_e in raw_spans[1:]:
            if seg_s - merged[-1][1] < min_silence_ms:
                merged[-1][1] = max(merged[-1][1], seg_e)
            else:
                merged.append([seg_s, seg_e])

        limit_ms_cap: int | None = None
        if max_speech_duration_s is not None and max_speech_duration_s > 0.0:
            limit_ms_cap = round(max_speech_duration_s * 1000.0)
            split_out: list[list[int]] = []
            for seg_s, seg_e in merged:
                if seg_e - seg_s <= limit_ms_cap:
                    split_out.append([seg_s, seg_e])
                    continue
                i_lo = max(0, min(n_probs - 1, int(seg_s / max(1e-6, eff_frame_ms))))
                i_hi = max(i_lo + 1, min(n_probs, math.ceil(seg_e / max(1e-6, eff_frame_ms))))
                sub_cuts = split_speech_min_prob_cuts(
                    probs[i_lo:i_hi],
                    frame_ms=max(1, round(eff_frame_ms)),
                    limit_s=max_speech_duration_s,
                )
                for cut_idx, (sub_s, sub_e) in enumerate(sub_cuts):
                    cs = min(seg_e, seg_s + sub_s)
                    ce = seg_e if cut_idx == len(sub_cuts) - 1 else min(seg_e, seg_s + sub_e)
                    if ce > cs:
                        split_out.append([cs, ce])
            merged = split_out

        if speech_pad_ms > 0:
            padded: list[list[int]] = []
            for s, e in merged:
                if limit_ms_cap is not None:
                    remaining = max(0, limit_ms_cap - (e - s))
                    left_pad = min(speech_pad_ms, remaining // 2)
                    right_pad = min(speech_pad_ms, remaining - left_pad)
                else:
                    left_pad = speech_pad_ms
                    right_pad = speech_pad_ms
                padded.append([max(0, s - left_pad), min(total_ms, e + right_pad)])
            for i in range(1, len(padded)):
                if padded[i - 1][1] > padded[i][0]:
                    mid = (padded[i - 1][1] + padded[i][0]) // 2
                    padded[i - 1][1] = mid
                    padded[i][0] = mid
            merged = padded

        return [
            {"start_ms": s, "end_ms": e}
            for s, e in merged
            if (e - s) >= min_speech_ms
        ]
