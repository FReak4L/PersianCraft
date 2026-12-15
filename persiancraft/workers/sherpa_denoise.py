"""Opt-in CPU ONNX studio speech denoiser worker (sherpa-onnx GTCRN / DPDFNet2).

Zero mandatory dependencies and 0 MiB RAM when unused:
- ``gtcrn_simple.onnx``: 0.51 MB @ 16 kHz (~35 MiB RSS, >25x real-time on CPU).
- ``dpdfnet2_48khz_hr.onnx``: 10.11 MB @ 48 kHz studio full-band (~90 MiB RSS, 8-15x lighter
  than CPU Demucs for talking-head / narration cleanup).
- Enforces ONNX CPU arena/thread caps (``enable_cpu_mem_arena=False``,
  ``enable_mem_pattern=False``, ``intra_op_num_threads <= 2``, ``inter_op_num_threads = 1``),
  path containment, atomic output write, and ``gc.collect()`` + ``malloc_trim(0)``.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import math
import struct
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "SHERPA_DENOISE_PRESETS",
    "build_sherpa_denoise_session_options",
    "denoise_pcm_samples_onnx",
    "denoise_wav_file",
    "resolve_sherpa_denoise_preset",
]

SHERPA_DENOISE_PRESETS: dict[str, dict[str, Any]] = {
    "gtcrn_simple": {
        "model_file": "gtcrn_simple.onnx",
        "sample_rate_hz": 16000,
        "frame_samples": 256,
        "n_fft": 512,
        "size_mb": 0.51,
        "ram_budget_mb": 48,
        "license": "Apache-2.0",
    },
    "dpdfnet2_48khz_hr": {
        "model_file": "dpdfnet2_48khz_hr.onnx",
        "sample_rate_hz": 48000,
        "frame_samples": 480,
        "n_fft": 960,
        "size_mb": 10.11,
        "ram_budget_mb": 110,
        "license": "Apache-2.0",
    },
}


def _trim_process_memory() -> bool:
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
            return True
    except OSError:
        return False
    return False


def resolve_sherpa_denoise_preset(preset: str = "gtcrn_simple") -> dict[str, Any]:
    """Return immutable preset metadata for ``gtcrn_simple`` or ``dpdfnet2_48khz_hr``."""
    key = str(preset or "").strip().lower()
    if key not in SHERPA_DENOISE_PRESETS:
        raise ValueError(
            f"Unknown sherpa denoise preset {preset!r}; "
            f"expected one of {sorted(SHERPA_DENOISE_PRESETS)}"
        )
    return dict(SHERPA_DENOISE_PRESETS[key])


def build_sherpa_denoise_session_options(
    ort_module: Any = None, *, cpu_threads: int = 2
) -> Any:
    """Create bounded ONNX SessionOptions (arena off, mem-pattern off, <=2 CPU threads)."""
    if isinstance(cpu_threads, bool) or int(cpu_threads) <= 0:
        raise ValueError("cpu_threads must be a positive integer")
    bounded_threads = max(1, min(2, int(cpu_threads)))
    if ort_module is not None and hasattr(ort_module, "SessionOptions"):
        opts = ort_module.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.intra_op_num_threads = bounded_threads
        opts.inter_op_num_threads = 1
        return opts
    return {
        "enable_cpu_mem_arena": False,
        "enable_mem_pattern": False,
        "intra_op_num_threads": bounded_threads,
        "inter_op_num_threads": 1,
    }


def _flatten_floats(val: Any) -> list[float]:
    if hasattr(val, "reshape") and hasattr(val, "tolist"):
        return [float(x) for x in val.reshape(-1).tolist()]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [float(val)]
    out: list[float] = []
    if isinstance(val, (list, tuple)):
        for item in val:
            out.extend(_flatten_floats(item))
    return out


def _build_zero_state_tensor(inp_meta: Any, np_module: Any) -> Any:
    raw_shape = getattr(inp_meta, "shape", None)
    dims: list[int] = []
    if isinstance(raw_shape, (list, tuple)):
        for d in raw_shape:
            dims.append(int(d) if isinstance(d, int) and d > 0 else 1)
    if not dims:
        dims = [1]
    if np_module is not None:
        return np_module.zeros(tuple(dims), dtype=np_module.float32)

    def _make_nested(dim_idx: int) -> Any:
        if dim_idx >= len(dims):
            return 0.0
        return [_make_nested(dim_idx + 1) for _ in range(dims[dim_idx])]

    return _make_nested(0)


def denoise_pcm_samples_onnx(
    samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int,
    session: Any,
    preset: str = "gtcrn_simple",
    chunk_samples: int | None = None,
) -> list[float]:
    """Run streaming frame/chunk ONNX speech enhancement over mono float/PCM16 audio.

    Supports both stateful ``(audio_chunk, *states) -> (clean_chunk, *next_states)`` and
    stateless ``(audio_chunk,) -> (clean_chunk,)`` ONNX denoiser graphs.
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if session is None or not callable(getattr(session, "run", None)):
        raise ValueError("session must expose a callable .run() method")

    cfg = resolve_sherpa_denoise_preset(preset)
    if isinstance(samples, (bytes, bytearray)):
        if len(samples) % 2 != 0:
            raise ValueError("PCM16 sample buffer must have an even byte length")
        n_samp = len(samples) // 2
        ints = struct.unpack(f"<{n_samp}h", samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in samples]

    total = len(floats)
    if total == 0:
        return []

    if chunk_samples is not None:
        if isinstance(chunk_samples, bool) or int(chunk_samples) <= 0:
            raise ValueError("chunk_samples must be a positive integer")
        eff_chunk = int(chunk_samples)
    else:
        eff_chunk = max(1, int(cfg["frame_samples"]))

    try:
        np_mod: Any = importlib.import_module("numpy")
    except ImportError:
        np_mod = None

    in_metas: list[Any] = []
    get_inputs = getattr(session, "get_inputs", None)
    if callable(get_inputs):
        with contextlib.suppress(Exception):
            in_metas = list(get_inputs())
    audio_in_name = str(getattr(in_metas[0], "name", "input")) if in_metas else "input"
    state_names = [
        str(getattr(m, "name", f"state_{idx}")) for idx, m in enumerate(in_metas[1:])
    ]
    states = [_build_zero_state_tensor(m, np_mod) for m in in_metas[1:]]

    cleaned: list[float] = []
    for offset in range(0, total, eff_chunk):
        piece = floats[offset : offset + eff_chunk]
        actual_len = len(piece)
        if actual_len < eff_chunk:
            piece = [*piece, *([0.0] * (eff_chunk - actual_len))]
        audio_tensor: Any = (
            np_mod.asarray([piece], dtype=np_mod.float32) if np_mod is not None else [piece]
        )
        feed: dict[str, Any] = {audio_in_name: audio_tensor}
        for name, st_val in zip(state_names, states, strict=True):
            feed[name] = st_val

        outputs = session.run(None, feed)
        if not outputs:
            raise RuntimeError("Sherpa ONNX denoiser session returned empty outputs")
        out_chunk = _flatten_floats(outputs[0])[:actual_len]
        for val in out_chunk:
            clamped = max(-1.0, min(1.0, val)) if math.isfinite(val) else 0.0
            cleaned.append(clamped)
        if len(outputs) > 1 and state_names:
            for s_idx in range(min(len(state_names), len(outputs) - 1)):
                states[s_idx] = outputs[s_idx + 1]

    return cleaned


def _check_path_contained(path: Path, allowed_roots: Sequence[Path] | None) -> Path:
    resolved = path.resolve()
    if allowed_roots is not None:
        roots = [Path(r).resolve() for r in allowed_roots]
        if not any(resolved.is_relative_to(root) for root in roots):
            raise ValueError(f"Path {resolved} is outside allowed_roots")
    return resolved


def denoise_wav_file(
    input_wav: Path,
    output_wav: Path,
    *,
    model_path: Path | None = None,
    preset: str = "gtcrn_simple",
    allowed_roots: Sequence[Path] | None = None,
    ort_module: Any = None,
    session: Any = None,
    cpu_threads: int = 2,
) -> dict[str, Any]:
    """Denoise a 16-bit PCM WAV file via isolated ONNX session with atomic write & trim."""
    cfg = resolve_sherpa_denoise_preset(preset)
    in_resolved = _check_path_contained(Path(input_wav), allowed_roots)
    out_resolved = _check_path_contained(Path(output_wav), allowed_roots)
    if not in_resolved.is_file():
        raise FileNotFoundError(f"Input WAV not found: {in_resolved}")

    try:
        with wave.open(str(in_resolved), "rb") as wf:
            sr = int(wf.getframerate())
            channels = int(wf.getnchannels())
            sampwidth = int(wf.getsampwidth())
            raw = wf.readframes(wf.getnframes())
    except (EOFError, wave.Error, OSError) as exc:
        raise ValueError(f"Invalid or truncated WAV file: {exc}") from exc

    if sr <= 0:
        raise ValueError(f"WAV header sample_rate must be positive (got {sr})")
    if channels <= 0:
        raise ValueError(f"WAV header channels must be positive (got {channels})")
    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported (got {sampwidth * 8}-bit)")

    n_total = len(raw) // 2
    ints = struct.unpack(f"<{n_total}h", raw[: n_total * 2])
    if channels <= 1:
        mono = [v / 32768.0 for v in ints]
    else:
        mono = [
            sum(ints[i : i + channels]) / (32768.0 * channels)
            for i in range(0, len(ints) - channels + 1, channels)
        ]

    owned_session = False
    active_session = session
    opts: Any = None
    try:
        if active_session is None:
            if model_path is None:
                raise FileNotFoundError(
                    f"Sherpa denoise ONNX model missing for preset={preset!r}"
                )
            resolved_model = _check_path_contained(Path(model_path), allowed_roots)
            if not resolved_model.is_file():
                raise FileNotFoundError(
                    f"Sherpa denoise ONNX model missing for preset={preset!r}"
                )
            ort = ort_module
            if ort is None:
                try:
                    ort = importlib.import_module("onnxruntime")
                except ImportError as exc:
                    raise RuntimeError(
                        "onnxruntime is required for live Sherpa ONNX denoising"
                    ) from exc
            opts = build_sherpa_denoise_session_options(ort, cpu_threads=cpu_threads)
            active_session = ort.InferenceSession(
                str(resolved_model),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            owned_session = True

        enhanced = denoise_pcm_samples_onnx(
            mono,
            sample_rate=sr,
            session=active_session,
            preset=preset,
        )
    finally:
        if owned_session:
            active_session = None
            gc.collect()
            _trim_process_memory()

    out_ints = [max(-32768, min(32767, round(x * 32767.0))) for x in enhanced]
    out_bytes = struct.pack(f"<{len(out_ints)}h", *out_ints) if out_ints else b""
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_resolved.with_suffix(out_resolved.suffix + ".tmp")
    try:
        with wave.open(str(tmp_path), "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(sr)
            out_wf.writeframes(out_bytes)
        tmp_path.replace(out_resolved)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return {
        "preset": preset,
        "model_file": cfg["model_file"],
        "input_path": str(in_resolved),
        "output_path": str(out_resolved),
        "sample_rate_hz": sr,
        "samples_processed": len(enhanced),
        "duration_ms": round(len(enhanced) * 1000.0 / float(sr)),
        "ram_budget_mb": cfg["ram_budget_mb"],
    }


def inspect_sherpa_preset_metadata(preset: str = "gtcrn_simple") -> Mapping[str, Any]:
    """Expose validated preset metadata for CLI/orchestrator budgeting."""
    return resolve_sherpa_denoise_preset(preset)
