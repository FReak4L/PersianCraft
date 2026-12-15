"""Opt-in CPU ONNX studio speech denoiser worker (sherpa-onnx GTCRN / DPDFNet2).

Zero mandatory dependencies and 0 MiB RAM when unused:
- ``gtcrn_simple.onnx``: 0.51 MB @ 16 kHz (~35 MiB RSS, >25x real-time on CPU), spectral
  STFT ``[1, 257, 1, 2]`` input/output with 512-point sqrt-Hann 50% overlap-add iSTFT.
- ``dpdfnet2_48khz_hr.onnx``: 10.11 MB @ 48 kHz studio full-band (~90 MiB RSS, 8-15x lighter
  than CPU Demucs for talking-head / narration cleanup).
- Enforces ONNX CPU arena/thread caps (``enable_cpu_mem_arena=False``,
  ``enable_mem_pattern=False``, ``intra_op_num_threads <= 2``, ``inter_op_num_threads = 1``),
  preset sample-rate validation, bounded streaming block WAV I/O, exclusive temp file
  creation (symlink-safe), path containment, and ``gc.collect()`` + ``malloc_trim(0)``.
"""

from __future__ import annotations

import cmath
import contextlib
import ctypes
import gc
import importlib
import math
import os
import struct
import tempfile
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "SHERPA_DENOISE_PRESETS",
    "build_sherpa_denoise_session_options",
    "denoise_pcm_samples_onnx",
    "denoise_wav_file",
    "inspect_sherpa_preset_metadata",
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

_WAV_STREAM_BLOCK_FRAMES = 4096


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


def _radix2_fft(buf: list[complex], *, inverse: bool = False) -> list[complex]:
    """Iterative radix-2 Cooley-Tukey FFT/iFFT for power-of-two lengths (zero dependencies)."""
    n = len(buf)
    out = list(buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            out[i], out[j] = out[j], out[i]

    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        half = length >> 1
        step_angle = sign * 2.0 * math.pi / float(length)
        w_step = complex(math.cos(step_angle), math.sin(step_angle))
        for start in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = out[start + k]
                v = out[start + k + half] * w
                out[start + k] = u + v
                out[start + k + half] = u - v
                w *= w_step
        length <<= 1

    if inverse:
        inv_n = 1.0 / float(n)
        return [c * inv_n for c in out]
    return out


def _rfft_real_imag(frame: list[float], np_module: Any) -> list[tuple[float, float]]:
    """Compute one-sided ``n_fft // 2 + 1`` complex STFT bins ``[(re, im), ...]``."""
    n = len(frame)
    n_bins = n // 2 + 1
    if np_module is not None:
        spec = np_module.fft.rfft(np_module.asarray(frame, dtype=np_module.float64))
        return [(float(c.real), float(c.imag)) for c in spec.tolist()]
    if n > 0 and (n & (n - 1)) == 0:
        full = _radix2_fft([complex(x, 0.0) for x in frame], inverse=False)
        return [(full[k].real, full[k].imag) for k in range(n_bins)]
    # Exact fallback DFT for non-power-of-two lengths (e.g., 960 when numpy is unavailable).
    out: list[tuple[float, float]] = []
    two_pi_over_n = -2.0 * math.pi / float(n)
    for k in range(n_bins):
        acc = 0.0 + 0.0j
        for idx, sample in enumerate(frame):
            if sample != 0.0:
                acc += sample * cmath.exp(complex(0.0, two_pi_over_n * k * idx))
        out.append((acc.real, acc.imag))
    return out


def _irfft_real_imag(
    bins: list[tuple[float, float]], n_fft: int, np_module: Any
) -> list[float]:
    """Invert one-sided ``n_fft // 2 + 1`` complex STFT bins into ``n_fft`` real samples."""
    if np_module is not None:
        comp = np_module.asarray([complex(re, im) for re, im in bins], dtype=np_module.complex128)
        return [float(x) for x in np_module.fft.irfft(comp, n=n_fft).tolist()]
    n_bins = n_fft // 2 + 1
    full = [0.0 + 0.0j] * n_fft
    for k in range(min(n_bins, len(bins))):
        re, im = bins[k]
        full[k] = complex(re, im)
        if 0 < k < n_fft - k:
            full[n_fft - k] = complex(re, -im)
    if n_fft > 0 and (n_fft & (n_fft - 1)) == 0:
        time_sig = _radix2_fft(full, inverse=True)
        return [c.real for c in time_sig]
    two_pi_over_n = 2.0 * math.pi / float(n_fft)
    inv_n = 1.0 / float(n_fft)
    out: list[float] = []
    for idx in range(n_fft):
        acc = 0.0
        for k, c in enumerate(full):
            if c != 0.0:
                angle = two_pi_over_n * k * idx
                acc += c.real * math.cos(angle) - c.imag * math.sin(angle)
        out.append(acc * inv_n)
    return out


def _detect_graph_interface(
    in_metas: Sequence[Any],
    *,
    preset: str,
    cfg: Mapping[str, Any],
    eff_chunk: int,
    chunk_samples_explicit: bool,
) -> str:
    """Validate and classify the ONNX denoiser's primary audio input contract.

    Returns ``"spectral_4d"`` for GTCRN/DPDFNet2 ``[1, n_bins, 1, 2]`` complex-STFT graphs
    or ``"pcm_2d"`` for time-domain ``[1, frame_samples]`` graphs; raises ``ValueError`` on
    mismatched shapes.
    """
    if not in_metas:
        return "pcm_2d"
    raw_shape = getattr(in_metas[0], "shape", None)
    if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
        return "pcm_2d"

    n_fft = int(cfg["n_fft"])
    n_bins = n_fft // 2 + 1
    hop = int(cfg["frame_samples"])

    if len(raw_shape) == 4:
        bin_dim = raw_shape[1]
        ri_dim = raw_shape[3]
        if isinstance(bin_dim, int) and bin_dim > 0 and bin_dim != n_bins:
            raise ValueError(
                f"Preset {preset!r} expects {n_bins} STFT bins (n_fft={n_fft}), "
                f"got model input shape {list(raw_shape)}"
            )
        if isinstance(ri_dim, int) and ri_dim > 0 and ri_dim != 2:
            raise ValueError(
                f"Spectral ONNX denoiser expects trailing [real, imag] dim=2, "
                f"got shape {list(raw_shape)}"
            )
        if chunk_samples_explicit and eff_chunk != hop:
            raise ValueError(
                f"Spectral preset {preset!r} requires hop/chunk_samples={hop} "
                f"(got {eff_chunk})"
            )
        return "spectral_4d"

    if len(raw_shape) == 2:
        frame_dim = raw_shape[1]
        if isinstance(frame_dim, int) and frame_dim > 0 and frame_dim != eff_chunk:
            raise ValueError(
                f"PCM ONNX denoiser input shape {list(raw_shape)} does not match "
                f"chunk_samples={eff_chunk}"
            )
        return "pcm_2d"

    raise ValueError(
        f"Unsupported ONNX denoiser input shape {list(raw_shape)} for preset {preset!r}; "
        f"expected rank-4 spectral [1, {n_bins}, 1, 2] or rank-2 PCM [1, {hop}]"
    )


class _SherpaStreamDenoiser:
    """Bounded-memory stateful streaming denoiser for spectral 4D & PCM 2D ONNX graphs."""

    def __init__(
        self,
        *,
        session: Any,
        preset: str,
        sample_rate: int,
        chunk_samples: int | None = None,
    ) -> None:
        if isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if session is None or not callable(getattr(session, "run", None)):
            raise ValueError("session must expose a callable .run() method")

        self.cfg = resolve_sherpa_denoise_preset(preset)
        expected_sr = int(self.cfg["sample_rate_hz"])
        if sample_rate != expected_sr:
            raise ValueError(
                f"Preset {preset!r} requires sample_rate={expected_sr} Hz (got {sample_rate} Hz)"
            )

        if chunk_samples is not None:
            if isinstance(chunk_samples, bool) or int(chunk_samples) <= 0:
                raise ValueError("chunk_samples must be a positive integer")
            self.eff_chunk = int(chunk_samples)
        else:
            self.eff_chunk = max(1, int(self.cfg["frame_samples"]))

        try:
            self._np: Any = importlib.import_module("numpy")
        except ImportError:
            self._np = None

        in_metas: list[Any] = []
        get_inputs = getattr(session, "get_inputs", None)
        if callable(get_inputs):
            with contextlib.suppress(Exception):
                in_metas = list(get_inputs())

        self.mode = _detect_graph_interface(
            in_metas,
            preset=preset,
            cfg=self.cfg,
            eff_chunk=self.eff_chunk,
            chunk_samples_explicit=chunk_samples is not None,
        )
        self.session = session
        self.audio_in_name = str(getattr(in_metas[0], "name", "input")) if in_metas else "input"
        self.state_names = [
            str(getattr(m, "name", f"state_{idx}")) for idx, m in enumerate(in_metas[1:])
        ]
        self.states = [_build_zero_state_tensor(m, self._np) for m in in_metas[1:]]

        self._n_fft = int(self.cfg["n_fft"])
        self._n_bins = self._n_fft // 2 + 1
        self._hop = int(self.cfg["frame_samples"])
        # Periodic sqrt-Hann window: sin(pi * k / N) has exact 50% overlap COLA sum = 1.0.
        self._win = [math.sin(math.pi * k / float(self._n_fft)) for k in range(self._n_fft)]

        self._pending: list[float] = []
        self._prev_hop: list[float] = [0.0] * self._hop
        self._ola_tail: list[float] = [0.0] * self._hop
        self._spectral_primed: bool = False
        self.total_input_samples: int = 0
        self.total_emitted_samples: int = 0

    def _step_session(self, audio_tensor: Any) -> Any:
        feed: dict[str, Any] = {self.audio_in_name: audio_tensor}
        for name, st_val in zip(self.state_names, self.states, strict=True):
            feed[name] = st_val
        outputs = self.session.run(None, feed)
        if not outputs:
            raise RuntimeError("Sherpa ONNX denoiser session returned empty outputs")
        if len(outputs) > 1 and self.state_names:
            for s_idx in range(min(len(self.state_names), len(outputs) - 1)):
                self.states[s_idx] = outputs[s_idx + 1]
        return outputs[0]

    def _run_spectral_hop(self, curr_hop: list[float]) -> list[float]:
        frame = self._prev_hop + curr_hop
        windowed = [s * w for s, w in zip(frame, self._win, strict=True)]
        bins = _rfft_real_imag(windowed, self._np)
        spec_list = [[[[re, im]] for re, im in bins]]
        tensor: Any = (
            self._np.asarray(spec_list, dtype=self._np.float32)
            if self._np is not None
            else spec_list
        )
        raw_out = _flatten_floats(self._step_session(tensor))
        expected_vals = self._n_bins * 2
        if len(raw_out) < expected_vals:
            raise RuntimeError(
                f"Spectral ONNX denoiser output too short: got {len(raw_out)} floats, "
                f"expected at least {expected_vals}"
            )
        out_bins = [
            (
                raw_out[2 * k] if math.isfinite(raw_out[2 * k]) else 0.0,
                raw_out[2 * k + 1] if math.isfinite(raw_out[2 * k + 1]) else 0.0,
            )
            for k in range(self._n_bins)
        ]
        recon = _irfft_real_imag(out_bins, self._n_fft, self._np)
        synth = [s * w for s, w in zip(recon, self._win, strict=True)]

        emitted: list[float] = []
        if self._spectral_primed:
            for i in range(self._hop):
                val = self._ola_tail[i] + synth[i]
                emitted.append(max(-1.0, min(1.0, val)) if math.isfinite(val) else 0.0)
        else:
            self._spectral_primed = True
        self._ola_tail = synth[self._hop :]
        self._prev_hop = curr_hop
        return emitted

    def _run_pcm_chunk(self, chunk: list[float], keep_len: int) -> list[float]:
        tensor: Any = (
            self._np.asarray([chunk], dtype=self._np.float32)
            if self._np is not None
            else [chunk]
        )
        out_chunk = _flatten_floats(self._step_session(tensor))[:keep_len]
        return [max(-1.0, min(1.0, v)) if math.isfinite(v) else 0.0 for v in out_chunk]

    def process_block(self, block: Sequence[float]) -> list[float]:
        """Process an arbitrary-length block of mono floats, returning ready output samples."""
        if not block:
            return []
        self._pending.extend(float(x) for x in block)
        self.total_input_samples += len(block)

        out: list[float] = []
        step = self._hop if self.mode == "spectral_4d" else self.eff_chunk
        cursor = 0
        avail = len(self._pending)
        while cursor + step <= avail:
            piece = self._pending[cursor : cursor + step]
            cursor += step
            if self.mode == "spectral_4d":
                out.extend(self._run_spectral_hop(piece))
            else:
                out.extend(self._run_pcm_chunk(piece, step))
        if cursor > 0:
            self._pending = self._pending[cursor:]

        remaining_allowed = max(0, self.total_input_samples - self.total_emitted_samples)
        if len(out) > remaining_allowed:
            out = out[:remaining_allowed]
        self.total_emitted_samples += len(out)
        return out

    def flush(self) -> list[float]:
        """Finalize any buffered partial frame and overlap-add tail to exact input length."""
        if self.total_input_samples == 0:
            return []
        out: list[float] = []
        if self.mode == "spectral_4d":
            if self._pending:
                padded = [*self._pending, *([0.0] * (self._hop - len(self._pending)))]
                self._pending = []
                out.extend(self._run_spectral_hop(padded))
            # Final zero-hop completes overlap-add for the last real input hop.
            if self._spectral_primed:
                out.extend(self._run_spectral_hop([0.0] * self._hop))
        elif self._pending:
            actual_len = len(self._pending)
            padded = [*self._pending, *([0.0] * (self.eff_chunk - actual_len))]
            self._pending = []
            out.extend(self._run_pcm_chunk(padded, actual_len))

        remaining_allowed = max(0, self.total_input_samples - self.total_emitted_samples)
        if len(out) > remaining_allowed:
            out = out[:remaining_allowed]
        self.total_emitted_samples += len(out)
        return out


def denoise_pcm_samples_onnx(
    samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int,
    session: Any,
    preset: str = "gtcrn_simple",
    chunk_samples: int | None = None,
) -> list[float]:
    """Run streaming ONNX speech enhancement over mono float or PCM16 audio.

    Supports both spectral ``[1, n_bins, 1, 2]`` STFT/iSTFT graphs (``gtcrn_simple.onnx`` /
    ``dpdfnet2_48khz_hr.onnx``) and rank-2 time-domain ``[1, frame_samples]`` graphs, with
    stateful cache forwarding across frames.
    """
    denoiser = _SherpaStreamDenoiser(
        session=session,
        preset=preset,
        sample_rate=sample_rate,
        chunk_samples=chunk_samples,
    )
    if isinstance(samples, (bytes, bytearray)):
        if len(samples) % 2 != 0:
            raise ValueError("PCM16 sample buffer must have an even byte length")
        n_samp = len(samples) // 2
        if n_samp == 0:
            return []
        ints = struct.unpack(f"<{n_samp}h", samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in samples]
        if not floats:
            return []

    out = denoiser.process_block(floats)
    out.extend(denoiser.flush())
    return out


def _check_path_contained(path: Path, allowed_roots: Sequence[Path] | None) -> Path:
    resolved = path.resolve()
    if allowed_roots is not None:
        roots = [Path(r).resolve() for r in allowed_roots]
        if not any(resolved.is_relative_to(root) for root in roots):
            raise ValueError(f"Path {resolved} is outside allowed_roots")
    return resolved


def _pack_mono_pcm16(samples: Sequence[float]) -> bytes:
    if not samples:
        return b""
    ints = [max(-32768, min(32767, round(x * 32767.0))) for x in samples]
    return struct.pack(f"<{len(ints)}h", *ints)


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
    """Stream-denoise a 16-bit PCM WAV file in bounded RAM with exclusive atomic write."""
    cfg = resolve_sherpa_denoise_preset(preset)
    expected_sr = int(cfg["sample_rate_hz"])
    in_resolved = _check_path_contained(Path(input_wav), allowed_roots)
    out_resolved = _check_path_contained(Path(output_wav), allowed_roots)
    if not in_resolved.is_file():
        raise FileNotFoundError(f"Input WAV not found: {in_resolved}")

    # Validate WAV header before opening an ONNX session or creating any temp output file.
    try:
        with wave.open(str(in_resolved), "rb") as probe_wf:
            sr = int(probe_wf.getframerate())
            channels = int(probe_wf.getnchannels())
            sampwidth = int(probe_wf.getsampwidth())
    except (EOFError, wave.Error, OSError) as exc:
        raise ValueError(f"Invalid or truncated WAV file: {exc}") from exc

    if sr <= 0:
        raise ValueError(f"WAV header sample_rate must be positive (got {sr})")
    if sr != expected_sr:
        raise ValueError(
            f"Preset {preset!r} requires sample_rate={expected_sr} Hz (got {sr} Hz)"
        )
    if channels <= 0:
        raise ValueError(f"WAV header channels must be positive (got {channels})")
    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV is supported (got {sampwidth * 8}-bit)")

    owned_session = False
    active_session = session
    tmp_path: Path | None = None
    samples_processed = 0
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

        denoiser = _SherpaStreamDenoiser(
            session=active_session,
            preset=preset,
            sample_rate=sr,
        )

        out_resolved.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive temp creation (O_CREAT|O_EXCL via NamedTemporaryFile) prevents symlink
        # clobbering outside allowed_roots even if a predictable *.tmp link already exists.
        with tempfile.NamedTemporaryFile(
            mode="w+b",
            dir=out_resolved.parent,
            prefix=f".{out_resolved.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fp:
            tmp_path = Path(tmp_fp.name)
            try:
                with (
                    wave.open(str(in_resolved), "rb") as in_wf,
                    wave.open(tmp_fp, "wb") as out_wf,
                ):
                    out_wf.setnchannels(1)
                    out_wf.setsampwidth(2)
                    out_wf.setframerate(sr)
                    frame_stride_bytes = 2 * channels
                    while True:
                        raw_block = in_wf.readframes(_WAV_STREAM_BLOCK_FRAMES)
                        if not raw_block:
                            break
                        usable_frames = len(raw_block) // frame_stride_bytes
                        if usable_frames <= 0:
                            break
                        n_ints = usable_frames * channels
                        ints = struct.unpack(f"<{n_ints}h", raw_block[: n_ints * 2])
                        if channels == 1:
                            mono_block = [v / 32768.0 for v in ints]
                        else:
                            scale = 1.0 / (32768.0 * float(channels))
                            mono_block = [
                                sum(ints[i : i + channels]) * scale
                                for i in range(0, n_ints, channels)
                            ]
                        out_block = denoiser.process_block(mono_block)
                        if out_block:
                            out_wf.writeframes(_pack_mono_pcm16(out_block))
                            samples_processed += len(out_block)

                    tail_block = denoiser.flush()
                    if tail_block:
                        out_wf.writeframes(_pack_mono_pcm16(tail_block))
                        samples_processed += len(tail_block)
            except (EOFError, wave.Error) as exc:
                raise ValueError(f"Invalid or truncated WAV file: {exc}") from exc
            tmp_fp.flush()

        os.replace(tmp_path, out_resolved)
        tmp_path = None
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if owned_session:
            active_session = None
            gc.collect()
            _trim_process_memory()

    return {
        "preset": preset,
        "model_file": cfg["model_file"],
        "input_path": str(in_resolved),
        "output_path": str(out_resolved),
        "sample_rate_hz": sr,
        "samples_processed": samples_processed,
        "duration_ms": round(samples_processed * 1000.0 / float(sr)),
        "ram_budget_mb": cfg["ram_budget_mb"],
    }


def inspect_sherpa_preset_metadata(preset: str = "gtcrn_simple") -> Mapping[str, Any]:
    """Expose validated preset metadata for CLI/orchestrator budgeting."""
    return resolve_sherpa_denoise_preset(preset)
