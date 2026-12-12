"""Offline, zero-credit local VoiceProviders, VAD/DSP helpers, and Gemini Flash TTS backup."""

from __future__ import annotations

import base64
import ctypes
import gc
import importlib
import math
import os
import struct
import sys
import urllib.parse
from collections.abc import Sequence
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


class SileroVadSegmenter:
    """2 MB MIT Silero VAD wrapper enforcing enable_cpu_mem_arena=False with pure-Python RMS."""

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

    def detect_speech_segments(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16000,
        frame_ms: int = 30,
        threshold_rms: float = 0.015,
        min_speech_ms: int = 90,
        min_silence_ms: int = 150,
    ) -> list[dict[str, int]]:
        """Detect sorted non-overlapping speech segments from signed 16-bit PCM bytes."""
        if isinstance(sample_rate, bool) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if isinstance(frame_ms, bool) or frame_ms <= 0:
            raise ValueError("frame_ms must be a positive integer")
        if not math.isfinite(threshold_rms) or threshold_rms < 0.0:
            raise ValueError("threshold_rms must be a finite non-negative float")
        if isinstance(min_speech_ms, bool) or min_speech_ms < 0:
            raise ValueError("min_speech_ms must be non-negative")
        if isinstance(min_silence_ms, bool) or min_silence_ms < 0:
            raise ValueError("min_silence_ms must be non-negative")

        floats = _decode_pcm16_or_floats(pcm16_bytes)
        total_samples = len(floats)
        if total_samples == 0:
            return []

        total_ms = round(total_samples * 1000.0 / sample_rate)
        frame_len = max(1, round(sample_rate * frame_ms / 1000.0))
        num_frames = (total_samples + frame_len - 1) // frame_len

        raw_spans: list[tuple[int, int]] = []
        in_speech = False
        span_start_frame = 0

        for idx in range(num_frames):
            start = idx * frame_len
            end = min(total_samples, start + frame_len)
            is_speech = _frame_rms(floats[start:end]) >= threshold_rms
            if is_speech and not in_speech:
                in_speech = True
                span_start_frame = idx
            elif not is_speech and in_speech:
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

        return [
            {"start_ms": start_ms, "end_ms": end_ms}
            for start_ms, end_ms in merged
            if (end_ms - start_ms) >= min_speech_ms
        ]


class TinyAvaPreviewProvider:
    """Zero-credit local Persian preview voice with ResourceGovernor eviction support."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self._model_path: Path | None = None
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
    ) -> dict[str, Any]:
        new_options = create_onnx_session_options(ort_module=ort_module)
        if model_path is None:
            self._model_path = None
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

        self._model_path = model_path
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
        self._session_options = None
        _trim_process_memory()
        return {
            "evicted": True,
            "was_loaded": was_loaded,
            "freed_budget_mb": self.manifest.ram_budget_mb if was_loaded else 0,
            "provider_id": self.manifest.id,
        }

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
        argv.extend(["-a", atten_str, "-o", str(output_dir), str(input_wav)])
        return argv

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


class Ava82mFallbackProvider:
    """Offline Day-31 Persian neural TTS fallback (0 cloud credits, subprocess isolated)."""

    def __init__(self) -> None:
        self._loaded: bool = False
        self.manifest = PluginManifest(
            id="ava_82m",
            kind=PluginKind.VOICE,
            name="Ava 82M Persian Offline Fallback",
            version="1.0.0",
            enabled=True,
            priority=40,
            ram_budget_mb=1500,
            requires_network=False,
            requires_subprocess=True,
            capabilities=["fa", "local_tts", "day31_fallback", "zero_credit"],
            config={
                "role": "day31_persian_fallback",
                "license": "Apache-2.0",
                "commercial_safe": True,
                "isolated_venv": True,
                "ava_tts_version": "0.2.0",
            },
            description="Offline Day-31 Persian TTS fallback running in isolated subprocess.",
        )

    def build_isolated_subprocess_cmd(
        self,
        venv_python: Path,
        text: str,
        output_wav: Path,
        *,
        speaker: str = "default",
    ) -> list[str]:
        """Build shell=False argv targeting an isolated Ava 82M virtual environment."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if not isinstance(speaker, str) or not speaker.strip():
            raise ValueError("speaker must be a non-empty string")
        return [
            str(venv_python),
            "-m",
            "persiancraft.workers.ava82m_tts",
            "--text",
            text.strip(),
            "--speaker",
            speaker.strip(),
            "--output",
            str(output_wav),
        ]

    def build_isolated_env(self) -> dict[str, str]:
        """Return memory-safe single-thread environment overrides for isolated worker runs."""
        return {
            "PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }

    def evict(self) -> dict[str, Any]:
        was_loaded = self._loaded
        self._loaded = False
        _trim_process_memory()
        return {
            "evicted": True,
            "was_loaded": was_loaded,
            "freed_budget_mb": self.manifest.ram_budget_mb if was_loaded else 0,
            "provider_id": self.manifest.id,
        }

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "loaded": self._loaded,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "credit_cost": 0,
            "license": self.manifest.config.get("license", "Apache-2.0"),
            "commercial_safe": True,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        _ = (text, model_id, promo_mult)
        return 0


class Kokoro82mEnglishProvider:
    """Offline English Multi-Language Audio (MLA) neural TTS provider (0 cloud credits)."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="kokoro_82m",
            kind=PluginKind.VOICE,
            name="Kokoro 82M English MLA",
            version="1.0.0",
            enabled=True,
            priority=60,
            ram_budget_mb=420,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["en", "local_tts", "mla", "zero_credit"],
            config={"default_voice": "af_heart", "license": "Apache-2.0", "commercial_safe": True},
            description="Local English neural TTS provider for EN MLA track generation.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "ram_budget_mb": self.manifest.ram_budget_mb, "credit_cost": 0}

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
