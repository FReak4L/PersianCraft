"""Isolated CPU ONNX MMS-300M-1130 Persian CTC forced alignment worker.

Verified contract for ``romara-labs/mms-300m-1130-forced-aligner-ONNX`` (``model.q8.onnx``):
- Inputs: 16 kHz mono float32 zero-mean/unit-variance waveform (``input_values`` / ``waveform``:
  ``f32[1, N]``) and ``attention_mask: i64[1, N]`` (all ones) when declared by the checkpoint.
- Output: frame CTC logits ``logits: f32[1, T, 31]`` over the checkpoint's 31-token vocab
  (``vocab.json``: ``<blank>``, ``<pad>``, ``</s>``, ``<unk>``, ``a, i, e, ..., x``).
- Romanizes Persian (``fas``) via optional ``uroman`` with a deterministic pure-Python fallback,
  runs numerically stable log-softmax + Viterbi CTC forced alignment, and maps character frame
  spans back to the exact original Persian words as monotonic millisecond JSON.
- Enforces ONNX CPU safety (``enable_cpu_mem_arena=False``, ``enable_mem_pattern=False``,
  ``intra_op_num_threads<=2``, ``inter_op_num_threads=1``), path containment, atomic output write,
  and ``gc.collect()`` + ``malloc_trim(0)``.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import gc
import importlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import uuid
import wave
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from persiancraft.core.persian import ZWNJ, normalize_persian, strip_audio_tags

MMS_MODEL_REPO: str = "romara-labs/mms-300m-1130-forced-aligner-ONNX"
MMS_DEFAULT_MODEL_FILE: str = "model.q8.onnx"
MMS_SAMPLE_RATE_HZ: int = 16000
MMS_BLANK_ID: int = 0
MAX_AUDIO_BYTES: int = 100 * 1024 * 1024
MAX_AUDIO_DURATION_SECONDS: float = 1800.0
MAX_TRANSCRIPT_BYTES: int = 512 * 1024
# Hard ceiling on CTC Viterbi traceback matrix cells (1 byte/cell in bytearray -> <= 32 MiB peak).
MAX_CTC_DP_CELLS: int = 32_000_000

# Published 31-token CTC vocabulary from romara-labs/mms-300m-1130-forced-aligner-ONNX/vocab.json.
MMS_CTC_VOCAB: tuple[str, ...] = (
    "<blank>",
    "<pad>",
    "</s>",
    "<unk>",
    "a",
    "i",
    "e",
    "n",
    "o",
    "u",
    "t",
    "s",
    "r",
    "m",
    "k",
    "l",
    "d",
    "g",
    "h",
    "y",
    "b",
    "p",
    "w",
    "c",
    "v",
    "j",
    "z",
    "f",
    "'",
    "q",
    "x",
)
MMS_DEFAULT_VOCAB_MAP: dict[str, int] = {tok: idx for idx, tok in enumerate(MMS_CTC_VOCAB)}

_MMS_ALLOWED_CHARS_RE = re.compile(r"[^a-z']+")
_PERSIAN_DIGIT_WORDS: dict[str, str] = {
    "0": "sefr",
    "1": "yek",
    "2": "do",
    "3": "se",
    "4": "chahar",
    "5": "panj",
    "6": "shesh",
    "7": "haft",
    "8": "hasht",
    "9": "noh",
    "۰": "sefr",
    "۱": "yek",
    "۲": "do",
    "۳": "se",
    "۴": "chahar",
    "۵": "panj",
    "۶": "shesh",
    "۷": "haft",
    "۸": "hasht",
    "۹": "noh",
    "٠": "sefr",
    "١": "yek",
    "٢": "do",
    "٣": "se",
    "٤": "chahar",
    "٥": "panj",
    "٦": "shesh",
    "٧": "haft",
    "٨": "hasht",
    "٩": "noh",
}
_PERSIAN_TO_LATIN_MAP: dict[str, str] = {
    "ا": "a",
    "آ": "a",
    "أ": "a",
    "إ": "e",
    "ٱ": "a",
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ث": "s",
    "ج": "j",
    "چ": "ch",
    "ح": "h",
    "خ": "kh",
    "د": "d",
    "ذ": "z",
    "ر": "r",
    "ز": "z",
    "ژ": "zh",
    "س": "s",
    "ش": "sh",
    "ص": "s",
    "ض": "z",
    "ط": "t",
    "ظ": "z",
    "ع": "'",
    "غ": "gh",
    "ف": "f",
    "ق": "gh",
    "ک": "k",
    "ك": "k",
    "گ": "g",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "و": "v",
    "ؤ": "v",
    "ه": "h",
    "ة": "h",
    "ۀ": "h",
    "ی": "y",
    "ي": "y",
    "ئ": "y",
    "ء": "'",
    "\u064e": "a",  # Fatha
    "\u0650": "e",  # Kasra
    "\u064f": "o",  # Damma
    "\u064b": "an",  # Tanwin Fath
    "\u064d": "en",  # Tanwin Kasr
    "\u064c": "on",  # Tanwin Damm
    "\u0670": "a",  # Superscript Alef
    ZWNJ: "",
}


class MmsAlignValidationError(ValueError):
    """Raised when MMS alignment inputs, paths, audio headers, or transcripts fail validation."""


class MmsCtcBudgetExceededError(MmsAlignValidationError):
    """Raised when a CTC alignment matrix exceeds MAX_CTC_DP_CELLS before allocation."""


class MmsRuntimeUnavailableError(RuntimeError):
    """Raised when optional onnxruntime or model.q8.onnx weights are unavailable."""


def _trim_process_memory() -> bool:
    """Run Python GC and best-effort glibc malloc_trim(0) after ONNX unload."""
    gc.collect()
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = getattr(libc, "malloc_trim", None)
        if trim_fn is not None:
            return bool(trim_fn(0))
    except (OSError, AttributeError):
        pass
    return False


def _validate_path_containment(
    path: Path,
    *,
    label: str,
    allowed_root: Path | None = None,
    must_exist: bool = False,
) -> Path:
    raw = str(path)
    if not raw or "\x00" in raw:
        raise MmsAlignValidationError(f"Invalid {label} path: empty or contains NUL byte")
    p = Path(path)
    if any(part == ".." for part in p.parts):
        raise MmsAlignValidationError(f"Path traversal '..' rejected in {label}: {raw!r}")
    if p.is_symlink():
        raise MmsAlignValidationError(f"Symlink rejected for {label}: {raw!r}")
    resolved = p.resolve()
    if allowed_root is not None:
        root_resolved = Path(allowed_root).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise MmsAlignValidationError(
                f"{label} escapes allowed_root '{root_resolved}': {raw!r}"
            )
    if must_exist and not resolved.is_file():
        raise MmsAlignValidationError(f"{label} file not found: {raw!r}")
    return resolved


def _atomic_write_json(target: Path, payload: dict[str, Any], *, mode: int = 0o600) -> None:
    """Atomically write UTF-8 JSON to ``target`` with O_NOFOLLOW + fsync + 0o600."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tmp_{uuid.uuid4().hex}_{target.name}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    fd: int | None = None
    try:
        fd = os.open(tmp_path, flags, mode)
        with os.fdopen(fd, "wb") as fh:
            fd = None
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, target)
    except Exception:
        if fd is not None:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise


def _load_optional_uroman(uroman_module: Any = None) -> Any:
    if uroman_module is not None:
        return uroman_module
    try:
        return importlib.import_module("uroman")
    except ImportError:
        return None


def _uroman_romanize_word(word: str, uroman_mod: Any) -> str | None:
    """Invoke optional uroman package cleanly for Persian ('fas') if available."""
    if uroman_mod is None:
        return None
    try:
        uroman_cls = getattr(uroman_mod, "Uroman", None)
        if callable(uroman_cls):
            instance = uroman_cls()
            for method_name in ("romanize_string", "romanize"):
                fn = getattr(instance, method_name, None)
                if callable(fn):
                    try:
                        return str(fn(word, lcode="fas"))
                    except TypeError:
                        return str(fn(word))
        direct_fn = getattr(uroman_mod, "romanize_string", None) or getattr(
            uroman_mod, "romanize", None
        )
        if callable(direct_fn):
            try:
                return str(direct_fn(word, lcode="fas"))
            except TypeError:
                return str(direct_fn(word))
    except Exception:
        return None
    return None


def _transliterate_persian_word_pure(word: str) -> str:
    """Deterministic pure-Python Persian (fas) -> MMS Latin transliterator."""
    out: list[str] = []
    for ch in word:
        if "a" <= ch <= "z":
            out.append(ch)
        elif "A" <= ch <= "Z":
            out.append(ch.lower())
        elif ch == "'":
            out.append("'")
        elif ch in _PERSIAN_TO_LATIN_MAP:
            out.append(_PERSIAN_TO_LATIN_MAP[ch])
        elif ch in _PERSIAN_DIGIT_WORDS:
            out.append(_PERSIAN_DIGIT_WORDS[ch])
    cleaned = _MMS_ALLOWED_CHARS_RE.sub("", "".join(out).lower())
    return cleaned


def romanize_words_for_mms(
    words: Sequence[str],
    *,
    uroman_module: Any = None,
) -> list[str]:
    """Romanize each Persian word 1-to-1 into MMS CTC alphabet ``[a-z']``."""
    uroman_mod = _load_optional_uroman(uroman_module)
    uroman_inst: Any = None
    if uroman_mod is not None:
        uroman_cls = getattr(uroman_mod, "Uroman", None)
        if callable(uroman_cls):
            try:
                uroman_inst = uroman_cls()
            except Exception:
                uroman_inst = None

    romanized: list[str] = []
    for raw_word in words:
        stripped, _ = strip_audio_tags(str(raw_word))
        norm = normalize_persian(stripped).strip()
        if not norm:
            romanized.append("")
            continue

        rom_raw: str | None = None
        if uroman_inst is not None:
            for method_name in ("romanize_string", "romanize"):
                fn = getattr(uroman_inst, method_name, None)
                if callable(fn):
                    try:
                        rom_raw = str(fn(norm, lcode="fas"))
                    except TypeError:
                        try:
                            rom_raw = str(fn(norm))
                        except Exception:
                            rom_raw = None
                    except Exception:
                        rom_raw = None
                    break
        elif uroman_mod is not None:
            rom_raw = _uroman_romanize_word(norm, uroman_mod)

        if rom_raw is not None:
            cleaned = _MMS_ALLOWED_CHARS_RE.sub("", rom_raw.lower())
            if cleaned:
                romanized.append(cleaned)
                continue

        romanized.append(_transliterate_persian_word_pure(norm))
    return romanized


def romanize_persian_for_mms(text: str, *, uroman_module: Any = None) -> str:
    """Romanize Persian ``fas`` text into space-separated MMS CTC tokens ``[a-z']``."""
    if not text:
        return ""
    stripped, _ = strip_audio_tags(text)
    normalized = normalize_persian(stripped)
    tokens = [tok for tok in normalized.split() if tok]
    if not tokens:
        return ""
    rom_words = romanize_words_for_mms(tokens, uroman_module=uroman_module)
    return " ".join(w for w in rom_words if w)


def load_mms_vocab(model_path: Path | None = None) -> tuple[dict[str, int], int]:
    """Load sibling ``vocab.json`` if present; reject invalid schemas rather than falling back."""
    if model_path is not None:
        vocab_file = Path(model_path).parent / "vocab.json"
        if vocab_file.is_symlink():
            raise MmsAlignValidationError(
                f"Symlink rejected for MMS checkpoint vocab.json: '{vocab_file}'"
            )
        if vocab_file.exists():
            if not vocab_file.is_file():
                raise MmsAlignValidationError(
                    f"MMS checkpoint vocab.json is not a regular file: '{vocab_file}'"
                )
            try:
                raw = json.loads(vocab_file.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise MmsAlignValidationError(
                    f"Invalid MMS checkpoint vocab.json at '{vocab_file}': {exc}"
                ) from exc
            if not isinstance(raw, dict) or not raw:
                raise MmsAlignValidationError(
                    f"Invalid MMS checkpoint vocab.json at '{vocab_file}': "
                    "expected a non-empty JSON object mapping tokens to integer IDs"
                )
            vocab: dict[str, int] = {}
            seen_ids: set[int] = set()
            for k, v in raw.items():
                if (
                    not isinstance(k, str)
                    or not k
                    or isinstance(v, bool)
                    or not isinstance(v, int)
                    or v < 0
                ):
                    raise MmsAlignValidationError(
                        f"Invalid MMS checkpoint vocab.json entry ({k!r}: {v!r}) at '{vocab_file}'"
                    )
                if v in seen_ids:
                    raise MmsAlignValidationError(
                        f"Duplicate token ID {v} in MMS checkpoint vocab.json at '{vocab_file}'"
                    )
                seen_ids.add(v)
                vocab[k] = v
            blank_id: int | None = None
            for blank_key in ("<blank>", "-", "<blk>"):
                if blank_key in vocab:
                    blank_id = vocab[blank_key]
                    break
            if blank_id is None:
                raise MmsAlignValidationError(
                    f"MMS checkpoint vocab.json at '{vocab_file}' is missing a blank token "
                    "('<blank>', '-', or '<blk>')"
                )
            return vocab, blank_id
    return dict(MMS_DEFAULT_VOCAB_MAP), MMS_BLANK_ID


def _validate_audio_file_size(audio_path: Path) -> int:
    """Validate audio file exists, is non-empty, and stays within MAX_AUDIO_BYTES."""
    try:
        st = audio_path.stat()
    except OSError as exc:
        raise MmsAlignValidationError(f"Cannot stat audio file '{audio_path}': {exc}") from exc
    if st.st_size <= 0:
        raise MmsAlignValidationError(f"Audio file is empty: '{audio_path}'")
    if st.st_size > MAX_AUDIO_BYTES:
        raise MmsAlignValidationError(
            f"Audio file exceeds max size ({st.st_size} > {MAX_AUDIO_BYTES} bytes)"
        )
    return int(st.st_size)


def _decode_wav_mono_samples(
    audio_path: Path,
    *,
    max_duration_s: float = MAX_AUDIO_DURATION_SECONDS,
) -> tuple[list[float], int]:
    """Read PCM WAV audio via stdlib ``wave`` into normalized mono floats in ``[-1, 1]``."""
    _validate_audio_file_size(audio_path)

    try:
        with wave.open(str(audio_path), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            if channels < 1 or sample_rate <= 0 or n_frames <= 0:
                raise MmsAlignValidationError(
                    f"Invalid WAV parameters (ch={channels}, sr={sample_rate}, frames={n_frames})"
                )
            if (n_frames / float(sample_rate)) > max_duration_s:
                raise MmsAlignValidationError(
                    f"Audio duration exceeds max allowed {max_duration_s:.2f}s: '{audio_path}'"
                )
            raw = wf.readframes(n_frames)
    except (wave.Error, OSError, EOFError) as exc:
        raise MmsAlignValidationError(
            f"Unsupported or corrupt WAV audio '{audio_path}': {exc}"
        ) from exc

    total_vals = n_frames * channels
    if sampwidth == 2:
        if len(raw) < total_vals * 2:
            raise MmsAlignValidationError("Truncated 16-bit PCM WAV data")
        ints = struct.unpack(f"<{total_vals}h", raw[: total_vals * 2])
        scale = 32768.0
        interleaved = [v / scale for v in ints]
    elif sampwidth == 1:
        if len(raw) < total_vals:
            raise MmsAlignValidationError("Truncated 8-bit PCM WAV data")
        interleaved = [(b - 128) / 128.0 for b in raw[:total_vals]]
    elif sampwidth == 4:
        if len(raw) < total_vals * 4:
            raise MmsAlignValidationError("Truncated 32-bit PCM WAV data")
        ints32 = struct.unpack(f"<{total_vals}i", raw[: total_vals * 4])
        scale32 = 2147483648.0
        interleaved = [v / scale32 for v in ints32]
    else:
        raise MmsAlignValidationError(
            f"Unsupported WAV sample width {sampwidth} bytes (expected 1, 2, or 4)"
        )

    if channels == 1:
        mono = interleaved
    else:
        inv_ch = 1.0 / float(channels)
        mono = [
            sum(interleaved[i : i + channels]) * inv_ch
            for i in range(0, len(interleaved), channels)
        ]
    return mono, sample_rate


def _try_decode_wav_fast_path(
    audio_path: Path,
    *,
    max_duration_s: float = MAX_AUDIO_DURATION_SECONDS,
) -> tuple[list[float], int] | None:
    """Fast-path stdlib PCM WAV decode; returns ``None`` for non-WAV or non-PCM WAV."""
    try:
        with audio_path.open("rb") as fh:
            header = fh.read(12)
    except OSError as exc:
        raise MmsAlignValidationError(f"Cannot read audio file '{audio_path}': {exc}") from exc
    if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        return None
    try:
        return _decode_wav_mono_samples(audio_path, max_duration_s=max_duration_s)
    except MmsAlignValidationError as exc:
        msg = str(exc)
        if "exceeds max" in msg or "is empty" in msg or "Cannot stat" in msg:
            raise
        return None


def _decode_audio_ffmpeg_mono_16k(
    audio_path: Path,
    *,
    max_duration_s: float = MAX_AUDIO_DURATION_SECONDS,
) -> tuple[list[float], int]:
    """Hardened FFmpeg decode fallback for FLAC/Opus/MP3/OGG/M4A/float-WAV -> 16 kHz mono."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise MmsRuntimeUnavailableError(
            f"ffmpeg is required to decode non-WAV audio '{audio_path.name}'"
        )
    max_samples = max(1, int(math.ceil(max_duration_s * MMS_SAMPLE_RATE_HZ)))
    max_pcm_bytes = max_samples * 2
    resolved_audio = Path(audio_path).resolve()
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-max_alloc",
        "67108864",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(resolved_audio),
        "-ac",
        "1",
        "-ar",
        str(MMS_SAMPLE_RATE_HZ),
        "-t",
        f"{max_duration_s + 0.5:.3f}",
        "-f",
        "s16le",
        "-",
    ]
    try:
        proc = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            check=False,
            shell=False,
            timeout=120,
        )
    except subprocess.TimeoutExpired as exc:
        raise MmsAlignValidationError(
            f"FFmpeg timed out decoding audio '{audio_path}'"
        ) from exc
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MmsAlignValidationError(
            f"Unsupported or corrupt audio '{audio_path}' (ffmpeg exit {proc.returncode}): {err}"
        )
    raw = proc.stdout
    if len(raw) < 2:
        raise MmsAlignValidationError(f"Decoded audio is empty: '{audio_path}'")
    if len(raw) > max_pcm_bytes:
        raise MmsAlignValidationError(
            f"Decoded audio exceeds max duration ({max_duration_s:.2f}s): '{audio_path}'"
        )
    usable = (len(raw) // 2) * 2
    n_samples = usable // 2
    ints = struct.unpack(f"<{n_samples}h", raw[:usable])
    mono = [v / 32768.0 for v in ints]
    return mono, MMS_SAMPLE_RATE_HZ


def _resample_linear(samples: list[float], src_sr: int, dst_sr: int) -> list[float]:
    if src_sr == dst_sr or not samples:
        return samples
    dst_len = max(1, round(len(samples) * dst_sr / float(src_sr)))
    if dst_len == 1:
        return [samples[0]]
    ratio = (len(samples) - 1) / float(dst_len - 1)
    max_idx = len(samples) - 1
    out: list[float] = []
    for i in range(dst_len):
        pos = i * ratio
        lo = int(pos)
        hi = min(lo + 1, max_idx)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def load_audio_mono_16k_f32(
    audio_path: Path,
    *,
    np_module: Any = None,
    max_duration_s: float = MAX_AUDIO_DURATION_SECONDS,
) -> tuple[Any, int]:
    """Load WAV/FLAC/Opus/MP3/OGG/M4A as 16 kHz mono float32 tensor ``[1, N]`` + duration_ms."""
    if (
        isinstance(max_duration_s, bool)
        or not isinstance(max_duration_s, (int, float))
        or not math.isfinite(float(max_duration_s))
        or float(max_duration_s) <= 0.0
    ):
        raise MmsAlignValidationError(f"Invalid max_duration_s={max_duration_s!r}")
    dur_cap = float(max_duration_s)
    _validate_audio_file_size(audio_path)

    wav_decoded = _try_decode_wav_fast_path(audio_path, max_duration_s=dur_cap)
    if wav_decoded is not None:
        mono, sample_rate = wav_decoded
    else:
        mono, sample_rate = _decode_audio_ffmpeg_mono_16k(audio_path, max_duration_s=dur_cap)
    duration_ms = max(1, round((len(mono) / float(sample_rate)) * 1000.0))
    resampled = _resample_linear(mono, sample_rate, MMS_SAMPLE_RATE_HZ)

    n = len(resampled)
    mean = sum(resampled) / float(n)
    var = sum((x - mean) * (x - mean) for x in resampled) / float(n)
    inv_std = 1.0 / math.sqrt(var + 1e-7)
    norm = [(x - mean) * inv_std for x in resampled]

    np = np_module
    if np is None:
        try:
            np = importlib.import_module("numpy")
        except ImportError:
            np = None

    if np is not None:
        return np.asarray([norm], dtype=np.float32), duration_ms
    return [norm], duration_ms


def _coerce_logits_2d(logits: Any) -> list[list[float]]:
    """Coerce ``(1, T, V)`` or ``(T, V)`` array/nested-list into ``list[list[float]]``."""
    data = logits.tolist() if hasattr(logits, "tolist") else logits
    if not isinstance(data, (list, tuple)) or not data:
        raise MmsAlignValidationError("MMS model emitted empty logits")
    first = data[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0], (list, tuple)):
        data = first  # Squeeze batch dim [1, T, V] -> [T, V]
    rows: list[list[float]] = []
    for row in data:
        if not isinstance(row, (list, tuple)) or not row:
            raise MmsAlignValidationError("Malformed logits frame row")
        rows.append([float(v) for v in row])
    return rows


def _log_softmax_row(row: list[float]) -> list[float]:
    """Numerically stable log-softmax for a single frame logit vector."""
    if any(not math.isfinite(v) for v in row):
        raise MmsAlignValidationError("Non-finite logit encountered during CTC log-softmax")
    max_v = max(row)
    sum_exp = sum(math.exp(v - max_v) for v in row)
    if not math.isfinite(sum_exp) or sum_exp <= 0.0:
        raise MmsAlignValidationError("Non-finite softmax denominator during CTC log-softmax")
    log_denom = max_v + math.log(sum_exp)
    return [v - log_denom for v in row]


def _log_softmax_frames(frames: list[list[float]]) -> list[list[float]]:
    """Numerically stable log-softmax over vocabulary axis for each frame."""
    return [_log_softmax_row(row) for row in frames]


def _proportional_fallback_words(
    words: Sequence[str],
    romanized_words: Sequence[str],
    audio_duration_ms: int,
) -> list[dict[str, Any]]:
    weights = [max(1, len(r)) for r in romanized_words]
    total_w = float(sum(weights))
    out: list[dict[str, Any]] = []
    cursor = 0
    for idx, (word, w) in enumerate(zip(words, weights, strict=True)):
        if idx == len(words) - 1:
            end_ms = max(cursor, audio_duration_ms)
        else:
            dur = max(1, round(audio_duration_ms * (w / total_w)))
            end_ms = min(audio_duration_ms, cursor + dur)
        out.append({"word": word, "start_ms": cursor, "end_ms": end_ms})
        cursor = end_ms
    return out


def ctc_viterbi_align(
    logits: Any,
    words: Sequence[str],
    *,
    romanized_words: Sequence[str] | None = None,
    audio_duration_ms: int,
    vocab: dict[str, int] | None = None,
    blank_id: int = MMS_BLANK_ID,
    star_token_id: int | None = None,
    uroman_module: Any = None,
    max_dp_cells: int = MAX_CTC_DP_CELLS,
) -> list[dict[str, Any]]:
    """Run log-softmax + 2-bit diagonal-banded Viterbi CTC forced alignment back to words."""
    if isinstance(max_dp_cells, bool) or not isinstance(max_dp_cells, int) or max_dp_cells < 1:
        raise MmsAlignValidationError(
            f"max_dp_cells must be a positive integer, got {max_dp_cells!r}"
        )
    clean_words = [str(w) for w in words if str(w).strip()]
    if not clean_words:
        return []
    duration_ms = max(0, int(audio_duration_ms))

    frames = _coerce_logits_2d(logits)
    num_frames = len(frames)
    vocab_size = len(frames[0])
    if any(len(row) != vocab_size for row in frames):
        raise MmsAlignValidationError("Inconsistent logits frame width across time steps")
    vocab_map = vocab if vocab is not None else MMS_DEFAULT_VOCAB_MAP
    unk_id = vocab_map.get("<unk>", vocab_size - 1)
    if not (0 <= blank_id < vocab_size):
        raise MmsAlignValidationError(
            f"blank_id={blank_id} out of bounds for vocab_size={vocab_size}"
        )
    if star_token_id is not None and (
        isinstance(star_token_id, bool)
        or not isinstance(star_token_id, int)
        or star_token_id == blank_id
        or star_token_id < 0
    ):
        raise MmsAlignValidationError(
            "star_token_id must be a non-negative int distinct from blank_id, "
            f"got {star_token_id!r}"
        )

    if romanized_words is not None:
        if len(romanized_words) != len(clean_words):
            raise MmsAlignValidationError(
                f"romanized_words length ({len(romanized_words)}) != words ({len(clean_words)})"
            )
        rom_list = [str(r) for r in romanized_words]
    else:
        rom_list = romanize_words_for_mms(clean_words, uroman_module=uroman_module)

    # Guard ALL frames (including the final frame) against NaN / +/-inf before log-softmax/DP.
    if any(not math.isfinite(v) for row in frames for v in row):
        return _proportional_fallback_words(clean_words, rom_list, duration_ms)

    tokens: list[int] = []
    token_is_star: list[bool] = []
    word_spans: list[tuple[int, int]] = []
    for raw_word, rom in zip(clean_words, rom_list, strict=True):
        tok_start = len(tokens)
        if star_token_id is not None and raw_word.strip() in {"*", "<star>"}:
            tokens.append(star_token_id)
            token_is_star.append(True)
        else:
            for ch in rom:
                if star_token_id is not None and ch == "*":
                    tokens.append(star_token_id)
                    token_is_star.append(True)
                    continue
                tid = vocab_map.get(ch, unk_id)
                if 0 <= tid < vocab_size and tid != blank_id:
                    tokens.append(tid)
                    token_is_star.append(False)
            if len(tokens) == tok_start:
                fallback_tid = unk_id if (0 <= unk_id < vocab_size and unk_id != blank_id) else 1
                tokens.append(min(fallback_tid, vocab_size - 1))
                token_is_star.append(False)
        word_spans.append((tok_start, len(tokens)))

    num_tokens = len(tokens)
    if num_frames < num_tokens or num_tokens == 0:
        return _proportional_fallback_words(clean_words, rom_list, duration_ms)

    # Expanded CTC state sequence: [blank, t_0, blank, t_1, ..., t_{L-1}, blank]
    num_states = 2 * num_tokens + 1
    total_cells = num_frames * num_states
    if total_cells > max_dp_cells:
        raise MmsCtcBudgetExceededError(
            f"CTC alignment memory budget exceeded: {num_frames} frames x {num_states} states "
            f"({total_cells} cells > max {max_dp_cells} cells); split into smaller segments."
        )

    # Check adjacent-repeat feasibility AFTER budget guard to preserve over-budget provenance.
    adjacent_repeats = sum(
        1
        for i in range(1, num_tokens)
        if not token_is_star[i] and not token_is_star[i - 1] and tokens[i] == tokens[i - 1]
    )
    if num_frames < num_tokens + adjacent_repeats:
        return _proportional_fallback_words(clean_words, rom_list, duration_ms)

    states: list[int] = [blank_id] * num_states
    star_states: list[bool] = [False] * num_states
    for k, tid in enumerate(tokens):
        states[2 * k + 1] = tid
        star_states[2 * k + 1] = token_is_star[k]

    # Two-row O(S) diagonal-banded Viterbi DP + 2-bit packed backpointer (4x smaller RAM).
    neg_inf = float("-inf")
    prev_dp: list[float] = [neg_inf] * num_states
    backptr = bytearray((total_cells + 3) >> 2)

    def _emit_lp(frame_lp: list[float], state_idx: int) -> float:
        if star_states[state_idx]:
            # Explicit wildcard <star> absorbs untranscribed noise with neutral 0.0 log-prob.
            return 0.0
        return frame_lp[states[state_idx]]

    lp0 = _log_softmax_row(frames[0])
    prev_dp[0] = _emit_lp(lp0, 0)
    if num_states > 1:
        prev_dp[1] = _emit_lp(lp0, 1)

    for t in range(1, num_frames):
        cur_dp: list[float] = [neg_inf] * num_states
        row_off = t * num_states
        frame_lp = _log_softmax_row(frames[t])
        # Diagonal reachability bounds (ctc-forced-aligner forced_align_impl.cpp).
        rem = num_frames - 1 - t
        s_lo = max(0, num_states - 2 - 2 * rem)
        s_hi = min(num_states, 2 * t + 2)
        for s in range(s_lo, s_hi):
            best_score = prev_dp[s]
            best_delta = 0
            if s >= 1 and prev_dp[s - 1] > best_score:
                best_score = prev_dp[s - 1]
                best_delta = 1
            if (
                s >= 2
                and (star_states[s] or states[s] != blank_id)
                and (star_states[s] or star_states[s - 2] or states[s] != states[s - 2])
                and prev_dp[s - 2] > best_score
            ):
                best_score = prev_dp[s - 2]
                best_delta = 2
            if best_score > neg_inf:
                cur_dp[s] = best_score + _emit_lp(frame_lp, s)
                if best_delta:
                    cell = row_off + s
                    backptr[cell >> 2] |= best_delta << ((cell & 3) << 1)
        prev_dp = cur_dp

    end_last = prev_dp[num_states - 1]
    end_prev = prev_dp[num_states - 2] if num_states >= 2 else neg_inf
    if not math.isfinite(end_last) and not math.isfinite(end_prev):
        return _proportional_fallback_words(clean_words, rom_list, duration_ms)

    if not math.isfinite(end_last):
        cur_s = num_states - 2
    elif not math.isfinite(end_prev):
        cur_s = num_states - 1
    else:
        cur_s = num_states - 1 if end_last >= end_prev else num_states - 2
    path: list[int] = [0] * num_frames
    for t in range(num_frames - 1, -1, -1):
        path[t] = cur_s
        if t > 0:
            cell = t * num_states + cur_s
            delta = (backptr[cell >> 2] >> ((cell & 3) << 1)) & 3
            cur_s -= delta

    tok_first: list[int | None] = [None] * num_tokens
    tok_last: list[int | None] = [None] * num_tokens
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = (s - 1) // 2
            if tok_first[k] is None:
                tok_first[k] = t
            tok_last[k] = t

    frame_ms = duration_ms / float(num_frames)
    aligned: list[dict[str, Any]] = []
    prev_end_ms = 0
    for word, (tok_start, tok_end) in zip(clean_words, word_spans, strict=True):
        first_frames = [
            f for k in range(tok_start, tok_end) if (f := tok_first[k]) is not None
        ]
        last_frames = [
            f for k in range(tok_start, tok_end) if (f := tok_last[k]) is not None
        ]
        if first_frames and last_frames:
            raw_start = round(min(first_frames) * frame_ms)
            raw_end = round((max(last_frames) + 1) * frame_ms)
        else:
            raw_start = prev_end_ms
            raw_end = prev_end_ms
        start_ms = max(prev_end_ms, min(duration_ms, max(0, raw_start)))
        end_ms = max(start_ms, min(duration_ms, raw_end))
        prev_end_ms = end_ms
        aligned.append({"word": word, "start_ms": start_ms, "end_ms": end_ms})

    return aligned


def fix_monotonic_timestamps_lis(timestamps_ms: Sequence[int]) -> list[int]:
    """Repair out-of-order timestamps via Longest Non-Decreasing Subsequence (Qwen3-ASR).

    Keeps the maximal non-decreasing backbone and linearly interpolates dropped outliers
    between their surviving neighbors so forced-alignment jitter never yields inversions.
    """
    ts = [int(v) for v in timestamps_ms]
    n = len(ts)
    if n <= 1:
        return ts
    tails: list[int] = []
    tails_idx: list[int] = []
    parent = [-1] * n
    for i, val in enumerate(ts):
        pos = bisect.bisect_right(tails, val)
        if pos == len(tails):
            tails.append(val)
            tails_idx.append(i)
        else:
            tails[pos] = val
            tails_idx[pos] = i
        if pos > 0:
            parent[i] = tails_idx[pos - 1]
    keep = [False] * n
    cur = tails_idx[-1]
    while cur != -1:
        keep[cur] = True
        cur = parent[cur]
    out = list(ts)
    i = 0
    while i < n:
        if keep[i]:
            i += 1
            continue
        j = i
        while j < n and not keep[j]:
            j += 1
        left = out[i - 1] if i > 0 else out[j]
        right = out[j] if j < n else out[i - 1]
        span = j - i + 1
        delta = right - left
        for k in range(i, j):
            out[k] = left + round(Fraction(delta * (k - i + 1), span))
        i = j
    return out


def fix_word_timeline_monotonic(
    words: Sequence[Mapping[str, Any]],
    *,
    audio_duration_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Apply LIS monotonicity repair across flattened ``[start_ms, end_ms]`` word pairs."""
    if not words:
        return []
    flat: list[int] = []
    for item in words:
        flat.append(max(0, int(item.get("start_ms", 0))))
        flat.append(max(0, int(item.get("end_ms", 0))))
    repaired = fix_monotonic_timestamps_lis(flat)
    cap = None if audio_duration_ms is None else max(0, int(audio_duration_ms))
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(words):
        s_ms = max(0, repaired[2 * idx])
        e_ms = max(s_ms, repaired[2 * idx + 1])
        if cap is not None:
            s_ms = min(cap, s_ms)
            e_ms = min(cap, max(s_ms, e_ms))
        updated = dict(item)
        updated["start_ms"] = s_ms
        updated["end_ms"] = e_ms
        out.append(updated)
    return out


def evaluate_alignment_sentinel(
    words: Sequence[Mapping[str, Any] | tuple[int, int]],
    *,
    audio_duration_ms: int,
    max_zero_dur_ratio: float = 0.15,
    min_coverage_ratio: float = 0.15,
    max_word_duration_ms: int = 12000,
    max_pileup_ratio: float = 0.25,
    edge_clamp_ratio: float = 0.5,
) -> dict[str, Any]:
    """Zero-dependency CrispASR align_sentinel.h collapse diagnostic (7 failure detectors)."""
    total_ms = max(0, int(audio_duration_ms))
    spans: list[tuple[int, int]] = []
    for item in words:
        if isinstance(item, Mapping):
            spans.append((int(item.get("start_ms", 0)), int(item.get("end_ms", 0))))
        else:
            spans.append((int(item[0]), int(item[1])))

    flags: list[str] = []
    n = len(spans)
    if n == 0:
        return {
            "ok": False,
            "flags": ["empty_alignment"],
            "metrics": {"word_count": 0, "coverage_ratio": 0.0, "zero_dur_count": 0},
        }

    # 1. Zero/negative duration collapse
    zero_dur = sum(1 for s, e in spans if e <= s)
    if zero_dur / n > max_zero_dur_ratio:
        flags.append(f"zero_dur_collapse:{zero_dur}/{n}")

    # 2. Distinct-interval coverage collapse (clipped to [0, total_ms] union)
    if total_ms > 0:
        clipped = sorted(
            (max(0, min(total_ms, s)), max(0, min(total_ms, e)))
            for s, e in spans
            if min(total_ms, e) > max(0, s)
        )
    else:
        clipped = sorted((s, e) for s, e in spans if e > s)
    covered_ms = 0
    if clipped:
        cur_s, cur_e = clipped[0]
        for s, e in clipped[1:]:
            if s <= cur_e:
                cur_e = max(cur_e, e)
            else:
                covered_ms += cur_e - cur_s
                cur_s, cur_e = s, e
        covered_ms += cur_e - cur_s
    coverage_ratio = (covered_ms / total_ms) if total_ms > 0 else 1.0
    if total_ms > 0 and coverage_ratio < min_coverage_ratio:
        flags.append(f"coverage_collapse:{covered_ms}/{total_ms}")

    # 3. Non-monotonic starts
    if any(spans[i][0] < spans[i - 1][0] for i in range(1, n)):
        flags.append("non_monotonic_start")

    # 4. Single-frame / identical-timestamp pileup (requires actual duplicate starts > 1)
    start_counts: dict[int, int] = {}
    for s, _ in spans:
        start_counts[s] = start_counts.get(s, 0) + 1
    max_pileup = max(start_counts.values())
    if n >= 4 and max_pileup > 1 and (max_pileup / n) > max_pileup_ratio:
        flags.append(f"single_frame_pileup:{max_pileup}/{n}")

    # 5. Edge-clamp collapse (words jammed into first/last 5% of audio)
    if total_ms > 0 and n >= 4:
        edge_band = max(40, round(total_ms * 0.05))
        at_start = sum(1 for _, e in spans if e <= edge_band)
        at_end = sum(1 for s, _ in spans if s >= total_ms - edge_band)
        if (at_start / n) >= edge_clamp_ratio or (at_end / n) >= edge_clamp_ratio:
            flags.append(f"edge_clamp_collapse:start={at_start},end={at_end}/{n}")

    # 6. Extreme single-word duration outlier
    max_dur = max(max(0, e - s) for s, e in spans)
    if max_dur > max_word_duration_ms:
        flags.append(f"extreme_duration_outlier:{max_dur}ms>{max_word_duration_ms}ms")

    return {
        "ok": len(flags) == 0,
        "flags": flags,
        "metrics": {
            "word_count": n,
            "zero_dur_count": zero_dur,
            "covered_ms": covered_ms,
            "coverage_ratio": round(coverage_ratio, 4),
            "max_word_duration_ms": max_dur,
            "max_start_pileup": max_pileup,
        },
    }


def build_mms_session_options(ort_module: Any, *, cpu_threads: int = 2) -> Any:
    """Create ONNX SessionOptions enforcing arena/mem-pattern off and <=2 CPU threads."""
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


def resolve_mms_model_path(model_path: Path | None = None) -> Path | None:
    """Resolve ``model.q8.onnx`` from explicit flag or ``PERSIANCRAFT_MMS_MODEL_PATH``."""
    if model_path is not None:
        return Path(model_path)
    env_model = os.environ.get("PERSIANCRAFT_MMS_MODEL_PATH", "").strip()
    if env_model:
        return Path(env_model)
    env_dir = os.environ.get("PERSIANCRAFT_ALIGNER_MODELS_DIR", "").strip()
    if env_dir:
        cand = Path(env_dir) / MMS_DEFAULT_MODEL_FILE
        if cand.is_file():
            return cand
    return None


def _build_mms_onnx_feeds(
    inputs_meta: Sequence[Any],
    input_values: Any,
    *,
    np_module: Any = None,
) -> dict[str, Any]:
    """Build ONNX feed dict supplying waveform and optional attention_mask for checkpoint."""
    if not inputs_meta:
        return {"input_values": input_values}

    np = np_module
    if np is None and hasattr(input_values, "shape"):
        try:
            np = importlib.import_module("numpy")
        except ImportError:
            np = None

    def _make_attention_mask(inp_meta: Any) -> Any:
        meta_type = str(getattr(inp_meta, "type", "")).lower()
        if np is not None and hasattr(input_values, "shape"):
            if "bool" in meta_type:
                dtype = np.bool_
            elif "int32" in meta_type:
                dtype = np.int32
            elif "float" in meta_type:
                dtype = np.float32
            else:
                dtype = np.int64
            return np.ones(input_values.shape, dtype=dtype)
        fill: Any = True if "bool" in meta_type else (1.0 if "float" in meta_type else 1)
        return [[fill] * len(row) for row in input_values]

    feeds: dict[str, Any] = {}
    waveform_bound = False
    for inp in inputs_meta:
        name = str(getattr(inp, "name", "")).strip()
        if not name:
            continue
        if "mask" in name.lower():
            feeds[name] = _make_attention_mask(inp)
        elif not waveform_bound:
            feeds[name] = input_values
            waveform_bound = True

    if not waveform_bound:
        first_name = str(getattr(inputs_meta[0], "name", "input_values")).strip() or "input_values"
        feeds[first_name] = input_values
    return feeds


def align_audio_file_mms(
    audio_path: Path,
    transcript_text: str,
    *,
    output_path: Path | None = None,
    model_path: Path | None = None,
    allowed_root: Path | None = None,
    allowed_input_root: Path | None = None,
    allowed_output_root: Path | None = None,
    allowed_model_root: Path | None = None,
    cpu_threads: int = 2,
    ort_module: Any = None,
    np_module: Any = None,
    uroman_module: Any = None,
    max_dp_cells: int = MAX_CTC_DP_CELLS,
) -> dict[str, Any]:
    """Run isolated MMS-300M INT8 ONNX CTC forced alignment and optionally write atomic JSON."""
    eff_input_root = allowed_input_root if allowed_input_root is not None else allowed_root
    eff_output_root = allowed_output_root if allowed_output_root is not None else allowed_root
    eff_model_root = allowed_model_root if allowed_model_root is not None else allowed_root

    resolved_audio = _validate_path_containment(
        audio_path, label="audio", allowed_root=eff_input_root, must_exist=True
    )
    validated_output = (
        _validate_path_containment(output_path, label="output", allowed_root=eff_output_root)
        if output_path is not None
        else None
    )

    stripped_text, _ = strip_audio_tags(transcript_text)
    words = [tok for tok in normalize_persian(stripped_text).split() if tok]
    if not words:
        raise MmsAlignValidationError("Transcript contains no alignable words")

    resolved_model = resolve_mms_model_path(model_path)
    if resolved_model is None:
        raise MmsRuntimeUnavailableError(
            f"MMS ONNX model weights ({MMS_DEFAULT_MODEL_FILE}) not configured; "
            "pass --model or set PERSIANCRAFT_MMS_MODEL_PATH."
        )
    resolved_model = _validate_path_containment(
        resolved_model, label="model", allowed_root=eff_model_root, must_exist=False
    )
    if not resolved_model.is_file():
        raise MmsRuntimeUnavailableError(
            f"MMS ONNX model weights not found at '{resolved_model}'."
        )

    ort = ort_module
    if ort is None:
        try:
            ort = importlib.import_module("onnxruntime")
        except ImportError as exc:
            raise MmsRuntimeUnavailableError(
                "onnxruntime is not installed; install the [nlp-onnx] extra for MMS alignment."
            ) from exc

    input_values, duration_ms = load_audio_mono_16k_f32(resolved_audio, np_module=np_module)
    vocab, blank_id = load_mms_vocab(resolved_model)
    rom_words = romanize_words_for_mms(words, uroman_module=uroman_module)
    sess_options = build_mms_session_options(ort, cpu_threads=cpu_threads)

    session: Any = None
    estimated_fallback = False
    fallback_reason: str | None = None
    try:
        try:
            session = ort.InferenceSession(
                str(resolved_model),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        except TypeError:
            session = ort.InferenceSession(str(resolved_model), sess_options=sess_options)

        inputs_meta = session.get_inputs() if hasattr(session, "get_inputs") else []
        feeds = _build_mms_onnx_feeds(inputs_meta, input_values, np_module=np_module)
        outputs = session.run(None, feeds)
        if not outputs:
            raise MmsAlignValidationError("MMS ONNX session returned no outputs")
        try:
            aligned_words = ctc_viterbi_align(
                outputs[0],
                words,
                romanized_words=rom_words,
                audio_duration_ms=duration_ms,
                vocab=vocab,
                blank_id=blank_id,
                uroman_module=uroman_module,
                max_dp_cells=max_dp_cells,
            )
        except MmsCtcBudgetExceededError:
            estimated_fallback = True
            fallback_reason = "ctc_dp_budget_exceeded"
            aligned_words = _proportional_fallback_words(words, rom_words, duration_ms)
    finally:
        session = None
        _trim_process_memory()

    payload: dict[str, Any] = {
        "ok": True,
        "source_aligner": "mms_q8_onnx:drift_fallback" if estimated_fallback else "mms_q8_onnx",
        "estimated_fallback": estimated_fallback,
        "model_repo": MMS_MODEL_REPO,
        "sample_rate_hz": MMS_SAMPLE_RATE_HZ,
        "total_duration_ms": duration_ms,
        "onnx_cpu_mem_arena": False,
        "onnx_mem_pattern": False,
        "words": aligned_words,
    }
    if fallback_reason is not None:
        payload["fallback_reason"] = fallback_reason
    if validated_output is not None:
        _atomic_write_json(validated_output, payload, mode=0o600)
        payload["output_path"] = str(validated_output)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m persiancraft.workers.mms_align",
        description=(
            "Isolated CPU ONNX MMS-300M-1130 Persian forced aligner "
            "(romara-labs/mms-300m-1130-forced-aligner-ONNX)"
        ),
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Input audio path (WAV/FLAC/Opus/MP3/OGG/M4A; decoded to 16k mono)",
    )
    parser.add_argument("--transcript", required=True, help="UTF-8 Persian transcript text file")
    parser.add_argument(
        "--output", required=True, help="Target JSON path for monotonic word timings"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to MMS INT8 ONNX weights (model.q8.onnx)",
    )
    parser.add_argument(
        "--allowed-root",
        default=None,
        help="Fallback path-containment root for audio, output, and model paths",
    )
    parser.add_argument(
        "--allowed-input-root",
        default=None,
        help="Path-containment root for input audio (overrides --allowed-root)",
    )
    parser.add_argument(
        "--allowed-output-root",
        default=None,
        help="Path-containment root for output JSON (overrides --allowed-root)",
    )
    parser.add_argument(
        "--allowed-model-root",
        default=None,
        help="Path-containment root for ONNX model weights (overrides --allowed-root)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=2,
        help="ONNX intra-op CPU threads (clamped to 1..2; default: 2)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: exits 0 on success, 2 on validation error, 3 on missing runtime/weights."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    os.environ.setdefault("PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA", "1")
    allowed_root = Path(args.allowed_root) if args.allowed_root else None
    allowed_input_root = Path(args.allowed_input_root) if args.allowed_input_root else None
    allowed_output_root = Path(args.allowed_output_root) if args.allowed_output_root else None
    allowed_model_root = Path(args.allowed_model_root) if args.allowed_model_root else None
    try:
        transcript_path = _validate_path_containment(
            Path(args.transcript), label="transcript", must_exist=True
        )
        transcript_roots = [
            r.resolve()
            for r in (allowed_input_root, allowed_output_root, allowed_root)
            if r is not None
        ]
        if transcript_roots and not any(
            transcript_path.is_relative_to(root) for root in transcript_roots
        ):
            raise MmsAlignValidationError(
                f"transcript escapes allowed roots: {str(args.transcript)!r}"
            )
        if transcript_path.stat().st_size > MAX_TRANSCRIPT_BYTES:
            raise MmsAlignValidationError("Transcript exceeds maximum allowed size")
        transcript_text = transcript_path.read_text(encoding="utf-8")
        result = align_audio_file_mms(
            Path(args.audio),
            transcript_text,
            output_path=Path(args.output),
            model_path=Path(args.model) if args.model else None,
            allowed_root=allowed_root,
            allowed_input_root=allowed_input_root,
            allowed_output_root=allowed_output_root,
            allowed_model_root=allowed_model_root,
            cpu_threads=int(args.cpu_threads),
        )
    except (MmsAlignValidationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except MmsRuntimeUnavailableError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
