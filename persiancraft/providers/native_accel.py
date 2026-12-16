"""Rust A2 native acceleration bridge (`persiancraft-native`) with pure-Python fallback."""

from __future__ import annotations

import json
import math
import os
import shutil
import stat
import struct
import subprocess
from pathlib import Path
from typing import Any

MAX_PLATE_BYTES: int = 25 * 1024 * 1024
MAX_PLATE_DIM: int = 4096
MAX_PLATE_PIXELS: int = 16_777_216
MAX_ZWNJ_BYTES: int = 4 * 1024 * 1024
MAX_PCM_BYTES: int = 64 * 1024 * 1024
_NATIVE_TIMEOUT_S: int = 10
_SPOOFING_CODEPOINTS: frozenset[int] = frozenset(
    {0x0085, 0x2028, 0x2029, *range(0x202A, 0x202F), *range(0x2066, 0x206A)}
)
_JPEG_SOF_MARKERS: frozenset[int] = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def _is_usable_binary(candidate: Path) -> bool:
    try:
        st = candidate.stat()
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and os.access(candidate, os.X_OK)


def resolve_native_binary() -> Path | None:
    """Locate the compiled `persiancraft-native` Rust binary, or return None if absent."""
    candidates: list[Path] = []
    env_bin = os.environ.get("PERSIANCRAFT_NATIVE_BIN", "").strip()
    if env_bin and not any(ch in env_bin for ch in ("\x00", "\r", "\n")):
        candidates.append(Path(env_bin))

    cargo_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target and not any(ch in cargo_target for ch in ("\x00", "\r", "\n")):
        candidates.append(Path(cargo_target) / "release" / "persiancraft-native")

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(
        repo_root / "rust" / "persiancraft-native" / "target" / "release" / "persiancraft-native"
    )

    which_bin = shutil.which("persiancraft-native")
    if which_bin:
        candidates.append(Path(which_bin))

    for cand in candidates:
        if _is_usable_binary(cand):
            return cand
    return None


def _run_native_json(
    binary: Path,
    args: list[str],
    *,
    stdin_bytes: bytes | None = None,
) -> dict[str, Any] | None:
    try:
        res = subprocess.run(  # noqa: S603
            [str(binary), *args],
            input=stdin_bytes,
            capture_output=True,
            check=False,
            timeout=_NATIVE_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    try:
        parsed = json.loads(res.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _parse_png_dims(buf: bytes) -> tuple[int, int] | None:
    if len(buf) < 24 or buf[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", buf[16:24])
    return int(width), int(height)


def _parse_jpeg_dims(buf: bytes) -> tuple[int, int] | None:
    length = len(buf)
    pos = 2
    while pos + 1 < length:
        if buf[pos] != 0xFF:
            return None
        while pos < length and buf[pos] == 0xFF:
            pos += 1
        if pos >= length:
            return None
        marker = buf[pos]
        pos += 1
        if marker in (0xD9, 0xDA):
            return None
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:
            continue
        if pos + 2 > length:
            return None
        seg_len = int.from_bytes(buf[pos : pos + 2], "big")
        if seg_len < 2 or pos + seg_len > length:
            return None
        if marker in _JPEG_SOF_MARKERS:
            if seg_len < 7:
                return None
            height = int.from_bytes(buf[pos + 3 : pos + 5], "big")
            width = int.from_bytes(buf[pos + 5 : pos + 7], "big")
            return width, height
        pos += seg_len
    return None


def _parse_webp_dims(buf: bytes) -> tuple[int, int] | None:
    if len(buf) < 16:
        return None
    fourcc = buf[12:16]
    if fourcc == b"VP8 ":
        if len(buf) < 30 or buf[23:26] != b"\x9d\x01\x2a":
            return None
        width = int.from_bytes(buf[26:28], "little") & 0x3FFF
        height = int.from_bytes(buf[28:30], "little") & 0x3FFF
        return width, height
    if fourcc == b"VP8L":
        if len(buf) < 25 or buf[20] != 0x2F:
            return None
        bits = int.from_bytes(buf[21:25], "little")
        width = (bits & 0x3FFF) + 1
        height = ((bits >> 14) & 0x3FFF) + 1
        return width, height
    if fourcc == b"VP8X":
        if len(buf) < 30:
            return None
        width = 1 + (buf[24] | (buf[25] << 8) | (buf[26] << 16))
        height = 1 + (buf[27] | (buf[28] << 8) | (buf[29] << 16))
        return width, height
    return None


def _plate_result(
    *,
    ok: bool,
    fmt: str | None,
    width: int,
    height: int,
    pixels: int,
    size_bytes: int,
    reason: str | None,
) -> dict[str, Any]:
    return {
        "ok": ok,
        "format": fmt,
        "width": width,
        "height": height,
        "pixels": pixels,
        "size_bytes": size_bytes,
        "reason": reason,
        "backend": "python",
    }


def _plate_guard_python(path: Path) -> dict[str, Any]:
    try:
        meta = path.lstat()
    except FileNotFoundError:
        return _plate_result(
            ok=False, fmt=None, width=0, height=0, pixels=0, size_bytes=0, reason="file_not_found"
        )
    except OSError:
        return _plate_result(
            ok=False, fmt=None, width=0, height=0, pixels=0, size_bytes=0, reason="read_error"
        )
    if stat.S_ISLNK(meta.st_mode):
        return _plate_result(
            ok=False,
            fmt=None,
            width=0,
            height=0,
            pixels=0,
            size_bytes=0,
            reason="symlink_rejected",
        )
    if not stat.S_ISREG(meta.st_mode):
        return _plate_result(
            ok=False,
            fmt=None,
            width=0,
            height=0,
            pixels=0,
            size_bytes=0,
            reason="not_a_regular_file",
        )
    if meta.st_size == 0:
        return _plate_result(
            ok=False, fmt=None, width=0, height=0, pixels=0, size_bytes=0, reason="empty_file"
        )
    if meta.st_size > MAX_PLATE_BYTES:
        return _plate_result(
            ok=False,
            fmt=None,
            width=0,
            height=0,
            pixels=0,
            size_bytes=meta.st_size,
            reason="file_too_large",
        )

    try:
        with path.open("rb") as fh:
            buf = fh.read(MAX_PLATE_BYTES + 1)
    except FileNotFoundError:
        return _plate_result(
            ok=False, fmt=None, width=0, height=0, pixels=0, size_bytes=0, reason="file_not_found"
        )
    except OSError:
        return _plate_result(
            ok=False, fmt=None, width=0, height=0, pixels=0, size_bytes=0, reason="read_error"
        )
    actual_size = len(buf)
    if actual_size == 0:
        return _plate_result(
            ok=False, fmt=None, width=0, height=0, pixels=0, size_bytes=0, reason="empty_file"
        )
    if actual_size > MAX_PLATE_BYTES:
        return _plate_result(
            ok=False,
            fmt=None,
            width=0,
            height=0,
            pixels=0,
            size_bytes=actual_size,
            reason="file_too_large",
        )

    if buf.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "png"
        dims = _parse_png_dims(buf)
    elif buf.startswith(b"\xff\xd8\xff"):
        fmt = "jpeg"
        dims = _parse_jpeg_dims(buf)
    elif len(buf) >= 12 and buf[0:4] == b"RIFF" and buf[8:12] == b"WEBP":
        fmt = "webp"
        dims = _parse_webp_dims(buf)
    else:
        return _plate_result(
            ok=False,
            fmt=None,
            width=0,
            height=0,
            pixels=0,
            size_bytes=actual_size,
            reason="unsupported_magic",
        )

    if dims is None:
        return _plate_result(
            ok=False,
            fmt=fmt,
            width=0,
            height=0,
            pixels=0,
            size_bytes=actual_size,
            reason="malformed_header",
        )

    width, height = dims
    pixels = width * height
    if (
        width == 0
        or height == 0
        or width > MAX_PLATE_DIM
        or height > MAX_PLATE_DIM
        or pixels > MAX_PLATE_PIXELS
    ):
        return _plate_result(
            ok=False,
            fmt=fmt,
            width=width,
            height=height,
            pixels=pixels,
            size_bytes=actual_size,
            reason="dimensions_exceed_limit",
        )

    return _plate_result(
        ok=True,
        fmt=fmt,
        width=width,
        height=height,
        pixels=pixels,
        size_bytes=actual_size,
        reason=None,
    )


def plate_guard(path: Path | str, *, use_native: bool = True) -> dict[str, Any]:
    """Validate image plate magic bytes, size (<= 25 MiB), and dimensions (<= 4096 / 16.7 MP)."""
    target = Path(path)
    if use_native:
        binary = resolve_native_binary()
        if binary is not None:
            parsed = _run_native_json(binary, ["plate-guard", str(target)])
            if parsed is not None and "ok" in parsed and "pixels" in parsed:
                parsed["backend"] = "rust"
                return parsed
    return _plate_guard_python(target)


def _zwnj_audit_python(text: str) -> dict[str, Any]:
    zwnj_count = 0
    broken_zwnj_runs = 0
    spoofing_chars = 0
    zwnj_run = 0
    for ch in text:
        if ch == "\u200c":
            zwnj_count += 1
            zwnj_run += 1
            if zwnj_run == 2:
                broken_zwnj_runs += 1
        else:
            zwnj_run = 0
        if ord(ch) in _SPOOFING_CODEPOINTS:
            spoofing_chars += 1
    return {
        "char_count": len(text),
        "zwnj_count": zwnj_count,
        "broken_zwnj_runs": broken_zwnj_runs,
        "spoofing_chars": spoofing_chars,
        "ok": broken_zwnj_runs == 0 and spoofing_chars == 0,
        "backend": "python",
    }


def zwnj_audit(text: str, *, use_native: bool = True) -> dict[str, Any]:
    """Audit Persian ZWNJ continuity and UTS #55 BiDi/line-break spoofing codepoints."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) > MAX_ZWNJ_BYTES:
        raise ValueError(
            f"input_too_large: {len(encoded)} bytes exceeds MAX_ZWNJ_BYTES={MAX_ZWNJ_BYTES}"
        )
    if use_native:
        binary = resolve_native_binary()
        if binary is not None:
            parsed = _run_native_json(
                binary,
                ["zwnj-audit"],
                stdin_bytes=encoded,
            )
            if parsed is not None and "ok" in parsed and "zwnj_count" in parsed:
                parsed["backend"] = "rust"
                return parsed
    return _zwnj_audit_python(text)


def _compute_rms_envelope_python(
    pcm16_bytes: bytes,
    *,
    sample_rate: int,
    window_ms: int,
) -> dict[str, Any]:
    total_samples = len(pcm16_bytes) // 2
    win_samples = max(1, (sample_rate * window_ms) // 1000)
    rms_values: list[float] = []

    if total_samples > 0:
        mv = memoryview(pcm16_bytes[: total_samples * 2])
        idx = 0
        while idx < total_samples:
            end = min(idx + win_samples, total_samples)
            count = end - idx
            samples = struct.unpack_from(f"<{count}h", mv, idx * 2)
            sum_sq = sum((s / 32768.0) ** 2 for s in samples)
            rms = min(1.0, max(0.0, math.sqrt(sum_sq / count)))
            rms_values.append(rms)
            idx = end

    if not rms_values:
        return {
            "mean_rms": 0.0,
            "peak_rms": 0.0,
            "silence_ratio": 1.0,
            "energy_peaks_ms": [],
            "window_ms": window_ms,
            "window_count": 0,
            "window_rms": [],
            "backend": "python",
        }

    n = len(rms_values)
    mean_rms = sum(rms_values) / n
    peak_rms = max(rms_values)
    silence_ratio = sum(1 for r in rms_values if r < 0.015) / n
    threshold = max(0.08, mean_rms * 1.45)

    peaks_ms: list[int] = []
    last_peak_ms: int | None = None
    for i, val in enumerate(rms_values):
        if val <= threshold:
            continue
        left_ok = i == 0 or val >= rms_values[i - 1]
        right_ok = i + 1 == n or val >= rms_values[i + 1]
        if left_ok and right_ok:
            t_ms = i * window_ms
            if last_peak_ms is None or t_ms >= last_peak_ms + 400:
                peaks_ms.append(t_ms)
                last_peak_ms = t_ms

    return {
        "mean_rms": round(mean_rms, 6),
        "peak_rms": round(peak_rms, 6),
        "silence_ratio": round(silence_ratio, 6),
        "energy_peaks_ms": peaks_ms,
        "window_ms": window_ms,
        "window_count": n,
        "window_rms": [round(r, 6) for r in rms_values],
        "backend": "python",
    }


def compute_rms_envelope(
    pcm16_bytes: bytes,
    *,
    sample_rate: int = 8000,
    window_ms: int = 100,
    use_native: bool = True,
) -> dict[str, Any]:
    """Compute windowed RMS energy envelope and local peak timestamps from mono PCM16 LE audio."""
    if not isinstance(pcm16_bytes, (bytes, bytearray)):
        raise TypeError("pcm16_bytes must be bytes or bytearray")
    if not (1 <= sample_rate <= 384_000):
        raise ValueError(f"sample_rate out of range (1..384000): {sample_rate}")
    if not (1 <= window_ms <= 60_000):
        raise ValueError(f"window_ms out of range (1..60000): {window_ms}")

    raw = bytes(pcm16_bytes)
    if len(raw) > MAX_PCM_BYTES:
        raise ValueError(
            f"pcm_too_large: {len(raw)} bytes exceeds MAX_PCM_BYTES={MAX_PCM_BYTES}"
        )
    if use_native:
        binary = resolve_native_binary()
        if binary is not None:
            parsed = _run_native_json(
                binary,
                ["rms-envelope", str(sample_rate), str(window_ms)],
                stdin_bytes=raw,
            )
            if parsed is not None and "mean_rms" in parsed and "energy_peaks_ms" in parsed:
                parsed["mean_rms"] = float(parsed["mean_rms"])
                parsed["peak_rms"] = float(parsed["peak_rms"])
                parsed["silence_ratio"] = float(parsed["silence_ratio"])
                if isinstance(parsed.get("window_rms"), list):
                    parsed["window_rms"] = [float(v) for v in parsed["window_rms"]]
                parsed["backend"] = "rust"
                return parsed
    return _compute_rms_envelope_python(raw, sample_rate=sample_rate, window_ms=window_ms)
