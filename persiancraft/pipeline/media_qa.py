"""Post-render media QA and a tamper-evident QA receipt (``persiancraft.qa_receipt.v1``).

The linter and QA critic check the *plan*. This module checks the *file*: frame size, fps,
duration, audio presence, black or frozen stretches and loudness, measured with ffprobe and
ffmpeg. The result is a receipt written by the tool, never by a model. Each receipt carries
the artifact's sha256 and its own ``receipt_sha256``, so a report that quotes a receipt can be
checked with :func:`verify_receipt`.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

RECEIPT_SCHEMA = "persiancraft.qa_receipt.v1"
_TIMEOUT_S = 900

# Thresholds (kept small and explicit so a reviewer can reason about them).
FPS_TOLERANCE = 0.5
DURATION_TOLERANCE_S = 0.5
DURATION_TOLERANCE_RATIO = 0.03
MAX_BLACK_SEGMENT_S = 1.0
MAX_BLACK_RATIO = 0.2
WARN_FREEZE_S = 3.0
LUFS_TOLERANCE = 2.0
MAX_TRUE_PEAK_DBTP = -0.5

_VIDEO_FILTERS = (
    f"blackdetect=d=0.25:pic_th=0.98:pix_th=0.10,freezedetect=n=0.001:d={WARN_FREEZE_S}"
)
_BLACK_RE = re.compile(r"black_start:\s*([0-9.]+)\s+black_end:\s*([0-9.]+)")
_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_DUR_RE = re.compile(r"freeze_duration:\s*([0-9.]+)")
_I_RE = re.compile(r"^\s*I:\s*([-+]?[0-9.]+|-inf)\s*LUFS", re.MULTILINE)
_LRA_RE = re.compile(r"^\s*LRA:\s*([-+]?[0-9.]+)\s*LU\b", re.MULTILINE)
_PEAK_RE = re.compile(r"^\s*Peak:\s*([-+]?[0-9.]+|-inf)\s*dBFS", re.MULTILINE)


@dataclass(frozen=True)
class MediaExpectations:
    """What the rendered file must look like."""

    width: int
    height: int
    fps: float
    duration_s: float
    target_lufs: float | None = -14.0
    require_audio: bool = True


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        cmd, capture_output=True, text=True, check=False, shell=False, timeout=_TIMEOUT_S
    )


def _ratio(value: str | None) -> float:
    if not value or value in {"0/0", "N/A"}:
        return 0.0
    num, _, den = value.partition("/")
    try:
        return float(num) / float(den) if den else float(num)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_media(path: Path, ffprobe_bin: str) -> dict[str, Any]:
    """Return basic stream facts via ffprobe, or {"error": ...} if the file is unreadable."""
    proc = _run(
        [ffprobe_bin, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    )
    if proc.returncode != 0:
        return {"error": (proc.stderr or "ffprobe failed").strip()[:300]}
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        return {"error": "no video stream"}
    duration = float((data.get("format") or {}).get("duration") or video.get("duration") or 0)
    return {
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": round(_ratio(video.get("avg_frame_rate")) or _ratio(video.get("r_frame_rate")), 3),
        "duration_s": round(duration, 3),
        "vcodec": video.get("codec_name"),
        "pix_fmt": video.get("pix_fmt"),
        "acodec": audio.get("codec_name") if audio else None,
        "sample_rate": int(audio.get("sample_rate") or 0) if audio else None,
        "channels": int(audio.get("channels") or 0) if audio else None,
    }


def measure_video(path: Path, ffmpeg_bin: str, duration_s: float) -> dict[str, Any]:
    """Black and frozen stretches in one decode pass."""
    proc = _run(
        [
            ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(path), "-an",
            "-vf", _VIDEO_FILTERS,
            "-f", "null", "-",
        ]
    )  # fmt: skip
    text = proc.stderr or ""
    blacks = [(float(a), float(b)) for a, b in _BLACK_RE.findall(text)]
    black_total = sum(max(0.0, b - a) for a, b in blacks)
    freezes = [float(d) for d in _FREEZE_DUR_RE.findall(text)]
    starts = [float(s) for s in _FREEZE_START_RE.findall(text)]
    if len(starts) > len(freezes):  # frozen until the end: no duration line is printed
        freezes.append(max(0.0, duration_s - starts[-1]))
    return {
        "black_longest_s": round(max((b - a for a, b in blacks), default=0.0), 3),
        "black_ratio": round(black_total / duration_s, 4) if duration_s > 0 else 0.0,
        "freeze_longest_s": round(max(freezes, default=0.0), 3),
    }


def measure_loudness(path: Path, ffmpeg_bin: str) -> dict[str, Any]:
    proc = _run(
        [
            ffmpeg_bin, "-hide_banner", "-nostats", "-i", str(path), "-vn",
            "-af", "ebur128=peak=true", "-f", "null", "-",
        ]
    )  # fmt: skip
    text = proc.stderr or ""
    summary = text[text.rfind("Summary:") :] if "Summary:" in text else ""

    def _num(regex: re.Pattern[str]) -> float | None:
        match = regex.search(summary)
        if match is None:
            return None
        return float("-inf") if match.group(1) == "-inf" else float(match.group(1))

    return {"lufs_i": _num(_I_RE), "lra": _num(_LRA_RE), "true_peak_dbtp": _num(_PEAK_RE)}


def _check(
    check_id: str, value: Any, threshold: Any, op: str, passed: bool, severity: str = "error"
) -> dict[str, Any]:
    return {
        "id": check_id,
        "value": value,
        "threshold": threshold,
        "op": op,
        "pass": bool(passed),
        "severity": severity,
    }


def run_media_qa(
    video_path: Path,
    expect: MediaExpectations,
    *,
    spec_sha256: str | None = None,
    tool_version: str = "",
    ffmpeg_bin: str | None = None,
    ffprobe_bin: str | None = None,
) -> dict[str, Any]:
    """Measure the rendered file and return a signed receipt (verdict PASS/FAIL/UNVERIFIED)."""
    ffmpeg_bin = ffmpeg_bin or shutil.which("ffmpeg")
    ffprobe_bin = ffprobe_bin or shutil.which("ffprobe")
    path = Path(video_path)
    checks: list[dict[str, Any]] = []
    probe: dict[str, Any] = {}
    artifact: dict[str, Any] = {"path": str(path)}

    if not path.is_file() or path.stat().st_size == 0:
        checks.append(_check("file_exists", False, True, "==", False))
    else:
        stat = path.stat()
        artifact.update(
            sha256=sha256_file(path),
            bytes=stat.st_size,
            mtime_utc=datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
        )

    verdict_override: str | None = None
    if "sha256" in artifact:
        if not ffmpeg_bin or not ffprobe_bin:
            verdict_override = "UNVERIFIED"
        else:
            probe = probe_media(path, ffprobe_bin)
            if "error" in probe:
                checks.append(_check("readable", probe["error"], "decodable", "==", False))
            else:
                checks.extend(_measure_checks(path, probe, expect, ffmpeg_bin))

    errors = [c["id"] for c in checks if c["severity"] == "error" and not c["pass"]]
    warnings = [c["id"] for c in checks if c["severity"] == "warn" and not c["pass"]]
    verdict = verdict_override or ("FAIL" if errors else "PASS")
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "tool_version": tool_version,
        "created_utc": datetime.now(UTC).isoformat(),
        "spec_sha256": spec_sha256,
        "expect": expect.__dict__,
        "artifact": artifact,
        "probe": probe,
        "checks": checks,
        "verdict": verdict,
        "failed_ids": errors,
        "warning_ids": warnings,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return receipt


def _measure_checks(
    path: Path, probe: dict[str, Any], expect: MediaExpectations, ffmpeg_bin: str
) -> list[dict[str, Any]]:
    checks = [
        _check(
            "dims",
            f"{probe['width']}x{probe['height']}",
            f"{expect.width}x{expect.height}",
            "==",
            (probe["width"], probe["height"]) == (expect.width, expect.height),
        ),
        _check(
            "fps",
            probe["fps"],
            expect.fps,
            "~=",
            abs(probe["fps"] - expect.fps) <= FPS_TOLERANCE,
        ),
    ]
    tolerance = max(DURATION_TOLERANCE_S, expect.duration_s * DURATION_TOLERANCE_RATIO)
    checks.append(
        _check(
            "duration_s",
            probe["duration_s"],
            f"{expect.duration_s:.3f}±{tolerance:.2f}",
            "~=",
            abs(probe["duration_s"] - expect.duration_s) <= tolerance,
        )
    )
    video = measure_video(path, ffmpeg_bin, probe["duration_s"])
    checks.append(
        _check(
            "black_longest_s",
            video["black_longest_s"],
            MAX_BLACK_SEGMENT_S,
            "<",
            video["black_longest_s"] < MAX_BLACK_SEGMENT_S,
        )
    )
    checks.append(
        _check(
            "black_ratio",
            video["black_ratio"],
            MAX_BLACK_RATIO,
            "<",
            video["black_ratio"] < MAX_BLACK_RATIO,
        )
    )
    checks.append(
        _check(
            "freeze_longest_s",
            video["freeze_longest_s"],
            WARN_FREEZE_S,
            "<",
            video["freeze_longest_s"] < WARN_FREEZE_S,
            severity="warn",
        )
    )
    has_audio = probe.get("acodec") is not None
    if expect.require_audio:
        checks.append(_check("audio_stream", has_audio, True, "==", has_audio))
    if has_audio and expect.target_lufs is not None:
        loud = measure_loudness(path, ffmpeg_bin)
        lufs = loud["lufs_i"]
        peak = loud["true_peak_dbtp"]
        checks.append(
            _check(
                "lufs_i",
                lufs,
                f"{expect.target_lufs}±{LUFS_TOLERANCE}",
                "~=",
                lufs is not None and abs(lufs - expect.target_lufs) <= LUFS_TOLERANCE,
            )
        )
        checks.append(
            _check(
                "true_peak_dbtp",
                peak,
                MAX_TRUE_PEAK_DBTP,
                "<=",
                peak is not None and peak <= MAX_TRUE_PEAK_DBTP,
            )
        )
    return checks


def write_receipt(receipt: dict[str, Any], receipt_path: Path) -> Path:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(receipt_path)
    return receipt_path


def verify_receipt(receipt_path: Path) -> tuple[bool, list[str]]:
    """Re-check a receipt: its own hash, and that the artifact on disk still matches it."""
    problems: list[str] = []
    try:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"unreadable receipt: {exc}"]
    if receipt.get("schema") != RECEIPT_SCHEMA:
        problems.append("unknown receipt schema")
    if receipt.get("receipt_sha256") != _canonical_sha256(receipt):
        problems.append("receipt_sha256 mismatch (receipt was edited)")
    artifact = receipt.get("artifact") or {}
    artifact_path = Path(str(artifact.get("path", "")))
    if not artifact_path.is_file():
        problems.append("artifact missing")
    elif artifact.get("sha256") != sha256_file(artifact_path):
        problems.append("artifact sha256 mismatch (file changed after QA)")
    return not problems, problems
