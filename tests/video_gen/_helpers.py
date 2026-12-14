"""Shared builders, synthetic media fixtures, and HTTP stream stubs for video_gen tests."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

from persiancraft.core.settings import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def valid_mp4_bytes() -> bytes:
    """Return a minimal valid ISO BMFF / MP4 ftyp header payload."""
    # 24-byte ftyp box: size=24, type=ftyp, major=isom, minor=0, compat=iso2, mp41
    return (24).to_bytes(4, "big") + b"ftypisom\x00\x00\x02\x00iso2mp41" + b"\x00" * 32


def valid_ebml_bytes(doc_type: bytes) -> bytes:
    """Return a minimal valid EBML header payload with the requested DocType."""
    # Element 0x4282 (DocType) + VINT size + payload
    dt_elem = b"\x42\x82" + bytes([0x80 | len(doc_type)]) + doc_type
    # EBML header magic + VINT size + dt_elem
    return b"\x1a\x45\xdf\xa3" + bytes([0x80 | len(dt_elem)]) + dt_elem + b"\x00" * 16


def isolated_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Build isolated test Settings rooted under tmp_path with video budget enabled."""
    base: dict[str, Any] = {
        "env": "test",
        "auth_disabled_in_tests": True,
        "data_dir": tmp_path / "data",
        "assets_dir": tmp_path / "assets",
        "backups_dir": tmp_path / "backups",
        "synthesis_kill_switch": False,
        "video_budget_enabled": True,
        "video_max_credits_per_job": 25000,
        "video_daily_credit_cap": 100000,
    }
    base.update(overrides)
    return Settings(**base)


class ChunkedStream(httpx.AsyncByteStream):
    """Deterministic async byte stream yielding pre-split chunks for download guard tests."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class SlowChunkStream(httpx.AsyncByteStream):
    """Async byte stream introducing a per-chunk delay for deadline and heartbeat-lease tests."""

    def __init__(self, chunks: list[bytes], delay_s: float) -> None:
        self._chunks = chunks
        self._delay_s = delay_s

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            await asyncio.sleep(self._delay_s)
            yield chunk


def gen_moving_mp4(out_path: Path, *, duration_s: float = 2.0, with_audio: bool = False) -> Path:
    """Generate a real moving testsrc2 MP4 clip using FFmpeg (non-frozen, decodable)."""
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=size=360x640:rate=30:duration={duration_s}",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}"])
        cmd.extend(["-c:a", "aac", "-b:a", "64k"])
    else:
        cmd.append("-an")
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(out_path)])
    proc = subprocess.run(  # noqa: S603
        cmd, capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    return out_path


def gen_frozen_mp4(out_path: Path, *, duration_s: float = 2.0) -> Path:
    """Generate a solid non-black static color MP4 clip (100% frozen)."""
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x336699:size=360x640:rate=30:duration={duration_s}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out_path),
    ]
    proc = subprocess.run(  # noqa: S603
        cmd, capture_output=True, text=True, check=False, timeout=30
    )
    assert proc.returncode == 0, proc.stderr
    return out_path
