"""Pytest bootstrap and shared session-scoped fixtures for PersianCraft Studio."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_SESSION_ADMIN_USERNAME = "studio_admin"
_SESSION_ADMIN_PASSWORD = "SessionStudioAdmin!2026"
_BT709_VF = (
    "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
    "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
)


def _render_synthetic_bt709_plate(dest: Path, *, lavfi_source: str) -> Path:
    """Render a compact silent Rec. 709 H.264 MP4 plate via offline FFmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        pytest.skip("ffmpeg required")
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        lavfi_source,
        "-vf",
        _BT709_VF,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-an",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    proc = subprocess.run(  # noqa: S603 - fixed local offline ffmpeg fixture
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Synthetic BT.709 plate render failed: {proc.stderr}"
    assert dest.is_file() and dest.stat().st_size > 0
    return dest


@pytest.fixture(scope="session")
def session_argon2_credentials() -> Mapping[str, str]:
    """Compute one Argon2id admin credential bundle per pytest session (lazy import)."""
    from persiancraft.core.security import hash_password

    return MappingProxyType(
        {
            "username": _SESSION_ADMIN_USERNAME,
            "password": _SESSION_ADMIN_PASSWORD,
            "password_hash": hash_password(_SESSION_ADMIN_PASSWORD),
        }
    )


@pytest.fixture(scope="session")
def session_synthetic_plate_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate one moving Rec. 709 BT.709 30fps H.264 synthetic MP4 plate per session."""
    plates_dir = tmp_path_factory.mktemp("session_plates")
    return _render_synthetic_bt709_plate(
        plates_dir / "synthetic_bt709_30fps.mp4",
        lavfi_source="testsrc2=size=320x568:rate=30:duration=1.0",
    )


@pytest.fixture(scope="session")
def session_synthetic_plate_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Generate two distinct color-coded BT.709 H.264 plates for concat/xfade/multi-beat tests."""
    plates_dir = tmp_path_factory.mktemp("session_plates")
    plate_a = _render_synthetic_bt709_plate(
        plates_dir / "plate_a_blue_bt709.mp4",
        lavfi_source="color=c=#1d4ed8:size=320x568:rate=30:duration=1.0",
    )
    plate_b = _render_synthetic_bt709_plate(
        plates_dir / "plate_b_crimson_bt709.mp4",
        lavfi_source="color=c=#b91c1c:size=320x568:rate=30:duration=1.0",
    )
    return (plate_a, plate_b)
