"""Real FFmpeg Golden Media QA tests: SSIM, blackdetect, freezedetect, and EBU R128."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from persiancraft.core.domain import AudioConfigSpec, BeatSpec, ProjectMeta, ProjectSpecV1
from persiancraft.providers.audio.master import (
    FfmpegTwoPassAudioMaster,
    parse_loudnorm_pass1_json,
)

FFMPEG_BIN = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG_BIN is None, reason="ffmpeg binary not available")

_SSIM_ALL_RE = re.compile(r"\bAll:([0-9]+(?:\.[0-9]+)?)")
_BLACK_START_RE = re.compile(r"\bblack_start:([0-9]+(?:\.[0-9]+)?)")
_FREEZE_START_RE = re.compile(r"\bfreeze_start:\s*([0-9]+(?:\.[0-9]+)?)")
_EBUR128_I_RE = re.compile(r"^\s*I:\s*([-+]?[0-9]+(?:\.[0-9]+)?)\s*LUFS\b", re.MULTILINE)
_EBUR128_PEAK_RE = re.compile(r"^\s*Peak:\s*([-+]?[0-9]+(?:\.[0-9]+)?)\s*dBFS\b", re.MULTILINE)


def _run_ffmpeg(args: list[str], *, timeout: int = 45) -> subprocess.CompletedProcess[str]:
    assert FFMPEG_BIN is not None
    cmd = [FFMPEG_BIN, *args[1:]] if args and args[0] == "ffmpeg" else [FFMPEG_BIN, *args]
    proc = subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"FFmpeg failed ({proc.returncode}):\n{proc.stderr}"
    return proc


def _parse_ssim_all(stderr_text: str) -> float:
    matches = _SSIM_ALL_RE.findall(stderr_text)
    assert matches, f"No SSIM All score found in FFmpeg output:\n{stderr_text}"
    return float(matches[-1])


def _parse_blackdetect_starts(stderr_text: str) -> list[float]:
    return [float(val) for val in _BLACK_START_RE.findall(stderr_text)]


def _parse_freezedetect_starts(stderr_text: str) -> list[float]:
    return [float(val) for val in _FREEZE_START_RE.findall(stderr_text)]


def _parse_ebur128_summary(stderr_text: str) -> tuple[float, float]:
    summary_idx = stderr_text.rfind("Summary:")
    assert summary_idx != -1, f"Missing EBU R128 Summary block:\n{stderr_text}"
    summary = stderr_text[summary_idx:]
    i_match = _EBUR128_I_RE.search(summary)
    peak_match = _EBUR128_PEAK_RE.search(summary)
    assert i_match is not None, f"Missing EBU R128 Integrated Loudness I:\n{summary}"
    assert peak_match is not None, f"Missing EBU R128 True Peak:\n{summary}"
    return float(i_match.group(1)), float(peak_match.group(1))


def _make_audio_spec() -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(
            id="golden_media_qa",
            title="Golden Media QA",
            lang="fa",
        ),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="تست طلایی کیفیت",
                tts_text="تست طلایی کیفیت",
                target_duration_ms=2000,
            )
        ],
        audio_config=AudioConfigSpec(target_lufs=-14.0, post_atempo=1.0),
    )


def _dynamic_vertical_filtergraph() -> str:
    # 1080x1920 non-black slate (#0f172a) with a moving cyan bar and moving gold box.
    return (
        "color=c=#0f172a:s=1080x1920:r=30:d=2[bg];"
        "color=c=#38bdf8:s=260x260:r=30:d=2[box];"
        "color=c=#facc15:s=180x80:r=30:d=2[bar];"
        "[bg][box]overlay=x='80+320*t':y=640:shortest=1[tmp];"
        "[tmp][bar]overlay=x='760-280*t':y=1080:shortest=1,"
        "drawbox=x=50:y=380:w=840:h=1040:color=#22c55e@0.45:t=6[v]"
    )


def test_golden_stage_ssim_black_freeze_and_ebur128(tmp_path: Path) -> None:
    """Verify SSIM >= 0.98, zero black/freeze frames, and EBU R128 -14 LUFS mastering."""
    raw_sine = tmp_path / "raw_sine.wav"
    mastered_audio = tmp_path / "mastered.m4a"
    reference_mp4 = tmp_path / "reference.mp4"
    golden_mp4 = tmp_path / "golden.mp4"
    reference_png = tmp_path / "reference_frame.png"
    golden_png = tmp_path / "golden_frame.png"

    # 1. Generate deterministic 2s 48kHz stereo 440Hz sine wave at -20dB
    _run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-af",
            "volume=-20dB,aformat=channel_layouts=stereo",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(raw_sine),
        ]
    )

    # 2. Master via FfmpegTwoPassAudioMaster (Pass 1 analysis -> Pass 2 linear loudnorm)
    master = FfmpegTwoPassAudioMaster()
    spec = _make_audio_spec()
    pass1_args = master.build_pass1_analysis_args(raw_sine, spec)
    pass1_proc = _run_ffmpeg(pass1_args)
    measured = parse_loudnorm_pass1_json(pass1_proc.stderr)

    pass2_args = master.build_master_ffmpeg_args(
        raw_sine,
        mastered_audio,
        spec,
        measured_loudnorm=measured,
    )
    _run_ffmpeg(pass2_args)
    assert mastered_audio.is_file() and mastered_audio.stat().st_size > 0

    # 3. Generate deterministic 2s 1080x1920 vertical reference MP4 + PNG frame
    v_graph = _dynamic_vertical_filtergraph()
    _run_ffmpeg(
        [
            "-y",
            "-filter_complex",
            v_graph,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "10",
            "-pix_fmt",
            "yuv420p",
            str(reference_mp4),
        ]
    )
    _run_ffmpeg(
        ["-y", "-ss", "0.5", "-i", str(reference_mp4), "-frames:v", "1", str(reference_png)]
    )

    # 4. Mux rendered vertical MP4 (CRF 18) with mastered two-pass audio
    _run_ffmpeg(
        [
            "-y",
            "-filter_complex",
            v_graph,
            "-i",
            str(mastered_audio),
            "-map",
            "[v]",
            "-map",
            "0:a",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-shortest",
            str(golden_mp4),
        ]
    )
    _run_ffmpeg(["-y", "-ss", "0.5", "-i", str(golden_mp4), "-frames:v", "1", str(golden_png)])

    # 5. SSIM video & frame fidelity check (All >= 0.98)
    ssim_video = _run_ffmpeg(
        ["-i", str(golden_mp4), "-i", str(reference_mp4), "-lavfi", "ssim", "-f", "null", "-"]
    )
    assert _parse_ssim_all(ssim_video.stderr) >= 0.98

    ssim_frame = _run_ffmpeg(
        ["-i", str(golden_png), "-i", str(reference_png), "-lavfi", "ssim", "-f", "null", "-"]
    )
    assert _parse_ssim_all(ssim_frame.stderr) >= 0.98

    # 6. Black-frame detection (0 detections on slate + dynamic boxes)
    black_proc = _run_ffmpeg(
        ["-i", str(golden_mp4), "-vf", "blackdetect=d=0.1:pix_th=0.10", "-an", "-f", "null", "-"]
    )
    assert _parse_blackdetect_starts(black_proc.stderr) == []

    # 7. Freeze-frame detection (0 detections on dynamic motion video)
    freeze_proc = _run_ffmpeg(
        ["-i", str(golden_mp4), "-vf", "freezedetect=n=-60dB:d=0.5", "-an", "-f", "null", "-"]
    )
    assert _parse_freezedetect_starts(freeze_proc.stderr) == []

    # 8. EBU R128 loudness & True Peak verification (-15.0..-13.0 LUFS, <= -0.5 dBTP)
    r128_proc = _run_ffmpeg(
        ["-i", str(golden_mp4), "-af", "ebur128=peak=true", "-vn", "-f", "null", "-"]
    )
    integrated_lufs, true_peak_dbtp = _parse_ebur128_summary(r128_proc.stderr)
    assert -15.0 <= integrated_lufs <= -13.0, f"Integrated loudness out of band: {integrated_lufs}"
    assert true_peak_dbtp <= -0.5, f"True peak exceeded -0.5 dBTP: {true_peak_dbtp}"


def test_negative_blackdetect_and_freezedetect_trigger(tmp_path: Path) -> None:
    """Prove blackdetect and freezedetect genuinely catch black and frozen videos."""
    black_mp4 = tmp_path / "pure_black.mp4"
    frozen_mp4 = tmp_path / "static_frozen.mp4"

    _run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x568:r=30:d=1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(black_mp4),
        ]
    )
    black_proc = _run_ffmpeg(
        ["-i", str(black_mp4), "-vf", "blackdetect=d=0.1:pix_th=0.10", "-an", "-f", "null", "-"]
    )
    assert len(_parse_blackdetect_starts(black_proc.stderr)) >= 1

    _run_ffmpeg(
        [
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#0f172a:s=320x568:r=30:d=1.5",
            "-vf",
            "drawbox=x=40:y=120:w=120:h=120:color=#38bdf8@1.0:t=fill",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(frozen_mp4),
        ]
    )
    freeze_proc = _run_ffmpeg(
        ["-i", str(frozen_mp4), "-vf", "freezedetect=n=-60dB:d=0.5", "-an", "-f", "null", "-"]
    )
    assert len(_parse_freezedetect_starts(freeze_proc.stderr)) >= 1
