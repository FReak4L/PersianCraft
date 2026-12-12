"""PersianCraft v2.1 Hardening Track P1B TDD tests:
- Opt-in unrestricted license settings & bria_min_free_ram_gib bounds
- CommercialMattingProvider & StillOnnxMattingWorker bria-rmbg-2.0 opt-in with RAM safety guard
- MmsOnnxQ8Aligner & PATCH /api/v1/plugins/{id} opt-in via unrestricted_licenses
- ProjectLinter R19_CONTINUITY_BIBLE & R20_SCENE_VARIETY_PACING (WARN severity)
- Zero-dep FFmpeg build_smart_pacing_filter bounds, filtergraph opt-in, & live FFmpeg execution
"""

from __future__ import annotations

import math
import shutil
import struct
import subprocess
import wave
import zlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from persiancraft.api.app import create_app
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.aligner.adapters import MmsOnnxQ8Aligner
from persiancraft.providers.audio.master import (
    FfmpegTwoPassAudioMaster,
    build_smart_pacing_filter,
)
from persiancraft.providers.media.matting import (
    ALLOWED_MATTING_MODELS,
    BLOCKED_MATTING_MODELS,
    CommercialMattingProvider,
)
from persiancraft.workers.onnx_matting import (
    MattingValidationError,
    StillOnnxMattingWorker,
    compute_matting_cache_key,
)


def _make_png_bytes(
    width: int, height: int, *, rgba: tuple[int, int, int, int] = (20, 40, 80, 255)
) -> bytes:
    """Create a valid minimal RGBA PNG using stdlib zlib (zero external deps)."""
    r, g, b, a = rgba
    raw = (b"\x00" + bytes([r, g, b, a]) * width) * height

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )


def _make_test_settings(tmp_path: Path, *, unrestricted_licenses: bool = False) -> Settings:
    repo_root = Path(__file__).resolve().parents[1]
    return Settings(
        env="test",
        auth_disabled_in_tests=True,
        base_dir=repo_root,
        config_dir=repo_root / "config",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        unrestricted_licenses=unrestricted_licenses,
    )


def _make_project(
    beats: list[BeatSpec],
    *,
    aspect_ratio: str = "9:16",
    format_profile: str = "shorts",
    extensions: dict[str, Any] | None = None,
) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_v21_test",
            title="تست پیوستگی و ریتم",
            lang="fa",
            aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
            format_profile=format_profile,  # type: ignore[arg-type]
        ),
        beats=beats,
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="custom_fa_clone_01",
            model_id="eleven_v4_turbo",
        ),
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            studio_disclosure_confirmed=True,
        ),
        extensions=extensions or {},
    )


# ---------------------------------------------------------------------------
# 1. Opt-In Unrestricted-License Settings & bria_min_free_ram_gib Bounds
# ---------------------------------------------------------------------------


def test_settings_unrestricted_licenses_default_env_and_bria_ram_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PERSIANCRAFT_UNRESTRICTED_LICENSES", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_BRIA_MIN_FREE_RAM_GIB", raising=False)

    default_settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert default_settings.unrestricted_licenses is False
    assert default_settings.bria_min_free_ram_gib == pytest.approx(3.5)

    monkeypatch.setenv("PERSIANCRAFT_UNRESTRICTED_LICENSES", "true")
    monkeypatch.setenv("PERSIANCRAFT_BRIA_MIN_FREE_RAM_GIB", "4.25")
    env_settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert env_settings.unrestricted_licenses is True
    assert env_settings.bria_min_free_ram_gib == pytest.approx(4.25)

    assert Settings(_env_file=None, bria_min_free_ram_gib=1.0).bria_min_free_ram_gib == 1.0  # type: ignore[call-arg]
    assert Settings(_env_file=None, bria_min_free_ram_gib=64.0).bria_min_free_ram_gib == 64.0  # type: ignore[call-arg]

    for invalid_ram in (0.99, 0.0, -2.0, 64.01, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, bria_min_free_ram_gib=invalid_ram)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# 2. bria-rmbg-2.0 Opt-In & RAM Safety Guard (Provider + StillOnnxMattingWorker)
# ---------------------------------------------------------------------------


def test_bria_rmbg_blocked_by_default_ram_guarded_and_unlocked_when_opted_in(
    tmp_path: Path,
) -> None:
    provider = CommercialMattingProvider()
    assert set(ALLOWED_MATTING_MODELS) == {"modnet", "birefnet-general-lite"}
    assert "bria-rmbg-2.0" in BLOCKED_MATTING_MODELS

    # Blocked by default on both profiles
    for profile in ("4gb_safe", "6gb_studio"):
        with pytest.raises(ValueError, match="blocked"):
            provider.select_model(profile, requested_model="bria-rmbg-2.0")

    # Unrestricted=True on 4gb_safe without sufficient RAM -> fail closed
    with pytest.raises(ValueError, match="ram_insufficient_for_bria"):
        provider.select_model(
            "4gb_safe",
            requested_model="bria-rmbg-2.0",
            allow_unrestricted_licenses=True,
        )

    # Unrestricted=True on 6gb_studio with low probed available_ram_gib -> fail closed
    with pytest.raises(ValueError, match="ram_insufficient_for_bria"):
        provider.select_model(
            "6gb_studio",
            requested_model="bria-rmbg-2.0",
            allow_unrestricted_licenses=True,
            available_ram_gib=2.8,
            bria_min_free_ram_gib=3.5,
        )

    # Unrestricted=True on 6gb_studio (or sufficient available_ram_gib >= 3.5) -> unlocked
    unlocked_6gb = provider.select_model(
        "6gb_studio",
        requested_model="bria-rmbg-2.0",
        allow_unrestricted_licenses=True,
    )
    assert unlocked_6gb["model_id"] == "bria-rmbg-2.0"
    assert unlocked_6gb["license_tier"] == "non_commercial_opt_in"
    assert unlocked_6gb["commercial_safe"] is False
    assert unlocked_6gb["onnx_cpu_mem_arena"] is False

    unlocked_ram = provider.select_model(
        "4gb_safe",
        requested_model="bria-rmbg-2.0",
        allow_unrestricted_licenses=True,
        available_ram_gib=4.0,
        bria_min_free_ram_gib=3.5,
    )
    assert unlocked_ram["model_id"] == "bria-rmbg-2.0"
    assert unlocked_ram["license_tier"] == "non_commercial_opt_in"

    # Unknown BRIA variants stay blocked even with allow_unrestricted_licenses=True
    with pytest.raises(ValueError, match="blocked"):
        provider.select_model(
            "6gb_studio",
            requested_model="BRIA-RMBG-1.4",
            allow_unrestricted_licenses=True,
        )

    # validate_asset forwards allow_unrestricted_licenses cleanly
    assert (
        provider.validate_asset(
            "cutouts/hero.png",
            {"runtime_profile": "6gb_studio", "model": "bria-rmbg-2.0"},
        )["valid"]
        is False
    )
    valid_opt_in = provider.validate_asset(
        "cutouts/hero.png",
        {"runtime_profile": "6gb_studio", "model": "bria-rmbg-2.0", "available_ram_gib": 4.2},
        allow_unrestricted_licenses=True,
    )
    assert valid_opt_in["valid"] is True
    assert valid_opt_in["selected_model"]["license_tier"] == "non_commercial_opt_in"

    # StillOnnxMattingWorker forwarding + cache key + 0o600 CAS + enable_cpu_mem_arena=False
    src_img = tmp_path / "portrait.png"
    src_bytes = _make_png_bytes(32, 32)
    src_img.write_bytes(src_bytes)
    out_png = _make_png_bytes(32, 32, rgba=(15, 25, 35, 200))
    seen: list[dict[str, Any]] = []

    def _fake_infer(_raw: bytes, info: dict[str, Any]) -> bytes:
        seen.append(dict(info))
        return out_png

    # Cache key allows safe dotted version in bria-rmbg-2.0 while rejecting traversal
    bria_key = compute_matting_cache_key(src_bytes, "bria-rmbg-2.0")
    assert bria_key.startswith("matting_bria-rmbg-2.0_")
    for bad_id in ("../evil", "a..b", ".hidden", "trail."):
        with pytest.raises(MattingValidationError):
            compute_matting_cache_key(src_bytes, bad_id)

    worker_6gb = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cas",
        runtime_profile="6gb_studio",
        inference_fn=_fake_infer,
    )
    # Default blocked in worker
    with pytest.raises(MattingValidationError, match="blocked"):
        worker_6gb.matte_still(src_img, requested_model="bria-rmbg-2.0")

    # Blocked on 4gb_safe worker even with allow_unrestricted_licenses=True (insufficient RAM)
    worker_4gb = StillOnnxMattingWorker(
        cache_dir=tmp_path / "cas_4gb",
        runtime_profile="4gb_safe",
        inference_fn=_fake_infer,
        allow_unrestricted_licenses=True,
    )
    with pytest.raises(MattingValidationError, match="ram_insufficient_for_bria"):
        worker_4gb.matte_still(src_img, requested_model="bria-rmbg-2.0")

    # Unlocked via per-call allow_unrestricted_licenses=True on 6gb_studio
    res = worker_6gb.matte_still(
        src_img,
        requested_model="bria-rmbg-2.0",
        allow_unrestricted_licenses=True,
    )
    assert res["ok"] is True
    assert res["model_id"] == "bria-rmbg-2.0"
    assert res["license_tier"] == "non_commercial_opt_in"
    assert res["onnx_cpu_mem_arena"] is False
    assert seen[-1]["onnx_cpu_mem_arena"] is False
    cutout_path = Path(res["cutout_path"])
    assert (cutout_path.stat().st_mode & 0o777) == 0o600


# ---------------------------------------------------------------------------
# 3. mms_q8_onnx Aligner & Non-Commercial Plugin Route Opt-In
# ---------------------------------------------------------------------------


def test_mms_aligner_and_plugin_route_opt_in_via_unrestricted_licenses(tmp_path: Path) -> None:
    mms = MmsOnnxQ8Aligner()
    # Blocked by default
    with pytest.raises(PermissionError, match="CC-BY-NC-4.0"):
        mms.align(tmp_path / "sample.wav", "سلام دنیا")

    # Unlocked via allow_unrestricted_licenses=True
    tl_kw = mms.align(tmp_path / "sample.wav", "سلام دنیا", allow_unrestricted_licenses=True)
    assert tl_kw.source_aligner == "mms_q8_onnx"
    assert len(tl_kw.words) == 2

    # Unlocked via constructor bridged from Settings.unrestricted_licenses
    settings_on = _make_test_settings(tmp_path / "s_on", unrestricted_licenses=True)
    mms_unlocked = MmsOnnxQ8Aligner(allow_unrestricted_licenses=settings_on.unrestricted_licenses)
    tl_ctor = mms_unlocked.align(tmp_path / "sample.wav", "سلام دنیا")
    assert tl_ctor.source_aligner == "mms_q8_onnx"

    # API route blocked when both allow_non_commercial and unrestricted_licenses are False
    app_default = create_app(_make_test_settings(tmp_path / "api_off", unrestricted_licenses=False))
    with TestClient(app_default) as client_off:
        r_blocked = client_off.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": True})
        assert r_blocked.status_code == 403

    # API route unlocked when settings.unrestricted_licenses=True (without allow_non_commercial)
    app_unrestricted = create_app(
        _make_test_settings(tmp_path / "api_on", unrestricted_licenses=True)
    )
    with TestClient(app_unrestricted) as client_on:
        r_ok = client_on.patch("/api/v1/plugins/mms_q8_onnx", json={"enabled": True})
        assert r_ok.status_code == 200
        assert r_ok.json()["plugin"]["enabled"] is True
        assert r_ok.json()["plugin"]["config"]["commercial_safe"] is False


# ---------------------------------------------------------------------------
# 4. Linter R19_CONTINUITY_BIBLE & R20_SCENE_VARIETY_PACING
# ---------------------------------------------------------------------------


def test_linter_r19_continuity_bible_missing_assets_and_comic_speaker_drift() -> None:
    spec_bad = _make_project(
        beats=[
            BeatSpec(
                id="scene_cutout",
                index=0,
                is_hook=True,
                display_text="شروع داستان",
                tts_text="شروع داستان",
                target_duration_ms=2500,
                scene_type="depth_cutout",
                scene_props={"image_asset_id": "missing_portrait.png"},
            ),
            BeatSpec(
                id="scene_product",
                index=1,
                display_text="معرفی محصول",
                tts_text="معرفی محصول",
                target_duration_ms=2500,
                scene_type="product_showcase",
                scene_props={"media_asset_id": "   "},
            ),
            BeatSpec(
                id="scene_comic_1",
                index=2,
                display_text="صحنه اول کمیک",
                tts_text="صحنه اول کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={"image_asset_id": "panel_ok.png", "speaker": "علی"},
            ),
            BeatSpec(
                id="scene_comic_2",
                index=3,
                display_text="صحنه دوم کمیک",
                tts_text="صحنه دوم کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={
                    "asset_id": "panel_ok.png",
                    "panels": [
                        {"speaker": "علي", "caption": "سلام"},
                        {"speaker": "   ", "caption": "خداحافظ"},
                    ],
                },
            ),
            BeatSpec(
                id="scene_comic_3",
                index=4,
                display_text="صحنه سوم کمیک",
                tts_text="صحنه سوم کمیک",
                target_duration_ms=2500,
                scene_type="comic_drama",
                scene_props={"speaker": " مریم "},
            ),
            BeatSpec(
                id="scene_broll",
                index=5,
                display_text="نمایش ویدیو پشت زمینه",
                tts_text="نمایش ویدیو پشت زمینه",
                target_duration_ms=2500,
                scene_type="broll_caption",
                scene_props={"asset_id": "undeclared_broll.png"},
            ),
        ],
        extensions={"assets": ["panel_ok.png"]},
    )

    report = ProjectLinter().lint(spec_bad)
    assert report.passed is True  # WARNING-only, never blocks valid spec as ERROR
    r19 = [i for i in report.issues if i.rule_id == "R19_CONTINUITY_BIBLE"]
    assert all(i.severity == "WARN" for i in r19)
    assert len(r19) >= 5
    combined_msgs = "\n".join(f"{i.beat_id}:{i.message}" for i in r19)
    assert "scene_cutout" in combined_msgs
    assert "missing_portrait.png" in combined_msgs
    assert "scene_product" in combined_msgs
    assert "scene_comic_1" in combined_msgs
    assert "scene_comic_2" in combined_msgs
    assert "scene_comic_3" in combined_msgs
    assert "scene_broll" in combined_msgs
    assert "undeclared_broll.png" in combined_msgs


def test_linter_r20_scene_variety_pacing_and_clean_varied_project_has_zero_r19_r20() -> None:
    # Monotonous: 4 scenes all using blueprint_puppet
    monotonous_beats = [
        BeatSpec(
            id=f"mono_{idx}",
            index=idx,
            is_hook=(idx == 0),
            display_text="متن کوتاه تستی",
            tts_text="متن کوتاه تستی",
            target_duration_ms=2500,
            scene_type="blueprint_puppet",
        )
        for idx in range(4)
    ]
    mono_report = ProjectLinter().lint(_make_project(monotonous_beats))
    r20_mono = [i for i in mono_report.issues if i.rule_id == "R20_SCENE_VARIETY_PACING"]
    assert len(r20_mono) == 1
    assert r20_mono[0].severity == "WARN"
    assert "blueprint_puppet" in r20_mono[0].message

    # Over-long single scene (> 12.0s) in 9:16 vertical short
    long_scene_spec = _make_project(
        beats=[
            BeatSpec(
                id="hook_ok",
                index=0,
                is_hook=True,
                display_text="شروع سریع",
                tts_text="شروع سریع",
                target_duration_ms=2000,
                scene_type="kinetic_typo",
            ),
            BeatSpec(
                id="scene_stagnant",
                index=1,
                display_text="صحنه خیلی طولانی",
                tts_text="صحنه خیلی طولانی",
                target_duration_ms=13_500,
                scene_type="photo_kenburns",
            ),
        ],
        aspect_ratio="9:16",
        format_profile="shorts",
    )
    long_report = ProjectLinter().lint(long_scene_spec)
    r20_long = [i for i in long_report.issues if i.rule_id == "R20_SCENE_VARIETY_PACING"]
    assert len(r20_long) == 1
    assert r20_long[0].severity == "WARN"
    assert r20_long[0].beat_id == "scene_stagnant"

    # Clean varied project with declared assets & consistent comic speakers -> ZERO R19 / R20!
    clean_varied_spec = _make_project(
        beats=[
            BeatSpec(
                id="v1",
                index=0,
                is_hook=True,
                display_text="تیتر کوتاه شروع",
                tts_text="تیتر کوتاه شروع",
                target_duration_ms=2500,
                scene_type="kinetic_typo",
            ),
            BeatSpec(
                id="v2",
                index=1,
                display_text="معرفی شخصیت",
                tts_text="معرفی شخصیت",
                target_duration_ms=3000,
                scene_type="depth_cutout",
                scene_props={"image_asset_id": "hero_cutout.png"},
            ),
            BeatSpec(
                id="v3",
                index=2,
                display_text="گفتگوی اول",
                tts_text="گفتگوی اول",
                target_duration_ms=3000,
                scene_type="comic_drama",
                scene_props={"image_asset_id": "panel_1.png", "speaker": "علی"},
            ),
            BeatSpec(
                id="v4",
                index=3,
                display_text="گفتگوی دوم",
                tts_text="گفتگوی دوم",
                target_duration_ms=3000,
                scene_type="comic_drama",
                scene_props={"image_asset_id": "panel_2.png", "speaker": "علی"},
            ),
        ],
        extensions={"assets": ["hero_cutout.png", "panel_1.png", "panel_2.png"]},
    )
    clean_report = ProjectLinter().lint(clean_varied_spec)
    assert clean_report.passed is True
    assert not any(
        i.rule_id in {"R19_CONTINUITY_BIBLE", "R20_SCENE_VARIETY_PACING"}
        for i in clean_report.issues
    )


# ---------------------------------------------------------------------------
# 5. Zero-Dep FFmpeg Smart Pacing Filter (Bounds, Opt-In Chain, Live FFmpeg)
# ---------------------------------------------------------------------------


def test_build_smart_pacing_filter_bounds_opt_in_chain_and_live_ffmpeg(tmp_path: Path) -> None:
    default_flt = build_smart_pacing_filter()
    assert default_flt.startswith("silenceremove=")
    assert "stop_periods=-1" in default_flt
    assert "stop_duration=0.450" in default_flt
    assert "stop_threshold=-42.0dB" in default_flt
    assert "stop_silence=0.120" in default_flt
    assert "detection=rms" in default_flt
    assert "window=0.02" in default_flt

    # Deterministic bounds validation
    with pytest.raises(ValueError):
        build_smart_pacing_filter(max_silence_ms=149)
    with pytest.raises(ValueError):
        build_smart_pacing_filter(max_silence_ms=3001)
    with pytest.raises(ValueError):
        build_smart_pacing_filter(silence_threshold_db=-65.1)
    with pytest.raises(ValueError):
        build_smart_pacing_filter(silence_threshold_db=-19.9)
    with pytest.raises(ValueError):
        build_smart_pacing_filter(silence_threshold_db=float("nan"))
    with pytest.raises(ValueError):
        build_smart_pacing_filter(leave_silence_ms=39)
    with pytest.raises(ValueError):
        build_smart_pacing_filter(max_silence_ms=300, leave_silence_ms=300)
    with pytest.raises(ValueError):
        build_smart_pacing_filter(max_silence_ms=True)  # type: ignore[arg-type]

    # Opt-in integration on FfmpegTwoPassAudioMaster (default=False leaves graph unchanged)
    master = FfmpegTwoPassAudioMaster()
    spec = _make_project(
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="تست صدا",
                tts_text="تست صدا",
                target_duration_ms=2500,
            )
        ]
    )
    default_stages = master.build_master_filtergraph(spec)
    assert not any("silenceremove=" in s for s in default_stages)

    paced_stages = master.build_master_filtergraph(spec, smart_pacing=True)
    assert any("silenceremove=stop_periods=-1" in s for s in paced_stages)

    # Real live FFmpeg execution on synthetic WAV with 1.2s dead-air gap
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg binary not available in CI runner")

    src_wav = tmp_path / "synthetic_gap.wav"
    dst_wav = tmp_path / "synthetic_paced.wav"
    sr = 48000

    def _tone(sec: float, freq: float) -> list[int]:
        return [
            int(0.35 * 32767 * math.sin(2.0 * math.pi * freq * i / sr))
            for i in range(int(sr * sec))
        ]

    samples = _tone(0.5, 440.0) + ([0] * int(sr * 1.2)) + _tone(0.5, 550.0)
    with wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    proc = subprocess.run(  # noqa: S603
        [ffmpeg_bin, "-y", "-v", "error", "-i", str(src_wav), "-af", default_flt, str(dst_wav)],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"FFmpeg silenceremove failed: {proc.stderr}"
    assert proc.stderr.strip() == ""
    assert dst_wav.is_file()

    with wave.open(str(src_wav), "rb") as w_in, wave.open(str(dst_wav), "rb") as w_out:
        in_dur_s = w_in.getnframes() / w_in.getframerate()
        out_dur_s = w_out.getnframes() / w_out.getframerate()

    assert in_dur_s == pytest.approx(2.2, abs=0.01)
    assert out_dur_s < in_dur_s - 0.45
    assert out_dur_s >= 1.1  # Speech tones preserved, never clipped away
