"""Tests for Phase 2 C2b: Offline Foley Synth, 48-SFX Manifest, Mastering Profiles & Playbook."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tracemalloc
import wave
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    ProjectMeta,
    ProjectSpecV1,
    SfxCue,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.pipeline import runner as runner_mod
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    _master_live_audio_for_render,
)
from persiancraft.providers.audio import foley_synth as foley_mod
from persiancraft.providers.audio import master as master_mod
from persiancraft.providers.audio import sfx_bus as sfx_bus_mod
from persiancraft.providers.audio.foley_synth import (
    FOLEY_CHANNELS,
    FOLEY_SAMPLE_RATE_HZ,
    SUPPORTED_SYNTH_KINDS,
    _finite_clamp_js,
    compute_footfall_plants_ms,
    get_sfx_manifest_entry,
    load_sfx_manifest,
    synthesize_foley_wav,
)
from persiancraft.providers.audio.master import (
    MASTERING_PROFILES,
    FfmpegTwoPassAudioMaster,
    _resolve_true_peak_dbtp,
    build_spectral_carve_eq_filter,
    merge_narration_duck_windows,
    resolve_mastering_profile,
)
from persiancraft.providers.audio.sfx_bus import (
    _read_wav_mono_pcm16,
    align_and_mix_sfx_bus,
    detect_drum_onsets_pcm16,
    mix_sfx_bus,
)
from persiancraft.providers.audio.sfx_vault import validate_audio_asset_id

REPO_ROOT = Path(__file__).resolve().parents[1]
SFX_MANIFEST_PATH = REPO_ROOT / "config" / "sfx_manifest.json"
SHORTS_PLAYBOOK_PATH = REPO_ROOT / "config" / "shorts_playbook.json"
FFMPEG_BIN = shutil.which("ffmpeg")
NODE_BIN = shutil.which("node")


def _make_spec(
    *,
    beats: list[BeatSpec] | None = None,
    audio_config: AudioConfigSpec | None = None,
    extensions: dict[str, Any] | None = None,
) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(id="c2b_audio_test", title="تست صدا و فولی آفلاین", lang="fa"),
        beats=beats
        or [
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=2000,
            )
        ],
        audio_config=audio_config or AudioConfigSpec(),
        extensions=extensions or {},
    )


def _write_pcm16_wav(
    path: Path,
    samples_mono: list[float],
    *,
    sr: int = 48000,
    channels: int = 1,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ints: list[int] = []
    for s in samples_mono:
        q = max(-32767, min(32767, int(round(s * 32767.0))))
        if channels == 2:
            ints.extend((q, q))
        else:
            ints.append(q)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))
    return path


def _read_f32_wav_peak_ms(wav_path: Path) -> tuple[int, float, int]:
    """Read float32 stereo WAV -> (sample_rate, max_abs, peak_offset_ms)."""
    data = wav_path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    fmt_tag, channels, sr, _br, _ba, bits = struct.unpack("<HHIIHH", data[20:36])
    assert fmt_tag == 3 and channels == 2 and bits == 32
    data_size = struct.unpack("<I", data[40:44])[0]
    raw = data[44 : 44 + data_size]
    n_frames = len(raw) // 8
    max_abs = 0.0
    peak_idx = 0
    for idx, (lv, rv) in enumerate(struct.iter_unpack("<ff", raw)):
        mag = max(abs(lv), abs(rv))
        if mag > max_abs:
            max_abs = mag
            peak_idx = idx
    peak_ms = int(round((peak_idx * 1000.0) / float(sr)))
    return sr, max_abs, peak_ms if n_frames > 0 else 0


# ---------------------------------------------------------------------------
# 1. config/sfx_manifest.json (4th Drop-In Registry — 48 SFX across 7 categories)
# ---------------------------------------------------------------------------


def test_sfx_manifest_schema_48_items_7_categories_and_isolation() -> None:
    assert SFX_MANIFEST_PATH.is_file()
    manifest = load_sfx_manifest()

    assert manifest["schema_version"] == "1.0"
    assert manifest["pack_kind"] == "sfx_foley"
    assert manifest["policy"] == {
        "offline_deterministic": True,
        "zero_cloud_credits": True,
        "sample_rate_hz": 48000,
        "channels": 2,
    }

    categories = manifest["categories"]
    assert len(categories) == 7
    assert categories == [
        "transitions",
        "ui_pops",
        "footsteps",
        "impacts",
        "finance_chimes",
        "tech_glitches",
        "paper_desk",
    ]

    items = manifest["items"]
    assert len(items) == 48

    expected_counts = {
        "transitions": 8,
        "ui_pops": 8,
        "footsteps": 6,
        "impacts": 7,
        "finance_chimes": 7,
        "tech_glitches": 6,
        "paper_desk": 6,
    }
    counts: dict[str, int] = {cat: 0 for cat in categories}
    seen_ids: set[str] = set()
    seen_synths: set[str] = set()

    for item in items:
        sfx_id = item["id"]
        assert sfx_id not in seen_ids, f"Duplicate SFX id: {sfx_id}"
        seen_ids.add(sfx_id)
        assert sfx_id == sfx_id.lower()
        assert validate_audio_asset_id(sfx_id) == sfx_id

        cat = item["category"]
        assert cat in counts
        counts[cat] += 1

        synth_kind = item["synth_kind"]
        assert synth_kind in SUPPORTED_SYNTH_KINDS
        seen_synths.add(synth_kind)

        dur_ms = item["duration_ms"]
        peak_ms = item["transient_peak_offset_ms"]
        assert isinstance(dur_ms, int) and 60 <= dur_ms <= 1400
        assert isinstance(peak_ms, int) and 0 <= peak_ms < dur_ms
        assert isinstance(item["default_gain_db"], (int, float))
        assert -24.0 <= float(item["default_gain_db"]) <= 0.0

        params = item["params"]
        assert isinstance(params, dict) and len(params) >= 4
        for p_key, p_val in params.items():
            assert isinstance(p_key, str) and p_key
            assert isinstance(p_val, (int, float)) and not isinstance(p_val, bool)
            assert math.isfinite(float(p_val))

        tags = item["tags"]
        assert isinstance(tags, list) and len(tags) >= 2
        assert all(isinstance(t, str) and t.strip() for t in tags)

    assert counts == expected_counts
    assert seen_synths == set(SUPPORTED_SYNTH_KINDS)

    # Cache isolation: mutating returned manifest/entry never corrupts subsequent calls.
    manifest["items"][0]["id"] = "corrupted_id"
    fresh = get_sfx_manifest_entry("whoosh_fast")
    assert fresh is not None and fresh["id"] == "whoosh_fast"
    assert get_sfx_manifest_entry("does_not_exist") is None
    assert get_sfx_manifest_entry("../escape") is None
    assert get_sfx_manifest_entry("   ") is None


# ---------------------------------------------------------------------------
# 2. foley_synth.py: 7 Synthesizers, Peak Alignment <=15ms, Determinism & Footfalls
# ---------------------------------------------------------------------------


def test_foley_synth_all_48_items_valid_wav_and_peak_within_15ms(tmp_path: Path) -> None:
    manifest = load_sfx_manifest()
    for item in manifest["items"]:
        sfx_id = item["id"]
        out_wav = tmp_path / f"{sfx_id}.wav"
        meta = synthesize_foley_wav(sfx_id, out_wav, seed=42)

        assert Path(meta["path"]) == out_wav.resolve()
        assert meta["sfx_id"] == sfx_id
        assert meta["sample_rate"] == FOLEY_SAMPLE_RATE_HZ == 48000
        assert meta["channels"] == FOLEY_CHANNELS == 2
        assert meta["duration_ms"] == item["duration_ms"]
        assert meta["transient_peak_offset_ms"] == item["transient_peak_offset_ms"]
        assert abs(meta["measured_peak_offset_ms"] - meta["transient_peak_offset_ms"]) <= 15, (
            f"{sfx_id}: measured={meta['measured_peak_offset_ms']}ms vs "
            f"expected={meta['transient_peak_offset_ms']}ms"
        )

        with wave.open(str(out_wav), "rb") as wf:
            assert wf.getnchannels() == 2
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == 48000
            expected_frames = int(round((item["duration_ms"] / 1000.0) * 48000))
            assert wf.getnframes() == expected_frames
            raw = wf.readframes(expected_frames)

        samples = struct.unpack(f"<{expected_frames * 2}h", raw)
        peak_val = max(abs(v) for v in samples)
        assert peak_val >= 20000, f"{sfx_id} unexpectedly quiet (peak={peak_val})"
        assert peak_val <= 32767


def test_foley_synth_determinism_and_error_guards(tmp_path: Path) -> None:
    wav_a = tmp_path / "a.wav"
    wav_b = tmp_path / "b.wav"
    wav_c = tmp_path / "c.wav"

    meta_a = synthesize_foley_wav("whoosh_fast", wav_a, seed=123)
    meta_b = synthesize_foley_wav("whoosh_fast", wav_b, seed=123)
    meta_c = synthesize_foley_wav("whoosh_fast", wav_c, seed=999)

    assert meta_a["measured_peak_offset_ms"] == meta_b["measured_peak_offset_ms"]
    assert hashlib.sha256(wav_a.read_bytes()).hexdigest() == hashlib.sha256(
        wav_b.read_bytes()
    ).hexdigest()
    assert wav_a.read_bytes() != wav_c.read_bytes()
    assert abs(meta_c["measured_peak_offset_ms"] - meta_c["transient_peak_offset_ms"]) <= 15

    with pytest.raises(ValueError, match="Unknown SFX manifest id"):
        synthesize_foley_wav("nonexistent_sfx_999", tmp_path / "bad.wav")
    with pytest.raises(ValueError, match="Invalid audio asset_id"):
        synthesize_foley_wav("../bad_path", tmp_path / "bad2.wav")


def test_compute_footfall_plants_ms_matches_js_char_keyframes() -> None:
    cases = [
        (0, 2000, 4, 30),
        (500, 3100, 6, 30),
        (120, 1620, 5, 24),
        (0, 1000, 1, 60),
        (250, 2250, 8, 30),
    ]
    for start_ms, end_ms, steps, fps in cases:
        py_plants = compute_footfall_plants_ms(start_ms, end_ms, step_count=steps, fps=fps)
        assert len(py_plants) == max(0, steps - 1)
        assert py_plants == sorted(py_plants)
        assert all(start_ms < p <= end_ms for p in py_plants)

    if NODE_BIN is not None:
        ck_uri = (REPO_ROOT / "renderer" / "engine" / "char_keyframes.mjs").as_uri()
        cases_json = json.dumps(cases)
        script = (
            f"import {{ computeFootfallPlantsMs }} from {json.dumps(ck_uri)};\n"
            f"const cases = {cases_json};\n"
            "const out = cases.map(([s, e, n, f]) => computeFootfallPlantsMs(s, e, n, f));\n"
            "console.log(JSON.stringify(out));\n"
        )
        res = subprocess.run(  # noqa: S603
            [NODE_BIN, "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        js_results = json.loads(res.stdout)
        for (start_ms, end_ms, steps, fps), js_plants in zip(cases, js_results, strict=True):
            py_plants = compute_footfall_plants_ms(start_ms, end_ms, step_count=steps, fps=fps)
            assert py_plants == js_plants


# ---------------------------------------------------------------------------
# 3. master.py: 2 Mastering Profiles + 4-Bus BGM Enhancements + Backward Compat
# ---------------------------------------------------------------------------


def test_mastering_profiles_and_backward_compatibility() -> None:
    # Permanent deletion invariant preserved.
    assert not hasattr(master_mod, "build_smart_pacing_filter")

    assert MASTERING_PROFILES["reels_shorts_competitive"] == {
        "target_lufs": -14.0,
        "true_peak_dbtp": -1.0,
        "lra": 7.0,
        "bgm_duck_db": -12.0,
    }
    assert MASTERING_PROFILES["studio_documentary"] == {
        "target_lufs": -18.0,
        "true_peak_dbtp": -1.5,
        "lra": 9.0,
        "bgm_duck_db": -12.0,
    }

    master = FfmpegTwoPassAudioMaster()

    # Default spec (no mastering_profile) preserves exact case_20 defaults.
    default_spec = _make_spec()
    assert resolve_mastering_profile(default_spec) is None
    fg_default = ",".join(master.build_master_filtergraph(default_spec, has_bgm=False))
    assert "loudnorm=I=-14:TP=-1.5:LRA=7" in fg_default
    assert "alimiter=limit=0.841395:attack=5:release=50:level=disabled:latency=1" in fg_default
    fg_default_bgm = ";".join(master.build_master_filtergraph(default_spec, has_bgm=True))
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0,volume=-14dB[bgm]" in fg_default_bgm

    # reels_shorts_competitive -> I=-14, TP=-1.0, LRA=7
    reels_spec = _make_spec(extensions={"mastering_profile": "reels_shorts_competitive"})
    assert resolve_mastering_profile(reels_spec) == MASTERING_PROFILES["reels_shorts_competitive"]
    fg_reels = ",".join(master.build_master_filtergraph(reels_spec, has_bgm=False))
    assert "loudnorm=I=-14:TP=-1.0:LRA=7" in fg_reels

    # Explicit true_peak_dbtp override STILL wins over mastering_profile.
    reels_tp_spec = _make_spec(
        extensions={"mastering_profile": "reels_shorts_competitive", "true_peak_dbtp": -2.0}
    )
    fg_reels_tp = ",".join(master.build_master_filtergraph(reels_tp_spec, has_bgm=False))
    assert "loudnorm=I=-14:TP=-2.0:LRA=7" in fg_reels_tp

    # studio_documentary -> I=-18, TP=-1.5, LRA=9
    doc_spec = _make_spec(extensions={"mastering_profile": "studio_documentary"})
    fg_doc = ",".join(master.build_master_filtergraph(doc_spec, has_bgm=False))
    assert "loudnorm=I=-18:TP=-1.5:LRA=9" in fg_doc
    p1_doc = master.build_pass1_analysis_args(Path("v.wav"), doc_spec)
    assert "loudnorm=I=-18:TP=-1.5:LRA=9:dual_mono=true:print_format=json" in " ".join(p1_doc)

    # Unknown / invalid mastering_profile fails fast with ValueError.
    for bad in ("podcast_unknown", 42, True):
        bad_spec = _make_spec(extensions={"mastering_profile": bad})
        with pytest.raises(ValueError, match="mastering_profile"):
            resolve_mastering_profile(bad_spec)


def test_master_4bus_bgm_enhancements_and_real_ffmpeg_execution(tmp_path: Path) -> None:
    master = FfmpegTwoPassAudioMaster()
    sr = 16000
    voice_floats = [
        0.4 * math.sin(2.0 * math.pi * 500.0 * i / sr)
        + 0.35 * math.sin(2.0 * math.pi * 1000.0 * i / sr)
        for i in range(sr)
    ]
    voice_pcm16 = struct.pack(
        f"<{len(voice_floats)}h",
        *[max(-32767, min(32767, int(round(x * 32767.0)))) for x in voice_floats],
    )

    enh = master.build_4bus_bgm_enhancements(
        narration_windows_ms=[(3500, 4800), (0, 1200), (1400, 2600)],
        voice_pcm16=voice_pcm16,
        sample_rate=sr,
        duck_db=-12.0,
    )
    # 200ms gap between 1200 and 1400 <= 80+220=300ms -> coalesced!
    assert enh["merged_duck_windows_ms"] == [(0, 2600), (3500, 4800)]
    assert len(enh["duck_filters"]) == 2
    assert "between(t,0.000,2.600)" in enh["duck_filters"][0]
    assert "between(t,3.500,4.800)" in enh["duck_filters"][1]
    carve_freqs = {f for f, _g in enh["carve_bands"]}
    assert 500 in carve_freqs and 1000 in carve_freqs
    assert "equalizer=f=500:t=q:w=2.87:g=" in enh["spectral_carve_eq_filter"]

    spec = _make_spec(
        audio_config=AudioConfigSpec(bgm_id="bed", post_atempo=1.0),
        extensions={"mastering_profile": "reels_shorts_competitive"},
    )
    fg = ";".join(
        master.build_master_filtergraph(
            spec,
            has_bgm=True,
            has_sfx=True,
            narration_windows_ms=[(0, 800), (950, 1600)],
            voice_spectral_carve_bands=enh["carve_bands"],
        )
    )
    assert "between(t,0.000,1.600)" in fg
    assert enh["spectral_carve_eq_filter"] in fg
    assert "loudnorm=I=-14:TP=-1.0:LRA=7" in fg

    if FFMPEG_BIN is not None:
        voice_wav = _write_pcm16_wav(
            tmp_path / "voice.wav",
            [0.3 * math.sin(2.0 * math.pi * 500.0 * i / 48000) for i in range(48000)],
            sr=48000,
            channels=2,
        )
        bgm_wav = _write_pcm16_wav(
            tmp_path / "bgm.wav",
            [0.2 * math.sin(2.0 * math.pi * 220.0 * i / 48000) for i in range(48000)],
            sr=48000,
            channels=2,
        )
        sfx_wav = tmp_path / "sfx.wav"
        synthesize_foley_wav("pop_soft", sfx_wav, seed=42)
        out_m4a = tmp_path / "master_4bus.m4a"

        p1_args = master.build_pass1_analysis_args(
            voice_wav,
            spec,
            bgm_path=bgm_wav,
            sfx_path=sfx_wav,
            narration_windows_ms=[(0, 400), (500, 900)],
            voice_spectral_carve_bands=enh["carve_bands"],
        )
        p1_args = [FFMPEG_BIN, *p1_args[1:]]
        p1 = subprocess.run(p1_args, capture_output=True, text=True, check=False, timeout=30)  # noqa: S603
        assert p1.returncode == 0, p1.stderr

        p2_args = master.build_master_ffmpeg_args(
            voice_wav,
            out_m4a,
            spec,
            bgm_path=bgm_wav,
            sfx_path=sfx_wav,
            narration_windows_ms=[(0, 400), (500, 900)],
            voice_spectral_carve_bands=enh["carve_bands"],
        )
        p2_args = [FFMPEG_BIN, *p2_args[1:]]
        p2 = subprocess.run(p2_args, capture_output=True, text=True, check=False, timeout=30)  # noqa: S603
        assert p2.returncode == 0, p2.stderr
        assert out_m4a.is_file() and out_m4a.stat().st_size > 1000


# ---------------------------------------------------------------------------
# 4. sfx_bus.py: transient_peak_offset_ms Pre-Alignment & align_and_mix_sfx_bus
# ---------------------------------------------------------------------------


def test_sfx_bus_transient_peak_offset_alignment_and_clamp(tmp_path: Path) -> None:
    whoosh_wav = tmp_path / "whoosh_fast.wav"
    meta = synthesize_foley_wav("whoosh_fast", whoosh_wav, seed=42)
    peak_off = meta["transient_peak_offset_ms"]
    assert peak_off == 110

    # Place cue at beat_start_ms=500 with transient_peak_offset_ms=110 -> peak lands at ~500ms!
    bus_wav = mix_sfx_bus(
        [
            {
                "path": whoosh_wav,
                "beat_start_ms": 500,
                "offset_ms": 0,
                "transient_peak_offset_ms": peak_off,
                "gain_db": 0.0,
            }
        ],
        total_duration_ms=1000,
        output_wav=tmp_path / "aligned_bus.wav",
    )
    sr, max_abs, peak_ms = _read_f32_wav_peak_ms(bus_wav)
    assert sr == 48000 and max_abs > 0.3
    assert abs(peak_ms - 500) <= 15

    # Clamped >= 0 when beat_start_ms < transient_peak_offset_ms: WAV starts at 0ms -> peak ~110ms.
    clamped_wav = mix_sfx_bus(
        [
            {
                "path": whoosh_wav,
                "beat_start_ms": 30,
                "offset_ms": 0,
                "transient_peak_offset_ms": peak_off,
                "gain_db": 0.0,
            }
        ],
        total_duration_ms=600,
        output_wav=tmp_path / "clamped_bus.wav",
    )
    _sr2, max_abs2, peak_ms2 = _read_f32_wav_peak_ms(clamped_wav)
    assert max_abs2 > 0.3
    assert abs(peak_ms2 - peak_off) <= 15

    # Negative transient_peak_offset_ms rejected.
    with pytest.raises(ValueError, match="transient_peak_offset_ms"):
        mix_sfx_bus(
            [{"path": whoosh_wav, "beat_start_ms": 500, "transient_peak_offset_ms": -5}],
            total_duration_ms=1000,
            output_wav=tmp_path / "neg.wav",
        )


def test_align_and_mix_sfx_bus_pocket_locks_drum_onsets_and_clears_voice(tmp_path: Path) -> None:
    sr = 16000
    bgm_buf = [0.0] * int(sr * 1.5)
    for hit_ms in (300, 700, 1100):
        start = int(sr * hit_ms / 1000.0)
        for i in range(int(sr * 0.04)):
            env = math.exp(-i / (sr * 0.01))
            bgm_buf[start + i] = 0.85 * env * (
                math.sin(2.0 * math.pi * 90.0 * i / sr)
                + 0.5 * math.sin(2.0 * math.pi * 800.0 * i / sr)
            )
    bgm_wav = _write_pcm16_wav(tmp_path / "drums.wav", bgm_buf, sr=sr, channels=2)
    click_wav = tmp_path / "click_crisp.wav"
    click_meta = synthesize_foley_wav("click_crisp", click_wav, seed=42)

    out_wav, aligned = align_and_mix_sfx_bus(
        [
            {
                "id": "on_beat",
                "path": click_wav,
                "beat_start_ms": 314.0,
                "offset_ms": 0.0,
                "transient_peak_offset_ms": click_meta["transient_peak_offset_ms"],
            },
            {
                "id": "near_voice",
                "path": click_wav,
                "beat_start_ms": 800.0,
                "offset_ms": 3.0,
                "transient_peak_offset_ms": click_meta["transient_peak_offset_ms"],
            },
        ],
        total_duration_ms=1500,
        output_wav=tmp_path / "pocket_bus.wav",
        bgm_wav_path=bgm_wav,
        voice_transients_ms=[800],
    )
    assert out_wav.is_file()
    assert aligned[0]["pocket_locked"] is True
    assert abs((aligned[0]["beat_start_ms"] + aligned[0]["offset_ms"]) - 300.0) <= 15.0
    assert aligned[1]["nudged_ms"] != 0.0
    assert abs((aligned[1]["beat_start_ms"] + aligned[1]["offset_ms"]) - 800.0) >= 12.0

    # Non-WAV bgm path degrades gracefully without failing.
    fake_mp3 = tmp_path / "bed.mp3"
    fake_mp3.write_bytes(b"not a wav")
    out2, aligned2 = align_and_mix_sfx_bus(
        [{"path": click_wav, "beat_start_ms": 200.0, "offset_ms": 0.0}],
        total_duration_ms=600,
        output_wav=tmp_path / "fallback_bus.wav",
        bgm_wav_path=fake_mp3,
    )
    assert out2.is_file()
    assert aligned2[0]["pocket_locked"] is False


# ---------------------------------------------------------------------------
# 5. runner.py: Offline Foley Manifest Fallback + Vault Precedence + Pocket Lock
# ---------------------------------------------------------------------------


def test_runner_offline_foley_manifest_fallback_and_transient_alignment(tmp_path: Path) -> None:
    if FFMPEG_BIN is None:
        pytest.skip("ffmpeg not installed")

    voice_wav = _write_pcm16_wav(
        tmp_path / "voice.wav",
        [0.35 * math.sin(2.0 * math.pi * 440.0 * i / 48000) for i in range(48000)],
        sr=48000,
        channels=2,
    )
    empty_assets = tmp_path / "assets"
    (empty_assets / "audio" / "sfx").mkdir(parents=True, exist_ok=True)
    render_dir = tmp_path / "render"
    master_m4a = render_dir / "master.m4a"

    spec = _make_spec(
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=1000,
                sfx_cues=[SfxCue(sfx_id="whoosh_fast", offset_ms=500, gain_db=0.0)],
            )
        ],
        audio_config=AudioConfigSpec(post_atempo=1.0, seed=42),
    )

    out_audio, copy_ok = _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        render_dir,
        master_m4a,
        min_duration_s=1.0,
        assets_root=empty_assets,
        timed_beats=[{"id": "b0", "start_ms": 0, "end_ms": 1000}],
    )
    assert out_audio == master_m4a and master_m4a.is_file() and copy_ok is True

    cached_foley = render_dir / "foley_cache" / "whoosh_fast_s42.wav"
    assert cached_foley.is_file() and cached_foley.stat().st_size > 1000

    sfx_bus_wav = render_dir / "sfx_bus.wav"
    assert sfx_bus_wav.is_file()
    _sr, max_abs, peak_ms = _read_f32_wav_peak_ms(sfx_bus_wav)
    assert max_abs > 0.3
    # Because runner attached transient_peak_offset_ms=110, whoosh apex lands right at 500ms!
    assert abs(peak_ms - 500) <= 15

    # Vault precedence: local vault file wins over foley_cache synthesis.
    vault_render = tmp_path / "render_vault"
    vault_whoosh = empty_assets / "audio" / "sfx" / "whoosh_fast.wav"
    _write_pcm16_wav(vault_whoosh, [0.5] * 4800, sr=48000, channels=2)
    out_v, _ = _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        vault_render,
        vault_render / "master.m4a",
        min_duration_s=1.0,
        assets_root=empty_assets,
    )
    assert out_v is not None and out_v.is_file()
    assert not (vault_render / "foley_cache" / "whoosh_fast_s42.wav").exists()

    # Path traversal SFX ID is still rejected as invalid_audio_asset_id.
    bad_spec = _make_spec(
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                sfx_cues=[SfxCue(sfx_id="../bad_sfx", offset_ms=0)],
            )
        ]
    )
    with pytest.raises(PipelineExecutionError) as err:
        _master_live_audio_for_render(
            bad_spec,
            [{"audio_path": str(voice_wav)}],
            FfmpegTwoPassAudioMaster(),
            [],
            tmp_path / "render_bad",
            tmp_path / "render_bad" / "master.m4a",
            assets_root=empty_assets,
        )
    assert err.value.code == "invalid_audio_asset_id"


# ---------------------------------------------------------------------------
# 6. config/shorts_playbook.json (Plan v4.3 §24.4) + Cross-Registry Integrity
# ---------------------------------------------------------------------------


def test_shorts_playbook_schema_counts_and_sfx_cross_references() -> None:
    assert SHORTS_PLAYBOOK_PATH.is_file()
    playbook = json.loads(SHORTS_PLAYBOOK_PATH.read_text(encoding="utf-8"))
    manifest = load_sfx_manifest()
    valid_sfx_ids = {item["id"] for item in manifest["items"]}

    assert playbook["schema_version"] == "1.0"
    assert playbook["pack_kind"] == "shorts_playbook"

    defaults = playbook["pacing_defaults"]
    assert defaults["hook_window_s"] == [0.0, 3.0]
    assert defaults["body_window_s"] == [3.0, 50.0]
    assert defaults["ending_window_s"] == [50.0, 60.0]
    assert defaults["pattern_interrupt_range_s"] == [2.2, 4.0]
    assert defaults["midpoint_twist_pct"] == [45, 55]
    assert defaults["loop_crossfade_ms"] == 60

    hooks = playbook["hooks"]
    assert len(hooks) == 12
    assert [h["id"] for h in hooks] == [f"H{i:02d}" for i in range(1, 13)]
    for h in hooks:
        assert h["window_s"] == [0.0, 3.0]
        assert h["name"] and h["persian_name"] and h["pattern"]
        assert h["recommended_sfx"]
        assert set(h["recommended_sfx"]).issubset(valid_sfx_ids)

    bodies = playbook["body_structures"]
    assert len(bodies) == 8
    assert [b["id"] for b in bodies] == [f"B{i:02d}" for i in range(1, 9)]
    for b in bodies:
        assert b["window_s"] == [3.0, 50.0]
        assert b["pattern_interrupt_range_s"] == [2.2, 4.0]
        assert b["midpoint_twist_pct"] == [45, 55]
        assert len(b["beat_progression"]) >= 4
        assert b["recommended_sfx"]
        assert set(b["recommended_sfx"]).issubset(valid_sfx_ids)

    endings = playbook["endings"]
    assert len(endings) == 6
    assert [e["id"] for e in endings] == [f"E{i:02d}" for i in range(1, 7)]
    for e in endings:
        assert e["window_s"] == [50.0, 60.0]
        assert e["loop_crossfade_ms"] == 60
        assert isinstance(e["supports_seamless_loop"], bool)
        assert e["recommended_sfx"]
        assert set(e["recommended_sfx"]).issubset(valid_sfx_ids)


# ---------------------------------------------------------------------------
# 7. PR #64 Hardening F2P Regression Suite (C0, H5-H9, M2-M5, L2-L6)
# ---------------------------------------------------------------------------


def _write_pcm_int_wav(
    path: Path,
    samples_mono: list[float],
    *,
    sr: int = 16000,
    channels: int = 1,
    bits: int = 24,
) -> Path:
    """Write 24-bit or 32-bit signed little-endian integer PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytearray()
    if bits == 24:
        for s in samples_mono:
            q = max(-8388608, min(8388607, int(round(s * 8388607.0))))
            packed = q.to_bytes(3, "little", signed=True)
            if channels == 2:
                raw.extend(packed)
                raw.extend(packed)
            else:
                raw.extend(packed)
    elif bits == 32:
        for s in samples_mono:
            q = max(-2147483648, min(2147483647, int(round(s * 2147483647.0))))
            packed = struct.pack("<i", q)
            if channels == 2:
                raw.extend(packed)
                raw.extend(packed)
            else:
                raw.extend(packed)
    else:
        raise ValueError(f"Unsupported bits={bits}")

    bytes_per_sample = bits // 8
    block_align = channels * bytes_per_sample
    byte_rate = sr * block_align
    data_size = len(raw)
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sr,
        byte_rate,
        block_align,
        bits,
        b"data",
        data_size,
    )
    path.write_bytes(header + bytes(raw))
    return path


def test_c0_no_banned_bullet_word_in_playbook_and_manifest() -> None:
    bullet_re = re.compile(r"\bbullet\b", re.IGNORECASE)
    playbook_text = SHORTS_PLAYBOOK_PATH.read_text(encoding="utf-8")
    manifest_text = SFX_MANIFEST_PATH.read_text(encoding="utf-8")
    assert bullet_re.search(playbook_text) is None
    assert bullet_re.search(manifest_text) is None

    playbook = json.loads(playbook_text)
    e06 = next(e for e in playbook["endings"] if e["id"] == "E06")
    assert "3-point" in e06["closing_formula"]
    assert "3-bullet" not in e06["closing_formula"]


def test_h5_allowed_tail_silence_from_s_mirrors_transient_peak_and_alignment(
    tmp_path: Path,
) -> None:
    if FFMPEG_BIN is None:
        pytest.skip("ffmpeg not installed")

    # Short 0.4s voice; whoosh_fast (dur=220ms, transient_peak_offset_ms=110ms) at 1000ms.
    # Word transient at 1000ms nudges cue +12ms to 1012ms -> effective start = 1012 - 110 = 902ms
    # -> active end = 0.902 + 0.220 = 1.122s (NOT 1.000 + 0.220 = 1.220s!).
    voice_wav = _write_pcm16_wav(
        tmp_path / "voice_short.wav",
        [0.3 * math.sin(2.0 * math.pi * 440.0 * i / 48000) for i in range(int(48000 * 0.4))],
        sr=48000,
        channels=2,
    )
    empty_assets = tmp_path / "assets"
    (empty_assets / "audio" / "sfx").mkdir(parents=True, exist_ok=True)
    render_dir = tmp_path / "render_h5"
    master_meta: dict[str, Any] = {}

    spec = _make_spec(
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=2500,
                sfx_cues=[SfxCue(sfx_id="whoosh_fast", offset_ms=1000, gain_db=0.0)],
            )
        ],
        audio_config=AudioConfigSpec(post_atempo=1.0, seed=42),
    )

    out_audio, copy_ok = _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        render_dir,
        render_dir / "master.m4a",
        min_duration_s=2.5,
        assets_root=empty_assets,
        timed_beats=[{"id": "b0", "start_ms": 0, "end_ms": 2500}],
        word_timeline={"words": [{"word": "سلام", "start_ms": 1000, "end_ms": 1200}]},
        master_meta=master_meta,
    )
    whoosh_entry = get_sfx_manifest_entry("whoosh_fast")
    assert whoosh_entry is not None
    expected_end_s = (
        1012.0
        - float(whoosh_entry["transient_peak_offset_ms"])
        + float(whoosh_entry["duration_ms"])
    ) / 1000.0
    assert out_audio is not None and out_audio.is_file() and copy_ok is True
    assert "allowed_tail_silence_from_s" in master_meta
    assert abs(float(master_meta["allowed_tail_silence_from_s"]) - expected_end_s) <= 0.005


def test_h6_word_timeline_voice_transients_wired_dict_model_and_live_site(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify live render call site passes word_timeline=render_bundle.get("word_timeline").
    phase_src = inspect.getsource(ModularPipelineRunner._run_compose_render_qa_export_phase)
    assert 'word_timeline=render_bundle.get("word_timeline")' in phase_src

    voice_wav = _write_pcm16_wav(
        tmp_path / "voice.wav",
        [0.2 * math.sin(2.0 * math.pi * 440.0 * i / 48000) for i in range(48000)],
        sr=48000,
        channels=1,
    )
    empty_assets = tmp_path / "assets"
    (empty_assets / "audio" / "sfx").mkdir(parents=True, exist_ok=True)

    captured_cues: list[list[dict[str, Any]]] = []
    real_mix = runner_mod.mix_sfx_bus

    def _spy_mix(cues: Any, *args: Any, **kwargs: Any) -> Path:
        c_list = [dict(c) for c in cues]
        captured_cues.append(c_list)
        return real_mix(c_list, *args, **kwargs)

    monkeypatch.setattr(runner_mod, "mix_sfx_bus", _spy_mix)
    monkeypatch.setattr(
        runner_mod.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )

    class _NoopMasterPlugin:
        pass

    spec = _make_spec(
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=1200,
                sfx_cues=[SfxCue(sfx_id="click_crisp", offset_ms=500)],
            )
        ]
    )

    # 1. Serialized dict word_timeline (as stored in render_bundle["word_timeline"]).
    _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        _NoopMasterPlugin(),
        [],
        tmp_path / "r_dict",
        tmp_path / "r_dict" / "master.m4a",
        assets_root=empty_assets,
        timed_beats=[{"id": "b0", "start_ms": 0, "end_ms": 1200}],
        word_timeline={"words": [{"word": "سلام", "start_ms": 500, "end_ms": 700}]},
    )
    # 2. Typed WordTimelineV1 model.
    wt_model = WordTimelineV1(
        source_aligner="test",
        words=[WordTiming(word="سلام", display_word="سلام", start_ms=500, end_ms=700)],
        total_duration_ms=1200,
    )
    _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        _NoopMasterPlugin(),
        [],
        tmp_path / "r_model",
        tmp_path / "r_model" / "master.m4a",
        assets_root=empty_assets,
        timed_beats=[{"id": "b0", "start_ms": 0, "end_ms": 1200}],
        word_timeline=wt_model,
    )
    # 3. Fallback to timed_beats[i]["words"] when word_timeline is None.
    _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        _NoopMasterPlugin(),
        [],
        tmp_path / "r_fallback",
        tmp_path / "r_fallback" / "master.m4a",
        assets_root=empty_assets,
        timed_beats=[
            {
                "id": "b0",
                "start_ms": 0,
                "end_ms": 1200,
                "words": [{"word": "سلام", "start_ms": 500, "end_ms": 700}],
            }
        ],
        word_timeline=None,
    )

    assert len(captured_cues) == 3
    for cues in captured_cues:
        assert len(cues) == 1
        assert cues[0]["nudged_ms"] != 0.0
        assert abs((cues[0]["beat_start_ms"] + cues[0]["offset_ms"]) - 500.0) >= 12.0


def test_h7_alimiter_limit_tracks_resolved_true_peak_dbtp() -> None:
    master = FfmpegTwoPassAudioMaster()

    default_spec = _make_spec()
    assert _resolve_true_peak_dbtp(default_spec, None) == -1.5
    fg_def = ",".join(master.build_master_filtergraph(default_spec))
    assert "alimiter=limit=0.841395:attack=5:release=50:level=disabled:latency=1" in fg_def

    reels_spec = _make_spec(extensions={"mastering_profile": "reels_shorts_competitive"})
    assert _resolve_true_peak_dbtp(reels_spec, resolve_mastering_profile(reels_spec)) == -1.0
    fg_reels = ",".join(master.build_master_filtergraph(reels_spec))
    assert "alimiter=limit=0.891251:attack=5:release=50:level=disabled:latency=1" in fg_reels

    override_spec = _make_spec(
        extensions={"mastering_profile": "reels_shorts_competitive", "true_peak_dbtp": -2.0}
    )
    fg_ov = ",".join(master.build_master_filtergraph(override_spec))
    assert "alimiter=limit=0.794328:attack=5:release=50:level=disabled:latency=1" in fg_ov

    # Extreme values clamp safely inside FFmpeg alimiter [0.0625, 1.0].
    low_spec = _make_spec(extensions={"true_peak_dbtp": -40.0})
    high_spec = _make_spec(extensions={"true_peak_dbtp": 3.0})
    assert "alimiter=limit=0.062500:" in ",".join(master.build_master_filtergraph(low_spec))
    assert "alimiter=limit=1.000000:" in ",".join(master.build_master_filtergraph(high_spec))

    for bad_tp in (True, False, "bad", float("nan")):
        bad_spec = _make_spec(extensions={"true_peak_dbtp": bad_tp})
        with pytest.raises(ValueError, match="true_peak_dbtp"):
            _resolve_true_peak_dbtp(bad_spec, None)


def test_h8_read_wav_mono_pcm16_bounded_streaming_ram_and_chunk_cap(tmp_path: Path) -> None:
    # Build an 80 MiB stereo 48 kHz PCM16 WAV (sparse tail via ftruncate for instant test setup).
    sr = 48000
    channels = 2
    data_size = 80 * 1024 * 1024
    riff_size = 36 + data_size
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        riff_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sr,
        sr * channels * 2,
        channels * 2,
        16,
        b"data",
        data_size,
    )
    large_wav = tmp_path / "huge_80mib.wav"
    with large_wav.open("wb") as fh:
        fh.write(header)
        # Write 2.5s of audible stereo tone at the head, then expand sparse tail to 80 MiB.
        head_frames = int(sr * 2.5)
        tone = struct.pack(
            f"<{head_frames * 2}h",
            *[
                int(round(0.4 * math.sin(2.0 * math.pi * 440.0 * (i // 2) / sr) * 32767.0))
                for i in range(head_frames * 2)
            ],
        )
        fh.write(tone)
        fh.truncate(44 + data_size)

    assert large_wav.stat().st_size == 44 + data_size

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        decoded = _read_wav_mono_pcm16(large_wav, max_seconds=2.0)
        _cur, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert decoded is not None
    pcm_bytes, out_sr = decoded
    assert out_sr == 16000
    assert len(pcm_bytes) == 2 * 16000 * 2  # 2.0s @ 16 kHz mono PCM16
    assert peak_bytes < 2 * 1024 * 1024, f"Peak RAM exceeded 2 MiB: {peak_bytes} bytes"

    # Seeking past a large non-fmt/non-data JUNK chunk never loads JUNK into RAM.
    junk_size = 10 * 1024 * 1024
    payload = struct.pack("<3200h", *([12000] * 3200))
    junk_wav = tmp_path / "big_junk.wav"
    with junk_wav.open("wb") as fh:
        fh.write(struct.pack("<4sI4s", b"RIFF", 4 + 24 + 8 + junk_size + 8 + len(payload), b"WAVE"))
        fh.write(struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16))
        fh.write(struct.pack("<4sI", b"JUNK", junk_size))
        fh.seek(junk_size, os.SEEK_CUR)
        fh.write(struct.pack("<4sI", b"data", len(payload)))
        fh.write(payload)

    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        decoded_junk = _read_wav_mono_pcm16(junk_wav, max_seconds=1.0)
        _cur2, peak_junk = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert decoded_junk is not None and len(decoded_junk[0]) == len(payload)
    assert peak_junk < 2 * 1024 * 1024

    # Excessive RIFF chunks (>64) before data stops scanning cleanly and returns None.
    many_chunks = tmp_path / "many_chunks.wav"
    with many_chunks.open("wb") as fh:
        body = b"".join(struct.pack("<4sI", b"JUNK", 0) for _ in range(70))
        body += struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16)
        body += struct.pack("<4sI", b"data", len(payload)) + payload
        fh.write(struct.pack("<4sI4s", b"RIFF", 4 + len(body), b"WAVE") + body)
    assert _read_wav_mono_pcm16(many_chunks, max_seconds=1.0) is None


def test_m4_24bit_32bit_int_wav_and_non_wav_bgm_ffmpeg_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 16000
    drum_buf = [0.0] * int(sr * 1.5)
    for hit_ms in (300, 700, 1100):
        start = int(sr * hit_ms / 1000.0)
        for i in range(int(sr * 0.04)):
            env = math.exp(-i / (sr * 0.01))
            drum_buf[start + i] = 0.85 * env * (
                math.sin(2.0 * math.pi * 90.0 * i / sr)
                + 0.5 * math.sin(2.0 * math.pi * 800.0 * i / sr)
            )

    # 24-bit and 32-bit signed integer WAV (mono & stereo) decode natively & find drum onsets.
    for bits in (24, 32):
        for ch in (1, 2):
            wav_p = _write_pcm_int_wav(
                tmp_path / f"drums_{bits}b_{ch}ch.wav", drum_buf, sr=sr, channels=ch, bits=bits
            )
            decoded = _read_wav_mono_pcm16(wav_p, max_seconds=2.0)
            assert decoded is not None, f"Failed native decode for {bits}-bit {ch}ch WAV"
            pcm_bytes, out_sr = decoded
            assert out_sr == sr
            onsets = detect_drum_onsets_pcm16(pcm_bytes, sample_rate=out_sr)
            assert any(abs(o - 300) <= 20 for o in onsets), f"{bits}b/{ch}ch onsets={onsets}"
            assert any(abs(o - 700) <= 20 for o in onsets), f"{bits}b/{ch}ch onsets={onsets}"

    # Non-WAV BGM (.m4a & .flac) decoded via bounded FFmpeg fallback in align_and_mix_sfx_bus.
    if FFMPEG_BIN is not None:
        src_wav = _write_pcm16_wav(tmp_path / "drums_src.wav", drum_buf, sr=sr, channels=2)
        click_wav = tmp_path / "click.wav"
        synthesize_foley_wav("click_crisp", click_wav, seed=42)
        for ext, codec_args in (
            (".m4a", ["-c:a", "aac", "-b:a", "128k"]),
            (".flac", ["-c:a", "flac"]),
        ):
            bgm_file = tmp_path / f"drums{ext}"
            enc = subprocess.run(  # noqa: S603
                [FFMPEG_BIN, "-y", "-v", "error", "-i", str(src_wav), *codec_args, str(bgm_file)],
                capture_output=True,
                check=False,
                timeout=20,
            )
            assert enc.returncode == 0 and bgm_file.is_file()
            out_bus, aligned = align_and_mix_sfx_bus(
                [{"path": click_wav, "beat_start_ms": 314.0, "offset_ms": 0.0}],
                total_duration_ms=1500,
                output_wav=tmp_path / f"bus_{ext[1:]}.wav",
                bgm_wav_path=bgm_file,
            )
            assert out_bus.is_file()
            assert aligned[0]["pocket_locked"] is True
            assert abs((aligned[0]["beat_start_ms"] + aligned[0]["offset_ms"]) - 300.0) <= 20.0

        # Graceful degradation when ffmpeg is absent.
        monkeypatch.setattr(sfx_bus_mod.shutil, "which", lambda _name: None)
        out_no_ff, aligned_no_ff = align_and_mix_sfx_bus(
            [{"path": click_wav, "beat_start_ms": 314.0, "offset_ms": 0.0}],
            total_duration_ms=1500,
            output_wav=tmp_path / "bus_no_ff.wav",
            bgm_wav_path=tmp_path / "drums.m4a",
        )
        assert out_no_ff.is_file()
        assert aligned_no_ff[0]["pocket_locked"] is False


def test_m5_align_and_mix_post_atempo_timeline_symmetry(tmp_path: Path) -> None:
    sr = 16000
    bgm_buf = [0.0] * int(sr * 1.5)
    for hit_ms in (300, 700, 1100):
        start = int(sr * hit_ms / 1000.0)
        for i in range(int(sr * 0.04)):
            env = math.exp(-i / (sr * 0.01))
            bgm_buf[start + i] = 0.85 * env * (
                math.sin(2.0 * math.pi * 90.0 * i / sr)
                + 0.5 * math.sin(2.0 * math.pi * 800.0 * i / sr)
            )
    bgm_wav = _write_pcm16_wav(tmp_path / "drums_atempo.wav", bgm_buf, sr=sr, channels=2)
    click_wav = tmp_path / "click_atempo.wav"
    synthesize_foley_wav("click_crisp", click_wav, seed=42)

    atempo = 1.2
    # Cue 0: 960ms pre-atempo = 800ms final -> directly hits voice_transient=800ms!
    # Cue 1: 376.8ms pre-atempo = 314ms final -> within 25ms of drum onset at 300ms!
    # Cue 2: 1440ms pre-atempo + 10ms offset = 1208.33ms final -> untouched (zero drift)!
    out_wav, aligned = align_and_mix_sfx_bus(
        [
            {"id": "voice_hit", "path": click_wav, "beat_start_ms": 960.0, "offset_ms": 0.0},
            {"id": "drum_near", "path": click_wav, "beat_start_ms": 376.8, "offset_ms": 0.0},
            {"id": "untouched", "path": click_wav, "beat_start_ms": 1440.0, "offset_ms": 10.0},
        ],
        total_duration_ms=1800,
        output_wav=tmp_path / "atempo_bus.wav",
        bgm_wav_path=bgm_wav,
        voice_transients_ms=[800],
        post_atempo=atempo,
    )
    assert out_wav.is_file()

    # Cue 0 caught collision at 800ms final and nudged clear by >=12ms in final timeline!
    assert aligned[0]["nudged_ms"] != 0.0
    cue0_final_ms = (aligned[0]["beat_start_ms"] + aligned[0]["offset_ms"]) / atempo
    assert abs(cue0_final_ms - 800.0) >= 12.0 - 1e-6

    # Cue 1 pocket-locked onto 300ms drum onset in final timeline!
    assert aligned[1]["pocket_locked"] is True
    cue1_final_ms = (aligned[1]["beat_start_ms"] + aligned[1]["offset_ms"]) / atempo
    assert abs(cue1_final_ms - 300.0) <= 15.0

    # Cue 2 had no snap or nudge -> zero float round-trip drift!
    assert aligned[2]["pocket_locked"] is False
    assert aligned[2]["nudged_ms"] == 0.0
    assert aligned[2]["offset_ms"] == 10.0


def test_m2_no_double_ducking_or_stacked_3khz_eq_all_combinations(tmp_path: Path) -> None:
    master = FfmpegTwoPassAudioMaster()
    spec = _make_spec(extensions={"mastering_profile": "reels_shorts_competitive"})
    windows = [(0, 400), (500, 900)]
    bands = [(500, -4.0), (1000, -3.5)]

    # A. Neither -> default sidechaincompress + static 3000 Hz notch preserved!
    fg_none = ";".join(master.build_master_filtergraph(spec, has_bgm=True))
    assert "asplit=2[v_sc][v_mix]" in fg_none
    assert "sidechaincompress=" in fg_none
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0" in fg_none

    # B. Both -> NO sidechaincompress, NO asplit, NO static 3000 Hz notch!
    fg_both = ";".join(
        master.build_master_filtergraph(
            spec,
            has_bgm=True,
            narration_windows_ms=windows,
            voice_spectral_carve_bands=bands,
        )
    )
    assert "sidechaincompress=" not in fg_both
    assert "asplit=2[v_sc][v_mix]" not in fg_both
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0" not in fg_both
    assert "between(t,0.000,0.900)" in fg_both
    assert "equalizer=f=500:t=q:w=2.87:g=-4.0" in fg_both

    # C. Narration windows only -> NO sidechaincompress, keeps static 3000 Hz pocket!
    fg_win = ";".join(
        master.build_master_filtergraph(spec, has_bgm=True, narration_windows_ms=windows)
    )
    assert "sidechaincompress=" not in fg_win
    assert "asplit=2[v_sc][v_mix]" not in fg_win
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0" in fg_win
    assert "between(t,0.000,0.900)" in fg_win

    # D. Carve bands only -> keeps sidechaincompress, NO static 3000 Hz notch!
    fg_eq = ";".join(
        master.build_master_filtergraph(spec, has_bgm=True, voice_spectral_carve_bands=bands)
    )
    assert "sidechaincompress=" in fg_eq
    assert "asplit=2[v_sc][v_mix]" in fg_eq
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0" not in fg_eq
    assert "equalizer=f=500:t=q:w=2.87:g=-4.0" in fg_eq

    # Execute FFmpeg on Cases C and D as well (Case B already executed above) to verify valid pads.
    if FFMPEG_BIN is not None:
        v_wav = _write_pcm16_wav(
            tmp_path / "v.wav",
            [0.25 * math.sin(2.0 * math.pi * 500.0 * i / 48000) for i in range(24000)],
            sr=48000,
            channels=2,
        )
        b_wav = _write_pcm16_wav(
            tmp_path / "b.wav",
            [0.2 * math.sin(2.0 * math.pi * 220.0 * i / 48000) for i in range(24000)],
            sr=48000,
            channels=2,
        )
        win_args = master.build_master_ffmpeg_args(
            v_wav,
            tmp_path / "out_win.m4a",
            spec,
            bgm_path=b_wav,
            narration_windows_ms=windows,
        )
        eq_args = master.build_master_ffmpeg_args(
            v_wav,
            tmp_path / "out_eq.m4a",
            spec,
            bgm_path=b_wav,
            voice_spectral_carve_bands=bands,
        )
        for tag, args in (("win", win_args), ("eq", eq_args)):
            res = subprocess.run(  # noqa: S603
                [FFMPEG_BIN, *args[1:]], capture_output=True, text=True, check=False, timeout=30
            )
            assert res.returncode == 0, f"{tag} failed: {res.stderr}"


def test_h9_runner_wires_4bus_bgm_enhancements_on_profile_opt_in(tmp_path: Path) -> None:
    if FFMPEG_BIN is None:
        pytest.skip("ffmpeg not installed")

    sr = 48000
    voice_wav = _write_pcm16_wav(
        tmp_path / "voice_formant.wav",
        [
            0.35 * math.sin(2.0 * math.pi * 500.0 * i / sr)
            + 0.30 * math.sin(2.0 * math.pi * 1000.0 * i / sr)
            for i in range(sr)
        ],
        sr=sr,
        channels=2,
    )
    assets_root = tmp_path / "assets"
    _write_pcm16_wav(
        assets_root / "audio" / "bgm" / "bed_loop.wav",
        [0.2 * math.sin(2.0 * math.pi * 220.0 * i / sr) for i in range(sr)],
        sr=sr,
        channels=2,
    )

    class _SpyMaster(FfmpegTwoPassAudioMaster):
        def __init__(self) -> None:
            super().__init__()
            self.pass1_kwargs: list[dict[str, Any]] = []
            self.master_kwargs: list[dict[str, Any]] = []

        def build_pass1_analysis_args(self, *args: Any, **kwargs: Any) -> list[str]:
            self.pass1_kwargs.append(dict(kwargs))
            return super().build_pass1_analysis_args(*args, **kwargs)

        def build_master_ffmpeg_args(self, *args: Any, **kwargs: Any) -> list[str]:
            self.master_kwargs.append(dict(kwargs))
            return super().build_master_ffmpeg_args(*args, **kwargs)

    # 1. Opt-in via mastering_profile -> forwards narration_windows_ms & voice_spectral_carve_bands.
    spy_optin = _SpyMaster()
    optin_spec = _make_spec(
        audio_config=AudioConfigSpec(bgm_id="bed_loop", post_atempo=1.0),
        extensions={"mastering_profile": "reels_shorts_competitive"},
    )
    wt = {
        "words": [
            {"word": "سلام", "start_ms": 0, "end_ms": 350},
            {"word": "دنیا", "start_ms": 450, "end_ms": 850},
        ]
    }
    out1, ok1 = _master_live_audio_for_render(
        optin_spec,
        [{"audio_path": str(voice_wav)}],
        spy_optin,
        [],
        tmp_path / "render_optin",
        tmp_path / "render_optin" / "master.m4a",
        min_duration_s=1.0,
        assets_root=assets_root,
        word_timeline=wt,
    )
    assert out1 is not None and out1.is_file() and ok1 is True
    for seen in (spy_optin.pass1_kwargs[0], spy_optin.master_kwargs[0]):
        assert seen["narration_windows_ms"] == [(0, 850)]
        carve_freqs = {f for f, _g in seen["voice_spectral_carve_bands"]}
        assert 500 in carve_freqs and 1000 in carve_freqs

    # 2. Default spec (NO mastering_profile) -> 4-bus kwargs NOT passed (case_20 compat!).
    spy_default = _SpyMaster()
    default_spec = _make_spec(audio_config=AudioConfigSpec(bgm_id="bed_loop", post_atempo=1.0))
    out2, ok2 = _master_live_audio_for_render(
        default_spec,
        [{"audio_path": str(voice_wav)}],
        spy_default,
        [],
        tmp_path / "render_default",
        tmp_path / "render_default" / "master.m4a",
        min_duration_s=1.0,
        assets_root=assets_root,
        word_timeline=wt,
    )
    assert out2 is not None and out2.is_file() and ok2 is True
    assert "narration_windows_ms" not in spy_default.pass1_kwargs[0]
    assert "voice_spectral_carve_bands" not in spy_default.pass1_kwargs[0]
    assert "narration_windows_ms" not in spy_default.master_kwargs[0]
    assert "voice_spectral_carve_bands" not in spy_default.master_kwargs[0]


def test_m3_foley_cache_includes_seed_and_rejects_bool_seed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voice_wav = _write_pcm16_wav(tmp_path / "voice.wav", [0.1] * 4800, sr=48000, channels=1)
    empty_assets = tmp_path / "assets"
    (empty_assets / "audio" / "sfx").mkdir(parents=True, exist_ok=True)
    render_dir = tmp_path / "render_seeds"

    monkeypatch.setattr(
        runner_mod.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )

    class _NoopMaster:
        pass

    spec_42 = _make_spec(
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="تست",
                tts_text="تست",
                target_duration_ms=800,
                sfx_cues=[SfxCue(sfx_id="whoosh_fast", offset_ms=200)],
            )
        ],
        audio_config=AudioConfigSpec(seed=42),
    )
    spec_99 = spec_42.model_copy(
        update={"audio_config": AudioConfigSpec(seed=99)}
    )
    _master_live_audio_for_render(
        spec_42,
        [{"audio_path": str(voice_wav)}],
        _NoopMaster(),
        [],
        render_dir,
        render_dir / "m1.m4a",
        assets_root=empty_assets,
    )
    _master_live_audio_for_render(
        spec_99,
        [{"audio_path": str(voice_wav)}],
        _NoopMaster(),
        [],
        render_dir,
        render_dir / "m2.m4a",
        assets_root=empty_assets,
    )
    wav_42 = render_dir / "foley_cache" / "whoosh_fast_s42.wav"
    wav_99 = render_dir / "foley_cache" / "whoosh_fast_s99.wav"
    assert wav_42.is_file() and wav_99.is_file()
    assert wav_42.read_bytes() != wav_99.read_bytes()

    # Boolean seed falls back safely to default 42 (not True/1).
    bool_dir = tmp_path / "render_bool_seed"
    object.__setattr__(spec_42.audio_config, "seed", True)
    _master_live_audio_for_render(
        spec_42,
        [{"audio_path": str(voice_wav)}],
        _NoopMaster(),
        [],
        bool_dir,
        bool_dir / "m3.m4a",
        assets_root=empty_assets,
    )
    assert (bool_dir / "foley_cache" / "whoosh_fast_s42.wav").is_file()
    assert not (bool_dir / "foley_cache" / "whoosh_fast_sTrue.wav").exists()
    assert not (bool_dir / "foley_cache" / "whoosh_fast_s1.wav").exists()


def test_l6_mix_sfx_bus_called_once_and_separated_from_alignment_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    voice_wav = _write_pcm16_wav(tmp_path / "voice.wav", [0.1] * 4800, sr=48000, channels=1)
    empty_assets = tmp_path / "assets"
    (empty_assets / "audio" / "sfx").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        runner_mod.shutil,
        "which",
        lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
    )

    class _NoopMaster:
        pass

    spec = _make_spec(
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="تست",
                tts_text="تست",
                target_duration_ms=800,
                sfx_cues=[SfxCue(sfx_id="pop_soft", offset_ms=200)],
            )
        ]
    )

    # Case A: align_sfx_cues fails -> logs warning, falls back cleanly, mix_sfx_bus runs ONCE.
    mix_calls_a = 0
    real_mix = runner_mod.mix_sfx_bus

    def _spy_mix_a(*args: Any, **kwargs: Any) -> Path:
        nonlocal mix_calls_a
        mix_calls_a += 1
        return real_mix(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(
            sfx_bus_mod,
            "align_sfx_cues",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("align_boom")),
        )
        mp.setattr(runner_mod, "mix_sfx_bus", _spy_mix_a)
        with caplog.at_level("WARNING", logger=runner_mod.__name__):
            _master_live_audio_for_render(
                spec,
                [{"audio_path": str(voice_wav)}],
                _NoopMaster(),
                [],
                tmp_path / "r_a",
                tmp_path / "r_a" / "m.m4a",
                assets_root=empty_assets,
                word_timeline={"words": [{"word": "تست", "start_ms": 200, "end_ms": 400}]},
            )
    assert mix_calls_a == 1
    assert any("align_boom" in rec.message for rec in caplog.records)

    # Case B: mix_sfx_bus fails -> NOT swallowed/retried by alignment fallback; called ONCE.
    mix_calls_b = 0

    def _failing_mix(*_args: Any, **_kwargs: Any) -> Path:
        nonlocal mix_calls_b
        mix_calls_b += 1
        raise RuntimeError("disk_full")

    with monkeypatch.context() as mp:
        mp.setattr(runner_mod, "mix_sfx_bus", _failing_mix)
        with pytest.raises(PipelineExecutionError) as err:
            _master_live_audio_for_render(
                spec,
                [{"audio_path": str(voice_wav)}],
                _NoopMaster(),
                [],
                tmp_path / "r_b",
                tmp_path / "r_b" / "m.m4a",
                assets_root=empty_assets,
                word_timeline={"words": [{"word": "تست", "start_ms": 200, "end_ms": 400}]},
            )
    assert err.value.code == "audio_master_failed"
    assert mix_calls_b == 1


def test_l2_foley_atomic_writer_rejects_symlink_and_cleans_temp_on_base_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    victim = tmp_path / "victim.wav"
    victim.write_bytes(b"DO_NOT_OVERWRITE")
    symlink_out = tmp_path / "link.wav"
    symlink_out.symlink_to(victim)

    with pytest.raises(ValueError, match="symlink"):
        synthesize_foley_wav("whoosh_fast", symlink_out, seed=42)
    assert victim.read_bytes() == b"DO_NOT_OVERWRITE"

    # BaseException (KeyboardInterrupt) during os.replace cleans up temporary file.
    out_dir = tmp_path / "kb_interrupt"
    out_dir.mkdir()
    monkeypatch.setattr(
        foley_mod.os,
        "replace",
        lambda _src, _dst: (_ for _ in ()).throw(KeyboardInterrupt("abort")),
    )
    with pytest.raises(KeyboardInterrupt):
        synthesize_foley_wav("whoosh_fast", out_dir / "out.wav", seed=42)
    assert list(out_dir.iterdir()) == []


def test_l3_manifest_bool_none_whitespace_and_mtime_cache_invalidation(tmp_path: Path) -> None:
    # Whitespace handling is strictly consistent between get_sfx_manifest_entry & synthesize.
    assert get_sfx_manifest_entry(" whoosh_fast ") is None
    with pytest.raises(ValueError, match="Invalid audio asset_id"):
        synthesize_foley_wav(" whoosh_fast ", tmp_path / "ws.wav")

    # Custom manifest bool/None duration_ms & transient_peak_offset_ms raise ValueError.
    for field, bad_val in (
        ("duration_ms", True),
        ("duration_ms", False),
        ("duration_ms", None),
        ("transient_peak_offset_ms", True),
        ("transient_peak_offset_ms", False),
        ("transient_peak_offset_ms", None),
    ):
        m_path = tmp_path / f"bad_{field}_{bad_val}.json"
        item = {
            "id": "custom_hit",
            "category": "impacts",
            "synth_kind": "pop_click",
            "duration_ms": 200,
            "transient_peak_offset_ms": 20,
            "params": {},
        }
        item[field] = bad_val
        m_path.write_text(json.dumps({"items": [item]}), encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            synthesize_foley_wav("custom_hit", tmp_path / "out.wav", manifest_path=m_path)

    # Cache invalidation: editing custom manifest on disk never serves stale cached entries.
    dyn_manifest = tmp_path / "dynamic_manifest.json"
    base_item = {
        "id": "dyn_pop",
        "category": "ui_pops",
        "synth_kind": "pop_click",
        "duration_ms": 200,
        "transient_peak_offset_ms": 20,
        "params": {},
    }
    dyn_manifest.write_text(json.dumps({"items": [base_item]}), encoding="utf-8")
    e1 = get_sfx_manifest_entry("dyn_pop", manifest_path=dyn_manifest)
    assert e1 is not None and e1["duration_ms"] == 200

    updated_item = dict(base_item, duration_ms=340, note="updated")
    dyn_manifest.write_text(json.dumps({"items": [updated_item]}), encoding="utf-8")
    st = dyn_manifest.stat()
    os.utime(dyn_manifest, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    e2 = get_sfx_manifest_entry("dyn_pop", manifest_path=dyn_manifest)
    assert e2 is not None and e2["duration_ms"] == 340


def test_l4_finite_clamp_js_matches_js_number_semantics() -> None:
    samples: list[Any] = [
        "1_000",
        "1_2.3_4",
        "0x100",
        "0X1a",
        "+0x10",
        "-0x10",
        "0b1010",
        "0B1111",
        "0o77",
        "0O10",
        "۱۲۳",
        "inf",
        "Infinity",
        "-Infinity",
        "NaN",
        "",
        "   ",
        ".5",
        "5.",
        "-12.5",
        "+42",
        "1e2",
        "1e999",
        "0x" + "f" * 400,
        " 250 ",
        True,
        False,
        None,
        123,
        -50,
        9999,
    ]
    # Direct Python checks even without Node.
    assert _finite_clamp_js("1_000", 0.0, 5000.0, -1.0) == -1.0
    assert _finite_clamp_js("0x100", 0.0, 5000.0, -1.0) == 256.0
    assert _finite_clamp_js("+0x10", 0.0, 5000.0, -1.0) == -1.0
    assert _finite_clamp_js("0b1010", 0.0, 5000.0, -1.0) == 10.0
    assert _finite_clamp_js("0o77", 0.0, 5000.0, -1.0) == 63.0
    assert _finite_clamp_js("۱۲۳", 0.0, 5000.0, -1.0) == -1.0

    if NODE_BIN is not None:
        sp_uri = (REPO_ROOT / "renderer" / "engine" / "safe_props.mjs").as_uri()
        script = (
            f"import {{ finiteClamp }} from {json.dumps(sp_uri)};\n"
            f"const vals = {json.dumps(samples)};\n"
            "console.log(JSON.stringify(vals.map((v) => finiteClamp(v, 0, 5000, -1))));\n"
        )
        res = subprocess.run(  # noqa: S603
            [NODE_BIN, "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        js_out = json.loads(res.stdout)
        for val, js_res in zip(samples, js_out, strict=True):
            py_res = _finite_clamp_js(val, 0.0, 5000.0, -1.0)
            assert py_res == float(js_res), f"Mismatch for {val!r}: py={py_res} vs js={js_res}"


def test_l5_master_window_and_spectral_carve_validation() -> None:
    for bad_windows in (
        [(True, 500)],
        [(0, False)],
        [{"start_ms": True, "end_ms": 500}],
        [{"start_ms": 0, "end_ms": False}],
        [{"start_ms": None, "end_ms": 500}],
    ):
        with pytest.raises(ValueError):
            merge_narration_duck_windows(bad_windows)  # type: ignore[arg-type]

    for bad_bands in (
        [(True, -3.0)],
        [(500, False)],
        [(19, -3.0)],
        [(22001, -3.0)],
        [(500, 0.5)],
        [(500, -24.5)],
        [(500, float("nan"))],
    ):
        with pytest.raises(ValueError):
            build_spectral_carve_eq_filter(bad_bands)  # type: ignore[arg-type]

    # Boundary valid values pass.
    eq = build_spectral_carve_eq_filter([(20, -24.0), (22000, 0.0)])
    assert eq == "equalizer=f=20:t=q:w=2.87:g=-24.0,equalizer=f=22000:t=q:w=2.87:g=0.0"

    # Bool inside build_4bus_bgm_enhancements carve_bands also rejected.
    master = FfmpegTwoPassAudioMaster()
    with pytest.raises(ValueError, match="boolean"):
        master.build_4bus_bgm_enhancements(carve_bands=[(500, False)])  # type: ignore[list-item]
