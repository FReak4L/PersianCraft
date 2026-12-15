"""Tests for Phase 2 C2b: Offline Foley Synth, 48-SFX Manifest, Mastering Profiles & Playbook."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import struct
import subprocess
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
)
from persiancraft.pipeline.runner import PipelineExecutionError, _master_live_audio_for_render
from persiancraft.providers.audio import master as master_mod
from persiancraft.providers.audio.foley_synth import (
    FOLEY_CHANNELS,
    FOLEY_SAMPLE_RATE_HZ,
    SUPPORTED_SYNTH_KINDS,
    compute_footfall_plants_ms,
    get_sfx_manifest_entry,
    load_sfx_manifest,
    synthesize_foley_wav,
)
from persiancraft.providers.audio.master import (
    MASTERING_PROFILES,
    FfmpegTwoPassAudioMaster,
    resolve_mastering_profile,
)
from persiancraft.providers.audio.sfx_bus import (
    align_and_mix_sfx_bus,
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

    cached_foley = render_dir / "foley_cache" / "whoosh_fast.wav"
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
    assert not (vault_render / "foley_cache" / "whoosh_fast.wav").exists()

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
