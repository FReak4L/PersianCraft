"""Offline zero-spend unit & integration tests for PersianCraft Studio v8.0 Wave 1 upgrades."""

from __future__ import annotations

import asyncio
import json
import math
import random
import shutil
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.domain import (
    BeatSpec,
    JobStage,
    ProjectMeta,
    ProjectSpecV1,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.pipeline.media_qa import (
    MIN_POSTER_LUMA,
    MediaExpectations,
    detect_tts_stutter_ncc,
    measure_plate_motion_yavg,
    measure_poster_luma,
    run_media_qa,
)
from persiancraft.providers.audio import master as master_mod
from persiancraft.providers.audio.master import (
    build_spectral_carve_eq_filter,
    compute_voice_spectral_carve_bands,
    merge_narration_duck_windows,
)
from persiancraft.providers.audio.sfx_bus import (
    detect_drum_onsets_pcm16,
    pocket_lock_sfx_cues,
)
from persiancraft.providers.audio.viseme_lipsync import (
    VISEME_SHAPES,
    build_viseme_timeline_from_words,
    extract_visemes_from_pcm16,
    optimize_viseme_cues,
)
from persiancraft.providers.director.adapters import (
    proofread_draft_beats_batched,
    salvage_json_payload,
)
from persiancraft.providers.persian_nlp.adapters import (
    PERSIAN_TTS_DELIVERY_TRAPS,
    lint_persian_tts_delivery,
)
from persiancraft.providers.render.ass_captions import (
    build_ass_subtitles,
    close_caption_micro_gaps,
    split_caption_chunks_semantic,
)
from persiancraft.providers.render.pictex_pill import (
    build_pictex_pill_stream_plan,
    render_rtl_pill_caption_png,
)
from persiancraft.providers.voice.local_fallbacks import (
    _TINY_AVA_IPA_SYMBOLS,
    _TINY_AVA_IPA_VOCAB,
    SileroVadSegmenter,
    _tokenize_for_tiny_ava,
    map_persian_to_tiny_ava_ipa_tokens,
    preserve_torch_num_threads,
    trim_outer_speech_edges,
)
from persiancraft.workers.mms_align import (
    ctc_viterbi_align,
    evaluate_alignment_sentinel,
    fix_monotonic_timestamps_lis,
    fix_word_timeline_monotonic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _floats_to_pcm16(samples: list[float]) -> bytes:
    ints = [max(-32768, min(32767, round(max(-1.0, min(1.0, s)) * 32767.0))) for s in samples]
    return struct.pack(f"<{len(ints)}h", *ints)


def _write_pcm16_wav(
    path: Path, samples: list[float], sample_rate: int = 16000, channels: int = 1
) -> Path:
    if channels == 1:
        raw = _floats_to_pcm16(samples)
    else:
        interleaved: list[float] = []
        for s in samples:
            interleaved.extend([s] * channels)
        raw = _floats_to_pcm16(interleaved)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)
    return path


# ---------------------------------------------------------------------------
# 1. Silero VAD Hysteresis + Pad + Max-Duration Split + Click-Immune Outer Trim
# ---------------------------------------------------------------------------


def test_silero_vad_hysteresis_pad_and_max_speech_split() -> None:
    sr = 16000

    class _FakeSileroSession:
        def __init__(self, probs: list[float]) -> None:
            self._probs = probs
            self._idx = 0

        def run(self, _outputs: Any, _feeds: dict[str, Any]) -> list[Any]:
            val = self._probs[min(self._idx, len(self._probs) - 1)]
            self._idx += 1
            return [[val], [[[0.0] * 128], [[0.0] * 128]]]

    # 20 frames @ 32 ms = 640 ms; frames 2-4 strong, 5-6 Persian voiceless tail (0.42),
    # frames 7-10 silence, frames 11-16 strong.
    probs = [
        0.1, 0.1, 0.8, 0.85, 0.78, 0.42, 0.40, 0.1, 0.1, 0.1,
        0.1, 0.82, 0.9, 0.85, 0.75, 0.41, 0.1, 0.1, 0.1, 0.1,
    ]
    pcm = _floats_to_pcm16([0.0] * (len(probs) * 512))

    seg_single = SileroVadSegmenter()
    seg_single._session = _FakeSileroSession(probs)
    single = seg_single.detect_speech_segments(
        pcm, sample_rate=sr, speech_threshold=0.5, min_speech_ms=50, min_silence_ms=100
    )

    seg_hyst = SileroVadSegmenter()
    seg_hyst._session = _FakeSileroSession(probs)
    hyst = seg_hyst.detect_speech_segments(
        pcm,
        sample_rate=sr,
        speech_threshold=0.5,
        neg_threshold=0.35,
        speech_pad_ms=40,
        min_speech_ms=50,
        min_silence_ms=100,
    )
    assert len(single) == 2
    assert len(hyst) == 2
    # Hysteresis + pad retains the voiceless tail (frames 5-6) that single-threshold clipped.
    assert hyst[0]["end_ms"] > single[0]["end_ms"] + 60
    # Midpoint reconciliation prevents overlapping padded spans.
    assert hyst[0]["end_ms"] <= hyst[1]["start_ms"]

    # RMS fallback: test max_speech_duration_s splitting at interior quiet dip + pad reconciliation.
    # 1.2 s audio: 0..480ms loud, 480..540ms quiet dip (still above exit), 540..1200ms loud.
    rms_samples = (
        [0.25 * math.sin(2 * math.pi * 300 * i / sr) for i in range(int(sr * 0.48))]
        + [0.025 * math.sin(2 * math.pi * 300 * i / sr) for i in range(int(sr * 0.06))]
        + [0.25 * math.sin(2 * math.pi * 300 * i / sr) for i in range(int(sr * 0.66))]
    )
    seg_rms = SileroVadSegmenter()
    split_segs = seg_rms.detect_speech_segments(
        _floats_to_pcm16(rms_samples),
        sample_rate=sr,
        threshold_rms=0.02,
        speech_threshold=0.5,
        neg_threshold=0.3,
        speech_pad_ms=25,
        max_speech_duration_s=0.65,
        min_speech_ms=90,
        min_silence_ms=150,
    )
    assert len(split_segs) >= 2
    assert all(
        split_segs[i]["end_ms"] <= split_segs[i + 1]["start_ms"]
        for i in range(len(split_segs) - 1)
    )

    with pytest.raises(ValueError, match="neg_threshold"):
        seg_rms.detect_speech_segments(pcm, neg_threshold=0.9, speech_threshold=0.5)
    with pytest.raises(ValueError, match="speech_pad_ms"):
        seg_rms.detect_speech_segments(pcm, speech_pad_ms=-1)
    with pytest.raises(ValueError, match="max_speech_duration_s"):
        seg_rms.detect_speech_segments(pcm, max_speech_duration_s=0.0)


def test_trim_outer_speech_edges_and_preserve_torch_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sr = 16000
    # 200ms silence + 20ms click + 500ms silence + 300ms speech + 500ms internal pause
    # + 250ms speech + 400ms trailing silence.
    audio = (
        [0.0] * int(sr * 0.2)
        + [0.4] * int(sr * 0.02)
        + [0.0] * int(sr * 0.5)
        + [0.25 * math.sin(2 * math.pi * 400 * i / sr) for i in range(int(sr * 0.3))]
        + [0.0] * int(sr * 0.5)
        + [0.25 * math.sin(2 * math.pi * 500 * i / sr) for i in range(int(sr * 0.25))]
        + [0.0] * int(sr * 0.4)
    )
    start_s, end_s = trim_outer_speech_edges(
        _floats_to_pcm16(audio), sr, pad_ms=20, edge_merge_gap_ms=350, min_outer_speech_ms=80
    )
    # Leading click at 200ms is ignored; trim starts near 720ms - 20ms = 700ms.
    assert 0.65 * sr <= start_s <= 0.75 * sr
    # Internal 500ms pause is preserved; trim ends near 1.77s + 20ms = 1.79s.
    assert 1.74 * sr <= end_s <= 1.85 * sr
    assert trim_outer_speech_edges([], sr) == (0, 0)
    assert trim_outer_speech_edges([0.0] * 320, sr) == (0, 0)
    assert trim_outer_speech_edges([0.0] * 320, sr, threshold_rms=0.0) == (0, 320)

    # Very short utterance fallback (shorter than min_outer_speech_ms -> keep longest run)
    tiny = [0.0] * 800 + [0.3] * 320 + [0.0] * 800
    ts0, ts1 = trim_outer_speech_edges(tiny, sr, min_outer_speech_ms=80)
    assert ts1 > ts0

    with pytest.raises(ValueError):
        trim_outer_speech_edges(tiny, 0)
    with pytest.raises(ValueError):
        trim_outer_speech_edges(tiny, sr, edge_merge_gap_ms=-5)

    # preserve_torch_num_threads restores threads without eagerly importing torch
    state = {"threads": 4}
    fake_torch = types.SimpleNamespace(
        get_num_threads=lambda: state["threads"],
        set_num_threads=lambda n: state.__setitem__("threads", n),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with preserve_torch_num_threads():
        fake_torch.set_num_threads(1)
        assert state["threads"] == 1
    assert state["threads"] == 4


# ---------------------------------------------------------------------------
# 2. Tiny Ava v2 84-Symbol IPA Vocabulary & Vowel/Ezafe Stress Frontend
# ---------------------------------------------------------------------------


def test_tiny_ava_v2_ipa_mapping_and_auto_vocab_detection() -> None:
    assert len(_TINY_AVA_IPA_SYMBOLS) == 84
    assert _TINY_AVA_IPA_VOCAB["<bos>"] == 1
    assert _TINY_AVA_IPA_VOCAB["<eos>"] == 2
    assert _TINY_AVA_IPA_VOCAB["<sp>"] == 3
    assert _TINY_AVA_IPA_VOCAB["ɑ"] == 83

    # Raw Persian with explicit Ezafe kasra + he-ye Ezafe (ۀ)
    words, token_ids, stress_ids, spans = map_persian_to_tiny_ava_ipa_tokens("کتابِ خانهٔ بزرگ")
    assert len(words) == 3
    assert len(token_ids) == len(stress_ids)
    assert token_ids[0] == _TINY_AVA_IPA_VOCAB["<bos>"]
    assert token_ids[-1] == _TINY_AVA_IPA_VOCAB["<eos>"]
    assert _TINY_AVA_IPA_VOCAB["<unk>"] not in token_ids
    # Ezafe stress=2 and stem primary stress=1 must both appear.
    assert 1 in stress_ids
    assert 2 in stress_ids
    assert len(spans) == 3

    # ByT5 repr1 mode with glottal drop + digraphs + -e/-ye Ezafe
    r_words, r_toks, r_stress, _ = map_persian_to_tiny_ava_ipa_tokens(
        "?AftAb-e Sahr-ye bozorg", is_repr1=True
    )
    assert len(r_words) == 3
    assert _TINY_AVA_IPA_VOCAB["ʃ"] in r_toks
    assert _TINY_AVA_IPA_VOCAB["ɑ"] in r_toks
    assert r_stress.count(2) == 2  # both Ezafe vowels tagged with stress=2
    assert r_stress.count(1) == 3  # each stem last vowel tagged with stress=1

    # _tokenize_for_tiny_ava auto-routes IPA vocab vs legacy grapheme vocab
    _, ipa_toks, ipa_stress, _ = _tokenize_for_tiny_ava("موتور جت", vocab=_TINY_AVA_IPA_VOCAB)
    assert ipa_toks[0] == _TINY_AVA_IPA_VOCAB["<bos>"]
    assert 1 in ipa_stress
    _, legacy_toks, legacy_stress, _ = _tokenize_for_tiny_ava("موتور جت")
    assert legacy_toks[0] != _TINY_AVA_IPA_VOCAB["<bos>"]
    assert legacy_stress[-1] == 1


# ---------------------------------------------------------------------------
# 3. 2-Bit Diagonal-Banded CTC Viterbi + Wildcard <star> + LIS + Sentinel
# ---------------------------------------------------------------------------


def test_ctc_viterbi_2bit_banded_star_lis_and_sentinel() -> None:
    vocab_size = 32
    t_len = 80
    frames = [[-5.0] * vocab_size for _ in range(t_len)]
    for t in range(t_len):
        frames[t][0] = 0.0
    # Peak "a" (id=4) around frames 10..20, "b" (id=16) around 50..60
    vocab = {"<blank>": 0, "<unk>": 3, "a": 4, "b": 16}
    for t in range(10, 20):
        frames[t][4] = 4.0
    for t in range(50, 60):
        frames[t][16] = 4.0

    aligned = ctc_viterbi_align(
        frames,
        ["آ", "ب"],
        romanized_words=["a", "b"],
        audio_duration_ms=4000,
        vocab=vocab,
    )
    assert len(aligned) == 2
    assert 400 <= aligned[0]["start_ms"] <= 700
    assert 2400 <= aligned[1]["start_ms"] <= 2700

    # Wildcard <star> token absorbs untranscribed noise between words cleanly and follows logits
    # (sharply separated peaks: "a" near frames 4..10, "b" near frames 68..75 != proportional split)
    star_frames = [[-6.0] * vocab_size for _ in range(t_len)]
    for t in range(t_len):
        star_frames[t][0] = 0.0
    for t in range(4, 10):
        star_frames[t][4] = 6.0
    for t in range(68, 75):
        star_frames[t][16] = 6.0
    aligned_star = ctc_viterbi_align(
        star_frames,
        ["آ", "*", "ب"],
        romanized_words=["a", "*", "b"],
        audio_duration_ms=4000,
        vocab=vocab,
        star_token_id=99,
    )
    assert len(aligned_star) == 3
    assert aligned_star[0]["end_ms"] <= 700
    assert aligned_star[2]["start_ms"] >= 3200
    assert aligned_star[0]["end_ms"] <= aligned_star[1]["start_ms"] <= aligned_star[2]["start_ms"]

    # Passing star_token_id equal to an ordinary vocab ID never scores ordinary tokens as stars
    ord_frames = [[-6.0] * vocab_size for _ in range(3)]
    ord_frames[0][0] = 6.0
    ord_frames[1][4] = 6.0
    ord_frames[2][0] = 6.0
    ord_aligned = ctc_viterbi_align(
        ord_frames,
        ["آ"],
        romanized_words=["a"],
        audio_duration_ms=300,
        vocab=vocab,
        star_token_id=4,
    )
    assert ord_aligned == [{"word": "آ", "start_ms": 100, "end_ms": 200}]

    # Over-budget check runs BEFORE repeat-shortage fallback to preserve fallback provenance
    from persiancraft.workers.mms_align import MmsCtcBudgetExceededError

    with pytest.raises(MmsCtcBudgetExceededError):
        ctc_viterbi_align(
            [[0.0] * vocab_size for _ in range(2)],
            ["آ", "آ"],
            romanized_words=["a", "a"],
            audio_duration_ms=1000,
            vocab=vocab,
            max_dp_cells=9,
        )

    # Adjacent repeated tokens require T >= L + R; shorter T triggers proportional fallback
    short_frames = [[0.0] * vocab_size for _ in range(2)]
    fallback = ctc_viterbi_align(
        short_frames,
        ["aa"],
        romanized_words=["aa"],
        audio_duration_ms=1000,
        vocab=vocab,
    )
    assert fallback == [{"word": "aa", "start_ms": 0, "end_ms": 1000}]

    # LIS monotonic timestamp repair (Qwen3-ASR)
    corrupted = [0, 400, 900, 5000, 1200, 1500, 1800]
    repaired = fix_monotonic_timestamps_lis(corrupted)
    assert repaired == sorted(repaired)
    assert repaired[3] == 1050
    assert fix_monotonic_timestamps_lis([500]) == [500]

    repaired_words = fix_word_timeline_monotonic(
        [
            {"word": "یک", "start_ms": 0, "end_ms": 400},
            {"word": "دو", "start_ms": 2500, "end_ms": 700},
            {"word": "سه", "start_ms": 800, "end_ms": 1200},
        ],
        audio_duration_ms=1200,
    )
    assert all(
        repaired_words[i]["start_ms"]
        <= repaired_words[i]["end_ms"]
        <= repaired_words[i + 1]["start_ms"]
        for i in range(len(repaired_words) - 1)
    )

    # CrispASR 7-check collapse sentinel
    ok_res = evaluate_alignment_sentinel(
        [
            {"start_ms": 0, "end_ms": 500},
            {"start_ms": 520, "end_ms": 1100},
            {"start_ms": 1150, "end_ms": 1800},
            {"start_ms": 1850, "end_ms": 2500},
        ],
        audio_duration_ms=2600,
    )
    assert ok_res["ok"] is True
    assert ok_res["flags"] == []

    assert evaluate_alignment_sentinel([], audio_duration_ms=1000)["flags"] == ["empty_alignment"]
    bad_res = evaluate_alignment_sentinel(
        [(0, 0), (0, 0), (0, 10), (0, 15000), (50, 40)],
        audio_duration_ms=30000,
    )
    assert bad_res["ok"] is False
    joined = " ".join(bad_res["flags"])
    assert "zero_dur_collapse" in joined
    assert "single_frame_pileup" in joined
    assert "edge_clamp_collapse" in joined
    assert "extreme_duration_outlier" in joined


# ---------------------------------------------------------------------------
# 4. Gate 4 Zero-Model QA: Stutter NCC, Dead-Plate Motion, Poster Luma
# ---------------------------------------------------------------------------


def test_detect_tts_stutter_ncc_clean_vs_stuttered_and_wav(tmp_path: Path) -> None:
    sr = 16000
    rng = random.Random(42)  # noqa: S311 - deterministic synthetic audio fixture
    clean: list[float] = []
    for _ in range(18):
        n = int(sr * rng.uniform(0.14, 0.20))
        f1 = rng.choice([210.0, 480.0, 1080.0, 2350.0])
        f2 = rng.choice([240.0, 510.0, 1150.0, 2450.0])
        peak_pos = rng.uniform(0.2, 0.8)
        for i in range(n):
            u = i / n
            env = math.exp(-((u - peak_pos) ** 2) / 0.08)
            tone = math.sin(2 * math.pi * f1 * i / sr) + 0.5 * math.sin(2 * math.pi * f2 * i / sr)
            clean.append(0.3 * env * tone)

    assert detect_tts_stutter_ncc(clean, sample_rate=sr) == []

    stuttered = list(clean)
    chunk_len = int(sr * 0.16)
    syll = [
        0.35
        * math.sin(math.pi * (i / chunk_len))
        * (
            math.sin(2 * math.pi * (220.0 if i < chunk_len // 2 else 1100.0) * i / sr)
            + 0.4 * math.sin(2 * math.pi * (2400.0 if i > chunk_len // 3 else 480.0) * i / sr)
        )
        for i in range(chunk_len)
    ]
    base = int(sr * 1.2)
    stuttered[base : base + chunk_len] = syll
    stuttered[base + chunk_len : base + 2 * chunk_len] = syll

    hits_pcm = detect_tts_stutter_ncc(_floats_to_pcm16(stuttered), sample_rate=sr)
    assert len(hits_pcm) >= 1
    assert any(1050 <= h["start_ms"] <= 1350 and h["ncc"] >= 0.97 for h in hits_pcm)

    wav_path = _write_pcm16_wav(
        tmp_path / "stutter_stereo.wav", stuttered, sample_rate=sr, channels=2
    )
    hits_wav = detect_tts_stutter_ncc(wav_path)
    assert len(hits_wav) >= 1


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_media_qa_motion_yavg_poster_luma_and_wiring(tmp_path: Path) -> None:
    moving_mp4 = tmp_path / "moving.mp4"
    dead_black_mp4 = tmp_path / "dead_black.mp4"
    clean_wav = _write_pcm16_wav(tmp_path / "clean.wav", [0.0] * 16000, sample_rate=16000)

    ffmpeg_bin = shutil.which("ffmpeg")
    assert ffmpeg_bin is not None
    subprocess.run(  # noqa: S603 - fixed local test fixture argv
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=1.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(moving_mp4),
        ],
        check=True,
        timeout=20,
    )
    subprocess.run(  # noqa: S603 - fixed local test fixture argv
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=black:size=320x240:rate=25:duration=1.5",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(dead_black_mp4),
        ],
        check=True,
        timeout=20,
    )

    m_mov = measure_plate_motion_yavg(moving_mp4)
    m_dead = measure_plate_motion_yavg(dead_black_mp4)
    assert m_mov["mean_yavg"] > 1.0
    assert m_dead["mean_yavg"] < 0.05

    p_mov = measure_poster_luma(moving_mp4)
    p_black = measure_poster_luma(dead_black_mp4)
    assert p_mov["poster_luma"] >= MIN_POSTER_LUMA
    assert p_black["poster_luma"] < MIN_POSTER_LUMA

    # Full run_media_qa opt-in wiring check
    pass_receipt = run_media_qa(
        moving_mp4,
        MediaExpectations(
            width=320,
            height=240,
            fps=25.0,
            duration_s=1.5,
            require_audio=False,
            forbid_audio=True,
            require_bt709=False,
            min_motion_yavg=0.5,
            min_poster_luma=MIN_POSTER_LUMA,
            check_tts_stutter=True,
            tts_stutter_audio_path=clean_wav,
        ),
    )
    by_id = {c["id"]: c for c in pass_receipt["checks"]}
    assert by_id["plate_motion_yavg"]["pass"] is True
    assert by_id["poster_luma"]["pass"] is True
    assert by_id["tts_stutter_hits"]["pass"] is True

    fail_receipt = run_media_qa(
        dead_black_mp4,
        MediaExpectations(
            width=320,
            height=240,
            fps=25.0,
            duration_s=1.5,
            require_audio=False,
            forbid_audio=True,
            require_bt709=False,
            min_motion_yavg=0.5,
            min_poster_luma=MIN_POSTER_LUMA,
        ),
    )
    f_by_id = {c["id"]: c for c in fail_receipt["checks"]}
    assert f_by_id["plate_motion_yavg"]["pass"] is False
    assert f_by_id["poster_luma"]["pass"] is False


# ---------------------------------------------------------------------------
# 5. Persian tts-director 18-Trap Linter, JSON Salvage, Semantic Subtitles, Skia Karaoke
# ---------------------------------------------------------------------------


def test_persian_tts_delivery_linter_18_traps_and_tags() -> None:
    assert len(PERSIAN_TTS_DELIVERY_TRAPS) == 18
    clean = lint_persian_tts_delivery(
        "موتور جت هوا را فشرده می‌کند. سپس سوخت تزریق می‌شود. فشار به چهل بار می‌رسد. "
        "[calm] نتیجه خارق‌العاده است.",
        duration_s=8.5,
    )
    assert clean["ok"] is True
    assert clean["errors"] == []
    assert clean["traps"] == []

    bad = lint_persian_tts_delivery(
        "[music] [خنده] [warm] [fast] [sigh] بالاخره فوق العاده و حتی بِلاخَره شد هاهاها وااای!",
        display_text="بالاخره فوق‌العاده شد",
        duration_s=1.0,
    )
    assert bad["ok"] is False
    trap_words = {t["word"] for t in bad["traps"]}
    assert {"بالاخره", "فوق‌العاده", "حتی"} <= trap_words
    err_blob = " ".join(bad["errors"])
    assert "persian_alef_vowel_error" in err_blob
    assert "persian_script_audio_tag" in err_blob
    assert "staging_audio_tag_forbidden" in err_blob
    assert "stacked_audio_tags" in err_blob
    assert "audio_tag_density_exceeded" in err_blob
    warn_blob = " ".join(bad["warnings"])
    assert "written_laughter_detected" in warn_blob
    assert "stretched_vowel_detected" in warn_blob
    assert "persian_cps_out_of_range" in warn_blob


def test_salvage_json_payload_and_proofreader_integration() -> None:
    assert salvage_json_payload('```json\n[{"id": "b1",},]\n```') == [{"id": "b1"}]
    assert salvage_json_payload(
        'Here is output:\n{"a": 1, "b": "ok",}\nThanks!'
    ) == {"a": 1, "b": "ok"}
    # Truncated top-level array recovers completed element(s)
    trunc_arr = '[{"id": "b1", "text": "سلام"}, {"id": "b2", "text": "ناق'
    assert salvage_json_payload(trunc_arr) == [{"id": "b1", "text": "سلام"}]
    # Truncated object closes string & braces
    assert salvage_json_payload('{"status": "ok", "msg": "cut') == {"status": "ok", "msg": "cut"}
    with pytest.raises(ValueError):
        salvage_json_payload("no json here")

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="test_salvage", title="تست", lang="fa"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                display_text="تست اولیه",
                tts_text="تست اولیه",
                scene_type="blueprint_puppet",
                duration_estimate_ms=2000,
            )
        ],
    )
    fenced_resp = (
        '```json\n[{"id": "b1", "display_text": "تست اصلاح‌شده", '
        '"tts_text": "تست اصلاح‌شده",}]\n```'
    )
    updated, notes = asyncio.run(
        proofread_draft_beats_batched(
            spec,
            enabled=True,
            stage=JobStage.DRAFT,
            proofreader_fn=lambda _batch: fenced_resp,
        )
    )
    assert updated.beats[0].display_text == "تست اصلاح‌شده"
    assert any("proofread.b1" in n for n in notes)


def test_semantic_caption_split_micro_gaps_and_rtl_invariant() -> None:
    words = [
        {"word": "موتور", "start_ms": 0, "end_ms": 300},
        {"word": "جت", "start_ms": 320, "end_ms": 580},
        {"word": "هوا", "start_ms": 600, "end_ms": 850},
        {"word": "را", "start_ms": 870, "end_ms": 1000},
        {"word": "می‌کشد،", "start_ms": 1020, "end_ms": 1400},
        {"word": "اما", "start_ms": 1950, "end_ms": 2200},
        {"word": "فشار", "start_ms": 2230, "end_ms": 2550},
        {"word": "بالا", "start_ms": 2580, "end_ms": 2900},
        {"word": "می‌رود", "start_ms": 2930, "end_ms": 3300},
    ]
    chunks = split_caption_chunks_semantic(words, max_words=5, max_chars=30, max_duration_ms=2500)
    assert len(chunks) == 2
    assert chunks[0][-1]["word"] == "می‌کشد،"
    assert chunks[1][0]["word"] == "اما"
    # charsOnly zero-mutation invariant
    assert [w["word"] for ch in chunks for w in ch] == [w["word"] for w in words]

    closed = close_caption_micro_gaps(
        [(0, 900, "موتور جت"), (1250, 2100, "فشار بالا"), (3600, 4400, "احتراق")],
        max_gap_ms=1000,
    )
    assert closed[0][1] == 1250
    assert closed[1][1] == 2100  # 1500ms gap preserved

    # RTL libass invariant: never emit mid-line {\c} inside Persian ASS lines
    tl = WordTimelineV1(
        words=[
            WordTiming(word="موتور", display_word="موتور", start_ms=0, end_ms=400),
            WordTiming(word="جت", display_word="جت", start_ms=420, end_ms=800),
        ],
        total_duration_ms=1000,
        source_aligner="test",
    )
    ass_graph = {
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "total_duration_ms": 1000,
        "safe_area": {"x": 60, "y": 120, "width": 960, "height": 1560},
    }
    ass_text = build_ass_subtitles(tl, ass_graph, highlight_active_word=True)
    dialogue_lines = [ln for ln in ass_text.splitlines() if ln.startswith("Dialogue:")]
    assert dialogue_lines
    assert all("{\\c" not in ln for ln in dialogue_lines)


def test_pictex_pill_cursive_safe_single_rtl_paragraph_karaoke() -> None:
    recorded_ops: list[tuple[str, Any]] = []

    class _FakeTextStyle:
        def __init__(self) -> None:
            self.size = 0.0
            self.color: Any = None

        def setFontSize(self, sz: float) -> None:
            self.size = sz

        def setColor(self, c: Any) -> None:
            self.color = c

    class _FakeParagraph:
        Height = 44.0

        def layout(self, _w: float) -> None:
            pass

        def paint(self, _canvas: Any, _x: float, _y: float) -> None:
            pass

    class _FakeBuilder:
        def pushStyle(self, st: Any) -> None:
            recorded_ops.append(("push", (st.size, st.color)))

        def pop(self) -> None:
            recorded_ops.append(("pop", None))

        def addText(self, txt: str) -> None:
            recorded_ops.append(("text", txt))

        def Build(self) -> _FakeParagraph:
            return _FakeParagraph()

    class _FakeParagraphStyle:
        def setTextDirection(self, d: Any) -> None:
            recorded_ops.append(("dir", d))

        def setTextAlign(self, a: Any) -> None:
            recorded_ops.append(("align", a))

    class _FakeSurface:
        def __init__(self, _w: int, _h: int) -> None:
            pass

        def getCanvas(self) -> Any:
            return types.SimpleNamespace(clear=lambda *_: None, drawRRect=lambda *_: None)

        def makeImageSnapshot(self) -> Any:
            # Minimal valid PNG magic bytes
            return types.SimpleNamespace(
                encodeToData=lambda: b"\x89PNG\r\n\x1a\n" + bytes(recorded_ops.__len__() % 250)
            )

    fake_skia = types.SimpleNamespace(
        Surface=_FakeSurface,
        Color=lambda r, g, b, a=255: (r, g, b, a),
        Color4f=lambda *args: args,
        Rect=types.SimpleNamespace(MakeXYWH=lambda *args: args),
        RRect=types.SimpleNamespace(MakeRectXY=lambda *args: args),
        Paint=types.SimpleNamespace(
            __call__=lambda *_, **__: object(),
            kStroke_Style=1,
        ),
        Unicodes=types.SimpleNamespace(ICU=types.SimpleNamespace(Make=lambda: object())),
        textlayout=types.SimpleNamespace(
            ParagraphStyle=_FakeParagraphStyle,
            TextDirection=types.SimpleNamespace(kRtl="kRtl"),
            TextAlign=types.SimpleNamespace(kCenter="kCenter"),
            TextStyle=_FakeTextStyle,
            FontCollection=lambda: types.SimpleNamespace(),
            ParagraphBuilder=types.SimpleNamespace(make=lambda _ps, _fc, _u: _FakeBuilder()),
        ),
    )
    # Paint is instantiated directly as skia.Paint(...)
    fake_paint_cls = type(
        "FakePaint", (), {"kStroke_Style": 1, "__init__": lambda self, **kw: None}
    )
    fake_skia.Paint = fake_paint_cls

    png = render_rtl_pill_caption_png(
        "موتور جت سریع",
        width=600,
        height=120,
        active_word_index=1,
        skia_module=fake_skia,
    )
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    # Verify single RTL paragraph with color-only span switch & restored suffix
    assert ("dir", "kRtl") in recorded_ops
    text_parts = [val for op, val in recorded_ops if op == "text"]
    assert "".join(text_parts) == "موتور جت سریع"
    assert text_parts == ["موتور ", "جت", " سریع"]
    pushes = [val for op, val in recorded_ops if op == "push"]
    assert len(pushes) == 2
    assert pushes[0][0] == pushes[1][0]  # identical font size (zero shaping break)
    assert pushes[0][1] != pushes[1][1]  # active accent color differs from base text color
    assert ("pop", None) in recorded_ops

    # Stream plan with highlight_active_word=True emits per-word spans vs 1-per-chunk when False
    tl = WordTimelineV1(
        words=[
            WordTiming(word="موتور", display_word="موتور", start_ms=0, end_ms=400),
            WordTiming(word="جت", display_word="جت", start_ms=400, end_ms=800),
            WordTiming(word="سریع", display_word="سریع", start_ms=800, end_ms=1200),
        ],
        total_duration_ms=1500,
        source_aligner="test",
    )
    graph = {
        "project_id": "karaoke_test",
        "fps": 30,
        "width": 1080,
        "height": 1920,
        "total_duration_ms": 1500,
        "safe_area": {"x": 60, "y": 120, "width": 960, "height": 1560},
        "beats": [],
    }
    plan_static = build_pictex_pill_stream_plan(tl, graph, fps=30, skia_module=fake_skia)
    plan_karaoke = build_pictex_pill_stream_plan(
        tl, graph, fps=30, highlight_active_word=True, skia_module=fake_skia
    )
    assert plan_static["unique_png_count"] == 1
    assert plan_karaoke["unique_png_count"] == 3
    assert len(plan_karaoke["frame_spans"]) == 3


# ---------------------------------------------------------------------------
# 6. 2D Lip-Sync Visemes + Audio Master (Ducking/Spectral Carve) + SFX Pocket Lock
# ---------------------------------------------------------------------------


def test_viseme_lipsync_word_and_acoustic_modes() -> None:
    assert len(VISEME_SHAPES) == 9
    raw = [
        (0, 40, "A"),
        (40, 140, "E"),
        (140, 175, "B"),
        (175, 290, "E"),
        (290, 390, "B"),
        (390, 520, "X"),
    ]
    opt = optimize_viseme_cues(raw, min_shape_ms=70)
    assert all((c["end_ms"] - c["start_ms"]) >= 70 for c in opt)
    # Leading 40ms 'A' absorbed into 'E', 35ms 'B' absorbed into 'E', adjacent 'E' coalesced.
    assert [c["viseme"] for c in opt] == ["E", "B", "X"]

    tl = WordTimelineV1(
        words=[
            WordTiming(word="موتور", display_word="موتور", start_ms=200, end_ms=700),
            WordTiming(word="جت", display_word="جت", start_ms=1000, end_ms=1400),
        ],
        total_duration_ms=1800,
        source_aligner="test",
    )
    cues = build_viseme_timeline_from_words(tl, min_shape_ms=70, idle_gap_ms=120)
    assert cues[0]["viseme"] == "X"
    assert cues[-1]["viseme"] == "X"
    assert all((c["end_ms"] - c["start_ms"]) >= 70 for c in cues)

    # Acoustic PCM16 fallback: silence -> open vowel (750Hz) -> front (1600Hz) -> low (300Hz) ->
    # fricative (3200Hz) -> silence
    sr = 16000
    sig = (
        [0.0] * int(sr * 0.16)
        + [0.4 * math.sin(2 * math.pi * 750 * i / sr) for i in range(int(sr * 0.20))]
        + [0.35 * math.sin(2 * math.pi * 1600 * i / sr) for i in range(int(sr * 0.20))]
        + [0.35 * math.sin(2 * math.pi * 300 * i / sr) for i in range(int(sr * 0.20))]
        + [0.3 * math.sin(2 * math.pi * 3200 * i / sr) for i in range(int(sr * 0.20))]
        + [0.0] * int(sr * 0.16)
    )
    ac_cues = extract_visemes_from_pcm16(_floats_to_pcm16(sig), sample_rate=sr, min_shape_ms=70)
    visemes = [c["viseme"] for c in ac_cues]
    assert visemes[0] == "X" and visemes[-1] == "X"
    assert "D" in visemes
    assert "C" in visemes
    assert any(v in {"E", "F"} for v in visemes)
    assert any(v in {"B", "G"} for v in visemes)

    # Mapping cues, unknown viseme fallback -> X, dict/list timelines, empty & validation errors
    mapped = optimize_viseme_cues(
        [
            {"start_ms": 0, "end_ms": 100, "viseme": "invalid"},
            {"start_ms": 100, "end_ms": 100, "viseme": "A"},
        ],
        min_shape_ms=70,
    )
    assert mapped == [{"start_ms": 0, "end_ms": 100, "viseme": "X"}]
    assert optimize_viseme_cues([]) == []
    assert build_viseme_timeline_from_words([], total_duration_ms=500) == [
        {"start_ms": 0, "end_ms": 500, "viseme": "X"}
    ]
    assert build_viseme_timeline_from_words({"words": []}) == []
    dict_cues = build_viseme_timeline_from_words(
        {"total_duration_ms": 600, "words": [{"word": "سلام", "start_ms": 0, "end_ms": 400}]}
    )
    assert dict_cues and dict_cues[-1]["viseme"] == "X"
    assert extract_visemes_from_pcm16([], sample_rate=sr) == []
    assert extract_visemes_from_pcm16([0.0] * 10, sample_rate=sr, frame_ms=20) == []
    assert extract_visemes_from_pcm16(sig[: int(sr * 0.2)], sample_rate=sr)

    with pytest.raises(ValueError):
        optimize_viseme_cues(raw, min_shape_ms=-1)
    with pytest.raises(ValueError):
        optimize_viseme_cues(raw, coalesce_gap_ms=-1)
    with pytest.raises(ValueError):
        extract_visemes_from_pcm16(b"\x00", sample_rate=sr)
    with pytest.raises(ValueError):
        extract_visemes_from_pcm16(sig, sample_rate=0)
    with pytest.raises(ValueError):
        extract_visemes_from_pcm16(sig, sample_rate=sr, frame_ms=0)
    with pytest.raises(ValueError):
        extract_visemes_from_pcm16(sig, sample_rate=sr, silence_rms=-0.1)


def test_audio_master_duck_coalesce_and_spectral_carve(tmp_path: Path) -> None:
    # Permanent deletion invariant: build_smart_pacing_filter MUST remain absent!
    assert not hasattr(master_mod, "build_smart_pacing_filter")

    merged = merge_narration_duck_windows(
        [(3500, 4800), (0, 1200), (1400, 2600)],
        attack_ms=80,
        release_ms=220,
    )
    assert merged == [(0, 2600), (3500, 4800)]

    # Synthesize voice concentrated at 500 Hz & 1000 Hz -> spectral carve detects & builds EQ
    sr = 16000
    voice = [
        0.35 * math.sin(2 * math.pi * 500 * i / sr) + 0.3 * math.sin(2 * math.pi * 1000 * i / sr)
        for i in range(sr)
    ]
    bands = compute_voice_spectral_carve_bands(voice, sample_rate=sr, max_bands=4)
    assert len(bands) >= 2
    freqs = {f for f, _ in bands}
    assert 500 in freqs and 1000 in freqs
    eq_filter = build_spectral_carve_eq_filter(bands)
    assert "equalizer=f=500:t=q:w=2.87:g=" in eq_filter

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        out_wav = tmp_path / "carved_bgm.wav"
        subprocess.run(  # noqa: S603 - fixed local ffmpeg EQ verification argv
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-f", "lavfi", "-i", "anoisesrc=d=0.5:c=pink:r=48000:a=0.15",
                "-af", f"aformat=channel_layouts=stereo,{eq_filter}",
                str(out_wav),
            ],
            check=True,
            timeout=15,
        )
        assert out_wav.stat().st_size > 10_000


def test_sfx_bus_drum_onsets_and_pocket_lock() -> None:
    sr = 16000
    buf = [0.0] * int(sr * 1.4)
    # Inject percussive bursts at 200ms, 600ms, 1000ms
    for hit_ms in (200, 600, 1000):
        start = int(sr * hit_ms / 1000.0)
        for i in range(int(sr * 0.04)):
            env = math.exp(-i / (sr * 0.01))
            buf[start + i] = 0.8 * env * (
                math.sin(2 * math.pi * 90 * i / sr) + 0.5 * math.sin(2 * math.pi * 800 * i / sr)
            )
    onsets = detect_drum_onsets_pcm16(_floats_to_pcm16(buf), sample_rate=sr)
    assert len(onsets) == 3
    for detected, expected in zip(onsets, (200, 600, 1000), strict=True):
        assert abs(detected - expected) <= 25

    locked = pocket_lock_sfx_cues(
        [
            {"id": "c1", "beat_start_ms": 215.0, "offset_ms": 0.0},  # <=25ms of 200ms beat
            {"id": "c2", "beat_start_ms": 500.0, "offset_ms": 0.0},  # >25ms away -> unlocked
            {"id": "c3", "beat_start_ms": 800.0, "offset_ms": 3.0},  # near 800ms transient
        ],
        beat_onsets_ms=[200, 600, 1000],
        voice_transients_ms=[800],
        max_window_ms=25.0,
        clearance_ms=12.0,
        max_nudge_ms=15.0,
    )
    assert locked[0]["pocket_locked"] is True
    assert locked[0]["beat_start_ms"] + locked[0]["offset_ms"] == 200.0
    assert locked[1]["pocket_locked"] is False
    assert locked[1]["offset_ms"] == 0.0
    assert locked[2]["nudged_ms"] == 9.0
    assert abs((locked[2]["beat_start_ms"] + locked[2]["offset_ms"]) - 800.0) >= 12.0


# ---------------------------------------------------------------------------
# 7. Real Node.js ESM Verification: spring.mjs, blueprint_puppet.mjs, comic_drama.mjs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_renderer_esm_curves_puppet_visemes_and_rtl_comic_order() -> None:
    spring_uri = (REPO_ROOT / "renderer/engine/spring.mjs").as_uri()
    puppet_uri = (REPO_ROOT / "renderer/scenes/blueprint_puppet.mjs").as_uri()
    comic_uri = (REPO_ROOT / "renderer/scenes/comic_drama.mjs").as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{ evaluateCubicBezier, evaluateBounce, evaluateElastic }} from "{spring_uri}";
import {{ renderScene as renderPuppet, resolveVisemeAtTime }} from "{puppet_uri}";
import {{ orderComicPanelsRtl, renderScene as renderComic }} from "{comic_uri}";

// 1. Extended easing curves (aviutl-plugin-curve_editor)
assert.equal(evaluateCubicBezier(0), 0);
assert.equal(evaluateCubicBezier(1), 1);
const midEase = evaluateCubicBezier(0.5, 0.25, 0.1, 0.25, 1.0);
assert.ok(midEase > 0.7 && midEase < 0.9, `unexpected midEase=${{midEase}}`);
assert.equal(evaluateBounce(0), 0);
assert.equal(evaluateBounce(1), 1);
const bMid = evaluateBounce(0.5);
assert.ok(bMid >= 0 && bMid <= 1);
const bCustom = evaluateBounce(0.6, {{ bounces: 3, decay: 0.45 }});
assert.ok(bCustom >= 0 && bCustom <= 1);
assert.equal(evaluateElastic(0), 0);
assert.equal(evaluateElastic(1), 1);
const ePeak = evaluateElastic(0.18, {{ amplitude: 1.0, period: 0.3 }});
assert.ok(ePeak > 1.0, `expected elastic overshoot > 1, got ${{ePeak}}`);

// 2. Blueprint puppet 2D lip-sync visemes across all 9 shapes A..H, X
const cues = [
  {{ start_ms: 0, end_ms: 150, viseme: "A" }},
  {{ start_ms: 150, end_ms: 350, viseme: "D" }},
  {{ start_ms: 350, end_ms: 500, viseme: "F" }},
];
assert.equal(resolveVisemeAtTime(cues, 200), "D");
assert.equal(resolveVisemeAtTime(cues, 900, "X"), "X");

const makeMockCtx = () => {{
  const calls = [];
  const grad = {{ addColorStop: () => {{}} }};
  return {{
    calls,
    createLinearGradient: () => grad,
    createRadialGradient: () => grad,
    fillRect: () => calls.push("fillRect"),
    save: () => calls.push("save"),
    restore: () => calls.push("restore"),
    beginPath: () => calls.push("beginPath"),
    moveTo: () => calls.push("moveTo"),
    lineTo: () => calls.push("lineTo"),
    quadraticCurveTo: () => calls.push("quadraticCurveTo"),
    arc: () => calls.push("arc"),
    ellipse: () => calls.push("ellipse"),
    rect: () => calls.push("rect"),
    roundRect: () => calls.push("roundRect"),
    translate: () => calls.push("translate"),
    rotate: () => calls.push("rotate"),
    fill: () => calls.push("fill"),
    stroke: () => calls.push("stroke"),
  }};
}};

for (const v of ["A", "B", "C", "D", "E", "F", "G", "H", "X"]) {{
  const ctx = makeMockCtx();
  const res = renderPuppet(ctx, null, {{
    width: 1080,
    height: 1920,
    localTimeMs: 250,
    beat: {{ props: {{ puppet: {{ viseme: v }} }} }},
  }});
  assert.equal(res.viseme, v);
  assert.ok(ctx.calls.length > 20);
}}

// Cue-driven viseme resolution + default X fallback
const cueCtx = makeMockCtx();
const cueRes = renderPuppet(cueCtx, null, {{
  width: 1080,
  height: 1920,
  localTimeMs: 200,
  visemeCues: cues,
}});
assert.equal(cueRes.viseme, "D");

const defaultRes = renderPuppet(
  makeMockCtx(), null, {{ width: 1080, height: 1920, localTimeMs: 0 }}
);
assert.equal(defaultRes.viseme, "X");

// 3. Manga109 recursive XY-cut RTL Persian comic panel order
const gridPanels = [
  {{ id: "top_left", bbox: [0, 0, 480, 480], caption: "دوم" }},
  {{ id: "bottom_left", bbox: [0, 520, 480, 480], caption: "چهارم" }},
  {{ id: "top_right", bbox: [520, 0, 480, 480], caption: "اول" }},
  {{ id: "bottom_right", bbox: [520, 520, 480, 480], caption: "سوم" }},
];
const ordered = orderComicPanelsRtl(gridPanels);
assert.deepEqual(
  ordered.map((p) => p.id),
  ["top_right", "top_left", "bottom_right", "bottom_left"],
);

// Vertical column-first split (tall right panel spanning both left rows)
const vSplit = [
  {{ id: "left_bottom", bbox: [0, 500, 450, 450] }},
  {{ id: "left_top", bbox: [0, 0, 450, 450] }},
  {{ id: "right_tall", bbox: [500, 0, 450, 950] }},
];
assert.deepEqual(
  orderComicPanelsRtl(vSplit).map((p) => p.id),
  ["right_tall", "left_top", "left_bottom"],
);

// Unpositioned panels keep exact input order
const noBox = [{{ id: "a" }}, {{ id: "b" }}];
assert.deepEqual(orderComicPanelsRtl(noBox).map((p) => p.id), ["a", "b"]);

const comicRes = renderComic(null, null, {{
  width: 1080,
  height: 1920,
  beat: {{ props: {{ panels: gridPanels }} }},
}});
assert.equal(comicRes.panelCount, 4);
console.log(JSON.stringify({{ ok: true, ordered: ordered.map((p) => p.id) }}));
"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(  # noqa: S603 - fixed local Node ESM verification script
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    payload = json.loads(proc.stdout.strip())
    assert payload["ok"] is True
    assert payload["ordered"] == ["top_right", "top_left", "bottom_right", "bottom_left"]


def test_coderabbit_round1_edge_case_regressions(tmp_path: Path) -> None:
    # 1. Viseme speech cues preserved at idle boundaries (سلام 200..400ms inside 0..600ms)
    salam_cues = build_viseme_timeline_from_words(
        [{"word": "سلام", "start_ms": 200, "end_ms": 400}],
        total_duration_ms=600,
        min_shape_ms=70,
        idle_gap_ms=120,
    )
    assert any(c["viseme"] != "X" for c in salam_cues)
    assert salam_cues[0]["viseme"] == "X" and salam_cues[-1]["viseme"] == "X"
    short_leading = optimize_viseme_cues([(0, 50, "D"), (50, 300, "X")], min_shape_ms=70)
    assert short_leading[0]["viseme"] == "D"

    # 2. Acoustic viseme timestamps derived from sample offset (no drift at 11025 Hz)
    sr_11k = 11025
    ac_11k = extract_visemes_from_pcm16([0.0] * (sr_11k * 10), sample_rate=sr_11k, frame_ms=20)
    assert ac_11k and ac_11k[-1]["end_ms"] <= 10000

    # 3. Exact integer LIS interpolation for large timestamps (2**53 + 1)
    big_m = (1 << 53) + 1
    assert fix_monotonic_timestamps_lis([big_m, big_m, 0]) == [big_m, big_m, big_m]

    # 4. Sentinel distinct-interval coverage & max_pileup > 1 guard
    distinct_ok = evaluate_alignment_sentinel(
        [(0, 500), (520, 1100), (1150, 1800), (1850, 2500)],
        audio_duration_ms=2600,
        max_pileup_ratio=0.20,
    )
    assert distinct_ok["ok"] is True
    overlap_low_cov = evaluate_alignment_sentinel(
        [(100, 300), (110, 310), (120, 320), (130, 330)],
        audio_duration_ms=4000,
    )
    assert any("coverage_collapse" in f for f in overlap_low_cov["flags"])
    oob_cov = evaluate_alignment_sentinel([(1000, 1250)], audio_duration_ms=1000)
    assert any("coverage_collapse" in f for f in oob_cov["flags"])

    # 5. Truncated WAV + 0-Hz WAV safely fail as unmeasurable without crashing
    trunc_wav = tmp_path / "trunc.wav"
    trunc_wav.write_bytes(b"RIFF\x10\x00\x00\x00WAVE")
    with pytest.raises((EOFError, wave.Error, ValueError)):
        detect_tts_stutter_ncc(trunc_wav)
    # Minimal 44-byte WAV header with 0 sample rate raises ValueError (not ZeroDivisionError)
    zero_sr_wav = tmp_path / "zero_sr.wav"
    zero_sr_wav.write_bytes(
        b"RIFF\x64\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00"
        + struct.pack("<I", 0)
        + struct.pack("<I", 0)
        + struct.pack("<HH", 2, 16)
        + b"data"
        + struct.pack("<I", 64)
        + b"\x00" * 64
    )
    with pytest.raises(ValueError, match="sample_rate"):
        detect_tts_stutter_ncc(zero_sr_wav)

    # 6. Tiny Ava normalized هٔ Ezafe & ASCII punctuation preserved outside repr1
    _, khane_a_toks, khane_a_stress, _ = map_persian_to_tiny_ava_ipa_tokens("خانۀ")
    _, khane_b_toks, khane_b_stress, _ = map_persian_to_tiny_ava_ipa_tokens("خانهٔ")
    assert 2 in khane_a_stress and 2 in khane_b_stress
    assert khane_a_toks == khane_b_toks
    _, punct_toks, _, _ = _tokenize_for_tiny_ava("hello?;", vocab=_TINY_AVA_IPA_VOCAB)
    assert _TINY_AVA_IPA_VOCAB["?"] in punct_toks
    assert _TINY_AVA_IPA_VOCAB[";"] in punct_toks

    # 7. VAD max_speech_duration_s preserves active tail >= min_speech_ms
    sr = 16000
    tail_samples = [0.25] * int(sr * 0.63) + [0.02] * int(sr * 0.03)
    vad = SileroVadSegmenter()
    tail_segs = vad.detect_speech_segments(
        _floats_to_pcm16(tail_samples),
        sample_rate=sr,
        max_speech_duration_s=0.65,
        min_speech_ms=90,
    )
    assert sum(s["end_ms"] - s["start_ms"] for s in tail_segs) >= 650

    # 8. Spectral carve distributes probes across entire 5.98s clip (silent first 3s + 500Hz tail)
    long_clip = [0.0] * (sr * 3) + [
        0.4 * math.sin(2 * math.pi * 500 * i / sr) for i in range(int(sr * 2.98))
    ]
    bands_tail = compute_voice_spectral_carve_bands(long_clip, sample_rate=sr)
    assert any(f == 500 for f, _ in bands_tail)

    # 9. SFX onset sample-based timing at 22050Hz + multi-transient & time-zero safety
    sr_22k = 22050
    buf_22k = [0.0] * (sr_22k * 2)
    hit_sample = round(1.5 * sr_22k)
    for i in range(int(sr_22k * 0.03)):
        buf_22k[hit_sample + i] = 0.8 * math.exp(-i / (sr_22k * 0.008)) * math.sin(
            2 * math.pi * 90 * i / sr_22k
        )
    onsets_22k = detect_drum_onsets_pcm16(buf_22k, sample_rate=sr_22k)
    assert onsets_22k and abs(onsets_22k[0] - 1500) <= 20
    # Neighboring transients [11, 23] with cue at 20 -> must NOT land on 11; +15ms -> 35 clears both
    multi_tr = pocket_lock_sfx_cues(
        [{"id": "m", "beat_start_ms": 20.0, "offset_ms": 0.0}],
        voice_transients_ms=[11, 23],
    )
    eff_m = multi_tr[0]["beat_start_ms"] + multi_tr[0]["offset_ms"]
    assert min(abs(eff_m - 11), abs(eff_m - 23)) >= 12.0
    # Time-zero fallback must NOT reduce clearance (start=1, transient=11 -> stay at 1 or >=10 dist)
    tz = pocket_lock_sfx_cues(
        [{"id": "z", "beat_start_ms": 1.0, "offset_ms": 0.0}],
        voice_transients_ms=[11],
    )
    eff_z = tz[0]["beat_start_ms"] + tz[0]["offset_ms"]
    assert eff_z >= 0.0 and abs(eff_z - 11.0) >= 10.0

    # 10. Persian trap complete-word boundary (موسیقی != موسی) & unrounded threshold comparisons
    music_res = lint_persian_tts_delivery("موسیقی ایرانی زیباست")
    assert music_res["traps"] == []
    dens_res = lint_persian_tts_delivery(
        "[calm] سلام. سلام. سلام.", error_tags_per_sentence=0.333
    )
    assert dens_res["ok"] is False
    cps_res = lint_persian_tts_delivery("سلام", duration_s=4.0 / 5.499)
    assert any("persian_cps_out_of_range" in w for w in cps_res["warnings"])

    # 11. JSON salvage preserves ",]" inside quoted strings
    sal = salvage_json_payload('Here is output: [{"id":"b1","display_text":"Use ,] here"}]')
    assert sal == [{"id": "b1", "display_text": "Use ,] here"}]

    # 12. Iterative semantic split handles 1,100 unbalanced words without RecursionError
    unbalanced: list[dict[str, Any]] = []
    cur_t = 0
    for k in range(1100):
        unbalanced.append({"word": f"w{k}", "start_ms": cur_t, "end_ms": cur_t + 100})
        cur_t += 100 + 26 * (k + 1)
    big_chunks = split_caption_chunks_semantic(
        unbalanced, max_words=1, max_chars=20, max_duration_ms=500
    )
    assert len(big_chunks) == 1100

    # 13. NBSP phrase token boundary preserved in pictex_pill karaoke highlight
    seen_texts: list[str] = []

    class _MinStyle:
        def setFontSize(self, _s: float) -> None:
            pass

        def setColor(self, _c: Any) -> None:
            pass

    class _MinBuilder:
        def pushStyle(self, _s: Any) -> None:
            pass

        def pop(self) -> None:
            pass

        def addText(self, txt: str) -> None:
            seen_texts.append(txt)

        def Build(self) -> Any:
            return types.SimpleNamespace(Height=40.0, layout=lambda _w: None, paint=lambda *_: None)

    min_paint = type("MinPaint", (), {"kStroke_Style": 1, "__init__": lambda self, **kw: None})
    min_canvas = types.SimpleNamespace(clear=lambda *_: None, drawRRect=lambda *_: None)
    min_snap = types.SimpleNamespace(encodeToData=lambda: b"\x89PNG\r\n\x1a\n1")
    min_skia = types.SimpleNamespace(
        Surface=lambda _w, _h: types.SimpleNamespace(
            getCanvas=lambda: min_canvas,
            makeImageSnapshot=lambda: min_snap,
        ),
        Color=lambda *a: a,
        Color4f=lambda *a: a,
        Rect=types.SimpleNamespace(MakeXYWH=lambda *a: a),
        RRect=types.SimpleNamespace(MakeRectXY=lambda *a: a),
        Paint=min_paint,
        Unicodes=types.SimpleNamespace(ICU=types.SimpleNamespace(Make=lambda: object())),
        textlayout=types.SimpleNamespace(
            ParagraphStyle=lambda: types.SimpleNamespace(
                setTextDirection=lambda *_: None, setTextAlign=lambda *_: None
            ),
            TextDirection=types.SimpleNamespace(kRtl="kRtl"),
            TextAlign=types.SimpleNamespace(kCenter="kCenter"),
            TextStyle=_MinStyle,
            FontCollection=lambda: types.SimpleNamespace(),
            ParagraphBuilder=types.SimpleNamespace(make=lambda *_: _MinBuilder()),
        ),
    )
    render_rtl_pill_caption_png(
        "در\u00a0خانه سلام دنیا",
        width=600,
        height=120,
        active_word_index=1,
        skia_module=min_skia,
    )
    assert seen_texts == ["در\u00a0خانه ", "سلام", " دنیا"]

    # 14. Cubic-bezier degenerate slope accuracy: evaluateCubicBezier(1e-6, 0, 1, 0, 1) ~= 0.029701
    node_bin = shutil.which("node")
    if node_bin:
        spring_uri = (REPO_ROOT / "renderer/engine/spring.mjs").as_uri()
        bez_proc = subprocess.run(  # noqa: S603 - fixed local node verification
            [
                node_bin,
                "--input-type=module",
                "-e",
                f'import {{ evaluateCubicBezier }} from "{spring_uri}"; '
                "console.log(evaluateCubicBezier(1e-6, 0, 1, 0, 1));",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        val = float(bez_proc.stdout.strip())
        assert abs(val - 0.029701) < 1e-4, val
