"""F2P + P2P tests for Phase 0 (Pure-ESM security foundation) & Phase 1 (Persian Lip-Sync v2)."""

from __future__ import annotations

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
    BeatSpec,
    ProjectMeta,
    ProjectSpecV1,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.pipeline.preview_queue import compute_project_revision_digest
from persiancraft.pipeline.runner import (
    _build_hybrid_segment_sub_bundle,
    _build_timed_render_beats,
    _sanitize_beat_scene_props,
    _strip_forbidden_prop_keys,
)
from persiancraft.providers.audio.viseme_lipsync import (
    MAX_VISEME_CUES,
    _cap_cue_list,
    build_viseme_bundle_payload,
    build_viseme_timeline_from_words,
    build_viseme_timeline_v2,
    fuse_viseme_cues_with_voice_pcm,
    ipa_phonemes_to_viseme_tokens,
    optimize_viseme_cues,
    persian_word_to_ipa_phonemes,
    slice_viseme_bundle_payload,
)
from persiancraft.providers.voice.local_fallbacks import (
    PiperFarsiProvider,
    extract_piper_phoneme_timings_from_ceil_durations,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_pcm16_wav(
    path: Path,
    samples: list[float],
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    pcm = bytearray()
    for val in samples:
        clamped = max(-1.0, min(1.0, val))
        i16 = int(round(clamped * 32767.0))
        for _ in range(channels):
            pcm.extend(struct.pack("<h", i16))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))
    return path


def _make_word_span_list(
    words: list[str], *, start_ms: int = 150, dur_ms: int = 380, gap_ms: int = 70
) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    t = start_ms
    for w in words:
        out.append({"word": w, "start_ms": t, "end_ms": t + dur_ms})
        t += dur_ms + gap_ms
    return out, t + 200


# ---------------------------------------------------------------------------
# Phase 0: Pure-ESM Security, Prototype Hardening & Sanitization
# ---------------------------------------------------------------------------


def test_phase0_python_forbidden_key_stripping_and_cdp_json_parse() -> None:
    dirty: dict[str, Any] = {
        "__proto__": {"polluted": True},
        "constructor": {"prototype": {"x": 1}},
        "prototype": "bad",
        "safe": "ok",
        "nested": {
            "__proto__": {"deep": True},
            "items": [{"__proto__": "drop", "label": "سلام"}],
        },
    }
    cleaned = _strip_forbidden_prop_keys(dirty)
    assert "__proto__" not in cleaned
    assert "constructor" not in cleaned
    assert "prototype" not in cleaned
    assert cleaned["safe"] == "ok"
    assert "__proto__" not in cleaned["nested"]
    assert cleaned["nested"]["items"] == [{"label": "سلام"}]

    # Depth cap guard: exactly 4 nested child mappings ending in {} (deep leaf stripped)
    deep: Any = {"leaf": 1}
    for _ in range(25):
        deep = {"child": deep}
    bounded = _strip_forbidden_prop_keys(deep, max_depth=4)
    assert bounded == {"child": {"child": {"child": {"child": {}}}}}

    # _sanitize_beat_scene_props & _build_timed_render_beats strip forbidden keys
    sanitized_props = _sanitize_beat_scene_props(
        {
            "__proto__": {"admin": True},
            "title": "تست",
            "puppet": {"constructor": "x", "emotion": "happy"},
        },
        assets_map={},
    )
    assert "__proto__" not in sanitized_props
    assert "constructor" not in sanitized_props["puppet"]
    assert sanitized_props["puppet"]["emotion"] == "happy"

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="sec_proj", title="تست امنیتی"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=1200,
                scene_type="blueprint_puppet",
                scene_props={"__proto__": {"hack": 1}, "emotion": "happy"},
                puppet_state={"prototype": "bad", "emotion": "focused"},
            )
        ],
    )
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=1200,
        words=[
            WordTiming(word="سلام", display_word="سلام", start_ms=100, end_ms=500, beat_id="b1"),
            WordTiming(word="دنیا", display_word="دنیا", start_ms=550, end_ms=1000, beat_id="b1"),
        ],
    )
    timed = _build_timed_render_beats(spec, tl, 1200)
    assert len(timed) == 1
    assert "__proto__" not in timed[0]["scene_props"]
    assert "prototype" not in timed[0]["puppet_state"]
    assert timed[0]["puppet_state"]["emotion"] == "focused"

    # Static check: cdp_pipe.mjs uses JSON.parse(...) for __PERSIANCRAFT_LOAD__
    cdp_src = (REPO_ROOT / "renderer/engine/cdp_pipe.mjs").read_text(encoding="utf-8")
    expected_load = "window.__PERSIANCRAFT_LOAD__(JSON.parse(${JSON.stringify(bundleJsonLiteral)}))"
    assert expected_load in cdp_src

    # Static security invariant: zero Math.random / innerHTML / eval in renderer
    for rel_path in (
        "renderer/engine/safe_props.mjs",
        "renderer/engine/mouth_acting.mjs",
        "renderer/engine/eye_fsm.mjs",
        "renderer/scenes/blueprint_puppet.mjs",
        "renderer/templates/overlays.js",
    ):
        src = (REPO_ROOT / rel_path).read_text(encoding="utf-8")
        assert "Math.random" not in src, rel_path
        assert "innerHTML" not in src, rel_path
        assert "outerHTML" not in src, rel_path
        assert "new Function" not in src, rel_path


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_phase0_safe_props_and_overlays_mock_dom_in_node() -> None:
    safe_uri = (REPO_ROOT / "renderer/engine/safe_props.mjs").as_uri()
    overlays_uri = (REPO_ROOT / "renderer/templates/overlays.js").as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{
  LIMITS,
  finiteClamp,
  sanitizeCssColor,
  sanitizeText,
  safePlainObject,
  appendBidiTextSafe,
}} from "{safe_uri}";
import {{ appendBidiText }} from "{overlays_uri}";

// 1. JSON.parse vs object-literal __proto__ protection
const rawJson = '{{"__proto__":{{"polluted":true}},"ok":1}}';
const parsed = JSON.parse(rawJson);
assert.equal(({{}}).polluted, undefined);
assert.equal(Object.getPrototypeOf(parsed), Object.prototype);
const clean = safePlainObject(parsed);
assert.equal(Object.hasOwn(clean, "__proto__"), false);
assert.equal(clean.ok, 1);

// 2. CSS color allowlist
assert.equal(sanitizeCssColor("#38bdf8"), "#38bdf8");
assert.equal(sanitizeCssColor("rgba(56, 189, 248, 0.5)"), "rgba(56, 189, 248, 0.5)");
assert.equal(sanitizeCssColor("rgb(255, 0, 128)"), "rgb(255, 0, 128)");
assert.equal(sanitizeCssColor("rgb(999, 0, 0)", "#000"), "#000");
assert.equal(sanitizeCssColor("url(https://evil.test/x.svg)", null), null);
assert.equal(sanitizeCssColor("#fff; background: red", "#111"), "#111");
assert.equal(sanitizeCssColor("expression(alert(1))", null), null);

// 3. finiteClamp neutralizes NaN, Infinity, booleans, and null-proto objects without throwing
assert.equal(finiteClamp(NaN, 0, 10, 5), 5);
assert.equal(finiteClamp(Infinity, 0, 10, 5), 5);
assert.equal(finiteClamp(-Infinity, 0, 10, 5), 5);
assert.equal(finiteClamp(true, 0, 10, 5), 5);
assert.equal(finiteClamp(Object.create(null), -1, 1, 0.36), 0.36);
assert.equal(finiteClamp("0.25", -1, 1, 0.36), 0.25);
assert.equal(finiteClamp(42, 0, 10, 5), 10);

// 4. sanitizeText strips NUL & bidi override spoofing & caps length
const dirtyText = "سلام\\u0000\\u202eEVIL\\u2066 دنیا";
const cleanText = sanitizeText(dirtyText, 12);
assert.equal(cleanText.includes("\\u0000"), false);
assert.equal(cleanText.includes("\\u202e"), false);
assert.equal(cleanText.includes("\\u2066"), false);
assert.ok(cleanText.length <= 12);

// 5. appendBidiTextSafe & overlays.appendBidiText survive minimal mock DOM lacking createTextNode
const makeEl = (tag) => ({{
  tag,
  className: "",
  textContent: "",
  attrs: {{}},
  children: [],
  setAttribute(k, v) {{ this.attrs[k] = v; }},
  appendChild(child) {{ this.children.push(child); return child; }},
}});
const minDoc = {{ createElement: (tag) => makeEl(tag) }};
const p1 = makeEl("div");
appendBidiTextSafe(minDoc, p1, "سلام Python 2026 خوبی");
assert.ok(p1.children.length >= 3);
assert.ok(p1.children.some((c) => c.tag === "bdi" && c.attrs.dir === "ltr"));

const p2 = makeEl("div");
appendBidiText(minDoc, p2, "موتور V8 جدید");
assert.ok(p2.children.length >= 3);

// Also works when createTextNode IS present
const fullDoc = {{
  createElement: (tag) => makeEl(tag),
  createTextNode: (t) => ({{ nodeType: 3, textContent: t }}),
}};
const p3 = makeEl("div");
appendBidiTextSafe(fullDoc, p3, "تست API فارسی");
assert.ok(p3.children.some((c) => c.nodeType === 3));
assert.equal(LIMITS.MAX_VISEME_CUES, 4096);
console.log(JSON.stringify({{ ok: true }}));
"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(  # noqa: S603 - fixed local node ESM security verification
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip())["ok"] is True


# ---------------------------------------------------------------------------
# Phase 1A: Persian Lip-Sync v2 G2P, 3-State Optimizer, RMS Fusion & Wiring
# ---------------------------------------------------------------------------


def test_phase1a_golden_persian_phrases_zero_holes_and_phonology() -> None:
    # Case 1: "دست بزرگ من" (unvocalized consonant-heavy + predicted Ezafe + same-vowel bridge)
    w1, tot1 = _make_word_span_list(["دست", "بزرگ", "من"])
    c1 = build_viseme_timeline_v2(w1, total_duration_ms=tot1)
    assert all(c1[i]["end_ms"] == c1[i + 1]["start_ms"] for i in range(len(c1) - 1))
    assert c1[0] == {
        "start_ms": 0,
        "end_ms": 115,
        "viseme": "X",
        "speaker_id": "narrator",
        "stress": False,
        "emph": False,
        "jaw_amp": 0.0,
    }
    vis1 = [c["viseme"] for c in c1]
    assert sum(1 for v in vis1 if v in {"C", "D", "E", "F"}) >= 5  # D, C(ezafe), E, E, D
    assert vis1.count("A") >= 2  # both bilabials ب and م preserved
    assert all((c["end_ms"] - c["start_ms"]) >= 55 for c in c1 if c["viseme"] == "A")

    # Case 2: "پدرم به بازار رفت" (3-syllable consonant stem + double-ā pulse + labiodental f)
    w2, tot2 = _make_word_span_list(["پدرم", "به", "بازار", "رفت"])
    c2 = build_viseme_timeline_v2(w2, total_duration_ms=tot2)
    assert all(c2[i]["end_ms"] == c2[i + 1]["start_ms"] for i in range(len(c2) - 1))
    vis2 = [c["viseme"] for c in c2]
    assert "G" in vis2  # /f/ in رفت
    # بازار keeps D-B-D syllable pulse
    assert any(vis2[i : i + 3] == ["D", "B", "D"] for i in range(len(vis2) - 2))

    # Case 3: "کتابِ جدیدِ هوش مصنوعی" (explicit Kasra Ezafe + transparent /h/ + glottal ع)
    w3, tot3 = _make_word_span_list(["کتابِ", "جدیدِ", "هوش", "مصنوعی"])
    c3 = build_viseme_timeline_v2(w3, total_duration_ms=tot3)
    assert all(c3[i]["end_ms"] == c3[i + 1]["start_ms"] for i in range(len(c3) - 1))
    # هوش starts at word_start=1050 (-35ms = 1015ms) straight into 'F' (no bogus 'C' on /h/)
    hush_cues = [c for c in c3 if 1000 <= c["start_ms"] < 1400]
    assert hush_cues[0]["viseme"] == "F"

    # Case 4: "ببخشید، واقعا؟!" (double bilabial A + initial /v/ G + Tanwin D[SE])
    w4, tot4 = _make_word_span_list(["ببخشید،", "واقعا؟!"])
    c4 = build_viseme_timeline_v2(w4, total_duration_ms=tot4)
    assert all(c4[i]["end_ms"] == c4[i + 1]["start_ms"] for i in range(len(c4) - 1))
    vis4 = [c["viseme"] for c in c4]
    assert vis4.count("A") == 2  # BOTH bilabials in ببخشید preserved!
    assert "G" in vis4  # initial و in واقعاً is labiodental G, NOT puckered F!
    assert "F" not in vis4
    assert any(c.get("emph") is True and c.get("stress") is True for c in c4)

    # Case 5: "می‌خواهم به خانه بروم" (silent و + no collapse + finite-verb guard + /v/)
    w5, tot5 = _make_word_span_list(["می‌خواهم", "به", "خانه", "بروم"])
    c5 = build_viseme_timeline_v2(w5, total_duration_ms=tot5)
    assert all(c5[i]["end_ms"] == c5[i + 1]["start_ms"] for i in range(len(c5) - 1))
    vis5 = [c["viseme"] for c in c5]
    assert "F" not in vis5  # zero false puckered F on silent و or intervocalic و
    assert "G" in vis5  # intervocalic و -> /v/ in بروم
    # می‌خواهم opens C and D (never collapsed to single A!)
    mikhaham_vis = [c["viseme"] for c in c5 if c["start_ms"] < 500 and c["viseme"] != "X"]
    assert "C" in mikhaham_vis and "D" in mikhaham_vis


def test_phase1a_oov_persian_epenthesis_english_homographs_and_validation() -> None:
    # OOV unvocalized Persian words get CV(C)(C) vowels & silent خوا / Tanwin / Shadda / final ه
    ph_khab, s_khab = persian_word_to_ipa_phonemes("خوابگاه")
    assert "uː" not in ph_khab and "ɒː" in ph_khab and s_khab >= 0

    ph_shadda, _ = persian_word_to_ipa_phonemes("مُعَلِّم")
    assert "o" in ph_shadda and "æ" in ph_shadda and "e" in ph_shadda

    ph_oov4, _ = persian_word_to_ipa_phonemes("برگشتن")
    assert any(v in ph_oov4 for v in ("æ", "e", "o"))

    ph_tanwin_o, _ = persian_word_to_ipa_phonemes("اٌ")
    assert ph_tanwin_o == ["o", "n"]
    ph_tanwin_e, _ = persian_word_to_ipa_phonemes("اٍ")
    assert ph_tanwin_e == ["e", "n"]

    ph_en, _ = persian_word_to_ipa_phonemes("Python")
    toks_en = ipa_phonemes_to_viseme_tokens(ph_en)
    assert toks_en[0]["viseme"] == "A"  # 'P'
    ph_make, _ = persian_word_to_ipa_phonemes("make")
    assert ph_make == ["m", "æ", "k"]

    # Explicit diacritics, ۀ / هٔ Ezafe, verbal prefixes on OOV stems, 1-C & 4-C OOV runs
    ph_diac, _ = persian_word_to_ipa_phonemes("خُدایِ")
    assert "o" in ph_diac and "e" in ph_diac
    ph_heh_ez, _ = persian_word_to_ipa_phonemes("خانهٔ")
    assert "e" in ph_heh_ez and "j" in ph_heh_ez
    ph_heh_ye, _ = persian_word_to_ipa_phonemes("خانۀ")
    assert "e" in ph_heh_ye and "j" in ph_heh_ye
    # OOV explicit Ezafe (مدرسهٔ vs مدرسۀ) MUST stress stem, NOT trailing Ezafe 'e'!
    ph_oov_ez1, s_oov_ez1 = persian_word_to_ipa_phonemes("مدرسهٔ")
    ph_oov_ez2, s_oov_ez2 = persian_word_to_ipa_phonemes("مدرسۀ")
    assert ph_oov_ez1 == ph_oov_ez2
    assert s_oov_ez1 == s_oov_ez2
    assert s_oov_ez1 < len(ph_oov_ez1) - 2  # before trailing ['j', 'e']

    # Spoken `word` preferred over caption `display_word` (e.g. word="دو", display_word="۲")
    spoken_cues = build_viseme_timeline_v2(
        [{"word": "دو", "display_word": "۲", "start_ms": 100, "end_ms": 400}],
        total_duration_ms=600,
    )
    assert any(c["viseme"] == "E" for c in spoken_cues)

    # Legacy v1 build_viseme_timeline_from_words preserves short edge-gap behavior
    v1_edge = build_viseme_timeline_from_words(
        [{"word": "موتور", "start_ms": 80, "end_ms": 480}],
        total_duration_ms=550,
        min_shape_ms=70,
        idle_gap_ms=120,
    )
    assert v1_edge[0]["start_ms"] == 80 and v1_edge[-1]["end_ms"] == 480
    ph_nemi, _ = persian_word_to_ipa_phonemes("نمی‌نویسد")
    assert ph_nemi[:4] == ["n", "e", "m", "iː"]
    ph_mi_oov, _ = persian_word_to_ipa_phonemes("می‌پردازد")
    assert ph_mi_oov[:2] == ["m", "iː"]
    ph_be_lex, _ = persian_word_to_ipa_phonemes("بدست")
    assert ph_be_lex[:2] == ["b", "e"]
    ph_1c, _ = persian_word_to_ipa_phonemes("پ")
    assert "æ" in ph_1c
    ph_4c, _ = persian_word_to_ipa_phonemes("برنگشت")
    assert any(v in ph_4c for v in ("æ", "e", "o"))
    assert persian_word_to_ipa_phonemes("...") == ([], -1)

    # Homograph context disambiguation ("بوی گل قرمز" -> /ɡol/ rounded E, NOT flat C)
    w_gol, tot_gol = _make_word_span_list(["بوی", "گل", "قرمز"])
    c_gol = build_viseme_timeline_v2(w_gol, total_duration_ms=tot_gol)
    gol_vis = [c["viseme"] for c in c_gol if 500 <= c["start_ms"] < 1050]
    assert "E" in gol_vis and "H" in gol_vis

    # 3-state bilabial protection without vowel-priority mode (covers fallback branch)
    v2_basic = optimize_viseme_cues(
        [(0, 40, "A"), (40, 140, "D"), (140, 175, "B"), (175, 300, "E")],
        min_shape_ms=70,
        protect_bilabials=True,
        use_vowel_priority=False,
    )
    assert v2_basic[0]["viseme"] == "A"
    assert (v2_basic[0]["end_ms"] - v2_basic[0]["start_ms"]) >= 55

    # Validation guards
    with pytest.raises(ValueError):
        build_viseme_timeline_v2([], lead_ms=-1)
    with pytest.raises(ValueError):
        build_viseme_timeline_v2([], lead_ms=150)
    with pytest.raises(ValueError):
        optimize_viseme_cues([], bilabial_min_ms=-5)
    with pytest.raises(ValueError):
        optimize_viseme_cues([], max_extension_ms=-1)
    with pytest.raises(ValueError):
        fuse_viseme_cues_with_voice_pcm(
            [{"start_ms": 0, "end_ms": 100, "viseme": "D"}], post_atempo=0.0
        )
    with pytest.raises(ValueError):
        fuse_viseme_cues_with_voice_pcm(
            [{"start_ms": 0, "end_ms": 100, "viseme": "D"}], frame_ms=0
        )


def test_phase1a_voice_only_acoustic_fusion_bgm_immunity_and_atempo(tmp_path: Path) -> None:
    sr = 16000
    # 400ms speech + 300ms silence + 300ms speech (raw pre-atempo 1000ms)
    voice_samples = (
        [0.5 * math.sin(2 * math.pi * 440 * i / sr) for i in range(int(sr * 0.40))]
        + [0.0] * int(sr * 0.30)
        + [0.55 * math.sin(2 * math.pi * 520 * i / sr) for i in range(int(sr * 0.30))]
    )
    # Write clean voice WAV (stereo to cover stereo->mono mix path too)
    voice_wav = _write_pcm16_wav(
        tmp_path / "voice_block_0.wav", voice_samples, sample_rate=sr, channels=2
    )

    # Raw 1000ms open cue with post_atempo=1.0
    cues_1x = [
        {
            "start_ms": 0,
            "end_ms": 1000,
            "viseme": "D",
            "speaker_id": "narrator",
            "stress": False,
            "emph": False,
            "jaw_amp": 0.85,
        }
    ]
    fused_1x = fuse_viseme_cues_with_voice_pcm(
        cues_1x,
        block_artifacts=[{"audio_path": str(voice_wav), "aligned_offset_ms": 0}],
        post_atempo=1.0,
    )
    # Real 300ms interior voice silence MUST inject 'X' with jaw_amp == 0.0!
    silent_mid = [c for c in fused_1x if c["viseme"] == "X"]
    assert len(silent_mid) == 1
    assert 380 <= silent_mid[0]["start_ms"] <= 420
    assert 680 <= silent_mid[0]["end_ms"] <= 720
    assert silent_mid[0]["jaw_amp"] == 0.0
    open_parts = [c for c in fused_1x if c["viseme"] == "D"]
    assert len(open_parts) == 2
    assert all(c["jaw_amp"] >= 0.85 for c in open_parts)

    # With post_atempo=1.08, the 400..700ms pause shifts to ~370..648ms!
    cues_fast = [
        {
            "start_ms": 0,
            "end_ms": 926,
            "viseme": "D",
            "speaker_id": "narrator",
            "stress": False,
            "emph": False,
            "jaw_amp": 0.85,
        }
    ]
    fused_fast = fuse_viseme_cues_with_voice_pcm(
        cues_fast,
        block_artifacts=[{"audio_path": str(voice_wav), "aligned_offset_ms": 0}],
        post_atempo=1.08,
    )
    silent_fast = [c for c in fused_fast if c["viseme"] == "X"]
    assert len(silent_fast) == 1
    assert abs(silent_fast[0]["start_ms"] - round(400 / 1.08)) <= 25
    assert abs(silent_fast[0]["end_ms"] - round(700 / 1.08)) <= 25

    # Direct in-memory pcm_samples (floats + bytes) + missing/corrupt audio fail-soft
    fused_mem = fuse_viseme_cues_with_voice_pcm(cues_1x, pcm_samples=voice_samples, sample_rate=sr)
    assert any(c["viseme"] == "X" for c in fused_mem)
    pcm_bytes = b"".join(
        struct.pack("<h", int(round(max(-1.0, min(1.0, v)) * 32767.0))) for v in voice_samples
    )
    fused_bytes = fuse_viseme_cues_with_voice_pcm(cues_1x, pcm_samples=pcm_bytes, sample_rate=sr)
    assert any(c["viseme"] == "X" for c in fused_bytes)
    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"NOT_A_WAV")
    trunc_wav = tmp_path / "truncated_riff.wav"
    trunc_wav.write_bytes(b"RIFF")  # raises EOFError in wave.open
    bad_arts = [
        {"audio_path": str(bad_wav)},
        {"audio_path": str(trunc_wav)},
        {"audio_path": str(tmp_path / "missing.wav")},
    ]
    assert fuse_viseme_cues_with_voice_pcm(cues_1x, block_artifacts=bad_arts) == cues_1x

    # Raw .pcm artifact decoding (output_format="pcm_16000") without FFmpeg
    raw_pcm_path = tmp_path / "voice_block_0.pcm"
    raw_pcm_path.write_bytes(pcm_bytes)
    fused_pcm_file = fuse_viseme_cues_with_voice_pcm(
        cues_1x,
        block_artifacts=[{"audio_path": str(raw_pcm_path), "output_format": "pcm_16000"}],
        post_atempo=1.0,
    )
    assert any(c["viseme"] == "X" for c in fused_pcm_file)

    # Cross-cue silence detection: 300ms pause spanning three 100ms open cues gates ALL to 'X'!
    split_open = [
        {"start_ms": 0, "end_ms": 400, "viseme": "D", "speaker_id": "narrator"},
        {"start_ms": 400, "end_ms": 500, "viseme": "C", "speaker_id": "narrator"},
        {"start_ms": 500, "end_ms": 600, "viseme": "E", "speaker_id": "narrator"},
        {"start_ms": 600, "end_ms": 700, "viseme": "F", "speaker_id": "narrator"},
        {"start_ms": 700, "end_ms": 1000, "viseme": "D", "speaker_id": "narrator"},
    ]
    fused_cross = fuse_viseme_cues_with_voice_pcm(
        split_open, pcm_samples=voice_samples, sample_rate=sr
    )
    mid_x = [c for c in fused_cross if c["viseme"] == "X"]
    assert len(mid_x) == 1 and mid_x[0]["start_ms"] <= 410 and mid_x[0]["end_ms"] >= 690
    assert fuse_viseme_cues_with_voice_pcm([]) == []

    # Non-WAV ffmpeg decode fallback (when ffmpeg is available)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        flac_path = tmp_path / "voice_block_0.flac"
        subprocess.run(  # noqa: S603 - fixed local ffmpeg test fixture encode
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(voice_wav), str(flac_path)],
            check=True,
            timeout=15,
        )
        fused_flac = fuse_viseme_cues_with_voice_pcm(
            cues_1x, block_artifacts=[{"audio_path": str(flac_path)}], post_atempo=1.0
        )
        assert any(c["viseme"] == "X" for c in fused_flac)


def test_phase1a_piper_lca_phoneme_timings_and_bundle_payload_hybrid_slicing() -> None:
    # 1. Verify Piper-LCA phoneme_timings export from patched VITS Ceil durations
    provider = PiperFarsiProvider()
    pmap = {"^": [1], "$": [2], "_": [0], " ": [3], "s": [4], "a": [5], "m": [6]}

    class _FakePiperCeilSession:
        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            ids = feed["input"][0]
            # 22050Hz, 0.4s audio, 2 frames per token
            return [[0.0] * 8820, [2.0] * len(ids)]

    provider._session = _FakePiperCeilSession()
    provider._phoneme_id_map = pmap
    provider._phoneme_type = "espeak"
    provider._sample_rate_hz = 22050

    from persiancraft.core.cas import AudioBlockSpec

    block = AudioBlockSpec(
        block_index=0,
        beat_ids=["b1"],
        voice_id="piper_fa",
        model_id="fa_IR-amir-medium",
        combined_tts_text="سلام",
        cache_key="k_piper_ph",
    )
    res = provider.synthesize(block, phonemizer=lambda _txt, _v: "sam")
    assert "phoneme_timings" in res
    ph_timings = res["phoneme_timings"]
    assert [p["phoneme"] for p in ph_timings] == ["s", "a", "m"]
    assert all(p["end_ms"] > p["start_ms"] for p in ph_timings)
    assert extract_piper_phoneme_timings_from_ceil_durations([], []) == []

    # 2. Multi-speaker bundle payload + Tier 0a phoneme_timings + preview + hybrid slicing
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=5000,
        words=[
            WordTiming(
                word="سلام", display_word="سلام", start_ms=200, end_ms=900,
                speaker_id="host_a", beat_id="b1",
            ),
            WordTiming(
                word="دوستان", display_word="دوستان", start_ms=960, end_ms=1800,
                speaker_id="host_a", beat_id="b1",
            ),
            WordTiming(
                word="ببخشید،", display_word="ببخشید،", start_ms=2600, end_ms=3400,
                speaker_id="host_b", beat_id="b2",
            ),
            WordTiming(
                word="واقعا؟!", display_word="واقعا؟!", start_ms=3460, end_ms=4300,
                speaker_id="host_b", beat_id="b2",
            ),
        ],
    )
    payload = build_viseme_bundle_payload(tl, total_duration_ms=5000)
    assert payload["viseme_version"] == "2.0"
    assert payload["viseme_timebase"] == "global_ms"
    assert payload["viseme_lead_ms"] == 35
    assert set(payload["viseme_tracks"].keys()) == {"host_a", "host_b"}
    assert len(payload["viseme_cues"]) <= MAX_VISEME_CUES

    # During host_a's speech (t=1200ms), host_b is strictly 'X' & listening=True!
    b_at_1200 = [
        c for c in payload["viseme_tracks"]["host_b"] if c["start_ms"] <= 1200 < c["end_ms"]
    ]
    assert b_at_1200 and b_at_1200[0]["viseme"] == "X" and b_at_1200[0].get("listening") is True
    assert b_at_1200[0].get("active_speaker_id") == "host_a"

    # Tier 0a phoneme_timings payload path
    ph_arts = [{"phoneme_timings": ph_timings, "speaker_id": "narrator", "aligned_offset_ms": 0}]
    ph_payload = build_viseme_bundle_payload(
        None,
        block_artifacts=ph_arts,
        post_atempo=1.0,
        total_duration_ms=500,
    )
    assert any(c["viseme"] == "D" for c in ph_payload["viseme_cues"])
    assert any(c["viseme"] == "A" for c in ph_payload["viseme_cues"])

    # Mixed blocks (Block 0 word-only, Block 1 Piper phoneme_timings): BOTH blocks animate!
    mixed_tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=2000,
        words=[
            WordTiming(
                word="دست", display_word="دست", start_ms=100, end_ms=700, speaker_id="host_a"
            ),
            WordTiming(
                word="سلام", display_word="سلام", start_ms=1100, end_ms=1500, speaker_id="host_b"
            ),
        ],
    )
    mixed_payload = build_viseme_bundle_payload(
        mixed_tl,
        block_artifacts=[
            {"aligned_offset_ms": 0, "aligned_duration_ms": 1000, "speaker_id": "host_a"},
            {
                "aligned_offset_ms": 1000,
                "aligned_duration_ms": 1000,
                "speaker_id": "host_b",
                "phoneme_timings": ph_timings,
            },
        ],
        post_atempo=1.0,
        total_duration_ms=2000,
    )
    assert any(c["viseme"] != "X" and c["start_ms"] < 800 for c in mixed_payload["viseme_cues"])
    assert any(
        c["viseme"] != "X" and c["start_ms"] >= 950 and c["speaker_id"] == "host_b"
        for c in mixed_payload["viseme_cues"]
    )

    # _cap_cue_list compresses oversized timelines WITHOUT freezing cue #limit over late material
    huge = [
        {
            "start_ms": i * 100,
            "end_ms": (i + 1) * 100,
            "viseme": "X" if i % 15 == 14 else ("D" if i % 2 == 0 else "C"),
            "speaker_id": "narrator",
        }
        for i in range(120)
    ]
    capped = _cap_cue_list(huge, limit=40)
    assert len(capped) <= 40
    assert capped[0]["start_ms"] == 0 and capped[-1]["end_ms"] == 12000
    assert any(c["viseme"] == "X" and c["start_ms"] > 9000 for c in capped)

    # Hybrid tail clipping: cue crossing run_end_ms clips to source run, padding tail with 'X'
    tail_bundle = {
        "viseme_cues": [
            {"start_ms": 1000, "end_ms": 1950, "viseme": "C", "speaker_id": "narrator"},
            {"start_ms": 1950, "end_ms": 2100, "viseme": "D", "speaker_id": "narrator"},
        ],
        "viseme_tracks": {
            "narrator": [
                {"start_ms": 1000, "end_ms": 1950, "viseme": "C", "speaker_id": "narrator"},
                {"start_ms": 1950, "end_ms": 2100, "viseme": "D", "speaker_id": "narrator"},
            ]
        },
    }
    tail_sliced = slice_viseme_bundle_payload(
        tail_bundle, run_start_ms=1000, run_end_ms=2000, effective_run_dur_ms=1250
    )
    assert tail_sliced["viseme_cues"][-2]["end_ms"] == 1000
    assert tail_sliced["viseme_cues"][-1]["viseme"] == "X"
    assert tail_sliced["viseme_cues"][-1]["start_ms"] == 1000
    assert tail_sliced["viseme_cues"][-1]["end_ms"] == 1250

    # Hybrid segment sub-bundle slicing (run_start=2200, run_end=5000, effective_run_dur=2800)
    full_bundle: dict[str, Any] = {
        **payload,
        "composition_graph": {"total_duration_ms": 5000, "layers": []},
        "canvas": {"fps": 30, "total_duration_ms": 5000, "total_frames": 150},
        "beats": [
            {"id": "b1", "start_ms": 0, "end_ms": 2200, "scene_type": "blueprint_puppet"},
            {"id": "b2", "start_ms": 2200, "end_ms": 5000, "scene_type": "blueprint_puppet"},
        ],
        "word_timeline": tl.model_dump(),
        "timeline": tl.model_dump(),
    }
    sub = _build_hybrid_segment_sub_bundle(
        full_bundle,
        run={
            "kind": "cdp_pipe",
            "start_ms": 2200,
            "end_ms": 5000,
            "duration_ms": 2800,
            "beats": [full_bundle["beats"][1]],
        },
    )
    sub_cues = sub["viseme_cues"]
    assert sub_cues[0]["start_ms"] == 0
    assert sub_cues[-1]["end_ms"] == 2800
    assert all(
        sub_cues[i]["end_ms"] == sub_cues[i + 1]["start_ms"] for i in range(len(sub_cues) - 1)
    )
    assert set(sub["viseme_tracks"].keys()) == {"host_a", "host_b"}
    empty_slice = slice_viseme_bundle_payload(
        {}, run_start_ms=0, run_end_ms=100, effective_run_dur_ms=100
    )
    assert empty_slice == {}

    # Preview fallback from beats when word_timeline is None
    preview_beats = [
        {
            "id": "b1",
            "display_text": "سلام دنیای جدید",
            "start_ms": 0,
            "end_ms": 1500,
            "speaker_id": "narrator",
        }
    ]
    preview_payload = build_viseme_bundle_payload(
        None, beats=preview_beats, total_duration_ms=1500
    )
    assert any(c["viseme"] != "X" for c in preview_payload["viseme_cues"])


def test_phase1a_preview_queue_digest_invalidates_on_speaker_and_tone() -> None:
    base = ProjectSpecV1(
        project_meta=ProjectMeta(id="p_dig", title="تست"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=1000,
                speaker_id="host_a",
                tone_tag="conversational_tehrani",
            )
        ],
    )
    changed_speaker = base.model_copy(
        update={"beats": [base.beats[0].model_copy(update={"speaker_id": "host_b"})]}
    )
    changed_tone = base.model_copy(
        update={"beats": [base.beats[0].model_copy(update={"tone_tag": "fast_viral_explainer"})]}
    )
    d_base = compute_project_revision_digest(base)
    assert compute_project_revision_digest(changed_speaker) != d_base
    assert compute_project_revision_digest(changed_tone) != d_base


# ---------------------------------------------------------------------------
# Phase 1B: Pure-ESM Continuous Mouth Morphing, Acting, Multi-Speaker & Random Seek
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_phase1b_esm_mouth_acting_global_sync_speakers_coarticulation_and_seek() -> None:
    mouth_uri = (REPO_ROOT / "renderer/engine/mouth_acting.mjs").as_uri()
    eye_uri = (REPO_ROOT / "renderer/engine/eye_fsm.mjs").as_uri()
    puppet_uri = (REPO_ROOT / "renderer/scenes/blueprint_puppet.mjs").as_uri()
    stage_src = (REPO_ROOT / "renderer/templates/stage.html").read_text(encoding="utf-8")
    assert "visemeTracks: stageState.bundle?.viseme_tracks ?? null" in stage_src
    assert "speechPhrases: stageState.bundle?.speech_phrases ?? null" in stage_src

    script = f"""
import assert from "node:assert/strict";
import {{
  evaluateMouthAtTime,
  drawParametricMouth,
  evaluateFacialActingAtTime,
  resolveVisemeCueIndexBinary,
}} from "{mouth_uri}";
import {{ evaluateEyeState }} from "{eye_uri}";
import {{ renderScene as renderPuppet }} from "{puppet_uri}";

// T5 — Bilabial 'A' full seal & monotonic D -> F coarticulation
const coartCues = [
  {{ start_ms: 0, end_ms: 120, viseme: "A", jaw_amp: 0.0 }},
  {{ start_ms: 120, end_ms: 360, viseme: "D", jaw_amp: 1.0, stress: true }},
  {{ start_ms: 360, end_ms: 600, viseme: "F", jaw_amp: 0.9 }},
];
for (const t of [10, 40, 80, 108]) {{
  const p = evaluateMouthAtTime(coartCues, t);
  assert.ok(p.jawOpen < 0.02, `expected sealed bilabial at ${{t}}ms, got jawOpen=${{p.jawOpen}}`);
  assert.ok(p.lipPress > 0.85, `expected pressed lips at ${{t}}ms, got lipPress=${{p.lipPress}}`);
}}
let prevRound = -1;
for (let t = 325; t <= 395; t += 10) {{
  const p = evaluateMouthAtTime(coartCues, t);
  assert.ok(p.round >= prevRound - 1e-6, `non-monotonic round at ${{t}}ms`);
  prevRound = p.round;
}}
assert.ok(evaluateMouthAtTime(coartCues, 325).round < 0.15);
assert.ok(evaluateMouthAtTime(coartCues, 395).round > 0.95);

// T1 — Beat 2+ Global Sync (t=4500ms, localTimeMs=300ms resolves Beat 2 'F', NOT Beat 0 'D')
const globalBundle = {{
  viseme_version: "2.0",
  viseme_timebase: "global_ms",
  viseme_cues: [
    {{ start_ms: 0, end_ms: 2000, viseme: "D", speaker_id: "host_a", jaw_amp: 1.0 }},
    {{ start_ms: 2000, end_ms: 4200, viseme: "C", speaker_id: "host_a", jaw_amp: 0.85 }},
    {{ start_ms: 4200, end_ms: 6500, viseme: "F", speaker_id: "host_a", jaw_amp: 0.9 }},
  ],
  viseme_tracks: {{
    host_a: [
      {{
        start_ms: 0, end_ms: 2500, viseme: "D",
        speaker_id: "host_a", jaw_amp: 1.0, stress: true,
      }},
      {{
        start_ms: 2500, end_ms: 5000, viseme: "X",
        speaker_id: "host_a", jaw_amp: 0.0, listening: true, active_speaker_id: "host_b",
      }},
    ],
    host_b: [
      {{
        start_ms: 0, end_ms: 2500, viseme: "X",
        speaker_id: "host_b", jaw_amp: 0.0, listening: true, active_speaker_id: "host_a",
      }},
      {{
        start_ms: 2500, end_ms: 5000, viseme: "E",
        speaker_id: "host_b", jaw_amp: 1.05, emph: true,
      }},
    ],
  }},
  speech_phrases: {{
    host_a: [[0, 2500]],
    host_b: [[2500, 5000]],
  }},
}};

const beat2Res = renderPuppet(null, null, {{
  width: 1080,
  height: 1920,
  timeMs: 4500,
  localTimeMs: 300,
  bundle: {{ ...globalBundle, viseme_tracks: null }},
  beat: {{ speaker_id: "host_a", tone_tag: "conversational_tehrani", props: {{}} }},
}});
assert.equal(beat2Res.viseme, "F");

// T2 — Multi-Speaker Isolation (at t=1200ms host_a open > 0.35, host_b strictly X & listening)
const hostA1200 = renderPuppet(null, null, {{
  width: 1080, height: 1920, timeMs: 1200, localTimeMs: 1200,
  bundle: globalBundle,
  beat: {{ speaker_id: "host_a", tone_tag: "fast_viral_explainer", props: {{}} }},
}});
const hostB1200 = renderPuppet(null, null, {{
  width: 1080, height: 1920, timeMs: 1200, localTimeMs: 1200,
  bundle: globalBundle,
  beat: {{ speaker_id: "host_b", tone_tag: "sarcastic_genz", props: {{}} }},
}});
assert.equal(hostA1200.viseme, "D");
assert.ok(hostA1200.jawOpen > 0.35);
assert.equal(hostA1200.listening, false);
assert.equal(hostB1200.viseme, "X");
assert.equal(hostB1200.jawOpen, 0);
assert.equal(hostB1200.listening, true);

// Tone profiles: viral opens wider than suspense; sarcastic_genz has asymmetric brows
const viralPose = evaluateMouthAtTime(coartCues, 220, {{ toneTag: "fast_viral_explainer" }});
const suspensePose = evaluateMouthAtTime(coartCues, 220, {{ toneTag: "suspense_dramatic" }});
assert.ok(viralPose.jawOpen > suspensePose.jawOpen);
const sarcasticAct = evaluateFacialActingAtTime({{
  timeMs: 180, cues: coartCues, speakerId: "host_b", toneTag: "sarcastic_genz",
}});
assert.notEqual(sarcasticAct.leftBrowLiftPx, sarcasticAct.rightBrowLiftPx);

// eye_fsm extraBlinkTimesMs + inherited emotion key ("constructor") fallback
const blinkOn = evaluateEyeState({{ timeMs: 1570, seed: 42, extraBlinkTimesMs: [1500] }});
const blinkOff = evaluateEyeState({{ timeMs: 1570, seed: 42, extraBlinkTimesMs: [] }});
assert.equal(blinkOn.state, "blinking");
assert.ok(blinkOn.openness < 0.15);
assert.ok(blinkOff.openness > 0.8);
const protoEmo = evaluateEyeState({{ timeMs: 500, seed: 42, emotion: "constructor" }});
const neutralEmo = evaluateEyeState({{ timeMs: 500, seed: 42, emotion: "neutral" }});
const angryEmo = evaluateEyeState({{ timeMs: 500, seed: 42, emotion: "angry" }});
assert.deepEqual(protoEmo, neutralEmo);
assert.notEqual(angryEmo.browTiltDeg, neutralEmo.browTiltDeg);

// Short cue between two bilabial seals (A -> 20ms D -> A): unimodal, zero jaw jump!
const squeezeCues = [
  {{ start_ms: 0, end_ms: 100, viseme: "A", jaw_amp: 0.0 }},
  {{ start_ms: 100, end_ms: 120, viseme: "D", jaw_amp: 1.0 }},
  {{ start_ms: 120, end_ms: 220, viseme: "A", jaw_amp: 0.0 }},
];
let prevJaw = evaluateMouthAtTime(squeezeCues, 98).jawOpen;
let closing = false;
for (let t = 99; t <= 122; t += 1) {{
  const curJaw = evaluateMouthAtTime(squeezeCues, t).jawOpen;
  assert.ok(Math.abs(curJaw - prevJaw) < 0.16, `jaw jump at ${{t}}ms: ${{prevJaw}} -> ${{curJaw}}`);
  if (curJaw < prevJaw - 1e-6) {{
    closing = true;
  }} else if (closing) {{
    assert.ok(curJaw <= prevJaw + 1e-6, `upward spike during closure at ${{t}}ms`);
  }}
  prevJaw = curJaw;
}}

// Unsorted & overlapping cue lookup preserves first-match semantics
assert.equal(resolveVisemeCueIndexBinary([
  {{ start_ms: 0, end_ms: 50, viseme: "A" }},
  {{ start_ms: 200, end_ms: 250, viseme: "B" }},
  {{ start_ms: 100, end_ms: 150, viseme: "D" }},
  {{ start_ms: 300, end_ms: 350, viseme: "E" }},
], 110), 2);
assert.equal(resolveVisemeCueIndexBinary([
  {{ start_ms: 0, end_ms: 250, viseme: "D" }},
  {{ start_ms: 100, end_ms: 150, viseme: "E" }},
  {{ start_ms: 300, end_ms: 350, viseme: "F" }},
], 175), 0);

// Cue-gap gesture continuity & post-phrase listener nod & Beat #65+ blink windowing
const gapCues = Array.from({{ length: 14 }}, (_, i) => ({{
  start_ms: i * 75, end_ms: (i + 1) * 75, viseme: "D", stress: i === 13,
}}));
const gapAct = evaluateFacialActingAtTime({{ timeMs: 1060, cues: gapCues, speakerId: "host_a" }});
assert.ok(gapAct.stressPulse > 0, "stress pulse must persist across cue gap");

const nodAct = evaluateFacialActingAtTime({{
  timeMs: 650,
  cues: [{{ start_ms: 0, end_ms: 500, viseme: "X", listening: true, active_speaker_id: "host_a" }},
         {{ start_ms: 500, end_ms: 900, viseme: "X", listening: false }}],
  allPhrases: {{ host_a: [[0, 500]], host_b: [] }},
  speakerId: "host_b",
}});
assert.ok(nodAct.headTiltDeg > 1.0, "listener nod must fire after partner phrase ends");

const manyBeats = Array.from({{ length: 70 }}, (_, i) => (i + 1) * 1000);
const lateBlinkAct = evaluateFacialActingAtTime({{
  timeMs: 66050, cues: [], beatTransitions: manyBeats,
}});
assert.ok(lateBlinkAct.extraBlinkTimesMs.includes(66020), "Beat #66 blink must survive cap");

// Source-coupled timebase: bundle.puppet.viseme_timebase='global_ms' must NOT break local beat cues
const localOverrideRes = renderPuppet(null, null, {{
  width: 1080, height: 1920, timeMs: 5100, localTimeMs: 100,
  bundle: {{ puppet: {{ viseme_timebase: "global_ms" }} }},
  beat: {{ props: {{ puppet: {{ visemeCues: [{{ start_ms: 0, end_ms: 300, viseme: "D" }}] }} }} }},
}});
assert.equal(localOverrideRes.viseme, "D");

// Non-numeric null-proto puppet_state.partner_dir_x & gaze_target must NOT crash frame seek!
const safeObjCtx = (() => {{
  const gradStops = [];
  const grad = {{ addColorStop: (o, c) => gradStops.push(c) }};
  const calls = [];
  return {{
    calls, gradStops,
    createLinearGradient: () => grad, createRadialGradient: () => grad,
    fillRect: () => calls.push("fillRect"), save: () => calls.push("save"),
    restore: () => calls.push("restore"), beginPath: () => calls.push("beginPath"),
    moveTo: () => calls.push("moveTo"), lineTo: () => calls.push("lineTo"),
    arc: () => calls.push("arc"), ellipse: () => calls.push("ellipse"),
    rect: () => calls.push("rect"), translate: () => calls.push("translate"),
    rotate: () => calls.push("rotate"), fill: () => calls.push("fill"),
    stroke: () => calls.push("stroke"),
  }};
}})();
const nullProtoRes = renderPuppet(safeObjCtx, null, {{
  width: 1080, height: 1920, timeMs: 5100, localTimeMs: 100,
  bundle: {{ beats: [{{ duration_ms: 5000 }}, {{ duration_ms: 5000 }}] }},
  beat: {{ puppet_state: {{ partner_dir_x: {{}}, gaze_target: {{}} }}, props: {{}} }},
}});
assert.equal(nullProtoRes.sceneType, "blueprint_puppet");
assert.ok(safeObjCtx.gradStops.includes("#0f2744"), "default bg_mid must stay #0f2744");
assert.ok(safeObjCtx.calls.includes("rotate"), "headTiltDeg rotate must be applied");

// T6 — Deterministic Random Seek Invariance (forward vs shuffled order 100% deepEqual)
const times = [0, 80, 140, 350, 1200, 2520, 2650, 4100];
const shuffled = [4100, 140, 2520, 0, 2650, 80, 1200, 350];
const evalAt = (t) => ({{
  mouth: evaluateMouthAtTime(
    globalBundle.viseme_tracks.host_b, t, {{ toneTag: "fast_viral_explainer" }}
  ),
  act: evaluateFacialActingAtTime({{
    timeMs: t,
    cues: globalBundle.viseme_tracks.host_b,
    phrases: globalBundle.speech_phrases.host_b,
    allPhrases: globalBundle.speech_phrases,
    speakerId: "host_b",
    toneTag: "fast_viral_explainer",
  }}),
}});
const forwardMap = Object.fromEntries(times.map((t) => [t, evalAt(t)]));
const shuffledMap = Object.fromEntries(shuffled.map((t) => [t, evalAt(t)]));
assert.deepEqual(forwardMap, shuffledMap);

// Minimal Canvas2D mock survival (no clip, bezierCurveTo, quadraticCurveTo, roundRect)
const minimalCtx = () => {{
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
    arc: () => calls.push("arc"),
    ellipse: () => calls.push("ellipse"),
    rect: () => calls.push("rect"),
    translate: () => calls.push("translate"),
    rotate: () => calls.push("rotate"),
    fill: () => calls.push("fill"),
    stroke: () => calls.push("stroke"),
  }};
}};
for (const v of ["A", "B", "C", "D", "E", "F", "G", "H", "X"]) {{
  const ctx = minimalCtx();
  const r = renderPuppet(ctx, null, {{
    width: 1080, height: 1920, timeMs: 300, localTimeMs: 300,
    beat: {{ puppet_state: {{ viseme: v, emotion: "happy" }}, props: {{}} }},
  }});
  assert.equal(r.viseme, v);
  assert.ok(ctx.calls.length > 15);
}}

// Unsorted cue fallback in resolveVisemeCueIndexBinary
assert.equal(resolveVisemeCueIndexBinary([
  {{ start_ms: 200, end_ms: 400, viseme: "D" }},
  {{ start_ms: 0, end_ms: 200, viseme: "A" }},
], 50), 1);

console.log(JSON.stringify({{ ok: true }}));
"""
    node_bin = shutil.which("node")
    assert node_bin is not None
    proc = subprocess.run(  # noqa: S603 - fixed local node ESM verification
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout.strip())["ok"] is True
