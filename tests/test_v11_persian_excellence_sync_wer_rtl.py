"""PE2 regression suite: 1-to-N crosswalk, atempo A/V sync, Persian ASR WER/CER & RTL captions."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from evals.harness import run_eval_suite
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.container import build_container
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    VoiceProvenance,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.persian import NBSP, ZWNJ, estimate_persian_duration_ms
from persiancraft.core.persian_tones import estimate_tone_duration_ms
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineRunOptions,
    _rescale_word_timeline_for_atempo,
)
from persiancraft.providers.aligner.adapters import (
    ElevenLabsNativeAligner,
    FasterWhisperStableTsAligner,
    _map_crosswalk_to_display,
)
from persiancraft.providers.audio.master import (
    FfmpegTwoPassAudioMaster,
    resolve_effective_post_atempo,
)
from persiancraft.providers.persian_nlp.adapters import (
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
)
from persiancraft.providers.voice.elevenlabs_qa_scribe import (
    MAX_SCRIBE_KEYTERM_CHARS,
    ElevenLabsScribeV3Client,
    _normalize_persian_asr,
    compute_persian_wer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEMPLATES_DIR = REPO_ROOT / "renderer" / "templates"
CAPTIONS_CSS = TEMPLATES_DIR / "captions_rtl.css"
OVERLAYS_JS = TEMPLATES_DIR / "overlays.js"


def _char_alignment_for_text(text: str, step_s: float = 0.05) -> dict[str, Any]:
    chars = list(text)
    return {
        "characters": chars,
        "character_start_times_seconds": [round(i * step_s, 4) for i in range(len(chars))],
        "character_end_times_seconds": [round((i + 1) * step_s, 4) for i in range(len(chars))],
    }


def _run_node_esm_json(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node executable is required"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"Node script failed:\n{proc.stderr}"
    return dict(json.loads(proc.stdout))


# ---------------------------------------------------------------------------
# 1. Crosswalk 1-to-N non-duplication & NBSP non-shift
# ---------------------------------------------------------------------------


def test_crosswalk_1_to_n_no_duplication_on_numbers_and_golden_case_02() -> None:
    aligner = ElevenLabsNativeAligner()

    # Expanded 1200 (3 TTS tokens) & 10K (2 TTS tokens) must emit 6 unique display words.
    display_text = "قیمتش 1200 تومن برای 10K کاربره"
    tts_text = "قیمتش هزار و دویست تومن برای ده هزار کاربره"
    tl = aligner.align(
        Path("price.wav"),
        display_text,
        raw_alignment=_char_alignment_for_text(tts_text),
    )
    assert [w.display_word for w in tl.words] == [
        "قیمتش",
        "1200",
        "تومن",
        "برای",
        "10K",
        "کاربره",
    ]
    assert tl.words[1].word == "هزار و دویست"
    assert tl.words[4].word == "ده هزار"
    for idx, w in enumerate(tl.words):
        assert w.end_ms >= w.start_ms
        if idx > 0:
            assert w.start_ms >= tl.words[idx - 1].end_ms

    # Golden Case 02: Jalali date (9 TTS tokens) & $50 (2 TTS tokens) emit 5 display words.
    pipe = PersianTextPipeline(
        normalizer=ShekarNormalizerAdapter(use_shekar=False),
        g2p=PersianG2pTinyAdapter(use_onnx=False),
    )
    disp_02, tts_02, _ = pipe.prepare("تاریخ ۱۴۰۵/۰۹/۲۱ قیمتش $50 بود.")
    tl_02 = aligner.align(
        Path("case02.wav"),
        disp_02,
        raw_alignment=_char_alignment_for_text(tts_02),
    )
    assert [w.display_word for w in tl_02.words] == [
        "تاریخ",
        "۱۴۰۵/۰۹/۲۱",
        "قیمتش",
        "$50",
        "بود.",
    ]
    assert "بیست و یکم آذر هزار و چهارصد و پنج" in tl_02.words[1].word
    assert tl_02.words[3].word == "پنجاه دلار"


def test_crosswalk_nbsp_tokens_never_shift_subsequent_word_indices() -> None:
    fw = FasterWhisperStableTsAligner()

    # NBSP inside a single parsed TTS item must NOT split and shift "سلام" / "دنیا".
    parsed = [
        {"word": f"در{NBSP}خانه", "start_ms": 0, "end_ms": 400},
        {"word": "سلام", "start_ms": 420, "end_ms": 750},
        {"word": "دنیا", "start_ms": 760, "end_ms": 1100},
    ]
    tl_same = fw.align(
        Path("nbsp.wav"),
        f"در{NBSP}خانه سلام دنیا",
        raw_alignment={"words": parsed},
    )
    assert [(w.display_word, w.start_ms, w.end_ms) for w in tl_same.words] == [
        (f"در{NBSP}خانه", 0, 400),
        ("سلام", 420, 750),
        ("دنیا", 760, 1100),
    ]

    # Even when display_text uses ASCII spaces, trailing words stay locked to exact timestamps,
    # and the shared parsed interval [0, 400] is partitioned with positive duration for both words.
    tl_space = fw.align(
        Path("nbsp_space.wav"),
        "در خانه سلام دنیا",
        raw_alignment={"words": parsed},
    )
    assert [w.display_word for w in tl_space.words] == ["در", "خانه", "سلام", "دنیا"]
    assert tl_space.words[0].start_ms == 0
    assert tl_space.words[0].end_ms > tl_space.words[0].start_ms
    assert tl_space.words[1].start_ms == tl_space.words[0].end_ms
    assert tl_space.words[1].end_ms == 400
    assert tl_space.words[1].end_ms > tl_space.words[1].start_ms
    assert tl_space.words[-2].display_word == "سلام"
    assert (tl_space.words[-2].start_ms, tl_space.words[-2].end_ms) == (420, 750)
    assert tl_space.words[-1].display_word == "دنیا"
    assert (tl_space.words[-1].start_ms, tl_space.words[-1].end_ms) == (760, 1100)

    # Empty inputs remain safe and monotonic.
    assert _map_crosswalk_to_display("سلام", []) == ([], [])
    fb_words, fb_cw = _map_crosswalk_to_display("", parsed)
    assert len(fb_words) == 3
    assert fb_cw[0]["match_type"] == "inserted"


def test_crosswalk_weighted_allocation_for_adjacent_expanded_tokens() -> None:
    aligner = ElevenLabsNativeAligner()
    # Adjacent Jalali date (9 spoken) + $50 (2 spoken) = 11 tokens in one replace span.
    display_text = "۱۴۰۵/۰۹/۲۱ $50"
    tts_text = "بیست و یکم آذر هزار و چهارصد و پنج پنجاه دلار"
    tl = aligner.align(
        Path("adjacent.wav"),
        display_text,
        raw_alignment=_char_alignment_for_text(tts_text),
    )
    assert [w.display_word for w in tl.words] == ["۱۴۰۵/۰۹/۲۱", "$50"]
    assert tl.words[0].word == "بیست و یکم آذر هزار و چهارصد و پنج"
    assert tl.words[1].word == "پنجاه دلار"
    assert tl.words[0].end_ms > tl.words[0].start_ms
    assert tl.words[1].start_ms >= tl.words[0].end_ms
    assert tl.words[1].end_ms > tl.words[1].start_ms


def test_aligners_preserve_spoken_only_tail_duration_without_displaying_tail() -> None:
    # Offline Faster-Whisper path: spoken-only tail ends at 1000ms while displayed ends at 700ms.
    fw = FasterWhisperStableTsAligner()
    parsed = [
        {"word": "سلام", "start_ms": 0, "end_ms": 300},
        {"word": "دنیا", "start_ms": 320, "end_ms": 700},
        {"word": "دوستان", "start_ms": 720, "end_ms": 1000},
    ]
    fw_tl = fw.align(
        Path("tail_offline.wav"),
        "سلام دنیا",
        raw_alignment={"words": parsed},
    )
    assert [w.display_word for w in fw_tl.words] == ["سلام", "دنیا"]
    assert fw_tl.words[-1].end_ms == 700
    assert fw_tl.total_duration_ms == 1000

    # Native ElevenLabs path: omit spoken-only tail from captions but keep total_duration_ms.
    native = ElevenLabsNativeAligner()
    native_tl = native.align(
        Path("tail_native.wav"),
        "سلام دنیا",
        raw_alignment=_char_alignment_for_text("سلام دنیا دوستان", step_s=0.1),
    )
    assert [w.display_word for w in native_tl.words] == ["سلام", "دنیا"]
    assert native_tl.words[-1].end_ms < native_tl.total_duration_ms
    assert native_tl.total_duration_ms == 1600


# ---------------------------------------------------------------------------
# 2. post_atempo timeline rescaling & multi-block crosswalk index offsetting
# ---------------------------------------------------------------------------


def test_rescale_word_timeline_for_atempo_108_syncs_within_itu_15ms() -> None:
    tl = WordTimelineV1(
        source_aligner="elevenlabs_native_ts",
        total_duration_ms=30_000,
        words=[
            WordTiming(word="اول", display_word="اول", start_ms=0, end_ms=10_000),
            WordTiming(word="دوم", display_word="دوم", start_ms=10_000, end_ms=20_000),
            WordTiming(word="سوم", display_word="سوم", start_ms=20_000, end_ms=30_000),
        ],
    )
    rescaled = _rescale_word_timeline_for_atempo(tl, 1.08)
    assert rescaled.total_duration_ms == 27_778
    assert rescaled.words[-1].end_ms == 27_778
    assert abs(rescaled.total_duration_ms - (30_000 / 1.08)) <= 15

    # Identity and invalid atempo values leave timeline untouched.
    assert _rescale_word_timeline_for_atempo(tl, 1.0) is tl
    assert _rescale_word_timeline_for_atempo(tl, 0.0) is tl
    assert _rescale_word_timeline_for_atempo(tl, float("nan")) is tl
    assert _rescale_word_timeline_for_atempo(tl, 1.0004) is tl


def test_post_atempo_3_decimal_quantization_matches_ffmpeg_and_timeline() -> None:
    master = FfmpegTwoPassAudioMaster()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_atempo_q", title="کوآنتیزه", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=2000,
            )
        ],
        audio_config=AudioConfigSpec(post_atempo=1.04951),
    )
    assert resolve_effective_post_atempo(1.04951) == 1.05
    stages_atempo = master.build_master_filtergraph(spec, use_librubberband=False)
    stages_rb = master.build_master_filtergraph(spec, use_librubberband=True)
    assert "atempo=1.050" in stages_atempo
    assert "rubberband=tempo=1.050:formant=preserved" in stages_rb

    tl_60s = WordTimelineV1(
        source_aligner="elevenlabs_native_ts",
        total_duration_ms=60_000,
        words=[WordTiming(word="پایان", display_word="پایان", start_ms=0, end_ms=60_000)],
    )
    rescaled = _rescale_word_timeline_for_atempo(tl_60s, 1.04951)
    assert rescaled.total_duration_ms == round(60_000 / 1.050)
    assert rescaled.words[-1].end_ms == round(60_000 / 1.050)

    # Values rounding to 1.000 are consistently skipped by both FFmpeg and timeline rescaling.
    spec_near_one = spec.model_copy(
        update={"audio_config": AudioConfigSpec(post_atempo=1.0004)}
    )
    assert resolve_effective_post_atempo(1.0004) is None
    assert all(
        not stage.startswith(("atempo=", "rubberband="))
        for stage in master.build_master_filtergraph(spec_near_one)
    )
    assert _rescale_word_timeline_for_atempo(tl_60s, 1.0004) is tl_60s


@pytest.mark.asyncio
async def test_runner_applies_atempo_rescaling_and_offsets_multiblock_crosswalk(
    tmp_path: Path,
) -> None:
    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )
    container = build_container(settings)
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_atempo", title="تست همگام", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="قیمت 1200 تومن",
                tts_text="قیمت هزار و دویست تومن",
                target_duration_ms=2400,
            ),
            BeatSpec(
                id="b1",
                index=1,
                display_text="برای 10K کاربر",
                tts_text="برای ده هزار کاربر",
                target_duration_ms=2400,
            ),
        ],
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="inf_persian_clone_01",
            model_id="eleven_v4_turbo",
            post_atempo=1.08,
        ),
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            studio_disclosure_confirmed=True,
        ),
    )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
    )

    async def _mock_synth(block: AudioBlockSpec) -> dict[str, Any]:
        text = "قیمت هزار و دویست تومن" if block.block_index == 0 else "برای ده هزار کاربر"
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": _char_alignment_for_text(text, step_s=0.1),
            "ext": "flac",
        }

    runner = ModularPipelineRunner(container)
    result = await runner.run(
        "proj_atempo",
        PipelineRunOptions(dry_run=False, expected_max_credits=500),
        synthesizer=_mock_synth,
    )

    wt = result.render_bundle["word_timeline"]
    assert result.render_bundle["timeline"] == wt
    assert [w["display_word"] for w in wt["words"]] == [
        "قیمت",
        "1200",
        "تومن",
        "برای",
        "10K",
        "کاربر",
    ]

    # Raw total = 2200ms (block 0) + 1800ms (block 1) = 4000ms -> round(4000 / 1.08) = 3704ms.
    assert wt["total_duration_ms"] == round(4000 / 1.08)

    # Multi-block token_crosswalk must offset display_index (0..5) and tts_indices (0..8) cleanly!
    cw = wt["token_crosswalk"]
    assert [entry["display_index"] for entry in cw] == [0, 1, 2, 3, 4, 5]
    assert cw[1]["tts_indices"] == [1, 2, 3]
    assert cw[3]["tts_indices"] == [5]
    assert cw[4]["tts_indices"] == [6, 7]
    assert all("tts_index" not in entry for entry in cw)


# ---------------------------------------------------------------------------
# 3. Normalized Persian ASR WER, CER & 50-char keyterm cap
# ---------------------------------------------------------------------------


def test_persian_asr_normalizer_wer_normalized_cer_and_50char_keyterm_cap() -> None:
    # ZWNJ vs split clitics + Alef/Hamza/Heh + digits-vs-words all normalize identically.
    assert _normalize_persian_asr(f"می{ZWNJ}خواهم کتاب{ZWNJ}ها را بخوانم") == (
        _normalize_persian_asr("می خواهم کتاب ها را بخوانم")
    )
    assert _normalize_persian_asr("آسمان أبی و خانهٔ بزرگ‌تر") == (
        _normalize_persian_asr("اسمان ابی و خانه بزرگ تر")
    )
    assert _normalize_persian_asr("قیمت ۱۲۰۰ تومان") == _normalize_persian_asr(
        "قیمت هزار و دویست تومان"
    )
    assert _normalize_persian_asr("عدد ١٢", verbalize_numbers=False) == "عدد 12"

    # ZWNJ/space pair -> wer_normalized == 0.0, cer == 0.0.
    zwnj_score = compute_persian_wer(
        f"می{ZWNJ}خواهم کتاب{ZWNJ}ها را بخوانم",
        "می خواهم کتاب ها را بخوانم",
    )
    assert zwnj_score["wer_normalized"] == 0.0
    assert zwnj_score["cer"] == 0.0
    assert zwnj_score["wer"] > 0.0  # strict raw WER remains backward-compatible

    # Digit-vs-word pair -> wer_normalized == 0.0, cer == 0.0.
    num_score = compute_persian_wer("قیمت ۱۲۰۰ تومان است", "قیمت هزار و دویست تومان است")
    assert num_score["wer_normalized"] == 0.0
    assert num_score["cer"] == 0.0

    # Dropped/corrupted word fails normalized WER and CER.
    bad_score = compute_persian_wer(
        f"می{ZWNJ}خواهم کتاب{ZWNJ}ها را بخوانم",
        "می خواهم را بخوانم",
    )
    assert bad_score["wer_normalized"] == pytest.approx(0.25)
    assert bad_score["cer"] > 0.15

    # Scribe v3 50-char per-keyterm cap + deduplication after trimming.
    assert MAX_SCRIBE_KEYTERM_CHARS == 50
    scribe = ElevenLabsScribeV3Client()
    long_single = "k" * 75
    long_phrase = " ".join(["کلمه"] * 20)
    fields = scribe.build_transcribe_fields(
        language_code="fa",
        keyterms=["تهران", long_single, "k" * 60, long_phrase, "   "],
    )
    terms = fields["keyterms"]
    assert all(1 <= len(t) <= 50 for t in terms)
    assert terms[0] == "تهران"
    assert terms[1] == "k" * 50
    assert len(terms) == 3  # "k"*75 and "k"*60 deduplicate after 50-char cap


# ---------------------------------------------------------------------------
# 4. RTL CSS invariants & overlays.js LTR grouping, particle-safe chunking & color guard
# ---------------------------------------------------------------------------


def test_captions_rtl_css_inline_bidi_ss01_reset_and_active_scale() -> None:
    css = CAPTIONS_CSS.read_text(encoding="utf-8")

    # .sc-caption-line uses inline BiDi flow (block + center + word-spacing), NOT flex.
    line_match = re.search(r"\.sc-layer-rtl_captions\s+\.sc-caption-line\s*\{([^}]*)\}", css)
    assert line_match is not None
    line_block = line_match.group(1)
    assert "display: block;" in line_block
    assert "display: flex" not in line_block
    assert "text-align: center;" in line_block
    assert "word-spacing: 0.14em;" in line_block
    assert 'font-feature-settings: "locl" 1, "calt" 1, "kern" 1, "ss01" 1;' in line_block

    # <bdi dir="ltr"> disables Vazirmatn ss01 numeral leak and enables tabular numerals.
    bdi_match = re.search(
        r'\[dir="rtl"\]\s+bdi\[dir="ltr"\],\s*bdi\[dir="ltr"\]\s*\{([^}]*)\}', css
    )
    assert bdi_match is not None
    assert 'font-feature-settings: "ss01" 0, "tnum" 1;' in bdi_match.group(1)

    # Active word uses scale(1.04) and horizontal margin-inline: 3px to prevent collision.
    word_match = re.search(r"\.sc-layer-rtl_captions\s+\.sc-caption-word\s*\{([^}]*)\}", css)
    assert word_match is not None
    assert "margin-inline: 3px;" in word_match.group(1)

    active_match = re.search(
        r"\.sc-layer-rtl_captions\s+\.sc-caption-word--active\s*\{([^}]*)\}", css
    )
    assert active_match is not None
    assert "transform: scale(1.04);" in active_match.group(1)
    assert "scale(1.08)" not in active_match.group(1)

    # Zero non-zero letter-spacing on any RTL selector.
    for sel, body in re.findall(r"([^{}]+)\{([^}]*)\}", css):
        if "letter-spacing" in body:
            assert '[dir="ltr"]' in sel, f"Unexpected letter-spacing on RTL selector {sel!r}"


def test_overlays_js_ltr_grouping_particle_chunking_outline_and_color_allowlist() -> None:
    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{
  computeCaptionChunks,
  renderCompositionLayers,
  sanitizeCssColor,
}} from {json.dumps(overlays_url)};

function makeMockDoc() {{
  class MockNode {{
    constructor(nodeType, tagName = "") {{
      this.nodeType = nodeType;
      this.tagName = tagName;
      this.children = [];
      this.attributes = {{}};
      this.style = {{}};
      this.className = "";
      this._text = "";
      this.ownerDocument = doc;
    }}
    get firstChild() {{ return this.children[0] || null; }}
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      if (this.children.length === 0) return this._text;
      return this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{
    createElement(tag) {{ return new MockNode(1, tag.toLowerCase()); }},
    createTextNode(text) {{
      const n = new MockNode(3, "#text");
      n._text = String(text);
      return n;
    }},
  }};
  return doc;
}}

// 1. Particle-safe chunking (default 3 words; no trailing forward particle; no leading "را")
const forwardWords = ["این", "کار", "در", "خانه", "عالی", "است"].map((w, i) => ({{
  word: w, display_word: w, start_ms: i * 400, end_ms: (i + 1) * 400,
}}));
const forwardChunks = computeCaptionChunks(forwardWords).map((c) =>
  forwardWords.slice(c.start, c.end).map((w) => w.display_word),
);

const raWords = ["من", "این", "کتاب", "را", "خواندم"].map((w, i) => ({{
  word: w, display_word: w, start_ms: i * 400, end_ms: (i + 1) * 400,
}}));
const raChunks = computeCaptionChunks(raWords).map((c) =>
  raWords.slice(c.start, c.end).map((w) => w.display_word),
);

// 2. Multi-word LTR grouping ("مدل GPT 5 Pro") + outline on text span only
const doc = makeMockDoc();
const root = doc.createElement("div");
const graph = {{
  width: 1080,
  height: 1920,
  fps: 60,
  total_duration_ms: 4000,
  layers: [
    {{
      id: "cap",
      layer_type: "rtl_captions",
      z_index: 50,
      rect: {{ x: 60, y: 1100, width: 840, height: 220 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ max_words_per_chunk: 4 }},
    }},
    {{
      id: "bar_bad",
      layer_type: "progress_bar",
      z_index: 60,
      rect: {{ x: 0, y: 0, width: 1080, height: 10 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{
        track_color: "url(https://evil.example/leak.png)",
        fill_color: "#38bdf8",
      }},
    }},
  ],
}};
const timeline = {{
  words: [
    {{ word: "مدل", display_word: "مدل", start_ms: 0, end_ms: 500 }},
    {{ word: "GPT", display_word: "GPT", start_ms: 500, end_ms: 1000 }},
    {{ word: "5", display_word: "5", start_ms: 1000, end_ms: 1500 }},
    {{ word: "Pro", display_word: "Pro", start_ms: 1500, end_ms: 2000 }},
  ],
}};
renderCompositionLayers(root, graph, 700, timeline);

function walk(node, fn) {{
  fn(node);
  for (const c of node.children || []) walk(c, fn);
}}

let captionLineClass = "";
let ltrGroupText = null;
let ltrGroupDir = null;
let textOutlineCount = 0;
let activeWordText = null;
let badTrackBg = null;
let goodFillBg = null;

walk(root, (n) => {{
  if (n.className.includes("sc-caption-line")) captionLineClass = n.className;
  if (n.tagName === "bdi" && n.className.includes("sc-ltr-group")) {{
    ltrGroupText = n.textContent;
    ltrGroupDir = n.attributes["dir"];
  }}
  if (n.className.includes("sc-caption-word-text") && n.className.includes("sc-fa-outline")) {{
    textOutlineCount += 1;
  }}
  if (n.attributes["data-active"] === "true") activeWordText = n.textContent;
  if (n.className === "sc-progress-track") badTrackBg = n.style.background || null;
  if (n.className === "sc-progress-fill") goodFillBg = n.style.background || null;
}});

console.log(JSON.stringify({{
  forwardChunks,
  raChunks,
  captionLineClass,
  ltrGroupText,
  ltrGroupDir,
  textOutlineCount,
  activeWordText,
  badTrackBg,
  goodFillBg,
  colorChecks: {{
    hex3: sanitizeCssColor("#f0a"),
    hex6: sanitizeCssColor("#38bdf8"),
    rgba: sanitizeCssColor("rgba(15, 23, 42, 0.78)"),
    urlInject: sanitizeCssColor("url(https://evil.example/x)"),
    semiInject: sanitizeCssColor("#fff; background-image: url(x)"),
    exprInject: sanitizeCssColor("expression(alert(1))"),
  }},
}}));
"""
    res = _run_node_esm_json(script)
    assert res["forwardChunks"] == [["این", "کار"], ["در", "خانه", "عالی"], ["است"]]
    assert res["raChunks"] == [["من", "این", "کتاب", "را"], ["خواندم"]]
    assert "sc-fa-outline" not in res["captionLineClass"]
    assert res["ltrGroupDir"] == "ltr"
    assert res["ltrGroupText"] == "GPT 5 Pro"
    assert res["textOutlineCount"] == 4
    assert res["activeWordText"] == "GPT"
    assert res["badTrackBg"] is None
    assert res["goodFillBg"] == "#38bdf8"
    assert res["colorChecks"] == {
        "hex3": "#f0a",
        "hex6": "#38bdf8",
        "rgba": "rgba(15, 23, 42, 0.78)",
        "urlInject": None,
        "semiInject": None,
        "exprInject": None,
    }


# ---------------------------------------------------------------------------
# 5. Linter tts_text duration estimate & 13/13 Golden Evals
# ---------------------------------------------------------------------------


def test_linter_estimates_duration_from_tts_text_with_display_fallback() -> None:
    linter = ProjectLinter()
    display = "تاریخ ۱۴۰۵/۰۹/۲۱ قیمتش $50 بود."
    tts = "تاریخ بیست و یکم آذر هزار و چهارصد و پنج قیمتش پنجاه دلار بود."

    spec_verbalized = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_dur", title="مدت زمان", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text=display,
                tts_text=tts,
                target_duration_ms=5500,
            )
        ],
    )
    rep = linter.lint(spec_verbalized)
    expected_tts_ms = estimate_persian_duration_ms(tts)
    expected_disp_ms = estimate_persian_duration_ms(display)
    assert expected_tts_ms > expected_disp_ms * 2
    assert rep.metrics["estimated_persian_duration_ms"] == expected_tts_ms

    # Blank tts_text falls back cleanly to display_text.
    spec_fallback = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_dur_fb", title="مدت زمان", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا خوش اومدی",
                tts_text="   ",
                target_duration_ms=2500,
            )
        ],
    )
    rep_fb = linter.lint(spec_fallback)
    assert rep_fb.metrics["estimated_persian_duration_ms"] == estimate_persian_duration_ms(
        "سلام دنیا خوش اومدی"
    )


def test_overlays_js_edge_punct_linear_time_and_consecutive_forward_particles() -> None:
    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{ computeCaptionChunks }} from {json.dumps(overlays_url)};

// 1. Consecutive forward-binding particles must extend through the full chain.
const chainWords = ["و", "تا", "به", "خانه", "برسی"].map((w, i) => ({{
  word: w, display_word: w, start_ms: i * 300, end_ms: (i + 1) * 300,
}}));
const chainChunks = computeCaptionChunks(chainWords, 3).map((c) =>
  chainWords.slice(c.start, c.end).map((w) => w.display_word),
);

// All-particle input terminates cleanly without infinite loop.
const allParticleWords = ["و", "تا", "به"].map((w, i) => ({{
  word: w, display_word: w, start_ms: i * 300, end_ms: (i + 1) * 300,
}}));
const allParticleChunks = computeCaptionChunks(allParticleWords, 2).map((c) =>
  allParticleWords.slice(c.start, c.end).map((w) => w.display_word),
);

// Punctuation-wrapped particle still stripped accurately.
const punctParticleWords = ["این", "کار", "(در،)", "خانه"].map((w, i) => ({{
  word: w, display_word: w, start_ms: i * 300, end_ms: (i + 1) * 300,
}}));
const punctParticleChunks = computeCaptionChunks(punctParticleWords, 3).map((c) =>
  punctParticleWords.slice(c.start, c.end).map((w) => w.display_word),
);

// 2. Linear-time edge-punctuation stripping on adversarial 16k comma input (< 20ms).
const adversarial = "a" + ",".repeat(16000) + "a";
const advWords = [
  {{ word: adversarial, display_word: adversarial, start_ms: 0, end_ms: 500 }},
  {{ word: "خانه", display_word: "خانه", start_ms: 500, end_ms: 1000 }},
];
const t0 = performance.now();
const advChunks = computeCaptionChunks(advWords, 1);
const elapsedMs = performance.now() - t0;

console.log(JSON.stringify({{
  chainChunks,
  allParticleChunks,
  punctParticleChunks,
  advChunkCount: advChunks.length,
  elapsedMs,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["chainChunks"] == [["و", "تا", "به", "خانه"], ["برسی"]]
    assert res["allParticleChunks"] == [["و", "تا", "به"]]
    assert res["punctParticleChunks"] == [["این", "کار"], ["(در،)", "خانه"]]
    assert res["advChunkCount"] == 2
    assert res["elapsedMs"] < 20.0


def test_linter_joins_beats_with_newlines_for_question_classifier_isolation() -> None:
    linter = ProjectLinter()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_q_iso", title="سوال", lang="fa"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="چرا رفتی",
                tts_text="چرا رفتی",
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="b1",
                index=1,
                is_hook=False,
                display_text="آیا می‌آیی؟",
                tts_text="   ",  # exercises per-beat display fallback alongside newline join
                target_duration_ms=2000,
            ),
        ],
        extensions={"tone_preset": "conversational_tehrani"},
    )
    rep = linter.lint(spec)
    expected_newline_ms = estimate_tone_duration_ms(
        "چرا رفتی\nآیا می‌آیی؟", tone_id="conversational_tehrani"
    )
    buggy_space_ms = estimate_tone_duration_ms(
        "چرا رفتی آیا می‌آیی؟", tone_id="conversational_tehrani"
    )
    assert expected_newline_ms > buggy_space_ms
    assert rep.metrics["estimated_persian_duration_ms"] == expected_newline_ms


def test_golden_eval_suite_13_cases_pass_pow_3() -> None:
    report = run_eval_suite(trials=3)
    assert report["total_cases"] == 13
    assert report["pass_at_k"] == 1.0
    assert report["pass_pow_k"] == 1.0
    assert report["all_passed"] is True
    case_ids = {item["id"] for item in report["results"]}
    assert {
        "case_11_crosswalk_1_to_n_no_dup",
        "case_12_scribe_wer_cer_persian_norm",
        "case_13_atempo_timeline_sync",
    }.issubset(case_ids)
