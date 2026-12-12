"""TDD + Hypothesis property tests for v2.1 Persian phrase-aware caption splitter & Gate 0."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from persiancraft.core.persian import (
    ZWNJ,
    normalize_persian,
    split_persian_caption_lines,
    visible_persian_len,
)
from persiancraft.core.persian_tones import (
    PERSIAN_TONE_PRESETS,
    PersianTonePreset,
    get_tone_preset,
    list_tone_presets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OVERLAYS_JS = REPO_ROOT / "renderer" / "templates" / "overlays.js"
NODE_BIN = shutil.which("node") or "/usr/bin/node"


def _run_node_esm_json(script: str) -> Any:
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout)


# ---------------------------------------------------------------------------
# Gate 0: PersianTonePreset.register Pydantic v2 zero-UserWarning guarantee
# ---------------------------------------------------------------------------


def test_persian_tones_import_emits_zero_user_warnings_under_w_error() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error::UserWarning",
            "-c",
            (
                "import persiancraft.core.persian_tones as pt; "
                "presets = pt.list_tone_presets(); "
                "assert len(presets) == 5; "
                "assert presets[0].register in ('colloquial', 'formal')"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"Unexpected warning/error:\n{proc.stderr}"


def test_persian_tone_preset_register_backward_compat_and_serialization() -> None:
    preset = get_tone_preset("conversational_tehrani")
    assert preset.register == "colloquial"
    assert get_tone_preset("newsreader_doc").register == "formal"
    assert len(list_tone_presets()) == len(PERSIAN_TONE_PRESETS) == 5

    dumped = preset.model_dump()
    assert dumped["register"] == "colloquial"
    dumped_json = preset.model_dump_json()
    parsed = json.loads(dumped_json)
    assert parsed["register"] == "colloquial"

    rebuilt = PersianTonePreset.model_validate(dumped)
    assert rebuilt == preset
    assert rebuilt.register == "colloquial"

    rebuilt_json = PersianTonePreset.model_validate_json(dumped_json)
    assert rebuilt_json == preset
    assert rebuilt_json.register == "colloquial"

    custom = PersianTonePreset(
        id="custom_compat",
        name_fa="تست سازگاری",
        name_en="Compat Test",
        register="formal",
        wpm_min=120,
        wpm_max=150,
        target_wpm=135.0,
        max_cps=16.0,
        stability=0.5,
        model_id="eleven_v4",
        punctuation_pause_ms={"،": 150, "—": 250, "...": 350, ".": 300, "؟": 300, "!": 250},
    )
    assert custom.register == "formal"
    assert custom.model_dump()["register"] == "formal"


# ---------------------------------------------------------------------------
# VideoLingo + VideoCaptioner 3-Stage Persian Phrase-Aware Caption Splitter
# ---------------------------------------------------------------------------


def test_splitter_never_splits_inside_zwnj_words() -> None:
    text = f"می{ZWNJ}خواهم امروز برمی{ZWNJ}گردم ولی نمی{ZWNJ}توانیم کتاب{ZWNJ}ها را ببینیم"
    lines = split_persian_caption_lines(text, max_chars_per_line=28, max_lines=2)
    assert 1 <= len(lines) <= 2
    joined = " ".join(lines)
    assert joined == text
    for zwnj_word in (
        f"می{ZWNJ}خواهم",
        f"برمی{ZWNJ}گردم",
        f"نمی{ZWNJ}توانیم",
        f"کتاب{ZWNJ}ها",
    ):
        assert any(zwnj_word in line.split(" ") for line in lines), (
            f"ZWNJ token {zwnj_word!r} was corrupted or split across lines: {lines!r}"
        )


@pytest.mark.parametrize(
    ("text", "forbidden_end"),
    [
        ("ما فردا صبح در خانه بزرگ نشستیم", "در"),
        ("او خیلی سریع به مدرسه قدیمی رفت", "به"),
        ("این فیلم کوتاه از داستان واقعی است", "از"),
        ("ما پروژه جدید را با دقت ساختیم", "با"),
        ("این روش ساده برای همه کاربران مفید است", "برای"),
        ("این یک متن زیبا است که در خانه نوشته شد", "که"),
        ("امروز هوا عالی است و همه بیرون رفتند", "و"),
    ],
)
def test_splitter_never_leaves_dangling_preposition_or_conjunction_at_line_end(
    text: str,
    forbidden_end: str,
) -> None:
    lines = split_persian_caption_lines(text, max_chars_per_line=26, max_lines=2)
    assert len(lines) == 2
    assert " ".join(lines) == normalize_persian(text)
    line1_last = lines[0].split(" ")[-1]
    assert line1_last != forbidden_end, (
        f"Dangling token {forbidden_end!r} left at end of line 1: {lines!r}"
    )


def test_splitter_prefers_persian_comma_and_clause_conjunctions() -> None:
    comma_text = "من امروز به مدرسه رفتم، اما دوستم نیامد"
    comma_lines = split_persian_caption_lines(comma_text, max_chars_per_line=28, max_lines=2)
    assert comma_lines == ["من امروز به مدرسه رفتم،", "اما دوستم نیامد"]

    vali_text = "من خیلی تلاش کردم ولی نتیجه خوب نشد"
    vali_lines = split_persian_caption_lines(vali_text, max_chars_per_line=28, max_lines=2)
    assert vali_lines == ["من خیلی تلاش کردم", "ولی نتیجه خوب نشد"]

    chon_text = "امروز بیرون نرفتیم چون باران شدید بود"
    chon_lines = split_persian_caption_lines(chon_text, max_chars_per_line=28, max_lines=2)
    assert chon_lines == ["امروز بیرون نرفتیم", "چون باران شدید بود"]


def test_splitter_avoids_splitting_compound_verbs() -> None:
    text_1 = f"فردا صبح این پروژه را با دقت انجام می{ZWNJ}دهیم"
    lines_1 = split_persian_caption_lines(text_1, max_chars_per_line=28, max_lines=2)
    assert len(lines_1) == 2
    assert " ".join(lines_1) == text_1
    assert any(f"انجام می{ZWNJ}دهیم" in line for line in lines_1), (
        f"Compound verb split across lines: {lines_1!r}"
    )

    text_2 = "ما پروژه مهم را امروز شروع کردیم"
    lines_2 = split_persian_caption_lines(text_2, max_chars_per_line=20, max_lines=2)
    assert len(lines_2) == 2
    assert " ".join(lines_2) == text_2
    assert any("شروع کردیم" in line for line in lines_2), (
        f"Compound verb split across lines: {lines_2!r}"
    )


def test_splitter_avoids_splitting_explicit_ezafe() -> None:
    text = "او کتابِ جدید و مهم را خواند"
    lines = split_persian_caption_lines(text, max_chars_per_line=20, max_lines=2)
    assert len(lines) == 2
    assert " ".join(lines) == text
    assert not lines[0].endswith("کتابِ"), f"Split after explicit Ezafe: {lines!r}"

    text_heh = "این خانهٔ بزرگ و زیبا برای فروش است"
    lines_heh = split_persian_caption_lines(text_heh, max_chars_per_line=24, max_lines=2)
    assert len(lines_heh) == 2
    assert " ".join(lines_heh) == text_heh
    assert not lines_heh[0].endswith("خانهٔ"), f"Split after explicit هٔ Ezafe: {lines_heh!r}"


def test_splitter_produces_balanced_lines_without_one_word_orphan() -> None:
    text = "هوش مصنوعی امروز سرعت تولید محتوا را متحول کرده"
    lines = split_persian_caption_lines(text, max_chars_per_line=28, max_lines=2)
    assert len(lines) == 2
    assert " ".join(lines) == text
    assert len(lines[0].split(" ")) >= 2
    assert len(lines[1].split(" ")) >= 2
    assert abs(visible_persian_len(lines[0]) - visible_persian_len(lines[1])) <= 8


def test_splitter_edge_cases_and_arabic_normalization() -> None:
    assert split_persian_caption_lines("") == []
    assert split_persian_caption_lines("   \t\n  ") == []

    # Single huge word with ZWNJ is never split mid-word
    huge = f"فوق{ZWNJ}العاده{ZWNJ}ترین{ZWNJ}برنامه{ZWNJ}نویسی{ZWNJ}پیشرفته"
    assert split_persian_caption_lines(huge, max_chars_per_line=10, max_lines=2) == [huge]

    # Arabic Kaf/Yeh normalized while preserving ZWNJ
    arabic_raw = f"كتاب جديد در مورد هوش مصنوعي خيلي سريع كار مي{ZWNJ}كند"
    lines = split_persian_caption_lines(arabic_raw, max_chars_per_line=28, max_lines=2)
    assert len(lines) == 2
    assert " ".join(lines) == normalize_persian(arabic_raw)
    assert "\u0643" not in " ".join(lines)
    assert "\u064a" not in " ".join(lines)
    assert ZWNJ in " ".join(lines)

    # max_lines == 1 returns single normalized line
    single = split_persian_caption_lines(arabic_raw, max_chars_per_line=12, max_lines=1)
    assert single == [normalize_persian(arabic_raw)]

    # RTL + LTR mixed numbers/brands preserved intact
    bidi_text = "نسخه جدید GPT-5 در سال 2026 با قیمت $20 منتشر شد"
    bidi_lines = split_persian_caption_lines(bidi_text, max_chars_per_line=28, max_lines=2)
    assert len(bidi_lines) == 2
    assert " ".join(bidi_lines) == bidi_text
    assert any("GPT-5" in line for line in bidi_lines)
    assert any("2026" in line for line in bidi_lines)

    with pytest.raises(ValueError):
        split_persian_caption_lines("سلام دنیا", max_chars_per_line=0)


# ---------------------------------------------------------------------------
# Hypothesis Property Tests
# ---------------------------------------------------------------------------

_PERSIAN_SAMPLE_TOKENS = (
    "سلام",
    "امروز",
    "پروژه",
    "ویدیو",
    "زیبا",
    "سریع",
    "کار",
    "انجام",
    "شروع",
    f"می{ZWNJ}خواهم",
    f"برمی{ZWNJ}گردم",
    f"نمی{ZWNJ}توانیم",
    f"کتاب{ZWNJ}ها",
    f"می{ZWNJ}دهیم",
    "کردیم",
    "است",
    "در",
    "به",
    "از",
    "با",
    "برای",
    "که",
    "و",
    "اما",
    "ولی",
    "چون",
    "را",
    "کتابِ",
    "خانهٔ",
    "رفتم،",
    "GPT-5",
    "2026",
    "۵۰",
)


@settings(max_examples=120, deadline=None)
@given(
    tokens=st.lists(st.sampled_from(_PERSIAN_SAMPLE_TOKENS), min_size=1, max_size=18),
    max_chars=st.integers(min_value=8, max_value=44),
    max_lines=st.integers(min_value=1, max_value=4),
)
def test_hypothesis_lossless_zwnj_preserving_partition(
    tokens: list[str],
    max_chars: int,
    max_lines: int,
) -> None:
    raw = " ".join(tokens)
    expected = normalize_persian(raw)
    lines = split_persian_caption_lines(raw, max_chars_per_line=max_chars, max_lines=max_lines)

    assert 1 <= len(lines) <= max_lines
    assert all(line and line == line.strip() for line in lines)
    assert " ".join(lines) == expected
    assert " ".join(lines).count(ZWNJ) == expected.count(ZWNJ)


# ---------------------------------------------------------------------------
# Live Node.js Parity & Overlay Wiring Test (`renderer/templates/overlays.js`)
# ---------------------------------------------------------------------------


def test_node_overlays_js_splitter_parity_and_multiline_caption_rendering() -> None:
    parity_cases = [
        {"text": "", "maxChars": 28, "maxLines": 2},
        {"text": "سلام دنیا", "maxChars": 28, "maxLines": 2},
        {
            "text": (
                f"می{ZWNJ}خواهم امروز برمی{ZWNJ}گردم ولی نمی{ZWNJ}توانیم کتاب{ZWNJ}ها را ببینیم"
            ),
            "maxChars": 28,
            "maxLines": 2,
        },
        {
            "text": "من امروز به مدرسه رفتم، اما دوستم نیامد",
            "maxChars": 28,
            "maxLines": 2,
        },
        {
            "text": "من خیلی تلاش کردم ولی نتیجه خوب نشد",
            "maxChars": 28,
            "maxLines": 2,
        },
        {
            "text": f"فردا صبح این پروژه را با دقت انجام می{ZWNJ}دهیم",
            "maxChars": 28,
            "maxLines": 2,
        },
        {
            "text": "این یک متن زیبا است که در خانه نوشته شد",
            "maxChars": 26,
            "maxLines": 2,
        },
        {
            "text": "او کتابِ جدید و مهم را خواند",
            "maxChars": 20,
            "maxLines": 2,
        },
        {
            "text": "نسخه جدید GPT-5 در سال 2026 با قیمت $20 منتشر شد",
            "maxChars": 28,
            "maxLines": 2,
        },
        {
            "text": f"فوق{ZWNJ}العاده{ZWNJ}ترین{ZWNJ}برنامه{ZWNJ}نویسی{ZWNJ}پیشرفته",
            "maxChars": 10,
            "maxLines": 2,
        },
        {
            "text": "امروز هوا خیلی خوب است و ما به پارک رفتیم تا کمی استراحت کنیم",
            "maxChars": 24,
            "maxLines": 3,
        },
        {
            "text": "\u2003سلام دنیا",
            "maxChars": 9,
            "maxLines": 2,
        },
        {
            "text": "\u00a0\u2000\u202f\u205f\u3000می\u200cخواهم\u2003برگردم\u3000",
            "maxChars": 16,
            "maxLines": 2,
        },
    ]

    expected_python = [
        split_persian_caption_lines(
            c["text"],
            max_chars_per_line=c["maxChars"],
            max_lines=c["maxLines"],
        )
        for c in parity_cases
    ]

    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{
  splitPersianCaptionLines,
  renderCompositionLayers,
}} from {json.dumps(overlays_url)};

const cases = {json.dumps(parity_cases, ensure_ascii=False)};
const jsResults = cases.map((c) =>
  splitPersianCaptionLines(c.text, c.maxChars, c.maxLines)
);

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

// Verify multi-line fallback caption rendering uses splitPersianCaptionLines with <br>
const doc = makeMockDoc();
const root = doc.createElement("div");
const graph = {{
  width: 1080,
  height: 1920,
  fps: 60,
  total_duration_ms: 4000,
  layers: [
    {{
      id: "cap_static",
      layer_type: "rtl_captions",
      z_index: 50,
      rect: {{ x: 60, y: 1100, width: 840, height: 220 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{
        text: "من امروز به مدرسه رفتم، اما دوستم نیامد",
        max_chars_per_line: 28,
        max_lines: 2,
      }},
    }},
  ],
}};
renderCompositionLayers(root, graph, 500, null);

const captionLine = root.children[0].children[0];
const renderedParts = captionLine.children.map((c) =>
  c.tagName === "br" ? "<br>" : c.textContent,
);

// Verify multi-word timeline chunk wraps cleanly while short karaoke stays single-line
const doc2 = makeMockDoc();
const root2 = doc2.createElement("div");
const longChunkWords = ["من", "امروز", "به", "مدرسه", "رفتم،", "اما", "دوستم", "نیامد"].map(
  (w, idx) => ({{ word: w, display_word: w, start_ms: idx * 300, end_ms: (idx + 1) * 300 }}),
);
const graphLongTimeline = {{
  width: 1080,
  height: 1920,
  fps: 60,
  total_duration_ms: 4000,
  layers: [
    {{
      id: "cap_timeline_long",
      layer_type: "rtl_captions",
      z_index: 50,
      rect: {{ x: 60, y: 1100, width: 840, height: 220 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ max_words_per_chunk: 8, max_chars_per_line: 28, max_lines: 2 }},
    }},
  ],
}};
renderCompositionLayers(root2, graphLongTimeline, 100, {{ words: longChunkWords }});
const longTimelineParts = root2.children[0].children[0].children.map((c) =>
  c.tagName === "br" ? "<br>" : c.textContent,
);

const doc3 = makeMockDoc();
const root3 = doc3.createElement("div");
const singleWordTimeline = {{
  words: [{{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 500 }}],
}};
const graphSingleKaraoke = {{
  width: 1080,
  height: 1920,
  fps: 60,
  total_duration_ms: 1000,
  layers: [
    {{
      id: "cap_single",
      layer_type: "rtl_captions",
      z_index: 50,
      rect: {{ x: 60, y: 1100, width: 840, height: 220 }},
      time_window: {{ start_ms: 0, end_ms: 1000 }},
      props: {{ max_words_per_chunk: 1 }},
    }},
  ],
}};
renderCompositionLayers(root3, graphSingleKaraoke, 100, singleWordTimeline);
const singleKaraokeParts = root3.children[0].children[0].children.map((c) =>
  c.tagName === "br" ? "<br>" : c.textContent,
);

console.log(JSON.stringify({{ jsResults, renderedParts, longTimelineParts, singleKaraokeParts }}));
"""
    res = _run_node_esm_json(script)
    assert res["jsResults"] == expected_python
    assert res["renderedParts"] == ["من امروز به مدرسه رفتم،", "<br>", "اما دوستم نیامد"]
    assert "<br>" in res["longTimelineParts"]
    br_idx = res["longTimelineParts"].index("<br>")
    assert "".join(res["longTimelineParts"][:br_idx]) == "من امروز به مدرسه رفتم،"
    assert "".join(res["longTimelineParts"][br_idx + 1 :]) == "اما دوستم نیامد"
    assert res["singleKaraokeParts"] == ["سلام"]


# ---------------------------------------------------------------------------
# CodeRabbit PR #23 Regression & Performance Tests (#13, #14, #15, #16, #17a/b)
# ---------------------------------------------------------------------------


def test_cr13_linear_zwnj_whitespace_normalization_50k_spaces() -> None:
    """Finding #13: 50,000-space input without ZWNJ must run in linear time (< 100ms)."""
    payload = " " * 50_000 + "سلام"

    t0 = time.perf_counter()
    py_norm = normalize_persian(payload)
    py_lines = split_persian_caption_lines(payload, max_chars_per_line=28, max_lines=2)
    py_ms = (time.perf_counter() - t0) * 1000.0
    assert py_norm == "سلام"
    assert py_lines == ["سلام"]
    assert py_ms < 100.0, f"Python normalization took {py_ms:.2f}ms (expected < 100ms)"

    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{ performance }} from "node:perf_hooks";
import {{ splitPersianCaptionLines }} from {json.dumps(overlays_url)};

const payload = " ".repeat(50000) + "سلام";
const t0 = performance.now();
const lines = splitPersianCaptionLines(payload, 28, 2);
const elapsedMs = performance.now() - t0;
console.log(JSON.stringify({{ lines, elapsedMs }}));
"""
    res = _run_node_esm_json(script)
    assert res["lines"] == ["سلام"]
    assert res["elapsedMs"] < 100.0, (
        f"Node.js ZWNJ whitespace normalization took {res['elapsedMs']:.2f}ms (expected < 100ms)"
    )


def test_cr14_unicode_edge_whitespace_parity_python_vs_node() -> None:
    """Finding #14: leading EM SPACE and Unicode spaces must match identically in Python and JS."""
    cases = [
        {"text": "\u2003سلام دنیا", "maxChars": 9, "maxLines": 2},
        {"text": "\u2003سلام\u2003دنیا\u2003", "maxChars": 9, "maxLines": 2},
        {
            "text": "\u00a0\u2000\u200a\u202f\u205f\u3000سلام دنیا\u3000",
            "maxChars": 9,
            "maxLines": 2,
        },
        {"text": "\u2003\u2000\u3000", "maxChars": 9, "maxLines": 2},
        {"text": f"\u2003می{ZWNJ}خواهم\u2003دنیا", "maxChars": 12, "maxLines": 2},
    ]
    py_results = [
        split_persian_caption_lines(
            c["text"], max_chars_per_line=c["maxChars"], max_lines=c["maxLines"]
        )
        for c in cases
    ]
    assert py_results[0] == ["سلام دنیا"]
    assert py_results[3] == []
    assert ZWNJ in " ".join(py_results[4])

    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{ splitPersianCaptionLines }} from {json.dumps(overlays_url)};
const cases = {json.dumps(cases, ensure_ascii=False)};
const jsResults = cases.map((c) => splitPersianCaptionLines(c.text, c.maxChars, c.maxLines));
console.log(JSON.stringify({{ jsResults }}));
"""
    res = _run_node_esm_json(script)
    assert res["jsResults"] == py_results


@pytest.mark.parametrize("vav_index", [25, 26])
def test_cr15_large_input_remaining_capacity_guard_no_overflow(vav_index: int) -> None:
    """Finding #15: 260 1-letter tokens + 'و' at pos 25/26 fit cleanly <= 51 chars in 10 lines."""
    tokens = ["س"] * 260
    tokens[vav_index] = "و"
    text = " ".join(tokens)

    py_lines = split_persian_caption_lines(text, max_chars_per_line=51, max_lines=10)
    assert len(py_lines) == 10
    assert " ".join(py_lines) == text
    assert all(visible_persian_len(line) <= 51 for line in py_lines), (
        f"Python overflowed 51 chars: {[visible_persian_len(line) for line in py_lines]}"
    )

    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{ splitPersianCaptionLines }} from {json.dumps(overlays_url)};
const text = {json.dumps(text, ensure_ascii=False)};
const lines = splitPersianCaptionLines(text, 51, 10);
console.log(JSON.stringify({{ lines }}));
"""
    res = _run_node_esm_json(script)
    js_lines = res["lines"]
    assert js_lines == py_lines
    assert len(js_lines) == 10
    assert all(visible_persian_len(line) <= 51 for line in js_lines), (
        f"Node.js overflowed 51 chars: {[visible_persian_len(line) for line in js_lines]}"
    )


def test_cr16_single_table_dp_high_line_budget_and_js_memoization() -> None:
    """Finding #16: 256 words x 28 chars with max_lines=100 finishes < 200ms in Python & Node.js."""
    word = "ا" * 28
    text = " ".join([word] * 256)

    t0 = time.perf_counter()
    py_lines = split_persian_caption_lines(text, max_chars_per_line=28, max_lines=100)
    py_ms = (time.perf_counter() - t0) * 1000.0
    assert len(py_lines) == 100
    assert " ".join(py_lines) == text
    assert py_ms < 200.0, f"Python split took {py_ms:.2f}ms (expected < 200ms)"

    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{ performance }} from "node:perf_hooks";
import {{ splitPersianCaptionLines }} from {json.dumps(overlays_url)};

const word = "ا".repeat(28);
const text = Array.from({{ length: 256 }}, () => word).join(" ");
const t0 = performance.now();
const jsLines = splitPersianCaptionLines(text, 28, 100);
const elapsedMs = performance.now() - t0;

// Verify bounded LRU cache returns defensive copies across 1800 repeated video frames.
const caption = "من امروز به مدرسه رفتم، اما دوستم نیامد";
const first = splitPersianCaptionLines(caption, 28, 2);
first.push("MUTATED");
const tCache0 = performance.now();
let second = null;
for (let f = 0; f < 1800; f += 1) {{
  second = splitPersianCaptionLines(caption, 28, 2);
}}
const cacheElapsedMs = performance.now() - tCache0;

console.log(JSON.stringify({{ jsLines, elapsedMs, second, cacheElapsedMs }}));
"""
    res = _run_node_esm_json(script)
    assert res["jsLines"] == py_lines
    assert res["elapsedMs"] < 200.0, (
        f"Node.js split took {res['elapsedMs']:.2f}ms (expected < 200ms)"
    )
    assert res["second"] == ["من امروز به مدرسه رفتم،", "اما دوستم نیامد"]
    assert res["cacheElapsedMs"] < 100.0


def test_cr17_atomic_timed_entry_breaks_and_zwnj_merged_entries() -> None:
    """Findings #17a & #17b: atomic multi-word and ZWNJ-split timed caption entries."""
    overlays_url = OVERLAYS_JS.as_uri()
    script = f"""
import {{ renderCompositionLayers }} from {json.dumps(overlays_url)};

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

function renderTimedCaption(wordTexts, props, timeMs = 100) {{
  const doc = makeMockDoc();
  const root = doc.createElement("div");
  const words = wordTexts.map((w, idx) => ({{
    word: w,
    display_word: w,
    start_ms: idx * 300,
    end_ms: (idx + 1) * 300,
  }}));
  const graph = {{
    width: 1080,
    height: 1920,
    fps: 60,
    total_duration_ms: 4000,
    layers: [
      {{
        id: "cap_cr17",
        layer_type: "rtl_captions",
        z_index: 50,
        rect: {{ x: 60, y: 1100, width: 840, height: 220 }},
        time_window: {{ start_ms: 0, end_ms: 4000 }},
        props,
      }},
    ],
  }};
  renderCompositionLayers(root, graph, timeMs, {{ words }});
  const lineEl = root.children[0].children[0];
  return {{
    parts: lineEl.children.map((c) => (c.tagName === "br" ? "<br>" : c.textContent)),
    wordSpans: lineEl.children
      .filter((c) => c.tagName === "span")
      .map((c) => ({{
        text: c.textContent,
        active: c.getAttribute("data-active") === "true",
      }})),
  }};
}}

// Bug #17a: multi-word timed entry ["سلام دنیا", "خانه", "کتاب"], cap 9, 2 lines
const res17a = renderTimedCaption(
  ["سلام دنیا", "خانه", "کتاب"],
  {{ max_words_per_chunk: 3, max_chars_per_line: 9, max_lines: 2 }},
  100,
);

// Bug #17b: split ZWNJ entries ["می\\u200c", "خواهم", "امروز", "برگردم"], cap 12, 2 lines
const res17b = renderTimedCaption(
  ["می\\u200c", "خواهم", "امروز", "برگردم"],
  {{ max_words_per_chunk: 4, max_chars_per_line: 12, max_lines: 2 }},
  400,
);

console.log(JSON.stringify({{ res17a, res17b }}));
"""
    res = _run_node_esm_json(script)

    # #17a assertions: <br> strictly after "سلام دنیا", NOT after "خانه"
    parts_a = res["res17a"]["parts"]
    assert "<br>" in parts_a, f"Expected <br> in {parts_a!r}"
    br_a = parts_a.index("<br>")
    assert "".join(parts_a[:br_a]) == "سلام دنیا"
    assert "".join(parts_a[br_a + 1 :]) == "خانه کتاب"
    assert [s["text"] for s in res["res17a"]["wordSpans"]] == ["سلام دنیا", "خانه", "کتاب"]
    assert res["res17a"]["wordSpans"][0]["active"] is True

    # #17b assertions: <br> strictly after "خواهم", NEVER between "می\u200c" and "خواهم"
    parts_b = res["res17b"]["parts"]
    assert "<br>" in parts_b, f"Expected <br> in {parts_b!r}"
    br_b = parts_b.index("<br>")
    assert "".join(parts_b[:br_b]) == f"می{ZWNJ}خواهم"
    assert "".join(parts_b[br_b + 1 :]) == "امروز برگردم"
    assert [s["text"] for s in res["res17b"]["wordSpans"]] == [
        f"می{ZWNJ}",
        "خواهم",
        "امروز",
        "برگردم",
    ]
    assert res["res17b"]["wordSpans"][1]["active"] is True
