"""TDD regression tests for ASS v4+ Persian BiDi isolation, chunking, and vertical framing."""

from __future__ import annotations

import re
import time
from pathlib import Path

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
from persiancraft.providers.render.ass_captions import (
    _isolate_ltr_runs,
    build_ass_subtitles,
    format_ass_timestamp,
    wrap_rtl_bidi_line,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"


def _make_9x16_graph(safe_zone_profile: str = "triple_safe") -> object:
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="ass_v2qa",
            title="آزمون زیرنویس",
            aspect_ratio="9:16",
            safe_zone_profile=safe_zone_profile,
        ),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="فشار", tts_text="فشار")],
    )
    return CompositionGraphBuilder().compile(spec, safe_zones_path=CONFIG_DIR / "safe_zones.json")


def _parse_ass_ms(ts: str) -> int:
    h, m, rest = ts.split(":")
    s, cs = rest.split(".")
    return ((int(h) * 3600 + int(m) * 60 + int(s)) * 100 + int(cs)) * 10


def test_bidi_ltr_operator_and_si_tokens() -> None:
    graph = _make_9x16_graph()
    tokens = [
        ("فشارِ", "b1"),
        ("گاز", "b1"),
        ("≈", "b1"),
        ("35,000", "b1"),
        ("PSI", "b1"),
        ("با", "b2"),
        ("<", "b2"),
        ("1", "b2"),
        ("ms", "b2"),
        ("و", "b3"),
        ("<1", "b3"),
        ("ms", "b3"),
        ("با", "b4"),
        ("90,000", "b4"),
        ("RPM", "b4"),
        ("مجموعه", "b5"),
        ("(9", "b5"),
        ("mm", "b5"),
        ("Parabellum)", "b5"),
        ("احتراق", "b6"),
        ("(Deflagration)", "b6"),
        ("آب‌بندی", "b7"),
        ("(Obturation)", "b7"),
    ]
    words = []
    t_ms = 0
    for tok, bid in tokens:
        words.append(
            {
                "word": tok,
                "display_word": tok,
                "start_ms": t_ms,
                "end_ms": t_ms + 200,
                "beat_id": bid,
            }
        )
        t_ms += 200

    ass_text = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=t_ms, words=words),
        graph,
        max_words_per_chunk=5,
    )
    backplates = [line for line in ass_text.splitlines() if line.startswith("Dialogue: 0,")]
    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(dialogues) >= 7
    assert len(backplates) == len(dialogues)
    for bp_line, fg_line in zip(backplates, dialogues, strict=True):
        bp_parts = bp_line.split(",", 9)
        fg_parts = fg_line.split(",", 9)
        assert bp_parts[1:3] == fg_parts[1:3]
        assert bp_parts[3] == "BackPlate"
        assert fg_parts[3] == "Default"
        assert bp_parts[9] == fg_parts[9]
    joined = "\n".join(dialogues)

    for expected_span in (
        "\u202a\u200e≈ 35,000 PSI\u200e\u202c",
        "\u202a\u200e< 1 ms\u200e\u202c",
        "\u202a\u200e<1 ms\u200e\u202c",
        "\u202a\u200e90,000 RPM\u200e\u202c",
        "\u202a\u200e(9 mm Parabellum)\u200e\u202c",
        "\u202a\u200e(Deflagration)\u200e\u202c",
        "\u202a\u200e(Obturation)\u200e\u202c",
    ):
        assert expected_span in joined, f"Missing isolated span {expected_span!r} in:\n{joined}"

    for dline in dialogues:
        payload = dline.rsplit(",,", 1)[1]
        assert payload.startswith("\u202b") and payload.endswith("\u202c")
        assert "{" not in payload and "}" not in payload
        assert payload.count("(") == payload.count(")")

    # Verify Task 3 / PR #35 BackPlate + Default styles and safe_area-respecting MarginV
    backplate_line = next(
        line for line in ass_text.splitlines() if line.startswith("Style: BackPlate,")
    )
    bp_fields = backplate_line.split(",")
    assert bp_fields[3] == "&HFF000000"
    assert bp_fields[5] == "&H78000000"
    assert bp_fields[6] == "&H78000000"
    assert bp_fields[15] == "3"
    assert int(bp_fields[16]) == 12
    assert int(bp_fields[17]) == 0
    assert int(bp_fields[21]) == 500

    style_line = next(line for line in ass_text.splitlines() if line.startswith("Style: Default,"))
    fields = style_line.split(",")
    assert int(fields[2]) == 73
    assert fields[6] == "&H78000000"
    assert fields[15] == "1"
    assert int(fields[16]) >= 5
    assert int(fields[17]) == 2
    assert int(fields[21]) == 500  # triple_safe: 1920 - 1420

    # Explicit youtube_shorts safe_area (1920 - 1460 = 460), bare 9:16 fallback (320), and override
    yt_ass = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=200, words=words[:1]),
        _make_9x16_graph("youtube_shorts"),
    )
    yt_style = next(
        line for line in yt_ass.splitlines() if line.startswith("Style: Default,")
    ).split(",")
    assert int(yt_style[21]) == 460

    bare_ass = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=200, words=words[:1]),
        {"width": 1080, "height": 1920},
    )
    bare_style = next(
        line for line in bare_ass.splitlines() if line.startswith("Style: Default,")
    ).split(",")
    assert int(bare_style[21]) == 320

    override_ass = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=200, words=words[:1]),
        graph,
        margin_v_override=320,
    )
    override_style = next(
        line for line in override_ass.splitlines() if line.startswith("Style: Default,")
    ).split(",")
    assert int(override_style[21]) == 320


def test_ltr_regex_no_redos_catastrophic_backtracking() -> None:
    adversarial = "9" + ("a" * 50) + "!"
    t0 = time.monotonic()
    isolated = _isolate_ltr_runs(adversarial)
    wrapped = wrap_rtl_bidi_line(adversarial)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.05
    assert isolated.endswith("!")
    assert wrapped.startswith("\u202b") and wrapped.endswith("\u202c")


def test_no_glued_words_around_em_dash() -> None:
    graph = _make_9x16_graph()
    raw_words = ["انفجار", "نه", "—", "احتراقِ", "سریع", "(Deflagration)"]
    words = [
        {
            "word": tok,
            "display_word": tok,
            "start_ms": idx * 250,
            "end_ms": (idx + 1) * 250,
            "beat_id": "b1",
        }
        for idx, tok in enumerate(raw_words)
    ]
    ass_text = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=1500, words=words),
        graph,
        max_words_per_chunk=6,
    )
    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue: 1,")]
    payload = " ".join(line.rsplit(",,", 1)[1] for line in dialogues)
    assert "انفجار نه — احتراقِ سریع" in payload
    assert "انفجارنه" not in payload
    assert "—احتراق" not in payload
    assert re.search(r"\u202a\u200e\(Deflagration\)\u200e\u202c", payload)


def test_max_caption_chunk_duration_cap() -> None:
    graph = _make_9x16_graph()
    # 4 words spanning 3,600ms total; with max_chunk_duration_ms=2600 must split safely
    words = [
        {"word": "این", "display_word": "این", "start_ms": 0, "end_ms": 900, "beat_id": "b1"},
        {"word": "فشنگ", "display_word": "فشنگ", "start_ms": 900, "end_ms": 1800, "beat_id": "b1"},
        {
            "word": "بسیار",
            "display_word": "بسیار",
            "start_ms": 1800,
            "end_ms": 2700,
            "beat_id": "b1",
        },
        {"word": "سریع", "display_word": "سریع", "start_ms": 2700, "end_ms": 3600, "beat_id": "b1"},
    ]
    ass_text = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=3600, words=words),
        graph,
        max_words_per_chunk=6,
        max_chunk_duration_ms=2600,
    )
    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(dialogues) >= 2
    for dline in dialogues:
        parts = dline.split(",", 9)
        dur_ms = _parse_ass_ms(parts[2]) - _parse_ass_ms(parts[1])
        assert dur_ms <= 2650, f"Chunk exceeded 2600ms cap: {dur_ms}ms in {dline}"
    assert format_ass_timestamp(0) in dialogues[0]

    # Atomic span packing: parenthesized span stays intact by flushing preceding token before cap
    atomic_words = [
        {"word": "این", "display_word": "این", "start_ms": 0, "end_ms": 800, "beat_id": "b1"},
        {"word": "(9", "display_word": "(9", "start_ms": 800, "end_ms": 1600, "beat_id": "b1"},
        {"word": "mm", "display_word": "mm", "start_ms": 1600, "end_ms": 2400, "beat_id": "b1"},
        {
            "word": "Parabellum)",
            "display_word": "Parabellum)",
            "start_ms": 2400,
            "end_ms": 3200,
            "beat_id": "b1",
        },
        {"word": "است", "display_word": "است", "start_ms": 3200, "end_ms": 4000, "beat_id": "b1"},
    ]
    atomic_ass = build_ass_subtitles(
        WordTimelineV1(source_aligner="test", total_duration_ms=4000, words=atomic_words),
        graph,
        max_words_per_chunk=6,
        max_chunk_duration_ms=2600,
    )
    atomic_dialogues = [
        line for line in atomic_ass.splitlines() if line.startswith("Dialogue: 1,")
    ]
    assert len(atomic_dialogues) == 5
    for dline in atomic_dialogues:
        parts = dline.split(",", 9)
        dur_ms = _parse_ass_ms(parts[2]) - _parse_ass_ms(parts[1])
        assert dur_ms <= 2650
    for mid_line in atomic_dialogues[1:4]:
        plain = re.sub(r"[\u202a-\u202c\u200e]", "", re.sub(r"\{\\c[^}]*\}", "", mid_line))
        assert "(9 mm Parabellum)" in plain
