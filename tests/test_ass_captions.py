"""TDD regression tests for ASS v4+ Persian BiDi isolation, chunking, and vertical framing."""

from __future__ import annotations

import re
from pathlib import Path

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
from persiancraft.providers.render.ass_captions import build_ass_subtitles, format_ass_timestamp

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"


def _make_9x16_graph() -> object:
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="ass_v2qa",
            title="آزمون زیرنویس",
            aspect_ratio="9:16",
            safe_zone_profile="triple_safe",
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
    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue:")]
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

    # Verify Task 3 style geometry & high-contrast typography on 1080x1920
    style_line = next(line for line in ass_text.splitlines() if line.startswith("Style: Default,"))
    fields = style_line.split(",")
    assert int(fields[2]) == 73
    assert fields[6] == "&H78000000"
    assert int(fields[16]) >= 5
    assert int(fields[17]) == 2
    assert 300 <= int(fields[21]) <= 340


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
    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue:")]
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
    dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue:")]
    assert len(dialogues) >= 2
    for dline in dialogues:
        parts = dline.split(",", 9)
        dur_ms = _parse_ass_ms(parts[2]) - _parse_ass_ms(parts[1])
        assert dur_ms <= 2650, f"Chunk exceeded 2600ms cap: {dur_ms}ms in {dline}"
    assert format_ass_timestamp(0) in dialogues[0]
