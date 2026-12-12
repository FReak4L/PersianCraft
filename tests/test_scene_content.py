"""Real videos never show a scene template's sample content (found by the small-model test)."""

from __future__ import annotations

import pytest

from persiancraft.compositor.linter import ProjectLinter
from persiancraft.compositor.scene_content import fill_scene_text_defaults, missing_scene_content
from persiancraft.core.domain import ProjectSpecV1


def _spec(**beat: object) -> ProjectSpecV1:
    base: dict[str, object] = {
        "id": "b1",
        "index": 0,
        "is_hook": True,
        "display_text": "گربه‌ها چرا خرخر می‌کنند؟",
        "tts_text": "گربه‌ها چرا خرخر می‌کنند؟",
    }
    base.update(beat)
    return ProjectSpecV1.model_validate(
        {"project_meta": {"id": "p1", "title": "آزمون"}, "beats": [base]}
    )


@pytest.mark.parametrize(
    ("scene", "props", "missing"),
    [
        ("whiteboard_stroke", {}, "steps"),
        ("whiteboard_stroke", {"steps": []}, "steps"),
        ("whiteboard_stroke", {"steps": [{"label": "الف"}]}, None),
        ("data_kpi_chart", {}, "bars"),
        ("data_kpi_chart", {"bars": [{"label": "الف", "value": 1}]}, None),
        ("data_kpi_chart", {"chart_type": "kpi_counter"}, "value"),
        ("data_kpi_chart", {"chart_type": "kpi_counter", "value": 42}, None),
        ("split_compare", {"slot_a": {"title": "الف"}}, "slot_a and slot_b"),
        ("split_compare", {"slot_a": {"title": "الف"}, "slot_b": {"title": "ب"}}, None),
        ("split_compare", {"left": "۱۴۰۴", "right": "۱۴۰۵"}, None),
        ("split_compare", {"before": {"title": "قبل"}, "after": {"title": "بعد"}}, None),
        ("data_kpi_chart", {"kpi_label": "رشد", "kpi_value": "+۴۲٪"}, None),
        ("kinetic_typo", {}, None),
        ("photo_kenburns", {}, None),
    ],
)
def test_missing_scene_content(scene: str, props: dict, missing: str | None) -> None:
    assert missing_scene_content(scene, props) == missing


def test_headline_falls_back_to_beat_caption_without_audio_tags() -> None:
    props = fill_scene_text_defaults("whiteboard_stroke", {}, "[excited] گربه‌ها خرخر می‌کنند")
    assert props["headline"] == "گربه‌ها خرخر می‌کنند"
    kept = fill_scene_text_defaults("kinetic_typo", {"title": "تیتر من"}, "متن بیت")
    assert "headline" not in kept and kept["title"] == "تیتر من"
    comic = fill_scene_text_defaults("comic_drama", {}, "یک تصمیم عجیب")
    assert comic["caption"] == "یک تصمیم عجیب"


def test_linter_r23_is_error_on_live_runs_and_warn_otherwise() -> None:
    spec = _spec(scene_type="whiteboard_stroke")
    dry = {i.rule_id: i for i in ProjectLinter().lint(spec).issues}
    live = {i.rule_id: i for i in ProjectLinter().lint(spec, live_run=True).issues}
    assert dry["R23_SCENE_CONTENT_MISSING"].severity == "WARN"
    assert live["R23_SCENE_CONTENT_MISSING"].severity == "ERROR"
    assert "kinetic_typo" in live["R23_SCENE_CONTENT_MISSING"].message
    assert '"steps"' in live["R23_SCENE_CONTENT_MISSING"].message


def test_linter_quiet_when_content_present() -> None:
    spec = _spec(scene_type="whiteboard_stroke", scene_props={"steps": [{"label": "الف"}]})
    rules = {i.rule_id for i in ProjectLinter().lint(spec, live_run=True).issues}
    assert "R23_SCENE_CONTENT_MISSING" not in rules


def test_render_bundle_beats_carry_the_caption_as_headline() -> None:
    from persiancraft.core.domain import WordTimelineV1
    from persiancraft.pipeline.runner import _build_timed_render_beats

    spec = _spec(scene_type="kinetic_typo")
    timeline = WordTimelineV1(source_aligner="none", total_duration_ms=2500, words=[])
    beats = _build_timed_render_beats(spec, timeline, 2500)
    assert beats[0]["scene_props"]["headline"] == "گربه‌ها چرا خرخر می‌کنند؟"


def test_natural_prop_names_are_mapped_for_the_renderer() -> None:
    from persiancraft.compositor.scene_content import normalize_scene_props

    kpi = normalize_scene_props("data_kpi_chart", {"kpi_label": "رشد", "kpi_value": "+۴۲٫۵٪"})
    assert kpi["chart_type"] == "kpi_counter"
    assert kpi["value"] == 42.5 and kpi["prefix"] == "+" and kpi["suffix"] == "٪"
    assert kpi["headline"] == "رشد"
    compare = normalize_scene_props("split_compare", {"left": "۱۴۰۴", "right": "۱۴۰۵"})
    assert compare["slot_a"] == {"title": "۱۴۰۴"} and compare["slot_b"] == {"title": "۱۴۰۵"}
