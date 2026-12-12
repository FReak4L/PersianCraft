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
    assert kpi["decimals"] == 1
    assert kpi["headline"] == "رشد"
    compare = normalize_scene_props("split_compare", {"left": "۱۴۰۴", "right": "۱۴۰۵"})
    assert compare["slot_a"] == {"title": "۱۴۰۴"} and compare["slot_b"] == {"title": "۱۴۰۵"}


# --------------------------------------------------------------------------------------
# Regression tests for PR #27 audit findings (P0-1..P0-3, P1-1..P1-4, P2-2)
# --------------------------------------------------------------------------------------


def test_kpi_thousand_separators_and_suffix_digits_are_preserved() -> None:
    from persiancraft.compositor.scene_content import normalize_scene_props

    latin = normalize_scene_props("data_kpi_chart", {"kpi_value": "12,900,000"})
    assert latin["chart_type"] == "kpi_counter"
    assert latin["value"] == 12900000.0
    assert "suffix" not in latin

    persian = normalize_scene_props("data_kpi_chart", {"kpi_value": "۱۲٬۹۰۰٬۰۰۰ ۲ نفر"})
    assert persian["value"] == 12900000.0
    assert persian["suffix"] == "۲ نفر"


def test_kpi_decimals_and_negative_signs_with_prefix() -> None:
    from persiancraft.compositor.scene_content import normalize_scene_props

    neg_pct = normalize_scene_props("data_kpi_chart", {"kpi_value": "-12.5%"})
    assert neg_pct["value"] == -12.5
    assert neg_pct["decimals"] == 1
    assert neg_pct["suffix"] == "%"
    assert "prefix" not in neg_pct

    unicode_minus = normalize_scene_props("data_kpi_chart", {"kpi_value": "−۵٫۱۲۳۴٪"})
    assert unicode_minus["value"] == -5.1234
    assert unicode_minus["decimals"] == 3
    assert unicode_minus["suffix"] == "٪"

    with_prefix = normalize_scene_props("data_kpi_chart", {"prefix": "$", "kpi_value": "-12.5"})
    assert with_prefix["value"] == -12.5
    assert with_prefix["prefix"] == "$"
    assert with_prefix["decimals"] == 1

    neg_currency = normalize_scene_props("data_kpi_chart", {"kpi_value": "-$12.5"})
    assert neg_currency["value"] == -12.5
    assert neg_currency["prefix"] == "$"


def test_booleans_empty_dicts_and_non_numeric_kpi_are_caught_by_r23() -> None:
    assert missing_scene_content("split_compare", {"left": True, "right": False}) == (
        "slot_a and slot_b"
    )
    assert missing_scene_content("split_compare", {"slot_a": {}, "slot_b": {}}) == (
        "slot_a and slot_b"
    )
    assert (
        missing_scene_content("split_compare", {"slot_a": {"title": ""}, "slot_b": {"title": " "}})
        == "slot_a and slot_b"
    )
    assert (
        missing_scene_content("split_compare", {"slot_a": {}, "left": "الف", "right": "ب"}) is None
    )
    assert missing_scene_content("whiteboard_stroke", {"steps": [{}]}) == "steps"
    assert missing_scene_content("data_kpi_chart", {"bars": [{}]}) == "bars"
    assert (
        missing_scene_content("data_kpi_chart", {"chart_type": "kpi_counter", "value": True})
        == "value"
    )
    assert missing_scene_content("data_kpi_chart", {"kpi_value": True}) == "value"
    assert missing_scene_content("data_kpi_chart", {"kpi_value": "زیاد"}) == "value"
    assert missing_scene_content("data_kpi_chart", {"kpi_value": ""}) == "value"


def test_code_walkthrough_r23_requires_code_or_lines() -> None:
    assert missing_scene_content("code_walkthrough", {}) == "code or lines"
    assert missing_scene_content("code_walkthrough", {"lines": [""]}) == "code or lines"
    assert missing_scene_content("code_walkthrough", {"code": "print('hi')"}) is None
    assert missing_scene_content("code_walkthrough", {"lines": ["x = 1"]}) is None


def test_linter_checks_hook_variants_for_r23() -> None:
    from persiancraft.core.domain import BeatSpec

    spec = _spec(scene_type="kinetic_typo")
    spec.hook_variants = [
        [
            BeatSpec(
                id="hv1",
                index=0,
                is_hook=True,
                display_text="نسخه دوم",
                tts_text="نسخه دوم",
                scene_type="whiteboard_stroke",
            )
        ]
    ]
    report = ProjectLinter().lint(spec, live_run=True)
    r23 = [i for i in report.issues if i.rule_id == "R23_SCENE_CONTENT_MISSING"]
    assert len(r23) == 1
    assert r23[0].beat_id == "hook_variant[0].hv1"
    assert r23[0].severity == "ERROR"


async def test_mcp_project_lint_live_run_flag_and_r11_guidance(tmp_path: object) -> None:
    from pathlib import Path

    from persiancraft.core.container import build_container
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset

    root = Path(str(tmp_path))
    settings = Settings(
        env="test",
        data_dir=root / "data",
        assets_dir=root / "assets",
        backups_dir=root / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )
    container = build_container(settings)
    toolset = PersianCraftMcpToolset(container)
    try:
        video_md = (
            "---\n"
            "title: آزمون\n"
            'disclosure: {"realistic_synthetic_visuals": true}\n'
            "---\n"
            "## Beat b1 [hook]\n"
            "- display: سلام\n"
        )
        created = await toolset.project_create_or_update(video_md=video_md, project_id="r11_p")
        assert created["ok"] is True

        live = await toolset.project_lint("r11_p")
        assert live["ok"] is True and live["passed"] is False
        r11_live = next(
            i
            for i in live["qa_report"]["issues"]
            if i["rule_id"] == "R11_SYNTHETIC_DISCLOSURE_GATE"
        )
        assert r11_live["severity"] == "ERROR"
        assert "studio_disclosure_confirmed=true" in r11_live["message"]

        draft = await toolset.project_lint("r11_p", live_run=False)
        assert draft["ok"] is True and draft["passed"] is True
        r11_draft = next(
            i
            for i in draft["qa_report"]["issues"]
            if i["rule_id"] == "R11_SYNTHETIC_DISCLOSURE_GATE"
        )
        assert r11_draft["severity"] == "WARN"
    finally:
        await container.aclose()
