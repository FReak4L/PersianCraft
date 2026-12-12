"""Weak-model corpus: near-miss inputs a small model writes, each repaired or rejected precisely.

Each case is either auto-fixed (and the repair is reported) or rejected with an error that
names the field and suggests the fix. Silent acceptance of a wrong input is the failure mode
this file guards against.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from persiancraft.core.strict_input import prepare_project_input, repair_persian_text
from persiancraft.providers.director.adapters import MarkdownVideoDirector

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
ZWNJ = "\u200c"


def _md(beat_lines: str, frontmatter: str = "title: آزمون\ncapsule: persian_explainer") -> str:
    return f"---\n{frontmatter}\n---\n## Beat b1 [hook]\n{beat_lines}\n"


def _parse(md: str) -> tuple[object, list[str]]:
    return MarkdownVideoDirector().parse_video_md_with_report(md, config_dir=CONFIG_DIR)


# --------------------------------------------------------------------------------------
# VIDEO.md: near-miss keys are mapped, unknown keys are rejected with a suggestion
# --------------------------------------------------------------------------------------

MAPPED_BULLETS = [
    ("- duration: 3000", "target_duration_ms", 3000),
    ("- scene: kinetic_typo", "scene_type", "kinetic_typo"),
    ("- caption: سلام دنیا", "display_text", "سلام دنیا"),
    ("- text: سلام دنیا", "display_text", "سلام دنیا"),
    ("- transition: crossfade", "transition_in", "crossfade"),
    ("- camera: slow_zoom_in", "camera_preset", "slow_zoom_in"),
]


@pytest.mark.parametrize(("bullet", "field", "expected"), MAPPED_BULLETS)
def test_near_miss_beat_keys_are_mapped_and_reported(
    bullet: str, field: str, expected: object
) -> None:
    lines = bullet if field == "display_text" else f"{bullet}\n- display: سلام دنیا"
    spec, notes = _parse(_md(lines))
    assert getattr(spec.beats[0], field) == expected
    assert any("read as" in note for note in notes)


def test_narration_alias_sets_tts_only() -> None:
    spec, _ = _parse(_md("- display: سلام\n- narration: سلام به همه"))
    assert spec.beats[0].display_text == "سلام"
    assert spec.beats[0].tts_text == "سلام به همه"


REJECTED_BULLETS = [
    ("- durration_ms: 3000", "duration_ms"),
    ("- scene_typ: kinetic_typo", "scene_type"),
    ("- dispaly: سلام", "display"),
    ("- colour: red", None),
]


@pytest.mark.parametrize(("bullet", "suggestion"), REJECTED_BULLETS)
def test_unknown_beat_keys_are_rejected_not_spoken(bullet: str, suggestion: str | None) -> None:
    with pytest.raises(ValueError) as exc:
        _parse(_md(f"- display: سلام\n{bullet}"))
    message = str(exc.value)
    assert "Unknown VIDEO.md key" in message
    assert "beat b1" in message
    if suggestion:
        assert f"Did you mean '{suggestion}'" in message
    assert "- display:" in message


def test_unknown_frontmatter_key_is_rejected_with_suggestion() -> None:
    with pytest.raises(ValueError, match="Did you mean 'aspect_ratio'"):
        _parse(_md("- display: سلام", "title: آزمون\naspect_rato: 9:16"))


def test_frontmatter_alias_is_mapped() -> None:
    spec, notes = _parse(_md("- display: سلام", "title: آزمون\naspect: 16:9"))
    assert spec.project_meta.aspect_ratio == "16:9"
    assert any("'aspect' read as 'aspect_ratio'" in n for n in notes)


def test_unknown_scene_type_is_rejected_with_suggestion() -> None:
    with pytest.raises(ValueError, match="Did you mean 'kinetic_typo'"):
        _parse(_md("- display: سلام\n- scene_type: kinetic_typography"))


def test_unknown_capsule_suggests_closest() -> None:
    with pytest.raises(FileNotFoundError, match="Did you mean 'persian_explainer'"):
        _parse(_md("- display: سلام", "title: آزمون\ncapsule: persian_explainr"))


def test_unknown_tone_is_rejected_with_suggestion() -> None:
    with pytest.raises(ValueError, match="Did you mean 'newsreader_doc'"):
        _parse(_md("- display: سلام", "title: آزمون\ntone_id: newsreader"))


def test_tone_fills_voice_settings_but_respects_explicit_values() -> None:
    spec, notes = _parse(_md("- display: سلام", "title: آزمون\ntone_id: suspense_dramatic"))
    assert spec.audio_config.model_id == "eleven_v4"
    assert spec.audio_config.stability == pytest.approx(0.35)
    assert any("tone 'suspense_dramatic' applied" in n for n in notes)

    explicit, _ = _parse(
        _md(
            "- display: سلام",
            'title: آزمون\ntone_id: suspense_dramatic\naudio_config: {"stability": 0.6}',
        )
    )
    assert explicit.audio_config.stability == pytest.approx(0.6)
    assert explicit.audio_config.model_id == "eleven_v4"


# --------------------------------------------------------------------------------------
# Persian text repair (Arabic letters/digits, half-spaces)
# --------------------------------------------------------------------------------------

TEXT_CASES = [
    ("كتاب خوبي است", "کتاب خوبی است", "arabic_letters_or_digits_folded"),
    ("سال ١٤٠٥", "سال ۱۴۰۵", "arabic_letters_or_digits_folded"),
    ("این کار می شود", f"این کار می{ZWNJ}شود", "zwnj_inserted"),
    ("من نمی دانم", f"من نمی{ZWNJ}دانم", "zwnj_inserted"),
    ("کتاب ها را بخوان", f"کتاب{ZWNJ}ها را بخوان", "zwnj_inserted"),
    ("رنگ های زیبا", f"رنگ{ZWNJ}های زیبا", "zwnj_inserted"),
]


@pytest.mark.parametrize(("raw", "fixed", "kind"), TEXT_CASES)
def test_persian_text_repairs(raw: str, fixed: str, kind: str) -> None:
    out, kinds = repair_persian_text(raw)
    assert out == fixed
    assert kind in kinds


@pytest.mark.parametrize(
    "text",
    [
        f"می{ZWNJ}شود",  # already correct
        "تهران زیباست",  # nothing to fix
        "قدیمی شد",  # 'می' inside a word is not a verb prefix
        "دریای آرام",  # no plural suffix
    ],
)
def test_persian_repair_leaves_correct_text_alone(text: str) -> None:
    out, kinds = repair_persian_text(text)
    assert out == text
    assert kinds == []


def test_repair_is_idempotent() -> None:
    once, _ = repair_persian_text("كتاب ها می شود")
    twice, kinds = repair_persian_text(once)
    assert twice == once
    assert kinds == []


def test_video_md_repairs_text_and_reports_it() -> None:
    spec, notes = _parse(_md("- display: كتاب ها می شود"))
    assert spec.beats[0].display_text == f"کتاب{ZWNJ}ها می{ZWNJ}شود"
    assert any("arabic_letters_or_digits_folded" in n for n in notes)
    assert any("zwnj_inserted" in n for n in notes)


# --------------------------------------------------------------------------------------
# JSON spec input (MCP/API spec_json)
# --------------------------------------------------------------------------------------


def _json_spec(**beat_overrides: object) -> dict[str, object]:
    beat: dict[str, object] = {
        "id": "b1",
        "index": 0,
        "is_hook": True,
        "display_text": "سلام",
        "tts_text": "سلام",
    }
    beat.update(beat_overrides)
    return {"project_meta": {"id": "p1", "title": "آزمون"}, "beats": [beat]}


def test_json_aliases_are_applied_and_reported() -> None:
    data = _json_spec()
    beat = data["beats"][0]  # type: ignore[index]
    beat.pop("display_text")
    beat["displayText"] = "سلام"
    beat["duration_ms"] = 3000
    fixed, notes = prepare_project_input(data)
    assert fixed["beats"][0]["display_text"] == "سلام"
    assert fixed["beats"][0]["target_duration_ms"] == 3000
    assert any("displayText -> display_text" in n for n in notes)


def test_json_unknown_field_is_rejected_with_path_and_suggestion() -> None:
    with pytest.raises(ValueError) as exc:
        prepare_project_input(_json_spec(scene_tpye="kinetic_typo"))
    assert "Unknown field 'beats[0].scene_tpye'" in str(exc.value)
    assert "Did you mean 'scene_type'" in str(exc.value)


def test_json_unknown_top_level_and_meta_fields_are_rejected() -> None:
    data = _json_spec()
    data["beat"] = []
    data["project_meta"]["aspectratio"] = "9:16"  # type: ignore[index]
    with pytest.raises(ValueError) as exc:
        prepare_project_input(data)
    assert "Unknown field 'beat'" in str(exc.value)
    assert "Unknown field 'project_meta.aspectratio'" in str(exc.value)


def test_json_index_is_renumbered_and_text_repaired() -> None:
    data = _json_spec(index=5, display_text="كتاب ها")
    fixed, notes = prepare_project_input(data)
    assert fixed["beats"][0]["index"] == 0
    assert fixed["beats"][0]["display_text"] == f"کتاب{ZWNJ}ها"
    assert any("index -> 0" in n for n in notes)


def test_json_free_form_dicts_are_not_inspected() -> None:
    fixed, _ = prepare_project_input(
        _json_spec(scene_props={"anything": 1}, puppet_state={"pose": "x"})
    )
    assert fixed["beats"][0]["scene_props"] == {"anything": 1}
