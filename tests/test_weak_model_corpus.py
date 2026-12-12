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


# --------------------------------------------------------------------------------------
# Linter safety net for specs that bypassed the input boundary (persisted / legacy)
# --------------------------------------------------------------------------------------


def _lint_rules(**beat_overrides: object) -> dict[str, str]:
    from persiancraft.compositor.linter import ProjectLinter
    from persiancraft.core.domain import ProjectSpecV1

    data = _json_spec(**beat_overrides)
    report = ProjectLinter().lint(ProjectSpecV1.model_validate(data))
    return {issue.rule_id: issue.message for issue in report.issues}


def test_linter_warns_on_unknown_scene_with_suggestion() -> None:
    rules = _lint_rules(scene_type="kinetic_typography")
    assert "Did you mean 'kinetic_typo'" in rules["R22_UNKNOWN_SCENE_OR_TONE"]


def test_linter_warns_on_unknown_tone_tag() -> None:
    rules = _lint_rules(tone_tag="excited_hook")
    assert "has no effect" in rules["R22_UNKNOWN_SCENE_OR_TONE"]


def test_linter_warns_when_more_than_two_audio_tags() -> None:
    rules = _lint_rules(tts_text="[excited] سلام [laughs] به [whispers] همه")
    assert "R21_AUDIO_TAG_LIMIT" in rules


def test_linter_audio_tag_in_caption_says_where_to_move_it() -> None:
    rules = _lint_rules(display_text="[excited] سلام")
    assert "Move it to tts_text" in rules["R05_CAPTION_AUDIO_TAGS"]


def test_linter_reads_tone_id_written_by_video_md() -> None:
    from persiancraft.compositor.linter import _extract_project_tone_id
    from persiancraft.core.domain import ProjectSpecV1

    data = _json_spec()
    data["extensions"] = {"tone_id": "newsreader_doc"}
    assert _extract_project_tone_id(ProjectSpecV1.model_validate(data)) == "newsreader_doc"


# --------------------------------------------------------------------------------------
# MCP boundary: repairs are reported back to the model, bad JSON is refused with a path
# --------------------------------------------------------------------------------------


async def test_mcp_reports_repairs_and_refuses_unknown_json_fields(tmp_path: Path) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset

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
    toolset = PersianCraftMcpToolset(container)
    try:
        created = await toolset.project_create_or_update(
            video_md=_md("- caption: كتاب ها"), project_id="weak_md"
        )
        assert created["ok"] is True
        assert any("read as 'display'" in r for r in created["input_repairs"])
        assert any("arabic_letters_or_digits_folded" in r for r in created["input_repairs"])

        bad = await toolset.project_create_or_update(spec_json=_json_spec(scene_tpye="x"))
        assert bad["ok"] is False
        assert bad["error"]["code"] == "invalid_input"
        assert "beats[0].scene_tpye" in bad["error"]["message"]
        assert bad["error"]["details"]["hint"]

        good = await toolset.project_create_or_update(spec_json=_json_spec(displayText="سلام"))
        assert good["ok"] is False  # display_text also present -> duplicate alias is refused
        fixed = _json_spec()
        fixed["beats"][0]["duration"] = 3000  # type: ignore[index]
        ok = await toolset.project_create_or_update(spec_json=fixed)
        assert ok["ok"] is True
        assert any("duration -> target_duration_ms" in r for r in ok["input_repairs"])
    finally:
        await container.aclose()


# --------------------------------------------------------------------------------------
# Regression tests for PR #25 review findings (1-8)
# --------------------------------------------------------------------------------------


def test_linter_r21_counts_audio_tags_only_not_ipa_spans() -> None:
    rules = _lint_rules(tts_text="[excited] /sɑlɑm/ /donjɑ/ سلام")
    assert "R21_AUDIO_TAG_LIMIT" not in rules


def test_linter_r22_warns_once_on_unknown_project_tone_id() -> None:
    from persiancraft.compositor.linter import ProjectLinter
    from persiancraft.core.domain import ProjectSpecV1

    for ext_key in ("tone_id", "tone_preset"):
        data = _json_spec()
        data["beats"].append(  # type: ignore[attr-defined]
            {
                "id": "b2",
                "index": 1,
                "is_hook": False,
                "display_text": "خوب",
                "tts_text": "خوب",
            }
        )
        data["extensions"] = {ext_key: "newsreader"}
        report = ProjectLinter().lint(ProjectSpecV1.model_validate(data))
        assert report.passed is True
        r22_project = [
            issue
            for issue in report.issues
            if issue.rule_id == "R22_UNKNOWN_SCENE_OR_TONE" and issue.beat_id is None
        ]
        assert len(r22_project) == 1
        assert r22_project[0].severity == "WARN"
        assert "Did you mean 'newsreader_doc'" in r22_project[0].message


def test_json_competing_aliases_without_canonical_are_rejected() -> None:
    data = _json_spec()
    beat = data["beats"][0]  # type: ignore[index]
    beat.pop("display_text")
    beat["displayText"] = "الف"
    beat["caption"] = "ب"
    with pytest.raises(ValueError) as exc:
        prepare_project_input(data)
    msg = str(exc.value)
    assert "beats[0].caption" in msg
    assert "beats[0].displayText" in msg
    assert "display_text" in msg


def test_json_alias_after_canonical_key_is_rejected_with_conflict() -> None:
    data = _json_spec(displayText="ب")
    with pytest.raises(ValueError) as exc:
        prepare_project_input(data)
    msg = str(exc.value)
    assert "beats[0].displayText" in msg
    assert "display_text" in msg


def test_json_hook_variants_nested_lists_are_normalized_and_validated() -> None:
    data = _json_spec()
    data["hook_variants"] = [
        [
            {
                "id": "hv1",
                "index": 0,
                "is_hook": True,
                "displayText": "كتاب ها",
                "tts": "سلام",
            }
        ]
    ]
    fixed, notes = prepare_project_input(data)
    assert fixed["hook_variants"][0][0]["display_text"] == f"کتاب{ZWNJ}ها"
    assert fixed["hook_variants"][0][0]["tts_text"] == "سلام"
    assert any("hook_variants[0][0].displayText -> display_text" in n for n in notes)

    bad = _json_spec()
    bad["hook_variants"] = [
        [
            {
                "id": "hv1",
                "index": 0,
                "display_text": "سلام",
                "tts_text": "سلام",
                "scene_tpye": "kinetic_typo",
            }
        ]
    ]
    with pytest.raises(ValueError) as exc:
        prepare_project_input(bad)
    assert "Unknown field 'hook_variants[0][0].scene_tpye'" in str(exc.value)
    assert "Did you mean 'scene_type'" in str(exc.value)


def test_video_md_beat_tone_alias_allows_legacy_freeform_tag_and_reports() -> None:
    spec, notes = _parse(_md("- display: سلام\n- tone: calm_authoritative"))
    assert spec.beats[0].tone_tag == "calm_authoritative"
    assert any("'tone' read as 'tone_tag'" in n for n in notes)


@pytest.mark.parametrize(
    ("beat_lines", "frontmatter"),
    [
        ("- caption: الف\n- display: ب", "title: آزمون\ncapsule: persian_explainer"),
        ("- display: الف\n- caption: ب", "title: آزمون\ncapsule: persian_explainer"),
        ("- display: الف\n- display_text: ب", "title: آزمون\ncapsule: persian_explainer"),
        ("- display: الف\n- display: ب", "title: آزمون\ncapsule: persian_explainer"),
        ("- display: سلام\n- tts: الف\n- tts_text: ب", "title: آزمون\ncapsule: persian_explainer"),
        (
            "- display: سلام\n- duration: 1000\n- target_duration_ms: 2000",
            "title: آزمون\ncapsule: persian_explainer",
        ),
        ("- display: سلام", "title: آزمون\naspect: 9:16\naspect_ratio: 16:9"),
        (
            "- display: سلام",
            "title: آزمون\ncapsule: persian_explainer\ngenre_capsule: finance_data",
        ),
        ("- display: سلام", "title: آزمون\nstyle: a\nstyle_pack: b"),
        ("- display: سلام", "title: آزمون\ntone: newsreader_doc\ntone_id: suspense_dramatic"),
    ],
)
def test_video_md_rejects_duplicate_and_conflicting_keys(
    beat_lines: str, frontmatter: str
) -> None:
    with pytest.raises(ValueError, match="Duplicate or conflicting VIDEO.md key"):
        _parse(_md(beat_lines, frontmatter))


def test_video_md_validates_hook_variants_scene_type_with_suggestion() -> None:
    fm = (
        "title: آزمون\n"
        "capsule: persian_explainer\n"
        "hook_variants: "
        '[[{"id":"hv_bad","index":0,"display_text":"سلام","tts_text":"سلام",'
        '"scene_type":"kinetic_typography"}]]'
    )
    with pytest.raises(ValueError) as exc:
        _parse(_md("- display: سلام", fm))
    msg = str(exc.value)
    assert "hook_variants[0][0]" in msg
    assert "hv_bad" in msg
    assert "Did you mean 'kinetic_typo'" in msg


def test_video_md_dump_roundtrips_explicit_audio_override_matching_global_default() -> None:
    director = MarkdownVideoDirector()
    src = _md(
        "- display: سلام",
        "title: آزمون\nid: tone_roundtrip_01\ntone_id: suspense_dramatic\n"
        'audio_config: {"stability": 0.45}',
    )
    spec1, _ = director.parse_video_md_with_report(src, config_dir=CONFIG_DIR)
    assert spec1.audio_config.stability == pytest.approx(0.45)
    assert spec1.audio_config.model_id == "eleven_v4"

    dumped = director.dump_video_md(spec1)
    assert "audio_config:" in dumped
    spec2, _ = director.parse_video_md_with_report(dumped, config_dir=CONFIG_DIR)
    assert spec2.audio_config.stability == pytest.approx(0.45)
    assert spec2.audio_config.model_id == "eleven_v4"
    assert spec2.model_dump() == spec1.model_dump()


def test_video_md_dump_roundtrips_capsule_without_tone_preserving_default_audio() -> None:
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1

    director = MarkdownVideoDirector()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="cap_no_tone_01", title="آزمون کپسول"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                scene_type="comic_drama",
            )
        ],
        extensions={"genre_capsule_id": "comic_story"},
    )
    assert spec.audio_config.model_id == "eleven_v4_turbo"
    assert spec.audio_config.stability == pytest.approx(0.45)

    dumped = director.dump_video_md(spec)
    reparsed = director.parse_video_md(dumped, config_dir=CONFIG_DIR)
    assert reparsed.audio_config.model_id == "eleven_v4_turbo"
    assert reparsed.audio_config.stability == pytest.approx(0.45)
