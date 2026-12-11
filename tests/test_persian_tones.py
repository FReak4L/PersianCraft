"""Tests for Persian tone presets, R17/R18 linter rules, triple_safe zone & ALREQ CSS."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from persiancraft.compositor.graph import (
    DEFAULT_SAFE_ZONES,
    CompositionGraphBuilder,
    load_safe_zones,
)
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    BrandKitSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    VoiceProvenance,
)
from persiancraft.core.persian import ZWNJ
from persiancraft.core.persian_tones import (
    PERSIAN_TONE_PRESETS,
    PersianTonePreset,
    check_tone_register_consistency,
    estimate_tone_duration_ms,
    get_tone_preset,
    list_tone_presets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_spec(**overrides: object) -> ProjectSpecV1:
    meta = overrides.pop(
        "project_meta",
        ProjectMeta(id="proj_tone_1", title="تست لحن فارسی", lang="fa"),
    )
    beats = overrides.pop(
        "beats",
        [
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام رفیق، ببین چی شد!",
                tts_text="[warm] سلام رفیق، ببین چی شد!",
                target_duration_ms=2500,
            ),
        ],
    )
    audio_config = overrides.pop(
        "audio_config",
        AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="custom_fa_clone_01",
            model_id="eleven_v4_turbo",
        ),
    )
    disclosure = overrides.pop(
        "disclosure",
        DisclosureProfile(
            voice_provenance=VoiceProvenance.OWN_CLONE,
            studio_disclosure_confirmed=True,
        ),
    )
    return ProjectSpecV1(
        project_meta=meta,
        beats=beats,
        audio_config=audio_config,
        disclosure=disclosure,
        **overrides,
    )


def test_five_calibrated_tone_presets_match_late_2026_specs() -> None:
    presets = list_tone_presets()
    assert len(presets) == 5
    ids = {p.id for p in presets}
    assert ids == {
        "conversational_tehrani",
        "fast_viral_explainer",
        "suspense_dramatic",
        "sarcastic_genz",
        "newsreader_doc",
    }

    expected = {
        "conversational_tehrani": ("colloquial", 145, 165, 155.0, 17.0, 0.45, "eleven_v4_turbo"),
        "fast_viral_explainer": ("colloquial", 175, 205, 190.0, 17.0, 0.40, "eleven_v4_turbo"),
        "suspense_dramatic": ("formal", 115, 135, 125.0, 15.0, 0.35, "eleven_v4"),
        "sarcastic_genz": ("colloquial", 150, 185, 168.0, 17.0, 0.38, "eleven_v4"),
        "newsreader_doc": ("formal", 135, 155, 145.0, 16.0, 0.65, "eleven_v4_turbo"),
    }
    required_punct = {"،", "—", "...", ".", "؟", "!"}

    for tone_id, (reg, wmin, wmax, target, max_cps, stability, model_id) in expected.items():
        preset = get_tone_preset(tone_id)
        assert isinstance(preset, PersianTonePreset)
        assert preset.register == reg
        assert preset.wpm_min == wmin
        assert preset.wpm_max == wmax
        assert preset.target_wpm == pytest.approx(target)
        assert preset.max_cps == pytest.approx(max_cps)
        assert preset.stability == pytest.approx(stability)
        assert preset.model_id == model_id
        assert required_punct <= set(preset.punctuation_pause_ms.keys())
        assert all(v > 0 for v in preset.punctuation_pause_ms.values())

    assert get_tone_preset("  CONVERSATIONAL_TEHRANI ").id == "conversational_tehrani"
    assert get_tone_preset("suspense_dramatic").is_hybrid_register is True
    assert len(PERSIAN_TONE_PRESETS) == 5

    with pytest.raises(KeyError):
        get_tone_preset("unknown_tone")


def test_tone_preset_validation_rejects_invalid_bounds_and_missing_pauses() -> None:
    with pytest.raises(ValueError):
        PersianTonePreset(
            id="bad_wpm",
            name_fa="بد",
            name_en="Bad",
            register="colloquial",
            wpm_min=140,
            wpm_max=160,
            target_wpm=190.0,
            max_cps=17.0,
            stability=0.4,
            model_id="eleven_v4_turbo",
            punctuation_pause_ms={"،": 100, "—": 200, "...": 300, ".": 250, "؟": 250, "!": 200},
        )

    with pytest.raises(ValueError):
        PersianTonePreset(
            id="missing_punct",
            name_fa="بد",
            name_en="Bad",
            register="formal",
            wpm_min=120,
            wpm_max=150,
            target_wpm=135.0,
            max_cps=16.0,
            stability=0.5,
            model_id="eleven_v4",
            punctuation_pause_ms={"،": 100},
        )


def test_estimate_tone_duration_ms_respects_wpm_pauses_and_strips_tags() -> None:
    plain = "یک دو سه چهار پنج"
    with_tags = "[whispers] یک دو سه چهار پنج [short pause]"
    with_punct = "یک، دو — سه... چهار؟ پنج!"

    fast_ms = estimate_tone_duration_ms(plain, "fast_viral_explainer")
    tehrani_ms = estimate_tone_duration_ms(plain, "conversational_tehrani")
    suspense_ms = estimate_tone_duration_ms(plain, "suspense_dramatic")

    assert fast_ms < tehrani_ms < suspense_ms
    assert estimate_tone_duration_ms(with_tags, "conversational_tehrani") == tehrani_ms

    # Punctuation adds exact tone pause map sum on top of spoken word duration.
    preset = get_tone_preset("suspense_dramatic")
    expected_pause = (
        preset.punctuation_pause_ms["،"]
        + preset.punctuation_pause_ms["—"]
        + preset.punctuation_pause_ms["..."]
        + preset.punctuation_pause_ms["؟"]
        + preset.punctuation_pause_ms["!"]
    )
    assert estimate_tone_duration_ms(with_punct, "suspense_dramatic") == (
        suspense_ms + expected_pause
    )

    # Decimal number 3.14 must not trigger full-stop pause,
    # whereas sentence-ending period after digits ("سال ۱۴۰۵.") MUST add the 380ms pause.
    no_period = estimate_tone_duration_ms("عدد 314 اینجا", "newsreader_doc")
    with_decimal = estimate_tone_duration_ms("عدد 3.14 اینجا", "newsreader_doc")
    assert with_decimal == no_period

    no_end_period = estimate_tone_duration_ms("سال ۱۴۰۵", "newsreader_doc")
    with_end_period = estimate_tone_duration_ms("سال ۱۴۰۵.", "newsreader_doc")
    news_period_ms = get_tone_preset("newsreader_doc").punctuation_pause_ms["."]
    assert with_end_period == no_end_period + news_period_ms

    assert estimate_tone_duration_ms("  [short pause]  ", "fast_viral_explainer") == 0


def test_check_tone_register_consistency_detects_mismatches_with_evidence() -> None:
    colloquial_text = (
        f"ببین داداش واسه اینجوری کارا دیگه نمیشه صبر کرد، می{ZWNJ}خوام برم خونه{ZWNJ}مون"
    )
    formal_text = (
        f"می{ZWNJ}خواهم برای شما توضیح دهم که چگونه این سامانه عمل می{ZWNJ}کند "
        f"زیرا بسیار مهم می{ZWNJ}باشد"
    )

    ok_colloq = check_tone_register_consistency(colloquial_text, "conversational_tehrani")
    assert ok_colloq["consistent"] is True
    assert ok_colloq["detected_register"] == "colloquial"
    assert "واسه" in ok_colloq["colloquial_tokens"]

    ok_formal = check_tone_register_consistency(formal_text, "newsreader_doc")
    assert ok_formal["consistent"] is True
    assert ok_formal["detected_register"] == "formal"
    assert "زیرا" in ok_formal["formal_tokens"]

    bad_formal_in_colloq = check_tone_register_consistency(formal_text, "fast_viral_explainer")
    assert bad_formal_in_colloq["consistent"] is False
    assert bad_formal_in_colloq["mismatch_severity"] == "clear"
    assert f"می{ZWNJ}خواهم" in bad_formal_in_colloq["evidence_tokens"]
    assert "چگونه" in bad_formal_in_colloq["evidence_tokens"]

    bad_colloq_in_formal = check_tone_register_consistency(colloquial_text, "newsreader_doc")
    assert bad_colloq_in_formal["consistent"] is False
    assert bad_colloq_in_formal["mismatch_severity"] == "clear"
    assert "واسه" in bad_colloq_in_formal["evidence_tokens"]
    assert f"خونه{ZWNJ}مون" in bad_colloq_in_formal["evidence_tokens"]

    bad_slang_in_suspense = check_tone_register_consistency(colloquial_text, "suspense_dramatic")
    assert bad_slang_in_suspense["consistent"] is False


def test_linter_r17_caption_reading_speed_and_metrics() -> None:
    # 45 chars in 2.0s => 22.5 CPS > 17.0 max_cps_fa -> R17 WARN
    fast_beat = BeatSpec(
        id="b_fast",
        index=0,
        is_hook=True,
        display_text="این یک متن نسبتا طولانی برای تست سرعت خواندن است",
        tts_text="این یک متن نسبتا طولانی برای تست سرعت خواندن است",
        target_duration_ms=2000,
    )
    report = ProjectLinter().lint(_make_spec(beats=[fast_beat]))
    assert report.metrics["rules_evaluated"] == 18
    assert report.metrics["max_caption_cps"] > 17.0
    r17 = [i for i in report.issues if i.rule_id == "R17_CAPTION_READING_SPEED"]
    assert len(r17) == 1
    assert r17[0].severity == "WARN"
    assert r17[0].beat_id == "b_fast"

    # Respects config/linter_rules.json and custom flat max_cps_fa threshold.
    cfg = json.loads((REPO_ROOT / "config" / "linter_rules.json").read_text(encoding="utf-8"))
    assert cfg["rules"]["R17_CAPTION_READING_SPEED"]["max_cps_fa"] == 17.0
    relaxed_report = ProjectLinter(rules={"max_cps_fa": 30.0}).lint(_make_spec(beats=[fast_beat]))
    assert not any(i.rule_id == "R17_CAPTION_READING_SPEED" for i in relaxed_report.issues)


def test_linter_r18_tone_register_and_strict_homograph_check() -> None:
    spec_mismatch = _make_spec(
        beats=[
            BeatSpec(
                id="b_formal",
                index=0,
                is_hook=True,
                display_text=f"می{ZWNJ}خواهم توضیح دهم زیرا مهم می{ZWNJ}باشد",
                tts_text=f"می{ZWNJ}خواهم توضیح دهم زیرا مهم می{ZWNJ}باشد",
                target_duration_ms=3000,
            ),
            BeatSpec(
                id="b_override_tone",
                index=1,
                tone_tag="newsreader_doc",
                display_text="ببین داداش واسه اینجوری کارا نمیشه",
                tts_text="ببین داداش واسه اینجوری کارا نمیشه",
                target_duration_ms=3000,
            ),
        ],
        extensions={"tone_preset": "conversational_tehrani"},
    )
    report = ProjectLinter().lint(spec_mismatch)
    r18 = [i for i in report.issues if i.rule_id == "R18_TONE_REGISTER_CONSISTENCY"]
    assert len(r18) == 2
    assert {i.beat_id for i in r18} == {"b_formal", "b_override_tone"}
    assert all(i.severity == "WARN" for i in r18)

    # Strict homograph check flags bare homograph in tts_text, passes when diacritized or /IPA/.
    spec_homograph = _make_spec(
        beats=[
            BeatSpec(
                id="b_bare",
                index=0,
                is_hook=True,
                display_text="این مرد گل دارد",
                tts_text="این مرد گل دارد",
                target_duration_ms=2500,
            ),
            BeatSpec(
                id="b_disambig",
                index=1,
                display_text="این مرد گل دارد",
                tts_text="این مَرد گُل دارد و شیر /ʃiːr/",
                target_duration_ms=2500,
            ),
        ],
        extensions={"strict_homograph_check": True},
    )
    homograph_report = ProjectLinter().lint(spec_homograph)
    r18_h = [i for i in homograph_report.issues if i.rule_id == "R18_TONE_REGISTER_CONSISTENCY"]
    assert len(r18_h) == 1
    assert r18_h[0].beat_id == "b_bare"
    assert "مرد" in r18_h[0].message
    assert "گل" in r18_h[0].message


def test_triple_safe_zone_schema_config_and_alreq_css() -> None:
    kit = BrandKitSpec(id="bk_triple", name="کانال سه پلتفرم", safe_zone_profile="triple_safe")
    meta = ProjectMeta(id="proj_triple", title="تست امن", safe_zone_profile="triple_safe")
    assert kit.safe_zone_profile == "triple_safe"
    assert meta.safe_zone_profile == "triple_safe"

    expected_rect = RectPx(x=50, y=380, width=840, height=1040)
    assert DEFAULT_SAFE_ZONES["triple_safe"] == expected_rect

    cfg_path = REPO_ROOT / "config" / "safe_zones.json"
    loaded = load_safe_zones(cfg_path)
    assert loaded["triple_safe"] == expected_rect

    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    blocked = raw_cfg["profiles"]["triple_safe"]["blocked_zones"]
    assert blocked["top_chrome"]["height"] == 380
    assert blocked["right_actions"]["x"] == 890
    assert blocked["right_actions"]["width"] == 190
    assert blocked["bottom_meta"]["y"] == 1420
    assert blocked["bottom_meta"]["height"] == 500
    assert blocked["left_margin"]["x"] == 0
    assert blocked["left_margin"]["width"] == 50

    graph = CompositionGraphBuilder().compile(
        _make_spec(project_meta=meta),
        safe_zones_path=cfg_path,
    )
    assert graph.safe_zone_profile == "triple_safe"
    assert graph.safe_area == expected_rect
    assert all(layer.safe_zone_ok for layer in graph.layers)

    css_text = (REPO_ROOT / "renderer" / "templates" / "captions_rtl.css").read_text(
        encoding="utf-8"
    )
    assert 'font-feature-settings: "ss01" 1;' in css_text
    assert css_text.count('font-feature-settings: "ss01" 1;') >= 2
    assert css_text.count("isolation: isolate;") >= 2
