"""Tests for Persian linguistic engine and 16-rule ProjectLinter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.compositor.linter import LOCAL_VOICE_PROVIDERS, ProjectLinter
from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    TaslAttribution,
    TimeWindowMs,
    VoiceProvenance,
)
from persiancraft.core.persian import (
    NBSP,
    ZWNJ,
    bind_persian_orphans,
    build_token_crosswalk,
    estimate_persian_duration_ms,
    has_arabic_codepoints,
    isolate_bidi_html,
    normalize_persian,
    strip_audio_tags,
    wrap_rtl_caption_lines,
)
from persiancraft.providers.qa.adapters import DeterministicQaCritic


def _make_clean_project(**overrides: object) -> ProjectSpecV1:
    meta = overrides.pop(
        "project_meta",
        ProjectMeta(id="proj_clean", title="تست تمیز شورت‌کرفت", lang="fa"),
    )
    beats = overrides.pop(
        "beats",
        [
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="این یک تست کوتاه است",
                tts_text="[excited] این یک تست کوتاه است",
                target_duration_ms=2500,
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="همه چیز درست کار می‌کند",
                tts_text="همه چیز درست کار می‌کند",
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
            realistic_synthetic_visuals=False,
            has_paid_product_placement=False,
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


# ---------------------------------------------------------------------------
# Persian Linguistic Engine Tests
# ---------------------------------------------------------------------------


def test_normalize_persian_converts_arabic_and_preserves_zwnj() -> None:
    raw = f"  كتاب   و   مي{ZWNJ}نويسد  در  يادگار  "
    assert has_arabic_codepoints(raw) is True
    norm = normalize_persian(raw)
    assert norm == f"کتاب و می{ZWNJ}نویسد در یادگار"
    assert has_arabic_codepoints(norm) is False
    assert ZWNJ in norm


def test_strip_audio_tags_and_ipa_markers_preserves_urls_and_dates() -> None:
    src = "[excited] سلام [short pause] کلمه /pɛrʒən/ در 2026/05/12 و https://a.co/x/y [whispers]!"
    cleaned, spans = strip_audio_tags(src)
    assert "[excited]" not in cleaned
    assert "[short pause]" not in cleaned
    assert "[whispers]" not in cleaned
    assert "/pɛrʒən/" not in cleaned
    assert "2026/05/12" in cleaned
    assert "https://a.co/x/y" in cleaned
    assert len(spans) == 4
    kinds = [s["kind"] for s in spans]
    assert kinds == ["audio_tag", "audio_tag", "ipa", "audio_tag"]
    assert spans[2]["value"] == "pɛrʒən"


def test_bind_persian_orphans_particles_and_compound_verbs() -> None:
    text = f"او در خانه این کار را انجام می{ZWNJ}دهد و به سرعت می{ZWNJ}رود"
    bound = bind_persian_orphans(text)
    assert f"در{NBSP}خانه" in bound
    assert f"کار{NBSP}را" in bound
    assert f"انجام{NBSP}می{ZWNJ}دهد" in bound
    assert f"و{NBSP}به{NBSP}سرعت" in bound
    assert f"سرعت{NBSP}می{ZWNJ}رود" in bound
    # Idempotent
    assert bind_persian_orphans(bound) == bound


def test_bind_persian_orphans_does_not_bind_across_sentence_punctuation() -> None:
    text = f"سلام، می{ZWNJ}گوید که عالی است"
    bound = bind_persian_orphans(text)
    assert f"سلام، می{ZWNJ}گوید" in bound
    assert f"که{NBSP}عالی" in bound


def test_wrap_rtl_caption_lines_respects_nbsp_and_balances() -> None:
    text = f"این سیستم کار را سریع انجام می{ZWNJ}دهد؟"
    lines = wrap_rtl_caption_lines(text, max_chars_per_line=22, max_lines=2)
    assert len(lines) == 2
    assert all(len(line) <= 22 for line in lines)
    # Compound verb and postposition stay indivisible on their line
    joined_check = "\n".join(lines)
    assert f"کار{NBSP}را" in joined_check
    assert f"انجام{NBSP}می{ZWNJ}دهد؟" in joined_check
    # Balanced lengths (difference <= 4 chars)
    assert abs(len(lines[0]) - len(lines[1])) <= 4


def test_wrap_rtl_caption_lines_never_splits_existing_nbsp() -> None:
    # Single indivisible NBSP-bound token exceeding max_chars_per_line must not be broken.
    indivisible = f"کلمه{NBSP}بسیار{NBSP}طولانی{NBSP}متصل{NBSP}شده"
    lines = wrap_rtl_caption_lines(indivisible, max_chars_per_line=10, max_lines=2)
    assert lines == [indivisible]


def test_wrap_rtl_caption_lines_enforces_max_lines_on_long_text() -> None:
    long_text = "این یک جمله بسیار طولانی است که قطعا از چهل و هشت کاراکتر بیشتر می‌شود"
    lines = wrap_rtl_caption_lines(long_text, max_chars_per_line=22, max_lines=2)
    assert len(lines) == 2
    assert max(len(line) for line in lines) > 22


def test_isolate_bidi_html_escapes_and_wraps_ltr_tokens() -> None:
    text = "فشنگ 9mm با نسخه API در 2026 قیمت $3.99 <تست> & عالی"
    out = isolate_bidi_html(text)
    assert '<bdi dir="ltr">9mm</bdi>' in out
    assert '<bdi dir="ltr">API</bdi>' in out
    assert '<bdi dir="ltr">2026</bdi>' in out
    assert '<bdi dir="ltr">$3.99</bdi>' in out
    assert "&lt;تست&gt;" in out
    assert "&amp;" in out
    # Must NEVER wrap entity name 'amp' or 'lt' in <bdi>
    assert '<bdi dir="ltr">amp</bdi>' not in out
    assert '<bdi dir="ltr">lt</bdi>' not in out


def test_build_token_crosswalk_locks_expanded_numbers_and_diacritics() -> None:
    display = "فشنگ 9mm خیلی سریع است"
    tts = f"[excited] فَشَنگ نُه میلی{ZWNJ}متری خیلی سریع است"
    cw = build_token_crosswalk(display, tts)

    by_display = {entry["display_token"]: entry for entry in cw}
    assert by_display["فشنگ"]["match_type"] == "normalized"
    assert by_display["فشنگ"]["tts_tokens"] == ["فَشَنگ"]

    assert by_display["9mm"]["match_type"] == "expanded"
    assert by_display["9mm"]["tts_tokens"] == ["نُه", f"میلی{ZWNJ}متری"]
    assert by_display["9mm"]["tts_indices"] == [1, 2]

    assert by_display["خیلی"]["match_type"] == "exact"
    assert by_display["است"]["match_type"] == "exact"


def test_estimate_persian_duration_ms() -> None:
    # 5 words at 150 WPM -> exact 2000ms; audio tags stripped before counting.
    assert estimate_persian_duration_ms("[excited] یک دو سه چهار پنج", wpm=150.0) == 2000
    assert estimate_persian_duration_ms("   [short pause]  ") == 0
    with pytest.raises(ValueError):
        estimate_persian_duration_ms("سلام", wpm=0)


# ---------------------------------------------------------------------------
# ProjectLinter 16-Rule Tests
# ---------------------------------------------------------------------------


def test_linter_clean_project_passes_with_zero_errors_and_warns() -> None:
    spec = _make_clean_project()
    report = ProjectLinter().lint(spec)
    assert report.passed is True
    assert report.error_count == 0
    assert report.warn_count == 0
    assert report.metrics["rules_evaluated"] >= 15


def test_r01_r02_r03_duration_rules() -> None:
    # R01 hook > 3500ms (WARN) + R02 beat > 4000ms (WARN) and > 7000ms (ERROR)
    spec = _make_clean_project(
        beats=[
            BeatSpec(
                id="hook_slow",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=4200,
            ),
            BeatSpec(
                id="body_huge",
                index=1,
                display_text="ادامه داستان",
                tts_text="ادامه داستان",
                target_duration_ms=8000,
            ),
        ]
    )
    report = ProjectLinter().lint(spec)
    rule_sevs = {(i.rule_id, i.severity, i.beat_id) for i in report.issues}
    assert ("R01_HOOK_DURATION", "WARN", "hook_slow") in rule_sevs
    assert ("R02_MAX_BEAT_PAUSE", "WARN", "hook_slow") in rule_sevs
    assert ("R02_MAX_BEAT_PAUSE", "ERROR", "body_huge") in rule_sevs

    # R03 total duration > 180_000ms (ERROR): 19 beats x 10_000ms = 190_000ms
    long_beats = [
        BeatSpec(
            id=f"b{i}",
            index=i,
            display_text="کوتاه",
            tts_text="کوتاه",
            target_duration_ms=10_000,
        )
        for i in range(19)
    ]
    report_long = ProjectLinter().lint(_make_clean_project(beats=long_beats))
    assert any(
        i.rule_id == "R03_TOTAL_DURATION_CAP" and i.severity == "ERROR"
        for i in report_long.issues
    )


def test_r04_r05_r06_r07_r16_persian_linguistic_rules() -> None:
    spec = _make_clean_project(
        beats=[
            BeatSpec(
                id="b_arabic",
                index=0,
                display_text="كتاب جديد است",
                tts_text="كتاب جديد است",
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="b_tag_leak",
                index=1,
                display_text="[whispers] راز مخفی",
                tts_text="[whispers] راز مخفی",
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="b_bidi_and_long",
                index=2,
                display_text=(
                    "این جمله خیلی طولانی درباره نسخه API سال 2026 است که در دو خط جا نمی‌شود اصلا"
                ),
                tts_text="نسخه ای پی آی سال دو هزار و بیست و شش",
                target_duration_ms=2500,
            ),
            BeatSpec(
                id="b_tag_only",
                index=3,
                display_text="[short pause]",
                tts_text="[short pause]",
                target_duration_ms=1500,
            ),
        ]
    )
    report = ProjectLinter().lint(spec)
    by_rule = {i.rule_id: i for i in report.issues}
    assert by_rule["R04_ARABIC_CODEPOINTS"].severity == "ERROR"
    assert by_rule["R04_ARABIC_CODEPOINTS"].beat_id == "b_arabic"

    assert by_rule["R05_CAPTION_AUDIO_TAGS"].severity == "ERROR"
    assert by_rule["R06_BIDI_UNISOLATED"].severity == "INFO"
    assert by_rule["R06_BIDI_UNISOLATED"].beat_id == "b_bidi_and_long"
    assert by_rule["R07_LINE_LENGTH_OVERFLOW"].severity == "WARN"
    assert by_rule["R07_LINE_LENGTH_OVERFLOW"].beat_id == "b_bidi_and_long"
    assert by_rule["R16_EMPTY_AFTER_TAG_STRIP"].severity == "ERROR"
    assert by_rule["R16_EMPTY_AFTER_TAG_STRIP"].beat_id == "b_tag_only"


def test_r08_safe_zone_strict_error_and_warn() -> None:
    bad_strict = OverlayLayerSpec(
        id="strict_out",
        layer_type=OverlayLayerType.WATERMARK,
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=10, y=50, width=160, height=64),
        safe_zone_policy=SafeZonePolicy.STRICT,
    )
    bad_warn = OverlayLayerSpec(
        id="warn_out",
        layer_type=OverlayLayerType.PROGRESS_BAR,
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=RectPx(x=0, y=1900, width=1080, height=10),
        safe_zone_policy=SafeZonePolicy.WARN,
    )
    spec = _make_clean_project(custom_overlays=[bad_strict, bad_warn])
    report = ProjectLinter().lint(spec)
    r08 = {
        (i.layer_id, i.severity)
        for i in report.issues
        if i.rule_id == "R08_SAFE_ZONE_VIOLATION"
    }
    assert ("strict_out", "ERROR") in r08
    assert ("warn_out", "WARN") in r08
    assert report.passed is False


def test_r09_tasl_license_guard_blocks_missing_and_nc_nd_and_allows_cc0() -> None:
    spec = _make_clean_project(
        beats=[
            BeatSpec(
                id="photo_missing",
                index=0,
                display_text="عکس بدون مجوز",
                tts_text="عکس بدون مجوز",
                visual_mode="real_photo",
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="photo_nc",
                index=1,
                display_text="عکس غیرتجاری",
                tts_text="عکس غیرتجاری",
                visual_mode="real_photo",
                tasl_attributions=[
                    TaslAttribution(
                        title="City",
                        author="Alice",
                        source_url="https://example.com/1",
                        license_id="CC-BY-NC-4.0",
                    )
                ],
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="photo_nd",
                index=2,
                display_text="عکس بدون تغییر",
                tts_text="عکس بدون تغییر",
                visual_mode="real_photo",
                tasl_attributions=[
                    TaslAttribution(
                        title="Bridge",
                        author="Bob",
                        source_url="https://example.com/2",
                        license_id="CC-BY-ND-4.0",
                    )
                ],
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="photo_arr",
                index=3,
                display_text="عکس کپی رایت",
                tts_text="عکس کپی رایت",
                visual_mode="real_photo",
                tasl_attributions=[
                    TaslAttribution(
                        title="Logo",
                        author="Corp",
                        source_url="https://example.com/3",
                        license_id="All Rights Reserved",
                    )
                ],
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="photo_ok",
                index=4,
                display_text="عکس آزاد",
                tts_text="عکس آزاد",
                visual_mode="real_photo",
                tasl_attributions=[
                    TaslAttribution(
                        title="Sky",
                        author="Open",
                        source_url="https://example.com/4",
                        license_id="CC0-1.0",
                    )
                ],
                target_duration_ms=2000,
            ),
        ]
    )
    report = ProjectLinter().lint(spec)
    r09_beats = {
        i.beat_id for i in report.issues if i.rule_id == "R09_TASL_LICENSE_GUARD"
    }
    assert r09_beats == {"photo_missing", "photo_nc", "photo_nd", "photo_arr"}
    assert "photo_ok" not in r09_beats


def test_r10_r11_disclosure_gates() -> None:
    campaign = AdCampaignSpec(
        id="camp_1",
        name="Launch Promo",
        sponsor_name="Acme",
        placement="lower_third",
        cta_text="کد تخفیف",
        sets_paid_product_placement=True,
    )
    spec = _make_clean_project(
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            realistic_synthetic_visuals=False,
            has_paid_product_placement=False,
            studio_disclosure_confirmed=False,
        )
    )
    graph = CompositionGraphBuilder().compile(spec, ad_campaign=campaign)
    assert graph.auto_paid_placement_triggered is True

    report = ProjectLinter().lint(spec, graph=graph)
    by_rule = {i.rule_id: i.severity for i in report.issues}
    assert by_rule["R10_PAID_PROMOTION_DISCLOSURE"] == "ERROR"
    assert by_rule["R11_SYNTHETIC_DISCLOSURE_GATE"] == "WARN"


def test_r12_char_budget_cap() -> None:
    # 5 beats x 600 chars = 3000 chars > 2500 cap
    beats = [
        BeatSpec(
            id=f"b{i}",
            index=i,
            display_text="متن کوتاه",
            tts_text="الف " * 150,
            target_duration_ms=2500,
        )
        for i in range(5)
    ]
    report = ProjectLinter().lint(_make_clean_project(beats=beats))
    assert any(
        i.rule_id == "R12_CHAR_BUDGET_CAP" and i.severity == "ERROR"
        for i in report.issues
    )


def test_r13_overlay_z_collision() -> None:
    layer_a = OverlayLayerSpec(
        id="ov_a",
        layer_type=OverlayLayerType.LOWER_THIRD,
        z_index=60,
        rect=RectPx(x=100, y=600, width=500, height=120),
        opacity=0.9,
        time_window=TimeWindowMs(start_ms=0, end_ms=3000),
    )
    layer_b = OverlayLayerSpec(
        id="ov_b",
        layer_type=OverlayLayerType.QR_PROMO,
        z_index=60,
        rect=RectPx(x=400, y=620, width=220, height=260),
        opacity=0.9,
        time_window=TimeWindowMs(start_ms=2000, end_ms=4000),
    )
    # Non-overlapping in time should NOT trigger collision
    layer_c = OverlayLayerSpec(
        id="ov_c",
        layer_type=OverlayLayerType.QR_PROMO,
        z_index=60,
        rect=RectPx(x=400, y=620, width=220, height=260),
        opacity=0.9,
        time_window=TimeWindowMs(start_ms=4000, end_ms=5000),
    )
    spec = _make_clean_project(custom_overlays=[layer_a, layer_b, layer_c])
    report = ProjectLinter().lint(spec)
    r13 = [i for i in report.issues if i.rule_id == "R13_OVERLAY_Z_COLLISION"]
    assert len(r13) == 1
    assert r13[0].severity == "WARN"
    assert "ov_a" in r13[0].message and "ov_b" in r13[0].message


def test_r14_persian_model_support_and_r15_legacy_voice() -> None:
    for bad_model in ("eleven_multilingual_v2", "eleven_flash_v2_5", "eleven_turbo_v2_5"):
        spec = _make_clean_project(
            audio_config=AudioConfigSpec(
                voice_provider="elevenlabs_rest",
                voice_id="",
                model_id=bad_model,
            )
        )
        report = ProjectLinter().lint(spec)
        by_rule = {i.rule_id: i.severity for i in report.issues}
        assert by_rule["R14_PERSIAN_MODEL_SUPPORT"] == "ERROR"
        assert by_rule["R15_LEGACY_VOICE_EXPIRY"] == "WARN"

    # Legacy premade voice ID also triggers R15
    spec_legacy = _make_clean_project(
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="21m00Tcm4TlvDq8ikWAM",
            model_id="eleven_v4_turbo",
        )
    )
    report_legacy = ProjectLinter().lint(spec_legacy)
    assert any(
        i.rule_id == "R15_LEGACY_VOICE_EXPIRY" and i.severity == "WARN"
        for i in report_legacy.issues
    )

    # Local voice providers (including built-in fallbacks) with empty voice_id must NOT trigger R15
    for local_provider in (
        "local_piper",
        "tiny_ava_v2",
        "ava_82m",
        "human_deepfilter",
        "kokoro_82m",
    ):
        assert local_provider in LOCAL_VOICE_PROVIDERS
        spec_local = _make_clean_project(
            audio_config=AudioConfigSpec(
                voice_provider=local_provider,
                voice_id="",
                model_id=local_provider,
            )
        )
        report_local = ProjectLinter().lint(spec_local)
        assert not any(
            i.rule_id == "R15_LEGACY_VOICE_EXPIRY" for i in report_local.issues
        ), f"Spurious R15 warning for local provider {local_provider}"


def test_linter_supports_nested_config_json_and_flat_overrides() -> None:
    # Real config/linter_rules.json nested schema takes effect cleanly.
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "linter_rules.json"
    real_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    real_linter = ProjectLinter(rules=real_cfg)
    assert real_linter.max_hook_duration_ms == 3500
    assert real_linter.beat_pause_warn_ms == 4500
    assert real_linter.beat_pause_error_ms == 12000
    assert real_linter.max_caption_chars_per_line == 28
    assert real_linter.max_chars_per_request == 2500
    assert real_linter.opaque_min_opacity == pytest.approx(0.35)

    # Custom edited nested config immediately tightens enforcement.
    tight_nested = {
        "schema_version": "1.0",
        "rules": {
            "R02_HOOK_DURATION_LIMIT": {"max_hook_ms": 1500},
            "R01_BEAT_DURATION_BOUNDS": {"max_ms": 2000, "hard_max_ms": 2200},
            "R14_AUDIO_BLOCK_CREDIT_GUARD": {"max_total_tts_chars": 20},
        },
    }
    tight_linter = ProjectLinter(rules=tight_nested)
    report = tight_linter.lint(_make_clean_project())
    rule_ids = {i.rule_id for i in report.issues}
    assert "R01_HOOK_DURATION" in rule_ids
    assert "R02_MAX_BEAT_PAUSE" in rule_ids
    assert "R12_CHAR_BUDGET_CAP" in rule_ids
    assert report.passed is False

    # Flat dict keys continue to work as overrides.
    flat_linter = ProjectLinter(rules={"max_hook_duration_ms": 1800, "beat_pause_warn_ms": 1900})
    assert flat_linter.max_hook_duration_ms == 1800
    assert flat_linter.beat_pause_warn_ms == 1900


def test_deterministic_qa_critic_delegates_to_unified_project_linter() -> None:
    bad_spec = _make_clean_project(
        beats=[
            BeatSpec(
                id="hook_bad",
                index=0,
                is_hook=True,
                display_text="[excited] كتاب تست",
                tts_text="[excited] كتاب تست",
                target_duration_ms=4200,
            ),
        ]
    )
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "linter_rules.json"
    expected = ProjectLinter(rules=json.loads(cfg_path.read_text(encoding="utf-8"))).lint(bad_spec)
    critic_report = DeterministicQaCritic().evaluate(bad_spec)

    assert critic_report.passed == expected.passed
    assert critic_report.error_count == expected.error_count
    assert critic_report.warn_count == expected.warn_count
    assert [(i.rule_id, i.severity, i.beat_id) for i in critic_report.issues] == [
        (i.rule_id, i.severity, i.beat_id) for i in expected.issues
    ]


def test_m2_r14_flags_ssml_break_and_phoneme_for_hybrid_v4() -> None:
    spec_bad = _make_clean_project(
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="custom_fa_clone_01",
            model_id="hybrid_v4",
        ),
        beats=[
            BeatSpec(
                id="b_break",
                index=0,
                is_hook=True,
                display_text="سلام دوستان عزیز",
                tts_text='سلام <break time="0.5s"/> دوستان عزیز',
                target_duration_ms=2500,
            ),
            BeatSpec(
                id="b_phoneme",
                index=1,
                display_text="این مرد خوب است",
                tts_text='این <phoneme alphabet="ipa" ph="mærd">مرد</phoneme> خوب است',
                target_duration_ms=2500,
            ),
        ],
    )
    report = ProjectLinter().lint(spec_bad)
    r14_beats = {
        i.beat_id
        for i in report.issues
        if i.rule_id == "R14_PERSIAN_MODEL_SUPPORT" and i.severity == "ERROR"
    }
    assert r14_beats == {"b_break", "b_phoneme"}
    assert report.passed is False

    # Clean hybrid_v4 project without SSML tags passes cleanly without R14
    spec_ok = _make_clean_project(
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="custom_fa_clone_01",
            model_id="hybrid_v4",
        ),
    )
    ok_report = ProjectLinter().lint(spec_ok)
    assert not any(i.rule_id == "R14_PERSIAN_MODEL_SUPPORT" for i in ok_report.issues)


def test_m5_dead_broll_caption_removed_from_image_dependent_scene_types() -> None:
    from persiancraft.compositor.linter import _IMAGE_DEPENDENT_SCENE_TYPES
    from persiancraft.core.capsules import REGISTERED_SCENE_TYPES

    assert "broll_caption" not in _IMAGE_DEPENDENT_SCENE_TYPES
    assert _IMAGE_DEPENDENT_SCENE_TYPES.issubset(REGISTERED_SCENE_TYPES)
