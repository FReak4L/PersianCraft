"""Comprehensive PR #16 Track A tests: Persian phonology, prosody, Ezafe & ReDoS/security."""

from __future__ import annotations

import time

import pytest

from persiancraft.core.cas import (
    build_semantic_audio_blocks,
    compute_audio_cache_key,
)
from persiancraft.core.cas import clamp_v3_stability as cas_clamp_v3_stability
from persiancraft.core.domain import AudioConfigSpec, BeatSpec, ProjectMeta, ProjectSpecV1
from persiancraft.core.persian import (
    LRI,
    NBSP,
    PDI,
    ZWNJ,
    _approx_num_str_words,
    bind_persian_orphans,
    build_token_crosswalk,
    isolate_bidi_html,
    isolate_bidi_unicode,
    normalize_persian,
    visible_persian_len,
    wrap_rtl_caption_lines,
)
from persiancraft.core.persian_tones import (
    COLLOQUIAL_STRONG_MARKERS,
    FORMAL_STRONG_MARKERS,
    apply_tone_to_audio_config,
    check_tone_register_consistency,
    estimate_tone_duration_ms,
    get_tone_preset,
    list_tone_presets,
    shape_hook_cadence,
    shape_persian_prosody,
)
from persiancraft.core.security import SecurityViolationError, sanitize_script_text
from persiancraft.providers.persian_nlp.adapters import (
    KASRA,
    ParsiNormTtsVerbalizer,
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
    _is_pronounced_final_heh,
    persian_number_to_words,
)
from persiancraft.providers.voice.elevenlabs_rest import (
    ElevenLabsRestVoiceProvider,
    clamp_v3_stability,
)

# ---------------------------------------------------------------------------
# 1. ReDoS, Digit-Length Cap, PUA Amplification Bomb & DP Cap Hardening
# ---------------------------------------------------------------------------


def test_redos_bounds_under_50ms_on_adversarial_inputs() -> None:
    verb = ParsiNormTtsVerbalizer()
    norm = ShekarNormalizerAdapter(use_shekar=False)

    # 5,000-digit run (previously >2000ms O(N^2) backtracking across numeric regexes)
    t0 = time.perf_counter()
    digits_5k = "1" * 5000
    out_digits = verb.verbalize(digits_5k)
    dt_digits_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_digits_ms < 50.0, f"Verbalizer ReDoS on 5k digits: {dt_digits_ms:.1f}ms"
    assert out_digits == digits_5k

    # 5,000-char Persian letter run (previously ~745ms on _ZWNJ_WORD_RE / _DIACRITIC_WORD_RE)
    t1 = time.perf_counter()
    alef_5k = "ا" * 5000
    out_alef = norm.normalize(alef_5k)
    dt_alef_ms = (time.perf_counter() - t1) * 1000.0
    assert dt_alef_ms < 50.0, f"ShekarNormalizer ReDoS on 5k alefs: {dt_alef_ms:.1f}ms"
    assert out_alef == alef_5k

    # security.sanitize_script_text: pre-regex cap rejects > max(max_chars*4, 16384) immediately
    t2 = time.perf_counter()
    with pytest.raises(SecurityViolationError, match="pre-sanitization cap"):
        sanitize_script_text("<" * 20_000, max_chars=2500)
    dt_cap_ms = (time.perf_counter() - t2) * 1000.0
    assert dt_cap_ms < 50.0, f"Pre-sanitization cap slow: {dt_cap_ms:.1f}ms"

    # Under raw cap, 15,000 '<' chars runs in O(N) with <[^<>]+> (previously ~445ms)
    t3 = time.perf_counter()
    angles = sanitize_script_text("<" * 15_000, max_chars=16_000)
    dt_angles_ms = (time.perf_counter() - t3) * 1000.0
    assert dt_angles_ms < 50.0, f"HTML tag ReDoS: {dt_angles_ms:.1f}ms"
    assert len(angles) == 15_000


def test_digit_length_caps_prevent_cve_2020_10735_and_expansion() -> None:
    huge_int = "9" * 4301
    assert persian_number_to_words(huge_int) == huge_int

    over_15 = "1" * 16
    assert persian_number_to_words(over_15) == over_15

    over_12_frac = "3." + "1" * 13
    assert persian_number_to_words(over_12_frac) == over_12_frac

    # Up to 15 digits still verbalizes cleanly
    assert "میلیارد" in persian_number_to_words("1000000000")

    # Huge ordinals & superlative ordinals stay unexpanded and never crash
    verb = ParsiNormTtsVerbalizer()
    huge_ord = "1" * 4301 + "م"
    huge_sup = "1" * 4301 + "مین"
    assert verb.verbalize(huge_ord) == huge_ord
    assert verb.verbalize(huge_sup) == huge_sup


def test_pua_placeholder_amplification_bomb_neutralized() -> None:
    norm = ShekarNormalizerAdapter(use_shekar=False)
    verb = ParsiNormTtsVerbalizer()

    # Attacker embeds legacy PUA placeholders repeated 400x alongside real protected token
    bomb_norm = f"برمی{ZWNJ}گردم " + ("\ue100a\ue101" * 400) + ("\ue102a\ue103" * 400)
    out_norm = norm.normalize(bomb_norm)
    assert f"برمی{ZWNJ}گردم" in out_norm
    assert out_norm.count(f"برمی{ZWNJ}گردم") == 1
    assert len(out_norm) <= len(bomb_norm) + 16

    # Verbalizer PUA bomb with [long audio tag] + 400x spoofed \ue200a\ue201 markers
    long_tag = "[" + ("excited " * 9).strip() + "]"
    bomb_verb = f"{long_tag} تست 5 " + ("\ue200a\ue201" * 400)
    out_verb = verb.verbalize(bomb_verb)
    assert out_verb.count(long_tag) == 1
    assert "پنج" in out_verb
    assert len(out_verb) <= len(bomb_verb) + 32


def test_wrap_rtl_caption_lines_linear_fallback_cap_under_50ms() -> None:
    # 400 words (> 128 DP threshold) wraps cleanly in linear time without quadratic hang
    long_caption = " ".join(["سلام"] * 400)
    t0 = time.perf_counter()
    lines = wrap_rtl_caption_lines(long_caption, max_chars_per_line=22, max_lines=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"wrap_rtl_caption_lines took {elapsed_ms:.1f}ms"
    assert len(lines) == 3
    assert " ".join(lines).split() == ["سلام"] * 400


# ---------------------------------------------------------------------------
# 2. BiDi, Zalgo, XSS quote=True, Modern ه‌ی Ezafe & Weighted Crosswalk
# ---------------------------------------------------------------------------


def test_normalize_persian_strips_bidi_overrides_line_spoofers_and_caps_zalgo() -> None:
    raw = (
        "\u202eسلام\u202c\u2066تست\u2069"
        "\u2028خط دوم\u2029خط سوم\u0085خط چهارم "
        "ب\u064e\u064f\u0650\u0651\u0652 و سِرّ"
    )
    once = normalize_persian(raw)
    twice = normalize_persian(once)
    assert once == twice  # Strictly idempotent

    for cp in (*range(0x202A, 0x202F), *range(0x2066, 0x206A), 0x0085, 0x2028, 0x2029):
        assert chr(cp) not in once

    assert "سلامتست\nخط دوم\nخط سوم\nخط چهارم" in once
    # Zalgo marks capped to <= 2 per base glyph while valid Shadda+Kasra survives
    assert "ب\u064e\u064f " in once
    assert "ب\u064e\u064f\u0650" not in once
    assert "سِرّ" in once


def test_isolate_bidi_html_quote_escape_and_comma_thousands_integrity() -> None:
    xss = 'تست "onclick" و \'alert\' قیمت 1,250,000 تومان'
    rendered = isolate_bidi_html(xss)
    assert "&quot;" in rendered
    assert "&#x27;" in rendered
    assert '<bdi dir="ltr">1,250,000</bdi>' in rendered
    # Ensure 1,250,000 is not split across multiple <bdi> spans
    assert rendered.count("1,250,000") == 1

    uni = isolate_bidi_unicode("قیمت 1,250,000 تومان")
    assert f"{LRI}1,250,000{PDI}" in uni


def test_bind_persian_orphans_recognizes_modern_heh_yeh_ezafe() -> None:
    sample = f"خانه{ZWNJ}ی بزرگ و خونه{ZWNJ}ی ما"
    bound = bind_persian_orphans(sample)
    assert f"خانه{ZWNJ}ی{NBSP}بزرگ" in bound
    assert f"خونه{ZWNJ}ی{NBSP}ما" in bound


def test_build_token_crosswalk_weighted_adjacent_verbalized_tokens() -> None:
    verb = ParsiNormTtsVerbalizer()
    display = "تاریخ ۱۴۰۵/۰۹/۲۱ $50 بود"
    tts = verb.verbalize(display)
    cw = build_token_crosswalk(display, tts)
    by_disp = {entry["display_token"]: entry for entry in cw}

    # Date gets its full 9 spoken words and $50 gets its exact 2 words ["پنجاه", "دلار"]
    assert by_disp["۱۴۰۵/۰۹/۲۱"]["tts_tokens"] == [
        "بیست",
        "و",
        "یکم",
        "آذر",
        "هزار",
        "و",
        "چهارصد",
        "و",
        "پنج",
    ]
    assert by_disp["$50"]["tts_tokens"] == ["پنجاه", "دلار"]

    # Optional verbalizer callback yields identical exact partition
    cw_cb = build_token_crosswalk(display, tts, verbalizer=verb.verbalize)
    by_disp_cb = {entry["display_token"]: entry for entry in cw_cb}
    assert by_disp_cb["$50"]["tts_tokens"] == ["پنجاه", "دلار"]
    assert len(by_disp_cb["۱۴۰۵/۰۹/۲۱"]["tts_tokens"]) == 9


# ---------------------------------------------------------------------------
# 3. Persian Phonology, Ranges, Persian Comma, Mixed-Script, Ezafe & HomoFast
# ---------------------------------------------------------------------------


def test_verbalizer_persian_comma_ranges_time_ss_mixed_script_and_shorts_patterns() -> None:
    verb = ParsiNormTtsVerbalizer()

    # Persian keyboard comma U+060C thousands separator
    assert (
        verb.verbalize("قیمت ۱،۲۵۰،۰۰۰ تومان است")
        == "قیمت یک میلیون و دویست و پنجاه هزار تومان است"
    )

    # Numeric ranges (bare, %, °C) while preserving true negative temperatures
    assert verb.verbalize("بین 10-20 نفر") == "بین ده تا بیست نفر"
    assert verb.verbalize("رشد 20-30% بود") == "رشد بیست تا سی درصد بود"
    assert verb.verbalize("دمای 10-20°C خوبه") == f"دمای ده تا بیست درجه سانتی{ZWNJ}گراد خوبه"
    assert verb.verbalize("دمای -5°C سرده") == f"دمای منفی پنج درجه سانتی{ZWNJ}گراد سرده"

    # HH:MM:SS time verbalization
    assert (
        verb.verbalize("ساعت 14:30:45 شروع شد")
        == "ساعت چهارده و سی دقیقه و چهل و پنج ثانیه شروع شد"
    )

    # Mixed-script Persian+English inflections + new tech loanwords + Cloud->کلاود
    assert "داکرها" in verb.verbalize("این Dockerها عالی هستند")
    assert f"ای پی آی{ZWNJ}های" in verb.verbalize("همه APIهای جدید")
    assert f"وی{ZWNJ}پی{ZWNJ}انم" in verb.verbalize("امروز VPNم قطع شد")
    assert f"ای آی{ZWNJ}ی" in verb.verbalize("مدل AIـی جدید")
    assert "ده هزار تومان" in verb.verbalize("فقط 10Kتومان بده")
    assert "کلاود" in verb.verbalize("سرویس Cloud سریع است")
    assert f"آی{ZWNJ}او{ZWNJ}اس" in verb.verbalize("نسخه iOS جدید")
    assert f"جی{ZWNJ}پی{ZWNJ}تی" in verb.verbalize("مدل GPT خوبه")
    assert "آیفون" in verb.verbalize("گوشی iPhone جدید")
    assert f"وای{ZWNJ}فای" in verb.verbalize("اینترنت Wi-Fi و WiFi")

    # 4 compact Shorts numeric patterns
    assert "بیست و چهار هفت" in verb.verbalize("پشتیبانی 24/7 داریم")
    assert "سه برابر" in verb.verbalize("سرعت 3x بیشتر")
    assert "ده برابر" in verb.verbalize("رشد ۱۰x داشت")
    assert verb.verbalize("آپدیت v1.0.0 اومد") == "آپدیت نسخه یک نقطه صفر نقطه صفر اومد"
    assert verb.verbalize("نسخه 2.5.1 منتشر شد") == "نسخه دو نقطه پنج نقطه یک منتشر شد"
    assert "نسخه نسخه" not in verb.verbalize("نسخه v1.0.0")
    assert "اولین" in verb.verbalize("این 1مین ویدیو")
    assert "سومین" in verb.verbalize("این 3مین نکته")


def test_pronounced_final_heh_ezafe_tanwin_homofast_and_un_zwnj_compound_verbs() -> None:
    g2p = PersianG2pTinyAdapter(use_onnx=False)
    norm = ShekarNormalizerAdapter(use_shekar=False)
    pipe = PersianTextPipeline(normalizer=norm, g2p=g2p)

    # Pronounced final-ه allomorphy (eSpeak-ng fa_rules)
    for word in ("راه", "ماه", "دانشگاه", "گروه", "توجه", "ده"):
        assert _is_pronounced_final_heh(word) is True
    assert _is_pronounced_final_heh("خانه") is False

    ez_heh = g2p.predict_ezafe_candidates(
        "راه جدید و ماه کامل و دانشگاه تهران و گروه ما و خانه بزرگ"
    )
    by_tok = {c["token"]: c for c in ez_heh}
    assert by_tok["راه"]["suggested_form"] == f"راه{KASRA}"
    assert by_tok["ماه"]["suggested_form"] == f"ماه{KASRA}"
    assert by_tok["دانشگاه"]["suggested_form"] == f"دانشگاه{KASRA}"
    assert by_tok["گروه"]["suggested_form"] == f"گروه{KASRA}"
    assert by_tok["خانه"]["suggested_form"] == "خانه\u0654"

    # Modern ه‌ی explicit Ezafe in both find_protected_line_spans and predict_ezafe_candidates
    ez_modern = g2p.predict_ezafe_candidates(f"خانه{ZWNJ}ی بزرگ")
    assert any(c["token"] == f"خانه{ZWNJ}ی" and c["explicit"] is True for c in ez_modern)
    spans_modern = norm.find_protected_line_spans(f"خانه{ZWNJ}ی بزرگ")
    assert any(
        s["kind"] == "ezafe" and s["tokens"] == [f"خانه{ZWNJ}ی", "بزرگ"] for s in spans_modern
    )

    # Closed-class Ezafe prepositions
    ez_prep = g2p.predict_ezafe_candidates("بدون مشکل درباره موضوع برای ایران")
    prep_tokens = {c["token"]: c for c in ez_prep}
    assert prep_tokens["بدون"]["suggested_form"] == f"بدون{KASRA}"
    assert prep_tokens["درباره"]["suggested_form"] == "درباره\u0654"
    assert prep_tokens["برای"]["confidence"] >= 0.95

    # Tanwin restoration on tts_text ONLY (display untouched, homograph جدا excluded)
    disp, tts, _ = pipe.prepare("واقعا اصلا لطفا این دو تا جدا هستند")
    assert "واقعا" in disp and "واقعاً" not in disp
    assert "واقعاً" in tts and "اصلاً" in tts and "لطفاً" in tts
    assert "جداً" not in tts and "جدا" in tts

    # Shekar RemoveDiacritics protection preserves Tanwin \u064b in واقعاً
    class _StripAllDiacritics:
        def normalize(self, text: str) -> str:
            import re

            return re.sub(r"[\u064b-\u065f\u0670]", "", text)

    norm_shekar = ShekarNormalizerAdapter(use_shekar=False)
    norm_shekar._shekar_normalizer = _StripAllDiacritics()
    assert "واقعاً" in norm_shekar.normalize("این واقعاً عالی است")

    # HomoFast: أ/إ -> ا folding in Tier 1 + Tier 2 sentence-wide context overlap
    h_tayiid = g2p.detect_ambiguous_homographs("این سند مهر تأیید گرفت")
    mehr_hit = next(h for h in h_tayiid if h["normalized"] == "مهر")
    assert mehr_hit["recommended"]["diacritized"] == "مُهر"

    h_sent = g2p.detect_ambiguous_homographs("قاضی دادگاه پس از بررسی طولانی حکم را صادر کرد")
    hokm_hit = next(h for h in h_sent if h["normalized"] == "حکم")
    assert hokm_hit["recommended"]["diacritized"] == "حُکم"

    # Un-ZWNJ'd compound verbs match compound_verb and NEVER misclassify as ezafe
    spans_nozwnj = norm.find_protected_line_spans("الان شروع میشه و من کار میکنم")
    kinds = {(s["kind"], tuple(s["tokens"])) for s in spans_nozwnj}
    assert ("compound_verb", ("شروع", "میشه")) in kinds
    assert ("compound_verb", ("کار", "میکنم")) in kinds
    assert not any(s["kind"] == "ezafe" and s["tokens"][0] == "شروع" for s in spans_nozwnj)
    assert not any(c["token"] == "شروع" for c in g2p.predict_ezafe_candidates("شروع میشه"))


# ---------------------------------------------------------------------------
# 4. Scientific Persian Prosody, Register Leaks, Duration & ElevenLabs v4/v3
# ---------------------------------------------------------------------------


def test_shape_persian_prosody_and_hook_cadence() -> None:
    # Strips illicit commas inside Ezafe, after forward particles, before را, inside compound verbs
    dirty = f"در، خانه کتابِ، جدید و خانه{ZWNJ}ی، بزرگ، را انجام، می{ZWNJ}دهد"
    shaped = shape_persian_prosody(dirty, "conversational_tehrani")
    assert "در،" not in shaped
    assert "کتابِ،" not in shaped
    assert f"خانه{ZWNJ}ی،" not in shaped
    assert "بزرگ، را" not in shaped
    assert "انجام،" not in shaped
    assert f"انجام می{ZWNJ}دهد" in shaped

    # Mid-sentence ellipsis -> em-dash in fast_viral_explainer & newsreader_doc, kept in suspense
    assert " — " in shape_persian_prosody("صبر کن... یه نکته هست", "fast_viral_explainer")
    assert " — " in shape_persian_prosody("گزارش… ادامه دارد", "newsreader_doc")
    assert "..." in shape_persian_prosody("صبر کن... یه راز هست", "suspense_dramatic")

    # Unpunctuated >12-word span gets safe break before clause connector
    long_span = (
        "امروز صبح همه تیم ما خیلی سریع سر کار حاضر شدند "
        "ولی هیچ کس کلید در اصلی دفتر را همراه خودش نیاورده بود"
    )
    broken = shape_persian_prosody(long_span, "conversational_tehrani")
    assert "شدند، ولی" in broken
    broken_fast = shape_persian_prosody(long_span, "fast_viral_explainer")
    assert "شدند — ولی" in broken_fast

    # Hook cadence shaping preserves leading [audio tag], strips leading hesitation, normalizes '?'
    hook = shape_hook_cadence("[excited] ... صبر کن این ترفند رو دیدی?", "fast_viral_explainer")
    assert hook.startswith("[excited] صبر کن — ")
    assert hook.endswith("؟")


def test_register_markers_opposite_leak_detection_and_tone_audio_config() -> None:
    assert "کجاست" not in COLLOQUIAL_STRONG_MARKERS
    assert {"کجاس", "کجائه", "بشه", "می‌کنه", "یهو"} <= COLLOQUIAL_STRONG_MARKERS
    assert {"می‌شود", "می‌کند", "دارد", "نیز", "همچون"} <= FORMAL_STRONG_MARKERS

    # Single strong ketabi verb leaked into heavily colloquial script MUST flag consistent=False
    colloq_with_formal_leak = f"ببین داداش می{ZWNJ}خوام بگم این کار سریع انجام می{ZWNJ}شود"
    res_leak_c = check_tone_register_consistency(colloq_with_formal_leak, "conversational_tehrani")
    assert res_leak_c["consistent"] is False
    assert res_leak_c["mismatch_severity"] == "clear"
    assert f"می{ZWNJ}شود" in res_leak_c["evidence_tokens"]

    # Single strong colloquial marker leaked into strict newsreader_doc MUST flag consistent=False
    formal_with_colloq_leak = (
        f"بنابراین ایشان می{ZWNJ}خواهد این سامانه را بررسی نماید ولی نمیشه"
    )
    res_leak_f = check_tone_register_consistency(formal_with_colloq_leak, "newsreader_doc")
    assert res_leak_f["consistent"] is False
    assert res_leak_f["mismatch_severity"] == "clear"
    assert "نمیشه" in res_leak_f["evidence_tokens"]

    # Explicit v4 recommended_audio_tags + apply_tone_to_audio_config
    for preset in list_tone_presets():
        assert all(
            tag.startswith("[") and tag.endswith("]") and " " in tag
            for tag in preset.recommended_audio_tags
        )

    base_cfg = AudioConfigSpec(voice_id="voice_fa_clone_01", clone_strength=0.6)
    applied = apply_tone_to_audio_config(base_cfg, "suspense_dramatic")
    suspense = get_tone_preset("suspense_dramatic")
    assert applied.model_id == suspense.model_id
    assert applied.stability == pytest.approx(suspense.stability)
    assert applied.similarity_boost == pytest.approx(suspense.similarity_boost)
    assert applied.post_atempo == pytest.approx(suspense.post_atempo)
    assert applied.voice_id == "voice_fa_clone_01"
    assert applied.clone_strength == pytest.approx(0.6)


def test_wh_vs_polar_question_duration_and_syllable_timed_atempo_scaling() -> None:
    # Identical word lengths: "چرا" (len 3, Wh L%) vs "آیا" (len 3, polar H% +75ms)
    wh_ms = estimate_tone_duration_ms("چرا رفتی؟", "conversational_tehrani")
    polar_ms = estimate_tone_duration_ms("آیا رفتی؟", "conversational_tehrani")
    assert polar_ms - wh_ms == 75

    # Syllable-timed weighting: long multisyllabic Persian words take longer than short particles
    short_4w = estimate_tone_duration_ms("من به تو در", "newsreader_doc")
    long_4w = estimate_tone_duration_ms(
        f"آزمایشگاه{ZWNJ}های بین{ZWNJ}المللی دانشمندان کامپیوتر", "newsreader_doc"
    )
    assert long_4w > short_4w * 2

    # post_atempo scales fast_viral (1.08) faster and suspense (0.96) slower
    sample = "این یک جمله آزمایشی برای بررسی سرعت گفتار است"
    assert (
        estimate_tone_duration_ms(sample, "fast_viral_explainer")
        < estimate_tone_duration_ms(sample, "conversational_tehrani")
        < estimate_tone_duration_ms(sample, "suspense_dramatic")
    )


def test_elevenlabs_v2_v3_v4_payload_sanitization_stability_and_asymmetric_alignment() -> None:
    provider = ElevenLabsRestVoiceProvider()

    # Non-v3/v4 (v2/Flash) strips [audio tags] so they are never spoken literally
    cfg_v2 = AudioConfigSpec(model_id="eleven_multilingual_v2", voice_id="voice_fa_01")
    payload_v2 = provider.build_tts_payload("[excited] سلام [whispers] دنیا!", cfg_v2)
    assert "[excited]" not in payload_v2["text"]
    assert "[whispers]" not in payload_v2["text"]
    assert payload_v2["text"] == "سلام دنیا!"

    # v3/v4 converts stray <break/> to '—' and caps inline [audio tags] at <= 2
    cfg_v4 = AudioConfigSpec(
        model_id="eleven_v4",
        voice_id="voice_fa_01",
        clone_strength=0.75,
    )
    payload_v4 = provider.build_tts_payload(
        '[warm] سلام <break time="0.5s"/> [chuckles] رفیق [excited] خوبی [sad]؟',
        cfg_v4,
    )
    assert "<break" not in payload_v4["text"]
    assert "—" in payload_v4["text"]
    assert "[warm]" in payload_v4["text"]
    assert "[chuckles]" in payload_v4["text"]
    assert "[excited]" not in payload_v4["text"]
    assert "[sad]" not in payload_v4["text"]
    assert payload_v4["voice_settings"]["clone_strength"] == pytest.approx(0.75)

    # When clone_strength == 0.0, v4 omits clone_strength
    cfg_v4_zero = AudioConfigSpec(model_id="eleven_v4_turbo", voice_id="voice_fa_01")
    payload_v4_zero = provider.build_tts_payload("سلام", cfg_v4_zero)
    assert "clone_strength" not in payload_v4_zero["voice_settings"]

    # 3-tier v3 stability clamping covers all 5 Persian tone presets cleanly
    assert clamp_v3_stability(0.35) == 0.0  # suspense_dramatic
    assert clamp_v3_stability(0.38) == 0.0  # sarcastic_genz
    assert clamp_v3_stability(0.40) == 0.5  # fast_viral_explainer
    assert clamp_v3_stability(0.45) == 0.5  # conversational_tehrani
    assert clamp_v3_stability(0.60) == 1.0
    assert clamp_v3_stability(0.65) == 1.0  # newsreader_doc


# ---------------------------------------------------------------------------
# 5. CR16 Review Regression Suite (#2-#7, #12-#16)
# ---------------------------------------------------------------------------


def test_cr16_hook_cadence_protects_ipa_and_inline_audio_tags() -> None:
    # #2: inline /IPA/ and [audio tags] keep literal '?' while outer '?' becomes Persian '؟'
    assert shape_hook_cadence("سلام /a?/ دنیا?", "fast_viral_explainer") == "سلام /a?/ دنیا؟"
    assert (
        shape_hook_cadence("[excited] سلام [whisper?] و /k?a/ دنیا?", "conversational_tehrani")
        == "[excited] سلام [whisper?] و /k?a/ دنیا؟"
    )


def test_cr16_wh_vs_polar_question_decimals_and_linear_scan() -> None:
    # #3: decimal '.' must NOT split the clause before '?' / '؟'
    wh_ascii = estimate_tone_duration_ms("چرا 3.14؟", "conversational_tehrani")
    polar_ascii = estimate_tone_duration_ms("آیا 3.14؟", "conversational_tehrani")
    assert polar_ascii - wh_ascii == 75

    wh_fa = estimate_tone_duration_ms("چرا ۳.۱۴؟", "conversational_tehrani")
    polar_fa = estimate_tone_duration_ms("آیا ۳.۱۴؟", "conversational_tehrani")
    assert polar_fa - wh_fa == 75

    # Single-pass O(N) performance on many repeated question marks
    many_q = "آیا " + ("؟ " * 3000)
    t0 = time.perf_counter()
    _ = estimate_tone_duration_ms(many_q, "conversational_tehrani")
    assert (time.perf_counter() - t0) * 1000.0 < 100.0


def test_cr16_large_caption_width_first_feasible_partition_and_strict_digits() -> None:
    # #4: 129-chunk input (chunk #8 has length 27, others length 1) MUST fit within
    # (max_chars_per_line=29, max_lines=10) with zero overflow in O(N) time.
    single_chunks = ["ب"] * 7 + ["پ" * 27] + ["ب"] * 121
    assert len(single_chunks) == 129
    t0 = time.perf_counter()
    wrapped = wrap_rtl_caption_lines(" ".join(single_chunks), max_chars_per_line=29, max_lines=10)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"Large-caption fallback slow: {elapsed_ms:.1f}ms"
    assert len(wrapped) <= 10
    assert all(visible_persian_len(line) <= 29 for line in wrapped)
    assert " ".join(wrapped).split() == single_chunks

    # Also feasible when the wide chunk appears near the end (127 ones + 27-char + 1 one)
    tail_chunks = ["ب"] * 127 + ["پ" * 27] + ["ب"]
    wrapped_tail = wrap_rtl_caption_lines(
        " ".join(tail_chunks), max_chars_per_line=29, max_lines=10
    )
    assert len(wrapped_tail) <= 10
    assert all(visible_persian_len(line) <= 29 for line in wrapped_tail)
    assert " ".join(wrapped_tail).split() == tail_chunks

    # #5: reject Unicode superscripts like '²' and validate BOTH decimal parts strictly
    assert _approx_num_str_words("50²") == 1
    assert _approx_num_str_words("12.3²") == 1
    assert _approx_num_str_words("12.abc") == 1
    assert _approx_num_str_words("1.2.3") == 1
    assert _approx_num_str_words(".") == 1
    assert _approx_num_str_words("3.14") > 1
    assert _approx_num_str_words("-10") == 2

    # Must not raise ValueError on Persian superscript percentage in crosswalk
    cw = build_token_crosswalk(
        "همبستگی ۵۰²٪ و ۳.۱۴ و -۱۰ بود",
        "همبستگی پنجاه درصد و سه ممیز چهارده و منفی ده بود",
    )
    assert len(cw) == 7


def test_cr16_sanitize_script_quoted_angles_nested_tags_and_redos() -> None:
    # #6: quoted angle brackets inside <script>/<style> opening tag
    assert sanitize_script_text('<script data-x="a<b">alert(1)</script>') == ""
    assert sanitize_script_text("<script data-x='a>b'>alert(1)</script>") == ""
    assert sanitize_script_text('<style title="a<b">body{color:red}</style>') == ""
    assert (
        sanitize_script_text('سلام <script data-x="</script>">alert(1)</script> دنیا')
        == "سلام  دنیا"
    )

    # #7: tag removal must never assemble surviving <script> or HTML tags
    assert sanitize_script_text("<scr<x>ipt>alert(1)</scr<x>ipt>") == ""
    assert sanitize_script_text("<scr<scr<x>ipt>ipt>alert(1)</scr<scr<x>ipt>ipt>") == ""
    deep_nested = ("<s" * 15) + "<x>" + ("a>" * 15)
    cleaned_deep = sanitize_script_text(deep_nested)
    assert "<" not in cleaned_deep

    # Zero ReDoS on adversarial 10k-char unclosed quotes / repeated script prefixes
    adversarial_cases = [
        '<script data-x="' + ("a" * 10_000),
        '<script data-x="' + ("a" * 10_000) + ">",
        ('<script a="' * 900) + ">",
        ('<script a="' * 899) + ">",
    ]
    for payload in adversarial_cases:
        t0 = time.perf_counter()
        _ = sanitize_script_text(payload, max_chars=16_000)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 200.0, f"HTML sanitizer ReDoS ({dt_ms:.1f}ms) on payload len={len(payload)}"


def test_cr16_shekar_combining_cap_homofast_linear_and_range_comma() -> None:
    # #12: combining marks capped BEFORE stashing diacritic words for Shekar
    class _StripAllDiacritics:
        def normalize(self, text: str) -> str:
            import re

            return re.sub(r"[\u064b-\u065f\u0670]", "", text)

    norm = ShekarNormalizerAdapter(use_shekar=False)
    norm._shekar_normalizer = _StripAllDiacritics()
    out = norm.normalize("ب\u064e\u064e\u064e و واقعاً و سِرّ")
    assert "ب\u064e\u064e\u064e" not in out
    assert "ب\u064e\u064e" in out
    assert "واقعاً" in out
    assert "سِرّ" in out

    # #13: HomoFast Tier-2 sentence context computed once per sentence in O(N)
    g2p = PersianG2pTinyAdapter(use_onnx=False)
    repeated_hokm = "قاضی " + ("حکم " * 1500) + "کرد. متن ساده حکم."
    t0 = time.perf_counter()
    hits = g2p.detect_ambiguous_homographs(repeated_hokm)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 500.0, f"HomoFast Tier-2 quadratic regression: {dt_ms:.1f}ms"
    assert len(hits) == 1501
    assert hits[750]["recommended"]["diacritized"] == "حُکم"
    # Second sentence lacks court clues and must NOT inherit sentence 1's context
    assert "recommended" not in hits[-1]

    # #14: allow terminal Persian/ASCII comma after numeric range while rejecting malformed groups
    verb = ParsiNormTtsVerbalizer()
    assert verb.verbalize("بین 10-20، شاید بیشتر") == "بین ده تا بیست، شاید بیشتر"
    assert verb.verbalize("بین 10-20, شاید بیشتر") == "بین ده تا بیست, شاید بیشتر"
    assert "ده تا بیست" not in verb.verbalize("کد 10-20-30 است")
    assert "ده تا بیست،" not in verb.verbalize("مقدار 10-20،5 است")


def test_cr16_shared_v3_stability_and_v4_clone_strength_cas_keys() -> None:
    # #15: single canonical clamp_v3_stability shared between CAS and ElevenLabsRestVoiceProvider
    assert clamp_v3_stability is cas_clamp_v3_stability

    provider = ElevenLabsRestVoiceProvider()
    keys_by_stab: dict[float, str] = {}
    payload_stabs: dict[float, float] = {}
    for stab in (0.35, 0.38, 0.45, 0.55, 0.60, 0.65):
        cfg = AudioConfigSpec(model_id="eleven_v3", voice_id="voice_fa_01", stability=stab)
        payload_stabs[stab] = provider.build_tts_payload("سلام", cfg)["voice_settings"]["stability"]
        keys_by_stab[stab] = compute_audio_cache_key(
            text_norm="سلام",
            voice_id="voice_fa_01",
            model_id="eleven_v3",
            voice_settings={"stability": stab},
            pronunciation_dict_ver="v1",
            output_format="flac",
            lang="fa",
            seed=7,
        )
    assert payload_stabs[0.35] == 0.0 and payload_stabs[0.45] == 0.5 and payload_stabs[0.65] == 1.0
    assert keys_by_stab[0.35] == keys_by_stab[0.38]
    assert keys_by_stab[0.45] == keys_by_stab[0.55]
    assert keys_by_stab[0.60] == keys_by_stab[0.65]
    assert len({keys_by_stab[0.35], keys_by_stab[0.45], keys_by_stab[0.65]}) == 3

    # #16: v4 CAS keys include effective clone_strength (> 0.0), while non-v4 excludes it
    def _spec_with(model_id: str, clone_strength: float) -> ProjectSpecV1:
        return ProjectSpecV1(
            project_meta=ProjectMeta(id="p_cs", title="test", lang="fa"),
            beats=[
                BeatSpec(id="b0", index=0, is_hook=True, display_text="سلام", tts_text="سلام")
            ],
            audio_config=AudioConfigSpec(
                voice_id="voice_fa_01",
                model_id=model_id,
                clone_strength=clone_strength,
            ),
        )

    v4_0 = build_semantic_audio_blocks(_spec_with("eleven_v4", 0.0))[0].cache_key
    v4_5 = build_semantic_audio_blocks(_spec_with("eleven_v4", 0.5))[0].cache_key
    v4_8 = build_semantic_audio_blocks(_spec_with("eleven_v4", 0.8))[0].cache_key
    assert len({v4_0, v4_5, v4_8}) == 3

    v4_round_a = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4",
        voice_settings={"stability": 0.45, "clone_strength": 0.7500001},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    v4_round_b = compute_audio_cache_key(
        text_norm="سلام",
        voice_id="v1",
        model_id="eleven_v4",
        voice_settings={"stability": 0.45, "clone_strength": 0.75},
        pronunciation_dict_ver="v1",
        output_format="flac",
        lang="fa",
        seed=1,
    )
    assert v4_round_a == v4_round_b

    for non_v4_model in ("eleven_v3", "eleven_multilingual_v2", "eleven_flash_v2_5"):
        k0 = build_semantic_audio_blocks(_spec_with(non_v4_model, 0.0))[0].cache_key
        k8 = build_semantic_audio_blocks(_spec_with(non_v4_model, 0.8))[0].cache_key
        assert k0 == k8


def test_m1_shekar_pua_sentinel_nonce_blocks_soft_hyphen_injection_and_amplification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from persiancraft.providers.persian_nlp import adapters as nlp_adapters
    from persiancraft.providers.persian_nlp.adapters import _make_unique_alpha_sentinel

    class _MockShekarStripSoftHyphen:
        def normalize(self, text: str) -> str:
            return text.replace("\u00ad", "")

    norm = ShekarNormalizerAdapter(use_shekar=False)
    norm._shekar_normalizer = _MockShekarStripSoftHyphen()
    norm.backend = "shekar"

    # 1. Nonce sentinel must be unpredictable 10-char lowercase ASCII and redraw on input collision
    s1 = _make_unique_alpha_sentinel("سلام دنیا", prefix="\ue100")
    s2 = _make_unique_alpha_sentinel("سلام دنیا", prefix="\ue100")
    assert len(s1) == 10 and s1.isascii() and s1.isalpha() and s1.islower()
    assert len(s2) == 10 and s2.isascii() and s2.isalpha() and s2.islower()
    assert s1 != "a" and s2 != "a" and s1 != s2

    candidates = iter(["abcdefghij", "klmnopqrst"])
    draw_count = 0

    def _stub_choices(_alphabet: str, *, k: int) -> list[str]:
        nonlocal draw_count
        draw_count += 1
        val = next(candidates)
        assert len(val) == k
        return list(val)

    with monkeypatch.context() as mp:
        mp.setattr(nlp_adapters._SENTINEL_RNG, "choices", _stub_choices)
        redrawn = _make_unique_alpha_sentinel("سلام \ue100abcdefghij دنیا", prefix="\ue100")
    assert redrawn == "klmnopqrst"
    assert draw_count == 2

    # 2. Exact soft-hyphen smuggling probe using 10-letter marker matching _RESTORE_NORM_RE
    smuggled = f"\ue100\xadabcdefghijpa\ue101 برمی{ZWNJ}گردم"
    out_smuggled = norm.normalize(smuggled)
    assert out_smuggled.count(f"برمی{ZWNJ}گردم") == 1
    assert "\ue100abcdefghijpa\ue101" in out_smuggled

    # 3. 247-char ZWNJ token + repeated soft-hyphen spoofed 10-letter markers -> ZERO amplification
    long_zwnj_word = ("ا" * 123) + ZWNJ + ("ب" * 123)
    assert len(long_zwnj_word) == 247
    bomb_payload = f"{long_zwnj_word} " + ("\ue100\xadabcdefghijza\ue101" * 200)
    out_bomb = norm.normalize(bomb_payload)
    assert out_bomb.count(long_zwnj_word) == 1
    assert len(out_bomb) <= len(bomb_payload) + 16
