"""Sprint 2 P1 regression suite: Persian linguistics, RTL CSS, audio mastering & aligner."""

from __future__ import annotations

import io
import re
import struct
import wave
from pathlib import Path
from typing import Any

from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    ProjectMeta,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.persian import (
    LRI,
    NBSP,
    PDI,
    ZWNJ,
    bind_persian_orphans,
    has_arabic_codepoints,
    isolate_bidi_html,
    isolate_bidi_unicode,
    normalize_persian,
    visible_persian_len,
    wrap_rtl_caption_lines,
)
from persiancraft.core.persian_tones import (
    check_tone_register_consistency,
    estimate_tone_duration_ms,
    extract_register_markers,
    get_tone_preset,
)
from persiancraft.providers.aligner.adapters import (
    ElevenLabsNativeAligner,
    FasterWhisperStableTsAligner,
    _uniform_fallback_words,
)
from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster
from persiancraft.providers.persian_nlp.adapters import (
    HOMORICH_HOMOGRAPHS,
    KASRA,
    ParsiNormTtsVerbalizer,
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CAPTIONS_CSS = REPO_ROOT / "renderer" / "templates" / "captions_rtl.css"


def _make_wav_bytes(duration_ms: int, *, sample_rate: int = 24000) -> bytes:
    num_frames = int(round(sample_rate * duration_ms / 1000.0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{num_frames}h", *([0] * num_frames)))
    return buf.getvalue()


def _make_spec(**overrides: Any) -> ProjectSpecV1:
    meta = overrides.pop(
        "project_meta",
        ProjectMeta(id="proj_s2", title="تست اسپرینت دو", lang="fa"),
    )
    beats = overrides.pop(
        "beats",
        [
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام رفیق تست کوتاه",
                tts_text="سلام رفیق تست کوتاه",
                target_duration_ms=2500,
            )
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


# ---------------------------------------------------------------------------
# 1. Shekar RemoveDiacritics protection + alpha-only ParsiNorm tag placeholders
# ---------------------------------------------------------------------------


def test_shekar_normalizer_protects_diacritics_from_shekar_remove_diacritics() -> None:
    class _FakeShekarStripDiacritics:
        def normalize(self, text: str) -> str:
            # Simulate Shekar's default RemoveDiacritics() stripping all harakat & shadda.
            return re.sub(r"[\u064b-\u065f\u0670]", "", text)

    adapter = ShekarNormalizerAdapter(use_shekar=False)
    adapter._shekar_normalizer = _FakeShekarStripDiacritics()
    adapter.backend = "shekar"

    sample = "کتابِ جدید مَرد و مُرد و گُل و سِرّ در این جمله هستند"
    out = adapter.normalize(sample)
    for token in ("کتابِ", "مَرد", "مُرد", "گُل", "سِرّ"):
        assert token in out, f"Diacritized word {token!r} was stripped: {out!r}"
    assert "\ue104" not in out
    assert "\ue105" not in out


def test_parsinorm_alpha_only_tag_placeholders_survive_numeric_verbalization() -> None:
    verb = ParsiNormTtsVerbalizer()
    src = "[excited] [short pause] تست 3 و 1200 با /mærd/ و [whispers] 2.5 و /ɡol/"
    out = verb.verbalize(src)
    assert "[excited]" in out
    assert "[short pause]" in out
    assert "[whispers]" in out
    assert "/mærd/" in out
    assert "/ɡol/" in out
    assert "سه" in out
    assert "هزار و دویست" in out
    assert "دو ممیز پنج" in out
    assert "\ue200" not in out
    assert "\ue201" not in out


# ---------------------------------------------------------------------------
# 2. Perso-Arabic Unicode folding, visible_persian_len, UAX #9 isolate, wrapping
# ---------------------------------------------------------------------------


def test_persian_unicode_folding_kashida_bom_zwsp_and_presentation_forms() -> None:
    # Swash kaf \u06aa, heh variants \u06be/\u06c1/\u0629, \u06c0, yeh \u06d2/\u06ce,
    # Kashida \u0640, BOM \ufeff, ZWSP \u200b, stray spaces around ZWNJ, Presentation Form \ufefc.
    raw = (
        f"\ufeff\u06aaتاب \u06beست \u06c1وا مدرس\u0629 خان\u06c0 "
        f"سل\u0640ام م\u200bی {ZWNJ} روم \ufefcزم \u06d2 \u06ce ½{NBSP}واحد"
    )
    assert has_arabic_codepoints("\u06aa") is True
    assert has_arabic_codepoints("\u06be") is True
    assert has_arabic_codepoints("سل\u0640ام") is True
    assert has_arabic_codepoints("\ufefc") is True
    assert has_arabic_codepoints("\ufb50") is True

    norm = normalize_persian(raw)
    assert "کتاب" in norm
    assert "هست" in norm
    assert "هوا" in norm
    assert "مدرسه" in norm
    assert "خانهٔ" in norm
    assert "سلام" in norm
    assert f"می{ZWNJ}روم" in norm
    assert "لازم" in norm
    assert "\u0640" not in norm
    assert "\ufeff" not in norm
    assert "\u200b" not in norm
    # Must NOT apply NFKC to non-presentation-form fractions or touch NBSP.
    assert f"½{NBSP}واحد" in norm
    assert has_arabic_codepoints(norm) is False


def test_visible_persian_len_and_bidi_unicode_and_at_handles() -> None:
    word_plain = "میخوام"
    word_zwnj = f"می{ZWNJ}خوام"
    word_diacritics = f"مَرد{KASRA} گُل{ZWNJ}سِرّ"
    assert visible_persian_len(word_zwnj) == len(word_plain)
    assert visible_persian_len(word_diacritics) == len("مرد گلسر")

    handle_text = "پیج @persiancraft با نسخه 2.0 عالیه"
    html_out = isolate_bidi_html(handle_text)
    assert '<bdi dir="ltr">@persiancraft</bdi>' in html_out
    assert '<bdi dir="ltr">2.0</bdi>' in html_out

    uni_out = isolate_bidi_unicode(handle_text)
    assert f"{LRI}@persiancraft{PDI}" in uni_out
    assert f"{LRI}2.0{PDI}" in uni_out


def test_bind_persian_orphans_ezafe_number_unit_light_verbs_and_pyramid_wrap() -> None:
    # Explicit Ezafe, number + unit/noun, and bare light verbs stay bound.
    sample = "کتابِ خوب ۵۰ دلار و ۳ ثانیه کار کرد و خانهٔ بزرگ شد"
    bound = bind_persian_orphans(sample)
    assert f"کتابِ{NBSP}خوب" in bound
    assert f"۵۰{NBSP}دلار" in bound
    assert f"۳{NBSP}ثانیه" in bound
    assert f"کار{NBSP}کرد" in bound
    assert f"خانهٔ{NBSP}بزرگ" in bound
    assert f"بزرگ{NBSP}شد" in bound
    assert bind_persian_orphans(bound) == bound

    # Punctuation-break preference on equal-balance tie (، / ؛ / — / :).
    punct_lines = wrap_rtl_caption_lines("سلام رفیق، خوبم", max_chars_per_line=12, max_lines=2)
    assert punct_lines == ["سلام رفیق،", "خوبم"]

    # Bottom-heavy pyramid tie-break when balance ties without punctuation.
    pyr_lines = wrap_rtl_caption_lines("الف بپ جچ دذ ر", max_chars_per_line=10, max_lines=2)
    assert len(pyr_lines) == 2
    assert visible_persian_len(pyr_lines[0]) <= visible_persian_len(pyr_lines[1])

    # Invisible ZWNJ/diacritics do not cause premature wrap when visible length fits.
    diac_line = f"کتابِ مَردِ گُل{ZWNJ}سِرّ"  # 19 raw chars, 14 visible chars
    assert len(diac_line) > 15
    assert visible_persian_len(diac_line) <= 15
    assert wrap_rtl_caption_lines(diac_line, max_chars_per_line=15, max_lines=2) == [
        bind_persian_orphans(diac_line)
    ]


# ---------------------------------------------------------------------------
# 3. W3C ALReq Cursive-Safe CSS & BiDi Isolation
# ---------------------------------------------------------------------------


def test_captions_rtl_css_alreq_cursive_and_bidi_invariants() -> None:
    css = CAPTIONS_CSS.read_text(encoding="utf-8")

    # .sc-layer-watermark must NOT set letter-spacing unconditionally (breaks Persian cursive).
    wm_match = re.search(r"\.sc-layer-watermark\s*\{([^}]*)\}", css)
    assert wm_match is not None
    assert "letter-spacing" not in wm_match.group(1)

    # .sc-caption-line: line-height 1.42 and no no-op text-wrap: balance on flex container.
    line_match = re.search(r"\.sc-layer-rtl_captions\s+\.sc-caption-line\s*\{([^}]*)\}", css)
    assert line_match is not None
    line_block = line_match.group(1)
    assert "line-height: 1.42;" in line_block
    assert "text-wrap: balance" not in line_block

    # .sc-caption-word: unicode-bidi: isolate + isolation: isolate.
    word_match = re.search(r"\.sc-layer-rtl_captions\s+\.sc-caption-word\s*\{([^}]*)\}", css)
    assert word_match is not None
    word_block = word_match.group(1)
    assert "unicode-bidi: isolate;" in word_block
    assert "isolation: isolate;" in word_block


# ---------------------------------------------------------------------------
# 4. ParsiNorm units/K/M/ordinals/standalone/loanwords + HomoRich/HomoFast + Tones
# ---------------------------------------------------------------------------


def test_parsinorm_units_km_ordinals_standalone_numbers_and_loanwords_tts_only() -> None:
    verb = ParsiNormTtsVerbalizer()

    # Units: ms, hz, khz, px
    assert f"صد میلی{ZWNJ}ثانیه" in verb.verbalize("تاخیر 100ms است")
    assert "چهارصد و چهل هرتز" in verb.verbalize("فرکانس 440Hz")
    assert "چهل و هشت کیلوهرتز" in verb.verbalize("نمونه 48kHz")
    assert "هزار و هشتاد پیکسل" in verb.verbalize("عرض 1080px")

    # Compact K/M shorthand
    assert "ده هزار" in verb.verbalize("بازدید 10K شد")
    assert "دو ممیز پنج میلیون" in verb.verbalize("فروش 2.5M رسید")

    # Persian ordinal digits
    assert "اول" in verb.verbalize("بخش 1م")
    assert "سوم" in verb.verbalize("رتبه 3م")
    assert "سوم" in verb.verbalize("نفر ۳ام")

    # Standalone integers/decimals
    assert "سه" in verb.verbalize("تعداد 3 مورد")
    assert "هزار و دویست" in verb.verbalize("عدد 1200 ثبت شد")
    assert "دو ممیز پنج" in verb.verbalize("امتیاز 2.5 گرفت")
    assert "منفی ده" in verb.verbalize("عدد -10 بود")
    assert "هزار و چهارصد و پنج" in verb.verbalize("سال ۱۴۰۵.")

    # 15 Shorts tech loanwords in tts_text only
    loan_samples = {
        "Docker": "داکر",
        "Python": "پایتون",
        "GitHub": f"گیت{ZWNJ}هاب",
        "FFmpeg": f"اف{ZWNJ}اف{ZWNJ}امپگ",
        "JSON": "جیسون",
        "SQL": f"اس{ZWNJ}کیو{ZWNJ}ال",
        "LLM": f"ال{ZWNJ}ال{ZWNJ}ام",
        "TTS": f"تی{ZWNJ}تی{ZWNJ}اس",
        "UI": f"یو{ZWNJ}آی",
        "UX": f"یو{ZWNJ}ایکس",
        "URL": f"یو{ZWNJ}آر{ZWNJ}ال",
        "SaaS": "سَس",
        "Shorts": "شورتس",
        "YouTube": "یوتیوب",
        "Cloud": "کلود",
    }
    for term, expected_fa in loan_samples.items():
        assert expected_fa in verb.verbalize(f"سرویس {term} عالیه")

    # Pipeline invariant: display_text is NEVER mutated by verbalizer!
    pipeline = PersianTextPipeline(
        normalizer=ShekarNormalizerAdapter(use_shekar=False),
        g2p=PersianG2pTinyAdapter(use_onnx=False),
    )
    disp, tts, report = pipeline.prepare("آموزش Python و Docker با 10K بازدید و رتبه 3م در 100ms")
    assert "Python" in disp and "Docker" in disp and "10K" in disp and "3م" in disp
    assert "پایتون" in tts and "داکر" in tts and "ده هزار" in tts and "سوم" in tts
    assert f"صد میلی{ZWNJ}ثانیه" in tts
    assert report["display_mutated_by_verbalizer"] is False


def test_homorich_expanded_shadda_and_homofast_context_recommendations() -> None:
    new_10 = {"رو", "پست", "کند", "کرم", "گرم", "ملک", "علم", "حکم", "ده", "دم"}
    assert new_10 <= set(HOMORICH_HOMOGRAPHS.keys())

    g2p = PersianG2pTinyAdapter(use_onnx=False)

    # Shadda (\u0651) counts as disambiguating diacritic.
    assert g2p.detect_ambiguous_homographs("این سِرّ مخفی است") == []

    # HomoFast 1-token left/right context ranking returns optional 'recommended'.
    h_weight = g2p.detect_ambiguous_homographs("۲۰۰ گرم شکر بریز")
    garm_hit = next(h for h in h_weight if h["normalized"] == "گرم")
    assert garm_hit["recommended"]["diacritized"] == "گِرَم"

    h_temp = g2p.detect_ambiguous_homographs("امروز هوای گرم است")
    garm_temp = next(h for h in h_temp if h["normalized"] == "گرم")
    assert garm_temp["recommended"]["diacritized"] == "گَرم"

    h_post = g2p.detect_ambiguous_homographs("این پست جدید را ببین")
    post_hit = next(h for h in h_post if h["normalized"] == "پست")
    assert post_hit["recommended"]["diacritized"] == "پُست"

    h_bare = g2p.detect_ambiguous_homographs("پست")
    assert len(h_bare) == 1
    assert h_bare[0].get("recommended") is None


def test_persian_tones_enclitics_weighted_consistency_and_punctuation_pauses() -> None:
    c_strong, _, _, _ = extract_register_markers("اگه کارمون با دوستتون و حرفشون اومد مگه نه")
    for tok in ("اگه", "مگه", "اومد", "کارمون", "دوستتون", "حرفشون"):
        assert tok in c_strong

    # Regular words like آزمون/ستون/زیتون must NOT be misclassified as colloquial.
    c_false, _, _, _ = extract_register_markers("آزمون ستون زیتون")
    assert c_false == []

    # Weighted register consistency: 1 strong colloquial (w=2) + 1 mild colloquial (w=1) = 3
    # beats 2 mild formal markers (برای + است, w=2).
    res = check_tone_register_consistency(
        f"ببین می{ZWNJ}خوام برای شما بگم عالی است",
        "conversational_tehrani",
    )
    assert res["detected_register"] == "colloquial"
    assert res["consistent"] is True

    # Punctuation pauses: ASCII ',' equals '،', and '؛' / ':' each add 1.2x comma pause.
    preset = get_tone_preset("newsreader_doc")
    comma_ms = preset.punctuation_pause_ms["،"]
    base_ms = estimate_tone_duration_ms("یک دو سه چهار", "newsreader_doc")
    assert estimate_tone_duration_ms("یک, دو سه چهار", "newsreader_doc") == base_ms + comma_ms
    assert estimate_tone_duration_ms("یک؛ دو: سه چهار", "newsreader_doc") == (
        base_ms + int(round(2 * comma_ms * 1.2))
    )


# ---------------------------------------------------------------------------
# 5. Linter: tone-aware R17 CPS, visible_persian_len, R14 v3/v4 SSML, tone duration
# ---------------------------------------------------------------------------


def test_linter_r17_preset_cps_visible_len_r14_ssml_and_tone_duration() -> None:
    linter = ProjectLinter()

    # 32 visible chars in 2.0s => 16.0 CPS: OK for default 17.0, WARN for suspense_dramatic (15.0)!
    text_32 = "اب بپ جچ دذ رز سش صض طظ عغ فق کل"  # 32 visible chars
    assert visible_persian_len(text_32) == 32
    spec_suspense = _make_spec(
        beats=[
            BeatSpec(
                id="b_susp",
                index=0,
                is_hook=True,
                display_text=text_32,
                tts_text=text_32,
                target_duration_ms=2000,
                tone_tag="suspense_dramatic",
            )
        ],
        extensions={"tone_preset": "suspense_dramatic"},
    )
    rep_susp = linter.lint(spec_suspense)
    assert any(i.rule_id == "R17_CAPTION_READING_SPEED" for i in rep_susp.issues)
    assert rep_susp.metrics["estimated_persian_duration_ms"] == estimate_tone_duration_ms(
        text_32, tone_id="suspense_dramatic"
    )

    # 33 visible chars in 2.0s => 16.5 CPS: WARN for newsreader_doc (16.0), OK for default (17.0).
    text_33 = "الف بپ جچ دذ رز سش صض طظ عغ فق کل"  # 33 visible chars
    assert visible_persian_len(text_33) == 33
    rep_news = linter.lint(
        _make_spec(
            beats=[
                BeatSpec(
                    id="b_news",
                    index=0,
                    is_hook=True,
                    display_text=text_33,
                    tts_text=text_33,
                    target_duration_ms=2000,
                    tone_tag="newsreader_doc",
                )
            ]
        )
    )
    assert any(i.rule_id == "R17_CAPTION_READING_SPEED" for i in rep_news.issues)

    # Invisible ZWNJ + diacritics must NOT falsely trigger R17 when visible CPS <= 17.0.
    diac_text = f"کِتابِ مَردِ گُل{ZWNJ}سِرّ خُوبِ مَن"  # 30 raw, 19 visible -> use 1.2s => 15.83 CPS
    assert len(diac_text) > 22
    assert visible_persian_len(diac_text) / 1.2 <= 17.0
    assert len(diac_text) / 1.2 > 17.0
    spec_diac = _make_spec(
        beats=[
            BeatSpec(
                id="b_diac",
                index=0,
                is_hook=True,
                display_text=diac_text,
                tts_text=diac_text,
                target_duration_ms=1200,
            )
        ]
    )
    rep_diac = linter.lint(spec_diac)
    assert not any(i.rule_id == "R17_CAPTION_READING_SPEED" for i in rep_diac.issues)

    # R14 ERROR on SSML <break> or <phoneme> when model_id starts with eleven_v3 or eleven_v4.
    for model_id, bad_tts in (
        ("eleven_v4_turbo", 'سلام <break time="0.5s"/> دنیا'),
        ("eleven_v3", '<phoneme alphabet="ipa" ph="mærd">مرد</phoneme>'),
    ):
        spec_ssml = _make_spec(
            beats=[
                BeatSpec(
                    id="b_ssml",
                    index=0,
                    is_hook=True,
                    display_text="سلام دنیا",
                    tts_text=bad_tts,
                    target_duration_ms=2000,
                )
            ],
            audio_config=AudioConfigSpec(
                voice_provider="elevenlabs_rest",
                voice_id="custom_fa_clone_01",
                model_id=model_id,
            ),
        )
        rep_ssml = linter.lint(spec_ssml)
        assert rep_ssml.passed is False
        assert any(
            i.rule_id == "R14_PERSIAN_MODEL_SUPPORT"
            and i.severity == "ERROR"
            and i.beat_id == "b_ssml"
            for i in rep_ssml.issues
        )


# ---------------------------------------------------------------------------
# 6. Broadcast FFmpeg Audio Graph & Aligner Drift / Weighted Fallback / VAD
# ---------------------------------------------------------------------------


def test_audio_master_amix_normalize0_bgm_loop_pass1_skip_and_configurable_tp(
    tmp_path: Path,
) -> None:
    master = FfmpegTwoPassAudioMaster()
    spec = _make_spec(audio_config=AudioConfigSpec(bgm_id="lofi", target_lufs=-14.0))

    # amix normalize=0:dropout_transition=0 + RMS sidechain + -14dB BGM attenuation
    bgm_stages = master.build_master_filtergraph(spec, has_bgm=True)
    bgm_graph = ";".join(bgm_stages)
    assert "amix=inputs=2:duration=first:normalize=0:dropout_transition=0" in bgm_graph
    assert "detection=rms:threshold=0.04:" in bgm_graph
    assert "knee=4:attack=20:release=300:makeup=1" in bgm_graph
    assert "volume=-14dB" in bgm_graph

    # -stream_loop -1 before BGM -i in both Pass 1 and Pass 2
    p1_bgm = master.build_pass1_analysis_args(
        tmp_path / "v.wav", spec, bgm_path=tmp_path / "bgm.wav"
    )
    p2_bgm = master.build_master_ffmpeg_args(
        tmp_path / "v.wav", tmp_path / "out.m4a", spec, bgm_path=tmp_path / "bgm.wav"
    )
    for argv in (p1_bgm, p2_bgm):
        loop_idx = argv.index("-stream_loop")
        assert argv[loop_idx + 1] == "-1"
        assert argv[loop_idx + 2] == "-i"

    # Pass 1 skips aformat=sample_fmts=s32 and aresample=48000 (outputs to -f null -)
    p1_solo = master.build_pass1_analysis_args(tmp_path / "v.wav", spec)
    assert "aformat=sample_fmts=s32" not in " ".join(p1_solo)
    assert "aresample=48000" not in " ".join(p1_solo)
    assert "aformat=sample_fmts=s32" not in " ".join(p1_bgm)
    assert "aresample=48000" not in " ".join(p1_bgm)

    # Configured true_peak_dbtp (default -1.5 fallback when unconfigured)
    master.manifest.config.pop("true_peak_dbtp", None)
    filters_default_tp = ",".join(master.build_master_filtergraph(spec, has_bgm=False))
    assert "TP=-1.5" in filters_default_tp

    spec_tp = _make_spec(extensions={"true_peak_dbtp": -1.5})
    master2 = FfmpegTwoPassAudioMaster()
    assert "TP=-1.5" in ",".join(master2.build_master_filtergraph(spec_tp, has_bgm=False))


def test_aligner_drift_fallback_weighted_fallback_and_faster_whisper_vad_threads(
    tmp_path: Path,
) -> None:
    # Weighted fallback: short particle vs long Persian word, clamped to [120, 650]ms
    weighted = _uniform_fallback_words(f"و سلام آزمایشگاه{ZWNJ}های")
    durs = [w.end_ms - w.start_ms for w in weighted]
    assert durs[0] < durs[1] < durs[2]
    assert all(120 <= d <= 650 for d in durs)

    # ElevenLabsNativeAligner drift check via WAV file & raw_alignment metadata
    aligner = ElevenLabsNativeAligner()
    wav_path = tmp_path / "voice_3s.wav"
    wav_path.write_bytes(_make_wav_bytes(3000))

    # Alignment ends at 900ms vs 3000ms WAV -> 70% drift > 8% tolerance -> drift_fallback!
    chars = list("سلام دنیا")
    drifted_alignment = {
        "characters": chars,
        "character_start_times_seconds": [i * 0.1 for i in range(len(chars))],
        "character_end_times_seconds": [(i + 1) * 0.1 for i in range(len(chars))],
    }
    tl_drift = aligner.align(wav_path, "سلام دنیا", raw_alignment=drifted_alignment)
    assert tl_drift.source_aligner == "elevenlabs_native_ts:drift_fallback"
    assert tl_drift.total_duration_ms == 3000
    assert tl_drift.words[-1].end_ms == 3000
    assert all(entry.get("drift_fallback") is True for entry in tl_drift.token_crosswalk)

    # Within 8% tolerance (2900ms vs 3000ms = 3.3%) -> keeps native alignment!
    ok_wav = tmp_path / "voice_950ms.wav"
    ok_wav.write_bytes(_make_wav_bytes(950))
    tl_ok = aligner.align(ok_wav, "سلام دنیا", raw_alignment=drifted_alignment)
    assert tl_ok.source_aligner == "elevenlabs_native_ts"

    # FasterWhisperStableTsAligner forwards --vad-filter and --cpu-threads from runtime config
    fw = FasterWhisperStableTsAligner()
    cmd = fw.build_subprocess_cmd(
        tmp_path / "a.wav", tmp_path / "t.txt", tmp_path / "o.json", lang="fa"
    )
    assert "--vad-filter" in cmd
    assert "--cpu-threads" in cmd
    assert cmd[cmd.index("--cpu-threads") + 1] == str(fw.build_runtime_config()["cpu_threads"])
