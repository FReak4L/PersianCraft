"""Tests for zero-install Persian NLP adapters (Shekar, G2P-Tiny, ParsiNorm, Pipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from persiancraft.core.persian import ZWNJ
from persiancraft.providers.persian_nlp import (
    HOMORICH_HOMOGRAPHS,
    ParsiNormTtsVerbalizer,
    PersianG2pTinyAdapter,
    PersianTextPipeline,
    ShekarNormalizerAdapter,
    create_onnx_session_options,
)
from persiancraft.providers.persian_nlp.adapters import KASRA


class _FakeSessionOptions:
    def __init__(self) -> None:
        self.enable_cpu_mem_arena: bool = True
        self.intra_op_num_threads: int = 4
        self.inter_op_num_threads: int = 4


class _FakeInferenceSession:
    def __init__(
        self,
        model_path: str,
        *,
        sess_options: Any = None,
        providers: list[str] | None = None,
    ) -> None:
        self.model_path = model_path
        self.sess_options = sess_options
        self.providers = providers


class _FakeOrtModule:
    SessionOptions = _FakeSessionOptions
    InferenceSession = _FakeInferenceSession


def test_shekar_normalizer_preserves_colloquial_half_spaces_and_normalizes_arabic() -> None:
    adapter = ShekarNormalizerAdapter(use_shekar=False)
    assert adapter.backend == "pure_python"

    raw = (
        f"  برمي{ZWNJ}گردم   به   خونه{ZWNJ}مون   چون   مي{ZWNJ}خوام   "
        f"کتاب{ZWNJ}ها   رو   ببينم   ولي   نمي{ZWNJ}دونم   مي{ZWNJ}شه   "
        f"خونهٔ   جديد   رو   بگيريم   یا   نه   123  "
    )
    norm = adapter.normalize(raw)
    for protected in (
        f"برمی{ZWNJ}گردم",
        f"خونه{ZWNJ}مون",
        f"می{ZWNJ}خوام",
        f"نمی{ZWNJ}دونم",
        f"می{ZWNJ}شه",
        "خونهٔ",
        f"کتاب{ZWNJ}ها",
    ):
        assert protected in norm

    assert "\u064a" not in norm
    assert "\u0643" not in norm
    assert "  " not in norm
    assert "123" in norm

    norm_fa_digits = adapter.normalize("سال 1405 و عدد ٤٥", convert_digits_to_persian=True)
    assert "۱۴۰۵" in norm_fa_digits
    assert "۴۵" in norm_fa_digits


def test_shekar_classify_informality_parsmap_patterns() -> None:
    adapter = ShekarNormalizerAdapter()

    colloq = adapter.classify_informality(
        f"ببین دیگه آخه واسه چجوری کارا می{ZWNJ}خوام برم خونه{ZWNJ}مون، نمیشه باهاش چیکار کنم"
    )
    assert colloq["is_informal"] is True
    assert colloq["score"] > 0.8
    assert colloq["backend"] in {"pure_python", "shekar"}
    for expected_marker in ("ببین", "دیگه", "آخه", "واسه", "چجوری", f"می{ZWNJ}خوام", "نمیشه"):
        assert expected_marker in colloq["colloquial_markers"]
    assert colloq["formal_markers"] == []

    formal = adapter.classify_informality(
        f"می{ZWNJ}خواهم برای شما توضیح دهم چگونه این سامانه عمل می{ZWNJ}کند "
        f"زیرا بسیار مهم می{ZWNJ}باشد و همچنان نمی{ZWNJ}تواند متوقف شود"
    )
    assert formal["is_informal"] is False
    assert formal["score"] < 0.2
    for expected_marker in (f"می{ZWNJ}خواهم", "برای", "چگونه", "زیرا", f"می{ZWNJ}باشد", "همچنان"):
        assert expected_marker in formal["formal_markers"]

    neutral = adapter.classify_informality("تهران پایتخت ایران")
    assert neutral["is_informal"] is False
    assert neutral["score"] == 0.5


def test_shekar_find_protected_line_spans_compound_verbs_and_ezafe() -> None:
    adapter = ShekarNormalizerAdapter()
    text = f"این سیستم کار را سریع انجام می{ZWNJ}دهد و کتابِ جدید در خونهٔ ما شروع کرد"
    spans = adapter.find_protected_line_spans(text)

    kinds = {(s["kind"], tuple(s["tokens"])) for s in spans}
    assert ("compound_verb", ("انجام", f"می{ZWNJ}دهد")) in kinds
    assert ("compound_verb", ("شروع", "کرد")) in kinds
    assert ("ezafe", ("کتابِ", "جدید")) in kinds
    assert ("ezafe", ("خونهٔ", "ما")) in kinds


def test_persian_g2p_homorich_detection_kasra_and_ezafe() -> None:
    expected_homographs = {
        "مرد",
        "گل",
        "شیر",
        "کشت",
        "برد",
        "دور",
        "مهر",
        "سر",
        "بر",
        "کمر",
        "شکر",
        "تیر",
        "سیر",
        "در",
        "پر",
    }
    assert expected_homographs <= set(HOMORICH_HOMOGRAPHS.keys())

    g2p = PersianG2pTinyAdapter()
    assert g2p.backend == "pure_python"

    # Bare homographs are flagged with diacritized + IPA candidates.
    bare_hits = g2p.detect_ambiguous_homographs("این مرد یک گل و شکر در دست دارد")
    hit_tokens = {h["normalized"] for h in bare_hits}
    assert {"مرد", "گل", "شکر", "در"} <= hit_tokens
    for hit in bare_hits:
        assert len(hit["candidates"]) >= 2
        assert all("diacritized" in c and "ipa" in c for c in hit["candidates"])

    # Diacritized or inline /IPA/ homographs are NOT flagged as ambiguous.
    clean_hits = g2p.detect_ambiguous_homographs("این مَرد یک گُل و شِکَر و شیر /ʃiːr/ دارد")
    assert clean_hits == []

    # Explicit kasra preservation verification (100% intact vs dropped).
    kasra_text = f"کتاب{KASRA} خوبِ شهر{KASRA} تهران"
    preserved = g2p.preserve_explicit_kasra(kasra_text)
    assert preserved["preserved"] is True
    assert preserved["preservation_ratio"] == 1.0
    assert preserved["input_kasra_count"] == 3
    assert preserved["output_kasra_count"] == 3
    assert KASRA in preserved["text"]

    dropped = g2p.preserve_explicit_kasra(kasra_text, processed_text="کتاب خوب شهر تهران")
    assert dropped["preserved"] is False
    assert dropped["preservation_ratio"] == 0.0

    # Ezafe candidate prediction.
    ezafe = g2p.predict_ezafe_candidates(f"کتاب{KASRA} علمی و سرعت سیستم عالی")
    assert any(c["token"] == f"کتاب{KASRA}" and c["explicit"] is True for c in ezafe)
    assert any(
        c["token"] == "سرعت" and c["explicit"] is False and c["suggested_form"] == f"سرعت{KASRA}"
        for c in ezafe
    )


def test_persian_g2p_onnx_enforces_disable_cpu_mem_arena(tmp_path: Path) -> None:
    opts = create_onnx_session_options(_FakeOrtModule)
    assert opts.enable_cpu_mem_arena is False
    assert opts.enable_mem_pattern is False

    enc_model = tmp_path / "g2p_encoder.onnx"
    dec_model = tmp_path / "g2p_decoder.onnx"
    enc_model.write_bytes(b"fake-enc-onnx")
    dec_model.write_bytes(b"fake-dec-onnx")
    adapter = PersianG2pTinyAdapter(model_path=tmp_path, ort_module=_FakeOrtModule)
    assert adapter.backend == "onnx_2graph"
    assert adapter.encoder_session is not None
    assert adapter.decoder_session is not None
    assert adapter.session_options.enable_cpu_mem_arena is False
    assert adapter.encoder_session.sess_options.enable_cpu_mem_arena is False
    assert adapter.decoder_session.sess_options.enable_cpu_mem_arena is False


def test_parsinorm_verbalizer_formats_all_entities_and_preserves_zwnj_and_tags() -> None:
    verb = ParsiNormTtsVerbalizer()

    # Jalali date (ASCII & Persian digits)
    d_ascii = verb.verbalize("تاریخ 1405/09/21 اعلام شد")
    d_fa = verb.verbalize("تاریخ ۱۴۰۵/۰۹/۲۱ اعلام شد")
    assert d_ascii == d_fa
    assert "بیست و یکم آذر هزار و چهارصد و پنج" in d_ascii

    # Time (ASCII & Persian digits, avoids duplicating 'ساعت')
    t_ascii = verb.verbalize("جلسه 14:30 شروع می‌شود")
    t_fa = verb.verbalize("جلسه ساعت ۱۴:۳۰ شروع می‌شود")
    assert "ساعت چهارده و سی دقیقه" in t_ascii
    assert "ساعت ساعت" not in t_fa
    assert "ساعت چهارده و سی دقیقه" in t_fa

    # Currencies
    assert "پنجاه دلار" in verb.verbalize("قیمت $50 است")
    assert "پنجاه دلار" in verb.verbalize("قیمت 50$ است")
    assert "بیست یورو" in verb.verbalize("هزینه €20 است")
    assert "پنجاه دلار" in verb.verbalize("هزینه ۵۰ دلار است")
    assert "دویست تومان" in verb.verbalize("قیمت ۲۰۰ تومان است")

    # Percentages
    assert "چهل و پنج درصد" in verb.verbalize("رشد 45% داشتیم")
    assert "چهل و پنج درصد" in verb.verbalize("رشد ۴۵٪ داشتیم")

    # Temperatures
    assert f"منفی پنج درجه سانتی{ZWNJ}گراد" in verb.verbalize("دما -5°C بود")
    assert f"سی و هفت درجه سانتی{ZWNJ}گراد" in verb.verbalize("دما 37°C است")

    # Abbreviations, audio tags & ZWNJ preservation
    src = f"[excited] مدل AI با API سریع و برمی{ZWNJ}گردم به خونه{ZWNJ}مون /mærd/"
    out = verb.verbalize(src)
    assert "[excited]" in out
    assert "/mærd/" in out
    assert "ای آی" in out
    assert "ای پی آی" in out
    assert f"برمی{ZWNJ}گردم" in out
    assert f"خونه{ZWNJ}مون" in out
    assert out.count(ZWNJ) >= src.count(ZWNJ)


def test_persian_text_pipeline_never_mutates_display_with_verbalizer() -> None:
    pipeline = PersianTextPipeline()
    raw_display = f"در تاریخ 1405/09/21 قیمت $50 و رشد 45% بود، می{ZWNJ}خوام برمی{ZWNJ}گردم"
    display_out, tts_out, report = pipeline.prepare(
        raw_display,
        tone_id="fast_viral_explainer",
    )

    # Display track keeps compact numerals/symbols; ONLY tts_text is verbalized.
    assert "1405/09/21" in display_out
    assert "$50" in display_out
    assert "45%" in display_out
    assert f"می{ZWNJ}خوام" in display_out
    assert f"برمی{ZWNJ}گردم" in display_out

    assert "بیست و یکم آذر هزار و چهارصد و پنج" in tts_out
    assert "پنجاه دلار" in tts_out
    assert "چهل و پنج درصد" in tts_out
    assert f"می{ZWNJ}خوام" in tts_out
    assert f"برمی{ZWNJ}گردم" in tts_out

    assert report["tone_id"] == "fast_viral_explainer"
    assert report["zwnj_preserved"] is True
    assert report["display_mutated_by_verbalizer"] is False
    assert report["kasra_preservation"]["preserved"] is True
    assert report["estimated_duration_ms"] > 0


def test_shekar_normalizer_convert_digits_preserves_protected_colloquial_words() -> None:
    normalizer = ShekarNormalizerAdapter(use_shekar=False)
    sample = f"می{ZWNJ}خوام 123 برمی{ZWNJ}گردم خونه{ZWNJ}مون 456"
    normalized = normalizer.normalize(sample, convert_digits_to_persian=True)
    assert f"می{ZWNJ}خوام" in normalized
    assert f"برمی{ZWNJ}گردم" in normalized
    assert f"خونه{ZWNJ}مون" in normalized
    assert "۱۲۳" in normalized
    assert "۴۵۶" in normalized
    assert "\ue100" not in normalized
    assert "\ue102" not in normalized


def test_persian_text_pipeline_prepare_normalizes_once_on_default_path() -> None:
    class _CountingNormalizer(ShekarNormalizerAdapter):
        def __init__(self) -> None:
            super().__init__(use_shekar=False)
            self.normalize_calls = 0

        def normalize(self, text: str, *, convert_digits_to_persian: bool = False) -> str:
            self.normalize_calls += 1
            return super().normalize(text, convert_digits_to_persian=convert_digits_to_persian)

    counting = _CountingNormalizer()
    pipeline = PersianTextPipeline(normalizer=counting, g2p=PersianG2pTinyAdapter(use_onnx=False))
    disp, tts, report = pipeline.prepare(
        f"در تاریخ 1405/09/21 قیمت $50 بود و می{ZWNJ}خوام برمی{ZWNJ}گردم"
    )
    assert counting.normalize_calls == 1
    assert "$50" in disp
    assert "پنجاه دلار" in tts
    assert report["zwnj_preserved"] is True


def test_pr46_persian_title_after_latin_unicode_icase_and_ezafe_tag_boundary() -> None:
    from persiancraft.providers.persian_nlp import compute_persian_wer

    verbalizer = ParsiNormTtsVerbalizer()
    pipeline = PersianTextPipeline(g2p=PersianG2pTinyAdapter(use_onnx=False))

    # #44: Persian title "د." expands AFTER Latin abbreviations ("د. AI" -> "دکتر ای آی")
    assert verbalizer.verbalize("د. AI") == "دکتر ای آی"
    assert verbalizer.verbalize("د. علی") == "دکتر علی"
    wer_title = compute_persian_wer("د. AI", "دکتر ای آی")
    assert wer_title["wer_normalized"] == 0.0

    # #45: Unicode case-insensitive matches (e.g. Turkish dotless ı in ıPhone, long s in ſhorts)
    #      resolve cleanly via matched alternative instead of raising KeyError.
    assert verbalizer.verbalize("iPhone") == "آیفون"
    assert verbalizer.verbalize("ıPhone") == "آیفون"
    assert verbalizer.verbalize("ſhorts") == "شورتس"
    assert verbalizer.verbalize("Saaſ") == "سَس"
    _, tts_u, _ = pipeline.prepare("نقد ıPhone جدید")
    assert "آیفون" in tts_u
    wer_u = compute_persian_wer("ıPhone", "آیفون")
    assert wer_u["wer_normalized"] == 0.0

    # #46: Tag stripping before ezafe analysis normalizes newly adjacent space + ZWNJ
    _, _, rep_tag = pipeline.prepare(f"کتاب [warm]{ZWNJ}خوب")
    assert rep_tag["ezafe_candidates"] == []
    g2p = PersianG2pTinyAdapter(use_onnx=False)
    assert g2p.predict_ezafe_candidates(f"کتاب [warm]{ZWNJ}خوب", pre_normalized=True) == []
