"""Calibrated late-2026 Persian tone presets, pacing estimation, and register consistency checks."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from persiancraft.core.persian import NBSP, ZWNJ, normalize_persian, strip_audio_tags

_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}—–-"

# ParsMap-seeded high-precision colloquial Persian lexical markers.
COLLOQUIAL_STRONG_MARKERS: frozenset[str] = frozenset(
    {
        f"می{ZWNJ}خوام",
        "میخوام",
        f"نمی{ZWNJ}خوام",
        "نمیخوام",
        f"می{ZWNJ}خوای",
        "میخوای",
        f"خونه{ZWNJ}مون",
        "خونمون",
        f"خونه{ZWNJ}تون",
        f"خونه{ZWNJ}شون",
        "واسه",
        "چجوری",
        f"چ{ZWNJ}جوری",
        "آخه",
        "نمیشه",
        f"نمی{ZWNJ}شه",
        "میشه",
        f"می{ZWNJ}شه",
        "اینجوری",
        f"این{ZWNJ}جوری",
        "اونجوری",
        f"اون{ZWNJ}جوری",
        "برام",
        "برات",
        "براش",
        "ازت",
        "ازم",
        "ازش",
        "باهاش",
        "باهام",
        "باهات",
        "چیکار",
        f"چی{ZWNJ}کار",
        f"نمی{ZWNJ}دونم",
        "نمیدونم",
        f"می{ZWNJ}دونم",
        "میدونم",
        f"می{ZWNJ}دونی",
        f"برمی{ZWNJ}گردم",
        f"می{ZWNJ}رم",
        f"می{ZWNJ}گم",
        f"می{ZWNJ}گه",
        f"می{ZWNJ}گن",
        f"می{ZWNJ}تونم",
        f"نمی{ZWNJ}تونم",
        f"می{ZWNJ}تونی",
        f"نمی{ZWNJ}تونی",
        "میاد",
        "نمیاد",
        f"می{ZWNJ}آد",
        "داداش",
        "خفن",
        "باحال",
        "بذار",
        "ولش",
        f"بی{ZWNJ}خیال",
        "اصن",
        "هیچی",
        f"همه{ZWNJ}چی",
        "چیه",
        "کیه",
        "چطوره",
        "کجاست",
        "بهم",
        "بهت",
        "بهش",
        "اینا",
        "اونا",
        "باشه",
        "اگه",
        "مگه",
        "اومد",
    }
)

COLLOQUIAL_MILD_MARKERS: frozenset[str] = frozenset(
    {
        "دیگه",
        "ببین",
        "یه",
        "توی",
        "اون",
        "خونه",
        "خونهٔ",
        "رفیق",
        "بریم",
        "بشین",
        "پاشو",
        "کلی",
        "همش",
    }
)

COLLOQUIAL_MARKERS: frozenset[str] = COLLOQUIAL_STRONG_MARKERS | COLLOQUIAL_MILD_MARKERS

# High-precision formal / bookish Persian lexical markers.
FORMAL_STRONG_MARKERS: frozenset[str] = frozenset(
    {
        f"می{ZWNJ}خواهم",
        f"می{ZWNJ}خواهد",
        f"می{ZWNJ}خواهند",
        "چگونه",
        "زیرا",
        f"می{ZWNJ}باشد",
        f"می{ZWNJ}باشند",
        "آنها",
        f"آن{ZWNJ}ها",
        f"نمی{ZWNJ}تواند",
        f"نمی{ZWNJ}توانند",
        f"می{ZWNJ}تواند",
        f"می{ZWNJ}توانند",
        "همچنان",
        "بنابراین",
        "لذا",
        "چنانچه",
        "ایشان",
        "آنان",
        "خویش",
        f"می{ZWNJ}گردد",
        "گردید",
        "نمود",
        f"می{ZWNJ}نماید",
        "بایستی",
        f"می{ZWNJ}بایست",
        "بدین",
        "معذلک",
        "چنانکه",
        "نخست",
        "سپس",
        "اکنون",
    }
)

FORMAL_MILD_MARKERS: frozenset[str] = frozenset(
    {
        "برای",
        "است",
        "بسیار",
        "همچنین",
        "افزود",
        "مطابق",
        "موجب",
    }
)

FORMAL_MARKERS: frozenset[str] = FORMAL_STRONG_MARKERS | FORMAL_MILD_MARKERS

# Formal/technical nouns ending in مون/تون/شون excluded from colloquial enclitic matching.
_NON_COLLOQUIAL_ENCLITIC_WORDS: frozenset[str] = frozenset(
    {
        "آزمون",
        "پیرامون",
        "مضمون",
        "میمون",
        "سالمون",
        "ستون",
        "زیتون",
        "خاتون",
        "کارتون",
        "مفتون",
        "پشتون",
        "بتون",
        "متون",
        "افلاطون",
        "پروتون",
        "فوتون",
        "الکترون",
        "نوترون",
        "پایتون",
        "آمازون",
        "قانون",
        "ممنون",
        "سیلیکون",
        "ارگون",
        "کربن",
        "گازون",
        "افسون",
        "نیوتون",
        "دالتون",
        "استون",
        "بوستون",
        "هیوستون",
        "هورمون",
        "هامون",
        "پلاسمون",
        "اکسیتون",
        "مگنتون",
    }
)

# Colloquial possessive/enclitic suffixes (ZWNJ heh forms & consonant-final کارمون/دوستتون/حرفشون).
_COLLOQUIAL_ENCLITIC_RE = re.compile(
    rf"(?:[\u0621-\u06cc]+ه{ZWNJ}(?:مون|تون|شون|ست)|[\u0621-\u06cc]{{2,}}{ZWNJ}?(?:مون|تون|شون))$"
)

# Standalone sentence-ending period: exclude ellipses (../...) and decimal points
# surrounded by digits on both sides (e.g. 3.14), while counting periods after numbers
# at sentence end (e.g. "سال ۱۴۰۵.").
_SINGLE_PERIOD_RE = re.compile(r"(?<!\.)(?:(?<=\d)\.(?!\d)|(?<!\d)\.)(?!\.)")
_ASCII_COMMA_RE = re.compile(r"(?:(?<=\d),(?!\d)|(?<!\d),)")
_STANDALONE_COLON_RE = re.compile(r"(?:(?<=\d):(?!\d)|(?<!\d):)")


class PersianTonePreset(BaseModel):
    """Calibrated Persian voice/caption tone preset (late-2026 Shorts benchmarks)."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1, max_length=64)
    name_fa: str
    name_en: str
    register: Literal["colloquial", "formal"]
    is_hybrid_register: bool = False
    wpm_min: int = Field(ge=60, le=300)
    wpm_max: int = Field(ge=60, le=300)
    target_wpm: float = Field(ge=60.0, le=300.0)
    max_cps: float = Field(ge=8.0, le=30.0)
    stability: float = Field(ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.78, ge=0.0, le=1.0)
    post_atempo: float = Field(default=1.0, ge=0.85, le=1.25)
    model_id: str
    punctuation_pause_ms: dict[str, int] = Field(default_factory=dict)
    recommended_audio_tags: tuple[str, ...] = ()
    description: str = ""

    @model_validator(mode="after")
    def _validate_wpm_bounds(self) -> PersianTonePreset:
        if not (self.wpm_min <= self.target_wpm <= self.wpm_max):
            raise ValueError(
                f"target_wpm={self.target_wpm} must lie within [{self.wpm_min}, {self.wpm_max}]"
            )
        required_punct = ("،", "—", "...", ".", "؟", "!")
        missing = [p for p in required_punct if p not in self.punctuation_pause_ms]
        if missing:
            raise ValueError(f"Missing punctuation_pause_ms entries: {missing}")
        return self


PERSIAN_TONE_PRESETS: dict[str, PersianTonePreset] = {
    "conversational_tehrani": PersianTonePreset(
        id="conversational_tehrani",
        name_fa="محاوره‌ای تهرانی",
        name_en="Conversational Tehrani",
        register="colloquial",
        is_hybrid_register=False,
        wpm_min=145,
        wpm_max=165,
        target_wpm=155.0,
        max_cps=17.0,
        stability=0.45,
        similarity_boost=0.78,
        post_atempo=1.02,
        model_id="eleven_v4_turbo",
        punctuation_pause_ms={
            "،": 180,
            "—": 280,
            "...": 380,
            ".": 320,
            "؟": 340,
            "!": 300,
        },
        recommended_audio_tags=("[warm]", "[conversational]", "[chuckles]"),
        description=(
            "Natural everyday Tehrani conversational cadence for story and lifestyle Shorts."
        ),
    ),
    "fast_viral_explainer": PersianTonePreset(
        id="fast_viral_explainer",
        name_fa="توضیحی سریع وایرال",
        name_en="Fast Viral Explainer",
        register="colloquial",
        is_hybrid_register=False,
        wpm_min=175,
        wpm_max=205,
        target_wpm=190.0,
        max_cps=17.0,
        stability=0.40,
        similarity_boost=0.76,
        post_atempo=1.08,
        model_id="eleven_v4_turbo",
        punctuation_pause_ms={
            "،": 120,
            "—": 200,
            "...": 260,
            ".": 220,
            "؟": 240,
            "!": 210,
        },
        recommended_audio_tags=("[excited]", "[energetic]", "[fast]"),
        description="High-retention punchy colloquial pacing tuned for fast Persian Shorts.",
    ),
    "suspense_dramatic": PersianTonePreset(
        id="suspense_dramatic",
        name_fa="معمایی و دراماتیک",
        name_en="Suspense Dramatic",
        register="formal",
        is_hybrid_register=True,
        wpm_min=115,
        wpm_max=135,
        target_wpm=125.0,
        max_cps=15.0,
        stability=0.35,
        similarity_boost=0.80,
        post_atempo=0.96,
        model_id="eleven_v4",
        punctuation_pause_ms={
            "،": 260,
            "—": 450,
            "...": 620,
            ".": 480,
            "؟": 500,
            "!": 420,
        },
        recommended_audio_tags=("[whispers]", "[tense]", "[dramatic pause]"),
        description="Formal/hybrid slow dramatic delivery with deep suspense pauses.",
    ),
    "sarcastic_genz": PersianTonePreset(
        id="sarcastic_genz",
        name_fa="طعنه‌آمیز نسل زد",
        name_en="Sarcastic Gen-Z",
        register="colloquial",
        is_hybrid_register=False,
        wpm_min=150,
        wpm_max=185,
        target_wpm=168.0,
        max_cps=17.0,
        stability=0.38,
        similarity_boost=0.75,
        post_atempo=1.04,
        model_id="eleven_v4",
        punctuation_pause_ms={
            "،": 150,
            "—": 320,
            "...": 440,
            ".": 280,
            "؟": 320,
            "!": 260,
        },
        recommended_audio_tags=("[sarcastic]", "[dry laugh]", "[deadpan]"),
        description="Expressive colloquial Gen-Z commentary with comic timing on dashes/ellipses.",
    ),
    "newsreader_doc": PersianTonePreset(
        id="newsreader_doc",
        name_fa="خبری و مستند",
        name_en="Newsreader & Documentary",
        register="formal",
        is_hybrid_register=False,
        wpm_min=135,
        wpm_max=155,
        target_wpm=145.0,
        max_cps=16.0,
        stability=0.65,
        similarity_boost=0.82,
        post_atempo=1.00,
        model_id="eleven_v4_turbo",
        punctuation_pause_ms={
            "،": 200,
            "—": 320,
            "...": 420,
            ".": 380,
            "؟": 360,
            "!": 320,
        },
        recommended_audio_tags=("[calm]", "[authoritative]", "[clear]"),
        description="Measured, high-stability formal broadcast & documentary narration.",
    ),
}


def get_tone_preset(tone_id: str) -> PersianTonePreset:
    """Return a calibrated PersianTonePreset by ID, raising KeyError if unknown."""
    key = tone_id.strip().lower()
    if key not in PERSIAN_TONE_PRESETS:
        valid = ", ".join(sorted(PERSIAN_TONE_PRESETS))
        raise KeyError(f"Unknown Persian tone preset {tone_id!r}. Valid presets: {valid}")
    return PERSIAN_TONE_PRESETS[key]


def list_tone_presets() -> list[PersianTonePreset]:
    """Return all calibrated Persian tone presets in deterministic registration order."""
    return list(PERSIAN_TONE_PRESETS.values())


def _count_punctuation_pause_ms(cleaned_text: str, pause_map: dict[str, int]) -> int:
    """Compute total pause milliseconds contributed by Persian/Latin punctuation."""
    total_ms = 0

    # Ellipses first (both ASCII '...' and Unicode '…'), so they don't double-count as '.'
    ellipsis_count = len(re.findall(r"\.\.\.|…", cleaned_text))
    total_ms += ellipsis_count * pause_map.get("...", 0)

    # Em-dash (—) and en-dash (–)
    dash_count = cleaned_text.count("—") + cleaned_text.count("–")
    total_ms += dash_count * pause_map.get("—", 0)

    # Persian comma (،) and ASCII comma (,) excluding numeric thousands separators
    comma_pause = pause_map.get("،", 0)
    comma_count = cleaned_text.count("،") + len(_ASCII_COMMA_RE.findall(cleaned_text))
    total_ms += comma_count * comma_pause

    # Semicolon (؛) and clause colon (:) at 1.2x comma pause (excluding time like 14:30)
    semi_colon_count = cleaned_text.count("؛") + len(_STANDALONE_COLON_RE.findall(cleaned_text))
    total_ms += int(round(semi_colon_count * comma_pause * 1.2))

    # Standalone periods (excluding ellipses and numeric decimals)
    period_count = len(_SINGLE_PERIOD_RE.findall(cleaned_text))
    total_ms += period_count * pause_map.get(".", 0)

    # Question marks (Persian ؟ and ASCII ?)
    question_count = cleaned_text.count("؟") + cleaned_text.count("?")
    total_ms += question_count * pause_map.get("؟", 0)

    # Exclamation marks
    excl_count = cleaned_text.count("!")
    total_ms += excl_count * pause_map.get("!", 0)

    return total_ms


def estimate_tone_duration_ms(text: str, tone_id: str = "conversational_tehrani") -> int:
    """Estimate spoken Persian duration (ms) using a tone preset's WPM and punctuation pauses."""
    preset = get_tone_preset(tone_id)
    cleaned, _ = strip_audio_tags(text)
    normalized = normalize_persian(cleaned).replace(NBSP, " ")
    words = [tok for tok in re.split(r"\s+", normalized) if tok.strip(_EDGE_PUNCT)]
    if not words:
        return 0

    speech_ms = (len(words) / preset.target_wpm) * 60_000.0
    pause_ms = _count_punctuation_pause_ms(normalized, preset.punctuation_pause_ms)
    return int(round(speech_ms + pause_ms))


def extract_register_markers(text: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract deduplicated (colloquial_strong, colloquial_mild, formal_strong, formal_mild)."""
    cleaned, _ = strip_audio_tags(text)
    normalized = normalize_persian(cleaned).replace(NBSP, " ")
    raw_tokens = [tok.strip(_EDGE_PUNCT) for tok in re.split(r"\s+", normalized)]

    colloquial_strong: list[str] = []
    colloquial_mild: list[str] = []
    formal_strong: list[str] = []
    formal_mild: list[str] = []

    for tok in raw_tokens:
        if not tok:
            continue
        if tok in COLLOQUIAL_STRONG_MARKERS or (
            tok not in _NON_COLLOQUIAL_ENCLITIC_WORDS and _COLLOQUIAL_ENCLITIC_RE.match(tok)
        ):
            if tok not in colloquial_strong:
                colloquial_strong.append(tok)
        elif tok in COLLOQUIAL_MILD_MARKERS:
            if tok not in colloquial_mild:
                colloquial_mild.append(tok)
        elif tok in FORMAL_STRONG_MARKERS:
            if tok not in formal_strong:
                formal_strong.append(tok)
        elif tok in FORMAL_MILD_MARKERS and tok not in formal_mild:
            formal_mild.append(tok)

    return colloquial_strong, colloquial_mild, formal_strong, formal_mild


def check_tone_register_consistency(text: str, tone_id: str) -> dict[str, Any]:
    """Detect formal-vs-colloquial register mismatches against a tone preset with evidence."""
    preset = get_tone_preset(tone_id)
    c_strong, c_mild, f_strong, f_mild = extract_register_markers(text)

    colloquial_tokens = c_strong + c_mild
    formal_tokens = f_strong + f_mild
    c_weight = len(c_strong) * 2 + len(c_mild)
    f_weight = len(f_strong) * 2 + len(f_mild)

    if c_weight > f_weight:
        detected_register = "colloquial"
    elif f_weight > c_weight:
        detected_register = "formal"
    else:
        detected_register = "neutral"

    consistent = True
    mismatch_severity: Literal["none", "mild", "clear"] = "none"
    evidence_tokens: list[str] = []
    reason = f"Text register aligns with '{preset.id}' ({preset.register})."

    if preset.register == "colloquial":
        if formal_tokens and f_weight > c_weight:
            if f_strong or len(formal_tokens) >= 2:
                consistent = False
                mismatch_severity = "clear"
                evidence_tokens = formal_tokens
                reason = (
                    f"Tone '{preset.id}' expects colloquial Persian, but formal markers "
                    f"dominate: {', '.join(formal_tokens)}."
                )
            else:
                mismatch_severity = "mild"
                evidence_tokens = formal_tokens
                reason = (
                    f"Single mild formal marker ({', '.join(formal_tokens)}) in colloquial tone "
                    f"'{preset.id}'."
                )
    else:  # formal (including suspense_dramatic formal/hybrid)
        if colloquial_tokens and c_weight > f_weight:
            if c_strong or (not preset.is_hybrid_register and len(colloquial_tokens) >= 1) or (
                preset.is_hybrid_register and len(colloquial_tokens) >= 2
            ):
                consistent = False
                mismatch_severity = "clear"
                evidence_tokens = colloquial_tokens
                reason = (
                    f"Tone '{preset.id}' expects formal Persian, but colloquial markers "
                    f"dominate: {', '.join(colloquial_tokens)}."
                )
            else:
                mismatch_severity = "mild"
                evidence_tokens = colloquial_tokens
                reason = (
                    f"Single mild colloquial marker ({', '.join(colloquial_tokens)}) in hybrid "
                    f"formal tone '{preset.id}'."
                )

    return {
        "tone_id": preset.id,
        "expected_register": preset.register,
        "detected_register": detected_register,
        "consistent": consistent,
        "mismatch_severity": mismatch_severity,
        "colloquial_tokens": colloquial_tokens,
        "formal_tokens": formal_tokens,
        "evidence_tokens": evidence_tokens,
        "reason": reason,
    }
