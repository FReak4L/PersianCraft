"""Calibrated late-2026 Persian tone presets, pacing estimation, and register consistency checks."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from persiancraft.core.domain import AudioConfigSpec
from persiancraft.core.persian import (
    _COMBINED_TAG_RE,
    FORWARD_PARTICLES,
    NBSP,
    ZWNJ,
    normalize_persian,
    strip_audio_tags,
    visible_persian_len,
)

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
        "کجاس",
        "کجائه",
        "بهم",
        "بهت",
        "بهش",
        "اینا",
        "اونا",
        "اینو",
        "اونو",
        "باشه",
        "بشه",
        "نشه",
        "بگم",
        "بگه",
        "بگن",
        "داره",
        "دارن",
        f"می{ZWNJ}ره",
        "میره",
        f"می{ZWNJ}ده",
        "میده",
        f"می{ZWNJ}کنه",
        "میکنه",
        f"نمی{ZWNJ}کنه",
        "نمیکنه",
        f"می{ZWNJ}تونه",
        "میتونه",
        f"نمی{ZWNJ}تونه",
        "نمیتونه",
        f"می{ZWNJ}خواد",
        "میخواد",
        f"می{ZWNJ}خوان",
        "میخوان",
        f"می{ZWNJ}دونه",
        "میدونه",
        "بیاد",
        "نیاد",
        "راستش",
        "همینطوری",
        f"همین{ZWNJ}طوری",
        "یهو",
        f"واسه{ZWNJ}ی",
        "واسهٔ",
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
        f"می{ZWNJ}شود",
        f"نمی{ZWNJ}شود",
        f"می{ZWNJ}کند",
        f"نمی{ZWNJ}کند",
        f"می{ZWNJ}کنند",
        f"می{ZWNJ}دهد",
        f"می{ZWNJ}رود",
        f"می{ZWNJ}گوید",
        f"می{ZWNJ}گویند",
        f"می{ZWNJ}داند",
        "دارد",
        "دارند",
        "نشود",
        "نکند",
        "نیز",
        "همچون",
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

# Wh-in-situ Persian interrogatives (falling L% boundary vs rising H% polar Yes/No +75ms).
_PERSIAN_WH_WORDS: frozenset[str] = frozenset(
    {
        "چرا",
        "چطور",
        "چجوری",
        f"چ{ZWNJ}جوری",
        "چگونه",
        "چی",
        "چه",
        "کی",
        "کجا",
        "کدام",
        "کدوم",
        "چند",
        "چقدر",
    }
)

# Clause connectors eligible for safe mid-span prosodic breaks when unpunctuated spans > 12 words.
_PROSODY_CLAUSE_CONNECTORS: frozenset[str] = frozenset(
    {"ولی", "اما", "چون", "که", "پس", "یعنی", "اگه", "اگر", "بعدش", "بنابراین"}
)

# Compact compound-verb preverb & light-verb sets for illicit comma stripping (no circular import).
_PROSODY_COMPOUND_PREVERBS: frozenset[str] = frozenset(
    {
        "انجام", "شروع", "پیدا", "کار", "استفاده", "توجه", "حرکت", "تغییر", "تولید",
        "ارسال", "دریافت", "اجرا", "ایجاد", "تلاش", "فکر", "صحبت", "حرف", "گوش", "نگاه",
        "کمک", "تایید", "ثبت", "حذف", "انتخاب", "بررسی", "مقایسه", "تجربه", "یاد", "باز",
        "بسته", "تموم", "تمام", "درست", "خراب", "روشن", "خاموش", "بلند", "سفر", "تعمیر",
        "طراحی", "پخش", "ضبط", "کلیک", "لایک", "دوست", "سعی", "تصمیم", "قول", "خبر",
        "نشان", "نشون", "ادامه", "توقف",
    }
)
_PROSODY_LIGHT_VERBS_BASE: frozenset[str] = frozenset(
    {
        "کردن", "کرد", "کردم", "کردی", "کردند", "کن", "کنم", "کنی", "کند", "کنه", "کنیم",
        "کنید", "کنند", f"می{ZWNJ}کنم", f"می{ZWNJ}کنی", f"می{ZWNJ}کند", f"می{ZWNJ}کنه",
        f"می{ZWNJ}کنیم", f"می{ZWNJ}کنند", f"نمی{ZWNJ}کنم", f"نمی{ZWNJ}کند", f"نمی{ZWNJ}کنه",
        "شدن", "شد", "شدم", "شدی", "شدند", "شود", "شه", f"می{ZWNJ}شود", f"می{ZWNJ}شه",
        f"نمی{ZWNJ}شود", f"نمی{ZWNJ}شه", "دادن", "داد", "دادم", "دادی", "دادند", "دهد",
        "ده", f"می{ZWNJ}دهد", f"می{ZWNJ}ده", f"نمی{ZWNJ}دهد", "زدن", "زد", "زدم", "زدند",
        f"می{ZWNJ}زند", f"می{ZWNJ}زنه", "گرفتن", "گرفت", "گرفتم", f"می{ZWNJ}گیرد",
        f"می{ZWNJ}گیره", "داشتن", "داشت", "دارد", "داره", "دارم", "داریم", "ندارد",
        "نداره", "یافتن", "یافت", "بردن", "برد", "آوردن", "آورد", "کشیدن", "کشید",
        "خوردن", "خورد", "ساختن", "ساخت",
    }
)
_PROSODY_LIGHT_VERBS: frozenset[str] = _PROSODY_LIGHT_VERBS_BASE | frozenset(
    v.replace(ZWNJ, "") for v in _PROSODY_LIGHT_VERBS_BASE if ZWNJ in v
)

# Standalone sentence-ending period: exclude ellipses (../...) and decimal points
# surrounded by digits on both sides (e.g. 3.14), while counting periods after numbers
# at sentence end (e.g. "سال ۱۴۰۵.").
_SINGLE_PERIOD_RE = re.compile(r"(?<!\.)(?:(?<=\d)\.(?!\d)|(?<!\d)\.)(?!\.)")
_ASCII_COMMA_RE = re.compile(r"(?:(?<=\d),(?!\d)|(?<!\d),)")
_STANDALONE_COLON_RE = re.compile(r"(?:(?<=\d):(?!\d)|(?<!\d):)")
_CLAUSE_BREAK_RE = re.compile(r"(?:\.\.\.|…|[؟?!؛\n—]|(?<!\d)\.|(?<=\d)\.(?!\d))")
_SPAN_BREAK_CHARS = ("،", ",", "؛", "—", "–", ".", "؟", "?", "!", ":", "…")


class PersianTonePreset(BaseModel):
    """Calibrated Persian voice/caption tone preset (late-2026 Shorts benchmarks)."""

    model_config = ConfigDict(
        frozen=True,
        populate_by_name=True,
    )

    id: str = Field(min_length=1, max_length=64)
    name_fa: str
    name_en: str
    tone_register: Literal["colloquial", "formal"] = Field(
        alias="register",
        serialization_alias="register",
    )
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

    @property
    def register(self) -> Literal["colloquial", "formal"]:
        """Return linguistic register without shadowing BaseModel's ABCMeta.register."""
        return self.tone_register

    def model_dump(
        self,
        *,
        by_alias: bool | None = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Serialize with ``register`` alias by default across Pydantic 2.9+ versions."""
        return super().model_dump(
            by_alias=True if by_alias is None else by_alias,
            **kwargs,
        )

    def model_dump_json(
        self,
        *,
        by_alias: bool | None = True,
        **kwargs: Any,
    ) -> str:
        """Serialize JSON with ``register`` alias by default across Pydantic 2.9+ versions."""
        return super().model_dump_json(
            by_alias=True if by_alias is None else by_alias,
            **kwargs,
        )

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
        recommended_audio_tags=(
            "[warm conversational tone]",
            "[friendly chuckle]",
            "[natural relaxed pace]",
        ),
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
        recommended_audio_tags=(
            "[excited energetic delivery]",
            "[punchy fast pace]",
            "[emphatic hook]",
        ),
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
        recommended_audio_tags=(
            "[low tense whisper]",
            "[slow dramatic pause]",
            "[serious ominous tone]",
        ),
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
        recommended_audio_tags=(
            "[dry sarcastic tone]",
            "[subtle deadpan chuckle]",
            "[playful ironic delivery]",
        ),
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
        recommended_audio_tags=(
            "[calm authoritative broadcast]",
            "[clear measured articulation]",
            "[steady documentary tone]",
        ),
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


def apply_tone_to_audio_config(cfg: AudioConfigSpec, tone_id: str) -> AudioConfigSpec:
    """Return a copy of AudioConfigSpec populated with the tone preset's calibrated settings."""
    preset = get_tone_preset(tone_id)
    return cfg.model_copy(
        update={
            "model_id": preset.model_id,
            "stability": preset.stability,
            "similarity_boost": preset.similarity_boost,
            "post_atempo": preset.post_atempo,
        }
    )


def _strip_illicit_commas_in_line(line: str) -> str:
    """Strip commas inside explicit Ezafe, after particles, before را, or compound verbs."""
    tokens = line.split(" ")
    if len(tokens) < 2:
        return line

    cleaned_tokens = list(tokens)
    for idx in range(len(cleaned_tokens) - 1):
        left = cleaned_tokens[idx]
        right = cleaned_tokens[idx + 1]
        if not left or not right:
            continue
        if not left.endswith(("،", ",")):
            continue

        left_no_comma = left.rstrip("،,")
        if not left_no_comma:
            continue
        left_norm = normalize_persian(left_no_comma)
        left_core = left_norm.strip(_EDGE_PUNCT)
        right_core = normalize_persian(right).strip(_EDGE_PUNCT)

        is_explicit_ezafe = left_norm.endswith(("\u0650", "\u0647\u0654", f"\u0647{ZWNJ}\u06cc"))
        is_forward_particle = left_core in FORWARD_PARTICLES
        is_before_ra = right_core == "را"
        is_compound_verb = (
            left_core in _PROSODY_COMPOUND_PREVERBS and right_core in _PROSODY_LIGHT_VERBS
        )

        if is_explicit_ezafe or is_forward_particle or is_before_ra or is_compound_verb:
            cleaned_tokens[idx] = left_no_comma

    return " ".join(cleaned_tokens)


def _insert_long_span_breaks_in_line(line: str, *, use_em_dash: bool) -> str:
    """Insert a prosodic break before clause connectors when an unpunctuated span > 12 words."""
    tokens = [tok for tok in line.split(" ") if tok]
    if len(tokens) <= 12:
        return line

    def _has_break(tok: str) -> bool:
        return any(ch in tok for ch in _SPAN_BREAK_CHARS)

    def _is_tag_tok(tok: str) -> bool:
        return (tok.startswith("[") and tok.endswith("]")) or (
            tok.startswith("/") and tok.endswith("/")
        )

    def _split_span(span: list[str]) -> list[str]:
        word_positions = [i for i, t in enumerate(span) if not _is_tag_tok(t)]
        if len(word_positions) <= 12:
            return span

        mid_word_idx = len(word_positions) // 2
        best_pos: int | None = None
        best_dist = 10**9
        for w_rank, tok_idx in enumerate(word_positions):
            if w_rank < 3 or w_rank > len(word_positions) - 3:
                continue
            tok_core = normalize_persian(span[tok_idx]).strip(_EDGE_PUNCT)
            if tok_core not in _PROSODY_CLAUSE_CONNECTORS:
                continue
            prev_tok = span[tok_idx - 1]
            prev_norm = normalize_persian(prev_tok)
            prev_core = prev_norm.strip(_EDGE_PUNCT)
            if prev_norm.endswith(("\u0650", "\u0647\u0654", f"\u0647{ZWNJ}\u06cc")):
                continue
            if prev_core in FORWARD_PARTICLES:
                continue
            dist = abs(w_rank - mid_word_idx)
            if dist < best_dist:
                best_dist = dist
                best_pos = tok_idx

        if best_pos is None:
            return span

        left = list(span[:best_pos])
        right = list(span[best_pos:])
        if use_em_dash:
            return _split_span(left) + ["—"] + _split_span(right)
        left[-1] = f"{left[-1]}،"
        return _split_span(left) + _split_span(right)

    out: list[str] = []
    cur_span: list[str] = []
    for tok in tokens:
        cur_span.append(tok)
        if _has_break(tok):
            out.extend(_split_span(cur_span))
            cur_span = []
    if cur_span:
        out.extend(_split_span(cur_span))
    return " ".join(out)


def _shape_persian_prosody_stashed(
    text: str,
    preset: PersianTonePreset,
) -> tuple[str, list[str], str]:
    """Shape Persian TTS punctuation while returning stashed [audio tags] and /IPA/ spans."""
    tags: list[str] = []
    sentinel = "\ue300"
    while sentinel in text:
        sentinel += "x"

    def _stash_tag(match: re.Match[str]) -> str:
        idx = len(tags)
        tags.append(match.group(0))
        return f"{sentinel}{idx}{sentinel}"

    working = _COMBINED_TAG_RE.sub(_stash_tag, text)

    # Replace hesitant mid-sentence ellipses with crisp em-dash in fast viral & broadcast tones.
    if preset.id in {"fast_viral_explainer", "newsreader_doc"}:
        working = re.sub(r"(?<=\S)\s*(?:\.\.\.|…)\s+(?=\S)", " — ", working)

    use_em_dash = preset.id in {"fast_viral_explainer", "suspense_dramatic"}
    shaped_lines: list[str] = []
    for raw_line in working.split("\n"):
        compact = re.sub(r"[ \t]{2,}", " ", raw_line).strip(" \t")
        if not compact:
            shaped_lines.append("")
            continue
        no_illicit = _strip_illicit_commas_in_line(compact)
        spaced = _insert_long_span_breaks_in_line(no_illicit, use_em_dash=use_em_dash)
        shaped_lines.append(re.sub(r"[ \t]{2,}", " ", spaced).strip(" \t"))

    return "\n".join(shaped_lines), tags, sentinel


def _restore_stashed_spans(text: str, tags: list[str], sentinel: str) -> str:
    if not tags:
        return text
    restore_re = re.compile(rf"{re.escape(sentinel)}(\d+){re.escape(sentinel)}")
    return restore_re.sub(lambda m: tags[int(m.group(1))], text)


def shape_persian_prosody(text: str, tone_id: str) -> str:
    """Shape Persian TTS punctuation for natural breath phrasing and tone cadence."""
    preset = get_tone_preset(tone_id)
    if not text or not text.strip():
        return ""
    result, tags, sentinel = _shape_persian_prosody_stashed(text, preset)
    return _restore_stashed_spans(result, tags, sentinel)


_LEADING_AUDIO_TAGS_RE = re.compile(r"^((?:\[[^\[\]\n]{1,80}\]\s*)+)")
_HOOK_ATTENTION_CUES_RE = re.compile(
    rf"^(صبر کن|ببین|گوش کن|یه لحظه|می{ZWNJ}دونستی|میدونستی|راستش)(?=\s+[^\s،—–.!؟?])"
)


def shape_hook_cadence(tts_text: str, tone_id: str) -> str:
    """Shape an opening Shorts hook beat for punchy retention cadence without adding filler."""
    preset = get_tone_preset(tone_id)
    if not tts_text or not tts_text.strip():
        return ""

    # Keep inline /IPA/ and [audio tag] spans protected across both prosody & hook shaping.
    shaped, tags, sentinel = _shape_persian_prosody_stashed(tts_text, preset)
    lead_end = 0
    if tags:
        lead_tok_re = re.compile(rf"{re.escape(sentinel)}(\d+){re.escape(sentinel)}\s*")
        while True:
            lead_m = lead_tok_re.match(shaped, lead_end)
            if lead_m is None:
                break
            tok_val = tags[int(lead_m.group(1))]
            if not (tok_val.startswith("[") and tok_val.endswith("]")):
                break
            lead_end = lead_m.end()
    lead_tags = shaped[:lead_end]
    body = shaped[lead_end:].lstrip(" \t")

    # Strip hesitant leading ellipses/dashes/commas right at hook onset.
    body = re.sub(r"^(?:\.\.\.|…|[—–،,])+\s*", "", body)
    # Normalize ASCII question marks in Persian hooks to Persian '؟' (outside protected spans).
    body = body.replace("?", "؟")

    if preset.id == "fast_viral_explainer":
        body = re.sub(r"(?:\.\.\.|…)+$", "!", body)

    # Insert crisp cadence break after short opening attention cues when followed by >= 3 words.
    cue_match = _HOOK_ATTENTION_CUES_RE.match(body)
    if cue_match is not None:
        rest = body[cue_match.end() :].lstrip()
        if len(rest.split()) >= 3:
            sep = " — " if preset.id in {"fast_viral_explainer", "suspense_dramatic"} else "، "
            body = f"{cue_match.group(1)}{sep}{rest}"

    if preset.id == "suspense_dramatic":
        body = re.sub(
            r"(?<=[\u0621-\u06cc])\s+(ولی|اما|ناگهان|یهو)(?=\s+[\u0621-\u06cc])",
            r" — \1",
            body,
            count=1,
        )

    out = f"{lead_tags}{body}" if lead_tags else body
    out = re.sub(r"[ \t]{2,}", " ", out).strip(" \t")
    return _restore_stashed_spans(out, tags, sentinel)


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

    # Question marks (Persian ؟ and ASCII ?): single linear pass over clause boundaries
    # (excluding numeric decimals like 3.14) to distinguish Wh-in-situ (falling L%) vs
    # polar Yes/No (rising H% with +75ms final lengthening relative to Wh).
    q_pause = pause_map.get("؟", 0)
    clause_start = 0
    for brk in _CLAUSE_BREAK_RE.finditer(cleaned_text):
        if brk.group(0) in ("؟", "?"):
            clause = cleaned_text[clause_start : brk.start()]
            clause_tokens = {
                normalize_persian(tok).strip(_EDGE_PUNCT)
                for tok in clause.split()
                if tok.strip(_EDGE_PUNCT)
            }
            if clause_tokens & _PERSIAN_WH_WORDS:
                total_ms += max(0, q_pause - 75)
            else:
                total_ms += q_pause
        clause_start = brk.end()

    # Exclamation marks
    excl_count = cleaned_text.count("!")
    total_ms += excl_count * pause_map.get("!", 0)

    return total_ms


def estimate_tone_duration_ms(text: str, tone_id: str = "conversational_tehrani") -> int:
    """Estimate spoken Persian duration (ms) using syllable weighting, post_atempo & pauses."""
    preset = get_tone_preset(tone_id)
    cleaned, _ = strip_audio_tags(text)
    normalized = normalize_persian(cleaned).replace(NBSP, " ")
    words = [
        tok.strip(_EDGE_PUNCT) for tok in re.split(r"\s+", normalized) if tok.strip(_EDGE_PUNCT)
    ]
    if not words:
        return 0

    eff_words = sum(
        max(0.65, min(2.2, visible_persian_len(re.sub(r"[.,٬٫]", "", w)) / 4.3))
        for w in words
    )
    speech_ms = ((eff_words / preset.target_wpm) * 60_000.0) / preset.post_atempo
    pause_ms = _count_punctuation_pause_ms(normalized, preset.punctuation_pause_ms)
    return int(round(speech_ms)) + pause_ms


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
        if f_strong:
            consistent = False
            mismatch_severity = "clear"
            evidence_tokens = formal_tokens
            reason = (
                f"Tone '{preset.id}' expects colloquial Persian, but strong formal/ketabi "
                f"markers leaked: {', '.join(formal_tokens)}."
            )
        elif formal_tokens and f_weight > c_weight:
            if len(formal_tokens) >= 2:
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
        if not preset.is_hybrid_register and c_strong:
            consistent = False
            mismatch_severity = "clear"
            evidence_tokens = colloquial_tokens
            reason = (
                f"Tone '{preset.id}' expects strict formal Persian, but strong colloquial "
                f"markers leaked: {', '.join(colloquial_tokens)}."
            )
        elif colloquial_tokens and c_weight > f_weight:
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
