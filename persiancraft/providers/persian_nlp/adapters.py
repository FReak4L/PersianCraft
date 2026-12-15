"""Zero-mandatory-dependency Persian NLP adapters (Shekar, Persian-G2P-Tiny, ParsiNorm)."""

from __future__ import annotations

import contextlib
import importlib
import math
import random
import re
import secrets
import threading
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from persiancraft.core.persian import (
    _COMBINED_TAG_RE,
    NBSP,
    ZWNJ,
    _cap_combining_marks,
    _fold_persian_chars,
    _is_valid_ipa_candidate,
    normalize_persian,
    strip_audio_tags,
)
from persiancraft.core.persian_tones import (
    check_tone_register_consistency,
    estimate_tone_duration_ms,
    extract_register_markers,
    get_tone_preset,
)
from persiancraft.providers.voice.local_fallbacks import create_onnx_session_options

_shekar_mod: Any = None
try:  # Optional third-party Persian normalizer
    _shekar_mod = importlib.import_module("shekar")
except Exception:  # pragma: no cover - optional dependency
    _shekar_mod = None

_ort_mod: Any = None
try:  # Optional ONNX runtime for persian-g2p-tiny
    _ort_mod = importlib.import_module("onnxruntime")
except Exception:  # pragma: no cover - optional dependency
    _ort_mod = None

_np_mod: Any = None
try:  # Optional NumPy for ONNX runtime tensors
    _np_mod = importlib.import_module("numpy")
except Exception:  # pragma: no cover - optional dependency
    _np_mod = None

KASRA = "\u0650"
FATHA = "\u064e"
DAMMA = "\u064f"
SHADDA = "\u0651"
_DISAMBIG_DIACRITICS_RE = re.compile(r"[\u064e-\u0651]")
_ALL_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}—–-"

_ZWNJ_WORD_RE = re.compile(
    rf"(?<![\u0621-\u06cc{ZWNJ}])[\u0621-\u06cc]+(?:{ZWNJ}[\u0621-\u06cc]+)+"
)
_DIACRITIC_WORD_RE = re.compile(
    rf"(?<![\u0621-\u06cc\u064b-\u065f\u0670{ZWNJ}])"
    rf"[\u0621-\u06cc\u0653-\u065f\u0670{ZWNJ}]*[\u064b-\u0652]"
    rf"[\u0621-\u06cc\u064b-\u065f\u0670{ZWNJ}]*"
)
_PURE_NUM_TOKEN_RE = re.compile(r"^[0-9۰-۹٠-٩]+(?:[.,٬٫،][0-9۰-۹٠-٩]+)*$")
_ZWNJ_SPACE_RE = re.compile(rf"[ \t\f\v]*{ZWNJ}(?:[ \t\f\v]*{ZWNJ})*[ \t\f\v]*")
_KASHIDA_LATIN_RE = re.compile(r"(?<=[A-Za-z])\u0640+(?=[\u0621-\u06cc])")
_MULTI_ASCII_SPACE_RE = re.compile(r"[ \t]{2,}")
_SENTINEL_RNG = random.Random(secrets.randbits(64))  # noqa: S311
_SENTINEL_RNG_LOCK = threading.Lock()
_SENTINEL_ALPHABET: str = "abcdefghijklmnopqrstuvwxyz"
_SENTINEL_LEN: int = 10

_RESTORE_NORM_RE = re.compile(rf"\ue100[a-z]{{{_SENTINEL_LEN}}}[pdz][a-z]+\ue101")
_RESTORE_VERB_RE = re.compile(rf"\ue200[a-z]{{{_SENTINEL_LEN}}}[a-z]+\ue201")


def _alpha_index(value: int) -> str:
    """Encode non-negative index with lowercase ASCII letters only (zero digits)."""
    chars: list[str] = []
    num = value + 1
    while num > 0:
        num, rem = divmod(num - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "".join(reversed(chars))


def _make_unique_alpha_sentinel(text: str, prefix: str = "") -> str:
    """Return an unpredictable 10-char lowercase ASCII nonce absent from ``text`` (0 syscalls)."""
    with _SENTINEL_RNG_LOCK:
        sentinel = "".join(_SENTINEL_RNG.choices(_SENTINEL_ALPHABET, k=_SENTINEL_LEN))
        while sentinel in text or (prefix and f"{prefix}{sentinel}" in text):
            sentinel = "".join(_SENTINEL_RNG.choices(_SENTINEL_ALPHABET, k=_SENTINEL_LEN))
    return sentinel


def _has_any_digit(text: str) -> bool:
    """Fast O(N) short-circuit guard before numeric verbalization regex passes."""
    return any(c.isdigit() or ("۰" <= c <= "۹") or ("٠" <= c <= "٩") for c in text)

_ARABIC_INDIC_TO_PERSIAN = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
_ASCII_TO_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_PERSIAN_AND_ARABIC_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Colloquial forms whose half-spaces (ZWNJ) or heh-yeh MUST survive any normalizer backend.
_PROTECTED_COLLOQUIAL_TOKENS: tuple[str, ...] = (
    f"برمی{ZWNJ}گردم",
    f"خونه{ZWNJ}مون",
    f"خونه{ZWNJ}تون",
    f"خونه{ZWNJ}شون",
    f"می{ZWNJ}خوام",
    f"نمی{ZWNJ}خوام",
    f"می{ZWNJ}خوای",
    f"نمی{ZWNJ}دونم",
    f"می{ZWNJ}دونم",
    f"می{ZWNJ}شه",
    f"نمی{ZWNJ}شه",
    "خونهٔ",
    f"کتاب{ZWNJ}ها",
)

# Closed-class ZWNJ affix insertion guards (MIT logic adapted from negaresh).
NON_JOINING: frozenset[str] = frozenset("اآأإؤدذرزژو")
_MI_NOUNS: frozenset[str] = frozenset(
    {
        "و",
        "یا",
        "در",
        "از",
        "به",
        "با",
        "تا",
        "که",
        "را",
        "این",
        "آن",
        "است",
        "هست",
        "هم",
        "خود",
        "نیز",
        "برای",
        "اما",
        "ولی",
        "اگر",
        "چون",
        "همه",
        "هر",
        "یک",
        "دو",
        "سه",
        "می",
        "نمی",
        "ناب",
        "کهنه",
        "سرخ",
        "گلگون",
        "شراب",
        "خانه",
        "کده",
        "فروش",
        "نوش",
        "خوار",
        "گسار",
        "پرست",
        "زده",
        "آلود",
    }
)
_ZWNJ_SUFFIX_SKIP_STEMS: frozenset[str] = frozenset(
    {
        "در",
        "از",
        "به",
        "با",
        "تا",
        "بر",
        "بی",
        "که",
        "را",
        "یا",
        "هم",
        "چه",
        "کی",
        "نه",
        "می",
        "نمی",
    }
)
_PERSIAN_LETTER_CLS = (
    r"\u0621-\u0628\u062a-\u063a\u0641-\u0642\u0644-\u0648\u067e\u0686\u0698\u06a9\u06af\u06cc"
)
_MI_PREFIX_RE = re.compile(
    rf"(?<![{_PERSIAN_LETTER_CLS}{ZWNJ}])"
    rf"(ن?می) +([{_PERSIAN_LETTER_CLS}]{{2,}})"
    rf"(?![{_PERSIAN_LETTER_CLS}{ZWNJ}])"
)
_ZWNJ_SUFFIX_RE = re.compile(
    rf"(?<![{_PERSIAN_LETTER_CLS}{ZWNJ}])"
    rf"([{_PERSIAN_LETTER_CLS}]{{2,}}) +(های?|تر(?:ین)?)"
    rf"(?![{_PERSIAN_LETTER_CLS}{ZWNJ}])"
)


def _insert_closed_class_zwnj(text: str) -> str:
    """Insert ZWNJ for closed-class `می`/`نمی` + `ها`/`های`/`تر`/`ترین` safely."""
    def _rep_mi(match: re.Match[str]) -> str:
        prefix, word = match.group(1), match.group(2)
        if word in _MI_NOUNS:
            return match.group(0)
        return f"{prefix}{ZWNJ}{word}"

    def _rep_suffix(match: re.Match[str]) -> str:
        stem, suffix = match.group(1), match.group(2)
        if stem in _ZWNJ_SUFFIX_SKIP_STEMS or stem[-1] in NON_JOINING:
            return match.group(0)
        return f"{stem}{ZWNJ}{suffix}"

    updated = _MI_PREFIX_RE.sub(_rep_mi, text)
    return _ZWNJ_SUFFIX_RE.sub(_rep_suffix, updated)

# Common Persian compound verb light verbs and preverbs for caption span protection.
_COMPOUND_LIGHT_VERBS: frozenset[str] = frozenset(
    {
        "کردن",
        "کرد",
        "کردم",
        "کردی",
        "کردند",
        "کن",
        "کنم",
        "کنی",
        "کند",
        "کنه",
        "کنیم",
        "کنید",
        "کنند",
        f"می{ZWNJ}کنم",
        f"می{ZWNJ}کنی",
        f"می{ZWNJ}کند",
        f"می{ZWNJ}کنه",
        f"می{ZWNJ}کنیم",
        f"می{ZWNJ}کنند",
        f"نمی{ZWNJ}کنم",
        f"نمی{ZWNJ}کند",
        f"نمی{ZWNJ}کنه",
        "شدن",
        "شد",
        "شدم",
        "شدی",
        "شدند",
        "شود",
        "شه",
        f"می{ZWNJ}شود",
        f"می{ZWNJ}شه",
        f"نمی{ZWNJ}شود",
        f"نمی{ZWNJ}شه",
        "دادن",
        "داد",
        "دادم",
        "دادی",
        "دادند",
        "دهد",
        "ده",
        f"می{ZWNJ}دهد",
        f"می{ZWNJ}ده",
        f"نمی{ZWNJ}دهد",
        "زدن",
        "زد",
        "زدم",
        "زدند",
        f"می{ZWNJ}زند",
        f"می{ZWNJ}زنه",
        "گرفتن",
        "گرفت",
        "گرفتم",
        f"می{ZWNJ}گیرد",
        f"می{ZWNJ}گیره",
        "داشتن",
        "داشت",
        "دارد",
        "داره",
        "دارم",
        "داریم",
        "ندارد",
        "نداره",
        "یافتن",
        "یافت",
        "بردن",
        "برد",
        "آوردن",
        "آورد",
        "کشیدن",
        "کشید",
        "خوردن",
        "خورد",
        "ساختن",
        "ساخت",
    }
)

# Un-ZWNJ'd colloquial/raw light verbs (e.g. "شروع میشه", "کار میکنم") so they bind as
# compound_verb and are never misclassified as ezafe.
_COMPOUND_LIGHT_VERBS_NO_ZWNJ: frozenset[str] = frozenset(
    v.replace(ZWNJ, "") for v in _COMPOUND_LIGHT_VERBS if ZWNJ in v
)
_ALL_COMPOUND_LIGHT_VERBS: frozenset[str] = _COMPOUND_LIGHT_VERBS | _COMPOUND_LIGHT_VERBS_NO_ZWNJ

_COMPOUND_PREVERBS: frozenset[str] = frozenset(
    {
        "انجام",
        "شروع",
        "پیدا",
        "کار",
        "استفاده",
        "توجه",
        "حرکت",
        "تغییر",
        "تولید",
        "ارسال",
        "دریافت",
        "اجرا",
        "ایجاد",
        "تلاش",
        "فکر",
        "صحبت",
        "حرف",
        "گوش",
        "نگاه",
        "کمک",
        "تایید",
        "ثبت",
        "حذف",
        "انتخاب",
        "بررسی",
        "مقایسه",
        "تجربه",
        "یاد",
        "باز",
        "بسته",
        "تموم",
        "تمام",
        "درست",
        "خراب",
        "روشن",
        "خاموش",
        "بلند",
        "سفر",
        "تعمیر",
        "طراحی",
        "پخش",
        "ضبط",
        "کلیک",
        "لایک",
        "دوست",
        "سعی",
        "تصمیم",
        "قول",
        "خبر",
        "نشان",
        "نشون",
        "ادامه",
        "توقف",
    }
)

_EZAFE_HEAD_NOUNS: frozenset[str] = frozenset(
    {
        "کتاب",
        "خانه",
        "خونه",
        "مردم",
        "شهر",
        "کشور",
        "دنیا",
        "زمان",
        "روز",
        "شب",
        "سال",
        "ماه",
        "بخش",
        "نسخه",
        "نتیجه",
        "روش",
        "دلیل",
        "شروع",
        "پایان",
        "داستان",
        "تاریخ",
        "آینده",
        "کیفیت",
        "سرعت",
        "قدرت",
        "قیمت",
        "ساختار",
        "موتور",
        "سیستم",
        "برنامه",
        "صدا",
        "تصویر",
        "ویدیو",
        "کانال",
        "محتوا",
        "رنگ",
        "طعم",
        "نور",
        "راه",
        "سر",
        "دل",
        "چشم",
        "دست",
        "تست",
        "مجموعه",
        "راز",
        "اصل",
        "نکته",
        "مشکل",
        "موضوع",
        "دانشگاه",
        "گروه",
    }
)

# High-precision (>97%) closed-class Persian prepositions that govern Ezafe.
_EZAFE_PREPOSITIONS: frozenset[str] = frozenset(
    {
        "برای",
        "درباره",
        "بدون",
        "داخل",
        "خارج",
        "کنار",
        "زیر",
        "روی",
        "پشت",
        "جلوی",
        "بین",
        "میان",
        "مقابل",
        "توسط",
        f"به{ZWNJ}خاطر",
        f"به{ZWNJ}جای",
        f"به{ZWNJ}عنوان",
    }
)

# eSpeak-ng fa_rules: words with pronounced final /h/ (take Kasra ـِ, never silent-heh هٔ).
_PRONOUNCED_FINAL_HEH_WORDS: frozenset[str] = frozenset(
    {"ده", "مه", "توجه", "وجه", "شبه", "فقه", "شبیه", "توجیه", "رفاه", "ته"}
)


def _is_pronounced_final_heh(word: str) -> bool:
    """Return True when final 'ه' is pronounced /h/ rather than silent vowel /e/."""
    return word.endswith(("اه", "وه")) or word in _PRONOUNCED_FINAL_HEH_WORDS


# Closed-set unambiguous Persian Tanwin adverbs restored ONLY on tts_text
# (strictly excludes ambiguous homograph "جدا": جُدا separate vs جداً seriously).
_TANWIN_ADVERBS: dict[str, str] = {
    "واقعا": "واقعاً",
    "اصلا": "اصلاً",
    "لطفا": "لطفاً",
    "حتما": "حتماً",
    "تقریبا": "تقریباً",
    "قطعا": "قطعاً",
    "معمولا": "معمولاً",
    "کاملا": "کاملاً",
    "دقیقا": "دقیقاً",
    "مخصوصا": "مخصوصاً",
    "احتمالا": "احتمالاً",
    "نسبتا": "نسبتاً",
    "عملا": "عملاً",
    "صرفا": "صرفاً",
    "مثلا": "مثلاً",
    "فعلا": "فعلاً",
    "قبلا": "قبلاً",
    "بعدا": "بعداً",
    "بعضا": "بعضاً",
    "اخیرا": "اخیراً",
    "سابقا": "سابقاً",
    "شدیدا": "شدیداً",
    "سریعا": "سریعاً",
    "فورا": "فوراً",
    "مستقیما": "مستقیماً",
    "تدریجا": "تدریجاً",
    "اصولا": "اصولاً",
    "عموما": "عموماً",
    "خصوصا": "خصوصاً",
    "ظاهرا": "ظاهراً",
    "باطنا": "باطناً",
    "ذاتا": "ذاتاً",
    "طبیعتا": "طبیعتاً",
    "منطقا": "منطقاً",
    "قانونا": "قانوناً",
    "رسما": "رسماً",
    "علنا": "علناً",
    "عمدا": "عمداً",
    "سهوا": "سهواً",
    "مکررا": "مکرراً",
}
_TANWIN_RE = re.compile(
    rf"(?<![\u0621-\u06cc{ZWNJ}])"
    rf"({'|'.join(sorted(_TANWIN_ADVERBS, key=len, reverse=True))})"
    rf"(?![\u0621-\u06cc\u064b-\u065f{ZWNJ}])"
)

_NON_EZAFE_FOLLOWERS: frozenset[str] = frozenset(
    {
        "را",
        "و",
        "یا",
        "که",
        "در",
        "به",
        "از",
        "با",
        "تا",
        "است",
        "هست",
        "بود",
        "شد",
        "می‌شود",
        "میشود",
        "می‌کند",
        "میکند",
        "می‌کنه",
        "میکنه",
        "می‌شه",
        "میشه",
        "دارد",
        "داره",
    }
)

# HomoRich CC0 seeded high-frequency Persian homographs with disambiguated forms & IPA hints.
HOMORICH_HOMOGRAPHS: dict[str, dict[str, Any]] = {
    "مرد": {
        "risk": "high",
        "candidates": [
            {"diacritized": "مَرد", "ipa": "/mærd/", "gloss": "man"},
            {"diacritized": "مُرد", "ipa": "/mord/", "gloss": "died"},
        ],
    },
    "گل": {
        "risk": "high",
        "candidates": [
            {"diacritized": "گُل", "ipa": "/ɡol/", "gloss": "flower / goal"},
            {"diacritized": "گِل", "ipa": "/ɡel/", "gloss": "mud / clay"},
        ],
    },
    "شیر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "شیر", "ipa": "/ʃiːr/", "gloss": "lion / milk / tap"},
            {"diacritized": "شِیر", "ipa": "/ʃejr/", "gloss": "share (loanword)"},
        ],
    },
    "کشت": {
        "risk": "high",
        "candidates": [
            {"diacritized": "کُشت", "ipa": "/koʃt/", "gloss": "killed"},
            {"diacritized": "کِشت", "ipa": "/keʃt/", "gloss": "cultivation / sowed"},
        ],
    },
    "برد": {
        "risk": "high",
        "candidates": [
            {"diacritized": "بُرد", "ipa": "/bord/", "gloss": "won / took / range"},
            {"diacritized": "بَرد", "ipa": "/bærd/", "gloss": "board / stone"},
        ],
    },
    "دور": {
        "risk": "high",
        "candidates": [
            {"diacritized": "دور", "ipa": "/duːr/", "gloss": "far"},
            {"diacritized": "دَور", "ipa": "/dowr/", "gloss": "turn / around / era"},
        ],
    },
    "مهر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "مِهر", "ipa": "/mehr/", "gloss": "affection / Mehr month"},
            {"diacritized": "مُهر", "ipa": "/mohr/", "gloss": "seal / stamp"},
        ],
    },
    "سر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "سَر", "ipa": "/sær/", "gloss": "head / top"},
            {"diacritized": "سِر", "ipa": "/serr/", "gloss": "secret"},
        ],
    },
    "بر": {
        "risk": "medium",
        "candidates": [
            {"diacritized": "بَر", "ipa": "/bær/", "gloss": "on / upon / width"},
            {"diacritized": "بُر", "ipa": "/bor/", "gloss": "cut / shuffle"},
        ],
    },
    "کمر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "کَمَر", "ipa": "/kæmær/", "gloss": "waist / lower back"},
            {"diacritized": "کُمَر", "ipa": "/komær/", "gloss": "vaulted ridge"},
        ],
    },
    "شکر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "شِکَر", "ipa": "/ʃekær/", "gloss": "sugar"},
            {"diacritized": "شُکر", "ipa": "/ʃokr/", "gloss": "gratitude / thanks"},
        ],
    },
    "تیر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "تیر", "ipa": "/tiːr/", "gloss": "arrow / bullet / Tir month / beam"},
            {"diacritized": "تِیر", "ipa": "/tejr/", "gloss": "tier (loanword)"},
        ],
    },
    "سیر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "سیر", "ipa": "/siːr/", "gloss": "garlic / full"},
            {"diacritized": "سَیر", "ipa": "/sejr/", "gloss": "journey / course"},
        ],
    },
    "در": {
        "risk": "medium",
        "candidates": [
            {"diacritized": "دَر", "ipa": "/dær/", "gloss": "door / in"},
            {"diacritized": "دُر", "ipa": "/dorr/", "gloss": "pearl"},
        ],
    },
    "پر": {
        "risk": "high",
        "candidates": [
            {"diacritized": "پُر", "ipa": "/por/", "gloss": "full"},
            {"diacritized": "پَر", "ipa": "/pær/", "gloss": "feather / wing"},
        ],
    },
    "رو": {
        "risk": "medium",
        "candidates": [
            {"diacritized": "رو", "ipa": "/ruː/", "gloss": "on / face / colloquial object marker"},
            {"diacritized": "رَو", "ipa": "/row/", "gloss": "go (imperative/stem)"},
        ],
    },
    "پست": {
        "risk": "high",
        "candidates": [
            {"diacritized": "پُست", "ipa": "/post/", "gloss": "post / mail / social post"},
            {"diacritized": "پَست", "ipa": "/pæst/", "gloss": "low / base"},
        ],
    },
    "کند": {
        "risk": "high",
        "candidates": [
            {"diacritized": "کُنَد", "ipa": "/konæd/", "gloss": "does / makes"},
            {"diacritized": "کُند", "ipa": "/kond/", "gloss": "slow / blunt"},
            {"diacritized": "کَند", "ipa": "/kænd/", "gloss": "dug / plucked"},
        ],
    },
    "کرم": {
        "risk": "high",
        "candidates": [
            {"diacritized": "کِرِم", "ipa": "/kerem/", "gloss": "cream / lotion"},
            {"diacritized": "کِرم", "ipa": "/kerm/", "gloss": "worm"},
            {"diacritized": "کَرَم", "ipa": "/kæræm/", "gloss": "generosity"},
        ],
    },
    "گرم": {
        "risk": "high",
        "candidates": [
            {"diacritized": "گَرم", "ipa": "/ɡærm/", "gloss": "warm / hot"},
            {"diacritized": "گِرَم", "ipa": "/ɡeræm/", "gloss": "gram (weight)"},
        ],
    },
    "ملک": {
        "risk": "high",
        "candidates": [
            {"diacritized": "مِلک", "ipa": "/melk/", "gloss": "property / real estate"},
            {"diacritized": "مَلَک", "ipa": "/mælæk/", "gloss": "angel"},
            {"diacritized": "مَلِک", "ipa": "/mælek/", "gloss": "king"},
        ],
    },
    "علم": {
        "risk": "high",
        "candidates": [
            {"diacritized": "عِلم", "ipa": "/elm/", "gloss": "science / knowledge"},
            {"diacritized": "عَلَم", "ipa": "/ælæm/", "gloss": "banner / flag"},
        ],
    },
    "حکم": {
        "risk": "high",
        "candidates": [
            {"diacritized": "حُکم", "ipa": "/hokm/", "gloss": "verdict / order"},
            {"diacritized": "حَکَم", "ipa": "/hækæm/", "gloss": "arbitrator / judge"},
        ],
    },
    "ده": {
        "risk": "high",
        "candidates": [
            {"diacritized": "دَه", "ipa": "/dæh/", "gloss": "ten"},
            {"diacritized": "دِه", "ipa": "/deh/", "gloss": "village / give"},
        ],
    },
    "دم": {
        "risk": "high",
        "candidates": [
            {"diacritized": "دَم", "ipa": "/dæm/", "gloss": "breath / moment / brew"},
            {"diacritized": "دُم", "ipa": "/dom/", "gloss": "tail"},
        ],
    },
}

# Compact 1-token left/right HomoFast contextual table: homograph -> ((side, neighbors, idx), ...).
_HOMOFAST_CONTEXT_RULES: dict[str, tuple[tuple[str, frozenset[str], int], ...]] = {
    "مرد": (
        ("left", frozenset({"این", "آن", "یک", "هر", "پیر", "جوان"}), 0),
        ("right", frozenset({"بزرگ", "جوان", "پیر", "خوب", "قوی", "موفق"}), 0),
        ("left", frozenset({"دیشب", "دیروز", "امروز", "ناگهان", "زود"}), 1),
    ),
    "گل": (
        ("left", frozenset({"دسته", "شاخه", "باغ", "عطر", "بوی", "یک", "دو", "سه"}), 0),
        ("right", frozenset({"رز", "سرخ", "زیبا", "تازه", "زد", "خورد", "فوتبال"}), 0),
        ("left", frozenset({"آب", "خاک", "کفش", "آلوده"}), 1),
        ("right", frozenset({"ولای", "رس", "خشک", "کوزه"}), 1),
    ),
    "شیر": (
        ("right", frozenset({"آب", "گرم", "سرد", "تازه", "جنگل", "نر", "ماده", "گاو"}), 0),
        ("left", frozenset({"یک", "لیوان", "بطری", "صدای", "غرش"}), 0),
        ("right", frozenset({"کنید", "کن", "بده", "داد", "شد", "کرد"}), 1),
    ),
    "کشت": (
        ("right", frozenset({"گندم", "برنج", "محصول", "زارع", "دیم", "آبی"}), 1),
        ("left", frozenset({"فصل", "زمان", "زمین", "سطح"}), 1),
        ("left", frozenset({"را", "او", "قاتل", "دشمن"}), 0),
    ),
    "مهر": (
        ("right", frozenset({"و", "محبت", "مادری", "ماه"}), 0),
        ("left", frozenset({"ماه", "اول", "پاییز"}), 0),
        ("right", frozenset({"تایید", "رسمی", "شرکت", "محضر", "زد", "خورد"}), 1),
        ("left", frozenset({"زیر", "پای", "بدون", "امضا"}), 1),
    ),
    "شکر": (
        ("right", frozenset({"خدا", "خدایا", "نعمت", "گزاری", "گزار"}), 1),
        ("left", frozenset({"خدا", "هزار", "صد"}), 1),
        ("left", frozenset({"قاشق", "گرم", "کیلو", "بدون", "چای"}), 0),
        ("right", frozenset({"سفید", "زیاد", "کم"}), 0),
    ),
    "پست": (
        ("left", frozenset({"این", "یک", "آخرین", "جدیدترین", "کد", "اداره", "ارسال"}), 0),
        ("right", frozenset({"جدید", "اینستاگرام", "تلگرام", "الکترونیک", "گذاشت", "کرد"}), 0),
        ("left", frozenset({"آدم", "انسان", "شخص", "رفتار", "فشار"}), 1),
    ),
    "کند": (
        ("left", frozenset({"سرعت", "خیلی", "بسیار", "اینترنت", "گوشی", "سیستم", "چاقو"}), 1),
        ("right", frozenset({"است", "شد", f"می{ZWNJ}شود", "تر", "ترین", "حرکت"}), 1),
        ("left", frozenset({"انجام", "شروع", "کار", "کمک", "تلاش", "فکر", "استفاده"}), 0),
    ),
    "کرم": (
        ("right", frozenset({"پوست", "دست", "صورت", "آفتاب", "پودر", "رنگ"}), 0),
        ("right", frozenset({"خاکی", "ابریشم", "چاله", "خورده"}), 1),
        ("left", frozenset({"اهل", "لطف"}), 2),
    ),
    "گرم": (
        ("left", frozenset({"هوای", "هوا", "آب", "غذای", "غذا", "چای", "خیلی", "لباس"}), 0),
        (
            "left",
            frozenset(
                {
                    "یک",
                    "دو",
                    "سه",
                    "چهار",
                    "پنج",
                    "شش",
                    "هفت",
                    "هشت",
                    "نه",
                    "ده",
                    "بیست",
                    "سی",
                    "چهل",
                    "پنجاه",
                    "شصت",
                    "هفتاد",
                    "هشتاد",
                    "نود",
                    "صد",
                    "دویست",
                    "سیصد",
                    "چهارصد",
                    "پانصد",
                    "هزار",
                    "چند",
                    "نیم",
                    "وزن",
                }
            ),
            1,
        ),
        ("right", frozenset({"شکر", "آرد", "گوشت", "پروتئین", "طلا", "نمک", "کره"}), 1),
        ("right", frozenset({"است", "شد", "بود", "تر", "ترین", f"می{ZWNJ}شود"}), 0),
    ),
    "ملک": (
        ("left", frozenset({"خرید", "فروش", "قیمت", "سند", "مالک", "این", "یک"}), 0),
        ("right", frozenset({"مسکونی", "تجاری", "اداری", "شخصی", "کلنگی"}), 0),
        ("right", frozenset({"الموت", "آسمانی"}), 1),
    ),
    "علم": (
        ("left", frozenset({"دنیای", "پیشرفت", "تاریخ", "اهل", "استاد", "کسب"}), 0),
        ("right", frozenset({"و", "دانش", "جدید", "مدرن", "پزشکی", "فیزیک", "داده"}), 0),
        ("right", frozenset({"کشی", "دار", "عزا"}), 1),
    ),
    "حکم": (
        ("left", frozenset({"صدور", "اجرای", "طبق", "این"}), 0),
        ("right", frozenset({"دادگاه", "قاضی", "قانونی", "نهایی", "قطعی", "بازداشت"}), 0),
        ("right", frozenset({"مسابقه", "ورزشی", f"بی{ZWNJ}طرف"}), 1),
    ),
    "ده": (
        (
            "right",
            frozenset(
                {"درصد", "هزار", "میلیون", "ثانیه", "دقیقه", "ساعت", "روز", "سال", "نفر", "دلار"}
            ),
            0,
        ),
        ("left", frozenset({"حدود", "تقریبا", "تا", "هر"}), 0),
        ("left", frozenset({"مردم", "اهالی", "کدخدای"}), 1),
        ("right", frozenset({"بالا", "پایین", "کوچک", "قدیمی"}), 1),
    ),
    "دم": (
        ("right", frozenset({"صبح", "غروب", "در", "دست", "نوش", "کردن", "گرم"}), 0),
        ("right", frozenset({"گربه", "سگ", "روباه", "اسب", "ماهی", "پرنده", "بلند"}), 1),
    ),
}

# Stopwords excluded from Tier-2 sentence-wide HomoFast context overlap (arXiv:2505.12973 §3.2.2).
_HOMOFAST_STOPWORDS: frozenset[str] = frozenset(
    {
        "در",
        "به",
        "از",
        "با",
        "را",
        "و",
        "یا",
        "که",
        "تا",
        "بر",
        "این",
        "آن",
        "یک",
        "هم",
        "برای",
        "است",
        "بود",
        "شد",
        "می‌شود",
        "میشود",
        "کرد",
        "کردند",
        "من",
        "تو",
        "او",
        "ما",
        "شما",
        "ایشان",
        "خیلی",
        "بسیار",
        "هر",
        "بدون",
        "زیر",
        "روی",
        "اینجا",
        "آنجا",
    }
)


def _fold_hamza_alef(token: str) -> str:
    """Fold Arabic Alef with Hamza above/below (أ/إ) to plain Alef (ا) for lookup keys."""
    return token.replace("\u0623", "\u0627").replace("\u0625", "\u0627")


def _compute_sentence_spans(
    tokens: list[re.Match[str]],
) -> tuple[list[tuple[int, int]], list[int]]:
    """Compute [start, end) sentence spans and per-token sentence IDs once in O(N)."""
    sent_end_chars = (".", "؟", "?", "!", "؛")
    spans: list[tuple[int, int]] = []
    tok_sent_id: list[int] = [0] * len(tokens)
    cur_start = 0
    for idx, tok_m in enumerate(tokens):
        tok_sent_id[idx] = len(spans)
        if tok_m.group(0).endswith(sent_end_chars):
            spans.append((cur_start, idx + 1))
            cur_start = idx + 1
    if cur_start < len(tokens):
        spans.append((cur_start, len(tokens)))
    return spans, tok_sent_id


class ShekarNormalizerAdapter:
    """Academy-compliant Persian normalizer & ParsMap informality/span analyzer."""

    def __init__(self, *, use_shekar: bool = True) -> None:
        self._shekar_normalizer: Any = None
        if use_shekar and _shekar_mod is not None:  # pragma: no cover - optional dependency
            normalizer_cls = getattr(_shekar_mod, "Normalizer", None)
            if callable(normalizer_cls):
                try:
                    self._shekar_normalizer = normalizer_cls()
                except Exception:
                    self._shekar_normalizer = None
        self.backend: str = "shekar" if self._shekar_normalizer is not None else "pure_python"

    def normalize(self, text: str, *, convert_digits_to_persian: bool = False) -> str:
        """Normalize Persian text while strictly preserving colloquial half-spaces (ZWNJ)."""
        if not text:
            return ""

        # Apply canonical Perso-Arabic folds, cap stacked combining marks, & strip
        # Kashida/BOM/ZWSP BEFORE stashing diacritic/ZWNJ words so uncapped Zalgo
        # runs can never bypass normalization while 1- and 2-mark forms stay protected.
        placeholders: dict[str, str] = {}
        working = _cap_combining_marks(_fold_persian_chars(text))
        # Tighten stray horizontal spaces around & between ZWNJs in a single idempotent pass.
        if ZWNJ in working:
            working = _ZWNJ_SPACE_RE.sub(ZWNJ, working)
        # Unpredictable in-process PRNG nonce prevents PUA smuggling/amplification (0 syscalls).
        sentinel = _make_unique_alpha_sentinel(working, prefix="\ue100")

        for idx, token in enumerate(_PROTECTED_COLLOQUIAL_TOKENS):
            if token in working:
                marker = f"\ue100{sentinel}p{_alpha_index(idx)}\ue101"
                placeholders[marker] = token
                working = working.replace(token, marker)

        # Protect Persian words containing harakat/tanwin/shadda/sukun (U+064B-U+0652) so an
        # installed Shekar backend's RemoveDiacritics() can never strip explicit Kasra/Tanwin.
        def _protect_diacritic_word(match: re.Match[str]) -> str:
            marker = f"\ue100{sentinel}d{_alpha_index(len(placeholders))}\ue101"
            placeholders[marker] = _cap_combining_marks(match.group(0))
            return marker

        working = _DIACRITIC_WORD_RE.sub(_protect_diacritic_word, working)

        # Also protect any arbitrary Persian word containing an explicit ZWNJ.
        def _protect_zwnj(match: re.Match[str]) -> str:
            marker = f"\ue100{sentinel}z{_alpha_index(len(placeholders))}\ue101"
            placeholders[marker] = match.group(0)
            return marker

        if ZWNJ in working:
            working = _ZWNJ_WORD_RE.sub(_protect_zwnj, working)

        if self._shekar_normalizer is not None:  # pragma: no cover - optional dependency
            with contextlib.suppress(Exception):
                working = str(self._shekar_normalizer.normalize(working))

        working = normalize_persian(working)
        working = _insert_closed_class_zwnj(working)
        working = working.translate(_ARABIC_INDIC_TO_PERSIAN)

        # Restore all protected words in a single O(N) pass (zero chained re-expansion).
        if placeholders:
            working = _RESTORE_NORM_RE.sub(
                lambda m: placeholders.get(m.group(0), m.group(0)), working
            )

        if convert_digits_to_persian:
            working = working.translate(_ASCII_TO_PERSIAN_DIGITS)

        return working

    def classify_informality(self, text: str, *, pre_normalized: bool = False) -> dict[str, Any]:
        """Classify Persian text informality using ParsMap colloquial vs formal markers."""
        normalized = text if pre_normalized else self.normalize(text)
        c_strong, c_mild, f_strong, f_mild = extract_register_markers(normalized)
        colloquial_markers = c_strong + c_mild
        formal_markers = f_strong + f_mild

        c_count = len(colloquial_markers)
        f_count = len(formal_markers)
        if c_count == 0 and f_count == 0:
            score = 0.5
            is_informal = False
        else:
            score = round(c_count / (c_count + f_count), 4)
            is_informal = score > 0.5

        return {
            "is_informal": is_informal,
            "score": score,
            "colloquial_markers": colloquial_markers,
            "formal_markers": formal_markers,
            "backend": self.backend,
        }

    def find_protected_line_spans(
        self, text: str, *, pre_normalized: bool = False
    ) -> list[dict[str, Any]]:
        """Identify compound verbs and ezafe pairs that should stay bound during line wrapping."""
        base_text = text if pre_normalized else self.normalize(text)
        normalized = base_text.replace(NBSP, " ")
        token_matches = list(re.finditer(r"\S+", normalized))
        spans: list[dict[str, Any]] = []

        idx = 0
        while idx < len(token_matches) - 1:
            m1 = token_matches[idx]
            m2 = token_matches[idx + 1]
            raw1 = m1.group(0)
            raw2 = m2.group(0)
            # Do not bind across sentence-ending punctuation.
            if raw1.endswith((".", "،", "؛", "!", "؟", ":", "…")):
                idx += 1
                continue

            core1 = _ALL_DIACRITICS_RE.sub("", raw1.strip(_EDGE_PUNCT))
            core2 = _ALL_DIACRITICS_RE.sub("", raw2.strip(_EDGE_PUNCT))
            if not core1 or not core2:
                idx += 1
                continue

            # 1. Compound verb span: preverb + light verb (ZWNJ or un-ZWNJ'd colloquial form)
            if core1 in _COMPOUND_PREVERBS and core2 in _ALL_COMPOUND_LIGHT_VERBS:
                spans.append(
                    {
                        "text": normalized[m1.start() : m2.end()],
                        "kind": "compound_verb",
                        "start": m1.start(),
                        "end": m2.end(),
                        "tokens": [raw1, raw2],
                    }
                )
                idx += 2
                continue

            # 2. Explicit (ـِ / هٔ / ه‌ی) or construct-head / preposition ezafe pair
            stripped1 = raw1.strip(_EDGE_PUNCT)
            has_explicit_ezafe = stripped1.endswith((KASRA, "\u0647\u0654", f"\u0647{ZWNJ}\u06cc"))
            is_construct_ezafe = (
                (core1 in _EZAFE_HEAD_NOUNS or core1 in _EZAFE_PREPOSITIONS)
                and core2 not in _NON_EZAFE_FOLLOWERS
                and core2 not in _ALL_COMPOUND_LIGHT_VERBS
            )
            if has_explicit_ezafe or is_construct_ezafe:
                spans.append(
                    {
                        "text": normalized[m1.start() : m2.end()],
                        "kind": "ezafe",
                        "start": m1.start(),
                        "end": m2.end(),
                        "tokens": [raw1, raw2],
                    }
                )
                idx += 2
                continue

            idx += 1

        return spans


class PersianG2pTinyAdapter:
    """HomoRich homograph detector, kasra verifier, and ezafe predictor (optional ONNX)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        encoder_path: Path | str | None = None,
        decoder_path: Path | str | None = None,
        ezafe_onnx_path: Path | str | None = None,
        ezafe_tokenizer_path: Path | str | None = None,
        ezafe_tokenizer: Any = None,
        use_onnx: bool = True,
        ort_module: Any = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self.encoder_path = Path(encoder_path) if encoder_path is not None else None
        self.decoder_path = Path(decoder_path) if decoder_path is not None else None
        self.ezafe_onnx_path = Path(ezafe_onnx_path) if ezafe_onnx_path is not None else None
        self.ezafe_tokenizer_path = (
            Path(ezafe_tokenizer_path) if ezafe_tokenizer_path is not None else None
        )
        self._ezafe_tokenizer: Any = ezafe_tokenizer
        self._ezafe_tokenizer_attempted: bool = ezafe_tokenizer is not None
        self._ezafe_use_onnx = bool(use_onnx)
        self._ezafe_session: Any = None
        self._ezafe_session_attempted: bool = False
        if (
            self.encoder_path is None
            and self.decoder_path is None
            and self.model_path is not None
            and self.model_path.is_dir()
        ):
            for enc_name, dec_name in (
                ("g2p_encoder.onnx", "g2p_decoder.onnx"),
                ("encoder_model.onnx", "decoder_model_merged.onnx"),
                ("encoder_model.onnx", "decoder_model.onnx"),
            ):
                cand_enc = self.model_path / enc_name
                cand_dec = self.model_path / dec_name
                if cand_enc.is_file() and cand_dec.is_file():
                    self.encoder_path = cand_enc
                    self.decoder_path = cand_dec
                    break
            else:
                self.encoder_path = self.model_path / "g2p_encoder.onnx"
                self.decoder_path = self.model_path / "g2p_decoder.onnx"

        self._ort = ort_module if ort_module is not None else _ort_mod
        self.encoder_session: Any = None
        self.decoder_session: Any = None
        self.session_options: Any = None
        self.backend: str = "pure_python"

        if use_onnx and self._ort is not None:
            try:
                if (
                    self.encoder_path is not None
                    and self.decoder_path is not None
                    and self.encoder_path.is_file()
                    and self.decoder_path.is_file()
                ):
                    opts = create_onnx_session_options(self._ort)
                    enc_sess = self._ort.InferenceSession(
                        str(self.encoder_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    dec_sess = self._ort.InferenceSession(
                        str(self.decoder_path),
                        sess_options=opts,
                        providers=["CPUExecutionProvider"],
                    )
                    self.session_options = opts
                    self.encoder_session = enc_sess
                    self.decoder_session = dec_sess
                    self.backend = "onnx_2graph"
            except Exception:
                self.encoder_session = None
                self.decoder_session = None
                self.session_options = None
                self.backend = "pure_python"

    def _as_int64_batch(self, rows: list[list[int]]) -> Any:
        if _np_mod is not None:
            return _np_mod.asarray(rows, dtype=_np_mod.int64)
        return rows

    def _as_bool_1d(self, value: bool) -> Any:
        if _np_mod is not None:
            return _np_mod.asarray([bool(value)], dtype=_np_mod.bool_)
        return [bool(value)]

    @staticmethod
    def _make_empty_past_tensor(input_meta: Any) -> Any:
        raw_shape = getattr(input_meta, "shape", None)
        raw_type = str(getattr(input_meta, "type", "") or "").lower()
        dims: list[int] = []
        if isinstance(raw_shape, (list, tuple)) and len(raw_shape) >= 2:
            for idx, dim in enumerate(raw_shape):
                if isinstance(dim, int) and dim >= 0:
                    dims.append(1 if (idx == 0 and dim == 0) else dim)
                else:
                    dim_str = str(dim or "").lower()
                    if idx == 0:
                        dims.append(1)
                    elif idx == 2 or any(k in dim_str for k in ("seq", "past", "len")):
                        dims.append(0)
                    else:
                        dims.append(1)
        else:
            dims = [1, 1, 0, 1]

        if _np_mod is not None:
            dtype = _np_mod.float16 if "float16" in raw_type else _np_mod.float32
            return _np_mod.zeros(tuple(dims), dtype=dtype)

        num_heads = dims[1] if len(dims) > 1 and dims[1] > 0 else 1
        return [[[] for _ in range(num_heads)]]

    def predict_phonemes_onnx(
        self,
        text: str,
        *,
        max_length: int = 128,
    ) -> str | None:
        """Run greedy ByT5 2-graph (or Optimum merged KV-cache) ONNX phoneme inference."""
        if (
            self.backend != "onnx_2graph"
            or self.encoder_session is None
            or self.decoder_session is None
        ):
            return None
        if not text or not text.strip():
            return ""

        # ByT5 tokenizer reserves: PAD=0, EOS=1 (</s>), UNK=2 (<unk>), UTF-8 bytes = byte + 3
        enc_tokens = [b + 3 for b in text.encode("utf-8")] + [1]
        enc_input_names = {
            getattr(inp, "name", "") for inp in self.encoder_session.get_inputs()
        }
        enc_feeds: dict[str, Any] = {}
        enc_id_key = (
            "input_ids"
            if "input_ids" in enc_input_names
            else next((n for n in enc_input_names if n), "input_ids")
        )
        enc_feeds[enc_id_key] = self._as_int64_batch([enc_tokens])
        if "attention_mask" in enc_input_names:
            enc_feeds["attention_mask"] = self._as_int64_batch([[1] * len(enc_tokens)])

        enc_outputs = self.encoder_session.run(None, enc_feeds)
        enc_hidden = enc_outputs[0]

        dec_inputs = list(self.decoder_session.get_inputs())
        dec_input_names = {getattr(inp, "name", "") for inp in dec_inputs}
        dec_id_key = (
            "decoder_input_ids" if "decoder_input_ids" in dec_input_names else "input_ids"
        )
        hidden_key = (
            "encoder_hidden_states"
            if "encoder_hidden_states" in dec_input_names
            else "encoder_outputs"
        )

        use_merged_kv_cache = "use_cache_branch" in dec_input_names
        past_inputs: dict[str, Any] = {}
        empty_past: dict[str, Any] = {}
        dec_output_names: list[str] = []
        logits_idx = 0
        if use_merged_kv_cache:
            for inp in dec_inputs:
                name = str(getattr(inp, "name", "") or "")
                if name.startswith(("past_key_values.", "past.")):
                    past_inputs[name] = inp
                    empty_past[name] = self._make_empty_past_tensor(inp)
            get_outputs_fn = getattr(self.decoder_session, "get_outputs", None)
            if callable(get_outputs_fn):
                dec_output_names = [str(getattr(out, "name", "") or "") for out in get_outputs_fn()]
                if "logits" in dec_output_names:
                    logits_idx = dec_output_names.index("logits")

        encoder_kv_cache: dict[str, Any] = {}
        decoder_kv_cache: dict[str, Any] = {}
        dec_ids = [0]

        # Hoist static decode-loop tensors once outside the greedy loop.
        has_enc_attn_mask = "encoder_attention_mask" in dec_input_names
        enc_attn_mask_tensor = (
            self._as_int64_batch([[1] * len(enc_tokens)]) if has_enc_attn_mask else None
        )
        use_cache_false = self._as_bool_1d(False) if use_merged_kv_cache else None
        use_cache_true = self._as_bool_1d(True) if use_merged_kv_cache else None

        for step in range(max(1, int(max_length))):
            step_ids = [dec_ids[-1]] if use_merged_kv_cache else dec_ids
            dec_feeds: dict[str, Any] = {
                dec_id_key: self._as_int64_batch([step_ids]),
                hidden_key: enc_hidden,
            }
            if has_enc_attn_mask:
                dec_feeds["encoder_attention_mask"] = enc_attn_mask_tensor
            if use_merged_kv_cache:
                use_cache = step > 0
                dec_feeds["use_cache_branch"] = use_cache_true if use_cache else use_cache_false
                for past_name in past_inputs:
                    if use_cache and past_name in encoder_kv_cache:
                        dec_feeds[past_name] = encoder_kv_cache[past_name]
                    elif use_cache and past_name in decoder_kv_cache:
                        dec_feeds[past_name] = decoder_kv_cache[past_name]
                    else:
                        dec_feeds[past_name] = empty_past[past_name]

            dec_outputs = self.decoder_session.run(None, dec_feeds)
            logits_root = dec_outputs[logits_idx]
            step_logits = logits_root[0]
            if getattr(step_logits, "ndim", 1) == 2 or (
                len(step_logits) > 0 and hasattr(step_logits[0], "__len__")
            ):
                step_logits = step_logits[-1]

            if _np_mod is not None and isinstance(step_logits, _np_mod.ndarray):
                best_id = int(_np_mod.argmax(step_logits))
            else:
                best_id = max(range(len(step_logits)), key=lambda idx: float(step_logits[idx]))
            if best_id == 1:
                break
            dec_ids.append(best_id)

            if use_merged_kv_cache and dec_output_names:
                for out_name, out_tensor in zip(dec_output_names, dec_outputs, strict=False):
                    if out_name.startswith("present."):
                        suffix = out_name[len("present.") :]
                    elif out_name.startswith("present_key_values."):
                        suffix = out_name[len("present_key_values.") :]
                    else:
                        continue
                    past_key = (
                        f"past.{suffix}"
                        if f"past.{suffix}" in past_inputs
                        else f"past_key_values.{suffix}"
                    )
                    if ".encoder." in out_name:
                        # Optimum merged ByT5 emits valid encoder KV tensors ONLY on Step 0
                        # (use_cache_branch=False); freeze them and never overwrite on Step >= 1!
                        if step == 0:
                            encoder_kv_cache[past_key] = out_tensor
                    else:
                        decoder_kv_cache[past_key] = out_tensor

        out_bytes = bytes(tid - 3 for tid in dec_ids[1:] if 3 <= tid <= 258)
        return out_bytes.decode("utf-8", errors="replace")

    def detect_ambiguous_homographs(
        self,
        text: str,
        *,
        high_risk_only: bool = False,
        pre_normalized: bool = False,
    ) -> list[dict[str, Any]]:
        """Flag bare HomoRich homographs lacking diacritics (U+064E-U+0650) or inline /IPA/."""
        if not text:
            return []

        def _norm_tok(raw_tok: str) -> str:
            no_diac = _ALL_DIACRITICS_RE.sub("", raw_tok)
            return no_diac if pre_normalized else normalize_persian(no_diac)

        findings: list[dict[str, Any]] = []
        tokens = list(re.finditer(r"\S+", text))
        sent_spans, tok_sent_id = _compute_sentence_spans(tokens)
        sent_ctx_cache: dict[int, tuple[dict[int, str], Counter[str]]] = {}
        for idx, match in enumerate(tokens):
            raw = match.group(0)
            # Skip audio tags or IPA markers themselves.
            if (raw.startswith("[") and raw.endswith("]")) or (
                raw.startswith("/") and raw.endswith("/")
            ):
                continue

            stripped = raw.strip(_EDGE_PUNCT)
            if not stripped:
                continue

            # If already disambiguated with Persian short-vowel diacritic, it's not bare.
            if _DISAMBIG_DIACRITICS_RE.search(stripped):
                continue

            # If immediately followed by an inline /IPA/ marker, treat as disambiguated.
            if idx + 1 < len(tokens):
                next_raw = tokens[idx + 1].group(0).strip(_EDGE_PUNCT)
                if (
                    len(next_raw) >= 3
                    and next_raw.startswith("/")
                    and next_raw.endswith("/")
                    and _is_valid_ipa_candidate(next_raw[1:-1])
                ):
                    continue

            base = _norm_tok(stripped)
            entry = HOMORICH_HOMOGRAPHS.get(base)
            if entry is None:
                continue
            if high_risk_only and entry["risk"] != "high":
                continue

            finding: dict[str, Any] = {
                "token": stripped,
                "normalized": base,
                "risk": entry["risk"],
                "start": match.start(),
                "end": match.end(),
                "candidates": list(entry["candidates"]),
            }
            prev_raw = tokens[idx - 1].group(0).strip(_EDGE_PUNCT) if idx > 0 else ""
            next_raw = (
                tokens[idx + 1].group(0).strip(_EDGE_PUNCT) if idx + 1 < len(tokens) else ""
            )
            prev_base = _fold_hamza_alef(_norm_tok(prev_raw)) if prev_raw else ""
            next_base = _fold_hamza_alef(_norm_tok(next_raw)) if next_raw else ""
            rules = _HOMOFAST_CONTEXT_RULES.get(base, ())
            rec_idx: int | None = None
            # Tier 1: ±1 immediate neighbor lookup (fast path)
            if base == "گرم" and prev_base and _PURE_NUM_TOKEN_RE.fullmatch(prev_base):
                rec_idx = 1
            else:
                for side, neighbors, cand_idx in rules:
                    if (side == "left" and prev_base in neighbors) or (
                        side == "right" and next_base in neighbors
                    ):
                        rec_idx = cand_idx
                        break

            # Tier 2: sentence-wide stopword-filtered length-normalized context overlap
            # (precomputed once per sentence in O(N); excludes only the current occurrence).
            if rec_idx is None and rules:
                sid = tok_sent_id[idx]
                cached = sent_ctx_cache.get(sid)
                if cached is None:
                    sent_start, sent_end = sent_spans[sid]
                    norm_by_idx: dict[int, str] = {}
                    counts: Counter[str] = Counter()
                    for j in range(sent_start, sent_end):
                        nt = _fold_hamza_alef(_norm_tok(tokens[j].group(0).strip(_EDGE_PUNCT)))
                        norm_by_idx[j] = nt
                        if nt and nt not in _HOMOFAST_STOPWORDS:
                            counts[nt] += 1
                    cached = (norm_by_idx, counts)
                    sent_ctx_cache[sid] = cached

                norm_by_idx, sent_counts = cached
                cur_norm = norm_by_idx[idx]
                has_other_ctx = len(sent_counts) > 1 or (
                    len(sent_counts) == 1
                    and (cur_norm not in sent_counts or sent_counts[cur_norm] > 1)
                )
                if has_other_ctx:
                    cand_clues: dict[int, set[str]] = {}
                    for _side, neighbors, cand_idx in rules:
                        filtered = set(neighbors) - _HOMOFAST_STOPWORDS
                        if filtered:
                            cand_clues.setdefault(cand_idx, set()).update(filtered)
                    scored: list[tuple[float, int, int]] = []
                    for cand_idx, clues in cand_clues.items():
                        hits = 0
                        for clue in clues:
                            cnt = sent_counts.get(clue, 0)
                            if (cnt > 1) if clue == cur_norm else (cnt > 0):
                                hits += 1
                        if hits > 0:
                            scored.append((hits / float(len(clues)), hits, cand_idx))
                    if scored:
                        scored.sort(reverse=True)
                        if len(scored) == 1 or scored[0][:2] > scored[1][:2]:
                            rec_idx = scored[0][2]

            if rec_idx is not None and 0 <= rec_idx < len(entry["candidates"]):
                finding["recommended"] = dict(entry["candidates"][rec_idx])
            findings.append(finding)

        return findings

    def preserve_explicit_kasra(
        self,
        text: str,
        *,
        processed_text: str | None = None,
    ) -> dict[str, Any]:
        """Verify 100% preservation of explicit kasra (U+0650 / ـِ) during Persian processing."""
        result_text = normalize_persian(text) if processed_text is None else processed_text

        in_count = text.count(KASRA)
        out_count = result_text.count(KASRA)
        kasra_tokens = [tok.strip(_EDGE_PUNCT) for tok in re.split(r"\s+", text) if KASRA in tok]
        preserved = out_count == in_count
        ratio = 1.0 if in_count == 0 else round(out_count / in_count, 4)

        return {
            "text": result_text,
            "input_kasra_count": in_count,
            "output_kasra_count": out_count,
            "preserved": preserved,
            "preservation_ratio": ratio,
            "kasra_tokens": kasra_tokens,
        }

    def _get_ezafe_onnx_session(self) -> Any:
        """Lazily load optional Apache-2.0 ONNX Ezafe session (0 RAM when unset/absent)."""
        if self._ezafe_session is not None or self._ezafe_session_attempted:
            return self._ezafe_session
        self._ezafe_session_attempted = True
        if not self._ezafe_use_onnx or self.ezafe_onnx_path is None or self._ort is None:
            return None
        if not self.ezafe_onnx_path.is_file():
            return None
        try:
            opts = create_onnx_session_options(self._ort)
            self._ezafe_session = self._ort.InferenceSession(
                str(self.ezafe_onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self.session_options = self.session_options or opts
        except Exception:
            self._ezafe_session = None
        return self._ezafe_session

    def _get_ezafe_tokenizer(self) -> Any:
        """Lazily load SentencePiece/HF tokenizer.json for abreza/persian-ezafe-albert."""
        if self._ezafe_tokenizer is not None or self._ezafe_tokenizer_attempted:
            return self._ezafe_tokenizer
        self._ezafe_tokenizer_attempted = True
        tok_path = self.ezafe_tokenizer_path
        if tok_path is None and self.ezafe_onnx_path is not None:
            for cand in (
                self.ezafe_onnx_path.parent / "tokenizer.json",
                self.ezafe_onnx_path.parent.parent / "tokenizer.json",
            ):
                if cand.is_file():
                    tok_path = cand
                    break
        if tok_path is None or not tok_path.is_file():
            return None
        try:
            tok_mod = importlib.import_module("tokenizers")
            tok_cls = getattr(tok_mod, "Tokenizer", None)
            if tok_cls is not None and callable(getattr(tok_cls, "from_file", None)):
                self._ezafe_tokenizer = tok_cls.from_file(str(tok_path))
        except Exception:
            self._ezafe_tokenizer = None
        return self._ezafe_tokenizer

    def _tokenize_ezafe_subwords_with_source(
        self, tokens: list[str]
    ) -> tuple[list[int], list[int], list[int], list[int | None], bool]:
        """Tokenize words via real SentencePiece/HF ``word_ids()`` or deterministic fallback.

        Returns ``(input_ids, attention_mask, token_type_ids, first_subword_idx_per_word,
        used_real_tokenizer)``.
        """
        tok = self._get_ezafe_tokenizer()
        if tok is not None:
            ids: list[int] | None = None
            mask: list[int] | None = None
            type_ids: list[int] | None = None
            raw_word_ids: Sequence[int | None] | None = None

            encode_fn = getattr(tok, "encode", None)
            if callable(encode_fn):
                try:
                    enc = encode_fn(tokens, is_pretokenized=True)
                    enc_ids = getattr(enc, "ids", None)
                    enc_wids = getattr(enc, "word_ids", None)
                    if callable(enc_wids):
                        enc_wids = enc_wids()
                    if enc_ids is not None and enc_wids is not None:
                        ids = [int(x) for x in enc_ids]
                        enc_mask = getattr(enc, "attention_mask", None)
                        mask = (
                            [int(x) for x in enc_mask] if enc_mask is not None else [1] * len(ids)
                        )
                        enc_types = getattr(enc, "type_ids", None)
                        type_ids = (
                            [int(x) for x in enc_types]
                            if enc_types is not None
                            else [0] * len(ids)
                        )
                        raw_word_ids = list(enc_wids)
                except TypeError:
                    pass

            if ids is None and callable(tok):
                batch = tok(tokens, is_split_into_words=True)
                raw_ids = (
                    batch["input_ids"]
                    if isinstance(batch, dict)
                    else getattr(batch, "input_ids", None)
                )
                if raw_ids is not None:
                    # Unwrap single-element batch [[...]] if returned
                    if raw_ids and isinstance(raw_ids[0], list):
                        ids = [int(x) for x in raw_ids[0]]
                    else:
                        ids = [int(x) for x in raw_ids]
                    raw_mask = (
                        batch.get("attention_mask")
                        if isinstance(batch, dict)
                        else getattr(batch, "attention_mask", None)
                    )
                    if raw_mask is not None:
                        flat_mask = (
                            raw_mask[0]
                            if raw_mask and isinstance(raw_mask[0], list)
                            else raw_mask
                        )
                        mask = [int(x) for x in flat_mask]
                    else:
                        mask = [1] * len(ids)
                    raw_types = (
                        batch.get("token_type_ids")
                        if isinstance(batch, dict)
                        else getattr(batch, "token_type_ids", None)
                    )
                    if raw_types is not None:
                        flat_types = (
                            raw_types[0]
                            if raw_types and isinstance(raw_types[0], list)
                            else raw_types
                        )
                        type_ids = [int(x) for x in flat_types]
                    else:
                        type_ids = [0] * len(ids)
                    wids_attr = getattr(batch, "word_ids", None)
                    if callable(wids_attr):
                        raw_word_ids = list(wids_attr())
                    elif isinstance(batch, dict) and "word_ids" in batch:
                        w_raw = batch["word_ids"]
                        raw_word_ids = list(
                            w_raw[0] if w_raw and isinstance(w_raw[0], list) else w_raw
                        )

            if (
                ids is not None
                and mask is not None
                and type_ids is not None
                and raw_word_ids is not None
            ):
                first_subword: list[int | None] = [None] * len(tokens)
                for sub_idx, w_id in enumerate(raw_word_ids):
                    if (
                        w_id is not None
                        and 0 <= int(w_id) < len(tokens)
                        and first_subword[int(w_id)] is None
                    ):
                        first_subword[int(w_id)] = sub_idx
                return ids, mask, type_ids, first_subword, True

        # Deterministic fallback when no SentencePiece/HF tokenizer.json is available.
        fallback_ids = [
            (sum((idx + 1) * ord(ch) for idx, ch in enumerate(word)) % 30000) + 1
            for word in tokens
        ]
        n = len(fallback_ids)
        return fallback_ids, [1] * n, [0] * n, list(range(n)), False

    def _tokenize_ezafe_subwords(
        self, tokens: list[str]
    ) -> tuple[list[int], list[int], list[int], list[int | None]]:
        """Tokenize words via real SentencePiece/HF ``word_ids()`` or deterministic fallback."""
        ids, mask, type_ids, first_subword, _ = self._tokenize_ezafe_subwords_with_source(tokens)
        return ids, mask, type_ids, first_subword

    def _predict_ezafe_onnx_scores(self, tokens: list[str]) -> list[float | None] | None:
        """Run optional ONNX Ezafe scorer returning per-word probabilities (or None per word)."""
        sess = self._get_ezafe_onnx_session()
        if sess is None or len(tokens) < 2:
            return None
        try:
            import math as _math

            in_names = [inp.name for inp in sess.get_inputs()]
            token_ids, mask, type_ids, first_subword, used_real_tokenizer = (
                self._tokenize_ezafe_subwords_with_source(tokens)
            )
            requires_type_ids = any(
                "type" in name.lower() or "segment" in name.lower() for name in in_names
            )
            if not used_real_tokenizer and (
                requires_type_ids or self.ezafe_tokenizer_path is not None
            ):
                # Never feed hashed IDs + synthetic token_type_ids to a BERT/ALBERT Ezafe model.
                return None

            ids_val: Any = [token_ids]
            mask_val: Any = [mask]
            type_val: Any = [type_ids]
            if _np_mod is not None:
                ids_val = _np_mod.asarray([token_ids], dtype=_np_mod.int64)
                mask_val = _np_mod.asarray([mask], dtype=_np_mod.int64)
                type_val = _np_mod.asarray([type_ids], dtype=_np_mod.int64)
            feed = _bind_transformer_inputs(
                in_names,
                ids_val=ids_val,
                mask_val=mask_val,
                type_val=type_val if used_real_tokenizer else None,
            )
            outputs = sess.run(None, feed)
            if not outputs:
                return None
            logits = outputs[0]
            seq_logits = logits[0] if len(logits) == 1 else logits
            scores: list[float | None] = []
            for sub_idx in first_subword:
                if sub_idx is None or sub_idx < 0 or sub_idx >= len(seq_logits):
                    scores.append(None)
                    continue
                row = seq_logits[sub_idx]
                if hasattr(row, "__len__") and len(row) >= 2:
                    l0, l1 = float(row[0]), float(row[1])
                    if not (_math.isfinite(l0) and _math.isfinite(l1)):
                        scores.append(None)
                        continue
                    m = max(l0, l1)
                    e0, e1 = _math.exp(l0 - m), _math.exp(l1 - m)
                    scores.append(e1 / (e0 + e1))
                else:
                    raw_val = float(row[0] if hasattr(row, "__len__") else row)
                    if not _math.isfinite(raw_val):
                        scores.append(None)
                        continue
                    scores.append(1.0 / (1.0 + _math.exp(-max(-30.0, min(30.0, raw_val)))))
            return scores
        except Exception:
            return None

    def predict_ezafe_candidates(
        self, text: str, *, pre_normalized: bool = False
    ) -> list[dict[str, Any]]:
        """Predict Persian ezafe boundary candidates (opt-in ONNX with deterministic fallback)."""
        if not text:
            return []

        cleaned, spans = strip_audio_tags(text)
        base = cleaned if (pre_normalized and not spans) else normalize_persian(cleaned)
        normalized = base.replace(NBSP, " ")
        tokens = [tok for tok in re.split(r"\s+", normalized) if tok]
        onnx_scores = self._predict_ezafe_onnx_scores(tokens)
        candidates: list[dict[str, Any]] = []

        for idx in range(len(tokens) - 1):
            raw_cur = tokens[idx]
            raw_next = tokens[idx + 1]
            if raw_cur.endswith((".", "،", "؛", "!", "؟", ":", "…")):
                continue

            cur = raw_cur.strip(_EDGE_PUNCT)
            nxt = _ALL_DIACRITICS_RE.sub("", raw_next.strip(_EDGE_PUNCT))
            if not cur or not nxt:
                continue

            cur_base = _ALL_DIACRITICS_RE.sub("", cur)
            word_onnx_score = (
                onnx_scores[idx]
                if (onnx_scores is not None and idx < len(onnx_scores))
                else None
            )
            if cur.endswith((KASRA, "\u0647\u0654", f"\u0647{ZWNJ}\u06cc")):
                candidates.append(
                    {
                        "index": idx,
                        "token": cur,
                        "next_token": raw_next.strip(_EDGE_PUNCT),
                        "explicit": True,
                        "suggested_form": cur,
                        "confidence": 1.0,
                        "backend": "onnx_ezafe" if word_onnx_score is not None else "pure_python",
                    }
                )
            elif word_onnx_score is not None:
                prob = word_onnx_score
                if prob >= 0.5 and nxt not in _NON_EZAFE_FOLLOWERS:
                    if cur_base.endswith("ه") and not _is_pronounced_final_heh(cur_base):
                        suggested = f"{cur_base}\u0654"
                    elif cur_base.endswith(("ا", "و")):
                        suggested = f"{cur_base}ی"
                    else:
                        suggested = f"{cur_base}{KASRA}"
                    candidates.append(
                        {
                            "index": idx,
                            "token": cur,
                            "next_token": raw_next.strip(_EDGE_PUNCT),
                            "explicit": False,
                            "suggested_form": suggested,
                            "confidence": round(prob, 4),
                            "backend": "onnx_ezafe",
                        }
                    )
            elif (
                (cur_base in _EZAFE_HEAD_NOUNS or cur_base in _EZAFE_PREPOSITIONS)
                and nxt not in _NON_EZAFE_FOLLOWERS
                and nxt not in _ALL_COMPOUND_LIGHT_VERBS
            ):
                if cur_base.endswith("ه") and not _is_pronounced_final_heh(cur_base):
                    suggested = f"{cur_base}\u0654"
                elif cur_base.endswith(("ا", "و")):
                    suggested = f"{cur_base}ی"
                else:
                    suggested = f"{cur_base}{KASRA}"
                confidence = 0.97 if cur_base in _EZAFE_PREPOSITIONS else 0.82
                candidates.append(
                    {
                        "index": idx,
                        "token": cur,
                        "next_token": raw_next.strip(_EDGE_PUNCT),
                        "explicit": False,
                        "suggested_form": suggested,
                        "confidence": confidence,
                        "backend": "pure_python",
                    }
                )

        return candidates


# ---------------------------------------------------------------------------
# ParsiNorm TTS Verbalizer (pure-Python, ZWNJ-preserving, tts_text-only)
# ---------------------------------------------------------------------------

_ONES: dict[int, str] = {
    0: "صفر",
    1: "یک",
    2: "دو",
    3: "سه",
    4: "چهار",
    5: "پنج",
    6: "شش",
    7: "هفت",
    8: "هشت",
    9: "نه",
}

_TEENS: dict[int, str] = {
    10: "ده",
    11: "یازده",
    12: "دوازده",
    13: "سیزده",
    14: "چهارده",
    15: "پانزده",
    16: "شانزده",
    17: "هفده",
    18: "هجده",
    19: "نوزده",
}

_TENS: dict[int, str] = {
    20: "بیست",
    30: "سی",
    40: "چهل",
    50: "پنجاه",
    60: "شصت",
    70: "هفتاد",
    80: "هشتاد",
    90: "نود",
}

_HUNDREDS: dict[int, str] = {
    100: "صد",
    200: "دویست",
    300: "سیصد",
    400: "چهارصد",
    500: "پانصد",
    600: "ششصد",
    700: "هفتصد",
    800: "هشتصد",
    900: "نهصد",
}

_SCALES: tuple[tuple[int, str], ...] = (
    (1_000_000_000, "میلیارد"),
    (1_000_000, "میلیون"),
    (1_000, "هزار"),
)

_JALALI_MONTHS: dict[int, str] = {
    1: "فروردین",
    2: "اردیبهشت",
    3: "خرداد",
    4: "تیر",
    5: "مرداد",
    6: "شهریور",
    7: "مهر",
    8: "آبان",
    9: "آذر",
    10: "دی",
    11: "بهمن",
    12: "اسفند",
}

_GREGORIAN_MONTHS: dict[int, str] = {
    1: "ژانویه",
    2: "فوریه",
    3: "مارس",
    4: "آوریل",
    5: "مه",
    6: "ژوئن",
    7: "ژوئیه",
    8: "اوت",
    9: "سپتامبر",
    10: "اکتبر",
    11: "نوامبر",
    12: "دسامبر",
}

_NUM_CHARS = r"[0-9۰-۹٠-٩]"
_NUM_BOUNDARY = r"(?<![0-9۰-۹٠-٩.,٬٫،])"
_SEP_NUM = rf"{_NUM_CHARS}+(?:[,٬،]{_NUM_CHARS}{{3}}(?!{_NUM_CHARS}))*(?:[.٫]{_NUM_CHARS}+)?"

_DATE_RE = re.compile(
    rf"(?<!\d)({_NUM_CHARS}{{4}})([/-])({_NUM_CHARS}{{1,2}})\2({_NUM_CHARS}{{1,2}})(?!\d)"
)
_TIME_RE = re.compile(
    rf"(?<![0-9۰-۹٠-٩:])({_NUM_CHARS}{{1,2}}):({_NUM_CHARS}{{2}})(?::({_NUM_CHARS}{{2}}))?(?![0-9۰-۹٠-٩:])"
)
_ALWAYS_ON_RE = re.compile(
    r"(?<![0-9۰-۹٠-٩/])(?:24|۲۴)/(?:7|۷)(?![0-9۰-۹٠-٩/])"
)
_SEMVER_RE = re.compile(
    rf"(?<![A-Za-z0-9۰-۹٠-٩.])([vV])?({_NUM_CHARS}{{1,4}})\.({_NUM_CHARS}{{1,4}})\.({_NUM_CHARS}{{1,4}})"
    rf"(?![A-Za-z0-9۰-۹٠-٩.])"
)
_RANGE_RE = re.compile(
    rf"{_NUM_BOUNDARY}(?<![A-Za-z_/:.\-])"
    rf"({_SEP_NUM})(?:\s*[-–]\s*|—)({_SEP_NUM})"
    rf"(?![0-9۰-۹٠-٩\-]|[.,٬٫،]{_NUM_CHARS})"
    rf"(?:\s*(°\s*[CcFf](?![A-Za-z])|[%٪]|(?:(?i:km/h|khz|hz|ms|mm|cm|km|kg|gb|mb|tb|fps|px)|m)(?![A-Za-z])|[KkM](?![A-Za-z])))?"
)
_TEMP_RE = re.compile(rf"{_NUM_BOUNDARY}([+\-−]?{_SEP_NUM})\s*°\s*([CcFf])(?![A-Za-z])")
_CURRENCY_PREFIX_RE = re.compile(rf"([$€£])\s*({_SEP_NUM})")
_CURRENCY_SUFFIX_RE = re.compile(rf"{_NUM_BOUNDARY}({_SEP_NUM})\s*([$€£])")
_CURRENCY_WORD_RE = re.compile(
    rf"{_NUM_BOUNDARY}({_SEP_NUM})\s+(دلار|یورو|پوند|تومان|تومن|ریال)\b"
)
_PERCENT_RE = re.compile(rf"{_NUM_BOUNDARY}([+\-−]?{_SEP_NUM})\s*([%٪])")
_NUM_UNIT_RE = re.compile(
    rf"{_NUM_BOUNDARY}(?<![\w.])((?:(?<![0-9۰-۹٠-٩])[+\-−])?{_SEP_NUM})\s*"
    rf"((?i:km/h|khz|hz|ms|mm|cm|km|kg|gb|mb|tb|fps|px)|m)(?![A-Za-z])"
)
_COMPACT_KM_RE = re.compile(
    rf"{_NUM_BOUNDARY}(?<![A-Za-z0-9۰-۹٠-٩_.])((?:(?<![0-9۰-۹٠-٩])[+\-−])?{_SEP_NUM})([KkM])(?![A-Za-z])"
)
_MULTIPLIER_RE = re.compile(
    rf"{_NUM_BOUNDARY}(?<![A-Za-z_/:.\-])({_SEP_NUM})[xX×](?![A-Za-z0-9۰-۹٠-٩])"
)
_SUPERLATIVE_ORDINAL_FA_RE = re.compile(
    rf"(?<![0-9۰-۹٠-٩.])({_NUM_CHARS}+){ZWNJ}?(?:امین|مین)(?![\u0621-\u06cc])"
)
_ORDINAL_FA_RE = re.compile(
    rf"(?<![0-9۰-۹٠-٩.])({_NUM_CHARS}+){ZWNJ}?(?:ام|م)(?![\u0621-\u06cc])"
)
_STANDALONE_NUM_RE = re.compile(
    rf"(?<![A-Za-z0-9۰-۹٠-٩_/:.\-\u0621-\u06cc])"
    rf"([+\-−]?{_SEP_NUM})"
    rf"(?![A-Za-z0-9۰-۹٠-٩_/:\u0621-\u06cc]|[.٫]{_NUM_CHARS})"
)

_SYMBOL_TO_CURRENCY: dict[str, str] = {
    "$": "دلار",
    "€": "یورو",
    "£": "پوند",
}

_UNIT_TO_PERSIAN: dict[str, str] = {
    "km/h": "کیلومتر بر ساعت",
    "khz": "کیلوهرتز",
    "hz": "هرتز",
    "ms": f"میلی{ZWNJ}ثانیه",
    "mm": f"میلی{ZWNJ}متر",
    "cm": f"سانتی{ZWNJ}متر",
    "km": "کیلومتر",
    "m": "متر",
    "kg": "کیلوگرم",
    "gb": "گیگابایت",
    "mb": "مگابایت",
    "tb": "ترابایت",
    "fps": "فریم بر ثانیه",
    "px": "پیکسل",
}

_ABBREV_EXACT_MAP: dict[str, str] = {
    "AI": "ای آی",
    "API": "ای پی آی",
    "CPU": "سی پی یو",
    "GPU": "جی پی یو",
    "RAM": "رم",
    "FPS": "فریم بر ثانیه",
    "USD": "دلار",
    "EUR": "یورو",
    "IRR": "ریال",
    "IRT": "تومان",
    "VPN": f"وی{ZWNJ}پی{ZWNJ}ان",
    "iOS": f"آی{ZWNJ}او{ZWNJ}اس",
    "GPT": f"جی{ZWNJ}پی{ZWNJ}تی",
    "SQL": f"اس{ZWNJ}کیو{ZWNJ}ال",
    "LLM": f"ال{ZWNJ}ال{ZWNJ}ام",
    "TTS": f"تی{ZWNJ}تی{ZWNJ}اس",
    "UI": f"یو{ZWNJ}آی",
    "UX": f"یو{ZWNJ}ایکس",
    "URL": f"یو{ZWNJ}آر{ZWNJ}ال",
}

_ABBREV_ICASE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ic_youtube", "(?i:YouTube)", "یوتیوب"),
    ("ic_python", "(?i:Python)", "پایتون"),
    ("ic_github", "(?i:GitHub)", f"گیت{ZWNJ}هاب"),
    ("ic_ffmpeg", "(?i:FFmpeg)", f"اف{ZWNJ}اف{ZWNJ}امپگ"),
    ("ic_docker", "(?i:Docker)", "داکر"),
    ("ic_iphone", "(?i:iPhone)", "آیفون"),
    ("ic_shorts", "(?i:Shorts)", "شورتس"),
    ("ic_wifi", "(?i:Wi-?Fi)", f"وای{ZWNJ}فای"),
    ("ic_cloud", "(?i:Cloud)", "کلاود"),
    ("ic_json", "(?i:JSON)", "جیسون"),
    ("ic_saas", "(?i:SaaS)", "سَس"),
)
_ABBREV_GROUP_REPLACEMENTS: dict[str, str] = {
    group_name: replacement for group_name, _, replacement in _ABBREV_ICASE_SPECS
}
_ABBREV_ICASE_MAP: dict[str, str] = {
    "iphone": "آیفون",
    "wifi": f"وای{ZWNJ}فای",
    "docker": "داکر",
    "python": "پایتون",
    "github": f"گیت{ZWNJ}هاب",
    "ffmpeg": f"اف{ZWNJ}اف{ZWNJ}امپگ",
    "json": "جیسون",
    "saas": "سَس",
    "shorts": "شورتس",
    "youtube": "یوتیوب",
    "cloud": "کلاود",
}

_LATIN_EXACT_ALTS: tuple[str, ...] = (
    "API",
    "CPU",
    "GPU",
    "RAM",
    "FPS",
    "USD",
    "EUR",
    "IRR",
    "IRT",
    "VPN",
    "iOS",
    "GPT",
    "SQL",
    "LLM",
    "TTS",
    "URL",
    "AI",
    "UI",
    "UX",
)
# Single precompiled longest-first alternation regex replacing 32 sequential regex passes.
# Named groups per case-insensitive alternative ensure Unicode case-folds (e.g. ıPhone, ſhorts)
# resolve directly to their matched alternative's replacement without KeyError.
_LATIN_ABBREV_ALTS: tuple[str, ...] = (
    *(f"(?P<{group_name}>{pattern})" for group_name, pattern, _ in _ABBREV_ICASE_SPECS),
    "(?P<lat_exact>" + "|".join(_LATIN_EXACT_ALTS) + ")",
)
_ABBREV_SINGLE_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    + "|".join(_LATIN_ABBREV_ALTS)
    + r")(?![A-Za-z])"
    + r"|(?<!\w)(?P<hs>ه\u200d?\.ش\.?)(?!\w)"
)
# Runs AFTER the Latin pass so "د. AI" -> "د. ای آی" -> "دکتر ای آی".
_DR_TITLE_RE = re.compile(r"(?<!\w)د\.\s+(?=[\u0621-\u06cc])")


def _to_ascii_digits(raw: str) -> str:
    return (
        raw.translate(_PERSIAN_AND_ARABIC_TO_ASCII)
        .replace(",", "")
        .replace("٬", "")
        .replace("،", "")
        .replace("٫", ".")
    )


def persian_int_to_words(value: int) -> str:
    """Convert an integer to natural spoken Persian words."""
    if value < 0:
        return f"منفی {persian_int_to_words(-value)}"
    if value < 10:
        return _ONES[value]
    if value < 20:
        return _TEENS[value]
    if value < 100:
        tens, rem = divmod(value, 10)
        base = _TENS[tens * 10]
        return f"{base} و {_ONES[rem]}" if rem else base
    if value < 1000:
        hundreds, rem = divmod(value, 100)
        base = _HUNDREDS[hundreds * 100]
        return f"{base} و {persian_int_to_words(rem)}" if rem else base

    parts: list[str] = []
    rem = value
    for scale_val, scale_name in _SCALES:
        if rem >= scale_val:
            q, rem = divmod(rem, scale_val)
            if scale_val == 1_000 and q == 1:
                parts.append(scale_name)
            else:
                parts.append(f"{persian_int_to_words(q)} {scale_name}")
    if rem:
        parts.append(persian_int_to_words(rem))
    return " و ".join(parts)


def persian_number_to_words(raw_number: str) -> str:
    """Convert an integer or decimal (ASCII/Persian/Arabic digits, optional sign) to Persian."""
    cleaned = _to_ascii_digits(raw_number.strip())
    sign_prefix = ""
    if cleaned.startswith(("-", "−")):
        sign_prefix = "منفی "
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        sign_prefix = "مثبت "
        cleaned = cleaned[1:]

    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        if len(int_part) > 15 or len(frac_part) > 12:
            return raw_number
        int_words = persian_int_to_words(int(int_part or "0"))
        frac_val = int(frac_part) if frac_part else 0
        if frac_part.startswith("0") and frac_val > 0:
            frac_words = " ".join(_ONES[int(ch)] for ch in frac_part)
        else:
            frac_words = persian_int_to_words(frac_val)
        return f"{sign_prefix}{int_words} ممیز {frac_words}"

    if len(cleaned) > 15:
        return raw_number
    return f"{sign_prefix}{persian_int_to_words(int(cleaned))}"


def _persian_ordinal_day(day: int) -> str:
    if day == 1:
        return "یکم"
    if day == 2:
        return "دوم"
    if day == 3:
        return "سوم"
    if day == 30:
        return f"سی{ZWNJ}ام"
    words = persian_int_to_words(day)
    if words.endswith("سه"):
        return words[:-2] + "سوم"
    return f"{words}م"


def _persian_ordinal(value: int) -> str:
    if value == 1:
        return "اول"
    if value == 2:
        return "دوم"
    if value == 3:
        return "سوم"
    if value == 30:
        return f"سی{ZWNJ}ام"
    words = persian_int_to_words(value)
    if words.endswith("سه"):
        return words[:-2] + "سوم"
    if words.endswith("ی"):
        return f"{words}{ZWNJ}ام"
    return f"{words}م"


def _persian_superlative_ordinal(value: int) -> str:
    return f"{_persian_ordinal(value)}ین"


def _sub_all_abbreviations(text: str) -> str:
    """Substitute all Latin abbreviations/loanwords first, then expand Persian titles (د.)."""

    def _repl(match: re.Match[str]) -> str:
        group = match.lastgroup
        if group == "hs":
            return "هجری شمسی"
        if group == "lat_exact":
            replacement = _ABBREV_EXACT_MAP[match.group("lat_exact")]
        else:
            assert group is not None
            replacement = _ABBREV_GROUP_REPLACEMENTS[group]
        if replacement.endswith(("ا", "و", "ی", "ه")) and text[match.end() :].startswith(
            ("های", "ها", "ی")
        ):
            return f"{replacement}{ZWNJ}"
        return replacement

    out = _ABBREV_SINGLE_RE.sub(_repl, text)
    if "د." in out:
        out = _DR_TITLE_RE.sub("دکتر ", out)
    return out


class ParsiNormTtsVerbalizer:
    """Deterministic Persian TTS verbalizer for dates, times, currency, %, temp, abbreviations.

    CRITICAL INVARIANTS:
    - Operates ONLY on tts_text.
    - NEVER strips ZWNJ (U+200C).
    - NEVER mutates display_text.
    """

    def verbalize(self, tts_text: str) -> str:
        """Return a new spoken-Persian string for tts_text while preserving ZWNJ and audio tags."""
        if not tts_text:
            return ""

        # Protect [audio tags] and /IPA/ markers with unpredictable per-call PRNG nonce.
        protected: dict[str, str] = {}
        sentinel = _make_unique_alpha_sentinel(tts_text, prefix="\ue200")

        def _protect_tag(match: re.Match[str]) -> str:
            raw = match.group(0)
            if match.group("ipa") is not None and not _is_valid_ipa_candidate(raw[1:-1]):
                return raw
            key = f"\ue200{sentinel}{_alpha_index(len(protected))}\ue201"
            protected[key] = raw
            return key

        out = _COMBINED_TAG_RE.sub(_protect_tag, tts_text)

        has_digits = _has_any_digit(out)
        if has_digits:
            # 1. Dates: 1405/09/21 or ۱۴۰۵/۰۹/۲۱ (Jalali & Gregorian)
            def _replace_date(match: re.Match[str]) -> str:
                year = int(_to_ascii_digits(match.group(1)))
                month = int(_to_ascii_digits(match.group(3)))
                day = int(_to_ascii_digits(match.group(4)))
                if not (1 <= month <= 12 and 1 <= day <= 31):
                    return match.group(0)
                if 1300 <= year <= 1599:
                    month_name = _JALALI_MONTHS[month]
                elif 1900 <= year <= 2199:
                    month_name = _GREGORIAN_MONTHS[month]
                else:
                    return match.group(0)
                return f"{_persian_ordinal_day(day)} {month_name} {persian_int_to_words(year)}"

            out = _DATE_RE.sub(_replace_date, out)

            # 2. Times: 14:30 / ۱۴:۳۰ / 14:30:45
            def _replace_time(match: re.Match[str]) -> str:
                hour = int(_to_ascii_digits(match.group(1)))
                minute = int(_to_ascii_digits(match.group(2)))
                sec_raw = match.group(3)
                second = int(_to_ascii_digits(sec_raw)) if sec_raw is not None else None
                if not (0 <= hour <= 23 and 0 <= minute <= 59) or (
                    second is not None and not (0 <= second <= 59)
                ):
                    return match.group(0)
                prefix_before = out[: match.start()].rstrip()
                has_saat = prefix_before.endswith("ساعت")
                saat_prefix = "" if has_saat else "ساعت "
                hour_words = persian_int_to_words(hour)
                parts = [f"{saat_prefix}{hour_words}"]
                if minute > 0:
                    parts.append(f"{persian_int_to_words(minute)} دقیقه")
                if second is not None and second > 0:
                    parts.append(f"{persian_int_to_words(second)} ثانیه")
                return " و ".join(parts)

            out = _TIME_RE.sub(_replace_time, out)

            # 2b. Compact Shorts 24/7 & semantic versions (v1.0.0 / 2.5.1)
            out = _ALWAYS_ON_RE.sub("بیست و چهار هفت", out)

            def _replace_semver(match: re.Match[str]) -> str:
                prefix_before = out[: match.start()].rstrip()
                has_noskhe = prefix_before.endswith(("نسخه", "نسخهٔ", f"نسخه{ZWNJ}ی", "ورژن"))
                ver_prefix = "" if has_noskhe else "نسخه "
                p1 = persian_int_to_words(int(_to_ascii_digits(match.group(2))))
                p2 = persian_int_to_words(int(_to_ascii_digits(match.group(3))))
                p3 = persian_int_to_words(int(_to_ascii_digits(match.group(4))))
                return f"{ver_prefix}{p1} نقطه {p2} نقطه {p3}"

            out = _SEMVER_RE.sub(_replace_semver, out)

            # 2c. Numeric ranges BEFORE temp / percent / units / standalone numbers
            def _replace_range(match: re.Match[str]) -> str:
                left_w = persian_number_to_words(match.group(1))
                right_w = persian_number_to_words(match.group(2))
                suffix = match.group(3)
                tail = out[match.end() :]
                join_space = " " if tail and ("\u0621" <= tail[0] <= "\u06cc") else ""
                if not suffix:
                    return f"{left_w} تا {right_w}{join_space}"
                if suffix.startswith("°"):
                    scale = (
                        f"سانتی{ZWNJ}گراد" if suffix.strip().lower().endswith("c") else "فارنهایت"
                    )
                    return f"{left_w} تا {right_w} درجه {scale}{join_space}"
                if suffix in {"%", "٪"}:
                    return f"{left_w} تا {right_w} درصد{join_space}"
                if suffix in {"K", "k"}:
                    return f"{left_w} تا {right_w} هزار{join_space}"
                if suffix == "M":
                    return f"{left_w} تا {right_w} میلیون{join_space}"
                unit_fa = _UNIT_TO_PERSIAN.get(suffix.lower(), suffix)
                return f"{left_w} تا {right_w} {unit_fa}{join_space}"

            out = _RANGE_RE.sub(_replace_range, out)

            # 3. Temperatures: -5°C, 37°C, 72°F
            def _replace_temp(match: re.Match[str]) -> str:
                num_words = persian_number_to_words(match.group(1))
                scale = (
                    f"سانتی{ZWNJ}گراد" if match.group(2).lower() == "c" else "فارنهایت"
                )
                return f"{num_words} درجه {scale}"

            out = _TEMP_RE.sub(_replace_temp, out)

            # 4. Currencies: $50, 50$, €20, ۵۰ دلار, ۲۰۰ تومان, ۱،۲۵۰،۰۰۰ تومان
            out = _CURRENCY_PREFIX_RE.sub(
                lambda m: (
                    f"{persian_number_to_words(m.group(2))} {_SYMBOL_TO_CURRENCY[m.group(1)]}"
                ),
                out,
            )
            out = _CURRENCY_SUFFIX_RE.sub(
                lambda m: (
                    f"{persian_number_to_words(m.group(1))} {_SYMBOL_TO_CURRENCY[m.group(2)]}"
                ),
                out,
            )
            out = _CURRENCY_WORD_RE.sub(
                lambda m: f"{persian_number_to_words(m.group(1))} {m.group(2)}",
                out,
            )

            # 5. Percentages: 45%, ۴۵٪
            out = _PERCENT_RE.sub(
                lambda m: f"{persian_number_to_words(m.group(1))} درصد",
                out,
            )

            # 6. Number + measurement unit (5mm, 120km/h, 16GB, 100ms, 48kHz, 1080px)
            out = _NUM_UNIT_RE.sub(
                lambda m: (
                    f"{persian_number_to_words(m.group(1))} "
                    f"{_UNIT_TO_PERSIAN[m.group(2).lower()]}"
                ),
                out,
            )

            # 6b. Compact K/M shorthand (10K -> ده هزار, 10Kتومان -> ده هزار تومان)
            def _replace_compact_km(match: re.Match[str]) -> str:
                tail = out[match.end() :]
                join_space = " " if tail and ("\u0621" <= tail[0] <= "\u06cc") else ""
                scale = "هزار" if match.group(2).lower() == "k" else "میلیون"
                return f"{persian_number_to_words(match.group(1))} {scale}{join_space}"

            out = _COMPACT_KM_RE.sub(_replace_compact_km, out)

            # 6c. Multipliers (3x / ۱۰x -> سه برابر / ده برابر)
            def _replace_multiplier(match: re.Match[str]) -> str:
                tail = out[match.end() :]
                join_space = " " if tail and ("\u0621" <= tail[0] <= "\u06cc") else ""
                return f"{persian_number_to_words(match.group(1))} برابر{join_space}"

            out = _MULTIPLIER_RE.sub(_replace_multiplier, out)

            # 6d. Persian superlative & regular ordinal digits
            def _replace_superlative_ordinal(match: re.Match[str]) -> str:
                digits = _to_ascii_digits(match.group(1))
                if len(digits) > 15:
                    return match.group(0)
                return _persian_superlative_ordinal(int(digits))

            def _replace_ordinal(match: re.Match[str]) -> str:
                digits = _to_ascii_digits(match.group(1))
                if len(digits) > 15:
                    return match.group(0)
                return _persian_ordinal(int(digits))

            out = _SUPERLATIVE_ORDINAL_FA_RE.sub(_replace_superlative_ordinal, out)
            out = _ORDINAL_FA_RE.sub(_replace_ordinal, out)

        # 7. Spoken abbreviations & Shorts tech loanword aliases (1 compiled pass)
        if "\u0640" in out:
            out = _KASHIDA_LATIN_RE.sub("", out)
        out = _sub_all_abbreviations(out)

        # 8. Remaining standalone integers/decimals (tts_text only, after all typed entities)
        if has_digits and _has_any_digit(out):
            out = _STANDALONE_NUM_RE.sub(
                lambda m: persian_number_to_words(m.group(1)),
                out,
            )

        # 9. Closed-set unambiguous Tanwin adverb restoration (tts_text only)
        out = _TANWIN_RE.sub(lambda m: _TANWIN_ADVERBS[m.group(1)], out)

        # Restore all protected [audio tags] and /IPA/ markers in a single O(N) pass.
        if protected:
            out = _RESTORE_VERB_RE.sub(lambda m: protected.get(m.group(0), m.group(0)), out)

        # Collapse accidental double ASCII spaces without touching ZWNJ or NBSP.
        out = _MULTI_ASCII_SPACE_RE.sub(" ", out)
        return out.strip(" \t")


class PersianTextPipeline:
    """Unified Persian text preparation pipeline combining normalizer, G2P, verbalizer & tones."""

    def __init__(
        self,
        *,
        normalizer: ShekarNormalizerAdapter | None = None,
        g2p: PersianG2pTinyAdapter | None = None,
        verbalizer: ParsiNormTtsVerbalizer | None = None,
    ) -> None:
        self.normalizer = normalizer or ShekarNormalizerAdapter()
        self.g2p = g2p or PersianG2pTinyAdapter()
        self.verbalizer = verbalizer or ParsiNormTtsVerbalizer()

    def prepare(
        self,
        display_text: str,
        tts_text: str | None = None,
        *,
        tone_id: str = "conversational_tehrani",
        normalize_display: bool = True,
        convert_digits_to_persian: bool = False,
    ) -> tuple[str, str, dict[str, Any]]:
        """Prepare dual (display_text, tts_text, report) without mutating display via verbalizer."""
        preset = get_tone_preset(tone_id)

        prepared_display = (
            self.normalizer.normalize(
                display_text,
                convert_digits_to_persian=convert_digits_to_persian,
            )
            if normalize_display
            else display_text
        )

        if tts_text is None and normalize_display and not convert_digits_to_persian:
            raw_tts_source = prepared_display
            normalized_tts = prepared_display
        else:
            raw_tts_source = tts_text if tts_text is not None else prepared_display
            normalized_tts = self.normalizer.normalize(raw_tts_source)
        prepared_tts = self.verbalizer.verbalize(normalized_tts)

        in_zwnj = raw_tts_source.count(ZWNJ)
        out_zwnj = prepared_tts.count(ZWNJ)

        informality = self.normalizer.classify_informality(
            prepared_display,
            pre_normalized=normalize_display,
        )
        register_check = check_tone_register_consistency(prepared_display, preset.id)
        protected_spans = self.normalizer.find_protected_line_spans(
            prepared_display,
            pre_normalized=normalize_display,
        )
        homographs = self.g2p.detect_ambiguous_homographs(
            prepared_tts,
            pre_normalized=True,
        )
        ezafe_candidates = self.g2p.predict_ezafe_candidates(
            prepared_tts,
            pre_normalized=False,
        )
        kasra_check = self.g2p.preserve_explicit_kasra(
            raw_tts_source,
            processed_text=prepared_tts,
        )
        estimated_duration_ms = estimate_tone_duration_ms(prepared_tts, tone_id=preset.id)

        report: dict[str, Any] = {
            "tone_id": preset.id,
            "tone_register": preset.register,
            "target_wpm": preset.target_wpm,
            "max_cps": preset.max_cps,
            "model_id": preset.model_id,
            "stability": preset.stability,
            "informality": informality,
            "register_consistency": register_check,
            "protected_spans": protected_spans,
            "homographs": homographs,
            "ezafe_candidates": ezafe_candidates,
            "kasra_preservation": kasra_check,
            "estimated_duration_ms": estimated_duration_ms,
            "zwnj_preserved": out_zwnj >= in_zwnj,
            "display_mutated_by_verbalizer": False,
        }
        return prepared_display, prepared_tts, report


# ---------------------------------------------------------------------------
# Persian ASR Normalization, WER & CER Scoring (relocated from elevenlabs_qa_scribe)
# ---------------------------------------------------------------------------

_WER_PUNCT_RE = re.compile(r"[.,،؛!؟:?…\"'«»()\[\]{}<>/\\|~`@#$%^&*+=\-–—_]+")
_ASR_DIGIT_TABLE = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ASR_CHAR_FOLD_TABLE = str.maketrans(
    {
        "آ": "ا",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
        "ئ": "ی",
        "ة": "ه",
        "ۀ": "ه",
    }
)
_ASR_PREFIX_CLITIC_RE = re.compile(r"(?<![\u0600-\u06ff])((?:بر)?ن?می)\s+(?=[\u0600-\u06ff])")
_ASR_SUFFIX_CLITIC_RE = re.compile(
    r"(?<=[\u0600-\u06ff]{2})\s+(ها(?:ی(?:ی|م|ت|ش|مان|تان|شان)?)?|تر(?:ین)?)(?![\u0600-\u06ff])"
)
_CER_STRIP_RE = re.compile(rf"[\s{ZWNJ}]+")
_ASR_VERBALIZER = ParsiNormTtsVerbalizer()


def _normalize_persian_asr(text: str, *, verbalize_numbers: bool = True) -> str:
    """Symmetric Persian ASR normalizer folding digits, Hamza/Alef/Heh, ZWNJ & split clitics."""
    if not text:
        return ""
    stripped, _ = strip_audio_tags(text)
    out = normalize_persian(stripped).replace(NBSP, " ")
    out = out.translate(_ASR_DIGIT_TABLE)
    if verbalize_numbers:
        out = _ASR_VERBALIZER.verbalize(out)
    out = _ALL_DIACRITICS_RE.sub("", out)
    out = out.translate(_ASR_CHAR_FOLD_TABLE)
    out = _WER_PUNCT_RE.sub(" ", out).lower()
    out = out.replace(ZWNJ, "")
    out = _ASR_PREFIX_CLITIC_RE.sub(r"\1", out)
    out = _ASR_SUFFIX_CLITIC_RE.sub(r"\1", out)
    return " ".join(out.split())


def _levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance in O(min(len(a), len(b))) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, a_item in enumerate(seq_a, start=1):
        curr = [i]
        for j, b_item in enumerate(seq_b, start=1):
            cost = 0 if a_item == b_item else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _tokenize_persian_for_wer(text: str) -> list[str]:
    """Normalize Persian text, strip audio/IPA tags, diacritics, and punctuation into words."""
    if not text:
        return []
    stripped, _ = strip_audio_tags(text)
    normalized = normalize_persian(stripped).replace(NBSP, " ")
    no_diacritics = _ALL_DIACRITICS_RE.sub("", normalized)
    no_punct = _WER_PUNCT_RE.sub(" ", no_diacritics).lower()
    return [tok for tok in no_punct.split() if tok]


def compute_persian_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute strict Persian WER plus normalized ASR WER and CER."""
    ref_words = _tokenize_persian_for_wer(reference)
    hyp_words = _tokenize_persian_for_wer(hypothesis)

    norm_ref = _normalize_persian_asr(reference)
    norm_hyp = _normalize_persian_asr(hypothesis)
    norm_ref_words = norm_ref.split()
    norm_hyp_words = norm_hyp.split()
    if not norm_ref_words:
        wer_normalized = 0.0 if not norm_hyp_words else 1.0
    else:
        wer_normalized = round(
            _levenshtein_distance(norm_ref_words, norm_hyp_words) / float(len(norm_ref_words)),
            6,
        )

    ref_chars = _CER_STRIP_RE.sub("", norm_ref)
    hyp_chars = _CER_STRIP_RE.sub("", norm_hyp)
    if not ref_chars:
        cer = 0.0 if not hyp_chars else 1.0
    else:
        cer = round(_levenshtein_distance(ref_chars, hyp_chars) / float(len(ref_chars)), 6)

    m = len(ref_words)
    n = len(hyp_words)

    if m == 0:
        return {
            "wer": 0.0 if n == 0 else 1.0,
            "wer_normalized": wer_normalized,
            "cer": cer,
            "substitutions": 0,
            "deletions": 0,
            "insertions": n,
            "ref_words": 0,
            "hyp_words": n,
        }

    # dp[i][j] = (distance, op) where op in {'M', 'S', 'D', 'I'}
    dp: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    ops: list[list[str]] = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        ops[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        ops[0][j] = "I"

    for i in range(1, m + 1):
        r_tok = ref_words[i - 1]
        for j in range(1, n + 1):
            if r_tok == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                ops[i][j] = "M"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    ops[i][j] = "S"
                elif best == del_cost:
                    ops[i][j] = "D"
                else:
                    ops[i][j] = "I"

    substitutions = 0
    deletions = 0
    insertions = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == "M":
            i -= 1
            j -= 1
        elif op == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif op == "D":
            deletions += 1
            i -= 1
        elif op == "I":
            insertions += 1
            j -= 1
        else:
            break

    wer = round((substitutions + deletions + insertions) / float(m), 6)
    return {
        "wer": wer,
        "wer_normalized": wer_normalized,
        "cer": cer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "ref_words": m,
        "hyp_words": n,
    }


# Verified 18 Persian neural-TTS orthography traps from aligh98/tts-director (fa-traps.tsv).
PERSIAN_TTS_DELIVERY_TRAPS: dict[str, dict[str, str]] = {
    "بالاخره": {"kind": "ال", "suggested_tts": "بِلَخَرِه", "note": "bel'akhare, never بِلاخَره"},
    "بالفعل": {"kind": "ال", "suggested_tts": "بِلْفِعْلْ", "note": "belfe'l"},
    "بالعکس": {"kind": "ال", "suggested_tts": "بِلْعَکْسْ", "note": "bel'aks"},
    "بالکل": {"kind": "ال", "suggested_tts": "بِلْکُلْ", "note": "belkol"},
    "بالقوه": {"kind": "ال", "suggested_tts": "بِلْقُوِّه", "note": "belghovve"},
    "علی‌الخصوص": {"kind": "ال", "suggested_tts": "عَلَلْخُصُوصْ", "note": "'alalkhosus"},
    "علی‌الحساب": {"kind": "ال", "suggested_tts": "عَلَلْحِسابْ", "note": "'alalhesab"},
    "علی‌الظاهر": {"kind": "ال", "suggested_tts": "عَلَزّاهِرْ", "note": "'alazzaher"},
    "فی‌الواقع": {"kind": "ال", "suggested_tts": "فِلْواقِعْ", "note": "felvaghe'"},
    "فی‌المثل": {"kind": "ال", "suggested_tts": "فِلْمَثَلْ", "note": "felmasal"},
    "فوق‌العاده": {"kind": "ال", "suggested_tts": "فُوقُلْعادِه", "note": "foghol'ade"},
    "حتی‌الامکان": {"kind": "ال", "suggested_tts": "حَتَّلْاِمْکانْ", "note": "hattalemkan"},
    "بین‌المللی": {"kind": "ال", "suggested_tts": "بِیْنُلْمِلَلی", "note": "beynolmelali"},
    "حتی": {"kind": "ی=ا", "suggested_tts": "حَتّا", "note": "hatta"},
    "موسی": {"kind": "ی=ا", "suggested_tts": "مُوسا", "note": "musa"},
    "عیسی": {"kind": "ی=ا", "suggested_tts": "عیسا", "note": "'isa"},
    "مصطفی": {"kind": "ی=ا", "suggested_tts": "مُصْطَفا", "note": "mostafa"},
    "یحیی": {"kind": "ی=ا", "suggested_tts": "یَحْیا", "note": "yahya"},
}

_TTS_AUDIO_TAG_RE = re.compile(r"\[([^\[\]\r\n]{1,64})\]")
_TTS_STACKED_TAGS_RE = re.compile(r"(?:\[[^\[\]\r\n]{1,64}\]\s*){3,}")
_TTS_PERSIAN_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
_TTS_LAUGHTER_TEXT_RE = re.compile(r"(?:هاها+|ههه+|خخخ+)")
_TTS_STRETCHED_VOWEL_RE = re.compile(r"([اآوی])\1{2,}")
_TTS_SENTENCE_SPLIT_RE = re.compile(r"[.!?؟؛\n]+")
_TTS_STAGING_TAGS: frozenset[str] = frozenset(
    {"music", "intro", "outro", "sfx", "bgm", "sound", "applause_track", "transition"}
)
_TTS_BROKEN_ALEF_RESPELLINGS: dict[str, str] = {
    "بِلاخَره": "بِلَخَرِه",
    "بلاخره": "بِلَخَرِه",
    "بِلاخَرِه": "بِلَخَرِه",
}


def lint_persian_tts_delivery(
    tts_text: str,
    *,
    display_text: str | None = None,
    duration_s: float | None = None,
    max_tags_per_sentence: float = 0.3,
    error_tags_per_sentence: float = 0.5,
    target_cps: float = 9.6,
) -> dict[str, Any]:
    """Zero-credit pre-spend Persian ElevenLabs delivery & trap linter (aligh98/tts-director).

    Checks:
      1. 18 verified Arabic-article ``ال`` and final ``ی=ا`` orthography traps.
      2. Persian Alef vowel-length respelling traps (e.g. ``بِلاخَره`` vs ``بِلَخَرِه``).
      3. Audio-tag density (warn > 0.3 / error > 0.5 tags/sentence), 3+ stacked tags,
         staging tags (``[music]``/``[intro]``), and non-English Persian-script ``[tags]``.
      4. Written laughter (``هاها``/``ههه``/``خخخ``) and stretched vowels (``وااای``).
      5. Persian ElevenLabs speaking-rate baseline (9.6 chars/s).
    """
    text = str(tts_text or "")
    errors: list[str] = []
    warnings: list[str] = []
    traps: list[dict[str, str]] = []

    # Match complete Persian lexical tokens (never substring matches like موسی inside موسیقی),
    # while accepting both ZWNJ and space variants for multi-part Arabic-article traps.
    norm_space = text.replace("\u200c", " ")
    for word, meta in PERSIAN_TTS_DELIVERY_TRAPS.items():
        alt = word.replace("\u200c", " ")
        word_pat = re.compile(
            rf"(?<![\u0600-\u06FF\u200c\w]){re.escape(word)}(?![\u0600-\u06FF\u200c\w])"
        )
        alt_pat = (
            re.compile(
                rf"(?<![\u0600-\u06FF\u200c\w]){re.escape(alt)}(?![\u0600-\u06FF\u200c\w])"
            )
            if alt != word
            else None
        )
        if word_pat.search(text) or (alt_pat is not None and alt_pat.search(norm_space)):
            traps.append(
                {
                    "word": word,
                    "kind": meta["kind"],
                    "suggested_tts": meta["suggested_tts"],
                    "note": meta["note"],
                }
            )
            warnings.append(
                f"persian_tts_trap:{word} ({meta['kind']}) -> {meta['suggested_tts']}"
            )

    for bad_alef, fix in _TTS_BROKEN_ALEF_RESPELLINGS.items():
        if bad_alef in text:
            errors.append(
                f"persian_alef_vowel_error:{bad_alef} uses long Alef (/ɒː/); use {fix}"
            )

    # If display_text was supplied and tts_text respelled a trap by adding extra Alef characters,
    # warn per tts-director's Persian Alef count rule.
    if display_text is not None:
        disp_alefs = display_text.count("ا") + display_text.count("آ")
        tts_alefs = text.count("ا") + text.count("آ")
        if tts_alefs > disp_alefs + 2 and not any(
            t["kind"] == "ی=ا" for t in traps
        ):
            warnings.append(
                f"persian_alef_inflation:tts_text has {tts_alefs} Alefs "
                f"vs {disp_alefs} in display_text"
            )

    raw_tags = _TTS_AUDIO_TAG_RE.findall(text)
    for tag in raw_tags:
        tag_norm = tag.strip().lower()
        if _TTS_PERSIAN_SCRIPT_RE.search(tag):
            errors.append(f"persian_script_audio_tag:[{tag}] (ElevenLabs expects English tags)")
        if tag_norm in _TTS_STAGING_TAGS:
            errors.append(f"staging_audio_tag_forbidden:[{tag}]")

    if _TTS_STACKED_TAGS_RE.search(text):
        errors.append("stacked_audio_tags:3+ consecutive [tags] degrade neural prosody")

    spoken_only = _TTS_AUDIO_TAG_RE.sub("", text).strip()
    sentences = [s.strip() for s in _TTS_SENTENCE_SPLIT_RE.split(spoken_only) if s.strip()]
    sentence_count = max(1, len(sentences))
    raw_tag_density = len(raw_tags) / float(sentence_count)
    tag_density = round(raw_tag_density, 3)
    if raw_tags and raw_tag_density > error_tags_per_sentence:
        errors.append(
            f"audio_tag_density_exceeded:{tag_density} tags/sentence (> {error_tags_per_sentence})"
        )
    elif raw_tags and raw_tag_density > max_tags_per_sentence:
        warnings.append(
            f"audio_tag_density_high:{tag_density} tags/sentence (> {max_tags_per_sentence})"
        )

    if _TTS_LAUGHTER_TEXT_RE.search(spoken_only):
        warnings.append("written_laughter_detected:prefer English audio tag [laughs] over هاها/ههه")
    if _TTS_STRETCHED_VOWEL_RE.search(spoken_only):
        warnings.append("stretched_vowel_detected:avoid 3+ repeated Persian vowel letters")

    spoken_chars = len(re.sub(r"\s+", "", spoken_only))
    est_dur_s = round(spoken_chars / max(1.0, float(target_cps)), 3)
    measured_cps: float | None = None
    if duration_s is not None and math.isfinite(float(duration_s)) and float(duration_s) > 0.0:
        raw_measured_cps = spoken_chars / float(duration_s)
        measured_cps = round(raw_measured_cps, 2)
        if raw_measured_cps < 5.5 or raw_measured_cps > 14.0:
            warnings.append(
                f"persian_cps_out_of_range:{measured_cps} chars/s "
                f"(expected 5.5..14.0, baseline {target_cps})"
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "traps": traps,
        "metrics": {
            "tag_count": len(raw_tags),
            "sentence_count": sentence_count,
            "tag_density": tag_density,
            "spoken_chars": spoken_chars,
            "estimated_duration_s": est_dur_s,
            "measured_cps": measured_cps,
        },
    }


def _bind_transformer_inputs(
    in_names: Sequence[str],
    *,
    ids_val: Any,
    mask_val: Any,
    type_val: Any = None,
) -> dict[str, Any]:
    """Bind named transformer ONNX inputs first; fall back positionally only if IDs unbound."""
    feed: dict[str, Any] = {}
    ids_bound = False
    for name in in_names:
        low = name.lower()
        if "input_ids" in low or low in {"ids", "tokens"}:
            feed[name] = ids_val
            ids_bound = True
        elif "mask" in low:
            feed[name] = mask_val
        elif type_val is not None and ("type" in low or "segment" in low):
            feed[name] = type_val
    if not ids_bound:
        for name in in_names:
            if name not in feed:
                feed[name] = ids_val
                break
    return feed


def build_homograph_span_prompt(words: Sequence[str], target_index: int) -> str:
    """Wrap the target Persian homograph in ``<w>...</w>`` span markers (Den4ikAI/ruaccent)."""
    raw_words = [str(w).strip() for w in words]
    if not raw_words:
        raise ValueError("words must be non-empty")
    if isinstance(target_index, bool) or not (0 <= int(target_index) < len(raw_words)):
        raise ValueError(
            f"target_index={target_index!r} out of bounds for {len(raw_words)} words"
        )
    idx = int(target_index)
    if not raw_words[idx]:
        raise ValueError(f"words[{idx}] must be non-blank")
    marked = [f"<w>{w}</w>" if i == idx else w for i, w in enumerate(raw_words) if w]
    return " ".join(marked)


def score_homograph_context_overlap(
    sentence_words: Sequence[str],
    candidate_context_counts: Sequence[dict[str, float]],
) -> tuple[int | None, list[float]]:
    """Length-normalized weighted context overlap with raw-overlap tiebreak (Piper-LCA/HomoRich)."""
    if not candidate_context_counts:
        return None, []
    ctx = [normalize_persian(str(w)).strip(_EDGE_PUNCT) for w in sentence_words if str(w).strip()]
    ctx_set = {w for w in ctx if w and w not in _HOMOFAST_STOPWORDS}
    scores: list[float] = []
    ranked: list[tuple[float, int, int]] = []
    for cand_idx, weights in enumerate(candidate_context_counts):
        norm_weights: dict[str, float] = {}
        for raw_k, raw_v in weights.items():
            norm_k = normalize_persian(str(raw_k)).strip(_EDGE_PUNCT)
            w_val = float(raw_v)
            if not norm_k or not math.isfinite(w_val) or w_val <= 0.0:
                continue
            norm_weights[norm_k] = norm_weights.get(norm_k, 0.0) + w_val
        total_w = sum(norm_weights.values())
        if total_w <= 0.0:
            scores.append(0.0)
            continue
        matched_w = sum(norm_weights[w] for w in ctx_set if w in norm_weights)
        raw_hits = sum(1 for w in ctx_set if w in norm_weights)
        norm_score = matched_w / total_w
        scores.append(round(norm_score, 6))
        if raw_hits > 0:
            ranked.append((norm_score, raw_hits, cand_idx))
    if not ranked:
        return None, scores
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if len(ranked) > 1 and ranked[0][:2] == ranked[1][:2]:
        return None, scores
    return ranked[0][2], scores


def disambiguate_homograph_onnx(
    words: Sequence[str],
    target_index: int,
    candidates: Sequence[str],
    *,
    session: Any,
    tokenizer: Any = None,
) -> dict[str, Any] | None:
    """Run opt-in ``<w>target</w>`` ONNX cross-encoder homograph classification (ruaccent).

    Requires a model-compatible tokenizer (returns ``None`` if absent; never feeds hashed IDs).
    """
    if session is None or not callable(getattr(session, "run", None)) or not candidates:
        return None
    prompt = build_homograph_span_prompt(words, target_index)
    if tokenizer is None:
        return None

    input_ids: list[int] | None = None
    mask: list[int] | None = None
    type_ids: list[int] | None = None

    encode_fn = getattr(tokenizer, "encode", None)
    if callable(encode_fn):
        enc = encode_fn(prompt)
        enc_ids = getattr(enc, "ids", None)
        if enc_ids is not None:
            input_ids = [int(x) for x in enc_ids]
            enc_mask = getattr(enc, "attention_mask", None)
            mask = [int(x) for x in enc_mask] if enc_mask is not None else [1] * len(input_ids)
            enc_types = getattr(enc, "type_ids", None)
            type_ids = (
                [int(x) for x in enc_types] if enc_types is not None else [0] * len(input_ids)
            )
    if input_ids is None and callable(tokenizer):
        batch = tokenizer(prompt)
        raw_ids = (
            batch["input_ids"] if isinstance(batch, dict) else getattr(batch, "input_ids", None)
        )
        if raw_ids is not None:
            flat_ids = raw_ids[0] if raw_ids and isinstance(raw_ids[0], list) else raw_ids
            input_ids = [int(x) for x in flat_ids]
            raw_mask = (
                batch.get("attention_mask")
                if isinstance(batch, dict)
                else getattr(batch, "attention_mask", None)
            )
            if raw_mask is not None:
                flat_mask = (
                    raw_mask[0] if raw_mask and isinstance(raw_mask[0], list) else raw_mask
                )
                mask = [int(x) for x in flat_mask]
            else:
                mask = [1] * len(input_ids)
            raw_types = (
                batch.get("token_type_ids")
                if isinstance(batch, dict)
                else getattr(batch, "token_type_ids", None)
            )
            if raw_types is not None:
                flat_types = (
                    raw_types[0] if raw_types and isinstance(raw_types[0], list) else raw_types
                )
                type_ids = [int(x) for x in flat_types]
            else:
                type_ids = [0] * len(input_ids)

    if not input_ids or mask is None:
        return None
    if type_ids is None:
        type_ids = [0] * len(input_ids)

    in_names = [inp.name for inp in session.get_inputs()]
    ids_val: Any = (
        _np_mod.asarray([input_ids], dtype=_np_mod.int64) if _np_mod is not None else [input_ids]
    )
    mask_val: Any = (
        _np_mod.asarray([mask], dtype=_np_mod.int64) if _np_mod is not None else [mask]
    )
    type_val: Any = (
        _np_mod.asarray([type_ids], dtype=_np_mod.int64) if _np_mod is not None else [type_ids]
    )
    feed = _bind_transformer_inputs(
        in_names,
        ids_val=ids_val,
        mask_val=mask_val,
        type_val=type_val,
    )
    outputs = session.run(None, feed)
    if not outputs:
        return None
    raw_logits = outputs[0]
    row = (
        raw_logits[0]
        if len(raw_logits) == 1 and hasattr(raw_logits[0], "__len__")
        else raw_logits
    )
    if not hasattr(row, "__len__") or len(row) != len(candidates):
        return None
    n_cands = len(candidates)
    vals = [float(row[i]) for i in range(n_cands)]
    if not all(math.isfinite(v) for v in vals):
        return None
    max_v = max(vals)
    exps = [math.exp(v - max_v) for v in vals]
    total_e = sum(exps) or 1.0
    probs = [e / total_e for e in exps]
    best_idx = max(range(n_cands), key=lambda i: probs[i])
    return {
        "prompt": prompt,
        "selected_index": best_idx,
        "selected_candidate": str(candidates[best_idx]),
        "confidence": round(probs[best_idx], 4),
        "probabilities": [round(p, 4) for p in probs],
    }
