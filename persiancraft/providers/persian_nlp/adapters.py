"""Zero-mandatory-dependency Persian NLP adapters (Shekar, Persian-G2P-Tiny, ParsiNorm)."""

from __future__ import annotations

import contextlib
import importlib
import re
from pathlib import Path
from typing import Any

from persiancraft.core.persian import (
    _COMBINED_TAG_RE,
    NBSP,
    ZWNJ,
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

KASRA = "\u0650"
FATHA = "\u064e"
DAMMA = "\u064f"
SHADDA = "\u0651"
_DISAMBIG_DIACRITICS_RE = re.compile(r"[\u064e-\u0651]")
_ALL_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}—–-"

_ZWNJ_WORD_RE = re.compile(rf"[\u0621-\u06cc]+(?:{ZWNJ}[\u0621-\u06cc]+)+")
_DIACRITIC_WORD_RE = re.compile(
    rf"[\u0621-\u06cc\u064b-\u065f\u0670{ZWNJ}]*[\u064e-\u0652][\u0621-\u06cc\u064b-\u065f\u0670{ZWNJ}]*"
)
_PURE_NUM_TOKEN_RE = re.compile(r"^[0-9۰-۹٠-٩]+(?:[.,٬٫][0-9۰-۹٠-٩]+)*$")


def _alpha_index(value: int) -> str:
    """Encode non-negative index with lowercase ASCII letters only (zero digits)."""
    chars: list[str] = []
    num = value + 1
    while num > 0:
        num, rem = divmod(num - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "".join(reversed(chars))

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
    }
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
        "می‌کند",
        "می‌کنه",
        "می‌شه",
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


def create_onnx_session_options(ort_module: Any = None) -> Any:
    """Create ONNX Runtime SessionOptions with OOM-safe enable_cpu_mem_arena=False."""
    ort = ort_module if ort_module is not None else _ort_mod
    if ort is None:
        return None
    sess_options = ort.SessionOptions()
    sess_options.enable_cpu_mem_arena = False
    if hasattr(sess_options, "intra_op_num_threads"):
        sess_options.intra_op_num_threads = 1
    if hasattr(sess_options, "inter_op_num_threads"):
        sess_options.inter_op_num_threads = 1
    return sess_options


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

        # Apply canonical Perso-Arabic folds & strip Kashida/BOM/ZWSP before protecting words.
        placeholders: dict[str, str] = {}
        working = _fold_persian_chars(text)
        # Tighten stray horizontal spaces around & between ZWNJs in a single idempotent pass.
        working = re.sub(rf"[ \t\f\v]*{ZWNJ}(?:[ \t\f\v]*{ZWNJ})*[ \t\f\v]*", ZWNJ, working)

        for idx, token in enumerate(_PROTECTED_COLLOQUIAL_TOKENS):
            if token in working:
                marker = f"\ue100{_alpha_index(idx)}\ue101"
                placeholders[marker] = token
                working = working.replace(token, marker)

        # Protect Persian words containing short vowels/shadda/sukun (U+064E-U+0652) so an
        # installed Shekar backend's RemoveDiacritics() can never strip explicit Kasra/harakat.
        def _protect_diacritic_word(match: re.Match[str]) -> str:
            marker = f"\ue104{_alpha_index(len(placeholders))}\ue105"
            placeholders[marker] = match.group(0)
            return marker

        working = _DIACRITIC_WORD_RE.sub(_protect_diacritic_word, working)

        # Also protect any arbitrary Persian word containing an explicit ZWNJ.
        def _protect_zwnj(match: re.Match[str]) -> str:
            marker = f"\ue102{_alpha_index(len(placeholders))}\ue103"
            placeholders[marker] = match.group(0)
            return marker

        working = _ZWNJ_WORD_RE.sub(_protect_zwnj, working)

        if self._shekar_normalizer is not None:  # pragma: no cover - optional dependency
            with contextlib.suppress(Exception):
                working = str(self._shekar_normalizer.normalize(working))

        working = normalize_persian(working)
        working = working.translate(_ARABIC_INDIC_TO_PERSIAN)

        # Restore protected words before optional ASCII->Persian digit conversion.
        for marker, original in placeholders.items():
            working = working.replace(marker, original)

        if convert_digits_to_persian:
            working = working.translate(_ASCII_TO_PERSIAN_DIGITS)

        return working

    def classify_informality(self, text: str) -> dict[str, Any]:
        """Classify Persian text informality using ParsMap colloquial vs formal markers."""
        normalized = self.normalize(text)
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

    def find_protected_line_spans(self, text: str) -> list[dict[str, Any]]:
        """Identify compound verbs and ezafe pairs that should stay bound during line wrapping."""
        normalized = self.normalize(text).replace(NBSP, " ")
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

            # 1. Compound verb span: preverb + light verb
            if core1 in _COMPOUND_PREVERBS and core2 in _COMPOUND_LIGHT_VERBS:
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

            # 2. Explicit or construct-head ezafe pair
            stripped1 = raw1.strip(_EDGE_PUNCT)
            has_explicit_ezafe = stripped1.endswith(KASRA) or stripped1.endswith("\u0647\u0654")
            is_construct_ezafe = (
                core1 in _EZAFE_HEAD_NOUNS
                and core2 not in _NON_EZAFE_FOLLOWERS
                and core2 not in _COMPOUND_LIGHT_VERBS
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
        use_onnx: bool = True,
        ort_module: Any = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else None
        self._ort = ort_module if ort_module is not None else _ort_mod
        self.session: Any = None
        self.session_options: Any = None
        self.backend: str = "pure_python"

        if (
            use_onnx
            and self.model_path is not None
            and self.model_path.is_file()
            and self._ort is not None
        ):
            self.session_options = create_onnx_session_options(self._ort)
            self.session = self._ort.InferenceSession(
                str(self.model_path),
                sess_options=self.session_options,
                providers=["CPUExecutionProvider"],
            )
            self.backend = "onnx"

    def detect_ambiguous_homographs(
        self,
        text: str,
        *,
        high_risk_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Flag bare HomoRich homographs lacking diacritics (U+064E-U+0650) or inline /IPA/."""
        if not text:
            return []

        findings: list[dict[str, Any]] = []
        tokens = list(re.finditer(r"\S+", text))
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

            base = normalize_persian(_ALL_DIACRITICS_RE.sub("", stripped))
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
            prev_base = normalize_persian(_ALL_DIACRITICS_RE.sub("", prev_raw)) if prev_raw else ""
            next_base = normalize_persian(_ALL_DIACRITICS_RE.sub("", next_raw)) if next_raw else ""
            rec_idx: int | None = None
            if base == "گرم" and prev_base and _PURE_NUM_TOKEN_RE.fullmatch(prev_base):
                rec_idx = 1
            else:
                for side, neighbors, cand_idx in _HOMOFAST_CONTEXT_RULES.get(base, ()):
                    if (side == "left" and prev_base in neighbors) or (
                        side == "right" and next_base in neighbors
                    ):
                        rec_idx = cand_idx
                        break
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

    def predict_ezafe_candidates(self, text: str) -> list[dict[str, Any]]:
        """Predict Persian ezafe boundary candidates (deterministic rules or ONNX session)."""
        if not text:
            return []

        cleaned, _ = strip_audio_tags(text)
        normalized = normalize_persian(cleaned).replace(NBSP, " ")
        tokens = [tok for tok in re.split(r"\s+", normalized) if tok]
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
            if cur.endswith(KASRA) or cur.endswith("\u0647\u0654"):
                candidates.append(
                    {
                        "index": idx,
                        "token": cur,
                        "next_token": raw_next.strip(_EDGE_PUNCT),
                        "explicit": True,
                        "suggested_form": cur,
                        "confidence": 1.0,
                        "backend": self.backend,
                    }
                )
            elif (
                cur_base in _EZAFE_HEAD_NOUNS
                and nxt not in _NON_EZAFE_FOLLOWERS
                and nxt not in _COMPOUND_LIGHT_VERBS
            ):
                if cur_base.endswith("ه"):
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
                        "confidence": 0.82,
                        "backend": self.backend,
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
_SEP_NUM = rf"{_NUM_CHARS}+(?:[,٬]{_NUM_CHARS}{{3}})*(?:[.٫]{_NUM_CHARS}+)?"

_DATE_RE = re.compile(
    rf"(?<!\d)({_NUM_CHARS}{{4}})([/-])({_NUM_CHARS}{{1,2}})\2({_NUM_CHARS}{{1,2}})(?!\d)"
)
_TIME_RE = re.compile(rf"(?<!\d)({_NUM_CHARS}{{1,2}}):({_NUM_CHARS}{{2}})(?!\d)")
_TEMP_RE = re.compile(rf"([+\-−]?{_SEP_NUM})\s*°\s*([CcFf])\b")
_CURRENCY_PREFIX_RE = re.compile(rf"([$€£])\s*({_SEP_NUM})")
_CURRENCY_SUFFIX_RE = re.compile(rf"({_SEP_NUM})\s*([$€£])")
_CURRENCY_WORD_RE = re.compile(rf"({_SEP_NUM})\s+(دلار|یورو|پوند|تومان|تومن|ریال)\b")
_PERCENT_RE = re.compile(rf"([+\-−]?{_SEP_NUM})\s*([%٪])")
_NUM_UNIT_RE = re.compile(
    rf"(?<![\w.])((?:(?<![0-9۰-۹٠-٩])[+\-−])?{_SEP_NUM})\s*"
    rf"((?i:km/h|khz|hz|ms|mm|cm|km|kg|gb|mb|tb|fps|px)|m)\b"
)
_COMPACT_KM_RE = re.compile(rf"(?<![\w.])((?:(?<![0-9۰-۹٠-٩])[+\-−])?{_SEP_NUM})([KkM])\b")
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

_ABBREVIATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bAI\b"), "ای آی"),
    (re.compile(r"\bAPI\b"), "ای پی آی"),
    (re.compile(r"\bCPU\b"), "سی پی یو"),
    (re.compile(r"\bGPU\b"), "جی پی یو"),
    (re.compile(r"\bRAM\b"), "رم"),
    (re.compile(r"\bFPS\b"), "فریم بر ثانیه"),
    (re.compile(r"\bUSD\b"), "دلار"),
    (re.compile(r"\bEUR\b"), "یورو"),
    (re.compile(r"\bIRR\b"), "ریال"),
    (re.compile(r"\bIRT\b"), "تومان"),
    (re.compile(r"\bDocker\b", re.IGNORECASE), "داکر"),
    (re.compile(r"\bPython\b", re.IGNORECASE), "پایتون"),
    (re.compile(r"\bGitHub\b", re.IGNORECASE), f"گیت{ZWNJ}هاب"),
    (re.compile(r"\bFFmpeg\b", re.IGNORECASE), f"اف{ZWNJ}اف{ZWNJ}امپگ"),
    (re.compile(r"\bJSON\b", re.IGNORECASE), "جیسون"),
    (re.compile(r"\bSQL\b"), f"اس{ZWNJ}کیو{ZWNJ}ال"),
    (re.compile(r"\bLLM\b"), f"ال{ZWNJ}ال{ZWNJ}ام"),
    (re.compile(r"\bTTS\b"), f"تی{ZWNJ}تی{ZWNJ}اس"),
    (re.compile(r"\bUI\b"), f"یو{ZWNJ}آی"),
    (re.compile(r"\bUX\b"), f"یو{ZWNJ}ایکس"),
    (re.compile(r"\bURL\b"), f"یو{ZWNJ}آر{ZWNJ}ال"),
    (re.compile(r"\bSaaS\b", re.IGNORECASE), "سَس"),
    (re.compile(r"\bShorts\b", re.IGNORECASE), "شورتس"),
    (re.compile(r"\bYouTube\b", re.IGNORECASE), "یوتیوب"),
    (re.compile(r"\bCloud\b", re.IGNORECASE), "کلود"),
    (re.compile(r"(?<!\w)ه‍?\.ش\.?(?!\w)"), "هجری شمسی"),
    (re.compile(r"(?<!\w)د\.\s+(?=[\u0621-\u06cc])"), "دکتر "),
)


def _to_ascii_digits(raw: str) -> str:
    return (
        raw.translate(_PERSIAN_AND_ARABIC_TO_ASCII)
        .replace(",", "")
        .replace("٬", "")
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
        int_words = persian_int_to_words(int(int_part or "0"))
        frac_val = int(frac_part) if frac_part else 0
        if frac_part.startswith("0") and frac_val > 0:
            frac_words = " ".join(_ONES[int(ch)] for ch in frac_part)
        else:
            frac_words = persian_int_to_words(frac_val)
        return f"{sign_prefix}{int_words} ممیز {frac_words}"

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

        # Protect ElevenLabs [audio tags] and inline /IPA/ markers with alpha-only placeholders.
        protected: dict[str, str] = {}

        def _protect_tag(match: re.Match[str]) -> str:
            raw = match.group(0)
            if match.group("ipa") is not None and not _is_valid_ipa_candidate(raw[1:-1]):
                return raw
            key = f"\ue200{_alpha_index(len(protected))}\ue201"
            protected[key] = raw
            return key

        out = _COMBINED_TAG_RE.sub(_protect_tag, tts_text)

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

        # 2. Times: 14:30 / ۱۴:۳۰
        def _replace_time(match: re.Match[str]) -> str:
            hour = int(_to_ascii_digits(match.group(1)))
            minute = int(_to_ascii_digits(match.group(2)))
            if not (0 <= hour <= 23 and 0 <= minute <= 59):
                return match.group(0)
            prefix_before = out[: match.start()].rstrip()
            has_saat = prefix_before.endswith("ساعت")
            saat_prefix = "" if has_saat else "ساعت "
            hour_words = persian_int_to_words(hour)
            if minute == 0:
                return f"{saat_prefix}{hour_words}"
            min_words = persian_int_to_words(minute)
            return f"{saat_prefix}{hour_words} و {min_words} دقیقه"

        out = _TIME_RE.sub(_replace_time, out)

        # 3. Temperatures: -5°C, 37°C, 72°F
        def _replace_temp(match: re.Match[str]) -> str:
            num_words = persian_number_to_words(match.group(1))
            scale = (
                f"سانتی{ZWNJ}گراد" if match.group(2).lower() == "c" else "فارنهایت"
            )
            return f"{num_words} درجه {scale}"

        out = _TEMP_RE.sub(_replace_temp, out)

        # 4. Currencies: $50, 50$, €20, ۵۰ دلار, ۲۰۰ تومان
        out = _CURRENCY_PREFIX_RE.sub(
            lambda m: f"{persian_number_to_words(m.group(2))} {_SYMBOL_TO_CURRENCY[m.group(1)]}",
            out,
        )
        out = _CURRENCY_SUFFIX_RE.sub(
            lambda m: f"{persian_number_to_words(m.group(1))} {_SYMBOL_TO_CURRENCY[m.group(2)]}",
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

        # 6. Number + measurement unit (9mm, 120km/h, 16GB, 100ms, 48kHz, 1080px)
        out = _NUM_UNIT_RE.sub(
            lambda m: (
                f"{persian_number_to_words(m.group(1))} "
                f"{_UNIT_TO_PERSIAN[m.group(2).lower()]}"
            ),
            out,
        )

        # 6b. Compact K/M shorthand (10K -> ده هزار, 2.5M -> دو ممیز پنج میلیون)
        out = _COMPACT_KM_RE.sub(
            lambda m: (
                f"{persian_number_to_words(m.group(1))} "
                f"{'هزار' if m.group(2).lower() == 'k' else 'میلیون'}"
            ),
            out,
        )

        # 6c. Persian ordinal digits (1م -> اول, 3م/۳ام -> سوم)
        out = _ORDINAL_FA_RE.sub(
            lambda m: _persian_ordinal(int(_to_ascii_digits(m.group(1)))),
            out,
        )

        # 7. Common spoken abbreviations & Shorts tech loanword aliases
        for pattern, replacement in _ABBREVIATIONS:
            out = pattern.sub(replacement, out)

        # 8. Remaining standalone integers/decimals (tts_text only, after all typed entities)
        out = _STANDALONE_NUM_RE.sub(
            lambda m: persian_number_to_words(m.group(1)),
            out,
        )

        # Restore protected [audio tags] and /IPA/ markers verbatim.
        for key, raw in protected.items():
            out = out.replace(key, raw)

        # Collapse accidental double ASCII spaces without touching ZWNJ or NBSP.
        out = re.sub(r"[ \t]{2,}", " ", out)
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

        raw_tts_source = tts_text if tts_text is not None else prepared_display
        normalized_tts = self.normalizer.normalize(raw_tts_source)
        prepared_tts = self.verbalizer.verbalize(normalized_tts)

        in_zwnj = raw_tts_source.count(ZWNJ)
        out_zwnj = prepared_tts.count(ZWNJ)

        informality = self.normalizer.classify_informality(prepared_display)
        register_check = check_tone_register_consistency(prepared_display, preset.id)
        protected_spans = self.normalizer.find_protected_line_spans(prepared_display)
        homographs = self.g2p.detect_ambiguous_homographs(prepared_tts)
        ezafe_candidates = self.g2p.predict_ezafe_candidates(prepared_tts)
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
