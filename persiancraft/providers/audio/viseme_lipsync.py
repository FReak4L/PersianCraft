"""Zero-dependency 2D puppet lip-sync v2 viseme builder, Persian G2P, and voice-only fusion.

Combines:
- Tiered Persian G2P -> IPA -> Preston Blair / Rhubarb 9-viseme set (``A..H, X``):
  - Tier 0a: Optional frame-exact Piper-LCA VITS ``Ceil`` IPA phoneme timings.
  - Tier 1 (always-on, 0 deps): Pure-Python Persian G2P with core lexicon, morphological
    stress (``می‌/نمی‌/بـ`` vs unstressed enclitics & Ezafe), HomoRich homographs,
    finite-verb-guarded Ezafe, silent ``و`` (``خوا``), 4-way ``و`` disambiguation,
    final silent ``ه``, Tanwin, Shadda, ``CV(C)(C)`` valid-coda epenthesis, and
    bilingual English digraph rules.
- Rhubarb ``timingOptimization.cpp`` 3-state mouth optimization (``Idle X`` / ``Closed A`` /
  ``Open B..H``) with bilabial protection, intervocalic same-vowel bridge preservation,
  vowel-priority reduction, zero-hole inter-word fill, and ``-35ms`` visual anticipation.
- Voice-only hybrid acoustic fusion (20ms 95th-percentile RMS ``jaw_amp`` + real silence
  gating, ``post_atempo`` rescaling, BGM/SFX immune) and multi-speaker ``viseme_tracks``.
- ``uLipSync``-inspired 4-band Goertzel formant + RMS fallback for raw PCM16/float audio.
"""

from __future__ import annotations

import bisect
import logging
import math
import re
import shutil
import struct
import subprocess
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

VISEME_SHAPES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "X")
MAX_VISEME_CUES: int = 4096

__all__ = [
    "MAX_VISEME_CUES",
    "VISEME_SHAPES",
    "build_viseme_bundle_payload",
    "build_viseme_timeline_from_words",
    "build_viseme_timeline_v2",
    "extract_visemes_from_pcm16",
    "fuse_viseme_cues_with_voice_pcm",
    "ipa_phonemes_to_viseme_tokens",
    "optimize_viseme_cues",
    "persian_word_to_ipa_phonemes",
    "slice_viseme_bundle_payload",
]

# Legacy single-character fallback table retained for direct/unknown tokens.
_CHAR_TO_VISEME: dict[str, str] = {
    "ب": "A",
    "پ": "A",
    "م": "A",
    "b": "A",
    "p": "A",
    "m": "A",
    "ف": "G",
    "f": "G",
    "v": "G",
    "ل": "H",
    "l": "H",
    "آ": "D",
    "ا": "D",
    "أ": "D",
    "إ": "D",
    "a": "D",
    "\u064e": "D",
    "ی": "C",
    "ي": "C",
    "ه": "C",
    "ۀ": "C",
    "e": "C",
    "i": "C",
    "y": "C",
    "\u0650": "C",
    "o": "E",
    "\u064f": "E",
    "و": "F",
    "u": "F",
    "w": "F",
    "ت": "B",
    "ث": "B",
    "ج": "B",
    "چ": "B",
    "ح": "B",
    "خ": "B",
    "د": "B",
    "ذ": "B",
    "ر": "B",
    "ز": "B",
    "ژ": "B",
    "س": "B",
    "ش": "B",
    "ص": "B",
    "ض": "B",
    "ط": "B",
    "ظ": "B",
    "ع": "B",
    "غ": "B",
    "ق": "B",
    "ک": "B",
    "ك": "B",
    "گ": "B",
    "ن": "B",
    "k": "B",
    "g": "B",
    "t": "B",
    "d": "B",
    "s": "B",
    "z": "B",
    "n": "B",
    "r": "B",
    "c": "B",
    "j": "B",
    "q": "B",
    "x": "B",
    "h": "B",
}

_ZWNJ = "\u200c"
_INLINE_TAG_RE = re.compile(r"\[[^\]]{1,48}\]")
_PERSIAN_CHAR_RE = re.compile(r"[\u0621-\u06cc]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
_EMPH_PUNCT_RE = re.compile(r"[!؟?]")
_STRIP_EDGE_PUNCT = ".,;:!?،؛؟«»\"'()[]{}—–-…*#@/\\|"
_FINITE_VERB_GUARD_RE = re.compile(
    rf"^(?:ن?می{_ZWNJ}?|ب)[\u0621-\u06cc]{{2,}}(?:م|ی|د|یم|ید|ند|ه)$"
)
_DIACRITIC_SET = frozenset(
    {"\u064b", "\u064c", "\u064d", "\u064e", "\u064f", "\u0650", "\u0651", "\u0654"}
)
_VOWEL_VISEMES = frozenset({"C", "D", "E", "F"})
_BRIDGE_CONSONANTS = frozenset({"B", "G", "H"})
_OPEN_PRIORITY: dict[str, int] = {"D": 5, "E": 4, "F": 4, "G": 3, "C": 3, "H": 2, "B": 1}
logger = logging.getLogger(__name__)

# Compact high-frequency Persian stem/word IPA lexicon (~170 entries, ~6 KB).
# Covers idiosyncratic short vowels (æ / e / o) and colloquial Tehrani forms.
_PERSIAN_LEXICON: dict[str, tuple[str, ...]] = {
    # Pronouns & demonstratives
    "من": ("m", "æ", "n"),
    "تو": ("t", "o"),
    "او": ("uː",),
    "ما": ("m", "ɒː"),
    "شما": ("ʃ", "o", "m", "ɒː"),
    "این": ("iː", "n"),
    "آن": ("ɒː", "n"),
    "اون": ("uː", "n"),
    "خود": ("x", "o", "d"),
    "همه": ("h", "æ", "m", "e"),
    "هیچ": ("h", "iː", "tʃ"),
    "هر": ("h", "æ", "r"),
    "چه": ("tʃ", "e"),
    "کی": ("k", "iː"),
    "کجا": ("k", "o", "dʒ", "ɒː"),
    "چرا": ("tʃ", "e", "r", "ɒː"),
    "چطور": ("tʃ", "e", "t", "o", "r"),
    # Prepositions & conjunctions
    "به": ("b", "e"),
    "از": ("æ", "z"),
    "در": ("d", "æ", "r"),
    "با": ("b", "ɒː"),
    "تا": ("t", "ɒː"),
    "را": ("r", "ɒː"),
    "رو": ("r", "o"),
    "که": ("k", "e"),
    "و": ("o",),
    "یا": ("j", "ɒː"),
    "ولی": ("v", "æ", "l", "iː"),
    "اما": ("æ", "m", "m", "ɒː"),
    "اگر": ("æ", "ɡ", "æ", "r"),
    "اگه": ("æ", "ɡ", "e"),
    "برای": ("b", "æ", "r", "ɒː", "j", "e"),
    "روی": ("r", "uː", "j", "e"),
    "زیر": ("z", "iː", "r"),
    "بین": ("b", "e", "j", "n"),
    "پیش": ("p", "iː", "ʃ"),
    "پس": ("p", "æ", "s"),
    "بعد": ("b", "æ", "ʔ", "d"),
    "قبل": ("ɣ", "æ", "b", "l"),
    "بدون": ("b", "e", "d", "uː", "n"),
    "چون": ("tʃ", "o", "n"),
    "وقتی": ("v", "æ", "ɣ", "t", "iː"),
    "هم": ("h", "æ", "m"),
    "نه": ("n", "æ"),
    "بله": ("b", "æ", "l", "e"),
    "آره": ("ɒː", "r", "e"),
    # Verbs & auxiliaries
    "است": ("æ", "s", "t"),
    "هست": ("h", "æ", "s", "t"),
    "نیست": ("n", "iː", "s", "t"),
    "بود": ("b", "uː", "d"),
    "شد": ("ʃ", "o", "d"),
    "شود": ("ʃ", "æ", "v", "æ", "d"),
    "می‌شود": ("m", "iː", "ʃ", "æ", "v", "æ", "d"),
    "می‌شه": ("m", "iː", "ʃ", "e"),
    "میشه": ("m", "iː", "ʃ", "e"),
    "کرد": ("k", "æ", "r", "d"),
    "کند": ("k", "o", "n", "æ", "d"),
    "می‌کند": ("m", "iː", "k", "o", "n", "æ", "d"),
    "می‌کنه": ("m", "iː", "k", "o", "n", "e"),
    "دارد": ("d", "ɒː", "r", "æ", "d"),
    "داره": ("d", "ɒː", "r", "e"),
    "دارم": ("d", "ɒː", "r", "æ", "m"),
    "رفت": ("r", "æ", "f", "t"),
    "بروم": ("b", "e", "r", "æ", "v", "æ", "m"),
    "برم": ("b", "e", "r", "æ", "m"),
    "آمد": ("ɒː", "m", "æ", "d"),
    "اومد": ("uː", "m", "æ", "d"),
    "گفت": ("ɡ", "o", "f", "t"),
    "دید": ("d", "iː", "d"),
    "داد": ("d", "ɒː", "d"),
    "گرفت": ("ɡ", "e", "r", "e", "f", "t"),
    "خواست": ("x", "ɒː", "s", "t"),
    "خواهم": ("x", "ɒː", "h", "æ", "m"),
    "می‌خواهم": ("m", "iː", "x", "ɒː", "h", "æ", "m"),
    "می‌خوام": ("m", "iː", "x", "ɒː", "m"),
    "میخوام": ("m", "iː", "x", "ɒː", "m"),
    "ببخشید": ("b", "e", "b", "æ", "x", "ʃ", "iː", "d"),
    "بخشید": ("b", "æ", "x", "ʃ", "iː", "d"),
    "باید": ("b", "ɒː", "j", "æ", "d"),
    "شاید": ("ʃ", "ɒː", "j", "æ", "d"),
    "توان": ("t", "æ", "v", "ɒː", "n"),
    "می‌تواند": ("m", "iː", "t", "æ", "v", "ɒː", "n", "æ", "d"),
    "می‌تونه": ("m", "iː", "t", "uː", "n", "e"),
    "نمی‌دونم": ("n", "e", "m", "iː", "d", "uː", "n", "æ", "m"),
    "می‌دونم": ("m", "iː", "d", "uː", "n", "æ", "m"),
    "ببین": ("b", "e", "b", "iː", "n"),
    "ببینید": ("b", "e", "b", "iː", "n", "iː", "d"),
    "بگو": ("b", "e", "ɡ", "uː"),
    "بزن": ("b", "e", "z", "æ", "n"),
    "کنید": ("k", "o", "n", "iː", "d"),
    "کنیم": ("k", "o", "n", "iː", "m"),
    "کنم": ("k", "o", "n", "æ", "m"),
    # Core nouns, adjectives, and adverbs
    "سلام": ("s", "æ", "l", "ɒː", "m"),
    "دست": ("d", "æ", "s", "t"),
    "بزرگ": ("b", "o", "z", "o", "r", "ɡ"),
    "کوچک": ("k", "uː", "tʃ", "e", "k"),
    "پدر": ("p", "e", "d", "æ", "r"),
    "مادر": ("m", "ɒː", "d", "æ", "r"),
    "پسر": ("p", "e", "s", "æ", "r"),
    "دختر": ("d", "o", "x", "t", "æ", "r"),
    "برادر": ("b", "æ", "r", "ɒː", "d", "æ", "r"),
    "خواهر": ("x", "ɒː", "h", "æ", "r"),
    "کتاب": ("k", "e", "t", "ɒː", "b"),
    "جدید": ("dʒ", "æ", "d", "iː", "d"),
    "قدیم": ("ɣ", "æ", "d", "iː", "m"),
    "هوش": ("h", "uː", "ʃ"),
    "مصنوعی": ("m", "æ", "s", "n", "uː", "ʔ", "iː"),
    "خانه": ("x", "ɒː", "n", "e"),
    "خونه": ("x", "uː", "n", "e"),
    "بازار": ("b", "ɒː", "z", "ɒː", "r"),
    "موتور": ("m", "o", "t", "o", "r"),
    "جت": ("dʒ", "e", "t"),
    "واقعاً": ("v", "ɒː", "ɣ", "e", "ʔ", "æ", "n"),
    "واقعا": ("v", "ɒː", "ɣ", "e", "ʔ", "æ", "n"),
    "اصلاً": ("æ", "s", "l", "æ", "n"),
    "لطفاً": ("l", "o", "t", "f", "æ", "n"),
    "حتماً": ("h", "æ", "t", "m", "æ", "n"),
    "کاملاً": ("k", "ɒː", "m", "e", "l", "æ", "n"),
    "دقیقاً": ("d", "æ", "ɣ", "iː", "ɣ", "æ", "n"),
    "معمولاً": ("m", "æ", "ʔ", "m", "uː", "l", "æ", "n"),
    "مثلاً": ("m", "æ", "s", "æ", "l", "æ", "n"),
    "خیلی": ("x", "e", "j", "l", "iː"),
    "خوب": ("x", "uː", "b"),
    "خوش": ("x", "o", "ʃ"),
    "بد": ("b", "æ", "d"),
    "بهتر": ("b", "e", "h", "t", "æ", "r"),
    "بیشتر": ("b", "iː", "ʃ", "t", "æ", "r"),
    "کمتر": ("k", "æ", "m", "t", "æ", "r"),
    "درست": ("d", "o", "r", "o", "s", "t"),
    "غلط": ("ɣ", "æ", "l", "æ", "t"),
    "مشکل": ("m", "o", "ʃ", "k", "e", "l"),
    "مهم": ("m", "o", "h", "e", "m"),
    "سریع": ("s", "æ", "r", "iː", "ʔ"),
    "ساده": ("s", "ɒː", "d", "e"),
    "راحت": ("r", "ɒː", "h", "æ", "t"),
    "سخت": ("s", "æ", "x", "t"),
    "صبح": ("s", "o", "b", "h"),
    "شب": ("ʃ", "æ", "b"),
    "روز": ("r", "uː", "z"),
    "امروز": ("e", "m", "r", "uː", "z"),
    "فردا": ("f", "æ", "r", "d", "ɒː"),
    "دیروز": ("d", "iː", "r", "uː", "z"),
    "وقت": ("v", "æ", "ɣ", "t"),
    "زمان": ("z", "æ", "m", "ɒː", "n"),
    "کار": ("k", "ɒː", "r"),
    "پول": ("p", "uː", "l"),
    "دلار": ("d", "o", "l", "ɒː", "r"),
    "تومان": ("t", "o", "m", "ɒː", "n"),
    "ایران": ("iː", "r", "ɒː", "n"),
    "تهران": ("t", "e", "h", "r", "ɒː", "n"),
    "فارسی": ("f", "ɒː", "r", "s", "iː"),
    "دنیا": ("d", "o", "n", "j", "ɒː"),
    "مردم": ("m", "æ", "r", "d", "o", "m"),
    "انسان": ("e", "n", "s", "ɒː", "n"),
    "زندگی": ("z", "e", "n", "d", "e", "ɡ", "iː"),
    "ویدیو": ("v", "iː", "d", "iː", "o"),
    "فیلم": ("f", "iː", "l", "m"),
    "صدا": ("s", "e", "d", "ɒː"),
    "تصویر": ("t", "æ", "s", "v", "iː", "r"),
    "برنامه": ("b", "æ", "r", "n", "ɒː", "m", "e"),
    "سیستم": ("s", "iː", "s", "t", "e", "m"),
    "مدل": ("m", "o", "d", "e", "l"),
    "پروژه": ("p", "o", "r", "o", "ʒ", "e"),
    "سرعت": ("s", "o", "r", "ʔ", "æ", "t"),
    "کیفیت": ("k", "e", "j", "f", "iː", "j", "æ", "t"),
    "نتیجه": ("n", "æ", "t", "iː", "dʒ", "e"),
    "سوال": ("s", "o", "ʔ", "ɒː", "l"),
    "جواب": ("dʒ", "æ", "v", "ɒː", "b"),
    "فکر": ("f", "e", "k", "r"),
    "چیز": ("tʃ", "iː", "z"),
    "یک": ("j", "e", "k"),
    "دو": ("d", "o"),
    "سه": ("s", "e"),
    "چهار": ("tʃ", "æ", "h", "ɒː", "r"),
    "پنج": ("p", "æ", "n", "dʒ"),
    "شش": ("ʃ", "e", "ʃ"),
    "هفت": ("h", "æ", "f", "t"),
    "هشت": ("h", "æ", "ʃ", "t"),
    "ده": ("d", "æ", "h"),
    "صد": ("s", "æ", "d"),
    "هزار": ("h", "e", "z", "ɒː", "r"),
    "اول": ("æ", "v", "v", "æ", "l"),
    "دوم": ("d", "o", "v", "v", "o", "m"),
    "سوم": ("s", "e", "v", "v", "o", "m"),
    "آخر": ("ɒː", "x", "æ", "r"),
    "دوست": ("d", "uː", "s", "t"),
    "شهر": ("ʃ", "æ", "h", "r"),
    "راه": ("r", "ɒː", "h"),
    "کوه": ("k", "uː", "h"),
    "آب": ("ɒː", "b"),
    "غذا": ("ɣ", "æ", "z", "ɒː"),
    "چشم": ("tʃ", "æ", "ʃ", "m"),
    "سر": ("s", "æ", "r"),
    "دل": ("d", "e", "l"),
    "حرف": ("h", "æ", "r", "f"),
    "نکته": ("n", "o", "k", "t", "e"),
    "روش": ("r", "æ", "v", "e", "ʃ"),
    "دلیل": ("d", "æ", "l", "iː", "l"),
    "مثال": ("m", "e", "s", "ɒː", "l"),
    "شروع": ("ʃ", "o", "r", "uː", "ʔ"),
    "پایان": ("p", "ɒː", "j", "ɒː", "n"),
    "کامل": ("k", "ɒː", "m", "e", "l"),
    "آینده": ("ɒː", "j", "æ", "n", "d", "e"),
}

_PERSIAN_CONSONANT_TO_IPA: dict[str, str] = {
    "ب": "b",
    "پ": "p",
    "ت": "t",
    "ث": "s",
    "ج": "dʒ",
    "چ": "tʃ",
    "ح": "h",
    "خ": "x",
    "د": "d",
    "ذ": "z",
    "ر": "r",
    "ز": "z",
    "ژ": "ʒ",
    "س": "s",
    "ش": "ʃ",
    "ص": "s",
    "ض": "z",
    "ط": "t",
    "ظ": "z",
    "ع": "ʔ",
    "غ": "ɣ",
    "ف": "f",
    "ق": "ɣ",
    "ک": "k",
    "گ": "ɡ",
    "ل": "l",
    "م": "m",
    "ن": "n",
    "ه": "h",
    "ء": "ʔ",
    "ئ": "ʔ",
}

_IPA_VOWELS: frozenset[str] = frozenset(
    {
        "ɒː", "ɑː", "ɑ", "aː", "a", "æ", "e", "ɛ", "iː", "i",
        "ɪ", "ə", "ʌ", "o", "oː", "ɔ", "ɔː", "uː", "u", "ʊ",
    }
)
_LONG_IPA_VOWELS: frozenset[str] = frozenset({"ɒː", "ɑː", "aː", "iː", "oː", "ɔː", "uː"})
_TRANSPARENT_IPA: frozenset[str] = frozenset({"h", "ʔ", "ː", "ˈ", "ˌ"})

_IPA_TO_VISEME: dict[str, str] = {
    # Bilabial closed lips
    "p": "A",
    "b": "A",
    "m": "A",
    # Labiodental teeth-on-lip
    "f": "G",
    "v": "G",
    # Lateral tongue-up
    "l": "H",
    # Wide open vowels
    "ɒː": "D",
    "ɑː": "D",
    "ɑ": "D",
    "aː": "D",
    "a": "D",
    "æ": "D",
    # Rounded mid vowels
    "o": "E",
    "oː": "E",
    "ɔ": "E",
    "ɔː": "E",
    # Puckered tight rounded vowels / glides
    "uː": "F",
    "u": "F",
    "ʊ": "F",
    "w": "F",
    # Mid-open / spread front vowels
    "e": "C",
    "ɛ": "C",
    "iː": "C",
    "i": "C",
    "ɪ": "C",
    "ə": "C",
    "ʌ": "C",
    # Clenched/narrow consonants
    "t": "B",
    "d": "B",
    "s": "B",
    "z": "B",
    "ʃ": "B",
    "ʒ": "B",
    "tʃ": "B",
    "dʒ": "B",
    "k": "B",
    "g": "B",
    "ɡ": "B",
    "q": "B",
    "ɣ": "B",
    "x": "B",
    "r": "B",
    "ɾ": "B",
    "n": "B",
    "ŋ": "B",
    "j": "B",
    "θ": "B",
    "ð": "B",
}

# Valid Persian two-consonant syllable codas for CV(C)(C) OOV epenthesis.
_VALID_PERSIAN_CODAS: frozenset[tuple[str, str]] = frozenset(
    {
        ("s", "t"),
        ("ʃ", "t"),
        ("f", "t"),
        ("x", "t"),
        ("r", "d"),
        ("r", "t"),
        ("r", "ɡ"),
        ("r", "k"),
        ("r", "z"),
        ("r", "s"),
        ("r", "f"),
        ("r", "m"),
        ("r", "n"),
        ("r", "ʃ"),
        ("n", "d"),
        ("n", "ɡ"),
        ("n", "dʒ"),
        ("n", "t"),
        ("n", "k"),
        ("n", "s"),
        ("m", "b"),
        ("l", "b"),
        ("l", "k"),
        ("l", "m"),
        ("s", "m"),
        ("s", "n"),
        ("s", "k"),
        ("ʃ", "m"),
        ("z", "m"),
        ("b", "r"),
        ("k", "r"),
        ("h", "r"),
        ("s", "r"),
        ("f", "r"),
        ("z", "r"),
        ("t", "r"),
    }
)
_LABIAL_ONSETS: frozenset[str] = frozenset({"b", "p", "m", "x", "ɣ"})
_FRONT_PREFIX_ONSETS: frozenset[str] = frozenset({"b", "k", "t", "p"})

# Lazy-loaded adapters cache to keep module import pure-stdlib and fast.
_NLP_HELPERS_CACHE: dict[str, Any] = {}


def _get_nlp_helpers() -> dict[str, Any]:
    """Lazily load pure-Python Persian NLP helpers from ``persian_nlp.adapters``."""
    if _NLP_HELPERS_CACHE:
        return _NLP_HELPERS_CACHE
    try:
        from persiancraft.providers.persian_nlp import adapters as nlp_adapters

        _NLP_HELPERS_CACHE["tanwin_adverbs"] = getattr(nlp_adapters, "_TANWIN_ADVERBS", {})
        _NLP_HELPERS_CACHE["is_pronounced_final_heh"] = getattr(
            nlp_adapters, "_is_pronounced_final_heh", None
        )
        _NLP_HELPERS_CACHE["adapter"] = nlp_adapters.PersianG2pTinyAdapter()
    except Exception:
        _NLP_HELPERS_CACHE["tanwin_adverbs"] = {}
        _NLP_HELPERS_CACHE["is_pronounced_final_heh"] = None
        _NLP_HELPERS_CACHE["adapter"] = None
    return _NLP_HELPERS_CACHE


def _normalize_persian_token(raw: str) -> str:
    """Normalize Arabic variants and strip inline tags / edge punctuation, keeping diacritics."""
    text = _INLINE_TAG_RE.sub("", str(raw or "")).strip()
    text = (
        text.replace("ي", "ی")
        .replace("ك", "ک")
        .replace("ة", "ه")
        .replace("ؤ", "و")
        .replace("\u0640", "")
    )
    return text.strip(_STRIP_EDGE_PUNCT)


def _strip_diacritics(text: str) -> str:
    return "".join(ch for ch in text if ch not in _DIACRITIC_SET)


def _is_pronounced_final_heh_safe(bare_word: str) -> bool:
    helpers = _get_nlp_helpers()
    fn = helpers.get("is_pronounced_final_heh")
    if callable(fn):
        return bool(fn(bare_word))
    return bare_word.endswith(("اه", "وه")) or bare_word in {
        "ده",
        "مه",
        "توجه",
        "وجه",
        "شبه",
        "فقه",
        "شبیه",
        "توجیه",
        "رفاه",
        "ته",
    }


def _parse_ipa_string(ipa: str) -> list[str]:
    """Split a compact IPA string into phoneme tokens (preserving digraphs and length marks)."""
    tokens: list[str] = []
    s = str(ipa or "").strip().strip("/")
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in {" ", ".", "ˈ", "ˌ", "-", "_"}:
            i += 1
            continue
        if i + 1 < n and s[i : i + 2] in {"dʒ", "tʃ", "ɒː", "ɑː", "aː", "iː", "uː", "oː", "ɔː"}:
            tokens.append(s[i : i + 2])
            i += 2
            continue
        if ch == "g":
            tokens.append("ɡ")
        elif ch != "ː":
            tokens.append(ch)
        i += 1
    return tokens


def _epenthesize_consonant_run(
    run: list[str], *, word_initial: bool, word_final: bool
) -> list[str]:
    """Insert Persian short vowels into an unvocalized consonant cluster obeying CV(C)(C)."""
    k = len(run)
    if k == 0:
        return []
    if k == 1:
        return list(run)
    if k == 2:
        if word_final and (run[0], run[1]) in _VALID_PERSIAN_CODAS and not word_initial:
            return list(run)
        vowel = "e" if (word_initial and run[0] in _FRONT_PREFIX_ONSETS) else "æ"
        return [run[0], vowel, run[1]]
    if k == 3:
        if (run[1], run[2]) in _VALID_PERSIAN_CODAS:
            vowel = "o" if run[0] in _LABIAL_ONSETS else "æ"
            return [run[0], vowel, run[1], run[2]]
        v1 = "e" if run[0] in _FRONT_PREFIX_ONSETS else "æ"
        return [run[0], v1, run[1], "æ", run[2]]

    # 4+ consonants: greedy CV syllables, keeping a valid final CVCC cluster when present.
    out: list[str] = []
    idx = 0
    while idx < k:
        rem = k - idx
        if rem == 3 and (run[idx + 1], run[idx + 2]) in _VALID_PERSIAN_CODAS:
            v = "o" if run[idx] in _LABIAL_ONSETS else "æ"
            out.extend([run[idx], v, run[idx + 1], run[idx + 2]])
            break
        if rem == 2:
            if word_final and out and (run[idx], run[idx + 1]) in _VALID_PERSIAN_CODAS:
                out.extend([run[idx], run[idx + 1]])
            else:
                v = "o" if run[idx] in _LABIAL_ONSETS else "æ"
                out.extend([run[idx], v, run[idx + 1]])
            break
        if rem == 1:
            out.append(run[idx])
            break
        v = "o" if (idx == 0 and run[idx] in _LABIAL_ONSETS) else "æ"
        out.extend([run[idx], v])
        idx += 1
    return out


def _oov_persian_to_ipa(word_with_diacritics: str) -> list[str]:
    """Rule-based Persian grapheme-to-IPA with silent و, 4-way و, final ه, Tanwin, and CV(C)(C)."""
    raw = word_with_diacritics.replace(_ZWNJ, "")
    bare = _strip_diacritics(raw)
    if not bare:
        return []

    # Build character + attached diacritic pairs.
    units: list[tuple[str, str]] = []
    for ch in raw:
        if ch in _DIACRITIC_SET:
            if units:
                base, diac = units[-1]
                units[-1] = (base, diac + ch)
        else:
            units.append((ch, ""))

    seq: list[tuple[str, bool]] = []  # (ipa_token, is_vowel)
    n = len(units)
    i = 0
    while i < n:
        ch, diac = units[i]
        is_first = i == 0
        is_last = i == n - 1
        next_ch = units[i + 1][0] if i + 1 < n else ""
        prev_is_vowel = bool(seq and seq[-1][1])

        # Silent vav (خوا -> xɒː, e.g. خواب / خواهم / خواستن / خواندن)
        if (
            ch == "خ"
            and not diac
            and i + 2 < n
            and units[i + 1][0] == "و"
            and units[i + 2][0] in {"ا", "آ"}
        ):
            seq.append(("x", False))
            seq.append(("ɒː", True))
            i += 3
            continue

        # Tanwin on final ا / ه
        if "\u064b" in diac:  # fathatan -> æn
            seq.append(("æ", True))
            seq.append(("n", False))
            i += 1
            continue
        if "\u064c" in diac:  # dammatan -> on
            seq.append(("o", True))
            seq.append(("n", False))
            i += 1
            continue
        if "\u064d" in diac:  # kasratan -> en
            seq.append(("e", True))
            seq.append(("n", False))
            i += 1
            continue

        # Vowels & matres lectionis
        if ch == "آ":
            seq.append(("ɒː", True))
        elif ch in {"ا", "أ", "إ"}:
            if is_first:
                if "\u0650" in diac or ch == "إ":
                    seq.append(("e", True))
                elif "\u064f" in diac:
                    seq.append(("o", True))
                else:
                    seq.append(("æ", True))
            else:
                seq.append(("ɒː", True))
        elif ch == "و":
            # 4-way و disambiguation:
            # 1) standalone و -> /o/
            # 2) initial و or intervocalic/pre-long-vowel و -> /v/
            # 3) post-consonant و -> /uː/ (or /o/ when explicit damma)
            if n == 1:
                seq.append(("o", True))
            elif is_first or prev_is_vowel or next_ch in {"ا", "آ", "ی"}:
                seq.append(("v", False))
            elif "\u064f" in diac:
                seq.append(("o", True))
            else:
                seq.append(("uː", True))
        elif ch == "ی":
            if is_first or prev_is_vowel or next_ch in {"ا", "آ", "و"}:
                seq.append(("j", False))
            else:
                seq.append(("iː", True))
        elif ch == "ۀ":
            seq.append(("e", True))
            seq.append(("j", False))
            seq.append(("e", True))
        elif ch == "ه":
            if is_last and not is_first and not _is_pronounced_final_heh_safe(bare):
                seq.append(("e", True))
                if "\u0654" in diac:
                    seq.append(("j", False))
                    seq.append(("e", True))
            else:
                seq.append(("h", False))
        else:
            ipa_c = _PERSIAN_CONSONANT_TO_IPA.get(ch)
            if ipa_c is not None:
                seq.append((ipa_c, False))
                if "\u0651" in diac:
                    seq.append((ipa_c, False))

        # Explicit short diacritics after consonant
        if "\u064e" in diac:
            seq.append(("æ", True))
        elif "\u064f" in diac:
            seq.append(("o", True))
        elif "\u0650" in diac:
            seq.append(("e", True))

        i += 1

    # Apply CV(C)(C) epenthesis over contiguous consonant runs when no explicit vowel sits inside.
    out: list[str] = []
    idx = 0
    total = len(seq)
    has_any_vowel = any(is_v for _, is_v in seq)
    while idx < total:
        if seq[idx][1]:
            out.append(seq[idx][0])
            idx += 1
            continue
        run_start = idx
        run: list[str] = []
        while idx < total and not seq[idx][1]:
            run.append(seq[idx][0])
            idx += 1
        word_initial = run_start == 0
        word_final = idx == total
        if len(run) >= 2:
            out.extend(
                _epenthesize_consonant_run(
                    run,
                    word_initial=word_initial and (not has_any_vowel or len(run) >= 2),
                    word_final=word_final,
                )
            )
        else:
            out.extend(run)

    # Guarantee at least one vocalic nucleus for bare 1-2 consonant stems.
    if out and not any(tok in _IPA_VOWELS for tok in out):
        if len(out) == 1:
            out.append("æ")
        else:
            out.insert(1, "æ")
    return out


def _english_word_to_ipa(word: str) -> list[str]:
    """Compact CharAI-style English digraph/vowel to IPA mapper for bilingual text."""
    s = re.sub(r"[^a-z]", "", word.lower())
    if not s:
        return []
    # Drop silent trailing 'e' on 3+ letter words when preceded by consonant + vowel earlier.
    if (
        len(s) >= 3
        and s.endswith("e")
        and s[-2] not in "aeiouy"
        and any(c in "aeiouy" for c in s[:-1])
    ):
        s = s[:-1]

    digraphs: dict[str, str] = {
        "th": "θ",
        "sh": "ʃ",
        "ch": "tʃ",
        "ph": "f",
        "oo": "uː",
        "ee": "iː",
        "ea": "iː",
        "oa": "oː",
        "ow": "o",
        "ai": "e",
        "ay": "e",
        "ou": "uː",
        "au": "ɒː",
        "ng": "ŋ",
        "ck": "k",
        "qu": "k",
    }
    singles: dict[str, str] = {
        "a": "æ",
        "e": "e",
        "i": "i",
        "o": "o",
        "u": "u",
        "y": "i",
        "b": "b",
        "c": "k",
        "d": "d",
        "f": "f",
        "g": "ɡ",
        "h": "h",
        "j": "dʒ",
        "k": "k",
        "l": "l",
        "m": "m",
        "n": "n",
        "p": "p",
        "q": "k",
        "r": "r",
        "s": "s",
        "t": "t",
        "v": "v",
        "w": "w",
        "x": "k",
        "z": "z",
    }
    out: list[str] = []
    i = 0
    while i < len(s):
        if i + 1 < len(s) and s[i : i + 2] in digraphs:
            out.append(digraphs[s[i : i + 2]])
            i += 2
            continue
        mapped = singles.get(s[i])
        if mapped:
            out.append(mapped)
        i += 1
    return out


def _vowel_indices(phonemes: Sequence[str]) -> list[int]:
    return [i for i, ph in enumerate(phonemes) if ph in _IPA_VOWELS]


def persian_word_to_ipa_phonemes(
    word: str,
    *,
    has_ezafe: bool = False,
    homograph_ipa: str | None = None,
) -> tuple[list[str], int]:
    """Convert a Persian (or Latin) word into ``(ipa_phonemes, primary_stress_idx)``.

    Applies Persian morphological stress rules:
    - Verbal prefixes ``می‌`` / ``نمی‌`` / subjunctive ``بـ`` carry initial primary stress.
    - Enclitics (``ـم / ـت / ـش``) and Ezafe (``-e / -je``) remain unstressed so primary
      stress stays on the final stem vowel.
    """
    norm = _normalize_persian_token(word)
    if not norm:
        return [], -1

    # Latin / English token path
    if _LATIN_CHAR_RE.search(norm) and not _PERSIAN_CHAR_RE.search(norm):
        ipa_en = _english_word_to_ipa(norm)
        v_idxs = _vowel_indices(ipa_en)
        return ipa_en, (v_idxs[0] if v_idxs else -1)

    # Restore unambiguous Tanwin adverbs (e.g., واقعا -> واقعاً)
    helpers = _get_nlp_helpers()
    tanwin_map: Mapping[str, str] = helpers.get("tanwin_adverbs") or {}
    bare = _strip_diacritics(norm)
    if bare in tanwin_map and "\u064b" not in norm:
        norm = tanwin_map[bare]
        bare = _strip_diacritics(norm)

    # Detect explicit trailing Ezafe (kasra ـِ, ۀ, or هٔ) and strip BEFORE stress selection!
    explicit_ezafe = False
    if norm.endswith("\u0650"):
        explicit_ezafe = True
        norm = norm[:-1]
        bare = _strip_diacritics(norm)
    elif norm.endswith("ۀ"):
        explicit_ezafe = True
        norm = norm[:-1] + "ه"
        bare = _strip_diacritics(norm)
    elif norm.endswith("ه\u0654"):
        explicit_ezafe = True
        norm = norm[:-1]
        bare = _strip_diacritics(norm)

    eff_ezafe = has_ezafe or explicit_ezafe
    initial_stress = False

    # 1. Context-disambiguated HomoRich homograph override
    if homograph_ipa:
        phonemes = _parse_ipa_string(homograph_ipa)
    # 2. Direct core lexicon match (preserving initial stress for verbal prefixes)
    elif norm in _PERSIAN_LEXICON or bare in _PERSIAN_LEXICON:
        phonemes = list(_PERSIAN_LEXICON.get(norm) or _PERSIAN_LEXICON[bare])
        if bare.startswith(
            ("می" + _ZWNJ, "نمی" + _ZWNJ, "میخو", "میش", "ببخش", "برو", "ببین", "بگو", "بزن")
        ):
            initial_stress = True
    else:
        # 3. Morphological affix decomposition
        prefix_ipa: list[str] = []
        stem = norm
        stem_bare = bare

        if stem_bare.startswith("نمی" + _ZWNJ) and len(stem_bare) > 5:
            prefix_ipa = ["n", "e", "m", "iː"]
            stem = stem.split(_ZWNJ, 1)[1] if _ZWNJ in stem else stem[4:]
            stem_bare = _strip_diacritics(stem)
            initial_stress = True
        elif stem_bare.startswith("می" + _ZWNJ) and len(stem_bare) > 4:
            prefix_ipa = ["m", "iː"]
            stem = stem.split(_ZWNJ, 1)[1] if _ZWNJ in stem else stem[3:]
            stem_bare = _strip_diacritics(stem)
            initial_stress = True
        elif (
            stem_bare.startswith("ب")
            and len(stem_bare) >= 4
            and stem_bare[1:] in _PERSIAN_LEXICON
        ):
            prefix_ipa = ["b", "e"]
            stem = stem[1:]
            stem_bare = _strip_diacritics(stem)
            initial_stress = True

        # Unstressed possessive enclitics (پدرم -> پدر + æm)
        enclitic_ipa: list[str] = []
        if (
            not prefix_ipa
            and len(stem_bare) >= 4
            and stem_bare[-1] in {"م", "ت", "ش"}
            and stem_bare[:-1] in _PERSIAN_LEXICON
        ):
            enc_c = {"م": "m", "ت": "t", "ش": "ʃ"}[stem_bare[-1]]
            enclitic_ipa = ["æ", enc_c]
            stem = stem[:-1]
            stem_bare = stem_bare[:-1]

        if stem in _PERSIAN_LEXICON or stem_bare in _PERSIAN_LEXICON:
            stem_ipa = list(_PERSIAN_LEXICON.get(stem) or _PERSIAN_LEXICON[stem_bare])
        else:
            stem_ipa = _oov_persian_to_ipa(stem)

        phonemes = prefix_ipa + stem_ipa
        stem_end_idx = len(phonemes)
        phonemes.extend(enclitic_ipa)

        # Compute stress strictly before appending unstressed Ezafe
        stem_v_idxs = _vowel_indices(phonemes[:stem_end_idx])
        if initial_stress and prefix_ipa:
            pref_v = _vowel_indices(prefix_ipa)
            stress_idx = pref_v[0] if pref_v else (stem_v_idxs[0] if stem_v_idxs else -1)
        elif stem_v_idxs:
            stress_idx = stem_v_idxs[-1]
        else:
            all_v = _vowel_indices(phonemes)
            stress_idx = all_v[-1] if all_v else -1

        if eff_ezafe:
            if phonemes and phonemes[-1] in _IPA_VOWELS:
                phonemes.extend(["j", "e"])
            else:
                phonemes.append("e")
        return phonemes, stress_idx

    # Stress assignment for homograph / direct lexicon paths
    v_idxs = _vowel_indices(phonemes)
    if initial_stress and v_idxs:
        stress_idx = v_idxs[0]
    elif v_idxs:
        stress_idx = v_idxs[-1]
    else:
        stress_idx = -1

    if eff_ezafe:
        if phonemes and phonemes[-1] in _IPA_VOWELS:
            phonemes.extend(["j", "e"])
        else:
            phonemes.append("e")
    return phonemes, stress_idx


def ipa_phonemes_to_viseme_tokens(
    phonemes: Sequence[str],
    *,
    stress_vowel_idx: int = -1,
    is_emph: bool = False,
) -> list[dict[str, Any]]:
    """Map IPA phonemes into weighted Preston Blair viseme tokens (transparent ``/h, ʔ/``)."""
    tokens: list[dict[str, Any]] = []
    for idx, ph in enumerate(phonemes):
        if ph in _TRANSPARENT_IPA:
            continue
        vis = _IPA_TO_VISEME.get(ph)
        if vis is None:
            continue
        is_vowel = ph in _IPA_VOWELS
        is_stressed = idx == stress_vowel_idx
        if is_vowel:
            weight = 2.0 if ph in _LONG_IPA_VOWELS else 1.4
            if is_stressed:
                weight *= 1.25
        elif vis == "A":
            weight = 1.0
        elif vis == "G":
            weight = 1.05 if idx == 0 else 0.9
        elif vis == "H":
            weight = 0.85
        else:
            weight = 0.65

        tok_emph = bool(is_emph and is_stressed)
        if tokens and tokens[-1]["viseme"] == vis:
            # Collapse identical adjacent visemes while preserving higher weight & stress/emph.
            tokens[-1]["weight"] = round(float(tokens[-1]["weight"]) + weight * 0.45, 3)
            tokens[-1]["stress"] = bool(tokens[-1]["stress"] or is_stressed)
            tokens[-1]["emph"] = bool(tokens[-1]["emph"] or tok_emph)
        else:
            tokens.append(
                {
                    "viseme": vis,
                    "weight": round(weight, 3),
                    "stress": is_stressed,
                    "emph": tok_emph,
                }
            )
    return tokens or [{"viseme": "C", "weight": 1.0, "stress": False, "emph": is_emph}]


def _predict_sentence_context(words: Sequence[str]) -> tuple[set[int], dict[int, str]]:
    """Predict Ezafe indices (with finite-verb guard) and HomoRich homograph IPA per word."""
    ezafe_indices: set[int] = set()
    homograph_map: dict[int, str] = {}
    if not words:
        return ezafe_indices, homograph_map

    helpers = _get_nlp_helpers()
    adapter = helpers.get("adapter")
    if adapter is None:
        return ezafe_indices, homograph_map

    bare_words = [_strip_diacritics(_normalize_persian_token(w)) for w in words]
    sentence = " ".join(bare_words)

    # Map character start offsets in ``sentence`` back to word indices.
    char_to_word: dict[int, int] = {}
    pos = 0
    for idx, bw in enumerate(bare_words):
        char_to_word[pos] = idx
        pos += len(bw) + 1

    # 1. Context-sensitive HomoRich homographs (e.g., مرد/گل/شکر/شیر)
    try:
        matches = adapter.detect_ambiguous_homographs(sentence)
        for m in matches:
            start_ch = m.get("start")
            w_idx = char_to_word.get(start_ch) if isinstance(start_ch, int) else None
            rec = m.get("recommended")
            if (
                w_idx is not None
                and 0 <= w_idx < len(words)
                and isinstance(rec, Mapping)
                and rec.get("ipa")
            ):
                homograph_map[w_idx] = str(rec["ipa"])
    except Exception as exc:
        logger.debug("viseme homograph lookup skipped: %s", exc)

    # 2. Ezafe prediction guarded against finite conjugated verbs (e.g., "خانه بروم")
    try:
        candidates = adapter.predict_ezafe_candidates(sentence)
        for cand in candidates:
            w_idx = cand.get("index")
            if not isinstance(w_idx, int) or not (0 <= w_idx < len(words) - 1):
                continue
            next_bare = bare_words[w_idx + 1]
            if not next_bare or (
                not bool(cand.get("explicit")) and _FINITE_VERB_GUARD_RE.match(next_bare)
            ):
                continue
            if float(cand.get("confidence", 0.0)) >= 0.72:
                ezafe_indices.add(w_idx)
    except Exception as exc:
        logger.debug("viseme ezafe lookup skipped: %s", exc)

    return ezafe_indices, homograph_map


def _cue_duration(cue: dict[str, Any]) -> int:
    return int(cue["end_ms"]) - int(cue["start_ms"])


def _merge_cue_meta(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    """Merge optional metadata while preserving primary viseme & exact schema minimalism."""
    out = dict(primary)
    if "stress" in primary or "stress" in secondary:
        out["stress"] = bool(primary.get("stress", False) or secondary.get("stress", False))
    if "emph" in primary or "emph" in secondary:
        out["emph"] = bool(primary.get("emph", False) or secondary.get("emph", False))
    if "jaw_amp" in primary or "jaw_amp" in secondary:
        a = float(primary.get("jaw_amp", 0.0))
        b = float(secondary.get("jaw_amp", 0.0))
        out["jaw_amp"] = 0.0 if out["viseme"] in {"X", "A"} else round(max(a, b), 3)
    return out


def _can_coalesce_cues(left: dict[str, Any], right: dict[str, Any], coalesce_gap_ms: int) -> bool:
    if left["viseme"] != right["viseme"]:
        return False
    if (int(right["start_ms"]) - int(left["end_ms"])) > coalesce_gap_ms:
        return False
    return left.get("speaker_id") == right.get("speaker_id")


def _coalesce_cue_list(cues: list[dict[str, Any]], coalesce_gap_ms: int) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for cue in cues:
        if merged and _can_coalesce_cues(merged[-1], cue, coalesce_gap_ms):
            prev = merged[-1]
            combined = _merge_cue_meta(prev, cue)
            combined["start_ms"] = prev["start_ms"]
            combined["end_ms"] = max(int(prev["end_ms"]), int(cue["end_ms"]))
            merged[-1] = combined
        else:
            merged.append(dict(cue))
    return merged


def _optimize_v2_three_state(
    cues: list[dict[str, Any]],
    *,
    min_shape_ms: int,
    coalesce_gap_ms: int,
    protect_bilabials: bool,
    bilabial_min_ms: int,
    max_extension_ms: int,
    preserve_vowel_bridges: bool,
    use_vowel_priority: bool,
) -> list[dict[str, Any]]:
    """Rhubarb 3-state mouth optimizer: Idle (X) / Closed (A) / Open (B..H)."""
    work = [dict(c) for c in cues]

    # Pass A: Extend short bilabial 'A' cues leftward (up to max_extension_ms) or rightward.
    if protect_bilabials and bilabial_min_ms > 0:
        for i, cue in enumerate(work):
            if cue["viseme"] != "A":
                continue
            deficit = bilabial_min_ms - _cue_duration(cue)
            if deficit <= 0:
                continue
            if (
                i > 0
                and work[i - 1]["viseme"] != "A"
                and work[i - 1].get("speaker_id") == cue.get("speaker_id")
            ):
                donor = work[i - 1]
                min_donor = 20 if donor["viseme"] == "X" else 40
                avail = max(0, _cue_duration(donor) - min_donor)
                steal = min(deficit, max_extension_ms, avail)
                if steal > 0:
                    donor["end_ms"] = int(donor["end_ms"]) - steal
                    cue["start_ms"] = int(cue["start_ms"]) - steal
                    deficit -= steal
            if (
                deficit > 0
                and i + 1 < len(work)
                and work[i + 1]["viseme"] != "A"
                and work[i + 1].get("speaker_id") == cue.get("speaker_id")
            ):
                donor = work[i + 1]
                min_donor = 20 if donor["viseme"] == "X" else 40
                avail = max(0, _cue_duration(donor) - min_donor)
                steal = min(deficit, max_extension_ms, avail)
                if steal > 0:
                    cue["end_ms"] = int(cue["end_ms"]) + steal
                    donor["start_ms"] = int(donor["start_ms"]) + steal

    # Pass B: Partition into (state, speaker_id) runs: Idle ('X'), Closed ('A'), or Open.
    runs: list[tuple[str, Any, list[dict[str, Any]]]] = []
    for cue in work:
        if _cue_duration(cue) <= 0:
            continue
        state = (
            "X"
            if cue["viseme"] == "X"
            else ("A" if (protect_bilabials and cue["viseme"] == "A") else "O")
        )
        spk = cue.get("speaker_id")
        if runs and runs[-1][0] == state and runs[-1][1] == spk:
            runs[-1][2].append(cue)
        else:
            runs.append((state, spk, [cue]))

    optimized: list[dict[str, Any]] = []
    for state, _spk, run_cues in runs:
        if state in {"X", "A"} or len(run_cues) <= 1:
            optimized.extend(run_cues)
            continue

        # Protect intervocalic same-vowel consonant bridges (بازار D-B-D, بزرگ E-B-E, بروم D-G-D).
        if preserve_vowel_bridges:
            for j in range(1, len(run_cues) - 1):
                cur = run_cues[j]
                left = run_cues[j - 1]
                right = run_cues[j + 1]
                if (
                    cur["viseme"] in _BRIDGE_CONSONANTS
                    and left["viseme"] in _VOWEL_VISEMES
                    and left["viseme"] == right["viseme"]
                    and _cue_duration(cur) < 46
                ):
                    need = 46 - _cue_duration(cur)
                    l_avail = max(0, _cue_duration(left) - 38)
                    r_avail = max(0, _cue_duration(right) - 38)
                    if l_avail + r_avail >= need:
                        take_l = min(l_avail, (need + 1) // 2)
                        take_r = min(r_avail, need - take_l)
                        if take_l + take_r < need:
                            take_l = min(l_avail, need - take_r)
                        left["end_ms"] = int(left["end_ms"]) - take_l
                        cur["start_ms"] = int(cur["start_ms"]) - take_l
                        cur["end_ms"] = int(cur["end_ms"]) + take_r
                        right["start_ms"] = int(right["start_ms"]) + take_r

        # Protect crisp labiodental 'G' (/f, v/) >= 30ms by nudging to 44ms when room exists.
        for j, cur in enumerate(run_cues):
            if cur["viseme"] == "G" and 30 <= _cue_duration(cur) < 44:
                need = 44 - _cue_duration(cur)
                if j + 1 < len(run_cues) and _cue_duration(run_cues[j + 1]) - need >= 45:
                    cur["end_ms"] = int(cur["end_ms"]) + need
                    run_cues[j + 1]["start_ms"] = int(run_cues[j + 1]["start_ms"]) + need
                elif j > 0 and _cue_duration(run_cues[j - 1]) - need >= 45:
                    run_cues[j - 1]["end_ms"] = int(run_cues[j - 1]["end_ms"]) - need
                    cur["start_ms"] = int(cur["start_ms"]) - need

        if use_vowel_priority:
            # Iteratively merge shortest unprotected open cue < min_shape_ms by vowel priority.
            vowel_floor = min(min_shape_ms, 55)
            while len(run_cues) > 1:
                best_idx = -1
                best_dur = min_shape_ms
                for j, cur in enumerate(run_cues):
                    dur = _cue_duration(cur)
                    if dur >= min_shape_ms:
                        continue
                    # Preserve distinct vocalic syllables >= 55ms (e.g. pe-dæ-ræm C->D).
                    if cur["viseme"] in _VOWEL_VISEMES and dur >= vowel_floor:
                        continue
                    # Keep protected same-vowel bridges >= 42ms and crisp labiodental G >= 42ms.
                    if (
                        preserve_vowel_bridges
                        and 0 < j < len(run_cues) - 1
                        and cur["viseme"] in _BRIDGE_CONSONANTS
                        and run_cues[j - 1]["viseme"] in _VOWEL_VISEMES
                        and run_cues[j - 1]["viseme"] == run_cues[j + 1]["viseme"]
                        and dur >= 42
                    ):
                        continue
                    if cur["viseme"] == "G" and dur >= 42:
                        continue
                    if dur < best_dur:
                        best_dur = dur
                        best_idx = j

                if best_idx < 0:
                    break

                cur = run_cues[best_idx]
                cur_prio = _OPEN_PRIORITY.get(cur["viseme"], 1)
                if best_idx == 0:
                    nbr_idx = 1
                elif best_idx == len(run_cues) - 1:
                    nbr_idx = best_idx - 1
                else:
                    l_prio = _OPEN_PRIORITY.get(run_cues[best_idx - 1]["viseme"], 1)
                    r_prio = _OPEN_PRIORITY.get(run_cues[best_idx + 1]["viseme"], 1)
                    nbr_idx = best_idx + 1 if r_prio > l_prio else best_idx - 1

                nbr = run_cues[nbr_idx]
                nbr_prio = _OPEN_PRIORITY.get(nbr["viseme"], 1)
                winner, loser = (cur, nbr) if cur_prio > nbr_prio else (nbr, cur)
                merged_cue = _merge_cue_meta(winner, loser)
                merged_cue["start_ms"] = min(int(cur["start_ms"]), int(nbr["start_ms"]))
                merged_cue["end_ms"] = max(int(cur["end_ms"]), int(nbr["end_ms"]))
                lo = min(best_idx, nbr_idx)
                run_cues[lo : lo + 2] = [merged_cue]
                run_cues = _coalesce_cue_list(run_cues, coalesce_gap_ms)
            optimized.extend(run_cues)
        else:
            run_out: list[dict[str, Any]] = []
            for cue in run_cues:
                if _cue_duration(cue) < min_shape_ms and run_out:
                    prev = run_out[-1]
                    combined = _merge_cue_meta(prev, cue)
                    combined["start_ms"] = prev["start_ms"]
                    combined["end_ms"] = cue["end_ms"]
                    run_out[-1] = combined
                else:
                    run_out.append(cue)
            if len(run_out) >= 2 and _cue_duration(run_out[0]) < min_shape_ms:
                combined = _merge_cue_meta(run_out[1], run_out[0])
                combined["start_ms"] = run_out[0]["start_ms"]
                combined["end_ms"] = run_out[1]["end_ms"]
                run_out[1] = combined
                run_out.pop(0)
            optimized.extend(run_out)

    return _coalesce_cue_list(optimized, coalesce_gap_ms)


def optimize_viseme_cues(
    raw_cues: Sequence[Mapping[str, Any] | tuple[int, int, str]],
    *,
    min_shape_ms: int = 70,
    coalesce_gap_ms: int = 20,
    protect_bilabials: bool = False,
    bilabial_min_ms: int = 55,
    max_extension_ms: int = 60,
    preserve_vowel_bridges: bool = False,
    use_vowel_priority: bool = False,
) -> list[dict[str, Any]]:
    """Apply Rhubarb ``timingOptimization.cpp`` flicker absorption + duplicate coalescing.

    With default flags, preserves legacy v1 predecessor/successor absorption exactly.
    When v2 flags (``protect_bilabials``, ``preserve_vowel_bridges``, ``use_vowel_priority``)
    are enabled, applies full Rhubarb 3-state mouth optimization (Idle / Closed A / Open B..H).
    """
    if isinstance(min_shape_ms, bool) or min_shape_ms < 0:
        raise ValueError("min_shape_ms must be non-negative")
    if isinstance(coalesce_gap_ms, bool) or coalesce_gap_ms < 0:
        raise ValueError("coalesce_gap_ms must be non-negative")
    if isinstance(bilabial_min_ms, bool) or bilabial_min_ms < 0:
        raise ValueError("bilabial_min_ms must be non-negative")
    if isinstance(max_extension_ms, bool) or max_extension_ms < 0:
        raise ValueError("max_extension_ms must be non-negative")

    normalized: list[dict[str, Any]] = []
    for cue in raw_cues:
        if isinstance(cue, Mapping):
            s = max(0, int(cue.get("start_ms", 0)))
            e = max(s, int(cue.get("end_ms", s)))
            sh = str(cue.get("viseme") or cue.get("value") or "X").strip().upper()
            if sh not in VISEME_SHAPES:
                sh = "X"
            if e <= s:
                continue
            item: dict[str, Any] = {"start_ms": s, "end_ms": e, "viseme": sh}
            for opt_key in ("speaker_id", "beat_id", "jaw_amp", "stress", "emph"):
                if opt_key in cue and cue[opt_key] is not None:
                    item[opt_key] = cue[opt_key]
            normalized.append(item)
        else:
            s = max(0, int(cue[0]))
            e = max(s, int(cue[1]))
            sh = str(cue[2]).strip().upper()
            if sh not in VISEME_SHAPES:
                sh = "X"
            if e > s:
                normalized.append({"start_ms": s, "end_ms": e, "viseme": sh})

    if not normalized:
        return []

    pre_merged = _coalesce_cue_list(normalized, coalesce_gap_ms)

    if protect_bilabials or preserve_vowel_bridges or use_vowel_priority:
        return _optimize_v2_three_state(
            pre_merged,
            min_shape_ms=min_shape_ms,
            coalesce_gap_ms=coalesce_gap_ms,
            protect_bilabials=protect_bilabials,
            bilabial_min_ms=bilabial_min_ms,
            max_extension_ms=max_extension_ms,
            preserve_vowel_bridges=preserve_vowel_bridges,
            use_vowel_priority=use_vowel_priority,
        )

    # Legacy 2-state optimization (Idle vs Speech) for exact v1 backward compatibility.
    runs: list[tuple[bool, list[dict[str, Any]]]] = []
    for item in pre_merged:
        is_idle = item["viseme"] == "X"
        if runs and runs[-1][0] == is_idle:
            runs[-1][1].append(item)
        else:
            runs.append((is_idle, [item]))

    optimized: list[dict[str, Any]] = []
    for is_idle, run_cues in runs:
        if is_idle or len(run_cues) <= 1:
            optimized.extend(run_cues)
            continue
        run_out: list[dict[str, Any]] = []
        for cue in run_cues:
            if _cue_duration(cue) < min_shape_ms and run_out:
                prev = run_out[-1]
                combined = _merge_cue_meta(prev, cue)
                combined["start_ms"] = prev["start_ms"]
                combined["end_ms"] = cue["end_ms"]
                run_out[-1] = combined
            else:
                run_out.append(dict(cue))
        if len(run_out) >= 2 and _cue_duration(run_out[0]) < min_shape_ms:
            combined = _merge_cue_meta(run_out[1], run_out[0])
            combined["start_ms"] = run_out[0]["start_ms"]
            combined["end_ms"] = run_out[1]["end_ms"]
            run_out[1] = combined
            run_out.pop(0)
        optimized.extend(run_out)

    return _coalesce_cue_list(optimized, coalesce_gap_ms)


def _extract_word_entries(
    words_or_timeline: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Normalize WordTimelineV1, dict timeline, or word-entry sequence, preserving speaker/beat."""
    total_ms = 0
    if isinstance(words_or_timeline, Mapping):
        total_ms = max(0, int(words_or_timeline.get("total_duration_ms") or 0))
        raw_words = words_or_timeline.get("words") or []
    elif hasattr(words_or_timeline, "words"):
        total_ms = max(0, int(getattr(words_or_timeline, "total_duration_ms", 0) or 0))
        raw_words = getattr(words_or_timeline, "words", [])
    else:
        raw_words = words_or_timeline or []

    entries: list[dict[str, Any]] = []
    for item in raw_words:
        if isinstance(item, Mapping):
            # Prefer spoken ``word`` over caption ``display_word`` (e.g., word="دو", display="۲").
            w = str(item.get("word") or item.get("display_word") or item.get("text") or "").strip()
            s = max(0, int(item.get("start_ms", 0)))
            e = max(s, int(item.get("end_ms", s)))
            spk = str(item.get("speaker_id") or "").strip() or None
            bid = str(item.get("beat_id") or "").strip() or None
        else:
            w = str(getattr(item, "word", "") or getattr(item, "display_word", "") or "").strip()
            s = max(0, int(getattr(item, "start_ms", 0)))
            e = max(s, int(getattr(item, "end_ms", s)))
            spk = str(getattr(item, "speaker_id", "") or "").strip() or None
            bid = str(getattr(item, "beat_id", "") or "").strip() or None
        if w and e > s:
            entries.append(
                {
                    "word": w,
                    "start_ms": s,
                    "end_ms": e,
                    "speaker_id": spk,
                    "beat_id": bid,
                }
            )
            total_ms = max(total_ms, e)
    entries.sort(key=lambda x: (x["start_ms"], x["end_ms"]))
    return entries, total_ms


def _allocate_weighted_word_cues(
    tokens: Sequence[Mapping[str, Any]],
    *,
    w_start: int,
    w_end: int,
    speaker_id: str | None = None,
    beat_id: str | None = None,
    include_v2_meta: bool = False,
) -> list[dict[str, Any]]:
    """Distribute a word's time span across viseme tokens proportionally to phonetic weight."""
    span = w_end - w_start
    if span <= 0 or not tokens:
        return []
    total_weight = sum(max(0.1, float(t.get("weight", 1.0))) for t in tokens)
    out: list[dict[str, Any]] = []
    acc_w = 0.0
    n_tok = len(tokens)
    for idx, tok in enumerate(tokens):
        c_start = w_start + round(span * (acc_w / total_weight))
        acc_w += max(0.1, float(tok.get("weight", 1.0)))
        c_end = w_end if idx == n_tok - 1 else w_start + round(span * (acc_w / total_weight))
        if c_end <= c_start:
            continue
        vis = str(tok["viseme"])
        cue: dict[str, Any] = {"start_ms": c_start, "end_ms": c_end, "viseme": vis}
        if include_v2_meta:
            is_stress = bool(tok.get("stress", False))
            is_emph = bool(tok.get("emph", False))
            cue["speaker_id"] = speaker_id or "narrator"
            if beat_id:
                cue["beat_id"] = beat_id
            cue["stress"] = is_stress
            cue["emph"] = is_emph
            if vis in {"X", "A"}:
                cue["jaw_amp"] = 0.0
            elif is_emph:
                cue["jaw_amp"] = 1.2
            elif is_stress:
                cue["jaw_amp"] = 1.08
            else:
                cue["jaw_amp"] = 0.85
        out.append(cue)
    return out


def _fill_short_interword_gap(
    raw_cues: list[dict[str, Any]],
    *,
    gap_start: int,
    gap_end: int,
    next_first_cue: dict[str, Any],
) -> None:
    """Eliminate <idle_gap_ms flash holes without cutting short bilabials or adding 'X'."""
    if gap_end <= gap_start:
        return
    if raw_cues and raw_cues[-1]["viseme"] != "X":
        prev = raw_cues[-1]
        if prev["viseme"] == "A":
            mid = gap_start + (gap_end - gap_start) // 2
            prev["end_ms"] = mid
            next_first_cue["start_ms"] = mid
        else:
            prev["end_ms"] = gap_end
    else:
        next_first_cue["start_ms"] = gap_start


def _apply_audio_lead(
    cues: list[dict[str, Any]],
    *,
    lead_ms: int,
    total_duration_ms: int,
) -> list[dict[str, Any]]:
    """Shift speech cues earlier by ``lead_ms`` (Disney/Preston Blair visual anticipation)."""
    if lead_ms <= 0 or not cues:
        return cues
    shifted: list[dict[str, Any]] = []
    n = len(cues)
    for i, cue in enumerate(cues):
        item = dict(cue)
        s = int(item["start_ms"])
        e = int(item["end_ms"])
        if item["viseme"] == "X":
            # Leading idle shrinks at end; trailing starts earlier; interior shifts with neighbors.
            new_s = 0 if i == 0 else max(0, s - lead_ms)
            new_e = max(total_duration_ms, e) if i == n - 1 else max(new_s, e - lead_ms)
            if new_e > new_s:
                item["start_ms"] = new_s
                item["end_ms"] = new_e
                shifted.append(item)
        else:
            new_s = max(0, s - lead_ms)
            new_e = max(new_s + 1, e - lead_ms)
            item["start_ms"] = new_s
            item["end_ms"] = new_e
            shifted.append(item)

    # Re-stitch strictly monotonically with zero holes or overlaps.
    stitched: list[dict[str, Any]] = []
    for cue in shifted:
        if not stitched:
            if int(cue["start_ms"]) > 0:
                stitched.append(
                    {
                        "start_ms": 0,
                        "end_ms": int(cue["start_ms"]),
                        "viseme": "X",
                        "speaker_id": cue.get("speaker_id", "narrator"),
                        "stress": False,
                        "emph": False,
                        "jaw_amp": 0.0,
                    }
                )
            stitched.append(cue)
            continue
        prev = stitched[-1]
        if int(cue["start_ms"]) < int(prev["end_ms"]):
            cue["start_ms"] = int(prev["end_ms"])
        elif int(cue["start_ms"]) > int(prev["end_ms"]):
            prev["end_ms"] = int(cue["start_ms"])
        if _cue_duration(cue) > 0:
            stitched.append(cue)

    if stitched and total_duration_ms > int(stitched[-1]["end_ms"]):
        if stitched[-1]["viseme"] == "X":
            stitched[-1]["end_ms"] = total_duration_ms
        else:
            stitched.append(
                {
                    "start_ms": int(stitched[-1]["end_ms"]),
                    "end_ms": total_duration_ms,
                    "viseme": "X",
                    "speaker_id": stitched[-1].get("speaker_id", "narrator"),
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
            )
    return _coalesce_cue_list(stitched, coalesce_gap_ms=0)


def _word_to_viseme_sequence_v1(word: str) -> list[str]:
    """Legacy v1 character-based word-to-viseme mapper retained for API compatibility."""
    shapes: list[str] = []
    for ch in str(word or ""):
        mapped = _CHAR_TO_VISEME.get(ch) or _CHAR_TO_VISEME.get(ch.lower())
        if mapped is not None and (not shapes or shapes[-1] != mapped):
            shapes.append(mapped)
    return shapes or ["C"]


def build_viseme_timeline_from_words(
    words_or_timeline: Any,
    *,
    total_duration_ms: int | None = None,
    min_shape_ms: int = 70,
    idle_gap_ms: int = 120,
) -> list[dict[str, Any]]:
    """Build an optimized 2D puppet viseme timeline from word spans (backward-compatible v1 API)."""
    entries, inferred_total = _extract_word_entries(words_or_timeline)
    eff_total = (
        max(inferred_total, int(total_duration_ms))
        if total_duration_ms is not None
        else inferred_total
    )
    if not entries:
        return [{"start_ms": 0, "end_ms": eff_total, "viseme": "X"}] if eff_total > 0 else []

    raw_cues: list[tuple[int, int, str]] = []
    cursor = 0
    for item in entries:
        w_start = max(cursor, int(item["start_ms"]))
        w_end = max(w_start, int(item["end_ms"]))
        if w_start - cursor >= idle_gap_ms:
            raw_cues.append((cursor, w_start, "X"))
        shapes = _word_to_viseme_sequence_v1(str(item["word"]))
        span = w_end - w_start
        if span <= 0:
            continue
        n_sh = len(shapes)
        for idx, sh in enumerate(shapes):
            c_start = w_start + round(span * idx / n_sh)
            c_end = w_end if idx == n_sh - 1 else w_start + round(span * (idx + 1) / n_sh)
            if c_end > c_start:
                raw_cues.append((c_start, c_end, sh))
        cursor = w_end

    if eff_total - cursor >= idle_gap_ms:
        raw_cues.append((cursor, eff_total, "X"))

    return optimize_viseme_cues(raw_cues, min_shape_ms=min_shape_ms)


def _speech_cues_from_phoneme_timings(
    phoneme_timings: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Convert Tier 0a Piper-LCA IPA phoneme spans into speech-only raw v2 cues."""
    out: list[dict[str, Any]] = []
    for item in phoneme_timings:
        ph = str(item.get("phoneme") or "").strip()
        s = max(0, int(item.get("start_ms", 0)))
        e = max(s, int(item.get("end_ms", s)))
        if e <= s or not ph:
            continue
        spk = str(item.get("speaker_id") or "narrator").strip() or "narrator"
        bid = str(item.get("beat_id") or "").strip() or None
        parsed = _parse_ipa_string(ph)
        mapped = None
        for tok in parsed:
            if tok in _TRANSPARENT_IPA:
                continue
            mapped = _IPA_TO_VISEME.get(tok)
            if mapped:
                break
        if mapped is None:
            mapped = _CHAR_TO_VISEME.get(ph) or _CHAR_TO_VISEME.get(ph.lower())
        if mapped is None:
            continue
        cue: dict[str, Any] = {
            "start_ms": s,
            "end_ms": e,
            "viseme": mapped,
            "speaker_id": spk,
            "stress": bool(item.get("stress", False)),
            "emph": bool(item.get("emph", False)),
            "jaw_amp": 0.0 if mapped in {"X", "A"} else 0.88,
        }
        if bid:
            cue["beat_id"] = bid
        out.append(cue)
    return out


def _stitch_speech_cues_with_gaps(
    speech_cues: Sequence[dict[str, Any]],
    *,
    total_duration_ms: int,
    idle_gap_ms: int,
) -> list[dict[str, Any]]:
    """Chronologically stitch speech cues, inserting idle 'X' on >=idle_gap_ms and filling gaps."""
    ordered = sorted(speech_cues, key=lambda c: (int(c["start_ms"]), int(c["end_ms"])))
    raw_cues: list[dict[str, Any]] = []
    cursor = 0
    for item in ordered:
        cue = dict(item)
        c_start = max(cursor, int(cue["start_ms"]))
        c_end = max(c_start, int(cue["end_ms"]))
        if c_end <= c_start:
            continue
        cue["start_ms"] = c_start
        cue["end_ms"] = c_end
        spk = str(cue.get("speaker_id") or "narrator")
        gap = c_start - cursor
        if gap >= idle_gap_ms:
            raw_cues.append(
                {
                    "start_ms": cursor,
                    "end_ms": c_start,
                    "viseme": "X",
                    "speaker_id": spk,
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
            )
        elif gap > 0:
            if raw_cues and raw_cues[-1].get("speaker_id") == spk:
                _fill_short_interword_gap(
                    raw_cues,
                    gap_start=cursor,
                    gap_end=c_start,
                    next_first_cue=cue,
                )
            else:
                cue["start_ms"] = cursor
        raw_cues.append(cue)
        cursor = c_end

    eff_total = max(total_duration_ms, cursor)
    if eff_total - cursor >= idle_gap_ms:
        last_spk = str(raw_cues[-1].get("speaker_id") or "narrator") if raw_cues else "narrator"
        raw_cues.append(
            {
                "start_ms": cursor,
                "end_ms": eff_total,
                "viseme": "X",
                "speaker_id": last_spk,
                "stress": False,
                "emph": False,
                "jaw_amp": 0.0,
            }
        )
    elif eff_total > cursor and raw_cues:
        raw_cues[-1]["end_ms"] = eff_total
    return raw_cues


def build_viseme_timeline_v2(
    words_or_timeline: Any,
    *,
    total_duration_ms: int | None = None,
    min_shape_ms: int = 70,
    bilabial_min_ms: int = 55,
    idle_gap_ms: int = 120,
    lead_ms: int = 35,
    phoneme_timings: Sequence[Mapping[str, Any]] | None = None,
    phoneme_block_windows: Sequence[tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build Lip-Sync v2 cues with Persian G2P, per-block Tier 0a phonemes, and ``-35ms`` lead."""
    if isinstance(lead_ms, bool) or lead_ms < 0 or lead_ms > 120:
        raise ValueError("lead_ms must be between 0 and 120")

    entries, inferred_total = _extract_word_entries(words_or_timeline)
    eff_total = (
        max(inferred_total, int(total_duration_ms))
        if total_duration_ms is not None
        else inferred_total
    )

    ph_speech_cues = _speech_cues_from_phoneme_timings(phoneme_timings) if phoneme_timings else []
    if ph_speech_cues:
        eff_total = max(eff_total, max(int(c["end_ms"]) for c in ph_speech_cues))

    if not ph_speech_cues and not entries:
        return (
            [
                {
                    "start_ms": 0,
                    "end_ms": eff_total,
                    "viseme": "X",
                    "speaker_id": "narrator",
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
            ]
            if eff_total > 0
            else []
        )

    # Determine which time intervals are already covered by Tier 0a phoneme timings so mixed
    # projects (some blocks with Piper Ceil timings, others without) keep word-based lip-sync!
    covered_windows: list[tuple[int, int]] = []
    if phoneme_block_windows:
        covered_windows = [(int(s), int(e)) for s, e in phoneme_block_windows if int(e) > int(s)]
    elif ph_speech_cues:
        covered_windows = [
            (
                min(int(c["start_ms"]) for c in ph_speech_cues),
                max(int(c["end_ms"]) for c in ph_speech_cues),
            )
        ]

    word_speech_cues: list[dict[str, Any]] = []
    if entries:
        words_list = [str(e["word"]) for e in entries]
        ezafe_indices, homograph_map = _predict_sentence_context(words_list)
        for idx, item in enumerate(entries):
            w_start = int(item["start_ms"])
            w_end = int(item["end_ms"])
            if w_end <= w_start:
                continue
            mid_ms = (w_start + w_end) // 2
            if any(ws <= mid_ms < we for ws, we in covered_windows):
                continue
            word_str = str(item["word"])
            spk = str(item.get("speaker_id") or "narrator")
            bid = item.get("beat_id")
            is_emph = bool(_EMPH_PUNCT_RE.search(word_str))

            phonemes, stress_idx = persian_word_to_ipa_phonemes(
                word_str,
                has_ezafe=(idx in ezafe_indices),
                homograph_ipa=homograph_map.get(idx),
            )
            tokens = ipa_phonemes_to_viseme_tokens(
                phonemes,
                stress_vowel_idx=stress_idx,
                is_emph=is_emph,
            )
            word_speech_cues.extend(
                _allocate_weighted_word_cues(
                    tokens,
                    w_start=w_start,
                    w_end=w_end,
                    speaker_id=spk,
                    beat_id=bid,
                    include_v2_meta=True,
                )
            )

    combined_speech = ph_speech_cues + word_speech_cues
    if not combined_speech:
        return (
            [
                {
                    "start_ms": 0,
                    "end_ms": eff_total,
                    "viseme": "X",
                    "speaker_id": "narrator",
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
            ]
            if eff_total > 0
            else []
        )

    raw_cues = _stitch_speech_cues_with_gaps(
        combined_speech,
        total_duration_ms=eff_total,
        idle_gap_ms=idle_gap_ms,
    )

    optimized = optimize_viseme_cues(
        raw_cues,
        min_shape_ms=min_shape_ms,
        coalesce_gap_ms=0,
        protect_bilabials=True,
        bilabial_min_ms=bilabial_min_ms,
        max_extension_ms=60,
        preserve_vowel_bridges=True,
        use_vowel_priority=True,
    )
    return _apply_audio_lead(optimized, lead_ms=lead_ms, total_duration_ms=eff_total)


def _infer_raw_pcm_rate(
    *,
    sample_rate_hz: int | None = None,
    output_format: str = "",
) -> int:
    if (
        isinstance(sample_rate_hz, int)
        and not isinstance(sample_rate_hz, bool)
        and sample_rate_hz > 0
    ):
        return sample_rate_hz
    fmt = str(output_format or "").strip().lower()
    m = re.match(r"^pcm_(\d{4,6})$", fmt)
    if m:
        rate = int(m.group(1))
        if 8000 <= rate <= 192000:
            return rate
    return 24000


def _decode_voice_audio_mono_floats(
    audio_path: Path,
    *,
    sample_rate_hz: int | None = None,
    channels: int = 1,
    output_format: str = "",
) -> tuple[list[float], int] | None:
    """Decode voice-only audio into mono floats ``[-1, 1]`` (zero external deps for WAV/PCM)."""
    if not audio_path.is_file():
        return None
    suffix = audio_path.suffix.lower()
    if suffix == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                sr = wf.getframerate()
                ch = wf.getnchannels()
                sw = wf.getsampwidth()
                n_frames = wf.getnframes()
                if sr <= 0 or ch <= 0 or sw != 2 or n_frames <= 0:
                    return None
                # Cap decoded length to 60 minutes @ 48kHz to prevent memory blowups
                max_frames = min(n_frames, sr * 3600)
                raw = wf.readframes(max_frames)
            total_ints = len(raw) // 2
            ints = struct.unpack(f"<{total_ints}h", raw[: total_ints * 2])
            if ch == 1:
                return [v / 32768.0 for v in ints], sr
            mono = [
                sum(ints[i : i + ch]) / (32768.0 * ch) for i in range(0, len(ints) - ch + 1, ch)
            ]
            return mono, sr
        except (OSError, EOFError, wave.Error, struct.error):
            return None

    if suffix == ".pcm" or str(output_format or "").strip().lower().startswith("pcm_"):
        try:
            sr = _infer_raw_pcm_rate(sample_rate_hz=sample_rate_hz, output_format=output_format)
            ch = channels if isinstance(channels, int) and channels > 0 else 1
            max_bytes = sr * 3600 * ch * 2
            with audio_path.open("rb") as fh:
                raw = fh.read(max_bytes)
            total_ints = len(raw) // 2
            if total_ints <= 0:
                return None
            ints = struct.unpack(f"<{total_ints}h", raw[: total_ints * 2])
            if ch == 1:
                return [v / 32768.0 for v in ints], sr
            mono = [
                sum(ints[i : i + ch]) / (32768.0 * ch) for i in range(0, len(ints) - ch + 1, ch)
            ]
            return mono, sr
        except (OSError, struct.error):
            return None

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    try:
        proc = subprocess.run(  # noqa: S603 - fixed local ffmpeg voice PCM decode argv
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    raw = proc.stdout
    total_ints = len(raw) // 2
    if total_ints <= 0:
        return None
    ints = struct.unpack(f"<{total_ints}h", raw[: total_ints * 2])
    return [v / 32768.0 for v in ints], 16000


def _build_norm_rms_frames(
    floats: Sequence[float],
    *,
    sample_rate: int,
    frame_ms: int,
) -> list[float]:
    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_frames = len(floats) // hop
    if n_frames <= 0:
        return []
    rms_vals: list[float] = []
    for idx in range(n_frames):
        seg = floats[idx * hop : (idx + 1) * hop]
        rms_vals.append(math.sqrt(sum(x * x for x in seg) / len(seg)))
    non_zero = sorted(v for v in rms_vals if v > 1e-6)
    if not non_zero:
        return [0.0] * n_frames
    p95 = non_zero[min(len(non_zero) - 1, int(0.95 * (len(non_zero) - 1)))]
    denom = max(p95, 1e-6)
    return [min(1.25, v / denom) for v in rms_vals]


def _detect_timeline_silence_runs(
    rms_segments: Sequence[tuple[float, float, float]],
    *,
    silence_gate: float,
    min_silence_ms: int,
    max_frame_gap_ms: float,
) -> list[tuple[int, int]]:
    """Detect contiguous >=min_silence_ms silence across the full RMS timeline (breaks on gaps)."""
    runs: list[tuple[int, int]] = []
    run_s: float | None = None
    run_e: float = 0.0
    prev_end: float | None = None
    for seg_s, seg_e, val in rms_segments:
        if prev_end is not None and (seg_s - prev_end) > max_frame_gap_ms:
            if run_s is not None and (run_e - run_s) >= min_silence_ms:
                runs.append((round(run_s), round(run_e)))
            run_s = None
        if val < silence_gate:
            if run_s is None:
                run_s = seg_s
            run_e = seg_e
        else:
            if run_s is not None and (run_e - run_s) >= min_silence_ms:
                runs.append((round(run_s), round(run_e)))
            run_s = None
        prev_end = seg_e
    if run_s is not None and (run_e - run_s) >= min_silence_ms:
        runs.append((round(run_s), round(run_e)))
    return runs


def fuse_viseme_cues_with_voice_pcm(
    cues: Sequence[Mapping[str, Any]],
    *,
    block_artifacts: Sequence[Mapping[str, Any]] | None = None,
    pcm_samples: Sequence[float] | bytes | bytearray | None = None,
    sample_rate: int = 16000,
    post_atempo: float = 1.0,
    frame_ms: int = 20,
    silence_gate: float = 0.06,
    min_silence_ms: int = 140,
) -> list[dict[str, Any]]:
    """Fuse viseme cues with clean voice-only RMS (BGM/SFX immune, ``post_atempo`` aligned)."""
    if not cues:
        return []
    if not math.isfinite(post_atempo) or post_atempo <= 0.0:
        raise ValueError("post_atempo must be a finite positive float")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")

    # Build sorted timeline-aligned 20ms normalized RMS segments [(seg_start_ms, seg_end_ms, rms)].
    rms_segments: list[tuple[float, float, float]] = []
    if pcm_samples is not None:
        if isinstance(pcm_samples, (bytes, bytearray)):
            n_s = len(pcm_samples) // 2
            floats = [v / 32768.0 for v in struct.unpack(f"<{n_s}h", pcm_samples[: n_s * 2])]
        else:
            floats = [float(x) for x in pcm_samples]
        norm_frames = _build_norm_rms_frames(floats, sample_rate=sample_rate, frame_ms=frame_ms)
        step_video_ms = frame_ms / post_atempo
        for idx, val in enumerate(norm_frames):
            rms_segments.append((idx * step_video_ms, (idx + 1) * step_video_ms, val))
    elif block_artifacts:
        raw_offset_ms = 0.0
        for art in block_artifacts:
            audio_p = art.get("audio_path")
            if not audio_p:
                continue
            raw_ch = art.get("channels")
            eff_ch = int(raw_ch) if isinstance(raw_ch, int) and not isinstance(raw_ch, bool) else 1
            raw_sr = art.get("sample_rate_hz")
            eff_sr = (
                int(raw_sr)
                if isinstance(raw_sr, int) and not isinstance(raw_sr, bool)
                else None
            )
            decoded = _decode_voice_audio_mono_floats(
                Path(str(audio_p)),
                sample_rate_hz=eff_sr,
                channels=eff_ch,
                output_format=str(art.get("output_format") or ""),
            )
            if decoded is None:
                continue
            b_floats, b_sr = decoded
            explicit_off = art.get("aligned_offset_ms")
            block_base_raw_ms = (
                float(explicit_off)
                if isinstance(explicit_off, (int, float)) and not isinstance(explicit_off, bool)
                else raw_offset_ms
            )
            norm_frames = _build_norm_rms_frames(b_floats, sample_rate=b_sr, frame_ms=frame_ms)
            for idx, val in enumerate(norm_frames):
                s_vid = (block_base_raw_ms + idx * frame_ms) / post_atempo
                e_vid = (block_base_raw_ms + (idx + 1) * frame_ms) / post_atempo
                rms_segments.append((s_vid, e_vid, val))
            raw_dur_ms = (len(b_floats) * 1000.0) / float(b_sr)
            raw_offset_ms = block_base_raw_ms + raw_dur_ms

    if not rms_segments:
        return [dict(c) for c in cues]

    rms_segments.sort(key=lambda seg: seg[0])
    rms_ends = [seg[1] for seg in rms_segments]
    timeline_silences = _detect_timeline_silence_runs(
        rms_segments,
        silence_gate=silence_gate,
        min_silence_ms=min_silence_ms,
        max_frame_gap_ms=(frame_ms / post_atempo) * 1.5,
    )
    sil_ends = [sr[1] for sr in timeline_silences]

    fused: list[dict[str, Any]] = []
    for raw_cue in cues:
        cue = dict(raw_cue)
        s_ms = int(cue["start_ms"])
        e_ms = int(cue["end_ms"])
        vis = str(cue["viseme"])
        if vis in {"X", "A"} or e_ms <= s_ms:
            cue["jaw_amp"] = 0.0
            fused.append(cue)
            continue

        # O(log M) binary search to locate only RMS frames overlapping [s_ms, e_ms).
        start_idx = bisect.bisect_right(rms_ends, float(s_ms))
        overlapping: list[tuple[float, float, float]] = []
        for k in range(start_idx, len(rms_segments)):
            seg_s, seg_e, val = rms_segments[k]
            if seg_s >= e_ms:
                break
            overlapping.append((max(float(s_ms), seg_s), min(float(e_ms), seg_e), val))
        if not overlapping:
            fused.append(cue)
            continue

        # Intersect cue with timeline-wide verified silence runs (catches cross-cue pauses!).
        sil_idx = bisect.bisect_right(sil_ends, s_ms)
        silent_runs: list[tuple[int, int]] = []
        for k in range(sil_idx, len(timeline_silences)):
            sil_s, sil_e = timeline_silences[k]
            if sil_s >= e_ms:
                break
            cs = max(s_ms, sil_s)
            ce = min(e_ms, sil_e)
            if ce > cs:
                silent_runs.append((cs, ce))

        if not silent_runs:
            mean_rms = sum(v for _, _, v in overlapping) / len(overlapping)
            peak_rms = max(v for _, _, v in overlapping)
            cue["jaw_amp"] = round(min(1.25, max(0.28, 0.35 + 0.70 * mean_rms)), 3)
            if vis in _VOWEL_VISEMES and peak_rms >= 0.82:
                cue["stress"] = True
            fused.append(cue)
            continue

        # Split open cue around verified silence runs, injecting 'X' with jaw_amp=0.0.
        sub_cursor = s_ms
        for sil_s, sil_e in silent_runs:
            sil_s = max(sub_cursor, min(e_ms, sil_s))
            sil_e = max(sil_s, min(e_ms, sil_e))
            if sil_s > sub_cursor:
                sub_frames = [v for a, b, v in overlapping if b > sub_cursor and a < sil_s]
                sub_mean = sum(sub_frames) / len(sub_frames) if sub_frames else 0.5
                sub_cue = dict(cue)
                sub_cue["start_ms"] = sub_cursor
                sub_cue["end_ms"] = sil_s
                sub_cue["jaw_amp"] = round(min(1.25, max(0.28, 0.35 + 0.70 * sub_mean)), 3)
                fused.append(sub_cue)
            if sil_e > sil_s:
                fused.append(
                    {
                        "start_ms": sil_s,
                        "end_ms": sil_e,
                        "viseme": "X",
                        "speaker_id": cue.get("speaker_id", "narrator"),
                        "stress": False,
                        "emph": False,
                        "jaw_amp": 0.0,
                    }
                )
            sub_cursor = sil_e
        if e_ms > sub_cursor:
            sub_frames = [v for a, b, v in overlapping if b > sub_cursor and a < e_ms]
            sub_mean = sum(sub_frames) / len(sub_frames) if sub_frames else 0.5
            sub_cue = dict(cue)
            sub_cue["start_ms"] = sub_cursor
            sub_cue["end_ms"] = e_ms
            sub_cue["jaw_amp"] = round(min(1.25, max(0.28, 0.35 + 0.70 * sub_mean)), 3)
            fused.append(sub_cue)

    return _coalesce_cue_list(fused, coalesce_gap_ms=0)


def _derive_speech_phrases(
    cues: Sequence[Mapping[str, Any]],
    *,
    phrase_gap_ms: int = 180,
) -> list[list[int]]:
    """Group active speech cues into breath phrases separated by ``>= phrase_gap_ms`` idle."""
    phrases: list[list[int]] = []
    cur_start: int | None = None
    cur_end: int = 0
    for cue in cues:
        vis = str(cue.get("viseme") or "X")
        s = int(cue.get("start_ms", 0))
        e = int(cue.get("end_ms", s))
        if e <= s:
            continue
        if vis == "X":
            if cur_start is not None and (e - s) >= phrase_gap_ms:
                phrases.append([cur_start, cur_end])
                cur_start = None
        else:
            if cur_start is None:
                cur_start = s
            cur_end = e
    if cur_start is not None and cur_end > cur_start:
        phrases.append([cur_start, cur_end])
    return phrases


def _cap_cue_list(cues: list[dict[str, Any]], limit: int = MAX_VISEME_CUES) -> list[dict[str, Any]]:
    """Compress oversized cue streams to ``<= limit`` while preserving full-timeline coverage.

    Never truncates the tail or freezes a speech cue over discarded material: iteratively
    merges the shortest adjacent same-speaker speech pairs across the whole timeline first,
    retaining all pauses ('X'), speaker turns, and late-video articulation.
    """
    if len(cues) <= limit or limit <= 0:
        return cues if limit > 0 else []

    work = [dict(c) for c in cues]
    # Fast batch reduction passes: double the merge duration threshold until len(work) <= limit.
    thresh_ms = 80
    while len(work) > limit and thresh_ms <= 60_000:
        reduced: list[dict[str, Any]] = []
        i = 0
        n = len(work)
        while i < n:
            cur = work[i]
            if (
                reduced
                and len(work) - (i - len(reduced)) > limit
                and cur["viseme"] != "X"
                and reduced[-1]["viseme"] != "X"
                and cur.get("speaker_id") == reduced[-1].get("speaker_id")
                and min(_cue_duration(reduced[-1]), _cue_duration(cur)) <= thresh_ms
            ):
                p_prev = _OPEN_PRIORITY.get(reduced[-1]["viseme"], 2)
                p_cur = _OPEN_PRIORITY.get(cur["viseme"], 2)
                winner, loser = (cur, reduced[-1]) if p_cur > p_prev else (reduced[-1], cur)
                merged = _merge_cue_meta(winner, loser)
                merged["start_ms"] = reduced[-1]["start_ms"]
                merged["end_ms"] = cur["end_ms"]
                reduced[-1] = merged
            else:
                reduced.append(cur)
            i += 1
        if len(reduced) == len(work):
            thresh_ms *= 2
        else:
            work = reduced
            thresh_ms = int(thresh_ms * 1.5)

    # Final fallback if still over limit (e.g., >limit alternating X/speech micro-turns):
    # merge adjacent pairs keeping total span intact across the full timeline.
    while len(work) > limit and len(work) >= 2:
        step_out: list[dict[str, Any]] = []
        i = 0
        while i < len(work):
            if i + 1 < len(work) and len(step_out) + (len(work) - i) > limit:
                a, b = work[i], work[i + 1]
                winner, loser = (a, b) if _cue_duration(a) >= _cue_duration(b) else (b, a)
                merged = _merge_cue_meta(winner, loser)
                merged["start_ms"] = a["start_ms"]
                merged["end_ms"] = b["end_ms"]
                step_out.append(merged)
                i += 2
            else:
                step_out.append(work[i])
                i += 1
        work = step_out
    return work


def _synthesize_preview_words_from_beats(beats: Sequence[Any]) -> tuple[list[dict[str, Any]], int]:
    """Generate deterministic preview-only word spans when no TTS WordTimeline exists."""
    words: list[dict[str, Any]] = []
    cursor_ms = 0
    for beat in beats:
        if isinstance(beat, Mapping):
            text = str(beat.get("display_text") or beat.get("tts_text") or "").strip()
            b_start = int(beat.get("start_ms", cursor_ms))
            b_end = int(beat.get("end_ms", b_start + int(beat.get("target_duration_ms", 0) or 0)))
            spk = str(beat.get("speaker_id") or "narrator").strip() or "narrator"
            bid = str(beat.get("id") or "").strip() or None
        else:
            text = str(
                getattr(beat, "display_text", "") or getattr(beat, "tts_text", "") or ""
            ).strip()
            b_start = cursor_ms
            b_end = b_start + max(0, int(getattr(beat, "target_duration_ms", 0) or 0))
            spk = str(getattr(beat, "speaker_id", "narrator") or "narrator").strip() or "narrator"
            bid = str(getattr(beat, "id", "") or "").strip() or None

        cursor_ms = max(cursor_ms, b_end)
        cleaned = _INLINE_TAG_RE.sub(" ", text).strip()
        toks = [t for t in cleaned.split() if t]
        span = b_end - b_start
        if not toks or span <= 0:
            continue
        weights = [max(1, len(_strip_diacritics(_normalize_persian_token(t)))) for t in toks]
        w_sum = sum(weights)
        acc = 0
        for tok, wt in zip(toks, weights, strict=True):
            ws = b_start + round(span * acc / w_sum)
            acc += wt
            we = b_start + round(span * acc / w_sum)
            if we > ws:
                words.append(
                    {
                        "word": tok,
                        "start_ms": ws,
                        "end_ms": we,
                        "speaker_id": spk,
                        "beat_id": bid,
                    }
                )
    return words, cursor_ms


def build_viseme_bundle_payload(
    words_or_timeline: Any,
    *,
    beats: Sequence[Any] | None = None,
    block_artifacts: Sequence[Mapping[str, Any]] | None = None,
    post_atempo: float = 1.0,
    total_duration_ms: int | None = None,
    lead_ms: int = 35,
    min_shape_ms: int = 70,
    bilabial_min_ms: int = 55,
    idle_gap_ms: int = 120,
) -> dict[str, Any]:
    """Build complete ``render_bundle`` Lip-Sync v2 payload (global + per-speaker + phrases)."""
    entries, inferred_total = _extract_word_entries(words_or_timeline)
    if not entries and beats:
        entries, beat_total = _synthesize_preview_words_from_beats(beats)
        inferred_total = max(inferred_total, beat_total)

    eff_total = (
        max(inferred_total, int(total_duration_ms))
        if total_duration_ms is not None
        else inferred_total
    )

    # Collect optional Tier 0a Piper-LCA phoneme_timings per block (1/post_atempo).
    # Track exact video-clock windows of blocks that have usable phoneme timings so blocks
    # without Ceil metadata seamlessly keep aligned word-based Persian G2P lip-sync!
    collected_phonemes: list[dict[str, Any]] = []
    phoneme_block_windows: list[tuple[int, int]] = []
    if block_artifacts and math.isfinite(post_atempo) and post_atempo > 0.0:
        raw_offset_ms = 0
        for art in block_artifacts:
            ph_list = art.get("phoneme_timings")
            explicit_off = art.get("aligned_offset_ms")
            explicit_dur = art.get("aligned_duration_ms")
            base_off = (
                int(explicit_off)
                if isinstance(explicit_off, int) and not isinstance(explicit_off, bool)
                else raw_offset_ms
            )
            spk = str(art.get("speaker_id") or "narrator").strip() or "narrator"
            block_added: list[dict[str, Any]] = []
            block_max_end = 0
            if isinstance(ph_list, Sequence) and not isinstance(ph_list, (str, bytes)):
                for ph in ph_list:
                    if not isinstance(ph, Mapping):
                        continue
                    ps = max(0, int(ph.get("start_ms", 0)))
                    pe = max(ps, int(ph.get("end_ms", ps)))
                    block_max_end = max(block_max_end, pe)
                    scaled_s = round((base_off + ps) / post_atempo)
                    scaled_e = max(scaled_s + 1, round((base_off + pe) / post_atempo))
                    block_added.append(
                        {
                            "phoneme": str(ph.get("phoneme") or ""),
                            "start_ms": scaled_s,
                            "end_ms": scaled_e,
                            "speaker_id": str(ph.get("speaker_id") or spk),
                            "beat_id": ph.get("beat_id"),
                            "stress": bool(ph.get("stress", False)),
                            "emph": bool(ph.get("emph", False)),
                        }
                    )
            if block_added:
                collected_phonemes.extend(block_added)
                win_s = round(base_off / post_atempo)
                win_dur = (
                    int(explicit_dur)
                    if isinstance(explicit_dur, int)
                    and not isinstance(explicit_dur, bool)
                    and explicit_dur > 0
                    else block_max_end
                )
                win_e = max(
                    round((base_off + win_dur) / post_atempo),
                    max(int(p["end_ms"]) for p in block_added),
                )
                if win_e > win_s:
                    phoneme_block_windows.append((win_s, win_e))
            if (
                isinstance(explicit_dur, int)
                and not isinstance(explicit_dur, bool)
                and explicit_dur > 0
            ):
                raw_offset_ms = base_off + explicit_dur
            elif block_max_end > 0:
                raw_offset_ms = base_off + block_max_end

    global_cues = build_viseme_timeline_v2(
        entries,
        total_duration_ms=eff_total,
        min_shape_ms=min_shape_ms,
        bilabial_min_ms=bilabial_min_ms,
        idle_gap_ms=idle_gap_ms,
        lead_ms=lead_ms,
        phoneme_timings=collected_phonemes or None,
        phoneme_block_windows=phoneme_block_windows or None,
    )

    if block_artifacts:
        global_cues = fuse_viseme_cues_with_voice_pcm(
            global_cues,
            block_artifacts=block_artifacts,
            post_atempo=post_atempo,
        )

    global_cues = _cap_cue_list(global_cues, MAX_VISEME_CUES)

    # Discover all speakers across cues and beats (preserving insertion order).
    speakers: list[str] = []
    for cue in global_cues:
        spk = str(cue.get("speaker_id") or "narrator").strip() or "narrator"
        if spk not in speakers:
            speakers.append(spk)
    if beats:
        for b in beats:
            raw_spk = (
                b.get("speaker_id") if isinstance(b, Mapping) else getattr(b, "speaker_id", None)
            )
            spk = str(raw_spk or "narrator").strip() or "narrator"
            if spk not in speakers:
                speakers.append(spk)
    if not speakers:
        speakers = ["narrator"]

    viseme_tracks: dict[str, list[dict[str, Any]]] = {}
    speech_phrases: dict[str, list[list[int]]] = {}
    for spk in speakers:
        track: list[dict[str, Any]] = []
        for cue in global_cues:
            cue_spk = str(cue.get("speaker_id") or "narrator").strip() or "narrator"
            if cue_spk == spk:
                track.append(dict(cue))
            else:
                other_speaking = cue["viseme"] != "X"
                idle_cue: dict[str, Any] = {
                    "start_ms": int(cue["start_ms"]),
                    "end_ms": int(cue["end_ms"]),
                    "viseme": "X",
                    "speaker_id": spk,
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
                if other_speaking:
                    idle_cue["listening"] = True
                    idle_cue["active_speaker_id"] = cue_spk
                track.append(idle_cue)
        # Coalesce adjacent identical idle states per speaker while preserving listening turns.
        compact_track: list[dict[str, Any]] = []
        for item in track:
            if (
                compact_track
                and compact_track[-1]["viseme"] == item["viseme"] == "X"
                and compact_track[-1].get("listening") == item.get("listening")
                and compact_track[-1].get("active_speaker_id") == item.get("active_speaker_id")
                and int(item["start_ms"]) <= int(compact_track[-1]["end_ms"])
            ):
                compact_track[-1]["end_ms"] = max(
                    int(compact_track[-1]["end_ms"]), int(item["end_ms"])
                )
            else:
                compact_track.append(item)
        viseme_tracks[spk] = _cap_cue_list(compact_track, MAX_VISEME_CUES)
        speech_phrases[spk] = _derive_speech_phrases(viseme_tracks[spk])

    return {
        "viseme_version": "2.0",
        "viseme_timebase": "global_ms",
        "viseme_lead_ms": lead_ms,
        "viseme_cues": global_cues,
        "viseme_tracks": viseme_tracks,
        "speech_phrases": speech_phrases,
    }


def _slice_cue_list(
    cues: Sequence[Mapping[str, Any]],
    *,
    run_start_ms: int,
    run_end_ms: int,
    effective_run_dur_ms: int,
    default_speaker: str = "narrator",
) -> list[dict[str, Any]]:
    sliced: list[dict[str, Any]] = []
    for raw in cues:
        if not isinstance(raw, Mapping):
            continue
        cs = int(raw.get("start_ms", 0) or 0)
        ce = int(raw.get("end_ms", cs) or cs)
        if ce <= run_start_ms or cs >= run_end_ms:
            continue
        # Clip speech strictly to source [run_start_ms, run_end_ms) before tail padding!
        clipped_ce = min(ce, run_end_ms)
        ns = max(0, cs - run_start_ms)
        ne = min(effective_run_dur_ms, clipped_ce - run_start_ms)
        if ne <= ns:
            continue
        copy = dict(raw)
        copy["start_ms"] = ns
        copy["end_ms"] = ne
        sliced.append(copy)

    if not sliced:
        return (
            [
                {
                    "start_ms": 0,
                    "end_ms": effective_run_dur_ms,
                    "viseme": "X",
                    "speaker_id": default_speaker,
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
            ]
            if effective_run_dur_ms > 0
            else []
        )
    if int(sliced[0]["start_ms"]) > 0:
        sliced.insert(
            0,
            {
                "start_ms": 0,
                "end_ms": int(sliced[0]["start_ms"]),
                "viseme": "X",
                "speaker_id": str(sliced[0].get("speaker_id") or default_speaker),
                "stress": False,
                "emph": False,
                "jaw_amp": 0.0,
            },
        )
    if int(sliced[-1]["end_ms"]) < effective_run_dur_ms:
        if sliced[-1]["viseme"] == "X":
            sliced[-1]["end_ms"] = effective_run_dur_ms
        else:
            sliced.append(
                {
                    "start_ms": int(sliced[-1]["end_ms"]),
                    "end_ms": effective_run_dur_ms,
                    "viseme": "X",
                    "speaker_id": str(sliced[-1].get("speaker_id") or default_speaker),
                    "stress": False,
                    "emph": False,
                    "jaw_amp": 0.0,
                }
            )
    return sliced


def slice_viseme_bundle_payload(
    render_bundle: Mapping[str, Any],
    *,
    run_start_ms: int,
    run_end_ms: int,
    effective_run_dur_ms: int,
) -> dict[str, Any]:
    """Slice and time-shift bundle ``viseme_cues``, ``viseme_tracks``, and ``speech_phrases``."""
    out: dict[str, Any] = {}
    raw_cues = render_bundle.get("viseme_cues")
    if isinstance(raw_cues, Sequence) and not isinstance(raw_cues, (str, bytes)):
        out["viseme_cues"] = _slice_cue_list(
            raw_cues,
            run_start_ms=run_start_ms,
            run_end_ms=run_end_ms,
            effective_run_dur_ms=effective_run_dur_ms,
        )

    raw_tracks = render_bundle.get("viseme_tracks")
    if isinstance(raw_tracks, Mapping):
        shifted_tracks: dict[str, list[dict[str, Any]]] = {}
        shifted_phrases: dict[str, list[list[int]]] = {}
        for spk, track in raw_tracks.items():
            if not isinstance(track, Sequence) or isinstance(track, (str, bytes)):
                continue
            spk_str = str(spk)
            sliced_track = _slice_cue_list(
                track,
                run_start_ms=run_start_ms,
                run_end_ms=run_end_ms,
                effective_run_dur_ms=effective_run_dur_ms,
                default_speaker=spk_str,
            )
            shifted_tracks[spk_str] = sliced_track
            shifted_phrases[spk_str] = _derive_speech_phrases(sliced_track)
        out["viseme_tracks"] = shifted_tracks
        out["speech_phrases"] = shifted_phrases
    return out


def extract_visemes_from_pcm16(
    samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    silence_rms: float = 0.012,
    min_shape_ms: int = 70,
) -> list[dict[str, Any]]:
    """Acoustic 4-band formant + RMS viseme fallback (uLipSync-style, zero external deps)."""
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if not math.isfinite(silence_rms) or silence_rms < 0.0:
        raise ValueError("silence_rms must be a finite non-negative float")

    if isinstance(samples, (bytes, bytearray)):
        if len(samples) % 2 != 0:
            raise ValueError("PCM16 buffer must have even byte length")
        n = len(samples) // 2
        ints = struct.unpack(f"<{n}h", samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in samples]

    total_samples = len(floats)
    if total_samples == 0:
        return []

    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_frames = total_samples // hop
    if n_frames == 0:
        return []

    # 4 vocal formant probes: F1-low (300Hz), F1-open (750Hz), F2 (1600Hz), fricative (3200Hz)
    nyquist = sample_rate * 0.5
    probe_freqs = (300.0, 750.0, 1600.0, 3200.0)
    coeffs = [
        2.0 * math.cos(2.0 * math.pi * min(f, nyquist * 0.92) / float(sample_rate))
        for f in probe_freqs
    ]

    raw_cues: list[tuple[int, int, str]] = []
    for f_idx in range(n_frames):
        seg = floats[f_idx * hop : (f_idx + 1) * hop]
        rms = math.sqrt(sum(x * x for x in seg) / len(seg))
        s_ms = round(f_idx * hop * 1000.0 / float(sample_rate))
        e_ms = round((f_idx + 1) * hop * 1000.0 / float(sample_rate))
        if e_ms <= s_ms:
            continue
        if rms < silence_rms:
            raw_cues.append((s_ms, e_ms, "X"))
            continue

        energies: list[float] = []
        for coeff in coeffs:
            s1 = 0.0
            s2 = 0.0
            for x in seg:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            energies.append(max(1e-12, s1 * s1 + s2 * s2 - coeff * s1 * s2))

        e_low, e_open, e_mid, e_high = energies
        dominant = max(range(4), key=lambda k: energies[k])
        if dominant == 3:
            shape = "B" if e_high > 2.0 * e_mid else "G"
        elif dominant == 1:
            shape = "D" if rms >= silence_rms * 3.5 else "C"
        elif dominant == 2:
            shape = "C"
        else:
            shape = "F" if e_low > 2.5 * e_open else "E"
        raw_cues.append((s_ms, e_ms, shape))

    return optimize_viseme_cues(raw_cues, min_shape_ms=min_shape_ms)
