"""Persian linguistic engine: normalization, tag stripping, orphan binding, BiDi & crosswalk."""

from __future__ import annotations

import difflib
import html
import re
from typing import Any

NBSP = "\u00a0"
ZWNJ = "\u200c"

# Arabic codepoints that must be normalized to Persian equivalents.
ARABIC_CODEPOINTS: tuple[str, ...] = ("\u064a", "\u0643", "\u0649")

# Forward-binding short Persian particles/prepositions (must not be orphaned at line end).
FORWARD_PARTICLES: frozenset[str] = frozenset(
    {"در", "به", "از", "با", "تا", "که", "و", "یا", "بر", "بی"}
)

# Backward-binding Persian postposition (must not be orphaned at line start).
BACKWARD_PARTICLES: frozenset[str] = frozenset({"را"})

# Persian imperfective verbal prefixes (bind to preceding compound verb noun or following stem).
VERBAL_PREFIXES: tuple[str, ...] = (f"می{ZWNJ}", f"نمی{ZWNJ}")

_SENTENCE_END_PUNCT: tuple[str, ...] = (".", "،", "؛", "!", "؟", ":", "…", "»", ")", "]")
_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}"

# ElevenLabs v3/v4 [audio tags] and inline /IPA/ phonetic markers.
_AUDIO_TAG_RE = re.compile(r"\[([^\[\]\n]{1,80})\]")
_IPA_MARKER_RE = re.compile(
    r"(?<![\w:/])/(?![/\s])([^/\n]{1,64}?)(?<!\s)/(?![\w/])"
)
_COMBINED_TAG_RE = re.compile(
    r"(?P<audio_tag>\[[^\[\]\n]{1,80}\])"
    r"|(?P<ipa>(?<![\w:/])/(?![/\s])[^/\n]{1,64}?(?<!\s)/(?![\w/]))"
)

# Persian/Arabic diacritics (harakat + superscript alef) stripped for token matching.
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")

# Persian/Arabic script letter detection.
_RTL_LETTER_RE = re.compile(r"[\u0600-\u06ff]")

# LTR token runs (Latin brands/words, numbers, currency, measurements, versions).
_LTR_ATOM = (
    r"(?:[$€£¥+#](?=[A-Za-z0-9])|[-+](?=[0-9]))?"
    r"[A-Za-z0-9]+"
    r"(?:[._:/\-+][A-Za-z0-9]+)*"
    r"(?:%|\+\+|#)?"
)
_LTR_RUN_RE = re.compile(rf"{_LTR_ATOM}(?:[ \u00a0]+{_LTR_ATOM})*")


def has_arabic_codepoints(text: str) -> bool:
    """Return True if text contains unnormalized Arabic Yeh/Kaf/Alef Maksura codepoints."""
    return any(ch in text for ch in ARABIC_CODEPOINTS)


def normalize_persian(text: str) -> str:
    """Normalize Arabic Yeh/Kaf to Persian, collapse extra spaces, and preserve valid ZWNJ."""
    if not text:
        return ""
    out = (
        text.replace("\u064a", "\u06cc")
        .replace("\u0649", "\u06cc")
        .replace("\u0643", "\u06a9")
    )
    # Collapse repeated ZWNJ into a single ZWNJ while preserving valid ZWNJ boundaries.
    out = re.sub(rf"{ZWNJ}+", ZWNJ, out)
    # Collapse horizontal ASCII whitespace (preserving NBSP \u00A0 and intentional newlines).
    out = re.sub(r"[ \t\f\v]+", " ", out)
    # Trim regular spaces around newlines without removing NBSP.
    out = re.sub(r" *\r?\n *", "\n", out)
    return out.strip(" \t\r\n")


def _is_valid_ipa_candidate(inner: str) -> bool:
    """Exclude purely numeric spans (e.g. /12/) from IPA marker stripping."""
    stripped = inner.strip()
    if not stripped:
        return False
    return any(ch.isalpha() for ch in stripped)


def strip_audio_tags(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Strip ElevenLabs [audio tags] and inline /IPA/ markers, returning (safe_text, spans)."""
    if not text:
        return "", []

    stripped_spans: list[dict[str, Any]] = []
    parts: list[str] = []
    cursor = 0

    for match in _COMBINED_TAG_RE.finditer(text):
        raw = match.group(0)
        if match.group("audio_tag") is not None:
            kind = "audio_tag"
            value = raw[1:-1].strip()
        else:
            value = raw[1:-1].strip()
            if not _is_valid_ipa_candidate(value):
                continue
            kind = "ipa"

        parts.append(text[cursor : match.start()])
        stripped_spans.append(
            {
                "kind": kind,
                "raw": raw,
                "value": value,
                "start": match.start(),
                "end": match.end(),
            }
        )
        cursor = match.end()

    parts.append(text[cursor:])
    cleaned = "".join(parts)
    # Clean up extra spaces left behind by removed tags and tighten space before punctuation.
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([،؛.!؟:])", r"\1", cleaned)
    cleaned = re.sub(r" *\r?\n *", "\n", cleaned)
    return cleaned.strip(" \t\r\n"), stripped_spans


def has_audio_tags(text: str) -> bool:
    """Return True if text contains any ElevenLabs [audio tag] or inline /IPA/ marker."""
    _, spans = strip_audio_tags(text)
    return len(spans) > 0


def _strip_edge_punct(token: str) -> str:
    return token.strip(_EDGE_PUNCT)


def bind_persian_orphans(text: str) -> str:
    """Bind Persian particles/prepositions and verbal prefixes with NBSP to prevent orphans."""
    if not text:
        return ""

    bound_lines: list[str] = []
    for line in text.split("\n"):
        tokens = [tok for tok in line.split(" ") if tok]
        if len(tokens) <= 1:
            bound_lines.append("".join(tokens))
            continue

        out_parts: list[str] = [tokens[0]]
        for idx in range(len(tokens) - 1):
            left = tokens[idx]
            right = tokens[idx + 1]

            left_norm = normalize_persian(left)
            right_norm = normalize_persian(right)
            left_core = _strip_edge_punct(left_norm)
            right_core = _strip_edge_punct(right_norm)
            left_ends_sentence = left.endswith(_SENTENCE_END_PUNCT)

            bind = not left_ends_sentence and (
                left_core in FORWARD_PARTICLES
                or left_norm in VERBAL_PREFIXES
                or right_core in BACKWARD_PARTICLES
                or right_norm.startswith(VERBAL_PREFIXES)
            )

            out_parts.append(NBSP if bind else " ")
            out_parts.append(right)

        bound_lines.append("".join(out_parts))

    return "\n".join(bound_lines)


def _best_balanced_split(
    chunks: list[str],
    max_chars_per_line: int,
    target_lines: int,
) -> list[str]:
    """Find optimal balanced partition of indivisible chunks into exact `target_lines` lines."""
    n = len(chunks)
    if target_lines <= 1 or n <= 1:
        return [" ".join(chunks)]
    target_lines = min(target_lines, n)

    # Precompute line length for every span chunks[i:j].
    prefix = [0] * (n + 1)
    for idx, ch in enumerate(chunks):
        prefix[idx + 1] = prefix[idx] + len(ch)

    def span_len(i: int, j: int) -> int:
        # Length of " ".join(chunks[i:j])
        return (prefix[j] - prefix[i]) + (j - i - 1)

    total_len = span_len(0, n)
    ideal = total_len / target_lines

    # Cost tuple: (overflow_line_count, total_overflow_chars, squared_imbalance)
    inf_cost = (10**9, 10**9, float("inf"))
    dp: list[list[tuple[int, int, float]]] = [[inf_cost] * (n + 1) for _ in range(target_lines + 1)]
    parent: list[list[int]] = [[-1] * (n + 1) for _ in range(target_lines + 1)]
    dp[0][0] = (0, 0, 0.0)

    for line_idx in range(1, target_lines + 1):
        for end in range(line_idx, n + 1):
            best = inf_cost
            best_start = -1
            for start in range(line_idx - 1, end):
                prev = dp[line_idx - 1][start]
                if prev[0] >= 10**9:
                    continue
                length = span_len(start, end)
                overflow = max(0, length - max_chars_per_line)
                cand = (
                    prev[0] + (1 if overflow > 0 else 0),
                    prev[1] + overflow,
                    prev[2] + (length - ideal) ** 2,
                )
                if cand < best:
                    best = cand
                    best_start = start
            dp[line_idx][end] = best
            parent[line_idx][end] = best_start

    # Reconstruct splits.
    lines: list[str] = []
    cur = n
    for line_idx in range(target_lines, 0, -1):
        start = parent[line_idx][cur]
        lines.append(" ".join(chunks[start:cur]))
        cur = start
    lines.reverse()
    return lines


def wrap_rtl_caption_lines(
    text: str,
    *,
    max_chars_per_line: int = 22,
    max_lines: int = 2,
) -> list[str]:
    """Wrap RTL caption text respecting NBSP bindings, balancing lines, and enforcing max_lines."""
    if max_chars_per_line < 1:
        raise ValueError("max_chars_per_line must be >= 1")
    if max_lines < 1:
        raise ValueError("max_lines must be >= 1")

    flattened = re.sub(r"[ \t\r\n]+", " ", text).strip(" ")
    if not flattened:
        return []

    bound = bind_persian_orphans(flattened)
    chunks = [chunk for chunk in bound.split(" ") if chunk]
    if not chunks:
        return []

    joined = " ".join(chunks)
    if len(joined) <= max_chars_per_line or max_lines == 1 or len(chunks) == 1:
        return [joined]

    # Pick the minimum line count (up to max_lines) that avoids overflow; if none avoids
    # overflow, use max_lines so text is evenly distributed within the line cap.
    best_lines: list[str] | None = None
    for line_count in range(2, min(max_lines, len(chunks)) + 1):
        candidate = _best_balanced_split(chunks, max_chars_per_line, line_count)
        best_lines = candidate
        if all(len(line) <= max_chars_per_line for line in candidate):
            return candidate

    return best_lines if best_lines is not None else [joined]


def has_mixed_bidi(text: str) -> bool:
    """Return True when text mixes RTL Persian/Arabic letters with LTR Latin/digit runs."""
    return bool(_RTL_LETTER_RE.search(text) and _LTR_RUN_RE.search(text))


def isolate_bidi_html(text: str) -> str:
    """Escape HTML chars (&, <, >) and isolate LTR runs in <bdi dir="ltr">...</bdi>."""
    if not text:
        return ""

    parts: list[str] = []
    cursor = 0
    for match in _LTR_RUN_RE.finditer(text):
        if match.start() > cursor:
            parts.append(html.escape(text[cursor : match.start()], quote=False))
        ltr_escaped = html.escape(match.group(0), quote=False)
        parts.append(f'<bdi dir="ltr">{ltr_escaped}</bdi>')
        cursor = match.end()

    if cursor < len(text):
        parts.append(html.escape(text[cursor:], quote=False))
    return "".join(parts)


def _tokenize_for_crosswalk(text: str) -> list[str]:
    stripped, _ = strip_audio_tags(text)
    normalized = normalize_persian(stripped).replace(NBSP, " ")
    return [tok for tok in re.split(r"\s+", normalized) if tok]


def _canonical_token_key(token: str) -> str:
    no_diacritics = _DIACRITICS_RE.sub("", token)
    return _strip_edge_punct(no_diacritics).lower()


def build_token_crosswalk(display_text: str, tts_text: str) -> list[dict[str, Any]]:
    """Map display tokens to normalized/expanded TTS tokens for locked caption highlighting."""
    display_tokens = _tokenize_for_crosswalk(display_text)
    tts_tokens = _tokenize_for_crosswalk(tts_text)

    display_keys = [_canonical_token_key(tok) for tok in display_tokens]
    tts_keys = [_canonical_token_key(tok) for tok in tts_tokens]

    matcher = difflib.SequenceMatcher(None, display_keys, tts_keys, autojunk=False)
    crosswalk: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                d_idx = i1 + offset
                t_idx = j1 + offset
                d_tok = display_tokens[d_idx]
                t_tok = tts_tokens[t_idx]
                match_type = "exact" if d_tok == t_tok else "normalized"
                crosswalk.append(
                    {
                        "display_index": d_idx,
                        "display_token": d_tok,
                        "tts_indices": [t_idx],
                        "tts_tokens": [t_tok],
                        "match_type": match_type,
                    }
                )
        elif tag == "replace":
            d_count = i2 - i1
            t_count = j2 - j1
            for offset in range(d_count):
                d_idx = i1 + offset
                t_start = j1 + (offset * t_count) // d_count
                t_end = j1 + ((offset + 1) * t_count) // d_count
                if t_end <= t_start:
                    clamped = min(t_start, j2 - 1)
                    t_indices = [clamped]
                else:
                    t_indices = list(range(t_start, t_end))
                crosswalk.append(
                    {
                        "display_index": d_idx,
                        "display_token": display_tokens[d_idx],
                        "tts_indices": t_indices,
                        "tts_tokens": [tts_tokens[idx] for idx in t_indices],
                        "match_type": "expanded",
                    }
                )
        elif tag == "delete":
            for d_idx in range(i1, i2):
                crosswalk.append(
                    {
                        "display_index": d_idx,
                        "display_token": display_tokens[d_idx],
                        "tts_indices": [],
                        "tts_tokens": [],
                        "match_type": "deleted",
                    }
                )
        elif tag == "insert":
            t_indices = list(range(j1, j2))
            crosswalk.append(
                {
                    "display_index": None,
                    "display_token": "",
                    "tts_indices": t_indices,
                    "tts_tokens": [tts_tokens[idx] for idx in t_indices],
                    "match_type": "inserted",
                }
            )

    return crosswalk


def estimate_persian_duration_ms(text: str, *, wpm: float = 155.0) -> int:
    """Estimate spoken Persian duration in milliseconds from word count and speaking rate."""
    if wpm <= 0:
        raise ValueError("wpm must be strictly positive")

    cleaned, _ = strip_audio_tags(text)
    normalized = normalize_persian(cleaned).replace(NBSP, " ")
    words = [tok for tok in re.split(r"\s+", normalized) if _strip_edge_punct(tok)]
    if not words:
        return 0
    return int(round((len(words) / wpm) * 60_000))
