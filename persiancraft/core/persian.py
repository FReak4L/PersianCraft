"""Persian linguistic engine: normalization, tag stripping, orphan binding, BiDi & crosswalk."""

from __future__ import annotations

import difflib
import html
import re
import unicodedata
from collections.abc import Callable
from typing import Any

NBSP = "\u00a0"
ZWNJ = "\u200c"
LRI = "\u2066"
PDI = "\u2069"

# Arabic/variant codepoints that must be normalized to canonical Persian equivalents.
ARABIC_CODEPOINTS: tuple[str, ...] = (
    "\u064a",
    "\u0643",
    "\u0649",
    "\u06aa",
    "\u06be",
    "\u0640",
)

# Arabic Presentation Forms-A (U+FB50–U+FDFF) and Forms-B (U+FE70–U+FEFF).
_ARABIC_PRES_FORMS_RE = re.compile(r"[\ufb50-\ufdff\ufe70-\ufeff]+")

# Canonical Perso-Arabic folding table (excludes ZWNJ/NBSP; strips Kashida, BOM, ZWSP,
# Trojan Source BiDi override/isolate controls, and maps UTS #55 line-break spoofers).
_PERSIAN_FOLD_TABLE = str.maketrans(
    {
        "\u064a": "\u06cc",
        "\u0649": "\u06cc",
        "\u06d2": "\u06cc",
        "\u06d3": "\u06cc",
        "\u06ce": "\u06cc",
        "\u0643": "\u06a9",
        "\u06aa": "\u06a9",
        "\u06be": "\u0647",
        "\u06c1": "\u0647",
        "\u06c3": "\u0647",
        "\u06d5": "\u0647",
        "\u0629": "\u0647",
        "\u06c0": "\u0647\u0654",
        "\u06c2": "\u0647\u0654",
        "\u0640": "",
        "\ufeff": "",
        "\u200b": "",
        "\u202a": "",
        "\u202b": "",
        "\u202c": "",
        "\u202d": "",
        "\u202e": "",
        "\u2066": "",
        "\u2067": "",
        "\u2068": "",
        "\u2069": "",
        "\u0085": "\n",
        "\u2028": "\n",
        "\u2029": "\n",
    }
)

# Cap stacked Zalgo combining marks (Arabic harakat + Latin combining diacritics) to <= 2.
_ZALGO_COMBINING_RE = re.compile(
    r"([\u064b-\u065f\u0670\u0300-\u036f]{2})[\u064b-\u065f\u0670\u0300-\u036f]+"
)
_ZWNJ_OR_HORIZ_SPACE_RE = re.compile(rf"[ \t\f\v{ZWNJ}]+")
_NEWLINE_SPACE_RE = re.compile(r" ?\r?\n ?")
_EZAFE_SUFFIXES: tuple[str, ...] = ("\u0650", "\u0647\u0654", "\u06c0", f"\u0647{ZWNJ}\u06cc")

# Forward-binding short Persian particles/prepositions (must not be orphaned at line end).
FORWARD_PARTICLES: frozenset[str] = frozenset(
    {"در", "به", "از", "با", "تا", "که", "و", "یا", "بر", "بی"}
)

# Backward-binding Persian postposition (must not be orphaned at line start).
BACKWARD_PARTICLES: frozenset[str] = frozenset({"را"})

# Persian imperfective verbal prefixes (bind to preceding compound verb noun or following stem).
VERBAL_PREFIXES: tuple[str, ...] = (f"می{ZWNJ}", f"نمی{ZWNJ}")

# Core bare light verbs that stay bound to a preceding non-particle Persian word.
_BARE_LIGHT_VERBS: frozenset[str] = frozenset({"کرد", "شد", "داد", "زد", "گرفت", "داشت"})

# Clause-level punctuation preferred as caption line-break boundaries.
_CLAUSE_BREAK_PUNCT: tuple[str, ...] = ("،", "؛", "—", ":")

# Numeric-only token detector for binding number + unit/noun pairs (e.g. ۵۰ دلار، ۳ ثانیه).
_NUM_ONLY_RE = re.compile(r"^[+-]?[0-9۰-۹٠-٩]+(?:[.,٬٫][0-9۰-۹٠-٩]+)*$")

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

# Invisible joiners (ZWNJ/ZWJ) and combining diacritics excluded from visible glyph width.
_INVISIBLE_GLYPH_RE = re.compile(r"[\u200c\u200d\u064b-\u065f\u0670]")

# Persian/Arabic script letter detection.
_RTL_LETTER_RE = re.compile(r"[\u0600-\u06ff]")

# LTR token runs (Latin brands/words, @handles, numbers, currency, measurements, versions).
_LTR_ATOM = (
    r"(?:[@$€£¥+#](?=[A-Za-z0-9])|[-+](?=[0-9]))?"
    r"[A-Za-z0-9]+"
    r"(?:[.,_:/\-+][A-Za-z0-9]+)*"
    r"(?:%|\+\+|#)?"
)
_LTR_RUN_RE = re.compile(rf"{_LTR_ATOM}(?:[ \u00a0]+{_LTR_ATOM})*")


def has_arabic_codepoints(text: str) -> bool:
    """Return True if text contains unnormalized Perso-Arabic/Kashida/Presentation-Form chars."""
    return any(ch in text for ch in ARABIC_CODEPOINTS) or bool(
        _ARABIC_PRES_FORMS_RE.search(text)
    )


def _fold_persian_chars(text: str) -> str:
    """Fold Arabic presentation forms & Perso-Arabic variants and strip Kashida/BOM/ZWSP."""
    out = _ARABIC_PRES_FORMS_RE.sub(lambda m: unicodedata.normalize("NFKC", m.group(0)), text)
    return out.translate(_PERSIAN_FOLD_TABLE)


def _cap_combining_marks(text: str) -> str:
    """Cap stacked Zalgo combining marks (Arabic harakat + Latin diacritics) to <= 2."""
    return _ZALGO_COMBINING_RE.sub(r"\1", text)


def normalize_persian(text: str) -> str:
    """Fold Perso-Arabic variants & presentation forms, collapse spaces, and preserve ZWNJ."""
    if not text:
        return ""
    out = _fold_persian_chars(text)
    # Cap stacked Zalgo combining marks to at most 2 per base glyph (idempotent).
    out = _cap_combining_marks(out)
    # Linear O(n) single-pass collapse of horizontal ASCII whitespace and ZWNJ runs:
    # runs containing >= 1 ZWNJ collapse to a single ZWNJ; pure ASCII spaces collapse to " ".
    out = _ZWNJ_OR_HORIZ_SPACE_RE.sub(lambda m: ZWNJ if ZWNJ in m.group(0) else " ", out)
    # Trim regular spaces around newlines without removing NBSP.
    out = _NEWLINE_SPACE_RE.sub("\n", out)
    return out.strip(" \t\r\n")


def visible_persian_len(text: str) -> int:
    """Return visible glyph count excluding ZWNJ/ZWJ joiners and combining diacritics."""
    if not text:
        return 0
    return len(_INVISIBLE_GLYPH_RE.sub("", text))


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
    """Bind Persian particles, explicit Ezafe, number+unit & compound verbs with NBSP."""
    if not text:
        return ""

    norm_cache: dict[str, tuple[str, str]] = {}
    bound_lines: list[str] = []
    for line in text.split("\n"):
        tokens = [tok for tok in line.split(" ") if tok]
        if len(tokens) <= 1:
            bound_lines.append("".join(tokens))
            continue

        left = tokens[0]
        cached_left = norm_cache.get(left)
        if cached_left is None:
            left_norm = normalize_persian(left)
            left_core = _strip_edge_punct(left_norm)
            norm_cache[left] = (left_norm, left_core)
        else:
            left_norm, left_core = cached_left

        out_parts: list[str] = [left]
        for idx in range(1, len(tokens)):
            right = tokens[idx]
            cached_right = norm_cache.get(right)
            if cached_right is None:
                right_norm = normalize_persian(right)
                right_core = _strip_edge_punct(right_norm)
                norm_cache[right] = (right_norm, right_core)
            else:
                right_norm, right_core = cached_right

            left_ends_sentence = left.endswith(_SENTENCE_END_PUNCT)

            bind = not left_ends_sentence and (
                left_core in FORWARD_PARTICLES
                or left_norm in VERBAL_PREFIXES
                or right_core in BACKWARD_PARTICLES
                or right_norm.startswith(VERBAL_PREFIXES)
                or left_norm.endswith(_EZAFE_SUFFIXES)
                or (left_core != left_norm and left_core.endswith(_EZAFE_SUFFIXES))
                or bool(_NUM_ONLY_RE.fullmatch(left_core))
                or (
                    right_core in _BARE_LIGHT_VERBS
                    and bool(_RTL_LETTER_RE.search(left_core))
                    and left_core not in FORWARD_PARTICLES
                    and left_core not in BACKWARD_PARTICLES
                )
            )

            out_parts.append(NBSP if bind else " ")
            out_parts.append(right)
            left, left_norm, left_core = right, right_norm, right_core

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

    # Precompute visible line length for every span chunks[i:j].
    prefix = [0] * (n + 1)
    for idx, ch in enumerate(chunks):
        prefix[idx + 1] = prefix[idx] + visible_persian_len(ch)

    def span_len(i: int, j: int) -> int:
        # Visible length of " ".join(chunks[i:j])
        return (prefix[j] - prefix[i]) + (j - i - 1)

    total_len = span_len(0, n)

    # Guard against quadratic O(target_lines * n^2) blowup on adversarial long inputs.
    if n > 128:
        def _greedy_pack(width_limit: int) -> list[tuple[int, int]]:
            spans: list[tuple[int, int]] = []
            s = 0
            while s < n:
                e = s + 1
                while e < n and span_len(s, e + 1) <= width_limit:
                    e += 1
                spans.append((s, e))
                s = e
            return spans

        # Width-first feasibility check: if a partition fits within (max_chars_per_line,
        # target_lines), refine the minimum feasible width cap for balanced lines.
        feasible_spans = _greedy_pack(max_chars_per_line)
        if len(feasible_spans) <= target_lines:
            lo = 0
            hi = min(max_chars_per_line, total_len)
            best_spans = feasible_spans
            while lo < hi:
                mid = (lo + hi) // 2
                cand_spans = _greedy_pack(mid)
                if len(cand_spans) <= target_lines:
                    best_spans = cand_spans
                    hi = mid
                else:
                    lo = mid + 1
            # If refinement yielded fewer than target_lines spans, split the widest
            # multi-chunk spans so every line remains <= max_chars_per_line.
            while len(best_spans) < target_lines:
                split_idx = -1
                split_width = -1
                for idx_s, (s, e) in enumerate(best_spans):
                    if e - s > 1:
                        w = span_len(s, e)
                        if w > split_width:
                            split_width = w
                            split_idx = idx_s
                if split_idx == -1:
                    break
                s, e = best_spans[split_idx]
                best_cut = s + 1
                best_cut_max = max(span_len(s, best_cut), span_len(best_cut, e))
                for cut in range(s + 2, e):
                    cut_max = max(span_len(s, cut), span_len(cut, e))
                    if cut_max < best_cut_max:
                        best_cut_max = cut_max
                        best_cut = cut
                best_spans[split_idx : split_idx + 1] = [(s, best_cut), (best_cut, e)]
            return [" ".join(chunks[s:e]) for s, e in best_spans]

        # Best-effort balanced overflow only when max_lines makes a strict fit impossible.
        greedy_lines: list[str] = []
        start = 0
        for rem_lines in range(target_lines, 0, -1):
            if rem_lines == 1:
                greedy_lines.append(" ".join(chunks[start:n]))
                break
            max_end = n - (rem_lines - 1)
            ideal = span_len(start, n) / rem_lines
            end = start + 1
            while end < max_end:
                cur_len = span_len(start, end)
                nxt_len = span_len(start, end + 1)
                if abs(nxt_len - ideal) > abs(cur_len - ideal):
                    break
                end += 1
            greedy_lines.append(" ".join(chunks[start:end]))
            start = end
        return greedy_lines

    # Cost tuple: (overflow_lines, overflow_chars, scaled_sq_imbalance, punct_penalty, pyramid)
    inf_cost = (10**9, 10**9, 10**18, 10**9, 10**9)
    dp: list[list[tuple[int, int, int, int, int]]] = [
        [inf_cost] * (n + 1) for _ in range(target_lines + 1)
    ]
    parent: list[list[int]] = [[-1] * (n + 1) for _ in range(target_lines + 1)]
    dp[0][0] = (0, 0, 0, 0, 0)

    for line_idx in range(1, target_lines + 1):
        is_non_final = line_idx < target_lines
        pyramid_factor = target_lines - line_idx
        for end in range(line_idx, n + 1):
            best = inf_cost
            best_start = -1
            punct_pen = (
                0 if (not is_non_final or chunks[end - 1].endswith(_CLAUSE_BREAK_PUNCT)) else 1
            )
            for start in range(line_idx - 1, end):
                prev = dp[line_idx - 1][start]
                if prev[0] >= 10**9:
                    continue
                length = span_len(start, end)
                overflow = max(0, length - max_chars_per_line)
                imbalance = (length * target_lines - total_len) ** 2
                cand = (
                    prev[0] + (1 if overflow > 0 else 0),
                    prev[1] + overflow,
                    prev[2] + imbalance,
                    prev[3] + punct_pen,
                    prev[4] + length * pyramid_factor,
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
    if visible_persian_len(joined) <= max_chars_per_line or max_lines == 1 or len(chunks) == 1:
        return [joined]

    # Pick the minimum line count (up to max_lines) that avoids overflow; if none avoids
    # overflow, use max_lines so text is evenly distributed within the line cap.
    best_lines: list[str] | None = None
    for line_count in range(2, min(max_lines, len(chunks)) + 1):
        candidate = _best_balanced_split(chunks, max_chars_per_line, line_count)
        best_lines = candidate
        if all(visible_persian_len(line) <= max_chars_per_line for line in candidate):
            return candidate

    return best_lines if best_lines is not None else [joined]


# ---------------------------------------------------------------------------
# VideoLingo + VideoCaptioner 3-Stage Persian Phrase-Aware Subtitle Splitter
# ---------------------------------------------------------------------------

_PHRASE_WS_RE = re.compile(r"[ \t\r\n\f\v\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+")
_PHRASE_DP_WORK_CAP = 4096
_CAPTION_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}—–-?"
_CAPTION_STRONG_END_PUNCT: tuple[str, ...] = (".", "؟", "!", "?", "؛", "—", ":", "…")
_CAPTION_COMMA_END_PUNCT: tuple[str, ...] = ("،", ",")

_CAPTION_CONTRASTIVE_CONJUNCTIONS: frozenset[str] = frozenset(
    {"اما", "ولی", "چون", "اگر", "اگه", "تا", "بلکه", "زیرا"}
)
_CAPTION_COORDINATING_CONJUNCTIONS: frozenset[str] = frozenset({"و", "که", "یا", "پس"})
_CAPTION_ALL_CONJUNCTIONS: frozenset[str] = (
    _CAPTION_CONTRASTIVE_CONJUNCTIONS | _CAPTION_COORDINATING_CONJUNCTIONS
)

# Prepositions, conjunctions, and determiners that must not dangle at the end of a caption line.
_CAPTION_DANGLING_LINE_END: frozenset[str] = frozenset(
    {
        "در",
        "به",
        "از",
        "با",
        "بر",
        "بی",
        "تا",
        "و",
        "که",
        "یا",
        "اما",
        "ولی",
        "برای",
        "روی",
        "زیر",
        "بین",
        "پس",
        "این",
        "آن",
        "هر",
        "یک",
        "همه",
        "چند",
        "خیلی",
        "بسیار",
        "هم",
        "یه",
        "توی",
        "واسه",
        "اون",
        "چون",
        "اگر",
        "اگه",
        "بلکه",
        "درباره",
        "بدون",
    }
)

# Inflected Persian light-verb & copula prefixes that should stay attached to their preverb/head.
_CAPTION_LIGHT_VERB_PREFIXES: tuple[str, ...] = (
    f"می{ZWNJ}کن",
    "کرد",
    f"می{ZWNJ}شو",
    "شد",
    f"می{ZWNJ}ده",
    "داد",
    f"می{ZWNJ}گیر",
    "گرفت",
    f"می{ZWNJ}زن",
    "زد",
    f"می{ZWNJ}دار",
    "داشت",
    f"می{ZWNJ}خوا",
    "خواست",
    f"می{ZWNJ}توان",
    "توانست",
    "است",
    "هست",
    "بود",
    "باشد",
    f"نمی{ZWNJ}",
    f"می{ZWNJ}",
    "میکن",
    "میشو",
    "میده",
    "میگیر",
    "میزن",
    "میدار",
    "میخوا",
    "میتوان",
)


def _caption_boundary_cost(left_tok: str, right_tok: str) -> float:
    """Score a Persian line break between `left_tok` and `right_tok` (lower is better)."""
    left_ends_strong = left_tok.endswith(_CAPTION_STRONG_END_PUNCT)
    left_ends_comma = not left_ends_strong and left_tok.endswith(_CAPTION_COMMA_END_PUNCT)
    left_ends_clause = left_ends_strong or left_ends_comma

    left_no_punct = left_tok.strip(_CAPTION_EDGE_PUNCT)
    left_core = _DIACRITICS_RE.sub("", left_no_punct)
    right_no_punct = right_tok.strip(_CAPTION_EDGE_PUNCT)
    right_core = _DIACRITICS_RE.sub("", right_no_punct)

    cost = 0.0

    # Preferred linguistic boundaries: right after punctuation, or right before clause conjunctions.
    if left_ends_strong:
        cost -= 120.0
    elif left_ends_comma:
        cost -= 100.0

    if right_core in _CAPTION_CONTRASTIVE_CONJUNCTIONS:
        cost -= 75.0
    elif right_core in _CAPTION_COORDINATING_CONJUNCTIONS:
        cost -= 45.0

    if left_ends_clause:
        return cost

    # Forbidden / penalized linguistic boundaries inside a clause.
    if left_core in _CAPTION_DANGLING_LINE_END:
        cost += 600.0

    if right_core in BACKWARD_PARTICLES:
        cost += 600.0

    if left_tok.endswith(_EZAFE_SUFFIXES) or left_no_punct.endswith(_EZAFE_SUFFIXES):
        cost += 500.0

    if (
        right_core
        and right_core.startswith(_CAPTION_LIGHT_VERB_PREFIXES)
        and not left_core.startswith(VERBAL_PREFIXES)
        and left_core not in _CAPTION_ALL_CONJUNCTIONS
    ):
        cost += 450.0

    if left_core and _NUM_ONLY_RE.fullmatch(left_core):
        cost += 200.0

    return cost


def _phrase_line_cost(
    length: int,
    tok_count: int,
    total_tokens: int,
    max_chars_per_line: int,
    ideal: float,
    line_idx: int,
    target_lines: int,
) -> float:
    """Compute overflow, quadratic balance, and orphan-word cost for a single caption line."""
    cost = 0.0
    if length > max_chars_per_line:
        overflow = length - max_chars_per_line
        cost += 10_000.0 + overflow * 2_000.0 + overflow * overflow * 100.0
    diff = length - ideal
    # Factor 2.0 makes target_lines == 2 sum to exact (len(l1) - len(l2)) ** 2.
    cost += 2.0 * diff * diff
    if tok_count == 1 and total_tokens >= 4:
        cost += 80.0
    cost += 0.001 * (target_lines - 1 - line_idx) * length
    return cost


def _phrase_line_cost_k_independent(
    length: int,
    tok_count: int,
    total_tokens: int,
    max_chars_per_line: int,
    line_idx: int,
) -> float:
    """Compute k-independent line cost algebraically equivalent to `_phrase_line_cost` for fixed k.

    Because sum(L_i) = total_visible - (k - 1) = k * ideal is constant for any fixed k,
    minimizing sum(2*(L_i - ideal)^2 + 0.001*(k - 1 - i)*L_i) is exact-equivalent to
    minimizing sum(2*L_i^2 - 0.001*i*L_i), allowing a single DP table across all k.
    """
    cost = 0.0
    if length > max_chars_per_line:
        overflow = length - max_chars_per_line
        cost += 10_000.0 + overflow * 2_000.0 + overflow * overflow * 100.0
    cost += 2.0 * length * length
    if tok_count == 1 and total_tokens >= 4:
        cost += 80.0
    cost -= 0.001 * line_idx * length
    return cost


def _compute_min_lines_from(prefix: list[int], n: int, max_chars_per_line: int) -> list[int]:
    """Compute exact minimum lines needed to pack tokens[i:n] within max width in O(n)."""
    min_lines = [0] * (n + 1)
    r = n
    for i in range(n - 1, -1, -1):
        while r > i + 1 and (prefix[r] - prefix[i]) + (r - i - 1) > max_chars_per_line:
            r -= 1
        min_lines[i] = 1 + min_lines[r]
    return min_lines


def _solve_phrase_split_greedy_ranges(
    prefix: list[int],
    boundary_costs: list[float],
    min_lines_from: list[int],
    n: int,
    max_chars_per_line: int,
    target_lines: int,
) -> list[tuple[int, int]]:
    """Capacity-guarded O(k log n) greedy-local phrase splitter for large inputs."""

    def span_len(i: int, j: int) -> int:
        return (prefix[j] - prefix[i]) + (j - i - 1)

    ranges: list[tuple[int, int]] = []
    start = 0
    for rem_lines in range(target_lines, 0, -1):
        if rem_lines == 1:
            ranges.append((start, n))
            break
        max_end = n - (rem_lines - 1)
        rem_ideal = (span_len(start, n) - (rem_lines - 1)) / rem_lines

        # Binary search largest j in [start + 1, max_end] with span_len(start, j) <= rem_ideal.
        ap_lo = start + 1
        ap_hi = max_end
        while ap_lo < ap_hi:
            mid = (ap_lo + ap_hi + 1) // 2
            if span_len(start, mid) <= rem_ideal:
                ap_lo = mid
            else:
                ap_hi = mid - 1
        approx = ap_lo
        if (
            approx < max_end
            and span_len(start, approx + 1) <= max(rem_ideal, float(max_chars_per_line))
            and abs(span_len(start, approx + 1) - rem_ideal)
            <= abs(span_len(start, approx) - rem_ideal)
        ):
            approx += 1

        line_idx = target_lines - rem_lines
        rem_after = rem_lines - 1
        # Remaining-capacity guard: when a feasible zero-overflow packing exists, reject
        # any cut that overflows the current line or exceeds remaining line capacity.
        if min_lines_from[start] <= rem_lines:
            if span_len(start, start + 1) > max_chars_per_line:
                max_fit = start + 1
            else:
                mf_lo = start + 1
                mf_hi = max_end
                while mf_lo < mf_hi:
                    mid = (mf_lo + mf_hi + 1) // 2
                    if span_len(start, mid) <= max_chars_per_line:
                        mf_lo = mid
                    else:
                        mf_hi = mid - 1
                max_fit = mf_lo

            bs_lo = start + 1
            bs_hi = max_fit
            while bs_lo < bs_hi:
                mid = (bs_lo + bs_hi) // 2
                if min_lines_from[mid] <= rem_after:
                    bs_hi = mid
                else:
                    bs_lo = mid + 1
            earliest_feasible = bs_lo
            center = min(max(approx, earliest_feasible), max_fit)
            lo = max(earliest_feasible, center - 6)
            hi = min(max_fit, center + 6)
        else:
            lo = max(start + 1, approx - 6)
            hi = min(max_end, approx + 6)

        best_end = lo
        best_local = float("inf")
        for cand_end in range(lo, hi + 1):
            local = (
                _phrase_line_cost(
                    span_len(start, cand_end),
                    cand_end - start,
                    n,
                    max_chars_per_line,
                    rem_ideal,
                    line_idx,
                    target_lines,
                )
                + boundary_costs[cand_end]
            )
            if local < best_local:
                best_local = local
                best_end = cand_end
        ranges.append((start, best_end))
        start = best_end

    return ranges


def _split_phrase_tokens_to_ranges(
    tokens: list[str],
    max_chars_per_line: int,
    max_lines: int,
) -> list[tuple[int, int]]:
    """Find optimal phrase-aware `(start, end)` ranges via single-table DP or guarded greedy."""
    n = len(tokens)
    if n == 0:
        return []

    prefix = [0] * (n + 1)
    any_token_overflows = False
    for idx, tok in enumerate(tokens):
        tok_len = visible_persian_len(tok)
        if tok_len > max_chars_per_line:
            any_token_overflows = True
        prefix[idx + 1] = prefix[idx] + tok_len

    def span_len(i: int, j: int) -> int:
        return (prefix[j] - prefix[i]) + (j - i - 1)

    total_visible = span_len(0, n)
    if max_lines <= 1 or n <= 1 or total_visible <= max_chars_per_line:
        return [(0, n)]

    boundary_costs = [0.0] * n
    for cut in range(1, n):
        boundary_costs[cut] = _caption_boundary_cost(tokens[cut - 1], tokens[cut])

    limit_k = min(max_lines, n)

    # Fast exact O(n) solver for the standard 2-line subtitle case.
    ideal2 = (total_visible - 1) / 2.0
    best_cut2 = 1
    best_cost2 = float("inf")
    for cut in range(1, n):
        cand = (
            _phrase_line_cost(span_len(0, cut), cut, n, max_chars_per_line, ideal2, 0, 2)
            + _phrase_line_cost(span_len(cut, n), n - cut, n, max_chars_per_line, ideal2, 1, 2)
            + boundary_costs[cut]
        )
        if cand < best_cost2:
            best_cost2 = cand
            best_cut2 = cut
    if limit_k == 2 or (
        span_len(0, best_cut2) <= max_chars_per_line
        and span_len(best_cut2, n) <= max_chars_per_line
    ):
        return [(0, best_cut2), (best_cut2, n)]

    min_lines_from = _compute_min_lines_from(prefix, n, max_chars_per_line)
    min_k = min_lines_from[0]

    # Guard against O(k * n^2) blowup on large inputs or large line budgets.
    if n > 256 or n * limit_k > _PHRASE_DP_WORK_CAP:
        target_k = max(2, min_k) if (not any_token_overflows and min_k <= limit_k) else limit_k
        return _solve_phrase_split_greedy_ranges(
            prefix,
            boundary_costs,
            min_lines_from,
            n,
            max_chars_per_line,
            target_k,
        )

    # Single-table exact DP evaluating k = 1..limit_k in ONE pass without restarting.
    inf = float("inf")
    dp: list[list[float]] = [[inf] * (n + 1) for _ in range(limit_k + 1)]
    parent: list[list[int]] = [[-1] * (n + 1) for _ in range(limit_k + 1)]

    for end in range(1, n + 1):
        dp[1][end] = _phrase_line_cost_k_independent(
            span_len(0, end),
            end,
            n,
            max_chars_per_line,
            0,
        )
        parent[1][end] = 0

    def reconstruct(k: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        cur = n
        for ln in range(k, 0, -1):
            st = parent[ln][cur]
            out.append((st, cur))
            cur = st
        out.reverse()
        return out

    for line_num in range(2, limit_k + 1):
        line_idx = line_num - 1
        prev_dp = dp[line_num - 1]
        cur_dp = dp[line_num]
        cur_parent = parent[line_num]
        end_start = n if line_num == limit_k else line_num
        for end in range(end_start, n + 1):
            best_val = inf
            best_start = -1
            for start in range(line_num - 1, end):
                prev_val = prev_dp[start]
                if prev_val == inf:
                    continue
                cand_val = (
                    prev_val
                    + boundary_costs[start]
                    + _phrase_line_cost_k_independent(
                        span_len(start, end),
                        end - start,
                        n,
                        max_chars_per_line,
                        line_idx,
                    )
                )
                if cand_val < best_val:
                    best_val = cand_val
                    best_start = start
            cur_dp[end] = best_val
            cur_parent[end] = best_start

        if line_num >= 3 and not any_token_overflows and line_num >= min_k:
            cand_ranges = reconstruct(line_num)
            if all(span_len(s, e) <= max_chars_per_line for s, e in cand_ranges):
                return cand_ranges

    return reconstruct(limit_k)


def split_persian_caption_lines(
    text: str,
    *,
    max_chars_per_line: int = 28,
    max_lines: int = 2,
) -> list[str]:
    """Split Persian caption text into balanced, linguistically clean subtitle lines.

    Implements a 3-stage pipeline inspired by VideoLingo / VideoCaptioner:
      1. Normalize Perso-Arabic variants & whitespace while preserving intra-word ZWNJ.
      2. Score candidate inter-token boundaries (punctuation/conjunction bonuses vs.
         dangling prepositions, postposition را, compound verbs, and explicit Ezafe).
      3. Run single-table DP optimal break search (or capacity-guarded greedy for large
         inputs) balancing line widths with strict lossless preservation.
    """
    if max_chars_per_line < 1:
        raise ValueError("max_chars_per_line must be >= 1")

    normalized = normalize_persian(text)
    if not normalized:
        return []

    flattened = _PHRASE_WS_RE.sub(" ", normalized).strip(" ")
    if not flattened:
        return []

    tokens = flattened.split(" ")
    if max_lines <= 1 or len(tokens) <= 1 or visible_persian_len(flattened) <= max_chars_per_line:
        return [flattened]

    ranges = _split_phrase_tokens_to_ranges(tokens, max_chars_per_line, max_lines)
    return [" ".join(tokens[s:e]) for s, e in ranges]


def has_mixed_bidi(text: str) -> bool:
    """Return True when text mixes RTL Persian/Arabic letters with LTR Latin/digit runs."""
    return bool(_RTL_LETTER_RE.search(text) and _LTR_RUN_RE.search(text))


def isolate_bidi_unicode(text: str) -> str:
    """Wrap LTR runs in UAX #9 LRI (U+2066) ... PDI (U+2069) for plain-text/SRT/ASS exports."""
    if not text:
        return ""
    return _LTR_RUN_RE.sub(lambda m: f"{LRI}{m.group(0)}{PDI}", text)


def isolate_bidi_html(text: str) -> str:
    """Escape HTML chars (&, <, >, ", ') and isolate LTR runs in <bdi dir="ltr">...</bdi>."""
    if not text:
        return ""

    parts: list[str] = []
    cursor = 0
    for match in _LTR_RUN_RE.finditer(text):
        if match.start() > cursor:
            parts.append(html.escape(text[cursor : match.start()], quote=True))
        ltr_escaped = html.escape(match.group(0), quote=True)
        parts.append(f'<bdi dir="ltr">{ltr_escaped}</bdi>')
        cursor = match.end()

    if cursor < len(text):
        parts.append(html.escape(text[cursor:], quote=True))
    return "".join(parts)


def _tokenize_for_crosswalk(text: str) -> list[str]:
    stripped, _ = strip_audio_tags(text)
    normalized = normalize_persian(stripped).replace(NBSP, " ")
    return [tok for tok in re.split(r"\s+", normalized) if tok]


def _canonical_token_key(token: str) -> str:
    no_diacritics = _DIACRITICS_RE.sub("", token)
    return _strip_edge_punct(no_diacritics).lower()


_CW_DIGITS_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_CW_DATE_RE = re.compile(r"^([0-9]{4})[/-]([0-9]{1,2})[/-]([0-9]{1,2})$")
_CW_TIME_RE = re.compile(r"^([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?$")
_CW_SEMVER_RE = re.compile(r"^[vV]?([0-9]{1,4})\.([0-9]{1,4})\.([0-9]{1,4})$")
_CW_RANGE_RE = re.compile(r"^([0-9]+(?:[.,][0-9]+)?)[-–]([0-9]+(?:[.,][0-9]+)?)(.*)$")
_CW_NUM_RE = re.compile(r"^([+-]?[0-9]+(?:\.[0-9]+)?)$")
_CW_ACRONYM_WEIGHTS: dict[str, int] = {
    "AI": 2,
    "API": 3,
    "CPU": 3,
    "GPU": 3,
    "FPS": 3,
}


def _approx_int_word_count(value: int) -> int:
    if value < 0:
        return 1 + _approx_int_word_count(-value)
    if value < 20:
        return 1
    if value < 100:
        return 3 if value % 10 else 1
    if value < 1000:
        rem = value % 100
        return (2 + _approx_int_word_count(rem)) if rem else 1
    groups: list[int] = []
    rem = value
    for scale in (1_000_000_000, 1_000_000, 1_000):
        if rem >= scale:
            q, rem = divmod(rem, scale)
            groups.append(1 if (scale == 1_000 and q == 1) else _approx_int_word_count(q) + 1)
    if rem:
        groups.append(_approx_int_word_count(rem))
    return sum(groups) + max(0, len(groups) - 1)


def _is_ascii_digits(value: str) -> bool:
    """Return True iff `value` is a non-empty string of strict ASCII decimal digits 0-9."""
    return bool(value) and value.isascii() and value.isdigit()


def _approx_num_str_words(raw_ascii: str) -> int:
    cleaned = raw_ascii.replace(",", "").replace("٬", "").replace("،", "").replace("٫", ".")
    extra = 0
    if cleaned.startswith(("-", "−", "+")):
        extra = 1
        cleaned = cleaned[1:]
    if "." in cleaned:
        int_s, frac_s = cleaned.split(".", 1)
        if (
            len(int_s) > 15
            or len(frac_s) > 12
            or (not int_s and not frac_s)
            or (int_s and not _is_ascii_digits(int_s))
            or (frac_s and not _is_ascii_digits(frac_s))
        ):
            return 1
        int_w = _approx_int_word_count(int(int_s or "0"))
        frac_w = (
            len(frac_s)
            if frac_s.startswith("0") and int(frac_s) > 0
            else _approx_int_word_count(int(frac_s or "0"))
        )
        return extra + int_w + 1 + frac_w
    if not _is_ascii_digits(cleaned) or len(cleaned) > 15:
        return 1
    return extra + _approx_int_word_count(int(cleaned))


def _estimate_tts_expansion_weight(
    token: str,
    verbalizer: Callable[[str], str] | None = None,
) -> int:
    """Estimate spoken Persian token count for a single display token without circular imports."""
    if verbalizer is not None:
        return max(1, len(_tokenize_for_crosswalk(verbalizer(token))))

    core = _strip_edge_punct(token)
    if not core:
        return 1
    if core.upper() in _CW_ACRONYM_WEIGHTS and core.isupper():
        return _CW_ACRONYM_WEIGHTS[core.upper()]

    ascii_tok = (
        core.translate(_CW_DIGITS_TO_ASCII)
        .replace("٬", ",")
        .replace("،", ",")
        .replace("٫", ".")
    )
    if ascii_tok == "24/7":
        return 4

    date_m = _CW_DATE_RE.match(ascii_tok)
    if date_m:
        y, mo, d = int(date_m.group(1)), int(date_m.group(2)), int(date_m.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return _approx_int_word_count(d) + 1 + _approx_int_word_count(y)

    time_m = _CW_TIME_RE.match(ascii_tok)
    if time_m:
        h, m_val = int(time_m.group(1)), int(time_m.group(2))
        w = 1 + _approx_int_word_count(h)
        if m_val:
            w += 2 + _approx_int_word_count(m_val)
        if time_m.group(3) and int(time_m.group(3)):
            w += 2 + _approx_int_word_count(int(time_m.group(3)))
        return w

    semver_m = _CW_SEMVER_RE.match(ascii_tok)
    if semver_m:
        return 1 + sum(_approx_int_word_count(int(g)) for g in semver_m.groups()) + 2

    range_m = _CW_RANGE_RE.match(ascii_tok)
    if range_m:
        suffix = range_m.group(3).strip().lower()
        unit_w = 2 if "°" in suffix else (1 if suffix else 0)
        return (
            _approx_num_str_words(range_m.group(1))
            + 1
            + _approx_num_str_words(range_m.group(2))
            + unit_w
        )

    # Currency prefix/suffix ($50, €20, 50$)
    if len(ascii_tok) >= 2 and (ascii_tok[0] in "$€£" or ascii_tok[-1] in "$€£"):
        num_part = ascii_tok[1:] if ascii_tok[0] in "$€£" else ascii_tok[:-1]
        return _approx_num_str_words(num_part) + 1

    # Temperature (-5°C)
    if "°" in ascii_tok:
        num_part = ascii_tok.split("°", 1)[0]
        return _approx_num_str_words(num_part) + 2

    # Percentage (45%, ۴۵٪)
    if ascii_tok.endswith(("%", "٪")):
        return _approx_num_str_words(ascii_tok[:-1]) + 1

    # Number + unit / compact K/M / multiplier
    unit_m = re.match(
        r"^([+-]?[0-9,]+(?:\.[0-9]+)?)(km/h|fps|[A-Za-z]+|×)$",
        ascii_tok,
        re.IGNORECASE,
    )
    if unit_m:
        unit_s = unit_m.group(2).lower()
        unit_words = 3 if unit_s in {"km/h", "fps"} else 1
        return _approx_num_str_words(unit_m.group(1)) + unit_words

    if _CW_NUM_RE.match(ascii_tok.replace(",", "")):
        return _approx_num_str_words(ascii_tok)

    return 1


def _allocate_weighted_counts(total: int, weights: list[int]) -> list[int]:
    """Distribute `total` TTS slots across display tokens proportionally (Hamilton method)."""
    total_w = sum(weights)
    exact = [total * w / total_w for w in weights]
    counts = [max(1, int(val)) for val in exact]
    diff = total - sum(counts)
    if diff > 0:
        order = sorted(
            range(len(weights)),
            key=lambda idx: exact[idx] - int(exact[idx]),
            reverse=True,
        )
        for idx in order[:diff]:
            counts[idx] += 1
    elif diff < 0:
        order = sorted(range(len(weights)), key=lambda idx: exact[idx] - counts[idx])
        for idx in order:
            while diff < 0 and counts[idx] > 1:
                counts[idx] -= 1
                diff += 1
    return counts


def build_token_crosswalk(
    display_text: str,
    tts_text: str,
    *,
    verbalizer: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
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
            if d_count > 1 and t_count >= d_count:
                weights = [
                    _estimate_tts_expansion_weight(display_tokens[i1 + off], verbalizer=verbalizer)
                    for off in range(d_count)
                ]
                counts = _allocate_weighted_counts(t_count, weights)
                cursor = j1
                for offset, share in enumerate(counts):
                    d_idx = i1 + offset
                    t_indices = list(range(cursor, cursor + share))
                    cursor += share
                    crosswalk.append(
                        {
                            "display_index": d_idx,
                            "display_token": display_tokens[d_idx],
                            "tts_indices": t_indices,
                            "tts_tokens": [tts_tokens[idx] for idx in t_indices],
                            "match_type": "expanded",
                        }
                    )
            else:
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
