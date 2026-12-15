"""Deterministic ASS v4+ Persian RTL/BiDi captions and FFmpeg filtergraph escaping."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from persiancraft.core.domain import CompositionGraphV1, WordTimelineV1

_LTR_SI_TOKEN_RE = re.compile(
    r"(?:"
    r"(?=\([^()\r\n]*[A-Za-z0-9])\([A-Za-z0-9<>≤≥≈~±+\-.,/%° \t]+\)"
    r"|(?:[<>≤≥≈~±+\-][ \t]?)?\d[\d.,]*[ \t]?"
    r"[A-Za-z%°][A-Za-z0-9./%°\-]*(?:[ \t]+[A-Za-z0-9%°./,:+\-]+)*"
    r"|(?:[<>≤≥≈~±+\-][ \t]?)?[A-Za-z][A-Za-z0-9]*(?:(?:[.,:/+\-][ \t]?|[ \t]+)[A-Za-z0-9%°]+)*"
    r")"
)
_RTL_SCRIPT_RE = re.compile(r"[\u0590-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_HEX_6_RE = re.compile(r"^#([0-9A-Fa-f]{6})$")
_HEX_8_RE = re.compile(r"^#([0-9A-Fa-f]{8})$")
_ASS_STRIP_CHARS_RE = re.compile(r"[\x00\r\n\\{}\u202a\u202b\u202c\u2066\u2069\u200e\u200f]")

_LEADING_OPERATORS: frozenset[str] = frozenset(
    {"<", ">", "≤", "≥", "≈", "~", "±", "=", "←"}
)
_SI_UNITS: frozenset[str] = frozenset(
    {
        "mm",
        "ms",
        "PSI",
        "RPM",
        "km/h",
        "°C",
        "%",
        "Hz",
        "kHz",
        "dB",
        "m/s",
        "cm",
        "kg",
        "g",
        "bar",
        "MPa",
        "kPa",
        "W",
        "V",
        "A",
        "J",
    }
)
_NUM_WITH_OPT_OP_RE = re.compile(r"^[<>≤≥≈~±+\-]?\d[\d.,]*$")

_DEFAULT_PRIMARY_COLOR = "&H00F8FAFC"
_DEFAULT_ACTIVE_COLOR = "&H003CA9E5"
_DEFAULT_OUTLINE_COLOR = "&H00101214"
_DEFAULT_BACK_COLOR = "&H78000000"
_BOLD_OUTLINE_BACK_COLOR = "&H80000000"
_BOLD_OUTLINE_BLUR_TAG = "{\\blur0.8}"


def escape_ffmpeg_ass_path(path: Path | str) -> str:
    """Two-level backslash escape for FFmpeg ``ass=filename=...:fontsdir=...`` options."""
    raw = str(path)
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise ValueError("ASS filter path contains forbidden control characters")
    level2 = raw.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    return (
        level2.replace("\\", "\\\\")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
        .replace("'", "\\'")
        .replace(":", "\\:")
        .replace(" ", "\\ ")
    )


def _ms_to_ass_cs(ms: int) -> int:
    """Convert milliseconds to non-negative ASS centiseconds."""
    return max(0, int(round(ms / 10.0)))


def format_ass_timestamp(ms: int) -> str:
    """Format milliseconds into ASS ``H:MM:SS.cc`` centisecond timestamp."""
    total_cs = _ms_to_ass_cs(ms)
    cs = total_cs % 100
    total_s = total_cs // 100
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


def _resolve_non_overlapping_overlay_events(
    raw_events: Sequence[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    """Deduplicate coincident ASS starts and clip distinct intervals at centisecond precision."""
    if not raw_events:
        return []
    ordered = sorted(
        (
            (
                _ms_to_ass_cs(start_ms),
                max(_ms_to_ass_cs(start_ms) + 1, _ms_to_ass_cs(end_ms)),
                text,
            )
            for start_ms, end_ms, text in raw_events
        ),
        key=lambda item: item[0],
    )
    deduped: list[tuple[int, int, str]] = []
    for start_cs, end_cs, text in ordered:
        if deduped and deduped[-1][0] == start_cs:
            deduped[-1] = (start_cs, end_cs, text)
        else:
            deduped.append((start_cs, end_cs, text))
    resolved: list[tuple[int, int, str]] = []
    for idx, (start_cs, end_cs, text) in enumerate(deduped):
        next_start_cs = deduped[idx + 1][0] if idx + 1 < len(deduped) else end_cs
        eff_end_cs = max(start_cs + 1, min(end_cs, next_start_cs))
        resolved.append((start_cs * 10, eff_end_cs * 10, text))
    return resolved


def _css_hex_to_ass_color(value: Any, *, default: str, alpha: int = 0) -> str:
    if not isinstance(value, str):
        return default
    cleaned = value.strip()
    m6 = _HEX_6_RE.match(cleaned)
    if m6 is not None:
        rgb = m6.group(1).upper()
        return f"&H{alpha:02X}{rgb[4:6]}{rgb[2:4]}{rgb[0:2]}"
    m8 = _HEX_8_RE.match(cleaned)
    if m8 is not None:
        rgba = m8.group(1).upper()
        a_inv = 255 - int(rgba[6:8], 16)
        return f"&H{a_inv:02X}{rgba[4:6]}{rgba[2:4]}{rgba[0:2]}"
    return default


def _isolate_ltr_runs(text: str) -> str:
    """Wrap Latin/SI numeric substrings in Unicode LRE+LRM (U+202A U+200E ... U+200E U+202C)."""
    return _LTR_SI_TOKEN_RE.sub(lambda m: f"\u202a\u200e{m.group(0)}\u200e\u202c", text)


def _format_ass_token(raw_word: str) -> str:
    cleaned = _ASS_STRIP_CHARS_RE.sub("", raw_word).strip()
    if not cleaned:
        return ""
    if _LTR_SI_TOKEN_RE.fullmatch(cleaned):
        return f"\u202a\u200e{cleaned}\u200e\u202c"
    return _isolate_ltr_runs(cleaned)


def wrap_rtl_bidi_line(text: str) -> str:
    """Normalize spacing, isolate Latin/SI spans (LRE+LRM/PDF), and wrap in RLE/PDF."""
    cleaned = _ASS_STRIP_CHARS_RE.sub("", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s*—\s*", " — ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    isolated = _isolate_ltr_runs(cleaned)
    return f"\u202b{isolated}\u202c"


def _graph_geometry(
    graph: CompositionGraphV1 | dict[str, Any],
    *,
    margin_v_override: int | None = None,
) -> tuple[int, int, int, int, int]:
    has_explicit_safe_area = False
    if isinstance(graph, CompositionGraphV1):
        w, h = graph.width, graph.height
        sx, sx2, sy2 = graph.safe_area.x, graph.safe_area.x2, graph.safe_area.y2
        has_explicit_safe_area = True
    else:
        w = max(64, int(graph.get("width", 1080)))
        h = max(64, int(graph.get("height", 1920)))
        raw_area = graph.get("safe_area")
        area = raw_area if isinstance(raw_area, dict) else {}
        has_explicit_safe_area = isinstance(raw_area, dict) and (
            "y2" in area or ("y" in area and "height" in area)
        )
        sx = int(area.get("x", 60))
        sw = int(area.get("width", max(1, w - 2 * sx)))
        sy = int(area.get("y", 240))
        sh = int(area.get("height", max(1, h - sy - 240)))
        sx2 = int(area.get("x2", sx + sw))
        sy2 = int(area.get("y2", sy + sh))

    margin_l = max(16, min(w // 3, sx))
    margin_r = max(16, min(w // 3, w - sx2))
    if margin_v_override is not None:
        margin_v = max(20, min(h // 2, int(margin_v_override)))
    elif has_explicit_safe_area:
        margin_v = max(20, min(h // 2, h - sy2))
    elif h > w and h >= 1600:
        margin_v = 320
    else:
        margin_v = max(20, min(h // 2, h - sy2))
    return w, h, margin_l, margin_r, margin_v


def _graph_top_margin(graph: CompositionGraphV1 | dict[str, Any]) -> int:
    if isinstance(graph, CompositionGraphV1):
        h = graph.height
        sy = graph.safe_area.y
    else:
        h = max(64, int(graph.get("height", 1920)))
        raw_area = graph.get("safe_area")
        area = raw_area if isinstance(raw_area, dict) else {}
        sy = int(area.get("y", 240))
    return max(24, min(h // 3, sy))


_PERSIAN_CAPABLE_FONTS: frozenset[str] = frozenset(
    {
        "vazirmatn",
        "vazir",
        "lalezar",
        "estedad",
        "sahel",
        "shabnam",
        "samim",
        "tanha",
        "parastoo",
        "gandom",
        "amiri",
        "baloo bhaijaan 2",
        "gulzar",
        "handjet",
        "ibm plex sans arabic",
        "marhey",
        "rubik",
        "noto naskh arabic",
        "noto sans arabic",
        "tahoma",
        "dejavu sans",
    }
)


def _select_persian_font(font_chain: str, *, default: str = "Vazirmatn") -> str:
    """Pick the first Persian-capable OFL/system font from a CSS fallback chain."""
    for part in str(font_chain or "").split(","):
        cleaned = _ASS_STRIP_CHARS_RE.sub("", part.strip().strip("'\""))
        if cleaned and cleaned.lower() in _PERSIAN_CAPABLE_FONTS:
            return cleaned
    return default


def _extract_caption_style(theme_pack: dict[str, Any] | None) -> dict[str, Any]:
    pack: dict[str, Any] = theme_pack if isinstance(theme_pack, dict) else {}
    raw_captions = pack.get("captions")
    captions: dict[str, Any] = raw_captions if isinstance(raw_captions, dict) else {}
    raw_palette = pack.get("palette")
    palette: dict[str, Any] = raw_palette if isinstance(raw_palette, dict) else {}
    raw_css_vars = pack.get("css_vars")
    css_vars: dict[str, Any] = raw_css_vars if isinstance(raw_css_vars, dict) else {}

    raw_caption_chain = str(captions.get("font_caption") or "Vazirmatn")
    raw_font = raw_caption_chain.split(",")[0].strip().strip("'\"")
    font_name = _ASS_STRIP_CHARS_RE.sub("", raw_font) or "Vazirmatn"
    caption_font_rtl = _select_persian_font(raw_caption_chain, default="Vazirmatn")
    raw_headline_chain = str(captions.get("font_headline") or raw_caption_chain)
    raw_headline = raw_headline_chain.split(",")[0].strip().strip("'\"")
    headline_font = _ASS_STRIP_CHARS_RE.sub("", raw_headline) or font_name
    explicit_headline_rtl = str(captions.get("font_headline_rtl") or "").strip()
    headline_font_rtl = (
        _ASS_STRIP_CHARS_RE.sub("", explicit_headline_rtl.split(",")[0].strip().strip("'\""))
        if explicit_headline_rtl
        else _select_persian_font(raw_headline_chain, default=caption_font_rtl)
    ) or caption_font_rtl
    caption_style = str(captions.get("style") or "").strip().lower()
    backplate_enabled = bool(captions.get("backplate_enabled", True))
    raw_bp_color = (
        captions.get("backplate_color")
        or palette.get("backplate")
        or css_vars.get("--sc-backplate")
    )
    backplate_ass = (
        str(raw_bp_color).strip()
        if isinstance(raw_bp_color, str) and raw_bp_color.strip().startswith("&H")
        else _css_hex_to_ass_color(raw_bp_color, default="&H78000000")
    )
    raw_bp_border = captions.get("backplate_border", 12)
    try:
        backplate_border = max(0, min(32, int(raw_bp_border)))
    except (TypeError, ValueError):
        backplate_border = 12

    primary_hex = (
        palette.get("active_ink")
        or css_vars.get("--sc-active-ink")
        or palette.get("text_primary")
        or css_vars.get("--sc-text")
    )
    active_hex = (
        palette.get("active_word")
        or css_vars.get("--sc-active-word")
        or palette.get("accent")
        or palette.get("primary")
    )
    outline_hex = palette.get("outline") or css_vars.get("--sc-outline") or palette.get("border")
    # Default light caption ink with heavy dark outline preserves readability over video plates.
    primary_ass = _css_hex_to_ass_color(primary_hex, default=_DEFAULT_PRIMARY_COLOR)
    active_ass = _css_hex_to_ass_color(active_hex, default=_DEFAULT_ACTIVE_COLOR)
    outline_ass = _css_hex_to_ass_color(outline_hex, default=_DEFAULT_OUTLINE_COLOR)
    if primary_ass == outline_ass:
        primary_ass = _DEFAULT_PRIMARY_COLOR
        outline_ass = _DEFAULT_OUTLINE_COLOR
    return {
        "font_name": font_name,
        "caption_font_rtl": caption_font_rtl,
        "headline_font": headline_font,
        "headline_font_rtl": headline_font_rtl,
        "caption_style": caption_style,
        "backplate_enabled": backplate_enabled,
        "backplate_ass": backplate_ass,
        "backplate_border": backplate_border,
        "primary_ass": primary_ass,
        "active_ass": active_ass,
        "outline_ass": outline_ass,
    }


def _normalize_word_list(timeline: WordTimelineV1 | dict[str, Any]) -> list[dict[str, Any]]:
    raw_words = (
        timeline.words if isinstance(timeline, WordTimelineV1) else (timeline.get("words") or [])
    )
    normalized: list[dict[str, Any]] = []
    for item in raw_words:
        if isinstance(item, dict):
            word_txt = str(item.get("display_word") or item.get("word") or "")
            start_ms = int(item.get("start_ms", 0))
            end_ms = max(start_ms + 1, int(item.get("end_ms", start_ms + 1)))
            beat_id = item.get("beat_id")
        else:
            word_txt = str(getattr(item, "display_word", "") or getattr(item, "word", ""))
            start_ms = int(getattr(item, "start_ms", 0))
            end_ms = max(start_ms + 1, int(getattr(item, "end_ms", start_ms + 1)))
            beat_id = getattr(item, "beat_id", None)
        raw_clean = _ASS_STRIP_CHARS_RE.sub("", word_txt).strip()
        tok = _format_ass_token(word_txt)
        if not tok:
            continue
        normalized.append(
            {
                "raw_token": raw_clean,
                "token": tok,
                "start_ms": max(0, start_ms),
                "end_ms": max(1, end_ms),
                "beat_id": str(beat_id) if beat_id is not None else None,
            }
        )
    return normalized


def _must_keep_chunk_together(
    cur: list[dict[str, Any]], nxt: dict[str, Any], paren_depth: int
) -> bool:
    """Protect balanced parentheses, leading operators, and number+SI-unit pairs from split."""
    if paren_depth > 0:
        return True
    if not cur:
        return False
    prev_raw = cur[-1]["raw_token"].strip()
    nxt_raw = nxt["raw_token"].strip()
    if prev_raw in _LEADING_OPERATORS:
        return True
    prev_core = prev_raw.rstrip(".,;:!?؛،")
    nxt_unit = nxt_raw.rstrip(".,;:!?؛،)")
    return bool(_NUM_WITH_OPT_OP_RE.fullmatch(prev_core) and nxt_unit in _SI_UNITS)


def _group_atomic_spans(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group balanced parenthesized phrases and operator+number+SI-unit runs atomically."""
    if not words:
        return []
    groups: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    paren_depth = 0
    for w in words:
        raw_t = w["raw_token"]
        if cur:
            beat_changed = w["beat_id"] != cur[-1]["beat_id"]
            if not beat_changed and _must_keep_chunk_together(cur, w, paren_depth):
                cur.append(w)
                paren_depth = max(0, paren_depth + raw_t.count("(") - raw_t.count(")"))
                continue
            groups.append(cur)
            cur = []
            paren_depth = 0
        cur.append(w)
        paren_depth = max(0, paren_depth + raw_t.count("(") - raw_t.count(")"))
    if cur:
        groups.append(cur)
    return groups


def _split_oversized_span(
    span: list[dict[str, Any]],
    *,
    limit: int,
    dur_cap: int,
) -> list[list[dict[str, Any]]]:
    """Split a single atomic span only when its own duration exceeds ``dur_cap``."""
    if len(span) <= 1 or (span[-1]["end_ms"] - span[0]["start_ms"]) <= dur_cap:
        return [span]
    sub_chunks: list[list[dict[str, Any]]] = []
    sub: list[dict[str, Any]] = []
    for word in span:
        if sub and (len(sub) >= limit or (word["end_ms"] - sub[0]["start_ms"]) > dur_cap):
            carry: list[dict[str, Any]] = []
            if (
                len(sub) > 1
                and limit > 1
                and _must_keep_chunk_together(sub, word, 0)
                and (word["end_ms"] - sub[-1]["start_ms"]) <= dur_cap
            ):
                carry.append(sub.pop())
                while (
                    len(sub) > 1
                    and (len(carry) + 1) < limit
                    and _must_keep_chunk_together(sub, carry[0], 0)
                    and (word["end_ms"] - sub[-1]["start_ms"]) <= dur_cap
                ):
                    carry.insert(0, sub.pop())
            sub_chunks.append(sub)
            sub = carry
        sub.append(word)
    if sub:
        sub_chunks.append(sub)
    return sub_chunks


def _chunk_words(
    words: list[dict[str, Any]],
    max_words: int,
    *,
    max_chunk_duration_ms: int = 2600,
) -> list[list[dict[str, Any]]]:
    if not words:
        return []
    limit = max(1, int(max_words))
    dur_cap = max(200, int(max_chunk_duration_ms))
    atomic_spans = _group_atomic_spans(words)
    expanded_spans: list[list[dict[str, Any]]] = []
    for span in atomic_spans:
        expanded_spans.extend(_split_oversized_span(span, limit=limit, dur_cap=dur_cap))
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_beat: str | None = None
    for span in expanded_spans:
        span_beat = span[0]["beat_id"]
        if cur:
            beat_changed = span_beat != cur_beat
            exceeds_count = (len(cur) + len(span)) > limit
            exceeds_dur = (span[-1]["end_ms"] - cur[0]["start_ms"]) > dur_cap
            if beat_changed or exceeds_count or exceeds_dur:
                chunks.append(cur)
                cur = []
                cur_beat = span_beat
        else:
            cur_beat = span_beat
        cur.extend(span)
    if cur:
        chunks.append(cur)
    return chunks


def sanitize_ass_overlay_text(raw: Any) -> str | None:
    """Strip forbidden ASS control/tag characters and return non-empty overlay text or None."""
    if not isinstance(raw, str):
        return None
    cleaned = _ASS_STRIP_CHARS_RE.sub("", raw).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or None


def _finite_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return None


def _format_overlay_text(raw_text: str, *, bold_outline: bool) -> str:
    cleaned = sanitize_ass_overlay_text(raw_text)
    if not cleaned:
        return ""
    if _RTL_SCRIPT_RE.search(cleaned):
        body = wrap_rtl_bidi_line(cleaned)
    else:
        body = _isolate_ltr_runs(cleaned)
    return f"{_BOLD_OUTLINE_BLUR_TAG}{body}" if bold_outline else body


def _extract_beat_callouts(
    beats: Sequence[Any] | None,
    words: list[dict[str, Any]],
) -> list[tuple[int, int, str | None, str | None]]:
    """Extract (start_ms, end_ms, callout_title, badge) tuples from beats metadata."""
    if not beats:
        return []
    word_bounds_by_beat: dict[str, tuple[int, int]] = {}
    for w in words:
        bid = w.get("beat_id")
        if not bid:
            continue
        s_ms, e_ms = int(w["start_ms"]), int(w["end_ms"])
        if bid in word_bounds_by_beat:
            prev_s, prev_e = word_bounds_by_beat[bid]
            word_bounds_by_beat[bid] = (min(prev_s, s_ms), max(prev_e, e_ms))
        else:
            word_bounds_by_beat[bid] = (s_ms, e_ms)

    events: list[tuple[int, int, str | None, str | None]] = []
    cursor_ms = 0
    for idx, beat in enumerate(beats):
        if isinstance(beat, Mapping):
            beat_id = str(beat.get("id") or f"beat_{idx}")
            raw_props = beat.get("scene_props") or beat.get("props")
            props: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
            raw_callout = props.get("callout_title") or beat.get("callout_title")
            raw_badge = props.get("badge") or beat.get("badge")
            raw_start = beat.get("start_ms")
            raw_end = beat.get("end_ms")
            raw_dur = beat.get("duration_ms")
            raw_target_dur = beat.get("target_duration_ms")
        else:
            beat_id = str(getattr(beat, "id", None) or f"beat_{idx}")
            raw_props = getattr(beat, "scene_props", None) or getattr(beat, "props", None)
            props = raw_props if isinstance(raw_props, Mapping) else {}
            raw_callout = props.get("callout_title") or getattr(beat, "callout_title", None)
            raw_badge = props.get("badge") or getattr(beat, "badge", None)
            raw_start = getattr(beat, "start_ms", None)
            raw_end = getattr(beat, "end_ms", None)
            raw_dur = getattr(beat, "duration_ms", None)
            raw_target_dur = getattr(beat, "target_duration_ms", None)

        start_val = _finite_float(raw_start)
        end_val = _finite_float(raw_end)
        dur_val = _finite_float(raw_dur)
        if dur_val is None or dur_val <= 0:
            dur_val = _finite_float(raw_target_dur)
        if start_val is not None and end_val is not None and end_val > start_val:
            start_ms = max(0, int(round(start_val)))
            end_ms = max(start_ms + 10, int(round(end_val)))
        elif dur_val is not None and dur_val > 0:
            start_ms = max(0, int(round(start_val))) if start_val is not None else cursor_ms
            end_ms = start_ms + max(10, int(round(dur_val)))
        elif beat_id in word_bounds_by_beat:
            start_ms, end_ms = word_bounds_by_beat[beat_id]
        else:
            start_ms = max(0, int(round(start_val))) if start_val is not None else cursor_ms
            end_ms = start_ms + 2500
        cursor_ms = max(cursor_ms, end_ms)

        callout_str = sanitize_ass_overlay_text(raw_callout)
        badge_str = sanitize_ass_overlay_text(raw_badge)
        if callout_str or badge_str:
            events.append((start_ms, end_ms, callout_str, badge_str))
    return events


def build_ass_subtitles(
    timeline: WordTimelineV1 | dict[str, Any],
    graph: CompositionGraphV1 | dict[str, Any],
    theme_pack: dict[str, Any] | None = None,
    *,
    fonts_dir: Path | None = None,
    max_words_per_chunk: int = 3,
    max_chunk_duration_ms: int = 2600,
    highlight_active_word: bool = False,
    margin_v_override: int | None = None,
    beats: Sequence[Any] | None = None,
) -> str:
    """Build ASS v4+ subtitles with safe margins, RLE/PDF, LRE+LRM, and RTL-safe chunking."""
    _ = fonts_dir
    width, height, margin_l, margin_r, margin_v = _graph_geometry(
        graph, margin_v_override=margin_v_override
    )
    margin_top = _graph_top_margin(graph)
    style = _extract_caption_style(theme_pack)
    is_bold_outline = style["caption_style"] == "bold_outline"
    font_size = max(36, min(80, round(min(width, height) * 0.068)))
    outline_px = 6 if is_bold_outline else max(5, round(font_size * 0.085))

    words = _normalize_word_list(timeline)
    callout_events = _extract_beat_callouts(beats, words)
    has_callouts = any(c is not None for _, _, c, _ in callout_events)
    has_badges = any(b is not None for _, _, _, b in callout_events)

    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
            "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
            "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
    ]
    has_rtl_captions = any(
        _RTL_SCRIPT_RE.search(
            str(
                w.get("raw_token")
                or w.get("token")
                or w.get("display_word")
                or w.get("word")
                or ""
            )
        )
        for w in words
    )
    has_rtl_badges = any(
        b is not None and _RTL_SCRIPT_RE.search(b) for _, _, _, b in callout_events
    )
    eff_caption_font = (
        style["caption_font_rtl"] if has_rtl_captions else style["font_name"]
    )
    eff_badge_font = (
        style["caption_font_rtl"] if has_rtl_badges else style["font_name"]
    )
    emit_backplate = (not is_bold_outline) and bool(style["backplate_enabled"])
    if is_bold_outline:
        lines.append(
            f"Style: Default,{eff_caption_font},{font_size},{style['primary_ass']},"
            f"{style['active_ass']},{style['outline_ass']},{_BOLD_OUTLINE_BACK_COLOR},"
            f"-1,0,0,0,100,100,0,0,1,{outline_px},3,2,{margin_l},{margin_r},{margin_v},1"
        )
    else:
        if emit_backplate:
            lines.append(
                f"Style: BackPlate,{eff_caption_font},{font_size},&HFF000000,"
                f"&HFF000000,{style['backplate_ass']},{style['backplate_ass']},"
                f"-1,0,0,0,100,100,0,0,3,{style['backplate_border']},0,2,"
                f"{margin_l},{margin_r},{margin_v},1"
            )
        lines.append(
            f"Style: Default,{eff_caption_font},{font_size},{style['primary_ass']},"
            f"{style['active_ass']},{style['outline_ass']},{_DEFAULT_BACK_COLOR},"
            f"-1,0,0,0,100,100,0,0,1,{outline_px},2,2,{margin_l},{margin_r},{margin_v},1"
        )

    callout_size = max(32, min(64, round(font_size * 0.78)))
    needs_callout_rtl = bool(
        has_callouts
        and style["headline_font_rtl"] != style["headline_font"]
        and any(c is not None and _RTL_SCRIPT_RE.search(c) for _, _, c, _ in callout_events)
    )
    if has_callouts:
        lines.append(
            f"Style: Callout,{style['headline_font']},{callout_size},{style['primary_ass']},"
            f"{style['active_ass']},{style['outline_ass']},{_BOLD_OUTLINE_BACK_COLOR},"
            f"-1,0,0,0,100,100,0,0,1,5,2,8,{margin_l},{margin_r},{margin_top},1"
        )
        if needs_callout_rtl:
            lines.append(
                f"Style: CalloutRTL,{style['headline_font_rtl']},{callout_size},"
                f"{style['primary_ass']},{style['active_ass']},{style['outline_ass']},"
                f"{_BOLD_OUTLINE_BACK_COLOR},"
                f"-1,0,0,0,100,100,0,0,1,5,2,8,{margin_l},{margin_r},{margin_top},1"
            )
    if has_badges:
        badge_size = max(26, min(52, round(font_size * 0.62)))
        badge_margin_v = margin_top + (callout_size + 18 if has_callouts else 0)
        lines.append(
            f"Style: Badge,{eff_badge_font},{badge_size},{style['active_ass']},"
            f"{style['primary_ass']},{style['outline_ass']},{_BOLD_OUTLINE_BACK_COLOR},"
            f"-1,0,0,0,100,100,0,0,1,4,2,8,{margin_l},{margin_r},{badge_margin_v},1"
        )

    lines.extend(
        [
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        ]
    )

    chunks = _chunk_words(
        words,
        max_words_per_chunk,
        max_chunk_duration_ms=max_chunk_duration_ms,
    )
    primary_c = style["primary_ass"]
    active_c = style["active_ass"]

    flat_events: list[tuple[int, int, str]] = []
    # Kept for caller API compatibility; RTL Persian chunks never emit mid-line {\c} tags
    # because libass splits FriBidi runs at override tags and reverses RTL word order.
    _ = highlight_active_word
    for chunk in chunks:
        raw_chunk_text = " ".join(item["raw_token"] for item in chunk)
        has_rtl = bool(_RTL_SCRIPT_RE.search(raw_chunk_text))
        if has_rtl:
            # Never emit mid-line {...} override tags in RTL Persian lines (even when
            # highlight_active_word=True): libass splits FriBidi runs and reverses RTL order.
            rtl_payload = wrap_rtl_bidi_line(raw_chunk_text)
            if is_bold_outline:
                rtl_payload = f"{_BOLD_OUTLINE_BLUR_TAG}{rtl_payload}"
            flat_events.append((chunk[0]["start_ms"], chunk[-1]["end_ms"], rtl_payload))
            continue
        for active_idx, word in enumerate(chunk):
            styled_tokens: list[str] = []
            for idx, item in enumerate(chunk):
                tok = item["token"]
                if idx == active_idx:
                    styled_tokens.append(f"{{\\c{active_c}}}{tok}{{\\c{primary_c}}}")
                else:
                    styled_tokens.append(tok)
            joined_tokens = " ".join(styled_tokens)
            dialogue_text = f"\u202b{joined_tokens}\u202c" if has_rtl else joined_tokens
            if is_bold_outline:
                dialogue_text = f"{_BOLD_OUTLINE_BLUR_TAG}{dialogue_text}"
            flat_events.append((word["start_ms"], word["end_ms"], dialogue_text))

    for idx, (start_ms, end_ms, text) in enumerate(flat_events):
        next_start = flat_events[idx + 1][0] if idx + 1 < len(flat_events) else end_ms
        eff_end = max(start_ms + 10, min(end_ms, next_start) if next_start > start_ms else end_ms)
        start_str = format_ass_timestamp(start_ms)
        end_str = format_ass_timestamp(eff_end)
        if emit_backplate:
            lines.append(f"Dialogue: 0,{start_str},{end_str},BackPlate,,0,0,0,,{text}")
        lines.append(f"Dialogue: 1,{start_str},{end_str},Default,,0,0,0,,{text}")

    callout_list = _resolve_non_overlapping_overlay_events(
        [
            (s, e, formatted)
            for s, e, c, _ in callout_events
            if c is not None
            and (formatted := _format_overlay_text(c, bold_outline=is_bold_outline))
        ]
    )
    for start_ms, eff_end, c_text in callout_list:
        c_style = (
            "CalloutRTL"
            if (needs_callout_rtl and _RTL_SCRIPT_RE.search(c_text))
            else "Callout"
        )
        lines.append(
            f"Dialogue: 2,{format_ass_timestamp(start_ms)},{format_ass_timestamp(eff_end)},"
            f"{c_style},,0,0,0,,{c_text}"
        )

    badge_list = _resolve_non_overlapping_overlay_events(
        [
            (s, e, formatted)
            for s, e, _, b in callout_events
            if b is not None
            and (formatted := _format_overlay_text(b, bold_outline=is_bold_outline))
        ]
    )
    for start_ms, eff_end, b_text in badge_list:
        lines.append(
            f"Dialogue: 2,{format_ass_timestamp(start_ms)},{format_ass_timestamp(eff_end)},"
            f"Badge,,0,0,0,,{b_text}"
        )

    return "\n".join(lines) + "\n"


def write_ass_subtitles(ass_text: str, out_path: Path) -> Path:
    """Atomically write ASS subtitle script to ``out_path`` as UTF-8."""
    resolved = Path(out_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_suffix(resolved.suffix + ".tmp")
    tmp.write_text(ass_text, encoding="utf-8")
    tmp.replace(resolved)
    return resolved


_SEMANTIC_SPLIT_BEFORE: frozenset[str] = frozenset(
    {
        "و",
        "اما",
        "ولی",
        "که",
        "چون",
        "زیرا",
        "پس",
        "یا",
        "اگر",
        "تا",
        "بنابراین",
        "and",
        "but",
        "because",
        "so",
        "or",
        "while",
        "when",
    }
)
_SEMANTIC_NO_SPLIT_AFTER: frozenset[str] = frozenset(
    {
        "در",
        "به",
        "از",
        "با",
        "برای",
        "روی",
        "توی",
        "بی",
        "این",
        "آن",
        "یک",
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "for",
    }
)
_SEMANTIC_PUNCT_END: frozenset[str] = frozenset({".", "،", ",", "؟", "?", "!", "؛", ";", ":"})


def _semantic_chunk_chars(items: Sequence[Mapping[str, Any]]) -> int:
    return len(" ".join(str(it.get("word") or it.get("raw_token") or "") for it in items))


def split_caption_chunks_semantic(
    words: Sequence[Mapping[str, Any]],
    *,
    max_words: int = 5,
    max_chars: int = 34,
    max_duration_ms: int = 2800,
) -> list[list[dict[str, Any]]]:
    """Recursive largest-gap semantic subtitle chunker with zero-mutation guard (VideoCaptioner).

    Splits overly long word spans at the highest-scoring interior boundary combining acoustic
    inter-word pauses, punctuation endings, and Persian/English connector bias while strictly
    guaranteeing the ``charsOnly`` zero-mutation invariant (exact word sequence preserved).
    """
    if isinstance(max_words, bool) or max_words < 1:
        raise ValueError("max_words must be >= 1")
    if isinstance(max_chars, bool) or max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if isinstance(max_duration_ms, bool) or max_duration_ms < 1:
        raise ValueError("max_duration_ms must be >= 1")

    items = [dict(w) for w in words]
    if not items:
        return []

    # Iterative explicit work stack (LIFO pushing right then left -> left-to-right output,
    # immune to RecursionError on arbitrarily long unbalanced transcripts).
    chunks: list[list[dict[str, Any]]] = []
    work_stack: list[list[dict[str, Any]]] = [items]
    while work_stack:
        segment = work_stack.pop()
        n = len(segment)
        if n <= 1:
            chunks.append(segment)
            continue
        dur_ms = int(segment[-1].get("end_ms", 0)) - int(segment[0].get("start_ms", 0))
        if (
            n <= max_words
            and _semantic_chunk_chars(segment) <= max_chars
            and dur_ms <= max_duration_ms
        ):
            chunks.append(segment)
            continue

        mid = n / 2.0
        best_cut = 1
        best_score = float("-inf")
        for cut in range(1, n):
            prev_w = segment[cut - 1]
            next_w = segment[cut]
            gap_ms = max(0, int(next_w.get("start_ms", 0)) - int(prev_w.get("end_ms", 0)))
            prev_text = str(prev_w.get("word") or prev_w.get("raw_token") or "").strip()
            next_text = str(next_w.get("word") or next_w.get("raw_token") or "").strip()

            score = float(gap_ms)
            if prev_text and prev_text[-1] in _SEMANTIC_PUNCT_END:
                score += 600.0
            if next_text.lower() in _SEMANTIC_SPLIT_BEFORE:
                score += 220.0
            if prev_text.lower() in _SEMANTIC_NO_SPLIT_AFTER:
                score -= 260.0
            # Mild centrality tiebreaker so zero-gap ties split evenly rather than leaving orphans.
            score -= abs(cut - mid) * 25.0
            if score > best_score:
                best_score = score
                best_cut = cut

        work_stack.append(segment[best_cut:])
        work_stack.append(segment[:best_cut])
    # charsOnly zero-mutation invariant: flattened words must match input 1-to-1 verbatim.
    flattened = [w for ch in chunks for w in ch]
    if len(flattened) != len(items) or any(
        str(a.get("word") or a.get("raw_token") or "")
        != str(b.get("word") or b.get("raw_token") or "")
        for a, b in zip(flattened, items, strict=True)
    ):
        raise RuntimeError("Semantic caption split violated zero-mutation invariant")
    return chunks


def close_caption_micro_gaps(
    events: Sequence[tuple[int, int, str]],
    *,
    max_gap_ms: int = 1000,
) -> list[tuple[int, int, str]]:
    """Close sub-``max_gap_ms`` inter-caption gaps to prevent subtitle flicker (VideoLingo)."""
    if isinstance(max_gap_ms, bool) or max_gap_ms < 0:
        raise ValueError("max_gap_ms must be non-negative")
    out = [(int(s), int(e), str(t)) for s, e, t in events]
    for idx in range(len(out) - 1):
        s1, e1, txt1 = out[idx]
        s2, _e2, _txt2 = out[idx + 1]
        if 0 < (s2 - e1) < max_gap_ms:
            out[idx] = (s1, s2, txt1)
    return out


def detect_hardsub_boxes_onnx(
    frame_image: Any,
    *,
    detector_fn: Any = None,
    ocr_module: Any = None,
    min_confidence: float = 0.45,
) -> list[dict[str, float]]:
    """Opt-in detector-only RapidOCR DBNet ONNX burned-in subtitle bbox extractor (0 MiB off).

    Normalizes RapidOCR polygon detections ``[[[x0,y0], [x1,y1], [x2,y2], [x3,y3]], text, score]``
    or raw 4-point boxes into axis-aligned ``{"x0", "y0", "x1", "y1", "score"}`` dicts.
    """
    if not math.isfinite(min_confidence) or not (0.0 <= min_confidence <= 1.0):
        raise ValueError("min_confidence must be in [0.0, 1.0]")

    raw_result: Any = None
    if callable(detector_fn):
        raw_result = detector_fn(frame_image)
    else:
        mod = ocr_module
        if mod is None:
            try:
                import importlib as _importlib

                mod = _importlib.import_module("rapidocr_onnxruntime")
            except ImportError:
                return []
        engine_cls = getattr(mod, "RapidOCR", None)
        if not callable(engine_cls):
            return []
        engine = engine_cls()
        raw_result = engine(frame_image, use_det=True, use_cls=False, use_rec=False)

    if isinstance(raw_result, tuple) and raw_result:
        raw_result = raw_result[0]
    if not isinstance(raw_result, Sequence) or isinstance(raw_result, (str, bytes)):
        return []

    boxes: list[dict[str, float]] = []
    for item in raw_result:
        score = 1.0
        poly: Any = item
        if isinstance(item, Mapping) and all(k in item for k in ("x0", "y0", "x1", "y1")):
            x0, y0, x1, y1 = (
                float(item["x0"]),
                float(item["y0"]),
                float(item["x1"]),
                float(item["y1"]),
            )
            score = float(item.get("score", 1.0))
            if score >= min_confidence and x1 > x0 and y1 > y0:
                boxes.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "score": score})
            continue
        if (
            isinstance(item, (list, tuple))
            and len(item) >= 2
            and isinstance(item[0], (list, tuple))
            and item[0]
            and isinstance(item[0][0], (list, tuple))
        ):
            poly = item[0]
            if (
                len(item) >= 3
                and isinstance(item[2], (int, float))
                and not isinstance(item[2], bool)
            ):
                score = float(item[2])
        if score < min_confidence or not isinstance(poly, (list, tuple)) or len(poly) < 4:
            continue
        xs: list[float] = []
        ys: list[float] = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                px, py = float(pt[0]), float(pt[1])
                if math.isfinite(px) and math.isfinite(py):
                    xs.append(px)
                    ys.append(py)
        if xs and ys:
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            if x1 > x0 and y1 > y0:
                boxes.append(
                    {
                        "x0": round(x0, 2),
                        "y0": round(y0, 2),
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "score": round(score, 4),
                    }
                )
    return boxes


def compute_hardsub_safe_margin_v(
    hardsub_boxes: Sequence[Mapping[str, Any]],
    *,
    frame_height: int = 1920,
    default_margin_v: int = 140,
    clearance_px: int = 24,
    lower_band_ratio: float = 0.45,
    max_margin_v: int | None = None,
) -> dict[str, Any]:
    """Shift RTL ASS ``MarginV`` above burned-in lower-frame hardsubs (RapidOCR DBNet).

    Aligned with ``_graph_geometry``'s renderer ceiling (``frame_height // 2``); reports
    ``clearance_satisfied`` and ``clamped`` explicitly when the ceiling prevents clearing a box.
    """
    if isinstance(frame_height, bool) or frame_height <= 0:
        raise ValueError("frame_height must be a positive integer")
    if isinstance(default_margin_v, bool) or default_margin_v < 0:
        raise ValueError("default_margin_v must be non-negative")
    if isinstance(clearance_px, bool) or clearance_px < 0:
        raise ValueError("clearance_px must be non-negative")
    if not math.isfinite(lower_band_ratio) or not (0.0 < lower_band_ratio <= 1.0):
        raise ValueError("lower_band_ratio must be in (0.0, 1.0]")
    if max_margin_v is not None and (isinstance(max_margin_v, bool) or int(max_margin_v) < 0):
        raise ValueError("max_margin_v must be non-negative")

    lower_cutoff_y = frame_height * (1.0 - lower_band_ratio)
    renderer_cap = frame_height // 2
    eff_max = (
        min(renderer_cap, int(max_margin_v))
        if max_margin_v is not None
        else renderer_cap
    )

    colliding_top_y: float | None = None
    matched_count = 0
    for box in hardsub_boxes:
        if not all(k in box for k in ("y0", "y1")):
            continue
        y0 = float(box["y0"])
        y1 = float(box["y1"])
        if not (math.isfinite(y0) and math.isfinite(y1)) or y1 <= y0:
            continue
        if y1 >= lower_cutoff_y:
            matched_count += 1
            if colliding_top_y is None or y0 < colliding_top_y:
                colliding_top_y = y0

    if colliding_top_y is None:
        clamped_default = default_margin_v > eff_max
        eff_default = min(eff_max, default_margin_v)
        return {
            "shifted": False,
            "margin_v": eff_default,
            "hardsub_box_count": 0,
            "hardsub_top_y": None,
            "clearance_satisfied": True,
            "clamped": clamped_default,
            "required_margin_v": default_margin_v,
            "max_margin_v": eff_max,
        }

    needed_margin = round(frame_height - colliding_top_y) + clearance_px
    clamped = needed_margin > eff_max
    eff_margin = min(eff_max, max(default_margin_v, needed_margin))
    return {
        "shifted": eff_margin > default_margin_v,
        "margin_v": eff_margin,
        "hardsub_box_count": matched_count,
        "hardsub_top_y": round(colliding_top_y, 2),
        "clearance_satisfied": eff_margin >= needed_margin,
        "clamped": clamped,
        "required_margin_v": needed_margin,
        "max_margin_v": eff_max,
    }
