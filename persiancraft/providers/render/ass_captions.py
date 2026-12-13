"""Deterministic ASS v4+ Persian RTL/BiDi captions and FFmpeg filtergraph escaping."""

from __future__ import annotations

import re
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


def format_ass_timestamp(ms: int) -> str:
    """Format milliseconds into ASS ``H:MM:SS.cc`` centisecond timestamp."""
    total_cs = max(0, int(round(ms / 10.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    sec = total_s % 60
    total_m = total_s // 60
    minute = total_m % 60
    hour = total_m // 60
    return f"{hour}:{minute:02d}:{sec:02d}.{cs:02d}"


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


def _extract_caption_style(theme_pack: dict[str, Any] | None) -> dict[str, Any]:
    pack: dict[str, Any] = theme_pack if isinstance(theme_pack, dict) else {}
    raw_captions = pack.get("captions")
    captions: dict[str, Any] = raw_captions if isinstance(raw_captions, dict) else {}
    raw_palette = pack.get("palette")
    palette: dict[str, Any] = raw_palette if isinstance(raw_palette, dict) else {}
    raw_css_vars = pack.get("css_vars")
    css_vars: dict[str, Any] = raw_css_vars if isinstance(raw_css_vars, dict) else {}

    raw_font = str(captions.get("font_caption") or "Vazirmatn").split(",")[0].strip().strip("'\"")
    font_name = _ASS_STRIP_CHARS_RE.sub("", raw_font) or "Vazirmatn"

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
    chunks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_beat: str | None = None
    for span in atomic_spans:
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
) -> str:
    """Build ASS v4+ subtitles with safe margins, RLE/PDF, LRE+LRM, and RTL-safe chunking."""
    _ = fonts_dir
    width, height, margin_l, margin_r, margin_v = _graph_geometry(
        graph, margin_v_override=margin_v_override
    )
    style = _extract_caption_style(theme_pack)
    font_size = max(36, min(80, round(min(width, height) * 0.068)))
    outline_px = max(5, round(font_size * 0.085))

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
        (
            f"Style: BackPlate,{style['font_name']},{font_size},&HFF000000,"
            f"&HFF000000,&H78000000,&H78000000,"
            f"-1,0,0,0,100,100,0,0,3,12,0,2,{margin_l},{margin_r},{margin_v},1"
        ),
        (
            f"Style: Default,{style['font_name']},{font_size},{style['primary_ass']},"
            f"{style['active_ass']},{style['outline_ass']},{_DEFAULT_BACK_COLOR},"
            f"-1,0,0,0,100,100,0,0,1,{outline_px},2,2,{margin_l},{margin_r},{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    words = _normalize_word_list(timeline)
    chunks = _chunk_words(
        words,
        max_words_per_chunk,
        max_chunk_duration_ms=max_chunk_duration_ms,
    )
    primary_c = style["primary_ass"]
    active_c = style["active_ass"]

    flat_events: list[tuple[int, int, str]] = []
    for chunk in chunks:
        raw_chunk_text = " ".join(item["raw_token"] for item in chunk)
        has_rtl = bool(_RTL_SCRIPT_RE.search(raw_chunk_text))
        if has_rtl and not highlight_active_word:
            # Never emit mid-line {...} override tags in RTL Persian lines: libass 0.17.1
            # splits FriBidi runs at each tag and reverses RTL word order left-to-right.
            flat_events.append(
                (chunk[0]["start_ms"], chunk[-1]["end_ms"], wrap_rtl_bidi_line(raw_chunk_text))
            )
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
            flat_events.append((word["start_ms"], word["end_ms"], dialogue_text))

    for idx, (start_ms, end_ms, text) in enumerate(flat_events):
        next_start = flat_events[idx + 1][0] if idx + 1 < len(flat_events) else end_ms
        eff_end = max(start_ms + 10, min(end_ms, next_start) if next_start > start_ms else end_ms)
        start_str = format_ass_timestamp(start_ms)
        end_str = format_ass_timestamp(eff_end)
        lines.append(f"Dialogue: 0,{start_str},{end_str},BackPlate,,0,0,0,,{text}")
        lines.append(f"Dialogue: 1,{start_str},{end_str},Default,,0,0,0,,{text}")

    return "\n".join(lines) + "\n"


def write_ass_subtitles(ass_text: str, out_path: Path) -> Path:
    """Atomically write ASS subtitle script to ``out_path`` as UTF-8."""
    resolved = Path(out_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_suffix(resolved.suffix + ".tmp")
    tmp.write_text(ass_text, encoding="utf-8")
    tmp.replace(resolved)
    return resolved
