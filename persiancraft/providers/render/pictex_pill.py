"""Opt-in Tier-2 Option #2: Skia-backed tight-cropped RTL Persian pill caption renderer.

Default Path A reuses the already-locked ``cutaway`` extra (``skia-python>=144.1``) with
strictly lazy ``import skia`` so disabled runs incur 0 MiB RAM and 0 ms CPU overhead.
Unique tight-cropped caption-band RGBA PNGs are cached and streamed over a single FFmpeg
``image2pipe`` stdin stream (``overlay=x:y:shortest=1``) — never 150+ separate ``-i`` inputs.
"""

from __future__ import annotations

import importlib
import importlib.util
import struct
import threading
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Literal

from persiancraft.core.domain import CompositionGraphV1, WordTimelineV1
from persiancraft.providers.render.ass_captions import (
    _chunk_words,
    _normalize_word_list,
    wrap_rtl_bidi_line,
)

CaptionRendererMode = Literal["ass", "pictex_pill"]
ALLOWED_CAPTION_RENDERERS: frozenset[str] = frozenset({"ass", "pictex_pill"})
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def is_skia_available(skia_module: Any = None) -> bool:
    """Return True if skia-python is installed (metadata-only check; never imports skia)."""
    if skia_module is not None:
        return True
    return importlib.util.find_spec("skia") is not None


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_transparent_rgba_png(width: int, height: int) -> bytes:
    """Encode a minimal valid transparent RGBA PNG for empty caption gaps (0 Skia RAM)."""
    w = max(2, int(width))
    h = max(2, int(height))
    row = b"\x00" + (b"\x00\x00\x00\x00" * w)
    compressed = zlib.compress(row * h, level=6)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        _PNG_MAGIC
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def _parse_hex_rgba(
    raw: Any, *, default: tuple[int, int, int, int] = (16, 18, 26, 210)
) -> tuple[int, int, int, int]:
    if not isinstance(raw, str):
        return default
    cleaned = raw.strip().lstrip("#")
    if len(cleaned) == 6:
        try:
            return (int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16), 255)
        except ValueError:
            return default
    if len(cleaned) == 8:
        try:
            return (
                int(cleaned[0:2], 16),
                int(cleaned[2:4], 16),
                int(cleaned[4:6], 16),
                int(cleaned[6:8], 16),
            )
        except ValueError:
            return default
    return default


def compute_caption_band_rect(
    graph: CompositionGraphV1 | Mapping[str, Any],
    *,
    band_height: int | None = None,
) -> dict[str, int]:
    """Compute a tight-cropped caption band rect strictly inside the composition safe_area."""
    if isinstance(graph, Mapping):
        raw_safe = graph.get("safe_area")
        safe = raw_safe if isinstance(raw_safe, Mapping) else {}
        canvas_w = int(graph.get("width", 1080))
        canvas_h = int(graph.get("height", 1920))
        default_sx = min(50, max(0, canvas_w // 20))
        default_sy = min(380, max(0, int(canvas_h * 0.20)))
        default_bottom = min(220, max(0, int(canvas_h * 0.12)))
        sx = int(safe.get("x", default_sx))
        sy = int(safe.get("y", default_sy))
        sw = int(safe.get("width", max(64, canvas_w - 2 * default_sx)))
        sh = int(safe.get("height", max(48, canvas_h - default_sy - default_bottom)))
    else:
        sx = int(graph.safe_area.x)
        sy = int(graph.safe_area.y)
        sw = int(graph.safe_area.width)
        sh = int(graph.safe_area.height)

    min_w, min_h = 64, 48
    if sw < min_w or sh < min_h:
        raise ValueError(
            f"safe_area ({sw}x{sh}) is smaller than minimum pill caption band ({min_w}x{min_h})"
        )
    if band_height is not None:
        eff_h = max(min_h, min(sh, int(band_height)))
    else:
        eff_h = min(sh, max(min_h, min(220, max(120, sh // 5))))
    eff_w = sw
    # Keep even dimensions strictly inside safe_area.
    eff_w = max(min_w, eff_w - (eff_w % 2))
    eff_h = max(min_h, eff_h - (eff_h % 2))
    band_y = max(sy, sy + sh - eff_h)
    return {"x": sx, "y": band_y, "width": eff_w, "height": eff_h}


def render_rtl_pill_caption_png(
    text: str,
    *,
    width: int,
    height: int,
    theme_pack: Mapping[str, Any] | None = None,
    font_path: Path | None = None,
    active_word_index: int | None = None,
    tokens: Sequence[str] | None = None,
    skia_module: Any = None,
) -> bytes:
    """Render a single tight-cropped RTL Persian pill caption as RGBA PNG via lazy skia-python.

    When ``active_word_index`` is supplied, highlights the active word using color-only
    ``TextStyle`` spans inside ONE single ``TextDirection.kRtl`` ``ParagraphBuilder`` so
    HarfBuzz cursive joining and UAX #9 BiDi word order remain 100% intact (ClearCut/khatt).
    """
    w = max(64, int(width))
    h = max(48, int(height))
    cleaned = str(text or "").strip()
    if not cleaned:
        return encode_transparent_rgba_png(w, h)

    skia = skia_module
    if skia is None:
        try:
            skia = importlib.import_module("skia")
        except ImportError as exc:
            raise RuntimeError(
                "caption_renderer='pictex_pill' requires optional extra 'cutaway' "
                "(skia-python>=144.1)"
            ) from exc

    pack: Mapping[str, Any] = theme_pack if isinstance(theme_pack, Mapping) else {}
    raw_pal = pack.get("palette")
    palette: Mapping[str, Any] = raw_pal if isinstance(raw_pal, Mapping) else {}
    raw_cap = pack.get("captions")
    captions: Mapping[str, Any] = raw_cap if isinstance(raw_cap, Mapping) else {}

    bg_r, bg_g, bg_b, bg_a = _parse_hex_rgba(
        captions.get("backplate_color") or palette.get("surface"),
        default=(16, 18, 26, 215),
    )
    fg_r, fg_g, fg_b, fg_a = _parse_hex_rgba(
        captions.get("text_color") or palette.get("text_primary"),
        default=(255, 255, 255, 255),
    )
    ac_r, ac_g, ac_b, ac_a = _parse_hex_rgba(
        captions.get("active_word") or palette.get("accent"),
        default=(255, 204, 0, 255),
    )
    radius_px = float(captions.get("radius_md_px") or 22)

    surface = skia.Surface(w, h)
    canvas = surface.getCanvas()
    canvas.clear(skia.Color4f(0.0, 0.0, 0.0, 0.0))

    pad_x = max(12.0, min(32.0, w * 0.03))
    pad_y = max(8.0, min(20.0, h * 0.12))
    pill_rect = skia.Rect.MakeXYWH(pad_x, pad_y, max(8.0, w - 2 * pad_x), max(8.0, h - 2 * pad_y))
    pill_rrect = skia.RRect.MakeRectXY(pill_rect, radius_px, radius_px)

    fill_paint = skia.Paint(
        Color=skia.Color(bg_r, bg_g, bg_b, bg_a),
        AntiAlias=True,
    )
    canvas.drawRRect(pill_rrect, fill_paint)

    border_paint = skia.Paint(
        Color=skia.Color(ac_r, ac_g, ac_b, min(220, ac_a)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=2.5,
        AntiAlias=True,
    )
    canvas.drawRRect(pill_rrect, border_paint)

    font_size = max(24.0, min(56.0, h * 0.34))
    text_paint = skia.Paint(Color=skia.Color(fg_r, fg_g, fg_b, fg_a), AntiAlias=True)
    rtl_line = wrap_rtl_bidi_line(cleaned)

    textlayout = getattr(skia, "textlayout", None)
    skia_unicode: Any = None
    unicodes_ns = getattr(skia, "Unicodes", None)
    icu_ns = getattr(unicodes_ns, "ICU", None) if unicodes_ns is not None else None
    if icu_ns is not None and callable(getattr(icu_ns, "Make", None)):
        skia_unicode = icu_ns.Make()
    elif hasattr(skia, "Unicode") and callable(getattr(skia.Unicode, "Make", None)):
        skia_unicode = skia.Unicode.Make()

    if (
        textlayout is not None
        and skia_unicode is not None
        and hasattr(textlayout, "ParagraphBuilder")
        and hasattr(textlayout, "ParagraphStyle")
        and hasattr(textlayout, "FontCollection")
    ):
        p_style = textlayout.ParagraphStyle()
        if hasattr(textlayout, "TextDirection") and hasattr(textlayout.TextDirection, "kRtl"):
            p_style.setTextDirection(textlayout.TextDirection.kRtl)
        if hasattr(textlayout, "TextAlign") and hasattr(textlayout.TextAlign, "kCenter"):
            p_style.setTextAlign(textlayout.TextAlign.kCenter)
        t_style = textlayout.TextStyle()
        t_style.setFontSize(font_size)
        t_style.setColor(skia.Color(fg_r, fg_g, fg_b, fg_a))
        fc = textlayout.FontCollection()
        if hasattr(fc, "setDefaultFontManager") and hasattr(skia, "FontMgr"):
            fc.setDefaultFontManager(skia.FontMgr())
        # skia-python>=144.1 ParagraphBuilder.make takes 3 args: (style, fontCollection, unicode).
        builder = textlayout.ParagraphBuilder.make(p_style, fc, skia_unicode)
        builder.pushStyle(t_style)
        # Preserve timeline token boundaries (including U+00A0 NBSP phrases like "در\u00a0خانه").
        token_list = (
            [str(t) for t in tokens if str(t)]
            if tokens is not None
            else [
                t
                for t in cleaned.replace("\t", " ")
                .replace("\r", " ")
                .replace("\n", " ")
                .split(" ")
                if t
            ]
        )
        if (
            active_word_index is not None
            and not isinstance(active_word_index, bool)
            and 0 <= int(active_word_index) < len(token_list)
        ):
            idx_act = int(active_word_index)
            active_style = textlayout.TextStyle()
            active_style.setFontSize(font_size)
            active_style.setColor(skia.Color(ac_r, ac_g, ac_b, ac_a))
            prefix = " ".join(token_list[:idx_act])
            active_tok = token_list[idx_act]
            suffix = " ".join(token_list[idx_act + 1 :])
            if prefix:
                builder.addText(f"{prefix} ")
            builder.pushStyle(active_style)
            builder.addText(active_tok)
            if callable(getattr(builder, "pop", None)):
                builder.pop()
            if suffix:
                builder.addText(f" {suffix}")
        else:
            builder.addText(cleaned)
        paragraph = builder.Build()
        paragraph.layout(max(16.0, w - 2 * pad_x - 24.0))
        para_h = float(getattr(paragraph, "Height", font_size))
        y_off = max(pad_y, (h - para_h) / 2.0)
        paragraph.paint(canvas, pad_x + 12.0, y_off)
    else:
        typeface = (
            skia.Typeface.MakeFromFile(str(font_path))
            if (font_path is not None and Path(font_path).is_file())
            else skia.Typeface("Vazirmatn")
        )
        font = skia.Font(typeface, font_size)
        text_w = float(font.measureText(rtl_line))
        x_pos = max(pad_x + 12.0, (w - text_w) / 2.0)
        y_pos = (h + font_size * 0.72) / 2.0
        canvas.drawSimpleText(rtl_line, x_pos, y_pos, font, text_paint)

    image = surface.makeImageSnapshot()
    encoded = bytes(image.encodeToData())
    if not encoded.startswith(_PNG_MAGIC):
        raise RuntimeError("Skia pill caption snapshot did not produce valid PNG bytes")
    return encoded


def build_pictex_pill_stream_plan(
    timeline: WordTimelineV1 | Mapping[str, Any],
    graph: CompositionGraphV1 | Mapping[str, Any],
    *,
    fps: int = 60,
    theme_pack: Mapping[str, Any] | None = None,
    font_path: Path | None = None,
    max_words_per_chunk: int = 3,
    max_chunk_duration_ms: int = 2600,
    min_total_frames: int | None = None,
    highlight_active_word: bool = False,
    skia_module: Any = None,
) -> dict[str, Any]:
    """Deduplicate and render tight-cropped pill caption PNGs for single-pipe FFmpeg streaming."""
    if fps <= 0:
        raise ValueError(f"fps must be positive (got {fps})")
    band_rect = compute_caption_band_rect(graph)
    norm_timeline: WordTimelineV1 | dict[str, Any] = (
        dict(timeline) if isinstance(timeline, Mapping) else timeline
    )
    words = _normalize_word_list(norm_timeline)
    chunks = _chunk_words(
        words,
        max_words=max_words_per_chunk,
        max_chunk_duration_ms=max_chunk_duration_ms,
    )
    if isinstance(timeline, Mapping):
        total_ms = int(timeline.get("total_duration_ms") or 0)
    else:
        total_ms = int(timeline.total_duration_ms)
    graph_ms = (
        int(graph.get("total_duration_ms") or 0)
        if isinstance(graph, Mapping)
        else int(getattr(graph, "total_duration_ms", 0) or 0)
    )
    total_ms = max(total_ms, graph_ms)
    if words:
        total_ms = max(total_ms, int(words[-1]["end_ms"]))
    total_frames = max(1, round(total_ms * fps / 1000.0))
    if min_total_frames is not None:
        total_frames = max(total_frames, int(min_total_frames))

    empty_png = encode_transparent_rgba_png(band_rect["width"], band_rect["height"])
    png_cache: dict[tuple[tuple[str, ...], int | None], bytes] = {}
    frame_spans: list[tuple[int, int, bytes]] = []
    for chunk in chunks:
        chunk_tokens = tuple(item["raw_token"] for item in chunk if item["raw_token"])
        chunk_text = " ".join(chunk_tokens).strip()
        if not chunk_text:
            continue
        if highlight_active_word:
            step_specs: list[tuple[int | None, int, int]] = [
                (w_idx, int(w_item["start_ms"]), int(w_item["end_ms"]))
                for w_idx, w_item in enumerate(chunk)
            ]
        else:
            step_specs = [(None, int(chunk[0]["start_ms"]), int(chunk[-1]["end_ms"]))]

        for active_idx, span_start_ms, span_end_ms in step_specs:
            cache_key = (chunk_tokens, active_idx)
            png_bytes = png_cache.get(cache_key)
            if png_bytes is None:
                png_bytes = render_rtl_pill_caption_png(
                    chunk_text,
                    width=band_rect["width"],
                    height=band_rect["height"],
                    theme_pack=theme_pack,
                    font_path=font_path,
                    active_word_index=active_idx,
                    tokens=chunk_tokens,
                    skia_module=skia_module,
                )
                png_cache[cache_key] = png_bytes
            s_frame = min(total_frames - 1, max(0, round(span_start_ms * fps / 1000.0)))
            e_frame = min(
                total_frames, max(s_frame + 1, round(span_end_ms * fps / 1000.0))
            )
            if frame_spans and s_frame < frame_spans[-1][1]:
                prev_s, _prev_e, prev_png = frame_spans[-1]
                frame_spans[-1] = (prev_s, max(prev_s + 1, s_frame), prev_png)
            frame_spans.append((s_frame, e_frame, png_bytes))

    return {
        "band_rect": band_rect,
        "total_frames": total_frames,
        "fps": fps,
        "empty_png": empty_png,
        "frame_spans": frame_spans,
        "unique_png_count": len(png_cache),
    }


def stream_pictex_pill_png_pipe(
    frame_spans: Sequence[tuple[int, int, bytes]],
    *,
    total_frames: int,
    empty_png: bytes,
    stream: IO[bytes],
    stop_event: threading.Event | None = None,
) -> int:
    """Stream tight-cropped PNG bytes frame-by-frame to a single FFmpeg image2pipe stdin."""
    span_idx = 0
    n_spans = len(frame_spans)
    written = 0
    for frame in range(max(0, int(total_frames))):
        if stop_event is not None and stop_event.is_set():
            break
        while span_idx < n_spans and frame >= frame_spans[span_idx][1]:
            span_idx += 1
        if span_idx < n_spans and frame_spans[span_idx][0] <= frame < frame_spans[span_idx][1]:
            payload = frame_spans[span_idx][2]
        else:
            payload = empty_png
        stream.write(payload)
        written += 1
    if stop_event is None or not stop_event.is_set():
        stream.flush()
    return written
