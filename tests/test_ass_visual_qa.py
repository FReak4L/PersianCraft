"""Headless visual QA tests for broadcast Persian ASS captions via real FFmpeg + libass."""

from __future__ import annotations

import shutil
import struct
import subprocess
import zlib
from pathlib import Path

import pytest

from persiancraft.compositor.graph import CompositionGraphBuilder
from persiancraft.core.domain import (
    BeatSpec,
    CompositionGraphV1,
    ProjectMeta,
    ProjectSpecV1,
    WordTimelineV1,
)
from persiancraft.core.themes import load_theme_pack
from persiancraft.providers.render.ass_captions import (
    build_ass_subtitles,
    escape_ffmpeg_ass_path,
    write_ass_subtitles,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
VAZIRMATN_FONTS_DIR = Path("/usr/local/share/fonts/vazirmatn")


@pytest.fixture(scope="module")
def require_ffmpeg_ass() -> str:
    """Probe FFmpeg + libass availability during test execution (never at collection time)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg with libass ass filter required")
    try:
        proc = subprocess.run(  # noqa: S603
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"ffmpeg filter probe failed: {exc}")
    if proc.returncode != 0 or " ass " not in (proc.stdout or ""):
        pytest.skip("ffmpeg with libass ass filter required")
    return ffmpeg_bin


def _decode_rgba_png(png_path: Path) -> tuple[int, int, bytes]:
    """Pure-stdlib 8-bit RGBA PNG decoder (fast path for filter=0, full support for filters 0-4)."""
    data = png_path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"Not a valid PNG: {png_path}"
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _c, _f, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            assert bit_depth == 8 and color_type == 6 and interlace == 0, (
                f"Expected 8-bit non-interlaced RGBA PNG, got {(bit_depth, color_type, interlace)}"
            )
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    assert width > 0 and height > 0
    raw = zlib.decompress(bytes(idat))
    bpp = 4
    stride = width * bpp
    expected = height * (stride + 1)
    assert len(raw) == expected, f"Unexpected decompressed PNG size {len(raw)} != {expected}"

    # Fast path when every scanline uses filter type 0 (None), e.g., FFmpeg -pred none.
    if all(raw[y * (stride + 1)] == 0 for y in range(height)):
        out = bytearray(height * stride)
        for y in range(height):
            src_start = y * (stride + 1) + 1
            dst_start = y * stride
            out[dst_start : dst_start + stride] = raw[src_start : src_start + stride]
        return width, height, bytes(out)

    out = bytearray(height * stride)
    in_pos = 0
    for y in range(height):
        ftype = raw[in_pos]
        in_pos += 1
        row_start = y * stride
        for x in range(stride):
            val = raw[in_pos]
            in_pos += 1
            a = out[row_start + x - bpp] if x >= bpp else 0
            b = out[row_start - stride + x] if y > 0 else 0
            c = out[row_start - stride + x - bpp] if (x >= bpp and y > 0) else 0
            if ftype == 0:
                recon = val
            elif ftype == 1:
                recon = (val + a) & 0xFF
            elif ftype == 2:
                recon = (val + b) & 0xFF
            elif ftype == 3:
                recon = (val + ((a + b) >> 1)) & 0xFF
            elif ftype == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon = (val + pr) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG filter type {ftype}")
            out[row_start + x] = recon
    return width, height, bytes(out)


def _measure_alpha_bbox(
    width: int, height: int, rgba: bytes, *, alpha_threshold: int = 16
) -> tuple[int, int, int, int, int, float]:
    """Return (min_x, min_y, max_x, max_y, nonzero_pixels, bbox_fill_ratio)."""
    alphas = rgba[3::4]
    min_x, max_x = width, -1
    min_y, max_y = height, -1
    nonzero = 0
    zero_row = bytes(width)
    for y in range(height):
        row = alphas[y * width : (y + 1) * width]
        if row == zero_row:
            continue
        row_hits = [x for x, a in enumerate(row) if a > alpha_threshold]
        if not row_hits:
            continue
        if y < min_y:
            min_y = y
        if y > max_y:
            max_y = y
        if row_hits[0] < min_x:
            min_x = row_hits[0]
        if row_hits[-1] > max_x:
            max_x = row_hits[-1]
        nonzero += len(row_hits)
    if nonzero == 0:
        return width, height, -1, -1, 0, 0.0
    bbox_w = max_x - min_x + 1
    bbox_h = max_y - min_y + 1
    fill_ratio = nonzero / float(bbox_w * bbox_h)
    return min_x, min_y, max_x, max_y, nonzero, fill_ratio


def _render_ass_single_frame_png(ass_path: Path, png_path: Path, *, ffmpeg_bin: str) -> str:
    ass_opt = f"ass=filename={escape_ffmpeg_ass_path(ass_path)}:shaping=complex:alpha=1"
    if VAZIRMATN_FONTS_DIR.is_dir():
        ass_opt = (
            f"ass=filename={escape_ffmpeg_ass_path(ass_path)}"
            f":fontsdir={escape_ffmpeg_ass_path(VAZIRMATN_FONTS_DIR)}"
            ":shaping=complex:alpha=1"
        )
    lavfi = f"color=c=black@0.0:s=1080x1920:d=1.0,format=rgba,{ass_opt}"
    proc = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "verbose",
            "-max_alloc",
            "67108864",
            "-f",
            "lavfi",
            "-i",
            lavfi,
            "-frames:v",
            "1",
            "-pred",
            "none",
            str(png_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, f"FFmpeg ASS render failed:\n{proc.stderr}"
    assert png_path.is_file() and png_path.stat().st_size > 0
    return proc.stderr or ""


def _make_9x16_graph() -> CompositionGraphV1:
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="visual_qa_9x16",
            title="آزمون بصری زیرنویس",
            aspect_ratio="9:16",
            safe_zone_profile="triple_safe",
        ),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="فشار ۳۵,۰۰۰ PSI و <1 ms",
                tts_text="فشار سی‌وپنج هزار پی‌اس‌آی و کمتر از یک میلی‌ثانیه",
            )
        ],
    )
    return CompositionGraphBuilder().compile(spec, safe_zones_path=CONFIG_DIR / "safe_zones.json")


def test_bold_outline_persian_ass_visual_qa_no_box_and_safe_region(
    tmp_path: Path, require_ffmpeg_ass: str
) -> None:
    """Broadcast bold_outline renders crisp stroked Persian+SI glyphs, never a solid BackPlate."""
    cutaway_pack = load_theme_pack("cutaway_studio", CONFIG_DIR)
    assert cutaway_pack["captions"]["style"] == "bold_outline"

    graph = _make_9x16_graph()
    tokens = ["فشار", "۳۵,۰۰۰", "PSI", "و", "<1", "ms"]
    words = [
        {
            "word": tok,
            "display_word": tok,
            "start_ms": idx * 150,
            "end_ms": (idx + 1) * 150,
            "beat_id": "b1",
        }
        for idx, tok in enumerate(tokens)
    ]
    timeline = WordTimelineV1(source_aligner="test", total_duration_ms=1000, words=words)

    # 1. Broadcast bold_outline render (cutaway_studio)
    bold_ass_text = build_ass_subtitles(
        timeline,
        graph,
        theme_pack=cutaway_pack,
        max_words_per_chunk=6,
    )
    assert "Style: BackPlate" not in bold_ass_text
    assert "Dialogue: 0," not in bold_ass_text
    bold_ass_path = write_ass_subtitles(bold_ass_text, tmp_path / "eq=dir" / "bold=outline.ass")
    bold_png_path = tmp_path / "bold_outline.png"
    verbose_log = _render_ass_single_frame_png(
        bold_ass_path, bold_png_path, ffmpeg_bin=require_ffmpeg_ass
    )
    if VAZIRMATN_FONTS_DIR.is_dir():
        assert "Vazirmatn-Bold" in verbose_log, (
            f"Expected libass to select Vazirmatn-Bold, log tail:\n{verbose_log[-800:]}"
        )

    w, h, rgba = _decode_rgba_png(bold_png_path)
    assert (w, h) == (1080, 1920)
    min_x, min_y, max_x, max_y, nonzero, bold_fill_ratio = _measure_alpha_bbox(w, h, rgba)

    assert nonzero > 2000, f"Expected substantial rendered Persian glyphs, got {nonzero} px"
    assert min_x >= 48 and max_x <= 932, f"X bbox [{min_x}..{max_x}] outside [48..932]"
    assert min_y >= 220 and max_y <= 1460, f"Y bbox [{min_y}..{max_y}] outside [220..1460]"
    assert bold_fill_ratio < 0.78, (
        f"bold_outline bbox_fill_ratio={bold_fill_ratio:.4f} >= 0.78 "
        "(looks like an opaque box instead of stroked glyphs)"
    )

    # 2. Compare against legacy BorderStyle=3 BackPlate render to prove regression guard works
    legacy_ass_text = build_ass_subtitles(
        timeline,
        graph,
        theme_pack=None,
        max_words_per_chunk=6,
    )
    assert "Style: BackPlate" in legacy_ass_text
    legacy_ass_path = write_ass_subtitles(legacy_ass_text, tmp_path / "legacy_backplate.ass")
    legacy_png_path = tmp_path / "legacy_backplate.png"
    _render_ass_single_frame_png(legacy_ass_path, legacy_png_path, ffmpeg_bin=require_ffmpeg_ass)

    lw, lh, lrgba = _decode_rgba_png(legacy_png_path)
    _, _, _, _, l_nonzero, legacy_fill_ratio = _measure_alpha_bbox(lw, lh, lrgba)
    assert l_nonzero > nonzero
    assert legacy_fill_ratio > 0.90, f"Legacy BackPlate fill_ratio={legacy_fill_ratio:.4f} too low"
    assert bold_fill_ratio < legacy_fill_ratio - 0.15, (
        f"bold_outline ({bold_fill_ratio:.4f}) not cleanly separated from "
        f"BackPlate ({legacy_fill_ratio:.4f})"
    )


def test_bold_outline_callout_and_badge_render_inside_safe_region(
    tmp_path: Path, require_ffmpeg_ass: str
) -> None:
    """ass_only beat callout_title and badge each render inside graph.safe_area (full frame)."""
    cutaway_pack = load_theme_pack("cutaway_studio", CONFIG_DIR)
    graph = _make_9x16_graph()
    sa = graph.safe_area
    empty_timeline = WordTimelineV1(source_aligner="test", total_duration_ms=1000, words=[])

    cases = [
        (
            "callout_only",
            "Style: Callout,",
            0.78,
            [
                {
                    "id": "b1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "scene_props": {"callout_title": "فشارِ گازِ داغ"},
                }
            ],
        ),
        (
            "badge_only",
            "Style: Badge,",
            0.90,
            [
                {
                    "id": "b1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "scene_props": {"badge": "35,000 PSI"},
                }
            ],
        ),
        (
            "callout_and_badge",
            "Style: Badge,",
            0.78,
            [
                {
                    "id": "b1",
                    "start_ms": 0,
                    "end_ms": 1000,
                    "scene_props": {
                        "callout_title": "فشارِ گازِ داغ",
                        "badge": "35,000 PSI",
                    },
                }
            ],
        ),
    ]

    for label, expected_style, max_fill_ratio, beats in cases:
        ass_text = build_ass_subtitles(
            empty_timeline, graph, theme_pack=cutaway_pack, beats=beats
        )
        assert expected_style in ass_text
        assert "Style: BackPlate" not in ass_text
        assert "Dialogue: 1," not in ass_text

        ass_path = write_ass_subtitles(ass_text, tmp_path / f"{label}.ass")
        png_path = tmp_path / f"{label}.png"
        _render_ass_single_frame_png(ass_path, png_path, ffmpeg_bin=require_ffmpeg_ass)

        w, h, rgba = _decode_rgba_png(png_path)
        assert (w, h) == (graph.width, graph.height)
        min_x, min_y, max_x, max_y, nonzero, fill_ratio = _measure_alpha_bbox(w, h, rgba)
        assert nonzero > 400, f"{label}: expected visible rendered glyphs, got {nonzero}"
        stroke_tol = 6  # Outline=5 stroke overhang on fallback system fonts (e.g. Ubuntu CI)
        assert min_x >= sa.x - stroke_tol and max_x <= sa.x2 + stroke_tol, (
            f"{label}: X [{min_x}..{max_x}] outside safe_area [{sa.x}..{sa.x2}] (+/-{stroke_tol})"
        )
        assert min_y >= sa.y - stroke_tol and max_y <= sa.y2 + stroke_tol, (
            f"{label}: Y [{min_y}..{max_y}] outside safe_area [{sa.y}..{sa.y2}] (+/-{stroke_tol})"
        )
        assert fill_ratio < max_fill_ratio, (
            f"{label}: fill_ratio={fill_ratio:.4f} >= {max_fill_ratio} unexpectedly boxy"
        )
