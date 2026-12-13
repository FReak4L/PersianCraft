"""Domain 6 acceptance tests: bold_outline ASS, scrim PNG, hardened FFmpeg/plate_mux, PR #30/#35."""

from __future__ import annotations

import json
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
CDP_PIPE_MJS = REPO_ROOT / "renderer" / "engine" / "cdp_pipe.mjs"
REGISTRY_MJS = REPO_ROOT / "renderer" / "scenes" / "registry.mjs"
FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")
NODE_BIN = shutil.which("node")


def _make_9x16_graph(safe_zone_profile: str = "triple_safe") -> Any:
    from persiancraft.compositor.graph import CompositionGraphBuilder
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="track_b_ass",
            title="آزمون زیرنویس",
            aspect_ratio="9:16",
            safe_zone_profile=safe_zone_profile,
        ),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="فشار", tts_text="فشار")],
    )
    return CompositionGraphBuilder().compile(spec, safe_zones_path=CONFIG_DIR / "safe_zones.json")


def _parse_ass_ms(ts: str) -> int:
    h, m, rest = ts.split(":")
    s, cs = rest.split(".")
    return ((int(h) * 3600 + int(m) * 60 + int(s)) * 100 + int(cs)) * 10


# ---------------------------------------------------------------------------
# 1. Broadcast bold_outline ASS captions + strict legacy gating
# ---------------------------------------------------------------------------
def test_bold_outline_ass_omits_backplate_and_preserves_bidi_and_legacy_gating() -> None:
    from persiancraft.core.domain import WordTimelineV1
    from persiancraft.core.themes import load_theme_pack
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    graph = _make_9x16_graph()
    cutaway_pack = load_theme_pack("cutaway_studio", CONFIG_DIR)
    assert cutaway_pack["captions"]["style"] == "bold_outline"

    words = [
        {"word": "فشار", "display_word": "فشار", "start_ms": 0, "end_ms": 300, "beat_id": "b1"},
        {
            "word": "35,000",
            "display_word": "35,000",
            "start_ms": 300,
            "end_ms": 600,
            "beat_id": "b1",
        },
        {"word": "PSI", "display_word": "PSI", "start_ms": 600, "end_ms": 900, "beat_id": "b1"},
        {"word": "در", "display_word": "در", "start_ms": 900, "end_ms": 1200, "beat_id": "b2"},
        {"word": "<1", "display_word": "<1", "start_ms": 1200, "end_ms": 1500, "beat_id": "b2"},
        {"word": "ms", "display_word": "ms", "start_ms": 1500, "end_ms": 1800, "beat_id": "b2"},
    ]
    tl = WordTimelineV1(source_aligner="test", total_duration_ms=1800, words=words)

    # bold_outline: NO BackPlate, crisp BorderStyle=1, Outline=6, Shadow=3, BackColour=&H80000000
    bold_ass = build_ass_subtitles(tl, graph, theme_pack=cutaway_pack, max_words_per_chunk=4)
    assert "Style: BackPlate," not in bold_ass
    assert not any(line.startswith("Dialogue: 0,") for line in bold_ass.splitlines())

    default_style = next(
        line for line in bold_ass.splitlines() if line.startswith("Style: Default,")
    )
    fields = default_style.split(",")
    assert fields[1] == "Vazirmatn"
    assert fields[3] == "&H00FFFFFF"
    assert fields[5] == "&H00101214"
    assert fields[6] == "&H80000000"
    assert fields[13] == "0"  # Spacing=0
    assert fields[15] == "1"  # BorderStyle=1
    assert fields[16] == "6"  # Outline=6
    assert fields[17] == "3"  # Shadow=3

    dialogues = [line for line in bold_ass.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(dialogues) == 2
    for dline in dialogues:
        payload = dline.rsplit(",,", 1)[1]
        assert payload.startswith("{\\blur0.8}\u202b")
        assert payload.endswith("\u202c")
        rest = payload[len("{\\blur0.8}") :]
        assert "{" not in rest and "}" not in rest
    joined = "\n".join(dialogues)
    assert "\u202a\u200e35,000 PSI\u200e\u202c" in joined
    assert "\u202a\u200e<1 ms\u200e\u202c" in joined

    # Pure-LTR chunks under bold_outline preserve leading {\blur0.8} + word highlights
    ltr_tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=600,
        words=[
            {
                "word": "Hello",
                "display_word": "Hello",
                "start_ms": 0,
                "end_ms": 300,
                "beat_id": "b1",
            },
            {
                "word": "world",
                "display_word": "world",
                "start_ms": 300,
                "end_ms": 600,
                "beat_id": "b1",
            },
        ],
    )
    ltr_bold = build_ass_subtitles(ltr_tl, graph, theme_pack=cutaway_pack)
    ltr_lines = [line for line in ltr_bold.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(ltr_lines) == 2
    for dline in ltr_lines:
        payload = dline.rsplit(",,", 1)[1]
        assert payload.startswith("{\\blur0.8}")
        assert "{\\c" in payload
        assert "\u202b" not in payload

    # Legacy gating: theme_pack=None OR captions.style != "bold_outline" keeps BackPlate + Shadow=2
    legacy_packs: tuple[dict[str, Any] | None, ...] = (
        None,
        {"captions": {"font_caption": "Vazirmatn", "style": "pill_highlight"}},
    )
    for legacy_pack in legacy_packs:
        legacy_ass = build_ass_subtitles(tl, graph, theme_pack=legacy_pack, max_words_per_chunk=4)
        assert "Style: BackPlate," in legacy_ass
        assert any(line.startswith("Dialogue: 0,") for line in legacy_ass.splitlines())
        l_def = next(
            line for line in legacy_ass.splitlines() if line.startswith("Style: Default,")
        ).split(",")
        assert l_def[6] == "&H78000000"
        assert l_def[17] == "2"
        for dline in [line for line in legacy_ass.splitlines() if line.startswith("Dialogue: 1,")]:
            payload = dline.rsplit(",,", 1)[1]
            assert "{" not in payload and "}" not in payload


# ---------------------------------------------------------------------------
# 2. Oversized atomic span splitting + callout_title / badge on ass_only
# ---------------------------------------------------------------------------
def test_oversized_atomic_span_splits_without_breaking_normal_spans() -> None:
    from persiancraft.core.domain import WordTimelineV1
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    graph = _make_9x16_graph()
    # Oversized single parenthesized span lasting 3600ms > 2600ms cap
    oversized_words = [
        {"word": "(9", "display_word": "(9", "start_ms": 0, "end_ms": 900, "beat_id": "b1"},
        {"word": "mm", "display_word": "mm", "start_ms": 900, "end_ms": 1800, "beat_id": "b1"},
        {"word": "high", "display_word": "high", "start_ms": 1800, "end_ms": 2700, "beat_id": "b1"},
        {
            "word": "velocity)",
            "display_word": "velocity)",
            "start_ms": 2700,
            "end_ms": 3600,
            "beat_id": "b1",
        },
    ]
    tl = WordTimelineV1(source_aligner="test", total_duration_ms=3600, words=oversized_words)
    ass_out = build_ass_subtitles(
        tl, graph, max_words_per_chunk=6, max_chunk_duration_ms=2600, highlight_active_word=False
    )
    # Use RTL mixed oversized span as well so chunk-level events are emitted directly
    oversized_rtl = [
        {"word": "(فشار", "display_word": "(فشار", "start_ms": 0, "end_ms": 900, "beat_id": "b1"},
        {"word": "گاز", "display_word": "گاز", "start_ms": 900, "end_ms": 1800, "beat_id": "b1"},
        {
            "word": "بسیار",
            "display_word": "بسیار",
            "start_ms": 1800,
            "end_ms": 2700,
            "beat_id": "b1",
        },
        {
            "word": "زیاد)",
            "display_word": "زیاد)",
            "start_ms": 2700,
            "end_ms": 3600,
            "beat_id": "b1",
        },
    ]
    tl_rtl = WordTimelineV1(source_aligner="test", total_duration_ms=3600, words=oversized_rtl)
    ass_rtl = build_ass_subtitles(tl_rtl, graph, max_words_per_chunk=6, max_chunk_duration_ms=2600)
    rtl_dialogues = [line for line in ass_rtl.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(rtl_dialogues) >= 2
    for dline in rtl_dialogues:
        parts = dline.split(",", 9)
        dur = _parse_ass_ms(parts[2]) - _parse_ass_ms(parts[1])
        assert dur <= 2650, f"Oversized atomic span was not split: {dur}ms in {dline}"
    assert "Dialogue: 1," in ass_out

    # Minor 3: Oversized span prefers breaking before a number+SI-unit pair (keeps 35,000 PSI)
    from persiancraft.providers.render.ass_captions import _chunk_words, _normalize_word_list

    si_oversized = [
        {"word": "(فشار", "display_word": "(فشار", "start_ms": 0, "end_ms": 900, "beat_id": "b1"},
        {
            "word": "35,000",
            "display_word": "35,000",
            "start_ms": 900,
            "end_ms": 1800,
            "beat_id": "b1",
        },
        {"word": "PSI", "display_word": "PSI", "start_ms": 1800, "end_ms": 2700, "beat_id": "b1"},
        {"word": "است)", "display_word": "است)", "start_ms": 2700, "end_ms": 3600, "beat_id": "b1"},
    ]
    tl_si_over = WordTimelineV1(source_aligner="test", total_duration_ms=3600, words=si_oversized)
    si_chunks = _chunk_words(
        _normalize_word_list(tl_si_over), max_words=6, max_chunk_duration_ms=2000
    )
    assert [[w["raw_token"] for w in ch] for ch in si_chunks] == [
        ["(فشار"],
        ["35,000", "PSI"],
        ["است)"],
    ]
    ass_si_over = build_ass_subtitles(
        tl_si_over, graph, max_words_per_chunk=6, max_chunk_duration_ms=2000
    )
    si_dialogues = [line for line in ass_si_over.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(si_dialogues) == 4
    assert "35,000" in si_dialogues[1] and "PSI" in si_dialogues[1]


def test_ass_callout_title_and_badge_on_ass_only_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.domain import WordTimelineV1
    from persiancraft.core.settings import Settings
    from persiancraft.core.themes import load_theme_pack
    from persiancraft.providers.render import cdp_ffmpeg
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    graph = _make_9x16_graph()
    cutaway_pack = load_theme_pack("cutaway_studio", CONFIG_DIR)
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=2000,
        words=[
            {
                "word": "فشار",
                "display_word": "فشار",
                "start_ms": 0,
                "end_ms": 1000,
                "beat_id": "b1",
            },
            {
                "word": "بالا",
                "display_word": "بالا",
                "start_ms": 1000,
                "end_ms": 2000,
                "beat_id": "b2",
            },
        ],
    )
    beats = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 1000,
            "scene_props": {"callout_title": "فشارِ گازِ داغ", "badge": "35,000 PSI"},
        },
        {
            "id": "b2",
            "start_ms": 1000,
            "end_ms": 2000,
            "scene_props": {"callout_title": "عبور از لوله"},
        },
    ]

    # Without beats (or beats without callout/badge), Style: Callout/Badge are omitted
    plain_ass = build_ass_subtitles(tl, graph, theme_pack=cutaway_pack, beats=[{"id": "b1"}])
    assert "Style: Callout," not in plain_ass
    assert "Style: Badge," not in plain_ass

    # Minor 1: Control-only callout_title ("{}" / "\\") must NOT emit ghost Style: Callout
    # or shift Style: Badge MarginV downward
    ghost_ass = build_ass_subtitles(
        tl,
        graph,
        theme_pack=cutaway_pack,
        beats=[
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1000,
                "scene_props": {"callout_title": "{}\\", "badge": "35,000 PSI"},
            }
        ],
    )
    assert "Style: Callout," not in ghost_ass
    assert "Style: Badge," in ghost_ass
    badge_only_style = next(
        line for line in ghost_ass.splitlines() if line.startswith("Style: Badge,")
    ).split(",")
    assert int(badge_only_style[21]) == 380  # triple_safe top margin, unshifted

    # Minor 2: Non-finite timestamps (nan/inf) do not crash; overlapping Layer 2 events clamp
    overlap_ass = build_ass_subtitles(
        tl,
        graph,
        theme_pack=cutaway_pack,
        beats=[
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1500,
                "scene_props": {"callout_title": "اول", "badge": "10 PSI"},
            },
            {
                "id": "b2",
                "start_ms": 1000,
                "end_ms": 2000,
                "scene_props": {"callout_title": "دوم", "badge": "20 PSI"},
            },
            {
                "id": "b3",
                "start_ms": float("nan"),
                "end_ms": float("inf"),
                "duration_ms": float("nan"),
                "scene_props": {"callout_title": "سوم"},
            },
        ],
    )
    ov_callouts = [line for line in overlap_ass.splitlines() if ",Callout,," in line]
    ov_badges = [line for line in overlap_ass.splitlines() if ",Badge,," in line]
    assert len(ov_callouts) == 3 and len(ov_badges) == 2
    assert _parse_ass_ms(ov_callouts[0].split(",", 9)[2]) <= _parse_ass_ms(
        ov_callouts[1].split(",", 9)[1]
    )
    assert _parse_ass_ms(ov_badges[0].split(",", 9)[2]) <= _parse_ass_ms(
        ov_badges[1].split(",", 9)[1]
    )

    # With callout_title & badge, emit Style: Callout + Style: Badge + Layer 2 Dialogues
    rich_ass = build_ass_subtitles(tl, graph, theme_pack=cutaway_pack, beats=beats)
    assert "Style: Callout," in rich_ass
    assert "Style: Badge," in rich_ass
    cap_lines = [line for line in rich_ass.splitlines() if line.startswith("Dialogue: 1,")]
    callout_lines = [line for line in rich_ass.splitlines() if ",Callout,," in line]
    badge_lines = [line for line in rich_ass.splitlines() if ",Badge,," in line]
    assert len(cap_lines) == 2  # Caption count unchanged!
    assert len(callout_lines) == 2
    assert len(badge_lines) == 1
    assert "فشارِ گازِ داغ" in callout_lines[0]
    assert "0:00:00.00,0:00:01.00" in callout_lines[0]
    assert "35,000 PSI" in badge_lines[0]
    assert "0:00:00.00,0:00:01.00" in badge_lines[0]

    # Wire through execute_video_plate_render on ass_only path
    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "plates" / "b1.mp4").write_bytes(b"MP4DATA")
    out_mp4 = tmp_path / "render" / "out.mp4"

    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        dest = Path(cmd[-1])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"FAKE_MP4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cdp_ffmpeg.subprocess, "run", _fake_run)
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    bundle = {
        "canvas": {"width": 1080, "height": 1920, "fps": 30, "total_duration_ms": 1000},
        "theme_pack": cutaway_pack,
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/b1.mp4",
                    "hud_mode": "ass_only",
                    "callout_title": "عنوان تست",
                    "badge": "<1 ms",
                },
            }
        ],
        "word_timeline": {
            "words": [{"word": "سلام", "start_ms": 0, "end_ms": 1000, "beat_id": "b1"}]
        },
    }
    res = backend.execute_video_plate_render(bundle, out_mp4, assets_root=assets)
    assert res["hud_mode"] == "ass_only"
    assert res["ass_path"] is not None
    written_ass = Path(res["ass_path"]).read_text(encoding="utf-8")
    assert "Style: Callout," in written_ass
    assert "Style: Badge," in written_ass
    assert "عنوان تست" in written_ass
    assert "<1 ms" in written_ass

    # Minor 1: control-only callout_title with no words -> ass_path is None
    bundle_ghost = {
        "canvas": {"width": 1080, "height": 1920, "fps": 30, "total_duration_ms": 1000},
        "theme_pack": cutaway_pack,
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/b1.mp4",
                    "hud_mode": "ass_only",
                    "callout_title": "{}\\",
                },
            }
        ],
    }
    res_ghost = backend.execute_video_plate_render(
        bundle_ghost, tmp_path / "render" / "ghost.mp4", assets_root=assets
    )
    assert res_ghost["ass_path"] is None


# ---------------------------------------------------------------------------
# 3. Cached static RGBA PNG bottom gradient scrim + overlay=0:H-h
# ---------------------------------------------------------------------------
def test_bottom_gradient_scrim_png_caching_and_overlay_wiring(tmp_path: Path) -> None:
    from persiancraft.providers.render.cdp_ffmpeg import (
        build_video_plate_ffmpeg_args,
        ensure_bottom_gradient_scrim_png,
    )

    cache_dir = tmp_path / "scrim_cache"
    scrim1 = ensure_bottom_gradient_scrim_png(1080, 1920, cache_dir)
    assert scrim1.is_file() and scrim1.stat().st_size > 100
    data = scrim1.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    # Verify IHDR width=1080, 8-bit RGBA (color_type=6)
    w, h, bit_depth, color_type = struct.unpack(">IIBB", data[16:26])
    assert w == 1080 and 100 <= h < 1920
    assert bit_depth == 8 and color_type == 6

    # Verify top row alpha is transparent (0) and bottom row alpha is darkened (> 100)
    pos = 8
    idat = bytearray()
    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        if ctype == b"IDAT":
            idat.extend(data[pos + 8 : pos + 8 + length])
        pos += 12 + length
    raw = zlib.decompress(bytes(idat))
    stride = w * 4 + 1
    top_alpha = raw[4]
    bottom_alpha = raw[(h - 1) * stride + 4]
    assert top_alpha == 0
    assert bottom_alpha >= 100

    # Cached on second call (same path, mtime unchanged)
    mtime1 = scrim1.stat().st_mtime_ns
    scrim2 = ensure_bottom_gradient_scrim_png(1080, 1920, cache_dir)
    assert scrim2 == scrim1
    assert scrim2.stat().st_mtime_ns == mtime1

    # Wiring in build_video_plate_ffmpeg_args: overlay=0:H-h:format=auto:shortest=1, NEVER geq
    plate = tmp_path / "plate.mp4"
    out_mp4 = tmp_path / "out.mp4"
    args_no_scrim = build_video_plate_ffmpeg_args(
        [{"path": plate, "duration_ms": 1000, "loop": True}],
        out_mp4,
        width=1080,
        height=1920,
        fps=30,
    )
    assert "overlay=0:H-h" not in " ".join(args_no_scrim)

    args_scrim = build_video_plate_ffmpeg_args(
        [{"path": plate, "duration_ms": 1000, "loop": True}],
        out_mp4,
        width=1080,
        height=1920,
        fps=30,
        bottom_scrim_path=scrim1,
    )
    fc = args_scrim[args_scrim.index("-filter_complex") + 1]
    assert "overlay=0:H-h:format=auto:shortest=1" in fc
    assert "geq" not in fc
    assert str(scrim1) in args_scrim
    # Blocker 1: Scrim & HUD PNG inputs pin image2 + -pattern_type none + -framerate 1 -loop 1
    # without -t so 25fps default never truncates trailing frames on 30fps/60fps plates.
    scrim_i = args_scrim.index(str(scrim1))
    scrim_prefix = args_scrim[scrim_i - 10 : scrim_i]
    assert scrim_prefix == [
        "-f",
        "image2",
        "-pattern_type",
        "none",
        "-framerate",
        "1",
        "-loop",
        "1",
        "-i",
    ] or (
        "-f" in args_scrim[scrim_i - 12 : scrim_i]
        and "image2" in args_scrim[scrim_i - 12 : scrim_i]
        and "-pattern_type" in args_scrim[scrim_i - 12 : scrim_i]
        and "-framerate" in args_scrim[scrim_i - 12 : scrim_i]
        and "-t" not in args_scrim[scrim_i - 12 : scrim_i]
    )

    hud_png = tmp_path / "hud.png"
    args_hud = build_video_plate_ffmpeg_args(
        [{"path": plate, "duration_ms": 1000, "loop": True}],
        out_mp4,
        width=1080,
        height=1920,
        fps=30,
        hud_overlays=[{"path": hud_png, "start_ms": 0, "end_ms": 1000}],
    )
    hud_i = args_hud.index(str(hud_png))
    assert args_hud[hud_i - 9 : hud_i] == [
        "-f",
        "image2",
        "-pattern_type",
        "none",
        "-framerate",
        "1",
        "-loop",
        "1",
        "-i",
    ]
    assert "-t" not in args_hud[hud_i - 14 : hud_i]

    # enable_bottom_scrim=True auto-generates cached scrim PNG
    args_auto = build_video_plate_ffmpeg_args(
        [{"path": plate, "duration_ms": 1000, "loop": True}],
        out_mp4,
        width=540,
        height=960,
        fps=30,
        enable_bottom_scrim=True,
        scrim_cache_dir=cache_dir,
    )
    fc_auto = args_auto[args_auto.index("-filter_complex") + 1]
    assert "overlay=0:H-h:format=auto:shortest=1" in fc_auto

    # Live FFmpeg end-to-end check with real video plate + bottom scrim + bold_outline ASS
    if FFMPEG_BIN is not None:
        from persiancraft.core.settings import Settings
        from persiancraft.core.themes import load_theme_pack
        from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend

        assets_dir = tmp_path / "scrim_assets"
        (assets_dir / "plates").mkdir(parents=True)
        real_plate = assets_dir / "plates" / "p1.mp4"
        subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=#335577:s=540x960:r=30:d=1.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(real_plate),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        scrim_out_mp4 = tmp_path / "scrim_render" / "bold_scrim.mp4"
        backend = Chrome158CdpFfmpegBackend(
            Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets_dir)
        )
        res = backend.execute_video_plate_render(
            {
                "canvas": {"width": 540, "height": 960, "fps": 30, "total_duration_ms": 1000},
                "theme_pack": load_theme_pack("cutaway_studio", CONFIG_DIR),
                "beats": [
                    {
                        "id": "b1",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "visual_mode": "video_plate",
                        "scene_props": {
                            "video_plate_url": "plates/p1.mp4",
                            "hud_mode": "ass_only",
                            "callout_title": "آزمون اسکریم",
                        },
                    }
                ],
                "word_timeline": {
                    "words": [{"word": "سلام", "start_ms": 0, "end_ms": 900, "beat_id": "b1"}]
                },
            },
            scrim_out_mp4,
            assets_root=assets_dir,
            preset="ultrafast",
        )
        assert Path(res["output_mp4"]).is_file() and res["bytes"] > 1000
        cached_scrims = list((scrim_out_mp4.parent / ".scrim_cache").glob("bottom_scrim_*.png"))
        assert len(cached_scrims) == 1
        # Blocker 1 regression: 1.0s @ 30fps with scrim MUST emit exact 30 frames (0 truncated!)
        if FFPROBE_BIN is not None:
            from persiancraft.providers.render.plate_mux import _count_staged_video_frames

            assert _count_staged_video_frames(scrim_out_mp4, ffprobe_bin=FFPROBE_BIN) == 30

            # Also verify hud_overlays PNG preserves exact 30 frames at 30fps
            (assets_dir / "hud").mkdir(parents=True, exist_ok=True)
            hud_overlay_png = assets_dir / "hud" / "ov.png"
            hud_overlay_png.write_bytes(cached_scrims[0].read_bytes())
            hud_out_mp4 = tmp_path / "scrim_render" / "hud_exact30.mp4"
            backend.execute_video_plate_render(
                {
                    "canvas": {"width": 540, "height": 960, "fps": 30, "total_duration_ms": 1000},
                    "beats": [
                        {
                            "id": "b1",
                            "start_ms": 0,
                            "end_ms": 1000,
                            "visual_mode": "video_plate",
                            "scene_props": {
                                "video_plate_url": "plates/p1.mp4",
                                "hud_png_ref": "hud/ov.png",
                                "hud_mode": "pictex_png",
                            },
                        }
                    ],
                },
                hud_out_mp4,
                assets_root=assets_dir,
                preset="ultrafast",
            )
            assert _count_staged_video_frames(hud_out_mp4, ffprobe_bin=FFPROBE_BIN) == 30


# ---------------------------------------------------------------------------
# 4. Hardened FFmpeg / ffprobe boundaries & plate_mux.py invariants
# ---------------------------------------------------------------------------
def test_plate_mux_stdlib_hardened_args_magic_sniff_and_mux_frame_check(tmp_path: Path) -> None:
    from persiancraft.providers.render import cdp_ffmpeg, plate_mux
    from persiancraft.providers.render.plate_mux import (
        HARDENED_FFMPEG_GLOBAL_ARGS,
        build_plate_mux_ffmpeg_args,
        build_video_plate_normalize_ffmpeg_args,
        detect_video_container,
        hardened_video_input_args,
        mux_frames_to_mp4,
        probe_video_plate,
        safe_ffprobe_args,
    )

    # 1. Pure stdlib-only check under python -S (Blender bundled Python loader) + zero httpcore
    plate_mux_file = REPO_ROOT / "persiancraft" / "providers" / "render" / "plate_mux.py"
    probe_code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('_pm_stdlib', {str(plate_mux_file)!r}); "
        "assert spec and spec.loader; "
        "pm = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(pm); "
        "assert 'httpcore' not in sys.modules; "
        "assert pm.HARDENED_FFMPEG_GLOBAL_ARGS == ('-max_alloc', '67108864'); "
        "assert callable(pm.hardened_video_input_args) and callable(pm.probe_video_plate); "
        "print('STDLIB_OK')"
    )
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-S", "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "STDLIB_OK" in proc.stdout
    assert "httpcore" not in plate_mux_file.read_text(encoding="utf-8")

    assert HARDENED_FFMPEG_GLOBAL_ARGS == ("-max_alloc", "67108864")

    # 2. Magic-byte detection overrides spoofed extension / container_hint
    fake_mp4_compat = tmp_path / "compat.bin"
    # ftyp box with major brand 'XXXX' and compatible brand 'mp42'
    fake_mp4_compat.write_bytes(struct.pack(">I", 24) + b"ftypXXXX\x00\x00\x00\x00mp42isom")
    assert detect_video_container(fake_mp4_compat) == "mp4"

    spoofed_webm = tmp_path / "actually_webm.mp4"
    spoofed_webm.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x86\x81\x01\x42\x82\x84webm" + b"\x00" * 32)
    assert detect_video_container(spoofed_webm, container_hint="mp4") == "webm"
    webm_in_args = hardened_video_input_args(spoofed_webm, container_hint="mp4")
    assert webm_in_args == [
        "-protocol_whitelist",
        "file,pipe",
        "-probesize",
        "2000000",
        "-analyzeduration",
        "2000000",
        "-f",
        "matroska,webm",
    ]
    assert "-enable_drefs" not in webm_in_args

    mkv_file = tmp_path / "clip.mkv"
    mkv_file.write_bytes(b"\x1a\x45\xdf\xa3\x9f\x42\x82\x88matroska" + b"\x00" * 32)
    assert detect_video_container(mkv_file) == "matroska"
    mkv_in_args = hardened_video_input_args(mkv_file)
    assert "-f" in mkv_in_args and "matroska,webm" in mkv_in_args
    assert "-enable_drefs" not in mkv_in_args

    # Unknown bytes fall back to container_hint; missing file falls back to container_hint
    unknown_file = tmp_path / "unknown.bin"
    unknown_file.write_bytes(b"NOT_A_VIDEO_HEADER")
    assert detect_video_container(unknown_file) is None
    assert detect_video_container(tmp_path / "missing.mp4", container_hint="mp4") == "mp4"
    mp4_in_args = hardened_video_input_args(tmp_path / "missing.mp4", container_hint="mp4")
    assert mp4_in_args == [
        "-protocol_whitelist",
        "file,pipe",
        "-probesize",
        "2000000",
        "-analyzeduration",
        "2000000",
        "-f",
        "mov,mp4,m4a,3gp,3g2,mj2",
        "-enable_drefs",
        "0",
    ]

    # 3. -max_alloc 67108864 present globally before -i in plate_mux & cdp_ffmpeg commands
    mux_args = build_plate_mux_ffmpeg_args(
        tmp_path / "f_%05d.png", tmp_path / "out.mp4", fps=30, width=540, height=960
    )
    assert mux_args.index("-max_alloc") < mux_args.index("-i")
    assert mux_args[mux_args.index("-max_alloc") + 1] == "67108864"

    norm_args = build_video_plate_normalize_ffmpeg_args(
        fake_mp4_compat, tmp_path / "norm.mp4", fps=30, width=540, height=960
    )
    assert norm_args.index("-max_alloc") < norm_args.index("-i")
    assert "-probesize" in norm_args and "-analyzeduration" in norm_args
    assert "-f" in norm_args and "mov,mp4,m4a,3gp,3g2,mj2" in norm_args
    assert "-enable_drefs" in norm_args

    probe_cmd = safe_ffprobe_args(fake_mp4_compat)
    assert "-max_alloc" in probe_cmd and "67108864" in probe_cmd
    assert "-probesize" in probe_cmd and "-analyzeduration" in probe_cmd
    assert "-f" in probe_cmd and "mov,mp4,m4a,3gp,3g2,mj2" in probe_cmd
    assert "-enable_drefs" in probe_cmd

    vp_args = cdp_ffmpeg.build_video_plate_ffmpeg_args(
        [{"path": fake_mp4_compat, "duration_ms": 1000, "loop": True}],
        tmp_path / "vp.mp4",
        width=540,
        height=960,
        fps=30,
    )
    assert vp_args.index("-max_alloc") < vp_args.index("-i")
    assert "-probesize" in vp_args and "-analyzeduration" in vp_args
    assert "-enable_drefs" in vp_args

    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend()
    graph = _make_9x16_graph()
    cdp_args = backend.build_ffmpeg_args(graph, tmp_path / "a.wav", tmp_path / "c.mp4")
    assert cdp_args.index("-max_alloc") < cdp_args.index("-i")
    splice_args = backend.build_hook_ab_splice_args(
        tmp_path / "h.mp4", tmp_path / "b.mp4", tmp_path / "ab.mp4"
    )
    assert splice_args.index("-max_alloc") < splice_args.index("-i")

    # 4. Real FFmpeg: mux_frames_to_mp4 enforces expected_n_frames loudly & probe_video_plate works
    if FFMPEG_BIN and FFPROBE_BIN:
        frames_dir = tmp_path / "seq"
        frames_dir.mkdir()
        subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=#336699:s=160x240:r=30:d=0.14",
                "-frames:v",
                "4",
                str(frames_dir / "frame_%05d.png"),
            ],
            check=True,
            capture_output=True,
            timeout=20,
        )
        # Asking for 12 frames when only 4 exist MUST fail loudly and leave no output MP4
        short_out = tmp_path / "short_fail.mp4"
        with pytest.raises(ValueError, match="shorter than requested"):
            mux_frames_to_mp4(
                frames_dir / "frame_%05d.png",
                short_out,
                fps=30,
                width=160,
                height=240,
                n_frames=12,
                ffmpeg_bin=FFMPEG_BIN,
                ffprobe_bin=FFPROBE_BIN,
            )
        assert not short_out.exists()

        # Matching frame count succeeds and probes cleanly via probe_video_plate
        ok_out = tmp_path / "ok_4.mp4"
        mux_frames_to_mp4(
            frames_dir / "frame_%05d.png",
            ok_out,
            fps=30,
            width=160,
            height=240,
            n_frames=4,
            ffmpeg_bin=FFMPEG_BIN,
            ffprobe_bin=FFPROBE_BIN,
        )
        assert ok_out.is_file() and ok_out.stat().st_size > 0
        probed = probe_video_plate(ok_out, ffprobe_bin=FFPROBE_BIN)
        assert probed["streams"][0]["width"] == 160
        assert probed["streams"][0]["height"] == 240
        assert cdp_ffmpeg._probe_media_duration_ms(ok_out, ffprobe_bin=FFPROBE_BIN) is not None

    # 5. Additional plate_mux error/edge branches for branch coverage
    assert plate_mux._parse_ffmpeg_encoded_frames("no frames here") is None
    assert plate_mux._parse_ffmpeg_encoded_frames("frame= 12 fps=30\nframe= 24 fps=30") == 24
    with pytest.raises(ValueError, match="Invalid manifest asset_path"):
        plate_mux.resolve_safe_asset_path("", base_dir=tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        plate_mux.resolve_safe_asset_path("/etc/passwd", base_dir=tmp_path)
    with pytest.raises(ValueError, match="fps must be > 0"):
        build_video_plate_normalize_ffmpeg_args(
            tmp_path / "a.mp4", tmp_path / "b.mp4", fps=0, width=160, height=240
        )


def test_plate_mux_probe_and_atomic_error_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.render import plate_mux

    # _count_staged_video_frames missing binary / non-zero rc / bad json / missing streams
    monkeypatch.setattr(plate_mux.shutil, "which", lambda _n: None)
    assert plate_mux._count_staged_video_frames(tmp_path / "x.mp4") is None
    with pytest.raises(RuntimeError, match="ffprobe"):
        plate_mux.probe_video_plate(tmp_path / "x.mp4")
    with pytest.raises(RuntimeError, match="FFmpeg binary is required"):
        plate_mux._run_ffmpeg_atomic(["ffmpeg", "-y", "out.mp4"], tmp_path / "out.mp4")

    monkeypatch.setattr(plate_mux.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(
        plate_mux.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 1, stdout="", stderr="boom"),
    )
    assert plate_mux._count_staged_video_frames(tmp_path / "x.mp4") is None
    with pytest.raises(RuntimeError, match="ffprobe failed"):
        plate_mux.probe_video_plate(tmp_path / "x.mp4")
    with pytest.raises(RuntimeError, match="FFmpeg failed"):
        plate_mux._run_ffmpeg_atomic(
            ["ffmpeg", "-y", "out.mp4"], tmp_path / "out.mp4", ffmpeg_bin="/usr/bin/ffmpeg"
        )

    monkeypatch.setattr(
        plate_mux.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="{bad-json", stderr=""),
    )
    assert plate_mux._count_staged_video_frames(tmp_path / "x.mp4") is None
    with pytest.raises(RuntimeError, match="Invalid ffprobe JSON"):
        plate_mux.probe_video_plate(tmp_path / "x.mp4")

    monkeypatch.setattr(
        plate_mux.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout='{"streams":[]}', stderr=""),
    )
    assert plate_mux._count_staged_video_frames(tmp_path / "x.mp4") is None

    def _raise_os(*_a: Any, **_kw: Any) -> Any:
        raise OSError("missing")

    monkeypatch.setattr(plate_mux.subprocess, "run", _raise_os)
    assert plate_mux._count_staged_video_frames(tmp_path / "x.mp4") is None

    # _run_ffmpeg_atomic unable to verify frame count fails loudly
    monkeypatch.setattr(
        plate_mux.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="", stderr=""),
    )
    monkeypatch.setattr(plate_mux, "_count_staged_video_frames", lambda *_a, **_kw: None)
    with pytest.raises(RuntimeError, match="Unable to verify frame count"):
        plate_mux._run_ffmpeg_atomic(
            ["ffmpeg", "-y", "out.mp4"],
            tmp_path / "out.mp4",
            ffmpeg_bin="/usr/bin/ffmpeg",
            expected_n_frames=10,
        )

    # _run_ffmpeg_atomic fallback to FFmpeg stderr frame count works when ffprobe returns None
    def _fake_ff_ok(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        Path(cmd[-1]).write_bytes(b"MP4")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="frame=   10 fps=30")

    monkeypatch.setattr(plate_mux.subprocess, "run", _fake_ff_ok)
    res = plate_mux._run_ffmpeg_atomic(
        ["ffmpeg", "-y", "out.mp4"],
        tmp_path / "out_stderr_ok.mp4",
        ffmpeg_bin="/usr/bin/ffmpeg",
        expected_n_frames=10,
    )
    assert res.is_file()


# ---------------------------------------------------------------------------
# 5. Open PR #30 / #35 CodeRabbit items
# ---------------------------------------------------------------------------
def test_beat_midpoint_interval_alignment_python_node_registry() -> None:
    from persiancraft.providers.render.cdp_ffmpeg import compute_beat_midpoint_timestamps

    # Case 1: target_duration_ms=None must NOT swallow duration_ms=2000
    beats_none_target = [
        {"id": "b1", "target_duration_ms": None, "duration_ms": 2000},
        {"id": "b2", "target_duration_ms": None, "duration_ms": 4000},
    ]
    stamps_1 = compute_beat_midpoint_timestamps(
        beats_none_target, 2, total_duration_ms=None, fps=30
    )
    assert stamps_1 == [1000, 4000]

    # Case 2: duration_ms wins over stale target_duration_ms (matches registry.mjs:normalizeBeats)
    beats_conflict = [
        {"id": "b1", "target_duration_ms": 3000, "duration_ms": 1000},
        {"id": "b2", "target_duration_ms": 1000, "duration_ms": 3000},
    ]
    stamps_2 = compute_beat_midpoint_timestamps(beats_conflict, 2, total_duration_ms=4000, fps=30)
    assert stamps_2 == [500, 2500]

    # Case 3: beats with only target_duration_ms (no start_ms/end_ms/duration_ms) match registry.mjs
    beats_only_target = [
        {"id": "b1", "target_duration_ms": 1000},
        {"id": "b2", "target_duration_ms": 3000},
    ]
    stamps_3 = compute_beat_midpoint_timestamps(
        beats_only_target, 2, total_duration_ms=4000, fps=30
    )
    assert stamps_3 == [1000, 3000]

    if NODE_BIN is not None:
        js = f"""
import assert from "node:assert/strict";
import {{ computeContactSheetTimestamps }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
import {{ resolveActiveBeat }} from {json.dumps(REGISTRY_MJS.as_uri())};

const bNone = {json.dumps(beats_none_target)};
const bConflict = {json.dumps(beats_conflict)};
const bOnlyTarget = {json.dumps(beats_only_target)};

assert.deepEqual(computeContactSheetTimestamps(null, 2, 30, bNone), {json.dumps(stamps_1)});
assert.deepEqual(computeContactSheetTimestamps(4000, 2, 30, bConflict), {json.dumps(stamps_2)});
assert.deepEqual(computeContactSheetTimestamps(4000, 2, 30, bOnlyTarget), {json.dumps(stamps_3)});

// Cross-check directly against registry.mjs resolveActiveBeat (uses normalizeBeats)
const pairs = [
  [bConflict, {json.dumps(stamps_2)}],
  [bOnlyTarget, {json.dumps(stamps_3)}],
];
for (const [beats, expected] of pairs) {{
  expected.forEach((ts, idx) => {{
    const resolved = resolveActiveBeat(beats, ts, 4000);
    assert.equal(resolved.beat.id, beats[idx].id);
    assert.ok(Math.abs(resolved.progress - 0.5) < 0.02, `got ${{resolved.progress}}`);
  }});
}}
"""
        proc = subprocess.run(  # noqa: S603
            [NODE_BIN, "--input-type=module", "-e", js],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr


def test_execute_preview_frames_guards_stdout_timestamps_on_contact_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.providers.render import cdp_ffmpeg

    bundle_payload = {
        "canvas": {"width": 1080, "height": 1920, "fps": 30, "total_duration_ms": 4000},
        "beats": [
            {"id": "b1", "start_ms": 0, "end_ms": 2000},
            {"id": "b2", "start_ms": 2000, "end_ms": 4000},
        ],
    }
    out_img = tmp_path / "sheet.jpg"

    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda _n: "/usr/bin/node")
    monkeypatch.setattr(
        cdp_ffmpeg, "resolve_chrome_binary", lambda _b=None: Path("/usr/bin/chromium")
    )
    fake_script = tmp_path / "cdp_pipe.mjs"
    fake_script.write_text("// stub", encoding="utf-8")
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend()
    monkeypatch.setattr(backend, "_resolve_cdp_pipe_script", lambda: fake_script)
    monkeypatch.setattr(cdp_ffmpeg, "_build_chrome_subprocess_env", lambda _c: {})

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        out_path = Path(cmd[cmd.index("--output") + 1])
        out_path.write_bytes(b"fakejpeg")
        if "--preview-frames" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({"mode": "preview_frames", "timestamps_ms": [111, 222]}) + "\n",
                stderr="",
            )
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps(
                {"mode": "contact_sheet", "timestamps_ms": [500, 1500, 2500, 3500]}
            )
            + "\n",
            stderr="",
        )

    monkeypatch.setattr(cdp_ffmpeg, "_run_cdp_subprocess", _fake_run)
    res = backend.execute_preview_frames(
        bundle_payload,
        out_img,
        preview_frames=[111, 222],
        contact_sheet="2x2",
    )
    assert res["preview_frames"] == [111, 222]
    assert res["contact_sheet_timestamps_ms"] == [500, 1500, 2500, 3500]


def test_sponsor_banner_classified_as_required_paid_disclosure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.domain import OverlayLayerType
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "plates" / "b1.mp4").write_bytes(b"MP4DATA")
    beats = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 1500,
            "visual_mode": "video_plate",
            "scene_props": {"video_plate_url": "plates/b1.mp4"},
        }
    ]
    sponsor_layer = {
        "id": "promo_top_card",
        "layer_type": OverlayLayerType.SPONSOR_BANNER.value,
        "enabled": True,
    }

    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as exc_local:
            cdp_ffmpeg.validate_video_plate_beats(
                beats,
                assets_root=assets,
                composition_layers=[sponsor_layer],
                require_local_hud_runtime=True,
            )
        assert exc_local.value.code == "video_plate_invalid"

    # Explicit ass_only / pictex_png with require_local_hud_runtime=False reject sponsor_banner
    for bad_mode in ("ass_only", "pictex_png"):
        beats_bad = json.loads(json.dumps(beats))
        beats_bad[0]["scene_props"]["hud_mode"] = bad_mode
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as exc_split:
            cdp_ffmpeg.validate_video_plate_beats(
                beats_bad,
                assets_root=assets,
                composition_layers=[sponsor_layer],
                require_local_hud_runtime=False,
            )
        assert exc_split.value.code == "video_plate_invalid"

    # Blocker 4: require_local_hud_runtime=False + sponsor_banner + hud_png_ref + auto ->
    # MUST upgrade to cdp_transparent (never silently downgrade to pictex_png!)
    (assets / "hud").mkdir(parents=True, exist_ok=True)
    (assets / "hud" / "badge.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    beats_with_png = json.loads(json.dumps(beats))
    beats_with_png[0]["scene_props"]["hud_png_ref"] = "hud/badge.png"
    _s2, _o2, mode_split_auto = cdp_ffmpeg.validate_video_plate_beats(
        beats_with_png,
        assets_root=assets,
        composition_layers=[sponsor_layer],
        require_local_hud_runtime=False,
    )
    assert mode_split_auto == "cdp_transparent"

    # Minor 4: validate_video_plate_beats handles target_duration_ms=None and honors duration_ms
    segs_dur, _, _ = cdp_ffmpeg.validate_video_plate_beats(
        [
            {
                "id": "b1",
                "duration_ms": 1200,
                "target_duration_ms": None,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/b1.mp4"},
            },
            {
                "id": "b2",
                "target_duration_ms": None,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/b1.mp4"},
            },
        ],
        assets_root=assets,
        require_local_hud_runtime=False,
    )
    assert [s["duration_ms"] for s in segs_dur] == [1200, 2500]

    # With Chrome available, auto upgrades cleanly to cdp_transparent
    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: Path("/usr/bin/true"))
        _segs, _ovs, mode = cdp_ffmpeg.validate_video_plate_beats(
            beats,
            assets_root=assets,
            composition_layers=[sponsor_layer],
            require_local_hud_runtime=True,
        )
        assert mode == "cdp_transparent"


@pytest.mark.skipif(
    NODE_BIN is None or FFMPEG_BIN is None or FFPROBE_BIN is None,
    reason="node, ffmpeg, and ffprobe required",
)
def test_cdp_pipe_validates_bundle_before_video_plate_and_supports_contact_sheet(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.render import cdp_ffmpeg

    assert NODE_BIN is not None and FFMPEG_BIN is not None
    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    plate_mp4 = assets / "plates" / "b1.mp4"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=360x640:rate=30:duration=2.0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(plate_mp4),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )

    # 1. Malformed video_plate bundle MUST fail validateBundle() BEFORE spawning Python
    bad_bundle_path = tmp_path / "bad_video_plate.json"
    bad_bundle_path.write_text(
        json.dumps(
            {
                "render_backend": "video_plate",
                "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 0},
                "audio_path": "../escape.wav",
                "beats": [],
            }
        ),
        encoding="utf-8",
    )
    proc_bad = subprocess.run(  # noqa: S603
        [
            NODE_BIN,
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bad_bundle_path),
            "--output",
            str(tmp_path / "bad_out.mp4"),
            "--assets-root",
            str(assets),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PERSIANCRAFT_PYTHON": "/nonexistent/python"},
        timeout=20,
    )
    assert proc_bad.returncode != 0
    assert "Invalid total_duration_ms" in proc_bad.stderr
    assert "nonexistent" not in proc_bad.stderr

    # 2. _main_cli rejects unsafe audio_path in bundle JSON
    unsafe_audio_bundle = tmp_path / "unsafe_audio.json"
    unsafe_audio_bundle.write_text(
        json.dumps(
            {
                "render_backend": "video_plate",
                "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 1000},
                "audio_path": "file:///etc/passwd",
                "beats": [
                    {
                        "id": "b1",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "visual_mode": "video_plate",
                        "scene_props": {"video_plate_url": "plates/b1.mp4", "hud_mode": "ass_only"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(cdp_ffmpeg.VideoPlateRenderError):
        cdp_ffmpeg._main_cli(
            [
                "--bundle",
                str(unsafe_audio_bundle),
                "--output",
                str(tmp_path / "unsafe_out.mp4"),
                "--assets-root",
                str(assets),
            ]
        )

    # 3. Valid video_plate bundle delegated via cdp_pipe.mjs --contact-sheet 2x1 produces real sheet
    good_bundle_path = tmp_path / "good_video_plate.json"
    good_bundle_path.write_text(
        json.dumps(
            {
                "render_backend": "video_plate",
                "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
                "beats": [
                    {
                        "id": "b1",
                        "start_ms": 0,
                        "end_ms": 1000,
                        "visual_mode": "video_plate",
                        "scene_props": {
                            "video_plate_url": "plates/b1.mp4",
                            "hud_mode": "ass_only",
                            "callout_title": "بیت اول",
                        },
                    },
                    {
                        "id": "b2",
                        "start_ms": 1000,
                        "end_ms": 2000,
                        "visual_mode": "video_plate",
                        "scene_props": {
                            "video_plate_url": "plates/b1.mp4",
                            "hud_mode": "ass_only",
                            "callout_title": "بیت دوم",
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    sheet_path = tmp_path / "vp_sheet.jpg"
    proc_sheet = subprocess.run(  # noqa: S603
        [
            NODE_BIN,
            str(CDP_PIPE_MJS),
            "--bundle",
            str(good_bundle_path),
            "--output",
            str(sheet_path),
            "--assets-root",
            str(assets),
            "--contact-sheet",
            "2x1",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "PERSIANCRAFT_PYTHON": sys.executable,
            "PYTHONPATH": str(REPO_ROOT),
        },
        timeout=60,
    )
    assert proc_sheet.returncode == 0, f"stderr={proc_sheet.stderr}\nstdout={proc_sheet.stdout}"
    assert sheet_path.is_file() and sheet_path.stat().st_size > 1000
    payload = json.loads(proc_sheet.stdout.strip().splitlines()[-1])
    assert payload["mode"] == "contact_sheet"
    assert payload["timestamps_ms"] == [500, 1500]
    assert payload["cols"] == 2 and payload["rows"] == 1
    assert re.search(r"vp_sheet\.jpg$", payload["output_path"])

    # Blocker 3 + Minors 5 & 6: Contact sheet never mutates read-only caller bundle_path,
    # returns None when bundle_path=None, prioritizes composition_graph over canvas, and
    # validates --audio URL schemes / --frame-format.
    from persiancraft.core.settings import Settings

    ro_dir = tmp_path / "ro_bundle_dir"
    ro_dir.mkdir()
    ro_bundle = ro_dir / "immutable_bundle.json"
    ro_payload = {
        "render_backend": "video_plate",
        "composition_graph": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
        "canvas": {"width": 1080, "height": 1920, "fps": 60, "total_duration_ms": 99999},
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/b1.mp4", "hud_mode": "ass_only"},
            },
            {
                "id": "b2",
                "start_ms": 1000,
                "end_ms": 2000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/b1.mp4", "hud_mode": "ass_only"},
            },
        ],
    }
    ro_text = json.dumps(ro_payload)
    ro_bundle.write_text(ro_text, encoding="utf-8")
    ro_mtime = ro_bundle.stat().st_mtime_ns
    ro_bundle.chmod(0o444)
    ro_dir.chmod(0o555)
    try:
        backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
            Settings(env="test", data_dir=tmp_path / "data_ro", assets_dir=assets)
        )
        res_ro = backend.execute_video_plate_contact_sheet(
            ro_payload,
            tmp_path / "ro_sheet.png",
            contact_sheet="2x1",
            bundle_path=ro_bundle,
            assets_root=assets,
            frame_format="png",
        )
        assert res_ro["bundle_path"] == str(ro_bundle.resolve())
        assert res_ro["frame_format"] == "png"
        assert res_ro["timestamps_ms"] == [500, 1500]
        assert ro_bundle.read_text(encoding="utf-8") == ro_text
        assert ro_bundle.stat().st_mtime_ns == ro_mtime

        res_none = backend.execute_video_plate_contact_sheet(
            ro_payload,
            tmp_path / "none_sheet.jpg",
            contact_sheet="2x1",
            bundle_path=None,
            assets_root=assets,
        )
        assert res_none["bundle_path"] is None
    finally:
        ro_dir.chmod(0o755)
        ro_bundle.chmod(0o644)

    # Minor 6: --audio http://... is NOT mangled by Path() and fails with URI scheme error;
    # --frame-format webp fails validation cleanly
    with pytest.raises(cdp_ffmpeg.VideoPlateRenderError, match="URI scheme"):
        cdp_ffmpeg._main_cli(
            [
                "--bundle",
                str(good_bundle_path),
                "--output",
                str(tmp_path / "http_audio.mp4"),
                "--audio",
                "http://127.0.0.1/evil.mp3",
                "--assets-root",
                str(assets),
            ]
        )
    with pytest.raises(ValueError, match="frame_format"):
        cdp_ffmpeg._main_cli(
            [
                "--bundle",
                str(good_bundle_path),
                "--output",
                str(tmp_path / "bad_fmt.jpg"),
                "--contact-sheet",
                "2x1",
                "--frame-format",
                "webp",
            ]
        )


def test_spoofed_ffconcat_plates_and_mp4_audio_fail_closed(tmp_path: Path) -> None:
    """Blocker 2: Spoofed ffconcat .mp4/.png fail closed; MP4 audio pins -enable_drefs 0."""
    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg, plate_mux

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    evil_mp4 = assets / "plates" / "evil.mp4"
    evil_png = assets / "plates" / "evil.png"
    ffconcat_payload = b"ffconcat version 1.0\nfile /etc/hostname\n"
    evil_mp4.write_bytes(ffconcat_payload)
    evil_png.write_bytes(ffconcat_payload)

    # Demuxer pinning on spoofed ffconcat files
    mp4_in = plate_mux.hardened_video_input_args(evil_mp4)
    assert "-f" in mp4_in and "mov,mp4,m4a,3gp,3g2,mj2" in mp4_in
    assert "-enable_drefs" in mp4_in

    # Image plate pins -f image2 -pattern_type none; MP4 audio pins -enable_drefs 0
    img_args = cdp_ffmpeg.build_video_plate_ffmpeg_args(
        [{"path": evil_png, "duration_ms": 1000, "loop": True}],
        tmp_path / "img_out.mp4",
        width=360,
        height=640,
        fps=30,
        audio_path=tmp_path / "voice.m4a",
    )
    img_i = img_args.index(str(evil_png))
    assert "-f" in img_args[:img_i] and "image2" in img_args[:img_i]
    assert "-pattern_type" in img_args[:img_i] and "none" in img_args[:img_i]
    aud_i = img_args.index(str(tmp_path / "voice.m4a"))
    assert img_args[aud_i - 5 : aud_i] == [
        "-f",
        "mov,mp4,m4a,3gp,3g2,mj2",
        "-enable_drefs",
        "0",
        "-i",
    ]

    # Live FFmpeg/ffprobe MUST fail closed on spoofed ffconcat .mp4 AND .png
    if FFMPEG_BIN and FFPROBE_BIN:
        assert cdp_ffmpeg._probe_media_duration_ms(evil_mp4, ffprobe_bin=FFPROBE_BIN) is None
        with pytest.raises(RuntimeError, match="ffprobe failed"):
            plate_mux.probe_video_plate(evil_mp4, ffprobe_bin=FFPROBE_BIN)
        with pytest.raises(RuntimeError, match="FFmpeg failed"):
            plate_mux.normalize_video_plate(
                evil_mp4,
                tmp_path / "norm_evil.mp4",
                fps=30,
                width=360,
                height=640,
                ffmpeg_bin=FFMPEG_BIN,
                ffprobe_bin=FFPROBE_BIN,
            )

        backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
            Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
        )
        for bad_ref in ("plates/evil.mp4", "plates/evil.png"):
            with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as exc_evil:
                backend.execute_video_plate_render(
                    {
                        "canvas": {
                            "width": 360,
                            "height": 640,
                            "fps": 30,
                            "total_duration_ms": 1000,
                        },
                        "beats": [
                            {
                                "id": "b1",
                                "start_ms": 0,
                                "end_ms": 1000,
                                "visual_mode": "video_plate",
                                "scene_props": {"video_plate_url": bad_ref, "hud_mode": "ass_only"},
                            }
                        ],
                    },
                    tmp_path / f"out_{Path(bad_ref).suffix.lstrip('.')}.mp4",
                    assets_root=assets,
                    preset="ultrafast",
                )
            assert exc_evil.value.code == "video_plate_render_failed"
            err_lower = str(exc_evil.value).lower()
            assert "[concat" not in err_lower
            assert "/etc/hostname" not in err_lower
