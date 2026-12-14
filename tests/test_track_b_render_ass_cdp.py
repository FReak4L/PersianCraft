"""Domain 6 acceptance tests: bold_outline ASS, scrim PNG, hardened FFmpeg/plate_mux, PR #30/#35."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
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

    class _FakeFFmpegPopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            self._cmd = cmd
            self.returncode = 0

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            _ = timeout
            dest = Path(self._cmd[-1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"FAKE_MP4")
            return "", ""

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return 0

    monkeypatch.setattr(cdp_ffmpeg.subprocess, "Popen", _FakeFFmpegPopen)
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

    # Wiring in build_video_plate_ffmpeg_args: overlay=0:H-h:format=auto:eof_action=repeat,
    # NEVER geq and NEVER -loop 1 on static RGBA PNG overlays.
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
    assert "overlay=0:H-h:format=auto:eof_action=repeat" in fc
    assert "geq" not in fc
    assert str(scrim1) in args_scrim
    plate_i = args_scrim.index(str(plate))
    scrim_i = args_scrim.index(str(scrim1))
    assert plate_i < scrim_i
    scrim_input_tokens = args_scrim[plate_i + 1 : scrim_i]
    assert args_scrim[scrim_i - 5 : scrim_i] == [
        "-f",
        "image2",
        "-pattern_type",
        "none",
        "-i",
    ]
    assert "-loop" not in args_scrim
    assert "-t" not in scrim_input_tokens

    hud_png = tmp_path / "hud.png"
    args_hud = build_video_plate_ffmpeg_args(
        [{"path": plate, "duration_ms": 1000, "loop": True}],
        out_mp4,
        width=1080,
        height=1920,
        fps=30,
        hud_overlays=[{"path": hud_png, "start_ms": 0, "end_ms": 1000}],
    )
    plate_hud_i = args_hud.index(str(plate))
    hud_i = args_hud.index(str(hud_png))
    assert plate_hud_i < hud_i
    hud_input_tokens = args_hud[plate_hud_i + 1 : hud_i]
    assert args_hud[hud_i - 5 : hud_i] == [
        "-f",
        "image2",
        "-pattern_type",
        "none",
        "-i",
    ]
    assert "-loop" not in args_hud
    assert "-t" not in hud_input_tokens
    fc_hud = args_hud[args_hud.index("-filter_complex") + 1]
    assert "overlay=0:0:format=auto:eof_action=repeat:enable='between(t,0.000,1.000)'" in fc_hud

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
    assert "overlay=0:H-h:format=auto:eof_action=repeat" in fc_auto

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
        "text": "محتوای حمایتی",
    }
    html_layer = {
        "id": "custom_html_card",
        "layer_type": OverlayLayerType.CUSTOM_HTML.value,
        "enabled": True,
        "required": True,
    }

    # Zero-Chrome layering: sponsor_banner renders via libass DisclosurePill even WITHOUT Chrome!
    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        _s0, _o0, mode_local = cdp_ffmpeg.validate_video_plate_beats(
            beats,
            assets_root=assets,
            composition_layers=[sponsor_layer],
            require_local_hud_runtime=True,
        )
        assert mode_local == "ass_only"

        # Required custom_html layer still fails without Chrome
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as exc_html:
            cdp_ffmpeg.validate_video_plate_beats(
                beats,
                assets_root=assets,
                composition_layers=[html_layer],
                require_local_hud_runtime=True,
            )
        assert exc_html.value.code == "video_plate_invalid"

    # Explicit ass_only / pictex_png with require_local_hud_runtime=False reject custom_html
    for bad_mode in ("ass_only", "pictex_png"):
        beats_bad = json.loads(json.dumps(beats))
        beats_bad[0]["scene_props"]["hud_mode"] = bad_mode
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as exc_split:
            cdp_ffmpeg.validate_video_plate_beats(
                beats_bad,
                assets_root=assets,
                composition_layers=[html_layer],
                require_local_hud_runtime=False,
            )
        assert exc_split.value.code == "video_plate_invalid"

    # With sponsor_banner + hud_png_ref + auto -> stays Zero-Chrome pictex_png (never Chrome!)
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
    assert mode_split_auto == "pictex_png"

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

    # Even with Chrome available, sponsor_banner stays Zero-Chrome ass_only (saves 350-600 MiB RAM!)
    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: Path("/usr/bin/true"))
        _segs, _ovs, mode = cdp_ffmpeg.validate_video_plate_beats(
            beats,
            assets_root=assets,
            composition_layers=[sponsor_layer],
            require_local_hud_runtime=True,
        )
        assert mode == "ass_only"
        # custom_html upgrades cleanly to cdp_transparent when Chrome is present
        _s3, _o3, html_mode = cdp_ffmpeg.validate_video_plate_beats(
            beats,
            assets_root=assets,
            composition_layers=[html_layer],
            require_local_hud_runtime=True,
        )
        assert html_mode == "cdp_transparent"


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

    # 3. Valid video_plate bundle dispatched directly in Python (zero Python->Node->Python hop!)
    good_bundle_dict = {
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
    good_bundle_path = tmp_path / "good_video_plate.json"
    good_bundle_path.write_text(json.dumps(good_bundle_dict), encoding="utf-8")
    sheet_path = tmp_path / "vp_sheet.jpg"
    from persiancraft.core.settings import Settings

    direct_backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data_direct", assets_dir=assets)
    )
    direct_res = direct_backend.execute_preview_frames(
        good_bundle_dict,
        sheet_path,
        contact_sheet="2x1",
        bundle_path=good_bundle_path,
        assets_root=assets,
    )
    assert sheet_path.is_file() and sheet_path.stat().st_size > 1000
    assert direct_res["contact_sheet"] == "2x1"
    assert direct_res["contact_sheet_timestamps_ms"] == [500, 1500]
    assert direct_res["chrome_path"] is None
    assert re.search(r"vp_sheet\.jpg$", direct_res["output_path"])

    # Direct Python CLI entry also generates the direct-seek contact sheet cleanly
    cli_sheet_path = tmp_path / "vp_sheet_cli.jpg"
    rc_cli = cdp_ffmpeg._main_cli(
        [
            "--bundle",
            str(good_bundle_path),
            "--output",
            str(cli_sheet_path),
            "--assets-root",
            str(assets),
            "--contact-sheet",
            "2x1",
        ]
    )
    assert rc_cli == 0
    assert cli_sheet_path.is_file() and cli_sheet_path.stat().st_size > 1000

    # Blocker 3 + Minors 5 & 6: Contact sheet never mutates read-only caller bundle_path,
    # returns None when bundle_path=None, prioritizes composition_graph over canvas, and
    # validates --audio URL schemes / --frame-format.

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


# ---------------------------------------------------------------------------
# PR #39 CodeRabbit Remediation Regression Suite (#1-#9)
# ---------------------------------------------------------------------------
def test_cr39_1_and_2_ass_callout_target_duration_fallback_and_coincident_starts() -> None:
    """#1: invalid duration_ms=0 falls back to target_duration_ms; #2: coincident starts dedupe."""
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    graph = _make_9x16_graph()
    empty_timeline = {"words": []}

    # #1: Both dict and object beats with duration_ms=0, target_duration_ms=1000 use 1000ms
    beats_dict = [
        {
            "id": "b1",
            "duration_ms": 0,
            "target_duration_ms": 1000,
            "scene_props": {"callout_title": "بیت اول", "badge": "100 PSI"},
        },
        {
            "id": "b2",
            "duration_ms": -50,
            "target_duration_ms": 1200,
        },
    ]
    ass_dict = build_ass_subtitles(empty_timeline, graph, beats=beats_dict)
    callouts = [ln for ln in ass_dict.splitlines() if ",Callout," in ln]
    badges = [ln for ln in ass_dict.splitlines() if ",Badge," in ln]
    assert len(callouts) == 1 and len(badges) == 1
    assert ",0:00:00.00,0:00:01.00,Callout," in callouts[0]
    assert ",0:00:00.00,0:00:01.00,Badge," in badges[0]

    beats_obj = [
        SimpleNamespace(
            id="b1",
            start_ms=None,
            end_ms=None,
            duration_ms=0,
            target_duration_ms=900,
            scene_props={"callout_title": "بیت شیء", "badge": "900 ms"},
        )
    ]
    ass_obj = build_ass_subtitles(empty_timeline, graph, beats=beats_obj)
    obj_callouts = [ln for ln in ass_obj.splitlines() if ",Callout," in ln]
    assert len(obj_callouts) == 1
    assert ",0:00:00.00,0:00:00.90,Callout," in obj_callouts[0]

    # #2: Coincident starts (exact equal and centisecond-equal) resolve to 1 event per type;
    # distinct starts clip cleanly at ASS centisecond precision without overlap.
    overlapping_beats = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 1500,
            "scene_props": {"callout_title": "اول", "badge": "B1"},
        },
        {
            "id": "b2",
            "start_ms": 0,
            "end_ms": 1500,
            "scene_props": {"callout_title": "دوم", "badge": "B2"},
        },
        {
            "id": "b3",
            "start_ms": 1004,
            "end_ms": 2000,
            "scene_props": {"callout_title": "سوم", "badge": "B3"},
        },
        {
            "id": "b4",
            "start_ms": 1002,
            "end_ms": 2200,
            "scene_props": {"callout_title": "چهارم", "badge": "B4"},
        },
    ]
    ass_ov = build_ass_subtitles(empty_timeline, graph, beats=overlapping_beats)
    for style_name in ("Callout", "Badge"):
        ev_lines = [ln for ln in ass_ov.splitlines() if f",{style_name}," in ln]
        # Only 2 distinct ASS centisecond starts: 0:00:00.00 and 0:00:01.00
        assert len(ev_lines) == 2, f"Expected 2 non-overlapping {style_name} events: {ev_lines}"
        p0 = ev_lines[0].split(",", 9)
        p1 = ev_lines[1].split(",", 9)
        s0, e0 = _parse_ass_ms(p0[1]), _parse_ass_ms(p0[2])
        s1, e1 = _parse_ass_ms(p1[1]), _parse_ass_ms(p1[2])
        assert s0 < e0 <= s1 < e1, f"Overlap in {style_name}: [{s0},{e0}) vs [{s1},{e1})"


def test_cr39_3_4_5_video_plate_contact_sheet_timing_landscape_and_clamped_seeks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3 segment target_duration_ms parity, #4 single landscape canvas, #5 effective seek times."""
    if not FFMPEG_BIN or not FFPROBE_BIN:
        pytest.skip("ffmpeg and ffprobe required")

    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    clip_1s = assets / "plates" / "one_sec.mp4"
    gen = subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1e3a8a:s=640x360:r=30:d=1.0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(clip_1s),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert gen.returncode == 0, gen.stderr

    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )

    # #3 + #4: Landscape composition_graph with NO canvas and beats setting ONLY target_duration_ms
    landscape_bundle = {
        "render_backend": "video_plate",
        "composition_graph": {"width": 640, "height": 360, "fps": 30},
        "beats": [
            {
                "id": "b1",
                "target_duration_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/one_sec.mp4", "hud_mode": "ass_only"},
            },
            {
                "id": "b2",
                "target_duration_ms": 3000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/one_sec.mp4", "hud_mode": "ass_only"},
            },
        ],
    }
    sheet_land = tmp_path / "landscape_sheet.png"
    res_land = backend.execute_video_plate_contact_sheet(
        landscape_bundle,
        sheet_land,
        contact_sheet="2x1",
        assets_root=assets,
        frame_format="png",
    )
    # Rendered segments are [0, 1000) and [1000, 4000) -> midpoints [500, 2500]
    assert res_land["timestamps_ms"] == [500, 2500]
    # Caller payload was NOT mutated
    assert "canvas" not in landscape_bundle
    # Contact sheet tiles are 16:9 landscape (2x1 side-by-side => width >> height)
    probe_land = subprocess.run(  # noqa: S603
        [
            FFPROBE_BIN,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            str(sheet_land),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert probe_land.returncode == 0
    s_info = json.loads(probe_land.stdout)["streams"][0]
    # Single tile is 360x202 -> 2x1 sheet is ~744x218 (if source had defaulted to 1080x1920, h>640!)
    assert int(s_info["width"]) > int(s_info["height"]) * 2
    assert int(s_info["height"]) < 300

    # #5: One-second non-looping clip for a 5000ms beat -> direct-seek clamps truthfully
    #     AND NEVER invokes execute_video_plate_render (zero temp MP4!).
    clamped_bundle = {
        "render_backend": "video_plate",
        "canvas": {"width": 640, "height": 360, "fps": 30, "total_duration_ms": 5000},
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 5000,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/one_sec.mp4",
                    "plate_loop": False,
                    "hud_mode": "ass_only",
                },
            }
        ],
    }

    def _forbid_temp_mp4_render(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise AssertionError("Direct-seek contact sheet MUST NOT render a temp MP4!")

    monkeypatch.setattr(backend, "execute_video_plate_render", _forbid_temp_mp4_render)
    captured_cmds: list[list[str]] = []
    orig_run_ff = cdp_ffmpeg._run_ffmpeg_subprocess

    def _spy_run_ff(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        captured_cmds.append(list(cmd))
        return orig_run_ff(cmd, **kwargs)

    monkeypatch.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _spy_run_ff)
    sheet_clamped = tmp_path / "clamped_sheet.jpg"
    res_clamped = backend.execute_video_plate_contact_sheet(
        clamped_bundle,
        sheet_clamped,
        contact_sheet="4x1",
        assets_root=assets,
    )
    assert len(res_clamped["timestamps_ms"]) == 4
    # M4: Global timeline timestamps stay on the full 5000ms tpad beat (NEVER rewound to 950ms!),
    # while local -ss input seeks are clamped safely to <= 0.950s (probed 1000ms clip @ 30fps).
    assert res_clamped["timestamps_ms"][0] == 0
    assert res_clamped["timestamps_ms"][-1] > 950
    assert res_clamped["timestamps_ms"] == sorted(res_clamped["timestamps_ms"])
    assert len(captured_cmds) == 1
    ss_vals = [
        float(captured_cmds[0][i + 1])
        for i, tok in enumerate(captured_cmds[0])
        if tok == "-ss"
    ]
    assert len(ss_vals) == 4
    assert all(0.0 <= val <= 0.950 for val in ss_vals), ss_vals
    assert ss_vals[-1] == pytest.approx(0.950, abs=1e-3)


def _is_pid_running(pid: int) -> bool:
    """Return True iff pid exists and is not in Linux zombie/dead state (Z/X)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if stat_path.is_file():
        try:
            stat_text = stat_path.read_text(encoding="utf-8", errors="ignore")
            rparen = stat_text.rfind(")")
            if rparen != -1:
                fields = stat_text[rparen + 1 :].split()
                if fields and fields[0] in {"Z", "X", "x"}:
                    return False
        except OSError:
            return False
    return True


def test_cr39_6_delegated_contact_sheet_deadline_and_descendant_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#6: Direct Python video_plate preview timeout enforces deadline and reaps descendants."""
    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "plates" / "b1.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32)
    bundle_payload = {
        "render_backend": "video_plate",
        "composition_graph": {
            "width": 360,
            "height": 640,
            "fps": 30,
            "total_duration_ms": 2000,
            "layers": [],
        },
        "beats": [
            {
                "id": "b1",
                "target_duration_ms": 2000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/b1.mp4"},
            }
        ],
    }
    pid_file = tmp_path / "pids.json"
    fake_slow_ffmpeg = tmp_path / "fake_slow_ffmpeg.py"
    fake_slow_ffmpeg.write_text(
        f"""#!{sys.executable}
import json, os, subprocess, sys, time
from pathlib import Path
grandchild = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
payload = {{"child": os.getpid(), "grandchild": grandchild.pid}}
Path({str(pid_file)!r}).write_text(json.dumps(payload), encoding="utf-8")
time.sleep(30)
""",
        encoding="utf-8",
    )
    fake_slow_ffmpeg.chmod(0o755)

    # Confirm zero Node/Chrome required for video_plate contact sheets!
    monkeypatch.setattr(
        cdp_ffmpeg.shutil,
        "which",
        lambda name: str(fake_slow_ffmpeg) if name == "ffmpeg" else None,
    )
    monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda explicit=None: None)
    monkeypatch.setattr(cdp_ffmpeg, "_probe_media_duration_ms", lambda *_a, **_kw: 2000)

    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    out_sheet = tmp_path / "timed_out_sheet.jpg"
    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="timed out"):
        backend.execute_preview_frames(
            bundle_payload,
            out_sheet,
            contact_sheet="2x1",
            assets_root=assets,
            timeout_seconds=0.8,
        )
    elapsed = time.monotonic() - t0
    # Must release caller promptly (not wait 30s for grandchild holding inherited pipes!)
    assert elapsed < 6.0, f"Timed-out preview took {elapsed:.2f}s (hung on descendant pipes)"

    # Verify BOTH FFmpeg child AND its grandchild were terminated before returning
    pids = json.loads(pid_file.read_text(encoding="utf-8"))
    for label, pid in pids.items():
        alive = True
        for _ in range(20):
            if not _is_pid_running(int(pid)):
                alive = False
                break
            time.sleep(0.05)
        assert not alive, f"Orphaned {label} process {pid} survived preview timeout"


def test_cr39_7_and_8_local_avi_normalization_ffconcat_fail_closed_and_empty_ffprobe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#7: Local AVI clips pin -f avi while ffconcat fails closed; #8: empty ffprobe fails."""
    from persiancraft.providers.render import plate_mux

    # #7 unit checks: AVI magic bytes & suffix pin `-f avi` without `-enable_drefs 0`
    avi_magic = tmp_path / "local_clip.avi"
    avi_magic.write_bytes(b"RIFF\x24\x00\x00\x00AVI " + b"\x00" * 32)
    assert plate_mux.detect_video_container(avi_magic) == "avi"
    avi_in = plate_mux.hardened_video_input_args(avi_magic, default_container="mp4")
    assert "-f" in avi_in and avi_in[avi_in.index("-f") + 1] == "avi"
    assert "-enable_drefs" not in avi_in

    # Spoofed extension (.mp4 containing RIFF AVI magic) trusts magic bytes -> avi
    spoofed_avi = tmp_path / "actually_avi.mp4"
    spoofed_avi.write_bytes(b"RIFF\x24\x00\x00\x00AVI " + b"\x00" * 32)
    assert plate_mux.detect_video_container(spoofed_avi, container_hint="mp4") == "avi"

    # Unrecognized unknown upload / ffconcat STILL fails closed to MOV/MP4 demuxer
    evil_unknown = tmp_path / "evil.dat"
    evil_unknown.write_bytes(b"ffconcat version 1.0\nfile /etc/hostname\n")
    evil_args = plate_mux.hardened_video_input_args(evil_unknown, default_container="mp4")
    assert evil_args[evil_args.index("-f") + 1] == "mov,mp4,m4a,3gp,3g2,mj2"

    # #8: probe_video_plate rejects empty ffprobe stdout (even with exit code 0)
    monkeypatch.setattr(
        plate_mux.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(
            args=a[0], returncode=0, stdout="", stderr=""
        ),
    )
    with pytest.raises(RuntimeError, match="Invalid ffprobe JSON output"):
        plate_mux.probe_video_plate(avi_magic, ffprobe_bin="/usr/bin/ffprobe")

    # Restore subprocess.run and run real FFmpeg AVI normalization + spoofed ffconcat.avi rejection
    monkeypatch.undo()
    if FFMPEG_BIN and FFPROBE_BIN:
        real_avi = tmp_path / "real_local.avi"
        mk = subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x16a34a:s=320x240:r=25:d=0.6",
                "-c:v",
                "mpeg4",
                str(real_avi),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert mk.returncode == 0, mk.stderr
        assert plate_mux.detect_video_container(real_avi) == "avi"
        probed = plate_mux.probe_video_plate(real_avi, ffprobe_bin=FFPROBE_BIN)
        assert probed.get("streams")
        out_mp4 = tmp_path / "normalized_from_avi.mp4"
        plate_mux.normalize_video_plate(
            real_avi,
            out_mp4,
            fps=30,
            width=360,
            height=640,
            ffmpeg_bin=FFMPEG_BIN,
            ffprobe_bin=FFPROBE_BIN,
        )
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

        evil_avi = tmp_path / "spoofed_ffconcat.avi"
        evil_avi.write_bytes(b"ffconcat version 1.0\nfile /etc/hostname\n")
        with pytest.raises(RuntimeError, match="FFmpeg failed"):
            plate_mux.normalize_video_plate(
                evil_avi,
                tmp_path / "norm_evil_avi.mp4",
                fps=30,
                width=360,
                height=640,
                ffmpeg_bin=FFMPEG_BIN,
                ffprobe_bin=FFPROBE_BIN,
            )


def test_cr39_9_transparent_ffmpeg_pixel_cap_preserves_64mib_max_alloc_and_stdout_pipe(
    tmp_path: Path,
) -> None:
    """#9: Keep -max_alloc 67108864; reject >64MiB transparent FFmpeg modes; allow stdout pipe."""
    if not NODE_BIN:
        pytest.skip("node binary required")

    bundle_4096 = tmp_path / "square_4096.json"
    bundle_4096.write_text(
        json.dumps(
            {
                "composition_graph": {
                    "width": 4096,
                    "height": 4096,
                    "fps": 30,
                    "total_duration_ms": 1000,
                    "layers": [],
                }
            }
        ),
        encoding="utf-8",
    )
    bundle_4k = tmp_path / "uhd_4k.json"
    bundle_4k.write_text(
        json.dumps(
            {
                "composition_graph": {
                    "width": 3840,
                    "height": 2160,
                    "fps": 30,
                    "total_duration_ms": 1000,
                    "layers": [],
                }
            }
        ),
        encoding="utf-8",
    )

    # 1. Transparent contact-sheet at 4096x4096 fails fast (exceeds 64 MiB RGBA cap)
    bad_sheet = subprocess.run(  # noqa: S603
        [
            NODE_BIN,
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_4096),
            "--output",
            str(tmp_path / "sheet.png"),
            "--transparent",
            "--contact-sheet",
            "1x1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert bad_sheet.returncode != 0
    assert "64 MiB" in bad_sheet.stderr

    # 2. Transparent stdout pipe (--output -) at 4096x4096 still succeeds (no FFmpeg)
    ok_pipe = subprocess.run(  # noqa: S603
        [
            NODE_BIN,
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_4096),
            "--output",
            "-",
            "--transparent",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert ok_pipe.returncode == 0, ok_pipe.stderr
    pipe_report = json.loads(ok_pipe.stdout)
    assert pipe_report["mode"] == "transparent_pipe"
    assert pipe_report["ffmpeg_args"] == []

    # 3. Transparent UHD 4K (3840x2160) contact-sheet succeeds AND preserves -max_alloc 67108864
    ok_4k = subprocess.run(  # noqa: S603
        [
            NODE_BIN,
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_4k),
            "--output",
            str(tmp_path / "sheet_4k.png"),
            "--transparent",
            "--contact-sheet",
            "1x1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert ok_4k.returncode == 0, ok_4k.stderr
    rep_4k = json.loads(ok_4k.stdout)
    ff_args = rep_4k["ffmpeg_args"]
    assert ff_args[ff_args.index("-max_alloc") + 1] == "67108864"


# ---------------------------------------------------------------------------
# PR #39 CodeRabbit Round 2 Remediation Regression Suite
# ---------------------------------------------------------------------------
def test_cr39_r2_1_early_beat_words_do_not_shift_next_plate_callout() -> None:
    """R2-#1: Earlier beat word timing (0..500ms) never shifts beat 2's 1000..2000ms callout."""
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    graph = _make_9x16_graph()
    timeline = {
        "words": [
            {"word": "اول", "start_ms": 0, "end_ms": 500, "beat_id": "b1"},
        ]
    }
    beats = [
        {"id": "b1", "target_duration_ms": 1000},
        {
            "id": "b2",
            "target_duration_ms": 1000,
            "scene_props": {"callout_title": "بیت دوم"},
        },
    ]
    ass_text = build_ass_subtitles(timeline, graph, beats=beats)
    callouts = [ln for ln in ass_text.splitlines() if ",Callout," in ln]
    assert len(callouts) == 1
    assert ",0:00:01.00,0:00:02.00,Callout," in callouts[0]


def test_cr39_r2_2_3_4_5_numeric_string_canvas_single_sigterm_probe_budget_and_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-#2 string canvas, R2-#3 single SIGTERM, R2-#4 probe deadline, R2-#5 format metadata."""
    import signal as sig_mod

    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    # R2-#2: Numeric strings like "640", "360", "30" match Node CLI normalization
    assert cdp_ffmpeg._resolve_bundle_canvas(
        {"canvas": {"width": "640", "height": "360", "fps": "30"}}
    ) == (640, 360, 30)
    assert cdp_ffmpeg._resolve_bundle_canvas(
        {
            "composition_graph": {"width": "1280", "height": "720", "fps": "24"},
            "canvas": {"width": 360, "height": 640, "fps": 60},
        }
    ) == (1280, 720, 24)
    assert cdp_ffmpeg._positive_int_value("640.5") is None
    assert cdp_ffmpeg._positive_int_value("bad") is None

    # R2-#3: _signal_proc_tree does not send a second SIGTERM when killpg succeeds
    if os.name == "posix":
        calls: list[str] = []

        class _MockProc:
            pid = 424242

            def terminate(self) -> None:
                calls.append("terminate")

            def kill(self) -> None:
                calls.append("kill")

        monkeypatch.setattr(cdp_ffmpeg.os, "killpg", lambda p, s: calls.append(f"killpg:{p}:{s}"))
        cdp_ffmpeg._signal_proc_tree(_MockProc(), sig_mod.SIGTERM)  # type: ignore[arg-type]
        assert calls == [f"killpg:424242:{sig_mod.SIGTERM}"]

        calls.clear()

        def _fail_killpg(_p: int, _s: int) -> None:
            raise OSError("no group")

        monkeypatch.setattr(cdp_ffmpeg.os, "killpg", _fail_killpg)
        cdp_ffmpeg._signal_proc_tree(_MockProc(), sig_mod.SIGTERM)  # type: ignore[arg-type]
        assert calls == ["terminate"]
        monkeypatch.undo()

    # R2-#4 & R2-#5: Contact sheet probe obeys remaining deadline & reports actual encoded format
    plates_dir = tmp_path / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    (plates_dir / "stub.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32)
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=tmp_path)
    )
    bundle = {
        "render_backend": "video_plate",
        "canvas": {"width": "640", "height": "360", "fps": "30"},
        "beats": [
            {
                "id": "b1",
                "target_duration_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/stub.mp4"},
            }
        ],
    }
    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda n: f"/usr/bin/{n}")
    with pytest.raises(ValueError, match="Unsupported contact-sheet output extension"):
        backend.execute_video_plate_contact_sheet(
            bundle, tmp_path / "bad.gif", contact_sheet="1x1", frame_format="png"
        )

    probe_timeouts: list[float] = []

    def _spy_probe(_p: Path, _ff: str | None = None, *, timeout_seconds: float = 15.0) -> int:
        probe_timeouts.append(timeout_seconds)
        return 1000

    def _fake_ff(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
        return 0, "", ""

    monkeypatch.setattr(cdp_ffmpeg, "_probe_media_duration_ms", _spy_probe)
    monkeypatch.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _fake_ff)

    res = backend.execute_video_plate_contact_sheet(
        bundle,
        tmp_path / "sheet.jpg",
        contact_sheet="1x1",
        frame_format="png",
        timeout_seconds=2.0,
    )
    # R2-#4: Probe timeout was capped to remaining sheet deadline (<= 2.0s, not 15s)
    assert len(probe_timeouts) == 1 and 0.0 < probe_timeouts[0] <= 2.0
    # R2-#5: Explicit .jpg output reports actual encoded format "jpeg" (not mismatched "png")
    assert res["frame_format"] == "jpeg"


def test_cr39_r2_6_local_mxf_normalization_and_ffconcat_fail_closed(tmp_path: Path) -> None:
    """R2-#6: Local MXF sources pin -f mxf cleanly while spoofed ffconcat MXF fails closed."""
    from persiancraft.providers.render import plate_mux

    mxf_hdr = b"\x06\x0e\x2b\x34\x02\x05\x01\x01\x0d\x01\x02\x01\x01\x02\x04\x00" + b"\x00" * 32
    fake_mxf = tmp_path / "broadcast.bin"
    fake_mxf.write_bytes(mxf_hdr)
    assert plate_mux.detect_video_container(fake_mxf) == "mxf"
    mxf_args = plate_mux.hardened_video_input_args(fake_mxf, default_container="mp4")
    assert mxf_args[mxf_args.index("-f") + 1] == "mxf"
    assert "-enable_drefs" not in mxf_args

    if FFMPEG_BIN and FFPROBE_BIN:
        real_mxf = tmp_path / "clip.mxf"
        mk = subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x16a34a:s=720x576:r=25:d=0.4",
                "-c:v",
                "mpeg2video",
                "-pix_fmt",
                "yuv422p",
                "-f",
                "mxf",
                str(real_mxf),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert mk.returncode == 0, mk.stderr
        assert plate_mux.detect_video_container(real_mxf) == "mxf"
        probed = plate_mux.probe_video_plate(real_mxf, ffprobe_bin=FFPROBE_BIN)
        assert probed.get("streams")
        out_mp4 = tmp_path / "normalized_from_mxf.mp4"
        plate_mux.normalize_video_plate(
            real_mxf,
            out_mp4,
            fps=30,
            width=360,
            height=640,
            ffmpeg_bin=FFMPEG_BIN,
            ffprobe_bin=FFPROBE_BIN,
        )
        assert out_mp4.is_file() and out_mp4.stat().st_size > 1000

        evil_mxf = tmp_path / "spoofed_ffconcat.mxf"
        evil_mxf.write_bytes(b"ffconcat version 1.0\nfile /etc/hostname\n")
        with pytest.raises(RuntimeError, match="FFmpeg failed"):
            plate_mux.normalize_video_plate(
                evil_mxf,
                tmp_path / "norm_evil_mxf.mp4",
                fps=30,
                width=360,
                height=640,
                ffmpeg_bin=FFMPEG_BIN,
                ffprobe_bin=FFPROBE_BIN,
            )


def test_cr39_r2_7_and_8_reject_browser_timeout_flag_and_reap_sigterm_ignoring_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-#7: reject --timeout-seconds on browser preview; R2-#8: separate-session SIG_IGN child."""
    if not NODE_BIN:
        pytest.skip("node binary required")

    from persiancraft.providers.render import cdp_ffmpeg

    # R2-#7: Direct browser --preview-frames rejects --timeout-seconds instead of silently ignoring
    browser_bundle = tmp_path / "browser.json"
    browser_bundle.write_text(
        json.dumps(
            {
                "composition_graph": {
                    "width": 360,
                    "height": 640,
                    "fps": 30,
                    "total_duration_ms": 1000,
                    "layers": [],
                }
            }
        ),
        encoding="utf-8",
    )
    bad_cli = subprocess.run(  # noqa: S603
        [
            NODE_BIN,
            str(CDP_PIPE_MJS),
            "--bundle",
            str(browser_bundle),
            "--output",
            str(tmp_path / "p.jpg"),
            "--preview-frames",
            "0",
            "--timeout-seconds",
            "1",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert bad_cli.returncode != 0
    assert "--timeout-seconds" in bad_cli.stderr

    # R2-#8: _run_ffmpeg_subprocess escalates SIGKILL to a separate-session SIG_IGN child
    # when cancelled or timed out so zero orphaned descendants survive!
    pid_file = tmp_path / "sigign_pids.json"
    stubborn_script = tmp_path / "stubborn_grandchild.py"
    stubborn_script.write_text(
        f"""import json, os, signal, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path({str(pid_file)!r}).write_text(json.dumps({{"grandchild": os.getpid()}}), encoding="utf-8")
time.sleep(30)
""",
        encoding="utf-8",
    )
    t0 = time.monotonic()
    with pytest.raises(cdp_ffmpeg.VideoPlateRenderError, match="timed out"):
        cdp_ffmpeg._run_ffmpeg_subprocess(
            [sys.executable, str(stubborn_script)],
            timeout_seconds=0.5,
            label="stubborn_ffmpeg",
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 5.0, f"Cancellation took {elapsed:.2f}s"

    assert pid_file.is_file(), "Separate-session grandchild never started"
    gc_pid = int(json.loads(pid_file.read_text(encoding="utf-8"))["grandchild"])
    alive = True
    for _ in range(30):
        if not _is_pid_running(gc_pid):
            alive = False
            break
        time.sleep(0.05)
    assert not alive, f"Separate-session SIG_IGN grandchild {gc_pid} survived cancellation!"


def test_wave5_m3_m8_ass_pill_extraction_asset_ref_and_contact_sheet_cdp_transparent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: skip chrome/caption layers, honor asset_ref & text keys; m8: ASS in contact sheets."""
    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    # 1. M3: rtl_captions, progress_bar, safe_zone_mask NEVER emit literal text pills
    disclosures_skip, badges_skip = cdp_ffmpeg._extract_ass_pill_events(
        [
            {"id": "captions_main", "layer_type": "rtl_captions"},
            {"id": "progress_bar", "layer_type": "progress_bar"},
            {"id": "safe_zone_mask", "layer_type": "safe_zone_mask"},
            {"id": "wm_img", "layer_type": "watermark", "asset_ref": "hud/logo.png"},
        ],
        total_dur_ms=4000,
    )
    assert disclosures_skip == []
    assert badges_skip == []

    # 2. M3: asset_ref resolves as static PNG HUD overlay in validate_video_plate_beats
    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True, exist_ok=True)
    (assets / "hud").mkdir(parents=True, exist_ok=True)
    plate_png = assets / "plates" / "bg.png"
    hud_png = assets / "hud" / "logo.png"
    scrim = cdp_ffmpeg.ensure_bottom_gradient_scrim_png(64, 64, tmp_path / "scrim_src")
    plate_png.write_bytes(scrim.read_bytes())
    hud_png.write_bytes(scrim.read_bytes())

    _segs, hud_overlays, _hud_mode = cdp_ffmpeg.validate_video_plate_beats(
        [
            {
                "id": "b1",
                "visual_mode": "video_plate",
                "target_duration_ms": 2000,
                "scene_props": {"video_plate_url": "plates/bg.png"},
            }
        ],
        assets_root=assets,
        composition_layers=[
            {
                "id": "wm_brand",
                "layer_type": "watermark",
                "asset_ref": "hud/logo.png",
                "time_window": {"start_ms": 100, "end_ms": 1800},
            }
        ],
    )
    assert len(hud_overlays) == 1
    assert hud_overlays[0]["path"] == hud_png.resolve()
    assert (hud_overlays[0]["start_ms"], hud_overlays[0]["end_ms"]) == (100, 1800)

    # 3. M3: disclosure_label, sponsor_name, headline, cta_text extracted from props & top-level
    disclosures, badges = cdp_ffmpeg._extract_ass_pill_events(
        [
            {
                "id": "disc_prop",
                "layer_type": "sponsor_banner",
                "props": {"disclosure_label": "همکاری تبلیغاتی"},
            },
            {
                "id": "disc_top",
                "layer_type": "sponsor_banner",
                "sponsor_name": "برند نمونه",
            },
            {
                "id": "lt_prop",
                "layer_type": "lower_third",
                "props": {"headline": "تیتر اصلی"},
            },
            {
                "id": "cta_top",
                "layer_type": "cta_endcard",
                "cta_text": "همین حالا ببینید",
            },
        ],
        total_dur_ms=4000,
    )
    disc_texts = [txt for _, _, txt in disclosures]
    badge_texts = [txt for _, _, txt in badges]
    assert any("همکاری تبلیغاتی" in t for t in disc_texts), disc_texts
    assert any("برند نمونه" in t for t in disc_texts), disc_texts
    assert any("تیتر اصلی" in t for t in badge_texts), badge_texts
    assert any("همین حالا ببینید" in t for t in badge_texts), badge_texts

    # 4. m8: execute_video_plate_contact_sheet ALWAYS burns ASS overlays even when
    #    hud_mode resolves to cdp_transparent (direct-seek never launches Chrome!).
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    monkeypatch.setattr(
        cdp_ffmpeg, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome")
    )
    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda n: f"/usr/bin/{n}")

    captured_ass_texts: list[str] = []
    captured_sheet_cmds: list[list[str]] = []

    def _capture_ff(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        captured_sheet_cmds.append(list(cmd))
        fc = cmd[cmd.index("-filter_complex") + 1]
        m = re.search(r"ass=filename=([^:]+)", fc)
        if m:
            ass_raw = m.group(1).replace("\\\\", "\\").replace("\\:", ":").replace("\\ ", " ")
            ass_p = Path(ass_raw)
            if ass_p.is_file():
                captured_ass_texts.append(ass_p.read_text(encoding="utf-8"))
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
        return 0, "", ""

    monkeypatch.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _capture_ff)

    cdp_sheet_bundle = {
        "render_backend": "video_plate",
        "canvas": {"width": 540, "height": 960, "fps": 30},
        "beats": [
            {
                "id": "b1",
                "target_duration_ms": 2000,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/bg.png",
                    "hud_mode": "cdp_transparent",
                    "callout_title": "عنوان کال‌اوت",
                },
            }
        ],
        "composition_graph": {
            "width": 540,
            "height": 960,
            "fps": 30,
            "layers": [
                {
                    "id": "paid_disc",
                    "layer_type": "sponsor_banner",
                    "is_paid_promotion": True,
                    "props": {"disclosure_label": "آگهی رسمی"},
                }
            ],
        },
    }
    res_m8 = backend.execute_video_plate_contact_sheet(
        cdp_sheet_bundle,
        tmp_path / "cdp_hud_sheet.jpg",
        contact_sheet="2x1",
        assets_root=assets,
    )
    assert res_m8["hud_mode"] == "cdp_transparent"
    assert len(captured_sheet_cmds) == 1
    sheet_fc = captured_sheet_cmds[0][captured_sheet_cmds[0].index("-filter_complex") + 1]
    assert "ass=filename=" in sheet_fc
    assert len(captured_ass_texts) == 1
    assert "Callout" in captured_ass_texts[0] and "عنوان کال‌اوت" in captured_ass_texts[0]
    assert "DisclosurePill" in captured_ass_texts[0] and "آگهی رسمی" in captured_ass_texts[0]


def test_pr48_fix_b_universal_cli_and_plate_preview_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Findings #1 & #3: universal _main_cli, end_ms=None, frames+sheet, HTML HUD, 24fps seek."""
    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "hud").mkdir(parents=True)
    plate_img = assets / "plates" / "bg.png"
    hud_img = assets / "hud" / "badge.png"
    _png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01\xe5'\xde\xfc\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    plate_img.write_bytes(_png_1x1)
    hud_img.write_bytes(_png_1x1)

    # 1. Finding #1: _main_cli routes pure video_plate vs non-plate CDP cleanly
    calls: list[tuple[str, dict[str, Any]]] = []

    def _stub_plate_render(
        self: Any, bundle: dict[str, Any], out: Path, **kw: Any
    ) -> dict[str, Any]:
        calls.append(("plate_render", {"out": out, **kw}))
        return {"output_mp4": str(out), "mode": "plate"}

    def _stub_cdp_render(
        self: Any, bundle: dict[str, Any], out: Path, **kw: Any
    ) -> dict[str, Any]:
        calls.append(("cdp_render", {"out": out, **kw}))
        return {"output_mp4": str(out), "mode": "cdp"}

    def _stub_plate_sheet(
        self: Any, bundle: dict[str, Any], out: Path, **kw: Any
    ) -> dict[str, Any]:
        calls.append(("plate_sheet", {"out": out, **kw}))
        return {"output_path": str(out), "mode": "plate_sheet"}

    def _stub_cdp_preview(
        self: Any, bundle: dict[str, Any], out: Path, **kw: Any
    ) -> dict[str, Any]:
        calls.append(("cdp_preview", {"out": out, **kw}))
        return {"output_path": str(out), "mode": "cdp_preview"}

    with monkeypatch.context() as mp:
        mp.setattr(
            cdp_ffmpeg.Chrome158CdpFfmpegBackend, "execute_video_plate_render", _stub_plate_render
        )
        mp.setattr(cdp_ffmpeg.Chrome158CdpFfmpegBackend, "execute_render_bundle", _stub_cdp_render)
        mp.setattr(
            cdp_ffmpeg.Chrome158CdpFfmpegBackend,
            "execute_video_plate_contact_sheet",
            _stub_plate_sheet,
        )
        mp.setattr(
            cdp_ffmpeg.Chrome158CdpFfmpegBackend, "execute_preview_frames", _stub_cdp_preview
        )

        audio_file = tmp_path / "voice.m4a"
        audio_file.write_bytes(b"fake-m4a")
        vp_bundle_file = tmp_path / "vp_bundle.json"
        vp_bundle_file.write_text(
            json.dumps(
                {
                    "render_backend": "video_plate",
                    "beats": [{"id": "b1", "visual_mode": "video_plate"}],
                }
            ),
            encoding="utf-8",
        )
        cdp_bundle_file = tmp_path / "cdp_bundle.json"
        cdp_bundle_file.write_text(
            json.dumps(
                {
                    "render_backend": "cdp_pipe",
                    "beats": [{"id": "b1", "visual_mode": "vector_motion"}],
                }
            ),
            encoding="utf-8",
        )

        assert (
            cdp_ffmpeg._main_cli(
                [
                    "--bundle",
                    str(vp_bundle_file),
                    "--output",
                    str(tmp_path / "vp.mp4"),
                    "--assets-root",
                    str(assets),
                ]
            )
            == 0
        )
        assert (
            cdp_ffmpeg._main_cli(
                [
                    "--bundle",
                    str(cdp_bundle_file),
                    "--output",
                    str(tmp_path / "cdp.mp4"),
                    "--audio",
                    str(audio_file),
                    "--assets-root",
                    str(assets),
                    "--profile",
                    "4gb_safe",
                    "--preset",
                    "veryfast",
                    "--audio-copy-verified",
                    "--timeout-seconds",
                    "120",
                ]
            )
            == 0
        )
        assert (
            cdp_ffmpeg._main_cli(
                [
                    "--bundle",
                    str(vp_bundle_file),
                    "--output",
                    str(tmp_path / "vp_sheet.jpg"),
                    "--contact-sheet",
                    "2x1",
                    "--assets-root",
                    str(assets),
                ]
            )
            == 0
        )
        assert (
            cdp_ffmpeg._main_cli(
                [
                    "--bundle",
                    str(cdp_bundle_file),
                    "--output",
                    str(tmp_path / "cdp_sheet.jpg"),
                    "--contact-sheet",
                    "2x1",
                    "--assets-root",
                    str(assets),
                    "--timeout-seconds",
                    "45",
                ]
            )
            == 0
        )

    assert [c[0] for c in calls] == ["plate_render", "cdp_render", "plate_sheet", "cdp_preview"]
    assert calls[1][1]["out"] == tmp_path / "cdp.mp4"
    assert calls[1][1]["audio_path"] == audio_file.resolve()
    assert calls[1][1]["profile"] == "4gb_safe"
    assert calls[1][1]["preset"] == "veryfast"
    assert calls[1][1]["audio_stream_copy"] is True
    assert calls[1][1]["timeout_seconds"] == 120.0
    assert calls[3][1]["contact_sheet"] == "2x1"
    assert calls[3][1]["timeout_seconds"] == 45.0

    # 2. Finding #3 (Line 1010): asset_ref overlay with end_ms=None defaults to total_dur_ms
    beats_basic = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 2500,
            "visual_mode": "video_plate",
            "scene_props": {"video_plate_url": "plates/bg.png"},
        }
    ]
    _segs, ovs, _hm = cdp_ffmpeg.validate_video_plate_beats(
        beats_basic,
        assets_root=assets,
        composition_layers=[
            {
                "id": "open_wm",
                "layer_type": "watermark",
                "asset_ref": "hud/badge.png",
                "time_window": {"start_ms": 0, "end_ms": None},
            },
            {
                "id": "bounded_wm",
                "layer_type": "watermark",
                "asset_ref": "hud/badge.png",
                "time_window": {"start_ms": 200, "end_ms": 900},
            },
        ],
    )
    assert len(ovs) == 2
    assert ovs[0]["start_ms"] == 0 and ovs[0]["end_ms"] == 2500 and ovs[0]["layer_id"] == "open_wm"
    assert (
        ovs[1]["start_ms"] == 200 and ovs[1]["end_ms"] == 900 and ovs[1]["layer_id"] == "bounded_wm"
    )

    # 3. Finding #3 (Line 2378): plate bundle requesting BOTH preview_frames AND contact_sheet
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    plate_bundle = {
        "render_backend": "video_plate",
        "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 2000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/bg.png", "hud_mode": "ass_only"},
            }
        ],
    }
    cdp_invocations: list[list[str]] = []
    sheet_timeouts: list[float | None] = []
    fake_cdp_script = tmp_path / "fake_cdp_pipe.mjs"
    fake_cdp_script.write_text("// stub", encoding="utf-8")

    def _fake_cdp_sub(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        cdp_invocations.append(list(cmd))
        out_p = Path(cmd[cmd.index("--output") + 1])
        out_p.write_bytes(b"\xff\xd8\xff\xe0frame")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"output_path": str(out_p)}), stderr=""
        )

    def _fake_plate_sheet(
        _bundle: dict[str, Any], out_p: Path, **kw: Any
    ) -> dict[str, Any]:
        sheet_timeouts.append(kw.get("timeout_seconds"))
        Path(out_p).write_bytes(b"\xff\xd8\xff\xe0sheet")
        return {
            "output_path": str(Path(out_p).resolve()),
            "timestamps_ms": [500, 1500],
            "bytes": 10,
            "elapsed_ms": 5,
        }

    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg.shutil, "which", lambda n: f"/usr/bin/{n}")
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome"))
        mp.setattr(backend, "_resolve_cdp_pipe_script", lambda: fake_cdp_script)
        mp.setattr(cdp_ffmpeg, "_run_cdp_subprocess", _fake_cdp_sub)
        mp.setattr(backend, "execute_video_plate_contact_sheet", _fake_plate_sheet)
        both_out = tmp_path / "combined_sheet.jpg"
        both_res = backend.execute_preview_frames(
            plate_bundle,
            both_out,
            preview_frames=[250],
            contact_sheet="2x1",
            assets_root=assets,
            timeout_seconds=10.0,
        )
    assert len(cdp_invocations) == 1
    assert "--preview-frames" in cdp_invocations[0]
    assert "--contact-sheet" not in cdp_invocations[0]
    assert len(sheet_timeouts) == 1 and sheet_timeouts[0] is not None
    assert 0.0 < float(sheet_timeouts[0]) <= 10.0
    assert both_res["preview_frames"] == [250]
    assert both_res["contact_sheet"] == "2x1"
    assert both_res["contact_sheet_timestamps_ms"] == [500, 1500]
    assert len(both_res["images"]) == 2
    assert str(both_out.resolve()) in both_res["images"]

    # 4. Finding #3 (Line 3056): required custom_html overlay NOT silently omitted in contact sheet
    html_bundle = {
        "render_backend": "video_plate",
        "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 2000,
                "visual_mode": "video_plate",
                "scene_props": {"video_plate_url": "plates/bg.png"},
            }
        ],
        "composition_graph": {
            "width": 360,
            "height": 640,
            "fps": 30,
            "layers": [
                {
                    "id": "req_html",
                    "layer_type": "custom_html",
                    "enabled": True,
                    "required": True,
                    "html": "<div>HUD</div>",
                }
            ],
        },
    }
    # 4a. Missing Node/cdp_pipe.mjs raises explicit video_plate_unsupported_preview
    with monkeypatch.context() as mp:
        mp.setattr(
            cdp_ffmpeg.shutil,
            "which",
            lambda n: "/usr/bin/ffmpeg" if n == "ffmpeg" else None,
        )
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome"))
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_unsup:
            backend.execute_video_plate_contact_sheet(
                html_bundle,
                tmp_path / "unsup_html.jpg",
                contact_sheet="2x1",
                assets_root=assets,
            )
    assert err_unsup.value.code == "video_plate_unsupported_preview"

    # 4b. Browser available -> renders transparent PNG HUDs & overlays them onto contact sheet
    cdp_hud_cmds: list[list[str]] = []
    ff_hud_cmds: list[list[str]] = []

    def _fake_cdp_hud(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        cdp_hud_cmds.append(list(cmd))
        out_base = Path(cmd[cmd.index("--output") + 1])
        ts_list = [int(t) for t in cmd[cmd.index("--preview-frames") + 1].split(",")]
        written: list[str] = []
        for ts in ts_list:
            p = (
                out_base
                if len(ts_list) == 1
                else out_base.with_name(f"{out_base.stem}_f{str(ts).zfill(4)}ms.png")
            )
            p.write_bytes(_png_1x1)
            written.append(str(p))
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"output_paths": written}), stderr=""
        )

    def _fake_ff_hud(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        ff_hud_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0sheet")
        return 0, "", ""

    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg.shutil, "which", lambda n: f"/usr/bin/{n}")
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda *_a, **_kw: Path("/usr/bin/chrome"))
        mp.setattr(backend, "_resolve_cdp_pipe_script", lambda: fake_cdp_script)
        mp.setattr(cdp_ffmpeg, "_run_cdp_subprocess", _fake_cdp_hud)
        mp.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _fake_ff_hud)
        res_html = backend.execute_video_plate_contact_sheet(
            html_bundle,
            tmp_path / "ok_html_sheet.jpg",
            contact_sheet="2x1",
            assets_root=assets,
        )
    assert res_html["hud_mode"] == "cdp_transparent"
    assert len(cdp_hud_cmds) == 1
    assert "--transparent" in cdp_hud_cmds[0]
    assert "--preview-frames" in cdp_hud_cmds[0]
    assert len(ff_hud_cmds) == 1
    assert any("cdp_hud_tile" in tok for tok in ff_hud_cmds[0])

    # 5. Finding #3 (Lines 3000-3001): 24fps 1.0s clip frozen in 60fps beat never overshoots 958ms
    if FFMPEG_BIN is not None and FFPROBE_BIN is not None:
        clip_24 = assets / "plates" / "clip_24fps_1s.mp4"
        subprocess.run(  # noqa: S603
            [
                FFMPEG_BIN,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=#0284c7:s=360x640:r=24:d=1.0",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                str(clip_24),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        freeze_24_bundle = {
            "render_backend": "video_plate",
            "canvas": {"width": 360, "height": 640, "fps": 60, "total_duration_ms": 4000},
            "beats": [
                {
                    "id": "b1",
                    "start_ms": 0,
                    "end_ms": 4000,
                    "visual_mode": "video_plate",
                    "scene_props": {
                        "video_plate_url": "plates/clip_24fps_1s.mp4",
                        "plate_loop": False,
                        "hud_mode": "ass_only",
                    },
                }
            ],
        }
        seen_cmds: list[list[str]] = []
        real_run_ff = cdp_ffmpeg._run_ffmpeg_subprocess

        def _spy_ff_24(cmd: list[str], **kw: Any) -> tuple[int, str, str]:
            seen_cmds.append(list(cmd))
            return real_run_ff(cmd, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _spy_ff_24)
            sheet_24 = tmp_path / "sheet_24fps.jpg"
            res_24 = backend.execute_video_plate_contact_sheet(
                freeze_24_bundle,
                sheet_24,
                contact_sheet="4x1",
                assets_root=assets,
            )
        assert sheet_24.is_file() and sheet_24.stat().st_size > 1000
        assert res_24["timestamps_ms"][-1] > 1000
        ss_vals = [
            float(seen_cmds[0][i + 1])
            for i, tok in enumerate(seen_cmds[0])
            if tok == "-ss"
        ]
        # 24fps last frame is ~0.958s; clamped local -ss MUST stay strictly < 0.958s (~0.938s)
        assert all(0.0 <= s < 0.955 for s in ss_vals), ss_vals




