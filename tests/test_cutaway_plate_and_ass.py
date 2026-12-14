"""TDD suite for PR-F1: video_plate mode, multi-mode HUD, ASS captions, cutaway theme & capsule."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
CDP_PIPE_MJS = REPO_ROOT / "renderer" / "engine" / "cdp_pipe.mjs"
FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")
NODE_BIN = shutil.which("node")


def test_beat_spec_accepts_video_plate_and_validates_via_user_upload_provider() -> None:
    from persiancraft.core.domain import BeatSpec
    from persiancraft.providers.media.adapters import UserUploadMediaProvider

    beat = BeatSpec(
        id="b1",
        index=0,
        is_hook=True,
        display_text="این فقط یک آزمایش فنی است",
        tts_text="این فقط یک آزمایش فنی است.",
        visual_mode="video_plate",
        scene_type="kinetic_typo",
        scene_props={
            "video_plate_url": "plates/shot_01.mp4",
            "plate_in_ms": 0,
            "plate_out_ms": 2500,
            "plate_loop": True,
            "hud_mode": "auto",
            "hud_png_ref": "hud/hud_01.png",
            "hud_anchors_json": "anchors/a1.json",
            "archetype": "anatomy_cutaway",
            "subject_id": "demo_assembly",
            "cutaway_plane_pct": 50,
            "slowmo_factor": 0.25,
            "highlight_part": "spring",
        },
    )
    assert beat.visual_mode == "video_plate"
    assert beat.scene_props["video_plate_url"] == "plates/shot_01.mp4"

    provider = UserUploadMediaProvider()
    assert provider.validate_asset("plates/shot_01.mp4", {"size_bytes": 1024})["valid"] is True
    assert provider.validate_asset("plates/bad.exe", {"size_bytes": 1024})["valid"] is False
    assert provider.validate_asset("../escape.mp4", {"size_bytes": 1024})["valid"] is False
    assert (
        provider.validate_asset("plates/huge.mp4", {"size_bytes": 51 * 1024 * 1024})["valid"]
        is False
    )


def test_ass_captions_rle_pdf_lri_pdi_and_word_boundary_tags() -> None:
    from persiancraft.compositor.graph import CompositionGraphBuilder
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    tokens = ["فشار", "35,000", "PSI", "یا", "<1", "ms", "خیلی", "زیاد"]
    words = []
    t_ms = 0
    for idx, tok in enumerate(tokens):
        words.append(
            {
                "word": tok,
                "display_word": tok,
                "start_ms": t_ms,
                "end_ms": t_ms + 300,
                "beat_id": "b1" if idx < 3 else "b2",
            }
        )
        t_ms += 300
    timeline = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=t_ms,
        words=words,
    )

    spec_9x16 = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="ass_9x16",
            title="آزمون زیرنویس",
            aspect_ratio="9:16",
            safe_zone_profile="triple_safe",
        ),
        beats=[
            BeatSpec(id="b1", index=0, is_hook=True, display_text="فشار", tts_text="فشار"),
            BeatSpec(id="b2", index=1, display_text="خیلی زیاد", tts_text="خیلی زیاد"),
        ],
    )
    graph_9x16 = CompositionGraphBuilder().compile(
        spec_9x16, safe_zones_path=CONFIG_DIR / "safe_zones.json"
    )
    ass_9x16 = build_ass_subtitles(
        timeline,
        graph_9x16,
        theme_pack={"captions": {"font_caption": "Vazirmatn, sans-serif"}},
    )
    assert "ScriptType: v4.00+" in ass_9x16
    assert "PlayResX: 1080" in ass_9x16
    assert "PlayResY: 1920" in ass_9x16
    assert "Vazirmatn,73," in ass_9x16
    assert f",{graph_9x16.safe_area.x},{graph_9x16.width - graph_9x16.safe_area.x2}," in ass_9x16

    dialogues = [line for line in ass_9x16.splitlines() if line.startswith("Dialogue: 1,")]
    # RTL chunks emit one unsplit chunk-level Dialogue (no mid-line {...} override tags)
    assert len(dialogues) == 3
    joined = "\n".join(dialogues)
    assert "\u202b" in joined and "\u202c" in joined
    assert "\u202a\u200e35,000 PSI\u200e\u202c" in joined
    assert "\u202a\u200e<1 ms\u200e\u202c" in joined

    for dline in dialogues:
        payload = dline.rsplit(",,", 1)[1]
        assert payload.startswith("\u202b") and payload.endswith("\u202c")
        assert "{" not in payload and "}" not in payload

    # Multi-word English/SI expression like 9 mm Parabellum stays in ONE atomic LRE+LRM span
    si_tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=900,
        words=[
            {"word": "کل", "display_word": "کل", "start_ms": 0, "end_ms": 200, "beat_id": "b1"},
            {"word": "9", "display_word": "9", "start_ms": 200, "end_ms": 400, "beat_id": "b1"},
            {"word": "mm", "display_word": "mm", "start_ms": 400, "end_ms": 600, "beat_id": "b1"},
            {
                "word": "Parabellum",
                "display_word": "Parabellum",
                "start_ms": 600,
                "end_ms": 900,
                "beat_id": "b1",
            },
        ],
    )
    ass_si = build_ass_subtitles(si_tl, graph_9x16, max_words_per_chunk=4)
    assert "\u202a\u200e9 mm Parabellum\u200e\u202c" in ass_si

    # Pure-LTR chunks keep word-boundary {\\c...} highlights cleanly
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
    ass_ltr = build_ass_subtitles(ltr_tl, graph_9x16)
    ltr_dialogues = [line for line in ass_ltr.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(ltr_dialogues) == 2
    assert "{\\c" in ltr_dialogues[0] and "\u202b" not in ltr_dialogues[0]

    spec_16x9 = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="ass_16x9",
            title="آزمون افقی",
            aspect_ratio="16:9",
            width=1920,
            height=1080,
            safe_zone_profile="youtube_16x9",
        ),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="فشار", tts_text="فشار")],
    )
    graph_16x9 = CompositionGraphBuilder().compile(
        spec_16x9, safe_zones_path=CONFIG_DIR / "safe_zones.json"
    )
    ass_16x9 = build_ass_subtitles(timeline, graph_16x9)
    assert "PlayResX: 1920" in ass_16x9
    assert "PlayResY: 1080" in ass_16x9


def test_ass_filter_path_escaping_blocks_injection(tmp_path: Path) -> None:
    from persiancraft.providers.render.ass_captions import escape_ffmpeg_ass_path

    hostile = tmp_path / "dir:1" / "sub's [a],b;c.ass"
    escaped = escape_ffmpeg_ass_path(hostile)
    # Must escape backslashes/colons/quotes/brackets/commas/semicolons/spaces safely
    assert "\\:" in escaped
    assert "\\'" in escaped
    assert "\\[" in escaped and "\\]" in escaped
    assert "\\," in escaped and "\\;" in escaped
    assert "\\ " in escaped

    with pytest.raises(ValueError):
        escape_ffmpeg_ass_path(tmp_path / "bad\nline.ass")

    # P1.5: trailing backslash in Persian text must be stripped cleanly from Dialogue text
    from persiancraft.compositor.graph import CompositionGraphBuilder
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
    from persiancraft.providers.render.ass_captions import build_ass_subtitles

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="ass_bs", title="آزمون"),
        beats=[BeatSpec(id="b1", index=0, is_hook=True, display_text="سلام", tts_text="سلام")],
    )
    graph = CompositionGraphBuilder().compile(spec, safe_zones_path=CONFIG_DIR / "safe_zones.json")
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=400,
        words=[{"word": "سلام\\", "display_word": "سلام\\", "start_ms": 0, "end_ms": 400}],
    )
    ass_out = build_ass_subtitles(tl, graph)
    d_payload = next(
        line for line in ass_out.splitlines() if line.startswith("Dialogue:")
    ).rsplit(",,", 1)[1]
    assert "\\" not in d_payload and d_payload == "\u202bسلام\u202c"


def test_video_plate_ffmpeg_args_bt709_no_editlist_and_ass_shaping_complex(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.render.cdp_ffmpeg import (
        VideoPlateRenderError,
        build_video_plate_ffmpeg_args,
        resolve_hud_mode,
    )

    assert (
        resolve_hud_mode(
            "auto",
            pictex_available=True,
            chrome_available=True,
        )
        == "pictex_png"
    )
    assert (
        resolve_hud_mode(
            "auto",
            pictex_available=False,
            chrome_available=True,
            has_browser_only_overlays=True,
        )
        == "cdp_transparent"
    )
    # Zero-Chrome default: text/callout/disclosure layers stay ass_only (no Chrome escalation)
    assert (
        resolve_hud_mode(
            "auto",
            pictex_available=False,
            chrome_available=True,
            has_browser_only_overlays=False,
        )
        == "ass_only"
    )
    with pytest.raises(VideoPlateRenderError):
        resolve_hud_mode("skia_pipe")
    with pytest.raises(VideoPlateRenderError):
        resolve_hud_mode("cdp_transparent", chrome_available=False)

    plate = tmp_path / "plate.mp4"
    ass_path = tmp_path / "subs.ass"
    fonts_dir = tmp_path / "fonts"
    hud_png = tmp_path / "hud.png"
    out_mp4 = tmp_path / "out.mp4"

    for mode, extra in (
        ("ass_only", {}),
        ("pictex_png", {"hud_overlays": [{"path": hud_png, "start_ms": 500, "end_ms": 1800}]}),
        ("cdp_transparent", {"hud_pipe_input": True, "hud_pipe_pix_fmt": "png"}),
    ):
        args = build_video_plate_ffmpeg_args(
            [{"path": plate, "duration_ms": 2000, "loop": True}],
            out_mp4,
            width=1080,
            height=1920,
            fps=60,
            audio_path=None,
            audio_stream_copy=False,
            ass_path=ass_path,
            fonts_dir=fonts_dir,
            **extra,
        )
        joined = " ".join(args)
        assert "-use_editlist" not in args, mode
        assert "-protocol_whitelist" in args, mode
        assert "bt709" in args, mode
        assert "yuv420p" in args, mode
        assert "-video_track_timescale" in args and "90000" in args, mode
        assert "+faststart" in args, mode
        assert "subtitles=" not in joined, mode
        assert "ass=filename=" in joined and ":shaping=complex" in joined, mode
        assert ":fontsdir=" in joined, mode
        if mode == "pictex_png":
            assert (
                "overlay=0:0:format=auto:eof_action=repeat:enable='between(t,0.500,1.800)'"
                in joined
            )
            assert "-loop" not in args
        if mode == "cdp_transparent":
            assert "image2pipe" in args and "png" in args and "pipe:0" in args


@pytest.mark.skipif(
    FFMPEG_BIN is None or FFPROBE_BIN is None, reason="ffmpeg/ffprobe required for plate QA test"
)
def test_execute_video_plate_render_real_ffmpeg_passes_media_qa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.pipeline.media_qa import MediaExpectations, run_media_qa
    from persiancraft.providers.render import cdp_ffmpeg as cdp_mod
    from persiancraft.providers.render.cdp_ffmpeg import (
        Chrome158CdpFfmpegBackend,
        VideoPlateRenderError,
        build_video_plate_ffmpeg_args,
        validate_video_plate_beats,
    )

    assert FFMPEG_BIN is not None and FFPROBE_BIN is not None
    assets_root = tmp_path / "assets"
    plates_dir = assets_root / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    plate_path = plates_dir / "shot_01.mp4"
    audio_path = tmp_path / "voice.wav"
    fonts_dir = tmp_path / "fonts:1"
    fonts_dir.mkdir(parents=True, exist_ok=True)

    # Generate 1.5s synthetic bt709 plate & 1.5s 48kHz stereo non-silent audio
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#224466:s=540x960:r=30:d=1.5",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            str(plate_path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=1.5",
            "-ac",
            "2",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )

    bundle = {
        "project_id": "plate_qa_test",
        "canvas": {
            "width": 540,
            "height": 960,
            "fps": 30,
            "total_duration_ms": 1500,
            "safe_zone_profile": "triple_safe",
            "safe_area": {"x": 25, "y": 190, "width": 420, "height": 520},
        },
        "beats": [
            {
                "id": "b1",
                "index": 0,
                "visual_mode": "video_plate",
                "start_ms": 0,
                "end_ms": 1500,
                "target_duration_ms": 1500,
                "asset_refs": ["plates/shot_01.mp4"],
                "scene_props": {
                    "video_plate_url": "/assets/plates/shot_01.mp4",
                    "hud_mode": "ass_only",
                },
            }
        ],
        "word_timeline": {
            "version": "1.0",
            "source_aligner": "test",
            "total_duration_ms": 1500,
            "words": [
                {
                    "word": "سلام",
                    "display_word": "سلام",
                    "start_ms": 100,
                    "end_ms": 600,
                    "beat_id": "b1",
                },
                {
                    "word": "33,100 PSI",
                    "display_word": "33,100 PSI",
                    "start_ms": 600,
                    "end_ms": 1300,
                    "beat_id": "b1",
                },
            ],
        },
        "theme_pack": {"captions": {"font_caption": "Sans"}},
    }
    out_mp4 = tmp_path / "render" / "plate_out.mp4"
    backend = Chrome158CdpFfmpegBackend()
    res = backend.execute_video_plate_render(
        bundle,
        out_mp4,
        audio_path=audio_path,
        assets_root=assets_root,
        fonts_dir=fonts_dir,
    )
    assert Path(res["output_mp4"]).is_file()
    assert res["bytes"] > 0
    assert res["hud_mode"] == "ass_only"

    receipt = run_media_qa(
        out_mp4,
        MediaExpectations(
            width=540,
            height=960,
            fps=30.0,
            duration_s=1.5,
            require_audio=True,
            target_lufs=None,
        ),
        ffmpeg_bin=FFMPEG_BIN,
        ffprobe_bin=FFPROBE_BIN,
    )
    assert receipt["verdict"] == "PASS", receipt["checks"]
    assert receipt["probe"]["pix_fmt"] == "yuv420p"
    cs_proc = subprocess.run(  # noqa: S603
        [
            FFPROBE_BIN,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=color_space",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(out_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert cs_proc.stdout.strip() == "bt709"

    # Also test pictex_png timed transparent unscaled 200x200 HUD PNG overlay via real FFmpeg
    hud_dir = assets_root / "hud"
    hud_dir.mkdir(parents=True, exist_ok=True)
    hud_png = hud_dir / "callout.png"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red@0.5:s=200x200:d=0.1,format=rgba",
            "-frames:v",
            "1",
            str(hud_png),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    bundle_hud = json.loads(json.dumps(bundle))
    bundle_hud["beats"][0]["scene_props"] = {
        "video_plate_url": "/assets/plates/shot_01.mp4",
        "hud_png_ref": "/assets/hud/callout.png",
        "hud_mode": "auto",
    }
    hud_mp4 = tmp_path / "render" / "plate_hud.mp4"
    res_hud = backend.execute_video_plate_render(
        bundle_hud,
        hud_mp4,
        audio_path=audio_path,
        assets_root=assets_root,
        fonts_dir=fonts_dir,
    )
    assert res_hud["hud_mode"] == "pictex_png"
    assert Path(res_hud["output_mp4"]).is_file() and res_hud["bytes"] > 0

    # P1.4: short 0.8s video with loop=False on 1.5s beat freeze-holds (~1.5s),
    # and still PNG with loop=False outputs full 1.5s (not 1 frame!)
    short_vid = plates_dir / "short_08.mp4"
    still_png = plates_dir / "still.png"
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#336699:s=320x480:r=30:d=0.8",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(short_vid),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(  # noqa: S603
        [
            FFMPEG_BIN,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=#339966:s=320x480:d=0.1",
            "-frames:v",
            "1",
            str(still_png),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    for label, ref in (("short", "plates/short_08.mp4"), ("still", "plates/still.png")):
        b_no_loop = json.loads(json.dumps(bundle))
        b_no_loop["beats"][0]["asset_refs"] = [ref]
        b_no_loop["beats"][0]["scene_props"] = {
            "video_plate_url": ref,
            "plate_loop": False,
        }
        out_nl = tmp_path / "render" / f"no_loop_{label}.mp4"
        backend.execute_video_plate_render(
            b_no_loop, out_nl, audio_path=audio_path, assets_root=assets_root, fonts_dir=fonts_dir
        )
        dur_nl = float(
            subprocess.run(  # noqa: S603
                [
                    FFPROBE_BIN,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(out_nl),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            ).stdout.strip()
        )
        assert dur_nl >= 1.40, (label, dur_nl)

    # P1.1 / P1.2 / P1.4 + CodeRabbit #2..#8 checks:
    args_r_pad = build_video_plate_ffmpeg_args(
        [{"path": plate_path, "duration_ms": 1500, "in_ms": 0, "out_ms": 900, "loop": False}],
        tmp_path / "render" / "pad_out.mp4",
        width=540,
        height=960,
        fps=60,
        audio_path=None,
    )
    joined_args = " ".join(args_r_pad)
    assert "-r 60" in joined_args
    assert "tpad=stop_mode=clone:stop_duration=1.500,trim=end_frame=90" in joined_args
    assert "-t 1.500 -i anullsrc=" in joined_args

    # Bounded clip (plate_out_ms set) NEVER loops even with default plate_loop=True -> reject EOF
    b_past_eof_bounded = json.loads(json.dumps(bundle))
    b_past_eof_bounded["beats"][0]["scene_props"] = {
        "video_plate_url": "plates/short_08.mp4",
        "plate_in_ms": 1200,
        "plate_out_ms": 2000,
    }
    with pytest.raises(VideoPlateRenderError) as err_eof2:
        validate_video_plate_beats(b_past_eof_bounded["beats"], assets_root=assets_root)
    assert err_eof2.value.code == "video_plate_invalid"

    # Past-EOF plate_in_ms on non-looping clip rejected via ffprobe
    b_past_eof = json.loads(json.dumps(bundle))
    b_past_eof["beats"][0]["scene_props"] = {
        "video_plate_url": "plates/short_08.mp4",
        "plate_in_ms": 1200,
        "plate_loop": False,
    }
    with pytest.raises(VideoPlateRenderError) as err_eof:
        validate_video_plate_beats(b_past_eof["beats"], assets_root=assets_root)
    assert err_eof.value.code == "video_plate_invalid"

    # Zero-Chrome video_plate layering: disclosures & watermarks stay libass/PNG (no Chrome!)
    with monkeypatch.context() as mp:
        mp.setattr(cdp_mod, "resolve_chrome_binary", lambda: None)
        for bad_props in (
            {"video_plate_url": "plates/shot_01.mp4", "hud_mode": "skia_pipe"},
            {"video_plate_url": "plates/shot_01.mp4", "hud_mode": "cdp_transparent"},
            {"video_plate_url": "plates/shot_01.mp4", "hud_png_ref": "plates/shot_01.mp4"},
            {"video_plate_url": "plates/shot_01.mp4", "plate_in_ms": 500, "plate_out_ms": 400},
        ):
            b_err = json.loads(json.dumps(bundle))
            b_err["beats"][0]["scene_props"] = bad_props
            with pytest.raises(VideoPlateRenderError) as err_i:
                backend.execute_video_plate_render(
                    b_err, tmp_path / "render" / "err.mp4", assets_root=assets_root
                )
            assert err_i.value.code == "video_plate_invalid", bad_props

        # Required ad_disclosure renders via libass BorderStyle=3 pill even WITHOUT Chrome!
        b_auto_ov = json.loads(json.dumps(bundle["beats"]))
        b_auto_ov[0]["scene_props"] = {"video_plate_url": "/assets/plates/shot_01.mp4"}
        b_disc_with_png = json.loads(json.dumps(b_auto_ov))
        b_disc_with_png[0]["scene_props"]["hud_png_ref"] = "hud/callout.png"
        _s_disc, ov_disc, mode_disc = validate_video_plate_beats(
            b_disc_with_png,
            assets_root=assets_root,
            composition_layers=[
                {"id": "ad_disclosure", "layer_type": "ad_disclosure", "enabled": True}
            ],
        )
        assert mode_disc == "pictex_png"
        assert len(ov_disc) == 1

        # Required custom_html overlay still requires Chrome (cdp_transparent)
        with pytest.raises(VideoPlateRenderError) as err_html:
            validate_video_plate_beats(
                b_auto_ov,
                assets_root=assets_root,
                composition_layers=[
                    {
                        "id": "custom_widget",
                        "layer_type": "custom_html",
                        "enabled": True,
                        "required": True,
                    }
                ],
            )
        assert err_html.value.code == "video_plate_invalid"

    # Even with Chrome available, brand_watermark + hud_png stays Zero-Chrome pictex_png!
    with monkeypatch.context() as mp:
        mp.setattr(cdp_mod, "resolve_chrome_binary", lambda: Path("/usr/bin/true"))
        _segs, ov_both, zero_chrome_mode = validate_video_plate_beats(
            b_disc_with_png,
            assets_root=assets_root,
            composition_layers=[
                {"id": "brand_watermark", "layer_type": "brand_watermark", "enabled": True}
            ],
        )
        assert zero_chrome_mode == "pictex_png"
        assert len(ov_both) == 1

    # Real-FFmpeg render with disclosure + watermark emits BorderStyle=3 DisclosurePill in ASS
    b_zero_chrome = json.loads(json.dumps(bundle))
    b_zero_chrome["beats"][0]["scene_props"] = {"video_plate_url": "/assets/plates/shot_01.mp4"}
    b_zero_chrome["composition_graph"] = {
        "width": 540,
        "height": 960,
        "fps": 30,
        "layers": [
            {
                "id": "ad_disclosure",
                "layer_type": "sponsor_banner",
                "enabled": True,
                "text": "محتوای حمایتی",
                "time_window": {"start_ms": 0, "end_ms": 1500},
            },
            {
                "id": "brand_watermark",
                "layer_type": "watermark",
                "enabled": True,
                "text": "@persiancraft",
                "time_window": {"start_ms": 0, "end_ms": 1500},
            },
        ],
    }
    zc_mp4 = tmp_path / "render" / "zero_chrome_disc.mp4"
    res_zc = backend.execute_video_plate_render(
        b_zero_chrome, zc_mp4, audio_path=audio_path, assets_root=assets_root, fonts_dir=fonts_dir
    )
    assert res_zc["hud_mode"] == "ass_only"
    assert res_zc["ass_path"] is not None
    ass_written = Path(res_zc["ass_path"]).read_text(encoding="utf-8")
    assert "Style: DisclosurePill," in ass_written and ",3,10,0," in ass_written
    assert "Style: OverlayPill," in ass_written
    assert "محتوای حمایتی" in ass_written
    assert zc_mp4.is_file() and zc_mp4.stat().st_size > 0

    # Offline worker CLI entrypoint (_main_cli) succeeds without Settings() secrets
    cli_bundle = tmp_path / "cli_bundle.json"
    cli_out = tmp_path / "render" / "cli_out.mp4"
    cli_bundle.write_text(json.dumps(bundle), encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setenv("PERSIANCRAFT_ASSETS_ROOT", str(assets_root))
        rc = cdp_mod._main_cli(
            ["--bundle", str(cli_bundle), "--output", str(cli_out), "--audio", str(audio_path)]
        )
    assert rc == 0 and cli_out.is_file() and cli_out.stat().st_size > 0

    b_mixed = json.loads(json.dumps(bundle))
    b_mixed["beats"].append({"id": "b2", "index": 1, "visual_mode": "vector_motion"})
    with pytest.raises(VideoPlateRenderError) as err_mix:
        backend.execute_video_plate_render(
            b_mixed, tmp_path / "render" / "mixed.mp4", assets_root=assets_root
        )
    assert err_mix.value.code == "video_plate_invalid"

    # Missing / escaping plate fails loudly (never silent fallback)
    bad_bundle = json.loads(json.dumps(bundle))
    bad_bundle["beats"][0]["scene_props"]["video_plate_url"] = "../outside.mp4"
    bad_bundle["beats"][0]["asset_refs"] = []
    with pytest.raises(VideoPlateRenderError) as exc_info:
        backend.execute_video_plate_render(
            bad_bundle, tmp_path / "render" / "bad.mp4", assets_root=assets_root
        )
    assert exc_info.value.code == "video_plate_invalid"


@pytest.mark.skipif(NODE_BIN is None, reason="node binary not installed")
def test_cdp_pipe_transparent_flag_sets_png_and_alpha_zero() -> None:
    assert NODE_BIN is not None
    script = f"""
import assert from "node:assert/strict";
import {{ parseCliArgs }} from {json.dumps(CDP_PIPE_MJS.as_uri())};

const parsed = parseCliArgs([
  "--bundle", "b.json",
  "--output", "out.mp4",
  "--transparent",
]);
assert.equal(parsed.transparent, true);
assert.equal(parsed.frameFormat, "png");
assert.throws(
  () =>
    parseCliArgs([
      "--bundle",
      "b.json",
      "--output",
      "out.mp4",
      "--transparent",
      "--frame-format",
      "jpeg",
    ]),
  /jpeg/i,
);
assert.throws(
  () =>
    parseCliArgs([
      "--bundle",
      "b.json",
      "--output",
      "preview.jpg",
      "--transparent",
      "--preview-frames",
      "0",
    ]),
  /jpeg/i,
);
"""
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    src = CDP_PIPE_MJS.read_text(encoding="utf-8")
    assert "Emulation.setDefaultBackgroundColorOverride" in src
    assert "Page.addScriptToEvaluateOnNewDocument" in src
    assert "__SC_TRANSPARENT_HUD__" in src
    assert "a: 0" in src

    stage_html = (REPO_ROOT / "renderer" / "templates" / "stage.html").read_text(encoding="utf-8")
    kinetic_mjs = (REPO_ROOT / "renderer" / "scenes" / "kinetic_typo.mjs").read_text(
        encoding="utf-8"
    )
    assert "__SC_TRANSPARENT_HUD__" in stage_html and "transparentHud" in stage_html
    assert "TRANSPARENT_SAFE_SCENES" in stage_html
    assert "isTransparentHud" in kinetic_mjs


def test_cutaway_studio_theme_v2_and_cutaway_explainer_capsule_and_gate1_clean() -> None:
    from persiancraft.core.capsules import load_genre_capsule
    from persiancraft.core.themes import load_theme_pack

    theme = load_theme_pack("cutaway_studio", CONFIG_DIR)
    assert theme["schema_version"] == "2.0"
    assert theme["source_schema_version"] == "2.0"
    assert theme["family"] == "technical_cutaway"
    assert "Vazirmatn" in theme["captions"]["font_caption"]
    assert "Lalezar" in theme["captions"]["font_headline"]

    capsule = load_genre_capsule("cutaway_explainer", CONFIG_DIR)
    assert capsule.default_style_pack_id == "cutaway_studio"
    assert capsule.default_safe_zone_profile == "triple_safe"
    assert capsule.default_tone_id == "conversational_tehrani"
    assert capsule.beat_structure_hints == [
        "myth_bust_hook",
        "anatomy_cutaway",
        "energy_trigger",
        "force_metric",
        "mechanism_cycle",
        "reset_loop",
    ]

    # Gate 1: zero subject terms anywhere in persiancraft/, renderer/, scripts/, config/
    subject_terms = re.compile(r"\b(9mm|parabellum|cartridge)\b", re.IGNORECASE)
    bullet_term = re.compile(r"\bbullet\b", re.IGNORECASE)
    for folder in ("persiancraft", "renderer", "scripts", "config"):
        root = REPO_ROOT / folder
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in {
                ".py",
                ".mjs",
                ".js",
                ".html",
                ".css",
                ".json",
                ".md",
            }:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            assert not subject_terms.search(text), f"Subject leak in {p}"
            if p.resolve() not in {
                (
                    REPO_ROOT / "persiancraft" / "providers" / "director" / "adapters.py"
                ).resolve(),
                (
                    REPO_ROOT / "persiancraft" / "providers" / "persian_nlp" / "adapters.py"
                ).resolve(),
                (REPO_ROOT / "persiancraft" / "agent_docs" / "video_md.md").resolve(),
            }:
                assert not bullet_term.search(text), f"Unexpected 'bullet' term in {p}"


async def test_runner_dispatches_video_plate_and_rejects_unsafe_plate_before_tts(
    tmp_path: Path,
) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.pipeline.runner import (
        ModularPipelineRunner,
        PipelineExecutionError,
        PipelineRunOptions,
    )

    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )
    container = build_container(settings)
    runner = ModularPipelineRunner(container)
    try:
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="plate_bad_path", title="آزمون پلیت"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    display_text="تست",
                    tts_text="تست.",
                    visual_mode="video_plate",
                    scene_type="kinetic_typo",
                    scene_props={"video_plate_url": "../escape.mp4"},
                )
            ],
        )
        container.db.upsert_project(
            project_id=spec.project_meta.id,
            title=spec.project_meta.title,
            status=spec.project_meta.status.value,
            spec_json=json.dumps(spec.model_dump(mode="json"), ensure_ascii=False),
        )
        tts_calls = {"count": 0}

        def _synth(*_a: Any, **_kw: Any) -> dict[str, Any]:
            import io
            import wave

            tts_calls["count"] += 1
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(48000)
                wf.writeframes(b"\x01\x00" * 48000)
            return {
                "audio_bytes": buf.getvalue(),
                "ext": "wav",
                "credits_spent": 1,
                "alignment": {
                    "characters": list("تست"),
                    "character_start_times_seconds": [0.0, 0.2, 0.4],
                    "character_end_times_seconds": [0.2, 0.4, 0.8],
                },
            }

        with pytest.raises(PipelineExecutionError) as exc_info:
            await runner.run(
                "plate_bad_path",
                PipelineRunOptions(dry_run=True, require_hero_approval=False),
                synthesizer=_synth,
            )
        assert exc_info.value.code == "media_validation_failed"
        assert tts_calls["count"] == 0

        # Non-string hud_anchors_json also rejected pre-TTS
        spec_bad_anchor = ProjectSpecV1(
            project_meta=ProjectMeta(id="plate_bad_anchor", title="آزمون لنگر"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    display_text="تست",
                    tts_text="تست.",
                    visual_mode="video_plate",
                    scene_type="kinetic_typo",
                    asset_refs=["plates/a.mp4"],
                    scene_props={
                        "video_plate_url": "plates/a.mp4",
                        "hud_anchors_json": {"bad": 1},
                    },
                )
            ],
        )
        container.db.upsert_project(
            project_id=spec_bad_anchor.project_meta.id,
            title=spec_bad_anchor.project_meta.title,
            status=spec_bad_anchor.project_meta.status.value,
            spec_json=json.dumps(spec_bad_anchor.model_dump(mode="json"), ensure_ascii=False),
        )
        with pytest.raises(PipelineExecutionError) as exc_anchor:
            await runner.run(
                "plate_bad_anchor",
                PipelineRunOptions(dry_run=True, require_hero_approval=False),
                synthesizer=_synth,
            )
        assert exc_anchor.value.code == "media_validation_failed"
        assert tts_calls["count"] == 0

        # Live execute_render=False AND execute_render=True with missing plate on disk ->
        # fails pre-TTS with video_plate_invalid (even if FFmpeg/Chrome healthcheck would fail)
        spec_missing = ProjectSpecV1(
            project_meta=ProjectMeta(id="plate_missing_file", title="آزمون پلیت غایب"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    display_text="تست",
                    tts_text="تست.",
                    visual_mode="video_plate",
                    scene_type="kinetic_typo",
                    asset_refs=["plates/missing.mp4"],
                    scene_props={"video_plate_url": "plates/missing.mp4"},
                )
            ],
        )
        container.db.upsert_project(
            project_id=spec_missing.project_meta.id,
            title=spec_missing.project_meta.title,
            status=spec_missing.project_meta.status.value,
            spec_json=json.dumps(spec_missing.model_dump(mode="json"), ensure_ascii=False),
        )
        for exec_flag in (False, True):
            with pytest.raises(PipelineExecutionError) as exc_live:
                await runner.run(
                    "plate_missing_file",
                    PipelineRunOptions(
                        dry_run=False,
                        execute_render=exec_flag,
                        expected_max_credits=100,
                        require_hero_approval=False,
                    ),
                    synthesizer=_synth,
                )
            assert exc_live.value.code == "video_plate_invalid"
            assert tts_calls["count"] == 0

        # Split-worker execute_render=False with hud_mode="cdp_transparent" does NOT fail locally
        # without Chrome (passes pre-TTS runtime check when asset exists).
        from persiancraft.providers.render.cdp_ffmpeg import validate_video_plate_beats

        (settings.resolved_assets_dir() / "plates").mkdir(parents=True, exist_ok=True)
        (settings.resolved_assets_dir() / "plates" / "valid_split.mp4").write_bytes(b"MP4DATA")
        _s, _o, split_hud = validate_video_plate_beats(
            [
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "target_duration_ms": 1500,
                    "scene_props": {
                        "video_plate_url": "plates/valid_split.mp4",
                        "hud_mode": "cdp_transparent",
                    },
                }
            ],
            assets_root=settings.resolved_assets_dir(),
            require_local_hud_runtime=False,
        )
        assert split_hud == "cdp_transparent"
    finally:
        await container.aclose()


def test_video_plate_cumulative_frame_accounting_zero_drift(tmp_path: Path) -> None:
    """Cumulative frame accounting eliminates rounding drift across fractional beat durations."""
    from persiancraft.providers.render.cdp_ffmpeg import build_video_plate_ffmpeg_args

    plate = tmp_path / "p.mp4"
    plate.write_bytes(b"MP4")
    # At 30fps: naive round(1010*0.03)=30, round(1010*0.03)=30, round(980*0.03)=29 -> 89 frames!
    # Cumulative: cum=[1010,2020,3000] -> target=[30,61,90] -> seg_frames=[30,31,29] -> 90 exact!
    args = build_video_plate_ffmpeg_args(
        [
            {"path": plate, "duration_ms": 1010, "in_ms": 0, "out_ms": None, "loop": True},
            {"path": plate, "duration_ms": 1010, "in_ms": 0, "out_ms": None, "loop": True},
            {"path": plate, "duration_ms": 980, "in_ms": 0, "out_ms": None, "loop": True},
        ],
        tmp_path / "out.mp4",
        width=540,
        height=960,
        fps=30,
    )
    joined = " ".join(args)
    assert "fps=30,trim=end_frame=30,setpts=PTS-STARTPTS[vseg0]" in joined
    assert "fps=30,trim=end_frame=31,setpts=PTS-STARTPTS[vseg1]" in joined
    assert "fps=30,trim=end_frame=29,setpts=PTS-STARTPTS[vseg2]" in joined


def test_cdp_transparent_filters_system_rtl_captions_when_ass_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When ASS burns captions, cdp_transparent bundle strips system_rtl_captions."""
    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    plate_file = assets / "plates" / "b1.mp4"
    plate_file.write_bytes(b"MP4")
    out_mp4 = tmp_path / "render" / "final.mp4"

    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: Path("/usr/bin/chrome"))
    monkeypatch.setattr(
        cdp_ffmpeg.Chrome158CdpFfmpegBackend,
        "_resolve_cdp_pipe_script",
        staticmethod(lambda: CDP_PIPE_MJS),
    )

    seen_cdp_bundles: list[dict[str, Any]] = []

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            self.returncode = 0
            self.stdout = None
            self.stderr = None
            self.stdin = None
            if "--transparent" in cmd:
                b_idx = cmd.index("--bundle") + 1
                seen_cdp_bundles.append(json.loads(Path(cmd[b_idx]).read_text(encoding="utf-8")))

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        if "-o" not in cmd and str(out_mp4) in cmd:
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4.write_bytes(b"FAKE_MP4")
        return _FakeProc(cmd)

    monkeypatch.setattr(cdp_ffmpeg.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(
        cdp_ffmpeg.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="1.500\n", stderr=""),
    )

    client = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    bundle = {
        "canvas": {"width": 540, "height": 960, "fps": 30},
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1500,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/b1.mp4",
                    "hud_mode": "cdp_transparent",
                },
            }
        ],
        "composition_graph": {
            "layers": [
                {"id": "system_rtl_captions", "enabled": True},
                {"id": "hud_overlay", "enabled": True},
            ]
        },
        "word_timeline": {"words": [{"word": "سلام", "start_ms": 0, "end_ms": 500}]},
    }
    client.execute_video_plate_render(bundle, out_mp4, assets_root=assets)
    assert len(seen_cdp_bundles) == 1
    layer_ids = [ly["id"] for ly in seen_cdp_bundles[0]["composition_graph"]["layers"]]
    assert layer_ids == ["hud_overlay"]
    orig_bundle = json.loads((out_mp4.parent / "render_bundle.json").read_text(encoding="utf-8"))
    assert [ly["id"] for ly in orig_bundle["composition_graph"]["layers"]] == [
        "system_rtl_captions",
        "hud_overlay",
    ]


def test_skia_pipe_placeholder_removed_and_rejected(
    tmp_path: Path,
) -> None:
    """Placeholder red-rectangle _stream_skia_hud_frames is removed; skia_pipe rejected."""
    from persiancraft.providers.render import cdp_ffmpeg

    assert not hasattr(cdp_ffmpeg, "_stream_skia_hud_frames")
    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "plates" / "b1.mp4").write_bytes(b"MP4")
    beats = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 1000,
            "visual_mode": "video_plate",
            "scene_props": {
                "video_plate_url": "plates/b1.mp4",
                "hud_mode": "skia_pipe",
            },
        }
    ]
    with pytest.raises(cdp_ffmpeg.VideoPlateRenderError, match="Unsupported hud_mode"):
        cdp_ffmpeg.validate_video_plate_beats(
            beats,
            assets_root=assets,
        )


@pytest.mark.asyncio
async def test_align_all_blocks_assigns_per_word_beat_id_across_multibeat_block(
    tmp_path: Path,
) -> None:
    """Multi-beat audio blocks propagate exact owning beat_id & speaker_id per word."""
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import (
        BeatSpec,
        ProjectMeta,
        ProjectSpecV1,
        WordTimelineV1,
        WordTiming,
    )
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.pipeline.runner import ModularPipelineRunner

    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )
    container = build_container(settings)
    try:
        runner = ModularPipelineRunner(container)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="multibeat_align", title="آزمون بلاک"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    speaker_id="host",
                    display_text="سلام دنیا",
                    tts_text="سلام دنیا",
                ),
                BeatSpec(
                    id="b2",
                    index=1,
                    speaker_id="expert",
                    display_text="نکته دقیق علمی",
                    tts_text="نکته دقیق علمی",
                ),
            ],
        )

        class _StubAligner:
            manifest = type("_M", (), {"id": "stub_aligner"})()

            def align(
                self,
                _audio_path: Path,
                display_text: str,
                **_kwargs: Any,
            ) -> WordTimelineV1:
                toks = display_text.split()
                return WordTimelineV1(
                    source_aligner="stub_aligner",
                    total_duration_ms=len(toks) * 200,
                    words=[
                        WordTiming(
                            word=tok,
                            display_word=tok,
                            start_ms=idx * 200,
                            end_ms=(idx + 1) * 200,
                            beat_id=None,
                            speaker_id="",
                        )
                        for idx, tok in enumerate(toks)
                    ],
                )

        tl = runner._align_all_blocks(
            "multibeat_align",
            spec,
            [{"block_index": 0, "beat_ids": ["b1", "b2"], "audio_path": None}],
            _StubAligner(),
        )
        assert [(w.word, w.beat_id, w.speaker_id) for w in tl.words] == [
            ("سلام", "b1", "host"),
            ("دنیا", "b1", "host"),
            ("نکته", "b2", "expert"),
            ("دقیق", "b2", "expert"),
            ("علمی", "b2", "expert"),
        ]
    finally:
        await container.aclose()


def test_pr48_r2_video_plate_render_preserves_caller_bundle_and_excludes_ffmpeg_image_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2: execute_video_plate_render preserves caller bundle inode/mode & strips FFmpeg PNGs."""
    import stat

    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "hud").mkdir(parents=True)
    (assets / "plates" / "b1.mp4").write_bytes(b"MP4")
    (assets / "hud" / "wm.png").write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01\xe5'\xde\xfc\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    out_mp4 = tmp_path / "render" / "final.mp4"
    caller_bundle = tmp_path / "ipc" / "bundle.json"
    caller_bundle.parent.mkdir(parents=True)

    bundle = {
        "render_backend": "video_plate",
        "canvas": {"width": 540, "height": 960, "fps": 30, "total_duration_ms": 1000},
        "beats": [
            {
                "id": "b1",
                "start_ms": 0,
                "end_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/b1.mp4",
                    "hud_mode": "cdp_transparent",
                },
            }
        ],
        "composition_graph": {
            "layers": [
                {"id": "wm_logo", "layer_type": "watermark", "asset_ref": "hud/wm.png"},
                {
                    "id": "html_hud",
                    "layer_type": "custom_html",
                    "required": True,
                    "html": "<p>H</p>",
                },
            ]
        },
    }
    raw_bytes = json.dumps(bundle).encode("utf-8")
    caller_bundle.write_bytes(raw_bytes)
    caller_bundle.chmod(0o444)
    st_before = caller_bundle.stat()

    seen_hud_bundles: list[dict[str, Any]] = []
    seen_bundle_args: list[Path] = []

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            self.returncode = 0
            self.stdout = None
            self.stderr = None
            self.stdin = None
            if "--transparent" in cmd:
                b_path = Path(cmd[cmd.index("--bundle") + 1])
                seen_bundle_args.append(b_path)
                seen_hud_bundles.append(json.loads(b_path.read_text(encoding="utf-8")))
            else:
                out_mp4.parent.mkdir(parents=True, exist_ok=True)
                out_mp4.write_bytes(b"FAKE_MP4_DATA")

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return 0

        def poll(self) -> int:
            return 0

    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg.shutil, "which", lambda name: f"/usr/bin/{name}")
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: Path("/usr/bin/chrome"))
        mp.setattr(
            cdp_ffmpeg.Chrome158CdpFfmpegBackend,
            "_resolve_cdp_pipe_script",
            staticmethod(lambda: CDP_PIPE_MJS),
        )
        mp.setattr(cdp_ffmpeg.subprocess, "Popen", lambda cmd, **_kw: _FakeProc(cmd))

        client = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
            Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
        )
        res = client.execute_video_plate_render(
            bundle, out_mp4, bundle_path=caller_bundle, assets_root=assets
        )

    assert res["bundle_path"] == str(caller_bundle.resolve())
    assert len(seen_hud_bundles) == 1
    assert [ly["id"] for ly in seen_hud_bundles[0]["composition_graph"]["layers"]] == ["html_hud"]
    # Temporary HUD bundle cleaned up; read-only caller bundle untouched!
    assert seen_bundle_args and all(not p.exists() for p in seen_bundle_args)
    st_after = caller_bundle.stat()
    assert st_after.st_ino == st_before.st_ino
    assert stat.S_IMODE(st_after.st_mode) == 0o444
    assert caller_bundle.read_bytes() == raw_bytes


def test_pr48_r3_assetless_qr_promo_browser_hud_and_contact_sheet_seek_clamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #48 R3/R4 (#6, #9, #10): Assetless qr_promo is explicitly rejected with
    video_plate_invalid (browser HUD does not encode scannable QR codes) while supplied QR PNG
    and ASS stay zero-Chrome; contact-sheet seek probes actual frame timestamps."""
    from persiancraft.core.domain import OverlayLayerType
    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    (assets / "plates").mkdir(parents=True)
    (assets / "hud").mkdir(parents=True)
    png_1x1 = (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDATx\x9cc`\x00\x00"
        b"\x00\x02\x00\x01\xe5'\xde\xfc\x00\x00\x00\x00IEND\xaeB`\x82"
    )
    (assets / "plates" / "bg.png").write_bytes(png_1x1)
    (assets / "hud" / "qr.png").write_bytes(png_1x1)

    qr_assetless = {
        "id": "qr_ad",
        "layer_type": OverlayLayerType.QR_PROMO.value,
        "enabled": True,
        "props": {"qr_target_url": "https://example.com/promo", "caption": "اسکن کن"},
        "time_window": {"start_ms": 0, "end_ms": 2000},
    }
    qr_with_png = {
        "id": "qr_png",
        "layer_type": OverlayLayerType.QR_PROMO.value,
        "enabled": True,
        "asset_ref": "hud/qr.png",
        "props": {"qr_target_url": "https://example.com/promo"},
        "time_window": {"start_ms": 0, "end_ms": 2000},
    }
    sponsor_pill = {
        "id": "sp_top",
        "layer_type": OverlayLayerType.SPONSOR_BANNER.value,
        "enabled": True,
        "props": {"disclosure_text": "حمایتی"},
        "time_window": {"start_ms": 0, "end_ms": 2000},
    }

    # #9a: Assetless qr_promo stays excluded from ASS pills & is NOT treated as valid browser HUD
    lifted: set[str] = set()
    discs, badges = cdp_ffmpeg._extract_ass_pill_events(
        [qr_assetless, sponsor_pill], total_dur_ms=2000, lang="fa", lifted_ids_out=lifted
    )
    assert "qr_ad" not in lifted and "sp_top" in lifted
    assert len(discs) == 1 and len(badges) == 0
    assert cdp_ffmpeg._is_assetless_qr_promo_layer(qr_assetless) is True
    assert cdp_ffmpeg._is_assetless_qr_promo_layer(qr_with_png) is False
    assert cdp_ffmpeg._inspect_browser_only_overlays([qr_assetless]) == (False, False)
    assert cdp_ffmpeg._inspect_browser_only_overlays([qr_with_png, sponsor_pill]) == (False, False)

    beats = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 2000,
            "visual_mode": "video_plate",
            "scene_props": {"video_plate_url": "plates/bg.png"},
        }
    ]
    # #9b: Chrome available -> assetless qr_promo is STILL explicitly rejected;
    #      supplied QR PNG stays fast native pictex_png and sponsor_pill stays ass_only.
    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: Path("/usr/bin/chrome"))
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_with_chrome:
            cdp_ffmpeg.validate_video_plate_beats(
                beats, assets_root=assets, composition_layers=[qr_assetless]
            )
        assert err_with_chrome.value.code == "video_plate_invalid"
        _s2, _o2, png_mode = cdp_ffmpeg.validate_video_plate_beats(
            beats, assets_root=assets, composition_layers=[qr_with_png, sponsor_pill]
        )
        assert png_mode == "pictex_png"
        _s3, _o3, ass_mode = cdp_ffmpeg.validate_video_plate_beats(
            beats, assets_root=assets, composition_layers=[sponsor_pill]
        )
        assert ass_mode == "ass_only"

    # #9c: Chrome unavailable -> assetless qr_promo still rejects with video_plate_invalid;
    #      supplied QR PNG still succeeds on fast native pictex_png path.
    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_no_chrome:
            cdp_ffmpeg.validate_video_plate_beats(
                beats, assets_root=assets, composition_layers=[qr_assetless]
            )
        assert err_no_chrome.value.code == "video_plate_invalid"
        _s4, _o4, png_mode_no_chrome = cdp_ffmpeg.validate_video_plate_beats(
            beats, assets_root=assets, composition_layers=[qr_with_png]
        )
        assert png_mode_no_chrome == "pictex_png"

    # #9d: Contact sheet rejects assetless qr_promo even with Chrome+Node available,
    #      and renders supplied QR PNG cleanly via zero-Chrome native FFmpeg.
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    qr_bundle_assetless = {
        "render_backend": "video_plate",
        "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
        "beats": beats,
        "composition_graph": {
            "width": 360,
            "height": 640,
            "fps": 30,
            "layers": [qr_assetless],
        },
    }
    qr_bundle_png = {
        "render_backend": "video_plate",
        "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
        "beats": beats,
        "composition_graph": {
            "width": 360,
            "height": 640,
            "fps": 30,
            "layers": [qr_with_png],
        },
    }

    def _fake_ff_run(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        out_file = Path(cmd[-1])
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG")
        return 0, "", ""

    with monkeypatch.context() as mp:
        mp.setattr(cdp_ffmpeg.shutil, "which", lambda name: f"/usr/bin/{name}")
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: Path("/usr/bin/chrome"))
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_sheet_qr:
            backend.execute_video_plate_contact_sheet(
                qr_bundle_assetless,
                tmp_path / "qr_assetless.jpg",
                contact_sheet="2x1",
                assets_root=assets,
            )
        assert err_sheet_qr.value.code == "video_plate_invalid"

    with monkeypatch.context() as mp:
        mp.setattr(
            cdp_ffmpeg.shutil,
            "which",
            lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None,
        )
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        mp.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _fake_ff_run)
        qr_sheet_ok = tmp_path / "qr_png_ok.jpg"
        backend.execute_video_plate_contact_sheet(
            qr_bundle_png, qr_sheet_ok, contact_sheet="2x1", assets_root=assets
        )
        assert qr_sheet_ok.is_file()

    # #10: Contact-sheet tile seek uses verified frame timestamps & NEVER clamps < in_ms
    (assets / "plates" / "src60.mp4").write_bytes(b"FAKE60")
    (assets / "plates" / "src30.mp4").write_bytes(b"FAKE30")
    seen_tile_specs: list[list[dict[str, Any]]] = []
    real_sheet_args = cdp_ffmpeg.build_direct_seek_contact_sheet_cmd

    def _spy_sheet_args(tile_specs: list[dict[str, Any]], *args: Any, **kwargs: Any) -> list[str]:
        seen_tile_specs.append([dict(t) for t in tile_specs])
        return real_sheet_args(tile_specs, *args, **kwargs)

    def _fake_probe_frames(
        p: Path, *, start_ms: int, end_ms: int | None = None, **_kw: Any
    ) -> list[int]:
        if Path(p).name == "src60.mp4":
            return [t for t in (966, 983) if t >= start_ms and (end_ms is None or t < end_ms)]
        return [t for t in (933, 966) if t >= start_ms and (end_ms is None or t < end_ms)]

    with monkeypatch.context() as mp:
        mp.setattr(
            cdp_ffmpeg.shutil,
            "which",
            lambda name: f"/usr/bin/{name}" if name in {"ffmpeg", "ffprobe"} else None,
        )
        mp.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)
        mp.setattr(cdp_ffmpeg, "_probe_media_duration_ms", lambda *_a, **_kw: 1000)
        mp.setattr(
            cdp_ffmpeg,
            "_probe_media_video_fps",
            lambda p, *_a, **_kw: 60.0 if Path(p).name == "src60.mp4" else 30.0,
        )
        mp.setattr(cdp_ffmpeg, "_probe_video_frame_timestamps_ms", _fake_probe_frames)
        mp.setattr(cdp_ffmpeg, "build_direct_seek_contact_sheet_cmd", _spy_sheet_args)
        mp.setattr(cdp_ffmpeg, "_run_ffmpeg_subprocess", _fake_ff_run)

        # 60fps 1.0s source on 30fps canvas with [970ms, 1000ms] trim -> decodable at ~983ms!
        bundle_60 = {
            "render_backend": "video_plate",
            "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
            "beats": [
                {
                    "id": "b60",
                    "start_ms": 0,
                    "end_ms": 2000,
                    "visual_mode": "video_plate",
                    "scene_props": {
                        "video_plate_url": "plates/src60.mp4",
                        "plate_in_ms": 970,
                        "plate_out_ms": 1000,
                        "plate_loop": False,
                    },
                }
            ],
        }
        sheet_60 = tmp_path / "sheet_60.jpg"
        backend.execute_video_plate_contact_sheet(
            bundle_60, sheet_60, contact_sheet="2x1", assets_root=assets
        )
        assert sheet_60.is_file()
        assert len(seen_tile_specs) == 1
        for tile in seen_tile_specs[0]:
            assert 0.970 <= float(tile["local_seek_s"]) <= 1.000
            assert float(tile["local_seek_s"]) <= 0.983 + 1e-6

        # 30fps 1.0s source with [980ms, 1000ms] trim (last frame at 966ms < 980ms) -> REJECT!
        bundle_30_bad = {
            "render_backend": "video_plate",
            "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 2000},
            "beats": [
                {
                    "id": "b30",
                    "start_ms": 0,
                    "end_ms": 2000,
                    "visual_mode": "video_plate",
                    "scene_props": {
                        "video_plate_url": "plates/src30.mp4",
                        "plate_in_ms": 980,
                        "plate_out_ms": 1000,
                        "plate_loop": False,
                    },
                }
            ],
        }
        with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_unseekable:
            backend.execute_video_plate_contact_sheet(
                bundle_30_bad,
                tmp_path / "sheet_30_bad.jpg",
                contact_sheet="2x1",
                assets_root=assets,
            )
        assert err_unseekable.value.code == "video_plate_invalid"


def test_resolve_chrome_binary_ignores_inaccessible_playwright_cache_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-root users (CI runner / persiancraft-render) must survive PermissionError on /root."""
    from persiancraft.providers.render import cdp_ffmpeg

    monkeypatch.delenv("PERSIANCRAFT_CHROME_BIN", raising=False)
    monkeypatch.delenv("CHROME_PATH", raising=False)
    monkeypatch.setattr(cdp_ffmpeg.shutil, "which", lambda _name: None)
    # Empty temporary home ensures home Playwright cache cannot short-circuit before system cache.
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    orig_is_dir = Path.is_dir
    checked_system_cache: list[str] = []

    def _deny_root_cache(self: Path) -> bool:
        if str(self) == str(cdp_ffmpeg._PLAYWRIGHT_SYSTEM_CACHE_ROOT):
            checked_system_cache.append(str(self))
            raise PermissionError(13, "Permission denied", str(self))
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", _deny_root_cache)
    res = cdp_ffmpeg.resolve_chrome_binary()
    assert checked_system_cache == [str(cdp_ffmpeg._PLAYWRIGHT_SYSTEM_CACHE_ROOT)]
    assert res is None


def test_pr48_r5_packet_probe_handles_late_video_stream_start_offset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R5 #4: MP4 with a 5-second video stream start_time offset still decodes [70, 110) trim."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        pytest.skip("ffmpeg/ffprobe required")

    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    assets = tmp_path / "assets"
    plates_dir = assets / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    plate_offset = plates_dir / "offset_5s_30fps.mp4"
    proc = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1E40AF:s=320x180:r=30:d=1.0",
            "-output_ts_offset",
            "5.0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(plate_offset),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    probed = cdp_ffmpeg._probe_video_frame_timestamps_ms(
        plate_offset, start_ms=70, end_ms=110, ffprobe_bin=ffprobe
    )
    assert probed is not None and any(70 <= ms < 110 for ms in probed), probed

    monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda *_a, **_kw: None)
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        settings=Settings.model_construct(base_dir=tmp_path, assets_dir=assets)
    )
    bundle = {
        "canvas": {"width": 320, "height": 180, "fps": 30},
        "total_duration_ms": 1000,
        "beats": [
            {
                "id": "b_off",
                "start_ms": 0,
                "end_ms": 1000,
                "visual_mode": "video_plate",
                "scene_props": {
                    "video_plate_url": "plates/offset_5s_30fps.mp4",
                    "plate_in_ms": 70,
                    "plate_out_ms": 110,
                    "plate_loop": False,
                },
            }
        ],
    }
    sheet = tmp_path / "sheet_offset.jpg"
    res = backend.execute_video_plate_contact_sheet(
        bundle, sheet, contact_sheet="2x1", assets_root=assets
    )
    assert Path(res["output_path"]) == sheet
    assert sheet.is_file() and sheet.stat().st_size > 200


def test_pr48_r4_contact_sheet_real_ffmpeg_frame_timestamp_trim_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #48 R4 (#7 & #8): Real FFmpeg/FFprobe regression tests for frame-existence trims:
    1. 31-frame 30fps CFR clip [1000, 1033) -> SUCCEEDS (no false duration-minus-period reject).
    2. 30fps CFR clip [70, 90) -> REJECTED with video_plate_invalid (no frame inside interval).
    3. 30fps CFR clip [70, 110) -> SUCCEEDS (decodes verified 100ms frame inside interval).
    4. 60fps 1.0s clip [970, 1000) -> SUCCEEDS with 0.970 <= seek < 1.000 (983ms frame).
    5. 30fps 1.0s clip [980, 1000) -> REJECTED with video_plate_invalid (last frame at 966.7ms).
    """
    import shutil

    from persiancraft.core.settings import Settings
    from persiancraft.providers.render import cdp_ffmpeg

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin or not ffprobe_bin:
        pytest.skip("ffmpeg/ffprobe unavailable")

    assets = tmp_path / "assets"
    plates_dir = assets / "plates"
    plates_dir.mkdir(parents=True)

    for fname, fps_val, n_frames in (
        ("c31_30fps.mp4", 30, 31),
        ("c30_30fps.mp4", 30, 30),
        ("c60_60fps.mp4", 60, 60),
    ):
        subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=steelblue:s=64x64:r={fps_val}",
                "-frames:v",
                str(n_frames),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(plates_dir / fname),
            ],
            check=True,
        )

    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(
        Settings(env="test", data_dir=tmp_path / "data", assets_dir=assets)
    )
    monkeypatch.setattr(cdp_ffmpeg, "resolve_chrome_binary", lambda: None)

    seen_seeks: list[list[float]] = []
    real_build_cmd = cdp_ffmpeg.build_direct_seek_contact_sheet_cmd

    def _spy_build_cmd(tile_specs: list[dict[str, Any]], *args: Any, **kwargs: Any) -> list[str]:
        seen_seeks.append([float(t["local_seek_s"]) for t in tile_specs])
        return real_build_cmd(tile_specs, *args, **kwargs)

    monkeypatch.setattr(cdp_ffmpeg, "build_direct_seek_contact_sheet_cmd", _spy_build_cmd)

    def _make_bundle(plate_name: str, in_ms: int, out_ms: int) -> dict[str, Any]:
        return {
            "render_backend": "video_plate",
            "canvas": {"width": 160, "height": 280, "fps": 30, "total_duration_ms": 2000},
            "beats": [
                {
                    "id": "b_trim",
                    "start_ms": 0,
                    "end_ms": 2000,
                    "visual_mode": "video_plate",
                    "scene_props": {
                        "video_plate_url": f"plates/{plate_name}",
                        "plate_in_ms": in_ms,
                        "plate_out_ms": out_ms,
                        "plate_loop": False,
                    },
                }
            ],
        }

    # 1. 31-frame 30fps CFR clip [1000, 1033) -> SUCCEEDS (frame exists at PTS 1000ms)
    out_31 = tmp_path / "sheet_31f.jpg"
    backend.execute_video_plate_contact_sheet(
        _make_bundle("c31_30fps.mp4", 1000, 1033),
        out_31,
        contact_sheet="2x1",
        assets_root=assets,
    )
    assert out_31.is_file() and out_31.stat().st_size > 200
    assert seen_seeks[-1] == pytest.approx([1.000, 1.000], abs=1e-3)

    # 2. 30fps CFR clip [70, 90) -> REJECTED (no frame in [70ms, 90ms))
    with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_gap:
        backend.execute_video_plate_contact_sheet(
            _make_bundle("c30_30fps.mp4", 70, 90),
            tmp_path / "sheet_gap.jpg",
            contact_sheet="2x1",
            assets_root=assets,
        )
    assert err_gap.value.code == "video_plate_invalid"

    # 3. 30fps CFR clip [70, 110) -> SUCCEEDS (frame exists at 100ms)
    out_70_110 = tmp_path / "sheet_70_110.jpg"
    backend.execute_video_plate_contact_sheet(
        _make_bundle("c30_30fps.mp4", 70, 110),
        out_70_110,
        contact_sheet="2x1",
        assets_root=assets,
    )
    assert out_70_110.is_file() and out_70_110.stat().st_size > 200
    assert all(0.070 <= s < 0.110 for s in seen_seeks[-1]), seen_seeks[-1]
    assert seen_seeks[-1] == pytest.approx([0.100, 0.100], abs=1e-3)

    # 4. 60fps 1.0s clip [970, 1000) -> SUCCEEDS with 0.970 <= seek < 1.000 (983ms frame)
    out_60 = tmp_path / "sheet_60f.jpg"
    backend.execute_video_plate_contact_sheet(
        _make_bundle("c60_60fps.mp4", 970, 1000),
        out_60,
        contact_sheet="2x1",
        assets_root=assets,
    )
    assert out_60.is_file() and out_60.stat().st_size > 200
    assert all(0.970 <= s < 1.000 for s in seen_seeks[-1]), seen_seeks[-1]
    assert seen_seeks[-1] == pytest.approx([0.983, 0.983], abs=1e-3)

    # 5. 30fps 1.0s clip [980, 1000) -> REJECTED (last frame is at 966.7ms < 980ms)
    with pytest.raises(cdp_ffmpeg.VideoPlateRenderError) as err_tail:
        backend.execute_video_plate_contact_sheet(
            _make_bundle("c30_30fps.mp4", 980, 1000),
            tmp_path / "sheet_tail.jpg",
            contact_sheet="2x1",
            assets_root=assets,
        )
    assert err_tail.value.code == "video_plate_invalid"


