"""Offline zero-spend tests for v7.2 Phase 3: Opt-In Tier-2 Options #2 & #5 ONLY."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core import security as security_mod
from persiancraft.core.domain import (
    BeatSpec,
    CompositionGraphV1,
    JobStage,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    WordTimelineV1,
)
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.pipeline import media_qa
from persiancraft.pipeline.media_qa import (
    MediaExpectations,
    measure_scene_pacing,
    run_media_qa,
)
from persiancraft.providers.audio import master as master_mod
from persiancraft.providers.director.adapters import proofread_draft_beats_batched
from persiancraft.providers.media import adapters as media_adapters_mod
from persiancraft.providers.media.adapters import (
    ArchivalCc0MediaSource,
    ThorVgLottieSidecar,
    pre_tighten_talking_head_video,
    shutdown_archival_dns_executor,
)
from persiancraft.providers.render import cdp_ffmpeg as cdp_mod
from persiancraft.providers.render import pictex_pill as pictex_mod
from persiancraft.providers.render.cdp_ffmpeg import (
    Chrome158CdpFfmpegBackend,
    VideoPlateRenderError,
    build_pictex_pill_ffmpeg_args,
    resolve_caption_renderer,
    resolve_hud_mode,
)
from persiancraft.providers.render.pictex_pill import (
    build_pictex_pill_stream_plan,
    compute_caption_band_rect,
    encode_transparent_rgba_png,
    is_skia_available,
    render_rtl_pill_caption_png,
    stream_pictex_pill_png_pipe,
)


def _make_9x16_graph() -> CompositionGraphV1:
    return CompositionGraphV1(
        project_id="p3_test",
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        fps=60,
        total_duration_ms=3000,
        safe_zone_profile="triple_safe",
        safe_area=RectPx(x=50, y=380, width=840, height=1040),
    )


class _FakeSkiaPaint:
    kStroke_Style = 1

    def __init__(self, **_kwargs: Any) -> None:
        self.kwargs = _kwargs


class _FakeSkiaCanvas:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self._log = log

    def clear(self, color: Any) -> None:
        self._log.append(("clear", color))

    def drawRRect(self, rrect: Any, paint: Any) -> None:
        self._log.append(("drawRRect", rrect, paint))

    def drawSimpleText(self, text: str, x: float, y: float, font: Any, paint: Any) -> None:
        self._log.append(("drawSimpleText", text, x, y))


class _FakeSkiaImage:
    def __init__(self, w: int, h: int) -> None:
        self._png = encode_transparent_rgba_png(w, h)

    def encodeToData(self) -> bytes:
        return self._png


class _FakeSkiaParagraph:
    Height = 42.0

    def __init__(self, log: list[tuple[str, Any]], text: str) -> None:
        self._log = log
        self._text = text

    def layout(self, width: float) -> None:
        self._log.append(("para_layout", width))

    def paint(self, _canvas: Any, x: float, y: float) -> None:
        self._log.append(("para_paint", self._text, x, y))


def _make_fake_skia() -> tuple[Any, list[tuple[str, Any]]]:
    log: list[tuple[str, Any]] = []

    class _FakeTextDirection:
        kRtl = "rtl"

    class _FakeTextAlign:
        kCenter = "center"

    class _FakeParagraphStyle:
        def setTextDirection(self, d: Any) -> None:
            log.append(("setTextDirection", d))

        def setTextAlign(self, a: Any) -> None:
            log.append(("setTextAlign", a))

    class _FakeTextStyle:
        def setFontSize(self, sz: float) -> None:
            log.append(("setFontSize", sz))

        def setColor(self, c: Any) -> None:
            log.append(("setColor", c))

    class _FakeFontCollection:
        def setDefaultFontManager(self, mgr: Any) -> None:
            log.append(("setDefaultFontManager", mgr))

    class _FakeParagraphBuilder:
        def __init__(self) -> None:
            self._buf: list[str] = []

        @classmethod
        def make(cls, _ps: Any, _fc: Any, _unicode: Any) -> _FakeParagraphBuilder:
            assert _unicode == "fake-icu-unicode"
            log.append(("ParagraphBuilder.make", 3))
            return cls()

        def pushStyle(self, _ts: Any) -> None:
            pass

        def addText(self, txt: str) -> None:
            self._buf.append(txt)

        def Build(self) -> _FakeSkiaParagraph:
            return _FakeSkiaParagraph(log, "".join(self._buf))

    class _FakeTextLayout:
        TextDirection = _FakeTextDirection
        TextAlign = _FakeTextAlign
        ParagraphStyle = _FakeParagraphStyle
        TextStyle = _FakeTextStyle
        FontCollection = _FakeFontCollection
        ParagraphBuilder = _FakeParagraphBuilder

    class _FakeSurface:
        def __init__(self, w: int, h: int) -> None:
            self.w = w
            self.h = h
            log.append(("Surface", w, h))

        def getCanvas(self) -> _FakeSkiaCanvas:
            return _FakeSkiaCanvas(log)

        def makeImageSnapshot(self) -> _FakeSkiaImage:
            return _FakeSkiaImage(self.w, self.h)

    class _FakeRect:
        @staticmethod
        def MakeXYWH(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
            return (x, y, w, h)

    class _FakeRRect:
        @staticmethod
        def MakeRectXY(rect: Any, rx: float, ry: float) -> tuple[Any, float, float]:
            return (rect, rx, ry)

    class _FakeICU:
        @staticmethod
        def Make() -> str:
            return "fake-icu-unicode"

    class _FakeUnicodes:
        ICU = _FakeICU

    class _FakeSkia:
        Surface = _FakeSurface
        Paint = _FakeSkiaPaint
        Rect = _FakeRect
        RRect = _FakeRRect
        textlayout = _FakeTextLayout
        Unicodes = _FakeUnicodes

        @staticmethod
        def Color(r: int, g: int, b: int, a: int) -> tuple[int, int, int, int]:
            return (r, g, b, a)

        @staticmethod
        def Color4f(r: float, g: float, b: float, a: float) -> tuple[float, float, float, float]:
            return (r, g, b, a)

        @staticmethod
        def FontMgr() -> str:
            return "fake-font-mgr"

    return _FakeSkia, log


# ---------------------------------------------------------------------------
# 1. Tier-2 Option #2 — Pill Caption Renderer (caption_renderer="pictex_pill")
# ---------------------------------------------------------------------------


def test_pictex_pill_opt_in_zero_overhead_and_single_image2pipe_stream(tmp_path: Path) -> None:
    # Default mode is 'ass' with 0 skia import overhead
    assert resolve_caption_renderer() == "ass"
    assert resolve_caption_renderer("ass") == "ass"
    assert "skia" not in sys.modules
    assert resolve_hud_mode("pictex_png") == "pictex_png"

    with pytest.raises(VideoPlateRenderError):
        resolve_caption_renderer("unknown_mode")
    with pytest.raises(VideoPlateRenderError):
        resolve_caption_renderer("pictex_pill", skia_available=False)
    assert resolve_caption_renderer("pictex_pill", skia_available=True) == "pictex_pill"

    fake_skia, log = _make_fake_skia()
    assert is_skia_available(skia_module=fake_skia) is True

    graph = _make_9x16_graph()
    band = compute_caption_band_rect(graph)
    # Tight-cropped band strictly inside triple_safe safe_area (never full 1080x1920)
    assert band["x"] >= graph.safe_area.x
    assert band["y"] >= graph.safe_area.y
    assert band["x"] + band["width"] <= graph.safe_area.x2
    assert band["y"] + band["height"] <= graph.safe_area.y2
    assert band["height"] < 300

    png_bytes = render_rtl_pill_caption_png(
        "موتور جت مدرن",
        width=band["width"],
        height=band["height"],
        skia_module=fake_skia,
    )
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert ("setTextDirection", "rtl") in log
    assert ("ParagraphBuilder.make", 3) in log
    assert ("Surface", band["width"], band["height"]) in log

    # Safe-area clamping on small 360x360 universal canvas never overflows safe_area
    small_band = compute_caption_band_rect(
        {"width": 360, "height": 360, "safe_area": {"x": 60, "y": 250, "width": 300, "height": 110}}
    )
    assert small_band["y"] >= 250
    assert small_band["y"] + small_band["height"] <= 360
    assert small_band["x"] + small_band["width"] <= 360

    # Empty/short timeline still keeps caption pipe open for full composition total_duration_ms
    empty_plan = build_pictex_pill_stream_plan(
        WordTimelineV1(source_aligner="test", total_duration_ms=1000, words=[]),
        graph,
        fps=60,
        skia_module=fake_skia,
    )
    assert empty_plan["total_frames"] == 180

    # Build deduplicated stream plan: 180 frames at 60fps across 2 unique chunks -> only 2 PNGs
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=3000,
        words=[
            {"word": "فشار", "display_word": "فشار", "start_ms": 0, "end_ms": 500, "beat_id": "b1"},
            {
                "word": "بالا",
                "display_word": "بالا",
                "start_ms": 500,
                "end_ms": 1000,
                "beat_id": "b1",
            },
            {
                "word": "دما",
                "display_word": "دما",
                "start_ms": 1500,
                "end_ms": 2000,
                "beat_id": "b2",
            },
            {
                "word": "زیاد",
                "display_word": "زیاد",
                "start_ms": 2000,
                "end_ms": 2500,
                "beat_id": "b2",
            },
        ],
    )
    plan = build_pictex_pill_stream_plan(
        tl,
        graph,
        fps=60,
        max_words_per_chunk=2,
        skia_module=fake_skia,
    )
    assert plan["total_frames"] == 180
    assert plan["unique_png_count"] == 2

    # Stream all 180 frames into a single in-memory pipe buffer
    buf = io.BytesIO()
    written = stream_pictex_pill_png_pipe(
        plan["frame_spans"],
        total_frames=plan["total_frames"],
        empty_png=plan["empty_png"],
        stream=buf,
    )
    assert written == 180
    assert buf.getvalue().count(b"\x89PNG\r\n\x1a\n") == 180

    # Efficiency invariant: strictly ONE image2pipe stdin input, NEVER 150+ -i PNG arguments
    plate = tmp_path / "plate.mp4"
    plate.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    ff_args = build_pictex_pill_ffmpeg_args(
        [{"path": str(plate), "duration_ms": 3000}],
        tmp_path / "out.mp4",
        band_rect=plan["band_rect"],
        width=1080,
        height=1920,
        fps=60,
        no_audio=True,
    )
    assert ff_args.count("-i") == 2  # 1 video plate + 1 pipe:0 image2pipe
    assert "image2pipe" in ff_args
    assert "pipe:0" in ff_args
    fc = ff_args[ff_args.index("-filter_complex") + 1]
    assert f"overlay={band['x']}:{band['y']}:shortest=1[vpipe]" in fc


# ---------------------------------------------------------------------------
# 2. Tier-2 Option #5 — Micro-Upgrades Bundle (Strictly Opt-In)
# ---------------------------------------------------------------------------


def test_auto_editor_talking_head_pre_tightener_opt_in_and_master_clean(tmp_path: Path) -> None:
    # Permanent deletion invariant: master.py must NEVER be touched for smart pacing
    assert not hasattr(master_mod, "build_smart_pacing_filter")

    raw_video = tmp_path / "talking_head.mp4"
    raw_video.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
    out_video = tmp_path / "tightened.mp4"

    # Disabled by default -> 0 ms no-op
    res_off = pre_tighten_talking_head_video(raw_video, out_video)
    assert res_off["applied"] is False
    assert res_off["reason"] == "disabled"
    assert res_off["output_path"] == raw_video

    # Reject invalid margin / non-video extension
    with pytest.raises(ValueError, match="margin"):
        pre_tighten_talking_head_video(raw_video, out_video, enabled=True, margin="bad;rm")
    bad_ext = tmp_path / "audio.wav"
    bad_ext.write_bytes(b"RIFF")
    with pytest.raises(ValueError, match="video file"):
        pre_tighten_talking_head_video(bad_ext, out_video, enabled=True)

    # Enabled with mocked external auto-editor CLI (0 PyPI deps, shell=False)
    captured_cmds: list[list[str]] = []

    def _fake_runner(
        cmd: list[str], *, check: bool, capture_output: bool, text: bool, timeout: int
    ) -> subprocess.CompletedProcess[str]:
        assert check is False and capture_output is True and text is True and timeout == 300
        captured_cmds.append(list(cmd))
        Path(cmd[cmd.index("--output") + 1]).write_bytes(b"\x00\x00\x00\x18ftypmp42tight")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    res_on = pre_tighten_talking_head_video(
        raw_video,
        out_video,
        enabled=True,
        margin="0.2sec",
        threshold=0.05,
        auto_editor_bin="/usr/local/bin/auto-editor",
        runner=_fake_runner,
    )
    assert res_on["applied"] is True
    assert res_on["output_path"] == out_video.resolve()
    assert out_video.is_file()
    assert captured_cmds[0][0] == "/usr/local/bin/auto-editor"
    assert "--no-open" in captured_cmds[0]

    # Timeout fallback returns original raw_video cleanly
    def _timeout_runner(cmd: list[str], **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=300)

    res_to = pre_tighten_talking_head_video(
        raw_video,
        tmp_path / "to.mp4",
        enabled=True,
        auto_editor_bin="/usr/local/bin/auto-editor",
        runner=_timeout_runner,
    )
    assert res_to["applied"] is False
    assert res_to["output_path"] == raw_video


@pytest.mark.asyncio
async def test_pre_tts_batched_llm_subtitle_proofreader_draft_only_and_security() -> None:
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proof_proj", title="آزمایش ویرایش"),
        beats=[
            BeatSpec(id="b1", index=0, display_text="سلام دنیا", tts_text="سلام دنیا"),
            BeatSpec(id="b2", index=1, display_text="می روم", tts_text="می روم"),
        ],
    )

    # Disabled by default -> 0 calls, identical object
    called = False

    def _should_not_run(batch: list[dict[str, str]]) -> list[dict[str, str]]:
        nonlocal called
        called = True
        return batch

    unchanged, notes_off = await proofread_draft_beats_batched(
        spec, enabled=False, proofreader_fn=_should_not_run
    )
    assert called is False
    assert unchanged is spec
    assert notes_off == []

    # Strictly forbidden outside DRAFT stage (must run before TTS/alignment)
    with pytest.raises(ValueError, match="DRAFT"):
        await proofread_draft_beats_batched(
            spec,
            enabled=True,
            stage=JobStage.ALIGNED,
            proofreader_fn=_should_not_run,
        )

    # Batched single call in DRAFT stage re-runs _repair_beat_text() on modified beats
    batches_seen: list[list[dict[str, str]]] = []

    async def _async_proofreader(batch: list[dict[str, str]]) -> list[dict[str, str]]:
        batches_seen.append(batch)
        return [
            {
                "id": "b1",
                "display_text": "سلام به دنیای مهندسي",
                "tts_text": "سلام به دنیای مهندسي",
            },
            {"id": "b2", "display_text": "می روم خانه", "tts_text": "می روم خانه"},
        ]

    updated, notes = await proofread_draft_beats_batched(
        spec,
        enabled=True,
        stage=JobStage.DRAFT,
        proofreader_fn=_async_proofreader,
    )
    assert len(batches_seen) == 1
    assert len(batches_seen[0]) == 2
    # Arabic yeh (ي) folded to Persian (ی) by _repair_beat_text() re-validation
    assert "مهندسی" in updated.beats[0].display_text
    assert "\u064a" not in updated.beats[0].display_text
    assert notes

    # UTS #55 line-break spoofing from proofreader is rejected fail-closed
    with pytest.raises(SecurityViolationError):
        await proofread_draft_beats_batched(
            spec,
            enabled=True,
            stage=JobStage.DRAFT,
            proofreader_fn=lambda _b: [
                {"id": "b1", "display_text": "بد\u2028متن", "tts_text": "بد"},
                {"id": "b2", "display_text": "خوب", "tts_text": "خوب"},
            ],
        )


@pytest.mark.asyncio
async def test_openverse_wikimedia_cc0_archival_stills_ssrf_and_tasl(tmp_path: Path) -> None:
    # Disabled by default -> 0 network calls
    disabled_src = ArchivalCc0MediaSource(enabled=False)
    assert await disabled_src.search_cc0_stills("turbine") == []
    with pytest.raises(RuntimeError, match="disabled"):
        await disabled_src.download_still("https://example.org/a.png", tmp_path)

    src = ArchivalCc0MediaSource(enabled=True)
    public_resolver = lambda _host: ["93.184.216.34"]  # noqa: E731

    # Mocked Openverse JSON with 1 CC0 + 1 restricted BY-NC + 1 private-IP SSRF URL
    ov_payload = {
        "results": [
            {
                "title": "Jet Turbine Cutaway",
                "creator": "Archival Lab",
                "license": "cc0",
                "url": "https://cdn.openverse.org/img/turbine.png",
                "foreign_landing_url": "https://openverse.org/image/1",
            },
            {
                "title": "Restricted NC Photo",
                "creator": "Someone",
                "license": "by-nc",
                "url": "https://cdn.openverse.org/img/nc.png",
            },
            {
                "title": "SSRF Internal",
                "creator": "Bad",
                "license": "cc0",
                "url": "http://127.0.0.1/secret.png",
            },
            {
                "title": "Malformed URL Syntax",
                "creator": "Bad",
                "license": "cc0",
                "url": "https://[broken/a.png",
            },
        ]
    }
    wm_payload = {
        "query": {
            "pages": {
                "101": {
                    "title": "File:Steam_Engine.jpg",
                    "imageinfo": [
                        {
                            "url": "https://upload.wikimedia.org/wikipedia/commons/steam.jpg",
                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Steam_Engine.jpg",
                            "extmetadata": {
                                "LicenseShortName": {"value": "CC0"},
                                "Artist": {"value": "<b>Museum</b> Archive"},
                            },
                        }
                    ],
                }
            }
        }
    }
    valid_png = encode_transparent_rgba_png(16, 16)

    def _handler(request: httpx.Request) -> httpx.Response:
        host = request.headers.get("host", "")
        if "api.openverse.org" in host:
            return httpx.Response(200, content=json.dumps(ov_payload).encode("utf-8"))
        if "commons.wikimedia.org" in host:
            return httpx.Response(200, content=json.dumps(wm_payload).encode("utf-8"))
        if "redirect.example" in host:
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/internal"})
        if "wav.example" in host:
            return httpx.Response(200, content=b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 36)
        return httpx.Response(200, content=valid_png)

    transport = httpx.MockTransport(_handler)

    ov_hits = await src.search_cc0_stills(
        "turbine", source="openverse", resolver=public_resolver, transport=transport
    )
    assert len(ov_hits) == 1
    assert ov_hits[0]["tasl"]["license_id"] == "CC0-1.0"
    assert ov_hits[0]["tasl"]["title"] == "Jet Turbine Cutaway"

    wm_hits = await src.search_cc0_stills(
        "steam engine", source="wikimedia", resolver=public_resolver, transport=transport
    )
    assert len(wm_hits) == 1
    assert wm_hits[0]["tasl"]["author"] == "Museum Archive"
    assert wm_hits[0]["tasl"]["license_id"] == "CC0-1.0"

    # Download preserves follow_redirects=False (302 blocked as SecurityViolationError)
    with pytest.raises(SecurityViolationError, match="redirect"):
        await src.download_still(
            "https://redirect.example/img.png",
            tmp_path,
            resolver=public_resolver,
            transport=transport,
        )

    # Non-image payloads (e.g. WAV audio disguised as image URL) are rejected fail-closed
    with pytest.raises(SecurityViolationError, match="non-image"):
        await src.download_still(
            "https://wav.example/sound.wav",
            tmp_path,
            resolver=public_resolver,
            transport=transport,
        )

    dl = await src.download_still(
        "https://cdn.openverse.org/img/turbine.png",
        tmp_path,
        resolver=public_resolver,
        transport=transport,
    )
    assert dl["path"].is_file()
    assert dl["mime_type"] == "image/png"


def test_thorvg_pipe_lottie_sidecar_opt_in_zero_chrome(tmp_path: Path) -> None:
    lottie_file = tmp_path / "pulse.json"
    lottie_file.write_text(
        json.dumps({"v": "5.9.0", "fr": 30, "ip": 0, "op": 60, "w": 256, "h": 256, "layers": []}),
        encoding="utf-8",
    )

    # Disabled by default -> 0 subprocess / 0 Chrome
    off = ThorVgLottieSidecar(enabled=False)
    assert off.healthcheck()["uses_chrome"] is False
    assert off.healthcheck()["available"] is False
    assert off.build_thorvg_pipe_overlay_args(lottie_file)["enabled"] is False

    # Enabled with mocked thorvg CLI builds single-pipe image2pipe overlay recipe
    on = ThorVgLottieSidecar(enabled=True, thorvg_bin="/usr/local/bin/thorvg")
    recipe = on.build_thorvg_pipe_overlay_args(
        lottie_file,
        x=80,
        y=420,
        width=200,
        height=200,
        fps=30,
        base_dir=tmp_path,
    )
    assert recipe["available"] is True
    assert recipe["thorvg_cmd"][0] == "/usr/local/bin/thorvg"
    assert "image2pipe" in recipe["ffmpeg_input_args"]
    assert (
        recipe["overlay_filter"] == "[0:v][1:v]overlay=x=80:y=420:shortest=0:eof_action=pass[vtvg]"
    )

    # Documented tvg-lottie2gif CLI uses -r WxH -f fps flags
    gif_cli = ThorVgLottieSidecar(enabled=True, thorvg_bin="/usr/bin/tvg-lottie2gif")
    gif_recipe = gif_cli.build_thorvg_pipe_overlay_args(
        lottie_file, width=200, height=200, fps=30, base_dir=tmp_path
    )
    assert gif_recipe["thorvg_cmd"][:5] == ["/usr/bin/tvg-lottie2gif", "-r", "200x200", "-f", "30"]

    # Traversal escaping base_dir rejected
    outside = tmp_path.parent / "outside_lottie.json"
    with pytest.raises(SecurityViolationError):
        on.validate_lottie_json(outside, base_dir=tmp_path)


def test_pyscenedetect_shot_pacing_audit_opt_in_skip_and_thresholds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_mp4 = tmp_path / "paced.mp4"
    dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    monkeypatch.setattr(
        media_qa,
        "probe_media",
        lambda *_a, **_kw: {
            "width": 1080,
            "height": 1920,
            "fps": 60.0,
            "vcodec": "h264",
            "pix_fmt": "yuv420p",
            "color_space": "bt709",
            "color_primaries": "bt709",
            "color_transfer": "bt709",
            "duration_s": 10.0,
            "video_duration_s": 10.0,
            "has_audio": False,
        },
    )
    monkeypatch.setattr(
        media_qa,
        "measure_video",
        lambda *_a, **_kw: {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0},
    )

    # Default check_scene_pacing=False emits zero scene_pacing checks
    off_receipt = run_media_qa(
        dummy_mp4,
        MediaExpectations(1080, 1920, 60.0, 10.0, target_lufs=None, require_audio=False),
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
    )
    assert all(not c["id"].startswith("scene_pacing") for c in off_receipt["checks"])

    # When scenedetect is not installed, check_scene_pacing=True skips gracefully (verdict PASS)
    monkeypatch.setattr(media_qa.importlib.util, "find_spec", lambda _name: None)
    skip_receipt = run_media_qa(
        dummy_mp4,
        MediaExpectations(
            1080,
            1920,
            60.0,
            10.0,
            target_lufs=None,
            require_audio=False,
            check_scene_pacing=True,
        ),
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
    )
    assert skip_receipt["verdict"] == "PASS"
    skip_check = next(c for c in skip_receipt["checks"] if c["id"] == "scene_pacing")
    assert skip_check["pass"] is True
    assert "skipped:scenedetect_not_installed" in str(skip_check["value"])

    # With mocked PySceneDetect module: measures longest shot and cuts/min deterministically
    class _FakeTimecode:
        def __init__(self, sec: float) -> None:
            self._s = sec

        def get_seconds(self) -> float:
            return self._s

    class _FakeSceneDetect:
        class ContentDetector:
            def __init__(self, threshold: float = 27.0) -> None:
                self.threshold = threshold

        @staticmethod
        def detect(_path: str, _detector: Any) -> list[tuple[_FakeTimecode, _FakeTimecode]]:
            return [
                (_FakeTimecode(0.0), _FakeTimecode(3.0)),
                (_FakeTimecode(3.0), _FakeTimecode(9.0)),
                (_FakeTimecode(9.0), _FakeTimecode(10.0)),
            ]

    pacing = measure_scene_pacing(dummy_mp4, duration_s=10.0, scenedetect_module=_FakeSceneDetect)
    assert pacing["skipped"] is False
    assert pacing["scene_count"] == 3
    assert pacing["cut_count"] == 2
    assert pacing["longest_shot_s"] == 6.0
    assert pacing["cuts_per_minute"] == 12.0

    # Wire mocked measure_scene_pacing into run_media_qa -> fails max_static_shot_s=4.0
    monkeypatch.setattr(media_qa, "measure_scene_pacing", lambda *_a, **_kw: pacing)
    fail_receipt = run_media_qa(
        dummy_mp4,
        MediaExpectations(
            1080,
            1920,
            60.0,
            10.0,
            target_lufs=None,
            require_audio=False,
            check_scene_pacing=True,
            max_static_shot_s=4.0,
            min_cuts_per_minute=18.0,
        ),
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
    )
    assert fail_receipt["verdict"] == "FAIL"
    assert "scene_pacing_max_shot_s" in fail_receipt["failed_ids"]
    assert "scene_pacing_min_cpm" in fail_receipt["failed_ids"]


def test_execute_video_plate_render_pictex_pill_fallbacks_overlays_and_frame_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live execute_video_plate_render in pictex_pill mode preserves:
    1. `timeline` fallback (when `word_timeline` is absent),
    2. `graph` / `canvas` geometry & `safe_area` on 360x360 canvas,
    3. non-caption ASS overlays (`sponsor_banner` + beat `callout_title`) without dup captions,
    4. explicit `target_frames` (`n_frames`) plate frame budget so `shortest=1` never truncates.
    """
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    plate_png = assets_dir / "plate.png"
    plate_png.write_bytes(encode_transparent_rgba_png(360, 360))
    out_mp4 = tmp_path / "out.mp4"

    fake_skia, _log = _make_fake_skia()
    monkeypatch.setattr(pictex_mod, "is_skia_available", lambda **_kw: True)
    monkeypatch.setattr(cdp_mod, "resolve_caption_renderer", lambda _m, **_kw: "pictex_pill")
    orig_build_plan = pictex_mod.build_pictex_pill_stream_plan
    captured_plans: list[dict[str, Any]] = []

    def _wrapped_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["skia_module"] = fake_skia
        plan = orig_build_plan(*args, **kwargs)
        captured_plans.append(plan)
        return plan

    monkeypatch.setattr(pictex_mod, "build_pictex_pill_stream_plan", _wrapped_plan)

    captured_cmds: list[list[str]] = []
    streamed_bytes = bytearray()

    class _CapturingStdin(io.BytesIO):
        def close(self) -> None:
            streamed_bytes.extend(self.getvalue())
            super().close()

    class _FakeFFmpegPopen:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            captured_cmds.append(list(cmd))
            self.stdin = _CapturingStdin()
            self.stderr = io.BytesIO(b"")
            self.returncode: int | None = None
            self.pid = 999999

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            assert timeout is not None and timeout > 0
            out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
            self.returncode = 0
            return 0

    monkeypatch.setattr(cdp_mod.subprocess, "Popen", _FakeFFmpegPopen)
    monkeypatch.setattr(cdp_mod.shutil, "which", lambda _b: "/usr/bin/ffmpeg")

    bundle: dict[str, Any] = {
        "caption_renderer": "pictex_pill",
        "no_audio": True,
        "canvas": {"width": 360, "height": 360, "fps": 60},
        "graph": {
            "safe_area": {"x": 30, "y": 230, "width": 300, "height": 110},
            "layers": [
                {
                    "id": "sponsor_disc",
                    "type": "sponsor_banner",
                    "required": True,
                    "enabled": True,
                    "text": "تبلیغ اسپانسر",
                }
            ],
        },
        "timeline": {
            "source_aligner": "test",
            "total_duration_ms": 1000,
            "words": [
                {"word": "توربین", "display_word": "توربین", "start_ms": 0, "end_ms": 500},
                {"word": "جت", "display_word": "جت", "start_ms": 500, "end_ms": 900},
            ],
        },
        "beats": [
            {
                "id": "b1",
                "visual_mode": "video_plate",
                "duration_ms": 1000,
                "target_frames": 120,
                "asset_refs": ["plate.png"],
                "scene_props": {"callout_title": "نکته کلیدی"},
            }
        ],
    }

    provider = Chrome158CdpFfmpegBackend(Settings())
    res = provider.execute_video_plate_render(
        bundle,
        out_mp4,
        assets_root=assets_dir,
        no_audio=True,
    )
    assert res["hud_mode"] == "pictex_png"
    assert res["ass_path"] is not None
    ass_text = Path(res["ass_path"]).read_text(encoding="utf-8")
    # Non-caption ASS overlays preserved (disclosure + beat callout), captions NOT duplicated.
    assert "تبلیغ اسپانسر" in ass_text
    assert "نکته کلیدی" in ass_text
    assert "توربین" not in ass_text
    assert "جت" not in ass_text

    # Graph safe_area preserved on 360x360 canvas (band inside [230..340], never off-canvas y=380).
    assert len(captured_plans) == 1
    plan = captured_plans[0]
    assert plan["unique_png_count"] == 1
    assert plan["band_rect"]["x"] == 30
    assert 230 <= plan["band_rect"]["y"] < 340
    assert plan["band_rect"]["y"] + plan["band_rect"]["height"] <= 340
    # Explicit target_frames=120 respected even though beat duration_ms=1000@60fps -> 60 frames.
    assert plan["total_frames"] == 120
    assert bytes(streamed_bytes).count(b"\x89PNG\r\n\x1a\n") == 120
    assert any("image2pipe" in arg for arg in captured_cmds[0])


def test_pictex_pill_pipe_enforces_deadline_and_stop_event(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Writer thread must honor stop_event and terminate a non-reading child at deadline."""
    stop = threading.Event()
    stop.set()
    buf = io.BytesIO()
    written = stream_pictex_pill_png_pipe(
        [],
        total_frames=50,
        empty_png=encode_transparent_rgba_png(16, 16),
        stream=buf,
        stop_event=stop,
    )
    assert written == 0

    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    plate_png = assets_dir / "plate.png"
    plate_png.write_bytes(encode_transparent_rgba_png(360, 360))
    out_mp4 = tmp_path / "stalled.mp4"

    # Large non-empty PNG payload (> pipe buffer) ensures synchronous write() would deadlock.
    big_png = b"\x89PNG\r\n\x1a\n" + (b"\x42" * (256 * 1024))
    monkeypatch.setattr(cdp_mod, "resolve_caption_renderer", lambda _m, **_kw: "pictex_pill")
    monkeypatch.setattr(
        pictex_mod,
        "build_pictex_pill_stream_plan",
        lambda *_a, **_kw: {
            "band_rect": {"x": 20, "y": 240, "width": 320, "height": 96},
            "total_frames": 64,
            "fps": 30,
            "empty_png": big_png,
            "frame_spans": [],
            "unique_png_count": 0,
        },
    )
    monkeypatch.setattr(cdp_mod, "_FFMPEG_GRACEFUL_TERMINATE_SECONDS", 0.2)
    monkeypatch.setattr(cdp_mod, "_FFMPEG_POST_KILL_WAIT_SECONDS", 0.5)

    real_popen = subprocess.Popen
    spawned: list[subprocess.Popen[bytes]] = []

    def _stalled_child(_cmd: list[str], **kw: Any) -> subprocess.Popen[bytes]:
        # Real child process that never reads stdin and sleeps 30s unless reaped at deadline.
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kw)
        spawned.append(proc)
        return proc

    monkeypatch.setattr(cdp_mod.subprocess, "Popen", _stalled_child)
    monkeypatch.setattr(cdp_mod.shutil, "which", lambda _b: "/usr/bin/ffmpeg")

    bundle = {
        "caption_renderer": "pictex_pill",
        "no_audio": True,
        "canvas": {"width": 360, "height": 360, "fps": 30},
        "beats": [
            {
                "id": "b1",
                "visual_mode": "video_plate",
                "duration_ms": 1000,
                "asset_refs": ["plate.png"],
            }
        ],
    }
    provider = Chrome158CdpFfmpegBackend(Settings())
    t0 = time.monotonic()
    with pytest.raises(VideoPlateRenderError, match="pictex_pill pipe render failed"):
        provider.execute_video_plate_render(
            bundle,
            out_mp4,
            assets_root=assets_dir,
            no_audio=True,
            timeout_seconds=0.6,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 4.0
    assert len(spawned) == 1
    assert spawned[0].poll() is not None


@pytest.mark.asyncio
async def test_archival_dns_validation_uses_isolated_bounded_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ArchivalCc0MediaSource._is_safe_public_url must use an isolated pool, never shared pools."""

    async def _forbid_to_thread(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("asyncio.to_thread (shared default executor) must not be used")

    monkeypatch.setattr(asyncio, "to_thread", _forbid_to_thread)
    try:
        ok = await ArchivalCc0MediaSource._is_safe_public_url(
            "https://upload.wikimedia.org/sample.png",
            resolver=lambda _h: ["93.184.216.34"],
        )
        bad = await ArchivalCc0MediaSource._is_safe_public_url(
            "https://internal.test/secret.png",
            resolver=lambda _h: ["127.0.0.1"],
        )
        malformed = await ArchivalCc0MediaSource._is_safe_public_url(
            "https://[broken-ipv6/img.png",
            resolver=lambda _h: ["93.184.216.34"],
        )
        assert ok is True
        assert bad is False
        assert malformed is False
        archival_pool = media_adapters_mod._get_archival_dns_executor()
        assert archival_pool is not security_mod._get_dns_executor()
    finally:
        shutdown_archival_dns_executor(wait=True)
        assert media_adapters_mod._ARCHIVAL_DNS_EXECUTOR is None


def test_cdp_transparent_filters_graph_layers_to_prevent_double_watermark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When a bundle supplies `graph.layers` in cdp_transparent mode, FFmpeg-owned image layers
    must be stripped from `graph.layers` in the filtered CDP bundle while keeping browser layers.
    """
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    (assets_dir / "plate.png").write_bytes(encode_transparent_rgba_png(360, 360))
    (assets_dir / "wm.png").write_bytes(encode_transparent_rgba_png(64, 64))
    out_mp4 = tmp_path / "cdp_graph.mp4"
    fake_cdp_script = tmp_path / "cdp_pipe.mjs"
    fake_cdp_script.write_text("// stub\n", encoding="utf-8")

    captured_cdp_bundles: list[dict[str, Any]] = []

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            if "--bundle" in cmd:
                bpath = Path(cmd[cmd.index("--bundle") + 1])
                captured_cdp_bundles.append(json.loads(bpath.read_text(encoding="utf-8")))
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")
            self.returncode = 0
            self.pid = 999998

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
            return 0

    provider = Chrome158CdpFfmpegBackend(Settings())
    monkeypatch.setattr(provider, "_resolve_cdp_pipe_script", lambda: fake_cdp_script)
    monkeypatch.setattr(
        cdp_mod, "_resolve_chrome_binary_compat", lambda _c=None: Path("/usr/bin/ch")
    )
    monkeypatch.setattr(cdp_mod.shutil, "which", lambda b: f"/usr/bin/{b}")
    monkeypatch.setattr(cdp_mod.subprocess, "Popen", _FakeProc)

    bundle: dict[str, Any] = {
        "no_audio": True,
        "canvas": {"width": 360, "height": 360, "fps": 30},
        "graph": {
            "layers": [
                {
                    "id": "brand_wm",
                    "type": "watermark",
                    "enabled": True,
                    "asset_path": "wm.png",
                },
                {
                    "id": "live_widget",
                    "type": "custom_html",
                    "enabled": True,
                    "html": "<div>HUD</div>",
                },
            ]
        },
        "beats": [
            {
                "id": "b1",
                "visual_mode": "video_plate",
                "duration_ms": 1000,
                "asset_refs": ["plate.png"],
                "scene_props": {"hud_mode": "cdp_transparent"},
            }
        ],
    }

    res = provider.execute_video_plate_render(
        bundle,
        out_mp4,
        assets_root=assets_dir,
        no_audio=True,
    )
    assert res["hud_mode"] == "cdp_transparent"
    assert len(captured_cdp_bundles) == 1
    filtered_ids = [ly["id"] for ly in captured_cdp_bundles[0]["graph"]["layers"]]
    assert "brand_wm" not in filtered_ids
    assert "live_widget" in filtered_ids
