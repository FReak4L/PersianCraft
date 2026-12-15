"""Regression tests for Phase 1 hotfix: render_tier parity/QA/hybrid, photo_media & lighting."""

from __future__ import annotations

import asyncio
import json
import math
import shutil
import struct
import subprocess
import zlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest

from persiancraft.compositor.graph import resolve_safe_area_rect
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.domain import (
    AudioBlockSpec,
    BeatSpec,
    CompositionGraphV1,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.governor import (
    DegradationTier,
    InsufficientResourcesError,
    ResourceGovernor,
    ResourceSnapshot,
)
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.pipeline.media_qa import verify_receipt
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    _build_hybrid_segment_sub_bundle,
    _iter_nested_scene_media_refs,
    _sanitize_beat_scene_props,
)
from persiancraft.providers.render import cdp_ffmpeg

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "renderer" / "engine"
NODE = shutil.which("node")
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

requires_node = pytest.mark.skipif(NODE is None, reason="node binary not available")
requires_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe not available"
)


def _run_node_esm(script: str) -> dict[str, Any]:
    assert NODE is not None
    proc = subprocess.run(  # noqa: S603
        [NODE, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Node ESM failed (rc={proc.returncode}): {proc.stderr}"
    return json.loads(proc.stdout.strip())


def _minimal_png_bytes(width: int = 1, height: int = 1) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x20\x40\x60" * width for _ in range(height))
    idat = zlib.compress(raw)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )


def _make_bt709_mp4(
    path: Path,
    *,
    width: int,
    height: int,
    fps: int,
    seconds: float = 2.0,
) -> Path:
    assert FFMPEG is not None
    cmd = [
        FFMPEG,
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s={width}x{height}:r={fps}:d={seconds}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:d={seconds}",
        "-af",
        "loudnorm=I=-14:TP=-1.5:LRA=7",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_range",
        "tv",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "96k",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)  # noqa: S603
    return path


def _make_settings(tmp_path: Path, *, min_free_ram_mib: int = 1) -> Settings:
    return Settings(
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
        min_free_ram_mib=min_free_ram_mib,
    )


# --------------------------------------------------------------------------------------
# P1-H1: Cross-language render_tier even-rounding & FPS cap parity (Python vs Node)
# --------------------------------------------------------------------------------------


@requires_node
def test_p1_h1_render_tier_python_vs_node_parity_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python resolve_render_tier_canvas matches cdp_pipe.mjs across 180 aspect/fps/tier cases."""
    resolve_fn = cdp_ffmpeg.resolve_render_tier_canvas

    cases: list[dict[str, Any]] = []
    dims = [
        (1080, 1920),  # 9:16
        (1080, 1350),  # 4:5 (exact 675 -> 676 odd-half case)
        (1920, 1080),  # 16:9
        (1080, 1080),  # 1:1
        (720, 1280),
        (120, 120),  # 64px clamp edge (120 * 1/3 = 40 -> 64)
        (195, 195),  # 97.5 -> 98
        (193, 193),  # 96.5 -> 96
        (1082, 1354),  # odd halves on both axes
    ]
    fps_list = [12, 15, 24, 30, 60]
    tiers: list[str | None] = [None, "draft_360p12", "preview_540p24", "studio_1080p30"]
    for w, h in dims:
        for src_fps in fps_list:
            for tier in tiers:
                cases.append({"w": w, "h": h, "fps": src_fps, "tier": tier})

    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    node_script = f"""
import {{ resolveRenderTierConfig }} from {json.dumps(cdp_url)};
const cases = {json.dumps(cases)};
const results = cases.map((c) => {{
  const cfg = resolveRenderTierConfig(
    c.tier,
    {{ width: c.w, height: c.h, fps: c.fps, totalDurationMs: 5000 }},
    {{ jpegQuality: 92, preset: "faster" }},
  );
  return {{ w: cfg.outputWidth, h: cfg.outputHeight, fps: cfg.fps }};
}});
console.log(JSON.stringify({{ results }}));
"""
    node_out = _run_node_esm(node_script)["results"]
    assert len(node_out) == len(cases)

    for case, js_res in zip(cases, node_out, strict=True):
        py_res = resolve_fn(case["w"], case["h"], case["fps"], case["tier"])
        assert py_res == (js_res["w"], js_res["h"], js_res["fps"]), (
            f"Parity mismatch for {case}: python={py_res} != node={js_res}"
        )

    # Spot-check the exact bug cases explicitly
    assert resolve_fn(1080, 1350, 30, "preview_540p24") == (540, 676, 24)
    assert resolve_fn(1080, 1920, 24, "studio_1080p30") == (1080, 1920, 24)
    assert resolve_fn(1080, 1920, 60, "studio_1080p30") == (1080, 1920, 30)
    assert resolve_fn(1080, 1920, 30, "draft_360p12") == (360, 640, 12)
    assert resolve_fn(120, 120, 30, "draft_360p12") == (64, 64, 12)

    # Verify execute_video_plate_render uses resolve_render_tier_canvas (540x676 & min fps cap)
    assets_dir = tmp_path / "assets"
    (assets_dir / "plates").mkdir(parents=True, exist_ok=True)
    plate_img = assets_dir / "plates" / "bg.png"
    plate_img.write_bytes(_minimal_png_bytes(2, 2))

    captured_calls: list[dict[str, Any]] = []

    def _spy_build_args(
        plate_segments: list[dict[str, Any]],
        output_mp4: Path,
        **kwargs: Any,
    ) -> list[str]:
        captured_calls.append(
            {
                "width": kwargs["width"],
                "height": kwargs["height"],
                "fps": kwargs["fps"],
            }
        )
        raise RuntimeError("stop_after_capture")

    monkeypatch.setattr(cdp_ffmpeg, "build_video_plate_ffmpeg_args", _spy_build_args)
    backend = cdp_ffmpeg.Chrome158CdpFfmpegBackend(_make_settings(tmp_path))

    bundle_4x5_24fps = {
        "canvas": {"width": 1080, "height": 1350, "fps": 24, "total_duration_ms": 2000},
        "beats": [
            {
                "id": "b1",
                "visual_mode": "video_plate",
                "start_ms": 0,
                "end_ms": 2000,
                "duration_ms": 2000,
                "scene_props": {"video_plate_url": "plates/bg.png"},
            }
        ],
    }

    with pytest.raises(RuntimeError, match="stop_after_capture"):
        backend.execute_video_plate_render(
            bundle_4x5_24fps,
            tmp_path / "out_preview.mp4",
            assets_root=assets_dir,
            no_audio=True,
            render_tier="preview_540p24",
        )
    with pytest.raises(RuntimeError, match="stop_after_capture"):
        backend.execute_video_plate_render(
            bundle_4x5_24fps,
            tmp_path / "out_studio.mp4",
            assets_root=assets_dir,
            no_audio=True,
            render_tier="studio_1080p30",
        )

    assert captured_calls[0] == {"width": 540, "height": 676, "fps": 24}
    assert captured_calls[1] == {"width": 1080, "height": 1350, "fps": 24}


# --------------------------------------------------------------------------------------
# P1-C1: Post-render Media QA passes with render_tier-scaled width/height/fps
# --------------------------------------------------------------------------------------


@requires_ffmpeg
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("aspect_ratio", "src_fps", "render_tier", "exp_w", "exp_h", "exp_fps"),
    [
        ("9:16", 30, "draft_360p12", 360, 640, 12),
        ("4:5", 30, "preview_540p24", 540, 676, 24),
        ("9:16", 60, "studio_1080p30", 1080, 1920, 30),
    ],
)
async def test_p1_c1_media_qa_passes_for_live_pipeline_with_render_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    aspect_ratio: str,
    src_fps: int,
    render_tier: Literal["draft_360p12", "preview_540p24", "studio_1080p30"],
    exp_w: int,
    exp_h: int,
    exp_fps: int,
) -> None:
    """Live approve_and_render with render_tier passes post-render Media QA with tier dims & fps."""
    settings = _make_settings(tmp_path)
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
    seen_tiers: list[str | None] = []

    def _render_tier_mp4(
        _bundle: dict[str, Any],
        output_mp4: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        seen_tiers.append(kwargs.get("render_tier"))
        _make_bt709_mp4(output_mp4, width=exp_w, height=exp_h, fps=exp_fps, seconds=2.0)
        return {"output_mp4": str(output_mp4), "bytes": output_mp4.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _render_tier_mp4)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    toolset = PersianCraftMcpToolset(container, synthesizer=_synth)
    try:
        video_md = (
            f"---\ntitle: تست سطح کیفیت\nrequire_hero_approval: false\n"
            f"aspect_ratio: {aspect_ratio}\nfps: {src_fps}\n---\n"
            "## Beat b1 [hook]\n- display: سلام دنیا\n- duration_ms: 2000\n"
        )
        created = await toolset.project_create_or_update(video_md=video_md, project_id="tier_qa")
        assert created["ok"] is True, created
        res = await toolset.approve_and_render(
            "tier_qa",
            expected_max_credits=5000,
            execute_render=True,
            render_tier=render_tier,
        )
        assert res["ok"] is True, res.get("error")
        assert res["media_qa_verdict"] == "PASS"
        assert res["video_ready"] is True
        assert seen_tiers == [render_tier]

        receipt_path = Path(res["qa_receipt_path"])
        assert verify_receipt(receipt_path) == (True, [])
        receipt = json.loads(await asyncio.to_thread(receipt_path.read_text, encoding="utf-8"))
        assert receipt["expect"]["width"] == exp_w
        assert receipt["expect"]["height"] == exp_h
        assert receipt["expect"]["fps"] == float(exp_fps)
        assert receipt["expect"]["duration_s"] == pytest.approx(2.0, abs=0.05)
    finally:
        await container.aclose()


# --------------------------------------------------------------------------------------
# P1-C2: Hybrid concat_copy + render_tier preserves segment durations, frame budgets & A/V sync
# --------------------------------------------------------------------------------------


class _SpyHybridPlugin:
    def __init__(self) -> None:
        self.cdp_subs: list[dict[str, Any]] = []
        self.plate_subs: list[dict[str, Any]] = []

    def execute_render_bundle(self, b: dict[str, Any], out: Path, **_kw: Any) -> dict[str, Any]:
        self.cdp_subs.append(b)
        Path(out).write_bytes(b"CDP_SEG")
        return {"output_mp4": str(out), "bytes": 7}

    def execute_video_plate_render(
        self, b: dict[str, Any], out: Path, **_kw: Any
    ) -> dict[str, Any]:
        self.plate_subs.append(b)
        Path(out).write_bytes(b"PLATE_SEG")
        return {"output_mp4": str(out), "bytes": 9}

    def assemble_hybrid_segments_concat_copy(
        self, segs: list[Path], _aud: Path | None, out: Path, **_kw: Any
    ) -> dict[str, Any]:
        Path(out).write_bytes(b"CONCAT_OUT")
        return {"output_mp4": str(out), "bytes": 10, "segments": len(segs)}


@requires_node
@pytest.mark.asyncio
async def test_p1_c2_hybrid_concat_copy_and_xfade_with_render_tier(tmp_path: Path) -> None:
    """Hybrid concat_copy + render_tier scales total_frames & sub-bundle durations consistently."""
    settings = _make_settings(tmp_path)
    container = build_container(settings)
    runner = ModularPipelineRunner(container)
    assets_dir = settings.resolved_assets_dir()
    (assets_dir / "plates").mkdir(parents=True, exist_ok=True)
    (assets_dir / "plates" / "clip.png").write_bytes(_minimal_png_bytes(2, 2))

    try:
        # Case A & B: total_frames=300 (30fps) AND total_frames=None with draft_360p12 (12fps)
        for case_name, total_frames_val in (("with_total_frames", 300), ("no_total_frames", None)):
            spy = _SpyHybridPlugin()
            canvas_dict: dict[str, Any] = {
                "width": 1080,
                "height": 1920,
                "fps": 30,
                "total_duration_ms": 10000,
            }
            if total_frames_val is not None:
                canvas_dict["total_frames"] = total_frames_val

            bundle = {
                "render_profile": {"caption_mode": "none"},
                "canvas": canvas_dict,
                "composition_graph": {
                    "width": 1080,
                    "height": 1920,
                    "fps": 30,
                    "total_duration_ms": 10000,
                    "layers": [],
                },
                "beats": [
                    {
                        "id": "b0",
                        "visual_mode": "vector_motion",
                        "start_ms": 0,
                        "end_ms": 5000,
                        "duration_ms": 5000,
                    },
                    {
                        "id": "b1",
                        "visual_mode": "video_plate",
                        "start_ms": 5000,
                        "end_ms": 10000,
                        "duration_ms": 5000,
                        "scene_props": {"video_plate_url": "plates/clip.png"},
                    },
                ],
            }
            out_mp4 = tmp_path / f"hybrid_{case_name}" / "out.mp4"
            res = runner._execute_hybrid_render(
                spy,
                bundle,
                out_mp4,
                render_dir=tmp_path / f"hybrid_{case_name}",
                audio_path=None,
                assets_root=assets_dir,
                profile="4gb_safe",
                audio_stream_copy=False,
                render_tier="draft_360p12",
            )
            assert res["hybrid_pattern"] == "concat_copy"
            assert len(spy.cdp_subs) == 1 and len(spy.plate_subs) == 1

            # Both runs must allocate 60 frames (= 5000ms @ 12fps), sum = 120 frames (10s @ 12fps)
            cdp_sub = spy.cdp_subs[0]
            plate_sub = spy.plate_subs[0]
            assert cdp_sub["canvas"]["total_frames"] == 60, case_name
            assert cdp_sub["canvas"]["total_duration_ms"] == 5000, case_name
            assert cdp_sub["composition_graph"]["total_duration_ms"] == 5000, case_name
            assert cdp_sub["beats"][0]["target_frames"] == 60, case_name
            assert cdp_sub["beats"][0]["duration_ms"] == 5000, case_name

            assert plate_sub["canvas"]["total_frames"] == 60, case_name
            assert plate_sub["canvas"]["total_duration_ms"] == 5000, case_name
            assert plate_sub["beats"][0]["target_frames"] == 60, case_name
            assert plate_sub["beats"][0]["duration_ms"] == 5000, case_name

            # Live check against Node cdp_pipe.mjs: CDP sub-bundle must render EXACTLY 60 frames
            cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
            sub_dur = cdp_sub["canvas"]["total_duration_ms"]
            node_fc = _run_node_esm(
                f"""
import {{ resolveRenderTierConfig }} from {json.dumps(cdp_url)};
const cfg = resolveRenderTierConfig(
  "draft_360p12",
  {{ width: 1080, height: 1920, fps: 30, totalDurationMs: {sub_dur} }},
  {{ jpegQuality: 92, preset: "faster" }},
);
console.log(JSON.stringify({{ frameCount: cfg.frameCount, fps: cfg.fps }}));
"""
            )
            assert node_fc == {"frameCount": 60, "fps": 12}, case_name

        # Case C: Direct _build_hybrid_segment_sub_bundle with effective_fps=12 & target_frames=60
        direct_sub = _build_hybrid_segment_sub_bundle(
            {
                "canvas": {"width": 1080, "height": 1920, "fps": 30, "total_duration_ms": 5000},
                "composition_graph": {
                    "width": 1080,
                    "height": 1920,
                    "fps": 30,
                    "total_duration_ms": 5000,
                    "layers": [],
                },
            },
            {
                "index": 0,
                "kind": "cdp",
                "start_ms": 0,
                "end_ms": 5000,
                "duration_ms": 5000,
                "beats": [{"id": "b0", "start_ms": 0, "end_ms": 5000, "duration_ms": 5000}],
            },
            target_frames=60,
            effective_fps=12,
        )
        assert direct_sub["canvas"]["total_duration_ms"] == 5000
        assert direct_sub["canvas"]["total_frames"] == 60
        assert math.ceil((direct_sub["canvas"]["total_duration_ms"] / 1000.0) * 12) == 60

        # Case D: Pattern B xfade on 4:5 @ 24fps + preview_540p24 gets exact (540, 676, 24)
        xfade_calls: list[dict[str, Any]] = []

        class _SpyXfadePlugin:
            def execute_render_bundle(
                self, _b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                Path(out).write_bytes(b"CDP_SEG")
                return {"output_mp4": str(out), "bytes": 7}

            def execute_video_plate_render(
                self, _b: dict[str, Any], out: Path, **_kw: Any
            ) -> dict[str, Any]:
                Path(out).write_bytes(b"PLATE_SEG")
                return {"output_mp4": str(out), "bytes": 9}

            def assemble_hybrid_segments_xfade(
                self, _segs: list[dict[str, Any]], _aud: Path | None, out: Path, **kw: Any
            ) -> dict[str, Any]:
                xfade_calls.append(kw)
                Path(out).write_bytes(b"XFADE_OUT")
                return {"output_mp4": str(out), "bytes": 9}

        xfade_bundle = {
            "lang": "fa",
            "render_profile": {"caption_mode": "ass_rtl"},
            "canvas": {"width": 1080, "height": 1350, "fps": 24, "total_duration_ms": 4000},
            "composition_graph": {
                "width": 1080,
                "height": 1350,
                "fps": 24,
                "total_duration_ms": 4000,
                "layers": [],
            },
            "beats": [
                {
                    "id": "b0",
                    "visual_mode": "vector_motion",
                    "start_ms": 0,
                    "end_ms": 2000,
                    "duration_ms": 2000,
                },
                {
                    "id": "b1",
                    "visual_mode": "video_plate",
                    "start_ms": 2000,
                    "end_ms": 4000,
                    "duration_ms": 2000,
                    "scene_props": {"video_plate_url": "plates/clip.png"},
                },
            ],
        }
        xfade_res = runner._execute_hybrid_render(
            _SpyXfadePlugin(),
            xfade_bundle,
            tmp_path / "hybrid_xfade" / "out.mp4",
            render_dir=tmp_path / "hybrid_xfade",
            audio_path=None,
            assets_root=assets_dir,
            profile="4gb_safe",
            audio_stream_copy=False,
            render_tier="preview_540p24",
        )
        assert xfade_res["hybrid_pattern"] == "xfade"
        assert len(xfade_calls) == 1
        assert xfade_calls[0]["width"] == 540
        assert xfade_calls[0]["height"] == 676
        assert xfade_calls[0]["fps"] == 24
    finally:
        await container.aclose()


# --------------------------------------------------------------------------------------
# P1-H2: photo_media asset collection & sanitization (list + single dict + malicious strip)
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_h2_photo_media_collection_and_sanitization(tmp_path: Path) -> None:
    """photo_media refs (list & single dict) are collected into assets_map and sanitized safely."""
    settings = _make_settings(tmp_path)
    container = build_container(settings)
    runner = ModularPipelineRunner(container)
    assets_root = settings.resolved_assets_dir()
    (assets_root / "photos").mkdir(parents=True, exist_ok=True)
    for fname in ("p1.jpg", "p2.png", "p3.webp", "single.jpg"):
        (assets_root / "photos" / fname).write_bytes(b"FAKE_IMG")

    try:
        # 1. _iter_nested_scene_media_refs supports list[dict] & single dict (image_url/url/plate)
        list_props: dict[str, Any] = {
            "photo_media": [
                {"mode": "pinboard_polaroid", "image_url": "photos/p1.jpg", "label": "تهران"},
                {"mode": "handheld_prop_media", "url": "/assets/photos/p2.png"},
                {"mode": "split_photo_reenact", "plate": "photos/p3.webp", "side": "left"},
            ]
        }
        refs_list = _iter_nested_scene_media_refs(list_props)
        assert dict(refs_list) == {
            "photo_media[0].image_url": "photos/p1.jpg",
            "photo_media[1].url": "/assets/photos/p2.png",
            "photo_media[2].plate": "photos/p3.webp",
        }

        single_props: dict[str, Any] = {
            "photo_media": {"mode": "dof_blurred_photo_bg", "image_url": "photos/single.jpg"}
        }
        refs_single = _iter_nested_scene_media_refs(single_props)
        assert refs_single == [("photo_media.image_url", "photos/single.jpg")]

        # 2. _build_assets_map collects real files referenced via photo_media
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="photo_test", title="Photo Media Test"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    display_text="تست عکس ۱",
                    tts_text="تست عکس اول",
                    target_duration_ms=2000,
                    scene_props=list_props,
                ),
                BeatSpec(
                    id="b2",
                    index=1,
                    display_text="تست عکس ۲",
                    tts_text="تست عکس دوم",
                    target_duration_ms=2000,
                    scene_props=single_props,
                ),
            ],
        )
        comp_graph = CompositionGraphV1(
            project_id="photo_test",
            aspect_ratio="9:16",
            width=1080,
            height=1920,
            fps=30,
            total_duration_ms=4000,
            safe_zone_profile="universal",
            safe_area=resolve_safe_area_rect(spec),
        )
        assets_map = runner._build_assets_map(comp_graph, spec)
        assert assets_map == {
            "photos/p1.jpg": "photos/p1.jpg",
            "photos/p2.png": "photos/p2.png",
            "photos/p3.webp": "photos/p3.webp",
            "photos/single.jpg": "photos/single.jpg",
        }

        # 3. _sanitize_beat_scene_props maps valid refs to /assets/<key> & strips untrusted refs
        mixed_list_props: dict[str, Any] = {
            "photo_media": [
                {"mode": "pinboard_polaroid", "image_url": "photos/p1.jpg", "label": "OK"},
                {"mode": "handheld_prop_media", "url": "/assets/photos/p2.png"},
                {"mode": "split_photo_reenact", "plate": "photos/p3.webp"},
                {"mode": "pinboard_polaroid", "image_url": "file:///etc/passwd", "label": "file"},
                {"mode": "dof_blurred_photo_bg", "url": "https://evil.example/leak.png"},
                {"mode": "doc_map_article_zoom", "plate": "../../etc/shadow"},
                {"mode": "cutout_sticker_interact", "image_url": "photos/undeclared.png"},
                {
                    "mode": "pinboard_polaroid",
                    "__proto__": {"polluted": True},
                    "image_url": "photos/p1.jpg",
                },
            ]
        }
        sanitized_list = _sanitize_beat_scene_props(mixed_list_props, assets_map)
        pm_out = sanitized_list["photo_media"]
        assert len(pm_out) == 8
        assert pm_out[0] == {
            "mode": "pinboard_polaroid",
            "image_url": "/assets/photos/p1.jpg",
            "label": "OK",
        }
        assert pm_out[1] == {"mode": "handheld_prop_media", "url": "/assets/photos/p2.png"}
        assert pm_out[2] == {"mode": "split_photo_reenact", "plate": "/assets/photos/p3.webp"}
        assert "image_url" not in pm_out[3] and pm_out[3]["label"] == "file"
        assert "url" not in pm_out[4]
        assert "plate" not in pm_out[5]
        assert "image_url" not in pm_out[6]
        assert "__proto__" not in pm_out[7] and pm_out[7]["image_url"] == "/assets/photos/p1.jpg"

        # Single dict sanitization (valid + malicious)
        sanitized_single_ok = _sanitize_beat_scene_props(single_props, assets_map)
        assert sanitized_single_ok["photo_media"] == {
            "mode": "dof_blurred_photo_bg",
            "image_url": "/assets/photos/single.jpg",
        }
        sanitized_single_bad = _sanitize_beat_scene_props(
            {"photo_media": {"mode": "dof_blurred_photo_bg", "url": "file:///etc/hosts"}},
            assets_map,
        )
        assert sanitized_single_bad["photo_media"] == {"mode": "dof_blurred_photo_bg"}

        # Cap > 12 items so tail malicious entries never survive unsanitized
        huge_list = [
            {"mode": "pinboard_polaroid", "image_url": "photos/p1.jpg"} for _ in range(13)
        ] + [{"mode": "pinboard_polaroid", "url": "file:///etc/passwd"}]
        sanitized_capped = _sanitize_beat_scene_props({"photo_media": huge_list}, assets_map)
        assert len(sanitized_capped["photo_media"]) == 12
        assert all(
            item.get("image_url") == "/assets/photos/p1.jpg"
            for item in sanitized_capped["photo_media"]
        )
    finally:
        await container.aclose()


# --------------------------------------------------------------------------------------
# P1-M1: Bounded lighting.keyframes (64 cap) & zero double evaluation per frame
# --------------------------------------------------------------------------------------


@requires_node
def test_p1_m1_lighting_keyframes_cap_and_no_double_eval() -> None:
    """lighting.keyframes is capped at 64 before sort/map, and opts.lightingState avoids re-eval."""
    light_url = (ENGINE_DIR / "lighting_rig.mjs").as_uri()
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()

    node_script = f"""
import {{ evaluateLightingRig, MAX_LIGHTING_KEYFRAMES }} from {json.dumps(light_url)};
import {{ renderEnvironmentBackground }} from {json.dumps(env_url)};

// 1. 5,000-element keyframe array capped at 64 BEFORE cloning/mapping/sorting
const hugeKfs = [];
for (let i = 0; i < 5000; i += 1) {{
  hugeKfs.push({{
    t_ms: i * 10,
    preset: i < 64 ? "day" : "cyber",
  }});
}}
const t0 = performance.now();
let lastArrState = null;
let lastObjState = null;
for (let k = 0; k < 100; k += 1) {{
  lastArrState = evaluateLightingRig(hugeKfs, 4000, 50000);
  lastObjState = evaluateLightingRig({{ keyframes: hugeKfs }}, 4000, 50000);
}}
const elapsedMs = performance.now() - t0;

// 2. Fast-path tag is non-enumerable & keeps ref identity; JSON spoofing is rejected
const noirState = evaluateLightingRig("noir", 500, 2000);
const fastPathSameRef = evaluateLightingRig(noirState, 1234, 2000) === noirState;
const hasTag = noirState.__evaluatedLighting === true;
const tagEnumerable = Object.keys(noirState).includes("__evaluatedLighting");
const spoofed = evaluateLightingRig(
  JSON.parse('{{"__evaluatedLighting": true, "preset": "noir", "ambientHex": "evil"}}'),
  500,
  2000,
);

// 3. renderEnvironmentBackground uses opts.lightingState without reading envCfg.lighting
let lightingGetterHits = 0;
const envCfgWithTrap = {{}};
Object.defineProperty(envCfgWithTrap, "lighting", {{
  enumerable: true,
  get() {{
    lightingGetterHits += 1;
    return {{ keyframes: hugeKfs }};
  }},
}});

const fillRectCalls = [];
const mockCtx = {{
  save() {{}},
  restore() {{}},
  beginPath() {{}},
  moveTo() {{}},
  lineTo() {{}},
  arc() {{}},
  rect() {{}},
  closePath() {{}},
  fill() {{}},
  stroke() {{}},
  clip() {{}},
  translate() {{}},
  rotate() {{}},
  scale() {{}},
  fillRect(x, y, w, h) {{ fillRectCalls.push([x, y, w, h, this.fillStyle]); }},
  createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
  createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  fillText() {{}},
}};

const envRes = renderEnvironmentBackground(mockCtx, {{
  envType: "dark_hud_stage",
  envCfg: envCfgWithTrap,
  lightingState: noirState,
  width: 360,
  height: 640,
  floorY: 430,
  scale: 0.5,
  localTimeMs: 500,
  durationMs: 2000,
  skipBackdrop: true,
}});

console.log(JSON.stringify({{
  maxKf: MAX_LIGHTING_KEYFRAMES,
  arrId: lastArrState.id,
  objId: lastObjState.id,
  elapsedMs,
  fastPathSameRef,
  hasTag,
  tagEnumerable,
  spoofedAmbientHex: spoofed.ambientHex,
  spoofedId: spoofed.id,
  lightingGetterHits,
  envLightingPreset: envRes.lightingPreset,
  hazeDrawn: fillRectCalls.length > 0,
}}));
"""
    res = _run_node_esm(node_script)
    assert res["maxKf"] == 64
    assert res["arrId"] == "day"
    assert res["objId"] == "day"
    assert res["elapsedMs"] < 200.0
    assert res["fastPathSameRef"] is True
    assert res["hasTag"] is True
    assert res["tagEnumerable"] is False
    assert res["spoofedId"] == "noir"
    assert res["spoofedAmbientHex"] != "evil"
    assert res["lightingGetterHits"] == 0
    assert res["envLightingPreset"] == "noir"
    assert res["hazeDrawn"] is True


# --------------------------------------------------------------------------------------
# P3 check: Governor T3 circuit breaker default safety + runner production wiring
# --------------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p3_governor_t3_circuit_breaker_wiring_and_low_ram_unit_compat(
    tmp_path: Path,
) -> None:
    """acquire_heavy_lock keeps unit compat; runner enforces T3 when min_free_ram_mib >= 400."""

    def _snap(**overrides: Any) -> ResourceSnapshot:
        base: dict[str, Any] = {
            "total_ram_mib": 6144.0,
            "free_ram_mib": 2400.0,
            "free_ram_gib": 2.34,
            "total_disk_gib": 50.0,
            "free_disk_gib": 20.0,
            "probed_path": str(tmp_path),
            "captured_at": datetime.now(UTC).isoformat(),
            "cgroup_oom_kill_count": 0,
        }
        base.update(overrides)
        return ResourceSnapshot(**base)

    # 1. Production runner config (min_free_ram_mib=400) enforces T3 circuit breaker on OOM delta
    prod_settings = _make_settings(tmp_path / "prod", min_free_ram_mib=400)
    prod_container = build_container(prod_settings)
    prod_runner = ModularPipelineRunner(prod_container)
    try:
        prod_container.governor.acknowledge_oom_baseline(0)
        prod_container.governor._snapshot_provider = lambda _p: _snap(cgroup_oom_kill_count=1)
        assert (
            prod_container.governor.evaluate_degradation(_snap(cgroup_oom_kill_count=1)).tier
            is DegradationTier.T3_CRITICAL
        )
        with pytest.raises(PipelineExecutionError) as exc_info:
            async with prod_runner._maybe_heavy_lock(
                dry_run=False,
                operation="render_execute",
                enforce_t3_circuit_breaker=prod_container.settings.min_free_ram_mib >= 400,
            ):
                pass
        assert exc_info.value.status_code == 503
        assert exc_info.value.code == "insufficient_resources"
        assert "T3_CRITICAL" in str(exc_info.value)
    finally:
        await prod_container.aclose()

    # 2. Low-RAM unit governor (min_free_ram_mib=1) still allows <400 MiB without T3 block
    test_settings = _make_settings(tmp_path / "lowram", min_free_ram_mib=1)
    test_db = Database(test_settings.resolved_db_path())
    low_snap = _snap(free_ram_mib=220.0, free_ram_gib=0.21)
    gov = ResourceGovernor(test_settings, test_db, snapshot_provider=lambda _p: low_snap)
    async with gov.acquire_heavy_lock("render"):
        assert gov.active_stage == "render"
    with pytest.raises(InsufficientResourcesError, match="T3_CRITICAL"):
        async with gov.acquire_heavy_lock("render", enforce_t3_circuit_breaker=True):
            pass
