"""Sprint 3 Track C tests: x264 presets, JPEG q92 pipe, overlapped writes, scale, and caching."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.domain import CompositionGraphV1, RectPx
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend

REPO_ROOT = Path(__file__).resolve().parent.parent
CDP_PIPE_MJS = REPO_ROOT / "renderer" / "engine" / "cdp_pipe.mjs"
NODE_BIN = shutil.which("node")


def _make_graph(*, width: int = 1080, height: int = 1920, fps: int = 60) -> CompositionGraphV1:
    return CompositionGraphV1(
        project_id="sprint3-pipe-test",
        width=width,
        height=height,
        fps=fps,
        total_duration_ms=2000,
        safe_zone_profile="universal",
        safe_area=RectPx(x=60, y=250, width=840, height=1120),
    )


def _run_node_json(script: str) -> dict[str, Any]:
    assert NODE_BIN is not None, "node binary is required for cdp_pipe.mjs tests"
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, (
        f"Node test script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, dict)
    return parsed


def test_python_node_ffmpeg_args_parity_presets_formats_and_scale_elision() -> None:
    backend = Chrome158CdpFfmpegBackend()
    graph = _make_graph(width=1080, height=1920, fps=60)
    audio = Path("master_audio.m4a")
    output = Path("out.mp4")

    # 1. Default 6gb_studio: jpeg -> mjpeg, faster preset, crf 20, elided Lanczos, BT.709 tv
    py_studio_default = backend.build_ffmpeg_args(graph, audio, output, profile="6gb_studio")
    assert py_studio_default[py_studio_default.index("-vcodec") + 1] == "mjpeg"
    assert py_studio_default[py_studio_default.index("-preset") + 1] == "faster"
    assert py_studio_default[py_studio_default.index("-crf") + 1] == "20"
    assert py_studio_default[py_studio_default.index("-vf") + 1] == (
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert py_studio_default[py_studio_default.index("-colorspace") + 1] == "bt709"
    assert py_studio_default[py_studio_default.index("-color_primaries") + 1] == "bt709"
    assert py_studio_default[py_studio_default.index("-color_trc") + 1] == "bt709"
    assert py_studio_default[py_studio_default.index("-color_range") + 1] == "tv"

    # 2. Default 4gb_safe: jpeg -> mjpeg, veryfast preset, crf 20, elided Lanczos
    py_safe_default = backend.build_ffmpeg_args(graph, audio, output, profile="4gb_safe")
    assert py_safe_default[py_safe_default.index("-vcodec") + 1] == "mjpeg"
    assert py_safe_default[py_safe_default.index("-preset") + 1] == "veryfast"
    assert py_safe_default[py_safe_default.index("-crf") + 1] == "20"
    assert py_safe_default[py_safe_default.index("-vf") + 1] == (
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )

    # 3. Same-size explicit source dims still elide Lanczos + opt-in PNG + stream copy
    py_png_same = backend.build_ffmpeg_args(
        graph,
        audio,
        output,
        profile="6gb_studio",
        audio_stream_copy=True,
        frame_format="png",
        preset="fast",
        source_width=1080,
        source_height=1920,
    )
    assert py_png_same[py_png_same.index("-vcodec") + 1] == "png"
    assert py_png_same[py_png_same.index("-preset") + 1] == "fast"
    assert py_png_same[py_png_same.index("-vf") + 1] == (
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert py_png_same[py_png_same.index("-c:a") + 1] == "copy"

    # 4. Cross-size source_width/source_height emits Lanczos scale
    py_cross_scale = backend.build_ffmpeg_args(
        graph,
        audio,
        output,
        profile="4gb_safe",
        frame_format="jpeg",
        preset="medium",
        source_width=720,
        source_height=1280,
    )
    assert py_cross_scale[py_cross_scale.index("-vcodec") + 1] == "mjpeg"
    assert py_cross_scale[py_cross_scale.index("-preset") + 1] == "medium"
    assert py_cross_scale[py_cross_scale.index("-vf") + 1] == (
        "scale=1080:1920:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )

    # 5. Python rejects unknown frame_format and preset
    with pytest.raises(ValueError, match="frame_format"):
        backend.build_ffmpeg_args(graph, audio, output, frame_format="webp")
    with pytest.raises(ValueError, match="preset"):
        backend.build_ffmpeg_args(graph, audio, output, preset="veryslow")

    # 6. Exact 1:1 Python <-> Node parity + Node validation rejections
    script = f"""
import {{ buildFfmpegArgs }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const jsStudioDefault = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "master_audio.m4a", outputPath: "out.mp4",
  profile: "6gb_studio",
}});
const jsSafeDefault = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "master_audio.m4a", outputPath: "out.mp4",
  profile: "4gb_safe",
}});
const jsPngSame = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "master_audio.m4a", outputPath: "out.mp4",
  profile: "6gb_studio", audioCopyVerified: true, frameFormat: "png", preset: "fast",
  sourceWidth: 1080, sourceHeight: 1920,
}});
const jsCrossScale = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 60, audioPath: "master_audio.m4a", outputPath: "out.mp4",
  profile: "4gb_safe", frameFormat: "jpeg", preset: "medium",
  sourceWidth: 720, sourceHeight: 1280,
}});
let badFormatErr = "";
try {{
  buildFfmpegArgs({{ outputPath: "out.mp4", frameFormat: "bmp" }});
}} catch (err) {{
  badFormatErr = String(err.message);
}}
let badPresetErr = "";
try {{
  buildFfmpegArgs({{ outputPath: "out.mp4", preset: "placebo" }});
}} catch (err) {{
  badPresetErr = String(err.message);
}}
console.log(JSON.stringify({{
  jsStudioDefault, jsSafeDefault, jsPngSame, jsCrossScale, badFormatErr, badPresetErr,
}}));
"""
    js = _run_node_json(script)
    assert js["jsStudioDefault"] == py_studio_default[1:]
    assert js["jsSafeDefault"] == py_safe_default[1:]
    assert js["jsPngSame"] == py_png_same[1:]
    assert js["jsCrossScale"] == py_cross_scale[1:]
    assert "frameFormat" in js["badFormatErr"]
    assert "preset" in js["badPresetErr"]


def test_cdp_pipe_cli_flag_forwarding_validation_and_begin_frame_spec(tmp_path: Path) -> None:
    backend = Chrome158CdpFfmpegBackend()
    bundle_path = tmp_path / "bundle.json"
    output_mp4 = tmp_path / "out.mp4"
    bundle_path.write_text(
        json.dumps(
            {
                "composition_graph": {
                    "width": 1080,
                    "height": 1920,
                    "fps": 30,
                    "total_duration_ms": 1000,
                    "layers": [],
                }
            }
        ),
        encoding="utf-8",
    )

    py_cli_default = backend.build_cdp_pipe_cli_args(
        bundle_path, output_mp4, profile="4gb_safe", dry_run=True
    )
    assert py_cli_default[py_cli_default.index("--frame-format") + 1] == "jpeg"
    assert py_cli_default[py_cli_default.index("--jpeg-quality") + 1] == "92"
    assert py_cli_default[py_cli_default.index("--preset") + 1] == "veryfast"

    py_cli_png = backend.build_cdp_pipe_cli_args(
        bundle_path,
        output_mp4,
        profile="6gb_studio",
        frame_format="png",
        jpeg_quality=95,
        preset="fast",
        audio_stream_copy=True,
    )
    assert py_cli_png[py_cli_png.index("--frame-format") + 1] == "png"
    assert py_cli_png[py_cli_png.index("--jpeg-quality") + 1] == "95"
    assert py_cli_png[py_cli_png.index("--preset") + 1] == "fast"
    assert "--audio-copy-verified" in py_cli_png

    with pytest.raises(ValueError, match="jpeg_quality"):
        backend.build_cdp_pipe_cli_args(bundle_path, output_mp4, jpeg_quality=59)
    with pytest.raises(ValueError, match="jpeg_quality"):
        backend.build_cdp_pipe_cli_args(bundle_path, output_mp4, jpeg_quality=101)
    with pytest.raises(ValueError, match="frame_format"):
        backend.build_cdp_pipe_cli_args(bundle_path, output_mp4, frame_format="tiff")
    with pytest.raises(ValueError, match="preset"):
        backend.build_cdp_pipe_cli_args(bundle_path, output_mp4, preset="slow")

    script = f"""
import {{
  buildBeginFrameScreenshotSpec,
  parseCliArgs,
}} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const parsedDefault = parseCliArgs({json.dumps(py_cli_default)});
const parsedPng = parseCliArgs({json.dumps(py_cli_png)});
const parsedImplicitSafe = parseCliArgs([
  "--bundle", "b.json", "--output", "o.mp4", "--profile", "4gb_safe",
]);
const parsedImplicitStudio = parseCliArgs([
  "--bundle", "b.json", "--output", "o.mp4", "--profile", "6gb_studio",
]);
const jpegSpec = buildBeginFrameScreenshotSpec("jpeg", 92);
const pngSpec = buildBeginFrameScreenshotSpec("png", 92);

const badCases = [
  ["--bundle", "b.json", "--output", "o.mp4", "--frame-format", "webp"],
  ["--bundle", "b.json", "--output", "o.mp4", "--jpeg-quality", "59"],
  ["--bundle", "b.json", "--output", "o.mp4", "--jpeg-quality", "101"],
  ["--bundle", "b.json", "--output", "o.mp4", "--jpeg-quality", "92.5"],
  ["--bundle", "b.json", "--output", "o.mp4", "--preset", "veryslow"],
];
const rejected = badCases.map((argv) => {{
  try {{
    parseCliArgs(argv);
    return false;
  }} catch {{
    return true;
  }}
}});
console.log(JSON.stringify({{
  parsedDefault, parsedPng, parsedImplicitSafe, parsedImplicitStudio,
  jpegSpec, pngSpec, rejected,
}}));
"""
    js = _run_node_json(script)
    assert js["parsedDefault"]["frameFormat"] == "jpeg"
    assert js["parsedDefault"]["jpegQuality"] == 92
    assert js["parsedDefault"]["preset"] == "veryfast"
    assert js["parsedPng"]["frameFormat"] == "png"
    assert js["parsedPng"]["jpegQuality"] == 95
    assert js["parsedPng"]["preset"] == "fast"
    assert js["parsedPng"]["audioCopyVerified"] is True
    assert js["parsedImplicitSafe"]["preset"] == "veryfast"
    assert js["parsedImplicitSafe"]["frameFormat"] == "jpeg"
    assert js["parsedImplicitSafe"]["jpegQuality"] == 92
    assert js["parsedImplicitStudio"]["preset"] == "faster"
    assert js["jpegSpec"] == {"format": "jpeg", "quality": 92, "optimizeForSpeed": True}
    assert js["pngSpec"] == {"format": "png", "optimizeForSpeed": True}
    assert all(js["rejected"])

    # Live --dry-run CLI invocation with forwarded args
    assert NODE_BIN is not None
    proc = subprocess.run(  # noqa: S603
        [NODE_BIN, str(CDP_PIPE_MJS), *py_cli_default],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(proc.stdout)
    assert report["frame_format"] == "jpeg"
    assert report["jpeg_quality"] == 92
    assert report["preset"] == "veryfast"
    ff = report["ffmpeg_args"]
    assert ff[ff.index("-vcodec") + 1] == "mjpeg"
    assert ff[ff.index("-preset") + 1] == "veryfast"
    assert ff[ff.index("-crf") + 1] == "20"


def test_stage_server_cache_control_assets_immutable_vs_stage_no_store(tmp_path: Path) -> None:
    assets_root = tmp_path / "assets"
    vault_dir = assets_root / "vault"
    vault_dir.mkdir(parents=True)
    asset_file = vault_dir / "font_glyph.png"
    asset_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    script = f"""
import {{ createStageServer, validateBundle }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const validated = validateBundle(
  {{
    composition_graph: {{
      width: 1080, height: 1920, fps: 30, total_duration_ms: 1000, layers: [],
    }},
    assets: {{ "vault/font_glyph.png": {json.dumps(str(asset_file))} }},
  }},
  {{ assetsRoot: {json.dumps(str(assets_root))} }},
);
const srv = await createStageServer(validated.assetAllowlist, 0);
try {{
  const assetResp = await fetch(`http://127.0.0.1:${{srv.port}}/assets/vault/font_glyph.png`);
  const stageResp = await fetch(`http://127.0.0.1:${{srv.port}}/templates/stage.html`);
  const rootResp = await fetch(`http://127.0.0.1:${{srv.port}}/`);
  const engineResp = await fetch(`http://127.0.0.1:${{srv.port}}/engine/spring.mjs`);
  console.log(JSON.stringify({{
    assetStatus: assetResp.status,
    assetCacheControl: assetResp.headers.get("cache-control"),
    stageStatus: stageResp.status,
    stageCacheControl: stageResp.headers.get("cache-control"),
    rootStatus: rootResp.status,
    rootCacheControl: rootResp.headers.get("cache-control"),
    engineStatus: engineResp.status,
    engineCacheControl: engineResp.headers.get("cache-control"),
  }}));
}} finally {{
  await srv.close();
}}
"""
    res = _run_node_json(script)
    assert res["assetStatus"] == 200
    assert res["assetCacheControl"] == "public, max-age=3600, immutable"
    assert res["stageStatus"] == 200
    assert res["stageCacheControl"] == "no-store"
    assert res["rootStatus"] == 200
    assert res["rootCacheControl"] == "no-store"
    assert res["engineStatus"] == 200
    assert res["engineCacheControl"] == "no-store"


def test_overlapped_frame_writer_backpressure_and_zero_unhandled_rejections() -> None:
    script = f"""
import {{ setTimeout as delay }} from "node:timers/promises";
import {{ createOverlappedFrameWriter }} from {json.dumps(CDP_PIPE_MJS.as_uri())};

let unhandledCount = 0;
process.on("unhandledRejection", () => {{
  unhandledCount += 1;
}});

// 1. Overlap + strict 1-in-flight backpressure
const events = [];
let inFlight = 0;
let maxInFlight = 0;
const writerOk = createOverlappedFrameWriter(async (buf) => {{
  const idx = buf[0];
  inFlight += 1;
  maxInFlight = Math.max(maxInFlight, inFlight);
  events.push(`write-start:${{idx}}`);
  await delay(20);
  events.push(`write-end:${{idx}}`);
  inFlight -= 1;
}});

for (let i = 0; i < 3; i += 1) {{
  events.push(`capture:${{i}}`);
  await delay(5);
  await writerOk.enqueue(Buffer.from([i]));
}}
await writerOk.flush();

// Confirm frame 1 capture overlapped with frame 0 write
const overlapOccurred =
  events.indexOf("write-start:0") < events.indexOf("capture:1") &&
  events.indexOf("capture:1") < events.indexOf("write-end:0");

// 2. Write fails async while next frame is captured -> propagates cleanly, 0 unhandled
let midFailureErr = "";
const writerMidFail = createOverlappedFrameWriter(async (buf) => {{
  if (buf[0] === 0) {{
    await delay(5);
    throw new Error("EPIPE: ffmpeg died mid-capture");
  }}
}});
await writerMidFail.enqueue(Buffer.from([0]));
// Simulate next frame seek/capture taking longer than write failure
await delay(25);
try {{
  await writerMidFail.enqueue(Buffer.from([1]));
}} catch (err) {{
  midFailureErr = String(err.message);
}}
await writerMidFail.abort();

// 3. Capture throws while previous in-flight write ALSO fails -> abort cleans up, 0 unhandled
let outerCaptureErr = "";
const writerBothFail = createOverlappedFrameWriter(async () => {{
  await delay(5);
  throw new Error("ffmpeg write failed concurrently");
}});
try {{
  await writerBothFail.enqueue(Buffer.from([0]));
  await delay(20);
  throw new Error("CDP beginFrame failed");
}} catch (err) {{
  outerCaptureErr = String(err.message);
}} finally {{
  await writerBothFail.abort();
}}

// 4. Last-frame write fails -> flush propagates error cleanly, 0 unhandled
let flushErr = "";
const writerFlushFail = createOverlappedFrameWriter(async () => {{
  await delay(5);
  throw new Error("last frame write failed");
}});
await writerFlushFail.enqueue(Buffer.from([0]));
try {{
  await writerFlushFail.flush();
}} catch (err) {{
  flushErr = String(err.message);
}}

// Allow event loop to surface any stray unhandled rejections
await delay(25);

console.log(JSON.stringify({{
  maxInFlight,
  overlapOccurred,
  midFailureErr,
  outerCaptureErr,
  flushErr,
  unhandledCount,
}}));
"""
    res = _run_node_json(script)
    assert res["maxInFlight"] == 1
    assert res["overlapOccurred"] is True
    assert "EPIPE: ffmpeg died mid-capture" in res["midFailureErr"]
    assert res["outerCaptureErr"] == "CDP beginFrame failed"
    assert res["flushErr"] == "last frame write failed"
    assert res["unhandledCount"] == 0


def test_live_ffmpeg_mjpeg_fast_vs_png_medium_bt709_parity(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin is None or ffprobe_bin is None:
        pytest.skip("ffmpeg and ffprobe are required for live encode verification")

    width, height, fps, n_frames = 360, 640, 30, 30
    audio_wav = tmp_path / "audio.wav"
    gen_audio = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-t",
            "1.2",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            str(audio_wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen_audio.returncode == 0, gen_audio.stderr

    # Generate 30 synthetic JPEG q92 frames and 30 synthetic PNG frames in memory
    gen_mjpeg = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration=1",
            "-frames:v",
            str(n_frames),
            "-c:v",
            "mjpeg",
            "-q:v",
            "3",
            "-f",
            "image2pipe",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert gen_mjpeg.returncode == 0 and len(gen_mjpeg.stdout) > 0, gen_mjpeg.stderr.decode()

    gen_png = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration=1",
            "-frames:v",
            str(n_frames),
            "-c:v",
            "png",
            "-f",
            "image2pipe",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
    )
    assert gen_png.returncode == 0 and len(gen_png.stdout) > 0, gen_png.stderr.decode()

    backend = Chrome158CdpFfmpegBackend()
    graph = _make_graph(width=width, height=height, fps=fps)

    cases: list[tuple[str, bytes, dict[str, Any]]] = [
        ("mjpeg_veryfast", gen_mjpeg.stdout, {"profile": "4gb_safe", "frame_format": "jpeg"}),
        ("mjpeg_faster", gen_mjpeg.stdout, {"profile": "6gb_studio", "frame_format": "jpeg"}),
        (
            "png_medium",
            gen_png.stdout,
            {"profile": "6gb_studio", "frame_format": "png", "preset": "medium"},
        ),
    ]

    timings: dict[str, float] = {}
    for label, raw_frames, kwargs in cases:
        out_mp4 = tmp_path / f"{label}.mp4"
        args = backend.build_ffmpeg_args(graph, audio_wav, out_mp4, **kwargs)
        t0 = time.perf_counter()
        enc = subprocess.run(  # noqa: S603
            [ffmpeg_bin, *args[1:]],
            input=raw_frames,
            capture_output=True,
            check=False,
            timeout=30,
        )
        timings[label] = time.perf_counter() - t0
        assert enc.returncode == 0, f"{label} encode failed: {enc.stderr.decode()}"
        assert out_mp4.is_file() and out_mp4.stat().st_size > 0

        probe = subprocess.run(  # noqa: S603
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=codec_name,width,height,pix_fmt,color_space,color_primaries,color_transfer,color_range,nb_read_frames",
                "-of",
                "json",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert probe.returncode == 0, probe.stderr
        stream = json.loads(probe.stdout)["streams"][0]
        assert stream["codec_name"] == "h264"
        assert stream["width"] == width
        assert stream["height"] == height
        assert stream["pix_fmt"] == "yuv420p"
        assert stream["color_space"] == "bt709"
        assert stream["color_primaries"] == "bt709"
        assert stream["color_transfer"] == "bt709"
        assert stream["color_range"] == "tv"
        assert int(stream["nb_read_frames"]) == n_frames

    assert len(gen_mjpeg.stdout) < len(gen_png.stdout)
    assert all(elapsed > 0 for elapsed in timings.values())
