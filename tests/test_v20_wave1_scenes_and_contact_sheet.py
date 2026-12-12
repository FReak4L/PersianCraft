"""PersianCraft v2.0 Wave 1 Track C tests: Polymorphic Scene Engine, ThemePackV2,
responsive @container CSS, in-stage spring transitions, --preview-frames, --contact-sheet,
and real live Chromium + FFmpeg E2E smoke renders.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
TEMPLATES_DIR = RENDERER_DIR / "templates"
SCENES_DIR = RENDERER_DIR / "scenes"
CDP_PIPE_MJS = ENGINE_DIR / "cdp_pipe.mjs"
NODE_BIN = shutil.which("node") or "/usr/bin/node"
OXLINT_BIN = shutil.which("oxlint")
FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")

SCENE_MJS_FILES = [
    SCENES_DIR / "registry.mjs",
    SCENES_DIR / "blueprint_puppet.mjs",
    SCENES_DIR / "kinetic_typo.mjs",
    SCENES_DIR / "photo_kenburns.mjs",
    SCENES_DIR / "split_compare.mjs",
    SCENES_DIR / "data_kpi_chart.mjs",
    SCENES_DIR / "whiteboard_stroke.mjs",
]

EDITORIAL_NOIR_GOLD_THEME: dict[str, Any] = {
    "id": "editorial_noir_gold",
    "palette": {
        "bg": "#0b0d14",
        "bg_end": "#171c2b",
        "surface": "rgba(18, 22, 34, 0.90)",
        "elevated": "rgba(28, 34, 52, 0.95)",
        "primary": "#d4af37",
        "accent": "#facc15",
        "text": "#f8fafc",
        "text_muted": "#cbd5e1",
        "active_word": "#facc15",
        "active_ink": "#0b0d14",
        "border": "rgba(212, 175, 55, 0.35)",
    },
    "css_vars": {
        "--sc-bg": "#0b0d14",
        "--sc-bg-end": "#171c2b",
        "--sc-surface": "rgba(18, 22, 34, 0.90)",
        "--sc-elevated": "rgba(28, 34, 52, 0.95)",
        "--sc-primary": "#d4af37",
        "--sc-accent": "#facc15",
        "--sc-text-color": "#f8fafc",
        "--sc-text-muted": "#cbd5e1",
        "--sc-active-word": "#facc15",
        "--sc-active-ink": "#0b0d14",
        "--sc-border": "rgba(212, 175, 55, 0.35)",
    },
}


def _run_node(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [NODE_BIN, *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout,
    )


def _run_node_esm_json(script: str, *, timeout: int = 30) -> Any:
    proc = _run_node(["--input-type=module", "-e", script], timeout=timeout)
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


def _discover_live_chrome() -> str | None:
    res = _run_node_esm_json(
        f"""
import fs from "node:fs";
import {{ resolveChromeExecutable }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const bin = resolveChromeExecutable();
console.log(JSON.stringify({{ bin, exists: fs.existsSync(bin) }}));
"""
    )
    if res["exists"]:
        return str(res["bin"])
    found = shutil.which(str(res["bin"]))
    return found


def _ffprobe_json(media_path: Path) -> dict[str, Any]:
    assert FFPROBE_BIN is not None
    proc = subprocess.run(  # noqa: S603
        [
            FFPROBE_BIN,
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,pix_fmt,color_space,color_primaries,color_transfer,color_range",
            "-show_entries",
            "format=duration,size",
            "-of",
            "json",
            str(media_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert proc.returncode == 0, f"ffprobe failed on {media_path}: {proc.stderr}"
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    "js_path",
    [CDP_PIPE_MJS, TEMPLATES_DIR / "overlays.js", *SCENE_MJS_FILES],
    ids=lambda p: p.name,
)
def test_node_syntax_check_and_determinism_hygiene(js_path: Path) -> None:
    assert js_path.is_file(), f"Missing JS/MJS file: {js_path}"
    proc = _run_node(["--check", str(js_path)])
    assert proc.returncode == 0, f"node --check failed for {js_path.name}: {proc.stderr}"

    if js_path.parent == SCENES_DIR:
        src = js_path.read_text(encoding="utf-8")
        assert "innerHTML" not in src
        assert "Math.random" not in src
        assert "requestAnimationFrame" not in src
        assert "setTimeout" not in src
        assert "letterSpacing" not in src
        assert "letter-spacing" not in src


def test_oxlint_passes_zero_errors_and_zero_npm_deps() -> None:
    pkg = json.loads((RENDERER_DIR / "package.json").read_text(encoding="utf-8"))
    assert pkg.get("dependencies", {}) == {}
    assert pkg.get("devDependencies", {}) == {}

    if OXLINT_BIN is None:
        pytest.skip("oxlint binary not installed")
    proc = subprocess.run(  # noqa: S603
        [OXLINT_BIN, "renderer/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"oxlint failed:\n{proc.stdout}\n{proc.stderr}"


def test_responsive_container_css_theme_vars_and_stage_html_structure() -> None:
    css_text = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    assert "container-type: size;" in css_text
    assert "container-name: stage;" in css_text
    assert "@container stage (aspect-ratio >= 1/1)" in css_text
    assert "var(--sc-width, 1080px)" in css_text
    assert "var(--sc-height, 1920px)" in css_text
    assert "@keyframes" not in css_text

    for token in (
        "--sc-bg:",
        "--sc-bg-end:",
        "--sc-surface:",
        "--sc-elevated:",
        "--sc-primary:",
        "--sc-accent:",
        "--sc-text-color:",
        "--sc-text-muted:",
        "--sc-active-word:",
        "--sc-active-ink:",
        "--sc-border:",
        "--sc-radius-md:",
        "--sc-font-headline:",
        "--sc-font-caption:",
        "--sc-motion-ease:",
        "--sc-grain-opacity:",
        "--sc-vignette:",
    ):
        assert token in css_text, f"Missing ThemePackV2 CSS var {token}"

    for cls in (".sc-scene-root", ".sc-scene-card", ".sc-scene-rtl"):
        assert cls in css_text, f"Missing scene helper class {cls}"

    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    canvas_pos = stage_html.index('id="sc-canvas"')
    scene_pos = stage_html.index('id="sc-scene-root"')
    overlay_pos = stage_html.index('id="sc-overlay-root"')
    assert canvas_pos < scene_pos < overlay_pos
    assert "../scenes/registry.mjs" in stage_html
    assert "sanitizeCssCustomProperty" in stage_html


def test_scene_registry_beat_resolution_transitions_and_all_6_scenes_determinism() -> None:
    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    script = f"""
import {{
  SCENE_TYPES,
  SCENE_REGISTRY,
  SUPPORTED_TRANSITIONS,
  getSceneRenderer,
  normalizeTheme,
  resolveActiveBeat,
  computeTransitionAlpha,
}} from {json.dumps(registry_url)};

function makeMockCtx() {{
  const calls = [];
  const noopGrad = {{ addColorStop() {{}} }};
  return {{
    calls,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineCap: "butt",
    lineJoin: "miter",
    globalAlpha: 1,
    createLinearGradient() {{ return noopGrad; }},
    createRadialGradient() {{ return noopGrad; }},
    fillRect(...a) {{ calls.push(["fillRect", ...a]); }},
    strokeRect(...a) {{ calls.push(["strokeRect", ...a]); }},
    clearRect() {{}},
    beginPath() {{}},
    closePath() {{}},
    moveTo() {{}},
    lineTo() {{}},
    arc() {{}},
    ellipse() {{}},
    rect() {{}},
    roundRect() {{}},
    fill() {{ calls.push(["fill"]); }},
    stroke() {{ calls.push(["stroke"]); }},
    save() {{}},
    restore() {{}},
    translate() {{}},
    scale() {{}},
    rotate() {{}},
  }};
}}

function makeMockDoc() {{
  class MockNode {{
    constructor(tag) {{
      this.tagName = tag;
      this.children = [];
      this.attributes = {{}};
      this.style = {{}};
      this.className = "";
      this._text = "";
      this.ownerDocument = doc;
    }}
    get firstChild() {{ return this.children[0] || null; }}
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      return this.children.length === 0
        ? this._text
        : this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const i = this.children.indexOf(child);
      if (i >= 0) this.children.splice(i, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{
    createElement(tag) {{ return new MockNode(tag.toLowerCase()); }},
    createElementNS(_ns, tag) {{ return new MockNode(tag.toLowerCase()); }},
  }};
  return doc;
}}

// 1. Registry + unknown fallback
const unknownFallbackSameAsBlueprint =
  getSceneRenderer("nonexistent_scene_xyz") === getSceneRenderer("blueprint_puppet");

// 2. Beat resolution (empty beats fallback + multi-beat transition window + determinism)
const emptyBeat = resolveActiveBeat([], 500, 3000);
const beats = [
  {{ id: "b1", scene_type: "kinetic_typo", start_ms: 0, end_ms: 1500, transition_in: "cut" }},
  {{
    id: "b2",
    scene_type: "data_kpi_chart",
    start_ms: 1500,
    end_ms: 3000,
    transition_in: "crossfade",
    transition_ms: 400,
  }},
];
const atStart = resolveActiveBeat(beats, 200, 3000);
const inTransA = resolveActiveBeat(beats, 1650, 3000);
const inTransB = resolveActiveBeat(beats, 1650, 3000);
const afterTrans = resolveActiveBeat(beats, 2200, 3000);
const pastEnd = resolveActiveBeat(beats, 3500, 3000);

// 3. Transition alpha determinism across all 5 modes
const transitionSamples = {{}};
for (const kind of SUPPORTED_TRANSITIONS) {{
  const a = computeTransitionAlpha(180, kind, 400, {{ fps: 60 }});
  const b = computeTransitionAlpha(180, kind, 400, {{ fps: 60 }});
  const end = computeTransitionAlpha(400, kind, 400, {{ fps: 60 }});
  transitionSamples[kind] = {{
    deterministic: JSON.stringify(a) === JSON.stringify(b),
    mid: a,
    endSettled: end.settled,
    endIncomingAlpha: end.incomingAlpha,
    endOutgoingAlpha: end.outgoingAlpha,
  }};
}}

// 4. Smoke render all 6 scenes across portrait & landscape
const theme = normalizeTheme({json.dumps(EDITORIAL_NOIR_GOLD_THEME)}, null);
const doc = makeMockDoc();
const sceneOutputs = {{}};
for (const sceneType of SCENE_TYPES) {{
  const host = doc.createElement("div");
  const ctx = makeMockCtx();
  const renderer = getSceneRenderer(sceneType);
  const res = renderer(ctx, host, {{
    width: 1080,
    height: 1920,
    fps: 30,
    timeMs: 600,
    localTimeMs: 600,
    durationMs: 2000,
    progress: 0.3,
    theme,
    seed: 42,
    beat: {{
      id: "test_" + sceneType,
      scene_type: sceneType,
      props: {{
        headline: "هوش مصنوعی در پرشین‌کرفت",
        title: "مقایسه عملکرد",
        image_url: "file:///etc/passwd",
        chart_type: "kpi_counter",
        target: 450,
      }},
    }},
  }});
  sceneOutputs[sceneType] = {{
    res,
    drawCalls: ctx.calls.length,
    domChildren: host.children.length,
  }};
}}

// Check split_compare flips to left_right on 16:9 landscape
const landHost = doc.createElement("div");
const landRes = getSceneRenderer("split_compare")(makeMockCtx(), landHost, {{
  width: 1920,
  height: 1080,
  fps: 30,
  timeMs: 500,
  localTimeMs: 500,
  durationMs: 2000,
  progress: 0.25,
  theme,
  seed: 42,
  beat: {{ id: "sp", scene_type: "split_compare", props: {{}} }},
}});

console.log(JSON.stringify({{
  sceneTypes: SCENE_TYPES,
  registryKeys: Object.keys(SCENE_REGISTRY),
  unknownFallbackSameAsBlueprint,
  emptyBeatSceneType: emptyBeat.beat.scene_type,
  atStartId: atStart.beat.id,
  inTrans: inTransA.inTransition,
  inTransPrevId: inTransA.previousBeat?.id,
  inTransDeterministic: JSON.stringify(inTransA) === JSON.stringify(inTransB),
  afterTransInTrans: afterTrans.inTransition,
  pastEndId: pastEnd.beat.id,
  transitionSamples,
  sceneOutputs,
  splitLandscapeLayout: landRes.layout,
}}));
"""
    res = _run_node_esm_json(script)
    assert len(res["sceneTypes"]) == 6
    assert set(res["registryKeys"]) == {
        "blueprint_puppet",
        "kinetic_typo",
        "photo_kenburns",
        "split_compare",
        "data_kpi_chart",
        "whiteboard_stroke",
    }
    assert res["unknownFallbackSameAsBlueprint"] is True
    assert res["emptyBeatSceneType"] == "blueprint_puppet"
    assert res["atStartId"] == "b1"
    assert res["inTrans"] is True
    assert res["inTransPrevId"] == "b1"
    assert res["inTransDeterministic"] is True
    assert res["afterTransInTrans"] is False
    assert res["pastEndId"] == "b2"

    for kind in ("cut", "crossfade", "slide_rtl", "zoom_through", "wipe"):
        sample = res["transitionSamples"][kind]
        assert sample["deterministic"] is True
        assert sample["endSettled"] is True
        assert math.isclose(sample["endIncomingAlpha"], 1.0)
        assert math.isclose(sample["endOutgoingAlpha"], 0.0)
        if kind != "cut":
            assert 0.0 < sample["mid"]["progress"] < 1.0

    # photo_kenburns MUST reject file:///etc/passwd
    assert res["sceneOutputs"]["photo_kenburns"]["res"]["hasImage"] is False
    # kinetic_typo MUST segment by word ("هوش مصنوعی در پرشین‌کرفت" -> 4 words, NOT per-character!)
    assert res["sceneOutputs"]["kinetic_typo"]["res"]["wordCount"] == 4
    # split_compare portrait vs landscape
    assert res["sceneOutputs"]["split_compare"]["res"]["layout"] == "top_bottom"
    assert res["splitLandscapeLayout"] == "left_right"
    # Every scene drew to canvas
    for scene_type in res["sceneTypes"]:
        assert res["sceneOutputs"][scene_type]["drawCalls"] > 0


def test_cdp_pipe_cli_preview_frames_contact_sheet_and_scenes_server(tmp_path: Path) -> None:
    script = f"""
import http from "node:http";
import {{
  createStageServer,
  parseCliArgs,
  parseContactSheetSpec,
  parsePreviewFramesSpec,
  resolveChromeExecutable,
}} from {json.dumps(CDP_PIPE_MJS.as_uri())};

const parsedPreview = parseCliArgs([
  "--bundle", "b.json", "--output", "out.jpg", "--preview-frames", "0, 1000, 2500",
]);
const parsedSheet = parseCliArgs([
  "--bundle", "b.json", "--output", "sheet.jpg", "--contact-sheet", "3x2",
]);

const badCases = [
  ["--bundle", "b.json", "--output", "o.jpg", "--preview-frames", ""],
  ["--bundle", "b.json", "--output", "o.jpg", "--preview-frames", "-100"],
  ["--bundle", "b.json", "--output", "o.jpg", "--preview-frames", "10.5"],
  [
    "--bundle",
    "b.json",
    "--output",
    "o.jpg",
    "--preview-frames",
    Array.from({{ length: 17 }}, (_, i) => i * 100).join(","),
  ],
  ["--bundle", "b.json", "--output", "o.jpg", "--contact-sheet", "0x2"],
  ["--bundle", "b.json", "--output", "o.jpg", "--contact-sheet", "7x2"],
  ["--bundle", "b.json", "--output", "o.jpg", "--contact-sheet", "5x5"],
  ["--bundle", "b.json", "--output", "o.jpg", "--contact-sheet", "abc"],
  ["--bundle", "b.json", "--output", "o.jpg", "--preview-frames", "0", "--contact-sheet", "2x2"],
];
const rejected = badCases.map((argv) => {{
  try {{
    parseCliArgs(argv);
    return false;
  }} catch {{
    return true;
  }}
}});

const srv = await createStageServer(new Map(), 0);
let sceneStatus = 0;
let sceneCacheControl = null;
let sceneTravStatus = 0;
let rawTravStatus = 0;
try {{
  const okResp = await fetch(`http://127.0.0.1:${{srv.port}}/scenes/registry.mjs`);
  sceneStatus = okResp.status;
  sceneCacheControl = okResp.headers.get("cache-control");
  const travResp = await fetch(`http://127.0.0.1:${{srv.port}}/scenes/%2e%2e/package.json`);
  sceneTravStatus = travResp.status;
  rawTravStatus = await new Promise((resolve, reject) => {{
    const req = http.request(
      {{
        host: "127.0.0.1",
        port: srv.port,
        path: "/scenes/../engine/cdp_pipe.mjs",
        method: "GET",
      }},
      (res) => {{
        res.resume();
        resolve(res.statusCode || 0);
      }},
    );
    req.on("error", reject);
    req.end();
  }});
}} finally {{
  await srv.close();
}}

console.log(JSON.stringify({{
  previewFrames: parsedPreview.previewFrames,
  contactSheet: parsedSheet.contactSheet,
  directPreviewParse: parsePreviewFramesSpec("0,500"),
  directSheetParse: parseContactSheetSpec("4x3"),
  rejected,
  chromeBin: resolveChromeExecutable(),
  sceneStatus,
  sceneCacheControl,
  sceneTravStatus,
  rawTravStatus,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["previewFrames"] == [0, 1000, 2500]
    assert res["contactSheet"] == {"cols": 3, "rows": 2, "tileCount": 6}
    assert res["directPreviewParse"] == [0, 500]
    assert res["directSheetParse"] == {"cols": 4, "rows": 3, "tileCount": 12}
    assert all(res["rejected"]), f"Expected all invalid CLI specs rejected: {res['rejected']}"
    assert res["sceneStatus"] == 200
    assert res["sceneCacheControl"] == "public, max-age=3600, immutable"
    assert res["sceneTravStatus"] in (403, 404)
    assert res["rawTravStatus"] in (403, 404)
    assert isinstance(res["chromeBin"], str) and len(res["chromeBin"]) > 0

    # Dry-run CLI verification for both --preview-frames and --contact-sheet
    bundle_path = tmp_path / "dry_bundle.json"
    bundle_path.write_text(
        json.dumps(
            {
                "composition_graph": {
                    "width": 1080,
                    "height": 1920,
                    "fps": 30,
                    "total_duration_ms": 2000,
                    "layers": [],
                }
            }
        ),
        encoding="utf-8",
    )

    p_dry = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_path),
            "--output",
            str(tmp_path / "p.jpg"),
            "--preview-frames",
            "0,1000",
            "--dry-run",
        ]
    )
    assert p_dry.returncode == 0, p_dry.stderr
    p_report = json.loads(p_dry.stdout)
    assert p_report["mode"] == "preview_frames"
    assert p_report["ffmpeg_args"] == []
    assert p_report["preview_frames"] == [0, 1000]

    cs_dry = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_path),
            "--output",
            str(tmp_path / "sheet.jpg"),
            "--contact-sheet",
            "3x2",
            "--dry-run",
        ]
    )
    assert cs_dry.returncode == 0, cs_dry.stderr
    cs_report = json.loads(cs_dry.stdout)
    assert cs_report["mode"] == "contact_sheet"
    assert "tile=3x2" in " ".join(cs_report["ffmpeg_args"])
    assert len(cs_report["contact_sheet"]["timestamps_ms"]) == 6


def test_live_e2e_chromium_ffmpeg_9x16_16x9_contact_sheet_and_preview_frames(
    tmp_path: Path,
) -> None:
    chrome_bin = _discover_live_chrome()
    if chrome_bin is None or FFMPEG_BIN is None or FFPROBE_BIN is None:
        pytest.skip(
            "Real Chromium, ffmpeg, and ffprobe are required for live E2E render smoke test"
        )

    # 1. Live 1.5s multi-scene Persian 9:16 (540x960 @ 30fps): kinetic_typo -> data_kpi_chart
    portrait_bundle = {
        "composition_graph": {
            "schema_version": "1.0",
            "project_id": "v20-e2e-portrait",
            "width": 540,
            "height": 960,
            "fps": 30,
            "total_duration_ms": 1500,
            "safe_zone_profile": "universal",
            "safe_area": {"x": 30, "y": 125, "width": 420, "height": 560},
            "layers": [
                {
                    "id": "captions",
                    "layer_type": "rtl_captions",
                    "z_index": 20,
                    "rect": {"x": 24, "y": 760, "width": 492, "height": 140},
                    "time_window": {"start_ms": 0, "end_ms": 1500},
                    "props": {},
                }
            ],
        },
        "theme_pack": EDITORIAL_NOIR_GOLD_THEME,
        "beats": [
            {
                "id": "hook_kinetic",
                "scene_type": "kinetic_typo",
                "start_ms": 0,
                "end_ms": 750,
                "transition_in": "cut",
                "props": {
                    "badge": "نسخه ۲.۰",
                    "headline": "موتور هوشمند ویدیوی فارسی",
                    "highlight_words": ["هوشمند", "فارسی"],
                    "subtitle": "رندر کاملاً قطعی با کروم و FFmpeg",
                },
            },
            {
                "id": "kpi_stats",
                "scene_type": "data_kpi_chart",
                "start_ms": 750,
                "end_ms": 1500,
                "transition_in": "crossfade",
                "transition_ms": 250,
                "props": {
                    "chart_type": "bar_stagger",
                    "title": "رشد سرعت تولید محتوا",
                    "bars": [
                        {"label": "هفته ۱", "value": 35},
                        {"label": "هفته ۲", "value": 68},
                        {"label": "هفته ۳", "value": 96, "highlight": True},
                    ],
                },
            },
        ],
        "word_timeline": {
            "version": "1.0",
            "source_aligner": "test",
            "total_duration_ms": 1500,
            "words": [
                {"word": "موتور", "display_word": "موتور", "start_ms": 0, "end_ms": 400},
                {"word": "هوشمند", "display_word": "هوشمند", "start_ms": 400, "end_ms": 900},
                {"word": "پرشین‌کرفت", "display_word": "پرشین‌کرفت", "start_ms": 900, "end_ms": 1500},
            ],
        },
    }
    portrait_bundle_path = tmp_path / "portrait_bundle.json"
    portrait_bundle_path.write_text(
        json.dumps(portrait_bundle, ensure_ascii=False), encoding="utf-8"
    )
    portrait_mp4 = tmp_path / "portrait_9x16.mp4"

    t0 = time.perf_counter()
    proc_9x16 = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(portrait_bundle_path),
            "--output",
            str(portrait_mp4),
            "--profile",
            "4gb_safe",
        ],
        timeout=90,
    )
    elapsed_9x16 = time.perf_counter() - t0
    assert proc_9x16.returncode == 0, f"9:16 live render failed:\n{proc_9x16.stderr}"
    assert portrait_mp4.is_file() and portrait_mp4.stat().st_size > 10_000

    probe_9x16 = _ffprobe_json(portrait_mp4)
    vstream_9x16 = next(s for s in probe_9x16["streams"] if s["codec_type"] == "video")
    assert vstream_9x16["codec_name"] == "h264"
    assert vstream_9x16["width"] == 540
    assert vstream_9x16["height"] == 960
    assert vstream_9x16["pix_fmt"] == "yuv420p"
    assert vstream_9x16["color_space"] == "bt709"
    assert vstream_9x16["color_primaries"] == "bt709"
    assert vstream_9x16["color_transfer"] == "bt709"
    assert elapsed_9x16 > 0

    # 2. Live 1.5s 16:9 (1280x720 @ 30fps): split_compare -> whiteboard_stroke with slide_rtl
    landscape_bundle = {
        "composition_graph": {
            "schema_version": "1.0",
            "project_id": "v20-e2e-landscape",
            "width": 1280,
            "height": 720,
            "fps": 30,
            "total_duration_ms": 1500,
            "safe_zone_profile": "universal",
            "safe_area": {"x": 64, "y": 48, "width": 1152, "height": 624},
            "layers": [],
        },
        "theme_pack": EDITORIAL_NOIR_GOLD_THEME,
        "beats": [
            {
                "id": "compare_16x9",
                "scene_type": "split_compare",
                "start_ms": 0,
                "end_ms": 750,
                "transition_in": "cut",
                "props": {
                    "slot_a": {"badge": "قبل", "title": "تدوین دستی", "metric": "۴ ساعت"},
                    "slot_b": {"badge": "بعد", "title": "پرشین‌کرفت", "metric": "۹۰ ثانیه"},
                    "active_slot": "b",
                },
            },
            {
                "id": "whiteboard_16x9",
                "scene_type": "whiteboard_stroke",
                "start_ms": 750,
                "end_ms": 1500,
                "transition_in": "slide_rtl",
                "transition_ms": 250,
                "props": {
                    "title": "معماری رندر بدون دیسک",
                    "steps": [
                        {"label": "۱. صحنه", "caption": "انتخاب قالب"},
                        {"label": "۲. کروم CDP", "caption": "فریم قطعی"},
                        {"label": "۳. خروجی MP4", "caption": "رنگ BT.709"},
                    ],
                },
            },
        ],
    }
    landscape_bundle_path = tmp_path / "landscape_bundle.json"
    landscape_bundle_path.write_text(
        json.dumps(landscape_bundle, ensure_ascii=False), encoding="utf-8"
    )
    landscape_mp4 = tmp_path / "landscape_16x9.mp4"

    proc_16x9 = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(landscape_bundle_path),
            "--output",
            str(landscape_mp4),
            "--profile",
            "4gb_safe",
        ],
        timeout=90,
    )
    assert proc_16x9.returncode == 0, f"16:9 live render failed:\n{proc_16x9.stderr}"
    assert landscape_mp4.is_file() and landscape_mp4.stat().st_size > 10_000

    probe_16x9 = _ffprobe_json(landscape_mp4)
    vstream_16x9 = next(s for s in probe_16x9["streams"] if s["codec_type"] == "video")
    assert vstream_16x9["codec_name"] == "h264"
    assert vstream_16x9["width"] == 1280
    assert vstream_16x9["height"] == 720
    assert vstream_16x9["pix_fmt"] == "yuv420p"
    assert vstream_16x9["color_space"] == "bt709"

    # 3. Live 3x2 contact sheet JPEG via --contact-sheet 3x2
    sheet_jpg = tmp_path / "contact_sheet_3x2.jpg"
    proc_sheet = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(portrait_bundle_path),
            "--output",
            str(sheet_jpg),
            "--contact-sheet",
            "3x2",
        ],
        timeout=60,
    )
    assert proc_sheet.returncode == 0, f"contact-sheet render failed:\n{proc_sheet.stderr}"
    sheet_report = json.loads(proc_sheet.stdout)
    assert sheet_report["mode"] == "contact_sheet"
    assert sheet_report["tile_count"] == 6
    assert sheet_jpg.is_file() and sheet_jpg.stat().st_size > 5_000

    probe_sheet = _ffprobe_json(sheet_jpg)
    vstream_sheet = next(s for s in probe_sheet["streams"] if s["codec_type"] == "video")
    assert vstream_sheet["codec_name"] == "mjpeg"
    assert vstream_sheet["width"] >= 1000
    assert vstream_sheet["height"] >= 1000

    # 4. Live --preview-frames 0,900 (no FFmpeg spawn!)
    preview_out = tmp_path / "preview.jpg"
    proc_preview = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(portrait_bundle_path),
            "--output",
            str(preview_out),
            "--preview-frames",
            "0,900",
        ],
        timeout=60,
    )
    assert proc_preview.returncode == 0, f"preview-frames failed:\n{proc_preview.stderr}"
    prev_report = json.loads(proc_preview.stdout)
    assert prev_report["mode"] == "preview_frames"
    assert prev_report["frame_count"] == 2
    prev_bytes = []
    for p_str in prev_report["output_paths"]:
        p_file = Path(p_str)
        assert p_file.is_file() and p_file.stat().st_size > 2_000
        prev_bytes.append(p_file.read_bytes())
    assert prev_bytes[0] != prev_bytes[1], "Preview frames at 0ms and 900ms must differ visually"
