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
    SCENES_DIR / "depth_cutout.mjs",
    SCENES_DIR / "code_walkthrough.mjs",
    SCENES_DIR / "comic_drama.mjs",
    SCENES_DIR / "product_showcase.mjs",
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

// 1. Registry + declarative unknown fallback (generic kinetic_typo, or render_profile override)
const unknownFallbackSameAsGeneric =
  getSceneRenderer("nonexistent_scene_xyz") === getSceneRenderer("kinetic_typo");
const photoProfile = {{ render_profile: {{ default_scene_type: "photo_kenburns" }} }};
const profileFallbackSameAsPhoto =
  getSceneRenderer("nonexistent_scene_xyz", photoProfile) === getSceneRenderer("photo_kenburns");

// 2. Beat resolution (empty beats fallback + multi-beat transition window + determinism)
const emptyBeat = resolveActiveBeat([], 500, 3000);
const kpiProfile = {{ render_profile: {{ default_scene_type: "data_kpi_chart" }} }};
const profileEmptyBeat = resolveActiveBeat([], 500, 3000, kpiProfile);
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
  unknownFallbackSameAsGeneric,
  profileFallbackSameAsPhoto,
  emptyBeatSceneType: emptyBeat.beat.scene_type,
  profileEmptyBeatSceneType: profileEmptyBeat.beat.scene_type,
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
    assert len(res["sceneTypes"]) == 10
    assert set(res["registryKeys"]) == {
        "blueprint_puppet",
        "kinetic_typo",
        "photo_kenburns",
        "split_compare",
        "data_kpi_chart",
        "whiteboard_stroke",
        "depth_cutout",
        "code_walkthrough",
        "comic_drama",
        "product_showcase",
    }
    assert res["unknownFallbackSameAsGeneric"] is True
    assert res["profileFallbackSameAsPhoto"] is True
    assert res["emptyBeatSceneType"] == "kinetic_typo"
    assert res["profileEmptyBeatSceneType"] == "data_kpi_chart"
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


def test_cr19_fix10_explicit_null_audio_path_honored_over_output_master(tmp_path: Path) -> None:
    """#10: Explicit audio_path=null uses silent anullsrc instead of output_paths.audio_master."""
    nonexistent_master = str(tmp_path / "does_not_exist_master.m4a")
    explicit_null_bundle = {
        "composition_graph": {
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "total_duration_ms": 1500,
            "layers": [],
        },
        "audio_path": None,
        "output_paths": {"audio_master": nonexistent_master},
    }
    omitted_audio_bundle = {
        "composition_graph": {
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "total_duration_ms": 1500,
            "layers": [],
        },
        "output_paths": {"audio_master": nonexistent_master},
    }

    res = _run_node_esm_json(
        f"""
import {{ validateBundle }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const withNull = validateBundle({json.dumps(explicit_null_bundle)});
const omitted = validateBundle({json.dumps(omitted_audio_bundle)});
console.log(JSON.stringify({{
  nullAudioPath: withNull.audioPath,
  omittedAudioPath: omitted.audioPath,
}}));
"""
    )
    assert res["nullAudioPath"] is None
    assert res["omittedAudioPath"] == nonexistent_master

    null_bundle_path = tmp_path / "null_audio_bundle.json"
    null_bundle_path.write_text(json.dumps(explicit_null_bundle), encoding="utf-8")
    dry_null = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(null_bundle_path),
            "--output",
            str(tmp_path / "silent.mp4"),
            "--dry-run",
        ]
    )
    assert dry_null.returncode == 0, dry_null.stderr
    ffmpeg_null = json.loads(dry_null.stdout)["ffmpeg_args"]
    assert "anullsrc=channel_layout=stereo:sample_rate=48000" in ffmpeg_null
    assert nonexistent_master not in ffmpeg_null

    # CLI --audio override still wins over explicit audio_path: null when explicitly provided
    override_wav = str(tmp_path / "override.wav")
    dry_override = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(null_bundle_path),
            "--output",
            str(tmp_path / "override.mp4"),
            "--audio",
            override_wav,
            "--dry-run",
        ]
    )
    assert dry_override.returncode == 0, dry_override.stderr
    ffmpeg_override = json.loads(dry_override.stdout)["ffmpeg_args"]
    assert override_wav in ffmpeg_override
    assert "anullsrc=channel_layout=stereo:sample_rate=48000" not in ffmpeg_override


def test_cr19_fix11_kinetic_typo_dynamic_stagger_fits_short_beat() -> None:
    """#11: On a 400ms 8-word beat, every word (incl. the 8th) finishes entrance in durationMs."""
    kinetic_url = (SCENES_DIR / "kinetic_typo.mjs").as_uri()
    script = f"""
import {{ renderScene }} from {json.dumps(kinetic_url)};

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
      if (this.children.length === 0) return this._text;
      return this.children.map((c) => c.textContent).join("");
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
  const doc = {{ createElement(tag) {{ return new MockNode(tag.toLowerCase()); }} }};
  return doc;
}}

function collectWords(root) {{
  const out = [];
  const walk = (n) => {{
    if (n.className && n.className.includes("sc-kinetic-word")) {{
      out.push({{
        index: Number(n.getAttribute("data-word-index")),
        text: n.textContent,
        opacity: Number(n.style.opacity),
        clipPath: n.style.clipPath,
      }});
    }}
    for (const c of n.children || []) walk(c);
  }};
  walk(root);
  return out;
}}

const doc = makeMockDoc();
const shortHost = doc.createElement("div");
const eightWordHeadline = "یک دو سه چهار پنج شش هفت هشت";
renderScene(null, shortHost, {{
  width: 1080,
  height: 1920,
  fps: 30,
  localTimeMs: 400,
  durationMs: 400,
  progress: 1,
  beat: {{ id: "fast", scene_type: "kinetic_typo", props: {{ headline: eightWordHeadline }} }},
}});
const shortWords = collectWords(shortHost);

// Normal 2000ms 4-word beat keeps 75ms stagger (word 2 starts at 150ms -> opacity 0 at 150ms)
const normalHost = doc.createElement("div");
renderScene(null, normalHost, {{
  width: 1080,
  height: 1920,
  fps: 60,
  localTimeMs: 150,
  durationMs: 2000,
  progress: 0.075,
  beat: {{ id: "norm", scene_type: "kinetic_typo", props: {{ headline: "یک دو سه چهار" }} }},
}});
const normalWords = collectWords(normalHost);

console.log(JSON.stringify({{ shortWords, normalWords }}));
"""
    res = _run_node_esm_json(script)
    assert len(res["shortWords"]) == 8
    for word in res["shortWords"]:
        assert word["opacity"] >= 0.95, f"Word {word} stayed faded on 400ms 8-word beat"
    # Verify normal rhythm preserved on 2000ms beat: word 0 visible, word 2 just starting at 150ms
    assert res["normalWords"][0]["opacity"] > 0.9
    assert math.isclose(res["normalWords"][2]["opacity"], 0.0, abs_tol=1e-6)


def test_cr19_fix12_photo_kenburns_bundle_assets_allowlist() -> None:
    """#12: photo_kenburns only loads /assets/<key> when declared in bundle assets allowlist."""
    photo_url = (SCENES_DIR / "photo_kenburns.mjs").as_uri()
    script = f"""
import {{ renderScene }} from {json.dumps(photo_url)};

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
    get textContent() {{ return this._text; }}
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
  const doc = {{ createElement(tag) {{ return new MockNode(tag.toLowerCase()); }} }};
  return doc;
}}

function findImgSrc(root) {{
  let src = null;
  const walk = (n) => {{
    if (n.tagName === "img") src = n.getAttribute("src");
    for (const c of n.children || []) walk(c);
  }};
  walk(root);
  return src;
}}

const doc = makeMockDoc();
const runCase = (imageUrl, extraState = {{}}) => {{
  const host = doc.createElement("div");
  const out = renderScene(null, host, {{
    width: 1080,
    height: 1920,
    fps: 30,
    localTimeMs: 500,
    durationMs: 2000,
    beat: {{ id: "p", scene_type: "photo_kenburns", props: {{ image_url: imageUrl }} }},
    ...extraState,
  }});
  return {{ hasImage: out.hasImage, imgSrc: findImgSrc(host) }};
}};

const assets = {{ "vault/hero.jpg": "/srv/assets/vault/hero.jpg" }};
console.log(JSON.stringify({{
  declaredRel: runCase("vault/hero.jpg", {{ bundleAssets: assets }}),
  declaredPrefixed: runCase("/assets/vault/hero.jpg", {{ bundleAssets: assets }}),
  undeclaredWithMap: runCase("vault/missing.jpg", {{ bundleAssets: assets }}),
  undeclaredPrefixedWithMap: runCase("/assets/vault/missing.jpg", {{ bundleAssets: assets }}),
  emptyBundleAssets: runCase("/assets/vault/hero.jpg", {{ bundleAssets: {{}} }}),
  unitTestExplicitAssetsPath: runCase("/assets/unit_demo.jpg"),
  unitTestBareWithoutMap: runCase("unit_demo.jpg"),
}}));
"""
    res = _run_node_esm_json(script)
    assert res["declaredRel"] == {"hasImage": True, "imgSrc": "/assets/vault/hero.jpg"}
    assert res["declaredPrefixed"] == {"hasImage": True, "imgSrc": "/assets/vault/hero.jpg"}
    assert res["undeclaredWithMap"] == {"hasImage": False, "imgSrc": None}
    assert res["undeclaredPrefixedWithMap"] == {"hasImage": False, "imgSrc": None}
    assert res["emptyBundleAssets"] == {"hasImage": False, "imgSrc": None}
    assert res["unitTestExplicitAssetsPath"] == {
        "hasImage": True,
        "imgSrc": "/assets/unit_demo.jpg",
    }
    assert res["unitTestBareWithoutMap"] == {"hasImage": False, "imgSrc": None}


def test_cr19_fix13_and_fix15_normalize_theme_all_shapes_and_gradient_guard() -> None:
    """#13 & #15: normalizeTheme unifies 3 bundle shapes and keeps gradients out of Canvas."""
    from persiancraft.core.themes import resolve_theme_tokens

    swiss_pack = resolve_theme_tokens("swiss_minimal_paper", REPO_ROOT / "config")
    gradient_pack = {
        "id": "gradient_editorial",
        "palette": {
            "background": "#112233",
            "background_end": "#0A1420",
            "surface": "#16293F",
            "primary": "#38BDF8",
            "accent": "#FACC15",
            "text_primary": "#F8FAFC",
            "text_muted": "#CBD5E1",
        },
        "css_vars": {
            "--sc-bg": "linear-gradient(135deg, #112233 0%, #224466 100%)",
            "--sc-bg-end": "#0A1420",
            "--sc-radius-md": "8px",
        },
    }

    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    script = f"""
import {{ normalizeTheme }} from {json.dumps(registry_url)};

const swissPack = {json.dumps(swiss_pack)};
const gradPack = {json.dumps(gradient_pack)};

// (a) themePack is full normalized pack + optional flat override
const shapeA = normalizeTheme(swissPack, null);
// (b) themePack is string ID AND themeTokens is full normalized pack (runner.py format)
const shapeB = normalizeTheme("swiss_minimal_paper", swissPack);
// (c) themeTokens is flat --sc-* CSS custom property dict
const shapeC = normalizeTheme(null, {{
  "--sc-bg": "#F7F4EE",
  "--sc-bg-end": "#EDE8DE",
  "--sc-primary": "#E11D48",
  "--sc-radius-md": "4px",
}});
// #15: Gradient in css_vars["--sc-bg"] stays in css_vars while Canvas bg stays solid #112233
const gradNormalized = normalizeTheme("gradient_editorial", gradPack);
const flatGradOnly = normalizeTheme(null, {{
  "--sc-bg": "radial-gradient(circle, #112233, #000000)",
  "--sc-bg-end": "conic-gradient(#112233, #223344)",
}});

console.log(JSON.stringify({{
  shapeA,
  shapeB,
  shapeC,
  gradNormalized,
  flatGradOnly,
}}));
"""
    res = _run_node_esm_json(script)
    expected_swiss_bg = swiss_pack["palette"]["background"]
    assert expected_swiss_bg == "#F7F4EE"

    for key in ("shapeA", "shapeB"):
        norm = res[key]
        assert norm["id"] == "swiss_minimal_paper"
        assert norm["palette"]["bg"] == expected_swiss_bg
        assert norm["palette"]["bg_end"] == "#EDE8DE"
        assert norm["palette"]["text"] == "#111111"
        assert norm["palette"]["primary"] == "#E11D48"
        assert norm["css_vars"]["--sc-bg"] == expected_swiss_bg
        assert norm["css_vars"]["--sc-radius-md"] == "4px"

    assert res["shapeC"]["palette"]["bg"] == "#F7F4EE"
    assert res["shapeC"]["css_vars"]["--sc-radius-md"] == "4px"

    # #15 assertions
    assert res["gradNormalized"]["palette"]["bg"] == "#112233"
    assert res["gradNormalized"]["css_vars"]["--sc-bg"] == (
        "linear-gradient(135deg, #112233 0%, #224466 100%)"
    )
    assert not res["flatGradOnly"]["palette"]["bg"].lower().startswith("radial-gradient")
    assert not res["flatGradOnly"]["palette"]["bg_end"].lower().startswith("conic-gradient")
    assert res["flatGradOnly"]["css_vars"]["--sc-bg"] == "radial-gradient(circle, #112233, #000000)"


def test_cr19_fix13_14_15_live_stage_swiss_theme_gradient_and_composite_slots() -> None:
    """#13/#14/#15/#12 live Chromium stage verification:
    - swiss_minimal_paper sets #F7F4EE background + 4px --sc-radius-md (NOT Blueprint defaults)
    - per-scene composite slots (#sc-scene-outgoing z-index 1, #sc-scene-incoming z-index 2) keep
      incoming canvas + DOM strictly above outgoing DOM during wipes
    - linear-gradient --sc-bg stays in CSS while Canvas paints solid palette.background
    - undeclared photo_kenburns image_url produces zero <img> tags
    """
    chrome_bin = _discover_live_chrome()
    if chrome_bin is None:
        pytest.skip("Real Chromium is required for live stage verification")

    from persiancraft.core.themes import resolve_theme_tokens

    swiss_pack = resolve_theme_tokens("swiss_minimal_paper", REPO_ROOT / "config")

    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    css_text = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    assert 'id="sc-scene-outgoing"' in stage_html
    assert 'id="sc-scene-incoming"' in stage_html
    assert ".sc-scene-slot" in css_text
    assert "#sc-scene-outgoing" in css_text
    assert "#sc-scene-incoming" in css_text

    script = f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ spawn }} from "node:child_process";
import {{
  allocateEphemeralPort,
  buildChromeFlags,
  createStageServer,
  resolveChromeExecutable,
  terminateChildProcess,
}} from {json.dumps(CDP_PIPE_MJS.as_uri())};

const swissPack = {json.dumps(swiss_pack)};

async function waitForWsUrl(port, proc, getStderr, timeoutMs = 25000) {{
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {{
    if (proc && (proc.exitCode !== null || proc.signalCode !== null)) {{
      const detail = getStderr();
      throw new Error(
        `Chrome exited early (code=${{proc.exitCode}}, sig=${{proc.signalCode}}): ${{detail}}`,
      );
    }}
    try {{
      const resp = await fetch(`http://127.0.0.1:${{port}}/json/list`, {{
        signal: AbortSignal.timeout(2000),
      }});
      if (resp.ok) {{
        const pages = await resp.json();
        const page = pages.find((p) => p.type === "page" && p.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }}
    }} catch {{
      // retry until Chrome debugger opens
    }}
    await new Promise((r) => setTimeout(r, 100));
  }}
  throw new Error(`Timed out waiting for Chrome DevTools target: ${{getStderr()}}`);
}}

async function openCdp(wsUrl) {{
  const ws = new WebSocket(wsUrl);
  await new Promise((resolve, reject) => {{
    ws.addEventListener("open", () => resolve(), {{ once: true }});
    ws.addEventListener("error", (e) => reject(e), {{ once: true }});
  }});
  let nextId = 1;
  const pending = new Map();
  ws.addEventListener("message", (evt) => {{
    const msg = JSON.parse(String(evt.data));
    if (msg.id && pending.has(msg.id)) {{
      const {{ resolve, reject }} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
      else resolve(msg.result);
    }}
  }});
  return {{
    send(method, params = {{}}) {{
      const id = nextId++;
      return new Promise((resolve, reject) => {{
        pending.set(id, {{ resolve, reject }});
        ws.send(JSON.stringify({{ id, method, params }}));
      }});
    }},
    close() {{ ws.close(); }},
  }};
}}

const stageServer = await createStageServer(new Map(), 0);
const debugPort = await allocateEphemeralPort();
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "persiancraft-cr19-stage-"));
const autoNoSandbox =
  process.env.PERSIANCRAFT_CHROME_NO_SANDBOX === "1" ||
  (process.env.PERSIANCRAFT_CHROME_NO_SANDBOX !== "0" &&
    ((typeof process.getuid === "function" && process.getuid() === 0) ||
      process.env.CI === "true" ||
      process.env.GITHUB_ACTIONS === "true"));
const flags = buildChromeFlags(stageServer.port, {{
  width: 540,
  height: 960,
  remoteDebuggingPort: debugPort,
  userDataDir,
  noSandbox: autoNoSandbox,
}});
const chromeBin = resolveChromeExecutable();
const stageUrl = `http://127.0.0.1:${{stageServer.port}}/templates/stage.html`;

let chromeProc = null;
let cdp = null;
let chromeStderr = "";
try {{
  chromeProc = spawn(chromeBin, [...flags, stageUrl], {{
    shell: false,
    detached: true,
    stdio: ["ignore", "ignore", "pipe"],
  }});
  if (chromeProc.stderr) {{
    chromeProc.stderr.on("data", (chunk) => {{
      chromeStderr = (chromeStderr + String(chunk)).slice(-16384);
    }});
  }}
  const wsUrl = await waitForWsUrl(debugPort, chromeProc, () => chromeStderr.trim());
  cdp = await openCdp(wsUrl);
  await cdp.send("Runtime.enable");

  const evalVal = async (expression) => {{
    const r = await cdp.send("Runtime.evaluate", {{
      expression,
      returnByValue: true,
      awaitPromise: true,
    }});
    if (r.exceptionDetails) {{
      throw new Error(r.exceptionDetails.text || JSON.stringify(r.exceptionDetails));
    }}
    return r.result?.value;
  }};

  const deadline = Date.now() + 8000;
  while (Date.now() < deadline) {{
    if (await evalVal("Boolean(window.__PERSIANCRAFT_READY__)")) break;
    await new Promise((r) => setTimeout(r, 50));
  }}

  // 1. Load Shape (b) swiss_minimal_paper + 2-beat wipe transition (KPI DOM -> blueprint canvas)
  const swissBundle = {{
    composition_graph: {{
      width: 540,
      height: 960,
      fps: 30,
      total_duration_ms: 2000,
      layers: [],
    }},
    theme_pack: "swiss_minimal_paper",
    theme_tokens: swissPack,
    beats: [
      {{
        id: "kpi_out",
        scene_type: "data_kpi_chart",
        start_ms: 0,
        end_ms: 1000,
        transition_in: "cut",
        props: {{ chart_type: "kpi_counter", title: "شاخص رشد", target: 450 }},
      }},
      {{
        id: "bp_in",
        scene_type: "blueprint_puppet",
        start_ms: 1000,
        end_ms: 2000,
        transition_in: "wipe",
        transition_ms: 400,
        props: {{}},
      }},
    ],
  }};

  await evalVal(`window.__PERSIANCRAFT_LOAD__(${{JSON.stringify(swissBundle)}})`);

  const swissCheck = await evalVal(`(() => {{
    const rootStyle = getComputedStyle(document.documentElement);
    const bodyBg = getComputedStyle(document.body).backgroundColor;
    const canvas = document.getElementById("sc-canvas");
    const px = Array.from(canvas.getContext("2d").getImageData(4, 4, 1, 1).data);
    return {{
      scBg: rootStyle.getPropertyValue("--sc-bg").trim(),
      scRadiusMd: rootStyle.getPropertyValue("--sc-radius-md").trim(),
      bodyBg,
      topLeftPixel: px,
    }};
  }})()`);

  // Seek into mid-wipe transition (1200ms) and inspect composite slot hierarchy & z-index
  await evalVal("window.__PERSIANCRAFT_SEEK__(1200)");
  const wipeMid = await evalVal(`(() => {{
    const outSlot = document.getElementById("sc-scene-outgoing");
    const inSlot = document.getElementById("sc-scene-incoming");
    const outCanvas = document.getElementById("sc-canvas-outgoing");
    const outDom = document.getElementById("sc-scene-dom-outgoing");
    const inCanvas = document.getElementById("sc-canvas");
    const inDom = document.getElementById("sc-scene-root");
    return {{
      outHidden: outSlot.hidden,
      outZ: Number(getComputedStyle(outSlot).zIndex),
      inZ: Number(getComputedStyle(inSlot).zIndex),
      outContainsCanvas: outSlot.contains(outCanvas),
      outContainsDom: outSlot.contains(outDom),
      inContainsCanvas: inSlot.contains(inCanvas),
      inContainsDom: inSlot.contains(inDom),
      outDomChildCount: outDom.children.length,
      inClipPath: inSlot.style.clipPath,
    }};
  }})()`);

  // Seek past transition (1600ms) -> outgoing slot hidden & cleared
  await evalVal("window.__PERSIANCRAFT_SEEK__(1600)");
  const wipeSettled = await evalVal(`(() => {{
    const outSlot = document.getElementById("sc-scene-outgoing");
    const outDom = document.getElementById("sc-scene-dom-outgoing");
    const inSlot = document.getElementById("sc-scene-incoming");
    return {{
      outHidden: outSlot.hidden,
      outDomChildCount: outDom.children.length,
      inClipPath: inSlot.style.clipPath,
    }};
  }})()`);

  // 2. Gradient CSS --sc-bg + solid Canvas palette.background + undeclared photo_kenburns asset
  const gradPhotoBundle = {{
    composition_graph: {{
      width: 540,
      height: 960,
      fps: 30,
      total_duration_ms: 1000,
      layers: [],
    }},
    assets: {{}},
    theme_pack: "grad_test",
    theme_tokens: {{
      id: "grad_test",
      palette: {{ background: "#112233", background_end: "#112233" }},
      css_vars: {{
        "--sc-bg": "linear-gradient(135deg, #112233 0%, #224466 100%)",
        "--sc-bg-end": "#112233",
      }},
    }},
    beats: [
      {{
        id: "photo_missing",
        scene_type: "photo_kenburns",
        start_ms: 0,
        end_ms: 1000,
        transition_in: "cut",
        props: {{ image_url: "undeclared_404.jpg", vignette: false }},
      }},
    ],
  }};
  await evalVal(`window.__PERSIANCRAFT_LOAD__(${{JSON.stringify(gradPhotoBundle)}})`);
  const gradCheck = await evalVal(`(() => {{
    const scBg = getComputedStyle(document.documentElement).getPropertyValue("--sc-bg").trim();
    const imgCount = document.querySelectorAll("#sc-scene-root img").length;
    const canvasEl = document.getElementById("sc-canvas");
    const px = Array.from(canvasEl.getContext("2d").getImageData(4, 4, 1, 1).data);
    return {{ scBg, imgCount, topLeftPixel: px }};
  }})()`);

  console.log(JSON.stringify({{ swissCheck, wipeMid, wipeSettled, gradCheck }}));
}} finally {{
  if (cdp) cdp.close();
  if (chromeProc) await terminateChildProcess(chromeProc, {{ processGroup: true }});
  await stageServer.close();
  fs.rmSync(userDataDir, {{ recursive: true, force: true }});
}}
"""
    res = _run_node_esm_json(script, timeout=60)

    # #13 Swiss Minimal Paper applied to BOTH Stage CSS AND Canvas (NOT Blueprint defaults!)
    assert res["swissCheck"]["scBg"] == "#F7F4EE"
    assert res["swissCheck"]["scRadiusMd"] == "4px"
    assert res["swissCheck"]["bodyBg"] == "rgb(247, 244, 238)"
    r, g, b, _a = res["swissCheck"]["topLeftPixel"]
    assert r >= 230 and g >= 225 and b >= 215, (
        f"Expected warm Swiss paper canvas pixel, got RGB({r}, {g}, {b})"
    )

    # #14 Per-scene canvas+DOM composite layer ordering during wipe transition
    assert res["wipeMid"]["outHidden"] is False
    assert res["wipeMid"]["outZ"] == 1
    assert res["wipeMid"]["inZ"] == 2
    assert res["wipeMid"]["outContainsCanvas"] is True
    assert res["wipeMid"]["outContainsDom"] is True
    assert res["wipeMid"]["inContainsCanvas"] is True
    assert res["wipeMid"]["inContainsDom"] is True
    assert res["wipeMid"]["outDomChildCount"] > 0
    assert res["wipeMid"]["inClipPath"].startswith("inset(0")

    assert res["wipeSettled"]["outHidden"] is True
    assert res["wipeSettled"]["outDomChildCount"] == 0
    assert res["wipeSettled"]["inClipPath"] == "none"

    # #15 Gradient kept in CSS --sc-bg while Canvas paints solid #112233 + #12 zero <img>
    assert res["gradCheck"]["scBg"] == "linear-gradient(135deg, #112233 0%, #224466 100%)"
    assert res["gradCheck"]["imgCount"] == 0
    gr, gg, gb, ga = res["gradCheck"]["topLeftPixel"]
    assert ga == 255 and gr < 80 and gg < 100 and gb < 120, (
        f"Expected solid #112233-derived canvas pixel, got RGBA({gr}, {gg}, {gb}, {ga})"
    )


def test_wave5_overlays_60fps_dom_cache_stage_locale_and_cdp_pipe_no_circular_hop(
    tmp_path: Path,
) -> None:
    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    cdp_url = CDP_PIPE_MJS.as_uri()

    # 1. Verify overlays.js 60fps DOM cache skips full rebuild on identical consecutive frames
    cache_script = f"""
import {{
  renderCompositionLayers,
  invalidateOverlayRenderCache,
}} from {json.dumps(overlays_url)};

let createCount = 0;
let replaceChildrenCount = 0;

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
  get childNodes() {{ return this.children; }}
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
  replaceChildren() {{
    replaceChildrenCount += 1;
    this.children = [];
  }}
}}

const doc = {{
  createElement(tag) {{
    createCount += 1;
    return new MockNode(tag.toLowerCase());
  }},
  createTextNode(text) {{
    const n = new MockNode("#text");
    n._text = String(text);
    return n;
  }},
}};

const rootEl = new MockNode("div");
const graph = {{
  width: 1080,
  height: 1920,
  total_duration_ms: 4000,
  layers: [
    {{
      id: "wm",
      layer_type: "watermark",
      z_index: 40,
      opacity: 0.9,
      rect: {{ x: 60, y: 260, width: 180, height: 60 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ label: "PersianCraft" }},
    }},
    {{
      id: "system_rtl_captions",
      layer_type: "rtl_captions",
      z_index: 90,
      opacity: 1,
      rect: {{ x: 60, y: 1100, width: 840, height: 180 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ max_words_per_chunk: 3 }},
    }},
    {{
      id: "top_bar",
      layer_type: "progress_bar",
      z_index: 95,
      opacity: 1,
      rect: {{ x: 0, y: 0, width: 1080, height: 10 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{}},
    }},
  ],
}};
const timeline = {{
  words: [
    {{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 500 }},
    {{ word: "دنیا", display_word: "دنیا", start_ms: 500, end_ms: 1000 }},
  ],
}};

// Frame 1 (t=100ms): cold build
const r1 = renderCompositionLayers(rootEl, graph, 100, timeline);
const createsAfterF1 = createCount;
const clearsAfterF1 = replaceChildrenCount;

// Frame 2 (t=100ms exact): full cache hit -> 0 DOM creates, 0 clears
const r2 = renderCompositionLayers(rootEl, graph, 100, timeline);
const createsAfterF2 = createCount;
const clearsAfterF2 = replaceChildrenCount;

// Frame 3 (t=166ms same word, only progress bar advances): in-place update -> 0 DOM creates!
const r3 = renderCompositionLayers(rootEl, graph, 166, timeline);
const createsAfterF3 = createCount;
const clearsAfterF3 = replaceChildrenCount;
const progLayerEl = rootEl.children.find((c) => c.getAttribute("data-layer-id") === "top_bar");
const progRatioF3 = progLayerEl?.firstChild?.firstChild?.getAttribute("data-progress-ratio");

// Frame 4 (t=600ms next active word): invalidates cache -> rebuilds DOM
const r4 = renderCompositionLayers(rootEl, graph, 600, timeline);
const createsAfterF4 = createCount;

invalidateOverlayRenderCache(rootEl);
const r5 = renderCompositionLayers(rootEl, graph, 600, timeline);

console.log(JSON.stringify({{
  r1Hit: r1.cacheHit,
  r2Hit: r2.cacheHit,
  r3Hit: r3.cacheHit,
  r4Hit: r4.cacheHit,
  r5Hit: r5.cacheHit,
  createsAfterF1,
  createsAfterF2,
  createsAfterF3,
  createsAfterF4,
  clearsAfterF1,
  clearsAfterF2,
  clearsAfterF3,
  progRatioF3,
}}));
"""
    cache_res = _run_node_esm_json(cache_script)
    assert cache_res["r1Hit"] is False
    assert cache_res["r2Hit"] is True
    assert cache_res["r3Hit"] is True
    assert cache_res["r4Hit"] is False
    assert cache_res["r5Hit"] is False
    assert cache_res["createsAfterF1"] > 0
    assert cache_res["createsAfterF2"] == cache_res["createsAfterF1"]
    assert cache_res["createsAfterF3"] == cache_res["createsAfterF1"]
    assert cache_res["clearsAfterF2"] == cache_res["clearsAfterF1"]
    assert cache_res["clearsAfterF3"] == cache_res["clearsAfterF1"]
    assert cache_res["createsAfterF4"] > cache_res["createsAfterF3"]
    assert cache_res["progRatioF3"] == "0.0415"

    # 2. Verify stage.html drives lang, dir, feFlood stroke color, and proportional safe_area
    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    assert '<html lang="fa"' not in stage_html
    assert 'flood-color="var(--sc-stroke-color, #0F172A)"' in stage_html
    assert "resolveBundleLocale" in stage_html
    assert "computeProportionalSafeArea" in stage_html
    assert "invalidateOverlayRenderCache" in stage_html

    # 3. Verify cdp_pipe.mjs removed circular node -> python hop and supports silent --no-audio
    cdp_src = CDP_PIPE_MJS.read_text(encoding="utf-8")
    assert "persiancraft.providers.render.cdp_ffmpeg" in cdp_src  # error message only
    assert 'spawn(pyBin' not in cdp_src

    silent_args_res = _run_node_esm_json(
        f"""
import {{ buildFfmpegArgs }} from {json.dumps(cdp_url)};
const args = buildFfmpegArgs({{
  width: 1080,
  height: 1920,
  fps: 30,
  outputPath: "seg.mp4",
  noAudio: true,
}});
console.log(JSON.stringify({{ args }}));
"""
    )
    s_args = silent_args_res["args"]
    assert "-an" in s_args
    assert "-profile:v" in s_args and s_args[s_args.index("-profile:v") + 1] == "high"
    assert "-video_track_timescale" in s_args
    assert s_args[s_args.index("-video_track_timescale") + 1] == "90000"
    vf_val = s_args[s_args.index("-vf") + 1]
    assert "setsar=1" in vf_val
    assert "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709" in vf_val

    vp_bundle = tmp_path / "vp_bundle.json"
    vp_bundle.write_text(
        json.dumps(
            {
                "render_backend": "video_plate",
                "canvas": {"width": 360, "height": 640, "fps": 30, "total_duration_ms": 1000},
                "beats": [],
            }
        ),
        encoding="utf-8",
    )
    vp_proc = _run_node(
        [str(CDP_PIPE_MJS), "--bundle", str(vp_bundle), "--output", str(tmp_path / "out.mp4")]
    )
    assert vp_proc.returncode != 0
    assert "no longer spawns a circular node -> python subprocess" in vp_proc.stderr


def test_wave5_r5b_m5_css_direction_inherit_and_m6_cached_caption_chunks_in_place_mutation() -> (
    None
):
    """Verify m5 (.sc-layer direction: inherit) & m6 (getCachedCaptionChunks + mutation safety)."""
    css_text = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    sc_layer_start = css_text.index(".sc-layer {")
    sc_layer_end = css_text.index("}", sc_layer_start)
    sc_layer_block = css_text[sc_layer_start:sc_layer_end]
    assert "direction: inherit;" in sc_layer_block
    assert "direction: rtl;" not in sc_layer_block

    overlays_src = (TEMPLATES_DIR / "overlays.js").read_text(encoding="utf-8")
    pop_start = overlays_src.index("function populateLayerContent(")
    pop_end = overlays_src.index("function getActiveCaptionAnchorIdx(", pop_start)
    pop_body = overlays_src[pop_start:pop_end]
    assert "getCachedCaptionChunks(words, chunkSize)" in pop_body
    assert "computeCaptionChunks(" not in pop_body

    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    mut_res = _run_node_esm_json(
        f"""
import {{
  renderCompositionLayers,
  getActiveCaptionChunkText,
}} from {json.dumps(overlays_url)};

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
  get childNodes() {{ return this.children; }}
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
  createTextNode(text) {{
    const n = new MockNode("#text");
    n._text = String(text);
    return n;
  }},
}};

const rootEl = new MockNode("div");
const graph = {{
  width: 1080,
  height: 1920,
  total_duration_ms: 4000,
  layers: [
    {{
      id: "system_rtl_captions",
      layer_type: "rtl_captions",
      z_index: 90,
      opacity: 1,
      rect: {{ x: 60, y: 1100, width: 840, height: 180 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ max_words_per_chunk: 3, lang: "en" }},
    }},
  ],
}};
const sharedWords = [
  {{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 300 }},
  {{ word: "دنیا", display_word: "دنیا", start_ms: 300, end_ms: 600 }},
  {{ word: "خوب", display_word: "خوب", start_ms: 600, end_ms: 900 }},
  {{ word: "امروز", display_word: "امروز", start_ms: 900, end_ms: 1200 }},
];
const timeline = {{ words: sharedWords }};

renderCompositionLayers(rootEl, graph, 100, timeline);
const beforeText = getActiveCaptionChunkText(timeline, 100, 3);
const beforeDom = rootEl.textContent;

// Mutate same-length words array IN PLACE: word[2] becomes forward particle "در",
// forcing chunk 0 to shrink from [0,3) to [0,2) — fails if stale cache key is used!
sharedWords[2] = {{ word: "در", display_word: "در", start_ms: 600, end_ms: 900 }};
sharedWords[3] = {{ word: "تهران", display_word: "تهران", start_ms: 900, end_ms: 1200 }};

renderCompositionLayers(rootEl, graph, 100, timeline);
const afterText = getActiveCaptionChunkText(timeline, 100, 3);
const afterDom = rootEl.textContent;

// PR #48 Round 1 #8: Mutating an unsampled index (idx=2 in a 7-word array where 0, 3, 6
// stay unchanged) MUST still invalidate getCachedCaptionChunks!
const sevenWords = [
  {{ word: "یک", display_word: "یک", start_ms: 0, end_ms: 200 }},
  {{ word: "دو", display_word: "دو", start_ms: 200, end_ms: 400 }},
  {{ word: "سه", display_word: "سه", start_ms: 400, end_ms: 600 }},
  {{ word: "چهار", display_word: "چهار", start_ms: 600, end_ms: 800 }},
  {{ word: "پنج", display_word: "پنج", start_ms: 800, end_ms: 1000 }},
  {{ word: "شش", display_word: "شش", start_ms: 1000, end_ms: 1200 }},
  {{ word: "هفت", display_word: "هفت", start_ms: 1200, end_ms: 1400 }},
];
const sevenTimeline = {{ words: sevenWords }};
const sevenBefore = getActiveCaptionChunkText(sevenTimeline, 100, 3);
sevenWords[2] = {{ word: "در", display_word: "در", start_ms: 400, end_ms: 600 }};
const sevenAfter = getActiveCaptionChunkText(sevenTimeline, 100, 3);

// PR #48 Round 2: Words containing U+001F must not collide across word boundaries!
const usWords = [
  {{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 200 }},
  {{ word: "دنیا\\u001fخوب", display_word: "دنیا\\u001fخوب", start_ms: 200, end_ms: 400 }},
  {{ word: "در", display_word: "در", start_ms: 400, end_ms: 600 }},
  {{ word: "تهران", display_word: "تهران", start_ms: 600, end_ms: 800 }},
];
const usTimeline = {{ words: usWords }};
const usBefore = getActiveCaptionChunkText(usTimeline, 100, 3);
usWords[1] = {{ word: "دنیا", display_word: "دنیا", start_ms: 200, end_ms: 400 }};
usWords[2] = {{ word: "خوب\\u001fدر", display_word: "خوب\\u001fدر", start_ms: 400, end_ms: 600 }};
const usAfter = getActiveCaptionChunkText(usTimeline, 100, 3);

console.log(
  JSON.stringify({{
    beforeText,
    beforeDom,
    afterText,
    afterDom,
    sevenBefore,
    sevenAfter,
    usBefore,
    usAfter,
  }}),
);
"""
    )
    assert mut_res["beforeText"] == "سلام دنیا خوب"
    assert "خوب" in mut_res["beforeDom"]
    # Forward Persian particle "در" at index 2 pulls chunk 0 back to [0, 2) (zero stale cache!)
    assert mut_res["afterText"] == "سلام دنیا"
    assert "سلام" in mut_res["afterDom"] and "در" not in mut_res["afterDom"]
    assert mut_res["sevenBefore"] == "یک دو سه"
    assert mut_res["sevenAfter"] == "یک دو"
    assert mut_res["usBefore"] == "سلام دنیا\u001fخوب"
    assert mut_res["usAfter"] == "سلام دنیا خوب\u001fدر"

    # PR #48 CI flake fix: waitForPageWebSocketUrl defaults to 30000ms for cold CI Chromium launch
    cdp_src = CDP_PIPE_MJS.read_text(encoding="utf-8")
    assert "async function waitForPageWebSocketUrl(debugPort, timeoutMs = 30000)" in cdp_src
    assert "@param {number} [timeoutMs=30000]" in cdp_src



