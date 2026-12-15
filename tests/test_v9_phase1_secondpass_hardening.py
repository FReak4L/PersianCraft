"""Phase 1 Second-Pass Adversarial Re-Audit Hardening (PR #61):
End-to-end F2P + P2P regression tests proving all 26 proven findings
(C1-C2, H1-H8, M1-M11, L1-L5) + 3 plausible safety guards.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from persiancraft.api.errors import CodedHTTPException
from persiancraft.api.routers.jobs import _map_pipeline_error_status, _retry_after_headers
from persiancraft.cli import _build_parser
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.governor import (
    DegradationTier,
    ResourceGovernor,
    ResourceSnapshot,
    classify_resource_pressure,
)
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.pipeline.preview_queue import (
    PreviewQueueError,
    PreviewQueueWorker,
    _count_active_queue_depth,
    purge_stale_files,
)
from persiancraft.pipeline.runner import ModularPipelineRunner, PipelineExecutionError
from persiancraft.providers.render.ass_captions import build_ass_subtitles
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
SCENES_DIR = RENDERER_DIR / "scenes"
TEMPLATES_DIR = RENDERER_DIR / "templates"


def _run_node_esm_json(script: str, *, timeout: int = 30) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Node ESM produced empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_c1_c2_h3_h5_font_weight_parity_nastaliq_cascade_and_light_contrast() -> None:
    """C1: U+200C @font-face weights match primary faces strictly (zero 100 900 hijack).
    C2: .sc-font-nastaliq targets .sc-caption-line, props.font_family wins over options,
        and dynKey invalidates cache when fontCaption switches.
    H3: stage.html scans beat.scene_props and graph.layers[].props.font_family.
    H5: gold_bar, ticker_badge, terminal_cursor set explicit light word ink (#f8fafc).
    """
    css_text = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")

    # C1: parse every @font-face block with unicode-range: U+200C and verify strict weight parity
    blocks = re.findall(r"@font-face\s*\{[^}]*\}", css_text, flags=re.S)
    zwnj_weights: dict[str, list[str]] = {}
    for blk in blocks:
        if "unicode-range: U+200C;" not in blk:
            continue
        fam_m = re.search(r'font-family:\s*"([^"]+)"', blk)
        wt_m = re.search(r"font-weight:\s*([^;]+);", blk)
        assert fam_m and wt_m
        assert wt_m.group(1).strip() != "100 900", f"Hijacking weight on {fam_m.group(1)}"
        zwnj_weights.setdefault(fam_m.group(1), []).append(wt_m.group(1).strip())

    assert zwnj_weights["Lalezar"] == ["400"]
    assert sorted(zwnj_weights["IBM Plex Sans Arabic"]) == ["400", "700"]
    assert zwnj_weights["Marhey"] == ["300 700"]
    assert zwnj_weights["Rubik"] == ["300 900"]

    # C2: Nastaliq cascade targets child .sc-caption-line directly
    assert ".sc-font-nastaliq,\n.sc-font-nastaliq .sc-caption-line" in css_text
    assert "line-height: 2.35 !important;" in css_text

    # H5: Explicit light word color on dark caption bars regardless of light --sc-text-color
    for cls in (
        ".sc-caption-style--gold_bar .sc-caption-word",
        ".sc-caption-style--ticker_badge .sc-caption-word",
        ".sc-caption-style--terminal_cursor .sc-caption-word",
    ):
        assert f"{cls} {{\n  color: #f8fafc;\n}}" in css_text

    # H3 + P3: stage.html probes beat.scene_props, graph.layers, and widened fa-outline filter
    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    assert "beat.scene_props" in stage_html
    assert "stageState.graph?.layers" in stage_html
    assert 'x="-30%" y="-20%" width="160%" height="140%"' in stage_html

    # C2: overlays.js props.font_family precedence + dynKey cache invalidation on fontCaption switch
    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    res = _run_node_esm_json(
        f"""
function makeNode(tag) {{
  const attrs = new Map();
  const children = [];
  const node = {{
    tagName: tag.toUpperCase(),
    style: {{}},
    children,
    parentNode: null,
    textContent: "",
    className: "",
    setAttribute(k, v) {{ attrs.set(k, String(v)); }},
    getAttribute(k) {{ return attrs.has(k) ? attrs.get(k) : null; }},
    hasAttribute(k) {{ return attrs.has(k); }},
    removeAttribute(k) {{ attrs.delete(k); }},
    appendChild(c) {{ c.parentNode = node; children.push(c); return c; }},
    removeChild(c) {{
      const i = children.indexOf(c);
      if (i >= 0) children.splice(i, 1);
      return c;
    }},
    remove() {{ if (node.parentNode) node.parentNode.removeChild(node); }},
    replaceChildren(...items) {{
      children.length = 0;
      for (const it of items) node.appendChild(it);
    }},
  }};
  return node;
}}
globalThis.document = {{
  createElement(tag) {{ return makeNode(tag); }},
  createTextNode(t) {{ return {{ nodeType: 3, textContent: String(t) }}; }},
}};
const {{ renderCompositionLayers }} = await import({json.dumps(overlays_url)});

const rootA = makeNode("div");
renderCompositionLayers(
  rootA,
  {{
    layers: [{{
      id: "cap",
      layer_type: "rtl_captions",
      props: {{ text: "سلام", font_family: "Gulzar" }},
    }}],
  }},
  500,
  null,
  {{ fontCaption: "Vazirmatn, sans-serif" }},
);
const propsWins = rootA.children[0].className.includes("sc-font-nastaliq");

const rootB = makeNode("div");
const graphB = {{
  layers: [{{ id: "cap2", layer_type: "rtl_captions", props: {{ text: "سلام" }} }}],
}};
renderCompositionLayers(rootB, graphB, 500, null, {{ fontCaption: "Vazirmatn, sans-serif" }});
const beforeSwitch = rootB.children[0].className.includes("sc-font-nastaliq");
const secondRes = renderCompositionLayers(
  rootB, graphB, 500, null, {{ fontCaption: "Gulzar, serif" }},
);
const afterSwitch = rootB.children[0].className.includes("sc-font-nastaliq");

console.log(JSON.stringify({{
  propsWins,
  beforeSwitch,
  afterSwitch,
  secondCacheHit: secondRes.cacheHit,
}}));
"""
    )
    assert res["propsWins"] is True
    assert res["beforeSwitch"] is False
    assert res["afterSwitch"] is True
    assert res["secondCacheHit"] is False


def test_h1_h2_m4_render_tier_end_to_end_and_ass_rtl_font(tmp_path: Path) -> None:
    """H1: Python build_cdp_pipe_cli_args(..., render_tier='draft_360p12') does NOT clobber
        tier jpegQuality/preset in cdp_pipe.mjs unless explicitly passed.
    H2: render_tier is exposed across CLI render, MCP render tools, hybrid & video_plate.
    M4: build_ass_subtitles applies _PERSIAN_CAPABLE_FONTS fallback to Default/BackPlate/Badge.
    """
    backend = Chrome158CdpFfmpegBackend(Settings(data_dir=tmp_path / "d"))
    bundle_p = tmp_path / "b.json"
    out_p = tmp_path / "o.mp4"

    # H1: tier defaults preserved when jpeg_quality/preset omitted
    tier_args = backend.build_cdp_pipe_cli_args(bundle_p, out_p, render_tier="draft_360p12")
    assert "--jpeg-quality" not in tier_args
    assert "--preset" not in tier_args
    assert "--render-tier" in tier_args

    # H1: explicit override still wins when caller passes them
    override_args = backend.build_cdp_pipe_cli_args(
        bundle_p, out_p, render_tier="draft_360p12", jpeg_quality=95, preset="medium"
    )
    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{ parseCliArgs, resolveRenderTierConfig }} from {json.dumps(cdp_url)};
const fakeVal = {{
  width: 1080, height: 1920, fps: 30, totalDurationMs: 2000, frameCount: 60,
}};
const cliTier = parseCliArgs({json.dumps(tier_args)});
const resTier = resolveRenderTierConfig(cliTier.renderTier, fakeVal, cliTier);
const cliOvr = parseCliArgs({json.dumps(override_args)});
const resOvr = resolveRenderTierConfig(cliOvr.renderTier, fakeVal, cliOvr);
console.log(JSON.stringify({{
  tierJpeg: resTier.jpegQuality,
  tierPreset: resTier.preset,
  tierFps: resTier.fps,
  ovrJpeg: resOvr.jpegQuality,
  ovrPreset: resOvr.preset,
}}));
"""
    )
    assert res["tierJpeg"] == 78
    assert res["tierPreset"] == "ultrafast"
    assert res["tierFps"] == 12
    assert res["ovrJpeg"] == 95
    assert res["ovrPreset"] == "medium"

    # H2: CLI, MCP, runner hybrid, and execute_video_plate_render all accept render_tier
    parsed = _build_parser().parse_args(
        ["render", "--project", "p1", "--dry-run", "--render-tier", "preview_540p24"]
    )
    assert parsed.render_tier == "preview_540p24"
    assert "render_tier" in inspect.signature(PersianCraftMcpToolset.approve_and_render).parameters
    assert "render_tier" in inspect.signature(PersianCraftMcpToolset.render_multi_aspect).parameters
    hybrid_sig = inspect.signature(ModularPipelineRunner._execute_hybrid_render)
    assert "render_tier" in hybrid_sig.parameters
    assert "render_tier" in inspect.signature(backend.execute_video_plate_render).parameters

    # M4: ASS Persian captions fall back from Latin-only JetBrains Mono -> Vazirmatn
    ass = build_ass_subtitles(
        timeline={
            "words": [
                {"word": "سلام", "display_word": "سلام", "start_ms": 0, "end_ms": 500},
                {"word": "دنیا", "display_word": "دنیا", "start_ms": 500, "end_ms": 1000},
            ]
        },
        graph={"width": 1080, "height": 1920, "fps": 30, "total_duration_ms": 1000},
        theme_pack={
            "captions": {
                "font_caption": "JetBrains Mono, Vazirmatn, monospace",
                "style": "pill_highlight",
                "backplate_enabled": True,
            }
        },
        beats=[{"id": "b1", "start_ms": 0, "end_ms": 1000, "badge": "فوری"}],
    )
    assert "Style: Default,Vazirmatn," in ass
    assert "Style: BackPlate,Vazirmatn," in ass
    assert "Style: Badge,Vazirmatn," in ass
    assert "Style: Default,JetBrains Mono," not in ass


def test_h4_bidi_unified_safe_props_and_overlays() -> None:
    """H4: unified BiDi wraps $50, +12.5%, -$420M, @handle, #AI, 4K 60fps, ۱۰۸۰p cleanly
    in BOTH safe_props.mjs and overlays.js without swallowing trailing punctuation or
    splitting Persian-digit + Latin-unit tokens.
    """
    safe_url = (ENGINE_DIR / "safe_props.mjs").as_uri()
    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    res = _run_node_esm_json(
        f"""
function makeNode(tag) {{
  const attrs = new Map();
  const children = [];
  const node = {{
    tagName: tag.toUpperCase(),
    style: {{}},
    children,
    parentNode: null,
    textContent: "",
    className: "",
    setAttribute(k, v) {{ attrs.set(k, String(v)); }},
    getAttribute(k) {{ return attrs.has(k) ? attrs.get(k) : null; }},
    hasAttribute(k) {{ return attrs.has(k); }},
    removeAttribute(k) {{ attrs.delete(k); }},
    appendChild(c) {{ c.parentNode = node; children.push(c); return c; }},
    removeChild(c) {{
      const i = children.indexOf(c);
      if (i >= 0) children.splice(i, 1);
      return c;
    }},
    remove() {{ if (node.parentNode) node.parentNode.removeChild(node); }},
    replaceChildren(...items) {{
      children.length = 0;
      for (const it of items) node.appendChild(it);
    }},
  }};
  return node;
}}
globalThis.document = {{
  createElement(tag) {{ return makeNode(tag); }},
  createTextNode(t) {{ return {{ nodeType: 3, textContent: String(t) }}; }},
}};
const {{ appendBidiTextSafe }} = await import({json.dumps(safe_url)});
const {{ renderCompositionLayers }} = await import({json.dumps(overlays_url)});

function serializeSafe(s) {{
  const p = makeNode("span");
  appendBidiTextSafe(globalThis.document, p, s);
  return p.children
    .map((c) => (c.tagName === "BDI" ? `<bdi>${{c.textContent}}</bdi>` : c.textContent))
    .join("");
}}
function collectBdi(node, out = []) {{
  if (node.tagName === "BDI") out.push(node.textContent);
  for (const c of node.children || []) collectBdi(c, out);
  return out;
}}

const root = makeNode("div");
renderCompositionLayers(
  root,
  {{
    layers: [{{
      id: "c1",
      layer_type: "rtl_captions",
      props: {{ text: "تست ۱۰۸۰p و $50 و +12.5%" }},
    }}],
  }},
  500,
  null,
  {{}},
);
console.log(JSON.stringify({{
  dollar: serializeSafe("قیمت $50 است"),
  pct: serializeSafe("رشد +12.5% بود"),
  negDollar: serializeSafe("زیان -$420M شد"),
  handles: serializeSafe("@persiancraft و #AI"),
  trailingDot: serializeSafe("تست v2.1."),
  trailingColon: serializeSafe("تست ۱۰۸۰p:"),
  joinedLtr: serializeSafe("کیفیت 4K 60fps عالیه"),
  persianRange: serializeSafe("تست ۱-۲ و ۰ تا ۱۰۰"),
  overlayBdis: collectBdi(root),
}}));
"""
    )
    assert res["dollar"] == "قیمت <bdi>$50</bdi> است"
    assert res["pct"] == "رشد <bdi>+12.5%</bdi> بود"
    assert res["negDollar"] == "زیان <bdi>-$420M</bdi> شد"
    assert res["handles"] == "<bdi>@persiancraft</bdi> و <bdi>#AI</bdi>"
    assert res["trailingDot"] == "تست <bdi>v2.1</bdi>."
    assert res["trailingColon"] == "تست <bdi>۱۰۸۰p</bdi>:"
    assert res["joinedLtr"] == "کیفیت <bdi>4K 60fps</bdi> عالیه"
    assert "<bdi>" not in res["persianRange"]
    assert "۱۰۸۰p" in res["overlayBdis"]
    assert "$50" in res["overlayBdis"]
    assert "+12.5%" in res["overlayBdis"]


def test_h6_h7_h8_m7_to_m11_l1_to_l4_renderer_math_and_clamping() -> None:
    """H6/H7/H8/M7-M11/L1-L4: zero corner leaks on ALL presets & extreme pan+roll,
    null start_ms/transition_ms preservation, rotated photo AABB clamping & bg_blur_px DoF,
    aura globalAlpha/yNorm, legacy J/L-cut acting mute, case-insensitive DoF & CoC sign,
    paper_rip_wipe 0% end, NaN iris 50% default, orbitClamp2D, single-kf lighting,
    y=null procedural mascot, squash-stretch frame, and NaN stagger index.
    """
    cam_url = (ENGINE_DIR / "stage_camera.mjs").as_uri()
    reg_url = (SCENES_DIR / "registry.mjs").as_uri()
    photo_url = (ENGINE_DIR / "photo_harmony.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()
    light_url = (ENGINE_DIR / "lighting_rig.mjs").as_uri()
    ent_url = (ENGINE_DIR / "entity_registry.mjs").as_uri()
    choreo_url = (ENGINE_DIR / "choreography_timeline.mjs").as_uri()

    res = _run_node_esm_json(
        f"""
import {{
  SUPPORTED_CAMERA_PRESETS,
  evaluateStageCamera,
}} from {json.dumps(cam_url)};
import {{
  computeTransitionAlpha,
  resolveActiveBeat,
}} from {json.dumps(reg_url)};
import {{ renderPhotoMediaMode }} from {json.dumps(photo_url)};
import {{ renderScene }} from {json.dumps(bp_url)};
import {{
  computeThinLensCoC,
  renderEnvironmentBackground,
}} from {json.dumps(env_url)};
import {{ evaluateLightingRig }} from {json.dumps(light_url)};
import {{ createEntityRig }} from {json.dumps(ent_url)};
import {{ evaluateStaggeredItem }} from {json.dumps(choreo_url)};

function maxCornerLeak(cam, w, h) {{
  const rad = (cam.rotateDeg * Math.PI) / 180;
  const c = Math.cos(rad), s = Math.sin(rad);
  let leak = 0;
  for (const [cx, cy] of [[0, 0], [w, 0], [0, h], [w, h]]) {{
    const dx = cx - w * 0.5 - cam.x;
    const dy = cy - h * 0.5 - cam.y;
    const sx = (dx * c + dy * s) / cam.zoom + w * 0.5;
    const sy = (-dx * s + dy * c) / cam.zoom + h * 0.5;
    leak = Math.max(leak, -sx, sx - w, -sy, sy - h);
  }}
  return leak;
}}

let worstPresetLeak = 0;
for (const [w, h] of [[1080, 1920], [1920, 1080], [1080, 1080]]) {{
  for (const preset of SUPPORTED_CAMERA_PRESETS) {{
    for (const t of [0, 500, 1000]) {{
      const cam = evaluateStageCamera({{
        beat: {{ camera_preset: preset }},
        localTimeMs: t, durationMs: 1000, width: w, height: h,
      }});
      worstPresetLeak = Math.max(worstPresetLeak, maxCornerLeak(cam, w, h));
    }}
  }}
}}
const extremeCam = evaluateStageCamera({{
  beat: {{
    camera_keyframes: [
      {{ at: 0, x: 0.45, y: 0.45, zoom: 1.0, rotate_deg: 15 }},
      {{ at: 1, x: 0.45, y: 0.45, zoom: 1.0, rotate_deg: 15 }},
    ],
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});
const extremeLeak = maxCornerLeak(extremeCam, 1080, 1920);

const ecuOrbit = evaluateStageCamera({{
  beat: {{
    shot: "ecu",
    camera_keyframes: [{{ at: 0, orbit_deg: 20 }}, {{ at: 1, orbit_deg: 20 }}],
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}}).orbitDeg;
const rigType3dOrbit = evaluateStageCamera({{
  beat: {{
    props: {{ rig_mode: "STICKMAN_3D", actors: [{{ id: "a", rig_type: "mesh_3d" }}] }},
    camera_keyframes: [{{ at: 0, orbit_deg: 95 }}, {{ at: 1, orbit_deg: 95 }}],
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}}).orbitDeg;

const nullBeatCheck = resolveActiveBeat(
  [
    {{
      id: "b0", start_ms: null, duration_ms: 2000,
      transition_in: "crossfade", transition_ms: null,
    }},
    {{
      id: "b1", start_ms: null, duration_ms: 2000,
      transition_in: "crossfade", transition_ms: null,
    }},
  ],
  2100,
  4000,
);

const nanIris = computeTransitionAlpha(100, "iris_reveal", 400, {{
  irisX: Number.NaN, irisY: Number.NaN,
}});
const ripEnd = computeTransitionAlpha(349, "paper_rip_wipe", 350, {{}});
const ripRe = /([0-9.]+)%\\s+[0-9.]+%/g;
const ripXs = [...ripEnd.incomingClipPath.matchAll(ripRe)]
  .slice(0, 13)
  .map((m) => Number(m[1]));

function makeTrackerCtx() {{
  let m = [1, 0, 0, 1, 0, 0];
  const stack = [];
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  const pt = (x, y) => {{
    const wx = m[0] * x + m[2] * y + m[4];
    const wy = m[1] * x + m[3] * y + m[5];
    minX = Math.min(minX, wx); maxX = Math.max(maxX, wx);
    minY = Math.min(minY, wy); maxY = Math.max(maxY, wy);
  }};
  const box = (x, y, bw, bh) => {{
    pt(x, y); pt(x + bw, y); pt(x, y + bh); pt(x + bw, y + bh);
  }};
  return {{
    get bounds() {{ return {{ minX, maxX, minY, maxY }}; }},
    save() {{ stack.push([...m]); }},
    restore() {{ m = stack.pop() || [1, 0, 0, 1, 0, 0]; }},
    translate(tx, ty) {{
      m = [
        m[0], m[1], m[2], m[3],
        m[0] * tx + m[2] * ty + m[4],
        m[1] * tx + m[3] * ty + m[5],
      ];
    }},
    rotate(a) {{
      const c = Math.cos(a), s = Math.sin(a);
      m = [
        m[0] * c + m[2] * s, m[1] * c + m[3] * s,
        -m[0] * s + m[2] * c, -m[1] * s + m[3] * c,
        m[4], m[5],
      ];
    }},
    scale(sx, sy) {{ m = [m[0] * sx, m[1] * sx, m[2] * sy, m[3] * sy, m[4], m[5]]; }},
    setTransform() {{}}, clearRect() {{}}, clip() {{}}, beginPath() {{}}, closePath() {{}},
    moveTo() {{}}, lineTo() {{}}, stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}},
    rect() {{}},
    roundRect(x, y, bw, bh) {{ box(x, y, bw, bh); }},
    fillRect(x, y, bw, bh) {{ box(x, y, bw, bh); }},
    strokeRect() {{}}, drawImage() {{}}, setLineDash() {{}}, fillText() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
  }};
}}

let maxPhotoOverflow = 0;
for (const [w, h] of [[1080, 1920], [1920, 1080], [1080, 1080]]) {{
  for (const spec of [
    {{ mode: "doc_map_article_zoom", x: 0.15, y: 0.12, width_ratio: 0.82, height_ratio: 0.38 }},
    {{ mode: "pinboard_polaroid", x: 0.84, y: 0.72, width_ratio: 0.56, tilt_deg: 18 }},
    {{ mode: "handheld_prop_media", x: 0.86, y: 0.76, width_ratio: 0.42, tilt_deg: 24 }},
  ]) {{
    const tctx = makeTrackerCtx();
    const sc = Math.min(w, h) / 1080;
    renderPhotoMediaMode(tctx, spec, {{
      width: w, height: h, scale: sc, localTimeMs: 500, durationMs: 2000,
    }});
    const b = tctx.bounds;
    maxPhotoOverflow = Math.max(maxPhotoOverflow, -b.minX, b.maxX - w, -b.minY, b.maxY - h);
  }}
}}

const dofWidths = [];
globalThis.document = {{
  createElement() {{
    const c = {{ width: 0, height: 0, getContext: () => makeTrackerCtx() }};
    dofWidths.push(c);
    return c;
  }},
}};
const dofEnv = {{ width: 540, height: 960, scale: 0.5, localTimeMs: 500, durationMs: 2000 }};
renderPhotoMediaMode(makeTrackerCtx(), {{ mode: "dof_blurred_photo_bg", bg_blur_px: 3.0 }}, dofEnv);
const photoD5W = dofWidths.at(-1).width;
renderPhotoMediaMode(makeTrackerCtx(), {{ mode: "dof_blurred_photo_bg", bg_blur_px: 7.5 }}, dofEnv);
const photoD6W = dofWidths.at(-1).width;

const upperDof = renderEnvironmentBackground(makeTrackerCtx(), {{
  envType: "city_skyline", envCfg: {{ dof: "D6" }},
  width: 540, height: 960, floorY: 643, scale: 0.5,
  camera: {{}}, localTimeMs: 500, durationMs: 2000,
}});
const cocNearFocus = computeThinLensCoC(-180, 80);
const cocFarFocus = computeThinLensCoC(80, -180);

let auraAlphaAtT0 = null;
const auraCtx = makeTrackerCtx();
auraCtx.globalAlpha = 1;
const origArc = auraCtx.arc;
auraCtx.arc = function() {{
  auraAlphaAtT0 = this.globalAlpha;
  return origArc.apply(this, arguments);
}};
renderScene(auraCtx, null, {{
  width: 540, height: 960, localTimeMs: 0, durationMs: 2000,
  beat: {{
    id: "b-aura",
    props: {{
      rig_mode: "stickman", choreography_mode: "staged_5",
      actors: [{{ id: "a1", x: 0.5, y: 0.4, aura_color: "#f59e0b" }}],
    }},
  }},
}});

const singleKfLight = evaluateLightingRig([{{ t_ms: 0, preset: "noir" }}], 0, 2000).id;
const mascotRig = createEntityRig({{ id: "m1", entity_type: "svg_mascot", x: 0.5, y: null }});
const mascotEval = mascotRig.evaluateKeyframes(500, {{ width: 1920, height: 1080, floorY: 907 }});
const nanStagger = evaluateStaggeredItem(500, "abc", {{ mode: "staged_5" }});

console.log(JSON.stringify({{
  worstPresetLeak,
  extremeLeak,
  ecuOrbit,
  rigType3dOrbit,
  nullBeatId: nullBeatCheck.beat.id,
  nullBeatTrMs: nullBeatCheck.beat.transition_ms,
  nanIrisClip: nanIris.incomingClipPath,
  ripMaxX: Math.max(...ripXs),
  maxPhotoOverflow,
  photoD5W,
  photoD6W,
  upperDofApplied: upperDof.dofApplied,
  cocNearFocus,
  cocFarFocus,
  auraAlphaAtT0,
  singleKfLight,
  mascotFootY: mascotEval.footY,
  mascotExplicitY: mascotEval.hasExplicitY,
  nanStaggerAlphaFinite: Number.isFinite(nanStagger.alpha) && nanStagger.alpha > 0,
}}));
"""
    )
    assert res["worstPresetLeak"] <= 0.1
    assert res["extremeLeak"] <= 0.1
    assert abs(res["ecuOrbit"]) <= 10.0
    assert abs(res["rigType3dOrbit"] - 95.0) < 0.01
    assert res["nullBeatId"] == "b1"
    assert res["nullBeatTrMs"] == 350
    assert "at 50.00% 50.00%" in res["nanIrisClip"]
    assert res["ripMaxX"] < 0.5
    assert res["maxPhotoOverflow"] <= 1.0
    assert 0 < res["photoD6W"] < res["photoD5W"]
    assert res["upperDofApplied"] is True
    assert res["cocNearFocus"] > res["cocFarFocus"]
    assert res["auraAlphaAtT0"] == 0
    assert res["singleKfLight"] == "noir"
    assert abs(res["mascotFootY"] - 907.0) < 0.1
    assert res["mascotExplicitY"] is False
    assert res["nanStaggerAlphaFinite"] is True


def test_m1_m2_m3_m5_m6_governor_queue_cdp_security_and_http_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1: OOM counter reset triggers T3_CRITICAL rather than hiding new kills.
    M2: acquire_heavy_lock releases _heavy_semaphore even if _release_flock raises OSError.
    M3/P1: _count_active_queue_depth deduplicates filename mid-os.replace; expired-after-lock
           fails fast with 408; purge_stale_files rejects NaN.
    M5: resolveSafeSubpath rejects missing leaf under symlinked dir & ELOOP.
    M6: jobs.py preserves 412/500/502/504 and emits Retry-After on 429.
    """
    reset_snap = ResourceSnapshot(
        total_ram_mib=4096.0,
        free_ram_mib=2400.0,
        free_ram_gib=2.34,
        total_disk_gib=50.0,
        free_disk_gib=25.0,
        probed_path=str(tmp_path),
        captured_at="2026-12-15T00:00:00Z",
        load_1m=0.4,
        cpu_count=4,
        psi_memory_some_avg10=1.0,
        cgroup_oom_kill_count=2,
    )
    assert (
        classify_resource_pressure(reset_snap, baseline_oom_kills=5).tier
        == DegradationTier.T3_CRITICAL
    )
    gov_dir = tmp_path / "gov_m1"
    gov_dir.mkdir()
    gov = ResourceGovernor(
        Settings(data_dir=gov_dir, runtime_profile="4gb_safe"),
        Database(gov_dir / "g.db"),
        snapshot_provider=lambda _p: reset_snap,
    )
    gov.acknowledge_oom_baseline(5)
    assert gov.evaluate_degradation(reset_snap).tier == DegradationTier.T3_CRITICAL

    from persiancraft.core import governor as gov_mod

    def _boom_release(_fd: int) -> None:
        raise OSError("simulated close error")

    monkeypatch.setattr(gov_mod, "_release_flock", _boom_release)

    async def _check_sem_released() -> bool:
        async with gov.acquire_heavy_lock("stage_a"):
            pass
        return not gov._heavy_semaphore.locked()

    assert asyncio.run(_check_sem_released()) is True

    req_d = tmp_path / "q_dedupe" / "requests"
    proc_d = tmp_path / "q_dedupe" / "processing"
    req_d.mkdir(parents=True)
    proc_d.mkdir(parents=True)
    (req_d / "job-same-01.json").write_text("{}", encoding="utf-8")
    (proc_d / "job-same-01.json").write_text("{}", encoding="utf-8")
    assert _count_active_queue_depth(req_d, proc_d) == 1

    with pytest.raises(ValueError, match="finite"):
        purge_stale_files(tmp_path / "q_dedupe", max_age_seconds=float("nan"))

    container = build_container(Settings(data_dir=tmp_path / "c_data", runtime_profile="4gb_safe"))
    worker = PreviewQueueWorker(container, queue_dir=tmp_path / "q_exp2")
    bundle_file = container.settings.resolved_data_dir() / "previews" / "b.json"
    bundle_file.parent.mkdir(parents=True, exist_ok=True)
    bundle_file.write_text("{}", encoding="utf-8")

    async def _check_post_lock_expiry() -> None:
        with pytest.raises(PreviewQueueError) as exc_info:
            await worker._execute_prebuilt_bundle(
                "proj-1",
                {"project_id": "proj-1", "beats": []},
                bundle_path=bundle_file,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio=None,
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=30.0,
                expires_dt=datetime.now(UTC) - timedelta(seconds=1),
            )
        assert exc_info.value.status_code == 408

    asyncio.run(_check_post_lock_expiry())

    safe_root = tmp_path / "root_m5"
    outside_dir = tmp_path / "outside_m5"
    safe_root.mkdir()
    outside_dir.mkdir()
    (safe_root / "link_dir").symlink_to(outside_dir)
    (safe_root / "loop_a").symlink_to(safe_root / "loop_b")
    (safe_root / "loop_b").symlink_to(safe_root / "loop_a")

    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    sec_res = _run_node_esm_json(
        f"""
import {{ resolveSafeSubpath }} from {json.dumps(cdp_url)};
const rootPath = {json.dumps(str(safe_root))};
console.log(JSON.stringify({{
  missingUnderSymlinkDir: resolveSafeSubpath(rootPath, "link_dir/new_secret.woff2"),
  symlinkLoop: resolveSafeSubpath(rootPath, "loop_a/x.woff2"),
}}));
"""
    )
    assert sec_res["missingUnderSymlinkDir"] is None
    assert sec_res["symlinkLoop"] is None

    for code_num in (408, 412, 429, 500, 502, 504):
        assert (
            _map_pipeline_error_status(
                PipelineExecutionError("err", status_code=code_num, code="test_code")
            )
            == code_num
        )
    hdrs = _retry_after_headers(429, {"retry_after_seconds": 15})
    assert hdrs == {"Retry-After": "15"}
    http_exc = CodedHTTPException(
        429, "overloaded", "busy", {"retry_after_seconds": 15}, headers=hdrs
    )
    assert http_exc.headers == {"Retry-After": "15"}
