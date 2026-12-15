"""PR C2b F2P/P2P tests — Multi-Actor Formations, Eye-Line, 180° Axis, Active-Speaker Emphasis,
Procedural Crowd Backdrop, Post-Camera RTL Speech Balloons & 12-Mode Spatial Placement Solver.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "renderer" / "engine"
STAGE_HTML = REPO_ROOT / "renderer" / "templates" / "stage.html"
WARDROBE_MANIFEST = REPO_ROOT / "renderer" / "packs" / "wardrobe" / "manifest.json"


def _run_node_esm_json(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Expected JSON stdout, got empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_c2b_static_security_and_manifest_integrity() -> None:
    """Zero Math.random, zero innerHTML, zero shadowBlur in new C2b ESM modules + props sha256."""
    new_modules = [
        ENGINE_DIR / "multi_actor_stage.mjs",
        ENGINE_DIR / "balloon_solver.mjs",
        ENGINE_DIR / "placement_solver.mjs",
    ]
    for mod in new_modules:
        assert mod.exists(), f"Missing module: {mod}"
        src = mod.read_text(encoding="utf-8")
        # Strip JS comments before checking executable code for forbidden APIs
        code_only = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
        code_only = re.sub(r"//[^\n]*", "", code_only)
        assert "Math.random" not in code_only, f"Forbidden Math.random in {mod.name}"
        assert "innerHTML" not in code_only, f"Forbidden innerHTML in {mod.name}"
        assert "outerHTML" not in code_only, f"Forbidden outerHTML in {mod.name}"
        assert "shadowBlur" not in code_only, f"Forbidden CPU-killer shadowBlur in {mod.name}"

    html = STAGE_HTML.read_text(encoding="utf-8")
    assert 'id="sc-balloon-layer"' in html
    assert "clearElement(balloonLayerEl)" in html
    # `#sc-balloon-layer` must appear AFTER `#sc-scene-incoming` (strictly outside camera!)
    in_slot_idx = html.index('id="sc-scene-incoming"')
    balloon_idx = html.index('id="sc-balloon-layer"')
    overlay_idx = html.index('id="sc-overlay-root"')
    assert in_slot_idx < balloon_idx < overlay_idx
    assert re.search(r"balloonLayerEl:\s*null", html), (
        "Outgoing transition beat must receive balloonLayerEl: null"
    )

    mf = json.loads(WARDROBE_MANIFEST.read_text(encoding="utf-8"))
    props_sha = hashlib.sha256(
        (ENGINE_DIR / "char_props.mjs").read_bytes()
    ).hexdigest()
    assert mf["props_sha256"] == props_sha


def test_c2b_eight_stage_formations_and_180_axis_continuity() -> None:
    """All 8 stage formations stay collision-free in 9:16 & 16:9 and obey 180° world_id ledger."""
    script = """
import {
  SUPPORTED_STAGE_FORMATIONS,
  resolveFormationSlots,
  resolve180AxisSides,
} from "./renderer/engine/multi_actor_stage.mjs";

const formationCounts = {
  single: 1,
  duo_dialogue: 2,
  ots_pair: 2,
  triangle_panel: 3,
  boardroom_4: 4,
  debate_split: 3,
  interview_desk: 3,
  classroom_stage: 4,
};

const results = {};
let minRowGap = 1.0;

for (const form of SUPPORTED_STAGE_FORMATIONS) {
  const n = formationCounts[form] || 2;
  const actors = Array.from({ length: n }, (_, i) => ({ id: `a_${i}` }));
  const vSlots = resolveFormationSlots(form, actors, { width: 1080, height: 1920 });
  const hSlots = resolveFormationSlots(form, actors, { width: 1920, height: 1080 });
  for (const slots of [vSlots, hSlots]) {
    for (let i = 0; i < slots.length; i += 1) {
      for (let j = i + 1; j < slots.length; j += 1) {
        if (Math.abs(slots[i].y - slots[j].y) < 0.08) {
          minRowGap = Math.min(minRowGap, Math.abs(slots[i].x - slots[j].x));
        }
      }
    }
  }
  results[form] = { count: vSlots.length, vSlots, hSlots };
}

// 180-degree axis continuity: "ali" starts left, "sara" starts right in "studio_1".
// On beat 2 their array order is swapped without explicit x -> both retain screen sides!
const beat1Actors = [{ id: "ali" }, { id: "sara" }];
const b1 = resolveFormationSlots("duo_dialogue", beat1Actors, { worldId: "studio_1" });
const ledger = { studio_1: Object.fromEntries(b1.map((s) => [s.id, s.axisSide])) };
const beat2Swapped = [{ id: "sara" }, { id: "ali" }];
const b2 = resolveFormationSlots("duo_dialogue", beat2Swapped, {
  worldId: "studio_1",
  worldAxisLedger: ledger,
});
const sidesCheck = resolve180AxisSides("studio_1", beat2Swapped, ledger);

// Cap at MAX_ACTORS = 4
const capped = resolveFormationSlots(
  "boardroom_4",
  Array.from({ length: 7 }, (_, i) => ({ id: `x_${i}` })),
);

console.log(JSON.stringify({
  formationCount: SUPPORTED_STAGE_FORMATIONS.length,
  minRowGap,
  otsFgScale: results.ots_pair.vSlots[0].scale,
  otsBgScale: results.ots_pair.vSlots[1].scale,
  boardroomDistinctZ: new Set(results.boardroom_4.vSlots.map((s) => s.zDepth)).size,
  b1AliSide: b1.find((s) => s.id === "ali").axisSide,
  b2AliSide: b2.find((s) => s.id === "ali").axisSide,
  b2SaraSide: b2.find((s) => s.id === "sara").axisSide,
  sidesCheck,
  cappedLen: capped.length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["formationCount"] == 8
    assert res["minRowGap"] >= 0.14
    assert res["otsFgScale"] > 1.15
    assert res["otsBgScale"] < 1.0
    assert res["boardroomDistinctZ"] == 2
    assert res["b1AliSide"] == "left"
    assert res["b2AliSide"] == "left"
    assert res["b2SaraSide"] == "right"
    assert res["sidesCheck"] == {"sara": "right", "ali": "left"}
    assert res["cappedLen"] == 4


def test_c2b_eye_line_matching_and_active_speaker_palette_emphasis() -> None:
    """Eye-Line matches exact formula; Active-Speaker dims listeners via RGB mix (0 globalAlpha)."""
    script = """
import {
  computeEyeLineGazeX,
  solveMultiActorEyeLines,
  computeActiveSpeakerEmphasis,
  mixRgbHex,
} from "./renderer/engine/multi_actor_stage.mjs";

const obs = { x: 300, y: 820 };
const tgt = { x: 760, y: 810 };
const headR = 88;
const gazeRight = computeEyeLineGazeX(obs, tgt, headR);
const dx = tgt.x - obs.x;
const dy = tgt.y - obs.y;
const rawGaze = (dx / Math.sqrt(dx * dx + dy * dy + (2.4 * headR) ** 2)) * 0.72;
const expected = Number(Math.max(-0.62, Math.min(0.62, rawGaze)).toFixed(4));

const solved = solveMultiActorEyeLines(
  [
    {
      id: "speaker",
      eyePos: { x: 300, y: 820 },
      headCenter: { x: 300, y: 825 },
      headR: 88,
      isSpeaking: true,
    },
    {
      id: "listener",
      eyePos: { x: 760, y: 820 },
      headCenter: { x: 760, y: 825 },
      headR: 88,
      isSpeaking: false,
    },
    {
      id: "host",
      lookAt: "camera",
      eyePos: { x: 540, y: 760 },
      headCenter: { x: 540, y: 765 },
      headR: 82,
    },
  ],
  "speaker",
);

const baseCfg = {
  id: "listener",
  skin_color: "#fde68a",
  wardrobe: { primary_color: "#38bdf8", secondary_color: "#f8fafc", accent_color: "#f59e0b" },
};
const speakerEmph = computeActiveSpeakerEmphasis(baseCfg, {
  isActiveSpeaker: true,
  hasMultiActors: true,
  envShadowHex: "#0f172a",
});
const listenerEmph = computeActiveSpeakerEmphasis(baseCfg, {
  isActiveSpeaker: false,
  hasMultiActors: true,
  envShadowHex: "#0f172a",
});

console.log(JSON.stringify({
  gazeRight,
  expected,
  listenerGaze: solved.listener.gazeX,
  listenerTarget: solved.listener.targetId,
  hostGaze: solved.host.gazeX,
  hostTarget: solved.host.targetId,
  speakerScale: speakerEmph.scaleMultiplier,
  speakerAura: speakerEmph.actorCfg.aura,
  speakerAlpha: speakerEmph.globalAlphaUsed,
  listenerDimmed: listenerEmph.dimmed,
  listenerAlpha: listenerEmph.globalAlphaUsed,
  listenerPrimaryChanged: listenerEmph.actorCfg.wardrobe.primary_color !== "#38bdf8",
  mixedDirect: mixRgbHex("#ffffff", "#000000", 0.2),
}));
"""
    res = _run_node_esm_json(script)
    assert abs(res["gazeRight"] - res["expected"]) < 1e-6
    assert res["listenerGaze"] < 0  # Listener on right looks LEFT toward speaker!
    assert res["listenerTarget"] == "speaker"
    assert res["hostGaze"] == 0
    assert res["hostTarget"] == "camera"
    assert abs(res["speakerScale"] - 1.032) < 1e-6
    assert res["speakerAura"] == "speaker_focus"
    assert res["speakerAlpha"] == 1.0
    assert res["listenerDimmed"] is True
    assert res["listenerAlpha"] == 1.0
    assert res["listenerPrimaryChanged"] is True
    assert res["mixedDirect"] == "#cccccc"


def test_c2b_procedural_crowd_backdrop_presets_and_budget() -> None:
    """All 5 crowd presets render deterministically (5..30 silhouettes) in <0.45 ms/frame."""
    script = """
import {
  SUPPORTED_CROWD_PRESETS,
  renderProceduralCrowdBackdrop,
} from "./renderer/engine/multi_actor_stage.mjs";

function makeFastCtx() {
  let ops = 0;
  return {
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineCap: "round",
    save() { ops += 1; },
    restore() { ops += 1; },
    beginPath() { ops += 1; },
    arc() { ops += 1; },
    ellipse() { ops += 1; },
    moveTo() { ops += 1; },
    lineTo() { ops += 1; },
    fillRect() { ops += 1; },
    fill() { ops += 1; },
    stroke() { ops += 1; },
    getOps() { return ops; },
  };
}

const presetResults = {};
for (const preset of SUPPORTED_CROWD_PRESETS) {
  const c = makeFastCtx();
  const r = renderProceduralCrowdBackdrop(
    c,
    { preset, count: 24 },
    { width: 1080, height: 1920, floorY: 1280, timeMs: 1250, seed: 77, isDarkBg: true },
  );
  presetResults[preset] = { ...r, ops: c.getOps() };
}

// Clamping bounds check (min 5, max 30)
const cMin = makeFastCtx();
const rMin = renderProceduralCrowdBackdrop(cMin, { preset: "office_murmur", count: 1 });
const cMax = makeFastCtx();
const rMax = renderProceduralCrowdBackdrop(cMax, { preset: "cheering_wave", count: 120 });

// Timing benchmark: 100 iterations of 30 cheering_wave silhouettes
const cPerf = makeFastCtx();
const t0 = performance.now();
for (let i = 0; i < 100; i += 1) {
  renderProceduralCrowdBackdrop(
    cPerf,
    { preset: "cheering_wave", count: 30 },
    { width: 1080, height: 1920, floorY: 1280, timeMs: i * 33, seed: 77 },
  );
}
const avgMs = (performance.now() - t0) / 100;

console.log(JSON.stringify({
  presetCount: SUPPORTED_CROWD_PRESETS.length,
  presetResults,
  minClamped: rMin.count,
  maxClamped: rMax.count,
  avgMs: Number(avgMs.toFixed(4)),
}));
"""
    res = _run_node_esm_json(script)
    assert res["presetCount"] == 5
    for preset, info in res["presetResults"].items():
        assert info["rendered"] is True, preset
        assert info["count"] == 24
        assert info["ops"] > 40
    assert res["minClamped"] == 5
    assert res["maxClamped"] == 30
    assert res["avgMs"] < 0.45


def test_c2b_post_camera_balloon_solver_rest_head_and_no_overlap() -> None:
    """Ballon solver anchors to restHeadCenter (0 jitter), clamps y>=250, 0 overlap & SVG tail."""
    script = """
import {
  solveBalloonPlacements,
  renderPostCameraSpeechBalloons,
} from "./renderer/engine/balloon_solver.mjs";

const makeAnchors = (breathOffsetY) => ({
  a1: {
    headCenter: { x: 300, y: 900 + breathOffsetY },
    restHeadCenter: { x: 300, y: 900 },
    headRadius: 82,
  },
  a2: {
    headCenter: { x: 740, y: 900 - breathOffsetY },
    restHeadCenter: { x: 740, y: 900 },
    headRadius: 82,
  },
  a3: {
    headCenter: { x: 360, y: 740 + breathOffsetY },
    restHeadCenter: { x: 360, y: 740 },
    headRadius: 74,
  },
  a4: {
    headCenter: { x: 680, y: 740 - breathOffsetY },
    restHeadCenter: { x: 680, y: 740 },
    headRadius: 74,
  },
});

const balloons = [
  { actor_id: "a1", text: "این تصمیم بازی رو عوض می‌کنه!" },
  { actor_id: "a2", text: "عددها دروغ نمی‌گن!" },
  { actor_id: "a3", text: "بیاید از زاویه واقعی ببینیم" },
  {
    actor_id: "a4",
    text: "نکته کلیدی اینجاست",
    bg: "#fef3c7",
    border: "#92400e",
    color: "#78350f",
  },
  { actor_id: "a1", text: "پنجمی باید حذف شود (سقف ۴)" },
];

const pA = solveBalloonPlacements(balloons, makeAnchors(0), { width: 1080, height: 1920 });
const pB = solveBalloonPlacements(balloons, makeAnchors(18), { width: 1080, height: 1920 });

// Verify 0 pairwise balloon AABB overlap
let pairOverlap = 0;
for (let i = 0; i < pA.length; i += 1) {
  for (let j = i + 1; j < pA.length; j += 1) {
    const a = pA[i].rect;
    const b = pA[j].rect;
    const x0 = Math.max(a.x, b.x);
    const y0 = Math.max(a.y, b.y);
    const x1 = Math.min(a.x + a.width, b.x + b.width);
    const y1 = Math.min(a.y + a.height, b.y + b.height);
    if (x1 > x0 && y1 > y0) pairOverlap += (x1 - x0) * (y1 - y0);
  }
}

// Mock DOM rendering with createElement + createElementNS (strictly 0 innerHTML!)
function makeNode(tag, ns = null) {
  const attrs = {};
  const children = [];
  return {
    tag, ns, attrs, children, style: {}, className: "", textContent: "",
    setAttribute(k, v) { attrs[k] = String(v); },
    appendChild(ch) { children.push(ch); return ch; },
    replaceChildren() { children.length = 0; },
  };
}
const doc = {
  createElement: (tag) => makeNode(tag, null),
  createElementNS: (ns, tag) => makeNode(tag, ns),
  createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
};
const layer = makeNode("div");
layer.ownerDocument = doc;
const rendered = renderPostCameraSpeechBalloons(layer, balloons, makeAnchors(0), {
  width: 1080,
  height: 1920,
});

const svgEl = layer.children.find((c) => c.tag === "svg");
const pills = layer.children.filter((c) => c.tag === "div");

console.log(JSON.stringify({
  count: pA.length,
  zeroBreathingJitter: JSON.stringify(pA) === JSON.stringify(pB),
  minY: Math.min(...pA.map((p) => p.rect.y)),
  maxRight: Math.max(...pA.map((p) => p.rect.x + p.rect.width)),
  pairOverlap,
  legacyAliasBg: pA[3].bgColor,
  svgPathCount: svgEl ? svgEl.children.length : 0,
  firstTailHasCurve: Boolean(svgEl && svgEl.children[0]?.attrs?.d?.includes(" Q ")),
  pillCount: pills.length,
  allRtl: pills.every((p) => p.attrs.dir === "rtl"),
  renderedCount: rendered.length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["count"] == 4
    assert res["zeroBreathingJitter"] is True
    assert res["minY"] >= 250
    assert res["maxRight"] <= 1080 - int(1080 * 0.14) + 1
    assert res["pairOverlap"] == 0
    assert res["legacyAliasBg"] == "#fef3c7"
    assert res["svgPathCount"] == 4
    assert res["firstTailHasCurve"] is True
    assert res["pillCount"] == 4
    assert res["allRtl"] is True
    assert res["renderedCount"] == 4


def test_c2b_twelve_placement_modes_and_behind_subject_depth() -> None:
    """All 12 spatial placement modes adapt to 9:16/16:9/1:1; P2 occlusion stays in [0.12, 0.35]."""
    script = """
import {
  SUPPORTED_PLACEMENT_MODES,
  PLACEMENT_OCCLUSION_MIN,
  PLACEMENT_OCCLUSION_MAX,
  solveSpatialPlacement,
  renderBehindSubjectDepthText,
} from "./renderer/engine/placement_solver.mjs";

const aspects = [
  { name: "9:16", width: 1080, height: 1920 },
  { name: "16:9", width: 1920, height: 1080 },
  { name: "1:1", width: 1080, height: 1080 },
];

const subjectBoxes916 = [{ x: 390, y: 690, width: 300, height: 590 }];
let allFinite = true;
const byMode = {};

for (const mode of SUPPORTED_PLACEMENT_MODES) {
  byMode[mode] = {};
  for (const asp of aspects) {
    const p = solveSpatialPlacement(mode, {
      width: asp.width,
      height: asp.height,
      subjectBoxes: asp.name === "9:16" ? subjectBoxes916 : [],
    });
    const r = p.rect;
    if (![r.x, r.y, r.width, r.height].every((v) => Number.isFinite(v) && v >= 0)) {
      allFinite = false;
    }
    byMode[mode][asp.name] = p;
  }
}

// Obstacle avoidance test on upper_editorial_header
const baseUpper = solveSpatialPlacement("upper_editorial_header", { width: 1080, height: 1920 });
const nudgedUpper = solveSpatialPlacement("upper_editorial_header", {
  width: 1080,
  height: 1920,
  obstacles: [{ ...baseUpper.rect }],
});

// Render behind_subject_depth directly on Canvas2D mock (0 shadowBlur, hard extrude!)
const ops = [];
const ctx = {
  globalAlpha: 1, fillStyle: "", strokeStyle: "", lineWidth: 1, lineJoin: "round",
  font: "", textAlign: "center", textBaseline: "middle", direction: "inherit",
  save() { ops.push("save"); },
  restore() { ops.push("restore"); },
  fillText(t, x, y) { ops.push(["fillText", t, x, y]); },
  strokeText(t, x, y) { ops.push(["strokeText", t, x, y]); },
};
const rendered = renderBehindSubjectDepthText(
  ctx,
  { text: "استراتژی واقعی", color: "#f8fafc" },
  { width: 1080, height: 1920, subjectBoxes: subjectBoxes916, isDarkBg: true },
);

console.log(JSON.stringify({
  modeCount: SUPPORTED_PLACEMENT_MODES.length,
  allFinite,
  behindPlane: byMode.behind_subject_depth["9:16"].layerPlane,
  behindDepthZ: byMode.behind_subject_depth["9:16"].depthZ,
  behindOcc: byMode.behind_subject_depth["9:16"].occlusionRatio,
  occMin: PLACEMENT_OCCLUSION_MIN,
  occMax: PLACEMENT_OCCLUSION_MAX,
  railRot: byMode.vertical_side_rail_rtl["9:16"].rotationDeg,
  railLigatures: byMode.vertical_side_rail_rtl["9:16"].preservesRtlLigatures,
  splitSubRects: byMode.split_left_right_contrast["9:16"].subRects,
  nudgedResolved: nudgedUpper.collisionsResolved,
  nudgedMovedY: nudgedUpper.rect.y !== baseUpper.rect.y,
  behindRendered: rendered.rendered,
  fillTextCalls: ops.filter((o) => Array.isArray(o) && o[0] === "fillText").length,
  strokeTextCalls: ops.filter((o) => Array.isArray(o) && o[0] === "strokeText").length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["modeCount"] == 12
    assert res["allFinite"] is True
    assert res["behindPlane"] == "MID_BG"
    assert res["behindDepthZ"] == -70
    assert res["occMin"] <= res["behindOcc"] <= res["occMax"]
    assert res["railRot"] == -90
    assert res["railLigatures"] is True
    split = res["splitSubRects"]
    assert split["left"]["x"] + split["left"]["width"] < split["right"]["x"]
    assert res["nudgedResolved"] >= 1
    assert res["nudgedMovedY"] is True
    assert res["behindRendered"] is True
    assert res["fillTextCalls"] == 2  # extrude + primary fill!
    assert res["strokeTextCalls"] == 1


def test_c2b_blueprint_puppet_end_to_end_wiring_and_prop_halo() -> None:
    """End-to-end blueprint_puppet wiring: P1 crowd -> P2 behind text -> P3 actors -> balloons."""
    script = """
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";
import { drawModularProp } from "./renderer/engine/char_props.mjs";

const drawOrderLog = [];
const alphaDuringDraw = [];
const ctx = {
  _alpha: 1,
  get globalAlpha() { return this._alpha; },
  set globalAlpha(v) { this._alpha = v; },
  fillStyle: "", strokeStyle: "", lineWidth: 1, lineCap: "round", lineJoin: "round",
  shadowBlur: 0, shadowColor: "transparent", font: "", textAlign: "center",
  textBaseline: "middle", direction: "inherit",
  save() {}, restore() {}, translate() {}, rotate() {}, scale() {}, transform() {},
  setTransform() {}, clearRect() {}, beginPath() {}, closePath() {},
  moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {},
  arc() {}, ellipse() {}, rect() {}, roundRect() {}, clip() {},
  fillRect() {}, strokeRect() {},
  fill() { alphaDuringDraw.push(this._alpha); },
  stroke() {},
  fillText(t) { drawOrderLog.push(["fillText", t]); },
  strokeText(t) { drawOrderLog.push(["strokeText", t]); },
  createRadialGradient() { return { addColorStop() {} }; },
  createLinearGradient() { return { addColorStop() {} }; },
  createPattern() { return {}; },
};

function mkNode(tag, ns = null) {
  const attrs = {};
  const children = [];
  return {
    tag, ns, attrs, children, style: {}, className: "", textContent: "",
    setAttribute(k, v) { attrs[k] = String(v); },
    appendChild(c) { children.push(c); return c; },
    replaceChildren() { children.length = 0; },
  };
}
const doc = {
  createElement: (t) => mkNode(t),
  createElementNS: (ns, t) => mkNode(t, ns),
  createTextNode: (t) => ({ nodeType: 3, textContent: String(t) }),
};
const sceneHost = mkNode("div");
sceneHost.ownerDocument = doc;
const balloonHost = mkNode("div");
balloonHost.ownerDocument = doc;

const beat1 = {
  id: "b1",
  start_ms: 0,
  props: {
    world_id: "boardroom_w1",
    stage_formation: "duo_dialogue",
    actors: [{ id: "ali" }, { id: "sara" }],
  },
};
const beat2 = {
  id: "b2",
  start_ms: 2000,
  scene_type: "blueprint_puppet",
  props: {
    rig_mode: "stickman",
    world_id: "boardroom_w1",
    stage_formation: "duo_dialogue",
    active_speaker_id: "ali",
    crowd_backdrop: { preset: "cheering_wave", count: 16 },
    behind_subject_text: { text: "انقلاب مالی" },
    speech_balloons: [
      { actor_id: "ali", text: "الان وقتشه!" },
      { actor_id: "sara", text: "کاملاً موافقم" },
    ],
    actors: [
      {
        id: "sara",
        speaker_id: "sara",
        wardrobe: { preset: "ceo_suit" },
        prop: "clipboard",
        prop_label: "فوری",
        transform_keyframes: [
          { t_ms: 0, x: 0.72 },
          { t_ms: 1800, x: 0.68 },
        ],
      },
      {
        id: "ali",
        speaker_id: "ali",
        viseme: "D",
        wardrobe: { preset: "hoodie_casual" },
      },
    ],
  },
};

const report = renderScene(ctx, sceneHost, {
  width: 1080,
  height: 1920,
  fps: 30,
  timeMs: 2600,
  localTimeMs: 600,
  durationMs: 2500,
  seed: 42,
  beat: beat2,
  bundle: { beats: [beat1, beat2] },
  balloonLayerEl: balloonHost,
  camera: { x: 0, y: 0, zoom: 1, rotateDeg: 0, isIdentity: true },
});

// Verify char_props contrast halo strokeText precedes fillText
const propOps = [];
const propCtx = {
  fillStyle: "", strokeStyle: "", lineWidth: 1, lineCap: "round", lineJoin: "round",
  font: "", textAlign: "center", textBaseline: "middle",
  save() {}, restore() {}, translate() {}, rotate() {}, scale() {},
  beginPath() {}, closePath() {}, moveTo() {}, lineTo() {},
  quadraticCurveTo() {}, arc() {}, rect() {}, roundRect() {},
  fill() {}, stroke() {}, fillRect() {}, strokeRect() {},
  strokeText(t) { propOps.push(["strokeText", t, this.strokeStyle]); },
  fillText(t) { propOps.push(["fillText", t, this.fillStyle]); },
};
drawModularProp(propCtx, 400, 700, 0, "clipboard", "فوری", 80, "#0f172a", 3);

const labelOps = propOps.filter((o) => o[1] === "فوری");
const ali = report.actors.find((a) => a.id === "ali");
const sara = report.actors.find((a) => a.id === "sara");
const behindIdx = drawOrderLog.findIndex((e) => e[1] === "انقلاب مالی");
const propIdx = drawOrderLog.findIndex((e) => e[1] === "فوری");

console.log(JSON.stringify({
  stageFormation: report.stageFormation,
  crowdRendered: report.crowdBackdrop.rendered,
  crowdPreset: report.crowdBackdrop.preset,
  behindRendered: report.behindSubjectTextRendered,
  behindRectFinite: Boolean(
    report.placement &&
      Number.isFinite(report.placement.rect.x) &&
      Number.isFinite(report.placement.rect.y) &&
      report.placement.rect.y > 0,
  ),
  behindBeforeProp: behindIdx >= 0 && propIdx > behindIdx,
  aliSide: ali.axisSide,
  saraSide: sara.axisSide,
  aliActive: ali.activeSpeaker,
  aliAura: ali.aura,
  saraDimmed: sara.paletteDimmed,
  saraGazeTowardAli: sara.targetGazeX < 0,
  saraFootfallsCount: sara.footfallsMs.length,
  balloonHostChildren: balloonHost.children.length,
  sceneHostChildren: sceneHost.children.length,
  propHaloStrokeFirst: labelOps[0]?.[0] === "strokeText" && labelOps[1]?.[0] === "fillText",
}));
"""
    res = _run_node_esm_json(script)
    assert res["stageFormation"] == "duo_dialogue"
    assert res["crowdRendered"] is True
    assert res["crowdPreset"] == "cheering_wave"
    assert res["behindRendered"] is True
    assert res["behindRectFinite"] is True
    assert res["behindBeforeProp"] is True
    assert res["aliSide"] == "left"
    assert res["saraSide"] == "right"
    assert res["aliActive"] is True
    assert res["aliAura"] == "speaker_focus"
    assert res["saraDimmed"] is True
    assert res["saraGazeTowardAli"] is True
    assert res["saraFootfallsCount"] >= 2
    assert res["balloonHostChildren"] == 3  # 1 SVG + 2 RTL pills!
    assert res["sceneHostChildren"] == 0  # Balloons live ONLY in post-camera layer!
    assert res["propHaloStrokeFirst"] is True
