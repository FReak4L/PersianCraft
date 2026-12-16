"""TDD integration tests for PR C3c: True 3D World-Space Typography, 3D Volumetric VFX
with behind/front depth split, Animated 3D Stages, Richer 3D Subjects with Hand Props,
and Multi-Zone Dynamic Text FX (ZWNJ-safe, non-top placement)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_node_esm_json(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin is not None, "node binary required"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def test_world_text_3d_projection_styles_haze_and_seek_parity() -> None:
    """All 4 world_text_3d styles project with perspective scale, ZWNJ safety & seek parity."""
    script = r"""
import {
  SUPPORTED_WORLD_TEXT_STYLES,
  createCamera3D,
  renderWorldText3D,
} from "./renderer/engine/proj3d.mjs";
import { evaluateLightingRig } from "./renderer/engine/lighting_rig.mjs";

const cam = createCamera3D({
  eye: { x: 40, y: 185, z: 540 },
  target: { x: 0, y: 135, z: -80 },
  fovDeg: 48,
  width: 1080,
  height: 1920,
});
const lighting = evaluateLightingRig("cinematic_teal_orange", {
  timeMs: 1200,
  width: 1080,
  height: 1920,
});

const fonts = [];
let fillTexts = 0;
const mkCtx = () => ({
  globalAlpha: 1,
  fillStyle: "",
  strokeStyle: "",
  lineWidth: 1,
  lineJoin: "round",
  textAlign: "center",
  textBaseline: "middle",
  direction: "ltr",
  _font: "",
  set font(v) { this._font = v; fonts.push(v); },
  get font() { return this._font; },
  save() {},
  restore() {},
  translate() {},
  rotate() {},
  transform() {},
  beginPath() {},
  closePath() {},
  moveTo() {},
  lineTo() {},
  rect() {},
  roundRect() {},
  fill() {},
  stroke() {},
  fillRect() {},
  fillText() { fillTexts += 1; },
  strokeText() {},
  measureText(s) { return { width: String(s).length * 22 }; },
});

const items = [
  {
    id: "far_kpi", text: "+۱۰٪ سالانه", subtext: "می‌شود ×۲.۶",
    x: -120, y: 210, z: -180, style: "floating_kpi", size: 36, t_ms: 200,
  },
  {
    id: "near_holo", text: "رشد مرکب", subtext: "قدرت زمان",
    x: 110, y: 190, z: 95, style: "holo_panel", size: 36, t_ms: 200, end_ms: 2500,
  },
  {
    id: "sign_ext", text: "افق رویداد",
    x: 0, y: 250, z: -120, style: "extruded_sign", size: 34, t_ms: 100,
  },
  {
    id: "floor_lbl", text: "۱ ساعت = ۷ سال",
    x: 0, y: 4, z: 40, style: "floor_neon", size: 32, t_ms: 100,
  },
  {
    id: "edge_guard", text: "+۱۰٪ سود مرکب ماهانه",
    x: 520, y: 180, z: 120, style: "floating_kpi", size: 36, t_ms: 100,
  },
];

const rEarly = renderWorldText3D(mkCtx(), items, cam, { timeMs: 50, lighting });
const rMidA = renderWorldText3D(mkCtx(), items, cam, { timeMs: 1400, lighting });
const rMidB = renderWorldText3D(mkCtx(), items, cam, { timeMs: 1400, lighting });
const rLate = renderWorldText3D(mkCtx(), items, cam, { timeMs: 3000, lighting });

const farItem = rMidA.items.find((it) => it.id === "far_kpi");
const nearItem = rMidA.items.find((it) => it.id === "near_holo");
const edgeItem = rMidA.items.find((it) => it.id === "edge_guard");

console.log(JSON.stringify({
  styleCount: SUPPORTED_WORLD_TEXT_STYLES.length,
  earlyCount: rEarly.renderedCount,
  midCount: rMidA.renderedCount,
  lateHasNearHolo: rLate.items.some((it) => it.id === "near_holo"),
  nearLargerThanFar: Boolean(nearItem && farItem && nearItem.pxSize > farItem.pxSize),
  farDepthGtNearDepth: Boolean(nearItem && farItem && farItem.depth > nearItem.depth),
  edgeClampedInsideViewport: Boolean(edgeItem && edgeItem.screenX > 100 && edgeItem.screenX < 980),
  seekParity: JSON.stringify(rMidA) === JSON.stringify(rMidB),
  usesVazirmatn: fonts.some((f) => f.includes("Vazirmatn")),
  fillTexts,
}));
"""
    res = _run_node_esm_json(script)
    assert res["styleCount"] == 4
    assert res["earlyCount"] == 0
    assert res["midCount"] == 5
    assert res["lateHasNearHolo"] is False
    assert res["nearLargerThanFar"] is True
    assert res["farDepthGtNearDepth"] is True
    assert res["edgeClampedInsideViewport"] is True
    assert res["seekParity"] is True
    assert res["usesVazirmatn"] is True
    assert res["fillTexts"] > 8


def test_world_vfx_3d_all_presets_depth_split_and_animated_chart_arena() -> None:
    """All 7 3D VFX presets render cleanly with behind/front split + animated chart bars."""
    script = r"""
import {
  SUPPORTED_WORLD_VFX_3D,
  buildStage3DDrawList,
  createCamera3D,
  renderWorldVfx3D,
} from "./renderer/engine/proj3d.mjs";
import { LIMITS } from "./renderer/engine/safe_props.mjs";

const cam = createCamera3D({
  eye: { x: 20, y: 175, z: 540 },
  target: { x: 0, y: 130, z: -120 },
  fovDeg: 48,
  width: 1080,
  height: 1920,
});

const mkCtx = () => {
  let ops = 0;
  return {
    get ops() { return ops; },
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineCap: "round",
    save() {},
    restore() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    arc() { ops += 1; },
    ellipse() { ops += 1; },
    fill() { ops += 1; },
    stroke() { ops += 1; },
    createLinearGradient() { return { addColorStop() {} }; },
  };
};

const results = {};
for (const preset of SUPPORTED_WORLD_VFX_3D) {
  const c1 = mkCtx();
  const c2 = mkCtx();
  const baseOpts = { splitDepth: 520, timeMs: 1800, seed: 77 };
  const rBehind = renderWorldVfx3D(c1, { preset, count: 32 }, cam, {
    ...baseOpts, phase: "behind",
  });
  const rFront = renderWorldVfx3D(c1, { preset, count: 32 }, cam, {
    ...baseOpts, phase: "front",
  });
  const rBehind2 = renderWorldVfx3D(c2, { preset, count: 32 }, cam, {
    ...baseOpts, phase: "behind",
  });
  results[preset] = {
    rendered: rBehind.rendered && rFront.rendered,
    behind: rBehind.count,
    front: rFront.count,
    total: rBehind.count + rFront.count,
    seekParity: rBehind.count === rBehind2.count,
  };
}

const lowBars = buildStage3DDrawList("chart_arena_3d", cam, {
  barGrowth: [0.2, 0.2, 0.2, 0.2, 0.2],
});
const fullBars = buildStage3DDrawList("chart_arena_3d", cam, {
  barGrowth: [1.0, 1.0, 1.0, 1.0, 1.0],
});
const maxYLow = Math.max(...lowBars.order.map((o) => o.max.y));
const maxYFull = Math.max(...fullBars.order.map((o) => o.max.y));
const withinBudgets =
  fullBars.vertexCount <= LIMITS.MAX_3D_VERTS &&
  fullBars.faceCount <= LIMITS.MAX_3D_FACES;

console.log(JSON.stringify({
  presetCount: SUPPORTED_WORLD_VFX_3D.length,
  results,
  coinsHasBothSides: results.floating_coins_3d.behind > 0 && results.floating_coins_3d.front > 0,
  starsHasBothSides: results.starfield_3d.behind > 0 && results.starfield_3d.front > 0,
  accretionDraws: results.accretion_ring_3d.behind > 20,
  maxYLow,
  maxYFull,
  withinBudgets,
}));
"""
    res = _run_node_esm_json(script)
    assert res["presetCount"] == 7
    for preset, info in res["results"].items():
        assert info["rendered"] is True, preset
        assert info["total"] > 0, preset
        assert info["seekParity"] is True, preset
    assert res["coinsHasBothSides"] is True
    assert res["starsHasBothSides"] is True
    assert res["accretionDraws"] is True
    assert res["maxYFull"] > res["maxYLow"] + 150
    assert res["withinBudgets"] is True


def test_stickman_3d_props_blazer_detail_and_catchlights() -> None:
    """All 6 articulated 3D hand props + lapel detail + eye catchlights render deterministically."""
    script = r"""
import {
  SUPPORTED_3D_PROPS,
  renderStickman3D,
} from "./renderer/engine/stickman_3d.mjs";
import { createCamera3D } from "./renderer/engine/proj3d.mjs";

const cam = createCamera3D({
  eye: { x: 0, y: 165, z: 540 },
  target: { x: 0, y: 125, z: 0 },
  width: 1080,
  height: 1920,
});

const mkCtx = () => {
  let drawCalls = 0;
  return {
    get drawCalls() { return drawCalls; },
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineJoin: "round",
    lineCap: "round",
    save() {},
    restore() {},
    translate() {},
    rotate() {},
    beginPath() {},
    closePath() {},
    moveTo() {},
    lineTo() {},
    quadraticCurveTo() {},
    arc() { drawCalls += 1; },
    ellipse() { drawCalls += 1; },
    rect() { drawCalls += 1; },
    roundRect() { drawCalls += 1; },
    fill() { drawCalls += 1; },
    stroke() { drawCalls += 1; },
    fillRect() { drawCalls += 1; },
  };
};

const baseCtx = mkCtx();
const baseOut = renderStickman3D(baseCtx, {
  actorCfg: { pose_3d: "point_forward", emotion: "excited" },
  camera3D: cam,
  timeMs: 1200,
});

const propResults = {};
for (const propId of SUPPORTED_3D_PROPS) {
  const c1 = mkCtx();
  const c2 = mkCtx();
  const hand = propId === "holo_tablet" ? "left" : "right";
  const aCfg = { pose_3d: "point_forward", prop_3d: propId, prop_hand: hand };
  const out1 = renderStickman3D(c1, { actorCfg: aCfg, camera3D: cam, timeMs: 1200 });
  const out2 = renderStickman3D(c2, { actorCfg: aCfg, camera3D: cam, timeMs: 1200 });
  propResults[propId] = {
    prop3D: out1.prop3D,
    moreDrawsThanBare: c1.drawCalls > baseCtx.drawCalls,
    seekParity: JSON.stringify(out1) === JSON.stringify(out2),
  };
}

console.log(JSON.stringify({
  propCount: SUPPORTED_3D_PROPS.length,
  baseProp: baseOut.prop3D,
  propResults,
}));
"""
    res = _run_node_esm_json(script)
    assert res["propCount"] == 6
    assert res["baseProp"] is None
    for prop_id, info in res["propResults"].items():
        assert info["prop3D"] == prop_id
        assert info["moreDrawsThanBare"] is True, prop_id
        assert info["seekParity"] is True, prop_id


def test_blueprint_puppet_3d_interleaving_multizone_text_and_zwnj_font() -> None:
    """blueprint_puppet interleaves world_texts_3d across actor Z, splits vfx_3d behind/front,
    animates stage_3d bars, and renders multi-zone non-top text_fx_layers with Vazirmatn ZWNJ."""
    script = r"""
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";
import { renderBehindSubjectDepthText } from "./renderer/engine/placement_solver.mjs";

const fontsUsed = [];
const mkCtx = () => ({
  globalAlpha: 1,
  fillStyle: "",
  strokeStyle: "",
  lineWidth: 1,
  lineJoin: "round",
  lineCap: "round",
  textAlign: "center",
  textBaseline: "middle",
  direction: "ltr",
  _font: "",
  set font(v) { this._font = v; fontsUsed.push(v); },
  get font() { return this._font; },
  save() {},
  restore() {},
  translate() {},
  rotate() {},
  scale() {},
  transform() {},
  beginPath() {},
  closePath() {},
  moveTo() {},
  lineTo() {},
  quadraticCurveTo() {},
  bezierCurveTo() {},
  arc() {},
  ellipse() {},
  rect() {},
  roundRect() {},
  clip() {},
  fill() {},
  stroke() {},
  fillRect() {},
  clearRect() {},
  fillText() {},
  strokeText() {},
  measureText(s) { return { width: String(s).length * 20 }; },
  createLinearGradient() { return { addColorStop() {} }; },
  createRadialGradient() { return { addColorStop() {} }; },
});

const wordTimeline = [
  { word: "قدرت", start_ms: 0, end_ms: 500 },
  { word: "رشد", start_ms: 500, end_ms: 1000 },
  { word: "می‌شود", start_ms: 1000, end_ms: 1600 },
];

const state = {
  width: 1080,
  height: 1920,
  localTimeMs: 1400,
  bundleClockMs: 1400,
  durationMs: 4000,
  beatStartMs: 0,
  fps: 30,
  timeline: { words: wordTimeline, clockMode: "global" },
  beat: {
    id: "b1",
    start_ms: 0,
    props: {
      rig_mode: "stickman_3d",
      stage_3d: "chart_arena_3d",
      stage_3d_options: { bar_growth: "animate" },
      camera_3d: {
        eye: { x: 35, y: 175, z: 540 },
        target: { x: 0, y: 130, z: -80 },
        fovDeg: 48,
      },
      time_sculpt: { mode: "bullet_time", start_ms: 800, end_ms: 2400, slow_factor: 0.25 },
      vfx_3d: [
        { preset: "floating_coins_3d", count: 24 },
        { preset: "volumetric_beams_3d", count: 3 },
      ],
      world_texts_3d: [
        {
          id: "back_sign", text: "+۱۰٪ سالانه",
          x: -80, y: 215, z: -165, style: "floating_kpi", on_word: "رشد",
        },
        {
          id: "front_sign", text: "می‌شود ×۲.۶",
          x: 110, y: 165, z: 120, style: "holo_panel", on_word: "می‌شود",
        },
      ],
      behind_subject_text: { text: "سیاه‌چاله و زمان" },
      text_fx_layers: [
        {
          id: "faux_glass_frosted_card",
          text: "می‌شود دو برابر",
          placement_mode: "lower_third_broadcast",
          on_word: "رشد",
        },
        {
          id: "double_outline_sticker",
          text: "رشد مرکب",
          placement_mode: "vertical_side_rail_rtl",
          t_ms: 200,
        },
        {
          id: "comic_onomatopoeia_burst",
          text: "بوم!",
          placement_mode: "comic_sfx_onomatopoeia",
          t_ms: 1000,
          end_ms: 2200,
        },
      ],
      actors: [
        {
          id: "host",
          entity_type: "stickman_3d",
          world_x: 0,
          world_z: 18,
          pose_3d: "point_forward",
          prop_3d: "laser_pointer",
          emotion: "excited",
        },
      ],
    },
  },
};

const rep = renderScene(mkCtx(), null, state);

const zwnjFonts = [];
const zCtx = mkCtx();
Object.defineProperty(zCtx, "font", {
  set(v) { zwnjFonts.push(v); },
  get() { return zwnjFonts.at(-1) || ""; },
});
renderBehindSubjectDepthText(
  zCtx,
  { text: "می‌شود ساخت" },
  { width: 1080, height: 1920, isDarkBg: true },
);

const seq = rep.stage3D.sequence || [];
const idxBack = seq.indexOf("proxy:__world_text_3d_0");
const idxActor = seq.indexOf("proxy:host");
const idxFront = seq.indexOf("proxy:__world_text_3d_1");
const railLayer = rep.textFxLayers.find((l) => l.placementMode === "vertical_side_rail_rtl");

console.log(JSON.stringify({
  worldTextsCount: rep.worldTexts3D.length,
  vfx3DPhases: rep.vfx3D.map((v) => `${v.preset}:${v.phase}`),
  textFxLayersCount: rep.textFxLayers.length,
  layerModes: rep.textFxLayers.map((l) => l.placementMode),
  layerYPositions: rep.textFxLayers.map((l) => l.rect.y),
  verticalRailRot: railLayer?.rotationDeg,
  zwnjLayerFont: rep.textFxLayers.find((l) => l.text.includes("می‌شود"))?.fontFamily,
  zwnjBehindFont: zwnjFonts[0] || "",
  zInterleaveOrderValid: idxBack >= 0 && idxActor > idxBack && idxFront > idxActor,
  behindRendered: rep.behindSubjectTextRendered,
}));
"""
    res = _run_node_esm_json(script)
    assert res["worldTextsCount"] == 2
    assert res["zInterleaveOrderValid"] is True
    assert "floating_coins_3d:behind" in res["vfx3DPhases"]
    assert "floating_coins_3d:front" in res["vfx3DPhases"]
    assert res["textFxLayersCount"] == 3
    assert set(res["layerModes"]) == {
        "lower_third_broadcast",
        "vertical_side_rail_rtl",
        "comic_sfx_onomatopoeia",
    }
    assert any(y > 900 for y in res["layerYPositions"])
    assert res["verticalRailRot"] == -90
    assert res["zwnjLayerFont"].startswith("Vazirmatn")
    assert "Vazirmatn" in res["zwnjBehindFont"] and "Lalezar" not in res["zwnjBehindFont"]
    assert res["behindRendered"] is True


def test_c3c_static_safety_and_gate1_hygiene() -> None:
    """Zero Math.random, zero shadowBlur, zero innerHTML, zero backdrop-filter, Gate 1 clean."""
    files = [
        REPO_ROOT / "renderer/engine/proj3d.mjs",
        REPO_ROOT / "renderer/engine/stickman_3d.mjs",
        REPO_ROOT / "renderer/engine/safe_props.mjs",
        REPO_ROOT / "renderer/engine/placement_solver.mjs",
        REPO_ROOT / "renderer/engine/text_fx.mjs",
        REPO_ROOT / "renderer/scenes/blueprint_puppet.mjs",
    ]
    forbidden_patterns = [
        r"\bMath\.random\s*\(",
        r"\.\s*shadowBlur\b",
        r"\.\s*innerHTML\b",
        r"backdrop-filter",
    ]
    gate1_re = re.compile(r"\b(bullet|9mm|parabellum|cartridge)\b", re.IGNORECASE)
    for fp in files:
        src = fp.read_text(encoding="utf-8")
        code_only = re.sub(r"/\*[\s\S]*?\*/|//[^\n]*", "", src)
        for pat in forbidden_patterns:
            assert re.search(pat, code_only) is None, f"Forbidden pattern {pat} in {fp.name}"
        assert gate1_re.search(src) is None, f"Gate 1 forbidden term in {fp.name}"
