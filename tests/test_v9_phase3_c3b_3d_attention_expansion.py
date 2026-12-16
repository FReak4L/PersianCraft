"""TDD integration tests for expanded 3D stages, 14 3D poses, 3D/camera/lighting on_word
keyframes, Posner Viewer Eye-Tracking Attention Director, and photo_overlay rendering."""

from __future__ import annotations

import json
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
        check=True,
        timeout=30,
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1])


def test_eight_3d_stages_prisms_billboards_and_lighting_haze_sync() -> None:
    """All 8 3D stages stay within vert/face budgets and react to Oklab lighting+haze."""
    script = r"""
import {
  SUPPORTED_STAGES_3D,
  buildStage3DDrawList,
  createCamera3D,
  makeBillboardQuad3D,
  makePrismMesh,
  renderStage3D,
} from "./renderer/engine/proj3d.mjs";
import { evaluateLightingRig } from "./renderer/engine/lighting_rig.mjs";
import { LIMITS } from "./renderer/engine/safe_props.mjs";

const cam = createCamera3D({
  eye: { x: 120, y: 185, z: 540 },
  target: { x: 0, y: 120, z: -120 },
  fovDeg: 48,
  width: 1080,
  height: 1920,
});
const dayLight = evaluateLightingRig("day", 0, 3000);
const nightLight = evaluateLightingRig("cyber", 0, 3000);

const stages = {};
for (const sid of SUPPORTED_STAGES_3D) {
  const planDay = buildStage3DDrawList(sid, cam, { lighting: dayLight });
  const planNight = buildStage3DDrawList(sid, cam, { lighting: nightLight });
  const firstDayStage = planDay.order.find((x) => x.kind === "stage" && x.polys.length > 0);
  const firstNightStage = planNight.order.find((x) => x.kind === "stage" && x.polys.length > 0);
  const firstDayFill = firstDayStage?.polys[0]?.fill;
  const firstNightFill = firstNightStage?.polys[0]?.fill;
  let fillCalls = 0;
  const mockCtx = {
    save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
    fill() { fillCalls += 1; }, stroke() {},
  };
  const rendered = renderStage3D(mockCtx, sid, cam, { lighting: nightLight });
  stages[sid] = {
    faceCount: planDay.faceCount,
    vertexCount: planDay.vertexCount,
    withinVerts: planDay.vertexCount <= LIMITS.MAX_3D_VERTS,
    withinFaces: planDay.faceCount <= LIMITS.MAX_3D_FACES,
    lightingDiffers: firstDayFill !== firstNightFill,
    rendered: rendered.rendered,
    fillCalls,
  };
}

const prism = makePrismMesh(0, 60, -100, 36, 120, 6, "#38bdf8");
const board = makeBillboardQuad3D(0, 140, -160, 140, 80, 0.25, "#0f172a", "#38bdf8");

console.log(JSON.stringify({
  stageCount: SUPPORTED_STAGES_3D.length,
  stageIds: [...SUPPORTED_STAGES_3D],
  stages,
  prismPolys: prism.polys.length,
  boardPolys: board.polys.length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["stageCount"] == 8
    for expected in (
        "podcast_couch_3d",
        "room_3d",
        "city_block_3d",
        "chart_arena_3d",
        "cyber_lab_3d",
        "courtroom_3d",
        "bio_dome_3d",
        "space_bridge_3d",
    ):
        assert expected in res["stageIds"]
        st = res["stages"][expected]
        assert st["withinVerts"] is True
        assert st["withinFaces"] is True
        assert st["lightingDiffers"] is True
        assert st["rendered"] is True
        assert st["fillCalls"] > 5
    assert res["prismPolys"] >= 8
    assert res["boardPolys"] >= 1


def test_fourteen_3d_poses_rigid_ik_blending_and_stickman_3d_keyframes() -> None:
    """All 14 3D poses, pre-IK blending, transform_3d_keyframes & macros work on stickman_3d."""
    script = r"""
import {
  SUPPORTED_3D_POSES,
  evaluateStickman3DSkeleton,
  map2DPoseTo3DPose,
} from "./renderer/engine/stickman_3d.mjs";
import { SUPPORTED_ACTING_MACROS } from "./renderer/engine/acting_macros.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
import { createCamera3D } from "./renderer/engine/proj3d.mjs";

const skel0 = evaluateStickman3DSkeleton(
  { pose_3d: "confident_stand" },
  { timeMs: 500, poseA: "confident_stand", poseB: "desk_slam_3d", poseBlend: 0.0 },
);
const skelHalf = evaluateStickman3DSkeleton(
  { pose_3d: "confident_stand" },
  { timeMs: 500, poseA: "confident_stand", poseB: "desk_slam_3d", poseBlend: 0.5 },
);
const skel1 = evaluateStickman3DSkeleton(
  { pose_3d: "confident_stand" },
  { timeMs: 500, poseA: "confident_stand", poseB: "desk_slam_3d", poseBlend: 1.0 },
);
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const upperArm0 = dist(skel0.joints.rShoulder, skel0.joints.rElbow);
const upperArmHalf = dist(skelHalf.joints.rShoulder, skelHalf.joints.rElbow);
const upperArm1 = dist(skel1.joints.rShoulder, skel1.joints.rElbow);

const wordTimeline = [
  { word: "سلام", start_ms: 0, end_ms: 400 },
  { word: "راز", start_ms: 1000, end_ms: 1400 },
];
const cam = createCamera3D({ eye: { x: 0, y: 170, z: 540 }, target: { x: 0, y: 120, z: 0 } });
const rig = createEntityRig({
  entity_type: "stickman_3d",
  id: "hero_3d",
  acting_macros: [{ macro: "desk_slam_reveal", on_word: "راز" }],
  transform_3d_keyframes: [
    { t_ms: 0, world_x: -100, world_z: 0, yaw_deg: -15, scale: 1.0 },
    { on_word: "راز", world_x: 80, world_z: 30, yaw_deg: 20, scale: 1.1 },
  ],
  gaze_keyframes: [{ on_word: "راز", x: 0.45, y: -0.25 }],
});
const mBefore = rig.evaluateKeyframes(200, { camera3D: cam, wordTimeline, durationMs: 3000 });
const mAtWord = rig.evaluateKeyframes(1120, { camera3D: cam, wordTimeline, durationMs: 3000 });

const mappedMacros = Object.fromEntries(
  SUPPORTED_ACTING_MACROS.map((m) => [m, map2DPoseTo3DPose(m)]),
);

console.log(JSON.stringify({
  poseCount: SUPPORTED_3D_POSES.length,
  macroCount: SUPPORTED_ACTING_MACROS.length,
  upperArm0: Number(upperArm0.toFixed(3)),
  upperArmHalf: Number(upperArmHalf.toFixed(3)),
  upperArm1: Number(upperArm1.toFixed(3)),
  wristMoved: dist(skel0.joints.rWrist, skel1.joints.rWrist) > 10,
  worldXBefore: mBefore.worldTransform3D?.world_x,
  worldXAtWord: mAtWord.worldTransform3D?.world_x,
  appliedMacros: mAtWord.appliedMacros,
  foleyCount: (mAtWord.foleyMarkers || []).length,
  gazeAtWord: mAtWord.gaze,
  allMappedValid: Object.values(mappedMacros).every((p) => SUPPORTED_3D_POSES.includes(p)),
}));
"""
    res = _run_node_esm_json(script)
    assert res["poseCount"] == 14
    assert res["macroCount"] == 16
    assert abs(res["upperArm0"] - res["upperArmHalf"]) < 0.1
    assert abs(res["upperArm0"] - res["upperArm1"]) < 0.1
    assert res["wristMoved"] is True
    assert res["worldXBefore"] < 0
    assert res["worldXAtWord"] > 50
    assert "desk_slam_reveal" in res["appliedMacros"]
    assert res["foleyCount"] >= 2
    assert res["gazeAtWord"]["x"] > 0.3
    assert res["gazeAtWord"]["y"] < -0.15
    assert res["allMappedValid"] is True


def test_cross_channel_on_word_camera_lighting_attention_and_photo_overlay_e2e() -> None:
    """Verify blueprint_puppet wires camera_3d_keyframes, lighting on_word, Posner eye-tracking,
    top-level acting_macros forwarding, photo_overlay draw calls, and 100% Seek Parity."""
    script = r"""
import { evaluateStageCamera } from "./renderer/engine/stage_camera.mjs";
import { evaluateLightingRig } from "./renderer/engine/lighting_rig.mjs";
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";

const wordTimeline = [
  { word: "آغاز", start_ms: 0, end_ms: 400 },
  { word: "انفجار", start_ms: 1200, end_ms: 1650 },
  { word: "پایان", start_ms: 2400, end_ms: 2800 },
];

// 1. stage_camera on_word lock + attentionAimOffset
const camBefore = evaluateStageCamera({
  beat: {
    camera_keyframes: [
      { t_ms: 0, zoom: 1.0, x: 0 },
      { on_word: "انفجار", zoom: 1.25, x: 0.08 },
    ],
  },
  localTimeMs: 1250,
  durationMs: 3000,
  wordTimeline,
  attentionAimOffset: { x: 0.03, y: -0.02 },
});

// 2. lighting_rig on_word lock + Oklab key_angle_deg override
const lightEarly = evaluateLightingRig(
  {
    keyframes: [
      { t_ms: 0, preset: "night", key_angle_deg: -60 },
      { on_word: "انفجار", preset: "golden_hour", key_angle_deg: 45 },
    ],
  },
  100,
  3000,
  { wordTimeline },
);
const lightAtWord = evaluateLightingRig(
  {
    keyframes: [
      { t_ms: 0, preset: "night", key_angle_deg: -60 },
      { on_word: "انفجار", preset: "golden_hour", key_angle_deg: 45 },
    ],
  },
  1250,
  3000,
  { wordTimeline },
);

// 3. Full blueprint_puppet 3D scene: attention, camera_3d_keyframes, photo_overlay & macros
const makeMockCtx = (ops) => ({
  save() { ops.push("save"); },
  restore() { ops.push("restore"); },
  translate() {}, scale() {}, rotate() {}, transform() {}, setTransform() {},
  beginPath() {}, closePath() {}, moveTo() {}, lineTo() {}, quadraticCurveTo() {},
  bezierCurveTo() {}, arc() {}, ellipse() {}, rect() {}, roundRect() {}, clip() {},
  fill() { ops.push("fill"); }, stroke() { ops.push("stroke"); },
  fillRect(x, y, w, h) { ops.push(`fillRect:${Math.round(w)}x${Math.round(h)}`); },
  strokeRect() {}, clearRect() {}, fillText() {}, strokeText() {},
  measureText(t) { return { width: String(t || "").length * 14 }; },
  createLinearGradient() { return { addColorStop() {} }; },
  createRadialGradient(x0, y0) {
    ops.push(`radGrad:${Math.round(x0)},${Math.round(y0)}`);
    return { addColorStop() {} };
  },
  drawImage() {},
  setLineDash() {},
});

const sceneState = {
  width: 1080,
  height: 1920,
  fps: 30,
  seed: 77,
  durationMs: 3000,
  bundleAssets: { chart_card_01: "assets/chart_card_01.png" },
  timeline: { words: wordTimeline },
  beat: {
    id: "b_3d_eye",
    start_ms: 0,
    display_text: "انفجار بهره مرکب",
    props: {
      rig_mode: "stickman_3d",
      stage_3d: "cyber_lab_3d",
      environment: "cyber_server_room",
      environment_props: {
        lighting: {
          keyframes: [
            { t_ms: 0, preset: "cyber" },
            { on_word: "انفجار", preset: "golden_hour" },
          ],
        },
      },
      camera_3d_keyframes: [
        { t_ms: 0, orbit_deg: -18, radius: 560, elevation: 170 },
        { on_word: "انفجار", orbit_deg: 24, radius: 440, elevation: 155 },
      ],
      acting_macros: [{ macro: "pointing_reveal", on_word: "انفجار" }],
      attention_keyframes: [
        { t_ms: 0, anchor: "speaker_eyes" },
        { t_ms: 1200, anchor: "thirds_tr" },
        { on_word: "پایان", anchor: "golden_center" },
      ],
      puppet: {
        id: "host_3d",
        photo_overlay_keyframes: [{ on_word: "انفجار", photo_overlay: "chart_card_01" }],
      },
    },
  },
};

const opsPre = [];
const repPreCue = renderScene(
  makeMockCtx(opsPre), null, { ...sceneState, localTimeMs: 1050, timeMs: 1050 },
);
const opsA = [];
const repA = renderScene(
  makeMockCtx(opsA), null, { ...sceneState, localTimeMs: 1280, timeMs: 1280 },
);
const opsSeek = [];
renderScene(makeMockCtx(opsSeek), null, { ...sceneState, localTimeMs: 2600, timeMs: 2600 });
const opsB = [];
const repB = renderScene(
  makeMockCtx(opsB), null, { ...sceneState, localTimeMs: 1280, timeMs: 1280 },
);

console.log(JSON.stringify({
  camZoomAtWord: Number(camBefore.zoom.toFixed(3)),
  lightEarlyAngle: lightEarly.keyAngleDeg,
  lightWordAngle: lightAtWord.keyAngleDeg,
  stage3DRendered: repA.stage3D?.rendered,
  stage3DId: repA.stage3D?.stageId,
  attentionActive: repA.attention?.active,
  attentionSafe: repA.attention?.inSafeCorridor,
  attentionOverlayRendered: repA.attentionOverlay?.rendered,
  posnerLeadPreCueGazeX: repPreCue.actors?.[0]?.targetGazeX,
  posnerLeadPreCueGazeY: repPreCue.actors?.[0]?.targetGazeY,
  topLevelMacroForwarded: (repA.actors?.[0]?.actingMacros || []).includes("pointing_reveal"),
  foleyCount: (repA.tactileFoleyMarkers || []).length,
  photoOverlayRendered: (repA.photoModesRendered || []).includes("cutout_sticker_interact"),
  seekParityExact: JSON.stringify(opsA) === JSON.stringify(opsB),
  repParityExact: JSON.stringify(repA) === JSON.stringify(repB),
}));
"""
    res = _run_node_esm_json(script)
    assert res["camZoomAtWord"] >= 1.2
    assert res["lightEarlyAngle"] < -40
    assert res["lightWordAngle"] > 35
    assert res["stage3DRendered"] is True
    assert res["stage3DId"] == "cyber_lab_3d"
    assert res["attentionActive"] is True
    assert res["attentionSafe"] is True
    assert res["attentionOverlayRendered"] is True
    # At t=1050ms (+180ms = 1230ms), spotlight has not finished shifting to thirds_tr,
    # yet Posner +180ms gaze-cueing ALREADY shifts presenter gaze toward upper-right!
    assert res["posnerLeadPreCueGazeX"] > 0.1
    assert res["posnerLeadPreCueGazeY"] < -0.05
    assert res["topLevelMacroForwarded"] is True
    assert res["foleyCount"] >= 2
    assert res["photoOverlayRendered"] is True
    assert res["seekParityExact"] is True
    assert res["repParityExact"] is True


def test_round2_audit_six_regression_guards() -> None:
    """Prove all 6 Round-2 audit findings stay permanently closed."""
    from persiancraft.providers.director.reel_remixer import _resolve_adaptive_scdet_thresholds

    # Bug #6: initial_threshold clamped inside [adaptive_scdet_min, adaptive_scdet_max]
    init_hi, low_hi, high_hi = _resolve_adaptive_scdet_thresholds(18.0, 25.0)
    assert init_hi == 18.0
    assert low_hi == ()
    assert all(18.0 < t <= 25.0 for t in high_hi)
    init_lo, low_lo, high_lo = _resolve_adaptive_scdet_thresholds(4.0, 10.0)
    assert init_lo == 10.0
    assert high_lo == ()
    assert all(4.0 <= t < 10.0 for t in low_lo)

    script = r"""
import { compileActorMacros } from "./renderer/engine/acting_macros.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
import { createCamera3D } from "./renderer/engine/proj3d.mjs";
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";

// Bug #5: acting_macros LRU digest hashes display_word and token
const tlSwapA = [
  { display_word: "اول", start_ms: 400, end_ms: 600 },
  { display_word: "هدف", start_ms: 1200, end_ms: 1500 },
];
const tlSwapB = [
  { display_word: "هدف", start_ms: 400, end_ms: 600 },
  { display_word: "اول", start_ms: 1200, end_ms: 1500 },
];
const mA = compileActorMacros({ acting_macros: [{ macro: "double_take", on_word: "هدف" }] }, {
  durationMs: 3000, wordTimeline: tlSwapA,
});
const mB = compileActorMacros({ acting_macros: [{ macro: "double_take", on_word: "هدف" }] }, {
  durationMs: 3000, wordTimeline: tlSwapB,
});

// Bug #2: stickman_3d macro gaze releases cleanly after [startMs, endMs]
const cam = createCamera3D({ eye: { x: 0, y: 170, z: 540 }, target: { x: 0, y: 120, z: 0 } });
const rig3d = createEntityRig({
  entity_type: "stickman_3d",
  acting_macros: [{ macro: "double_take", t_ms: 200 }],
});
const duringMacro = rig3d.evaluateKeyframes(320, { camera3D: cam, durationMs: 3000 });
const afterMacro = rig3d.evaluateKeyframes(1600, { camera3D: cam, durationMs: 3000 });

// Bug #1 (missing photo skipped) + Bug #3 (stage_3d dynamic lightDir) + Bug #4 (global beat1)
const fillsLeft = [];
const fillsRight = [];
const makeCtx = (fills) => ({
  save() {}, restore() {}, translate() {}, scale() {}, rotate() {},
  transform() {}, setTransform() {}, beginPath() {}, closePath() {},
  moveTo() {}, lineTo() {}, quadraticCurveTo() {}, bezierCurveTo() {},
  arc() {}, ellipse() {}, rect() {}, roundRect() {}, clip() {},
  set fillStyle(v) { this._fs = v; }, get fillStyle() { return this._fs; },
  fill() { if (typeof this._fs === "string" && this._fs.startsWith("#")) fills.push(this._fs); },
  stroke() {}, fillRect() {}, strokeRect() {}, clearRect() {}, fillText() {}, strokeText() {},
  measureText() { return { width: 40 }; },
  createLinearGradient() { return { addColorStop() {} }; },
  createRadialGradient() { return { addColorStop() {} }; },
  drawImage() {}, setLineDash() {},
});
const multiBeatWords = [
  { word: "اول", start_ms: 200, end_ms: 500 },
  { word: "هدف", start_ms: 2200, end_ms: 2500 },
  { word: "آخر", start_ms: 3400, end_ms: 3800 },
];
const baseBeat1 = {
  width: 1080, height: 1920, fps: 30, seed: 11, durationMs: 4000, localTimeMs: 300, timeMs: 2300,
  timeline: { words: multiBeatWords },
  beat: {
    id: "b2", start_ms: 2000, display_text: "هدف",
    props: {
      rig_mode: "stickman_3d",
      stage_3d: "cyber_lab_3d",
      environment_props: { lighting: { preset: "cyber", key_angle_deg: -75 } },
      puppet: {
        id: "p1",
        acting_macros: [{ macro: "desk_slam_reveal", on_word: "هدف" }],
        photo_overlay_keyframes: [{ t_ms: 0, photo_overlay: "nonexistent_asset_xyz" }],
      },
    },
  },
};
const repL = renderScene(makeCtx(fillsLeft), null, baseBeat1);
const repR = renderScene(makeCtx(fillsRight), null, {
  ...baseBeat1,
  beat: {
    ...baseBeat1.beat,
    props: {
      ...baseBeat1.beat.props,
      environment_props: { lighting: { preset: "cyber", key_angle_deg: 140 } },
    },
  },
});
const slamFoleyT = repL.tactileFoleyMarkers?.[0]?.t_ms ?? -1;

console.log(JSON.stringify({
  macroSwapAStart: mA.compiled?.[0]?.startMs,
  macroSwapBStart: mB.compiled?.[0]?.startMs,
  gazeDuringMacro: duringMacro.gazeActive,
  gazeAfterMacro: afterMacro.gazeActive,
  missingPhotoSkipped: (repL.photoModesRendered || []).length === 0,
  stage3DLightingDiffers: JSON.stringify(fillsLeft) !== JSON.stringify(fillsRight),
  beat1GlobalAnchorMs: slamFoleyT,
}));
"""
    res = _run_node_esm_json(script)
    assert res["macroSwapAStart"] == 1200
    assert res["macroSwapBStart"] == 400
    assert res["gazeDuringMacro"] is True
    assert res["gazeAfterMacro"] is False
    assert res["missingPhotoSkipped"] is True
    assert res["stage3DLightingDiffers"] is True
    # Beat 1 starts at 2000ms; global word "هدف" at 2200ms resolves to 200ms beat-local
    assert 150 <= res["beat1GlobalAnchorMs"] <= 350
