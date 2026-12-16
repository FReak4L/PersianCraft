"""Phase 3 (PR C3a — Stream A) F2P + P2P Tests:
- `proj3d.mjs` v2 (6-DOF lookAt, Sutherland-Hodgman near-plane clipping,
  back-face culling, 3-band Cel-Shading, 4 low-poly 3D stages + v1 compat)
- `stickman_3d.mjs` (14 joints + 3 sockets, 7 3D poses, O(1) 3D 2-bone IK,
  360° back-face face culling `dot > 0.12`, ground shadow, <= 3 echoes)
- `proj4d.mjs` (SO(4) 6-plane norm preservation, 4D->3D, 4 bounded polytopes)
- `time_sculpt.mjs` (stateless `bullet_time`, analytical `speed_ramp`,
  `onion_skin`, `era_morph`)
- `tactile_4d.mjs` (stateless `hit_stop`, `shockwave_ring`, WCAG >= 500ms
  `chromatic_impact_pulse`, `sfx_manifest.json` alignment)
- `entity_registry.mjs` (`stickman_3d` & `polytope_4d` 10-anchor adapters)
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "renderer" / "engine"
SFX_MANIFEST = REPO_ROOT / "config" / "sfx_manifest.json"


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


def test_c3a_stream_a_static_security_and_gate1_clean() -> None:
    """Zero Math.random, innerHTML, shadowBlur, backdrop-filter, or Gate-1 leaks."""
    modules = [
        ENGINE_DIR / "safe_props.mjs",
        ENGINE_DIR / "proj3d.mjs",
        ENGINE_DIR / "proj4d.mjs",
        ENGINE_DIR / "time_sculpt.mjs",
        ENGINE_DIR / "tactile_4d.mjs",
        ENGINE_DIR / "stickman_3d.mjs",
        ENGINE_DIR / "entity_registry.mjs",
    ]
    forbidden_code_patterns = [
        re.compile(r"\bMath\.random\s*\("),
        re.compile(r"\binnerHTML\b"),
        re.compile(r"\bouterHTML\b"),
        re.compile(r"\bshadowBlur\b"),
        re.compile(r"backdrop-filter", re.IGNORECASE),
    ]
    # Gate-1 guard (`bullet_time` with underscore is allowed; standalone word forbidden)
    gate1_re = re.compile(r"\b(?:bullet|9mm|parabellum|cartridge)\b", re.IGNORECASE)

    for mod in modules:
        assert mod.exists(), f"Missing module: {mod}"
        raw = mod.read_text(encoding="utf-8")
        assert not gate1_re.search(raw), f"Gate-1 forbidden standalone term in {mod}"
        stripped = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
        stripped = re.sub(r"//.*", "", stripped)
        for pat in forbidden_code_patterns:
            assert not pat.search(stripped), f"Forbidden pattern {pat.pattern} in {mod}"


def test_proj3d_v2_6dof_clipping_backface_cel_and_four_stages() -> None:
    """Verify v1 compat, 6-DOF lookAt, near-plane clipping, culling & 4 stages."""
    script = r"""
import {
  DEPTH_PLANES,
  Z_NEAR_PLANE,
  SUPPORTED_STAGES_3D,
  computeParallaxOffset,
  computeRelativeParallaxShift,
  projectPoint3D,
  projectVertexList,
  sortFacesFarToNear,
  createCamera3D,
  worldToCamera3D,
  projectCameraPoint3D,
  projectPoint6DOF,
  clipSegmentNearPlane,
  clipPolygonNearPlane,
  computeFaceNormal3D,
  isFaceFrontFacing,
  computeCelShadeBand,
  shadeHexCel,
  renderStage3D,
} from "./renderer/engine/proj3d.mjs";
import { LIMITS } from "./renderer/engine/safe_props.mjs";

const parOff = computeParallaxOffset({ x: 100, y: 50, zoom: 1.2 }, DEPTH_PLANES.BACKGROUND);
const parRel = computeRelativeParallaxShift({ x: 100, y: 50, zoom: 1.2 }, DEPTH_PLANES.MIDGROUND);
const vp = { width: 1080, height: 1920 };
const p1 = projectPoint3D({ x: 40, y: 20, z: 0 }, { yawDeg: 15 }, vp);
const tri = [{ x: 0, y: 0, z: 0 }, { x: 10, y: 0, z: 0 }, { x: 10, y: 10, z: 0 }];
const verts1 = projectVertexList(tri, {}, vp);
const sorted1 = sortFacesFarToNear([[0, 1, 2]], verts1);

const cam = createCamera3D({
  eye: { x: 0, y: 160, z: 540 },
  target: { x: 0, y: 120, z: 0 },
  width: 1080,
  height: 1920,
});
const segClip = clipSegmentNearPlane(
  { x: 0, y: 0, z: -120 },
  { x: 100, y: 50, z: 100 },
  Z_NEAR_PLANE,
);
const segBehind = clipSegmentNearPlane(
  { x: 0, y: 0, z: -50 },
  { x: 10, y: 0, z: 2 },
  Z_NEAR_PLANE,
);
const polyClip = clipPolygonNearPlane([
  { x: -40, y: 0, z: -30 },
  { x: 40, y: 0, z: 60 },
  { x: 0, y: 50, z: 60 },
], Z_NEAR_PLANE);

const frontWorld = [
  { x: -50, y: 0, z: 50 },
  { x: 50, y: 0, z: 50 },
  { x: 50, y: 100, z: 50 },
  { x: -50, y: 100, z: 50 },
];
const backWorld = [
  { x: 50, y: 0, z: -50 },
  { x: -50, y: 0, z: -50 },
  { x: -50, y: 100, z: -50 },
  { x: 50, y: 100, z: -50 },
];
const topWorld = [
  { x: -50, y: 100, z: 50 },
  { x: 50, y: 100, z: 50 },
  { x: 50, y: 100, z: -50 },
  { x: -50, y: 100, z: -50 },
];
const frontCam = frontWorld.map((v) => worldToCamera3D(v, cam));
const backCam = backWorld.map((v) => worldToCamera3D(v, cam));
const topCam = topWorld.map((v) => worldToCamera3D(v, cam));

const litBand = computeCelShadeBand({ x: -0.45, y: 0.78, z: 0.42 });
const shadowBand = computeCelShadeBand({ x: 0.45, y: -0.78, z: -0.42 });
const shadedHex = shadeHexCel("#38bdf8", litBand.factor);

let drawOps = 0;
const mockCtx = {
  save() {}, restore() {}, beginPath() {}, closePath() {},
  moveTo() {}, lineTo() {},
  fill() { drawOps += 1; },
  stroke() { drawOps += 1; },
};
const stageResults = {};
for (const sid of SUPPORTED_STAGES_3D) {
  stageResults[sid] = renderStage3D(mockCtx, sid, cam, { isDarkBg: true });
}
const frontN = computeFaceNormal3D(frontWorld[0], frontWorld[1], frontWorld[2]);

console.log(JSON.stringify({
  depthPlanesCount: Object.keys(DEPTH_PLANES).length,
  v1Visible: p1.visible,
  v1ParScale: Number(parOff.scale.toFixed(3)),
  v1ParRelFinite: Number.isFinite(parRel.dx),
  v1Sorted: sorted1.length,
  segClipZ0: segClip ? Number(segClip[0].z.toFixed(3)) : null,
  segBehindIsNull: segBehind === null,
  polyClipLen: polyClip.length,
  polyClipMinZ: Math.min(...polyClip.map((p) => p.z)),
  frontFacing: isFaceFrontFacing(frontCam),
  backFacing: isFaceFrontFacing(backCam),
  topFacing: isFaceFrontFacing(topCam),
  frontNormalZ: Number(frontN.z.toFixed(3)),
  litBand: litBand.band,
  shadowBand: shadowBand.band,
  shadedHex,
  stages: stageResults,
  maxVerts: LIMITS.MAX_3D_VERTS,
  maxFaces: LIMITS.MAX_3D_FACES,
  drawOps,
  projOriginVisible: projectPoint6DOF({ x: 0, y: 120, z: 0 }, cam).visible,
  projClipOk: Number.isFinite(projectCameraPoint3D(segClip[0], cam).x),
}));
"""
    res = _run_node_esm_json(script)
    assert res["depthPlanesCount"] >= 5
    assert res["v1Visible"] is True
    assert res["v1Sorted"] == 1
    assert res["segClipZ0"] == 12.0
    assert res["segBehindIsNull"] is True
    assert res["polyClipLen"] == 4
    assert res["polyClipMinZ"] >= 12.0
    assert res["frontFacing"] is True
    assert res["backFacing"] is False
    assert res["topFacing"] is True
    assert res["frontNormalZ"] == 1.0
    assert res["litBand"] == "lit"
    assert res["shadowBand"] == "shadow"
    assert res["shadedHex"].startswith("#")
    assert res["projOriginVisible"] is True
    assert res["projClipOk"] is True
    assert res["drawOps"] > 50
    for sid in ("podcast_couch_3d", "room_3d", "city_block_3d", "chart_arena_3d"):
        st = res["stages"][sid]
        assert st["rendered"] is True
        assert 0 < st["vertexCount"] <= res["maxVerts"]
        assert 0 < st["faceCount"] <= res["maxFaces"]


def test_stickman_3d_ik_backface_culling_echoes_and_seek_parity() -> None:
    """Verify 17 joints, 7 poses, safe 3D IK, 360° face culling & Seek Parity."""
    script = r"""
import { createCamera3D } from "./renderer/engine/proj3d.mjs";
import {
  STICKMAN_3D_JOINTS,
  SUPPORTED_3D_POSES,
  solveTwoBoneIK3D,
  evaluateStickman3DSkeleton,
  renderStickman3D,
} from "./renderer/engine/stickman_3d.mjs";

const ikNorm = solveTwoBoneIK3D({ x: 0, y: 100, z: 0 }, { x: 40, y: 60, z: 30 }, 50, 45);
const ikZero = solveTwoBoneIK3D({ x: 0, y: 100, z: 0 }, { x: 0, y: 100, z: 0 }, 50, 45);
const ikFar = solveTwoBoneIK3D({ x: 0, y: 100, z: 0 }, { x: 9999, y: 9999, z: 9999 }, 50, 45);
const noNaN = [ikNorm, ikZero, ikFar].every(
  (r) => Number.isFinite(r.mid.x) && Number.isFinite(r.mid.y) && Number.isFinite(r.end.z),
);

const poseJointCounts = {};
for (const pose of SUPPORTED_3D_POSES) {
  const sk = evaluateStickman3DSkeleton({ pose_3d: pose }, { timeMs: 640 });
  poseJointCounts[pose] = Object.keys(sk.joints).length;
}

const ops = [];
const makeCtx = (sink) => ({
  save() {}, restore() {},
  beginPath() {}, closePath() {},
  moveTo(x, y) { sink.push(["M", Math.round(x), Math.round(y)]); },
  lineTo(x, y) { sink.push(["L", Math.round(x), Math.round(y)]); },
  quadraticCurveTo(cx, cy, x, y) {
    sink.push(["Q", Math.round(cx), Math.round(cy), Math.round(x), Math.round(y)]);
  },
  arc(x, y, r) { sink.push(["A", Math.round(x), Math.round(y), Math.round(r)]); },
  ellipse(x, y, rx, ry) {
    sink.push(["E", Math.round(x), Math.round(y), Math.round(rx), Math.round(ry)]);
  },
  fill() { sink.push(["F"]); },
  stroke() { sink.push(["S"]); },
});

const frontCam = createCamera3D({
  eye: { x: 0, y: 155, z: 540 },
  target: { x: 0, y: 115, z: 0 },
});
const backCam = createCamera3D({
  eye: { x: 0, y: 155, z: -540 },
  target: { x: 0, y: 115, z: 0 },
});

const frontRes = renderStickman3D(makeCtx(ops), {
  actorCfg: { pose_3d: "point_forward", scale: 1.05 },
  timeMs: 650,
  camera3D: frontCam,
  echoTimesMs: [560, 470, 380, 290, 200],
});
const backRes = renderStickman3D(makeCtx([]), {
  actorCfg: { pose_3d: "point_forward", scale: 1.05 },
  timeMs: 650,
  camera3D: backCam,
});

const opsA = [];
const opsB = [];
const walkCfg = { pose_3d: "walk_cycle_3d" };
renderStickman3D(makeCtx(opsA), { actorCfg: walkCfg, timeMs: 650, camera3D: frontCam });
renderStickman3D(makeCtx([]), { actorCfg: walkCfg, timeMs: 2400, camera3D: backCam });
renderStickman3D(makeCtx(opsB), { actorCfg: walkCfg, timeMs: 650, camera3D: frontCam });

console.log(JSON.stringify({
  jointCount: STICKMAN_3D_JOINTS.length,
  poseCount: SUPPORTED_3D_POSES.length,
  poseJointCounts,
  noNaN,
  frontFaceVisible: frontRes.faceVisible,
  frontFaceDot: frontRes.faceDot,
  backFaceVisible: backRes.faceVisible,
  backFaceDot: backRes.faceDot,
  echoCountCapped: frontRes.echoCount,
  hasAllAnchors: Boolean(
    frontRes.headCenter && frontRes.restHeadCenter && frontRes.eyeLine && frontRes.mouth &&
    frontRes.leftHand && frontRes.rightHand && frontRes.propAnchor &&
    frontRes.chestCenter && frontRes.feetCenter && frontRes.topClearance
  ),
  seekParityExact: JSON.stringify(opsA) === JSON.stringify(opsB),
  opsCount: ops.length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["jointCount"] == 17
    assert res["poseCount"] >= 14
    assert all(c == 17 for c in res["poseJointCounts"].values())
    assert res["noNaN"] is True
    assert res["frontFaceVisible"] is True
    assert res["frontFaceDot"] > 0.12
    assert res["backFaceVisible"] is False
    assert res["backFaceDot"] < 0.0
    assert res["echoCountCapped"] == 3
    assert res["hasAllAnchors"] is True
    assert res["seekParityExact"] is True
    assert res["opsCount"] > 40


def test_proj4d_so4_norm_preservation_and_bounded_polytopes() -> None:
    """Verify SO(4) 6-plane orthogonal norm preservation and 4 bounded 4D polytopes."""
    script = r"""
import {
  SUPPORTED_POLYTOPES_4D,
  rotate4DPoint,
  project4DTo3D,
  buildPolytope4DGeometry,
  renderPolytope4D,
} from "./renderer/engine/proj4d.mjs";
import { LIMITS } from "./renderer/engine/safe_props.mjs";

const v = { x: 0.7, y: -1.1, z: 0.45, w: 0.9 };
const normBefore = Math.hypot(v.x, v.y, v.z, v.w);
const rot = rotate4DPoint(v, { xy: 0.7, xz: 1.2, xw: 2.1, yz: -0.5, yw: 1.4, zw: 0.9 });
const normAfter = Math.hypot(rot.x, rot.y, rot.z, rot.w);

const pSafe = project4DTo3D({ x: 1, y: 1, z: 1, w: 5.0 }, 2.0, 100);

const mockCtx = {
  save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {},
  arc() {}, stroke() {}, fill() {},
};
const presets = {};
for (const pid of SUPPORTED_POLYTOPES_4D) {
  const geom = buildPolytope4DGeometry(pid);
  const r = renderPolytope4D(mockCtx, { preset: pid }, null, { timeMs: 800 });
  presets[pid] = {
    verts: geom.vertices.length,
    edges: geom.edges.length,
    rendered: r.rendered,
    drawnEdges: r.edgeCount,
  };
}

console.log(JSON.stringify({
  normError: Math.abs(normAfter - normBefore),
  pSafeFinite: Number.isFinite(pSafe.x) && Number.isFinite(pSafe.y) && Number.isFinite(pSafe.z),
  maxVerts: LIMITS.MAX_4D_VERTS,
  maxEdges: LIMITS.MAX_4D_EDGES,
  presets,
}));
"""
    res = _run_node_esm_json(script)
    assert res["normError"] < 1e-6
    assert res["pSafeFinite"] is True
    assert res["presets"]["tesseract_8cell"]["verts"] == 16
    assert res["presets"]["tesseract_8cell"]["edges"] == 32
    polytopes = (
        "tesseract_8cell",
        "pentachoron_5cell",
        "hexadecachoron_16cell",
        "hypergrid_ai_embedding",
    )
    for pid in polytopes:
        p = res["presets"][pid]
        assert p["rendered"] is True
        assert 0 < p["verts"] <= res["maxVerts"]
        assert 0 < p["edges"] <= res["maxEdges"]


def test_time_sculpt_and_tactile_4d_wcag_and_sfx_manifest_alignment() -> None:
    """Verify time_sculpt, hit_stop, WCAG >= 500ms suppression & sfx_manifest IDs."""
    manifest = json.loads(SFX_MANIFEST.read_text(encoding="utf-8"))
    raw_items = manifest.get("items", [])
    valid_sfx_ids: set[str] = (
        {str(it["id"]) for it in raw_items if isinstance(it, dict) and it.get("id")}
        if isinstance(raw_items, list)
        else set(raw_items.keys())
        if isinstance(raw_items, dict)
        else set()
    )

    script = r"""
import { evaluateTimeSculpt, SUPPORTED_TIME_SCULPT_MODES } from "./renderer/engine/time_sculpt.mjs";
import {
  evaluateTactileHitStop,
  emitTactileFoleyMarkers,
  normalizeTactileImpacts,
  renderTactile4DOverlay,
} from "./renderer/engine/tactile_4d.mjs";

const btCfg = { mode: "bullet_time", start_ms: 500, end_ms: 2500, orbit_deg: 240, echo_count: 9 };
const btMid = evaluateTimeSculpt(1500, btCfg, { durationMs: 3000 });
const btRepeat = evaluateTimeSculpt(1500, btCfg, { durationMs: 3000 });

const rampCfg = { mode: "speed_ramp", start_ms: 600, end_ms: 2200 };
const rampSamples = [0, 300, 600, 900, 1200, 1500, 1800, 2100, 2400, 2800];
const rampTimes = rampSamples.map(
  (t) => evaluateTimeSculpt(t, rampCfg, { durationMs: 3000 }).subjectTimeMs,
);
let rampMonotonic = true;
for (let i = 1; i < rampTimes.length; i += 1) {
  if (!(rampTimes[i] > rampTimes[i - 1])) rampMonotonic = false;
}

const impacts = [
  { kind: "hit_stop", t_ms: 1000, hold_ms: 80 },
  { kind: "shockwave_ring", t_ms: 1000, duration_ms: 300 },
  { kind: "chromatic_impact_pulse", t_ms: 1000 },
  { kind: "chromatic_impact_pulse", t_ms: 1200 },
  { kind: "chromatic_impact_pulse", t_ms: 1650 },
];
const hsBefore = evaluateTactileHitStop(950, impacts);
const hsDuring1 = evaluateTactileHitStop(1020, impacts);
const hsDuring2 = evaluateTactileHitStop(1065, impacts);
const hsAfter = evaluateTactileHitStop(1100, impacts);

const normImp = normalizeTactileImpacts(impacts);
const chromImp = normImp.filter((x) => x.kind === "chromatic_impact_pulse");
const markers = emitTactileFoleyMarkers(impacts);

const mockCtx = { save() {}, restore() {}, beginPath() {}, arc() {}, stroke() {} };
const overlayAtPeak = renderTactile4DOverlay(mockCtx, impacts, { localTimeMs: 1040 });

console.log(JSON.stringify({
  modesCount: SUPPORTED_TIME_SCULPT_MODES.length,
  btActive: btMid.active,
  btSubjectSlowed: btMid.subjectTimeMs < 1000,
  btOrbit: btMid.orbitAngleDeg,
  btEchoCount: btMid.echoTimesMs.length,
  btParity: JSON.stringify(btMid) === JSON.stringify(btRepeat),
  rampMonotonic,
  hsBeforeFrozen: hsBefore.frozen,
  hsDuring1Frozen: hsDuring1.frozen,
  hsDuring1Eff: hsDuring1.effectiveTimeMs,
  hsDuring2Eff: hsDuring2.effectiveTimeMs,
  hsAfterFrozen: hsAfter.frozen,
  hsAfterEff: hsAfter.effectiveTimeMs,
  chromSuppressedFlags: chromImp.map((x) => Boolean(x.wcagSuppressed)),
  markers,
  overlayAtPeak,
}));
"""
    res = _run_node_esm_json(script)
    assert res["modesCount"] == 5
    assert res["btActive"] is True
    assert res["btSubjectSlowed"] is True
    assert abs(res["btOrbit"] - 120.0) < 0.01
    assert res["btEchoCount"] == 3
    assert res["btParity"] is True
    assert res["rampMonotonic"] is True
    assert res["hsBeforeFrozen"] is False
    assert res["hsDuring1Frozen"] is True
    assert res["hsDuring1Eff"] == 1000.0
    assert res["hsDuring2Eff"] == 1000.0
    assert res["hsAfterFrozen"] is False
    assert res["hsAfterEff"] == 1020.0
    assert res["chromSuppressedFlags"] == [False, True, False]
    assert res["overlayAtPeak"]["rendered"] is True
    assert res["overlayAtPeak"]["activeRings"] == 1
    assert res["overlayAtPeak"]["chromaticActive"] is True
    assert len(res["markers"]) == 4
    for m in res["markers"]:
        assert m["sfx_id"] in valid_sfx_ids, (
            f"Emitted tactile sfx_id '{m['sfx_id']}' missing from config/sfx_manifest.json"
        )


def test_entity_registry_stickman_3d_and_polytope_4d_adapters() -> None:
    """Verify stickman_3d and polytope_4d implement 10-anchor EntityRigInterface."""
    script = r"""
import {
  STANDARD_ENTITY_ANCHORS,
  createEntityRig,
  validateEntityRigAdapter,
} from "./renderer/engine/entity_registry.mjs";

const mockCtx = {
  save() {}, restore() {}, beginPath() {}, closePath() {},
  moveTo() {}, lineTo() {}, quadraticCurveTo() {}, arc() {}, ellipse() {},
  fill() {}, stroke() {}, fillRect() {}, strokeRect() {}, rect() {},
  createRadialGradient() { return { addColorStop() {} }; },
};

const s3d = createEntityRig({
  id: "hero3d",
  entity_type: "stickman_3d",
  pose_3d: "power_pose",
  aura: "eureka_gold",
});
const p4d = createEntityRig({
  id: "cube4d",
  entity_type: "polytope_4d",
  preset: "tesseract_8cell",
  aura: "holo_glitch_rim",
});

const v3 = validateEntityRigAdapter(s3d);
const v4 = validateEntityRigAdapter(p4d);

s3d.evaluateKeyframes(500, { width: 1080, height: 1920 });
const sBack = s3d.renderAuraBack(mockCtx);
const sCore = s3d.renderCore(mockCtx, { width: 1080, height: 1920, timeMs: 500 });
const sBounds = s3d.computeBounds();
const sAnchorsOk = STANDARD_ENTITY_ANCHORS.every((a) => {
  const pt = s3d.getAnchor(a);
  return Number.isFinite(pt.x) && Number.isFinite(pt.y);
});

p4d.evaluateKeyframes(500, { width: 1080, height: 1920 });
const pBack = p4d.renderAuraBack(mockCtx);
const pCore = p4d.renderCore(mockCtx, { width: 1080, height: 1920, timeMs: 500 });
const pFront = p4d.renderAuraFront(mockCtx);
const pBounds = p4d.computeBounds();
const pAnchorsOk = STANDARD_ENTITY_ANCHORS.every((a) => {
  const pt = p4d.getAnchor(a);
  return Number.isFinite(pt.x) && Number.isFinite(pt.y);
});

console.log(JSON.stringify({
  v3Valid: v3.valid,
  v4Valid: v4.valid,
  sArchetype: sCore.bodyArchetype,
  sJointCount: sCore.jointCount,
  sBack,
  sBoundsW: sBounds.width,
  sAnchorsOk,
  pArchetype: pCore.bodyArchetype,
  pPreset: pCore.polytopePreset,
  pEdges: pCore.edgeCount,
  pBack,
  pFront,
  pBoundsW: pBounds.width,
  pAnchorsOk,
}));
"""
    res = _run_node_esm_json(script)
    assert res["v3Valid"] is True
    assert res["v4Valid"] is True
    assert res["sArchetype"] == "stickman_3d"
    assert res["sJointCount"] == 17
    assert res["sBack"] is True
    assert res["sBoundsW"] > 20
    assert res["sAnchorsOk"] is True
    assert res["pArchetype"] == "polytope_4d"
    assert res["pPreset"] == "tesseract_8cell"
    assert res["pEdges"] == 32
    assert res["pBack"] is True
    assert res["pFront"] is True
    assert res["pBoundsW"] > 20
    assert res["pAnchorsOk"] is True


def test_blueprint_puppet_phase3_c3a_end_to_end_and_seek_parity() -> None:
    """Verify full blueprint_puppet Phase 3 C3a integration & exact Seek Parity."""
    script = r"""
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";

function makeRecordingCtx() {
  const ops = [];
  const r = (v) => Math.round(v);
  return {
    ops,
    save() { ops.push("sv"); },
    restore() { ops.push("rs"); },
    translate(x, y) { ops.push(["tr", r(x), r(y)]); },
    scale(x, y) { ops.push(["sc", Number(x.toFixed(2)), Number(y.toFixed(2))]); },
    rotate(a) { ops.push(["rt", Number(a.toFixed(3))]); },
    beginPath() {},
    closePath() {},
    moveTo(x, y) { ops.push(["M", r(x), r(y)]); },
    lineTo(x, y) { ops.push(["L", r(x), r(y)]); },
    quadraticCurveTo(cx, cy, x, y) { ops.push(["Q", r(cx), r(cy), r(x), r(y)]); },
    arc(x, y, rad) { ops.push(["A", r(x), r(y), r(rad)]); },
    ellipse(x, y, rx, ry) { ops.push(["E", r(x), r(y), r(rx), r(ry)]); },
    rect(x, y, w, h) { ops.push(["R", r(x), r(y), r(w), r(h)]); },
    roundRect(x, y, w, h) { ops.push(["RR", r(x), r(y), r(w), r(h)]); },
    fillRect(x, y, w, h) { ops.push(["FR", r(x), r(y), r(w), r(h)]); },
    strokeRect(x, y, w, h) { ops.push(["SR", r(x), r(y), r(w), r(h)]); },
    fillText(t, x, y) { ops.push(["FT", String(t), r(x), r(y)]); },
    strokeText(t, x, y) { ops.push(["ST", String(t), r(x), r(y)]); },
    measureText(t) { return { width: String(t).length * 24 }; },
    clip() {},
    setLineDash() {},
    fill() { ops.push("F"); },
    stroke() { ops.push("S"); },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { return { addColorStop() {} }; },
  };
}

const makeState = (tMs) => ({
  width: 1080,
  height: 1920,
  fps: 30,
  timeMs: tMs,
  localTimeMs: tMs,
  durationMs: 3000,
  seed: 1337,
  safeArea: { x: 60, y: 250, width: 840, height: 1120 },
  beat: {
    id: "beat_3d_showcase",
    display_text: "اتاق چهاربعدی ۱۴۰۵",
    props: {
      rig_mode: "stickman_3d",
      environment: "dark_hud_stage",
      stage_3d: "chart_arena_3d",
      polytope_4d: {
        preset: "tesseract_8cell",
        world_x: 170,
        world_y: 235,
        world_z: -40,
        radius: 78,
      },
      time_sculpt: {
        mode: "bullet_time",
        start_ms: 400,
        end_ms: 2400,
        orbit_deg: 180,
        echo_count: 2,
      },
      tactile_4d: [
        { kind: "shockwave_ring", t_ms: 1000, duration_ms: 400 },
        { kind: "hit_stop", t_ms: 1800, hold_ms: 75 },
      ],
      vfx_preset: { preset: "flying_bills", count: 48 },
      text_fx: { id: "T01", text: "اتاق چهاربعدی ۱۴۰۵" },
      scene_fx: ["anamorphic_lens_flare", "audio_vignette_pulse", "crt_scanlines_halftone"],
      actors: [{ id: "hero3d", pose_3d: "point_forward", aura: "eureka_gold" }],
    },
  },
});

const c1 = makeRecordingCtx();
const r1 = renderScene(c1, null, makeState(1120));
renderScene(makeRecordingCtx(), null, makeState(2350));
const c2 = makeRecordingCtx();
const r2 = renderScene(c2, null, makeState(1120));
const opsEq = JSON.stringify(c1.ops) === JSON.stringify(c2.ops);
const resEq = JSON.stringify(r1) === JSON.stringify(r2);

console.log(JSON.stringify({
  rigMode: r1.rigMode,
  stage3DRendered: r1.stage3D.rendered,
  stage3DId: r1.stage3D.stageId,
  poly4DRendered: r1.polytope4D.rendered,
  poly4DEdges: r1.polytope4D.edgeCount,
  sculptMode: r1.timeSculpt.mode,
  sculptActive: r1.timeSculpt.active,
  sculptEchoCount: r1.timeSculpt.echoTimesMs.length,
  tactileRendered: r1.tactile4D.rendered,
  tactileMarkersCount: r1.tactileFoleyMarkers.length,
  vfxRendered: r1.vfx.rendered,
  vfxPreset: r1.vfx.preset,
  textFxRendered: r1.textFx.rendered,
  sceneFxActive: r1.sceneFx.activeIds,
  sceneFxSkipped: r1.sceneFx.skippedCount,
  seekParityExact: opsEq && resEq,
  opsCount: c1.ops.length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["rigMode"] == "stickman_3d"
    assert res["stage3DRendered"] is True
    assert res["stage3DId"] == "chart_arena_3d"
    assert res["poly4DRendered"] is True
    assert res["poly4DEdges"] == 32
    assert res["sculptMode"] == "bullet_time"
    assert res["sculptActive"] is True
    assert res["sculptEchoCount"] == 2
    assert res["tactileRendered"] is True
    assert res["tactileMarkersCount"] == 2
    assert res["vfxRendered"] is True
    assert res["vfxPreset"] == "flying_bills"
    assert res["textFxRendered"] is True
    assert len(res["sceneFxActive"]) == 2
    assert res["sceneFxSkipped"] == 1
    assert res["seekParityExact"] is True
    assert res["opsCount"] > 100


# ---------------------------------------------------------------------------
# PR #65 review regressions (Stream A: C-01, A-01 ... A-12)
# ---------------------------------------------------------------------------

_REC_CTX_JS = r"""
function makeRec(opts = {}) {
  const ops = [];
  let m = [1, 0, 0, 1, 0, 0];
  const stack = [];
  const mul = (a, b) => [
    a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1],
    a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
    a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5],
  ];
  const mk = () => m.map((v) => Number(v.toFixed(4))).join(",");
  const c = {
    ops, globalAlpha: 1, strokeStyle: "#000", fillStyle: "#000", lineWidth: 1,
    save() { stack.push(m.slice()); },
    restore() { m = stack.pop() || m; },
    translate(x, y) { m = mul(m, [1, 0, 0, 1, x, y]); },
    scale(x, y) { m = mul(m, [x, 0, 0, y, 0, 0]); },
    rotate(a) { m = mul(m, [Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a), 0, 0]); },
    transform(a, b, cc, d, e, f) { m = mul(m, [a, b, cc, d, e, f]); },
    beginPath() {}, closePath() {}, clip() {}, setLineDash() {},
    moveTo(x, y) { ops.push(["M", x, y, String(c.strokeStyle), mk()]); },
    lineTo(x, y) { ops.push(["L", x, y, String(c.strokeStyle), c.lineWidth]); },
    quadraticCurveTo(cx, cy, x, y) { ops.push(["Q", cx, cy, x, y]); },
    bezierCurveTo() {},
    arc(x, y, r) { ops.push(["A", x, y, r, String(c.fillStyle), mk()]); },
    ellipse(x, y, rx, ry, rot) { ops.push(["E", x, y, rx, ry, rot, String(c.fillStyle)]); },
    rect() {}, roundRect() {}, fillRect() {}, strokeRect() {}, clearRect() {},
    fillText() {}, strokeText() {},
    measureText(t) { return { width: String(t).length * 24 }; },
    fill() { ops.push(["F", String(c.fillStyle)]); },
    stroke() { ops.push(["S", String(c.strokeStyle), c.lineWidth]); },
    createLinearGradient() { return { addColorStop() {} }; },
    createRadialGradient() { ops.push(["RG"]); return { addColorStop() {} }; },
    createPattern() { return null; }, drawImage() {}, setTransform() {}, resetTransform() {},
  };
  return c;
}
"""


def test_c01_proj4d_preset_compare_has_no_generic_api_key_pattern(tmp_path: Path) -> None:
    """C-01: `key === "<preset>"` tripped gitleaks generic-api-key; renamed to `presetId`."""
    src = (ENGINE_DIR / "proj4d.mjs").read_text(encoding="utf-8")
    assert not re.search(r"\bkey\s*===?\s*\"", src)
    assert 'presetId === "hexadecachoron_16cell"' in src
    gitleaks = shutil.which("gitleaks")
    if not gitleaks:
        return
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    for name in ("proj3d.mjs", "proj4d.mjs", "stickman_3d.mjs", "tactile_4d.mjs"):
        (scan_dir / name).write_text((ENGINE_DIR / name).read_text(encoding="utf-8"))
    proc = subprocess.run(  # noqa: S603
        [gitleaks, "dir", str(scan_dir), "--no-banner", "--redact", "--exit-code", "3"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"gitleaks findings:\n{proc.stdout}\n{proc.stderr}"


def test_a01_stage_boxes_disjoint_tiled_and_zero_painter_inversions_360() -> None:
    """A-01: disjoint boxes, tiled faces, per-object order => 0 inversions over 360 deg."""
    script = r"""
import {
  buildStage3DDrawList, createCamera3D, SUPPORTED_STAGES_3D,
} from "./renderer/engine/proj3d.mjs";
import { LIMITS } from "./renderer/engine/safe_props.mjs";

function pip(pt, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i];
    const b = poly[j];
    if ((a.y > pt.y) !== (b.y > pt.y)
      && pt.x < ((b.x - a.x) * (pt.y - a.y)) / (b.y - a.y) + a.x) inside = !inside;
  }
  return inside;
}
function rayDepth(cam, sx, sy, cp) {
  const d = { x: (sx - cam.centerX) / cam.focalLength, y: -(sy - cam.centerY) / cam.focalLength };
  const e1 = { x: cp[1].x - cp[0].x, y: cp[1].y - cp[0].y, z: cp[1].z - cp[0].z };
  const e2 = { x: cp[2].x - cp[0].x, y: cp[2].y - cp[0].y, z: cp[2].z - cp[0].z };
  const n = {
    x: e1.y * e2.z - e1.z * e2.y, y: e1.z * e2.x - e1.x * e2.z, z: e1.x * e2.y - e1.y * e2.x,
  };
  const den = n.x * d.x + n.y * d.y + n.z;
  if (Math.abs(den) < 1e-9) return Infinity;
  return (n.x * cp[0].x + n.y * cp[0].y + n.z * cp[0].z) / den;
}
function inversions(cam, polys) {
  let inv = 0;
  let worst = 0;
  for (let sy = 0; sy < 1920; sy += 30) {
    for (let sx = 0; sx < 1080; sx += 30) {
      let top = -1;
      let nearest = Infinity;
      let topDepth = 0;
      for (let k = 0; k < polys.length; k += 1) {
        if (!pip({ x: sx, y: sy }, polys[k].proj)) continue;
        const dd = rayDepth(cam, sx, sy, polys[k].cam);
        top = k;
        topDepth = dd;
        nearest = Math.min(nearest, dd);
      }
      if (top >= 0 && topDepth - nearest > 0.5) {
        inv += 1;
        worst = Math.max(worst, topDepth - nearest);
      }
    }
  }
  return { inv, worst };
}
const out = {};
for (const sid of SUPPORTED_STAGES_3D) {
  let inv = 0;
  let naiveInv = 0;
  let worst = 0;
  let overlapVol = 0;
  let maxFaces = 0;
  let maxVerts = 0;
  let boxes = 0;
  for (let deg = 0; deg < 360; deg += 15) {
    const r = (deg * Math.PI) / 180;
    const cam = createCamera3D({
      eye: { x: Math.sin(r) * 540, y: 165, z: Math.cos(r) * 540 },
      target: { x: 0, y: 125, z: 0 },
      width: 1080,
      height: 1920,
    });
    const plan = buildStage3DDrawList(sid, cam, {});
    const st = plan.order.filter((it) => it.kind === "stage");
    boxes = st.length;
    maxFaces = Math.max(maxFaces, plan.faceCount);
    maxVerts = Math.max(maxVerts, plan.vertexCount);
    if (deg === 0) {
      for (let i = 0; i < st.length; i += 1) {
        for (let j = i + 1; j < st.length; j += 1) {
          let v = 1;
          for (const k of ["x", "y", "z"]) {
            v *= Math.max(0, Math.min(st[i].max[k], st[j].max[k])
              - Math.max(st[i].min[k], st[j].min[k]));
          }
          overlapVol += v;
        }
      }
    }
    const polys = plan.order.flatMap((it) => it.polys);
    const res = inversions(cam, polys);
    inv += res.inv;
    worst = Math.max(worst, res.worst);
    if (deg === 30 || deg === 45) {
      const naive = [...polys].sort((a, b) => b.avgDepth - a.avgDepth);
      naiveInv += inversions(cam, naive).inv;
    }
  }
  out[sid] = { inv, naiveInv, worst, overlapVol, maxFaces, maxVerts, boxes };
}
out.limits = { faces: LIMITS.MAX_3D_FACES, verts: LIMITS.MAX_3D_VERTS };
console.log(JSON.stringify(out));
"""
    res = _run_node_esm_json(script)
    naive_total = 0
    for sid in ("podcast_couch_3d", "room_3d", "city_block_3d", "chart_arena_3d"):
        st = res[sid]
        assert st["overlapVol"] == 0, f"{sid} boxes interpenetrate: {st}"
        assert st["inv"] == 0, f"{sid} painter inversions over 360 deg: {st}"
        assert st["maxFaces"] <= res["limits"]["faces"]
        assert st["maxVerts"] <= res["limits"]["verts"]
        naive_total += st["naiveInv"]
    # Sensitivity control: a plain global average-depth sort of the same tiles DOES invert
    assert naive_total > 0


_E2E_STATE_JS = r"""
const st = (props, extra = {}) => ({
  width: 1080, height: 1920, fps: 30, timeMs: 500, localTimeMs: 500, durationMs: 3000,
  seed: 7, safeArea: { x: 60, y: 250, width: 960, height: 1400 },
  beat: { id: "b", props }, ...extra,
});
"""


def test_a02_a03_a10_blueprint_3d_depth_order_shared_plane_and_entity_alias() -> None:
    """A-02 camera-depth order, A-03 MIDGROUND stage plane, A-10 entity_type/rig_type."""
    script = (
        r"""
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";
"""
        + _REC_CTX_JS
        + _E2E_STATE_JS
        + r"""
const out = {};
for (const orbit of [0, 180]) {
  const r = renderScene(makeRec(), null, st({
    rig_mode: "stickman_3d", camera_3d: { orbit_deg: orbit },
    actors: [{ id: "front", world_z: 90 }, { id: "back", world_z: -90 }],
  }));
  out[`order${orbit}`] = r.drawOrder;
  const c = renderScene(makeRec(), null, st({
    rig_mode: "stickman_3d", stage_3d: "podcast_couch_3d", camera_3d: { orbit_deg: orbit },
    polytope_4d: { preset: "tesseract_8cell", world_y: 200, world_z: -320, radius: 50 },
    actors: [{ id: "hero", world_z: 20 }],
  }));
  out[`seq${orbit}`] = c.stage3D.sequence;
  out[`poly${orbit}`] = c.polytope4D.rendered;
}
{
  const c = makeRec();
  const cam = { x: 40, y: -30, zoom: 1.25, dollyStrength: 0.6, rotateDeg: 0, isIdentity: false };
  renderScene(c, null, st({
    rig_mode: "stickman_3d", stage_3d: "room_3d", use_internal_camera: true,
    choreography_mode: "instant", actors: [{ id: "hero" }],
  }, { camera: cam }));
  const grid = c.ops.find((o) => o[0] === "M" && o[3] === "rgba(56, 189, 248, 0.22)");
  const head = c.ops.find((o) => o[0] === "A" && o[4] === "#f2cfa9");
  out.gridMatrix = grid ? grid[4] : null;
  out.headMatrix = head ? head[5] : null;
}
{
  const r = renderScene(makeRec(), null, st({
    rig_mode: "stickman", puppet: { entity_type: "stickman_3d", pose_3d: "power_pose" },
  }));
  out.puppet3D = { et: r.actors[0].entityType, pose: r.actors[0].pose, stage: r.stage3D };
  const r2 = renderScene(makeRec(), null, st({
    rig_mode: "stickman", actors: [{ id: "q", rig_type: "stickman_3d", pose_3d: "hero_landing" }],
  }));
  out.rigType = { et: r2.actors[0].entityType, pose: r2.actors[0].pose };
}
console.log(JSON.stringify(out));
"""
    )
    res = _run_node_esm_json(script)
    # A-02: actor draw order follows camera depth and flips when orbiting 180 deg
    assert res["order0"] == ["back", "front"]
    assert res["order180"] == ["front", "back"]
    seq0 = res["seq0"]
    seq180 = res["seq180"]
    # couch desk (stage:4) + mics (5, 6) in front of the actor at 0 deg, behind it at 180 deg
    assert seq0.index("proxy:hero") < seq0.index("stage:4") < seq0.index("stage:5")
    assert seq180.index("stage:4") < seq180.index("proxy:hero")
    # polytope prop is depth-sorted in the same list (behind the backrest at 0, in front at 180)
    assert seq0.index("proxy:__polytope_4d_prop") < seq0.index("stage:1")
    assert seq180.index("proxy:__polytope_4d_prop") > seq180.index("stage:1")
    assert res["poly0"] is True and res["poly180"] is True
    # A-03: stage floor grid and actor share the exact same internal-camera transform
    assert res["gridMatrix"] is not None
    assert res["gridMatrix"] == res["headMatrix"]
    # A-10: puppet.entity_type without `actors`, and `rig_type` alias, both go 3D
    assert res["puppet3D"]["et"] == "stickman_3d"
    assert res["puppet3D"]["pose"] == "power_pose"
    assert res["rigType"] == {"et": "stickman_3d", "pose": "hero_landing"}


def test_a04_text_fx_balloon_obstacle_projected_under_css_camera() -> None:
    """A-04: under a CSS camera the text_fx obstacle is projected like behind_subject."""
    script = r"""
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";
import { projectPointInternalCamera } from "./renderer/engine/stage_camera.mjs";
const mk = () => new Proxy({
  globalAlpha: 1,
  measureText: (t) => ({ width: String(t).length * 24 }),
  createLinearGradient: () => ({ addColorStop() {} }),
  createRadialGradient: () => ({ addColorStop() {} }),
  createPattern: () => null,
}, {
  get(t, k) { return k in t ? t[k] : () => {}; },
  set(t, k, v) { t[k] = v; return true; },
});
const cam = { x: 0, y: -260, zoom: 1.6, rotateDeg: 0, isIdentity: false, dollyStrength: 0 };
const rect = { x: 300, y: 660, width: 480, height: 120 };
const r = renderScene(mk(), null, {
  width: 1080, height: 1920, fps: 30, timeMs: 500, localTimeMs: 500, durationMs: 3000,
  seed: 3, safeArea: { x: 60, y: 120, width: 960, height: 1600 }, camera: cam,
  balloonLayerEl: {},
  beat: { id: "b", props: {
    rig_mode: "stickman", text_fx: { id: "T01", text: "HELLO", rect },
    speech_balloons: [{ actor_id: "actor_0", text: "سلام دنیا این یک تست است" }],
  } },
});
const c = [[rect.x, rect.y], [rect.x + rect.width, rect.y + rect.height]]
  .map(([x, y]) => projectPointInternalCamera({ x, y }, cam, 0, 1080, 1920));
let overlap = 0;
for (const b of r.balloonPlacements) {
  const B = b.rect;
  const ox = Math.max(0, Math.min(c[1].x, B.x + B.width) - Math.max(c[0].x, B.x));
  const oy = Math.max(0, Math.min(c[1].y, B.y + B.height) - Math.max(c[0].y, B.y));
  overlap += ox * oy;
}
console.log(JSON.stringify({
  textRendered: r.textFx.rendered, balloons: r.balloonPlacements.length, overlap,
}));
"""
    res = _run_node_esm_json(script)
    assert res["textRendered"] is True
    assert res["balloons"] == 1
    assert res["overlap"] == 0


def test_a05_tactile_single_wall_clock_timeline() -> None:
    """A-05: hit-stop, overlay rings and foley share one wall-clock time base."""
    script = r"""
import {
  emitTactileFoleyMarkers, evaluateTactileHitStop, renderTactile4DOverlay,
  resolveTactileTimeline,
} from "./renderer/engine/tactile_4d.mjs";
const mock = { save() {}, restore() {}, beginPath() {}, arc() {}, stroke() {} };
const impacts = [
  { kind: "hit_stop", t_ms: 500, hold_ms: 100 },
  { kind: "hit_stop", t_ms: 1000, hold_ms: 80 },
  { kind: "shockwave_ring", t_ms: 1000, duration_ms: 300 },
];
const at1000 = evaluateTactileHitStop(1000, impacts);
const ringAt990 = renderTactile4DOverlay(mock, impacts, { localTimeMs: 990 });
const ringAt1000 = renderTactile4DOverlay(mock, impacts, { localTimeMs: 1000 });
const markers = emitTactileFoleyMarkers(impacts);
const overlap = [
  { kind: "hit_stop", t_ms: 500, hold_ms: 120 },
  { kind: "hit_stop", t_ms: 560, hold_ms: 80 },
];
const tl = resolveTactileTimeline(overlap).map((x) => [x.freezeStart, x.freezeEnd]);
const samples = [];
let monotonic = true;
let prev = -1;
for (let t = 0; t <= 1600; t += 5) {
  const e = evaluateTactileHitStop(t, impacts).effectiveTimeMs;
  if (e < prev) monotonic = false;
  prev = e;
}
for (const t of [600, 650, 699, 700, 800]) {
  samples.push(evaluateTactileHitStop(t, overlap).effectiveTimeMs);
}
const pulses = [
  { kind: "chromatic_impact_pulse", t_ms: 1000 },
  { kind: "chromatic_impact_pulse", t_ms: 1300 },
  { kind: "chromatic_impact_pulse", t_ms: 1600 },
  { kind: "hit_stop", t_ms: 900, hold_ms: 120 },
];
const pm = emitTactileFoleyMarkers(pulses)
  .filter((m) => m.kind === "chromatic_impact_pulse").map((m) => m.t_ms);
console.log(JSON.stringify({
  at1000, ringAt990, ringAt1000, markers, tl, samples, monotonic, pm,
}));
"""
    res = _run_node_esm_json(script)
    # Wall-clock 1000: the 2nd freeze starts exactly when the ring fires; subject is at 900
    assert res["at1000"]["frozen"] is True
    assert res["at1000"]["effectiveTimeMs"] == 900.0
    assert res["ringAt990"]["activeRings"] == 0
    assert res["ringAt1000"]["activeRings"] == 1
    assert [(m["kind"], m["t_ms"]) for m in res["markers"]] == [
        ("hit_stop", 500),
        ("hit_stop", 1000),
        ("shockwave_ring", 1000),
    ]
    # Overlapping freezes are serialized: 2nd starts at the end of the 1st
    assert res["tl"] == [[500, 620], [620, 700]]
    assert res["samples"] == [500.0, 500.0, 500.0, 500.0, 600.0]
    assert res["monotonic"] is True
    # WCAG >= 500 ms pulse spacing on the same wall-clock timeline
    pm = res["pm"]
    assert pm == [1000, 1600]
    assert all(b - a >= 500 for a, b in zip(pm, pm[1:], strict=False))


def test_a06_capsule_radius_interpolated_clamped_and_tie_clipped() -> None:
    """A-06: clipped capsule radius uses the clip parameter; tie is near-plane clipped."""
    script = (
        r"""
import {
  clipSegmentNearPlaneT, createCamera3D, projectCameraPoint3D, worldToCamera3D, Z_NEAR_PLANE,
} from "./renderer/engine/proj3d.mjs";
import {
  drawTaperedCapsule3D, evaluateStickman3DSkeleton, maxScreenRadius3D, renderStickman3D,
} from "./renderer/engine/stickman_3d.mjs";
"""
        + _REC_CTX_JS
        + r"""
const cam = createCamera3D({ width: 1080, height: 1920 });
const maxR = maxScreenRadius3D(cam);
const p0 = { x: 0, y: 0, z: -100 };
const p1 = { x: 0, y: 0, z: 200 };
const t0 = (Z_NEAR_PLANE + 100) / 300;
const c1 = makeRec();
drawTaperedCapsule3D(c1, p0, p1, 0.5, 4, cam, {});
const arcs1 = c1.ops.filter((o) => o[0] === "A").map((o) => o[3]);
const expectedA = (0.5 + 3.5 * t0) * (cam.focalLength / Z_NEAR_PLANE);
const c2 = makeRec();
drawTaperedCapsule3D(c2, p0, p1, 10, 40, cam, {});
const arcs2 = c2.ops.filter((o) => o[0] === "A").map((o) => o[3]);
// Tie: camera between pelvis and chest height, looking up => pelvis behind the near plane
const tieCam = createCamera3D({
  eye: { x: 0, y: 110, z: 40 }, target: { x: 0, y: 600, z: 0 }, width: 1080, height: 1920,
});
const c3 = makeRec();
renderStickman3D(c3, { actorCfg: {}, camera3D: tieCam, width: 1080, height: 1920 });
const tieBot = c3.ops.find((o) => o[0] === "L" && o[3] === "#f59e0b");
const tieW = c3.ops.filter((o) => o[0] === "S" && o[1] === "#f59e0b").map((o) => o[2]);
const skel = evaluateStickman3DSkeleton({}, { timeMs: 0 });
const cc = worldToCamera3D(skel.joints.chest, tieCam);
const cp = worldToCamera3D(skel.joints.pelvis, tieCam);
const hit = projectCameraPoint3D(clipSegmentNearPlaneT(cc, cp, tieCam.zNear).b, tieCam);
const unclipped = projectCameraPoint3D(cp, tieCam);
const u = skel.unitWorld;
const expectedBotY = hit.y - u * 0.18 * Math.min(hit.scale, maxR / u);
console.log(JSON.stringify({
  maxR, expectedA, arcs1, arcs2, tieW, pelvisZ: cp.z,
  tieBotY: tieBot ? tieBot[2] : null, expectedBotY, unclippedY: unclipped.y,
}));
"""
    )
    res = _run_node_esm_json(script)
    max_r = res["maxR"]
    assert res["expectedA"] < max_r
    # arc at the clipped end carries the interpolated radius (not the far endpoint's)
    assert any(abs(r - res["expectedA"]) < 0.5 for r in res["arcs1"]), res
    assert all(r <= max_r + 1e-6 for r in res["arcs2"])
    assert any(abs(r - max_r) < 1e-6 for r in res["arcs2"])
    assert res["tieW"], "tie must still be drawn when only the pelvis is clipped"
    assert all(w <= max_r * 0.3 + 1e-6 for w in res["tieW"])
    # tie ends ON the near-plane-clipped chest->pelvis segment (not the clamped pelvis)
    assert res["pelvisZ"] < 12
    assert abs(res["tieBotY"] - res["expectedBotY"]) < 0.01
    assert res["unclippedY"] - res["tieBotY"] > 200


def test_a07_polytope_behind_camera_invisible_and_bounds_clamped() -> None:
    """A-07: fully-behind => invisible zero-area; partly-behind => viewport-clamped."""
    script = r"""
import { createCamera3D, clipSegmentNearPlaneT } from "./renderer/engine/proj3d.mjs";
import { renderPolytope4D } from "./renderer/engine/proj4d.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
const mock = () => ({
  save() {}, restore() {}, beginPath() {}, closePath() {}, moveTo() {}, lineTo() {},
  arc() {}, ellipse() {}, quadraticCurveTo() {}, fill() {}, stroke() {},
  createRadialGradient() { return { addColorStop() {} }; },
});
const W = 1080;
const H = 1920;
const behind = createCamera3D({
  eye: { x: 0, y: 165, z: -300 }, target: { x: 0, y: 165, z: -900 }, width: W, height: H,
});
const partly = createCamera3D({
  eye: { x: 0, y: 165, z: 60 }, target: { x: 0, y: 165, z: -500 }, width: W, height: H,
});
const out = {};
for (const [name, cam] of [["behind", behind], ["partly", partly]]) {
  const r = renderPolytope4D(mock(), { preset: "tesseract_8cell", radius: 96 }, cam, {
    width: W, height: H, timeMs: 500,
  });
  const rig = createEntityRig({ entity_type: "polytope_4d", aura: "holo_glitch_rim" });
  rig.evaluateKeyframes(500, { camera3D: cam, width: W, height: H });
  const m = rig.renderCore(mock(), { camera3D: cam, timeMs: 500, width: W, height: H });
  out[name] = {
    visible: r.visible, rendered: r.rendered, bounds: r.bounds,
    headRadius: m.headRadius, footY: m.footY, auraBack: rig.renderAuraBack(mock()),
  };
}
const seg = clipSegmentNearPlaneT({ x: 0, y: 0, z: -88 }, { x: 0, y: 0, z: 112 }, 12);
out.seg = { t0: seg.t0, t1: seg.t1, z: seg.a.z };
console.log(JSON.stringify(out));
"""
    res = _run_node_esm_json(script)
    b = res["behind"]
    assert b["visible"] is False and b["rendered"] is False
    assert b["bounds"]["width"] == 0 and b["bounds"]["height"] == 0
    assert b["headRadius"] <= 24 and b["footY"] <= 1920
    assert b["auraBack"] is False
    p = res["partly"]
    assert p["visible"] is True
    pb = p["bounds"]
    assert pb["x"] >= 0 and pb["x"] + pb["width"] <= 1080
    assert pb["y"] >= 0 and pb["y"] + pb["height"] <= 1920
    assert p["headRadius"] <= 1080 * 0.25 + 1e-6
    assert p["footY"] <= 1920
    assert abs(res["seg"]["t0"] - 0.5) < 1e-9 and res["seg"]["t1"] == 1
    assert res["seg"]["z"] == 12


def test_a08_3d_subject_boxes_eye_lines_and_occlusion_from_rig() -> None:
    """A-08: 3D actors' subject boxes / eye-lines come from the camera-evaluated rig."""
    script = (
        r"""
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";
import { computeSubjectOcclusionRatio } from "./renderer/engine/placement_solver.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
import { createCamera3D } from "./renderer/engine/proj3d.mjs";
"""
        + _REC_CTX_JS
        + _E2E_STATE_JS
        + r"""
const r = renderScene(makeRec(), null, st({
  rig_mode: "stickman_3d", placement_mode: "behind_subject_depth", headline: "WORLD MODEL",
  actors: [{ id: "hero", world_x: 40 }],
}));
const cam = createCamera3D({
  eye: { x: 0, y: 165, z: 540 }, target: { x: 0, y: 125, z: 0 }, fovDeg: 46,
  width: 1080, height: 1920,
});
const rig = createEntityRig({ id: "hero", world_x: 40, entity_type: "stickman_3d" });
rig.evaluateKeyframes(500, { width: 1080, height: 1920, camera3D: cam });
const real = computeSubjectOcclusionRatio(r.placement.rect, [rig.computeBounds()]);
const gaze = {};
for (const orbit of [0, 180]) {
  const g = renderScene(makeRec(), null, st({
    rig_mode: "stickman_3d", camera_3d: { orbit_deg: orbit },
    actors: [{ id: "L", world_x: -120 }, { id: "R", world_x: 120 }],
  }));
  gaze[orbit] = Object.fromEntries(g.actors.map((a) => [a.id, a.targetGazeX]));
}
console.log(JSON.stringify({ claimed: r.placement.occlusionRatio, real, gaze }));
"""
    )
    res = _run_node_esm_json(script)
    assert abs(res["claimed"] - res["real"]) < 2e-3, res
    assert res["real"] >= 0.12
    g0 = res["gaze"]["0"]
    g180 = res["gaze"]["180"]
    # L is screen-left at 0 deg (looks right) and screen-right at 180 deg (looks left)
    assert g0["L"] > 0 > g0["R"]
    assert g180["L"] < 0 < g180["R"]


def test_a09_stickman_3d_honors_acting_lighting_emotion_facing_and_visemes() -> None:
    """A-09: 3D rig output reacts to isDarkBg, lighting, acting, emotion, facing, visemes."""
    script = (
        r"""
import { renderStickman3D } from "./renderer/engine/stickman_3d.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
"""
        + _REC_CTX_JS
        + r"""
const sig = (opts) => {
  const c = makeRec();
  renderStickman3D(c, { width: 1080, height: 1920, timeMs: 400, ...opts });
  return JSON.stringify(c.ops);
};
const base = sig({ actorCfg: {} });
const variants = {
  dark: sig({ actorCfg: {}, isDarkBg: true }),
  lighting: sig({ actorCfg: {}, lighting: { keyAngleDeg: -150 } }),
  acting: sig({
    actorCfg: {},
    acting: { lidScale: 0.6, leftBrowLiftPx: 14, rightBrowLiftPx: 2, targetGazeX: 0.8 },
  }),
  emotion: sig({ actorCfg: { emotion: "angry" } }),
  facing: sig({ actorCfg: { facing: "right" } }),
};
const changed = Object.fromEntries(Object.entries(variants).map(([k, v]) => [k, v !== base]));
const visemes = new Set();
for (const v of ["X", "A", "B", "C", "D", "E", "F", "G", "H"]) {
  visemes.add(sig({ actorCfg: {}, mouthPose: { viseme: v } }));
}
const facingYaw = renderStickman3D(null, { actorCfg: { facing: "right" } }).faceDot;
const rigSig = (params) => {
  const rig = createEntityRig({ entity_type: "stickman_3d" });
  rig.evaluateKeyframes(400, {});
  const c = makeRec();
  rig.renderCore(c, { timeMs: 400, ...params });
  return JSON.stringify(c.ops);
};
const rigForwarded = rigSig({}) !== rigSig({ acting: { lidScale: 0.5 }, emotion: "sad" });
console.log(JSON.stringify({ changed, visemeCount: visemes.size, facingYaw, rigForwarded }));
"""
    )
    res = _run_node_esm_json(script)
    for k, v in res["changed"].items():
        assert v is True, f"3D rig ignored `{k}`"
    assert res["visemeCount"] >= 8
    assert res["facingYaw"] < 0.95
    assert res["rigForwarded"] is True


def test_a11_planted_feet_stay_on_floor_and_face_rolls_with_camera() -> None:
    """A-11: walk/eureka feet stay on y=0; facial features rotate with camera roll."""
    script = (
        r"""
import { createCamera3D } from "./renderer/engine/proj3d.mjs";
import {
  evaluateStickman3DSkeleton, renderStickman3D,
} from "./renderer/engine/stickman_3d.mjs";
"""
        + _REC_CTX_JS
        + r"""
let walkPlanted = 0;
let eurekaFloor = 0;
for (let t = 0; t < 4000; t += 10) {
  const w = evaluateStickman3DSkeleton({ pose_3d: "walk_cycle_3d" }, { timeMs: t });
  walkPlanted = Math.max(walkPlanted, Math.min(w.joints.lFoot.y, w.joints.rFoot.y));
  if (Math.abs(Math.sin((t / 1000) * 3.4)) < 0.02) {
    const e = evaluateStickman3DSkeleton({ pose_3d: "eureka_jump" }, { timeMs: t });
    eurekaFloor = Math.max(eurekaFloor, e.joints.lFoot.y, e.joints.rFoot.y);
  }
}
const stand = evaluateStickman3DSkeleton({}, { timeMs: 500 });
const eyeAngle = (rollDeg) => {
  const cam = createCamera3D({
    eye: { x: 0, y: 155, z: 540 }, target: { x: 0, y: 115, z: 0 }, rollDeg,
    width: 1080, height: 1920,
  });
  const c = makeRec();
  renderStickman3D(c, { actorCfg: {}, camera3D: cam, timeMs: 500 });
  const eyes = c.ops.filter((o) => o[0] === "A" && o[4] === "#0f172a");
  const [a, b] = eyes;
  return (Math.atan2(b[2] - a[2], b[1] - a[1]) * 180) / Math.PI;
};
console.log(JSON.stringify({
  walkPlanted, eurekaFloor, standFeet: [stand.joints.lFoot.y, stand.joints.rFoot.y],
  roll0: eyeAngle(0), roll30: eyeAngle(30),
}));
"""
    )
    res = _run_node_esm_json(script)
    assert res["walkPlanted"] < 1e-6
    assert res["eurekaFloor"] < 1.0
    assert res["standFeet"] == [0, 0]
    assert abs(res["roll0"]) < 3.0
    assert 24.0 < abs(res["roll30"]) < 36.0


def test_a12_rgb_colors_initial_bounds_and_aura_color_fallback() -> None:
    """A-12: rgb()/rgba() shading, cfg.x in initial bounds, aura_color-only fallback."""
    script = (
        r"""
import { shadeHexCel } from "./renderer/engine/proj3d.mjs";
import { renderPolytope4D } from "./renderer/engine/proj4d.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
"""
        + _REC_CTX_JS
        + r"""
const pc = makeRec();
renderPolytope4D(pc, {
  preset: "tesseract_8cell", color_near: "rgb(255, 0, 0)", color_far: "rgba(0, 0, 255, 1)",
}, null, { timeMs: 300 });
const strokes = [...new Set(pc.ops.filter((o) => o[0] === "S").map((o) => o[1]))];
const out = {
  shadeRgb: shadeHexCel("rgb(200, 100, 50)", 0.5),
  shadeRgba: shadeHexCel("rgba(200, 100, 50, 0.4)", 1),
  shadeHex: shadeHexCel("#38bdf8", 1),
  polyStrokesGreenZero: strokes.every((s) => /^#[0-9a-f]{2}00[0-9a-f]{2}$/.test(s)),
  polyStrokeCount: strokes.length,
};
for (const et of ["stickman_3d", "polytope_4d"]) {
  const right = createEntityRig({ entity_type: et, x: 0.9 }).computeBounds();
  const mid = createEntityRig({ entity_type: et }).computeBounds();
  const rig = createEntityRig({ entity_type: et, aura_color: "#22d3ee" });
  rig.evaluateKeyframes(0, { width: 1080, height: 1920 });
  const c = makeRec();
  const drawn = rig.renderAuraBack(c);
  out[et] = {
    shift: right.x + right.width / 2 - (mid.x + mid.width / 2),
    auraDrawn: drawn, gradients: c.ops.filter((o) => o[0] === "RG").length,
  };
}
console.log(JSON.stringify(out));
"""
    )
    res = _run_node_esm_json(script)
    assert res["shadeRgb"] == "#643219"
    assert res["shadeRgba"] == "rgba(200, 100, 50, 0.4)"
    assert res["shadeHex"] == "#38bdf8"
    assert res["polyStrokesGreenZero"] is True and res["polyStrokeCount"] >= 2
    for et in ("stickman_3d", "polytope_4d"):
        assert res[et]["shift"] > 100, f"{et} initial bounds ignore cfg.x"
        assert res[et]["auraDrawn"] is True
        assert res[et]["gradients"] == 1
