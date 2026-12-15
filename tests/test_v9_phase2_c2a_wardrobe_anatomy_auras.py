"""Phase 2 (PR C2a) F2P + P2P Tests: Parametric Muscle/Wardrobe (84 Pieces + 8 Fabrics),
36 Modular Props (G18), 24 Hand States + 4 Chirality Rules (G15), 6 Two-Hand/Pair IK Gestures
(G16), 13x26 Composable Body Poses + spineCurve + f(t-45ms) Follow-Through, 20 Micro-Expressions
Preserving 9-Viseme Persian Lip-Sync (G17), 12 Behavior FSM Archetypes, 16 D4b Auras
(0 shadowBlur, <=2Hz), and 3 Drop-In Pack Manifests with SHA-256 Integrity Verification.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
SCENES_DIR = RENDERER_DIR / "scenes"
PACKS_DIR = RENDERER_DIR / "packs"


def _run_node_esm_json(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Node ESM produced empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_wardrobe_8_muscle_archetypes_84_pieces_8_fabrics_and_bicep_flex() -> None:
    w_url = (ENGINE_DIR / "wardrobe_system.mjs").as_uri()
    ca_url = (ENGINE_DIR / "char_anatomy.mjs").as_uri()
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    script = f"""
import {{
  BODY_ARCHETYPE_PRESETS,
  LEGACY_OUTFIT_TO_WARDROBE,
  MAX_FABRIC_CACHE_ENTRIES,
  SUPPORTED_BODY_ARCHETYPES,
  SUPPORTED_FABRIC_PATTERNS,
  WARDROBE_SLOTS,
  WARDROBE_TOTAL_PIECES,
  computeBicepFlexBulge,
  getFabricCacheStats,
  getFabricPattern,
  invalidateFabricCache,
  resolveBodyMorph,
  resolveWardrobeSpec,
  traceMuscleSegmentPath,
}} from {json.dumps(w_url)};
import {{ SUPPORTED_OUTFITS, renderStudioActor }} from {json.dumps(ca_url)};
import {{ evaluateActorKeyframes }} from {json.dumps(ck_url)};

// 1. Dynamic bicep flex monotonicity: curled elbow swells bicep more than straight arm
const flexStraight = computeBicepFlexBulge(0.0, 1.8);
const flexMid = computeBicepFlexBulge(1.2, 1.8);
const flexFull = computeBicepFlexBulge(2.6, 1.8);

// 2. Slider bounds clamping against NaN / extreme values
const clamped = resolveBodyMorph({{
  body_archetype: "bodybuilder_buff",
  body_sliders: {{ shoulderWidth: 99, waistTaper: -5, armBulk: "NaN", legBulk: 0.1 }},
}});

// 3. Render every body archetype + every single one of the 84 wardrobe pieces cleanly
let nanDetected = false;
let bezierCalls = 0;
let maxOverrun = -1e9;
const guard = (...xs) => {{
  for (const x of xs) if (typeof x === "number" && !Number.isFinite(x)) nanDetected = true;
}};
function makeCtx() {{
  return {{
    direction: "rtl",
    save() {{}}, restore() {{}}, translate(x, y) {{ guard(x, y); }},
    rotate(a) {{ guard(a); }}, scale(x, y) {{ guard(x, y); }}, clip() {{}},
    transform(a, b, c, d, e, f) {{ guard(a, b, c, d, e, f); }},
    beginPath() {{}}, closePath() {{}},
    moveTo(x, y) {{ guard(x, y); }}, lineTo(x, y) {{ guard(x, y); }},
    quadraticCurveTo(a, b, c, d) {{ guard(a, b, c, d); }},
    bezierCurveTo(a, b, c, d, e, f) {{ guard(a, b, c, d, e, f); bezierCalls += 1; }},
    stroke() {{}}, fill() {{}},
    arc(x, y, r, s, e) {{ guard(x, y, r, s, e); }},
    ellipse(x, y, rx, ry, rot, s, e) {{ guard(x, y, rx, ry, rot, s, e); }},
    roundRect(x, y, w, h, r) {{ guard(x, y, w, h, r); }},
    rect(x, y, w, h) {{ guard(x, y, w, h); }},
    fillRect(x, y, w, h) {{ guard(x, y, w, h); }},
    strokeRect(x, y, w, h) {{ guard(x, y, w, h); }},
    fillText() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    createPattern() {{ return "mock-pattern"; }},
  }};
}}

const ctx = makeCtx();
const floorY = 640;
const calmAct = {{ lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 }};
const ep = evaluateActorKeyframes(
  {{ pose: "stamp_slam" }},
  {{ localTimeMs: 400, bundleClockMs: 400, durationMs: 2000 }},
);
for (const arch of SUPPORTED_BODY_ARCHETYPES) {{
  const m = renderStudioActor(ctx, {{
    actorCfg: {{ body_archetype: arch, outfit: "suit_tie", fabric: "cable_knit" }},
    evalPose: ep, width: 540, height: 960, floorY, scale: 0.5,
    mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
    bundleClockMs: 400, seed: 7,
  }});
  maxOverrun = Math.max(maxOverrun, m.footY - floorY);
}}

// Exercise all 84 pieces across all 7 slots
let piecesRendered = 0;
for (const [slotName, pieces] of Object.entries(WARDROBE_SLOTS)) {{
  for (const piece of pieces) {{
    const wCfg = {{ [slotName]: piece }};
    renderStudioActor(ctx, {{
      actorCfg: {{ body_archetype: "athletic_toned", wardrobe: wCfg }},
      evalPose: ep, width: 540, height: 960, floorY, scale: 0.5,
      mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
      bundleClockMs: 400, seed: 9,
    }});
    piecesRendered += 1;
  }}
}}

// 4. Verify all 8 legacy outfits map cleanly via LEGACY_OUTFIT_TO_WARDROBE
const legacyMapped = SUPPORTED_OUTFITS.every((o) => {{
  const s = resolveWardrobeSpec({{ outfit: o }});
  return Object.hasOwn(LEGACY_OUTFIT_TO_WARDROBE, o) && s.legacyOutfit === o;
}});

// 5. Verify fabric pattern API + cache stats + outer-cap anticlockwise winding (no bowtie!)
const arcWindingFlags = [];
traceMuscleSegmentPath(
  {{
    beginPath() {{}}, moveTo() {{}}, bezierCurveTo() {{}}, closePath() {{}},
    arc(_x, _y, _r, _s, _e, ccw) {{ arcWindingFlags.push(Boolean(ccw)); }},
  }},
  {{ x: 0, y: 0 }}, {{ x: 60, y: 0 }}, 14, 10, 0.45, 1,
);
invalidateFabricCache();
const patFallback = getFabricPattern(ctx, "cable_knit", "#1e3a5f", "#f59e0b");
const stats = getFabricCacheStats();

console.log(JSON.stringify({{
  archetypeCount: SUPPORTED_BODY_ARCHETYPES.length,
  presetCount: Object.keys(BODY_ARCHETYPE_PRESETS).length,
  slotCounts: Object.fromEntries(
    Object.entries(WARDROBE_SLOTS).map(([k, v]) => [k, v.length]),
  ),
  totalPieces: WARDROBE_TOTAL_PIECES,
  piecesRendered,
  fabricCount: SUPPORTED_FABRIC_PATTERNS.length,
  flexStraight,
  flexMid,
  flexFull,
  clamped,
  bezierCalls,
  nanDetected,
  maxOverrun,
  legacyMapped,
  patFallbackValid: Boolean(patFallback),
  maxCacheCap: MAX_FABRIC_CACHE_ENTRIES,
  statsEntries: stats.entries,
  arcWindingFlags,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["arcWindingFlags"] == [True, True], (
        "End-cap arcs must wind anticlockwise around outer tips"
    )
    assert res["archetypeCount"] == 8
    assert res["presetCount"] == 8
    assert res["slotCounts"] == {
        "top_base": 12,
        "outerwear": 12,
        "neckwear": 9,
        "bottoms": 8,
        "footwear": 7,
        "headwear_and_hair": 24,
        "accessories": 12,
    }
    assert res["totalPieces"] == 84
    assert res["piecesRendered"] == 84
    assert res["fabricCount"] == 8
    assert res["flexStraight"] < res["flexMid"] < res["flexFull"]
    assert res["clamped"]["shoulderWidth"] == 1.58
    assert res["clamped"]["waistTaper"] == 0.55
    assert res["clamped"]["armBulk"] == 2.05  # NaN falls back to bodybuilder_buff default
    assert res["clamped"]["legBulk"] == 0.7
    assert res["bezierCalls"] > 100
    assert res["nanDetected"] is False
    assert res["maxOverrun"] <= 0.5
    assert res["legacyMapped"] is True
    assert res["patFallbackValid"] is True
    assert res["maxCacheCap"] == 64


def test_36_modular_props_g18_money_bag_trophy_and_bidi() -> None:
    p_url = (ENGINE_DIR / "char_props.mjs").as_uri()
    script = f"""
import {{ SUPPORTED_PROPS, UPRIGHT_PROPS, drawModularProp }} from {json.dumps(p_url)};

const perPropOps = {{}};
const labelDirs = {{}};
for (const prop of SUPPORTED_PROPS) {{
  let ops = 0;
  let rotated = false;
  const ctx = {{
    direction: "rtl",
    save() {{}}, restore() {{}}, translate() {{}},
    rotate() {{ rotated = true; }},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    stroke() {{ ops += 1; }}, fill() {{ ops += 1; }},
    arc() {{ ops += 1; }}, ellipse() {{ ops += 1; }},
    roundRect() {{ ops += 1; }}, rect() {{ ops += 1; }},
    fillRect() {{ ops += 1; }}, strokeRect() {{ ops += 1; }},
    fillText() {{ labelDirs[prop] = ctx.direction; ops += 1; }},
  }};
  const lbl = prop === "protest_sign" ? "توقف" : "KPI";
  const drawn = drawModularProp(ctx, 120, 200, 0.85, prop, lbl, 48, "#18181b", 2.5, {{
    timeMs: 600,
  }});
  perPropOps[prop] = {{ drawn, ops, rotated }};
}}
const mockNoop = {{ save() {{}}, restore() {{}} }};
const unknownDrawn = drawModularProp(mockNoop, 0, 0, 0, "nonexistent_prop", "", 48, "#000", 2);

console.log(JSON.stringify({{
  count: SUPPORTED_PROPS.length,
  moneyBag: perPropOps.money_bag,
  trophy: perPropOps.trophy,
  podcastMic: perPropOps.podcast_mic,
  rocket: perPropOps.rocket,
  scales: perPropOps.scales_of_justice,
  allDrawnWithOps: Object.values(perPropOps).every((v) => v.drawn && v.ops >= 3),
  uprightRespected:
    !perPropOps.money_bag.rotated && !perPropOps.trophy.rotated && perPropOps.sword.rotated,
  persianDir: labelDirs.protest_sign,
  latinDir: labelDirs.podcast_mic,
  unknownDrawn,
  uprightCount: UPRIGHT_PROPS.size,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["count"] == 36
    assert res["moneyBag"]["drawn"] is True and res["moneyBag"]["ops"] >= 6
    assert res["trophy"]["drawn"] is True and res["trophy"]["ops"] >= 8
    assert res["podcastMic"]["drawn"] is True
    assert res["rocket"]["drawn"] is True
    assert res["scales"]["drawn"] is True
    assert res["allDrawnWithOps"] is True
    assert res["uprightRespected"] is True
    assert res["persianDir"] == "rtl"
    assert res["latinDir"] == "ltr"
    assert res["unknownDrawn"] is False


def test_24_hands_4_chirality_rules_6_two_hand_ik_gestures_and_20_faces_lipsync() -> None:
    ca_url = (ENGINE_DIR / "char_anatomy.mjs").as_uri()
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    script = f"""
import {{
  HAND_CHIRALITY_RULES,
  SUPPORTED_FACIAL_EXPRESSIONS,
  SUPPORTED_HAND_POSES,
  SUPPORTED_IK_GESTURES,
  renderStudioActor,
  resolveHandFlipSign,
  solveTwoHandGestureIK,
}} from {json.dumps(ca_url)};
import {{ evaluateActorKeyframes }} from {json.dumps(ck_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

// 1. 4 Anti-Flip Chirality Rules covering all 24 hands
const ruleSet = Array.from(new Set(Object.values(HAND_CHIRALITY_RULES))).sort();
const all24HaveRule = SUPPORTED_HAND_POSES.every((h) => Object.hasOwn(HAND_CHIRALITY_RULES, h));
const nearVertA = resolveHandFlipSign("point_index", Math.acos(-0.14), 1, 1);
const nearVertB = resolveHandFlipSign("point_index", Math.acos(-0.16), 1, 1);

// 2. 6 Two-Hand / Pair IK Gestures preserve exact bone lengths via solveTwoBoneIK
const upperLen = 36;
const foreLen = 33;
let maxBoneErr = 0;
const ikGesturesChecked = [];
for (const g of SUPPORTED_IK_GESTURES) {{
  const solved = solveTwoHandGestureIK(g, {{
    chest: {{ x: 250, y: 400 }},
    headCenter: {{ x: 250, y: 340 }},
    headR: 48,
    shL: {{ x: 228, y: 408 }},
    shR: {{ x: 272, y: 408 }},
    upperArmLen: upperLen,
    foreArmLen: foreLen,
    dirSign: 1,
    timeMs: 350,
    partnerAnchor: {{ x: 360, y: 460 }},
  }});
  for (const arm of [solved.armL, solved.armR]) {{
    if (!arm) continue;
    const d1 = Math.hypot(arm.elbow.x - arm.sh.x, arm.elbow.y - arm.sh.y);
    const d2 = Math.hypot(arm.wrist.x - arm.elbow.x, arm.wrist.y - arm.elbow.y);
    maxBoneErr = Math.max(maxBoneErr, Math.abs(d1 - upperLen), Math.abs(d2 - foreLen));
  }}
  ikGesturesChecked.push(solved.gesture);
}}

// 3. All 24 hands + all 20 facial micro-expressions preserve 9-viseme Persian lip-sync
function makeInspectCtx() {{
  const c = {{
    direction: "rtl",
    fillStyle: "", strokeStyle: "",
    ellipseCount: 0, whiteTeethRects: 0,
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}},
    clip() {{}}, transform() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    quadraticCurveTo() {{}}, bezierCurveTo() {{}},
    stroke() {{}}, fill() {{}},
    arc() {{}},
    ellipse() {{ c.ellipseCount += 1; }},
    roundRect() {{}}, rect() {{}},
    fillRect() {{
      if (String(c.fillStyle).toLowerCase() === "#ffffff") c.whiteTeethRects += 1;
    }},
    strokeRect() {{}}, fillText() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  }};
  return c;
}}

const calmAct = {{ lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 }};
const baseT = {{ localTimeMs: 400, bundleClockMs: 400, durationMs: 2000 }};
let all20PreserveRound = true;
let all20PreserveTeeth = true;
for (const expr of SUPPORTED_FACIAL_EXPRESSIONS) {{
  const ep = evaluateActorKeyframes({{ pose: "idle_confident", emotion: expr }}, baseT);
  const ctxClosed = makeInspectCtx();
  const ctxRound = makeInspectCtx();
  const ctxTeeth = makeInspectCtx();
  const common = {{
    actorCfg: {{ character_style: "studio_cel", outfit: "suit_tie", emotion: expr }},
    evalPose: ep, width: 540, height: 960, floorY: 640, scale: 0.5,
    acting: calmAct, bundleClockMs: 400, seed: 1,
  }};
  renderStudioActor(ctxClosed, {{
    ...common, mouthPose: {{ viseme: "X", jawOpen: 0, width: 0.6, round: 0, teeth: 0 }},
  }});
  renderStudioActor(ctxRound, {{
    ...common, mouthPose: {{ viseme: "F", jawOpen: 0.55, width: 0.5, round: 0.9, teeth: 0 }},
  }});
  renderStudioActor(ctxTeeth, {{
    ...common, mouthPose: {{ viseme: "B", jawOpen: 0.52, width: 0.72, round: 0.1, teeth: 0.8 }},
  }});
  if (ctxRound.ellipseCount <= ctxClosed.ellipseCount) all20PreserveRound = false;
  if (ctxTeeth.whiteTeethRects < 1) all20PreserveTeeth = false;
}}

// Render all 24 hands cleanly
for (const h of SUPPORTED_HAND_POSES) {{
  const ep = evaluateActorKeyframes(
    {{ pose: "explain_open", l_hand: h, r_hand: h }},
    {{ localTimeMs: 200, bundleClockMs: 200, durationMs: 1000 }},
  );
  renderStudioActor(makeInspectCtx(), {{
    actorCfg: {{ character_style: "studio_cel", outfit: "tshirt" }},
    evalPose: ep, width: 540, height: 960, floorY: 640, scale: 0.5,
    mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
    bundleClockMs: 200, seed: 3,
  }});
}}

// Pair IK handoff through blueprint_puppet.mjs
const bpRes = renderScene(makeInspectCtx(), null, {{
  width: 540, height: 960, fps: 30, localTimeMs: 500, timeMs: 500, durationMs: 2000,
  beat: {{
    id: "b_ik_pair",
    props: {{
      rig_mode: "stickman",
      actors: [
        {{ id: "ceo", x: 0.32, facing: "right", ik_gesture: "handshake_pair", partner_id: "cfo" }},
        {{ id: "cfo", x: 0.68, facing: "left", ik_gesture: "handshake_pair", partner_id: "ceo" }},
      ],
    }},
  }},
}});

console.log(JSON.stringify({{
  handsCount: SUPPORTED_HAND_POSES.length,
  ruleSet,
  all24HaveRule,
  hysteresisStable: nearVertA.flipY === nearVertB.flipY,
  ikCount: SUPPORTED_IK_GESTURES.length,
  ikGesturesChecked,
  maxBoneErr,
  facesCount: SUPPORTED_FACIAL_EXPRESSIONS.length,
  all20PreserveRound,
  all20PreserveTeeth,
  bpIkApplied: bpRes.actors.map((a) => a.ikGesture),
}}));
"""
    res = _run_node_esm_json(script)
    assert res["handsCount"] == 24
    assert res["ruleSet"] == ["anatomical_up", "chirality_inward", "gravity_down", "gravity_up"]
    assert res["all24HaveRule"] is True
    assert res["hysteresisStable"] is True
    assert res["ikCount"] == 6
    assert res["maxBoneErr"] < 1e-6
    assert res["facesCount"] == 20
    assert res["all20PreserveRound"] is True
    assert res["all20PreserveTeeth"] is True
    assert res["bpIkApplied"] == ["handshake_pair", "handshake_pair"]


def test_composable_13x26_poses_follow_through_seek_parity_and_12_behaviors() -> None:
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    bf_url = (ENGINE_DIR / "behavior_fsm.mjs").as_uri()
    script = f"""
import {{
  FOLLOW_THROUGH_DELAY_MS,
  SUPPORTED_LOWER_STANCES,
  SUPPORTED_UPPER_POSES,
  composeBodyPose,
  evaluateActorKeyframes,
}} from {json.dumps(ck_url)};
import {{
  BEHAVIOR_ARCHETYPE_PROFILES,
  SUPPORTED_BEHAVIOR_ARCHETYPES,
  evaluateBehaviorState,
}} from {json.dumps(bf_url)};

// 1. All 13 x 26 = 338 combinations produce finite valid poses
let validCombos = 0;
for (const low of SUPPORTED_LOWER_STANCES) {{
  for (const up of SUPPORTED_UPPER_POSES) {{
    const p = composeBodyPose(low, up, 450);
    if (
      Number.isFinite(p.lean) &&
      Number.isFinite(p.bob) &&
      Number.isFinite(p.spineCurve) &&
      p.lArm.length === 3 &&
      p.rArm.length === 3 &&
      p.lLeg.length === 2 &&
      p.rLeg.length === 2
    ) {{
      validCombos += 1;
    }}
  }}
}}

// 2. Stateless f(t - 45ms) secondary follow-through & 100% Seek Parity
const walkingActor = {{
  lower_stance: "walk",
  upper_pose: "megaphone_shout",
  behavior: "hyped_youtuber",
  path: {{ from_x: 0.18, to_x: 0.82, start_ms: 0, end_ms: 2000 }},
}};
const t700 = {{ localTimeMs: 700, bundleClockMs: 700, durationMs: 2000, seed: 19 }};
const t1850 = {{ localTimeMs: 1850, bundleClockMs: 1850, durationMs: 2000, seed: 19 }};
const sA1 = evaluateActorKeyframes(walkingActor, t700);
const sJump = evaluateActorKeyframes(walkingActor, t1850);
const sA2 = evaluateActorKeyframes(walkingActor, t700);

// 3. All 12 behavior archetypes + listener +160ms reaction delay
const breathHzRange = SUPPORTED_BEHAVIOR_ARCHETYPES.map(
  (b) => BEHAVIOR_ARCHETYPE_PROFILES[b].breathHz,
);
const beforeReaction = evaluateBehaviorState("attentive_listener", {{
  bundleClockMs: 1050, seed: 5, isSpeaking: false, speakerChangeMs: 1000,
}});
const duringReaction = evaluateBehaviorState("attentive_listener", {{
  bundleClockMs: 1220, seed: 5, isSpeaking: false, speakerChangeMs: 1000,
}});
const whileSpeaking = evaluateBehaviorState("attentive_listener", {{
  bundleClockMs: 1220, seed: 5, isSpeaking: true, speakerChangeMs: 1000,
}});
const bSeekA = evaluateBehaviorState("panicked_trader", {{ bundleClockMs: 1333, seed: 77 }});
evaluateBehaviorState("panicked_trader", {{ bundleClockMs: 9999, seed: 77 }});
const bSeekB = evaluateBehaviorState("panicked_trader", {{ bundleClockMs: 1333, seed: 77 }});

console.log(JSON.stringify({{
  lowerCount: SUPPORTED_LOWER_STANCES.length,
  upperCount: SUPPORTED_UPPER_POSES.length,
  validCombos,
  delayMs: FOLLOW_THROUGH_DELAY_MS,
  walkingSwayNonZero: Math.abs(sA1.secondaryFollowThrough.swayRad) > 0.01,
  walkingVelocityPos: sA1.secondaryFollowThrough.velocityX > 0.1,
  seekParityExact:
    JSON.stringify(sA1) === JSON.stringify(sA2) &&
    JSON.stringify(sA1) !== JSON.stringify(sJump),
  behaviorCount: SUPPORTED_BEHAVIOR_ARCHETYPES.length,
  minBreathHz: Math.min(...breathHzRange),
  maxBreathHz: Math.max(...breathHzRange),
  beforeReaction: beforeReaction.listenerReactionActive,
  duringReaction: duringReaction.listenerReactionActive,
  whileSpeaking: whileSpeaking.listenerReactionActive,
  reactionDelayMs: duringReaction.reactionDelayMs,
  behaviorSeekExact: JSON.stringify(bSeekA) === JSON.stringify(bSeekB),
}}));
"""
    res = _run_node_esm_json(script)
    assert res["lowerCount"] == 13
    assert res["upperCount"] == 26
    assert res["validCombos"] == 338
    assert res["delayMs"] == 45
    assert res["walkingSwayNonZero"] is True
    assert res["walkingVelocityPos"] is True
    assert res["seekParityExact"] is True
    assert res["behaviorCount"] == 12
    assert 0.22 <= res["minBreathHz"] <= res["maxBreathHz"] <= 0.65
    assert res["beforeReaction"] is False
    assert res["duringReaction"] is True
    assert res["whileSpeaking"] is False
    assert res["reactionDelayMs"] == 160
    assert res["behaviorSeekExact"] is True


def test_16_d4b_auras_zero_shadowblur_wcag_2hz_cast_shadow_and_entity_registry() -> None:
    au_url = (ENGINE_DIR / "char_auras.mjs").as_uri()
    ca_url = (ENGINE_DIR / "char_anatomy.mjs").as_uri()
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    er_url = (ENGINE_DIR / "entity_registry.mjs").as_uri()
    lr_url = (ENGINE_DIR / "lighting_rig.mjs").as_uri()
    script = f"""
import {{
  AURA_SPECS,
  SUPPORTED_AURA_ARCHETYPES,
  WCAG_MAX_FLASH_HZ,
  renderContactAndCastShadow,
}} from {json.dumps(au_url)};
import {{ renderStudioActor }} from {json.dumps(ca_url)};
import {{ evaluateActorKeyframes }} from {json.dumps(ck_url)};
import {{ STANDARD_ENTITY_ANCHORS, createEntityRig }} from {json.dumps(er_url)};
import {{ evaluateLightingRig }} from {json.dumps(lr_url)};

let shadowBlurViolations = 0;
let castTransforms = 0;
function makeZeroBlurCtx() {{
  let _blur = 0;
  return {{
    direction: "rtl",
    get shadowBlur() {{ return _blur; }},
    set shadowBlur(v) {{ _blur = Number(v || 0); if (_blur > 0) shadowBlurViolations += 1; }},
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    transform() {{ castTransforms += 1; }},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    quadraticCurveTo() {{}}, bezierCurveTo() {{}},
    stroke() {{ if (_blur > 0) shadowBlurViolations += 1; }},
    fill() {{ if (_blur > 0) shadowBlurViolations += 1; }},
    arc() {{}}, ellipse() {{}}, roundRect() {{}}, rect() {{}},
    fillRect() {{}}, strokeRect() {{}}, fillText() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  }};
}}

const lighting = evaluateLightingRig({{ preset: "sunset" }}, 500, 2000);
const ctx = makeZeroBlurCtx();
const calmAct = {{ lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 }};
const ep = evaluateActorKeyframes(
  {{ pose: "point_up_eureka" }},
  {{ localTimeMs: 600, bundleClockMs: 600, durationMs: 2000 }},
);

// Test ALL 16 D4b auras across studio_cel AND kinetic_silhouette (zero shadowBlur!)
for (const auraId of SUPPORTED_AURA_ARCHETYPES) {{
  for (const style of ["studio_cel", "kinetic_silhouette"]) {{
    if (style === "kinetic_silhouette" && auraId === "none") continue;
    renderStudioActor(ctx, {{
      actorCfg: {{ character_style: style, outfit: "suit_tie", aura: auraId }},
      evalPose: {{ ...ep, aura: auraId }},
      width: 540, height: 960, floorY: 640, scale: 0.5,
      mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
      bundleClockMs: 600, seed: 42, isDarkBg: true, lighting,
    }});
  }}
}}

// Split depth pass test for cyber_ring_25d via EntityRigInterface
const rig = createEntityRig({{
  id: "hero", entity_type: "stickman_2d", aura: "cyber_ring_25d", body_archetype: "muscular_hero",
}});
rig.evaluateKeyframes(500, {{
  width: 540, height: 960, floorY: 640, durationMs: 2000, bundleClockMs: 500,
}});
const backOk = rig.renderAuraBack(ctx);
rig.renderCore(ctx, {{
  width: 540, height: 960, floorY: 640, scale: 0.5, bundleClockMs: 500, lighting,
}});
const frontOk = rig.renderAuraFront(ctx);
const all10AnchorsFinite = STANDARD_ENTITY_ANCHORS.every((name) => {{
  const pt = rig.getAnchor(name);
  return Number.isFinite(pt.x) && Number.isFinite(pt.y);
}});

// Direct check on AO jump reaction + cast shadow transform
const beforeT = castTransforms;
renderContactAndCastShadow(
  ctx,
  {{ cx: 270, floorY: 640, headR: 48, jumpHeightPx: 80 }},
  lighting,
  {{ isDarkBg: false }},
);
const castShadowApplied = castTransforms > beforeT;

const maxFlashHz = Math.max(...SUPPORTED_AURA_ARCHETYPES.map((id) => AURA_SPECS[id].max_flash_hz));
const allZeroBlurMeta = SUPPORTED_AURA_ARCHETYPES.every(
  (id) =>
    AURA_SPECS[id].uses_shadow_blur === false &&
    AURA_SPECS[id].uses_offscreen_stamping === false,
);

// Adversarial untrusted aura string normalizes strictly to "none"
const evilEp = evaluateActorKeyframes(
  {{ pose: "idle_confident", aura: "javascript:alert(1)" }},
  {{ localTimeMs: 200, bundleClockMs: 200, durationMs: 1000 }},
);

console.log(JSON.stringify({{
  auraCount: SUPPORTED_AURA_ARCHETYPES.length,
  wcagLimit: WCAG_MAX_FLASH_HZ,
  maxFlashHz,
  allZeroBlurMeta,
  shadowBlurViolations,
  backOk,
  frontOk,
  all10AnchorsFinite,
  castShadowApplied,
  evilAuraNormalized: evilEp.aura,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["evilAuraNormalized"] == "none"
    assert res["auraCount"] == 16
    assert res["wcagLimit"] == 2.0
    assert res["maxFlashHz"] <= 2.0
    assert res["allZeroBlurMeta"] is True
    assert res["shadowBlurViolations"] == 0
    assert res["backOk"] is True
    assert res["frontOk"] is True
    assert res["all10AnchorsFinite"] is True
    assert res["castShadowApplied"] is True


def test_3_dropin_pack_manifests_sha256_integrity_and_static_security() -> None:
    # 1. Verify all 3 Drop-In Pack Manifests match exact on-disk SHA-256 and zero-blur policy
    manifests = {
        "wardrobe": PACKS_DIR / "wardrobe" / "manifest.json",
        "auras": PACKS_DIR / "auras" / "manifest.json",
        "behaviors": PACKS_DIR / "behaviors" / "manifest.json",
    }
    for kind, path in manifests.items():
        assert path.exists(), f"Missing Drop-In manifest: {path}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["schema_version"] == "1.0"
        assert data["pack_kind"] == kind
        src = REPO_ROOT / data["source_module"]
        assert src.exists()
        actual_sha = hashlib.sha256(src.read_bytes()).hexdigest()
        assert data["source_sha256"] == actual_sha, f"SHA-256 mismatch in {path}"
        assert data["policy"]["uses_shadow_blur"] is False
        assert data["policy"]["zero_math_random"] is True

        if kind == "wardrobe":
            props_src = REPO_ROOT / data["props_module"]
            assert data["props_sha256"] == hashlib.sha256(props_src.read_bytes()).hexdigest()
            assert len(data["body_archetypes"]) == 8
            assert data["total_pieces"] == 84
            assert len(data["fabric_patterns"]) == 8
            assert len(data["props"]) == 36
            assert all(x["uses_shadow_blur"] is False for x in data["body_archetypes"])
            assert all(x["uses_shadow_blur"] is False for x in data["props"])
        elif kind == "auras":
            assert len(data["auras"]) == 16
            assert data["policy"]["uses_offscreen_stamping"] is False
            assert data["policy"]["wcag_max_flash_hz"] <= 2.0
            for item in data["auras"]:
                assert item["uses_shadow_blur"] is False
                assert item["uses_offscreen_stamping"] is False
                assert item["max_flash_hz"] <= 2.0
                assert "cpu_cost_ms" in item and "cognitive_weight" in item
        elif kind == "behaviors":
            assert len(data["behaviors"]) == 12
            for item in data["behaviors"]:
                assert item["uses_shadow_blur"] is False
                assert 0.22 <= item["breath_hz"] <= 0.65
                assert "cpu_cost_ms" in item and "cognitive_weight" in item

    # 2. Static security & forbidden-API sweep across all Phase 2a modules + node --check
    new_modules = [
        ENGINE_DIR / "wardrobe_system.mjs",
        ENGINE_DIR / "char_props.mjs",
        ENGINE_DIR / "behavior_fsm.mjs",
        ENGINE_DIR / "char_auras.mjs",
    ]
    all_touched = [
        *new_modules,
        ENGINE_DIR / "char_keyframes.mjs",
        ENGINE_DIR / "char_anatomy.mjs",
        ENGINE_DIR / "entity_registry.mjs",
        SCENES_DIR / "blueprint_puppet.mjs",
    ]
    forbidden_always = (
        "Math.random",
        "innerHTML",
        "outerHTML",
        "eval(",
        "new Function",
        "backdropFilter",
        "feGaussianBlur",
    )
    node_bin = shutil.which("node")
    assert node_bin
    for mod in all_touched:
        txt = mod.read_text(encoding="utf-8")
        for tok in forbidden_always:
            assert tok not in txt, f"Forbidden token {tok!r} found in {mod.name}"
        proc = subprocess.run(  # noqa: S603
            [node_bin, "--check", str(mod)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"node --check failed on {mod.name}: {proc.stderr}"
    for mod in new_modules:
        txt = mod.read_text(encoding="utf-8")
        assert "shadowBlur" not in txt, f"shadowBlur must NEVER appear in {mod.name}"
