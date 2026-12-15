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
            assert all("headScale" in x["sliders"] for x in data["body_archetypes"])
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

    stage_html = (REPO_ROOT / "renderer" / "templates" / "stage.html").read_text(encoding="utf-8")
    assert "invalidateFabricCache" in stage_html


def test_pr_c2a_full_review_hardening_f2p() -> None:
    """F2P regressions for every proven PR #62 audit finding (C1..C4, H1..H7, M1..M6, L1..L2)."""
    script = """
import {
  evaluateActorKeyframes,
  SUPPORTED_LOWER_STANCES,
} from "./renderer/engine/char_keyframes.mjs";
import {
  solveTwoHandGestureIK,
  renderStudioActor,
  resolveHandFlipSign,
} from "./renderer/engine/char_anatomy.mjs";
import {
  renderActorAuraBack,
  renderActorRimLight,
  renderContactAndCastShadow,
} from "./renderer/engine/char_auras.mjs";
import {
  SUPPORTED_BODY_ARCHETYPES,
  SUPPORTED_FABRIC_PATTERNS,
  MAX_FABRIC_CACHE_ENTRIES,
  resolveWardrobeSpec,
  drawModularHeadwearAndAccessories,
  drawModularFootwear,
  drawModularTorsoWardrobe,
  getFabricPattern,
  getFabricCacheStats,
  invalidateFabricCache,
} from "./renderer/engine/wardrobe_system.mjs";
import { drawModularProp, UPRIGHT_PROPS } from "./renderer/engine/char_props.mjs";
import { evaluateBehaviorState } from "./renderer/engine/behavior_fsm.mjs";
import { createEntityRig } from "./renderer/engine/entity_registry.mjs";
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";

function makeRecorderCtx(id = "c1") {
  const ops = [];
  let state = {
    tx: 0, ty: 0, rot: 0, sx: 1, sy: 1,
    fillStyle: "", strokeStyle: "", lineWidth: 1,
  };
  const stack = [];
  const grads = [];
  const mkGrad = () => {
    const stops = [];
    grads.push(stops);
    return { stops, addColorStop(p, c) { stops.push([p, c]); } };
  };
  return {
    __id: id,
    get fillStyle() { return state.fillStyle; },
    set fillStyle(v) { state.fillStyle = v; },
    get strokeStyle() { return state.strokeStyle; },
    set strokeStyle(v) { state.strokeStyle = v; },
    get lineWidth() { return state.lineWidth; },
    set lineWidth(v) { state.lineWidth = v; },
    globalAlpha: 1, lineCap: "round", lineJoin: "round",
    shadowBlur: 0, shadowColor: "transparent",
    font: "12px sans-serif", textAlign: "center",
    textBaseline: "middle", direction: "inherit",
    save() { stack.push({ ...state }); ops.push(["save"]); },
    restore() { if (stack.length) state = stack.pop(); ops.push(["restore"]); },
    translate(x, y) { state.tx += x; state.ty += y; ops.push(["translate", x, y]); },
    rotate(r) { state.rot += r; ops.push(["rotate", r]); },
    scale(x, y) { state.sx *= x; state.sy *= y; ops.push(["scale", x, y]); },
    transform(...a) { ops.push(["transform", ...a]); },
    beginPath() { ops.push(["beginPath"]); },
    closePath() { ops.push(["closePath"]); },
    moveTo(x, y) { ops.push(["moveTo", x, y]); },
    lineTo(x, y) { ops.push(["lineTo", x, y]); },
    quadraticCurveTo(...a) { ops.push(["quad", ...a]); },
    bezierCurveTo(...a) { ops.push(["bezier", ...a]); },
    arc(...a) { ops.push(["arc", ...a]); },
    ellipse(...a) { ops.push(["ellipse", ...a]); },
    rect(...a) { ops.push(["rect", ...a]); },
    roundRect(...a) { ops.push(["roundRect", ...a]); },
    fillRect(...a) { ops.push(["fillRect", ...a, state.fillStyle]); },
    strokeRect(...a) { ops.push(["strokeRect", ...a, state.strokeStyle]); },
    clip() { ops.push(["clip"]); },
    fill() { ops.push(["fill", state.fillStyle, { ...state }]); },
    stroke() { ops.push(["stroke", state.strokeStyle, { ...state }]); },
    fillText(t, x, y) { ops.push(["fillText", t, x, y, { ...state }]); },
    strokeText(t, x, y) { ops.push(["strokeText", t, x, y, { ...state }]); },
    createRadialGradient: mkGrad,
    createLinearGradient: mkGrad,
    createPattern() { return { __ownerCtx: id }; },
    __ops: ops,
    __grads: grads,
  };
}

// 1. C1: Zero underground feet/pelvis across all 8 archetypes x 13 stances
let maxFootOver = 0;
for (const arch of SUPPORTED_BODY_ARCHETYPES) {
  for (const stance of SUPPORTED_LOWER_STANCES) {
    const ep = evaluateActorKeyframes(
      { id: "a", lower_stance: stance, upper_pose: "explain_open" },
      { localTimeMs: 200, durationMs: 2000, fps: 30 },
    );
    const ctx = makeRecorderCtx();
    const m = renderStudioActor(ctx, {
      actorCfg: { id: "a", body_archetype: arch },
      evalPose: ep,
      width: 1080,
      height: 1920,
      floorY: 1280,
      scale: 1,
    });
    maxFootOver = Math.max(maxFootOver, m.footY - 1280);
  }
}

// 2. C2: Composable 13x26 independent transitions (no lower-stance teleport)
const compCfg = {
  id: "c2",
  lower_stance_keyframes: [
    { t_ms: 0, lower_stance: "stand_confident" },
    { t_ms: 500, lower_stance: "sit_chair" },
  ],
  upper_pose_keyframes: [
    { t_ms: 0, upper_pose: "explain_open" },
    { t_ms: 1000, upper_pose: "facepalm" },
  ],
  pose_transition_ms: 200,
  char_fps: 30,
};
const c2Before = evaluateActorKeyframes(
  compCfg,
  { localTimeMs: 990, durationMs: 2000, fps: 30 },
);
const c2During = evaluateActorKeyframes(
  compCfg,
  { localTimeMs: 1020, durationMs: 2000, fps: 30 },
);
const c2NoTeleport = Math.abs(c2Before.pose.lLeg[0] - c2During.pose.lLeg[0]) < 1e-4;

// 3. C3: Downward elbows + facing="left" no duplicate/vanishing props + pair meet
const clapIk = solveTwoHandGestureIK("two_hand_clap", {
  chest: { x: 540, y: 1016 },
  headCenter: { x: 540, y: 900 },
  headR: 95,
  shL: { x: 510, y: 1016 },
  shR: { x: 570, y: 1016 },
  upperArmLen: 90,
  foreArmLen: 85,
  dirSign: 1,
  timeMs: 0,
});
const countBriefcases = (propHand) => {
  const cfg = {
    id: "p", facing: "left", ik_gesture: "handshake_pair",
    prop: "briefcase", prop_hand: propHand,
  };
  const ep = evaluateActorKeyframes(cfg, { localTimeMs: 0, durationMs: 2000, fps: 30 });
  const c = makeRecorderCtx();
  renderStudioActor(c, {
    actorCfg: cfg, evalPose: ep, width: 1080, height: 1920, floorY: 1280, scale: 1,
  });
  return c.__ops.filter((o) => o[0] === "fill" && o[1] === "#78350f").length;
};
const pairCtx = makeRecorderCtx();
const pairRes = renderScene(pairCtx, null, {
  width: 1080,
  height: 1920,
  localTimeMs: 300,
  timeMs: 300,
  durationMs: 2000,
  bundleClockMs: 300,
  fps: 30,
  seed: 42,
  beat: {
    id: "pair",
    props: {
      rig_mode: "stickman",
      actors: [
        {
          id: "ceo", x: 0.38, facing: "right", body_archetype: "tall_lanky",
          ik_gesture: "handshake_pair", partner_id: "cfo",
        },
        {
          id: "cfo", x: 0.62, facing: "left", body_archetype: "chibi_compact",
          ik_gesture: "handshake_pair", partner_id: "ceo",
        },
      ],
    },
  },
});

// 4. C4: rgb() alpha modulation + #RRGGBBAA hex parsing
const cRgb = makeRecorderCtx();
renderActorAuraBack(
  cRgb, "calm_glow",
  { cx: 500, cy: 500, floorY: 700, headR: 80 },
  { color: "rgb(255, 0, 0)" },
);
const cHex8 = makeRecorderCtx();
renderActorRimLight(
  cHex8,
  { headX: 0, headY: 0, headRx: 80, headRy: 80 },
  { rimIntensity: 0.9, rimHex: "#ff000080" },
);
const hex8Stroke = cHex8.__ops.find((o) => o[0] === "stroke")?.[1];

// 5. H1 + P2: entity_registry 0.00px parity + non-stickman D4b + back-arc orb
const sRig = createEntityRig({
  id: "ch", entity_type: "stickman_2d",
  body_archetype: "chibi_compact", aura: "cyber_ring_25d",
});
sRig.evaluateKeyframes(0, {
  width: 1080, height: 1920, floorY: 1280,
  durationMs: 2500, bundleClockMs: 2000, fps: 30, seed: 42,
});
const cEB = makeRecorderCtx(), cEC = makeRecorderCtx(), cEF = makeRecorderCtx();
sRig.renderAuraBack(cEB);
sRig.renderCore(cEC, { width: 1080, height: 1920, floorY: 1280, scale: 1 });
sRig.renderAuraFront(cEF);
const backRx = cEB.__ops.find((o) => o[0] === "ellipse")?.[3];
const frontRx = cEF.__ops.find((o) => o[0] === "ellipse")?.[3];
const hasBackOrb = cEB.__ops.some(
  (o) => o[0] === "fill" && o[1] === "rgba(255, 255, 255, 0.75)",
);
const pRig = createEntityRig({
  id: "m1", entity_type: "chibi_rig", aura: "cyber_ring_25d",
});
pRig.evaluateKeyframes(0, { width: 1080, height: 1920, floorY: 1280 });
const nonStickBackOk = pRig.renderAuraBack(makeRecorderCtx());
const nonStickFrontOk = pRig.renderAuraFront(makeRecorderCtx());

// 6. H2 + H4: Hand wrap across +-PI, chin_think left, prop mirror + label
const hPos = resolveHandFlipSign("thumbs_up", 3.13, 1, 1);
const hNeg = resolveHandFlipSign("thumbs_up", -3.13, 1, 1);
const chinR = resolveHandFlipSign("chin_think", -1.2, 1, 1);
const chinL = resolveHandFlipSign("chin_think", -1.9, -1, -1);
const cProp = makeRecorderCtx();
drawModularProp(cProp, 400, 900, -2.8, "megaphone", "فوری", 90, "#18181b", 4);
const labelRot = cProp.__ops.find((o) => o[0] === "fillText")?.[4]?.rot;

// 7. H5 + H6 + M5: bald_sides, cap brim, heels, pure_stick+crown, bare, stripes
const cBald = makeRecorderCtx();
const wBald = resolveWardrobeSpec({ wardrobe: { headwear_and_hair: "bald_sides" } });
drawModularHeadwearAndAccessories(cBald, 0, 0, 100, 100, 1, wBald, { strokeW: 4 });
const cCapL = makeRecorderCtx();
const wCap = resolveWardrobeSpec({ wardrobe: { headwear_and_hair: "cap" } });
drawModularHeadwearAndAccessories(cCapL, 0, 0, 100, 100, -1, wCap, { strokeW: 4 });
const capLeftX = cCapL.__ops.find((o) => o[0] === "roundRect")?.[1];
const cHeel = makeRecorderCtx();
drawModularFootwear(cHeel, 100, 500, -1, 100, "heels", "#dc2626", "#18181b", 3);
const pureWithCrown = resolveWardrobeSpec({
  outfit: "pure_stick",
  wardrobe: { headwear_and_hair: "crown" },
}).isPureStick;
const cBare = makeRecorderCtx();
const wBare = resolveWardrobeSpec({
  body_archetype: "muscular_hero",
  wardrobe: { top_base: "none", outerwear: "none" },
});
drawModularTorsoWardrobe(
  cBare, { x: 0, y: 180 }, { x: 0, y: 0 }, 100, wBare,
  { strokeW: 3, dirSign: 1, skinColor: "#fde68a" },
);
const cStripe = makeRecorderCtx();
const wStripe = resolveWardrobeSpec({
  body_archetype: "bodybuilder_buff",
  wardrobe: { top_base: "striped_sweater", outerwear: "none" },
});
drawModularTorsoWardrobe(
  cStripe, { x: 0, y: 180 }, { x: 0, y: 0 }, 100, wStripe,
  { strokeW: 3, dirSign: 1 },
);
const stripeWidth = cStripe.__ops.filter((o) => o[0] === "fillRect")[1]?.[3];

// 8. H7 + M6: Mock OffscreenCanvas executes ALL 8 fabric tiles + WeakMap + LRU
let tileOpsTotal = 0;
globalThis.OffscreenCanvas = class {
  constructor(w, h) { this.width = w; this.height = h; }
  getContext() {
    const tc = makeRecorderCtx("tile");
    const origFill = tc.fillRect.bind(tc);
    tc.fillRect = (...a) => { tileOpsTotal += 1; return origFill(...a); };
    return tc;
  }
};
invalidateFabricCache();
const ctxA = makeRecorderCtx("A");
const ctxB = makeRecorderCtx("B");
for (const pat of SUPPORTED_FABRIC_PATTERNS) {
  getFabricPattern(ctxA, pat, "#1e3a5f", "#f59e0b");
}
const patA = getFabricPattern(ctxA, "cable_knit", "#1e3a5f", "#f59e0b");
const patB = getFabricPattern(ctxB, "cable_knit", "#1e3a5f", "#f59e0b");
for (let i = 0; i < MAX_FABRIC_CACHE_ENTRIES + 15; i += 1) {
  const hex = "#" + String(100000 + i).slice(0, 6);
  getFabricPattern(ctxA, "denim_twill", hex, "#f59e0b");
}
const fabricStatsA = getFabricCacheStats(ctxA);
delete globalThis.OffscreenCanvas;

// 9. M2 + M3 + L1: Blink 100/100, xNorm clamp, static t=0 sway===0, NaN guards
let blinkHits = 0;
for (let cyc = 0; cyc < 100; cyc += 1) {
  for (let dt = 0; dt < 4200; dt += 33) {
    const bs = evaluateBehaviorState("exhausted_worker", {
      bundleClockMs: cyc * 4200 + dt, seed: 42, intensity: 1.0,
    });
    if (bs.blinkTrigger) {
      blinkHits += 1;
      break;
    }
  }
}
const ePanic = evaluateActorKeyframes(
  {
    id: "p", x: 0.05, pose: "idle_confident",
    behavior: "panicked_trader", behavior_intensity: 2.0,
  },
  { localTimeMs: 0, bundleClockMs: 0, durationMs: 2000 },
);
const cNaNProp = makeRecorderCtx();
drawModularProp(cNaNProp, NaN, NaN, NaN, "briefcase", "", NaN, "#18181b", NaN);
const cRawLight = makeRecorderCtx();
renderContactAndCastShadow(
  cRawLight, { cx: 500, floorY: 1280, headR: 90 }, { preset: "night" },
);

const nanRR = cNaNProp.__ops.find((o) => o[0] === "roundRect");
const rawTr = cRawLight.__ops.find((o) => o[0] === "transform");
console.log(JSON.stringify({
  maxFootOver,
  c2NoTeleport,
  clapElbowsBelowShoulder:
    clapIk.armL.elbow.y > 1016 && clapIk.armR.elbow.y > 1016,
  briefcaseRight: countBriefcases("right"),
  briefcaseLeft: countBriefcases("left"),
  pairActorCount: pairRes.actors.length,
  rgbOuterStop: cRgb.__grads[0]?.[2]?.[1],
  hex8Stroke,
  splitAuraRxDiff: Math.abs(backRx - frontRx),
  hasBackOrb,
  nonStickBackOk,
  nonStickFrontOk,
  handWrapDelta: Math.abs(hPos.localRotateRad - hNeg.localRotateRad),
  chinFlips: [chinR.flipY, chinL.flipY],
  clipboardUpright: UPRIGHT_PROPS.has("clipboard"),
  propMirrored: cProp.__ops.some((o) => o[0] === "scale" && o[2] === -1),
  labelRot,
  baldPaths: cBald.__ops.filter((o) => o[0] === "beginPath").length,
  capLeftX,
  heelMirrored: cHeel.__ops.some((o) => o[0] === "scale" && o[1] === -1),
  pureWithCrown,
  bareFill: cBare.__ops.find((o) => o[0] === "fill")?.[1],
  stripeWidth,
  tileOpsTotal,
  fabricIsolated:
    patA !== patB && patA.__ownerCtx === "A" && patB.__ownerCtx === "B",
  fabricLruEntries: fabricStatsA.entries,
  fabricLruMax: fabricStatsA.maxEntries,
  blinkHits,
  panicXNorm: ePanic.xNorm,
  staticSway: ePanic.secondaryFollowThrough.swayRad,
  nanPropFinite: nanRR?.slice(1).every(Number.isFinite),
  rawLightFinite: rawTr?.slice(1).every(Number.isFinite),
}));
"""
    res = _run_node_esm_json(script)
    assert res["maxFootOver"] <= 0.01
    assert res["c2NoTeleport"] is True
    assert res["clapElbowsBelowShoulder"] is True
    assert res["briefcaseRight"] == 1
    assert res["briefcaseLeft"] == 1
    assert res["pairActorCount"] == 2
    assert res["rgbOuterStop"] == "rgba(255, 0, 0, 0.0000)"
    assert res["hex8Stroke"].startswith("rgba(255, 0, 0,")
    assert res["splitAuraRxDiff"] < 1e-6
    assert res["hasBackOrb"] is True
    assert res["nonStickBackOk"] is True
    assert res["nonStickFrontOk"] is True
    assert res["handWrapDelta"] < 0.05
    assert res["chinFlips"] == [1, -1]
    assert res["clipboardUpright"] is True
    assert res["propMirrored"] is True
    assert res["labelRot"] == 0
    assert res["baldPaths"] == 2
    assert res["capLeftX"] <= -120
    assert res["heelMirrored"] is True
    assert res["pureWithCrown"] is True
    assert res["bareFill"] == "#fde68a"
    assert res["stripeWidth"] >= 150
    assert res["tileOpsTotal"] >= 8
    assert res["fabricIsolated"] is True
    assert res["fabricLruEntries"] == res["fabricLruMax"] == 64
    assert res["blinkHits"] == 100
    assert 0.05 <= res["panicXNorm"] <= 0.95
    assert res["staticSway"] == 0
    assert res["nanPropFinite"] is True
    assert res["rawLightFinite"] is True

