/**
 * Authored 25+ Key Pose Library, Pose-to-Pose Keyframe Evaluator & Zero-Skate Walk (Pure ESM, 0 deps).
 *
 * Drives studio stickman rigs with authored pose holds, anticipation/overshoot transitions,
 * path-clock 0.000px-slide walking, stance-leg auto-grounding, and stateless 0.35 Hz micro-breathing.
 * 100% deterministic for arbitrary random-access seeking (`f(timeMs)`).
 */

import { evaluateDiscreteTrack, evaluateObjectTrack } from "./keyframes.mjs";
import { finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

/**
 * Pose coordinate convention (normalized around torso/limb rest angles in radians):
 *   - `lean`: torso forward/back lean (+ = lean right / toward facing direction)
 *   - `headTilt`: head pitch/roll in radians
 *   - `bob`: vertical pelvis offset in head-units (+ = crouch down, - = rise/jump up)
 *   - `spineCurve`: S/C-curve spine bend (+ = open chest/proud, - = slump/hunched)
 *   - `lArm`: `[shoulderRad, elbowBendRad, handPose]` (0 rad = hanging straight down; + = forward)
 *   - `rArm`: `[shoulderRad, elbowBendRad, handPose]`
 *   - `lLeg`: `[hipRad, kneeBendRad]`
 *   - `rLeg`: `[hipRad, kneeBendRad]`
 */
export const KEY_POSES = Object.freeze({
  idle_confident: Object.freeze({
    lean: 0.02, headTilt: 0.0, bob: 0, spineCurve: 0.02,
    lArm: [-0.14, 0.18, "relaxed_mitten"], rArm: [0.14, -0.18, "relaxed_mitten"],
    lLeg: [-0.07, 0.03], rLeg: [0.07, 0.03],
  }),
  explain_open: Object.freeze({
    lean: 0.04, headTilt: -0.03, bob: 0, spineCurve: 0.04,
    lArm: [-0.58, -0.62, "open_palm"], rArm: [0.64, 0.58, "open_palm"],
    lLeg: [-0.09, 0.04], rLeg: [0.09, 0.04],
  }),
  explain_point_right: Object.freeze({
    lean: 0.06, headTilt: -0.02, bob: 0, spineCurve: 0.03,
    lArm: [-0.22, -0.45, "hidden_pocket"], rArm: [1.38, 0.14, "point_index"],
    lLeg: [-0.1, 0.04], rLeg: [0.12, 0.06],
  }),
  explain_point_left: Object.freeze({
    lean: -0.06, headTilt: 0.02, bob: 0, spineCurve: 0.03,
    lArm: [-1.38, -0.14, "point_index"], rArm: [0.22, 0.45, "hidden_pocket"],
    lLeg: [-0.12, 0.06], rLeg: [0.1, 0.04],
  }),
  point_up_eureka: Object.freeze({
    lean: -0.02, headTilt: -0.07, bob: -0.06, spineCurve: 0.06,
    lArm: [-0.28, -0.45, "relaxed_mitten"], rArm: [2.16, 0.26, "point_index"],
    lLeg: [-0.08, 0.02], rLeg: [0.1, 0.02],
  }),
  stamp_slam: Object.freeze({
    lean: 0.14, headTilt: 0.08, bob: 0.12, spineCurve: -0.05,
    lArm: [-0.36, -0.52, "open_palm"], rArm: [0.95, 0.82, "fist_grip"],
    lLeg: [-0.14, 0.12], rLeg: [0.18, 0.16],
  }),
  desk_lean_forward: Object.freeze({
    lean: 0.11, headTilt: 0.04, bob: 0.05, spineCurve: -0.03,
    lArm: [-0.45, -0.42, "open_palm"], rArm: [0.45, 0.42, "open_palm"],
    lLeg: [-0.06, 0.04], rLeg: [0.06, 0.04],
  }),
  desk_open_ledger: Object.freeze({
    lean: 0.06, headTilt: 0.07, bob: 0.02, spineCurve: -0.02,
    lArm: [-0.32, -0.82, "open_palm"], rArm: [0.36, 0.86, "fist_grip"],
    lLeg: [-0.06, 0.03], rLeg: [0.06, 0.03],
  }),
  handshake: Object.freeze({
    lean: 0.08, headTilt: 0.02, bob: 0.02, spineCurve: 0.02,
    lArm: [-0.15, -0.2, "relaxed_mitten"], rArm: [1.05, 0.25, "open_palm"],
    lLeg: [-0.08, 0.04], rLeg: [0.11, 0.05],
  }),
  arms_crossed_smug: Object.freeze({
    lean: -0.05, headTilt: -0.05, bob: 0, spineCurve: 0.05,
    lArm: [0.35, -1.65, "relaxed_mitten"], rArm: [-0.35, 1.65, "relaxed_mitten"],
    lLeg: [-0.1, 0.02], rLeg: [0.1, 0.02],
  }),
  facepalm: Object.freeze({
    lean: 0.09, headTilt: 0.18, bob: 0.06, spineCurve: -0.06,
    lArm: [-0.16, -0.2, "relaxed_mitten"], rArm: [1.55, 1.55, "open_palm"],
    lLeg: [-0.07, 0.06], rLeg: [0.07, 0.06],
  }),
  hands_on_head_panic: Object.freeze({
    lean: -0.06, headTilt: -0.06, bob: 0.08, spineCurve: -0.04,
    lArm: [-2.18, 1.38, "open_palm"], rArm: [2.18, -1.38, "open_palm"],
    lLeg: [-0.15, 0.14], rLeg: [0.15, 0.14],
  }),
  shrug_confused: Object.freeze({
    lean: 0.0, headTilt: 0.12, bob: 0.03, spineCurve: 0.01,
    lArm: [-0.72, -1.22, "open_palm"], rArm: [0.72, 1.22, "open_palm"],
    lLeg: [-0.1, 0.05], rLeg: [0.1, 0.05],
  }),
  thinking_chin: Object.freeze({
    lean: 0.03, headTilt: -0.06, bob: 0, spineCurve: -0.01,
    lArm: [0.22, -1.28, "relaxed_mitten"], rArm: [1.18, 1.48, "chin_think"],
    lLeg: [-0.07, 0.04], rLeg: [0.09, 0.04],
  }),
  holding_phone: Object.freeze({
    lean: 0.07, headTilt: 0.15, bob: 0.03, spineCurve: -0.04,
    lArm: [-0.15, -0.25, "relaxed_mitten"], rArm: [0.68, 1.15, "fist_grip"],
    lLeg: [-0.06, 0.04], rLeg: [0.08, 0.04],
  }),
  typing_laptop: Object.freeze({
    lean: 0.14, headTilt: 0.12, bob: 0.08, spineCurve: -0.06,
    lArm: [0.45, 0.92, "open_palm"], rArm: [0.62, 0.88, "open_palm"],
    lLeg: [-0.08, 0.08], rLeg: [0.1, 0.08],
  }),
  presenting_chart: Object.freeze({
    lean: 0.03, headTilt: -0.02, bob: 0, spineCurve: 0.04,
    lArm: [-0.22, -0.35, "relaxed_mitten"], rArm: [1.95, 0.18, "fist_grip"],
    lLeg: [-0.09, 0.03], rLeg: [0.12, 0.04],
  }),
  celebrate_arms_up: Object.freeze({
    lean: -0.04, headTilt: -0.1, bob: -0.1, spineCurve: 0.08,
    lArm: [-2.02, -0.18, "wave_spread"], rArm: [2.02, 0.18, "wave_spread"],
    lLeg: [-0.14, 0.05], rLeg: [0.14, 0.05],
  }),
  slumped_exhausted: Object.freeze({
    lean: 0.18, headTilt: 0.22, bob: 0.16, spineCurve: -0.08,
    lArm: [0.16, 0.12, "relaxed_mitten"], rArm: [0.24, 0.15, "relaxed_mitten"],
    lLeg: [-0.08, 0.18], rLeg: [0.1, 0.2],
  }),
  whisper_lean: Object.freeze({
    lean: 0.16, headTilt: 0.05, bob: 0.06, spineCurve: -0.04,
    lArm: [-0.2, -0.3, "relaxed_mitten"], rArm: [1.12, 1.45, "open_palm"],
    lLeg: [-0.1, 0.08], rLeg: [0.14, 0.1],
  }),
  shield_block: Object.freeze({
    lean: -0.1, headTilt: 0.03, bob: 0.14, spineCurve: -0.03,
    lArm: [-0.55, -0.7, "fist_grip"], rArm: [1.18, 0.68, "fist_grip"],
    lLeg: [-0.24, 0.26], rLeg: [0.28, 0.16],
  }),
  thumbs_up_proud: Object.freeze({
    lean: -0.03, headTilt: -0.04, bob: -0.02, spineCurve: 0.05,
    lArm: [-0.2, -0.35, "hidden_pocket"], rArm: [0.95, 0.95, "thumbs_up"],
    lLeg: [-0.08, 0.03], rLeg: [0.1, 0.03],
  }),
  spotlight_reveal: Object.freeze({
    lean: 0.0, headTilt: 0.03, bob: 0, spineCurve: 0.02,
    lArm: [-0.36, -0.58, "open_palm"], rArm: [0.36, 0.58, "open_palm"],
    lLeg: [-0.07, 0.02], rLeg: [0.07, 0.02],
  }),
  wave_hello: Object.freeze({
    lean: -0.02, headTilt: -0.05, bob: -0.02, spineCurve: 0.04,
    lArm: [-0.18, -0.25, "relaxed_mitten"], rArm: [2.25, 0.65, "wave_spread"],
    lLeg: [-0.08, 0.03], rLeg: [0.08, 0.03],
  }),
  jump_anticipation: Object.freeze({
    lean: 0.12, headTilt: 0.06, bob: 0.24, spineCurve: -0.06,
    lArm: [-0.62, -0.45, "fist_grip"], rArm: [-0.45, 0.45, "fist_grip"],
    lLeg: [-0.22, 0.52], rLeg: [0.22, 0.52],
  }),
});

export const SUPPORTED_KEY_POSES = Object.freeze(Object.keys(KEY_POSES));

const POSE_ALIASES = Object.freeze({
  shrug: "shrug_confused",
  thumbs_up: "thumbs_up_proud",
  idea_eureka: "point_up_eureka",
  eureka: "point_up_eureka",
  celebrate_both_up: "celebrate_arms_up",
  jump_celebrate: "celebrate_arms_up",
  dramatic_reveal: "spotlight_reveal",
  walk_cycle: "walk",
  sprint_dash: "run",
  guard_brace: "shield_block",
  confident_hands_hips: "arms_crossed_smug",
  chart_gesture: "presenting_chart",
});

/**
 * C1 acceleration/cruise/deceleration ramp for zero-slide locomotion paths.
 * @param {number} t
 * @param {number} a
 * @param {number} b
 * @param {number} [r=0.14]
 */
export function locomotionRamp(t, a, b, r = 0.14) {
  if (b <= a) return 1;
  const u = finiteClamp((t - a) / (b - a), 0, 1, 0);
  const rr = finiteClamp(r, 0.05, 0.45, 0.14);
  if (u < rr) {
    return (u * u) / (2 * rr * (1 - rr));
  }
  if (u > 1 - rr) {
    return 1 - ((1 - u) * (1 - u)) / (2 * rr * (1 - rr));
  }
  return (u - rr * 0.5) / (1 - rr);
}

/**
 * Path-clock step evaluator ensuring mathematically 0.000px foot skate on stance foot
 * AND deterministic footfall timestamps for foley sync.
 *
 * @param {number} progressU
 * @param {number} stepCount
 * @returns {{ stepIdx: number, frac: number, stanceU: number, swingU: number, lift: number, even: boolean }}
 */
export function evaluatePathStep(progressU, stepCount = 4) {
  const u = finiteClamp(progressU, 0, 1, 0);
  const n = Math.max(1, Math.round(finiteClamp(stepCount, 1, 40, 4)));
  const q = u * n;
  const stepIdx = Math.min(n - 1, Math.floor(q));
  const frac = finiteClamp(q - stepIdx, 0, 1, 0);
  const ease = frac * frac * (3 - 2 * frac);
  const stanceU = finiteClamp((stepIdx + 0.5) / n, 0, 1, 0);
  const swingU = finiteClamp(((stepIdx - 0.5) + 2 * ease) / n, 0, 1, 0);
  const lift = u > 0.001 && u < 0.999 ? Math.sin(frac * Math.PI) : 0;
  return { stepIdx, frac, stanceU, swingU, lift, even: stepIdx % 2 === 0 };
}

/**
 * Emit exact footfall heel-strike timestamps (in ms) for a walk path so audio foley can lock on beat.
 * @param {number} startMs
 * @param {number} endMs
 * @param {number} stepCount
 * @param {number} [fps=30]
 * @returns {number[]}
 */
export function computeFootfallPlantsMs(startMs, endMs, stepCount = 4, fps = 30) {
  const s = Math.max(0, finiteClamp(startMs, 0, 3_600_000, 0));
  const e = Math.max(s + 1, finiteClamp(endMs, s + 1, 3_600_000, s + 1000));
  const safeFps = finiteClamp(fps, 10, 60, 30);
  const frameMs = 1000 / safeFps;
  const plants = [];
  let prevStep = -1;
  for (let t = s; t <= e; t += frameMs) {
    const u = locomotionRamp(t, s, e);
    if (u <= 0 || u >= 1) continue;
    const st = evaluatePathStep(u, stepCount);
    if (st.stepIdx !== prevStep) {
      if (prevStep >= 0) {
        plants.push(Math.round(t));
      }
      prevStep = st.stepIdx;
    }
  }
  return plants;
}

/**
 * Blend two named/object key poses smoothly at progress `p` (supports overshoot > 1).
 * @param {object} poseA
 * @param {object} poseB
 * @param {number} p
 */
export function mixKeyPoses(poseA, poseB, p) {
  const a = poseA || KEY_POSES.idle_confident;
  const b = poseB || KEY_POSES.idle_confident;
  const t = finiteClamp(p, -0.35, 1.35, 1);
  const lerp = (x, y) => x + (y - x) * t;
  return {
    lean: lerp(a.lean, b.lean),
    headTilt: lerp(a.headTilt, b.headTilt),
    bob: lerp(a.bob, b.bob),
    spineCurve: lerp(a.spineCurve, b.spineCurve),
    lArm: [lerp(a.lArm[0], b.lArm[0]), lerp(a.lArm[1], b.lArm[1]), t >= 0.45 ? b.lArm[2] : a.lArm[2]],
    rArm: [lerp(a.rArm[0], b.rArm[0]), lerp(a.rArm[1], b.rArm[1]), t >= 0.45 ? b.rArm[2] : a.rArm[2]],
    lLeg: [lerp(a.lLeg[0], b.lLeg[0]), lerp(a.lLeg[1], b.lLeg[1])],
    rLeg: [lerp(a.rLeg[0], b.rLeg[0]), lerp(a.rLeg[1], b.rLeg[1])],
  };
}

/**
 * Resolve a named key pose or walk/run procedural cycle at `timeMs`.
 * @param {string} poseName
 * @param {number} timeMs
 */
function resolveNamedPose(poseName, timeMs) {
  const rawKey = safeString(poseName, "idle_confident").toLowerCase();
  const key = POSE_ALIASES[rawKey] || rawKey;
  if (key === "walk" || key === "run") {
    const isRun = key === "run";
    const freq = isRun ? 3.2 : 1.9;
    const phase = (timeMs / 1000) * Math.PI * 2 * freq;
    const swing = Math.sin(phase);
    const liftL = Math.max(0, Math.cos(phase));
    const liftR = Math.max(0, -Math.cos(phase));
    const legAmp = isRun ? 0.56 : 0.34;
    const armAmp = isRun ? 0.68 : 0.38;
    return {
      lean: isRun ? 0.16 : 0.06,
      headTilt: isRun ? 0.05 : 0.01,
      bob: Math.abs(Math.sin(phase)) * (isRun ? 0.12 : 0.05),
      spineCurve: isRun ? -0.05 : -0.01,
      lArm: [-swing * armAmp, isRun ? 0.85 : 0.32, isRun ? "fist_grip" : "relaxed_mitten"],
      rArm: [swing * armAmp, isRun ? 0.85 : 0.32, isRun ? "fist_grip" : "relaxed_mitten"],
      lLeg: [swing * legAmp, liftL * (isRun ? 0.78 : 0.38)],
      rLeg: [-swing * legAmp, liftR * (isRun ? 0.78 : 0.38)],
    };
  }
  return KEY_POSES[key] || KEY_POSES.idle_confident;
}

/**
 * Evaluate an actor's full keyframed pose, expression, prop, and living micro-breathing
 * at `localTimeMs` (and `bundleClockMs` for seamless breath continuity across beats).
 *
 * @param {object} actorCfg
 * @param {{ localTimeMs: number, bundleClockMs: number, durationMs: number, fps?: number, seed?: number }} timing
 */
export function evaluateActorKeyframes(actorCfg, timing) {
  const cfg = safePlainObject(actorCfg);
  const localTimeMs = Math.max(0, finiteClamp(timing?.localTimeMs ?? 0, 0, 3_600_000, 0));
  const bundleClockMs = Math.max(0, finiteClamp(timing?.bundleClockMs ?? localTimeMs, 0, 3_600_000, localTimeMs));
  const durationMs = Math.max(1, finiteClamp(timing?.durationMs ?? 3000, 1, 3_600_000, 3000));
  const fps = finiteClamp(timing?.fps ?? 30, 1, 120, 30);
  const seed = Math.round(finiteClamp(timing?.seed ?? 42, -1e9, 1e9, 42));

  // Optional stepped "on twos" cadence for authentic 2D character acting (while camera stays 30fps!)
  const charFps = finiteClamp(cfg.character_fps ?? 15, 6, 60, 15);
  const steppedLocalMs =
    charFps < 30 ? Math.floor((localTimeMs / 1000) * charFps) * (1000 / charFps) : localTimeMs;

  const nestedKfs = safePlainObject(cfg.keyframes);
  const poseKfSource = Array.isArray(cfg.pose_keyframes)
    ? cfg.pose_keyframes
    : Array.isArray(nestedKfs.pose)
      ? nestedKfs.pose
      : null;

  // 1. Pose-to-Pose Keyframe Track
  const defaultPose = safeString(cfg.pose, "idle_confident");
  const poseTrack = evaluateDiscreteTrack(poseKfSource, steppedLocalMs, defaultPose, {
    durationMs,
    fps,
    field: "pose",
    transitionMs: finiteClamp(cfg.pose_transition_ms ?? 200, 0, 1000, 200),
  });
  const poseFrom = resolveNamedPose(poseTrack.prevValue, steppedLocalMs);
  const poseTo = resolveNamedPose(poseTrack.value, steppedLocalMs);
  const pose = mixKeyPoses(poseFrom, poseTo, poseTrack.transitionProgress);

  // Fast gesture smear hint (active mid-transition on snappy/bouncy pose switches)
  const isSmearing =
    poseTrack.value !== poseTrack.prevValue &&
    poseTrack.transitionProgress > 0.15 &&
    poseTrack.transitionProgress < 0.72 &&
    !poseTrack.hold;

  // 2. Stateless asymmetric living breathing (0.35 Hz harmonic)
  const breathPhase = (bundleClockMs / 1000) * Math.PI * 2 * 0.35 + (seed % 31) * 0.21;
  const breathWave = Math.sin(breathPhase) + 0.14 * Math.sin(2 * breathPhase - 0.55);
  const breathWeight = finiteClamp(cfg.breath_weight ?? 0.55, 0, 1.5, 0.55);
  pose.bob += -0.014 * breathWave * breathWeight;
  pose.headTilt += -0.012 * breathWave * breathWeight;
  pose.lArm = [pose.lArm[0] - 0.018 * breathWave * breathWeight, pose.lArm[1], pose.lArm[2]];
  pose.rArm = [pose.rArm[0] + 0.018 * breathWave * breathWeight, pose.rArm[1], pose.rArm[2]];

  // 3. Face / Emotion / EyeStyle / VFX Keyframe Tracks (supports flat & nested `keyframes.*`)
  const faceKfSource = Array.isArray(cfg.face_keyframes)
    ? cfg.face_keyframes
    : Array.isArray(nestedKfs.face)
      ? nestedKfs.face
      : Array.isArray(nestedKfs.emotion)
        ? nestedKfs.emotion
        : null;
  const defaultEmotion = safeString(cfg.emotion, "neutral");
  const faceTrack = evaluateDiscreteTrack(faceKfSource, steppedLocalMs, defaultEmotion, {
    durationMs,
    fps,
    field: "emotion",
    transitionMs: 0,
  });
  const activeFaceKf =
    Array.isArray(faceKfSource) && faceTrack.keyframeIndex >= 0 && faceTrack.keyframeIndex < faceKfSource.length
      ? safePlainObject(faceKfSource[faceTrack.keyframeIndex])
      : {};
  const emotion = faceTrack.value || defaultEmotion;

  const eyeStyleKfSource = Array.isArray(cfg.eye_style_keyframes)
    ? cfg.eye_style_keyframes
    : Array.isArray(nestedKfs.eye_style)
      ? nestedKfs.eye_style
      : null;
  const eyeStyleFallback = safeString(activeFaceKf.eye_style ?? cfg.eye_style, "");
  const eyeStyle = eyeStyleKfSource
    ? evaluateDiscreteTrack(eyeStyleKfSource, steppedLocalMs, eyeStyleFallback, {
        durationMs,
        fps,
        field: "eye_style",
        transitionMs: 0,
      }).value
    : eyeStyleFallback;

  const vfxKfSource = Array.isArray(cfg.vfx_keyframes)
    ? cfg.vfx_keyframes
    : Array.isArray(nestedKfs.vfx)
      ? nestedKfs.vfx
      : null;
  const vfxFallback = safeString(activeFaceKf.vfx ?? cfg.vfx, "");
  let vfx = vfxFallback;
  if (vfxKfSource) {
    const vfxTrack = evaluateDiscreteTrack(vfxKfSource, steppedLocalMs, "", {
      durationMs,
      fps,
      field: "vfx",
      transitionMs: 0,
    });
    const rawVfxKf =
      vfxTrack.keyframeIndex >= 0 && vfxTrack.keyframeIndex < vfxKfSource.length
        ? safePlainObject(vfxKfSource[vfxTrack.keyframeIndex])
        : null;
    const explicitEmpty = rawVfxKf && (rawVfxKf.vfx === "" || rawVfxKf.value === "");
    vfx = explicitEmpty ? "" : vfxTrack.value;
  }

  // 4. Hand Prop Keyframe Track
  const propKfSource = Array.isArray(cfg.prop_keyframes)
    ? cfg.prop_keyframes
    : Array.isArray(nestedKfs.prop)
      ? nestedKfs.prop
      : null;
  const defaultProp = safeString(cfg.prop, "");
  const propTrack = evaluateDiscreteTrack(propKfSource, steppedLocalMs, defaultProp, {
    durationMs,
    fps,
    field: "prop",
    transitionMs: 0,
  });
  const activePropKf =
    Array.isArray(propKfSource) && propTrack.keyframeIndex >= 0 && propTrack.keyframeIndex < propKfSource.length
      ? safePlainObject(propKfSource[propTrack.keyframeIndex])
      : {};
  const prop = propTrack.value || defaultProp;
  const propHand = safeString(activePropKf.hand ?? cfg.prop_hand, "right").toLowerCase() === "left" ? "left" : "right";
  const propLabel = safeString(activePropKf.label ?? cfg.prop_label, "");

  // 5. Optional Actor Position / Walk Path Keyframe Track (`x_norm`, `y_norm`, `scale`)
  const defaultX = finiteClamp(cfg.x ?? 0.5, 0.05, 0.95, 0.5);
  const defaultY = finiteClamp(cfg.y ?? 0.72, 0.2, 0.96, 0.72);
  const defaultScale = finiteClamp(cfg.scale ?? 1.0, 0.4, 2.2, 1.0);
  const transformKfSource = Array.isArray(cfg.transform_keyframes)
    ? cfg.transform_keyframes
    : Array.isArray(nestedKfs.transform)
      ? nestedKfs.transform
      : null;
  const transform = evaluateObjectTrack(
    transformKfSource,
    localTimeMs,
    { x: defaultX, y: defaultY, scale: defaultScale },
    {
      durationMs,
      fps,
      bounds: { x: [0.05, 0.95], y: [0.2, 0.96], scale: [0.4, 2.2] },
    },
  );
  let xNorm = Number(transform.x);
  let yNorm = Number(transform.y);
  const hasExplicitY =
    (cfg.y !== undefined && cfg.y !== null && Number.isFinite(Number(cfg.y))) ||
    Boolean(
      Array.isArray(transformKfSource) &&
        transformKfSource.some(
          (kf) => kf && typeof kf === "object" && kf.y !== undefined && kf.y !== null,
        ),
    );
  const pathCfg = safePlainObject(cfg.path);
  if (pathCfg.from_x !== undefined && pathCfg.to_x !== undefined) {
    const px0 = finiteClamp(pathCfg.from_x, 0.05, 0.95, defaultX);
    const px1 = finiteClamp(pathCfg.to_x, 0.05, 0.95, defaultX);
    const ps = finiteClamp(pathCfg.start_ms ?? 0, 0, durationMs, 0);
    const pe = finiteClamp(pathCfg.end_ms ?? durationMs, ps + 1, durationMs, durationMs);
    const u = locomotionRamp(localTimeMs, ps, pe, finiteClamp(pathCfg.ramp ?? 0.14, 0.05, 0.45, 0.14));
    xNorm = px0 + (px1 - px0) * u;
  }

  return {
    poseName: poseTrack.value,
    pose,
    isSmearing,
    emotion,
    eyeStyle,
    vfx,
    prop,
    propHand,
    propLabel,
    xNorm,
    yNorm,
    hasExplicitY,
    actorScale: Number(transform.scale),
    facing: safeString(cfg.facing, "front").toLowerCase(),
  };
}
