/**
 * Authored 25+ Key Pose Library, Composable 13x26 Body Pose Matrix (338+ Combinations),
 * Pose-to-Pose Keyframe Evaluator, Stateless `f(t - 45ms)` Follow-Through, 12-Archetype
 * Behavior FSM Integration & Zero-Skate Walk (Pure ESM, 0 deps, 100% deterministic).
 *
 * Drives studio stickman rigs with authored pose holds, composable lower-stance x upper-pose
 * synthesis, per-hand overrides, two-hand/pair IK gesture triggers, anticipation/overshoot
 * transitions, path-clock 0.000px-slide walking, stance-leg auto-grounding, and deterministic
 * random-access seeking (`f(timeMs)` -> 100% Seek Parity).
 */

import { compileActorMacros } from "./acting_macros.mjs";
import { evaluateBehaviorState, resolveBehaviorProfile } from "./behavior_fsm.mjs";
import { resolveAuraSpec } from "./char_auras.mjs";
import {
  evaluateDiscreteTrack,
  evaluateObjectTrack,
  resolveKeyframeTimeline,
} from "./keyframes.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

export const FOLLOW_THROUGH_DELAY_MS = 45;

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
    lArm: [-0.28, -0.45, "relaxed_mitten"], rArm: [2.16, 0.26, "point_up"],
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
    lArm: [-0.72, -1.22, "palm_out_shrug"], rArm: [0.72, 1.22, "palm_out_shrug"],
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

/**
 * 13 composable lower-body stances (Master Plan v4.1 §8.2: 13 Lower x 26 Upper = 338+ poses!).
 */
export const LOWER_STANCES = Object.freeze({
  stand_confident: Object.freeze({ lLeg: [-0.07, 0.03], rLeg: [0.07, 0.03], bob: 0.0, leanBias: 0.0 }),
  stand_wide_power: Object.freeze({ lLeg: [-0.24, 0.04], rLeg: [0.24, 0.04], bob: 0.04, leanBias: -0.02 }),
  sit_chair: Object.freeze({ lLeg: [1.18, 1.15], rLeg: [1.05, 1.08], bob: 0.42, leanBias: 0.04 }),
  sit_desk: Object.freeze({ lLeg: [1.02, 1.05], rLeg: [0.92, 0.98], bob: 0.36, leanBias: 0.08 }),
  walk: Object.freeze({ dynamic: "walk", bob: 0.02, leanBias: 0.05 }),
  run: Object.freeze({ dynamic: "run", bob: 0.06, leanBias: 0.14 }),
  sneak_tiptoe: Object.freeze({ dynamic: "sneak", bob: 0.16, leanBias: 0.18 }),
  jump_midair: Object.freeze({ lLeg: [-0.36, 0.62], rLeg: [0.42, 0.48], bob: -0.34, leanBias: 0.04 }),
  kneel: Object.freeze({ lLeg: [0.95, 1.48], rLeg: [-0.28, 1.32], bob: 0.52, leanBias: 0.06 }),
  lean_wall: Object.freeze({ lLeg: [-0.18, 0.12], rLeg: [0.28, 0.24], bob: 0.06, leanBias: -0.14 }),
  crouch_hide: Object.freeze({ lLeg: [0.64, 1.24], rLeg: [0.44, 1.18], bob: 0.46, leanBias: 0.14 }),
  stumble_trip: Object.freeze({ lLeg: [-0.46, 0.35], rLeg: [0.58, 0.18], bob: 0.14, leanBias: 0.26 }),
  sit_floor_meditate: Object.freeze({ lLeg: [-0.92, -1.65], rLeg: [0.92, 1.65], bob: 0.68, leanBias: 0.0 }),
});

export const SUPPORTED_LOWER_STANCES = Object.freeze(Object.keys(LOWER_STANCES));

/**
 * 26 composable upper-body poses (Master Plan v4.1 §8.2: 13 Lower x 26 Upper = 338+ poses!).
 */
export const UPPER_POSES = Object.freeze({
  explain_open: Object.freeze({
    lean: 0.04, headTilt: -0.03, spineCurve: 0.04,
    lArm: [-0.58, -0.62, "open_palm"], rArm: [0.64, 0.58, "open_palm"],
  }),
  explain_point: Object.freeze({
    lean: 0.06, headTilt: -0.02, spineCurve: 0.03,
    lArm: [-0.22, -0.45, "hidden_pocket"], rArm: [1.38, 0.14, "point_index"],
  }),
  point_up_eureka: Object.freeze({
    lean: -0.02, headTilt: -0.07, spineCurve: 0.06,
    lArm: [-0.28, -0.45, "relaxed_mitten"], rArm: [2.16, 0.26, "point_up"],
  }),
  stamp_slam: Object.freeze({
    lean: 0.14, headTilt: 0.08, spineCurve: -0.05,
    lArm: [-0.36, -0.52, "open_palm"], rArm: [0.95, 0.82, "fist_grip"],
  }),
  desk_lean: Object.freeze({
    lean: 0.11, headTilt: 0.04, spineCurve: -0.03,
    lArm: [-0.45, -0.42, "open_palm"], rArm: [0.45, 0.42, "open_palm"],
  }),
  open_ledger: Object.freeze({
    lean: 0.06, headTilt: 0.07, spineCurve: -0.02,
    lArm: [-0.32, -0.82, "open_palm"], rArm: [0.36, 0.86, "writing_pen"],
  }),
  write_board: Object.freeze({
    lean: 0.05, headTilt: -0.04, spineCurve: 0.02,
    lArm: [-0.22, -0.36, "hidden_pocket"], rArm: [1.72, 0.48, "writing_pen"],
  }),
  type_laptop: Object.freeze({
    lean: 0.12, headTilt: 0.12, spineCurve: -0.05,
    lArm: [0.45, 0.92, "open_palm"], rArm: [0.62, 0.88, "open_palm"],
  }),
  hold_phone: Object.freeze({
    lean: 0.06, headTilt: 0.14, spineCurve: -0.03,
    lArm: [-0.15, -0.25, "relaxed_mitten"], rArm: [0.68, 1.15, "fist_grip"],
  }),
  drink_coffee: Object.freeze({
    lean: -0.02, headTilt: -0.05, spineCurve: 0.02,
    lArm: [-0.18, -0.35, "hidden_pocket"], rArm: [0.85, 1.52, "fist_grip"],
  }),
  facepalm: Object.freeze({
    lean: 0.09, headTilt: 0.18, spineCurve: -0.06,
    lArm: [-0.16, -0.2, "relaxed_mitten"], rArm: [1.55, 1.55, "open_palm"],
  }),
  hands_on_head: Object.freeze({
    lean: -0.06, headTilt: -0.06, spineCurve: -0.04,
    lArm: [-2.18, 1.38, "open_palm"], rArm: [2.18, -1.38, "open_palm"],
  }),
  arms_crossed: Object.freeze({
    lean: -0.05, headTilt: -0.05, spineCurve: 0.05,
    lArm: [0.35, -1.65, "relaxed_mitten"], rArm: [-0.35, 1.65, "relaxed_mitten"],
  }),
  shrug: Object.freeze({
    lean: 0.0, headTilt: 0.12, spineCurve: 0.01,
    lArm: [-0.72, -1.22, "palm_out_shrug"], rArm: [0.72, 1.22, "palm_out_shrug"],
  }),
  thinking_chin: Object.freeze({
    lean: 0.03, headTilt: -0.06, spineCurve: -0.01,
    lArm: [0.22, -1.28, "relaxed_mitten"], rArm: [1.18, 1.48, "chin_think"],
  }),
  whisper_cup: Object.freeze({
    lean: 0.16, headTilt: 0.05, spineCurve: -0.04,
    lArm: [-0.2, -0.3, "relaxed_mitten"], rArm: [1.12, 1.45, "open_palm"],
  }),
  megaphone_shout: Object.freeze({
    lean: -0.06, headTilt: -0.08, spineCurve: 0.07,
    lArm: [-0.42, -0.68, "fist_pump"], rArm: [1.28, 1.05, "fist_grip"],
  }),
  mic_drop: Object.freeze({
    lean: -0.05, headTilt: -0.06, spineCurve: 0.06,
    lArm: [-0.22, -0.35, "hidden_pocket"], rArm: [1.32, 0.18, "open_palm"],
  }),
  golf_swing: Object.freeze({
    lean: 0.15, headTilt: 0.09, spineCurve: -0.04,
    lArm: [0.85, 0.25, "fist_grip"], rArm: [1.02, 0.35, "fist_grip"],
  }),
  lift_heavy: Object.freeze({
    lean: -0.04, headTilt: -0.05, spineCurve: 0.05,
    lArm: [-2.12, 0.45, "two_hand_carry"], rArm: [2.12, -0.45, "two_hand_carry"],
  }),
  carry_box: Object.freeze({
    lean: -0.04, headTilt: 0.02, spineCurve: 0.02,
    lArm: [0.58, 1.08, "two_hand_carry"], rArm: [0.68, 1.02, "two_hand_carry"],
  }),
  handshake: Object.freeze({
    lean: 0.08, headTilt: 0.02, spineCurve: 0.02,
    lArm: [-0.15, -0.2, "relaxed_mitten"], rArm: [1.05, 0.25, "open_palm"],
  }),
  high_five: Object.freeze({
    lean: -0.02, headTilt: -0.05, spineCurve: 0.06,
    lArm: [-0.22, -0.32, "relaxed_mitten"], rArm: [2.05, 0.32, "open_palm"],
  }),
  shield_block: Object.freeze({
    lean: -0.1, headTilt: 0.03, spineCurve: -0.03,
    lArm: [-0.55, -0.7, "fist_grip"], rArm: [1.18, 0.68, "fist_grip"],
  }),
  bow_respect: Object.freeze({
    lean: 0.42, headTilt: 0.22, spineCurve: -0.12,
    lArm: [0.12, 0.22, "relaxed_mitten"], rArm: [0.16, 0.22, "relaxed_mitten"],
  }),
  cheer_arms_up: Object.freeze({
    lean: -0.04, headTilt: -0.1, spineCurve: 0.08,
    lArm: [-2.02, -0.18, "fist_pump"], rArm: [2.02, 0.18, "fist_pump"],
  }),
});

export const SUPPORTED_UPPER_POSES = Object.freeze(Object.keys(UPPER_POSES));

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
 * Evaluate dynamic leg cycle for `walk`, `run`, or `sneak_tiptoe` lower stances.
 */
function resolveLowerStance(lowerName, timeMs) {
  const key = safeString(lowerName, "stand_confident").toLowerCase();
  const stance = Object.hasOwn(LOWER_STANCES, key)
    ? LOWER_STANCES[key]
    : LOWER_STANCES.stand_confident;
  if (!stance.dynamic) {
    return {
      lLeg: [...stance.lLeg],
      rLeg: [...stance.rLeg],
      bob: stance.bob,
      leanBias: stance.leanBias,
    };
  }
  const isRun = stance.dynamic === "run";
  const isSneak = stance.dynamic === "sneak";
  const freq = isRun ? 3.2 : isSneak ? 1.15 : 1.9;
  const phase = (timeMs / 1000) * Math.PI * 2 * freq;
  const swing = Math.sin(phase);
  const liftL = Math.max(0, Math.cos(phase));
  const liftR = Math.max(0, -Math.cos(phase));
  const legAmp = isRun ? 0.56 : isSneak ? 0.24 : 0.34;
  const kneeAmp = isRun ? 0.78 : isSneak ? 0.62 : 0.38;
  return {
    lLeg: [swing * legAmp, liftL * kneeAmp + (isSneak ? 0.28 : 0)],
    rLeg: [-swing * legAmp, liftR * kneeAmp + (isSneak ? 0.28 : 0)],
    bob: stance.bob + Math.abs(Math.sin(phase)) * (isRun ? 0.12 : isSneak ? 0.04 : 0.05),
    leanBias: stance.leanBias,
  };
}

/**
 * Synthesize any of the 13 Lower Stances x 26 Upper Poses (338+ combinations!) cleanly.
 *
 * @param {string} lowerStanceName
 * @param {string} upperPoseName
 * @param {number} [timeMs=0]
 */
export function composeBodyPose(lowerStanceName, upperPoseName, timeMs = 0) {
  const lower = resolveLowerStance(lowerStanceName, timeMs);
  const uKey = safeString(upperPoseName, "explain_open").toLowerCase();
  const upper = Object.hasOwn(UPPER_POSES, uKey)
    ? UPPER_POSES[uKey]
    : Object.hasOwn(KEY_POSES, uKey)
      ? KEY_POSES[uKey]
      : UPPER_POSES.explain_open;
  return {
    lean: finiteClamp(upper.lean + lower.leanBias * 0.65, -0.55, 0.65, upper.lean),
    headTilt: upper.headTilt,
    bob: lower.bob,
    spineCurve: upper.spineCurve,
    lArm: [...upper.lArm],
    rArm: [...upper.rArm],
    lLeg: lower.lLeg,
    rLeg: lower.rLeg,
  };
}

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
 * Resolve a named key pose, `lower+upper` composite syntax, or walk/run procedural cycle at `timeMs`.
 * @param {string} poseName
 * @param {number} timeMs
 */
function resolveNamedPose(poseName, timeMs) {
  const rawKey = safeString(poseName, "idle_confident").toLowerCase();
  if (rawKey.includes("+")) {
    const [low, up] = rawKey.split("+", 2);
    return composeBodyPose(low, up, timeMs);
  }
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
  if (Object.hasOwn(KEY_POSES, key)) {
    return KEY_POSES[key];
  }
  if (Object.hasOwn(UPPER_POSES, key)) {
    return composeBodyPose("stand_confident", key, timeMs);
  }
  if (Object.hasOwn(LOWER_STANCES, key)) {
    return composeBodyPose(key, "explain_open", timeMs);
  }
  return KEY_POSES.idle_confident;
}

/**
 * Pick the first array-valued author keyframe track from flat actor config keys or nested `keyframes`.
 *
 * @param {Record<string, unknown>} cfg
 * @param {Record<string, unknown>} nestedKfs
 * @param {string[]} flatKeys
 * @param {string[]} nestedKeys
 * @returns {unknown[] | null}
 */
function pickAuthorTrack(cfg, nestedKfs, flatKeys, nestedKeys) {
  for (let i = 0; i < flatKeys.length; i += 1) {
    const val = cfg[flatKeys[i]];
    if (Array.isArray(val)) {
      return val;
    }
  }
  for (let i = 0; i < nestedKeys.length; i += 1) {
    const val = nestedKfs[nestedKeys[i]];
    if (Array.isArray(val)) {
      return val;
    }
  }
  return null;
}

/**
 * Merge load-time macro channel keyframes with author-specified keyframes.
 *
 * Precedence & budget invariants:
 *   - Author keyframes ALWAYS come after macro keyframes so author entries win at identical `t_ms`.
 *   - Author relative anchors (`after_prev_ms` / `after_id`) resolve strictly within the author track.
 *   - When `macroTrack` + `authorTrack` exceeds `LIMITS.MAX_KEYFRAMES` (64), ALL `authorTrack`
 *     entries (up to 64) are preserved first and the remaining budget is filled from `macroTrack`
 *     (skipping macro entries already overridden at an exact author timestamp).
 *
 * @param {readonly Record<string, unknown>[] | null | undefined} macroTrack
 * @param {unknown[] | null | undefined} authorTrack
 * @param {{ durationMs?: number, wordTimeline?: unknown, beatStartMs?: number }} anchorOpts
 * @param {Record<string, unknown> | null} [baselineEntry=null]
 */
function mergeChannelKeyframes(macroTrack, authorTrack, anchorOpts, baselineEntry = null) {
  const hasMacro = Array.isArray(macroTrack) && macroTrack.length > 0;
  const hasAuthor = Array.isArray(authorTrack) && authorTrack.length > 0;
  if (!hasMacro && !hasAuthor) {
    return null;
  }
  if (!hasMacro) {
    return authorTrack;
  }
  const maxCap = LIMITS.MAX_KEYFRAMES;
  if (!hasAuthor) {
    const firstMacroT = Number(macroTrack[0]?.t_ms ?? 0);
    if (baselineEntry && firstMacroT > 0) {
      return [baselineEntry, ...macroTrack.slice(0, Math.max(0, maxCap - 1))];
    }
    return macroTrack.slice(0, maxCap);
  }
  const resolvedAuthor = resolveKeyframeTimeline(authorTrack, anchorOpts);
  const bakedAuthor = resolvedAuthor.slice(0, maxCap).map((entry) => ({
    ...entry.data,
    t_ms: entry.t_ms,
    value: entry.value,
    ease: entry.ease,
    hold: entry.hold,
  }));

  const remainingBudget = Math.max(0, maxCap - bakedAuthor.length);
  if (remainingBudget === 0) {
    return bakedAuthor;
  }

  const authorTimes = new Set();
  for (let i = 0; i < bakedAuthor.length; i += 1) {
    authorTimes.add(Number(bakedAuthor[i].t_ms));
  }
  const unshadowedMacro = [];
  for (let i = 0; i < macroTrack.length; i += 1) {
    const entry = macroTrack[i];
    if (!authorTimes.has(Number(entry?.t_ms))) {
      unshadowedMacro.push(entry);
    }
  }

  const firstMacroT = unshadowedMacro.length > 0 ? Number(unshadowedMacro[0]?.t_ms ?? 0) : Infinity;
  const firstAuthorT = bakedAuthor.length > 0 ? Number(bakedAuthor[0].t_ms ?? 0) : Infinity;
  const earliestT = Math.min(firstMacroT, firstAuthorT);
  const needsBaseline = Boolean(baselineEntry && earliestT > 0 && remainingBudget > 0);
  const macroBudget = Math.max(0, remainingBudget - (needsBaseline ? 1 : 0));
  const keptMacro = unshadowedMacro.slice(0, macroBudget);

  if (needsBaseline) {
    return [baselineEntry, ...keptMacro, ...bakedAuthor];
  }
  return [...keptMacro, ...bakedAuthor];
}

/**
 * Unified discrete channel evaluator: picks author keyframes, merges with macro track,
 * evaluates with `evaluateDiscreteTrack`, and consistently supports explicit-empty `""` clearing.
 *
 * @param {{
 *   cfg: Record<string, unknown>,
 *   nestedKfs: Record<string, unknown>,
 *   flatKeys: string[],
 *   nestedKeys: string[],
 *   macroTrack?: readonly Record<string, unknown>[] | null,
 *   defaultValue: string,
 *   field: string,
 *   altFields?: string[],
 *   timeMs: number,
 *   anchorOpts: Record<string, unknown>,
 *   transitionMs?: number,
 *   allowExplicitEmpty?: boolean,
 * }} opts
 */
function evaluateMergedDiscreteChannel({
  cfg,
  nestedKfs,
  flatKeys,
  nestedKeys,
  macroTrack = null,
  defaultValue,
  field,
  altFields = [],
  timeMs,
  anchorOpts,
  transitionMs = 0,
  allowExplicitEmpty = true,
}) {
  const authorTrack = pickAuthorTrack(cfg, nestedKfs, flatKeys, nestedKeys);
  const source = mergeChannelKeyframes(macroTrack, authorTrack, anchorOpts, {
    t_ms: 0,
    [field]: defaultValue,
    value: defaultValue,
    hold: true,
  });
  if (!source) {
    return {
      value: defaultValue,
      prevValue: defaultValue,
      transitionProgress: 1,
      hold: true,
      keyframeIndex: -1,
      activeData: Object.create(null),
      explicitEmpty: false,
    };
  }
  const track = evaluateDiscreteTrack(source, timeMs, defaultValue, {
    ...anchorOpts,
    field,
    transitionMs,
  });
  const activeData =
    track.keyframeIndex >= 0 ? safePlainObject(track.activeData) : Object.create(null);

  let explicitEmpty = false;
  if (allowExplicitEmpty && track.keyframeIndex >= 0) {
    if (activeData[field] === "" || activeData.value === "") {
      explicitEmpty = true;
    } else {
      for (let i = 0; i < altFields.length; i += 1) {
        if (activeData[altFields[i]] === "") {
          explicitEmpty = true;
          break;
        }
      }
    }
  }

  let value = explicitEmpty ? "" : track.value;
  if (!explicitEmpty && !value && altFields.length > 0) {
    for (let i = 0; i < altFields.length; i += 1) {
      const altVal = safeString(activeData[altFields[i]], "");
      if (altVal) {
        value = altVal;
        break;
      }
    }
  }
  if (!explicitEmpty && !value) {
    value = defaultValue;
  }

  return {
    ...track,
    value,
    activeData,
    explicitEmpty,
  };
}

const GAZE_DIRECTION_SHORTHANDS = Object.freeze({
  left: Object.freeze([-0.52, 0]),
  right: Object.freeze([0.52, 0]),
  up: Object.freeze([0, -0.34]),
  down: Object.freeze([0, 0.34]),
  up_left: Object.freeze([-0.44, -0.28]),
  up_right: Object.freeze([0.44, -0.28]),
  down_left: Object.freeze([-0.44, 0.28]),
  down_right: Object.freeze([0.44, 0.28]),
  center: Object.freeze([0, 0]),
  camera: Object.freeze([0, 0]),
});

/**
 * Coerce a 2D gaze keyframe list (string shorthands, `{ x, y }` object, flat `x`/`y`/`gaze_x`/`gaze_y`,
 * or legacy scalar X) into bounded `{ x ∈ [-0.62, 0.62], y ∈ [-0.45, 0.45], value: x, _release }` entries.
 *
 * @param {unknown} rawList
 */
function normalizeGazeKeyframes(rawList) {
  if (!Array.isArray(rawList) || rawList.length === 0) {
    return null;
  }
  return rawList.map((item) => {
    const raw = safePlainObject(item);
    const candidate = raw.value ?? raw.gaze ?? raw.direction;
    let isRelease = raw.release === true || raw.value === null;
    let numX = 0;
    let numY = 0;

    if (typeof candidate === "string") {
      const lowered = candidate.trim().toLowerCase();
      if (lowered === "auto" || lowered === "release" || lowered === "none") {
        isRelease = true;
      } else if (Object.hasOwn(GAZE_DIRECTION_SHORTHANDS, lowered)) {
        const pair = GAZE_DIRECTION_SHORTHANDS[lowered];
        numX = pair[0];
        numY = pair[1];
      } else {
        numX = finiteClamp(lowered, -0.62, 0.62, 0);
      }
    } else if (candidate && typeof candidate === "object" && !Array.isArray(candidate)) {
      const objVal = safePlainObject(candidate);
      numX = finiteClamp(objVal.x ?? objVal.gaze_x ?? 0, -0.62, 0.62, 0);
      numY = finiteClamp(objVal.y ?? objVal.gaze_y ?? 0, -0.45, 0.45, 0);
    } else if (candidate !== undefined && candidate !== null) {
      numX = finiteClamp(candidate, -0.62, 0.62, 0);
    }

    const explicitX = raw.target_gaze_x ?? raw.gaze_x ?? raw.x;
    if (explicitX !== undefined && explicitX !== null) {
      numX = finiteClamp(explicitX, -0.62, 0.62, numX);
    }
    const explicitY = raw.target_gaze_y ?? raw.gaze_y ?? raw.y;
    if (explicitY !== undefined && explicitY !== null) {
      numY = finiteClamp(explicitY, -0.45, 0.45, numY);
    }

    return { ...raw, x: numX, y: numY, value: numX, _release: isRelease };
  });
}

/**
 * Check whether `timeMs` falls inside any compiled macro `[startMs, endMs]` gaze window.
 *
 * @param {number} timeMs
 * @param {readonly { startMs: number, endMs: number }[] | null | undefined} windows
 * @returns {boolean}
 */
function isTimeInGazeWindows(timeMs, windows) {
  if (!Array.isArray(windows) || windows.length === 0) {
    return false;
  }
  for (let i = 0; i < windows.length; i += 1) {
    const w = windows[i];
    if (timeMs >= Number(w.startMs) && timeMs <= Number(w.endMs)) {
      return true;
    }
  }
  return false;
}

function roundGazeCoord(val) {
  const n = Number(val.toFixed(4));
  return Math.abs(n) < 1e-9 ? 0 : n;
}

function evaluatePoseSample(
  cfg,
  nestedKfs,
  steppedLocalMs,
  durationMs,
  fps,
  overshootBoost = 0,
  macroTracks = null,
  anchorOpts = {},
) {
  const authorLowerKf = pickAuthorTrack(cfg, nestedKfs, ["lower_stance_keyframes"], ["lower_stance"]);
  const authorUpperKf = pickAuthorTrack(cfg, nestedKfs, ["upper_pose_keyframes"], ["upper_pose"]);
  const defaultLower = safeString(cfg.lower_stance, "stand_confident");
  const defaultUpper = safeString(cfg.upper_pose, "explain_open");
  const lowerKfSource = mergeChannelKeyframes(macroTracks?.lower_stance, authorLowerKf, anchorOpts, {
    t_ms: 0,
    lower_stance: defaultLower,
    value: defaultLower,
    hold: true,
  });
  const upperKfSource = mergeChannelKeyframes(macroTracks?.upper_pose, authorUpperKf, anchorOpts, {
    t_ms: 0,
    upper_pose: defaultUpper,
    value: defaultUpper,
    hold: true,
  });
  const hasComposable = Boolean(
    cfg.lower_stance || cfg.upper_pose || lowerKfSource || upperKfSource,
  );
  const transitionMs = finiteClamp(cfg.pose_transition_ms ?? 200, 0, 1000, 200);
  const trackOpts = {
    ...anchorOpts,
    durationMs,
    fps,
    wordTimeline: anchorOpts.wordTimeline ?? null,
    beatStartMs: anchorOpts.beatStartMs ?? 0,
  };

  if (hasComposable) {
    const lowTrack = evaluateDiscreteTrack(lowerKfSource, steppedLocalMs, defaultLower, {
      ...trackOpts,
      field: "lower_stance",
      transitionMs,
    });
    const upTrack = evaluateDiscreteTrack(upperKfSource, steppedLocalMs, defaultUpper, {
      ...trackOpts,
      field: "upper_pose",
      transitionMs,
    });
    const applyOvershoot = (p) =>
      overshootBoost > 0 && p > 0.35 && p < 0.999
        ? Math.min(1.26, p + Math.sin(p * Math.PI) * overshootBoost)
        : p;
    const lowProg = applyOvershoot(lowTrack.transitionProgress);
    const upProg = applyOvershoot(upTrack.transitionProgress);
    const fromLow = composeBodyPose(lowTrack.prevValue, upTrack.value, steppedLocalMs);
    const toLow = composeBodyPose(lowTrack.value, upTrack.value, steppedLocalMs);
    const lowMixed = mixKeyPoses(fromLow, toLow, lowProg);
    const fromUp = composeBodyPose(lowTrack.value, upTrack.prevValue, steppedLocalMs);
    const upMixed = mixKeyPoses(fromUp, toLow, upProg);
    const pose = {
      ...upMixed,
      lLeg: lowMixed.lLeg,
      rLeg: lowMixed.rLeg,
      bob: lowMixed.bob,
      lean: upMixed.lean + (lowMixed.lean - toLow.lean),
    };
    const lowSmearing =
      lowTrack.value !== lowTrack.prevValue && lowProg > 0.15 && lowProg < 0.72 && !lowTrack.hold;
    const upSmearing =
      upTrack.value !== upTrack.prevValue && upProg > 0.15 && upProg < 0.72 && !upTrack.hold;
    return {
      poseName: `${lowTrack.value}+${upTrack.value}`,
      lowerStance: lowTrack.value,
      upperPose: upTrack.value,
      pose,
      isSmearing: lowSmearing || upSmearing,
    };
  }

  const poseKfSource = pickAuthorTrack(cfg, nestedKfs, ["pose_keyframes"], ["pose"]);
  const defaultPose = safeString(cfg.pose, "idle_confident");
  const poseTrack = evaluateDiscreteTrack(poseKfSource, steppedLocalMs, defaultPose, {
    ...trackOpts,
    field: "pose",
    transitionMs,
  });
  const poseFrom = resolveNamedPose(poseTrack.prevValue, steppedLocalMs);
  const poseTo = resolveNamedPose(poseTrack.value, steppedLocalMs);
  let prog = poseTrack.transitionProgress;
  if (overshootBoost > 0 && poseTrack.value !== poseTrack.prevValue && prog > 0.35 && prog < 0.999) {
    prog = Math.min(1.26, prog + Math.sin(prog * Math.PI) * overshootBoost);
  }
  const pose = mixKeyPoses(poseFrom, poseTo, prog);
  const isSmearing =
    poseTrack.value !== poseTrack.prevValue &&
    poseTrack.transitionProgress > 0.15 &&
    poseTrack.transitionProgress < 0.72 &&
    !poseTrack.hold;
  return {
    poseName: poseTrack.value,
    lowerStance: null,
    upperPose: null,
    pose,
    isSmearing,
  };
}

function evaluateActorXAt(
  cfg,
  transformKfSource,
  tMs,
  durationMs,
  fps,
  defaultX,
  defaultY,
  defaultScale,
  anchorOpts = {},
) {
  const tr = evaluateObjectTrack(
    transformKfSource,
    tMs,
    { x: defaultX, y: defaultY, scale: defaultScale },
    {
      ...anchorOpts,
      durationMs,
      fps,
      wordTimeline: anchorOpts.wordTimeline ?? null,
      beatStartMs: anchorOpts.beatStartMs ?? 0,
      bounds: { x: [0.05, 0.95], y: [0.2, 0.96], scale: [0.4, 2.2] },
    },
  );
  let xNorm = Number(tr.x);
  const pathCfg = safePlainObject(cfg.path);
  if (pathCfg.from_x !== undefined && pathCfg.to_x !== undefined) {
    const px0 = finiteClamp(pathCfg.from_x, 0.05, 0.95, defaultX);
    const px1 = finiteClamp(pathCfg.to_x, 0.05, 0.95, defaultX);
    const ps = finiteClamp(pathCfg.start_ms ?? 0, 0, durationMs, 0);
    const pe = finiteClamp(pathCfg.end_ms ?? durationMs, ps + 1, durationMs, durationMs);
    const u = locomotionRamp(tMs, ps, pe, finiteClamp(pathCfg.ramp ?? 0.14, 0.05, 0.45, 0.14));
    xNorm = px0 + (px1 - px0) * u;
  }
  return { xNorm, yNorm: Number(tr.y), scale: Number(tr.scale) };
}

/**
 * Evaluate an actor's full 11-channel keyframed pose (legacy or composable 13x26), expression,
 * gaze override, photo overlay, per-hand overrides, two-hand IK gesture, D4b aura, load-time
 * acting macros, behavior FSM, stateless `f(t-45ms)` secondary follow-through, prop, and breathing.
 *
 * @param {object} actorCfg
 * @param {{
 *   localTimeMs: number,
 *   bundleClockMs: number,
 *   durationMs: number,
 *   fps?: number,
 *   seed?: number,
 *   isSpeaking?: boolean,
 *   speakerChangeMs?: number,
 *   wordTimeline?: unknown,
 *   words?: unknown,
 *   beatStartMs?: number,
 * }} timing
 */
export function evaluateActorKeyframes(actorCfg, timing) {
  const cfg = safePlainObject(actorCfg);
  const localTimeMs = Math.max(0, finiteClamp(timing?.localTimeMs ?? 0, 0, 3_600_000, 0));
  const bundleClockMs = Math.max(
    0,
    finiteClamp(timing?.bundleClockMs ?? localTimeMs, 0, 3_600_000, localTimeMs),
  );
  const durationMs = Math.max(1, finiteClamp(timing?.durationMs ?? 3000, 1, 3_600_000, 3000));
  const fps = finiteClamp(timing?.fps ?? 30, 1, 120, 30);
  const seed = Math.round(finiteClamp(timing?.seed ?? 42, -1e9, 1e9, 42));
  const wordTimeline = timing?.wordTimeline ?? timing?.words ?? null;
  const beatStartMs = Math.max(0, finiteClamp(timing?.beatStartMs ?? 0, 0, 3_600_000, 0));
  const anchorOpts = {
    durationMs,
    fps,
    wordTimeline,
    beatStartMs,
    ...(timing?.clockMode !== undefined ? { clockMode: timing.clockMode } : {}),
    ...(timing?.local !== undefined ? { local: timing.local } : {}),
  };

  // Accept optional pre-compiled `compiledMacros` to avoid duplicate per-actor compilation
  const compiledMacros =
    timing?.compiledMacros &&
    typeof timing.compiledMacros === "object" &&
    timing.compiledMacros.tracks
      ? timing.compiledMacros
      : compileActorMacros(actorCfg, {
          durationMs,
          wordTimeline,
          beatStartMs,
          actorX: cfg.x,
          ...(timing?.clockMode !== undefined ? { clockMode: timing.clockMode } : {}),
          ...(timing?.local !== undefined ? { local: timing.local } : {}),
        });
  const macroTracks = compiledMacros.tracks;

  // Optional stepped "on twos" cadence for authentic 2D character acting (while camera stays 30fps!)
  const charFps = finiteClamp(cfg.character_fps ?? 15, 6, 60, 15);
  const stepMs = (t) => (charFps < 30 ? Math.floor((t / 1000) * charFps) * (1000 / charFps) : t);
  const steppedLocalMs = stepMs(localTimeMs);

  // Optional 12-archetype behavioral FSM (pure stateless f(bundleClockMs, seed))
  const rawBehavior = safeString(cfg.behavior ?? cfg.behavior_archetype, "").toLowerCase();
  const behaviorProfile = resolveBehaviorProfile(rawBehavior);
  const behaviorState = behaviorProfile
    ? evaluateBehaviorState(behaviorProfile.id, {
        bundleClockMs,
        seed,
        isSpeaking: Boolean(timing?.isSpeaking ?? cfg.is_speaking),
        speakerChangeMs: finiteClamp(timing?.speakerChangeMs ?? 0, 0, 3_600_000, 0),
        intensity: finiteClamp(cfg.behavior_intensity ?? 1.0, 0, 2.0, 1.0),
      })
    : null;

  const nestedKfs = safePlainObject(cfg.keyframes);

  // 1. Pose-to-Pose or Composable 13x26 Pose Track (`upper_pose` + `lower_stance`)
  const primarySample = evaluatePoseSample(
    cfg,
    nestedKfs,
    steppedLocalMs,
    durationMs,
    fps,
    behaviorState ? behaviorState.overshootBoost : 0,
    macroTracks,
    anchorOpts,
  );
  const pose = primarySample.pose;

  // Optional per-hand overrides (`l_hand` / `r_hand` flat, keyframed, or macro-expanded)
  const defaultLHand = safeString(cfg.l_hand, "");
  const defaultRHand = safeString(cfg.r_hand, "");
  const lHandEval = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["l_hand_keyframes"],
    nestedKeys: ["l_hand"],
    macroTrack: macroTracks.l_hand,
    defaultValue: defaultLHand,
    field: "l_hand",
    timeMs: steppedLocalMs,
    anchorOpts,
  });
  const rHandEval = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["r_hand_keyframes"],
    nestedKeys: ["r_hand"],
    macroTrack: macroTracks.r_hand,
    defaultValue: defaultRHand,
    field: "r_hand",
    timeMs: steppedLocalMs,
    anchorOpts,
  });
  if (lHandEval.value) pose.lArm = [pose.lArm[0], pose.lArm[1], lHandEval.value];
  if (rHandEval.value) pose.rArm = [pose.rArm[0], pose.rArm[1], rHandEval.value];

  // 2. Stateless living breathing + optional Behavioral FSM micro-motion
  if (behaviorState) {
    pose.bob += behaviorState.breathBob;
    pose.headTilt += behaviorState.breathHeadTilt;
    pose.lean += behaviorState.weightShiftLean;
    pose.spineCurve += behaviorState.spineBias;
    pose.lArm = [
      pose.lArm[0] - behaviorState.breathArmSpread + behaviorState.fidgetRad * 0.5,
      pose.lArm[1],
      pose.lArm[2],
    ];
    pose.rArm = [
      pose.rArm[0] + behaviorState.breathArmSpread - behaviorState.fidgetRad * 0.5,
      pose.rArm[1],
      pose.rArm[2],
    ];
  } else {
    // 100% preserved default Wave 5 breathing (0.35 Hz harmonic)
    const breathPhase = (bundleClockMs / 1000) * Math.PI * 2 * 0.35 + (seed % 31) * 0.21;
    const breathWave = Math.sin(breathPhase) + 0.14 * Math.sin(2 * breathPhase - 0.55);
    const breathWeight = finiteClamp(cfg.breath_weight ?? 0.55, 0, 1.5, 0.55);
    pose.bob += -0.014 * breathWave * breathWeight;
    pose.headTilt += -0.012 * breathWave * breathWeight;
    pose.lArm = [pose.lArm[0] - 0.018 * breathWave * breathWeight, pose.lArm[1], pose.lArm[2]];
    pose.rArm = [pose.rArm[0] + 0.018 * breathWave * breathWeight, pose.rArm[1], pose.rArm[2]];
  }

  // 3. Face / Emotion / EyeStyle / 2D Gaze / VFX / Aura / IK Gesture / Photo Overlay / Prop Tracks
  const defaultEmotion = safeString(
    cfg.emotion,
    behaviorState ? behaviorState.defaultExpression : "neutral",
  );
  const faceEval = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["face_keyframes"],
    nestedKeys: ["face", "emotion"],
    macroTrack: macroTracks.face,
    defaultValue: defaultEmotion,
    field: "emotion",
    timeMs: steppedLocalMs,
    anchorOpts,
    allowExplicitEmpty: false,
  });
  const activeFaceKf = faceEval.activeData;
  const emotion = faceEval.value || defaultEmotion;

  const eyeStyleFallback = safeString(activeFaceKf.eye_style ?? cfg.eye_style, "");
  const eyeStyle = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["eye_style_keyframes"],
    nestedKeys: ["eye_style"],
    defaultValue: eyeStyleFallback,
    field: "eye_style",
    timeMs: steppedLocalMs,
    anchorOpts,
  }).value;

  // Channel 5: 2D Gaze override (`x ∈ [-0.62, 0.62]`, `y ∈ [-0.45, 0.45]` or null when inactive)
  // Macro-only gaze is strictly gated to compiled `gazeWindows` so it releases cleanly outside `[startMs, endMs]`.
  const rawAuthorGazeKf = pickAuthorTrack(cfg, nestedKfs, ["gaze_keyframes"], ["gaze"]);
  const authorGazeKf = normalizeGazeKeyframes(rawAuthorGazeKf);
  const hasAuthorGaze = Boolean(authorGazeKf && authorGazeKf.length > 0);
  const macroGazeKf = normalizeGazeKeyframes(macroTracks.gaze);
  const hasMacroGaze = Boolean(macroGazeKf && macroGazeKf.length > 0);

  let gazeOverride = null;
  let gazeOverrideY = null;
  let gazeTarget = null;
  if (hasAuthorGaze || hasMacroGaze) {
    const macroGazeActive =
      hasMacroGaze &&
      (Array.isArray(compiledMacros.gazeWindows) && compiledMacros.gazeWindows.length > 0
        ? isTimeInGazeWindows(localTimeMs, compiledMacros.gazeWindows)
        : localTimeMs >= Number(macroGazeKf[0]?.t_ms ?? 0));

    if (hasAuthorGaze || macroGazeActive) {
      const gazeKfSource = mergeChannelKeyframes(
        macroGazeActive ? macroGazeKf : null,
        authorGazeKf,
        anchorOpts,
      );
      if (gazeKfSource) {
        const evaluatedGaze = evaluateObjectTrack(
          gazeKfSource,
          localTimeMs,
          { x: 0, y: 0, _release: false },
          {
            ...anchorOpts,
            bounds: { x: [-0.62, 0.62], y: [-0.45, 0.45] },
          },
        );
        if (evaluatedGaze._release !== true) {
          gazeOverride = roundGazeCoord(Number(evaluatedGaze.x));
          gazeOverrideY = roundGazeCoord(Number(evaluatedGaze.y));
          gazeTarget = { x: gazeOverride, y: gazeOverrideY };
        }
      }
    }
  }

  const vfxFallback = safeString(activeFaceKf.vfx ?? cfg.vfx, "");
  const vfx = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["vfx_keyframes"],
    nestedKeys: ["vfx"],
    macroTrack: macroTracks.vfx,
    defaultValue: vfxFallback,
    field: "vfx",
    timeMs: steppedLocalMs,
    anchorOpts,
  }).value;

  const defaultAura = resolveAuraSpec(cfg.aura ?? cfg.aura_preset).id;
  const auraEval = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["aura_keyframes"],
    nestedKeys: ["aura"],
    macroTrack: macroTracks.aura,
    defaultValue: defaultAura,
    field: "aura",
    timeMs: steppedLocalMs,
    anchorOpts,
  });
  const aura = resolveAuraSpec(auraEval.explicitEmpty ? "none" : auraEval.value || "none").id;

  const defaultIk = safeString(cfg.ik_gesture, "").toLowerCase();
  const ikGesture = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["ik_gesture_keyframes"],
    nestedKeys: ["ik_gesture"],
    defaultValue: defaultIk,
    field: "ik_gesture",
    timeMs: steppedLocalMs,
    anchorOpts,
  }).value;

  // Channel 11: Photo Overlay Track (`photo_overlay_keyframes` / `keyframes.photo_overlay`)
  const defaultPhotoOverlay = safeString(cfg.photo_overlay, "");
  const photoOverlayEval = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["photo_overlay_keyframes"],
    nestedKeys: ["photo_overlay"],
    macroTrack: macroTracks.photo_overlay,
    defaultValue: defaultPhotoOverlay,
    field: "photo_overlay",
    altFields: ["overlay_id"],
    timeMs: steppedLocalMs,
    anchorOpts,
  });
  const photoOverlay = photoOverlayEval.explicitEmpty ? null : photoOverlayEval.value || null;

  // 4. Hand Prop Keyframe Track
  const defaultProp = safeString(cfg.prop, "");
  const propEval = evaluateMergedDiscreteChannel({
    cfg,
    nestedKfs,
    flatKeys: ["prop_keyframes"],
    nestedKeys: ["prop"],
    macroTrack: macroTracks.prop,
    defaultValue: defaultProp,
    field: "prop",
    timeMs: steppedLocalMs,
    anchorOpts,
  });
  const activePropKf = propEval.activeData;
  const prop = propEval.explicitEmpty ? "" : propEval.value;
  const propHand =
    safeString(activePropKf.hand ?? cfg.prop_hand, "right").toLowerCase() === "left"
      ? "left"
      : "right";
  const propLabel = safeString(activePropKf.label ?? cfg.prop_label, "");

  // 5. Actor Position / Walk Path Keyframe Track (`x_norm`, `y_norm`, `scale`)
  const defaultX = finiteClamp(cfg.x ?? 0.5, 0.05, 0.95, 0.5);
  const defaultY = finiteClamp(cfg.y ?? 0.72, 0.2, 0.96, 0.72);
  const defaultScale = finiteClamp(cfg.scale ?? 1.0, 0.4, 2.2, 1.0);
  const authorTransformKf = pickAuthorTrack(cfg, nestedKfs, ["transform_keyframes"], ["transform"]);
  const transformKfSource = mergeChannelKeyframes(
    macroTracks.transform,
    authorTransformKf,
    anchorOpts,
  );
  const curPos = evaluateActorXAt(
    cfg,
    transformKfSource,
    localTimeMs,
    durationMs,
    fps,
    defaultX,
    defaultY,
    defaultScale,
    anchorOpts,
  );
  const hasExplicitY =
    (cfg.y !== undefined && cfg.y !== null && Number.isFinite(Number(cfg.y))) ||
    Boolean(
      Array.isArray(transformKfSource) &&
        transformKfSource.some(
          (kf) => kf && typeof kf === "object" && kf.y !== undefined && kf.y !== null,
        ),
    );

  // 6. Stateless Secondary Follow-Through `f(t - 45ms)` (0 mutable state, 100% Seek Parity, smooth across 15fps!)
  const laggedLocalMs = Math.max(0, localTimeMs - FOLLOW_THROUGH_DELAY_MS);
  const dtFollowSec = (localTimeMs - laggedLocalMs) / 1000;
  const smoothCurPose = evaluatePoseSample(
    cfg,
    nestedKfs,
    localTimeMs,
    durationMs,
    fps,
    0,
    macroTracks,
    anchorOpts,
  ).pose;
  const laggedPose = evaluatePoseSample(
    cfg,
    nestedKfs,
    laggedLocalMs,
    durationMs,
    fps,
    0,
    macroTracks,
    anchorOpts,
  ).pose;
  const laggedPos = evaluateActorXAt(
    cfg,
    transformKfSource,
    laggedLocalMs,
    durationMs,
    fps,
    defaultX,
    defaultY,
    defaultScale,
    anchorOpts,
  );
  const velocityX = dtFollowSec > 1e-4 ? (curPos.xNorm - laggedPos.xNorm) / dtFollowSec : 0;
  const lagLean = smoothCurPose.lean - laggedPose.lean;
  const lagHeadTilt = smoothCurPose.headTilt - laggedPose.headTilt;
  const lagBob = smoothCurPose.bob - laggedPose.bob;
  const swayRad = finiteClamp(-velocityX * 0.42 - lagLean * 1.45, -0.42, 0.42, 0);

  return {
    poseName: primarySample.poseName,
    lowerStance: primarySample.lowerStance,
    upperPose: primarySample.upperPose,
    pose,
    isSmearing: primarySample.isSmearing,
    emotion,
    eyeStyle,
    gazeOverride,
    gazeOverrideY,
    gazeTarget,
    photoOverlay,
    vfx,
    aura,
    ikGesture,
    appliedMacros: compiledMacros.appliedMacros,
    macroTactileImpacts: compiledMacros.tactileImpacts,
    macroFoleyMarkers: compiledMacros.foleyMarkers,
    behavior: behaviorState,
    secondaryFollowThrough: {
      delayMs: FOLLOW_THROUGH_DELAY_MS,
      swayRad: Number(swayRad.toFixed(5)),
      lagLean: Number(lagLean.toFixed(5)),
      lagHeadTilt: Number(lagHeadTilt.toFixed(5)),
      lagBob: Number(lagBob.toFixed(5)),
      velocityX: Number(velocityX.toFixed(5)),
    },
    prop,
    propHand,
    propLabel,
    xNorm: finiteClamp(
      curPos.xNorm + (behaviorState ? behaviorState.weightShiftX : 0),
      0.05,
      0.95,
      curPos.xNorm,
    ),
    yNorm: curPos.yNorm,
    hasExplicitY,
    actorScale: curPos.scale,
    facing: safeString(cfg.facing, "front").toLowerCase(),
  };
}
