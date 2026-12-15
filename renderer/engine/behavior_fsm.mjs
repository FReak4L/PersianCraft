/**
 * Stateless Deterministic Character Behavioral FSM (12 Archetypes, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4.1 §8.3 + v4.2 §18:
 *   - 12 continuous behavioral archetypes (`confident_ceo`, `nervous_rookie`, `skeptical_critic`,
 *     `hyped_youtuber`, `calm_professor`, `panicked_trader`, `sneaky_villain`, `exhausted_worker`,
 *     `attentive_listener`, `investigative_anchor`, `comedic_storyteller`, `tech_architect`)
 *   - Pure stateless `f(bundleClockMs, seed)` using SplitMix32 -> 100% Seek Parity, `< 0.012 ms/actor`
 *   - Drives breathing cadence (`0.22–0.65 Hz`), blink rate, weight shift, micro-fidget,
 *     pose overshoot, and `+160ms` listener reaction delay!
 */

import { finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

export const SUPPORTED_BEHAVIOR_ARCHETYPES = Object.freeze([
  "confident_ceo",
  "nervous_rookie",
  "skeptical_critic",
  "hyped_youtuber",
  "calm_professor",
  "panicked_trader",
  "sneaky_villain",
  "exhausted_worker",
  "attentive_listener",
  "investigative_anchor",
  "comedic_storyteller",
  "tech_architect",
]);

export const BEHAVIOR_ARCHETYPE_PROFILES = Object.freeze({
  confident_ceo: Object.freeze({
    id: "confident_ceo",
    breathHz: 0.28,
    breathAmp: 0.62,
    blinkPeriodMs: 4200,
    blinkJitterMs: 600,
    weightShiftHz: 0.16,
    weightShiftAmp: 0.018,
    fidgetIntensity: 0.012,
    spineBias: 0.045,
    poseOvershoot: 0.12,
    listenerReactionDelayMs: 160,
    defaultExpression: "smug_side_eye",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.1,
  }),
  nervous_rookie: Object.freeze({
    id: "nervous_rookie",
    breathHz: 0.56,
    breathAmp: 0.85,
    blinkPeriodMs: 2250,
    blinkJitterMs: 500,
    weightShiftHz: 0.44,
    weightShiftAmp: 0.036,
    fidgetIntensity: 0.068,
    spineBias: -0.04,
    poseOvershoot: 0.06,
    listenerReactionDelayMs: 140,
    defaultExpression: "awkward_sweat_smile",
    cpuCostMs: 0.012,
    cognitiveWeight: 0.15,
  }),
  skeptical_critic: Object.freeze({
    id: "skeptical_critic",
    breathHz: 0.3,
    breathAmp: 0.48,
    blinkPeriodMs: 4700,
    blinkJitterMs: 700,
    weightShiftHz: 0.14,
    weightShiftAmp: 0.014,
    fidgetIntensity: 0.018,
    spineBias: -0.015,
    poseOvershoot: 0.04,
    listenerReactionDelayMs: 210,
    defaultExpression: "skeptical_one_brow",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.1,
  }),
  hyped_youtuber: Object.freeze({
    id: "hyped_youtuber",
    breathHz: 0.52,
    breathAmp: 0.92,
    blinkPeriodMs: 2900,
    blinkJitterMs: 550,
    weightShiftHz: 0.58,
    weightShiftAmp: 0.048,
    fidgetIntensity: 0.055,
    spineBias: 0.055,
    poseOvershoot: 0.24,
    listenerReactionDelayMs: 120,
    defaultExpression: "excited",
    cpuCostMs: 0.012,
    cognitiveWeight: 0.2,
  }),
  calm_professor: Object.freeze({
    id: "calm_professor",
    breathHz: 0.24,
    breathAmp: 0.5,
    blinkPeriodMs: 4900,
    blinkJitterMs: 800,
    weightShiftHz: 0.11,
    weightShiftAmp: 0.012,
    fidgetIntensity: 0.01,
    spineBias: 0.02,
    poseOvershoot: 0.05,
    listenerReactionDelayMs: 190,
    defaultExpression: "neutral",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.1,
  }),
  panicked_trader: Object.freeze({
    id: "panicked_trader",
    breathHz: 0.65,
    breathAmp: 1.05,
    blinkPeriodMs: 2050,
    blinkJitterMs: 450,
    weightShiftHz: 0.72,
    weightShiftAmp: 0.052,
    fidgetIntensity: 0.095,
    spineBias: -0.055,
    poseOvershoot: 0.26,
    listenerReactionDelayMs: 115,
    defaultExpression: "panicked_wide",
    cpuCostMs: 0.012,
    cognitiveWeight: 0.2,
  }),
  sneaky_villain: Object.freeze({
    id: "sneaky_villain",
    breathHz: 0.26,
    breathAmp: 0.44,
    blinkPeriodMs: 5400,
    blinkJitterMs: 900,
    weightShiftHz: 0.18,
    weightShiftAmp: 0.022,
    fidgetIntensity: 0.032,
    spineBias: -0.065,
    poseOvershoot: 0.08,
    listenerReactionDelayMs: 220,
    defaultExpression: "smug_side_eye",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.15,
  }),
  exhausted_worker: Object.freeze({
    id: "exhausted_worker",
    breathHz: 0.22,
    breathAmp: 0.78,
    blinkPeriodMs: 3100,
    blinkJitterMs: 900,
    weightShiftHz: 0.1,
    weightShiftAmp: 0.016,
    fidgetIntensity: 0.008,
    spineBias: -0.09,
    poseOvershoot: 0.0,
    listenerReactionDelayMs: 230,
    defaultExpression: "sleepy_half_lid",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.1,
  }),
  attentive_listener: Object.freeze({
    id: "attentive_listener",
    breathHz: 0.32,
    breathAmp: 0.52,
    blinkPeriodMs: 3700,
    blinkJitterMs: 650,
    weightShiftHz: 0.19,
    weightShiftAmp: 0.016,
    fidgetIntensity: 0.015,
    spineBias: 0.025,
    poseOvershoot: 0.07,
    listenerReactionDelayMs: 160,
    defaultExpression: "neutral",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.1,
  }),
  investigative_anchor: Object.freeze({
    id: "investigative_anchor",
    breathHz: 0.31,
    breathAmp: 0.56,
    blinkPeriodMs: 4100,
    blinkJitterMs: 600,
    weightShiftHz: 0.21,
    weightShiftAmp: 0.02,
    fidgetIntensity: 0.018,
    spineBias: 0.035,
    poseOvershoot: 0.1,
    listenerReactionDelayMs: 165,
    defaultExpression: "determined_squint",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.12,
  }),
  comedic_storyteller: Object.freeze({
    id: "comedic_storyteller",
    breathHz: 0.45,
    breathAmp: 0.84,
    blinkPeriodMs: 3200,
    blinkJitterMs: 650,
    weightShiftHz: 0.48,
    weightShiftAmp: 0.042,
    fidgetIntensity: 0.052,
    spineBias: 0.03,
    poseOvershoot: 0.22,
    listenerReactionDelayMs: 135,
    defaultExpression: "happy",
    cpuCostMs: 0.012,
    cognitiveWeight: 0.15,
  }),
  tech_architect: Object.freeze({
    id: "tech_architect",
    breathHz: 0.33,
    breathAmp: 0.54,
    blinkPeriodMs: 3900,
    blinkJitterMs: 700,
    weightShiftHz: 0.2,
    weightShiftAmp: 0.018,
    fidgetIntensity: 0.026,
    spineBias: 0.015,
    poseOvershoot: 0.09,
    listenerReactionDelayMs: 160,
    defaultExpression: "determined_squint",
    cpuCostMs: 0.011,
    cognitiveWeight: 0.12,
  }),
});

/**
 * Deterministic stateless SplitMix32 hash returning a float in `[0, 1)`.
 * Deterministic stateless PRNG, 100% reproducible across seeks.
 *
 * @param {number} n
 * @returns {number}
 */
export function splitMix32Unit(n) {
  let z = (Math.imul(n | 0, 0x9e3779b9) + 0x7f4a7c15) | 0;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) | 0;
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) | 0;
  z = (z ^ (z >>> 16)) >>> 0;
  return z / 4294967296;
}

/**
 * Resolve one of the 12 behavioral archetype profiles (returns `null` if unspecified).
 * @param {unknown} archetypeId
 */
export function resolveBehaviorProfile(archetypeId) {
  const key = safeString(archetypeId, "").toLowerCase();
  if (!key || !Object.hasOwn(BEHAVIOR_ARCHETYPE_PROFILES, key)) {
    return null;
  }
  return BEHAVIOR_ARCHETYPE_PROFILES[key];
}

/**
 * Evaluate continuous stateless behavioral micro-motion at `bundleClockMs`.
 *
 * @param {string} archetypeId
 * @param {{
 *   bundleClockMs?: number,
 *   seed?: number,
 *   isSpeaking?: boolean,
 *   speakerChangeMs?: number,
 *   intensity?: number,
 * }} [params]
 */
export function evaluateBehaviorState(archetypeId, params = {}) {
  const profile = resolveBehaviorProfile(archetypeId) || BEHAVIOR_ARCHETYPE_PROFILES.attentive_listener;
  const p = safePlainObject(params);
  const tMs = Math.max(0, finiteClamp(p.bundleClockMs ?? 0, 0, 3_600_000, 0));
  const seed = Math.round(finiteClamp(p.seed ?? 42, -1e9, 1e9, 42));
  const intensity = finiteClamp(p.intensity ?? 1.0, 0, 2.0, 1.0);
  const tSec = tMs / 1000;

  const phaseSeed = splitMix32Unit(seed * 131 + 17) * Math.PI * 2;
  const breathPhase = tSec * Math.PI * 2 * profile.breathHz + phaseSeed;
  const breathWave = Math.sin(breathPhase) + 0.16 * Math.sin(2 * breathPhase - 0.52);

  // Subtle weight shift (pelvis & lean sway)
  const shiftPhase = tSec * Math.PI * 2 * profile.weightShiftHz + phaseSeed * 1.7;
  const weightShiftLean = Math.sin(shiftPhase) * profile.weightShiftAmp * intensity;
  const weightShiftX = Math.cos(shiftPhase * 0.5) * profile.weightShiftAmp * 0.16 * intensity;

  // Stateless quantized micro-fidget via SplitMix32 (bucketed every 220ms + smooth interpolation)
  const bucketMs = 220;
  const b0 = Math.floor(tMs / bucketMs);
  const frac = (tMs - b0 * bucketMs) / bucketMs;
  const smooth = frac * frac * (3 - 2 * frac);
  const h0 = splitMix32Unit(seed * 977 + b0 * 31) * 2 - 1;
  const h1 = splitMix32Unit(seed * 977 + (b0 + 1) * 31) * 2 - 1;
  const fidgetRad = (h0 + (h1 - h0) * smooth) * profile.fidgetIntensity * intensity;

  // Deterministic blink trigger window (120ms pulse centered safely inside every period)
  const cycleIdx = Math.floor(tMs / profile.blinkPeriodMs);
  const maxSafeJitter = Math.max(0, profile.blinkPeriodMs * 0.42 - 120);
  const jitter = finiteClamp(
    (splitMix32Unit(seed * 503 + cycleIdx * 19) - 0.5) * profile.blinkJitterMs,
    -maxSafeJitter,
    maxSafeJitter,
    0,
  );
  const targetInCycleMs = profile.blinkPeriodMs * 0.5 + jitter;
  const localBlinkMs = tMs - cycleIdx * profile.blinkPeriodMs - targetInCycleMs;
  const blinkTrigger = localBlinkMs >= 0 && localBlinkMs <= 120;

  // Listener reaction (+160ms default delayed acknowledgement nod when not speaking)
  const isSpeaking = Boolean(p.isSpeaking);
  const speakerChangeMs = finiteClamp(p.speakerChangeMs ?? 0, 0, 3_600_000, 0);
  const delayMs = profile.listenerReactionDelayMs;
  const sinceChange = tMs - (speakerChangeMs + delayMs);
  const listenerReactionActive = !isSpeaking && sinceChange >= 0 && sinceChange <= 620;
  const listenerNod = listenerReactionActive
    ? Math.sin((sinceChange / 620) * Math.PI) * 0.085 * intensity
    : !isSpeaking
      ? Math.sin(tSec * 1.65 + phaseSeed) * 0.022 * intensity
      : 0;

  return {
    archetype: profile.id,
    breathHz: profile.breathHz,
    breathWave: Number(breathWave.toFixed(5)),
    breathBob: Number((-0.015 * breathWave * profile.breathAmp * intensity).toFixed(5)),
    breathHeadTilt: Number((-0.012 * breathWave * profile.breathAmp * intensity + listenerNod).toFixed(5)),
    breathArmSpread: Number((0.02 * breathWave * profile.breathAmp * intensity).toFixed(5)),
    weightShiftX: Number(weightShiftX.toFixed(5)),
    weightShiftLean: Number(weightShiftLean.toFixed(5)),
    fidgetRad: Number(fidgetRad.toFixed(5)),
    blinkTrigger,
    spineBias: Number((profile.spineBias * intensity).toFixed(5)),
    overshootBoost: Number((profile.poseOvershoot * intensity).toFixed(4)),
    listenerNod: Number(listenerNod.toFixed(5)),
    listenerReactionActive,
    reactionDelayMs: delayMs,
    defaultExpression: profile.defaultExpression,
  };
}
