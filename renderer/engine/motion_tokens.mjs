/**
 * Shared Motion Tokens, Spring Presets & Easing Curves (Pure ESM, 0 deps).
 *
 * Adopts cohesive cinema motion tokens across camera, character rigs, props,
 * charts, and transitions. 100% deterministic for arbitrary random-access seeking.
 */

import { evaluateSpringAt } from "./spring.mjs";
import { finiteClamp, safeString } from "./safe_props.mjs";

export const SPRING_PRESETS = Object.freeze({
  smooth: Object.freeze({ stiffness: 120, damping: 24, mass: 1.0, horizonSec: 0.7 }),
  snappy: Object.freeze({ stiffness: 260, damping: 24, mass: 0.9, horizonSec: 0.5 }),
  bouncy: Object.freeze({ stiffness: 220, damping: 14, mass: 0.9, horizonSec: 0.65 }),
  heavy: Object.freeze({ stiffness: 100, damping: 20, mass: 1.8, horizonSec: 0.85 }),
  instant: Object.freeze({ stiffness: 480, damping: 38, mass: 0.6, horizonSec: 0.25 }),
});

export const CUBIC_BEZIER_PRESETS = Object.freeze({
  ease_in: Object.freeze([0.42, 0.0, 1.0, 1.0]),
  ease_out: Object.freeze([0.0, 0.0, 0.58, 1.0]),
  ease_in_out: Object.freeze([0.42, 0.0, 0.58, 1.0]),
  snap_out: Object.freeze([0.16, 1.0, 0.3, 1.0]),
  cinema_glide: Object.freeze([0.25, 0.1, 0.25, 1.0]),
  whip: Object.freeze([0.75, 0.0, 0.25, 1.0]),
  anticipate_overshoot: Object.freeze([0.68, -0.45, 0.28, 1.35]),
});

export const TONE_MOTION_PROFILES = Object.freeze({
  educational_calm: Object.freeze({ spring: "smooth", characterFps: 15, cameraEase: "cinema_glide", microDrift: 0.15 }),
  fast_viral: Object.freeze({ spring: "snappy", characterFps: 12, cameraEase: "snap_out", microDrift: 0.35 }),
  sarcastic_genz: Object.freeze({ spring: "bouncy", characterFps: 12, cameraEase: "anticipate_overshoot", microDrift: 0.4 }),
  news_editorial: Object.freeze({ spring: "heavy", characterFps: 24, cameraEase: "ease_in_out", microDrift: 0.08 }),
  cinematic_story: Object.freeze({ spring: "smooth", characterFps: 24, cameraEase: "cinema_glide", microDrift: 0.22 }),
});

/**
 * Sample a 1D cubic Bezier coordinate at parameter `u` in [0, 1].
 * @param {number} u
 * @param {number} p1
 * @param {number} p2
 * @returns {number}
 */
function sampleBezier1D(u, p1, p2) {
  const inv = 1 - u;
  return 3 * inv * inv * u * p1 + 3 * inv * u * u * p2 + u * u * u;
}

/**
 * Derivative d/du of 1D cubic Bezier at `u`.
 * @param {number} u
 * @param {number} p1
 * @param {number} p2
 * @returns {number}
 */
function sampleBezierSlope(u, p1, p2) {
  const inv = 1 - u;
  return 3 * inv * inv * p1 + 6 * inv * u * (p2 - p1) + 3 * u * u * (1 - p2);
}

/**
 * Deterministically evaluate cubic-bezier(x1, y1, x2, y2) at normalized time `t` in [0, 1].
 * Uses Newton-Raphson with bounded bisection fallback so output is always finite.
 *
 * @param {number} t
 * @param {number} x1
 * @param {number} y1
 * @param {number} x2
 * @param {number} y2
 * @returns {number}
 */
export function evaluateCubicBezier(t, x1, y1, x2, y2) {
  const uTarget = finiteClamp(t, 0, 1, 0);
  if (uTarget <= 0) return 0;
  if (uTarget >= 1) return 1;

  const cx1 = finiteClamp(x1, 0, 1, 0.25);
  const cx2 = finiteClamp(x2, 0, 1, 0.75);
  const cy1 = finiteClamp(y1, -2, 3, 0.1);
  const cy2 = finiteClamp(y2, -2, 3, 1.0);

  let u = uTarget;
  for (let iter = 0; iter < 6; iter += 1) {
    const err = sampleBezier1D(u, cx1, cx2) - uTarget;
    if (Math.abs(err) < 1e-6) {
      return sampleBezier1D(u, cy1, cy2);
    }
    const slope = sampleBezierSlope(u, cx1, cx2);
    if (Math.abs(slope) < 1e-6) {
      break;
    }
    u = finiteClamp(u - err / slope, 0, 1, u);
  }

  let lo = 0;
  let hi = 1;
  u = uTarget;
  for (let iter = 0; iter < 12; iter += 1) {
    const x = sampleBezier1D(u, cx1, cx2);
    if (Math.abs(x - uTarget) < 1e-6) {
      break;
    }
    if (x < uTarget) {
      lo = u;
    } else {
      hi = u;
    }
    u = (lo + hi) * 0.5;
  }
  return sampleBezier1D(u, cy1, cy2);
}

/**
 * Evaluate a normalized spring preset at `t` in [0, 1].
 * @param {string} presetName
 * @param {number} t
 * @param {number} [fps=60]
 * @returns {number}
 */
export function evaluateSpringPreset(presetName, t, fps = 60) {
  const u = finiteClamp(t, 0, 1, 0);
  if (u <= 0) return 0;
  if (u >= 1) return 1;
  const preset = SPRING_PRESETS[presetName] || SPRING_PRESETS.snappy;
  const safeFps = Math.min(60, Math.max(12, Math.round(finiteClamp(fps, 12, 60, 60))));
  const cur = evaluateSpringAt({
    from: 0,
    to: 1,
    timeSec: u * preset.horizonSec,
    stiffness: preset.stiffness,
    damping: preset.damping,
    mass: preset.mass,
    fps: safeFps,
  });
  const end = evaluateSpringAt({
    from: 0,
    to: 1,
    timeSec: preset.horizonSec,
    stiffness: preset.stiffness,
    damping: preset.damping,
    mass: preset.mass,
    fps: safeFps,
  });
  const denom = Math.abs(end.value) > 1e-6 ? end.value : 1;
  return cur.value / denom;
}

/**
 * Quantize normalized progress `t` for stepped animation ("on twos" = 12fps / "on threes" = 8fps).
 * @param {number} t
 * @param {number} segmentDurationMs
 * @param {number} steppedFps
 * @returns {number}
 */
export function quantizeProgressStepped(t, segmentDurationMs, steppedFps) {
  const u = finiteClamp(t, 0, 1, 0);
  if (u >= 1) return 1;
  const durMs = Math.max(1, finiteClamp(segmentDurationMs, 1, 600000, 1000));
  const targetFps = finiteClamp(steppedFps, 1, 60, 12);
  const steps = Math.max(1, Math.round((durMs / 1000) * targetFps));
  return Math.floor(u * steps) / steps;
}

/**
 * Evaluate any supported easing specification at normalized time `t` in [0, 1].
 * Supports named curves (`hold`, `linear`, `ease_in`, `ease_out`, `ease_in_out`,
 * `snap_out`, `cinema_glide`, `whip`, `anticipate_overshoot`, `overshoot`,
 * `spring_smooth`, `spring_snappy`, `spring_bouncy`, `spring_heavy`, `spring_instant`,
 * `stepped_12fps`, `stepped_8fps`) or a 4-number cubic-bezier array `[x1, y1, x2, y2]`.
 *
 * @param {string | number[] | null | undefined} easing
 * @param {number} t
 * @param {{ durationMs?: number, fps?: number }} [options]
 * @returns {number}
 */
export function evaluateEasing(easing, t, options = {}) {
  const u = finiteClamp(t, 0, 1, 0);
  if (u <= 0) return 0;
  if (u >= 1) return 1;

  if (Array.isArray(easing) && easing.length === 4) {
    return evaluateCubicBezier(u, easing[0], easing[1], easing[2], easing[3]);
  }

  const key = safeString(easing, "ease_in_out").toLowerCase();
  if (key === "hold" || key === "step" || key === "step_end") {
    return 0;
  }
  if (key === "linear") {
    return u;
  }
  if (key === "overshoot") {
    return evaluateCubicBezier(u, 0.34, 1.56, 0.64, 1.0);
  }
  if (key === "stepped_12fps" || key === "on_twos") {
    return quantizeProgressStepped(u, options.durationMs ?? 1000, 12);
  }
  if (key === "stepped_8fps" || key === "on_threes") {
    return quantizeProgressStepped(u, options.durationMs ?? 1000, 8);
  }
  if (key.startsWith("spring_")) {
    const presetName = key.slice("spring_".length);
    return evaluateSpringPreset(presetName, u, options.fps ?? 60);
  }
  if (Object.prototype.hasOwnProperty.call(SPRING_PRESETS, key)) {
    return evaluateSpringPreset(key, u, options.fps ?? 60);
  }
  if (Object.prototype.hasOwnProperty.call(CUBIC_BEZIER_PRESETS, key)) {
    const [x1, y1, x2, y2] = CUBIC_BEZIER_PRESETS[key];
    return evaluateCubicBezier(u, x1, y1, x2, y2);
  }

  const [x1, y1, x2, y2] = CUBIC_BEZIER_PRESETS.ease_in_out;
  return evaluateCubicBezier(u, x1, y1, x2, y2);
}

/**
 * Resolve cohesive motion token defaults from a tone tag.
 * @param {unknown} toneTag
 */
export function resolveMotionProfileForTone(toneTag) {
  const key = safeString(toneTag, "educational_calm").toLowerCase();
  return TONE_MOTION_PROFILES[key] || TONE_MOTION_PROFILES.educational_calm;
}
