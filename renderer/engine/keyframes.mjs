/**
 * Universal Deterministic Keyframe Evaluator (Pure ESM, 0 deps).
 *
 * Powers camera keyframes, character pose-to-pose keyframes, facial expression
 * keyframes, hand/prop trajectories, and scene-level object tracks with 100%
 * random-access seek determinism (`f(timeMs)` with zero cross-frame mutation).
 */

import { evaluateEasing } from "./motion_tokens.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

/**
 * Resolve a single keyframe timestamp in milliseconds.
 * Accepts `t_ms` / `time_ms` (absolute ms) OR normalized `at` / `progress` in [0, 1]
 * scaled against `durationMs`.
 *
 * @param {object} kf
 * @param {number} durationMs
 * @returns {number}
 */
function resolveKeyframeTimeMs(kf, durationMs) {
  if (kf.t_ms !== undefined && kf.t_ms !== null) {
    return finiteClamp(kf.t_ms, 0, 3_600_000, 0);
  }
  if (kf.time_ms !== undefined && kf.time_ms !== null) {
    return finiteClamp(kf.time_ms, 0, 3_600_000, 0);
  }
  if (kf.t !== undefined && kf.t !== null) {
    return finiteClamp(kf.t, 0, 3_600_000, 0);
  }
  if (kf.at !== undefined && kf.at !== null) {
    return finiteClamp(kf.at, 0, 1, 0) * Math.max(1, durationMs);
  }
  if (kf.progress !== undefined && kf.progress !== null) {
    return finiteClamp(kf.progress, 0, 1, 0) * Math.max(1, durationMs);
  }
  return 0;
}

/**
 * Normalize and defensively bound an arbitrary array of keyframes.
 * Caps count at `LIMITS.MAX_KEYFRAMES` (64), strips prototype-pollution keys,
 * and sorts ascending by `t_ms` stably.
 *
 * @param {unknown} rawKeyframes
 * @param {{ durationMs?: number, maxKeyframes?: number }} [options]
 * @returns {Array<{ t_ms: number, ease: string | number[], hold: boolean, value: unknown, data: Record<string, unknown> }>}
 */
export function normalizeKeyframes(rawKeyframes, options = {}) {
  if (!Array.isArray(rawKeyframes) || rawKeyframes.length === 0) {
    return [];
  }
  const durationMs = Math.max(1, finiteClamp(options.durationMs ?? 3000, 1, 3_600_000, 3000));
  const maxKf = Math.min(
    LIMITS.MAX_KEYFRAMES,
    Math.max(1, Math.round(finiteClamp(options.maxKeyframes ?? LIMITS.MAX_KEYFRAMES, 1, LIMITS.MAX_KEYFRAMES, LIMITS.MAX_KEYFRAMES))),
  );
  const bounded = rawKeyframes.slice(0, maxKf);
  const out = [];

  for (let i = 0; i < bounded.length; i += 1) {
    const raw = safePlainObject(bounded[i]);
    const tMs = resolveKeyframeTimeMs(raw, durationMs);
    const hold = raw.hold === true || safeString(raw.ease, "").toLowerCase() === "hold";
    let ease = "ease_in_out";
    if (hold) {
      ease = "hold";
    } else if (Array.isArray(raw.ease) && raw.ease.length === 4) {
      ease = raw.ease.map((n, idx) => finiteClamp(n, idx % 2 === 0 ? 0 : -2, idx % 2 === 0 ? 1 : 3, 0.5));
    } else {
      ease = safeString(raw.ease ?? raw.easing, "ease_in_out");
    }

    out.push({
      t_ms: tMs,
      ease,
      hold,
      value: raw.value,
      data: raw,
      _order: i,
    });
  }

  out.sort((a, b) => (a.t_ms !== b.t_ms ? a.t_ms - b.t_ms : a._order - b._order));
  return out;
}

/**
 * Locate bracketing keyframes `(prev, next)` for `timeMs` in a sorted keyframe list.
 * @param {Array<{ t_ms: number }>} kfs
 * @param {number} timeMs
 */
function findBracket(kfs, timeMs) {
  const t = Math.max(0, finiteClamp(timeMs, 0, 3_600_000, 0));
  if (t <= kfs[0].t_ms) {
    return { prev: kfs[0], next: kfs[0], index: 0 };
  }
  const lastIdx = kfs.length - 1;
  if (t >= kfs[lastIdx].t_ms) {
    return { prev: kfs[lastIdx], next: kfs[lastIdx], index: lastIdx };
  }
  for (let i = 0; i < lastIdx; i += 1) {
    const a = kfs[i];
    const b = kfs[i + 1];
    if (t >= a.t_ms && t < b.t_ms) {
      return { prev: a, next: b, index: i };
    }
  }
  return { prev: kfs[lastIdx], next: kfs[lastIdx], index: lastIdx };
}

/**
 * Evaluate a scalar numeric keyframe track deterministically at `timeMs`.
 *
 * @param {unknown} rawKeyframes
 * @param {number} timeMs
 * @param {number} defaultValue
 * @param {{ durationMs?: number, fps?: number, min?: number, max?: number }} [options]
 * @returns {number}
 */
export function evaluateScalarTrack(rawKeyframes, timeMs, defaultValue, options = {}) {
  const minVal = options.min ?? -1e9;
  const maxVal = options.max ?? 1e9;
  const fallback = finiteClamp(defaultValue, minVal, maxVal, defaultValue);
  const kfs = normalizeKeyframes(rawKeyframes, options);
  if (kfs.length === 0) {
    return fallback;
  }

  const t = Math.max(0, finiteClamp(timeMs, 0, 3_600_000, 0));
  const { prev, next } = findBracket(kfs, t);
  const v0 = finiteClamp(prev.value, minVal, maxVal, fallback);
  if (prev === next || prev.hold || next.t_ms <= prev.t_ms) {
    return v0;
  }
  const v1 = finiteClamp(next.value, minVal, maxVal, v0);
  const segDurMs = Math.max(1, next.t_ms - prev.t_ms);
  const rawU = (t - prev.t_ms) / segDurMs;
  const eased = evaluateEasing(next.ease !== "ease_in_out" ? next.ease : prev.ease, rawU, {
    durationMs: segDurMs,
    fps: options.fps ?? 60,
  });
  return finiteClamp(v0 + (v1 - v0) * eased, minVal, maxVal, v0);
}

/**
 * Evaluate a discrete keyframe track (e.g. pose IDs, facial emotions, eye styles, prop names).
 * Returns active value, previous value, timestamp of transition, and eased transition progress
 * so scenes can apply crisp anticipation/overshoot blends on discrete state changes.
 *
 * @param {unknown} rawKeyframes
 * @param {number} timeMs
 * @param {string} defaultValue
 * @param {{ durationMs?: number, fps?: number, transitionMs?: number, field?: string }} [options]
 * @returns {{
 *   value: string,
 *   prevValue: string,
 *   changedAtMs: number,
 *   elapsedSinceChangeMs: number,
 *   transitionProgress: number,
 *   hold: boolean,
 *   keyframeIndex: number,
 * }}
 */
export function evaluateDiscreteTrack(rawKeyframes, timeMs, defaultValue, options = {}) {
  const fallback = safeString(defaultValue, "");
  const kfs = normalizeKeyframes(rawKeyframes, options);
  if (kfs.length === 0) {
    return {
      value: fallback,
      prevValue: fallback,
      changedAtMs: 0,
      elapsedSinceChangeMs: Math.max(0, finiteClamp(timeMs, 0, 3_600_000, 0)),
      transitionProgress: 1,
      hold: true,
      keyframeIndex: -1,
    };
  }

  const t = Math.max(0, finiteClamp(timeMs, 0, 3_600_000, 0));
  const field = safeString(options.field, "");
  const readVal = (kf) => {
    const raw = field
      ? (kf.data[field] ?? kf.value)
      : (kf.value ?? kf.data.pose ?? kf.data.state ?? kf.data.emotion);
    return safeString(raw, fallback);
  };

  let activeIdx = 0;
  for (let i = 0; i < kfs.length; i += 1) {
    if (t >= kfs[i].t_ms) {
      activeIdx = i;
    } else {
      break;
    }
  }

  const active = kfs[activeIdx];
  const prev = activeIdx > 0 ? kfs[activeIdx - 1] : active;
  const value = readVal(active);
  const prevValue = readVal(prev);
  const elapsedMs = Math.max(0, t - active.t_ms);
  const blendMs = finiteClamp(
    active.data.transition_ms ?? options.transitionMs ?? 180,
    0,
    2000,
    180,
  );
  const isHold = active.hold || blendMs <= 0 || activeIdx === 0;
  const rawU = isHold ? 1 : finiteClamp(elapsedMs / blendMs, 0, 1, 1);
  const transitionProgress = isHold
    ? 1
    : evaluateEasing(active.ease, rawU, { durationMs: blendMs, fps: options.fps ?? 60 });

  return {
    value,
    prevValue,
    changedAtMs: active.t_ms,
    elapsedSinceChangeMs: elapsedMs,
    transitionProgress,
    hold: active.hold,
    keyframeIndex: activeIdx,
  };
}

/**
 * Evaluate a multi-channel object keyframe track (numeric channels interpolated,
 * string/boolean channels held cleanly). Used for camera rigs, lighting, and actor transforms.
 *
 * @param {unknown} rawKeyframes
 * @param {number} timeMs
 * @param {Record<string, number | string | boolean>} defaults
 * @param {{ durationMs?: number, fps?: number, bounds?: Record<string, [number, number]> }} [options]
 * @returns {Record<string, number | string | boolean>}
 */
export function evaluateObjectTrack(rawKeyframes, timeMs, defaults, options = {}) {
  const safeDefaults = safePlainObject(defaults);
  const result = { ...safeDefaults };
  const kfs = normalizeKeyframes(rawKeyframes, options);
  if (kfs.length === 0) {
    return result;
  }

  const t = Math.max(0, finiteClamp(timeMs, 0, 3_600_000, 0));
  const bounds = safePlainObject(options.bounds);
  const { prev, next } = findBracket(kfs, t);
  const segDurMs = Math.max(1, next.t_ms - prev.t_ms);
  const isHold = prev === next || prev.hold || next.t_ms <= prev.t_ms;
  const rawU = isHold ? 0 : (t - prev.t_ms) / segDurMs;
  const eased = isHold
    ? 0
    : evaluateEasing(next.ease !== "ease_in_out" ? next.ease : prev.ease, rawU, {
        durationMs: segDurMs,
        fps: options.fps ?? 60,
      });

  const keys = Object.keys(safeDefaults);
  for (let i = 0; i < keys.length; i += 1) {
    const key = keys[i];
    const defVal = safeDefaults[key];
    if (typeof defVal === "number") {
      const lim = Array.isArray(bounds[key]) && bounds[key].length === 2 ? bounds[key] : [-1e9, 1e9];
      const v0 = finiteClamp(prev.data[key], lim[0], lim[1], defVal);
      if (isHold) {
        result[key] = v0;
      } else {
        const v1 = finiteClamp(next.data[key], lim[0], lim[1], v0);
        result[key] = finiteClamp(v0 + (v1 - v0) * eased, lim[0], lim[1], v0);
      }
    } else if (typeof defVal === "boolean") {
      result[key] = typeof prev.data[key] === "boolean" ? prev.data[key] : defVal;
    } else if (typeof defVal === "string") {
      result[key] = safeString(prev.data[key], defVal);
    }
  }

  return result;
}
