/**
 * Deterministic blink, micro-saccade gaze, and emotion Finite State Machine (FSM).
 * Strictly pure & stateless with respect to random seek order: uses deterministic
 * SplitMix32 hashing instead of non-deterministic random generators.
 */

const EMOTION_PROFILES = Object.freeze({
  neutral: Object.freeze({ openness: 1.0, browTiltDeg: 0, browArchPx: 2, blinkIntervalScale: 1.0, restState: "open" }),
  happy: Object.freeze({ openness: 0.86, browTiltDeg: 0, browArchPx: 8, blinkIntervalScale: 1.05, restState: "squinting" }),
  excited: Object.freeze({ openness: 1.0, browTiltDeg: 0, browArchPx: 11, blinkIntervalScale: 0.85, restState: "wide" }),
  surprised: Object.freeze({ openness: 1.0, browTiltDeg: 0, browArchPx: 14, blinkIntervalScale: 1.45, restState: "wide" }),
  angry: Object.freeze({ openness: 0.72, browTiltDeg: 16, browArchPx: -3, blinkIntervalScale: 1.15, restState: "squinting" }),
  sad: Object.freeze({ openness: 0.78, browTiltDeg: -12, browArchPx: -4, blinkIntervalScale: 1.2, restState: "open" }),
  skeptical: Object.freeze({ openness: 0.8, browTiltDeg: 9, browArchPx: 3, blinkIntervalScale: 1.1, restState: "squinting" }),
  focused: Object.freeze({ openness: 0.88, browTiltDeg: 5, browArchPx: 0, blinkIntervalScale: 1.25, restState: "open" }),
  sleepy: Object.freeze({ openness: 0.45, browTiltDeg: -4, browArchPx: 1, blinkIntervalScale: 0.75, restState: "squinting" }),
});

/**
 * Deterministic 32-bit hash (SplitMix32 finalizer) returning a float in [0, 1).
 * @param {number} seed
 * @param {number} salt
 * @returns {number}
 */
export function deterministicUnitFloat(seed, salt) {
  let h = (Math.imul(seed | 0, 0x9e3779b1) ^ Math.imul(salt | 0, 0x85ebca6b)) >>> 0;
  h = (h + 0x9e3779b9) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return h / 4294967296;
}

/**
 * Clamp a value to [min, max].
 * @param {number} value
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

/**
 * Smoothstep easing on [0, 1].
 * @param {number} t
 * @returns {number}
 */
function smoothstep(t) {
  const c = clamp(t, 0, 1);
  return c * c * (3 - 2 * c);
}

/**
 * Evaluate a single blink envelope at offset `localMs` relative to blink start.
 * Returns normalized factor in [0, 1] where 0 is fully closed and 1 is fully open.
 * @param {number} localMs
 * @param {number} closeMs
 * @param {number} holdMs
 * @param {number} openMs
 * @returns {number}
 */
function blinkEnvelope(localMs, closeMs, holdMs, openMs) {
  if (localMs < 0) {
    return 1;
  }
  if (localMs < closeMs) {
    return 1 - smoothstep(localMs / closeMs);
  }
  if (localMs < closeMs + holdMs) {
    return 0;
  }
  if (localMs < closeMs + holdMs + openMs) {
    return smoothstep((localMs - closeMs - holdMs) / openMs);
  }
  return 1;
}

/**
 * Evaluate deterministic eye blink, micro-saccade gaze, and brow tilt at `timeMs`.
 *
 * @param {object} params
 * @param {number} [params.timeMs=0]
 * @param {string} [params.emotion="neutral"]
 * @param {number} [params.targetGazeX=0]
 * @param {number} [params.targetGazeY=0]
 * @param {number} [params.seed=42]
 * @param {number[]} [params.extraBlinkTimesMs=[]]
 * @returns {{
 *   openness: number,
 *   pupilX: number,
 *   pupilY: number,
 *   browTiltDeg: number,
 *   state: string
 * }}
 */
export function evaluateEyeState({
  timeMs = 0,
  emotion = "neutral",
  targetGazeX = 0,
  targetGazeY = 0,
  seed = 42,
  extraBlinkTimesMs = [],
} = {}) {
  const safeTimeMs = Number.isFinite(timeMs) && timeMs > 0 ? timeMs : 0;
  const normalizedSeed = Number.isFinite(seed) ? Math.trunc(seed) : 42;
  const emoKey = String(emotion).toLowerCase();
  const profile = Object.hasOwn(EMOTION_PROFILES, emoKey)
    ? EMOTION_PROFILES[emoKey]
    : EMOTION_PROFILES.neutral;

  // Walk deterministic blink cycles from t = 0 so arbitrary seeking is 100% invariant.
  let cycleStartMs = 0;
  let cycleIndex = 0;
  let blinkFactor = 1.0;

  const MAX_CYCLES = 2000;
  while (cycleIndex < MAX_CYCLES) {
    const rInterval = deterministicUnitFloat(normalizedSeed, cycleIndex * 7 + 1);
    const rDouble = deterministicUnitFloat(normalizedSeed, cycleIndex * 7 + 2);
    const baseIntervalMs = (2100 + rInterval * 2200) * profile.blinkIntervalScale;
    const cycleDurationMs = Math.max(900, Math.round(baseIntervalMs));

    const closeMs = 65;
    const holdMs = 20;
    const openMs = 75;
    const singleBlinkMs = closeMs + holdMs + openMs;
    const blinkStartOffset = Math.max(200, cycleDurationMs - singleBlinkMs - 240);

    if (safeTimeMs < cycleStartMs + cycleDurationMs) {
      const inCycleMs = safeTimeMs - cycleStartMs;
      blinkFactor = blinkEnvelope(inCycleMs - blinkStartOffset, closeMs, holdMs, openMs);

      // ~18% deterministic double-blink cadence
      if (rDouble < 0.18) {
        const secondStart = blinkStartOffset + singleBlinkMs + 90;
        const secondFactor = blinkEnvelope(inCycleMs - secondStart, closeMs, holdMs, openMs);
        blinkFactor = Math.min(blinkFactor, secondFactor);
      }
      break;
    }

    cycleStartMs += cycleDurationMs;
    cycleIndex += 1;
  }

  // Deterministic event-triggered blinks (head turns, speaker switches, emotion shifts; <= 64).
  if (Array.isArray(extraBlinkTimesMs) && extraBlinkTimesMs.length > 0) {
    const cap = Math.min(extraBlinkTimesMs.length, 64);
    for (let i = 0; i < cap; i += 1) {
      const bt = Number(extraBlinkTimesMs[i]);
      if (Number.isFinite(bt) && bt >= 0) {
        const eventFactor = blinkEnvelope(safeTimeMs - bt, 65, 20, 75);
        if (eventFactor < blinkFactor) {
          blinkFactor = eventFactor;
        }
      }
    }
  }

  // Deterministic micro-saccade slots (every 650 ms) with fast 60 ms transition
  const saccadeSlotMs = 650;
  const slotIdx = Math.floor(safeTimeMs / saccadeSlotMs);
  const slotElapsedMs = safeTimeMs - slotIdx * saccadeSlotMs;
  const transitionMs = 60;
  const inSaccade = slotIdx > 0 && slotElapsedMs < transitionMs;
  const blend = inSaccade ? smoothstep(slotElapsedMs / transitionMs) : 1;

  const prevJitterX = (deterministicUnitFloat(normalizedSeed, (slotIdx - 1) * 13 + 3) - 0.5) * 0.14;
  const prevJitterY = (deterministicUnitFloat(normalizedSeed, (slotIdx - 1) * 13 + 5) - 0.5) * 0.1;
  const currJitterX = (deterministicUnitFloat(normalizedSeed, slotIdx * 13 + 3) - 0.5) * 0.14;
  const currJitterY = (deterministicUnitFloat(normalizedSeed, slotIdx * 13 + 5) - 0.5) * 0.1;

  const jitterX = prevJitterX + (currJitterX - prevJitterX) * blend;
  const jitterY = prevJitterY + (currJitterY - prevJitterY) * blend;

  const pupilX = clamp(Number(targetGazeX || 0) + jitterX, -1, 1);
  const pupilY = clamp(Number(targetGazeY || 0) + jitterY, -1, 1);
  const openness = clamp(profile.openness * blinkFactor, 0, 1);

  // Subtle deterministic brow breathing micro-motion (+/- 0.8 deg)
  const browMicro = Math.sin((safeTimeMs / 1000) * 1.7 + normalizedSeed * 0.13) * 0.8;
  const browTiltDeg = Number((profile.browTiltDeg + browMicro).toFixed(3));

  let state = profile.restState;
  if (blinkFactor < 0.85) {
    state = "blinking";
  } else if (inSaccade) {
    state = "saccade";
  }

  return {
    openness: Number(openness.toFixed(4)),
    pupilX: Number(pupilX.toFixed(4)),
    pupilY: Number(pupilY.toFixed(4)),
    browTiltDeg,
    browArchPx: Number(profile.browArchPx ?? 0),
    state,
  };
}
