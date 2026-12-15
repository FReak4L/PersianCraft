/**
 * Stateless Temporal Sculpting Engine (`time_sculpt.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 4 + v4.3 §23 (`PR C3a`):
 *   - `bullet_time`: Freezes or ultra-slows subject clock while orbiting the 3D camera up to 360°
 *   - `speed_ramp`: Analytical closed-form piecewise speed integral (0 frame accumulation -> 100% Seek Parity!)
 *   - `onion_skin`: Emits up to `LIMITS.MAX_ONION_ECHOES` (3) lagged timestamps `[t-dt, t-2*dt, t-3*dt]`
 *   - `era_morph`: Smooth deterministic cross-era timeline interpolation `[0..1]`
 *   - Zero mutable state, zero `Math.random`, 100% deterministic random-access seeking
 */

import { LIMITS, finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

export const SUPPORTED_TIME_SCULPT_MODES = Object.freeze([
  "none",
  "bullet_time",
  "speed_ramp",
  "onion_skin",
  "era_morph",
]);

export const MAX_ONION_ECHOES = Math.min(3, LIMITS.MAX_ONION_ECHOES || 3);

function smoothstep(edge0, edge1, x) {
  if (edge1 <= edge0) return x >= edge1 ? 1 : 0;
  const t = finiteClamp((x - edge0) / (edge1 - edge0), 0, 1, 0);
  return t * t * (3 - 2 * t);
}

/**
 * Closed-form analytical time warp integral for `speed_ramp`:
 *   speed(u) = fastScale before [rampStart..rampEnd], dips smoothly to slowScale inside window,
 *   returning exact monotonic subject time without stepping frame-by-frame.
 */
function integrateSpeedRampMs(tMs, durationMs, rampStartMs, rampEndMs, slowScale, fastScale) {
  const t = finiteClamp(tMs, 0, Math.max(1, durationMs), 0);
  const s0 = finiteClamp(rampStartMs, 0, durationMs, durationMs * 0.25);
  const s1 = finiteClamp(rampEndMs, s0 + 1, durationMs, Math.max(s0 + 1, durationMs * 0.75));
  const lo = finiteClamp(slowScale, 0.05, 1.0, 0.2);
  const hi = finiteClamp(fastScale, 1.0, 3.0, 1.45);

  if (t <= s0) {
    return t * hi;
  }
  if (t <= s1) {
    // Cosine dip inside [s0..s1]: integral of (hi - (hi-lo)*0.5*(1 - cos(2*pi*u))) du
    const span = s1 - s0;
    const u = (t - s0) / span;
    const midScale = (hi + lo) * 0.5;
    const amp = (hi - lo) * 0.5;
    const integralU = midScale * u + (amp / (2 * Math.PI)) * Math.sin(2 * Math.PI * u);
    return s0 * hi + span * integralU;
  }
  const span = s1 - s0;
  const midScale = (hi + lo) * 0.5;
  return s0 * hi + span * midScale + (t - s1) * hi;
}

/**
 * Evaluate stateless temporal sculpting at `localTimeMs`.
 *
 * @param {number} localTimeMs
 * @param {string | object | null | undefined} sculptCfg
 * @param {{ durationMs?: number }} [opts]
 */
export function evaluateTimeSculpt(localTimeMs, sculptCfg, opts = {}) {
  const tMs = Math.max(0, finiteClamp(localTimeMs ?? 0, 0, 3_600_000, 0));
  const durationMs = Math.max(1, finiteClamp(opts.durationMs ?? 3000, 1, 3_600_000, 3000));
  const rawObj = typeof sculptCfg === "string" ? { mode: sculptCfg } : safePlainObject(sculptCfg);
  const rawMode = safeString(rawObj.mode ?? rawObj.preset, "none").toLowerCase();
  const mode = SUPPORTED_TIME_SCULPT_MODES.includes(rawMode) ? rawMode : "none";

  if (mode === "none") {
    return {
      mode: "none",
      active: false,
      subjectTimeMs: tMs,
      orbitAngleDeg: 0,
      timeScale: 1.0,
      echoTimesMs: [],
      eraProgress: 0,
    };
  }

  const startMs = finiteClamp(rawObj.start_ms ?? durationMs * 0.2, 0, durationMs, durationMs * 0.2);
  const endMs = finiteClamp(
    rawObj.end_ms ?? durationMs * 0.85,
    startMs + 1,
    durationMs,
    Math.max(startMs + 1, durationMs * 0.85),
  );
  const inWindow = tMs >= startMs && tMs <= endMs;

  if (mode === "bullet_time") {
    const slowFactor = finiteClamp(rawObj.slow_factor ?? 0.06, 0, 0.35, 0.06);
    const orbitSpanDeg = finiteClamp(rawObj.orbit_deg ?? 180, -360, 360, 180);
    let subjectTimeMs = tMs;
    let orbitAngleDeg = 0;
    if (tMs >= startMs && tMs <= endMs) {
      const elapsed = tMs - startMs;
      subjectTimeMs = startMs + elapsed * slowFactor;
      const u = smoothstep(startMs, endMs, tMs);
      orbitAngleDeg = u * orbitSpanDeg;
    } else if (tMs > endMs) {
      const frozenElapsed = (endMs - startMs) * slowFactor;
      subjectTimeMs = startMs + frozenElapsed + (tMs - endMs);
      orbitAngleDeg = orbitSpanDeg;
    }
    const echoCount = Math.round(finiteClamp(rawObj.echo_count ?? 2, 0, MAX_ONION_ECHOES, 2));
    const echoStepMs = finiteClamp(rawObj.echo_step_ms ?? 90, 20, 400, 90);
    const echoTimesMs = [];
    if (inWindow && echoCount > 0) {
      for (let k = 1; k <= echoCount; k += 1) {
        const et = subjectTimeMs - k * echoStepMs;
        if (et >= 0) echoTimesMs.push(Number(et.toFixed(2)));
      }
    }
    return {
      mode,
      active: inWindow,
      subjectTimeMs: Number(subjectTimeMs.toFixed(2)),
      orbitAngleDeg: Number(orbitAngleDeg.toFixed(3)),
      timeScale: inWindow ? slowFactor : 1.0,
      echoTimesMs,
      eraProgress: 0,
    };
  }

  if (mode === "speed_ramp") {
    const slowScale = finiteClamp(rawObj.slow_scale ?? 0.22, 0.05, 1.0, 0.22);
    const fastScale = finiteClamp(rawObj.fast_scale ?? 1.45, 1.0, 3.0, 1.45);
    const warped = integrateSpeedRampMs(tMs, durationMs, startMs, endMs, slowScale, fastScale);
    const u = inWindow ? (tMs - startMs) / Math.max(1, endMs - startMs) : 0;
    const curScale = inWindow
      ? (fastScale + slowScale) * 0.5 + ((fastScale - slowScale) * 0.5) * Math.cos(2 * Math.PI * u)
      : fastScale;
    return {
      mode,
      active: inWindow,
      subjectTimeMs: Number(warped.toFixed(2)),
      orbitAngleDeg: 0,
      timeScale: Number(curScale.toFixed(4)),
      echoTimesMs: [],
      eraProgress: 0,
    };
  }

  if (mode === "onion_skin") {
    const echoCount = Math.round(finiteClamp(rawObj.echo_count ?? MAX_ONION_ECHOES, 1, MAX_ONION_ECHOES, MAX_ONION_ECHOES));
    const echoStepMs = finiteClamp(rawObj.echo_step_ms ?? 85, 20, 400, 85);
    const echoTimesMs = [];
    for (let k = 1; k <= echoCount; k += 1) {
      const et = tMs - k * echoStepMs;
      if (et >= 0) echoTimesMs.push(Number(et.toFixed(2)));
    }
    return {
      mode,
      active: echoTimesMs.length > 0,
      subjectTimeMs: tMs,
      orbitAngleDeg: 0,
      timeScale: 1.0,
      echoTimesMs,
      eraProgress: 0,
    };
  }

  // `era_morph`
  const eraProgress = smoothstep(startMs, endMs, tMs);
  return {
    mode: "era_morph",
    active: inWindow,
    subjectTimeMs: tMs,
    orbitAngleDeg: 0,
    timeScale: 1.0,
    echoTimesMs: [],
    eraProgress: Number(eraProgress.toFixed(4)),
  };
}
