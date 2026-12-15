/**
 * 5-Stage Progressive Scene Entrance & Evolution Choreography Engine (Pure ESM, 0 deps).
 *
 * Eliminates harsh "everything pops in at t=0" motion by orchestrating deterministic
 * stage-by-stage reveals (`Stage 0` Backdrop/Light -> `Stage 1` Set/Staggered Props ->
 * `Stage 2` Actors w/ Squash-Stretch -> `Stage 3` Text/Callouts -> `Stage 4` Evolution/Climax).
 * Automatically bypassed (`all = 1.0`) on same-world continuous camera flows (`continuedFromPrev`).
 */

import { finiteClamp, safeString } from "./safe_props.mjs";

export const CHOREOGRAPHY_MODES = Object.freeze(["instant", "staged_5", "hook_fast"]);

const TIMING_PROFILES = Object.freeze({
  staged_5: Object.freeze({
    s0Start: 0,
    s0End: 180,
    s1Start: 120,
    s1End: 360,
    s2Start: 220,
    s2End: 480,
    s3Start: 380,
    s3End: 650,
    s4Start: 650,
    staggerStepMs: 55,
  }),
  hook_fast: Object.freeze({
    s0Start: 0,
    s0End: 60,
    s1Start: 50,
    s1End: 140,
    s2Start: 100,
    s2End: 220,
    s3Start: 180,
    s3End: 340,
    s4Start: 340,
    staggerStepMs: 35,
  }),
});

function smoothstep01(x) {
  const t = finiteClamp(x, 0, 1, 0);
  return t * t * (3 - 2 * t);
}

function easeOutBack(x) {
  const t = finiteClamp(x, 0, 1, 0);
  const c1 = 1.5;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

function rampWindow(tMs, startMs, endMs) {
  if (endMs <= startMs) return tMs >= startMs ? 1 : 0;
  return finiteClamp((tMs - startMs) / (endMs - startMs), 0, 1, 0);
}

/**
 * Evaluate deterministic 5-stage progressive choreography state at `localTimeMs`.
 *
 * @param {number} localTimeMs
 * @param {{
 *   mode?: "instant" | "staged_5" | "hook_fast",
 *   durationMs?: number,
 *   continuedFromPrev?: boolean,
 *   isHook?: boolean,
 *   textAnchorMs?: number | null,
 * }} [opts={}]
 */
export function evaluateStageChoreography(localTimeMs, opts = {}) {
  const rawMode = safeString(opts?.mode, "").toLowerCase();
  const mode =
    rawMode === "staged_5" || rawMode === "hook_fast"
      ? rawMode
      : rawMode === "instant"
        ? "instant"
        : opts?.isHook === true
          ? "hook_fast"
          : "instant";
  const dur = Math.max(1, finiteClamp(opts?.durationMs ?? 2500, 1, 3_600_000, 2500));
  const t = finiteClamp(localTimeMs ?? 0, 0, dur, 0);
  const continuedFromPrev = Boolean(opts?.continuedFromPrev);

  if (mode === "instant" || continuedFromPrev) {
    const evo = smoothstep01(t / dur);
    return {
      mode,
      stageIndex: 4,
      skippedForContinuity: continuedFromPrev,
      bgAlpha: 1,
      lightIntensity: 1,
      setProgress: 1,
      actorAlpha: 1,
      actorScaleX: 1,
      actorScaleY: 1,
      actorOffsetY: 0,
      textAlpha: 1,
      textRevealProgress: 1,
      evolutionProgress: Number(evo.toFixed(5)),
      climaxPulse: Number(Math.sin(evo * Math.PI).toFixed(5)),
    };
  }

  const p = TIMING_PROFILES[mode];
  // Scale down windows proportionally for beats shorter than 900ms so all 5 stages still complete
  const scale = dur < 900 ? Math.max(0.08, dur / 900) : 1;
  const s0u = smoothstep01(rampWindow(t, p.s0Start * scale, p.s0End * scale));
  const s1u = smoothstep01(rampWindow(t, p.s1Start * scale, p.s1End * scale));
  const s2Raw = rampWindow(t, p.s2Start * scale, p.s2End * scale);
  const s2u = smoothstep01(s2Raw);
  const s2Pop = easeOutBack(s2Raw);

  const textStart =
    opts?.textAnchorMs !== undefined && opts?.textAnchorMs !== null && Number.isFinite(Number(opts.textAnchorMs))
      ? Math.max(0, Number(opts.textAnchorMs))
      : p.s3Start * scale;
  const textDur = Math.max(Math.min(80, dur * 0.25), (p.s3End - p.s3Start) * scale);
  const s3u = smoothstep01(rampWindow(t, textStart, textStart + textDur));

  const s4Start = Math.max(p.s4Start * scale, textStart + textDur);
  const evo = dur > s4Start ? smoothstep01(rampWindow(t, s4Start, dur)) : t >= s4Start ? 1 : 0;

  // Squash-and-stretch on Stage 2 actor landing (conserves area: scaleX * scaleY ~= 1)
  const stretchAmt = Math.sin(s2Raw * Math.PI) * 0.08;
  const actorScaleX = 0.86 + 0.14 * s2Pop + stretchAmt;
  const actorScaleY = 0.86 + 0.14 * s2Pop - stretchAmt * 0.85;
  const actorOffsetY = (1 - s2Pop) * 38;

  let stageIndex = 0;
  if (t >= s4Start) stageIndex = 4;
  else if (t >= textStart) stageIndex = 3;
  else if (t >= p.s2Start * scale) stageIndex = 2;
  else if (t >= p.s1Start * scale) stageIndex = 1;

  return {
    mode,
    stageIndex,
    skippedForContinuity: false,
    bgAlpha: Number(finiteClamp(0.25 + 0.75 * s0u, 0, 1, 1).toFixed(5)),
    lightIntensity: Number(finiteClamp(0.35 + 0.65 * s0u, 0, 1, 1).toFixed(5)),
    setProgress: Number(s1u.toFixed(5)),
    actorAlpha: Number(finiteClamp(s2u * 1.15, 0, 1, 1).toFixed(5)),
    actorScaleX: Number(finiteClamp(actorScaleX, 0.7, 1.25, 1).toFixed(5)),
    actorScaleY: Number(finiteClamp(actorScaleY, 0.7, 1.25, 1).toFixed(5)),
    actorOffsetY: Number(actorOffsetY.toFixed(2)),
    textAlpha: Number(s3u.toFixed(5)),
    textRevealProgress: Number(s3u.toFixed(5)),
    evolutionProgress: Number(evo.toFixed(5)),
    climaxPulse: Number(Math.sin(evo * Math.PI).toFixed(5)),
  };
}

/**
 * Evaluate staggered entrance for individual set props or callout items (`40-80ms` stagger).
 * @param {number} localTimeMs
 * @param {number} itemIndex
 * @param {{ mode?: "instant" | "staged_5" | "hook_fast", baseStartMs?: number, stepMs?: number, itemDurationMs?: number, continuedFromPrev?: boolean }} [opts={}]
 */
export function evaluateStaggeredItem(localTimeMs, itemIndex = 0, opts = {}) {
  const mode = safeString(opts?.mode, "instant").toLowerCase();
  if (mode === "instant" || opts?.continuedFromPrev) {
    return { alpha: 1, scale: 1, offsetY: 0, progress: 1 };
  }
  const prof = TIMING_PROFILES[mode === "hook_fast" ? "hook_fast" : "staged_5"];
  const idx = Math.max(0, Math.min(24, Math.floor(Number(itemIndex || 0))));
  const stepMs = finiteClamp(opts?.stepMs ?? prof.staggerStepMs, 20, 150, prof.staggerStepMs);
  const startMs = finiteClamp(opts?.baseStartMs ?? prof.s1Start, 0, 60_000, prof.s1Start) + idx * stepMs;
  const itemDur = finiteClamp(opts?.itemDurationMs ?? 200, 40, 1500, 200);
  const u = rampWindow(Number(localTimeMs || 0), startMs, startMs + itemDur);
  const s = smoothstep01(u);
  const pop = easeOutBack(u);
  return {
    alpha: Number(s.toFixed(5)),
    scale: Number(finiteClamp(0.84 + 0.16 * pop, 0.7, 1.15, 1).toFixed(5)),
    offsetY: Number(((1 - pop) * 24).toFixed(2)),
    progress: Number(s.toFixed(5)),
  };
}
