/**
 * Pure-ESM Parametric Coarticulation Mouth Morpher & Co-Speech Facial Acting Engine.
 * Zero external dependencies, deterministic PRNG-free, DOM-safe, zero mutable frame history.
 * 100% deterministic under arbitrary random seek order.
 */

import { LIMITS, finiteClamp, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const VALID_VISEMES = new Set(["A", "B", "C", "D", "E", "F", "G", "H", "X"]);

/**
 * Preston Blair / Rhubarb 9-viseme continuous parametric mouth targets.
 */
export const VISEME_TARGETS = Object.freeze({
  X: Object.freeze({ jawOpen: 0.0, width: 0.95, round: 0.0, teeth: 0.0, tongue: 0.0, lipPress: 0.0 }),
  A: Object.freeze({ jawOpen: 0.0, width: 0.92, round: 0.0, teeth: 0.0, tongue: 0.0, lipPress: 1.0 }),
  B: Object.freeze({ jawOpen: 0.24, width: 1.05, round: 0.05, teeth: 0.95, tongue: 0.05, lipPress: 0.15 }),
  C: Object.freeze({ jawOpen: 0.48, width: 1.18, round: 0.0, teeth: 0.55, tongue: 0.2, lipPress: 0.0 }),
  D: Object.freeze({ jawOpen: 0.95, width: 1.08, round: 0.08, teeth: 0.4, tongue: 0.45, lipPress: 0.0 }),
  E: Object.freeze({ jawOpen: 0.68, width: 0.72, round: 0.68, teeth: 0.05, tongue: 0.2, lipPress: 0.0 }),
  F: Object.freeze({ jawOpen: 0.36, width: 0.46, round: 1.0, teeth: 0.0, tongue: 0.0, lipPress: 0.2 }),
  G: Object.freeze({ jawOpen: 0.16, width: 0.98, round: 0.0, teeth: 1.0, tongue: 0.0, lipPress: 0.45 }),
  H: Object.freeze({ jawOpen: 0.58, width: 0.96, round: 0.05, teeth: 0.45, tongue: 1.0, lipPress: 0.0 }),
});

/**
 * Maps all 5 PersianCraft PERSIAN_TONE_PRESETS (+ neutral) to co-speech acting profiles.
 */
export const TONE_ACTING_PROFILES = Object.freeze({
  neutral: Object.freeze({
    openScale: 1.0,
    nodAmpDeg: 3.0,
    browLift: 0.45,
    lidScale: 1.0,
    handAmp: 0.7,
    gazeAway: 0.4,
    asymBrow: false,
  }),
  conversational_tehrani: Object.freeze({
    openScale: 1.0,
    nodAmpDeg: 3.5,
    browLift: 0.55,
    lidScale: 1.0,
    handAmp: 0.75,
    gazeAway: 0.6,
    asymBrow: false,
  }),
  fast_viral_explainer: Object.freeze({
    openScale: 1.22,
    nodAmpDeg: 5.2,
    browLift: 1.15,
    lidScale: 1.12,
    handAmp: 1.25,
    gazeAway: 0.25,
    asymBrow: false,
  }),
  suspense_dramatic: Object.freeze({
    openScale: 0.65,
    nodAmpDeg: 1.8,
    browLift: -0.45,
    lidScale: 0.86,
    handAmp: 0.3,
    gazeAway: 0.2,
    asymBrow: false,
  }),
  sarcastic_genz: Object.freeze({
    openScale: 0.95,
    nodAmpDeg: 2.6,
    browLift: 0.4,
    lidScale: 0.88,
    handAmp: 0.65,
    gazeAway: 0.8,
    asymBrow: true,
  }),
  newsreader_doc: Object.freeze({
    openScale: 1.04,
    nodAmpDeg: 2.2,
    browLift: 0.3,
    lidScale: 0.98,
    handAmp: 0.5,
    gazeAway: 0.15,
    asymBrow: false,
  }),
});

function smoothstep(t) {
  const c = finiteClamp(t, 0, 1, 0);
  return c * c * (3 - 2 * c);
}

function normalizeVisemeCode(raw, fallback = "X") {
  const s = safeString(raw, fallback).toUpperCase();
  return VALID_VISEMES.has(s) ? s : fallback;
}

function getToneProfile(toneTag) {
  const key = safeString(toneTag, "neutral").toLowerCase();
  if (Object.hasOwn(TONE_ACTING_PROFILES, key)) {
    return TONE_ACTING_PROFILES[key];
  }
  return TONE_ACTING_PROFILES.neutral;
}

function cueAmp(cue, code) {
  if (code === "X" || code === "A") {
    return 0;
  }
  if (cue && typeof cue === "object" && cue.jaw_amp !== undefined && cue.jaw_amp !== null) {
    return finiteClamp(cue.jaw_amp, 0.0, 1.25, 0.85);
  }
  if (cue && cue.emph) {
    return 1.2;
  }
  if (cue && cue.stress) {
    return 1.08;
  }
  return 0.85;
}

// Pure structural cache keyed by cue array identity (no frame-order dependence).
const _disjointTrackCache = new WeakMap();

/**
 * Return true iff `cues[0..n-1]` is strictly finite, sorted, and pairwise disjoint (`s >= prevEnd`).
 * Memoized per array identity & length so sorted tracks run O(log N) after 1 verification pass.
 */
function isSortedDisjointCueList(cues, n) {
  const cached = _disjointTrackCache.get(cues);
  if (cached && cached.len === cues.length) {
    return cached.ok;
  }
  let ok = true;
  let prevEnd = -Infinity;
  for (let i = 0; i < n; i += 1) {
    const cue = cues[i];
    if (!cue || typeof cue !== "object") {
      ok = false;
      break;
    }
    const s = Number(cue.start_ms ?? 0);
    const e = Number(cue.end_ms ?? s);
    if (!Number.isFinite(s) || !Number.isFinite(e) || e <= s || s < prevEnd) {
      ok = false;
      break;
    }
    prevEnd = e;
  }
  _disjointTrackCache.set(cues, { len: cues.length, ok });
  return ok;
}

/**
 * Bounded cue lookup: O(log N) binary search on verified sorted disjoint tracks, and exact
 * bounded first-match scan on legacy unsorted or overlapping cue arrays.
 *
 * @param {Array<object> | null | undefined} cues
 * @param {number} timeMs
 * @returns {number} Matching index or -1
 */
export function resolveVisemeCueIndexBinary(cues, timeMs) {
  if (!Array.isArray(cues) || cues.length === 0) {
    return -1;
  }
  const t = finiteClamp(timeMs, -1e9, 1e12, 0);
  const n = Math.min(cues.length, LIMITS.MAX_VISEME_CUES);

  if (isSortedDisjointCueList(cues, n)) {
    let lo = 0;
    let hi = n - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      const cue = cues[mid];
      const s = Number(cue.start_ms ?? 0);
      const e = Number(cue.end_ms ?? s);
      if (t >= s && t < e) {
        return mid;
      }
      if (t < s) {
        hi = mid - 1;
      } else {
        lo = mid + 1;
      }
    }
    return -1;
  }

  // Exact first-match bounded scan for unsorted or overlapping legacy cue lists.
  for (let i = 0; i < n; i += 1) {
    const cue = cues[i];
    if (!cue || typeof cue !== "object") {
      continue;
    }
    const s = Number(cue.start_ms ?? 0);
    const e = Number(cue.end_ms ?? s);
    if (Number.isFinite(s) && Number.isFinite(e) && t >= s && t < e) {
      return i;
    }
  }
  return -1;
}

/**
 * Locate the nearest cue index / insertion point at `timeMs` for sorted tracks so stress/hand
 * pulses stay continuous across cue gaps rather than resetting scan center to index 0.
 */
function findNearestCueIndex(cues, timeMs, n) {
  if (n <= 0) {
    return 0;
  }
  if (!isSortedDisjointCueList(cues, n)) {
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < n; i += 1) {
      const s = Number(cues[i]?.start_ms ?? 0);
      if (Number.isFinite(s)) {
        const d = Math.abs(timeMs - s);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = i;
        }
      }
    }
    return bestIdx;
  }
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    const s = Number(cues[mid]?.start_ms ?? 0);
    if (s <= timeMs) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return Math.max(0, Math.min(n - 1, lo - 1));
}

/**
 * Resolve the active viseme cue array and matching clock (`global_ms` vs beat-local).
 * Always reads `viseme_timebase` from the SAME source object that supplied `visemeCues`!
 *
 * Precedence:
 * 1. Explicit beat override (`beatPropPuppet` -> `beatPuppetState` -> `beatProps`) -> `localTimeMs`
 *    unless that exact source sets `viseme_timebase === "global_ms"`.
 * 2. Bundle per-speaker track (`viseme_tracks[speakerId]`) -> global `timeMs`
 * 3. Bundle global cues (`bundle.viseme_cues` / `bundle.puppet.visemeCues`) -> global `timeMs`
 * 4. Direct `state.visemeCues` -> global `timeMs` iff `visemeTimebase === "global_ms"`, else `localTimeMs`
 */
export function resolveVisemeTrackAndClock(
  state,
  speakerId = "narrator",
  beatProps = null,
  puppetCfg = null,
  sources = null,
) {
  const safeSpeaker = safeString(speakerId, "narrator");
  const localMs = Math.max(
    0,
    finiteClamp(state?.audioLocalTimeMs ?? state?.localTimeMs ?? state?.timeMs ?? 0, 0, 1e12, 0),
  );
  const globalMs = Math.max(0, finiteClamp(state?.timeMs ?? state?.localTimeMs ?? 0, 0, 1e12, 0));

  // 1. Source-coupled beat override lookup (never leaks bundle.puppet.viseme_timebase onto local beat cues)
  const beatOverrideCandidates = sources
    ? [sources.beatPropPuppet, sources.beatPuppetState, sources.beatProps]
    : [puppetCfg, beatProps];
  for (let i = 0; i < beatOverrideCandidates.length; i += 1) {
    const src = beatOverrideCandidates[i];
    if (src && typeof src === "object" && Array.isArray(src.visemeCues)) {
      const srcTb = safeString(src.viseme_timebase, "").toLowerCase();
      const useGlobal = srcTb === "global_ms";
      return {
        cues: src.visemeCues,
        clockMs: useGlobal ? globalMs : localMs,
        timebase: useGlobal ? "global_ms" : "local_ms",
        speakerId: safeSpeaker,
      };
    }
  }

  // 2. Bundle per-speaker track
  const tracks =
    (state?.visemeTracks && typeof state.visemeTracks === "object" && !Array.isArray(state.visemeTracks)
      ? state.visemeTracks
      : null) ||
    (state?.bundle?.viseme_tracks &&
    typeof state.bundle.viseme_tracks === "object" &&
    !Array.isArray(state.bundle.viseme_tracks)
      ? state.bundle.viseme_tracks
      : null);

  if (tracks && Object.hasOwn(tracks, safeSpeaker) && Array.isArray(tracks[safeSpeaker])) {
    return {
      cues: tracks[safeSpeaker],
      clockMs: globalMs,
      timebase: "global_ms",
      speakerId: safeSpeaker,
    };
  }

  // 3. Bundle global cues (or bundle.puppet.visemeCues)
  const bundleCues = Array.isArray(state?.bundle?.viseme_cues)
    ? state.bundle.viseme_cues
    : Array.isArray(state?.bundle?.visemeCues)
      ? state.bundle.visemeCues
      : null;
  if (bundleCues) {
    return {
      cues: bundleCues,
      clockMs: globalMs,
      timebase: "global_ms",
      speakerId: safeSpeaker,
    };
  }
  const bundlePuppetSrc = sources?.bundlePuppet || state?.bundle?.puppet;
  if (bundlePuppetSrc && typeof bundlePuppetSrc === "object" && Array.isArray(bundlePuppetSrc.visemeCues)) {
    const bpTb = safeString(bundlePuppetSrc.viseme_timebase, "").toLowerCase();
    const useGlobal = bpTb === "global_ms";
    return {
      cues: bundlePuppetSrc.visemeCues,
      clockMs: useGlobal ? globalMs : localMs,
      timebase: useGlobal ? "global_ms" : "local_ms",
      speakerId: safeSpeaker,
    };
  }

  // 4. Direct state.visemeCues (backward compatibility for legacy unit tests)
  if (Array.isArray(state?.visemeCues)) {
    const tb = safeString(state?.visemeTimebase || state?.bundle?.viseme_timebase, "").toLowerCase();
    const useGlobal = tb === "global_ms";
    return {
      cues: state.visemeCues,
      clockMs: useGlobal ? globalMs : localMs,
      timebase: useGlobal ? "global_ms" : "local_ms",
      speakerId: safeSpeaker,
    };
  }

  return {
    cues: null,
    clockMs: localMs,
    timebase: "local_ms",
    speakerId: safeSpeaker,
  };
}

function transitionWindowMs(fromCode, toCode) {
  if (fromCode === "A") {
    return 45;
  }
  if (toCode === "A") {
    return 40;
  }
  if ((toCode === "D" || toCode === "E") && (fromCode === "X" || fromCode === "B" || fromCode === "C")) {
    return 50; // Snappy pop-open
  }
  if (fromCode === "D" && toCode === "X") {
    return 85; // Soft slow-close settle
  }
  return 70;
}

function blendTargets(tA, ampA, tB, ampB, u, openScale) {
  const k = finiteClamp(u, 0, 1, 0);
  const inv = 1 - k;
  const rawJaw = tA.jawOpen * ampA * inv + tB.jawOpen * ampB * k;
  return {
    jawOpen: Number(finiteClamp(rawJaw * openScale, 0, 1.25, 0).toFixed(4)),
    width: Number((tA.width * inv + tB.width * k).toFixed(4)),
    round: Number((tA.round * inv + tB.round * k).toFixed(4)),
    teeth: Number((tA.teeth * inv + tB.teeth * k).toFixed(4)),
    tongue: Number((tA.tongue * inv + tB.tongue * k).toFixed(4)),
    lipPress: Number((tA.lipPress * inv + tB.lipPress * k).toFixed(4)),
  };
}

/**
 * Evaluate continuous, coarticulated mouth posture at `timeMs`.
 *
 * Implements:
 * - 70ms smoothstep coarticulation centered across boundaries
 * - CharAI bilabial `A` seal hold (`-10ms` release / `40ms` entry close)
 * - Overlap-safe dual-boundary scaling when a short cue sits between two seals (zero jaw jump!)
 * - Rhubarb pop-open (`50ms`) / slow-close (`85ms`) asymmetry
 * - Acoustic `jaw_amp` & `tone_tag` openness scaling
 */
export function evaluateMouthAtTime(
  cues,
  timeMs,
  { toneTag = "neutral", explicitViseme = null } = {},
) {
  const profile = getToneProfile(toneTag);
  if (explicitViseme) {
    const code = normalizeVisemeCode(explicitViseme, "X");
    const tgt = VISEME_TARGETS[code];
    const amp = code === "X" || code === "A" ? 0 : 0.9;
    return {
      viseme: code,
      ...blendTargets(tgt, amp, tgt, amp, 0, profile.openScale),
      listening: false,
      activeSpeakerId: null,
      cueIndex: -1,
    };
  }

  const idx = resolveVisemeCueIndexBinary(cues, timeMs);
  if (idx < 0) {
    const idle = VISEME_TARGETS.X;
    return {
      viseme: "X",
      jawOpen: idle.jawOpen,
      width: idle.width,
      round: idle.round,
      teeth: idle.teeth,
      tongue: idle.tongue,
      lipPress: idle.lipPress,
      listening: false,
      activeSpeakerId: null,
      cueIndex: -1,
    };
  }

  const nLimit = Math.min(cues.length, LIMITS.MAX_VISEME_CUES);
  const c = cues[idx];
  const p = idx > 0 ? cues[idx - 1] : null;
  const n = idx + 1 < nLimit ? cues[idx + 1] : null;

  const t = finiteClamp(timeMs, 0, 1e12, 0);
  const cStart = Number(c.start_ms ?? 0);
  const cEnd = Number(c.end_ms ?? cStart);
  const cDur = Math.max(1, cEnd - cStart);
  const cCode = normalizeVisemeCode(c.viseme || c.value, "X");
  const cTgt = VISEME_TARGETS[cCode];
  const cAmp = cueAmp(c, cCode);

  const hasPrev = Boolean(p && typeof p === "object" && Math.abs(cStart - Number(p.end_ms ?? 0)) <= 5);
  const hasNext = Boolean(n && typeof n === "object" && Math.abs(Number(n.start_ms ?? 0) - cEnd) <= 5);
  const pCode = hasPrev ? normalizeVisemeCode(p.viseme || p.value, "X") : cCode;
  const nCode = hasNext ? normalizeVisemeCode(n.viseme || n.value, "X") : cCode;

  // Precompute incoming & outgoing transition spans inside [cStart, cEnd] so a short cue between
  // two seals (e.g. A -> short D -> A) blends continuously without any midpoint jaw discontinuity!
  let inActive = false;
  let inPreLead = 0;
  let inSpan = 0;
  let inTotal = 1;
  if (hasPrev && pCode !== cCode && cCode !== "A") {
    const pDur = Math.max(1, Number(p.end_ms ?? cStart) - Number(p.start_ms ?? cStart));
    inActive = true;
    if (pCode === "A") {
      inPreLead = Math.min(10, pDur * 0.2);
      inSpan = Math.min(45 - inPreLead, cDur);
      inTotal = inPreLead + inSpan;
    } else {
      const win = transitionWindowMs(pCode, cCode);
      const halfWin = Math.min(win * 0.5, pDur * 0.45, cDur * 0.45);
      inPreLead = halfWin;
      inSpan = halfWin;
      inTotal = Math.max(1, 2 * halfWin);
    }
  }

  let outActive = false;
  let outSpan = 0;
  let outTotal = 1;
  if (hasNext && nCode !== cCode) {
    const nDur = Math.max(1, Number(n.end_ms ?? cEnd) - Number(n.start_ms ?? cEnd));
    outActive = true;
    if (cCode === "A") {
      outSpan = Math.min(10, cDur * 0.2);
      outTotal = outSpan + Math.min(45 - outSpan, nDur);
    } else if (nCode === "A") {
      outSpan = Math.min(40, cDur * 0.45);
      outTotal = Math.max(1, outSpan);
    } else {
      const win = transitionWindowMs(cCode, nCode);
      const halfWin = Math.min(win * 0.5, cDur * 0.45, nDur * 0.45);
      outSpan = halfWin;
      outTotal = Math.max(1, 2 * halfWin);
    }
  }

  // If incoming release and outgoing closure overlap inside a short cue, compute a smooth
  // dual-boundary blend so the peak pose transitions smoothly into the outgoing seal!
  let pose = blendTargets(cTgt, cAmp, cTgt, cAmp, 0, profile.openScale);

  const inEnd = cStart + inSpan;
  const outStart = cEnd - outSpan;

  if (inActive && outActive && inEnd > outStart) {
    // Evaluate incoming blend uIn(t) cleanly from p -> c, then apply outgoing blend uOut(t) onto
    // that intermediate pose toward n — 100% C0/C1 continuous across [cStart, cEnd]!
    const pTgt = VISEME_TARGETS[pCode];
    const pAmp = cueAmp(p, pCode);
    const nTgt = VISEME_TARGETS[nCode];
    const nAmp = cueAmp(n, nCode);

    const uIn = t < inEnd && inTotal > 0 ? smoothstep((t - (cStart - inPreLead)) / inTotal) : 1;
    const basePose = blendTargets(pTgt, pAmp, cTgt, cAmp, uIn, profile.openScale);
    if (t > outStart && outTotal > 0) {
      const uOut = smoothstep((t - outStart) / outTotal);
      // Scale-aware continuous lerp from basePose (already tone-scaled) into target n
      const nPose = blendTargets(nTgt, nAmp, nTgt, nAmp, 0, profile.openScale);
      const inv = 1 - uOut;
      pose = {
        jawOpen: Number(finiteClamp(basePose.jawOpen * inv + nPose.jawOpen * uOut, 0, 1.25, 0).toFixed(4)),
        width: Number((basePose.width * inv + nPose.width * uOut).toFixed(4)),
        round: Number((basePose.round * inv + nPose.round * uOut).toFixed(4)),
        teeth: Number((basePose.teeth * inv + nPose.teeth * uOut).toFixed(4)),
        tongue: Number((basePose.tongue * inv + nPose.tongue * uOut).toFixed(4)),
        lipPress: Number((basePose.lipPress * inv + nPose.lipPress * uOut).toFixed(4)),
      };
    } else {
      pose = basePose;
    }
  } else if (outActive && t > outStart && outSpan > 0) {
    const nTgt = VISEME_TARGETS[nCode];
    const nAmp = cueAmp(n, nCode);
    const u = smoothstep((t - outStart) / Math.max(1, outTotal));
    pose = blendTargets(cTgt, cAmp, nTgt, nAmp, u, profile.openScale);
  } else if (inActive && t < inEnd && inSpan > 0) {
    const pTgt = VISEME_TARGETS[pCode];
    const pAmp = cueAmp(p, pCode);
    const u = smoothstep((t - (cStart - inPreLead)) / Math.max(1, inTotal));
    pose = blendTargets(pTgt, pAmp, cTgt, cAmp, u, profile.openScale);
  }

  return {
    viseme: cCode,
    ...pose,
    listening: Boolean(c.listening),
    activeSpeakerId: typeof c.active_speaker_id === "string" ? c.active_speaker_id : null,
    cueIndex: idx,
  };
}

/**
 * Render a continuous parametric mouth pose on Canvas2D.
 * Feature-detects optional Canvas2D methods so lightweight unit-test mocks never throw.
 */
export function drawParametricMouth(
  ctx,
  { cx, mouthY, scale, pose, palette = null, emotion = "neutral" },
) {
  if (!ctx || !pose) {
    return;
  }
  const s = finiteClamp(scale, 0.1, 4.0, 1.0);
  const safeCx = finiteClamp(cx, -1e5, 1e5, 0);
  const safeY = finiteClamp(mouthY, -1e5, 1e5, 0);

  const jawOpen = finiteClamp(pose.jawOpen, 0, 1.25, 0);
  const width = finiteClamp(pose.width, 0.35, 1.4, 1.0);
  const round = finiteClamp(pose.round, 0, 1, 0);
  const teeth = finiteClamp(pose.teeth, 0, 1, 0);
  const tongue = finiteClamp(pose.tongue, 0, 1, 0);
  const lipPress = finiteClamp(pose.lipPress, 0, 1, 0);

  const stroke = sanitizeCssColor(palette?.stroke, "#0f172a") || "#0f172a";
  const cavityColor = "#1e1b4b";
  const teethColor = "#ffffff";
  const tongueColor = "#f43f5e";

  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  // Closed regime (idle 'X' & bilabial seal 'A')
  if (jawOpen < 0.06) {
    const baseW = 26 * width * s;
    const emo = safeString(emotion, "neutral").toLowerCase();
    let smileLift = 6 * s;
    if (emo === "happy" || emo === "excited") {
      smileLift = 11 * s;
    } else if (emo === "serious" || emo === "angry" || emo === "shocked") {
      smileLift = -4 * s;
    } else if (emo === "sad") {
      smileLift = -9 * s;
    }
    const effectiveLift = smileLift * (1 - lipPress);
    const yShift = 2 * lipPress * s;
    ctx.lineWidth = Math.max(2.2, (5.5 + 1.8 * lipPress) * s);
    ctx.beginPath();
    ctx.moveTo(safeCx - baseW, safeY + yShift);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(safeCx, safeY + yShift + effectiveLift, safeCx + baseW, safeY + yShift);
    } else {
      ctx.lineTo(safeCx, safeY + yShift + effectiveLift * 0.5);
      ctx.lineTo(safeCx + baseW, safeY + yShift);
    }
    ctx.stroke();
    ctx.restore();
    return;
  }

  // Open continuous regime
  const rx = Math.max(4 * s, 28 * width * (1 - 0.48 * round) * s);
  const ry = Math.max(3 * s, (4 + 24 * jawOpen) * s);
  const cy = safeY + (2 + 4 * jawOpen) * s;
  ctx.lineWidth = Math.max(2.2, 5.2 * s);

  ctx.fillStyle = cavityColor;
  ctx.beginPath();
  ctx.ellipse(safeCx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();

  const canClip = typeof ctx.clip === "function";
  if (canClip) {
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(safeCx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.clip();
  }

  if (teeth > 0.2) {
    const teethW = rx * 1.45;
    const teethH = Math.min(ry * 0.85, (4 + 7 * teeth) * s);
    ctx.fillStyle = teethColor;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(safeCx - teethW * 0.5, cy - ry + 0.5 * s, teethW, teethH, 3 * s);
    } else {
      ctx.rect(safeCx - teethW * 0.5, cy - ry + 0.5 * s, teethW, teethH);
    }
    ctx.fill();

    if (teeth > 0.75 && jawOpen < 0.3 && lipPress < 0.3) {
      ctx.beginPath();
      ctx.moveTo(safeCx - rx * 0.85, cy);
      ctx.lineTo(safeCx + rx * 0.85, cy);
      ctx.stroke();
    }
  }

  if (tongue > 0.2 && ry > 6 * s) {
    const tongueRx = rx * 0.62;
    const tongueRy = Math.max(3 * s, ry * (0.28 + 0.14 * tongue));
    const tongueY = cy + ry * (0.68 - 0.62 * tongue);
    ctx.fillStyle = tongueColor;
    ctx.beginPath();
    ctx.ellipse(safeCx, tongueY, tongueRx, tongueRy, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  if (canClip) {
    ctx.restore();
  }

  ctx.beginPath();
  ctx.ellipse(safeCx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.stroke();

  if (teeth > 0.75 && lipPress > 0.3) {
    ctx.beginPath();
    ctx.moveTo(safeCx - rx * 0.95, cy + ry * 0.45);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(safeCx, cy + ry * 0.95, safeCx + rx * 0.95, cy + ry * 0.45);
    } else {
      ctx.lineTo(safeCx + rx * 0.95, cy + ry * 0.45);
    }
    ctx.stroke();
  }

  ctx.restore();
}

function asymmetricPulse(elapsedMs) {
  if (elapsedMs < 0 || elapsedMs > 340) {
    return 0;
  }
  if (elapsedMs < 60) {
    return smoothstep(elapsedMs / 60);
  }
  const decay = 1 - (elapsedMs - 60) / 280;
  return decay * decay;
}

function emphasisHandEnvelope(deltaMs) {
  if (deltaMs < -120 || deltaMs > 640) {
    return 0;
  }
  if (deltaMs < 0) {
    return 0.25 * smoothstep((deltaMs + 120) / 120);
  }
  if (deltaMs < 120) {
    return 0.25 + 0.75 * smoothstep(deltaMs / 120);
  }
  if (deltaMs < 320) {
    return 1.0;
  }
  return 1.0 - smoothstep((deltaMs - 320) / 320);
}

/**
 * Evaluate 100% deterministic, stateless speech-synchronized facial micro-acting.
 *
 * Separates `cueTimeMs` (for cue-local mouth/stress/hand lookup) from `bundleTimeMs`
 * (for bundle-level phrase ranges, acknowledgment nods, and beat transition blinks).
 */
export function evaluateFacialActingAtTime({
  timeMs = 0,
  bundleTimeMs = null,
  cues = null,
  phrases = null,
  allPhrases = null,
  speakerId = "narrator",
  toneTag = "neutral",
  gazeTarget = null,
  partnerDirX = 0.36,
  beatTransitions = null,
  seed = 42,
} = {}) {
  const cueT = Math.max(0, finiteClamp(timeMs, 0, 1e12, 0));
  const bundleT =
    bundleTimeMs !== null && bundleTimeMs !== undefined
      ? Math.max(0, finiteClamp(bundleTimeMs, 0, 1e12, cueT))
      : cueT;
  const cueToBundleOffset = bundleT - cueT;

  const safeSpeaker = safeString(speakerId, "narrator");
  const safeTone = safeString(toneTag, "neutral");
  const profile = getToneProfile(safeTone);
  const safeSeed = Number.isFinite(seed) ? Math.trunc(seed) : 42;
  const cueList = Array.isArray(cues) ? cues : [];
  const nCues = Math.min(cueList.length, LIMITS.MAX_VISEME_CUES);

  const activeIdx = resolveVisemeCueIndexBinary(cueList, cueT);
  const activeCue = activeIdx >= 0 ? cueList[activeIdx] : null;
  const listening = Boolean(activeCue?.listening);
  const activeSpeakerId = safeString(activeCue?.active_speaker_id, "") || null;
  const isSpeaking = Boolean(activeCue && normalizeVisemeCode(activeCue.viseme || activeCue.value, "X") !== "X");

  // 1. Local stress & emphasis impulse scan centered on activeIdx or nearest insertion point
  let stressPulse = 0;
  let emphPulse = 0;
  let handLift = 0;
  const scanCenter = activeIdx >= 0 ? activeIdx : findNearestCueIndex(cueList, cueT, nCues);

  if (nCues > 0) {
    const scanLo = Math.max(0, scanCenter - 12);
    const scanHi = Math.min(nCues - 1, scanCenter + 12);
    let lastGestureStart = -1e9;
    for (let i = scanLo; i <= scanHi; i += 1) {
      const cue = cueList[i];
      if (!cue || typeof cue !== "object") {
        continue;
      }
      const cs = Number(cue.start_ms ?? 0);
      if (!Number.isFinite(cs)) {
        continue;
      }
      const delta = cueT - cs;
      if (cue.stress) {
        stressPulse = Math.max(stressPulse, asymmetricPulse(delta));
      }
      if (cue.emph) {
        emphPulse = Math.max(emphPulse, asymmetricPulse(delta));
      }
      if ((cue.emph || cue.stress) && cs - lastGestureStart >= 450) {
        const env = emphasisHandEnvelope(delta);
        if (env > 0) {
          handLift = Math.max(handLift, env * (cue.emph ? 1.0 : 0.72));
        }
        lastGestureStart = cs;
      }
    }
  }

  // 2. Active phrase check (bundle clock) + post-phrase listener acknowledgment nod
  const spkPhrases = Array.isArray(phrases) ? phrases : [];
  let inLongPhrasePhase = -1;
  for (let i = 0; i < Math.min(spkPhrases.length, 256); i += 1) {
    const pair = spkPhrases[i];
    if (!Array.isArray(pair) || pair.length < 2) {
      continue;
    }
    const ps = Number(pair[0]);
    const pe = Number(pair[1]);
    if (bundleT >= ps && bundleT <= pe && pe - ps > 700) {
      inLongPhrasePhase = (bundleT - ps) / (pe - ps);
      break;
    }
  }

  // Listener acknowledgment nod (+2.5 deg over 350ms after partner phrase ends) runs whenever this
  // puppet is silent, even if `listening` already flipped false during the post-phrase pause!
  let listenerNodDeg = 0;
  let recentPartnerId = activeSpeakerId;
  if (!isSpeaking && !recentPartnerId && nCues > 0) {
    for (let i = scanCenter; i >= Math.max(0, scanCenter - 6); i -= 1) {
      const prevCue = cueList[i];
      if (prevCue?.listening && typeof prevCue.active_speaker_id === "string" && prevCue.active_speaker_id) {
        recentPartnerId = prevCue.active_speaker_id;
        break;
      }
    }
  }
  if (!isSpeaking && allPhrases && typeof allPhrases === "object") {
    const partnerKeys = recentPartnerId && Object.hasOwn(allPhrases, recentPartnerId)
      ? [recentPartnerId]
      : Object.keys(allPhrases).filter((k) => k !== safeSpeaker);
    for (let pk = 0; pk < Math.min(partnerKeys.length, 8); pk += 1) {
      const pList = allPhrases[partnerKeys[pk]];
      if (!Array.isArray(pList)) {
        continue;
      }
      for (let i = 0; i < Math.min(pList.length, 256); i += 1) {
        const pair = pList[i];
        if (!Array.isArray(pair) || pair.length < 2) {
          continue;
        }
        const dt = bundleT - (Number(pair[1]) + 80);
        if (dt >= 0 && dt <= 350) {
          listenerNodDeg = Math.max(listenerNodDeg, 2.5 * Math.sin((Math.PI * dt) / 350));
        }
      }
    }
  }

  // 3. Head bob, tilt, and eyebrow lift
  const breath = Math.sin((bundleT / 1000) * 1.9 + safeSeed * 0.17);
  const headBobPx = Number((breath * 2.5 + 3.5 * stressPulse + 6.0 * emphPulse).toFixed(3));
  const headTiltDeg = Number(
    (
      breath * 0.8 +
      profile.nodAmpDeg * (0.6 * stressPulse + 1.0 * emphPulse) +
      listenerNodDeg
    ).toFixed(3),
  );
  const baseBrowLiftPx = 8 * profile.browLift * stressPulse + 14 * emphPulse;
  const leftBrowLiftPx = Number(baseBrowLiftPx.toFixed(3));
  const rightBrowLiftPx = Number(
    (profile.asymBrow ? baseBrowLiftPx * -0.35 : baseBrowLiftPx).toFixed(3),
  );

  // 4. Deterministic gaze routing
  let targetGazeX = 0;
  let targetGazeY = -0.04;
  const safePartnerX = finiteClamp(partnerDirX, -0.8, 0.8, 0.36);
  const explicitGaze = safeString(gazeTarget, "").toLowerCase();

  if (explicitGaze === "left") {
    targetGazeX = -0.45;
  } else if (explicitGaze === "right") {
    targetGazeX = 0.45;
  } else if (explicitGaze === "up") {
    targetGazeY = -0.4;
  } else if (explicitGaze === "partner") {
    targetGazeX = safePartnerX;
  } else if (listening || listenerNodDeg > 0) {
    targetGazeX = safePartnerX;
    targetGazeY = -0.02;
  } else if (inLongPhrasePhase >= 0 && inLongPhrasePhase <= 0.4 && stressPulse < 0.25) {
    const dir = (safeSeed & 1) === 0 ? -1 : 1;
    targetGazeX = dir * 0.28 * profile.gazeAway;
    targetGazeY = -0.22 * profile.gazeAway;
  } else if (!isSpeaking) {
    targetGazeX = Math.sin((bundleT / 1000) * 0.45 + safeSeed) * 0.12;
  }

  // 5. Collect ONLY blink triggers near the current bundle frame [bundleT - 200, bundleT + 40]
  //    before applying the <= 64 cap so Beat #65+ NEVER drops its transition blink!
  const extraBlinkTimesMs = [];
  const winLo = bundleT - 200;
  const winHi = bundleT + 40;

  if (nCues > 1) {
    let prevListening = Boolean(cueList[0]?.listening);
    for (let i = 1; i < nCues && extraBlinkTimesMs.length < 48; i += 1) {
      const curListening = Boolean(cueList[i]?.listening);
      if (curListening !== prevListening) {
        const switchMs = Number(cueList[i]?.start_ms ?? 0);
        const blinkAtBundleMs = switchMs + cueToBundleOffset + 20;
        if (Number.isFinite(switchMs) && switchMs > 0 && blinkAtBundleMs >= winLo && blinkAtBundleMs <= winHi) {
          extraBlinkTimesMs.push(blinkAtBundleMs);
        }
        prevListening = curListening;
      }
    }
  }
  if (Array.isArray(beatTransitions)) {
    for (let i = 0; i < beatTransitions.length && extraBlinkTimesMs.length < 64; i += 1) {
      const bt = Number(beatTransitions[i]);
      const blinkAt = bt + 20;
      if (Number.isFinite(bt) && bt > 0 && blinkAt >= winLo && blinkAt <= winHi) {
        extraBlinkTimesMs.push(blinkAt);
      }
    }
  }

  return {
    speakerId: safeSpeaker,
    toneTag: safeTone,
    isSpeaking,
    listening,
    activeSpeakerId,
    stressPulse: Number(stressPulse.toFixed(4)),
    emphPulse: Number(emphPulse.toFixed(4)),
    handLift: Number(finiteClamp(handLift * profile.handAmp, 0, 1.25, 0).toFixed(4)),
    headBobPx,
    headTiltDeg,
    leftBrowLiftPx,
    rightBrowLiftPx,
    lidScale: profile.lidScale,
    targetGazeX: Number(finiteClamp(targetGazeX, -1, 1, 0).toFixed(4)),
    targetGazeY: Number(finiteClamp(targetGazeY, -1, 1, 0).toFixed(4)),
    extraBlinkTimesMs,
  };
}
