/**
 * Pure-ESM Parametric Coarticulation Mouth Morpher & Co-Speech Facial Acting Engine.
 * Zero external dependencies, deterministic PRNG-free, DOM-safe, zero mutable frame history.
 * 100% deterministic under arbitrary random seek order.
 */

import { LIMITS, finiteClamp, sanitizeCssColor } from "./safe_props.mjs";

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
  const code = String(raw || fallback).trim().toUpperCase();
  return VALID_VISEMES.has(code) ? code : fallback;
}

function getToneProfile(toneTag) {
  const key = String(toneTag || "neutral").trim().toLowerCase();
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

/**
 * Bounded O(log N) binary search for the active viseme cue index at `timeMs`.
 * Falls back to a bounded linear scan if cues are not monotonic.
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

  let lo = 0;
  let hi = n - 1;
  let sortedHint = true;

  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const cue = cues[mid];
    if (!cue || typeof cue !== "object") {
      sortedHint = false;
      break;
    }
    const s = Number(cue.start_ms ?? 0);
    const e = Number(cue.end_ms ?? s);
    if (!Number.isFinite(s) || !Number.isFinite(e)) {
      sortedHint = false;
      break;
    }
    if (t >= s && t < e) {
      return mid;
    }
    if (t < s) {
      hi = mid - 1;
    } else {
      lo = mid + 1;
    }
  }

  // Fallback check if caller passed unsorted cue array (bounded by MAX_VISEME_CUES).
  if (!sortedHint || (n > 1 && Number(cues[0]?.start_ms ?? 0) > Number(cues[n - 1]?.start_ms ?? 0))) {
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
  }
  return -1;
}

/**
 * Resolve the active viseme cue array and matching clock (`global_ms` vs beat-local).
 *
 * Precedence:
 * 1. Explicit beat-local override (`puppetCfg.visemeCues` / `beatProps.visemeCues`) -> `localTimeMs`
 * 2. Bundle per-speaker track (`viseme_tracks[speakerId]`) -> global `timeMs`
 * 3. Bundle global cues (`bundle.viseme_cues`) -> global `timeMs`
 * 4. Direct `state.visemeCues` -> global `timeMs` iff `visemeTimebase === "global_ms"`, else `localTimeMs`
 */
export function resolveVisemeTrackAndClock(
  state,
  speakerId = "narrator",
  beatProps = null,
  puppetCfg = null,
) {
  const safeSpeaker = String(speakerId || "narrator").trim() || "narrator";
  const localMs = Math.max(0, finiteClamp(state?.localTimeMs ?? state?.timeMs ?? 0, 0, 1e12, 0));
  const globalMs = Math.max(0, finiteClamp(state?.timeMs ?? state?.localTimeMs ?? 0, 0, 1e12, 0));

  const localOverride = Array.isArray(puppetCfg?.visemeCues)
    ? puppetCfg.visemeCues
    : Array.isArray(beatProps?.visemeCues)
      ? beatProps.visemeCues
      : null;
  if (localOverride) {
    const explicitTb = String(puppetCfg?.viseme_timebase || beatProps?.viseme_timebase || "").toLowerCase();
    const useGlobal = explicitTb === "global_ms";
    return {
      cues: localOverride,
      clockMs: useGlobal ? globalMs : localMs,
      timebase: useGlobal ? "global_ms" : "local_ms",
      speakerId: safeSpeaker,
    };
  }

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

  if (Array.isArray(state?.visemeCues)) {
    const tb = String(state?.visemeTimebase || state?.bundle?.viseme_timebase || "").toLowerCase();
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

  let pose = blendTargets(cTgt, cAmp, cTgt, cAmp, 0, profile.openScale);

  // 1. Outgoing coarticulation into next cue `n`
  let blendedOut = false;
  if (n && typeof n === "object" && Math.abs(Number(n.start_ms ?? 0) - cEnd) <= 5) {
    const nCode = normalizeVisemeCode(n.viseme || n.value, "X");
    if (nCode !== cCode) {
      const nTgt = VISEME_TARGETS[nCode];
      const nAmp = cueAmp(n, nCode);
      const nDur = Math.max(1, Number(n.end_ms ?? cEnd) - Number(n.start_ms ?? cEnd));

      if (cCode === "A") {
        // CharAI bilabial seal rule: stay 100% sealed until 10ms before release!
        const releaseStart = cEnd - Math.min(10, cDur * 0.2);
        if (t > releaseStart) {
          const u = smoothstep((t - releaseStart) / 45);
          pose = blendTargets(cTgt, cAmp, nTgt, nAmp, u, profile.openScale);
          blendedOut = true;
        }
      } else if (nCode === "A") {
        // Close rapidly into bilabial seal ending right at cEnd
        const closeWin = Math.min(40, cDur * 0.45);
        const closeStart = cEnd - closeWin;
        if (t > closeStart) {
          const u = smoothstep((t - closeStart) / Math.max(1, closeWin));
          pose = blendTargets(cTgt, cAmp, nTgt, nAmp, u, profile.openScale);
          blendedOut = true;
        }
      } else {
        const win = transitionWindowMs(cCode, nCode);
        const halfWin = Math.min(win * 0.5, cDur * 0.45, nDur * 0.45);
        const blendStart = cEnd - halfWin;
        if (t > blendStart && halfWin > 0) {
          const u = smoothstep((t - blendStart) / (2 * halfWin));
          pose = blendTargets(cTgt, cAmp, nTgt, nAmp, u, profile.openScale);
          blendedOut = true;
        }
      }
    }
  }

  // 2. Incoming tail of coarticulation from previous cue `p` (guarantees C1 boundary continuity!)
  if (!blendedOut && p && typeof p === "object" && Math.abs(cStart - Number(p.end_ms ?? 0)) <= 5) {
    const pCode = normalizeVisemeCode(p.viseme || p.value, "X");
    if (pCode !== cCode && cCode !== "A") {
      const pTgt = VISEME_TARGETS[pCode];
      const pAmp = cueAmp(p, pCode);
      const pDur = Math.max(1, Number(p.end_ms ?? cStart) - Number(p.start_ms ?? cStart));

      if (pCode === "A") {
        // Finish the 45ms bilabial release across [cStart, cStart + 35ms]
        const preLead = Math.min(10, pDur * 0.2);
        const postRelease = 45 - preLead;
        if (t < cStart + postRelease) {
          const u = smoothstep((t - (cStart - preLead)) / 45);
          pose = blendTargets(pTgt, pAmp, cTgt, cAmp, u, profile.openScale);
        }
      } else {
        const win = transitionWindowMs(pCode, cCode);
        const halfWin = Math.min(win * 0.5, pDur * 0.45, cDur * 0.45);
        if (t < cStart + halfWin && halfWin > 0) {
          const u = smoothstep((t - (cStart - halfWin)) / (2 * halfWin));
          pose = blendTargets(pTgt, pAmp, cTgt, cAmp, u, profile.openScale);
        }
      }
    }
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
    const emo = String(emotion || "neutral").toLowerCase();
    let smileLift = 6 * s;
    if (emo === "happy" || emo === "excited") {
      smileLift = 11 * s;
    } else if (emo === "serious" || emo === "angry" || emo === "shocked") {
      smileLift = -4 * s;
    } else if (emo === "sad") {
      smileLift = -9 * s;
    }
    // Bilabial compression flattens smile and thickens lip stroke by +30%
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

  // Outer cavity fill
  ctx.fillStyle = cavityColor;
  ctx.beginPath();
  ctx.ellipse(safeCx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.fill();

  // Clip teeth & tongue strictly inside mouth contour when Canvas2D clip() is supported
  const canClip = typeof ctx.clip === "function";
  if (canClip) {
    ctx.save();
    ctx.beginPath();
    ctx.ellipse(safeCx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.clip();
  }

  // Upper teeth band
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

    // Clenched teeth horizontal bite line ('B')
    if (teeth > 0.75 && jawOpen < 0.3 && lipPress < 0.3) {
      ctx.beginPath();
      ctx.moveTo(safeCx - rx * 0.85, cy);
      ctx.lineTo(safeCx + rx * 0.85, cy);
      ctx.stroke();
    }
  }

  // Tongue arc (rises toward upper palate on lateral 'H')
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

  // Final lip outline on top
  ctx.beginPath();
  ctx.ellipse(safeCx, cy, rx, ry, 0, 0, Math.PI * 2);
  ctx.stroke();

  // Labiodental lower-lip bite curve ('G' /f, v/)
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

/**
 * Asymmetric cartoon impulse: fast 60ms smoothstep attack, 280ms quadratic ease-out decay.
 */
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

/**
 * Anticipation-led emphasis hand gesture envelope (Stickman-Director pattern):
 * -120ms anticipation -> 120ms attack -> 200ms hold -> 320ms smoothstep release.
 */
function emphasisHandEnvelope(deltaMs) {
  if (deltaMs < -120 || deltaMs > 640) {
    return 0;
  }
  if (deltaMs < 0) {
    // Subtle wind-up rise before word onset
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
 * Evaluate 100% deterministic, stateless speech-synchronized facial micro-acting at `timeMs`.
 */
export function evaluateFacialActingAtTime({
  timeMs = 0,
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
  const t = Math.max(0, finiteClamp(timeMs, 0, 1e12, 0));
  const profile = getToneProfile(toneTag);
  const safeSeed = Number.isFinite(seed) ? Math.trunc(seed) : 42;
  const cueList = Array.isArray(cues) ? cues : [];
  const nCues = Math.min(cueList.length, LIMITS.MAX_VISEME_CUES);

  const activeIdx = resolveVisemeCueIndexBinary(cueList, t);
  const activeCue = activeIdx >= 0 ? cueList[activeIdx] : null;
  const listening = Boolean(activeCue?.listening);
  const activeSpeakerId = typeof activeCue?.active_speaker_id === "string" ? activeCue.active_speaker_id : null;
  const isSpeaking = Boolean(activeCue && normalizeVisemeCode(activeCue.viseme || activeCue.value, "X") !== "X");

  // 1. Local stress & emphasis impulse scan (bounded +-12 cues around activeIdx)
  let stressPulse = 0;
  let emphPulse = 0;
  let handLift = 0;

  if (nCues > 0) {
    const center = activeIdx >= 0 ? activeIdx : 0;
    const scanLo = Math.max(0, center - 12);
    const scanHi = Math.min(nCues - 1, center + 12);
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
      const delta = t - cs;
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

  // 2. Active phrase check + listener acknowledgment nod (+2.5 deg after active speaker finishes phrase)
  const spkPhrases = Array.isArray(phrases) ? phrases : [];
  let inLongPhrasePhase = -1;
  for (let i = 0; i < Math.min(spkPhrases.length, 256); i += 1) {
    const pair = spkPhrases[i];
    if (!Array.isArray(pair) || pair.length < 2) {
      continue;
    }
    const ps = Number(pair[0]);
    const pe = Number(pair[1]);
    if (t >= ps && t <= pe && pe - ps > 700) {
      inLongPhrasePhase = (t - ps) / (pe - ps);
      break;
    }
  }

  let listenerNodDeg = 0;
  if (listening && allPhrases && typeof allPhrases === "object") {
    const partnerKey = activeSpeakerId || "";
    const partnerPhrases =
      partnerKey && Object.hasOwn(allPhrases, partnerKey) && Array.isArray(allPhrases[partnerKey])
        ? allPhrases[partnerKey]
        : [];
    for (let i = 0; i < Math.min(partnerPhrases.length, 256); i += 1) {
      const pair = partnerPhrases[i];
      if (!Array.isArray(pair) || pair.length < 2) {
        continue;
      }
      const dt = t - (Number(pair[1]) + 80);
      if (dt >= 0 && dt <= 350) {
        listenerNodDeg = Math.max(listenerNodDeg, 2.5 * Math.sin((Math.PI * dt) / 350));
      }
    }
  }

  // 3. Head bob, tilt, and eyebrow lift
  const breath = Math.sin((t / 1000) * 1.9 + safeSeed * 0.17);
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
  const explicitGaze = String(gazeTarget || "").trim().toLowerCase();

  if (explicitGaze === "left") {
    targetGazeX = -0.45;
  } else if (explicitGaze === "right") {
    targetGazeX = 0.45;
  } else if (explicitGaze === "up") {
    targetGazeY = -0.4;
  } else if (explicitGaze === "partner") {
    targetGazeX = safePartnerX;
  } else if (listening) {
    targetGazeX = safePartnerX;
    targetGazeY = -0.02;
  } else if (inLongPhrasePhase >= 0 && inLongPhrasePhase <= 0.4 && stressPulse < 0.25) {
    // CharAI phrase-formulation gaze aversion, snapping back on stressed words
    const dir = (safeSeed & 1) === 0 ? -1 : 1;
    targetGazeX = dir * 0.28 * profile.gazeAway;
    targetGazeY = -0.22 * profile.gazeAway;
  } else if (!isSpeaking) {
    targetGazeX = Math.sin((t / 1000) * 0.45 + safeSeed) * 0.12;
  }

  // 5. Collect deterministic blink triggers on speaker switches & beat/emotion turns (<= 64)
  const extraBlinkTimesMs = [];
  if (nCues > 1) {
    let prevListening = Boolean(cueList[0]?.listening);
    for (let i = 1; i < nCues && extraBlinkTimesMs.length < 48; i += 1) {
      const curListening = Boolean(cueList[i]?.listening);
      if (curListening !== prevListening) {
        const switchMs = Number(cueList[i]?.start_ms ?? 0);
        if (Number.isFinite(switchMs) && switchMs > 0) {
          extraBlinkTimesMs.push(switchMs + 20);
        }
        prevListening = curListening;
      }
    }
  }
  if (Array.isArray(beatTransitions)) {
    for (let i = 0; i < beatTransitions.length && extraBlinkTimesMs.length < 64; i += 1) {
      const bt = Number(beatTransitions[i]);
      if (Number.isFinite(bt) && bt > 0) {
        extraBlinkTimesMs.push(bt + 20);
      }
    }
  }

  return {
    speakerId: String(speakerId || "narrator"),
    toneTag: String(toneTag || "neutral"),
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
