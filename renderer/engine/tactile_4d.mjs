/**
 * Tactile 4D Impact Choreography & Foley Marker Emitter (`tactile_4d.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 4 + v4.3 §23 (`PR C3a`):
 *   - `hit_stop`: Stateless micro-freeze (`40..120ms`) at impact peaks
 *   - `shockwave_ring`: Expanding crisp concentric vector shockwaves (0 `shadowBlur`)
 *   - `chromatic_impact_pulse`: WCAG-safe (`>= 500ms` min interval, `<= 2 Hz`) 2-pass red/cyan offset vector pulse
 *   - `emitTactileFoleyMarkers`: Emits manifest-aligned audio cue descriptors for `config/sfx_manifest.json`
 *   - Zero `Math.random`, zero `shadowBlur`, 100% deterministic Seek Parity
 */

import { finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const SUPPORTED_TACTILE_FX = Object.freeze([
  "hit_stop",
  "shockwave_ring",
  "chromatic_impact_pulse",
]);

export const TACTILE_WCAG_MIN_PULSE_INTERVAL_MS = 500;

const TACTILE_SFX_MAP = Object.freeze({
  hit_stop: "impact_boom",
  shockwave_ring: "impact_sub_drop",
  chromatic_impact_pulse: "glitch_short",
});

/**
 * Normalize raw tactile impact descriptors and enforce WCAG minimum separation on chromatic pulses.
 */
export function normalizeTactileImpacts(rawImpacts) {
  if (!Array.isArray(rawImpacts) || rawImpacts.length === 0) return [];
  const sorted = rawImpacts
    .slice(0, 16)
    .map((item) => {
      const o = safePlainObject(item);
      const rawKind = safeString(o.kind ?? o.type ?? o.fx, "shockwave_ring").toLowerCase();
      const kind = SUPPORTED_TACTILE_FX.includes(rawKind) ? rawKind : "shockwave_ring";
      return {
        tMs: Math.max(0, finiteClamp(o.t_ms ?? o.time_ms ?? 0, 0, 3_600_000, 0)),
        holdMs: finiteClamp(o.hold_ms ?? 75, 40, 120, 75),
        durationMs: finiteClamp(o.duration_ms ?? 320, 80, 1200, 320),
        kind,
        xNorm: finiteClamp(o.x ?? 0.5, 0.05, 0.95, 0.5),
        yNorm: finiteClamp(o.y ?? 0.5, 0.05, 0.95, 0.5),
        intensity: finiteClamp(o.intensity ?? 0.85, 0.1, 1.0, 0.85),
        color: sanitizeCssColor(o.color, "#f59e0b"),
      };
    })
    .sort((a, b) => a.tMs - b.tMs);

  let lastPulseMs = -TACTILE_WCAG_MIN_PULSE_INTERVAL_MS - 1;
  return sorted.map((imp) => {
    if (imp.kind !== "chromatic_impact_pulse") return imp;
    if (imp.tMs - lastPulseMs < TACTILE_WCAG_MIN_PULSE_INTERVAL_MS) {
      return { ...imp, wcagSuppressed: true };
    }
    lastPulseMs = imp.tMs;
    return { ...imp, wcagSuppressed: false };
  });
}

/**
 * Resolve every normalized impact onto ONE wall-clock timeline (the scene `localTimeMs`).
 * `hit_stop` windows never overlap: `freezeStart = max(imp.tMs, prevFreezeEnd)`. Each entry
 * carries `wallMs` (when it fires on screen / in audio) and, for `hit_stop`, the frozen
 * `subjectMs` (`freezeStart - sum(prior hold_ms)`). Shared by hit-stop, overlay and foley.
 */
export function resolveTactileTimeline(rawImpacts) {
  const impacts = normalizeTactileImpacts(rawImpacts);
  let prevFreezeEnd = -Infinity;
  let holdBefore = 0;
  return impacts.map((imp) => {
    if (imp.kind !== "hit_stop") return { ...imp, wallMs: imp.tMs };
    const freezeStart = Math.max(imp.tMs, prevFreezeEnd);
    const freezeEnd = freezeStart + imp.holdMs;
    const entry = {
      ...imp,
      wallMs: freezeStart,
      freezeStart,
      freezeEnd,
      subjectMs: freezeStart - holdBefore,
      holdBefore,
    };
    prevFreezeEnd = freezeEnd;
    holdBefore += imp.holdMs;
    return entry;
  });
}

/**
 * Stateless `hit_stop` evaluator: freezes subject clock during the wall-clock window
 * `[freezeStart, freezeStart + holdMs)` while preserving exact Seek Parity (0 mutable state).
 */
export function evaluateTactileHitStop(localTimeMs, rawImpacts) {
  const t = Math.max(0, finiteClamp(localTimeMs ?? 0, 0, 3_600_000, 0));
  let totalHoldBefore = 0;
  for (const imp of resolveTactileTimeline(rawImpacts)) {
    if (imp.kind !== "hit_stop") continue;
    if (t < imp.freezeStart) break;
    if (t < imp.freezeEnd) {
      return {
        frozen: true,
        effectiveTimeMs: Number(Math.max(0, imp.subjectMs).toFixed(2)),
        impactTimeMs: imp.freezeStart,
        holdMs: imp.holdMs,
      };
    }
    totalHoldBefore += imp.holdMs;
  }
  return {
    frozen: false,
    effectiveTimeMs: Number(Math.max(0, t - totalHoldBefore).toFixed(2)),
    impactTimeMs: null,
    holdMs: 0,
  };
}

/**
 * Emit manifest-valid SFX cue descriptors (`config/sfx_manifest.json` IDs) for tactile impacts,
 * timed on the same wall-clock timeline as the hit-stop freeze and the vector overlay.
 */
export function emitTactileFoleyMarkers(rawImpacts) {
  return resolveTactileTimeline(rawImpacts)
    .filter((imp) => !imp.wcagSuppressed)
    .map((imp) => ({
      t_ms: Math.round(imp.wallMs),
      kind: imp.kind,
      sfx_id: TACTILE_SFX_MAP[imp.kind] || "impact_boom",
      gain_db: Number((-8 + imp.intensity * 4).toFixed(1)),
    }));
}

/**
 * Render tactile 4D vector overlays (`shockwave_ring` & WCAG-safe `chromatic_impact_pulse`) onto Canvas2D.
 */
export function renderTactile4DOverlay(ctx, rawImpacts, opts = {}) {
  const impacts = resolveTactileTimeline(rawImpacts);
  if (!ctx || impacts.length === 0) {
    return { rendered: false, activeRings: 0, chromaticActive: false };
  }
  const width = Math.max(64, finiteClamp(opts.width ?? 1080, 64, 7680, 1080));
  const height = Math.max(64, finiteClamp(opts.height ?? 1920, 64, 7680, 1920));
  const tMs = Math.max(0, finiteClamp(opts.localTimeMs ?? opts.timeMs ?? 0, 0, 3_600_000, 0));
  const minDim = Math.min(width, height);

  let activeRings = 0;
  let chromaticActive = false;

  ctx.save();
  for (const imp of impacts) {
    if (imp.wcagSuppressed) continue;
    const elapsed = tMs - imp.wallMs;
    if (elapsed < 0 || elapsed > imp.durationMs) continue;
    const u = finiteClamp(elapsed / imp.durationMs, 0, 1, 0);
    const fade = (1 - u) * (1 - u) * imp.intensity;
    const cx = width * imp.xNorm;
    const cy = height * imp.yNorm;

    if (imp.kind === "shockwave_ring") {
      activeRings += 1;
      const rOuter = minDim * (0.06 + u * 0.44);
      const rInner = rOuter * 0.72;
      ctx.save();
      ctx.globalAlpha = finiteClamp(fade * 0.85, 0, 1, 0.5);
      ctx.strokeStyle = imp.color;
      ctx.lineWidth = Math.max(2, (1 - u) * 14);
      ctx.beginPath();
      ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
      ctx.stroke();

      ctx.globalAlpha = finiteClamp(fade * 0.5, 0, 1, 0.3);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.max(1.5, (1 - u) * 6);
      ctx.beginPath();
      ctx.arc(cx, cy, rInner, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    } else if (imp.kind === "chromatic_impact_pulse" && elapsed <= 120) {
      chromaticActive = true;
      const pulseFade = (1 - elapsed / 120) * imp.intensity * 0.38;
      const shift = Math.round(10 * (1 - elapsed / 120) + 3);
      ctx.save();
      ctx.strokeStyle = "#ef4444";
      ctx.globalAlpha = finiteClamp(pulseFade, 0, 0.45, 0.2);
      ctx.lineWidth = 6;
      ctx.beginPath();
      ctx.arc(cx - shift, cy, minDim * (0.12 + u * 0.28), 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = "#22d3ee";
      ctx.beginPath();
      ctx.arc(cx + shift, cy, minDim * (0.12 + u * 0.28), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
  ctx.restore();

  return {
    rendered: activeRings > 0 || chromaticActive,
    activeRings,
    chromaticActive,
  };
}
