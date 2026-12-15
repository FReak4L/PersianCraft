/**
 * Stateless Deterministic VFX Particle Engine (8 Presets, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 5 + v4.2 §§17-18 + v4.3 §21:
 *   - 8 vector VFX presets: `rain`, `snow`, `sparks`, `dust_motes`,
 *     `flying_bills`, `confetti`, `smoke_puffs`, `speedlines`
 *   - 100% stateless `f(timeMs, seed)` using SplitMix32 cycle math -> exact Seek Parity
 *   - Analytical exponential air-drag trajectory for `flying_bills` and `confetti`
 *   - Hard cap `MAX_VFX_PARTICLES = Math.min(150, LIMITS.MAX_PARTICLES || 150)`
 *   - Zero CPU shadow blur, zero backdrop blur filter, zero DOM HTML writes, `< 1.5 ms/frame`
 */

import { splitMix32Unit } from "./behavior_fsm.mjs";
import {
  LIMITS,
  finiteClamp,
  firstNonEmptyString,
  safePlainObject,
  safeString,
  sanitizeCssColor,
} from "./safe_props.mjs";

export const SUPPORTED_VFX_PRESETS = Object.freeze([
  "rain",
  "snow",
  "sparks",
  "dust_motes",
  "flying_bills",
  "confetti",
  "smoke_puffs",
  "speedlines",
]);

export const MAX_VFX_PARTICLES = Math.min(150, LIMITS.MAX_PARTICLES || 150);

const TWO_PI = Math.PI * 2;

const CONFETTI_PALETTE = Object.freeze([
  "#f43f5e",
  "#38bdf8",
  "#facc15",
  "#22c55e",
  "#a855f7",
  "#fb923c",
]);

export const VFX_PRESET_SPECS = Object.freeze({
  rain: Object.freeze({
    id: "rain",
    defaultCount: 96,
    defaultColor: "#93c5fd",
    defaultAccent: "#e0f2fe",
    cpuCostMs: 0.42,
    cognitiveWeight: 0.25,
    physicsModel: "wind_slant_linear",
    usesBlur: false,
  }),
  snow: Object.freeze({
    id: "snow",
    defaultCount: 84,
    defaultColor: "#f8fafc",
    defaultAccent: "#cbd5e1",
    cpuCostMs: 0.4,
    cognitiveWeight: 0.2,
    physicsModel: "harmonic_drift",
    usesBlur: false,
  }),
  sparks: Object.freeze({
    id: "sparks",
    defaultCount: 72,
    defaultColor: "#f97316",
    defaultAccent: "#fef08a",
    cpuCostMs: 0.54,
    cognitiveWeight: 0.4,
    physicsModel: "ballistic_drag",
    usesBlur: false,
  }),
  dust_motes: Object.freeze({
    id: "dust_motes",
    defaultCount: 64,
    defaultColor: "#fde68a",
    defaultAccent: "#fef9c3",
    cpuCostMs: 0.36,
    cognitiveWeight: 0.15,
    physicsModel: "lissajous_ambient",
    usesBlur: false,
  }),
  flying_bills: Object.freeze({
    id: "flying_bills",
    defaultCount: 42,
    defaultColor: "#22c55e",
    defaultAccent: "#bbf7d0",
    cpuCostMs: 0.68,
    cognitiveWeight: 0.45,
    physicsModel: "exponential_air_drag_flutter",
    usesBlur: false,
  }),
  confetti: Object.freeze({
    id: "confetti",
    defaultCount: 90,
    defaultColor: "#f43f5e",
    defaultAccent: "#facc15",
    cpuCostMs: 0.62,
    cognitiveWeight: 0.45,
    physicsModel: "exponential_air_drag_tumble",
    usesBlur: false,
  }),
  smoke_puffs: Object.freeze({
    id: "smoke_puffs",
    defaultCount: 36,
    defaultColor: "#cbd5e1",
    defaultAccent: "#94a3b8",
    cpuCostMs: 0.46,
    cognitiveWeight: 0.25,
    physicsModel: "buoyant_expansion",
    usesBlur: false,
  }),
  speedlines: Object.freeze({
    id: "speedlines",
    defaultCount: 48,
    defaultColor: "#f8fafc",
    defaultAccent: "#38bdf8",
    cpuCostMs: 0.44,
    cognitiveWeight: 0.4,
    physicsModel: "radial_action_wedge",
    usesBlur: false,
  }),
});

/**
 * Resolve one of the 8 supported VFX preset specifications (`null` if unknown or `"none"`).
 *
 * @param {unknown} preset
 */
export function resolveVfxPreset(preset) {
  const key = safeString(preset, "").toLowerCase();
  if (!key || key === "none" || !Object.hasOwn(VFX_PRESET_SPECS, key)) {
    return null;
  }
  return VFX_PRESET_SPECS[key];
}

function clampUnit(v, maxVal) {
  if (!Number.isFinite(v) || v <= 0) return 0;
  return v >= maxVal ? maxVal : v;
}

// Largest double strictly below 1: keeps cycle phase in [0, 1) under float rounding.
const PHASE_MAX = 1 - Number.EPSILON / 2;

function clampPhase(v) {
  if (!(v > 0)) return 0;
  return v < 1 ? v : PHASE_MAX;
}

function resolveDirectionSign(rawDir) {
  if (typeof rawDir === "number" && Number.isFinite(rawDir)) {
    return Math.cos((rawDir * Math.PI) / 180) < 0 ? -1 : 1;
  }
  const s = safeString(rawDir, "right").toLowerCase();
  return s === "left" ? -1 : 1;
}

function safeAlpha(ctx) {
  const a = Number(ctx.globalAlpha);
  return Number.isFinite(a) ? clampUnit(a, 1) : 1;
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else if (typeof ctx.rect === "function") {
    ctx.rect(x, y, w, h);
  } else {
    ctx.moveTo(x, y);
    ctx.lineTo(x + w, y);
    ctx.lineTo(x + w, y + h);
    ctx.lineTo(x, y + h);
    ctx.closePath();
  }
}

function evaluateParticlesCore(
  spec,
  width,
  height,
  timeSec,
  seed,
  intensity,
  count,
  dirSign,
  primaryColor,
  accentColor,
) {
  const minDim = width < height ? width : height;
  const maxDim = width > height ? width : height;
  const seedBase = seed * 977;
  const id = spec.id;
  const particles = [];

  if (id === "rain") {
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 0.42 + splitMix32Unit(baseIdx + 23) * 0.36;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      const windX = dirSign * (120 + h2 * 140);
      const absWind = windX < 0 ? -windX : windX;
      const startX = h0 * (width + absWind * 1.4) - (dirSign > 0 ? absWind * 0.9 : 0);
      const startY = -height * (0.12 + h1 * 0.12);
      const fallDist = height * (1.28 + h3 * 0.24);
      const vx = windX / life;
      const vy = fallDist / life;
      const edgeFade = Math.min(1, u * 6, (1 - u) * 5);
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        x: startX + windX * u,
        y: startY + fallDist * u,
        vx,
        vy,
        angle: Math.atan2(vy, vx),
        length: (26 + h4 * 34) * (0.75 + intensity * 0.35),
        size: 1.2 + h3 * 1.3,
        alpha: clampUnit(edgeFade * (0.32 + h4 * 0.42) * intensity, 0.92),
        color: h3 > 0.72 ? accentColor : primaryColor,
      });
    }
    return particles;
  }

  if (id === "snow") {
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 3.2 + splitMix32Unit(baseIdx + 23) * 3.0;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      const depth = 0.45 + h4 * 0.95;
      const swayAmp = (18 + h2 * 38) * depth;
      const swayFreq = 1.4 + h3 * 1.8;
      const windDrift = dirSign * (35 + h1 * 55) * depth;
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        x: h0 * width + windDrift * u + Math.sin(u * TWO_PI * swayFreq + h1 * TWO_PI) * swayAmp,
        y: -28 + u * (height + 56),
        size: (2.4 + h3 * 4.8) * depth,
        depth,
        alpha: clampUnit((0.28 + 0.56 * Math.sin(u * Math.PI)) * depth * 0.85 * intensity, 0.92),
        color: h2 > 0.55 ? primaryColor : accentColor,
      });
    }
    return particles;
  }

  if (id === "sparks") {
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 0.55 + splitMix32Unit(baseIdx + 23) * 0.85;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const t = u * life;
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      const drag = 1.15 + h3 * 1.35;
      const decay = Math.exp(-drag * t);
      const expTerm = (1 - decay) / drag;
      const emitX = width * (0.12 + h0 * 0.76);
      const emitY = height * (0.48 + h1 * 0.46);
      const spreadAngle = -Math.PI * 0.5 + (h2 - 0.5) * 2.1 + dirSign * 0.25;
      const speed0 = (260 + h4 * 460) * (0.75 + intensity * 0.3);
      const vx0 = Math.cos(spreadAngle) * speed0;
      const vy0 = Math.sin(spreadAngle) * speed0;
      const gravity = 420 + h1 * 220;
      const vx = vx0 * decay;
      const vy = vy0 * decay + gravity * t;
      const lifeFade = Math.pow(1 - u, 1.35);
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        t,
        drag,
        x: emitX + vx0 * expTerm,
        y: emitY + vy0 * expTerm + 0.5 * gravity * t * t,
        vx,
        vy,
        angle: Math.atan2(vy, vx),
        length: Math.min(34, Math.hypot(vx, vy) * 0.036 + 5),
        size: 1.6 + h3 * 2.4 * lifeFade,
        alpha: clampUnit(lifeFade * 0.95 * intensity, 1),
        color: u < 0.35 ? accentColor : primaryColor,
        accent: accentColor,
      });
    }
    return particles;
  }

  if (id === "dust_motes") {
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 4.4 + splitMix32Unit(baseIdx + 23) * 4.2;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      const f1 = h4 >= 0.5 ? 2 : 1;
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        x: h0 * width + Math.sin(u * TWO_PI * f1 + h2 * TWO_PI) * (24 + h2 * 64) + dirSign * u * 26,
        y: h1 * height + Math.cos(u * TWO_PI + h3 * TWO_PI) * (18 + h3 * 52) - u * 34,
        size: 2.0 + h4 * 5.2,
        alpha: clampUnit(Math.sin(u * Math.PI) * (0.22 + h2 * 0.38) * intensity, 0.75),
        color: h3 > 0.5 ? primaryColor : accentColor,
      });
    }
    return particles;
  }

  if (id === "flying_bills") {
    const billBase = minDim * 0.062;
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 2.4 + splitMix32Unit(baseIdx + 23) * 2.1;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const t = u * life;
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      // Analytical exponential air-drag ODE solution + harmonic banknote flutter
      const drag = 0.85 + h3 * 0.95;
      const expTerm = (1 - Math.exp(-drag * t)) / drag;
      const x0 = h0 * width * 1.12 - width * 0.06;
      const y0 = -height * 0.06 + h1 * height * 0.28;
      const vx0 = dirSign * (120 + h2 * 240) + (h4 - 0.5) * 160;
      const vy0 = -70 - h1 * 150;
      const vyTerm = 185 + h2 * 165;
      const swayAmp = 18 + h3 * 34;
      const swayFreq = 2.4 + h4 * 2.2;
      const swayPhase = h0 * TWO_PI;
      const billW = Math.round(billBase * (0.72 + h4 * 0.56));
      const billH = Math.round(billW * 0.46);
      const edgeFade = Math.min(1, u * 7, (1 - u) * 5);
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        t,
        life,
        drag,
        x0,
        y0,
        vx0,
        vy0,
        vyTerm,
        swayAmp,
        swayFreq,
        swayPhase,
        x: x0 + vx0 * expTerm + swayAmp * Math.sin(swayFreq * t + swayPhase),
        y: y0 + vyTerm * t + (vy0 - vyTerm) * expTerm,
        rotation: Math.sin(swayFreq * t + h2 * TWO_PI) * 0.62 + (h0 - 0.5) * 0.55,
        flipY: 0.34 + 0.66 * Math.abs(Math.cos(swayFreq * 1.15 * t + h1 * TWO_PI)),
        widthPx: billW,
        heightPx: billH,
        alpha: clampUnit(edgeFade * 0.92 * intensity, 0.96),
        color: primaryColor,
        accent: accentColor,
      });
    }
    return particles;
  }

  if (id === "confetti") {
    const palLen = CONFETTI_PALETTE.length;
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 2.0 + splitMix32Unit(baseIdx + 23) * 2.2;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const t = u * life;
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      const drag = 1.1 + h3 * 1.25;
      const expTerm = (1 - Math.exp(-drag * t)) / drag;
      const x0 = h0 * width;
      const y0 = -height * 0.05 + h1 * height * 0.2;
      const vx0 = (h2 - 0.5) * 320 + dirSign * 70;
      const vy0 = -95 - h1 * 180;
      const vyTerm = 195 + h4 * 155;
      const swayAmp = 14 + h3 * 24;
      const swayFreq = 3.2 + h4 * 3.0;
      const tumble = Math.cos(swayFreq * 1.5 * t + h2 * TWO_PI);
      const edgeFade = Math.min(1, u * 8, (1 - u) * 5);
      const paletteColor = CONFETTI_PALETTE[Math.floor(h4 * palLen) % palLen];
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        t,
        drag,
        x: x0 + vx0 * expTerm + swayAmp * Math.sin(swayFreq * t + h0 * TWO_PI),
        y: y0 + vyTerm * t + (vy0 - vyTerm) * expTerm,
        rotation: (h1 - 0.5) * 3.14 + t * (2.4 + h3 * 3.2) * (h4 > 0.5 ? 1 : -1),
        flipY: 0.22 + 0.78 * Math.abs(tumble),
        widthPx: 8 + h2 * 10,
        heightPx: 4 + h3 * 5,
        alpha: clampUnit(edgeFade * 0.94 * intensity, 0.98),
        color: tumble >= 0 ? paletteColor : accentColor,
      });
    }
    return particles;
  }

  if (id === "smoke_puffs") {
    for (let i = 0; i < count; i += 1) {
      const baseIdx = seedBase + i * 131;
      const life = 1.8 + splitMix32Unit(baseIdx + 23) * 1.9;
      const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
      const cycle = Math.floor(shifted / life);
      const u = clampPhase((shifted - cycle * life) / life);
      const hBase = baseIdx + cycle * 37;
      const h0 = splitMix32Unit(hBase);
      const h1 = splitMix32Unit(hBase + 1);
      const h2 = splitMix32Unit(hBase + 2);
      const h3 = splitMix32Unit(hBase + 3);
      const h4 = splitMix32Unit(hBase + 4);

      const x0 = width * (0.1 + h0 * 0.8);
      const y0 = height * (0.62 + h1 * 0.34);
      const driftX = dirSign * (24 + h2 * 70) * u + Math.sin(u * TWO_PI + h4 * TWO_PI) * 20;
      const riseY = -(height * (0.28 + h3 * 0.32)) * Math.pow(u, 0.85);
      const baseR = minDim * (0.028 + h4 * 0.042);
      particles.push({
        index: i,
        preset: id,
        cycle,
        u,
        x: x0 + driftX,
        y: y0 + riseY,
        size: baseR * (0.45 + 1.45 * Math.pow(u, 0.7)),
        alpha: clampUnit(Math.sin(u * Math.PI) * (1 - u * 0.42) * 0.3 * intensity, 0.48),
        color: h2 > 0.5 ? primaryColor : accentColor,
      });
    }
    return particles;
  }

  // speedlines (focus shifts toward `direction`; `left` mirrors `right` about x = width / 2)
  const cx = width * (0.5 + dirSign * 0.12);
  const cy = height * 0.5;
  const invCount = 1 / count;
  for (let i = 0; i < count; i += 1) {
    const baseIdx = seedBase + i * 131;
    const life = 0.2 + splitMix32Unit(baseIdx + 23) * 0.22;
    const shifted = timeSec + splitMix32Unit(baseIdx + 11) * life * 3.7;
    const cycle = Math.floor(shifted / life);
    const u = clampPhase((shifted - cycle * life) / life);
    const hBase = baseIdx + cycle * 37;
    const h0 = splitMix32Unit(hBase);
    const h1 = splitMix32Unit(hBase + 1);
    const h2 = splitMix32Unit(hBase + 2);
    const h3 = splitMix32Unit(hBase + 3);
    const h4 = splitMix32Unit(hBase + 4);

    const baseAngle = i * invCount * TWO_PI + (h0 - 0.5) * Math.PI * invCount * 1.4;
    const angle = dirSign < 0 ? Math.PI - baseAngle : baseAngle;
    const rInner = minDim * (0.34 + h1 * 0.16) * (0.94 + u * 0.1);
    const rOuter = maxDim * (0.76 + h2 * 0.16);
    particles.push({
      index: i,
      preset: id,
      cycle,
      u,
      x: cx + Math.cos(angle) * rInner,
      y: cy + Math.sin(angle) * rInner,
      cx,
      cy,
      angle,
      rInner,
      rOuter,
      halfSpread: 0.008 + h3 * 0.016,
      alpha: clampUnit(Math.sin(u * Math.PI) * (0.28 + h4 * 0.44) * intensity, 0.82),
      color: h4 > 0.78 ? accentColor : primaryColor,
    });
  }
  return particles;
}

/**
 * Evaluate deterministic stateless particle descriptors at `(timeMs, seed)`.
 * Guaranteed byte-identical across arbitrary random-access seeks and capped at `MAX_VFX_PARTICLES`.
 *
 * @param {string} preset
 * @param {{
 *   timeMs?: number,
 *   bundleClockMs?: number,
 *   width?: number,
 *   height?: number,
 *   count?: number,
 *   intensity?: number,
 *   seed?: number,
 *   direction?: string | number,
 *   color?: string,
 *   accent_color?: string,
 *   accentColor?: string,
 * }} [opts={}]
 */
export function evaluateVfxParticles(preset, opts = {}) {
  const spec = resolveVfxPreset(preset);
  if (!spec) {
    return [];
  }
  const p = safePlainObject(opts);
  const width = finiteClamp(p.width ?? 1080, 64, 7680, 1080);
  const height = finiteClamp(p.height ?? 1920, 64, 7680, 1920);
  const timeMs = Math.max(0, finiteClamp(p.timeMs ?? p.bundleClockMs ?? 0, 0, 86_400_000, 0));
  const seed = Math.round(finiteClamp(p.seed ?? 42, -1e9, 1e9, 42));
  const intensity = finiteClamp(p.intensity ?? 1.0, 0, 2.0, 1.0);
  if (intensity <= 0.001) {
    return [];
  }

  const rawCount =
    p.count !== undefined
      ? finiteClamp(p.count, 0, MAX_VFX_PARTICLES, spec.defaultCount)
      : Math.round(spec.defaultCount * finiteClamp(intensity, 0.25, 1.5, 1.0));
  const count = Math.min(MAX_VFX_PARTICLES, Math.max(0, Math.round(rawCount)));
  if (count === 0) {
    return [];
  }

  return evaluateParticlesCore(
    spec,
    width,
    height,
    timeMs / 1000,
    seed,
    intensity,
    count,
    resolveDirectionSign(p.direction),
    sanitizeCssColor(p.color, spec.defaultColor),
    sanitizeCssColor(p.accent_color ?? p.accentColor, spec.defaultAccent),
  );
}

/**
 * Render one VFX particle preset onto Canvas2D in `< 1.5 ms/frame` (150 particles, 0 blur).
 *
 * @param {CanvasRenderingContext2D | null | undefined} ctx
 * @param {string | Record<string, unknown> | null | undefined} vfxCfg
 * @param {{
 *   width?: number,
 *   height?: number,
 *   timeMs?: number,
 *   bundleClockMs?: number,
 *   seed?: number,
 *   intensity?: number,
 *   opacity?: number,
 * }} [dims={}]
 */
export function renderVfxLayer(ctx, vfxCfg, dims = {}) {
  if (
    !ctx ||
    !vfxCfg ||
    typeof ctx.save !== "function" ||
    typeof ctx.restore !== "function"
  ) {
    return { rendered: false, preset: null, count: 0, deterministic: true };
  }
  const cfg = typeof vfxCfg === "string" ? { preset: vfxCfg } : safePlainObject(vfxCfg);
  const d = safePlainObject(dims);
  const spec = resolveVfxPreset(firstNonEmptyString(cfg.preset, cfg.id, cfg.type));
  if (!spec) {
    return { rendered: false, preset: null, count: 0, deterministic: true };
  }

  const width = finiteClamp(d.width ?? cfg.width ?? 1080, 64, 7680, 1080);
  const height = finiteClamp(d.height ?? cfg.height ?? 1920, 64, 7680, 1920);
  const timeMs = Math.max(
    0,
    finiteClamp(cfg.timeMs ?? cfg.bundleClockMs ?? d.timeMs ?? d.bundleClockMs ?? 0, 0, 86_400_000, 0),
  );
  const seed = Math.round(finiteClamp(cfg.seed ?? d.seed ?? 42, -1e9, 1e9, 42));
  const intensity = finiteClamp(cfg.intensity ?? d.intensity ?? 1.0, 0, 2.0, 1.0);
  const layerOpacity = finiteClamp(cfg.opacity ?? d.opacity ?? 1.0, 0, 1.0, 1.0);

  if (intensity <= 0.001 || layerOpacity <= 0.01) {
    return { rendered: false, preset: spec.id, count: 0, deterministic: true };
  }

  const rawCount =
    cfg.count !== undefined
      ? finiteClamp(cfg.count, 0, MAX_VFX_PARTICLES, spec.defaultCount)
      : Math.round(spec.defaultCount * finiteClamp(intensity, 0.25, 1.5, 1.0));
  const count = Math.min(MAX_VFX_PARTICLES, Math.max(0, Math.round(rawCount)));
  if (count === 0) {
    return { rendered: false, preset: spec.id, count: 0, deterministic: true };
  }

  const particles = evaluateParticlesCore(
    spec,
    width,
    height,
    timeMs / 1000,
    seed,
    intensity,
    count,
    resolveDirectionSign(cfg.direction),
    sanitizeCssColor(cfg.color, spec.defaultColor),
    sanitizeCssColor(cfg.accent_color ?? cfg.accentColor, spec.defaultAccent),
  );

  const baseAlpha = safeAlpha(ctx) * layerOpacity;
  const hasEllipse = typeof ctx.ellipse === "function";
  const hasArc = typeof ctx.arc === "function";
  const hasStrokeRect = typeof ctx.strokeRect === "function";
  const hasFillRect = typeof ctx.fillRect === "function";

  ctx.save();
  try {
    const id = spec.id;
    if (id === "rain") {
      ctx.lineCap = "round";
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        const dx = Math.cos(pt.angle) * pt.length;
        const dy = Math.sin(pt.angle) * pt.length;
        ctx.globalAlpha = baseAlpha * pt.alpha;
        ctx.strokeStyle = pt.color;
        ctx.lineWidth = pt.size;
        ctx.beginPath();
        ctx.moveTo(pt.x, pt.y);
        ctx.lineTo(pt.x + dx, pt.y + dy);
        ctx.stroke();
      }
    } else if (id === "snow" || id === "dust_motes") {
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        ctx.fillStyle = pt.color;
        if (hasArc) {
          if (id === "dust_motes") {
            ctx.globalAlpha = baseAlpha * pt.alpha * 0.38;
            ctx.beginPath();
            ctx.arc(pt.x, pt.y, pt.size * 1.9, 0, TWO_PI);
            ctx.fill();
          }
          ctx.globalAlpha = baseAlpha * pt.alpha;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, pt.size, 0, TWO_PI);
          ctx.fill();
        } else if (hasFillRect) {
          ctx.globalAlpha = baseAlpha * pt.alpha;
          ctx.fillRect(pt.x - pt.size, pt.y - pt.size, pt.size * 2, pt.size * 2);
        }
      }
    } else if (id === "sparks") {
      ctx.lineCap = "round";
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        const dx = Math.cos(pt.angle) * pt.length;
        const dy = Math.sin(pt.angle) * pt.length;
        ctx.globalAlpha = baseAlpha * pt.alpha * 0.42;
        ctx.strokeStyle = pt.color;
        ctx.lineWidth = pt.size * 2.1;
        ctx.beginPath();
        ctx.moveTo(pt.x - dx, pt.y - dy);
        ctx.lineTo(pt.x, pt.y);
        ctx.stroke();

        ctx.globalAlpha = baseAlpha * pt.alpha;
        ctx.strokeStyle = pt.accent;
        ctx.lineWidth = pt.size > 1.11 ? pt.size * 0.9 : 1;
        ctx.beginPath();
        ctx.moveTo(pt.x - dx * 0.65, pt.y - dy * 0.65);
        ctx.lineTo(pt.x, pt.y);
        ctx.stroke();
      }
    } else if (id === "flying_bills") {
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        const hw = pt.widthPx * 0.5;
        const hh = pt.heightPx * 0.5;
        ctx.save();
        ctx.globalAlpha = baseAlpha * pt.alpha;
        ctx.translate(pt.x, pt.y);
        ctx.rotate(pt.rotation);
        ctx.scale(1, pt.flipY);

        drawRoundedRectPath(ctx, -hw, -hh, pt.widthPx, pt.heightPx, hh * 0.22 > 2 ? hh * 0.22 : 2);
        ctx.fillStyle = pt.color;
        ctx.fill();
        ctx.strokeStyle = "#14532d";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        if (hasStrokeRect) {
          ctx.strokeStyle = pt.accent;
          ctx.lineWidth = 1.1;
          ctx.strokeRect(-hw * 0.78, -hh * 0.72, pt.widthPx * 0.78, pt.heightPx * 0.72);
        }
        ctx.fillStyle = pt.accent;
        if (hasEllipse) {
          ctx.beginPath();
          ctx.ellipse(0, 0, hw * 0.24, hh * 0.52, 0, 0, TWO_PI);
          ctx.fill();
        } else if (hasArc) {
          ctx.beginPath();
          ctx.arc(0, 0, (hw < hh ? hw : hh) * 0.45, 0, TWO_PI);
          ctx.fill();
        }
        ctx.restore();
      }
    } else if (id === "confetti") {
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        ctx.save();
        ctx.globalAlpha = baseAlpha * pt.alpha;
        ctx.translate(pt.x, pt.y);
        ctx.rotate(pt.rotation);
        ctx.scale(1, pt.flipY);
        ctx.fillStyle = pt.color;
        if (hasFillRect) {
          ctx.fillRect(-pt.widthPx * 0.5, -pt.heightPx * 0.5, pt.widthPx, pt.heightPx);
        } else {
          drawRoundedRectPath(ctx, -pt.widthPx * 0.5, -pt.heightPx * 0.5, pt.widthPx, pt.heightPx, 1);
          ctx.fill();
        }
        ctx.restore();
      }
    } else if (id === "smoke_puffs") {
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        ctx.fillStyle = pt.color;
        if (hasArc) {
          // Layered concentric vector cloud (strictly 0 CPU shadow blur)
          ctx.globalAlpha = baseAlpha * pt.alpha * 0.45;
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, pt.size, 0, TWO_PI);
          ctx.fill();
          ctx.globalAlpha = baseAlpha * pt.alpha * 0.75;
          ctx.beginPath();
          ctx.arc(pt.x - pt.size * 0.16, pt.y - pt.size * 0.1, pt.size * 0.62, 0, TWO_PI);
          ctx.fill();
        } else if (hasFillRect) {
          ctx.globalAlpha = baseAlpha * pt.alpha * 0.5;
          ctx.fillRect(pt.x - pt.size, pt.y - pt.size, pt.size * 2, pt.size * 2);
        }
      }
    } else {
      // speedlines: tapered manga action wedges
      for (let i = 0; i < particles.length; i += 1) {
        const pt = particles[i];
        const a1 = pt.angle - pt.halfSpread;
        const a2 = pt.angle + pt.halfSpread;
        ctx.globalAlpha = baseAlpha * pt.alpha;
        ctx.fillStyle = pt.color;
        ctx.beginPath();
        ctx.moveTo(pt.x, pt.y);
        ctx.lineTo(pt.cx + Math.cos(a1) * pt.rOuter, pt.cy + Math.sin(a1) * pt.rOuter);
        ctx.lineTo(pt.cx + Math.cos(a2) * pt.rOuter, pt.cy + Math.sin(a2) * pt.rOuter);
        ctx.closePath();
        ctx.fill();
      }
    }
  } finally {
    ctx.restore();
  }

  return {
    rendered: true,
    preset: spec.id,
    count: particles.length,
    deterministic: true,
  };
}
