/**
 * D4b Direct 2-Pass Vector Character Aura, Contact AO & Directional Cast Shadow Engine
 * (Pure ESM, 0 deps, 100% deterministic, STRICTLY 0 CPU shadow blur, STRICTLY 0 Offscreen Stamping).
 *
 * Implements Master Plan v4 §2 + v4.1 §10 + v4.2 §18 + v4.3 §21:
 *   - 16 deterministic `D4b` aura archetypes (`none`, `speaker_focus`, `sticker_diecut`, `calm_glow`,
 *     `eureka_gold`, `anger_flame`, `electric_surge`, `shadow_stealth`, `cyber_ring_25d`,
 *     `freeze_frost`, `money_wealth_orbit`, `toxic_stress_cloud`, `shield_barrier_hex`,
 *     `holo_glitch_rim`, `spotlight_halo_noir`, `comic_menace_aura`)
 *   - Split 2.5D depth passes (`renderActorAuraBack` -> `renderActorStickerPass` -> Core ->
 *     `renderActorRimLight` -> `renderActorAuraFront`) so orbits/shields wrap around the actor
 *   - Physical contact AO shadow reacting to `pose.bob` + directional planar cast shadow synced
 *     directly to `lighting_rig.mjs:computeCastShadowParams`
 *   - WCAG photosensitive flash cap strictly `<= 2.0 Hz` across every animated aura
 */

import { splitMix32Unit } from "./behavior_fsm.mjs";
import { computeCastShadowParams, evaluateLightingRig } from "./lighting_rig.mjs";
import { finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const WCAG_MAX_FLASH_HZ = 2.0;

export const SUPPORTED_AURA_ARCHETYPES = Object.freeze([
  "none",
  "speaker_focus",
  "sticker_diecut",
  "calm_glow",
  "eureka_gold",
  "anger_flame",
  "electric_surge",
  "shadow_stealth",
  "cyber_ring_25d",
  "freeze_frost",
  "money_wealth_orbit",
  "toxic_stress_cloud",
  "shield_barrier_hex",
  "holo_glitch_rim",
  "spotlight_halo_noir",
  "comic_menace_aura",
]);

export const AURA_SPECS = Object.freeze({
  none: Object.freeze({
    id: "none",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0,
    cpu_cost_ms: 0.0,
    cognitive_weight: 0.0,
    has_front_pass: false,
    has_sticker_pass: false,
    default_color: "#38bdf8",
    secondary_color: "#ffffff",
  }),
  speaker_focus: Object.freeze({
    id: "speaker_focus",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.4,
    cpu_cost_ms: 0.22,
    cognitive_weight: 0.15,
    has_front_pass: false,
    has_sticker_pass: false,
    default_color: "#38bdf8",
    secondary_color: "#e0f2fe",
  }),
  sticker_diecut: Object.freeze({
    id: "sticker_diecut",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.0,
    cpu_cost_ms: 0.34,
    cognitive_weight: 0.2,
    has_front_pass: false,
    has_sticker_pass: true,
    default_color: "#ffffff",
    secondary_color: "#0f172a",
  }),
  calm_glow: Object.freeze({
    id: "calm_glow",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.45,
    cpu_cost_ms: 0.24,
    cognitive_weight: 0.15,
    has_front_pass: false,
    has_sticker_pass: false,
    default_color: "#34d399",
    secondary_color: "#a7f3d0",
  }),
  eureka_gold: Object.freeze({
    id: "eureka_gold",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 1.2,
    cpu_cost_ms: 0.48,
    cognitive_weight: 0.4,
    has_front_pass: true,
    has_sticker_pass: true,
    default_color: "#facc15",
    secondary_color: "#fef08a",
  }),
  anger_flame: Object.freeze({
    id: "anger_flame",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 1.8,
    cpu_cost_ms: 0.56,
    cognitive_weight: 0.5,
    has_front_pass: false,
    has_sticker_pass: true,
    default_color: "#ef4444",
    secondary_color: "#f97316",
  }),
  electric_surge: Object.freeze({
    id: "electric_surge",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 2.0,
    cpu_cost_ms: 0.52,
    cognitive_weight: 0.5,
    has_front_pass: true,
    has_sticker_pass: true,
    default_color: "#38bdf8",
    secondary_color: "#f8fafc",
  }),
  shadow_stealth: Object.freeze({
    id: "shadow_stealth",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.6,
    cpu_cost_ms: 0.38,
    cognitive_weight: 0.35,
    has_front_pass: false,
    has_sticker_pass: false,
    default_color: "#4c1d95",
    secondary_color: "#0f172a",
  }),
  cyber_ring_25d: Object.freeze({
    id: "cyber_ring_25d",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 1.0,
    cpu_cost_ms: 0.46,
    cognitive_weight: 0.45,
    has_front_pass: true,
    has_sticker_pass: false,
    default_color: "#22d3ee",
    secondary_color: "#a855f7",
  }),
  freeze_frost: Object.freeze({
    id: "freeze_frost",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.5,
    cpu_cost_ms: 0.42,
    cognitive_weight: 0.35,
    has_front_pass: true,
    has_sticker_pass: true,
    default_color: "#67e8f9",
    secondary_color: "#e0f2fe",
  }),
  money_wealth_orbit: Object.freeze({
    id: "money_wealth_orbit",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.8,
    cpu_cost_ms: 0.48,
    cognitive_weight: 0.45,
    has_front_pass: true,
    has_sticker_pass: false,
    default_color: "#22c55e",
    secondary_color: "#facc15",
  }),
  toxic_stress_cloud: Object.freeze({
    id: "toxic_stress_cloud",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.9,
    cpu_cost_ms: 0.44,
    cognitive_weight: 0.45,
    has_front_pass: false,
    has_sticker_pass: false,
    default_color: "#9333ea",
    secondary_color: "#a3e635",
  }),
  shield_barrier_hex: Object.freeze({
    id: "shield_barrier_hex",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.75,
    cpu_cost_ms: 0.5,
    cognitive_weight: 0.4,
    has_front_pass: true,
    has_sticker_pass: false,
    default_color: "#0ea5e9",
    secondary_color: "#bae6fd",
  }),
  holo_glitch_rim: Object.freeze({
    id: "holo_glitch_rim",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 1.9,
    cpu_cost_ms: 0.44,
    cognitive_weight: 0.45,
    has_front_pass: true,
    has_sticker_pass: true,
    default_color: "#22d3ee",
    secondary_color: "#f43f5e",
  }),
  spotlight_halo_noir: Object.freeze({
    id: "spotlight_halo_noir",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 0.25,
    cpu_cost_ms: 0.32,
    cognitive_weight: 0.25,
    has_front_pass: false,
    has_sticker_pass: false,
    default_color: "#f8fafc",
    secondary_color: "#fde68a",
  }),
  comic_menace_aura: Object.freeze({
    id: "comic_menace_aura",
    uses_shadow_blur: false,
    uses_offscreen_stamping: false,
    max_flash_hz: 1.5,
    cpu_cost_ms: 0.52,
    cognitive_weight: 0.5,
    has_front_pass: true,
    has_sticker_pass: true,
    default_color: "#a855f7",
    secondary_color: "#f43f5e",
  }),
});

export function resolveAuraSpec(auraId) {
  const key = safeString(auraId, "none").toLowerCase();
  if (!key || !Object.hasOwn(AURA_SPECS, key)) {
    return AURA_SPECS.none;
  }
  return AURA_SPECS[key];
}

function parseCssColorRgba(color) {
  if (typeof color !== "string") return null;
  const s = color.trim();
  if (s.startsWith("#")) {
    const h = s.slice(1);
    if (/^[0-9a-f]{3}$/i.test(h)) {
      return [
        parseInt(h[0] + h[0], 16),
        parseInt(h[1] + h[1], 16),
        parseInt(h[2] + h[2], 16),
        1,
      ];
    }
    if (/^[0-9a-f]{4}$/i.test(h)) {
      return [
        parseInt(h[0] + h[0], 16),
        parseInt(h[1] + h[1], 16),
        parseInt(h[2] + h[2], 16),
        parseInt(h[3] + h[3], 16) / 255,
      ];
    }
    if (/^[0-9a-f]{6}$/i.test(h)) {
      return [
        parseInt(h.slice(0, 2), 16),
        parseInt(h.slice(2, 4), 16),
        parseInt(h.slice(4, 6), 16),
        1,
      ];
    }
    if (/^[0-9a-f]{8}$/i.test(h)) {
      return [
        parseInt(h.slice(0, 2), 16),
        parseInt(h.slice(2, 4), 16),
        parseInt(h.slice(4, 6), 16),
        parseInt(h.slice(6, 8), 16) / 255,
      ];
    }
    return null;
  }
  const m = s.match(
    /^rgba?\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)(?:\s*,\s*([+-]?\d*(?:\.\d+)?))?\s*\)$/i,
  );
  if (m) {
    const r = Math.round(finiteClamp(Number(m[1]), 0, 255, 15));
    const g = Math.round(finiteClamp(Number(m[2]), 0, 255, 23));
    const b = Math.round(finiteClamp(Number(m[3]), 0, 255, 42));
    const baseA = m[4] !== undefined ? finiteClamp(Number(m[4]), 0, 1, 1) : 1;
    return [r, g, b, baseA];
  }
  return null;
}

function safeAlphaColor(color, alpha) {
  const a = finiteClamp(alpha, 0, 1, 0.5);
  const parsed = parseCssColorRgba(color);
  if (parsed) {
    const effA = finiteClamp(parsed[3] * a, 0, 1, a);
    return `rgba(${parsed[0]}, ${parsed[1]}, ${parsed[2]}, ${effA.toFixed(4)})`;
  }
  return `rgba(15, 23, 42, ${a.toFixed(4)})`;
}

function drawRadialHalo(ctx, cx, cy, rInner, rOuter, colorHex, peakAlpha) {
  if (typeof ctx.createRadialGradient !== "function") {
    ctx.fillStyle = safeAlphaColor(colorHex, peakAlpha * 0.5);
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
    ctx.fill();
    return;
  }
  const grad = ctx.createRadialGradient(cx, cy, rInner, cx, cy, rOuter);
  grad.addColorStop(0, safeAlphaColor(colorHex, peakAlpha));
  grad.addColorStop(0.55, safeAlphaColor(colorHex, peakAlpha * 0.42));
  grad.addColorStop(1, safeAlphaColor(colorHex, 0));
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
  ctx.fill();
}

/**
 * Draw physical contact AO shadow (reacting to `pose.bob` jump height) + directional planar cast shadow
 * synchronized with `lighting_rig.mjs:computeCastShadowParams` (STRICTLY 0 `CPU blur`).
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {{ cx: number, floorY: number, headR: number, jumpHeightPx?: number }} geom
 * @param {object | null} lighting
 * @param {{ isDarkBg?: boolean }} [opts]
 */
export function renderContactAndCastShadow(ctx, geom, lighting = null, opts = {}) {
  const g = safePlainObject(geom);
  const cx = finiteClamp(g.cx ?? 0, -10_000, 10_000, 0);
  const floorY = finiteClamp(g.floorY ?? 0, -10_000, 10_000, 0);
  const headR = finiteClamp(g.headR ?? 40, 8, 600, 40);
  const jumpHeightPx = Math.max(0, finiteClamp(g.jumpHeightPx ?? 0, 0, 400, 0));
  const isDarkBg = Boolean(opts.isDarkBg);

  ctx.save();
  // 1. Directional planar cast shadow (synced to Oklab lighting_rig!)
  if (lighting && typeof lighting === "object") {
    const resolvedLighting =
      typeof lighting.keyAngleDeg === "number" && Number.isFinite(lighting.keyAngleDeg)
        ? lighting
        : evaluateLightingRig(lighting, 0, 2500);
    const sh = computeCastShadowParams(resolvedLighting, jumpHeightPx);
    const skewX = finiteClamp(sh?.skewX ?? 0, -2.5, 2.5, 0);
    const scaleY = finiteClamp(sh?.scaleY ?? 0.35, 0.05, 1.5, 0.35);
    const castAlpha = finiteClamp(sh?.castAlpha ?? 0.2, 0, 0.85, 0.2);
    const castHeight = headR * 3.1;
    const castW = headR * 1.12;
    ctx.save();
    ctx.translate(cx, floorY + 2);
    if (typeof ctx.transform === "function") {
      ctx.transform(1, 0, skewX, scaleY, 0, 0);
    }
    ctx.fillStyle = safeAlphaColor(sh?.shadowColor || "#0f172a", castAlpha);
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(0, -castHeight * 0.46, castW * 0.78, castHeight * 0.52, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(0, -castHeight * 0.45, castW * 0.65, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.restore();
  }

  // 2. Contact ambient-occlusion ellipse directly under feet (shrinks & softens on jump/bob lift)
  const liftScale = finiteClamp(1 - jumpHeightPx / (headR * 3.8), 0.45, 1.08, 1.0);
  const aoAlpha = (isDarkBg ? 0.5 : 0.22) * liftScale;
  ctx.fillStyle = isDarkBg ? `rgba(0, 0, 0, ${aoAlpha.toFixed(3)})` : `rgba(15, 23, 42, ${aoAlpha.toFixed(3)})`;
  ctx.beginPath();
  if (typeof ctx.ellipse === "function") {
    ctx.ellipse(cx, floorY + 2, headR * 1.18 * liftScale, headR * 0.2 * liftScale, 0, 0, Math.PI * 2);
  } else {
    ctx.arc(cx, floorY, headR * 0.5 * liftScale, 0, Math.PI * 2);
  }
  ctx.fill();
  ctx.restore();
}

/**
 * D4b Pass 0 (`AuraBackPass`): draw the rear portion of any of the 16 `D4b` character auras.
 * STRICTLY 0 `CPU shadow blur` and 0 offscreen silhouette stamping.
 */
export function renderActorAuraBack(ctx, auraId, geom, opts = {}) {
  const spec = resolveAuraSpec(auraId);
  if (!ctx || spec.id === "none") return false;

  const p = safePlainObject(opts);
  const cx = Number(geom.cx || 0);
  const cy = Number(geom.cy || 0);
  const floorY = Number(geom.floorY ?? cy + (geom.headR || 40) * 2.2);
  const headR = Math.max(8, Number(geom.headR || 40));
  const timeMs = Math.max(0, finiteClamp(p.timeMs ?? 0, 0, 3_600_000, 0));
  const seed = Math.round(finiteClamp(p.seed ?? 42, -1e9, 1e9, 42));
  const intensity = finiteClamp(p.intensity ?? 1.0, 0.1, 2.0, 1.0);
  const color = sanitizeCssColor(p.color, spec.default_color);
  const secondary = sanitizeCssColor(p.secondaryColor, spec.secondary_color);
  const tSec = timeMs / 1000;
  // Strictly enforce WCAG <= 2.0 Hz flash ceiling
  const hz = Math.min(WCAG_MAX_FLASH_HZ, spec.max_flash_hz);
  const pulse = hz > 0 ? 0.84 + 0.16 * Math.sin(tSec * Math.PI * 2 * hz) : 1.0;

  ctx.save();
  if (spec.id === "speaker_focus") {
    drawRadialHalo(ctx, cx, cy, headR * 0.25, headR * 2.55, color, 0.3 * intensity * pulse);
    ctx.strokeStyle = safeAlphaColor(color, 0.42 * intensity);
    ctx.lineWidth = Math.max(2, headR * 0.055);
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(cx, floorY + 2, headR * 1.48, headR * 0.28, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(cx, floorY, headR * 0.7, 0, Math.PI * 2);
    }
    ctx.stroke();
  } else if (spec.id === "sticker_diecut") {
    // Subtle die-cut shadow backing behind sticker pass
    drawRadialHalo(ctx, cx, cy + headR * 0.1, headR * 0.3, headR * 2.1, secondary, 0.14 * intensity);
  } else if (spec.id === "calm_glow") {
    drawRadialHalo(ctx, cx, cy, headR * 0.2, headR * 2.75, color, 0.34 * intensity * pulse);
    drawRadialHalo(ctx, cx, cy - headR * 0.4, headR * 0.1, headR * 1.65, secondary, 0.22 * intensity * pulse);
  } else if (spec.id === "eureka_gold") {
    drawRadialHalo(ctx, cx, cy - headR * 0.35, headR * 0.2, headR * 2.85, color, 0.42 * intensity * pulse);
    const rays = 8;
    const rot = tSec * 0.65;
    ctx.fillStyle = safeAlphaColor(secondary, 0.26 * intensity * pulse);
    for (let i = 0; i < rays; i += 1) {
      const a0 = rot + (i / rays) * Math.PI * 2;
      const a1 = a0 + 0.16;
      ctx.beginPath();
      ctx.moveTo(cx, cy - headR * 0.4);
      ctx.lineTo(cx + Math.cos(a0) * headR * 2.9, cy - headR * 0.4 + Math.sin(a0) * headR * 2.9);
      ctx.lineTo(cx + Math.cos(a1) * headR * 2.9, cy - headR * 0.4 + Math.sin(a1) * headR * 2.9);
      ctx.closePath();
      ctx.fill();
    }
  } else if (spec.id === "anger_flame") {
    drawRadialHalo(ctx, cx, cy + headR * 0.2, headR * 0.3, headR * 2.7, color, 0.36 * intensity * pulse);
    const tongues = 7;
    for (let i = 0; i < tongues; i += 1) {
      const frac = (i / (tongues - 1)) * 2 - 1;
      const fx = cx + frac * headR * 1.18;
      const flicker = Math.sin(tSec * Math.PI * 2 * hz + i * 1.35) * headR * 0.24;
      const peakY = cy - headR * (1.75 - Math.abs(frac) * 0.55) - flicker;
      ctx.fillStyle = i % 2 === 0 ? safeAlphaColor(color, 0.56 * intensity) : safeAlphaColor(secondary, 0.52 * intensity);
      ctx.beginPath();
      ctx.moveTo(fx - headR * 0.36, floorY);
      if (typeof ctx.quadraticCurveTo === "function") {
        ctx.quadraticCurveTo(fx - headR * 0.22, (floorY + peakY) * 0.5, fx + flicker * 0.35, peakY);
        ctx.quadraticCurveTo(fx + headR * 0.22, (floorY + peakY) * 0.5, fx + headR * 0.36, floorY);
      } else {
        ctx.lineTo(fx, peakY);
        ctx.lineTo(fx + headR * 0.36, floorY);
      }
      ctx.closePath();
      ctx.fill();
    }
  } else if (spec.id === "electric_surge") {
    drawRadialHalo(ctx, cx, cy, headR * 0.2, headR * 2.5, color, 0.3 * intensity * pulse);
    // Quantized at <= 2.0 Hz (500ms step) for WCAG flash safety
    const step = Math.floor((timeMs / 1000) * hz);
    ctx.strokeStyle = safeAlphaColor(color, 0.88 * intensity);
    ctx.lineWidth = Math.max(2, headR * 0.055);
    ctx.lineJoin = "round";
    for (let b = 0; b < 5; b += 1) {
      const baseA = (b / 5) * Math.PI * 2 + splitMix32Unit(seed + step * 31 + b * 7) * 0.7;
      ctx.beginPath();
      for (let s = 0; s <= 4; s += 1) {
        const rad = headR * (0.95 + s * 0.42);
        const jitter = (splitMix32Unit(seed + step * 97 + b * 17 + s * 3) - 0.5) * 0.32;
        const px = cx + Math.cos(baseA + jitter) * rad;
        const py = cy + Math.sin(baseA + jitter) * rad * 1.15;
        if (s === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  } else if (spec.id === "shadow_stealth") {
    drawRadialHalo(ctx, cx, cy + headR * 0.15, headR * 0.25, headR * 2.7, color, 0.52 * intensity);
    ctx.fillStyle = safeAlphaColor(secondary, 0.42 * intensity);
    for (let i = 0; i < 6; i += 1) {
      const ang = -Math.PI + (i / 5) * Math.PI;
      const sway = Math.sin(tSec * 2.2 + i) * headR * 0.14;
      ctx.beginPath();
      ctx.arc(cx + Math.cos(ang) * headR * 1.28 + sway, cy + Math.sin(ang) * headR * 1.45, headR * 0.38, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (spec.id === "cyber_ring_25d") {
    // BACK HALF ONLY of 2 tilted 2.5D neon rings (angles PI..2*PI sit behind actor!)
    drawRadialHalo(ctx, cx, cy, headR * 0.25, headR * 2.4, color, 0.24 * intensity * pulse);
    for (let r = 0; r < 2; r += 1) {
      const tilt = r === 0 ? -0.22 : 0.28;
      const ryOff = r === 0 ? cy + headR * 0.35 : cy - headR * 0.15;
      ctx.save();
      ctx.translate(cx, ryOff);
      ctx.rotate(tilt);
      ctx.strokeStyle = safeAlphaColor(r === 0 ? color : secondary, 0.72 * intensity);
      ctx.lineWidth = Math.max(2.2, headR * 0.065);
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(0, 0, headR * 1.78, headR * 0.44, 0, Math.PI, Math.PI * 2);
      } else {
        ctx.arc(0, 0, headR * 1.4, Math.PI, Math.PI * 2);
      }
      ctx.stroke();
      // Back-half orbiting data node (angles PI..2*PI pass smoothly behind actor!)
      const orbA = (tSec * 2.1 + r * Math.PI) % (Math.PI * 2);
      if (orbA > Math.PI && orbA < Math.PI * 2) {
        ctx.fillStyle = "rgba(255, 255, 255, 0.75)";
        ctx.beginPath();
        ctx.arc(Math.cos(orbA) * headR * 1.78, Math.sin(orbA) * headR * 0.44, headR * 0.085, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  } else if (spec.id === "freeze_frost") {
    drawRadialHalo(ctx, cx, cy, headR * 0.25, headR * 2.65, color, 0.34 * intensity * pulse);
    ctx.strokeStyle = safeAlphaColor(secondary, 0.7 * intensity);
    ctx.lineWidth = Math.max(1.6, headR * 0.04);
    for (let i = 0; i < 6; i += 1) {
      const ang = tSec * 0.35 + (i / 6) * Math.PI * 2;
      const sx = cx + Math.cos(ang) * headR * 1.65;
      const sy = cy + Math.sin(ang) * headR * 1.75;
      for (let k = 0; k < 3; k += 1) {
        const ka = (k / 3) * Math.PI;
        ctx.beginPath();
        ctx.moveTo(sx - Math.cos(ka) * headR * 0.16, sy - Math.sin(ka) * headR * 0.16);
        ctx.lineTo(sx + Math.cos(ka) * headR * 0.16, sy + Math.sin(ka) * headR * 0.16);
        ctx.stroke();
      }
    }
  } else if (spec.id === "money_wealth_orbit") {
    drawRadialHalo(ctx, cx, cy, headR * 0.25, headR * 2.6, color, 0.28 * intensity * pulse);
    // Back orbiting coins (sin(a) < 0)
    for (let i = 0; i < 6; i += 1) {
      const a = tSec * 1.4 + (i / 6) * Math.PI * 2;
      if (Math.sin(a) >= 0) continue;
      const ox = cx + Math.cos(a) * headR * 1.68;
      const oy = cy + Math.sin(a) * headR * 0.52 + (i % 2 === 0 ? -headR * 0.45 : headR * 0.35);
      ctx.fillStyle = safeAlphaColor(secondary, 0.78 * intensity);
      ctx.beginPath();
      ctx.arc(ox, oy, headR * 0.16, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (spec.id === "toxic_stress_cloud") {
    drawRadialHalo(ctx, cx, cy - headR * 0.2, headR * 0.25, headR * 2.5, color, 0.36 * intensity * pulse);
    for (let i = 0; i < 6; i += 1) {
      const drift = ((tSec * 0.45 + i * 0.17) % 1);
      const px = cx + (splitMix32Unit(seed + i * 19) * 2 - 1) * headR * 1.45;
      const py = cy + headR * 0.9 - drift * headR * 2.7;
      ctx.fillStyle = safeAlphaColor(i % 2 === 0 ? color : secondary, (1 - drift) * 0.42 * intensity);
      ctx.beginPath();
      ctx.arc(px, py, headR * (0.22 + drift * 0.18), 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (spec.id === "shield_barrier_hex") {
    drawRadialHalo(ctx, cx, cy, headR * 0.4, headR * 2.55, color, 0.24 * intensity * pulse);
    ctx.strokeStyle = safeAlphaColor(secondary, 0.48 * intensity);
    ctx.lineWidth = Math.max(1.8, headR * 0.045);
    ctx.beginPath();
    for (let i = 0; i < 6; i += 1) {
      const a = (i / 6) * Math.PI * 2 - Math.PI / 6;
      const px = cx + Math.cos(a) * headR * 1.85;
      const py = cy + Math.sin(a) * headR * 2.25;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.stroke();
  } else if (spec.id === "holo_glitch_rim") {
    const step = Math.floor((timeMs / 1000) * hz);
    const shift = (splitMix32Unit(seed + step * 41) * 2 - 1) * headR * 0.14;
    drawRadialHalo(ctx, cx + shift, cy, headR * 0.2, headR * 2.35, color, 0.24 * intensity);
    drawRadialHalo(ctx, cx - shift, cy, headR * 0.2, headR * 2.35, secondary, 0.22 * intensity);
  } else if (spec.id === "spotlight_halo_noir") {
    // High-contrast overhead cone + crisp floor spotlight ring
    ctx.fillStyle = safeAlphaColor(color, 0.14 * intensity);
    ctx.beginPath();
    ctx.moveTo(cx - headR * 0.72, cy - headR * 3.8);
    ctx.lineTo(cx + headR * 0.72, cy - headR * 3.8);
    ctx.lineTo(cx + headR * 1.95, floorY + headR * 0.25);
    ctx.lineTo(cx - headR * 1.95, floorY + headR * 0.25);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = safeAlphaColor(secondary, 0.2 * intensity);
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(cx, floorY + 2, headR * 1.85, headR * 0.34, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(cx, floorY, headR * 0.9, 0, Math.PI * 2);
    }
    ctx.fill();
  } else if (spec.id === "comic_menace_aura") {
    drawRadialHalo(ctx, cx, cy, headR * 0.3, headR * 2.65, color, 0.34 * intensity * pulse);
    const chevrons = 10;
    ctx.strokeStyle = safeAlphaColor(secondary, 0.65 * intensity);
    ctx.lineWidth = Math.max(2, headR * 0.055);
    for (let i = 0; i < chevrons; i += 1) {
      const a = (i / chevrons) * Math.PI * 2 + Math.sin(tSec * Math.PI * hz) * 0.08;
      ctx.beginPath();
      ctx.moveTo(cx + Math.cos(a) * headR * 1.45, cy + Math.sin(a) * headR * 1.75);
      ctx.lineTo(cx + Math.cos(a) * headR * 2.35, cy + Math.sin(a) * headR * 2.55);
      ctx.stroke();
    }
  }

  ctx.restore();
  return true;
}

/**
 * D4b Pass 1: Crisp Direct 2-Pass Vector Sticker Die-Cut Border using the actor's Trace-Closure path
 * (ZERO `CPU shadow blur`, ZERO Offscreen Canvas stamping!).
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {string} auraId
 * @param {(ctx: CanvasRenderingContext2D) => void} traceSilhouetteFn
 * @param {{ color?: string, secondaryColor?: string, widthPx?: number }} [opts]
 */
export function renderActorStickerPass(ctx, auraId, traceSilhouetteFn, opts = {}) {
  const spec = resolveAuraSpec(auraId);
  if (!ctx || typeof traceSilhouetteFn !== "function" || !spec.has_sticker_pass) {
    return false;
  }
  const color = sanitizeCssColor(opts.color, spec.id === "sticker_diecut" ? "#ffffff" : spec.default_color);
  const widthPx = finiteClamp(opts.widthPx ?? 8, 3, 28, 8);

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = widthPx;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  traceSilhouetteFn(ctx);
  ctx.stroke();
  ctx.restore();
  return true;
}

/**
 * Draw crisp directional rim light arc along the actor's head/shoulder edge synced to `lighting_rig.mjs`.
 */
export function renderActorRimLight(ctx, geom, lighting, opts = {}) {
  if (!ctx || !lighting) return false;
  const rimIntensity = finiteClamp(lighting.rimIntensity ?? 0, 0, 1.5, 0);
  if (rimIntensity <= 0.05) return false;
  const rimHex = sanitizeCssColor(opts.rimColor ?? lighting.rimHex, "#f8fafc");
  const keyAngleRad = ((finiteClamp(lighting.keyAngleDeg ?? -35, -180, 180, -35)) * Math.PI) / 180;
  const hx = Number(geom.headX || 0);
  const hy = Number(geom.headY || 0);
  const rx = Math.max(8, Number(geom.headRx || 40));
  const ry = Math.max(8, Number(geom.headRy || 36));
  const strokeW = finiteClamp(opts.strokeW ?? 2.4, 1.2, 8, 2.4);

  ctx.save();
  ctx.strokeStyle = safeAlphaColor(rimHex, Math.min(0.85, rimIntensity * 0.72));
  ctx.lineWidth = strokeW;
  ctx.lineCap = "round";
  ctx.beginPath();
  if (typeof ctx.ellipse === "function") {
    ctx.ellipse(hx, hy, rx * 0.96, ry * 0.96, 0, keyAngleRad - 0.85, keyAngleRad + 0.65);
  } else {
    ctx.arc(hx, hy, rx * 0.95, keyAngleRad - 0.85, keyAngleRad + 0.65);
  }
  ctx.stroke();
  ctx.restore();
  return true;
}

/**
 * D4b Pass 3 (`AuraFrontPass`): draw the foreground 2.5D elements crossing IN FRONT of the character
 * (e.g., front arc of `cyber_ring_25d`, front coins of `money_wealth_orbit`, `shield_barrier_hex` rim,
 * `holo_glitch_rim` scan-bars, `eureka_gold` sparkles — STRICTLY 0 `CPU shadow blur`).
 */
export function renderActorAuraFront(ctx, auraId, geom, opts = {}) {
  const spec = resolveAuraSpec(auraId);
  if (!ctx || !spec.has_front_pass) return false;

  const p = safePlainObject(opts);
  const cx = Number(geom.cx || 0);
  const cy = Number(geom.cy || 0);
  const headR = Math.max(8, Number(geom.headR || 40));
  const timeMs = Math.max(0, finiteClamp(p.timeMs ?? 0, 0, 3_600_000, 0));
  const seed = Math.round(finiteClamp(p.seed ?? 42, -1e9, 1e9, 42));
  const intensity = finiteClamp(p.intensity ?? 1.0, 0.1, 2.0, 1.0);
  const color = sanitizeCssColor(p.color, spec.default_color);
  const secondary = sanitizeCssColor(p.secondaryColor, spec.secondary_color);
  const tSec = timeMs / 1000;
  const hz = Math.min(WCAG_MAX_FLASH_HZ, spec.max_flash_hz);

  ctx.save();
  if (spec.id === "cyber_ring_25d") {
    // FRONT HALF ONLY (angles 0..PI cross in front of actor torso!)
    for (let r = 0; r < 2; r += 1) {
      const tilt = r === 0 ? -0.22 : 0.28;
      const ryOff = r === 0 ? cy + headR * 0.35 : cy - headR * 0.15;
      ctx.save();
      ctx.translate(cx, ryOff);
      ctx.rotate(tilt);
      ctx.strokeStyle = safeAlphaColor(r === 0 ? color : secondary, 0.92 * intensity);
      ctx.lineWidth = Math.max(2.6, headR * 0.075);
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(0, 0, headR * 1.78, headR * 0.44, 0, 0, Math.PI);
      } else {
        ctx.arc(0, 0, headR * 1.4, 0, Math.PI);
      }
      ctx.stroke();
      // Orbiting data node
      const orbA = (tSec * 2.1 + r * Math.PI) % (Math.PI * 2);
      if (orbA >= 0 && orbA <= Math.PI) {
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(Math.cos(orbA) * headR * 1.78, Math.sin(orbA) * headR * 0.44, headR * 0.09, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  } else if (spec.id === "money_wealth_orbit") {
    // Front orbiting gold coins (sin(a) >= 0)
    for (let i = 0; i < 6; i += 1) {
      const a = tSec * 1.4 + (i / 6) * Math.PI * 2;
      if (Math.sin(a) < 0) continue;
      const ox = cx + Math.cos(a) * headR * 1.68;
      const oy = cy + Math.sin(a) * headR * 0.52 + (i % 2 === 0 ? -headR * 0.45 : headR * 0.35);
      ctx.fillStyle = secondary;
      ctx.strokeStyle = "#92400e";
      ctx.lineWidth = Math.max(1.4, headR * 0.035);
      ctx.beginPath();
      ctx.arc(ox, oy, headR * 0.19, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  } else if (spec.id === "eureka_gold" || spec.id === "freeze_frost") {
    // 4 crisp foreground 4-point diamond sparkles
    ctx.fillStyle = safeAlphaColor(secondary, 0.9 * intensity);
    for (let i = 0; i < 4; i += 1) {
      const a = tSec * 0.8 + (i / 4) * Math.PI * 2 + 0.4;
      const sx = cx + Math.cos(a) * headR * 1.42;
      const sy = cy - headR * 0.3 + Math.sin(a) * headR * 1.35;
      const sr = headR * (0.12 + 0.04 * Math.sin(tSec * Math.PI * 2 * Math.max(0.4, hz) + i));
      ctx.beginPath();
      ctx.moveTo(sx, sy - sr);
      ctx.lineTo(sx + sr * 0.45, sy);
      ctx.lineTo(sx, sy + sr);
      ctx.lineTo(sx - sr * 0.45, sy);
      ctx.closePath();
      ctx.fill();
    }
  } else if (spec.id === "electric_surge") {
    const step = Math.floor((timeMs / 1000) * hz);
    ctx.strokeStyle = safeAlphaColor(secondary, 0.92 * intensity);
    ctx.lineWidth = Math.max(1.8, headR * 0.04);
    ctx.beginPath();
    const x0 = cx - headR * 0.9;
    const y0 = cy + (splitMix32Unit(seed + step * 13) - 0.5) * headR;
    ctx.moveTo(x0, y0);
    ctx.lineTo(cx - headR * 0.25, y0 - headR * 0.24);
    ctx.lineTo(cx + headR * 0.3, y0 + headR * 0.18);
    ctx.lineTo(cx + headR * 0.95, y0 - headR * 0.12);
    ctx.stroke();
  } else if (spec.id === "shield_barrier_hex") {
    ctx.strokeStyle = safeAlphaColor(color, 0.72 * intensity);
    ctx.lineWidth = Math.max(2.4, headR * 0.06);
    ctx.beginPath();
    ctx.arc(cx, cy, headR * 1.92, -0.45, 0.75);
    ctx.stroke();
  } else if (spec.id === "holo_glitch_rim") {
    const step = Math.floor((timeMs / 1000) * hz);
    for (let i = 0; i < 3; i += 1) {
      const gy = cy - headR * 1.2 + splitMix32Unit(seed + step * 29 + i * 11) * headR * 2.4;
      const gw = headR * (0.9 + splitMix32Unit(seed + step * 7 + i * 5) * 1.1);
      ctx.fillStyle = safeAlphaColor(i % 2 === 0 ? color : secondary, 0.45 * intensity);
      ctx.fillRect(cx - gw * 0.5, gy, gw, Math.max(2, headR * 0.045));
    }
  } else if (spec.id === "comic_menace_aura") {
    // Bold floating menace accent marks (safe pure vector, zero text corruption)
    ctx.strokeStyle = safeAlphaColor(color, 0.85 * intensity);
    ctx.lineWidth = Math.max(2.2, headR * 0.06);
    for (let i = 0; i < 2; i += 1) {
      const mx = cx + (i === 0 ? -1.48 : 1.38) * headR;
      const my = cy - (i === 0 ? 0.95 : 0.35) * headR + Math.sin(tSec * Math.PI * hz + i) * headR * 0.1;
      ctx.beginPath();
      ctx.moveTo(mx - headR * 0.16, my - headR * 0.22);
      ctx.lineTo(mx + headR * 0.16, my - headR * 0.16);
      ctx.lineTo(mx - headR * 0.06, my + headR * 0.22);
      ctx.stroke();
    }
  }

  ctx.restore();
  return true;
}
