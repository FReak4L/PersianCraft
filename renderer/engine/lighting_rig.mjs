/**
 * Perceptual Oklab Studio Lighting Rig & Beer-Lambert Depth Haze (Pure ESM, 0 deps).
 *
 * Drives synchronized background lighting, Beer-Lambert atmospheric haze across
 * depth planes P0..P4, directional cast-shadow geometry, and character rim-light
 * colors without muddy sRGB mid-transition grays.
 */

import { resolveKeyframeTimeline } from "./keyframes.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const MAX_LIGHTING_KEYFRAMES = LIMITS.MAX_KEYFRAMES;

/** @type {WeakSet<object>} */
const _evaluatedLightingStates = new WeakSet();

function markEvaluatedLighting(state) {
  Object.defineProperty(state, "__evaluatedLighting", {
    value: true,
    enumerable: false,
    configurable: false,
    writable: false,
  });
  _evaluatedLightingStates.add(state);
  return state;
}

export const SUPPORTED_LIGHTING_PRESETS = Object.freeze([
  "day",
  "night",
  "sunset",
  "noir",
  "cyber",
  "spotlight",
]);

export const LIGHTING_PRESET_TABLE = Object.freeze({
  day: Object.freeze({
    id: "day",
    ambientHex: "#eef4ff",
    keyHex: "#fff7e6",
    rimHex: "#fde68a",
    shadowHex: "#1e293b",
    hazeHex: "#dbeafe",
    keyAngleDeg: -38,
    keyIntensity: 0.92,
    rimIntensity: 0.42,
    hazeDensity: 0.0012,
    exposure: 1.0,
    shadowSkewX: 0.28,
    shadowScaleY: 0.24,
  }),
  night: Object.freeze({
    id: "night",
    ambientHex: "#0f172a",
    keyHex: "#93c5fd",
    rimHex: "#38bdf8",
    shadowHex: "#020617",
    hazeHex: "#1e3a5f",
    keyAngleDeg: -52,
    keyIntensity: 0.68,
    rimIntensity: 0.78,
    hazeDensity: 0.0022,
    exposure: 0.84,
    shadowSkewX: 0.42,
    shadowScaleY: 0.28,
  }),
  sunset: Object.freeze({
    id: "sunset",
    ambientHex: "#3b1d38",
    keyHex: "#fb923c",
    rimHex: "#fde047",
    shadowHex: "#1e1026",
    hazeHex: "#f97316",
    keyAngleDeg: -22,
    keyIntensity: 0.96,
    rimIntensity: 0.85,
    hazeDensity: 0.0019,
    exposure: 0.95,
    shadowSkewX: 0.62,
    shadowScaleY: 0.3,
  }),
  noir: Object.freeze({
    id: "noir",
    ambientHex: "#090b10",
    keyHex: "#e2e8f0",
    rimHex: "#f8fafc",
    shadowHex: "#02040a",
    hazeHex: "#1e293b",
    keyAngleDeg: -60,
    keyIntensity: 0.78,
    rimIntensity: 0.9,
    hazeDensity: 0.0026,
    exposure: 0.76,
    shadowSkewX: 0.55,
    shadowScaleY: 0.34,
  }),
  cyber: Object.freeze({
    id: "cyber",
    ambientHex: "#0a1026",
    keyHex: "#22d3ee",
    rimHex: "#f43f5e",
    shadowHex: "#030712",
    hazeHex: "#0e7490",
    keyAngleDeg: -45,
    keyIntensity: 0.88,
    rimIntensity: 0.94,
    hazeDensity: 0.0024,
    exposure: 0.92,
    shadowSkewX: 0.36,
    shadowScaleY: 0.25,
  }),
  spotlight: Object.freeze({
    id: "spotlight",
    ambientHex: "#0b1120",
    keyHex: "#fef3c7",
    rimHex: "#facc15",
    shadowHex: "#020617",
    hazeHex: "#1e293b",
    keyAngleDeg: -82,
    keyIntensity: 1.0,
    rimIntensity: 0.82,
    hazeDensity: 0.0018,
    exposure: 0.94,
    shadowSkewX: 0.14,
    shadowScaleY: 0.22,
  }),
});

/**
 * Parse `#RGB` or `#RRGGBB` into normalized `[r, g, b]` in `0..1`.
 * @param {string} hex
 * @returns {[number, number, number]}
 */
export function hexToSrgb(hex) {
  const s = safeString(hex, "#0f172a").trim();
  const m6 = /^#([0-9a-fA-F]{6})$/.exec(s);
  if (m6) {
    const v = Number.parseInt(m6[1], 16);
    return [((v >> 16) & 255) / 255, ((v >> 8) & 255) / 255, (v & 255) / 255];
  }
  const m3 = /^#([0-9a-fA-F]{3})$/.exec(s);
  if (m3) {
    const h = m3[1];
    return [
      Number.parseInt(h[0] + h[0], 16) / 255,
      Number.parseInt(h[1] + h[1], 16) / 255,
      Number.parseInt(h[2] + h[2], 16) / 255,
    ];
  }
  return [15 / 255, 23 / 255, 42 / 255];
}

function srgbChannelToLinear(c) {
  const v = finiteClamp(c, 0, 1, 0);
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function linearChannelToSrgb(c) {
  const v = finiteClamp(c, 0, 1, 0);
  return v <= 0.0031308 ? 12.92 * v : 1.055 * Math.pow(v, 1 / 2.4) - 0.055;
}

/**
 * Convert normalized sRGB `[r, g, b]` (`0..1`) to Björn Ottosson's perceptual Oklab `[L, a, b]`.
 * @param {[number, number, number]} rgb
 * @returns {[number, number, number]}
 */
export function srgbToOklab(rgb) {
  const r = srgbChannelToLinear(rgb[0]);
  const g = srgbChannelToLinear(rgb[1]);
  const b = srgbChannelToLinear(rgb[2]);

  const l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  const m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  const s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;

  const l_ = Math.cbrt(Math.max(0, l));
  const m_ = Math.cbrt(Math.max(0, m));
  const s_ = Math.cbrt(Math.max(0, s));

  return [
    0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_,
    1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_,
    0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_,
  ];
}

/**
 * Convert Oklab `[L, a, b]` back to clamped sRGB `[r, g, b]` (`0..1`).
 * @param {[number, number, number]} lab
 * @returns {[number, number, number]}
 */
export function oklabToSrgb(lab) {
  const L = Number(lab[0] || 0);
  const a = Number(lab[1] || 0);
  const b = Number(lab[2] || 0);

  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.291485548 * b;

  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;

  const r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s;
  const g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s;
  const bl = -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s;

  return [linearChannelToSrgb(r), linearChannelToSrgb(g), linearChannelToSrgb(bl)];
}

/**
 * Format `[r, g, b]` (`0..1`) into `#rrggbb`.
 * @param {[number, number, number]} rgb
 * @returns {string}
 */
export function srgbToHex(rgb) {
  const toByte = (x) => Math.round(finiteClamp(x, 0, 1, 0) * 255).toString(16).padStart(2, "0");
  return `#${toByte(rgb[0])}${toByte(rgb[1])}${toByte(rgb[2])}`;
}

/**
 * Perceptually interpolate two hex colors in Oklab space (`t` in `0..1`).
 * Prevents desaturated muddy grays between warm and cool lighting states.
 *
 * @param {string} hexA
 * @param {string} hexB
 * @param {number} t
 * @returns {string}
 */
export function mixOklabHex(hexA, hexB, t) {
  const u = finiteClamp(t, 0, 1, 0);
  if (u <= 0.0001) return srgbToHex(hexToSrgb(hexA));
  if (u >= 0.9999) return srgbToHex(hexToSrgb(hexB));
  const labA = srgbToOklab(hexToSrgb(hexA));
  const labB = srgbToOklab(hexToSrgb(hexB));
  const mixed = [
    labA[0] + (labB[0] - labA[0]) * u,
    labA[1] + (labB[1] - labA[1]) * u,
    labA[2] + (labB[2] - labA[2]) * u,
  ];
  return srgbToHex(oklabToSrgb(mixed));
}

/**
 * Convert `#rrggbb` + alpha (`0..1`) into `rgba(r, g, b, a)`.
 * @param {string} hex
 * @param {number} alpha
 * @returns {string}
 */
export function hexToRgba(hex, alpha = 1) {
  const [r, g, b] = hexToSrgb(hex);
  const a = finiteClamp(alpha, 0, 1, 1);
  return `rgba(${Math.round(r * 255)}, ${Math.round(g * 255)}, ${Math.round(b * 255)}, ${a.toFixed(4)})`;
}

function resolveLightingPreset(name) {
  const key = safeString(name, "day").trim().toLowerCase();
  return LIGHTING_PRESET_TABLE[key] || LIGHTING_PRESET_TABLE.day;
}

function lerpNum(a, b, u) {
  return Number(a) + (Number(b) - Number(a)) * u;
}

function interpolateLightingStates(a, b, u) {
  const t = finiteClamp(u, 0, 1, 0);
  return {
    id: t < 0.5 ? a.id : b.id,
    ambientHex: mixOklabHex(a.ambientHex, b.ambientHex, t),
    keyHex: mixOklabHex(a.keyHex, b.keyHex, t),
    rimHex: mixOklabHex(a.rimHex, b.rimHex, t),
    shadowHex: mixOklabHex(a.shadowHex, b.shadowHex, t),
    hazeHex: mixOklabHex(a.hazeHex, b.hazeHex, t),
    keyAngleDeg: Number(lerpNum(a.keyAngleDeg, b.keyAngleDeg, t).toFixed(3)),
    keyIntensity: Number(lerpNum(a.keyIntensity, b.keyIntensity, t).toFixed(4)),
    rimIntensity: Number(lerpNum(a.rimIntensity, b.rimIntensity, t).toFixed(4)),
    hazeDensity: Number(lerpNum(a.hazeDensity, b.hazeDensity, t).toFixed(6)),
    exposure: Number(lerpNum(a.exposure, b.exposure, t).toFixed(4)),
    shadowSkewX: Number(lerpNum(a.shadowSkewX, b.shadowSkewX, t).toFixed(4)),
    shadowScaleY: Number(lerpNum(a.shadowScaleY, b.shadowScaleY, t).toFixed(4)),
  };
}

function applyLightingOverrides(state, src) {
  if (!src || typeof src !== "object") {
    return state;
  }
  if (src.haze_density !== undefined) {
    state.hazeDensity = Number(finiteClamp(src.haze_density, 0, 0.015, state.hazeDensity).toFixed(6));
  }
  if (src.key_angle_deg !== undefined) {
    state.keyAngleDeg = Number(finiteClamp(src.key_angle_deg, -180, 180, state.keyAngleDeg).toFixed(3));
  }
  if (src.rim_intensity !== undefined) {
    state.rimIntensity = Number(finiteClamp(src.rim_intensity, 0, 1.5, state.rimIntensity).toFixed(4));
  }
  if (src.rim_hex !== undefined) {
    const safeRim = sanitizeCssColor(src.rim_hex, null);
    if (safeRim && safeRim.startsWith("#")) {
      state.rimHex = safeRim;
    }
  }
  return state;
}

function resolveKeyframeLightingState(kfData, fallbackPreset) {
  const data = kfData && typeof kfData === "object" ? kfData : Object.create(null);
  const explicitPreset = safeString(data.preset ?? data.value, "").toLowerCase();
  const idCandidate = safeString(data.id, "").toLowerCase();
  const presetName =
    explicitPreset ||
    (idCandidate && Object.hasOwn(LIGHTING_PRESET_TABLE, idCandidate) ? idCandidate : "") ||
    fallbackPreset ||
    "day";
  const base = { ...resolveLightingPreset(presetName) };
  return applyLightingOverrides(base, data);
}

/**
 * Evaluate the active lighting rig at `localTimeMs` (`0..durationMs`), supporting:
 *   - string preset (`"sunset"`)
 *   - object `{ preset, from, to, haze_density, rim_hex, key_angle_deg, rim_intensity }`
 *   - hierarchical keyframes `[{ t_ms | at | on_word | word_idx | after_id | after_prev_ms | offset_ms, preset, key_angle_deg, rim_intensity, rim_hex, haze_density }, ...]`
 *
 * @param {string | object | null | undefined} lightingCfg
 * @param {number} [localTimeMs=0]
 * @param {number} [durationMs=2500]
 * @param {{ wordTimeline?: unknown, words?: unknown, beatStartMs?: number }} [options={}]
 */
export function evaluateLightingRig(lightingCfg, localTimeMs = 0, durationMs = 2500, options = {}) {
  if (
    lightingCfg &&
    typeof lightingCfg === "object" &&
    lightingCfg.__evaluatedLighting === true &&
    _evaluatedLightingStates.has(lightingCfg)
  ) {
    return lightingCfg;
  }
  const dur = Math.max(1, finiteClamp(durationMs ?? 2500, 1, 3_600_000, 2500));
  const t = finiteClamp(localTimeMs ?? 0, 0, dur, 0);

  if (typeof lightingCfg === "string") {
    return markEvaluatedLighting({ ...resolveLightingPreset(lightingCfg) });
  }

  const isRawKfArray = Array.isArray(lightingCfg);
  const hasObjCfg = !isRawKfArray && lightingCfg && typeof lightingCfg === "object";
  const own = (obj, key) => (Object.hasOwn(obj, key) ? obj[key] : undefined);
  const rawKfs = isRawKfArray
    ? lightingCfg
    : hasObjCfg && Array.isArray(own(lightingCfg, "keyframes"))
      ? own(lightingCfg, "keyframes")
      : null;
  const boundedRawKfs = Array.isArray(rawKfs) ? rawKfs.slice(0, MAX_LIGHTING_KEYFRAMES) : [];
  const kfs = boundedRawKfs
    .filter((k) => k && typeof k === "object")
    .map((k) => safePlainObject(k, 2));
  const cfg = hasObjCfg
    ? safePlainObject(
        {
          preset: own(lightingCfg, "preset"),
          id: own(lightingCfg, "id"),
          from: own(lightingCfg, "from"),
          to: own(lightingCfg, "to"),
          haze_density: own(lightingCfg, "haze_density"),
          key_angle_deg: own(lightingCfg, "key_angle_deg"),
          rim_intensity: own(lightingCfg, "rim_intensity"),
          rim_hex: own(lightingCfg, "rim_hex"),
        },
        2,
      )
    : Object.create(null);

  const fallbackPreset = safeString(cfg.preset || cfg.id, "day");
  const wordTimeline = options?.wordTimeline ?? options?.words ?? null;
  const beatStartMs = Math.max(0, finiteClamp(options?.beatStartMs ?? 0, 0, 3_600_000, 0));

  let state;
  if (kfs.length >= 1) {
    const resolved = resolveKeyframeTimeline(kfs, {
      durationMs: dur,
      maxKeyframes: MAX_LIGHTING_KEYFRAMES,
      wordTimeline,
      beatStartMs,
    });
    if (resolved.length === 1) {
      state = resolveKeyframeLightingState(resolved[0].data, fallbackPreset);
    } else if (t < resolved[0].t_ms) {
      state = resolveKeyframeLightingState(resolved[0].data, fallbackPreset);
    } else if (t >= resolved[resolved.length - 1].t_ms) {
      state = resolveKeyframeLightingState(resolved[resolved.length - 1].data, fallbackPreset);
    } else {
      // Pick the last keyframe at or before `t` (matches duplicate-timestamp tie-breaking)
      let loIdx = 0;
      for (let i = 0; i < resolved.length; i += 1) {
        if (resolved[i].t_ms <= t) {
          loIdx = i;
        } else {
          break;
        }
      }
      const lo = resolved[loIdx];
      const hi = resolved[Math.min(resolved.length - 1, loIdx + 1)];
      const loState = resolveKeyframeLightingState(lo.data, fallbackPreset);
      if (lo === hi || t === lo.t_ms || lo.hold || hi.t_ms <= lo.t_ms) {
        state = loState;
      } else {
        const hiState = resolveKeyframeLightingState(hi.data, fallbackPreset);
        const span = Math.max(1, hi.t_ms - lo.t_ms);
        const u = finiteClamp((t - lo.t_ms) / span, 0, 1, 0);
        state = interpolateLightingStates(loState, hiState, u * u * (3 - 2 * u));
      }
    }
  } else if (cfg.from && cfg.to) {
    const u = t / dur;
    state = interpolateLightingStates(
      resolveLightingPreset(cfg.from),
      resolveLightingPreset(cfg.to),
      u * u * (3 - 2 * u),
    );
  } else {
    state = { ...resolveLightingPreset(fallbackPreset) };
  }

  // Bounded top-level explicit overrides
  applyLightingOverrides(state, cfg);
  return markEvaluatedLighting(state);
}

/**
 * Beer-Lambert atmospheric depth haze: `alpha_haze(z) = 1 - exp(-sigma * |z|)`.
 * Guarantees monotonic depth separation across planes `P0..P4`.
 *
 * @param {number} depthZ
 * @param {number} [density=0.0018]
 * @returns {number}
 */
export function computeBeerLambertHaze(depthZ, density = 0.0018) {
  const z = Math.abs(finiteClamp(depthZ, -2000, 2000, 0));
  const sigma = finiteClamp(density, 0, 0.02, 0.0018);
  const alpha = 1 - Math.exp(-sigma * z);
  return Number(finiteClamp(alpha, 0, 0.72, 0).toFixed(5));
}

/**
 * Paint a lightweight Beer-Lambert atmospheric veil over a depth plane (`0` blur, `1` fillRect).
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} width
 * @param {number} height
 * @param {ReturnType<typeof evaluateLightingRig>} lighting
 * @param {number} depthZ
 */
export function applyAtmosphericHaze(ctx, width, height, lighting, depthZ) {
  if (!ctx || !lighting || typeof ctx.fillRect !== "function") return 0;
  const alpha = computeBeerLambertHaze(depthZ, lighting.hazeDensity);
  if (alpha <= 0.008) return 0;
  ctx.save();
  ctx.fillStyle = hexToRgba(lighting.hazeHex, alpha * 0.65);
  ctx.fillRect(0, 0, width, height);
  ctx.restore();
  return alpha;
}

/**
 * Compute planar directional cast-shadow transform parameters aligned to `lighting_rig`.
 *
 * @param {ReturnType<typeof evaluateLightingRig>} lighting
 * @param {number} [jumpHeightPx=0]
 */
export function computeCastShadowParams(lighting, jumpHeightPx = 0) {
  const rig = lighting || LIGHTING_PRESET_TABLE.day;
  const lift = finiteClamp(jumpHeightPx, 0, 400, 0);
  const contactFade = finiteClamp(1 - lift / 220, 0.2, 1, 1);
  return {
    skewX: rig.shadowSkewX,
    scaleY: rig.shadowScaleY,
    contactAlpha: Number((0.36 * contactFade).toFixed(4)),
    castAlpha: Number((0.22 * rig.keyIntensity * contactFade).toFixed(4)),
    shadowColor: rig.shadowHex,
    rimColor: rig.rimHex,
  };
}
