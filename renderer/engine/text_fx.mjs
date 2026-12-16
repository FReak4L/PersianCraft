/**
 * 16-Preset Cinematic & Persian-First Text FX Engine (`text_fx.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 5 + v4.2 §§17-18 + v4.3 §21:
 *   - 16 deterministic text effects (`T01`–`T16`):
 *     T01 `foil_metallic_sheen`, T02 `extrude_3d_block` (N <= 10 Oklab offsets),
 *     T03 `double_outline_sticker`, T04 `marker_highlighter_sweep` (RTL-aware),
 *     T05 `svg_hand_drawn_mark` (+0.26em Persian descender-dot clearance),
 *     T06 `kinetic_word_spring_pill`, T07 `masked_line_slide_reveal`,
 *     T08 `hero_word_contrast_hierarchy` (<= 2 hero words),
 *     T09 `rgb_cyan_glitch_pulse` (2-pass red/cyan offset),
 *     T10 `faux_glass_frosted_card` (crisp bevel card, zero backdrop blur),
 *     T11 `persian_terminal_typewriter` (ligature & ZWNJ safe),
 *     T12 `ink_stamp_arc_badge`, T13 `depth_occluded_p2_text`,
 *     T14 `tabular_rolling_counter` (Persian/Latin monotonic digits),
 *     T15 `comic_onomatopoeia_burst`, T16 `neon_tube_2pass`
 *   - Strict font-family allowlist via `sanitizeFontFamily`, `maxWidth` on every text draw,
 *     guarded `ctx.direction`, 100% deterministic Seek Parity, strictly 0 CPU shadow blur
 */

import { splitMix32Unit } from "./behavior_fsm.mjs";
import { sanitizeFontFamily } from "./placement_solver.mjs";
import {
  LIMITS,
  finiteClamp,
  firstNonEmptyString,
  safePlainObject,
  safeString,
  sanitizeCssColor,
  sanitizeText,
} from "./safe_props.mjs";

const RTL_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;
const PERSIAN_DIGIT_RE = /[\u06F0-\u06F9]/;
const PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹";
const MAX_EXTRUDE_STEPS = 10;
const MAX_HERO_WORDS = 2;
const PERSIAN_DESCENDER_CLEARANCE_EM = 0.28;

export const SUPPORTED_TEXT_FX = Object.freeze([
  "foil_metallic_sheen",
  "extrude_3d_block",
  "double_outline_sticker",
  "marker_highlighter_sweep",
  "svg_hand_drawn_mark",
  "kinetic_word_spring_pill",
  "masked_line_slide_reveal",
  "hero_word_contrast_hierarchy",
  "rgb_cyan_glitch_pulse",
  "faux_glass_frosted_card",
  "persian_terminal_typewriter",
  "ink_stamp_arc_badge",
  "depth_occluded_p2_text",
  "tabular_rolling_counter",
  "comic_onomatopoeia_burst",
  "neon_tube_2pass",
]);

export const TEXT_FX_SPECS = Object.freeze({
  foil_metallic_sheen: Object.freeze({
    id: "foil_metallic_sheen",
    code: "T01",
    cpuCostMs: 0.24,
    cognitiveWeight: 0.45,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#fde047",
    defaultAccent: "#ffffff",
  }),
  extrude_3d_block: Object.freeze({
    id: "extrude_3d_block",
    code: "T02",
    cpuCostMs: 0.36,
    cognitiveWeight: 0.55,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#f59e0b",
  }),
  double_outline_sticker: Object.freeze({
    id: "double_outline_sticker",
    code: "T03",
    cpuCostMs: 0.28,
    cognitiveWeight: 0.5,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#38bdf8",
    defaultAccent: "#ffffff",
  }),
  marker_highlighter_sweep: Object.freeze({
    id: "marker_highlighter_sweep",
    code: "T04",
    cpuCostMs: 0.2,
    cognitiveWeight: 0.4,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#0f172a",
    defaultAccent: "#facc15",
  }),
  svg_hand_drawn_mark: Object.freeze({
    id: "svg_hand_drawn_mark",
    code: "T05",
    cpuCostMs: 0.26,
    cognitiveWeight: 0.4,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#f43f5e",
  }),
  kinetic_word_spring_pill: Object.freeze({
    id: "kinetic_word_spring_pill",
    code: "T06",
    cpuCostMs: 0.34,
    cognitiveWeight: 0.6,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#ffffff",
    defaultAccent: "#2563eb",
  }),
  masked_line_slide_reveal: Object.freeze({
    id: "masked_line_slide_reveal",
    code: "T07",
    cpuCostMs: 0.18,
    cognitiveWeight: 0.35,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#38bdf8",
  }),
  hero_word_contrast_hierarchy: Object.freeze({
    id: "hero_word_contrast_hierarchy",
    code: "T08",
    cpuCostMs: 0.3,
    cognitiveWeight: 0.55,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#e2e8f0",
    defaultAccent: "#facc15",
  }),
  rgb_cyan_glitch_pulse: Object.freeze({
    id: "rgb_cyan_glitch_pulse",
    code: "T09",
    cpuCostMs: 0.26,
    cognitiveWeight: 0.6,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#22d3ee",
  }),
  faux_glass_frosted_card: Object.freeze({
    id: "faux_glass_frosted_card",
    code: "T10",
    cpuCostMs: 0.28,
    cognitiveWeight: 0.45,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#94a3b8",
  }),
  persian_terminal_typewriter: Object.freeze({
    id: "persian_terminal_typewriter",
    code: "T11",
    cpuCostMs: 0.22,
    cognitiveWeight: 0.4,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#4ade80",
    defaultAccent: "#22c55e",
  }),
  ink_stamp_arc_badge: Object.freeze({
    id: "ink_stamp_arc_badge",
    code: "T12",
    cpuCostMs: 0.32,
    cognitiveWeight: 0.55,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#dc2626",
    defaultAccent: "#991b1b",
  }),
  depth_occluded_p2_text: Object.freeze({
    id: "depth_occluded_p2_text",
    code: "T13",
    cpuCostMs: 0.34,
    cognitiveWeight: 0.5,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#f59e0b",
  }),
  tabular_rolling_counter: Object.freeze({
    id: "tabular_rolling_counter",
    code: "T14",
    cpuCostMs: 0.2,
    cognitiveWeight: 0.45,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#22c55e",
  }),
  comic_onomatopoeia_burst: Object.freeze({
    id: "comic_onomatopoeia_burst",
    code: "T15",
    cpuCostMs: 0.42,
    cognitiveWeight: 0.65,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#ffffff",
    defaultAccent: "#facc15",
  }),
  neon_tube_2pass: Object.freeze({
    id: "neon_tube_2pass",
    code: "T16",
    cpuCostMs: 0.28,
    cognitiveWeight: 0.55,
    usesBlur: false,
    preservesRtlLigatures: true,
    defaultColor: "#ffffff",
    defaultAccent: "#38bdf8",
  }),
});

const CODE_TO_TEXT_FX = Object.freeze(
  Object.fromEntries(Object.values(TEXT_FX_SPECS).map((spec) => [spec.code.toLowerCase(), spec.id])),
);

/**
 * Resolve one of the 16 Text FX specs by canonical ID or `T01`–`T16` code (`null` if unknown).
 *
 * @param {unknown} fxId
 */
export function resolveTextFxSpec(fxId) {
  const key = safeString(fxId, "").toLowerCase();
  if (!key) {
    return null;
  }
  if (Object.hasOwn(TEXT_FX_SPECS, key)) {
    return TEXT_FX_SPECS[key];
  }
  if (Object.hasOwn(CODE_TO_TEXT_FX, key)) {
    return TEXT_FX_SPECS[CODE_TO_TEXT_FX[key]];
  }
  return null;
}

function safeAlpha(ctx) {
  const a = Number(ctx.globalAlpha);
  return Number.isFinite(a) ? finiteClamp(a, 0, 1, 1) : 1;
}

function setDirectionSafe(ctx, isRtl) {
  try {
    ctx.direction = isRtl ? "rtl" : "ltr";
  } catch {
    // Minimal mock Canvas2D context without writable direction
  }
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
  const rad = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, rad);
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

function strokeTextSafe(ctx, str, x, y, maxW) {
  if (typeof ctx.strokeText === "function") {
    ctx.strokeText(str, x, y, maxW);
  }
}

function estimateTextWidth(ctx, str, fontSize, maxW) {
  if (typeof ctx.measureText === "function") {
    try {
      const m = ctx.measureText(str);
      if (m && Number.isFinite(Number(m.width)) && Number(m.width) > 0) {
        return Math.min(maxW, Number(m.width));
      }
    } catch {
      // Fall back to deterministic metric estimate
    }
  }
  return Math.min(maxW, Math.max(fontSize * 0.7, str.length * fontSize * 0.54));
}

// Perceptual Oklab interpolation for crisp T02 3D extrusions (zero sRGB gray mud).
// Accepts `#hex` and the canonical `rgb()`/`rgba()` forms emitted by `sanitizeCssColor`.
const RGB_FUNC_RE =
  /^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*(\d*\.?\d+))?\s*\)$/;

function parseColorRgba(color) {
  if (typeof color !== "string") {
    return null;
  }
  const fn = RGB_FUNC_RE.exec(color.trim());
  if (fn) {
    const r = Number(fn[1]);
    const g = Number(fn[2]);
    const b = Number(fn[3]);
    if (r > 255 || g > 255 || b > 255) {
      return null;
    }
    const a = fn[4] === undefined ? 1 : finiteClamp(Number(fn[4]), 0, 1, 1);
    return [r, g, b, a];
  }
  const rgb = parseHexRgb(color);
  return rgb ? [rgb[0], rgb[1], rgb[2], 1] : null;
}

function parseHexRgb(color) {
  if (typeof color !== "string" || !color.startsWith("#")) {
    return null;
  }
  const hex = color.slice(1);
  if (hex.length === 3 || hex.length === 4) {
    return [
      parseInt(hex[0] + hex[0], 16),
      parseInt(hex[1] + hex[1], 16),
      parseInt(hex[2] + hex[2], 16),
    ];
  }
  if (hex.length === 6 || hex.length === 8) {
    return [
      parseInt(hex.slice(0, 2), 16),
      parseInt(hex.slice(2, 4), 16),
      parseInt(hex.slice(4, 6), 16),
    ];
  }
  return null;
}

function srgbToLinear(c) {
  const v = c / 255;
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function linearToSrgbByte(v) {
  const clamped = Math.max(0, Math.min(1, v));
  const s = clamped <= 0.0031308 ? 12.92 * clamped : 1.055 * Math.pow(clamped, 1 / 2.4) - 0.055;
  return Math.round(Math.max(0, Math.min(255, s * 255)));
}

function rgbToOklab(r, g, b) {
  const lr = srgbToLinear(r);
  const lg = srgbToLinear(g);
  const lb = srgbToLinear(b);
  const l = Math.cbrt(0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb);
  const m = Math.cbrt(0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb);
  const s = Math.cbrt(0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

function oklabToRgbBytes(L, a, b) {
  const l_ = L + 0.3963377774 * a + 0.2158037573 * b;
  const m_ = L - 0.1055613458 * a - 0.0638541728 * b;
  const s_ = L - 0.0894841775 * a - 1.291485548 * b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    linearToSrgbByte(+4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    linearToSrgbByte(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    linearToSrgbByte(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
  ];
}

function mixOklabColor(colorA, colorB, t) {
  const rgbA = parseColorRgba(colorA);
  const rgbB = parseColorRgba(colorB);
  if (!rgbA || !rgbB) {
    return t < 0.5 ? colorA : colorB;
  }
  const u = finiteClamp(t, 0, 1, 0.5);
  const labA = rgbToOklab(rgbA[0], rgbA[1], rgbA[2]);
  const labB = rgbToOklab(rgbB[0], rgbB[1], rgbB[2]);
  const [r, g, bl] = oklabToRgbBytes(
    labA[0] + (labB[0] - labA[0]) * u,
    labA[1] + (labB[1] - labA[1]) * u,
    labA[2] + (labB[2] - labA[2]) * u,
  );
  const alpha = rgbA[3] + (rgbB[3] - rgbA[3]) * u;
  if (alpha < 1) {
    return `rgba(${r}, ${g}, ${bl}, ${Number(alpha.toFixed(3))})`;
  }
  const hex = (n) => n.toString(16).padStart(2, "0");
  return `#${hex(r)}${hex(g)}${hex(bl)}`;
}

/**
 * Word-level & grapheme-safe typewriter evaluation (`T11`).
 * NEVER splits Persian/Arabic words mid-ligature and NEVER breaks `U+200C` (ZWNJ) or `U+200D` (ZWJ).
 *
 * @param {string} rawText
 * @param {number} progress
 */
export function evaluatePersianSafeTypewriter(rawText, progress) {
  const clean = sanitizeText(rawText, LIMITS.MAX_TEXT_LEN);
  const p = finiteClamp(progress, 0, 1, 1);
  if (!clean || p <= 0) {
    return "";
  }
  if (p >= 1) {
    return clean;
  }

  const containsRtlOrJoiner =
    RTL_CHAR_RE.test(clean) || clean.includes("\u200c") || clean.includes("\u200d");

  if (containsRtlOrJoiner) {
    // Strictly atomic whitespace-delimited words so ligatures and U+200C ZWNJ stay 100% intact
    const words = clean.split(/\s+/).filter(Boolean);
    if (words.length === 0) {
      return "";
    }
    const visibleWords = Math.min(words.length, Math.max(0, Math.round(p * words.length)));
    return words.slice(0, visibleWords).join(" ");
  }

  // Pure Latin/ASCII text: grapheme-safe reveal (or word-safe if Intl.Segmenter unavailable)
  const units =
    typeof Intl !== "undefined" && typeof Intl.Segmenter === "function"
      ? Array.from(new Intl.Segmenter("en", { granularity: "grapheme" }).segment(clean), (s) => s.segment)
      : Array.from(clean);
  const visibleCount = Math.min(units.length, Math.max(0, Math.round(p * units.length)));
  return units.slice(0, visibleCount).join("");
}

function normalizeDigitsToAscii(str) {
  let out = "";
  for (let i = 0; i < str.length; i += 1) {
    const code = str.charCodeAt(i);
    if (code >= 0x06f0 && code <= 0x06f9) {
      out += String(code - 0x06f0);
    } else if (code >= 0x0660 && code <= 0x0669) {
      out += String(code - 0x0660);
    } else if (str[i] === "٬") {
      out += ",";
    } else if (str[i] === "٫") {
      out += ".";
    } else {
      out += str[i];
    }
  }
  return out;
}

function toPersianDigits(str) {
  let out = "";
  for (let i = 0; i < str.length; i += 1) {
    const c = str.charCodeAt(i);
    if (c >= 48 && c <= 57) {
      out += PERSIAN_DIGITS[c - 48];
    } else {
      out += str[i];
    }
  }
  return out;
}

function formatGroupedNumber(value, decimals, useGrouping) {
  const fixed = value.toFixed(decimals);
  if (!useGrouping) {
    return fixed;
  }
  const parts = fixed.split(".");
  const sign = parts[0].startsWith("-") ? "-" : "";
  const intDigits = sign ? parts[0].slice(1) : parts[0];
  const grouped = intDigits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  return parts.length > 1 ? `${sign}${grouped}.${parts[1]}` : `${sign}${grouped}`;
}

/**
 * Deterministic ease-out rolling numeric counter evaluator (`T14`) supporting Persian & Latin digits.
 *
 * @param {string} rawText
 * @param {number} progress
 * @param {Record<string, unknown>} [cfg={}]
 */
export function evaluateRollingCounter(rawText, progress, cfg = {}) {
  const c = safePlainObject(cfg);
  const clean = sanitizeText(rawText, LIMITS.MAX_TEXT_LEN);
  const p = finiteClamp(progress, 0, 1, 1);
  const eased = 1 - Math.pow(1 - p, 3);

  // normalizeDigitsToAscii is a 1:1 per-UTF-16-unit mapping, so match indices align with `clean`.
  const ascii = normalizeDigitsToAscii(clean);
  const numMatch = /([-+]?\d+(?:,\d{3})*(?:\.\d+)?)/.exec(ascii);

  let prefix = sanitizeText(c.prefix, 64);
  let suffix = sanitizeText(c.suffix, 64);
  const hasExplicitTo = c.to !== undefined;
  const usePersian =
    c.persian_digits !== undefined
      ? Boolean(c.persian_digits)
      : c.persianDigits !== undefined
        ? Boolean(c.persianDigits)
        : PERSIAN_DIGIT_RE.test(clean) || RTL_CHAR_RE.test(clean);

  if (!numMatch && !hasExplicitTo) {
    // Nothing to count: never invent a target, return the text unchanged.
    return { text: clean, numericValue: null, from: null, to: null, persianDigits: usePersian };
  }

  let targetVal = 0;
  let inferredDecimals = 0;
  let useGrouping = true;
  let explicitPlus = false;
  let arabicGroupSep = false;
  let arabicDecimalSep = false;

  if (numMatch) {
    const rawNum = numMatch[1];
    const rawSeg = clean.slice(numMatch.index, numMatch.index + rawNum.length);
    const parsed = Number(rawNum.replace(/,/g, ""));
    if (Number.isFinite(parsed)) {
      targetVal = parsed;
      const dotIdx = rawNum.indexOf(".");
      inferredDecimals = dotIdx >= 0 ? Math.min(4, rawNum.length - dotIdx - 1) : 0;
      useGrouping = rawNum.includes(",") || Math.abs(parsed) >= 1000;
    }
    explicitPlus = rawNum.startsWith("+");
    arabicGroupSep = rawSeg.includes("٬");
    arabicDecimalSep = rawSeg.includes("٫");
    if (!prefix && numMatch.index > 0) {
      prefix = clean.slice(0, numMatch.index);
    }
    if (!suffix && numMatch.index + rawNum.length < clean.length) {
      suffix = clean.slice(numMatch.index + rawNum.length);
    }
  } else if (!suffix && clean) {
    suffix = ` ${clean}`;
  }

  const fromVal = finiteClamp(c.from ?? 0, -1e12, 1e12, 0);
  const toVal = finiteClamp(c.to ?? targetVal, -1e12, 1e12, targetVal);
  const decimals = Math.round(finiteClamp(c.decimals ?? inferredDecimals, 0, 4, inferredDecimals));

  const currentVal = fromVal + (toVal - fromVal) * eased;
  let formattedAscii = formatGroupedNumber(currentVal, decimals, useGrouping);
  if (explicitPlus && !formattedAscii.startsWith("-")) {
    formattedAscii = `+${formattedAscii}`;
  }
  if (arabicGroupSep || arabicDecimalSep) {
    let swapped = "";
    for (const ch of formattedAscii) {
      if (ch === "," && arabicGroupSep) swapped += "٬";
      else if (ch === "." && arabicDecimalSep) swapped += "٫";
      else swapped += ch;
    }
    formattedAscii = swapped;
  }
  const formattedDigits = usePersian ? toPersianDigits(formattedAscii) : formattedAscii;

  return {
    text: sanitizeText(`${prefix}${formattedDigits}${suffix}`, LIMITS.MAX_TEXT_LEN),
    numericValue: Number(currentVal.toFixed(Math.max(decimals, 2))),
    from: fromVal,
    to: toVal,
    persianDigits: usePersian,
  };
}

function selectHeroWordIndices(words, rawHeroWords) {
  const chosen = new Set();
  if (Array.isArray(rawHeroWords) && rawHeroWords.length > 0) {
    for (const item of rawHeroWords) {
      if (chosen.size >= MAX_HERO_WORDS) {
        break;
      }
      if (typeof item === "number" && Number.isInteger(item) && item >= 0 && item < words.length) {
        chosen.add(item);
      } else if (typeof item === "string") {
        const needle = sanitizeText(item, 64).toLowerCase();
        const idx = words.findIndex((w, i) => !chosen.has(i) && w.toLowerCase() === needle);
        if (idx >= 0) {
          chosen.add(idx);
        }
      }
    }
  }
  if (chosen.size === 0 && words.length > 0) {
    // Pick up to 2 highest-salience words (numbers or longest words)
    const ranked = words
      .map((w, i) => ({
        i,
        score: (/[0-9\u06F0-\u06F9]/.test(w) ? 10 : 0) + Math.min(12, w.length),
      }))
      .sort((a, b) => b.score - a.score || a.i - b.i);
    const limit = Math.min(MAX_HERO_WORDS, words.length > 2 ? 2 : 1);
    for (let k = 0; k < limit; k += 1) {
      chosen.add(ranked[k].i);
    }
  }
  return chosen;
}

/**
 * Render any of the 16 Text FX (`T01`–`T16`) onto Canvas2D.
 * Enforces strict font allowlist, `maxWidth` on all text draws, RTL safety, and 0 blur.
 *
 * @param {CanvasRenderingContext2D | null | undefined} ctx
 * @param {string | Record<string, unknown> | null | undefined} fxCfg
 * @param {unknown} text
 * @param {{ x?: number, y?: number, width?: number, height?: number } | null | undefined} rect
 * @param {{
 *   timeMs?: number,
 *   bundleClockMs?: number,
 *   durationMs?: number,
 *   progress?: number,
 *   seed?: number,
 *   fontFamily?: string,
 *   fontSize?: number,
 *   color?: string,
 *   accentColor?: string,
 *   isDarkBg?: boolean,
 *   opacity?: number,
 *   direction?: "rtl" | "ltr",
 * }} [opts={}]
 */
export function renderTextFx(ctx, fxCfg, text, rect, opts = {}) {
  if (
    !ctx ||
    !fxCfg ||
    typeof ctx.fillText !== "function" ||
    typeof ctx.save !== "function" ||
    typeof ctx.restore !== "function"
  ) {
    return { rendered: false, fxId: null, code: null, text: "", progress: 0 };
  }
  const cfg = typeof fxCfg === "string" ? { id: fxCfg } : safePlainObject(fxCfg);
  const o = safePlainObject(opts);
  const spec = resolveTextFxSpec(
    firstNonEmptyString(cfg.id, cfg.fx, cfg.preset, cfg.type, cfg.code),
  );
  if (!spec) {
    return { rendered: false, fxId: null, code: null, text: "", progress: 0 };
  }

  const cleanText = sanitizeText(text, LIMITS.MAX_TEXT_LEN);
  if (!cleanText && spec.id !== "tabular_rolling_counter") {
    return { rendered: false, fxId: spec.id, code: spec.code, text: "", progress: 0 };
  }

  const rawRect = safePlainObject(rect);
  const r = {
    x: finiteClamp(rawRect.x ?? 40, -4096, 8192, 40),
    y: finiteClamp(rawRect.y ?? 120, -4096, 8192, 120),
    width: finiteClamp(rawRect.width ?? 800, 32, 7680, 800),
    height: finiteClamp(rawRect.height ?? 140, 16, 4096, 140),
  };

  const hasExplicitProgress = cfg.progress !== undefined || o.progress !== undefined;
  const hasExplicitTime =
    cfg.timeMs !== undefined ||
    cfg.bundleClockMs !== undefined ||
    o.timeMs !== undefined ||
    o.bundleClockMs !== undefined;
  const timeMs = Math.max(
    0,
    finiteClamp(cfg.timeMs ?? cfg.bundleClockMs ?? o.timeMs ?? o.bundleClockMs ?? 0, 0, 86_400_000, 0),
  );
  const durationMs = finiteClamp(cfg.durationMs ?? o.durationMs ?? 1200, 100, 60_000, 1200);
  const progress = hasExplicitProgress
    ? finiteClamp(cfg.progress ?? o.progress, 0, 1, 1)
    : hasExplicitTime
      ? finiteClamp(timeMs / durationMs, 0, 1, 1)
      : 1;

  const seed = Math.round(finiteClamp(cfg.seed ?? o.seed ?? 42, -1e9, 1e9, 42));
  const opacity = finiteClamp(cfg.opacity ?? o.opacity ?? 1.0, 0, 1.0, 1.0);
  if (opacity <= 0.01) {
    return { rendered: false, fxId: spec.id, code: spec.code, text: cleanText, progress };
  }

  const primaryColor = sanitizeCssColor(cfg.color ?? o.color, spec.defaultColor);
  const accentColor = sanitizeCssColor(cfg.accent_color ?? cfg.accentColor ?? o.accentColor, spec.defaultAccent);
  const strokeColor = sanitizeCssColor(cfg.stroke_color ?? cfg.strokeColor, "#0f172a");
  const isDarkBg = Boolean(cfg.isDarkBg ?? o.isDarkBg ?? true);

  // Lalezar lacks ZWNJ (\u200C); automatically fall back to Vazirmatn when ZWNJ is present
  const hasZwnj = cleanText.includes("\u200C");
  const defaultFontStack =
    spec.id === "persian_terminal_typewriter" || spec.id === "tabular_rolling_counter"
      ? '"JetBrains Mono", Vazirmatn, monospace'
      : hasZwnj
        ? "Vazirmatn, sans-serif"
        : "Lalezar, Vazirmatn, sans-serif";
  const fontFamily = sanitizeFontFamily(cfg.font_family ?? cfg.fontFamily ?? o.fontFamily, defaultFontStack);

  const rawDir = safeString(cfg.direction ?? o.direction, "").toLowerCase();
  const isRtl = rawDir === "rtl" ? true : rawDir === "ltr" ? false : RTL_CHAR_RE.test(cleanText);

  // Optional placement rotation (e.g., `-90deg` for `vertical_side_rail_rtl` preserving Persian cursive ligatures!)
  const rotationDeg = finiteClamp(cfg.rotation_deg ?? cfg.rotationDeg ?? o.rotationDeg ?? 0, -180, 180, 0);
  const absRot = Math.abs(rotationDeg);
  const rotatedRail = absRot > 45 && absRot < 135;
  const origCx = r.x + r.width * 0.5;
  const origCy = r.y + r.height * 0.5;
  if (rotatedRail) {
    const effW = r.height;
    const effH = r.width;
    r.x = origCx - effW * 0.5;
    r.y = origCy - effH * 0.5;
    r.width = effW;
    r.height = effH;
  }

  const padX = Math.max(12, Math.min(36, r.width * 0.04));
  const maxW = Math.max(32, r.width - padX * 2);
  const autoFontSize = Math.min(
    r.height * (spec.id === "depth_occluded_p2_text" ? 0.78 : 0.56),
    maxW / Math.max(4, cleanText.length * 0.56),
  );
  const fontSize = Math.round(
    finiteClamp(cfg.font_size ?? cfg.fontSize ?? o.fontSize ?? autoFontSize, 14, 240, 56),
  );
  const fontWeight = Math.round(finiteClamp(cfg.font_weight ?? cfg.fontWeight ?? 800, 300, 900, 800));

  const cx = r.x + r.width * 0.5;
  const cy = r.y + r.height * 0.52;
  const easeOut = 1 - Math.pow(1 - progress, 3);
  const baseAlpha = safeAlpha(ctx) * opacity;

  let renderedText = cleanText;
  /** @type {Record<string, unknown>} */
  const extraMeta = {
    fontFamily,
    fontSize,
    direction: isRtl ? "rtl" : "ltr",
    rotationDeg,
    usesBlur: false,
  };

  ctx.save();
  try {
    if (Math.abs(rotationDeg) > 0.01) {
      ctx.translate(origCx, origCy);
      ctx.rotate((rotationDeg * Math.PI) / 180);
      ctx.translate(-origCx, -origCy);
    }
    ctx.globalAlpha = baseAlpha;
    setDirectionSafe(ctx, isRtl);
    ctx.font = `${fontWeight} ${fontSize}px ${fontFamily}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";

    const id = spec.id;

    if (id === "foil_metallic_sheen") {
      // T01: Sweeping metallic foil gradient + hairline bevel stroke
      const sheenPos = finiteClamp(0.15 + progress * 0.7, 0.1, 0.9, 0.5);
      let fillStyle = primaryColor;
      if (typeof ctx.createLinearGradient === "function") {
        const grad = ctx.createLinearGradient(r.x, r.y, r.x + r.width, r.y + r.height * 0.6);
        grad.addColorStop(0, "#92400e");
        grad.addColorStop(Math.max(0.05, sheenPos - 0.18), primaryColor);
        grad.addColorStop(sheenPos, accentColor);
        grad.addColorStop(Math.min(0.95, sheenPos + 0.18), "#eab308");
        grad.addColorStop(1, "#78350f");
        fillStyle = grad;
      }
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = Math.max(2, Math.round(fontSize * 0.06));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);
      ctx.fillStyle = fillStyle;
      ctx.fillText(cleanText, cx, cy, maxW);
      // Specular glint tick
      ctx.fillStyle = accentColor;
      ctx.globalAlpha = baseAlpha * 0.45;
      ctx.fillText(cleanText, cx - 1, cy - 1, maxW);
    } else if (id === "extrude_3d_block") {
      // T02: N <= 10 hard Oklab-interpolated 3D offset steps (0 blur)
      const steps = Math.round(
        finiteClamp(cfg.extrude_steps ?? cfg.extrudeSteps ?? 7, 1, MAX_EXTRUDE_STEPS, 7),
      );
      const stepDx = Math.max(1.2, fontSize * 0.025) * (isRtl ? -1 : 1);
      const stepDy = Math.max(1.4, fontSize * 0.028);
      for (let s = steps; s >= 1; s -= 1) {
        const u = s / steps;
        ctx.fillStyle = mixOklabColor(accentColor, "#0f172a", u * 0.72);
        ctx.fillText(cleanText, cx + stepDx * s, cy + stepDy * s, maxW);
      }
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = Math.max(2, Math.round(fontSize * 0.05));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);
      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);
      extraMeta.extrudeSteps = steps;
    } else if (id === "double_outline_sticker") {
      // T03: Outer dark contour + inner white die-cut ring + crisp fill
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = Math.max(6, Math.round(fontSize * 0.24));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);

      ctx.strokeStyle = accentColor;
      ctx.lineWidth = Math.max(3, Math.round(fontSize * 0.13));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);

      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);
    } else if (id === "marker_highlighter_sweep") {
      // T04: RTL right-to-left marker sweep for Persian, LTR left-to-right for Latin
      const estW = estimateTextWidth(ctx, cleanText, fontSize, maxW);
      const fullBarW = Math.min(maxW, Math.max(44, estW + fontSize * 0.44));
      const barH = Math.min(r.height * 0.78, fontSize * 1.18);
      const barLeft = cx - fullBarW * 0.5;
      const barRight = cx + fullBarW * 0.5;
      const barY = cy - barH * 0.52;
      const sweptW = fullBarW * easeOut;
      const sweepX = isRtl ? barRight - sweptW : barLeft;

      if (sweptW > 1) {
        ctx.save();
        ctx.globalAlpha = baseAlpha * 0.58;
        ctx.fillStyle = accentColor;
        drawRoundedRectPath(ctx, sweepX, barY, sweptW, barH, Math.max(4, barH * 0.18));
        ctx.fill();
        ctx.restore();
      }
      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);
      extraMeta.sweepDirection = isRtl ? "rtl" : "ltr";
      extraMeta.highlightRect = {
        x: Number(sweepX.toFixed(2)),
        y: Number(barY.toFixed(2)),
        width: Number(sweptW.toFixed(2)),
        height: Number(barH.toFixed(2)),
      };
    } else if (id === "svg_hand_drawn_mark") {
      // T05: Organic hand-drawn wavy underline or oval with >= +0.26em Persian descender clearance
      const estW = estimateTextWidth(ctx, cleanText, fontSize, maxW);
      const spanW = Math.min(maxW, Math.max(48, estW + fontSize * 0.36));
      const markStyle = safeString(cfg.mark_style ?? cfg.markStyle, "underline").toLowerCase();
      const baselineY = cy + fontSize * 0.34;
      const clearancePx = fontSize * PERSIAN_DESCENDER_CLEARANCE_EM;
      const markY = baselineY + clearancePx;

      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);

      ctx.strokeStyle = accentColor;
      ctx.lineWidth = Math.max(2.4, fontSize * 0.065);
      ctx.lineCap = "round";

      if (easeOut <= 0) {
        // progress = 0: the hand-drawn mark has not started yet (no stroke at all)
      } else if (markStyle === "oval") {
        const rx = spanW * 0.56;
        const ry = fontSize * 0.74 + clearancePx * 0.5;
        const ovalCy = cy + clearancePx * 0.25;
        const endAng = -Math.PI * 0.5 + Math.PI * 2.08 * easeOut;
        ctx.beginPath();
        if (typeof ctx.ellipse === "function") {
          ctx.ellipse(cx, ovalCy, rx, ry, -0.04, -Math.PI * 0.5, endAng);
        } else {
          const segs = 20;
          const activeSegs = Math.max(2, Math.round(segs * easeOut));
          for (let i = 0; i <= activeSegs; i += 1) {
            const ang = -Math.PI * 0.5 + (i / segs) * Math.PI * 2.08;
            const px = cx + Math.cos(ang) * rx;
            const py = ovalCy + Math.sin(ang) * ry;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
      } else {
        const segs = 16;
        const activeSegs = Math.max(1, Math.round(segs * easeOut));
        const xStart = isRtl ? cx + spanW * 0.5 : cx - spanW * 0.5;
        const xDir = isRtl ? -1 : 1;
        ctx.beginPath();
        for (let i = 0; i <= activeSegs; i += 1) {
          const frac = i / segs;
          const jitter = (splitMix32Unit(seed * 73 + i * 19) - 0.5) * fontSize * 0.06;
          const wave = Math.sin(frac * Math.PI * 4) * fontSize * 0.045;
          const px = xStart + xDir * spanW * frac;
          const py = markY + wave + jitter;
          if (i === 0) {
            ctx.moveTo(px, py);
          } else {
            ctx.lineTo(px, py);
          }
        }
        ctx.stroke();
      }
      extraMeta.baselineY = Number(baselineY.toFixed(2));
      extraMeta.markY = Number(markY.toFixed(2));
      extraMeta.descenderClearanceEm = PERSIAN_DESCENDER_CLEARANCE_EM;
    } else if (id === "kinetic_word_spring_pill") {
      // T06: Squash-and-stretch spring pill per word (RTL/LTR layout)
      const words = cleanText.split(/\s+/).filter(Boolean);
      const gap = Math.max(8, fontSize * 0.28);
      const pillPadX = Math.max(10, fontSize * 0.28);
      const pillH = Math.min(r.height * 0.82, fontSize * 1.38);
      const widths = words.map((w) => estimateTextWidth(ctx, w, fontSize, maxW) + pillPadX * 2);
      const rawTotalW = widths.reduce((a, b) => a + b, 0) + Math.max(0, words.length - 1) * gap;
      const fitScale = rawTotalW > maxW ? maxW / rawTotalW : 1;
      const totalW = rawTotalW * fitScale;
      let cursorX = isRtl ? cx + totalW * 0.5 : cx - totalW * 0.5;

      for (let i = 0; i < words.length; i += 1) {
        const wPx = widths[i] * fitScale;
        const wordCx = isRtl ? cursorX - wPx * 0.5 : cursorX + wPx * 0.5;
        const localP = finiteClamp((progress * (words.length + 0.8) - i * 0.65) / 1.15, 0, 1, 1);
        const spring =
          localP <= 0
            ? 0.01
            : 1 + Math.exp(-5.2 * localP) * Math.sin(localP * Math.PI * 2.4) * 0.24 * (1 - localP * 0.6);
        const scaleX = finiteClamp(spring, 0.4, 1.35, 1);
        const scaleY = finiteClamp(1 / Math.sqrt(scaleX), 0.72, 1.35, 1);

        if (localP > 0.01) {
          ctx.save();
          ctx.globalAlpha = baseAlpha * Math.min(1, localP * 2.2);
          ctx.translate(wordCx, cy);
          ctx.scale(scaleX, scaleY);
          drawRoundedRectPath(ctx, -wPx * 0.5, -pillH * 0.5, wPx, pillH, pillH * 0.32);
          ctx.fillStyle = accentColor;
          ctx.fill();
          ctx.fillStyle = primaryColor;
          ctx.fillText(words[i], 0, 0, Math.max(16, wPx - pillPadX));
          ctx.restore();
        }
        cursorX = isRtl ? cursorX - (wPx + gap * fitScale) : cursorX + (wPx + gap * fitScale);
      }
    } else if (id === "masked_line_slide_reveal") {
      // T07: Clipped vertical slide reveal + accent baseline bar
      ctx.save();
      if (typeof ctx.clip === "function") {
        ctx.beginPath();
        if (typeof ctx.rect === "function") {
          ctx.rect(r.x, r.y, r.width, r.height);
        } else {
          drawRoundedRectPath(ctx, r.x, r.y, r.width, r.height, 0);
        }
        ctx.clip();
      }
      const offsetY = (1 - easeOut) * (r.height * 0.72);
      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy + offsetY, maxW);
      ctx.restore();

      // Subtle reveal accent bar
      const barW = Math.min(maxW, r.width * 0.48) * easeOut;
      if (barW > 1 && typeof ctx.fillRect === "function") {
        ctx.fillStyle = accentColor;
        ctx.fillRect(cx - barW * 0.5, r.y + r.height - 4, barW, 3);
      }
    } else if (id === "hero_word_contrast_hierarchy") {
      // T08: <= 2 hero contrast words highlighted in accent color & heavier weight
      const words = cleanText.split(/\s+/).filter(Boolean);
      const heroIdxSet = selectHeroWordIndices(words, cfg.hero_words ?? cfg.heroWords);
      const gap = Math.max(8, fontSize * 0.28);
      const wordWidths = words.map((w, i) => {
        const isHero = heroIdxSet.has(i);
        const wSize = isHero ? Math.round(fontSize * 1.12) : fontSize;
        ctx.font = `${isHero ? 900 : 500} ${wSize}px ${fontFamily}`;
        return estimateTextWidth(ctx, w, wSize, maxW);
      });
      const rawTotalW = wordWidths.reduce((a, b) => a + b, 0) + Math.max(0, words.length - 1) * gap;
      const fitScale = rawTotalW > maxW ? maxW / rawTotalW : 1;
      const totalW = rawTotalW * fitScale;
      let cursorX = isRtl ? cx + totalW * 0.5 : cx - totalW * 0.5;

      for (let i = 0; i < words.length; i += 1) {
        const isHero = heroIdxSet.has(i);
        const wPx = wordWidths[i] * fitScale;
        const wordCx = isRtl ? cursorX - wPx * 0.5 : cursorX + wPx * 0.5;
        const wSize = Math.max(
          8,
          Math.round((isHero ? fontSize * 1.12 : fontSize) * Math.min(1, fitScale * 1.05)),
        );
        ctx.font = `${isHero ? 900 : 500} ${wSize}px ${fontFamily}`;
        if (isHero) {
          ctx.save();
          ctx.globalAlpha = baseAlpha * 0.24;
          ctx.fillStyle = accentColor;
          drawRoundedRectPath(ctx, wordCx - wPx * 0.56, cy - wSize * 0.62, wPx * 1.12, wSize * 1.24, 8);
          ctx.fill();
          ctx.restore();
        }
        ctx.fillStyle = isHero ? accentColor : primaryColor;
        ctx.fillText(words[i], wordCx, cy, Math.max(24, wPx + 8));
        cursorX = isRtl ? cursorX - (wPx + gap * fitScale) : cursorX + (wPx + gap * fitScale);
      }
      extraMeta.heroWords = Array.from(heroIdxSet).map((i) => words[i]);
    } else if (id === "rgb_cyan_glitch_pulse") {
      // T09: 2-pass red (#ef4444) + cyan (#22d3ee) offset pulse (0 blur)
      const stepBucket = Math.floor(timeMs / 85);
      const pulse = 0.45 + splitMix32Unit(seed * 313 + stepBucket * 29) * 0.55;
      const jitterY = (splitMix32Unit(seed * 313 + stepBucket * 43 + 7) - 0.5) * 4;
      const dx = Math.max(2.5, fontSize * 0.065) * pulse;

      ctx.save();
      ctx.globalAlpha = baseAlpha * 0.78;
      ctx.fillStyle = "#ef4444";
      ctx.fillText(cleanText, cx - dx, cy - jitterY * 0.4, maxW);

      ctx.fillStyle = "#22d3ee";
      ctx.fillText(cleanText, cx + dx, cy + jitterY * 0.4, maxW);
      ctx.restore();

      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);

      // Subtle crisp glitch scanline bar
      if (typeof ctx.fillRect === "function") {
        ctx.save();
        ctx.globalAlpha = baseAlpha * 0.25;
        ctx.fillStyle = "#22d3ee";
        ctx.fillRect(r.x + padX, cy + jitterY * 2, maxW, 2);
        ctx.restore();
      }
      extraMeta.glitchOffsetPx = Number(dx.toFixed(2));
    } else if (id === "faux_glass_frosted_card") {
      // T10: Crisp frosted translucent fill + top specular bevel + hairline border (0 backdrop blur)
      const rad = Math.min(22, r.height * 0.22);
      const bgFill = sanitizeCssColor(
        cfg.bg_color ?? cfg.bgColor,
        isDarkBg ? "rgba(15, 23, 42, 0.62)" : "rgba(255, 255, 255, 0.74)",
      );
      drawRoundedRectPath(ctx, r.x, r.y, r.width, r.height, rad);
      ctx.fillStyle = bgFill;
      ctx.fill();

      // Top specular bevel wash
      if (typeof ctx.createLinearGradient === "function") {
        const bevelGrad = ctx.createLinearGradient(r.x, r.y, r.x, r.y + r.height * 0.55);
        bevelGrad.addColorStop(0, "rgba(255, 255, 255, 0.28)");
        bevelGrad.addColorStop(1, "rgba(255, 255, 255, 0.0)");
        drawRoundedRectPath(ctx, r.x + 1, r.y + 1, r.width - 2, r.height * 0.55, rad);
        ctx.fillStyle = bevelGrad;
        ctx.fill();
      }

      // Crisp hairline specular border
      drawRoundedRectPath(ctx, r.x + 0.75, r.y + 0.75, r.width - 1.5, r.height - 1.5, rad);
      ctx.strokeStyle = isDarkBg ? "rgba(255, 255, 255, 0.38)" : "rgba(15, 23, 42, 0.22)";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);
    } else if (id === "persian_terminal_typewriter") {
      // T11: Word/grapheme-safe reveal that NEVER breaks Persian ligatures or U+200C ZWNJ
      const visible = evaluatePersianSafeTypewriter(cleanText, progress);
      renderedText = visible;

      // Subtle terminal card frame
      drawRoundedRectPath(ctx, r.x, r.y, r.width, r.height, 10);
      ctx.fillStyle = "rgba(2, 6, 23, 0.78)";
      ctx.fill();
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = primaryColor;
      if (visible) {
        ctx.fillText(visible, cx, cy, maxW);
      }

      // Deterministic WCAG-safe cursor blink (<= 1.4 Hz)
      const cursorOn = Math.floor(timeMs / 420) % 2 === 0;
      if (cursorOn && typeof ctx.fillRect === "function") {
        const visW = visible ? estimateTextWidth(ctx, visible, fontSize, maxW) : 0;
        const cursorX = isRtl ? cx - visW * 0.5 - 10 : cx + visW * 0.5 + 6;
        ctx.fillStyle = accentColor;
        ctx.fillRect(cursorX, cy - fontSize * 0.48, Math.max(3, fontSize * 0.09), fontSize * 0.96);
      }
      extraMeta.fullText = cleanText;
    } else if (id === "ink_stamp_arc_badge") {
      // T12: Tilted ink stamp badge with double border + slam scale-in
      const angleDeg = finiteClamp(cfg.angle_deg ?? cfg.angleDeg ?? -9, -30, 30, -9);
      const slamScale = 1 + (1 - easeOut) * 0.28;
      const bw = Math.min(r.width * 0.92, Math.max(120, estimateTextWidth(ctx, cleanText, fontSize, maxW) + 56));
      const bh = Math.min(r.height * 0.88, fontSize * 1.65);

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate((angleDeg * Math.PI) / 180);
      ctx.scale(slamScale, slamScale);

      drawRoundedRectPath(ctx, -bw * 0.5, -bh * 0.5, bw, bh, 12);
      ctx.fillStyle = "rgba(220, 38, 38, 0.10)";
      ctx.fill();
      ctx.strokeStyle = primaryColor;
      ctx.lineWidth = 4;
      ctx.stroke();

      drawRoundedRectPath(ctx, -bw * 0.5 + 6, -bh * 0.5 + 6, bw - 12, bh - 12, 8);
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 1.6;
      ctx.stroke();

      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, 0, 0, Math.max(32, bw - 24));
      ctx.restore();
    } else if (id === "depth_occluded_p2_text") {
      // T13: Giant P2 editorial headline with hard vector extrusion (0 blur)
      const p2Size = Math.round(finiteClamp(cfg.font_size ?? cfg.fontSize ?? fontSize * 1.15, 28, 240, 112));
      ctx.font = `900 ${p2Size}px ${fontFamily}`;
      const off = Math.max(3, Math.round(p2Size * 0.045));
      ctx.fillStyle = accentColor;
      ctx.fillText(cleanText, cx + off, cy + off, maxW);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = Math.max(2, Math.round(p2Size * 0.04));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);
      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);
      extraMeta.fontSize = p2Size;
    } else if (id === "tabular_rolling_counter") {
      // T14: Deterministic ease-out rolling numeric counter (Persian & Latin digits)
      const evaluated = evaluateRollingCounter(cleanText, progress, cfg);
      renderedText = evaluated.text;
      setDirectionSafe(ctx, evaluated.persianDigits || isRtl);

      drawRoundedRectPath(ctx, r.x + padX * 0.5, r.y + 4, r.width - padX, r.height - 8, 14);
      ctx.fillStyle = "rgba(15, 23, 42, 0.68)";
      ctx.fill();
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = primaryColor;
      if (renderedText) {
        ctx.fillText(renderedText, cx, cy, maxW);
      }
      extraMeta.numericValue = evaluated.numericValue;
      extraMeta.persianDigits = evaluated.persianDigits;
    } else if (id === "comic_onomatopoeia_burst") {
      // T15: Spiky comic starburst polygon behind tilted comic impact word
      const spikes = 16;
      const rxOuter = Math.min(r.width * 0.48, fontSize * 3.4);
      const ryOuter = Math.min(r.height * 0.68, fontSize * 1.65);
      const popScale = 0.65 + easeOut * 0.35 + Math.sin(progress * Math.PI) * 0.08;

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(-0.16);
      ctx.scale(popScale, popScale);

      ctx.beginPath();
      for (let i = 0; i < spikes * 2; i += 1) {
        const ang = (i / (spikes * 2)) * Math.PI * 2;
        const isOuter = i % 2 === 0;
        const jitter = 0.86 + splitMix32Unit(seed * 191 + i * 17) * 0.28;
        const radX = (isOuter ? rxOuter : rxOuter * 0.62) * jitter;
        const radY = (isOuter ? ryOuter : ryOuter * 0.58) * jitter;
        const px = Math.cos(ang) * radX;
        const py = Math.sin(ang) * radY;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fillStyle = accentColor;
      ctx.fill();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 4;
      ctx.stroke();

      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = Math.max(5, Math.round(fontSize * 0.18));
      strokeTextSafe(ctx, cleanText, 0, 0, maxW);
      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, 0, 0, maxW);
      ctx.restore();
    } else {
      // T16: neon_tube_2pass — 2-pass wide colored outer stroke + crisp bright white inner stroke (0 blur)
      const hum = 0.92 + 0.08 * Math.sin((timeMs / 1000) * Math.PI * 2 * 1.1);
      ctx.save();
      ctx.globalAlpha = baseAlpha * 0.34 * hum;
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = Math.max(8, Math.round(fontSize * 0.24));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);

      ctx.globalAlpha = baseAlpha * 0.86 * hum;
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = Math.max(4, Math.round(fontSize * 0.11));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);

      ctx.globalAlpha = baseAlpha;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.max(1.6, Math.round(fontSize * 0.04));
      strokeTextSafe(ctx, cleanText, cx, cy, maxW);
      ctx.fillStyle = primaryColor;
      ctx.fillText(cleanText, cx, cy, maxW);
      ctx.restore();
    }
  } finally {
    ctx.restore();
  }

  return {
    rendered: true,
    fxId: spec.id,
    code: spec.code,
    text: renderedText,
    progress,
    ...extraMeta,
  };
}
