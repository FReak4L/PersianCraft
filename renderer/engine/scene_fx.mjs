/**
 * 12-Preset Cinema & Comic Scene FX Engine (`scene_fx.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 5 + v4.2 §§17-18 + v4.3 §21:
 *   - 12 deterministic full-frame post/atmosphere effects (`F01`–`F12`):
 *     F01 `anamorphic_lens_flare`, F02 `film_burn_light_leak`, F03 `noir_gobo_shadows`,
 *     F04 `audio_vignette_pulse`, F05 `crt_scanlines_halftone` (WeakMap LRU cached),
 *     F06 `ink_splatter_drybrush`, F07 `dual_plane_bokeh` (P1 small slow vs P4 large fast),
 *     F08 `heat_haze_shimmer` (wavy vector refraction bands, zero pixel readbacks),
 *     F09 `lightning_flash_wcag` (strict >= 1500ms interval, <= 0.67 Hz WCAG 2.2 AA safe),
 *     F10 `autumn_leaves_starburst`, F11 `duotone_color_pop`, F12 `comic_speedline_frame`
 *   - Enforces `MAX_SCENE_FX_ACTIVE = 2` active effects per frame
 *   - Context-isolated `WeakMap` + bounded LRU (`<= 24`) pattern cache + `invalidateSceneFxCache()`
 *   - Strictly 0 CPU shadow blur, 0 backdrop blur filter, 0 DOM HTML writes, 100% Seek Parity
 */

import { splitMix32Unit } from "./behavior_fsm.mjs";
import {
  finiteClamp,
  firstNonEmptyString,
  safePlainObject,
  safeString,
  sanitizeCssColor,
} from "./safe_props.mjs";

export const SUPPORTED_SCENE_FX = Object.freeze([
  "anamorphic_lens_flare",
  "film_burn_light_leak",
  "noir_gobo_shadows",
  "audio_vignette_pulse",
  "crt_scanlines_halftone",
  "ink_splatter_drybrush",
  "dual_plane_bokeh",
  "heat_haze_shimmer",
  "lightning_flash_wcag",
  "autumn_leaves_starburst",
  "duotone_color_pop",
  "comic_speedline_frame",
]);

export const MAX_SCENE_FX_ACTIVE = 2;
export const LIGHTNING_MIN_INTERVAL_MS = 1500;
export const MAX_SCENE_FX_CACHE_ENTRIES = 24;
// Hard cap on how many `fxList` items `renderSceneFx` will inspect per frame (scan DoS guard).
export const MAX_SCENE_FX_SCAN_ITEMS = 64;
// F12 stepped cadence: >= 334ms per state change keeps the frame at <= 3 Hz (WCAG 2.3.1).
export const SPEEDLINE_FRAME_STEP_MS = 334;
// Upper bound on tile canvases tracked for explicit release across all contexts.
const MAX_TRACKED_TILES = MAX_SCENE_FX_CACHE_ENTRIES * 4;

const LIGHTNING_FLASH_DURATION_MS = 140;

export const SCENE_FX_SPECS = Object.freeze({
  anamorphic_lens_flare: Object.freeze({
    id: "anamorphic_lens_flare",
    code: "F01",
    cpuCostMs: 0.24,
    cognitiveWeight: 0.3,
    usesBlur: false,
    maxFlashHz: 0.35,
    wcagSafe: true,
    defaultColor: "#38bdf8",
    defaultAccent: "#e0f2fe",
  }),
  film_burn_light_leak: Object.freeze({
    id: "film_burn_light_leak",
    code: "F02",
    cpuCostMs: 0.22,
    cognitiveWeight: 0.25,
    usesBlur: false,
    maxFlashHz: 0.4,
    wcagSafe: true,
    defaultColor: "#f97316",
    defaultAccent: "#fef08a",
  }),
  noir_gobo_shadows: Object.freeze({
    id: "noir_gobo_shadows",
    code: "F03",
    cpuCostMs: 0.18,
    cognitiveWeight: 0.25,
    usesBlur: false,
    maxFlashHz: 0.15,
    wcagSafe: true,
    defaultColor: "#020617",
    defaultAccent: "#1e293b",
  }),
  audio_vignette_pulse: Object.freeze({
    id: "audio_vignette_pulse",
    code: "F04",
    cpuCostMs: 0.2,
    cognitiveWeight: 0.2,
    usesBlur: false,
    maxFlashHz: 0.9,
    wcagSafe: true,
    defaultColor: "#020617",
    defaultAccent: "#38bdf8",
  }),
  crt_scanlines_halftone: Object.freeze({
    id: "crt_scanlines_halftone",
    code: "F05",
    cpuCostMs: 0.16,
    cognitiveWeight: 0.2,
    usesBlur: false,
    maxFlashHz: 0.0,
    wcagSafe: true,
    defaultColor: "#0f172a",
    defaultAccent: "#38bdf8",
  }),
  ink_splatter_drybrush: Object.freeze({
    id: "ink_splatter_drybrush",
    code: "F06",
    cpuCostMs: 0.28,
    cognitiveWeight: 0.35,
    usesBlur: false,
    maxFlashHz: 0.0,
    wcagSafe: true,
    defaultColor: "#0f172a",
    defaultAccent: "#f43f5e",
  }),
  dual_plane_bokeh: Object.freeze({
    id: "dual_plane_bokeh",
    code: "F07",
    cpuCostMs: 0.32,
    cognitiveWeight: 0.3,
    usesBlur: false,
    maxFlashHz: 0.25,
    wcagSafe: true,
    defaultColor: "#fde68a",
    defaultAccent: "#38bdf8",
  }),
  heat_haze_shimmer: Object.freeze({
    id: "heat_haze_shimmer",
    code: "F08",
    cpuCostMs: 0.28,
    cognitiveWeight: 0.25,
    usesBlur: false,
    maxFlashHz: 0.6,
    wcagSafe: true,
    defaultColor: "#fffbeb",
    defaultAccent: "#fb923c",
  }),
  lightning_flash_wcag: Object.freeze({
    id: "lightning_flash_wcag",
    code: "F09",
    cpuCostMs: 0.3,
    cognitiveWeight: 0.45,
    usesBlur: false,
    maxFlashHz: 0.61,
    wcagSafe: true,
    defaultColor: "#e0f2fe",
    defaultAccent: "#38bdf8",
  }),
  autumn_leaves_starburst: Object.freeze({
    id: "autumn_leaves_starburst",
    code: "F10",
    cpuCostMs: 0.34,
    cognitiveWeight: 0.35,
    usesBlur: false,
    maxFlashHz: 0.2,
    wcagSafe: true,
    defaultColor: "#f59e0b",
    defaultAccent: "#dc2626",
  }),
  duotone_color_pop: Object.freeze({
    id: "duotone_color_pop",
    code: "F11",
    cpuCostMs: 0.16,
    cognitiveWeight: 0.25,
    usesBlur: false,
    maxFlashHz: 0.0,
    wcagSafe: true,
    defaultColor: "#1e1b4b",
    defaultAccent: "#f43f5e",
  }),
  comic_speedline_frame: Object.freeze({
    id: "comic_speedline_frame",
    code: "F12",
    cpuCostMs: 0.3,
    cognitiveWeight: 0.4,
    usesBlur: false,
    maxFlashHz: 2.994,
    wcagSafe: true,
    defaultColor: "#f8fafc",
    defaultAccent: "#0f172a",
  }),
});

const CODE_TO_SCENE_FX = Object.freeze(
  Object.fromEntries(Object.values(SCENE_FX_SPECS).map((spec) => [spec.code.toLowerCase(), spec.id])),
);

/** @type {WeakMap<object, { epoch: number, map: Map<string, { pattern: CanvasPattern, tile: object }> }>} */
let _sceneFxPatternCacheByCtx = new WeakMap();
/** @type {Set<object>} Tile canvases still holding a backing store (zeroed on evict/invalidate). */
const _sceneFxTrackedTiles = new Set();
let _sceneFxCacheEpoch = 0;
let _sceneFxCacheHits = 0;
let _sceneFxCacheMisses = 0;
let _sceneFxLastCtxEntries = 0;

function releaseTile(tile) {
  if (!tile || typeof tile !== "object") {
    return;
  }
  _sceneFxTrackedTiles.delete(tile);
  try {
    tile.width = 0;
    tile.height = 0;
  } catch {
    // Ignore read-only mock canvas dims
  }
}

function trackTile(tile) {
  _sceneFxTrackedTiles.add(tile);
  while (_sceneFxTrackedTiles.size > MAX_TRACKED_TILES) {
    const oldest = _sceneFxTrackedTiles.values().next().value;
    releaseTile(oldest);
  }
}

/**
 * Invalidate all context-scoped Scene FX cached patterns without leaking across contexts.
 * Drops every per-context bucket (fresh `WeakMap`) and zeroes all tracked tile canvases.
 */
export function invalidateSceneFxCache() {
  for (const tile of Array.from(_sceneFxTrackedTiles)) {
    releaseTile(tile);
  }
  _sceneFxTrackedTiles.clear();
  _sceneFxPatternCacheByCtx = new WeakMap();
  _sceneFxCacheEpoch += 1;
  _sceneFxCacheHits = 0;
  _sceneFxCacheMisses = 0;
  _sceneFxLastCtxEntries = 0;
}

/**
 * Inspect bounded WeakMap Scene FX cache metrics for tests and telemetry.
 *
 * @param {object | null} [ctx=null]
 */
export function getSceneFxCacheStats(ctx = null) {
  let entries = _sceneFxLastCtxEntries;
  if (ctx && typeof ctx === "object") {
    const bucket = _sceneFxPatternCacheByCtx.get(ctx);
    entries = bucket && bucket.epoch === _sceneFxCacheEpoch ? bucket.map.size : 0;
  }
  return {
    entries,
    maxEntries: MAX_SCENE_FX_CACHE_ENTRIES,
    trackedTiles: _sceneFxTrackedTiles.size,
    hits: _sceneFxCacheHits,
    misses: _sceneFxCacheMisses,
    epoch: _sceneFxCacheEpoch,
  };
}

/**
 * Resolve one of the 12 Scene FX specs by canonical ID or `F01`–`F12` code (`null` if unknown).
 *
 * @param {unknown} fxId
 */
export function resolveSceneFxSpec(fxId) {
  const key = safeString(fxId, "").toLowerCase();
  if (!key || key === "none") {
    return null;
  }
  if (Object.hasOwn(SCENE_FX_SPECS, key)) {
    return SCENE_FX_SPECS[key];
  }
  if (Object.hasOwn(CODE_TO_SCENE_FX, key)) {
    return SCENE_FX_SPECS[CODE_TO_SCENE_FX[key]];
  }
  return null;
}

function safeAlpha(ctx) {
  const a = Number(ctx.globalAlpha);
  return Number.isFinite(a) ? finiteClamp(a, 0, 1, 1) : 1;
}

function createOffscreenTile(size) {
  if (typeof OffscreenCanvas === "function") {
    try {
      return new OffscreenCanvas(size, size);
    } catch {
      // Fallback to DOM canvas below
    }
  }
  if (typeof document !== "undefined" && typeof document.createElement === "function") {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    return c;
  }
  return null;
}

function getCachedScanlineHalftonePattern(ctx, color, accentColor, spacing) {
  if (!ctx || typeof ctx !== "object" || typeof ctx.createPattern !== "function") {
    return null;
  }
  const tileSize = Math.max(8, Math.min(32, Math.round(spacing * 2)));
  const cacheKey = `crt|${tileSize}|${color}|${accentColor}`;
  let bucket = _sceneFxPatternCacheByCtx.get(ctx);
  if (!bucket || bucket.epoch !== _sceneFxCacheEpoch) {
    bucket = { epoch: _sceneFxCacheEpoch, map: new Map() };
    _sceneFxPatternCacheByCtx.set(ctx, bucket);
  }
  const ctxMap = bucket.map;
  if (ctxMap.has(cacheKey)) {
    const hit = ctxMap.get(cacheKey);
    ctxMap.delete(cacheKey);
    ctxMap.set(cacheKey, hit);
    _sceneFxCacheHits += 1;
    _sceneFxLastCtxEntries = ctxMap.size;
    return hit.pattern;
  }

  const tile = createOffscreenTile(tileSize);
  if (!tile || typeof tile.getContext !== "function") {
    return null;
  }
  const tctx = tile.getContext("2d");
  if (!tctx) {
    return null;
  }

  // Draw crisp CRT scanlines + staggered halftone dots onto the tiny tile
  const half = tileSize * 0.5;
  tctx.fillStyle = color;
  if (typeof tctx.fillRect === "function") {
    tctx.fillRect(0, 0, tileSize, Math.max(1, Math.round(tileSize * 0.14)));
    tctx.fillRect(0, half, tileSize, Math.max(1, Math.round(tileSize * 0.14)));
  }
  if (typeof tctx.arc === "function") {
    tctx.fillStyle = accentColor;
    tctx.beginPath();
    tctx.arc(tileSize * 0.25, tileSize * 0.25, Math.max(1, tileSize * 0.08), 0, Math.PI * 2);
    tctx.arc(tileSize * 0.75, tileSize * 0.75, Math.max(1, tileSize * 0.08), 0, Math.PI * 2);
    tctx.fill();
  }

  const pat = ctx.createPattern(tile, "repeat");
  if (!pat) {
    releaseTile(tile);
    return null;
  }
  _sceneFxCacheMisses += 1;
  if (ctxMap.size >= MAX_SCENE_FX_CACHE_ENTRIES) {
    const oldest = ctxMap.keys().next().value;
    if (oldest !== undefined) {
      const evicted = ctxMap.get(oldest);
      ctxMap.delete(oldest);
      releaseTile(evicted?.tile);
    }
  }
  ctxMap.set(cacheKey, { pattern: pat, tile });
  trackTile(tile);
  _sceneFxLastCtxEntries = ctxMap.size;
  return pat;
}

/**
 * Evaluate stateless WCAG 2.2 AA lightning flash state (`F09`).
 * Mathematically guarantees BOTH onset-to-onset AND end-to-start intervals are strictly
 * `>= LIGHTNING_MIN_INTERVAL_MS` (`1500ms`, `<= 0.67 Hz`) across ALL seeds and intervals!
 *
 * @param {number} timeMs
 * @param {number} [seed=42]
 * @param {Record<string, unknown>} [cfg={}]
 */
export function evaluateLightningFlashState(timeMs, seed = 42, cfg = {}) {
  const tMs = Math.max(0, finiteClamp(timeMs, 0, 86_400_000, 0));
  const safeSeed = Math.round(finiteClamp(seed, -1e9, 1e9, 42));
  const c = safePlainObject(cfg);

  const minSlotMs = LIGHTNING_MIN_INTERVAL_MS + LIGHTNING_FLASH_DURATION_MS;
  const requestedSlot = finiteClamp(
    c.interval_ms ?? c.intervalMs ?? 2200,
    minSlotMs,
    15_000,
    2200,
  );
  const slotMs = Math.max(minSlotMs, requestedSlot);
  const jitterSpan = Math.min(360, Math.max(0, slotMs - minSlotMs));
  const slotIndex = Math.floor(tMs / slotMs);
  const onsetJitter = splitMix32Unit(safeSeed * 977 + slotIndex * 131 + 7) * jitterSpan;
  const onsetMs = slotIndex * slotMs + 200 + onsetJitter;
  const localMs = tMs - onsetMs;
  const active = localMs >= 0 && localMs <= LIGHTNING_FLASH_DURATION_MS;
  const envelope = active
    ? Math.sin((localMs / LIGHTNING_FLASH_DURATION_MS) * Math.PI)
    : 0;

  return {
    active,
    envelope: Number(envelope.toFixed(4)),
    slotIndex,
    slotMs,
    onsetMs: Number(onsetMs.toFixed(2)),
    minIntervalMs: LIGHTNING_MIN_INTERVAL_MS,
    maxFlashHz: Number((1000 / Math.max(LIGHTNING_MIN_INTERVAL_MS, slotMs - jitterSpan)).toFixed(3)),
    boltSeed: safeSeed * 977 + slotIndex * 131 + 53,
    wcagFlashSafe: true,
  };
}

function renderSingleSceneFx(ctx, spec, cfg, dims) {
  const w = dims.width;
  const h = dims.height;
  const minDim = Math.min(w, h);
  const maxDim = Math.max(w, h);
  const tMs = dims.timeMs;
  const tSec = tMs / 1000;
  const seed = dims.seed;
  const intensity = finiteClamp(cfg.intensity ?? dims.intensity ?? 1.0, 0, 2.0, 1.0);
  const color = sanitizeCssColor(cfg.color, spec.defaultColor);
  const accent = sanitizeCssColor(cfg.accent_color ?? cfg.accentColor, spec.defaultAccent);
  const baseAlpha = safeAlpha(ctx) * dims.opacity;
  const id = spec.id;
  const hasArc = typeof ctx.arc === "function";
  const hasFillRect = typeof ctx.fillRect === "function";
  const hasLinearGrad = typeof ctx.createLinearGradient === "function";
  const hasRadialGrad = typeof ctx.createRadialGradient === "function";

  /** @type {Record<string, unknown>} */
  const meta = { id, code: spec.code, usesBlur: false };

  ctx.save();
  try {
    if (id === "anamorphic_lens_flare") {
      // F01: Horizontal cinema streak + optical ghost rings
      const flareY = h * (0.28 + Math.sin(tSec * 0.55) * 0.04);
      const flareX = w * (0.5 + Math.cos(tSec * 0.45) * 0.16);
      const bandH = Math.max(8, h * 0.024);

      if (hasLinearGrad && hasFillRect) {
        const g = ctx.createLinearGradient(0, flareY, w, flareY);
        g.addColorStop(0, "rgba(56, 189, 248, 0)");
        g.addColorStop(0.35, color);
        g.addColorStop(0.5, accent);
        g.addColorStop(0.65, color);
        g.addColorStop(1, "rgba(56, 189, 248, 0)");
        ctx.globalAlpha = baseAlpha * Math.min(0.45, 0.34 * intensity);
        ctx.fillStyle = g;
        ctx.fillRect(0, flareY - bandH * 0.5, w, bandH);
      } else if (hasFillRect) {
        ctx.globalAlpha = baseAlpha * Math.min(0.35, 0.25 * intensity);
        ctx.fillStyle = color;
        ctx.fillRect(0, flareY - bandH * 0.35, w, bandH * 0.7);
      }

      // Crisp inner filament streak
      if (hasFillRect) {
        ctx.globalAlpha = baseAlpha * Math.min(0.7, 0.52 * intensity);
        ctx.fillStyle = accent;
        ctx.fillRect(w * 0.08, flareY - 1.5, w * 0.84, 3);
      }

      // Optical lens ghosts along center axis
      if (hasArc) {
        const cx = w * 0.5;
        const cy = h * 0.5;
        for (const mult of [-0.65, 0.4, 1.2]) {
          const gx = cx + (flareX - cx) * mult;
          const gy = cy + (flareY - cy) * mult;
          const r = minDim * (0.025 + Math.abs(mult) * 0.028);
          ctx.globalAlpha = baseAlpha * 0.14 * intensity;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(gx, gy, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    } else if (id === "film_burn_light_leak") {
      // F02: Warm vintage 35mm edge light leak
      const drift = 0.5 + 0.5 * Math.sin(tSec * 1.1 + splitMix32Unit(seed * 41) * 6.28);
      const leakX = w * (0.85 + Math.sin(tSec * 0.6) * 0.1);
      const leakY = h * (0.18 + Math.cos(tSec * 0.45) * 0.12);
      const radius = maxDim * (0.48 + drift * 0.14);

      if (hasRadialGrad && hasFillRect) {
        const g = ctx.createRadialGradient(leakX, leakY, radius * 0.04, leakX, leakY, radius);
        g.addColorStop(0, accent);
        g.addColorStop(0.45, color);
        g.addColorStop(1, "rgba(249, 115, 22, 0)");
        ctx.globalAlpha = baseAlpha * Math.min(0.42, (0.22 + drift * 0.16) * intensity);
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, w, h);
      } else if (hasArc) {
        ctx.globalAlpha = baseAlpha * Math.min(0.32, 0.24 * intensity);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(leakX, leakY, radius * 0.55, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (id === "noir_gobo_shadows") {
      // F03: Angled Venetian blind / window-slat noir gobo bars
      const slatCount = 7;
      const sway = Math.sin(tSec * 0.4) * 14;
      ctx.globalAlpha = baseAlpha * Math.min(0.48, 0.34 * intensity);
      ctx.fillStyle = color;
      ctx.translate(w * 0.5, h * 0.5);
      ctx.rotate(-0.36);
      const span = maxDim * 1.5;
      const step = span / slatCount;
      const barH = step * 0.44;
      for (let i = 0; i < slatCount; i += 1) {
        const yPos = -span * 0.5 + i * step + sway;
        if (hasFillRect) {
          ctx.fillRect(-span * 0.5, yPos, span, barH);
        }
      }
    } else if (id === "audio_vignette_pulse") {
      // F04: Edge cinema vignette subtly pulsing with audioEnergy (capped <= 0.9 Hz)
      const energy =
        cfg.audioEnergy !== undefined || dims.audioEnergy !== undefined
          ? finiteClamp(cfg.audioEnergy ?? dims.audioEnergy, 0, 1, 0.5)
          : 0.5 + 0.5 * Math.sin(tSec * Math.PI * 1.5);
      const outerAlpha = Math.min(0.68, (0.34 + energy * 0.22) * intensity);

      if (hasRadialGrad && hasFillRect) {
        const cx = w * 0.5;
        const cy = h * 0.5;
        const innerR = minDim * (0.42 - energy * 0.05);
        const outerR = Math.hypot(cx, cy);
        const g = ctx.createRadialGradient(cx, cy, Math.max(10, innerR), cx, cy, outerR);
        g.addColorStop(0, "rgba(2, 6, 23, 0)");
        g.addColorStop(0.7, "rgba(2, 6, 23, 0.24)");
        g.addColorStop(1, color);
        ctx.globalAlpha = baseAlpha * outerAlpha;
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, w, h);
      } else if (hasFillRect) {
        ctx.globalAlpha = baseAlpha * outerAlpha * 0.5;
        ctx.fillStyle = color;
        const edge = Math.round(minDim * 0.08);
        ctx.fillRect(0, 0, w, edge);
        ctx.fillRect(0, h - edge, w, edge);
      }
      meta.audioEnergy = Number(energy.toFixed(3));
    } else if (id === "crt_scanlines_halftone") {
      // F05: WeakMap-cached CRT scanlines + halftone pattern with crisp vector fallback
      const spacing = Math.round(finiteClamp(cfg.spacing ?? 8, 4, 16, 8));
      const pat = getCachedScanlineHalftonePattern(ctx, color, accent, spacing);
      ctx.globalAlpha = baseAlpha * Math.min(0.32, 0.2 * intensity);
      if (pat && hasFillRect) {
        ctx.fillStyle = pat;
        ctx.fillRect(0, 0, w, h);
        meta.usedCachedPattern = true;
      } else if (hasFillRect) {
        ctx.fillStyle = color;
        const step = Math.max(spacing, Math.ceil(h / 160));
        for (let y = 0; y < h; y += step) {
          ctx.fillRect(0, y, w, 1.5);
        }
        meta.usedCachedPattern = false;
      }
    } else if (id === "ink_splatter_drybrush") {
      // F06: Perimeter comic ink splatters & drybrush accents keeping center clean
      const drops = 22;
      ctx.fillStyle = color;
      for (let i = 0; i < drops; i += 1) {
        const h0 = splitMix32Unit(seed * 613 + i * 29);
        const h1 = splitMix32Unit(seed * 613 + i * 29 + 1);
        const h2 = splitMix32Unit(seed * 613 + i * 29 + 2);
        const h3 = splitMix32Unit(seed * 613 + i * 29 + 3);
        const side = i % 4;
        let px;
        let py;
        if (side === 0) {
          px = h0 * w;
          py = h1 * h * 0.14;
        } else if (side === 1) {
          px = h0 * w;
          py = h - h1 * h * 0.14;
        } else if (side === 2) {
          px = h0 * w * 0.14;
          py = h1 * h;
        } else {
          px = w - h0 * w * 0.14;
          py = h1 * h;
        }
        const r = 3 + h2 * 14;
        ctx.globalAlpha = baseAlpha * Math.min(0.75, (0.35 + h3 * 0.35) * intensity);
        ctx.fillStyle = h3 > 0.72 ? accent : color;
        if (hasArc) {
          ctx.beginPath();
          ctx.arc(px, py, r, 0, Math.PI * 2);
          ctx.fill();
        } else if (hasFillRect) {
          ctx.fillRect(px - r, py - r, r * 2, r * 2);
        }
      }
    } else if (id === "dual_plane_bokeh") {
      // F07: Dual depth planes — P1 small slow circles vs P4 large fast circles (0 blur)
      const p1Count = 14;
      const p4Count = 7;
      let p1RadiusSum = 0;
      let p4RadiusSum = 0;
      let p1SpeedSum = 0;
      let p4SpeedSum = 0;

      // P1 background bokeh: small, slow
      for (let i = 0; i < p1Count; i += 1) {
        const h0 = splitMix32Unit(seed * 701 + i * 31);
        const h1 = splitMix32Unit(seed * 701 + i * 31 + 1);
        const h2 = splitMix32Unit(seed * 701 + i * 31 + 2);
        const h3 = splitMix32Unit(seed * 701 + i * 31 + 3);
        const r = minDim * (0.014 + h2 * 0.014);
        const speed = 12 + h3 * 12;
        const pad = r * 2;
        const spanW = w + pad * 2;
        const spanH = h + pad * 2;
        const px = (((h0 * spanW + speed * tSec) % spanW) + spanW) % spanW - pad;
        const py = (((h1 * spanH - speed * 0.35 * tSec) % spanH) + spanH) % spanH - pad;
        p1RadiusSum += r;
        p1SpeedSum += speed;

        if (hasArc) {
          ctx.globalAlpha = baseAlpha * Math.min(0.28, (0.12 + h2 * 0.1) * intensity);
          ctx.fillStyle = h3 > 0.5 ? color : accent;
          ctx.beginPath();
          ctx.arc(px, py, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      // P4 foreground bokeh: large, fast
      for (let i = 0; i < p4Count; i += 1) {
        const h0 = splitMix32Unit(seed * 809 + i * 43);
        const h1 = splitMix32Unit(seed * 809 + i * 43 + 1);
        const h2 = splitMix32Unit(seed * 809 + i * 43 + 2);
        const h3 = splitMix32Unit(seed * 809 + i * 43 + 3);
        const r = minDim * (0.056 + h2 * 0.048);
        const speed = 58 + h3 * 42;
        const pad = r * 2;
        const spanW = w + pad * 2;
        const spanH = h + pad * 2;
        const px = (((h0 * spanW + speed * tSec) % spanW) + spanW) % spanW - pad;
        const py = (((h1 * spanH - speed * 0.45 * tSec) % spanH) + spanH) % spanH - pad;
        p4RadiusSum += r;
        p4SpeedSum += speed;

        if (hasArc) {
          ctx.globalAlpha = baseAlpha * Math.min(0.22, (0.08 + h2 * 0.08) * intensity);
          ctx.fillStyle = h3 > 0.4 ? accent : color;
          ctx.beginPath();
          ctx.arc(px, py, r, 0, Math.PI * 2);
          ctx.fill();
          ctx.globalAlpha = baseAlpha * Math.min(0.32, 0.16 * intensity);
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      }

      meta.p1Count = p1Count;
      meta.p4Count = p4Count;
      meta.p1AvgRadius = Number((p1RadiusSum / p1Count).toFixed(2));
      meta.p4AvgRadius = Number((p4RadiusSum / p4Count).toFixed(2));
      meta.p1AvgSpeed = Number((p1SpeedSum / p1Count).toFixed(2));
      meta.p4AvgSpeed = Number((p4SpeedSum / p4Count).toFixed(2));
    } else if (id === "heat_haze_shimmer") {
      // F08: Deterministic subtle wavy translucent horizontal refraction bands (zero pixel readbacks)
      const bandCount = 12;
      const segs = 16;
      ctx.lineCap = "round";
      for (let b = 0; b < bandCount; b += 1) {
        const h0 = splitMix32Unit(seed * 521 + b * 23);
        const h1 = splitMix32Unit(seed * 521 + b * 23 + 1);
        const rise = ((b / bandCount + tSec * (0.08 + h0 * 0.05)) % 1 + 1) % 1;
        const baseY = h * (1 - rise);
        const amp = 4 + h1 * 7;
        const freq = 2.4 + h0 * 2.2;
        const phase = tSec * 3.2 + h1 * 6.2831853;
        const fade = Math.sin(rise * Math.PI);

        ctx.globalAlpha = baseAlpha * Math.min(0.24, fade * 0.14 * intensity);
        ctx.strokeStyle = b % 2 === 0 ? color : accent;
        ctx.lineWidth = 4 + h0 * 6;
        ctx.beginPath();
        for (let s = 0; s <= segs; s += 1) {
          const frac = s / segs;
          const px = frac * w;
          const py = baseY + Math.sin(frac * Math.PI * freq + phase) * amp;
          if (s === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
    } else if (id === "lightning_flash_wcag") {
      // F09: Jagged lightning bolt + soft flash strictly gated at >= 1500ms interval
      const state = evaluateLightningFlashState(tMs, seed, cfg);
      meta.lightningActive = state.active;
      meta.lightningEnvelope = state.envelope;
      meta.lightningOnsetMs = state.onsetMs;
      meta.minIntervalMs = LIGHTNING_MIN_INTERVAL_MS;

      if (state.active) {
        const env = state.envelope;
        if (hasFillRect) {
          ctx.globalAlpha = baseAlpha * Math.min(0.32, env * 0.26 * intensity);
          ctx.fillStyle = color;
          ctx.fillRect(0, 0, w, h);
        }

        // Deterministic jagged bolt from top edge downward
        const startX = w * (0.18 + splitMix32Unit(state.boltSeed) * 0.64);
        const segments = 10;
        const pts = [{ x: startX, y: 0 }];
        let curX = startX;
        let curY = 0;
        const segH = (h * 0.68) / segments;
        for (let s = 1; s <= segments; s += 1) {
          const jitter = (splitMix32Unit(state.boltSeed + s * 17) - 0.5) * w * 0.12;
          curX = finiteClamp(curX + jitter, w * 0.05, w * 0.95, startX);
          curY = s * segH;
          pts.push({ x: curX, y: curY });
        }

        // Outer electric cyan stroke (0 blur)
        ctx.lineJoin = "miter";
        ctx.lineCap = "round";
        ctx.globalAlpha = baseAlpha * Math.min(0.9, env * 0.85 * intensity);
        ctx.strokeStyle = accent;
        ctx.lineWidth = Math.max(5, minDim * 0.011);
        ctx.beginPath();
        for (let i = 0; i < pts.length; i += 1) {
          if (i === 0) ctx.moveTo(pts[i].x, pts[i].y);
          else ctx.lineTo(pts[i].x, pts[i].y);
        }
        ctx.stroke();

        // Crisp white hot core
        ctx.globalAlpha = baseAlpha * Math.min(1, env * 0.96);
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = Math.max(2, minDim * 0.004);
        ctx.stroke();

        // Secondary fork branch from mid-bolt
        const forkBase = pts[Math.floor(segments * 0.45)];
        const forkDir = splitMix32Unit(state.boltSeed + 201) > 0.5 ? 1 : -1;
        ctx.globalAlpha = baseAlpha * Math.min(0.8, env * 0.68);
        ctx.strokeStyle = accent;
        ctx.lineWidth = Math.max(2.2, minDim * 0.0045);
        ctx.beginPath();
        ctx.moveTo(forkBase.x, forkBase.y);
        ctx.lineTo(forkBase.x + forkDir * w * 0.07, forkBase.y + segH * 1.1);
        ctx.lineTo(forkBase.x + forkDir * w * 0.13, forkBase.y + segH * 2.1);
        ctx.stroke();
      }
    } else if (id === "autumn_leaves_starburst") {
      // F10: Warm corner sunbeams + drifting autumn leaves along perimeter
      const rays = 10;
      const ox = w * 0.92;
      const oy = h * 0.06;
      const rayLen = maxDim * 0.95;
      ctx.fillStyle = color;
      for (let i = 0; i < rays; i += 1) {
        const ang = Math.PI * 0.58 + (i / rays) * Math.PI * 0.44 + Math.sin(tSec * 0.35 + i) * 0.02;
        ctx.globalAlpha = baseAlpha * Math.min(0.16, 0.08 * intensity);
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(ox + Math.cos(ang - 0.025) * rayLen, oy + Math.sin(ang - 0.025) * rayLen);
        ctx.lineTo(ox + Math.cos(ang + 0.025) * rayLen, oy + Math.sin(ang + 0.025) * rayLen);
        ctx.closePath();
        ctx.fill();
      }

      const leafCount = 14;
      for (let i = 0; i < leafCount; i += 1) {
        const h0 = splitMix32Unit(seed * 443 + i * 29);
        const h1 = splitMix32Unit(seed * 443 + i * 29 + 1);
        const h2 = splitMix32Unit(seed * 443 + i * 29 + 2);
        const life = 4.2 + h1 * 2.6;
        const u = (((tSec + h0 * life * 2) % life) + life) % life / life;
        const lx = h0 * w + Math.sin(u * Math.PI * 4 + h2 * 6.28) * 32;
        const ly = -24 + u * (h + 48);
        const lSize = 10 + h2 * 12;
        const rot = u * 5.2 + h1 * 6.28;
        ctx.save();
        ctx.globalAlpha = baseAlpha * Math.min(0.82, Math.sin(u * Math.PI) * 0.72 * intensity);
        ctx.translate(lx, ly);
        ctx.rotate(rot);
        ctx.fillStyle = i % 2 === 0 ? color : accent;
        ctx.beginPath();
        ctx.moveTo(-lSize, 0);
        if (typeof ctx.quadraticCurveTo === "function") {
          ctx.quadraticCurveTo(0, -lSize * 0.7, lSize, 0);
          ctx.quadraticCurveTo(0, lSize * 0.7, -lSize, 0);
        } else {
          ctx.lineTo(0, -lSize * 0.55);
          ctx.lineTo(lSize, 0);
          ctx.lineTo(0, lSize * 0.55);
          ctx.closePath();
        }
        ctx.fill();
        ctx.restore();
      }
    } else if (id === "duotone_color_pop") {
      // F11: Crisp editorial duotone tint wash + accent perimeter trim
      if (hasLinearGrad && hasFillRect) {
        const g = ctx.createLinearGradient(0, 0, w, h);
        g.addColorStop(0, color);
        g.addColorStop(1, accent);
        ctx.globalAlpha = baseAlpha * Math.min(0.24, 0.16 * intensity);
        ctx.fillStyle = g;
        ctx.fillRect(0, 0, w, h);
      } else if (hasFillRect) {
        ctx.globalAlpha = baseAlpha * Math.min(0.2, 0.14 * intensity);
        ctx.fillStyle = color;
        ctx.fillRect(0, 0, w, h);
      }

      if (typeof ctx.strokeRect === "function") {
        ctx.globalAlpha = baseAlpha * Math.min(0.65, 0.45 * intensity);
        ctx.strokeStyle = accent;
        ctx.lineWidth = Math.max(3, Math.round(minDim * 0.006));
        ctx.strokeRect(10, 10, w - 20, h - 20);
      }
    } else {
      // F12: comic_speedline_frame — radial stepped-cadence manga border speedlines
      const cx = w * 0.5;
      const cy = h * 0.5;
      const lineCount = 32;
      const stepBucket = Math.floor(tMs / SPEEDLINE_FRAME_STEP_MS);
      const rInner = minDim * 0.42;
      const rOuter = maxDim * 0.82;
      for (let i = 0; i < lineCount; i += 1) {
        const h0 = splitMix32Unit(seed * 389 + stepBucket * 53 + i * 19);
        const h1 = splitMix32Unit(seed * 389 + stepBucket * 53 + i * 19 + 1);
        const ang = (i / lineCount) * Math.PI * 2 + (h0 - 0.5) * 0.08;
        const inner = rInner * (0.9 + h1 * 0.22);
        const spread = 0.01 + h0 * 0.015;
        ctx.globalAlpha = baseAlpha * Math.min(0.68, (0.28 + h1 * 0.32) * intensity);
        ctx.fillStyle = h1 > 0.78 ? accent : color;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(ang) * inner, cy + Math.sin(ang) * inner);
        ctx.lineTo(cx + Math.cos(ang - spread) * rOuter, cy + Math.sin(ang - spread) * rOuter);
        ctx.lineTo(cx + Math.cos(ang + spread) * rOuter, cy + Math.sin(ang + spread) * rOuter);
        ctx.closePath();
        ctx.fill();
      }
    }
  } finally {
    ctx.restore();
  }

  return meta;
}

/**
 * Render up to `MAX_SCENE_FX_ACTIVE = 2` deterministic Scene FX per frame.
 * Enforces WCAG 2.2 AA flash safety (`LIGHTNING_MIN_INTERVAL_MS = 1500`) and 0 blur.
 *
 * @param {CanvasRenderingContext2D | null | undefined} ctx
 * @param {Array<string | Record<string, unknown>> | string | Record<string, unknown> | null | undefined} fxList
 * @param {{
 *   width?: number,
 *   height?: number,
 *   timeMs?: number,
 *   bundleClockMs?: number,
 *   seed?: number,
 *   intensity?: number,
 *   opacity?: number,
 *   audioEnergy?: number,
 * }} [dims={}]
 */
export function renderSceneFx(ctx, fxList, dims = {}) {
  if (
    !ctx ||
    !fxList ||
    typeof ctx.save !== "function" ||
    typeof ctx.restore !== "function"
  ) {
    return {
      rendered: false,
      activeIds: [],
      skippedCount: 0,
      wcagFlashSafe: true,
      details: [],
    };
  }

  const rawItems = Array.isArray(fxList) ? fxList : [fxList];
  const d = safePlainObject(dims);
  const normDims = {
    width: finiteClamp(d.width ?? 1080, 64, 7680, 1080),
    height: finiteClamp(d.height ?? 1920, 64, 7680, 1920),
    timeMs: Math.max(0, finiteClamp(d.timeMs ?? d.bundleClockMs ?? 0, 0, 86_400_000, 0)),
    seed: Math.round(finiteClamp(d.seed ?? 42, -1e9, 1e9, 42)),
    intensity: finiteClamp(d.intensity ?? 1.0, 0, 2.0, 1.0),
    opacity: finiteClamp(d.opacity ?? 1.0, 0, 1.0, 1.0),
    audioEnergy: d.audioEnergy,
  };

  if (normDims.opacity <= 0.01) {
    return {
      rendered: false,
      activeIds: [],
      skippedCount: 0,
      wcagFlashSafe: true,
      details: [],
    };
  }

  const resolved = [];
  const seen = new Set();
  let skippedCount = 0;
  const scanLimit = Math.min(rawItems.length, MAX_SCENE_FX_SCAN_ITEMS);
  for (let idx = 0; idx < scanLimit; idx += 1) {
    const item = rawItems[idx];
    if (!item) continue;
    const cfg = typeof item === "string" ? { id: item } : safePlainObject(item);
    const spec = resolveSceneFxSpec(
      firstNonEmptyString(cfg.id, cfg.fx, cfg.preset, cfg.type, cfg.code),
    );
    if (!spec || seen.has(spec.id)) continue;
    seen.add(spec.id);
    if (resolved.length >= MAX_SCENE_FX_ACTIVE) {
      // Count distinct overflow effects within the bounded scan window only.
      skippedCount += 1;
      continue;
    }
    resolved.push({ spec, cfg });
  }

  if (resolved.length === 0) {
    return {
      rendered: false,
      activeIds: [],
      skippedCount: 0,
      wcagFlashSafe: true,
      details: [],
    };
  }

  const active = resolved;
  const activeIds = [];
  const details = [];

  for (const entry of active) {
    const meta = renderSingleSceneFx(ctx, entry.spec, entry.cfg, normDims);
    activeIds.push(entry.spec.id);
    details.push(meta);
  }

  return {
    rendered: activeIds.length > 0,
    activeIds,
    skippedCount,
    wcagFlashSafe: true,
    details,
  };
}
