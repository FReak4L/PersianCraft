/**
 * Cached Procedural Studio Textures & Stateless Infinite Scroll (Pure ESM, 0 deps).
 *
 * Replaces expensive per-frame `~900` `arc()` dot loops with bounded LRU `CanvasPattern`
 * tiles (`paper_fiber`, `dot_grid`, `blueprint_grid`, `film_grain`, `halftone_dots`),
 * using deterministic SplitMix32 hashing (fully deterministic).
 */

import { finiteClamp, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const SUPPORTED_TEXTURE_PATTERNS = Object.freeze([
  "paper_fiber",
  "dot_grid",
  "blueprint_grid",
  "film_grain",
  "halftone_dots",
]);

export const MAX_TEXTURE_CACHE_ENTRIES = 16;

/** @type {Map<string, { canvas: unknown, pattern: unknown }>} */
const _textureCache = new Map();

/**
 * Deterministic SplitMix32 hash in `[0, 1)` (pure stateless PRNG).
 * @param {number} seed
 * @returns {number}
 */
export function hash32Unit(seed) {
  let z = (Number(seed) | 0) + 0x9e3779b9;
  z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
  z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
  return ((z ^ (z >>> 16)) >>> 0) / 4294967296;
}

/**
 * Release all cached procedural textures (invoked on `__PERSIANCRAFT_LOAD__`).
 */
export function invalidateTextureCache() {
  for (const entry of _textureCache.values()) {
    try {
      if (entry?.canvas && typeof entry.canvas === "object") {
        entry.canvas.width = 0;
        entry.canvas.height = 0;
      }
    } catch {
      // Ignore read-only mock canvas dims
    }
  }
  _textureCache.clear();
}

/**
 * Inspect bounded texture cache metrics for tests and telemetry.
 */
export function getTextureCacheStats() {
  return {
    entries: _textureCache.size,
    keys: Array.from(_textureCache.keys()),
  };
}

function createTileSurface(width, height) {
  if (typeof OffscreenCanvas === "function") {
    try {
      const c = new OffscreenCanvas(width, height);
      const tctx = c.getContext("2d");
      if (tctx) return { canvas: c, ctx: tctx };
    } catch {
      // Fallback to document canvas
    }
  }
  if (typeof document !== "undefined" && typeof document.createElement === "function") {
    const c = document.createElement("canvas");
    c.width = width;
    c.height = height;
    const tctx = typeof c.getContext === "function" ? c.getContext("2d") : null;
    if (tctx) return { canvas: c, ctx: tctx };
  }
  return null;
}

function drawTextureTile(tctx, kind, size, opts) {
  const color = sanitizeCssColor(opts.color, "rgba(120, 113, 108, 0.26)");
  const seed = Number(opts.seed ?? 42) | 0;

  if (kind === "dot_grid") {
    tctx.fillStyle = color;
    const r = Math.max(1.2, finiteClamp(opts.dotRadius ?? 2, 0.8, 8, 2));
    tctx.beginPath();
    tctx.arc(size * 0.5, size * 0.5, r, 0, Math.PI * 2);
    tctx.fill();
    return;
  }

  if (kind === "blueprint_grid") {
    const sub = size / 4;
    tctx.strokeStyle = sanitizeCssColor(opts.minorColor, "rgba(56, 189, 248, 0.08)");
    tctx.lineWidth = 1;
    tctx.beginPath();
    for (let i = 1; i < 4; i += 1) {
      const pos = Math.round(i * sub) + 0.5;
      tctx.moveTo(pos, 0);
      tctx.lineTo(pos, size);
      tctx.moveTo(0, pos);
      tctx.lineTo(size, pos);
    }
    tctx.stroke();

    tctx.strokeStyle = sanitizeCssColor(opts.color, "rgba(56, 189, 248, 0.22)");
    tctx.lineWidth = 1.2;
    tctx.beginPath();
    tctx.moveTo(0.5, 0);
    tctx.lineTo(0.5, size);
    tctx.moveTo(0, 0.5);
    tctx.lineTo(size, 0.5);
    tctx.stroke();
    return;
  }

  if (kind === "paper_fiber") {
    tctx.strokeStyle = sanitizeCssColor(opts.color, "rgba(120, 113, 108, 0.09)");
    tctx.lineWidth = 1;
    for (let i = 0; i < 42; i += 1) {
      const x = hash32Unit(seed + i * 13) * size;
      const y = hash32Unit(seed + i * 29 + 7) * size;
      const ang = hash32Unit(seed + i * 47 + 19) * Math.PI * 2;
      const len = 4 + hash32Unit(seed + i * 61 + 31) * 10;
      tctx.beginPath();
      tctx.moveTo(x, y);
      tctx.lineTo(x + Math.cos(ang) * len, y + Math.sin(ang) * len);
      tctx.stroke();
    }
    tctx.fillStyle = sanitizeCssColor(opts.speckColor, "rgba(120, 113, 108, 0.08)");
    for (let i = 0; i < 36; i += 1) {
      const x = hash32Unit(seed + 500 + i * 17) * size;
      const y = hash32Unit(seed + 500 + i * 37) * size;
      tctx.fillRect(x, y, 1.4, 1.4);
    }
    return;
  }

  if (kind === "halftone_dots") {
    // Rational-angle comic halftone 2x2 staggered lattice
    const r = Math.max(1.2, finiteClamp(opts.dotRadius ?? size * 0.14, 1, 10, 2.2));
    tctx.fillStyle = sanitizeCssColor(opts.color, "rgba(15, 23, 42, 0.14)");
    const pts = [
      [size * 0.25, size * 0.25],
      [size * 0.75, size * 0.75],
    ];
    for (const [px, py] of pts) {
      tctx.beginPath();
      tctx.arc(px, py, r, 0, Math.PI * 2);
      tctx.fill();
    }
    return;
  }

  // Default: `film_grain` deterministic monochrome speckles
  for (let i = 0; i < 180; i += 1) {
    const x = Math.floor(hash32Unit(seed + i * 19) * size);
    const y = Math.floor(hash32Unit(seed + i * 43 + 11) * size);
    const bright = hash32Unit(seed + i * 71 + 3) > 0.5;
    tctx.fillStyle = bright ? "rgba(255,255,255,0.06)" : "rgba(0,0,0,0.06)";
    tctx.fillRect(x, y, 2, 2);
  }
}

/**
 * Retrieve (or build once & LRU-cache) a CanvasPattern for `kind`.
 * Returns `null` cleanly when running on mock Node Canvas2D contexts without `createPattern`.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {"paper_fiber" | "dot_grid" | "blueprint_grid" | "film_grain" | "halftone_dots"} kind
 * @param {{ size?: number, color?: string, minorColor?: string, speckColor?: string, dotRadius?: number, seed?: number }} [opts={}]
 */
export function getCachedTexturePattern(ctx, kind, opts = {}) {
  if (!ctx || typeof ctx.createPattern !== "function") {
    return null;
  }
  const safeKind = SUPPORTED_TEXTURE_PATTERNS.includes(safeString(kind, "").toLowerCase())
    ? safeString(kind, "").toLowerCase()
    : "paper_fiber";
  const defaultSize = safeKind === "dot_grid" ? 44 : safeKind === "halftone_dots" ? 16 : 128;
  const size = Math.round(finiteClamp(opts.size ?? defaultSize, 12, 256, defaultSize));
  const key = [
    safeKind,
    size,
    safeString(opts.color, ""),
    safeString(opts.minorColor, ""),
    safeString(opts.speckColor, ""),
    Number(opts.dotRadius ?? 0).toFixed(2),
    Number(opts.seed ?? 42) | 0,
  ].join("|");

  const hit = _textureCache.get(key);
  if (hit) {
    // Refresh LRU recency
    _textureCache.delete(key);
    _textureCache.set(key, hit);
    return hit.pattern;
  }

  const surf = createTileSurface(size, size);
  if (!surf) return null;

  drawTextureTile(surf.ctx, safeKind, size, opts);
  const pattern = ctx.createPattern(surf.canvas, "repeat");
  if (!pattern) return null;

  if (_textureCache.size >= MAX_TEXTURE_CACHE_ENTRIES) {
    const oldest = _textureCache.keys().next().value;
    if (oldest !== undefined) {
      const evicted = _textureCache.get(oldest);
      _textureCache.delete(oldest);
      try {
        if (evicted?.canvas && typeof evicted.canvas === "object") {
          evicted.canvas.width = 0;
          evicted.canvas.height = 0;
        }
      } catch {
        // Ignore read-only mock canvas dims
      }
    }
  }
  _textureCache.set(key, { canvas: surf.canvas, pattern });
  return pattern;
}

/**
 * Paint a cached texture pattern over `[0, 0, w, h]` with optional parallax wrap offset.
 * Returns `true` when pattern fill succeeded, `false` if caller should use vector fallback.
 */
export function fillWithCachedTexture(ctx, kind, w, h, opts = {}) {
  const pattern = getCachedTexturePattern(ctx, kind, opts);
  if (!pattern) return false;
  const ox = finiteClamp(opts.offsetX ?? 0, -16384, 16384, 0);
  const oy = finiteClamp(opts.offsetY ?? 0, -16384, 16384, 0);
  ctx.save();
  if (opts.alpha !== undefined) {
    const baseAlpha = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
    ctx.globalAlpha = baseAlpha * finiteClamp(opts.alpha, 0, 1, 1);
  }
  if (ox !== 0 || oy !== 0) {
    ctx.translate(ox, oy);
  }
  ctx.fillStyle = pattern;
  ctx.fillRect(-ox, -oy, w, h);
  ctx.restore();
  return true;
}

/**
 * Stateless infinite world scroll helper returning visible tile cell indices and pixel offsets
 * for deterministic endlessly scrolling backgrounds (zero stateful accumulators).
 *
 * @param {number} cameraX
 * @param {number} viewportWidth
 * @param {number} tileWidth
 */
export function evaluateInfiniteScrollCells(cameraX, viewportWidth, tileWidth = 360) {
  const tw = Math.max(32, finiteClamp(tileWidth, 32, 4096, 360));
  const vw = Math.max(64, finiteClamp(viewportWidth, 64, 7680, 1080));
  const cx = Number.isFinite(Number(cameraX)) ? Number(cameraX) : 0;
  const firstCell = Math.floor(cx / tw) - 1;
  const count = Math.ceil(vw / tw) + 3;
  const cells = [];
  for (let i = 0; i < count; i += 1) {
    const cellIndex = firstCell + i;
    cells.push({
      cellIndex,
      screenX: Number((cellIndex * tw - cx).toFixed(2)),
      cellHash: hash32Unit(cellIndex * 2654435761),
    });
  }
  return cells;
}
