/**
 * 3-Plane Depth-of-Field Studio Environments & World Story Props (Pure ESM, 0 deps).
 *
 * Provides 7 built-in offline modular vector studio sets (matching top viral stickman
 * & 2D explainer archetypes across 40 topics) PLUS first-class allowlisted Hybrid
 * Keyframe Art Plate support (`bg_plate`, `fg_plate`) and keyframed world props
 * (`desk_calendar`, `ink_stamp`, `kpi_wall_board`, `flying_bills`, `callout_pill`).
 */

import { evaluateDiscreteTrack, evaluateScalarTrack } from "./keyframes.mjs";
import { applyAtmosphericHaze, evaluateLightingRig } from "./lighting_rig.mjs";
import { DEPTH_PLANES, computeRelativeParallaxShift } from "./proj3d.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor, sanitizeText } from "./safe_props.mjs";
import {
  EXTENDED_ENVIRONMENTS,
  renderExtendedEnvironmentBackground,
  renderExtendedEnvironmentForeground,
} from "./scene_environments_ext.mjs";
import { fillWithCachedTexture } from "./textures.mjs";

export const SUPPORTED_ENVIRONMENTS = Object.freeze([
  "office_desk",
  "blueprint_schematic",
  "studio_spotlight",
  "paper_document_card",
  "dark_hud_stage",
  "clean_paper_grid",
  "split_comic_panel",
  ...EXTENDED_ENVIRONMENTS,
]);

export const MAX_OFFSCREEN_CANVASES = 3;
export const MAX_OFFSCREEN_TOTAL_PIXELS = 1_048_576;
/** @type {Map<string, { canvas: unknown, ctx: CanvasRenderingContext2D, pixels: number }>} */
const _dofCanvasCache = new Map();
let _dofCanvasTotalPixels = 0;

const RTL_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;
/** @type {Map<string, { img: HTMLImageElement, bytes: number }>} */
const _plateImageCache = new Map();
let _plateCacheTotalBytes = 0;
export const MAX_PLATE_CACHE_ENTRIES = 8;
export const MAX_PLATE_CACHE_BYTES = 96 * 1024 * 1024;
export const MAX_PLATE_DIM = 4096;
export const MAX_PLATE_PIXELS = 16_777_216;
const DEFAULT_UNLOADED_PLATE_BYTES = 4 * 1024 * 1024;

function estimatePlateBytes(img) {
  const nw = Number(img?.naturalWidth || 0);
  const nh = Number(img?.naturalHeight || 0);
  if (nw > 0 && nh > 0) {
    return nw * nh * 4;
  }
  return DEFAULT_UNLOADED_PLATE_BYTES;
}

function isPlateWithinPixelBudget(img) {
  const nw = Number(img?.naturalWidth || 0);
  const nh = Number(img?.naturalHeight || 0);
  if (!(nw > 0) || !(nh > 0)) return false;
  return nw <= MAX_PLATE_DIM && nh <= MAX_PLATE_DIM && nw * nh <= MAX_PLATE_PIXELS;
}

function evictPlateCacheEntry(url) {
  const entry = _plateImageCache.get(url);
  if (!entry) return;
  _plateImageCache.delete(url);
  _plateCacheTotalBytes = Math.max(0, _plateCacheTotalBytes - entry.bytes);
  try {
    if (entry.img && typeof entry.img === "object") {
      entry.img.src = "";
    }
  } catch {
    // Ignore mock Image objects with read-only src
  }
}

function enforcePlateCacheBudget() {
  while (
    _plateImageCache.size > MAX_PLATE_CACHE_ENTRIES ||
    (_plateCacheTotalBytes > MAX_PLATE_CACHE_BYTES && _plateImageCache.size > 1)
  ) {
    const oldest = _plateImageCache.keys().next().value;
    if (oldest === undefined) break;
    evictPlateCacheEntry(oldest);
  }
}

function touchPlateCacheEntry(url, img) {
  const existing = _plateImageCache.get(url);
  if (existing) {
    _plateImageCache.delete(url);
    _plateCacheTotalBytes = Math.max(0, _plateCacheTotalBytes - existing.bytes);
  }
  const bytes = estimatePlateBytes(img);
  _plateImageCache.set(url, { img, bytes });
  _plateCacheTotalBytes += bytes;
  enforcePlateCacheBudget();
}

/**
 * Release all cached plate images (called on `__PERSIANCRAFT_LOAD__` to prevent cross-bundle RAM growth).
 */
function releaseOffscreenSurface(entry) {
  try {
    if (entry?.canvas && typeof entry.canvas === "object") {
      entry.canvas.width = 0;
      entry.canvas.height = 0;
    }
  } catch {
    // Ignore read-only mock canvas
  }
}

export function invalidatePlateImageCache() {
  for (const url of Array.from(_plateImageCache.keys())) {
    evictPlateCacheEntry(url);
  }
  _plateCacheTotalBytes = 0;
  for (const entry of _dofCanvasCache.values()) {
    releaseOffscreenSurface(entry);
  }
  _dofCanvasCache.clear();
  _dofCanvasTotalPixels = 0;
}

/**
 * Retrieve a decoded & pixel-budget-verified plate image from the bounded LRU cache.
 * @param {string} url
 * @returns {HTMLImageElement | null}
 */
export function getCachedPlateImage(url) {
  if (!url) return null;
  const entry = _plateImageCache.get(url);
  if (!entry || !entry.img) return null;
  if (!entry.img.complete || !isPlateWithinPixelBudget(entry.img)) return null;
  touchPlateCacheEntry(url, entry.img);
  return entry.img;
}

/**
 * Thin-lens Circle of Confusion (CoC) for Rack Focus across depth planes (`P0..P4`).
 * `CoC(z) = k * |z - z_focus| / (z_focus + f)`
 *
 * @param {number} depthZ
 * @param {number} [focusZ=0]
 * @param {number} [apertureK=14]
 * @param {number} [focalLength=900]
 * @returns {number}
 */
export function computeThinLensCoC(depthZ, focusZ = 0, apertureK = 14, focalLength = 900) {
  const z = finiteClamp(depthZ, -2000, 1000, 0);
  const fz = finiteClamp(focusZ, -600, 400, 0);
  const k = finiteClamp(apertureK, 0, 64, 14);
  const fl = finiteClamp(focalLength, 200, 4000, 900);
  const denom = Math.max(120, fl - fz);
  return Number(finiteClamp((k * Math.abs(z - fz)) / denom, 0, 24, 0).toFixed(4));
}

function getOrCreateDofOffscreen(width, height) {
  const tw = Math.max(16, Math.round(width));
  const th = Math.max(16, Math.round(height));
  const pixels = tw * th;
  if (pixels > MAX_OFFSCREEN_TOTAL_PIXELS) return null;
  const key = `${tw}x${th}`;
  const hit = _dofCanvasCache.get(key);
  if (hit) {
    _dofCanvasCache.delete(key);
    _dofCanvasCache.set(key, hit);
    return hit;
  }
  while (
    _dofCanvasCache.size >= MAX_OFFSCREEN_CANVASES ||
    (_dofCanvasTotalPixels + pixels > MAX_OFFSCREEN_TOTAL_PIXELS && _dofCanvasCache.size > 0)
  ) {
    const oldestKey = _dofCanvasCache.keys().next().value;
    if (oldestKey === undefined) break;
    const evicted = _dofCanvasCache.get(oldestKey);
    _dofCanvasCache.delete(oldestKey);
    if (evicted) {
      releaseOffscreenSurface(evicted);
      _dofCanvasTotalPixels = Math.max(0, _dofCanvasTotalPixels - evicted.pixels);
    }
  }
  let surf = null;
  if (typeof OffscreenCanvas === "function") {
    try {
      const c = new OffscreenCanvas(tw, th);
      const octx = c.getContext("2d");
      if (octx) surf = { canvas: c, ctx: octx, pixels };
    } catch {
      surf = null;
    }
  } else if (typeof document !== "undefined" && typeof document.createElement === "function") {
    const c = document.createElement("canvas");
    c.width = tw;
    c.height = th;
    const octx = typeof c.getContext === "function" ? c.getContext("2d") : null;
    if (octx) surf = { canvas: c, ctx: octx, pixels };
  }
  if (!surf) return null;
  _dofCanvasCache.set(key, surf);
  _dofCanvasTotalPixels += pixels;
  return surf;
}

/**
 * CPU-Safe 2-Tier Depth-of-Field Pass (`D6`: 1/8 scale 0-filter, `D5`: 1/4 scale).
 * HARD-LOCKS `ctx.imageSmoothingQuality = "low"` to avoid Skia's `+62 ms/f` bicubic trap.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {(targetCtx: CanvasRenderingContext2D, w: number, h: number) => void} drawFn
 * @param {number} width
 * @param {number} height
 * @param {{ tier?: "d6" | "d5" }} [opts={}]
 * @returns {{ applied: boolean, tier: string, offscreenW: number, offscreenH: number, smoothingQuality: string }}
 */
export function applyCpuSafeDofPass(ctx, drawFn, width, height, opts = {}) {
  const tier = safeString(opts?.tier, "d6").toLowerCase() === "d5" ? "d5" : "d6";
  const div = tier === "d5" ? 4 : 8;
  const ow = Math.max(24, Math.round(width / div));
  const oh = Math.max(24, Math.round(height / div));
  const surf = typeof ctx?.drawImage === "function" ? getOrCreateDofOffscreen(ow, oh) : null;

  if (!surf) {
    drawFn(ctx, width, height);
    return { applied: false, tier, offscreenW: 0, offscreenH: 0, smoothingQuality: "low" };
  }

  const octx = surf.ctx;
  octx.setTransform(1, 0, 0, 1, 0, 0);
  octx.clearRect(0, 0, ow, oh);
  octx.save();
  octx.scale(ow / width, oh / height);
  drawFn(octx, width, height);
  octx.restore();

  ctx.save();
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "low";
  ctx.drawImage(surf.canvas, 0, 0, ow, oh, 0, 0, width, height);
  ctx.restore();

  return { applied: true, tier, offscreenW: ow, offscreenH: oh, smoothingQuality: "low" };
}

/**
 * Inspect byte-bounded LRU plate cache state (for telemetry and unit tests).
 * @returns {{ entries: number, totalBytes: number, urls: string[] }}
 */
export function getPlateCacheStats() {
  return {
    entries: _plateImageCache.size,
    totalBytes: _plateCacheTotalBytes,
    urls: Array.from(_plateImageCache.keys()),
  };
}

/**
 * Collect unique allowlisted `/assets/...` plate/image URLs declared across a bundle's beats.
 * @param {object} bundle
 * @param {unknown} [bundleAssets=null]
 * @returns {string[]}
 */
export function collectBundlePlateUrls(bundle, bundleAssets = null) {
  const urls = new Set();
  const safeBundle = safePlainObject(bundle);
  const assets = bundleAssets ?? safeBundle.assets ?? null;
  const beats = Array.isArray(safeBundle.beats)
    ? safeBundle.beats
    : Array.isArray(safeBundle.scenes)
      ? safeBundle.scenes
      : [];
  const addCandidate = (raw) => {
    const safeUrl = sanitizePlateAssetUrl(raw, assets);
    if (safeUrl) urls.add(safeUrl);
  };
  const topKeys = [
    "bg_plate",
    "mid_plate",
    "fg_plate",
    "background_url",
    "bg_url",
    "cutout_url",
    "subject_url",
    "image_url",
    "product_url",
  ];
  for (const beat of beats) {
    if (!beat || typeof beat !== "object") continue;
    const props = safePlainObject(beat.props ?? beat.scene_props);
    for (const k of topKeys) {
      if (typeof props[k] === "string") addCandidate(props[k]);
    }
    for (const containerKey of ["environment_props", "env_props"]) {
      const envObj = props[containerKey];
      if (envObj && typeof envObj === "object" && !Array.isArray(envObj)) {
        for (const pk of ["bg_plate", "mid_plate", "fg_plate"]) {
          if (typeof envObj[pk] === "string") addCandidate(envObj[pk]);
        }
      }
    }
    if (Array.isArray(props.panels)) {
      for (const panel of props.panels.slice(0, 12)) {
        if (panel && typeof panel === "object" && typeof panel.image_url === "string") {
          addCandidate(panel.image_url);
        }
      }
    }
    const rawPhotoMedia = Array.isArray(props.photo_media)
      ? props.photo_media
      : props.photo_media && typeof props.photo_media === "object"
        ? [props.photo_media]
        : [];
    for (const pm of rawPhotoMedia.slice(0, 6)) {
      if (pm && typeof pm === "object") {
        for (const pk of ["image_url", "url", "plate"]) {
          if (typeof pm[pk] === "string") addCandidate(pm[pk]);
        }
      }
    }
  }
  return Array.from(urls).slice(0, MAX_PLATE_CACHE_ENTRIES);
}

/**
 * Deterministically preload and `img.decode()` allowlisted bundle plates BEFORE frame 0 capture.
 * Uses pure browser `Image.decode()` with `load`/`error` fallback (zero `setTimeout` polling).
 *
 * @param {object} bundle
 * @param {unknown} [bundleAssets=null]
 * @returns {Promise<{ preloaded: number, failed: number, rejectedOversized: number, urls: string[] }>}
 */
export async function preloadBundlePlates(bundle, bundleAssets = null) {
  const urls = collectBundlePlateUrls(bundle, bundleAssets);
  if (urls.length === 0 || typeof Image !== "function") {
    return { preloaded: 0, failed: 0, rejectedOversized: 0, urls };
  }
  let preloaded = 0;
  let failed = 0;
  let rejectedOversized = 0;

  await Promise.all(
    urls.map(async (url) => {
      const existing = _plateImageCache.get(url);
      if (existing && existing.img.complete && isPlateWithinPixelBudget(existing.img)) {
        touchPlateCacheEntry(url, existing.img);
        preloaded += 1;
        return;
      }
      const img = new Image();
      try {
        img.decoding = "sync";
      } catch {
        // Ignore read-only decoding property in mocks
      }
      const waitLoad = new Promise((resolve) => {
        if (typeof img.addEventListener === "function") {
          img.addEventListener("load", () => resolve(true), { once: true });
          img.addEventListener("error", () => resolve(false), { once: true });
        } else {
          resolve(Boolean(img.complete));
        }
      });
      img.src = url;
      let loadedOk = false;
      if (typeof img.decode === "function") {
        try {
          await img.decode();
          loadedOk = true;
        } catch {
          loadedOk = Boolean(img.complete && img.naturalWidth > 0);
        }
      } else {
        loadedOk = await waitLoad;
      }
      if (!loadedOk || !(img.naturalWidth > 0) || !(img.naturalHeight > 0)) {
        failed += 1;
        return;
      }
      if (!isPlateWithinPixelBudget(img)) {
        try {
          img.src = "";
        } catch {
          // Ignore mock teardown error
        }
        rejectedOversized += 1;
        return;
      }
      touchPlateCacheEntry(url, img);
      preloaded += 1;
    }),
  );

  return { preloaded, failed, rejectedOversized, urls };
}

/**
 * Draw Canvas2D text with automatic LTR/RTL `ctx.direction` so Latin/numeric strings
 * like `-$420M` or `YEAR 5` never get bidi-flipped under `<html dir="rtl">`.
 * @param {CanvasRenderingContext2D} ctx
 * @param {string} text
 * @param {number} x
 * @param {number} y
 */
function fillBidiText(ctx, text, x, y) {
  if (typeof ctx.fillText !== "function") return;
  const hasRtl = RTL_CHAR_RE.test(text);
  ctx.save();
  try {
    ctx.direction = hasRtl ? "rtl" : "ltr";
  } catch {
    // Minimal mock Canvas2D contexts without writable direction property
  }
  ctx.fillText(text, x, y);
  ctx.restore();
}

/**
 * Strictly sanitize a Hybrid Keyframe Art Plate reference (`bg_plate` / `fg_plate`)
 * to allowlisted `/assets/...` paths only (zero `file://`, `http(s)://`, `data:`, or `..`).
 *
 * @param {unknown} rawRef
 * @param {unknown} [bundleAssets=null]
 * @returns {string | null}
 */
export function sanitizePlateAssetUrl(rawRef, bundleAssets = null) {
  if (typeof rawRef !== "string") return null;
  const trimmed = rawRef.trim();
  if (!trimmed || trimmed.includes("\0") || trimmed.includes("\\")) return null;
  const lower = trimmed.toLowerCase();
  if (
    lower.startsWith("file:") ||
    lower.startsWith("javascript:") ||
    lower.startsWith("data:") ||
    lower.startsWith("http:") ||
    lower.startsWith("https:")
  ) {
    return null;
  }
  let decoded;
  try {
    decoded = decodeURIComponent(trimmed);
  } catch {
    return null;
  }
  if (decoded.includes("..") || decoded.includes("\\") || decoded.includes("\0")) {
    return null;
  }
  let normalizedUrl = null;
  if (trimmed.startsWith("/assets/")) {
    normalizedUrl = trimmed;
  } else if (trimmed.startsWith("/")) {
    return null;
  } else {
    normalizedUrl = `/assets/${trimmed}`;
  }
  const rawKey = normalizedUrl.slice("/assets/".length).replace(/^\/+/, "");
  if (!rawKey) return null;
  let decodedKey;
  try {
    decodedKey = decodeURIComponent(rawKey).replace(/^\/+/, "");
  } catch {
    return null;
  }

  if (bundleAssets !== undefined && bundleAssets !== null) {
    const allowed = new Set();
    const addKey = (k) => {
      if (typeof k !== "string") return;
      const s = k.trim().replace(/^\/+/, "");
      if (!s) return;
      allowed.add(s);
      try {
        allowed.add(decodeURIComponent(s).replace(/^\/+/, ""));
      } catch {
        // Ignore malformed key
      }
    };
    if (bundleAssets instanceof Map) {
      for (const k of bundleAssets.keys()) addKey(k);
    } else if (bundleAssets instanceof Set || Array.isArray(bundleAssets)) {
      for (const k of bundleAssets) addKey(k);
    } else if (typeof bundleAssets === "object") {
      for (const k of Object.keys(bundleAssets)) addKey(k);
    }
    if (!allowed.has(rawKey) && !allowed.has(decodedKey)) {
      return null;
    }
  } else if (!trimmed.startsWith("/assets/")) {
    return null;
  }
  return normalizedUrl;
}

/**
 * Draw an allowlisted Hybrid Keyframe Art Plate on Canvas2D (cover-fit with parallax) if loaded.
 * @returns {boolean} True if an already-decoded image plate was drawn.
 */
function drawAllowlistedPlate(ctx, url, w, h, shift, overscan = 1.08) {
  if (!url || typeof Image !== "function" || typeof ctx.drawImage !== "function") {
    return false;
  }
  let entry = _plateImageCache.get(url);
  if (!entry) {
    const img = new Image();
    img.src = url;
    touchPlateCacheEntry(url, img);
    entry = _plateImageCache.get(url);
  } else {
    touchPlateCacheEntry(url, entry.img);
    entry = _plateImageCache.get(url);
  }
  const img = entry?.img;
  if (!img || !img.complete || !(img.naturalWidth > 0) || !(img.naturalHeight > 0)) {
    return false;
  }
  if (!isPlateWithinPixelBudget(img)) {
    evictPlateCacheEntry(url);
    return false;
  }
  const targetW = w * overscan;
  const targetH = h * overscan;
  const imgAspect = img.naturalWidth / img.naturalHeight;
  const boxAspect = targetW / targetH;
  let drawW = targetW;
  let drawH = targetH;
  if (imgAspect > boxAspect) {
    drawH = targetH;
    drawW = drawH * imgAspect;
  } else {
    drawW = targetW;
    drawH = drawW / imgAspect;
  }
  const dx = (w - drawW) * 0.5 + (shift?.offsetX || 0);
  const dy = (h - drawH) * 0.5 + (shift?.offsetY || 0);
  ctx.save();
  ctx.drawImage(img, dx, dy, drawW, drawH);
  ctx.restore();
  return true;
}

/**
 * Safe rounded-rectangle path helper surviving minimal mock Canvas2D contexts.
 * @param {CanvasRenderingContext2D} ctx
 */
function traceRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

/**
 * Draw subtle blurred-feel city skyline window for `office_desk` background plane.
 */
function drawOfficeDeskBackground(ctx, w, h, bgShift, scale, isNight) {
  // Wall gradient
  const wall = ctx.createLinearGradient(0, 0, 0, h);
  if (isNight) {
    wall.addColorStop(0, "#1c1917");
    wall.addColorStop(0.65, "#292524");
    wall.addColorStop(1, "#18181b");
  } else {
    wall.addColorStop(0, "#e7dfd5");
    wall.addColorStop(0.65, "#d6cbbd");
    wall.addColorStop(1, "#c4b5a3");
  }
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, w, h);

  // Panoramic window with distant skyline (soft parallax on BG plane)
  const wx = w * 0.08 + bgShift.offsetX * 0.45;
  const wy = h * 0.07 + bgShift.offsetY * 0.45;
  const ww = w * 0.84;
  const wh = h * 0.36;

  ctx.save();
  traceRoundedRect(ctx, wx, wy, ww, wh, 12 * scale);
  const sky = ctx.createLinearGradient(0, wy, 0, wy + wh);
  if (isNight) {
    sky.addColorStop(0, "#0b132b");
    sky.addColorStop(1, "#1c2541");
  } else {
    sky.addColorStop(0, "#93c5fd");
    sky.addColorStop(1, "#e0f2fe");
  }
  ctx.fillStyle = sky;
  ctx.fill();

  if (typeof ctx.clip === "function") {
    ctx.clip();
    // Distant city buildings silhouette + soft glowing window specks
    const bldgs = [
      [0.02, 0.14, 0.62], [0.15, 0.12, 0.78], [0.28, 0.16, 0.54],
      [0.45, 0.14, 0.84], [0.60, 0.13, 0.66], [0.74, 0.15, 0.72], [0.89, 0.12, 0.58],
    ];
    for (let i = 0; i < bldgs.length; i += 1) {
      const [bxN, bwN, bhN] = bldgs[i];
      const bx = wx + bxN * ww;
      const bw = bwN * ww;
      const bh = bhN * wh;
      const by = wy + wh - bh;
      ctx.fillStyle = isNight ? "rgba(15, 23, 42, 0.78)" : "rgba(100, 116, 139, 0.28)";
      ctx.fillRect(bx, by, bw, bh);
      if (isNight) {
        ctx.fillStyle = "rgba(253, 224, 71, 0.42)";
        const cols = 3;
        const rows = 5;
        for (let r = 0; r < rows; r += 1) {
          for (let c = 0; c < cols; c += 1) {
            if ((i * 7 + r * 3 + c * 5) % 3 !== 0) {
              ctx.fillRect(
                bx + bw * (0.18 + c * 0.28),
                by + bh * (0.12 + r * 0.16),
                bw * 0.14,
                bh * 0.06,
              );
            }
          }
        }
      }
    }
  }
  ctx.restore();

  // Window frame mullions
  ctx.save();
  ctx.strokeStyle = isNight ? "#3f3f46" : "#78716c";
  ctx.lineWidth = Math.max(2, 5 * scale);
  traceRoundedRect(ctx, wx, wy, ww, wh, 12 * scale);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(wx + ww * 0.5, wy);
  ctx.lineTo(wx + ww * 0.5, wy + wh);
  ctx.stroke();
  ctx.restore();

  // Warm overhead studio glow behind desk
  ctx.save();
  const glow = ctx.createRadialGradient(w * 0.5, h * 0.5, 10, w * 0.5, h * 0.5, w * 0.65);
  glow.addColorStop(0, isNight ? "rgba(251, 191, 36, 0.14)" : "rgba(255, 255, 255, 0.22)");
  glow.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);
  ctx.restore();
}

/**
 * Draw midground executive desk (in front of actor's legs when `desk_enabled` is true).
 */
export function drawOfficeDeskForeground(ctx, w, h, floorY, scale, envCfg, localTimeMs, durationMs) {
  const minDim = Math.min(w, h);
  const deskY = floorY - Math.round(minDim * 0.13);
  const deskH = h - deskY;
  const topH = Math.round(minDim * 0.026);

  ctx.save();
  // Desk top bevel
  const topGrad = ctx.createLinearGradient(0, deskY, 0, deskY + topH);
  topGrad.addColorStop(0, "#7c4a2d");
  topGrad.addColorStop(1, "#5c341d");
  ctx.fillStyle = topGrad;
  ctx.fillRect(0, deskY, w, topH);

  // Desk front mahogany face
  const frontGrad = ctx.createLinearGradient(0, deskY + topH, 0, h);
  frontGrad.addColorStop(0, "#4a2816");
  frontGrad.addColorStop(1, "#2b160b");
  ctx.fillStyle = frontGrad;
  ctx.fillRect(0, deskY + topH, w, Math.max(0, deskH - topH));

  // Crisp edge outline
  ctx.strokeStyle = "#1c1917";
  ctx.lineWidth = Math.max(1.5, minDim * 0.004);
  ctx.beginPath();
  ctx.moveTo(0, deskY);
  ctx.lineTo(w, deskY);
  ctx.moveTo(0, deskY + topH);
  ctx.lineTo(w, deskY + topH);
  ctx.stroke();

  // Optional flipping desk calendar (`YEAR 3 -> YEAR 5` via keyframe track!)
  const calCfg = safePlainObject(envCfg.calendar);
  if (calCfg.enabled !== false && (calCfg.label || Array.isArray(calCfg.keyframes))) {
    const calTrack = evaluateDiscreteTrack(
      calCfg.keyframes,
      localTimeMs,
      safeString(calCfg.label, "۱۴۰۵"),
      { durationMs, field: "label", transitionMs: 0 },
    );
    const calW = Math.round(minDim * 0.165);
    const calH = Math.round(minDim * 0.132);
    const calX = w * finiteClamp(calCfg.x ?? 0.78, 0.08, 0.82, 0.78);
    const calY = deskY - Math.round(calH * 0.82);

    // Stand shadow
    ctx.fillStyle = "rgba(0,0,0,0.28)";
    traceRoundedRect(ctx, calX + 4, calY + 5, calW, calH, Math.round(minDim * 0.012));
    ctx.fill();

    // Paper card
    ctx.fillStyle = "#f8fafc";
    ctx.strokeStyle = "#18181b";
    ctx.lineWidth = Math.max(1.6, minDim * 0.0038);
    traceRoundedRect(ctx, calX, calY, calW, calH, Math.round(minDim * 0.012));
    ctx.fill();
    ctx.stroke();

    // Red top binder strip
    const stripH = Math.round(calH * 0.30);
    ctx.fillStyle = sanitizeCssColor(calCfg.header_color, "#dc2626");
    traceRoundedRect(ctx, calX, calY, calW, stripH, Math.round(minDim * 0.01));
    ctx.fill();

    ctx.fillStyle = "#ffffff";
    ctx.font = `800 ${Math.max(11, Math.round(minDim * 0.023))}px Vazirmatn, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    fillBidiText(ctx, sanitizeText(calCfg.header ?? "YEAR", 12), calX + calW * 0.5, calY + stripH * 0.52);

    ctx.fillStyle = "#0f172a";
    ctx.font = `900 ${Math.max(18, Math.round(minDim * 0.052))}px Vazirmatn, sans-serif`;
    fillBidiText(ctx, sanitizeText(calTrack.value, 12), calX + calW * 0.5, calY + stripH + (calH - stripH) * 0.52);
  }

  // Optional red/green document stamp on desk (`LOSS` / `APPROVED`)
  const stampCfg = safePlainObject(envCfg.desk_stamp);
  if (stampCfg.text) {
    const pw = Math.round(minDim * 0.22);
    const ph = Math.round(minDim * 0.086);
    const sx = w * finiteClamp(stampCfg.x ?? 0.12, 0.05, 0.74, 0.12);
    const sy = deskY - Math.round(ph * 0.25);
    const stampProg = evaluateScalarTrack(stampCfg.keyframes, localTimeMs, 1, {
      durationMs,
      min: 0,
      max: 1.3,
    });
    if (stampProg > 0.02) {
      ctx.save();
      ctx.translate(sx + pw * 0.5, sy + ph * 0.5);
      ctx.rotate(-0.08);
      ctx.scale(0.85 + 0.15 * stampProg, 0.85 + 0.15 * stampProg);
      ctx.fillStyle = "#fefce8";
      ctx.strokeStyle = "#18181b";
      ctx.lineWidth = Math.max(1.5, minDim * 0.0035);
      traceRoundedRect(ctx, -pw * 0.5, -ph * 0.5, pw, ph, Math.round(minDim * 0.01));
      ctx.fill();
      ctx.stroke();

      const inkCol = sanitizeCssColor(stampCfg.color, "#dc2626");
      ctx.strokeStyle = inkCol;
      ctx.lineWidth = Math.max(1.6, minDim * 0.004);
      traceRoundedRect(ctx, -pw * 0.42, -ph * 0.34, pw * 0.84, ph * 0.68, Math.round(minDim * 0.008));
      ctx.stroke();

      ctx.fillStyle = inkCol;
      ctx.font = `900 ${Math.max(13, Math.round(minDim * 0.032))}px Vazirmatn, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      fillBidiText(ctx, sanitizeText(stampCfg.text, 18), 0, 1);
      ctx.restore();
    }
  }

  ctx.restore();
}

/**
 * Draw optional wall KPI screens (`-$420M` / `$4.3B`) mounted behind desk in `office_desk`.
 */
function drawWallKpiBoards(ctx, w, h, scale, boards, localTimeMs, durationMs) {
  if (!Array.isArray(boards) || boards.length === 0) return;
  const minDim = Math.min(w, h);
  const capped = boards.slice(0, 3);
  const gap = Math.round(minDim * 0.028);
  const boardW = Math.min(Math.round(minDim * 0.42), (w * 0.88 - gap * (capped.length - 1)) / capped.length);
  const boardH = Math.round(minDim * 0.162);
  const totalW = capped.length * boardW + (capped.length - 1) * gap;
  const startX = (w - totalW) * 0.5;
  const startY = h * 0.105;

  for (let i = 0; i < capped.length; i += 1) {
    const b = safePlainObject(capped[i]);
    const bx = startX + i * (boardW + gap);
    const valTrack = evaluateDiscreteTrack(b.keyframes, localTimeMs, safeString(b.value, ""), {
      durationMs,
      field: "value",
      transitionMs: 0,
    });
    const accent = sanitizeCssColor(b.color, i === 0 ? "#f87171" : "#4ade80");

    ctx.save();
    ctx.fillStyle = "#090d16";
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = Math.max(1.8, minDim * 0.0045);
    traceRoundedRect(ctx, bx, startY, boardW, boardH, Math.round(minDim * 0.018));
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = `700 ${Math.max(11, Math.round(minDim * 0.025))}px Vazirmatn, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    fillBidiText(ctx, sanitizeText(b.label, 24), bx + boardW * 0.5, startY + boardH * 0.27);

    ctx.fillStyle = accent;
    ctx.font = `900 ${Math.max(18, Math.round(minDim * 0.054))}px Vazirmatn, sans-serif`;
    fillBidiText(ctx, sanitizeText(valTrack.value, 18), bx + boardW * 0.5, startY + boardH * 0.68);
    ctx.restore();
  }
}

/**
 * Draw `blueprint_schematic` environment (deep cobalt grid + compass rose + radar rings).
 */
function drawBlueprintSchematic(ctx, w, h, bgShift, scale, envCfg) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, sanitizeCssColor(envCfg.bg_top, "#0b2545"));
  grad.addColorStop(1, sanitizeCssColor(envCfg.bg_bottom, "#061529"));
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const step = Math.max(24, Math.round(48 * scale));
  ctx.strokeStyle = "rgba(125, 211, 252, 0.13)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  const ox = ((bgShift.offsetX * 0.5) % step + step) % step;
  const oy = ((bgShift.offsetY * 0.5) % step + step) % step;
  for (let x = ox; x <= w; x += step) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  for (let y = oy; y <= h; y += step) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  // Schematic radar ring & compass rose
  ctx.strokeStyle = "rgba(186, 230, 253, 0.25)";
  ctx.lineWidth = Math.max(1.2, 2 * scale);
  ctx.beginPath();
  ctx.arc(w * 0.5 + bgShift.offsetX * 0.3, h * 0.56, Math.min(w, h) * 0.34, 0, Math.PI * 2);
  ctx.stroke();

  // Compass emblem top-left
  const cx = w * 0.13;
  const cy = h * 0.14;
  const cr = 22 * scale;
  ctx.beginPath();
  ctx.arc(cx, cy, cr, 0, Math.PI * 2);
  ctx.moveTo(cx - cr * 1.35, cy);
  ctx.lineTo(cx + cr * 1.35, cy);
  ctx.moveTo(cx, cy - cr * 1.35);
  ctx.lineTo(cx, cy + cr * 1.35);
  ctx.stroke();
  ctx.restore();
}

/**
 * Draw `studio_spotlight` dramatic dark theater with overhead cone beam.
 */
function drawStudioSpotlight(ctx, w, h, floorY, scale) {
  const bg = ctx.createLinearGradient(0, 0, 0, h);
  bg.addColorStop(0, "#05070d");
  bg.addColorStop(0.75, "#0d1321");
  bg.addColorStop(1, "#020408");
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Volumetric cone beam from top center
  ctx.save();
  const beam = ctx.createLinearGradient(w * 0.5, 0, w * 0.5, floorY + 40 * scale);
  beam.addColorStop(0, "rgba(254, 249, 195, 0.22)");
  beam.addColorStop(0.7, "rgba(186, 230, 253, 0.08)");
  beam.addColorStop(1, "rgba(186, 230, 253, 0)");
  ctx.fillStyle = beam;
  ctx.beginPath();
  ctx.moveTo(w * 0.36, 0);
  ctx.lineTo(w * 0.64, 0);
  ctx.lineTo(w * 0.88, floorY + 40 * scale);
  ctx.lineTo(w * 0.12, floorY + 40 * scale);
  ctx.closePath();
  ctx.fill();

  // Soft floor pool of light
  const pool = ctx.createRadialGradient(w * 0.5, floorY, 10, w * 0.5, floorY, w * 0.36);
  pool.addColorStop(0, "rgba(226, 232, 240, 0.18)");
  pool.addColorStop(1, "rgba(226, 232, 240, 0)");
  ctx.fillStyle = pool;
  ctx.beginPath();
  if (typeof ctx.ellipse === "function") {
    ctx.ellipse(w * 0.5, floorY, w * 0.36, 38 * scale, 0, 0, Math.PI * 2);
  } else {
    ctx.arc(w * 0.5, floorY, w * 0.28, 0, Math.PI * 2);
  }
  ctx.fill();
  ctx.restore();
}

/**
 * Draw `paper_document_card` / `clean_paper_grid` (warm archival paper / studio grid).
 */
function drawPaperStudio(ctx, w, h, floorY, scale, warm) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  if (warm) {
    grad.addColorStop(0, "#f5ede0");
    grad.addColorStop(1, "#e8dcc7");
  } else {
    grad.addColorStop(0, "#fcfbf9");
    grad.addColorStop(1, "#f1efe9");
  }
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const step = Math.max(24, Math.round(44 * scale));
  if (warm) {
    // Cached CanvasPattern dot-grid + paper fiber (replaces ~900 per-frame arc() calls)
    const drewPattern = fillWithCachedTexture(ctx, "dot_grid", w, h, {
      size: step,
      color: "rgba(120, 113, 108, 0.26)",
      dotRadius: Math.max(1.2, 2 * scale),
    });
    if (drewPattern) {
      fillWithCachedTexture(ctx, "paper_fiber", w, h, {
        size: 128,
        color: "rgba(120, 113, 108, 0.08)",
      });
    } else {
      // Headless Node mock Canvas2D fallback
      ctx.fillStyle = "rgba(120, 113, 108, 0.26)";
      const r = Math.max(1.2, 2 * scale);
      for (let x = step; x < w; x += step) {
        for (let y = step; y < h; y += step) {
          ctx.beginPath();
          ctx.arc(x, y, r, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  } else {
    // Clean subtle graph paper lines + grounded horizon
    ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = step; x < w; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    for (let y = step; y < h; y += step) {
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    ctx.stroke();
  }

  // Crisp subtle floor baseline
  ctx.strokeStyle = warm ? "rgba(120, 113, 108, 0.4)" : "rgba(15, 23, 42, 0.22)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.moveTo(w * 0.08, floorY);
  ctx.lineTo(w * 0.92, floorY);
  ctx.stroke();
  ctx.restore();
}

/**
 * Draw `dark_hud_stage` (sleek tech/kinetic dark canvas with glowing horizon).
 */
function drawDarkHudStage(ctx, w, h, floorY, scale, accentColor) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#060913");
  grad.addColorStop(0.72, "#0d1526");
  grad.addColorStop(1, "#05070e");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  // Horizon glow
  const glow = ctx.createRadialGradient(w * 0.5, floorY, 10, w * 0.5, floorY, w * 0.65);
  glow.addColorStop(0, "rgba(56, 189, 248, 0.2)");
  glow.addColorStop(1, "rgba(56, 189, 248, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, floorY - 260 * scale, w, 340 * scale);

  // Subtle floor horizon beam
  ctx.strokeStyle = sanitizeCssColor(accentColor, "#38bdf8");
  ctx.globalAlpha = 0.55;
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.moveTo(w * 0.06, floorY);
  ctx.lineTo(w * 0.94, floorY);
  ctx.stroke();
  ctx.restore();
}

/**
 * Draw `split_comic_panel` (Before/After moody vs bright dual-tone stage).
 */
function drawSplitComicPanel(ctx, w, h, scale, envCfg) {
  const splitX = w * 0.5;
  const leftCol = sanitizeCssColor(envCfg.left_color, "#1e293b");
  const rightCol = sanitizeCssColor(envCfg.right_color, "#fef3c7");

  ctx.save();
  ctx.fillStyle = leftCol;
  ctx.fillRect(0, 0, splitX, h);
  ctx.fillStyle = rightCol;
  ctx.fillRect(splitX, 0, w - splitX, h);

  // Bold comic ink divider gutter
  ctx.strokeStyle = "#09090b";
  ctx.lineWidth = Math.max(3, 6 * scale);
  ctx.beginPath();
  ctx.moveTo(splitX, 0);
  ctx.lineTo(splitX, h);
  ctx.stroke();
  ctx.restore();
}

/**
 * Render world-space animated floating callout badges / flying bills cleanly.
 */
function drawWorldCallouts(ctx, w, h, scale, envCfg, localTimeMs) {
  const pills = Array.isArray(envCfg.callout_pills) ? envCfg.callout_pills.slice(0, LIMITS.MAX_PROPS) : [];
  if (pills.length === 0) return;
  const minDim = Math.min(w, h);
  const fontSize = Math.max(14, Math.round(minDim * 0.035));
  const ph = Math.round(fontSize * 1.95);

  for (let i = 0; i < pills.length; i += 1) {
    const p = safePlainObject(pills[i]);
    const px = w * finiteClamp(p.x ?? 0.5, 0.12, 0.88, 0.5);
    const py = h * finiteClamp(p.y ?? 0.25, 0.08, 0.82, 0.25) + Math.sin(localTimeMs * 0.004 + i * 1.4) * (minDim * 0.006);
    const text = sanitizeText(p.text, 28);
    if (!text) continue;
    const bg = sanitizeCssColor(p.bg, "#facc15");
    const fg = sanitizeCssColor(p.color, "#0f172a");

    ctx.save();
    ctx.font = `800 ${fontSize}px Vazirmatn, sans-serif`;
    const measuredW =
      typeof ctx.measureText === "function"
        ? Number(ctx.measureText(text)?.width || 0)
        : 0;
    const estW = measuredW > 0 ? measuredW : text.length * fontSize * 0.62;
    const pw = Math.min(w * 0.84, Math.max(minDim * 0.24, estW + fontSize * 1.75));

    // Subtle grounded pill drop shadow
    ctx.fillStyle = "rgba(2, 6, 23, 0.30)";
    traceRoundedRect(ctx, px - pw * 0.5 + 2, py - ph * 0.5 + 4, pw, ph, ph * 0.5);
    ctx.fill();

    ctx.fillStyle = bg;
    ctx.strokeStyle = "#18181b";
    ctx.lineWidth = Math.max(1.8, minDim * 0.004);
    traceRoundedRect(ctx, px - pw * 0.5, py - ph * 0.5, pw, ph, ph * 0.5);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = fg;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    fillBidiText(ctx, text, px, py + 1);
    ctx.restore();
  }
}

/**
 * Render the active 3-plane studio environment background (before actors).
 * Supports both built-in offline vector studio sets and allowlisted `bg_plate` artwork.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {{
 *   envType: string,
 *   envCfg?: object,
 *   bundleAssets?: unknown,
 *   width: number,
 *   height: number,
 *   floorY: number,
 *   scale: number,
 *   camera?: object,
 *   localTimeMs: number,
 *   durationMs: number,
 *   accentColor?: string,
 * }} opts
 * @returns {{ envType: string, bgPlateUrl: string | null, bgPlateDrawn: boolean }}
 */
export function renderEnvironmentBackground(ctx, opts) {
  const envType = safeString(opts?.envType, "clean_paper_grid").toLowerCase();
  const hasPreEvaluatedLighting = Boolean(
    opts?.lightingState && typeof opts.lightingState === "object",
  );
  const rawEnvCfg = opts?.envCfg;
  let envCfgSource = rawEnvCfg;
  let rawLightingCfg = null;
  if (rawEnvCfg && typeof rawEnvCfg === "object" && !Array.isArray(rawEnvCfg)) {
    const shallow = Object.create(null);
    for (const key of Object.keys(rawEnvCfg)) {
      if (key === "lighting") {
        if (!hasPreEvaluatedLighting) {
          rawLightingCfg = rawEnvCfg.lighting;
        }
        continue;
      }
      shallow[key] = rawEnvCfg[key];
    }
    envCfgSource = shallow;
  }
  const envCfg = safePlainObject(envCfgSource);
  const w = opts.width;
  const h = opts.height;
  const floorY = opts.floorY;
  const scale = opts.scale;
  const bgShift = computeRelativeParallaxShift(opts.camera || {}, DEPTH_PLANES.BACKGROUND);

  const bgPlateUrl = sanitizePlateAssetUrl(envCfg.bg_plate, opts?.bundleAssets ?? null);
  const bgBlurPx = Number(opts?.camera?.bgBlurPx ?? 0);
  const coc = computeThinLensCoC(DEPTH_PLANES.BACKGROUND, Number(opts?.camera?.focusZ ?? 0));
  const explicitDof = typeof envCfg.dof === "string" ? envCfg.dof.trim().toLowerCase() : "";
  const wantDof = Boolean(
    envCfg.dof === true ||
      explicitDof === "d6" ||
      explicitDof === "d5" ||
      bgBlurPx >= 2 ||
      (opts?.camera?.focusZ !== undefined && Math.abs(Number(opts.camera.focusZ)) > 40 && coc >= 2.2),
  );
  // Monotonic CPU-safe DoF without ctx.filter: D5 (1/4) = mild blur, D6 (1/8) = strong blur!
  const dofTier =
    explicitDof === "d5" || explicitDof === "d6"
      ? explicitDof
      : bgBlurPx >= 5.5 || coc >= 4.0
        ? "d6"
        : "d5";

  let bgPlateDrawn = false;
  const skipBackdrop = Boolean(opts?.skipBackdrop);
  const paintBackdrop = (targetCtx) => {
    bgPlateDrawn = bgPlateUrl ? drawAllowlistedPlate(targetCtx, bgPlateUrl, w, h, bgShift, 1.08) : false;
    if (!bgPlateDrawn) {
      if (envType === "office_desk") {
        drawOfficeDeskBackground(targetCtx, w, h, bgShift, scale, envCfg.time_of_day !== "day");
      } else if (envType === "blueprint_schematic") {
        drawBlueprintSchematic(targetCtx, w, h, bgShift, scale, envCfg);
      } else if (envType === "studio_spotlight") {
        drawStudioSpotlight(targetCtx, w, h, floorY, scale);
      } else if (envType === "paper_document_card") {
        drawPaperStudio(targetCtx, w, h, floorY, scale, true);
      } else if (envType === "dark_hud_stage") {
        drawDarkHudStage(targetCtx, w, h, floorY, scale, opts.accentColor);
      } else if (envType === "split_comic_panel") {
        drawSplitComicPanel(targetCtx, w, h, scale, envCfg);
      } else if (
        !renderExtendedEnvironmentBackground(targetCtx, envType, {
          width: w,
          height: h,
          floorY,
          bgShift,
          scale,
          envCfg,
          localTimeMs: opts.localTimeMs,
          accentColor: opts.accentColor,
        })
      ) {
        drawPaperStudio(targetCtx, w, h, floorY, scale, false);
      }
    }
  };

  let dofApplied = false;
  if (!skipBackdrop) {
    if (wantDof) {
      const dofRes = applyCpuSafeDofPass(ctx, (tctx) => paintBackdrop(tctx), w, h, { tier: dofTier });
      dofApplied = dofRes.applied;
    } else {
      paintBackdrop(ctx);
    }
  }

  let lightingState = hasPreEvaluatedLighting ? opts.lightingState : null;
  if (!lightingState && rawLightingCfg) {
    lightingState = evaluateLightingRig(rawLightingCfg, opts.localTimeMs, opts.durationMs);
  }
  if (lightingState) {
    applyAtmosphericHaze(ctx, w, h, lightingState, DEPTH_PLANES.BACKGROUND);
  }

  if (envType === "office_desk" || Array.isArray(envCfg.kpi_boards)) {
    drawWallKpiBoards(ctx, w, h, scale, envCfg.kpi_boards, opts.localTimeMs, opts.durationMs);
  }
  drawWorldCallouts(ctx, w, h, scale, envCfg, opts.localTimeMs);
  return {
    envType,
    bgPlateUrl,
    bgPlateDrawn,
    dofApplied,
    lightingPreset: lightingState?.id || null,
  };
}

/**
 * Render environment foreground plane (e.g. executive desk overlapping actor lower legs,
 * podcast/courtroom/newsroom rails, or allowlisted foreground keyframe art plate with 1.18x parallax).
 */
export function renderEnvironmentForeground(ctx, opts) {
  const envType = safeString(opts?.envType, "clean_paper_grid").toLowerCase();
  const envCfg = safePlainObject(opts?.envCfg);
  if (envType === "office_desk" && envCfg.desk !== false) {
    drawOfficeDeskForeground(
      ctx,
      opts.width,
      opts.height,
      opts.floorY,
      opts.scale,
      envCfg,
      opts.localTimeMs,
      opts.durationMs,
    );
  } else {
    renderExtendedEnvironmentForeground(ctx, envType, {
      width: opts.width,
      height: opts.height,
      floorY: opts.floorY,
      scale: opts.scale,
      envCfg,
      accentColor: opts.accentColor,
    });
  }
  const fgPlateUrl = sanitizePlateAssetUrl(envCfg.fg_plate, opts?.bundleAssets ?? null);
  const fgShift = computeRelativeParallaxShift(opts?.camera || {}, DEPTH_PLANES.FOREGROUND);
  const fgPlateDrawn = fgPlateUrl
    ? drawAllowlistedPlate(ctx, fgPlateUrl, opts.width, opts.height, fgShift, 1.04)
    : false;
  return { fgPlateUrl, fgPlateDrawn };
}
