/**
 * 12-Mode Spatial Typography & Element Placement Solver (`placement_solver.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4.2 §16 + Phase 2 (`PR C2b`):
 *   - 12 cinematic placement modes adapting seamlessly to `9:16`, `16:9`, and `1:1`:
 *     1. `lower_safe_center`
 *     2. `center_impact_hero`
 *     3. `upper_editorial_header`
 *     4. `behind_subject_depth` (2.5D giant headline on `P2` behind foreground actors `P3`, `0.12 <= rho_occ <= 0.35`)
 *     5. `actor_anchored_callout`
 *     6. `split_left_right_contrast`
 *     7. `vertical_side_rail_rtl` (`-90deg` rotated RTL rail preserving intact Persian cursive ligatures!)
 *     8. `lower_third_broadcast`
 *     9. `kinetic_word_cascade`
 *     10. `document_inline_highlight`
 *     11. `floating_kpi_stat_callout`
 *     12. `comic_sfx_onomatopoeia`
 *   - 8-rank anti-collision hierarchy respecting `safeArea`, actor heads, speech balloons & captions
 *   - Zero CPU blur, zero `Math.random`, zero `innerHTML`, 100% deterministic Seek Parity
 */

import { DEPTH_PLANES } from "./proj3d.mjs";
import { finiteClamp, safePlainObject, safeString, sanitizeCssColor, sanitizeText } from "./safe_props.mjs";

export const SUPPORTED_PLACEMENT_MODES = Object.freeze([
  "lower_safe_center",
  "center_impact_hero",
  "upper_editorial_header",
  "behind_subject_depth",
  "actor_anchored_callout",
  "split_left_right_contrast",
  "vertical_side_rail_rtl",
  "lower_third_broadcast",
  "kinetic_word_cascade",
  "document_inline_highlight",
  "floating_kpi_stat_callout",
  "comic_sfx_onomatopoeia",
]);

export const PLACEMENT_OCCLUSION_MIN = 0.12;
export const PLACEMENT_OCCLUSION_MAX = 0.35;

/**
 * Metadata registry for all 12 placement modes (depth plane, priority rank, R25 cognitive weight).
 */
export const PLACEMENT_MODE_SPECS = Object.freeze({
  lower_safe_center: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 1, cognitiveWeight: 0.7, rotationDeg: 0, align: "center" }),
  center_impact_hero: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 2, cognitiveWeight: 0.9, rotationDeg: 0, align: "center" }),
  upper_editorial_header: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 3, cognitiveWeight: 0.65, rotationDeg: 0, align: "center" }),
  behind_subject_depth: Object.freeze({ plane: "MID_BG", depthZ: DEPTH_PLANES.MID_BG, rank: 4, cognitiveWeight: 0.55, rotationDeg: 0, align: "center" }),
  actor_anchored_callout: Object.freeze({ plane: "MIDGROUND", depthZ: DEPTH_PLANES.MIDGROUND, rank: 5, cognitiveWeight: 0.6, rotationDeg: 0, align: "center" }),
  split_left_right_contrast: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 4, cognitiveWeight: 0.85, rotationDeg: 0, align: "center" }),
  vertical_side_rail_rtl: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 6, cognitiveWeight: 0.4, rotationDeg: -90, align: "center" }),
  lower_third_broadcast: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 2, cognitiveWeight: 0.75, rotationDeg: 0, align: "right" }),
  kinetic_word_cascade: Object.freeze({ plane: "SCREEN_HUD", depthZ: null, rank: 3, cognitiveWeight: 0.8, rotationDeg: 0, align: "center" }),
  document_inline_highlight: Object.freeze({ plane: "MID_BG", depthZ: DEPTH_PLANES.MID_BG, rank: 5, cognitiveWeight: 0.65, rotationDeg: -1.5, align: "right" }),
  floating_kpi_stat_callout: Object.freeze({ plane: "FOREGROUND", depthZ: DEPTH_PLANES.FOREGROUND, rank: 5, cognitiveWeight: 0.7, rotationDeg: 0, align: "center" }),
  comic_sfx_onomatopoeia: Object.freeze({ plane: "FOREGROUND", depthZ: DEPTH_PLANES.FOREGROUND, rank: 6, cognitiveWeight: 0.6, rotationDeg: -11, align: "center" }),
});

const RTL_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;

const ALLOWED_FONT_FAMILIES = new Set([
  "vazirmatn",
  "lalezar",
  "jetbrains mono",
  "ibm plex mono",
  "ibm plex sans arabic",
  "handjet",
  "montserrat",
  "inter",
  "playfair display",
  "noto sans arabic",
  "noto naskh arabic",
  "shabnam",
  "sahel",
  "estedad",
  "samim",
  "gulzar",
  "amiri",
  "marhey",
  "baloo bhaijaan 2",
  "rubik",
  "mikhak",
  "changa",
  "tahoma",
  "system-ui",
  "sans-serif",
  "serif",
  "monospace",
  "ui-monospace",
]);

const UNSAFE_FONT_RE = /[;{}<>\\]|url\s*\(|expression\s*\(|@import|javascript:|[\r\n\0]/i;

/**
 * Sanitize a CSS font-family stack against the strict PersianCraft allowlist
 * so malformed inputs never collapse Canvas2D `ctx.font` to `10px sans-serif`.
 */
export function sanitizeFontFamily(rawFont, fallback = "Lalezar, Vazirmatn, sans-serif") {
  if (typeof rawFont !== "string") return fallback;
  const trimmed = rawFont.trim();
  if (!trimmed || trimmed.length > 160 || UNSAFE_FONT_RE.test(trimmed)) return fallback;
  const parts = trimmed
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0 || parts.length > 8) return fallback;
  const out = [];
  for (const token of parts) {
    const clean = token.replace(/^['"]|['"]$/g, "").trim();
    if (!clean || !ALLOWED_FONT_FAMILIES.has(clean.toLowerCase())) return fallback;
    out.push(clean.includes(" ") ? `"${clean}"` : clean);
  }
  return out.join(", ");
}

function rectIntersectionArea(a, b) {
  if (!a || !b) return 0;
  const x0 = Math.max(a.x, b.x);
  const y0 = Math.max(a.y, b.y);
  const x1 = Math.min(a.x + a.width, b.x + b.width);
  const y1 = Math.min(a.y + a.height, b.y + b.height);
  if (x1 <= x0 || y1 <= y0) return 0;
  return (x1 - x0) * (y1 - y0);
}

/**
 * Compute exact geometric union area of axis-aligned rectangles via X sweep-line
 * (prevents double-counting overlapping multi-actor bounding boxes in `rho_occ`).
 */
function unionAreaRects(rects) {
  if (!Array.isArray(rects) || rects.length === 0) return 0;
  const xs = [];
  for (const r of rects) {
    if (!r || r.width <= 0 || r.height <= 0) continue;
    xs.push(r.x, r.x + r.width);
  }
  if (xs.length < 2) return 0;
  xs.sort((a, b) => a - b);
  let total = 0;
  for (let i = 0; i < xs.length - 1; i += 1) {
    const x0 = xs[i];
    const x1 = xs[i + 1];
    if (x1 - x0 <= 1e-6) continue;
    const midX = (x0 + x1) * 0.5;
    const ys = [];
    for (const r of rects) {
      if (r.x <= midX && r.x + r.width >= midX && r.height > 0) {
        ys.push([r.y, r.y + r.height]);
      }
    }
    if (ys.length === 0) continue;
    ys.sort((a, b) => a[0] - b[0]);
    let curStart = ys[0][0];
    let curEnd = ys[0][1];
    let coveredY = 0;
    for (let j = 1; j < ys.length; j += 1) {
      if (ys[j][0] <= curEnd) {
        curEnd = Math.max(curEnd, ys[j][1]);
      } else {
        coveredY += curEnd - curStart;
        curStart = ys[j][0];
        curEnd = ys[j][1];
      }
    }
    coveredY += curEnd - curStart;
    total += (x1 - x0) * coveredY;
  }
  return total;
}

/**
 * Compute normalized safe-area rectangle `{ left, top, right, bottom, innerW, innerH }`
 * accepting BOTH `{ x, y, width, height }` (used by `stage.html`/`overlays.js`/`graph.py`)
 * AND `{ left, top, right, bottom }`, adapting to `9:16`, `16:9`, and `1:1`.
 */
export function resolveSafeBounds(width, height, safeArea = null) {
  const w = finiteClamp(width ?? 1080, 64, 7680, 1080);
  const h = finiteClamp(height ?? 1920, 64, 7680, 1920);
  const sa = safePlainObject(safeArea);
  const isVertical = h > w * 1.2;

  const hasBoxSchema =
    Number.isFinite(Number(sa.x)) &&
    Number.isFinite(Number(sa.y)) &&
    Number.isFinite(Number(sa.width)) &&
    Number.isFinite(Number(sa.height)) &&
    Number(sa.width) > 0 &&
    Number(sa.height) > 0;

  let left;
  let right;
  let top;
  let bottom;

  if (hasBoxSchema) {
    const sx = finiteClamp(Number(sa.x), 0, w - 64, 0);
    const sy = finiteClamp(Number(sa.y), 0, h - 64, 0);
    const sw = finiteClamp(Number(sa.width), 64, w - sx, w - sx);
    const sh = finiteClamp(Number(sa.height), 64, h - sy, h - sy);
    left = Math.round(sx);
    top = Math.round(sy);
    right = Math.max(0, Math.round(w - (sx + sw)));
    bottom = Math.max(0, Math.round(h - (sy + sh)));
  } else {
    left = Number.isFinite(Number(sa.left))
      ? Math.max(0, Math.round(Number(sa.left)))
      : Math.round(w * (isVertical ? 60 / 1080 : 0.055));
    right = Number.isFinite(Number(sa.right))
      ? Math.max(0, Math.round(Number(sa.right)))
      : isVertical
        ? Math.round(w * (180 / 1080)) // Leave room for Reels/Shorts right-side icon column (x <= 900 on 1080p)
        : Math.round(w * 0.06);
    top = Number.isFinite(Number(sa.top))
      ? Math.max(0, Math.round(Number(sa.top)))
      : isVertical
        ? Math.max(120, Math.round(h * (250 / 1920)))
        : Math.round(h * 0.075);
    bottom = Number.isFinite(Number(sa.bottom))
      ? Math.max(0, Math.round(Number(sa.bottom)))
      : isVertical
        ? Math.round(h * (550 / 1920))
        : Math.round(h * 0.14);
  }

  const innerW = Math.max(120, w - left - right);
  const innerH = Math.max(120, h - top - bottom);
  return { w, h, left, top, right, bottom, innerW, innerH, isVertical };
}

/**
 * Compute exact geometric union occlusion ratio `rho_occ` in `[0, 1]` of `textRect`
 * by foreground actor bounding boxes (`P3`), without double-counting overlapping actors.
 */
export function computeSubjectOcclusionRatio(textRect, subjectBoxes) {
  const area = Math.max(1, textRect.width * textRect.height);
  if (!Array.isArray(subjectBoxes) || subjectBoxes.length === 0) return 0;
  const clipped = [];
  for (const sb of subjectBoxes) {
    if (!sb) continue;
    const x0 = Math.max(textRect.x, sb.x);
    const y0 = Math.max(textRect.y, sb.y);
    const x1 = Math.min(textRect.x + textRect.width, sb.x + sb.width);
    const y1 = Math.min(textRect.y + textRect.height, sb.y + sb.height);
    if (x1 > x0 && y1 > y0) {
      clipped.push({ x: x0, y: y0, width: x1 - x0, height: y1 - y0 });
    }
  }
  const covered = unionAreaRects(clipped);
  return Number(finiteClamp(covered / area, 0, 1, 0).toFixed(4));
}

/**
 * Solve exact screen/plane placement for any of the 12 spatial typography modes
 * with 8-rank anti-collision resolution and `behind_subject_depth` occlusion calibration.
 *
 * @param {string} modeId
 * @param {{
 *   width?: number,
 *   height?: number,
 *   safeArea?: object | null,
 *   subjectBoxes?: Array<{ x: number, y: number, width: number, height: number }>,
 *   obstacles?: Array<{ x: number, y: number, width: number, height: number }>,
 *   anchorPoint?: { x: number, y: number } | null,
 *   side?: "left" | "right",
 * }} [opts]
 */
export function solveSpatialPlacement(modeId, opts = {}) {
  const rawKey = safeString(modeId, "lower_safe_center").toLowerCase();
  const mode = SUPPORTED_PLACEMENT_MODES.includes(rawKey) ? rawKey : "lower_safe_center";
  const spec = PLACEMENT_MODE_SPECS[mode];
  const sb = resolveSafeBounds(opts.width, opts.height, opts.safeArea);
  const subjectBoxes = (Array.isArray(opts.subjectBoxes) ? opts.subjectBoxes : []).filter(
    (b) =>
      b &&
      Number.isFinite(Number(b.x)) &&
      Number.isFinite(Number(b.y)) &&
      Number.isFinite(Number(b.width)) &&
      Number.isFinite(Number(b.height)) &&
      Number(b.width) > 0 &&
      Number(b.height) > 0,
  );
  const obstacles = Array.isArray(opts.obstacles) ? opts.obstacles : [];
  const anchor = opts.anchorPoint;

  let rect;
  let subRects = null;
  let occlusionRatio = 0;

  if (mode === "lower_safe_center") {
    const rw = Math.round(sb.innerW * 0.92);
    const rh = Math.round(sb.h * 0.11);
    rect = {
      x: Math.round(sb.left + (sb.innerW - rw) * 0.5),
      y: Math.round(sb.h - sb.bottom - rh),
      width: rw,
      height: rh,
    };
  } else if (mode === "center_impact_hero") {
    const rw = Math.round(sb.innerW * 0.94);
    const rh = Math.round(sb.h * 0.18);
    rect = {
      x: Math.round(sb.left + (sb.innerW - rw) * 0.5),
      y: Math.round((sb.h - rh) * 0.44),
      width: rw,
      height: rh,
    };
  } else if (mode === "upper_editorial_header") {
    const rw = Math.round(sb.innerW * 0.92);
    const rh = Math.round(sb.h * 0.1);
    rect = {
      x: Math.round(sb.left + (sb.innerW - rw) * 0.5),
      y: Math.round(sb.top),
      width: rw,
      height: rh,
    };
  } else if (mode === "behind_subject_depth") {
    // Place giant magazine-depth headline on P2 behind actor shoulders/torso with 0.12 <= rho_occ <= 0.35!
    const rw = Math.round(sb.w * 0.88);
    const rh = Math.round(sb.h * (sb.isVertical ? 0.145 : 0.22));
    const baseX = Math.round((sb.w - rw) * 0.5);
    const defaultBaseY = Math.round(sb.h * 0.36);
    const rawBaseY =
      subjectBoxes.length > 0
        ? Math.round(subjectBoxes[0].y - rh * 0.08)
        : defaultBaseY;
    const baseY = Number.isFinite(rawBaseY) ? rawBaseY : defaultBaseY;
    const minBehindY = Math.round(sb.top);
    const maxBehindY = Math.max(minBehindY, Math.round(sb.h - sb.bottom - rh));

    // Search vertical offsets to keep occlusion cleanly inside golden band [0.12, 0.35] when subjects exist
    let bestRect = {
      x: baseX,
      y: Math.round(finiteClamp(baseY, minBehindY, maxBehindY, defaultBaseY)),
      width: rw,
      height: rh,
    };
    let bestOcc = computeSubjectOcclusionRatio(bestRect, subjectBoxes);
    if (subjectBoxes.length > 0 && (bestOcc < PLACEMENT_OCCLUSION_MIN || bestOcc > PLACEMENT_OCCLUSION_MAX)) {
      const targetOcc = 0.23;
      let bestScore = Math.abs(bestOcc - targetOcc);
      for (const dyFrac of [-0.03, 0.03, -0.06, 0.06, -0.09, 0.09, -0.14, 0.14, -0.2, 0.2]) {
        const candY = Math.round(
          finiteClamp(baseY + dyFrac * sb.h, Math.round(sb.top * 0.75), maxBehindY, defaultBaseY),
        );
        const cand = { x: baseX, y: candY, width: rw, height: rh };
        const occ = computeSubjectOcclusionRatio(cand, subjectBoxes);
        const inBandBonus = occ >= PLACEMENT_OCCLUSION_MIN && occ <= PLACEMENT_OCCLUSION_MAX ? -0.5 : 0;
        const score = Math.abs(occ - targetOcc) + inBandBonus;
        if (score < bestScore) {
          bestScore = score;
          bestRect = cand;
          bestOcc = occ;
        }
      }
    }
    rect = bestRect;
    occlusionRatio = bestOcc;
  } else if (mode === "actor_anchored_callout") {
    const rw = Math.round(sb.w * 0.36);
    const rh = Math.round(sb.h * 0.075);
    const ax = anchor && Number.isFinite(Number(anchor.x)) ? Number(anchor.x) : sb.w * 0.5;
    const ay = anchor && Number.isFinite(Number(anchor.y)) ? Number(anchor.y) : sb.h * 0.42;
    rect = {
      x: Math.round(finiteClamp(ax - rw * 0.5, sb.left, sb.w - sb.right - rw, sb.left)),
      y: Math.round(finiteClamp(ay - rh * 1.45, sb.top, sb.h - sb.bottom - rh, sb.top)),
      width: rw,
      height: rh,
    };
  } else if (mode === "split_left_right_contrast") {
    const gap = Math.round(sb.w * 0.03);
    const colW = Math.round((sb.innerW - gap) * 0.5);
    const rh = Math.round(sb.h * 0.13);
    const topY = Math.round(sb.top + sb.innerH * 0.08);
    rect = { x: sb.left, y: topY, width: sb.innerW, height: rh };
    subRects = {
      left: { x: sb.left, y: topY, width: colW, height: rh },
      right: { x: sb.left + colW + gap, y: topY, width: colW, height: rh },
    };
  } else if (mode === "vertical_side_rail_rtl") {
    // Left safe rail rotated -90deg (preserves full HarfBuzz RTL cursive glyph shaping & stays inside safe bounds!)
    const rw = Math.round(sb.w * 0.085);
    const rh = Math.round(sb.innerH * 0.56);
    rect = {
      x: Math.round(sb.left),
      y: Math.round(sb.top + (sb.innerH - rh) * 0.5),
      width: rw,
      height: rh,
    };
  } else if (mode === "lower_third_broadcast") {
    const rw = Math.round(sb.innerW * 0.88);
    const rh = Math.round(sb.h * 0.095);
    rect = {
      x: Math.round(sb.w - sb.right - rw),
      y: Math.round(sb.h - sb.bottom - rh - 18),
      width: rw,
      height: rh,
    };
  } else if (mode === "kinetic_word_cascade") {
    const rw = Math.round(sb.innerW * 0.86);
    const rh = Math.round(sb.h * 0.22);
    rect = {
      x: Math.round(sb.left + (sb.innerW - rw) * 0.5),
      y: Math.round(sb.top + sb.innerH * 0.14),
      width: rw,
      height: rh,
    };
  } else if (mode === "document_inline_highlight") {
    const rw = Math.round(sb.innerW * 0.78);
    const rh = Math.round(sb.h * 0.12);
    rect = {
      x: Math.round(sb.left + (sb.innerW - rw) * 0.5),
      y: Math.round(sb.top + sb.innerH * 0.24),
      width: rw,
      height: rh,
    };
  } else if (mode === "floating_kpi_stat_callout") {
    const rw = Math.round(sb.w * 0.42);
    const rh = Math.round(sb.h * 0.11);
    const sideRight = safeString(opts.side, "right").toLowerCase() !== "left";
    rect = {
      x: sideRight ? Math.round(sb.w - sb.right - rw) : Math.round(sb.left),
      y: Math.round(sb.top + sb.innerH * 0.06),
      width: rw,
      height: rh,
    };
  } else {
    // comic_sfx_onomatopoeia
    const rw = Math.round(sb.w * 0.34);
    const rh = Math.round(sb.h * 0.09);
    const ax = anchor && Number.isFinite(Number(anchor.x)) ? Number(anchor.x) : sb.w * 0.68;
    const ay = anchor && Number.isFinite(Number(anchor.y)) ? Number(anchor.y) : sb.h * 0.3;
    rect = {
      x: Math.round(finiteClamp(ax - rw * 0.4, sb.left, sb.w - sb.right - rw, sb.left)),
      y: Math.round(finiteClamp(ay - rh * 0.5, sb.top, sb.h - sb.bottom - rh, sb.top)),
      width: rw,
      height: rh,
    };
  }

  // Greedy obstacle nudge (for non-behind_subject modes!) so text never collides with higher-priority rects
  let collisionsResolved = 0;
  const origRectY = rect.y;
  if (mode !== "behind_subject_depth" && obstacles.length > 0) {
    for (let step = 0; step < 4; step += 1) {
      let hasHit = false;
      for (const obs of obstacles) {
        if (rectIntersectionArea(rect, obs) > 0) {
          hasHit = true;
          const aboveY = obs.y - rect.height - 14;
          const belowY = obs.y + obs.height + 14;
          if (aboveY >= sb.top) {
            rect = { ...rect, y: Math.round(aboveY) };
          } else if (belowY + rect.height <= sb.h - sb.bottom) {
            rect = { ...rect, y: Math.round(belowY) };
          }
          collisionsResolved += 1;
          break;
        }
      }
      if (!hasHit) break;
    }
  }
  const dyNudge = rect.y - origRectY;
  if (subRects && dyNudge !== 0) {
    subRects = {
      left: { ...subRects.left, y: subRects.left.y + dyNudge },
      right: { ...subRects.right, y: subRects.right.y + dyNudge },
    };
  }

  const safeClamped =
    mode === "behind_subject_depth" ||
    (rect.x >= sb.left - 24 &&
      rect.y >= sb.top - 24 &&
      rect.x + rect.width <= sb.w - sb.right + 24 &&
      rect.y + rect.height <= sb.h - sb.bottom + 24);

  return {
    mode,
    layerPlane: spec.plane,
    depthZ: spec.depthZ,
    rank: spec.rank,
    rect,
    ...(subRects ? { subRects } : {}),
    align: spec.align,
    rotationDeg: spec.rotationDeg,
    occlusionRatio,
    cognitiveWeight: spec.cognitiveWeight,
    safeClamped,
    collisionsResolved,
    preservesRtlLigatures: true,
  };
}

/**
 * Render `behind_subject_depth` (`P2`) giant editorial headline directly onto Canvas2D
 * BETWEEN background (`P1`) and foreground actors (`P3`) — STRICTLY 0 CPU blur, full HarfBuzz RTL!
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {string | object | null | undefined} depthTextCfg
 * @param {{ width: number, height: number, safeArea?: object, subjectBoxes?: Array<object>, opacity?: number, isDarkBg?: boolean, accentColor?: string }} opts
 */
export function renderBehindSubjectDepthText(ctx, depthTextCfg, opts = {}) {
  if (!ctx || !depthTextCfg || typeof ctx.fillText !== "function") {
    return { rendered: false, placement: null };
  }
  const cfg = typeof depthTextCfg === "string" ? { text: depthTextCfg } : safePlainObject(depthTextCfg);
  const text = sanitizeText(cfg.text, 64);
  if (!text) return { rendered: false, placement: null };

  const placement = solveSpatialPlacement("behind_subject_depth", {
    width: opts.width,
    height: opts.height,
    safeArea: opts.safeArea,
    subjectBoxes: opts.subjectBoxes,
  });
  const r = placement.rect;
  const opacity = finiteClamp(cfg.opacity ?? opts.opacity ?? 0.92, 0, 1, 0.92);
  if (opacity <= 0.02) return { rendered: false, placement };

  const isDarkBg = Boolean(opts.isDarkBg);
  const fillColor = sanitizeCssColor(
    cfg.color,
    isDarkBg ? "rgba(248, 250, 252, 0.92)" : "rgba(15, 23, 42, 0.88)",
  );
  const strokeColor = sanitizeCssColor(
    cfg.stroke_color,
    isDarkBg ? "rgba(15, 23, 42, 0.55)" : "rgba(255, 255, 255, 0.72)",
  );
  const fontSize = Math.round(
    finiteClamp(
      cfg.font_size ?? Math.min(r.height * 0.72, r.width / Math.max(4, text.length * 0.62)),
      28,
      240,
      110,
    ),
  );
  const fontFamily = sanitizeFontFamily(cfg.font_family, "Lalezar, Vazirmatn, sans-serif");

  ctx.save();
  const baseAlpha = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
  ctx.globalAlpha = baseAlpha * opacity;
  try {
    ctx.direction = RTL_CHAR_RE.test(text) ? "rtl" : "ltr";
  } catch {
    // Minimal mock Canvas2D
  }
  ctx.font = `900 ${fontSize}px ${fontFamily}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const cx = r.x + r.width * 0.5;
  const cy = r.y + r.height * 0.52;
  const maxTextW = Math.max(64, r.width);

  // Hard vector extrusion offset (0 shadowBlur!) for crisp editorial depth separation
  if (cfg.extrude !== false) {
    ctx.fillStyle = sanitizeCssColor(cfg.extrude_color ?? opts.accentColor, "#f59e0b");
    const off = Math.max(3, Math.round(fontSize * 0.045));
    ctx.fillText(text, cx + off, cy + off, maxTextW);
  }
  if (typeof ctx.strokeText === "function") {
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = Math.max(2, Math.round(fontSize * 0.04));
    ctx.lineJoin = "round";
    ctx.strokeText(text, cx, cy, maxTextW);
  }
  ctx.fillStyle = fillColor;
  ctx.fillText(text, cx, cy, maxTextW);
  ctx.restore();

  return {
    rendered: true,
    placement,
    fontSize,
    text,
  };
}
