/**
 * Post-Camera Screen-Space RTL Speech Balloon Solver & Renderer (`balloon_solver.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 7.5 (`PR C2b`):
 *   - Lives in `#sc-balloon-layer` strictly OUTSIDE camera zoom/rotate transforms (never tilts or scales wildly!)
 *   - Anchors to `restHeadCenter` (ZERO breathing oscillation jitter!)
 *   - Clamps strictly inside `safeArea` (`y >= 250px` on 9:16 universal, above bottom RTL captions)
 *   - Greedy 8-slot AABB collision avoidance against actor heads, caption pills, and other balloons (`<= 4`)
 *   - Non-intersecting curved SVG speech tail rendered via `document.createElementNS` (STRICTLY 0 `innerHTML`!)
 */

import { resolveSafeBounds } from "./placement_solver.mjs";
import {
  LIMITS,
  appendBidiTextSafe,
  finiteClamp,
  safePlainObject,
  safeString,
  sanitizeCssColor,
  sanitizeText,
} from "./safe_props.mjs";

export const BALLOON_MAX_COUNT = Math.min(4, LIMITS.MAX_SPEECH_BUBBLES || 4);
export const ALLOWED_BALLOON_STYLES = Object.freeze(["speech", "thought", "shout", "whisper"]);
const ALLOWED_BALLOON_STYLE_SET = new Set(ALLOWED_BALLOON_STYLES);

const SVG_NS = "http://www.w3.org/2000/svg";

/**
 * Liang-Barsky segment-vs-AABB intersection check to prevent curved tails from spearing
 * straight through another balloon or actor face.
 */
function segmentIntersectsRect(p0, p1, box, pad = 2) {
  if (!p0 || !p1 || !box) return false;
  const minX = box.x - pad;
  const maxX = box.x + box.width + pad;
  const minY = box.y - pad;
  const maxY = box.y + box.height + pad;
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  let t0 = 0;
  let t1 = 1;
  const edges = [
    [-dx, p0.x - minX],
    [dx, maxX - p0.x],
    [-dy, p0.y - minY],
    [dy, maxY - p0.y],
  ];
  for (const [p, q] of edges) {
    if (Math.abs(p) < 1e-8) {
      if (q < 0) return false;
    } else {
      const r = q / p;
      if (p < 0) {
        if (r > t1) return false;
        if (r > t0) t0 = r;
      } else {
        if (r < t0) return false;
        if (r < t1) t1 = r;
      }
    }
  }
  return t0 <= t1;
}

/**
 * Compute AABB intersection area between two `{ x, y, width, height }` rectangles.
 */
function rectOverlapArea(a, b, pad = 0) {
  if (!a || !b) return 0;
  const x0 = Math.max(a.x - pad, b.x - pad);
  const y0 = Math.max(a.y - pad, b.y - pad);
  const x1 = Math.min(a.x + a.width + pad, b.x + b.width + pad);
  const y1 = Math.min(a.y + a.height + pad, b.y + b.height + pad);
  if (x1 <= x0 || y1 <= y0) return 0;
  return (x1 - x0) * (y1 - y0);
}

/**
 * Estimate RTL speech balloon box dimensions deterministically without DOM layout thrashing.
 * Accounts for exact DOM padding/border (`42px`) and clamps max height cleanly (`<= 6` lines).
 */
function estimateBalloonBox(text, width, innerW = width) {
  const len = Math.max(2, String(text || "").length);
  const maxW = Math.round(Math.min(width * 0.34, innerW * 0.44, 360));
  const minW = Math.round(Math.min(width * 0.22, innerW * 0.28, 200));
  const charW = width >= 900 ? 14.8 : 11.5;
  const rawW = len * charW + 46;
  const bw = Math.round(finiteClamp(rawW, Math.min(minW, maxW), maxW, Math.min(minW, maxW)));
  const charsPerLine = Math.max(8, Math.floor((bw - 44) / charW));
  const lines = Math.min(6, Math.max(1, Math.ceil(len / charsPerLine)));
  const lineH = width >= 900 ? 36 : 28;
  const bh = Math.round(lines * lineH + 30);
  return { bw, bh, lines, lineH };
}

/**
 * Compute non-intersecting curved SVG quadratic path from the balloon edge nearest to `anchor`
 * (supporting top, bottom, left & right exits!) stopping cleanly outside `headR * 1.15`.
 */
export function buildCurvedBalloonTailPath(rect, anchor, headR) {
  const cx = rect.x + rect.width * 0.5;
  const cy = rect.y + rect.height * 0.5;
  const ax = Number(anchor.x);
  const ay = Number(anchor.y);
  const dx = ax - cx;
  const dy = ay - cy;
  const dist = Math.hypot(dx, dy);
  const r = Math.max(16, Number(headR || 44));

  // Target point stops cleanly outside head outline (`r * 1.15`) so tail never stabs face
  const stopDist = Math.max(8, dist - r * 1.15);
  const ux = dist > 1e-4 ? dx / dist : 0;
  const uy = dist > 1e-4 ? dy / dist : 1;
  const tipX = cx + ux * stopDist;
  const tipY = cy + uy * stopDist;

  // Choose left/right side exit when balloon sits horizontally beside the head (`mid_left`/`mid_right`)
  const useSideEdge = Math.abs(dx) > Math.abs(dy) * 1.2 && Math.abs(dx) > rect.width * 0.52;
  if (useSideEdge) {
    const edgeX = dx >= 0 ? rect.x + rect.width - 2 : rect.x + 2;
    const edgeY = finiteClamp(ay, rect.y + 18, rect.y + rect.height - 18, cy);
    const baseHalf = Math.min(12, rect.height * 0.16);
    const b1y = finiteClamp(edgeY - baseHalf, rect.y + 10, rect.y + rect.height - 10, edgeY);
    const b2y = finiteClamp(edgeY + baseHalf, rect.y + 10, rect.y + rect.height - 10, edgeY);
    const ctrlX = (edgeX + tipX) * 0.5;
    const ctrlY = (edgeY + tipY) * 0.5 + (dy >= 0 ? -10 : 10);
    return {
      d: `M ${edgeX.toFixed(1)} ${b1y.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${tipX.toFixed(1)} ${tipY.toFixed(1)} Q ${ctrlX.toFixed(1)} ${(ctrlY + (b2y - b1y) * 0.35).toFixed(1)} ${edgeX.toFixed(1)} ${b2y.toFixed(1)} Z`,
      tip: { x: Number(tipX.toFixed(1)), y: Number(tipY.toFixed(1)) },
      origin: { x: Number(edgeX.toFixed(1)), y: Number(edgeY.toFixed(1)) },
    };
  }

  // Top/bottom edge exit
  const edgeX = finiteClamp(ax, rect.x + 22, rect.x + rect.width - 22, cx);
  const edgeY = ay >= cy ? rect.y + rect.height - 2 : rect.y + 2;
  const baseHalf = Math.min(14, rect.width * 0.08);
  const b1x = finiteClamp(edgeX - baseHalf, rect.x + 12, rect.x + rect.width - 12, edgeX);
  const b2x = finiteClamp(edgeX + baseHalf, rect.x + 12, rect.x + rect.width - 12, edgeX);
  const ctrlX = (edgeX + tipX) * 0.5 + (dx >= 0 ? -12 : 12);
  const ctrlY = (edgeY + tipY) * 0.5;

  return {
    d: `M ${b1x.toFixed(1)} ${edgeY.toFixed(1)} Q ${ctrlX.toFixed(1)} ${ctrlY.toFixed(1)} ${tipX.toFixed(1)} ${tipY.toFixed(1)} Q ${(ctrlX + (b2x - b1x) * 0.35).toFixed(1)} ${ctrlY.toFixed(1)} ${b2x.toFixed(1)} ${edgeY.toFixed(1)} Z`,
    tip: { x: Number(tipX.toFixed(1)), y: Number(tipY.toFixed(1)) },
    origin: { x: Number(edgeX.toFixed(1)), y: Number(edgeY.toFixed(1)) },
  };
}

/**
 * Pure 8-slot greedy AABB collision solver for post-camera RTL speech balloons.
 *
 * @param {Array<object>} balloons
 * @param {Record<string, { restHeadCenter?: {x:number,y:number}, headCenter?: {x:number,y:number}, headRadius?: number }>} actorAnchors
 * @param {{ width: number, height: number, safeArea?: object, captionRect?: object | null, obstacles?: Array<object> }} opts
 */
export function solveBalloonPlacements(balloons, actorAnchors, opts = {}) {
  if (!Array.isArray(balloons) || balloons.length === 0) return [];
  const sb = resolveSafeBounds(opts.width ?? 1080, opts.height ?? 1920, opts.safeArea);
  const width = sb.w;
  const height = sb.h;

  // Enforce exact normalized safe bounds (supports BOTH {x,y,width,height} and {left,top,right,bottom}!)
  const minY = Math.max(sb.top, height >= 1600 ? 250 : Math.round(height * 0.06));
  const minX = Math.max(16, sb.left);
  const maxX = Math.max(minX + 180, width - sb.right);
  const rawCaptionRect =
    opts.captionRect &&
    Number.isFinite(Number(opts.captionRect.y)) &&
    Number.isFinite(Number(opts.captionRect.height)) &&
    Number(opts.captionRect.height) > 0
      ? {
          x: Number.isFinite(Number(opts.captionRect.x)) ? Number(opts.captionRect.x) : minX,
          y: Number(opts.captionRect.y),
          width: Number.isFinite(Number(opts.captionRect.width))
            ? Number(opts.captionRect.width)
            : maxX - minX,
          height: Number(opts.captionRect.height),
        }
      : null;
  const captionTop = rawCaptionRect ? rawCaptionRect.y - 16 : height - sb.bottom;
  const maxY = Math.max(minY + 110, Math.min(height - sb.bottom, captionTop));

  // Build head obstacle AABBs from all anchored actors
  const headObstacles = [];
  if (actorAnchors && typeof actorAnchors === "object") {
    for (const [k, m] of Object.entries(actorAnchors)) {
      if (k === "__default" || !m) continue;
      const hc = m.restHeadCenter || m.headCenter;
      if (!hc || !Number.isFinite(Number(hc.x))) continue;
      const r = Math.max(24, Number(m.headRadius || 48));
      headObstacles.push({
        x: hc.x - r * 1.15,
        y: hc.y - r * 1.2,
        width: r * 2.3,
        height: r * 2.35,
      });
    }
  }
  const extraObstacles = Array.isArray(opts.obstacles) ? opts.obstacles : [];
  const captionObstacles = rawCaptionRect ? [rawCaptionRect] : [];

  const capped = balloons.slice(0, BALLOON_MAX_COUNT);
  const placedRects = [];
  const placements = [];

  for (let i = 0; i < capped.length; i += 1) {
    const b = safePlainObject(capped[i]);
    const text = sanitizeText(b.text, LIMITS.MAX_TEXT_LEN);
    if (!text) continue;
    const actorId = safeString(b.actor_id, "");
    const anchorRec =
      (actorAnchors && actorId && actorAnchors[actorId]) ||
      (actorAnchors && actorAnchors.__default) || {
        restHeadCenter: { x: width * 0.5, y: height * 0.45 },
        headRadius: Math.min(width, height) * 0.08,
      };
    // STRICTLY prefer `restHeadCenter` so speech balloons have ZERO breathing jitter!
    const anchor = anchorRec.restHeadCenter || anchorRec.headCenter || { x: width * 0.5, y: height * 0.45 };
    const headR = Math.max(20, Number(anchorRec.headRadius || 48));
    const { bw, bh } = estimateBalloonBox(text, width, sb.innerW);

    // 8+ candidate slots ordered by visual clarity (prefers clean nearby speech tails!)
    const obsTopY = extraObstacles.reduce(
      (minTop, o) => (o && Number.isFinite(Number(o.y)) ? Math.min(minTop, Number(o.y)) : minTop),
      Infinity,
    );
    const candidates = [
      { slot: "top_center", x: anchor.x - bw * 0.5, y: anchor.y - headR * 1.45 - bh },
      { slot: "top_right", x: anchor.x + headR * 0.35, y: anchor.y - headR * 1.35 - bh },
      { slot: "top_left", x: anchor.x - headR * 0.35 - bw, y: anchor.y - headR * 1.35 - bh },
      { slot: "crown_high", x: anchor.x - bw * 0.5, y: anchor.y - headR * 2.35 - bh },
      ...(Number.isFinite(obsTopY)
        ? [{ slot: "above_obstacle", x: anchor.x - bw * 0.5, y: obsTopY - bh - 22 }]
        : []),
      { slot: "stagger_above", x: anchor.x - bw * 0.5, y: anchor.y - headR * 3.1 - bh },
      { slot: "mid_right", x: anchor.x + headR * 1.3, y: anchor.y - bh * 0.55 },
      { slot: "mid_left", x: anchor.x - headR * 1.3 - bw, y: anchor.y - bh * 0.55 },
      { slot: "upper_far_right", x: maxX - bw, y: minY + 8 },
      { slot: "upper_far_left", x: minX, y: minY + 8 },
    ];

    let best = null;
    for (let cIdx = 0; cIdx < candidates.length; cIdx += 1) {
      const c = candidates[cIdx];
      const clampedX = finiteClamp(c.x, minX, Math.max(minX, maxX - bw), minX);
      const clampedY = finiteClamp(c.y, minY, Math.max(minY, maxY - bh), minY);
      const rect = { x: Math.round(clampedX), y: Math.round(clampedY), width: bw, height: bh };

      const tailDist = Math.hypot(rect.x + bw * 0.5 - anchor.x, rect.y + bh - anchor.y);
      let penalty =
        cIdx * 16 + Math.hypot(rect.x - c.x, rect.y - c.y) * 1.2 + tailDist * 0.42;
      let actualOverlapArea = 0;
      for (const hBox of headObstacles) {
        const ov = rectOverlapArea(rect, hBox, 8);
        actualOverlapArea += rectOverlapArea(rect, hBox, 0);
        penalty += ov * 6.0;
      }
      for (const pBox of placedRects) {
        const ov = rectOverlapArea(rect, pBox, 6);
        actualOverlapArea += rectOverlapArea(rect, pBox, 0);
        penalty += ov * 10.0;
      }
      for (const capBox of captionObstacles) {
        const ov = rectOverlapArea(rect, capBox, 8);
        actualOverlapArea += rectOverlapArea(rect, capBox, 0);
        penalty += ov * 12.0;
      }
      for (const obs of extraObstacles) {
        const ov = rectOverlapArea(rect, obs, 6);
        actualOverlapArea += rectOverlapArea(rect, obs, 0);
        penalty += ov * 8.0;
      }

      // Strongly penalize tails spearing straight through previously placed sibling balloons
      const candTail = buildCurvedBalloonTailPath(rect, anchor, headR);
      for (const pBox of placedRects) {
        if (segmentIntersectsRect(candTail.origin, candTail.tip, pBox, 2)) {
          penalty += 18000;
        }
      }

      if (!best || penalty < best.penalty) {
        best = { slot: c.slot, rect, penalty, actualOverlapArea, tail: candTail };
      }
    }

    const chosen = best || {
      slot: "top_center",
      rect: { x: Math.round(minX), y: Math.round(minY), width: bw, height: bh },
      penalty: 0,
      actualOverlapArea: 0,
      tail: buildCurvedBalloonTailPath(
        { x: Math.round(minX), y: Math.round(minY), width: bw, height: bh },
        anchor,
        headR,
      ),
    };
    placedRects.push(chosen.rect);
    const tail = chosen.tail || buildCurvedBalloonTailPath(chosen.rect, anchor, headR);
    const rawStyle = safeString(b.style, "speech").toLowerCase();
    const safeStyle = ALLOWED_BALLOON_STYLE_SET.has(rawStyle) ? rawStyle : "speech";

    placements.push({
      index: i,
      actorId,
      text,
      style: safeStyle,
      bgColor: sanitizeCssColor(b.bg_color ?? b.bg, "#ffffff"),
      borderColor: sanitizeCssColor(b.border_color ?? b.border, "#0f172a"),
      textColor: sanitizeCssColor(b.text_color ?? b.color, "#0f172a"),
      slot: chosen.slot,
      rect: chosen.rect,
      anchor: { x: Number(anchor.x.toFixed(2)), y: Number(anchor.y.toFixed(2)) },
      tail,
      overlapFree: chosen.actualOverlapArea === 0,
    });
  }

  return placements;
}

/**
 * Render post-camera RTL speech balloons + curved SVG tails into `#sc-balloon-layer`
 * using ONLY safe DOM APIs (`createElement`/`createElementNS`/`appendBidiTextSafe`, ZERO `innerHTML`).
 *
 * @param {HTMLElement | null} balloonLayerEl
 * @param {Array<object>} balloons
 * @param {Record<string, object>} actorAnchors
 * @param {{ width: number, height: number, safeArea?: object, captionRect?: object | null, opacity?: number }} opts
 */
export function renderPostCameraSpeechBalloons(balloonLayerEl, balloons, actorAnchors, opts = {}) {
  const placements = solveBalloonPlacements(balloons, actorAnchors, opts);
  if (!balloonLayerEl || !balloonLayerEl.ownerDocument) {
    return placements;
  }
  const doc = balloonLayerEl.ownerDocument;
  if (typeof balloonLayerEl.replaceChildren === "function") {
    balloonLayerEl.replaceChildren();
  } else {
    while (balloonLayerEl.firstChild) {
      balloonLayerEl.removeChild(balloonLayerEl.firstChild);
    }
  }
  if (placements.length === 0) return placements;

  const width = finiteClamp(opts.width ?? 1080, 64, 7680, 1080);
  const height = finiteClamp(opts.height ?? 1920, 64, 7680, 1920);
  const opacity = opts.opacity !== undefined ? finiteClamp(opts.opacity, 0, 1, 1) : 1;

  // 1. Curved SVG tails layer (single SVG overlay, 0 innerHTML!)
  if (typeof doc.createElementNS === "function") {
    const svg = doc.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(height));
    svg.setAttribute("aria-hidden", "true");
    if (svg.style) {
      svg.style.position = "absolute";
      svg.style.inset = "0";
      svg.style.pointerEvents = "none";
      svg.style.opacity = String(opacity);
    }
    for (const p of placements) {
      const path = doc.createElementNS(SVG_NS, "path");
      path.setAttribute("d", p.tail.d);
      path.setAttribute("fill", p.bgColor);
      path.setAttribute("stroke", p.borderColor);
      path.setAttribute("stroke-width", "3");
      path.setAttribute("stroke-linejoin", "round");
      svg.appendChild(path);
    }
    balloonLayerEl.appendChild(svg);
  }

  // 2. HarfBuzz RTL DOM balloon pills
  for (const p of placements) {
    const el = doc.createElement("div");
    el.className = `sc-stickman-balloon sc-postcam-balloon sc-balloon--${p.style}`;
    if (typeof el.setAttribute === "function") {
      el.setAttribute("dir", "rtl");
      el.setAttribute("data-balloon-slot", p.slot);
      if (p.actorId) el.setAttribute("data-actor-id", p.actorId);
    }
    if (el.style) {
      el.style.position = "absolute";
      el.style.left = `${p.rect.x}px`;
      el.style.top = `${p.rect.y}px`;
      el.style.width = `${p.rect.width}px`;
      el.style.minHeight = `${p.rect.height}px`;
      el.style.maxHeight = `${p.rect.height}px`;
      el.style.overflow = "hidden";
      el.style.padding = "12px 18px";
      el.style.boxSizing = "border-box";
      el.style.borderRadius = p.style === "thought" ? "26px" : "18px";
      el.style.background = p.bgColor;
      el.style.color = p.textColor;
      el.style.border = `3px solid ${p.borderColor}`;
      el.style.fontFamily = "var(--sc-font-caption, 'Vazirmatn', sans-serif)";
      el.style.fontWeight = "700";
      el.style.fontSize = width >= 900 ? "24px" : "18px";
      el.style.lineHeight = "1.42";
      el.style.textAlign = "center";
      el.style.direction = "rtl";
      el.style.unicodeBidi = "isolate";
      el.style.opacity = String(opacity);
      el.style.boxShadow = "0 8px 20px rgba(15, 23, 42, 0.22)";
      el.style.display = "flex";
      el.style.alignItems = "center";
      el.style.justifyContent = "center";
      el.style.zIndex = "2";
    }
    appendBidiTextSafe(doc, el, p.text);
    balloonLayerEl.appendChild(el);
  }

  return placements;
}
