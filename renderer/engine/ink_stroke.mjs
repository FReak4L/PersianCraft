/**
 * Organic Coherent Ink Strokes, C1-Smooth Tapered Capsules & Articulated Limbs (Pure ESM, 0 deps).
 *
 * Uses deterministic 32-bit SplitMix hashing keyed on `(strokeId, sampleIdx, boilTick)`
 * rather than screen `(x, y)` so hand-drawn boil stays coherent during locomotion without
 * pixel-crossing shimmer. PRNG-free and mock-Canvas2D safe.
 */

import { LIMITS, finiteClamp } from "./safe_props.mjs";

/**
 * Deterministic signed unit float in [-1, 1] from `(strokeId, sampleIdx, boilTick)`.
 * @param {number} strokeId
 * @param {number} sampleIdx
 * @param {number} boilTick
 * @returns {number}
 */
export function coherentStrokeNoise(strokeId, sampleIdx, boilTick) {
  let h = (Math.imul(strokeId | 0, 0x9e3779b1) ^ Math.imul(sampleIdx | 0, 0x85ebca6b)) >>> 0;
  h = (h ^ Math.imul((boilTick | 0) + 17, 0xc2b2ae35)) >>> 0;
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  h = (h ^ (h >>> 16)) >>> 0;
  return (h / 0x7fffffff) - 1;
}

/**
 * Compute discrete boil frame tick at `boilHz` (returns 0 when `boilHz <= 0`).
 * @param {number} timeMs
 * @param {number} boilHz
 * @returns {number}
 */
export function computeBoilTick(timeMs, boilHz = 0) {
  const hz = finiteClamp(boilHz, 0, 24, 0);
  if (hz <= 0.05) {
    return 0;
  }
  const sec = Math.max(0, finiteClamp(timeMs, 0, 3_600_000, 0)) / 1000;
  return Math.floor(sec * hz);
}

/**
 * Draw a hand-inked line segment with optional coherent boil wobble.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} x0
 * @param {number} y0
 * @param {number} x1
 * @param {number} y1
 * @param {{ strokeId?: number, boilTick?: number, wobblePx?: number, stepPx?: number }} [opts]
 */
export function traceInkLine(ctx, x0, y0, x1, y1, opts = {}) {
  const wobble = finiteClamp(opts.wobblePx ?? 0, 0, 8, 0);
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);

  ctx.moveTo(x0, y0);
  if (wobble <= 0.05 || len < 8) {
    ctx.lineTo(x1, y1);
    return;
  }

  const stepPx = Math.max(12, finiteClamp(opts.stepPx ?? 24, 12, 80, 24));
  const segs = Math.min(LIMITS.MAX_WOBBLE_SEGMENTS, Math.max(2, Math.round(len / stepPx)));
  const nx = -dy / len;
  const ny = dx / len;
  const sid = opts.strokeId ?? 1;
  const tick = opts.boilTick ?? 0;

  for (let i = 1; i < segs; i += 1) {
    const t = i / segs;
    const taper = Math.sin(t * Math.PI);
    const jitter = coherentStrokeNoise(sid, i, tick) * wobble * taper;
    ctx.lineTo(x0 + dx * t + nx * jitter, y0 + dy * t + ny * jitter);
  }
  ctx.lineTo(x1, y1);
}

/**
 * Draw a C1-smooth tapered capsule connecting `(x0, y0)` (width `w0`) to `(x1, y1)` (width `w1`)
 * using exact external common tangent angles so there are zero notches where trapezoid meets arcs.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} x0
 * @param {number} y0
 * @param {number} x1
 * @param {number} y1
 * @param {number} w0
 * @param {number} w1
 */
export function traceTaperedCapsule(ctx, x0, y0, x1, y1, w0, w1) {
  const r0 = Math.max(0.5, finiteClamp(w0 * 0.5, 0.5, 200, 4));
  const r1 = Math.max(0.5, finiteClamp(w1 * 0.5, 0.5, 200, 4));
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);

  if (len <= Math.abs(r0 - r1) + 0.5 || typeof ctx.arc !== "function") {
    const r = Math.max(r0, r1);
    ctx.arc(x0, y0, r, 0, Math.PI * 2);
    return;
  }

  const theta = Math.atan2(dy, dx);
  const sinAlpha = finiteClamp((r0 - r1) / len, -0.95, 0.95, 0);
  const offset = Math.PI * 0.5 - Math.asin(sinAlpha);

  const a0Start = theta + offset;
  const a0End = theta - offset;
  const a1Start = theta - offset;
  const a1End = theta + offset;

  ctx.arc(x0, y0, r0, a0Start, a0End + Math.PI * 2, false);
  ctx.arc(x1, y1, r1, a1Start, a1End, false);
  ctx.closePath();
}

/**
 * Draw a double-stroke cartoon limb (thick outer ink outline + inner colored fill)
 * with smooth `0.22` articulated joint fillet OR curved Bezier noodle bend.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {{ x: number, y: number }} root
 * @param {{ x: number, y: number }} joint
 * @param {{ x: number, y: number }} end
 * @param {{
 *   innerWidth: number,
 *   outlineWidth?: number,
 *   inkColor?: string,
 *   fillColor?: string,
 *   curved?: boolean,
 *   wobblePx?: number,
 *   strokeId?: number,
 *   boilTick?: number,
 * }} style
 */
export function drawArticulatedLimb(ctx, root, joint, end, style) {
  const innerW = Math.max(1.5, finiteClamp(style?.innerWidth ?? 8, 1.5, 80, 8));
  const outlineW = Math.max(0, finiteClamp(style?.outlineWidth ?? 0, 0, 20, 0));
  const inkColor = style?.inkColor || "#18181b";
  const fillColor = style?.fillColor || inkColor;
  const curved = style?.curved === true;

  const tracePath = () => {
    ctx.beginPath();
    if (curved && typeof ctx.quadraticCurveTo === "function") {
      // Smooth cartoon Bezier arm curve passing gracefully near elbow/knee joint
      const cx = joint.x * 1.15 - (root.x + end.x) * 0.075;
      const cy = joint.y * 1.15 - (root.y + end.y) * 0.075;
      ctx.moveTo(root.x, root.y);
      ctx.quadraticCurveTo(cx, cy, end.x, end.y);
      return;
    }

    const l1 = Math.hypot(joint.x - root.x, joint.y - root.y);
    const l2 = Math.hypot(end.x - joint.x, end.y - joint.y);
    const minL = Math.min(l1, l2);

    if (minL > 6 && typeof ctx.quadraticCurveTo === "function") {
      // 0.22 articulated joint fillet removes harsh V-kink while preserving readable elbow/knee
      const fillet = minL * 0.22;
      const ax = joint.x - ((joint.x - root.x) / l1) * fillet;
      const ay = joint.y - ((joint.y - root.y) / l1) * fillet;
      const bx = joint.x + ((end.x - joint.x) / l2) * fillet;
      const by = joint.y + ((end.y - joint.y) / l2) * fillet;

      if ((style?.wobblePx ?? 0) > 0.05) {
        traceInkLine(ctx, root.x, root.y, ax, ay, {
          wobblePx: style.wobblePx,
          strokeId: (style.strokeId ?? 1) * 2,
          boilTick: style.boilTick ?? 0,
        });
      } else {
        ctx.moveTo(root.x, root.y);
        ctx.lineTo(ax, ay);
      }
      ctx.quadraticCurveTo(joint.x, joint.y, bx, by);
      if ((style?.wobblePx ?? 0) > 0.05) {
        traceInkLine(ctx, bx, by, end.x, end.y, {
          wobblePx: style.wobblePx,
          strokeId: (style.strokeId ?? 1) * 2 + 1,
          boilTick: style.boilTick ?? 0,
        });
      } else {
        ctx.lineTo(end.x, end.y);
      }
    } else {
      ctx.moveTo(root.x, root.y);
      ctx.lineTo(joint.x, joint.y);
      ctx.lineTo(end.x, end.y);
    }
  };

  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (outlineW > 0.25 && fillColor !== inkColor) {
    tracePath();
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = innerW + outlineW * 2;
    ctx.stroke();

    tracePath();
    ctx.strokeStyle = fillColor;
    ctx.lineWidth = innerW;
    ctx.stroke();
  } else {
    tracePath();
    ctx.strokeStyle = fillColor;
    ctx.lineWidth = innerW;
    ctx.stroke();
  }

  ctx.restore();
}

/**
 * Draw a cel-shaded rounded oval/circle with 2-tone crescent shadow rim & subtle specular.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} cx
 * @param {number} cy
 * @param {number} rx
 * @param {number} ry
 * @param {{ fill: string, shadow: string, highlight?: string, stroke?: string, strokeWidth?: number }} opts
 */
export function drawCelShadedOval(ctx, cx, cy, rx, ry, opts) {
  const strokeW = Math.max(1, finiteClamp(opts?.strokeWidth ?? 3, 0, 20, 3));
  ctx.save();

  // Base fill
  ctx.fillStyle = opts.fill;
  ctx.beginPath();
  if (typeof ctx.ellipse === "function") {
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
  } else {
    ctx.arc(cx, cy, (rx + ry) * 0.5, 0, Math.PI * 2);
  }
  ctx.fill();

  // Clipped crescent bottom-right cel-shading rim & subtle top-left highlight
  if (typeof ctx.clip === "function" && typeof ctx.ellipse === "function") {
    ctx.save();
    ctx.clip();

    // Soft bottom-right ambient shadow crescent
    ctx.fillStyle = opts.shadow;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx * 1.05, ry * 1.05, 0, 0, Math.PI * 2);
    ctx.ellipse(cx - rx * 0.14, cy - ry * 0.15, rx * 0.96, ry * 0.96, 0, 0, Math.PI * 2, true);
    ctx.fill("evenodd");

    if (opts.highlight) {
      ctx.fillStyle = opts.highlight;
      ctx.beginPath();
      ctx.ellipse(cx - rx * 0.34, cy - ry * 0.38, rx * 0.22, ry * 0.12, -0.5, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Crisp outer ink outline
  if (opts.stroke && strokeW > 0) {
    ctx.strokeStyle = opts.stroke;
    ctx.lineWidth = strokeW;
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(cx, cy, (rx + ry) * 0.5, 0, Math.PI * 2);
    }
    ctx.stroke();
  }

  ctx.restore();
}
