/**
 * Modular 36-Prop Vector Library for Studio Stickman & Character Entities
 * (Pure ESM, 0 deps, 100% deterministic, zero CPU blur).
 *
 * Implements Master Plan v4.2 §18 (G18 completion + 18 new viral/studio props):
 *   - Completes previously missing `money_bag` and `trophy` (`G18` fix!)
 *   - Preserves all 16 original Wave 5 props 100% intact
 *   - Adds 18 high-utility studio/explainer props (`podcast_mic`, `ring_light`, `megaphone`,
 *     `whiteboard_marker`, `gold_bar_stack`, `server_rack`, `rocket`, `earth_globe`,
 *     `scales_of_justice`, `hourglass`, `credit_card`, `contract_scroll`, `sword`,
 *     `clapperboard`, `newspaper`, `protest_sign`, `lab_flask`, `vr_headset`)
 */

import { finiteClamp, safeString, sanitizeCssColor, sanitizeText } from "./safe_props.mjs";

export const SUPPORTED_PROPS = Object.freeze([
  // Original 18 (with G18 `money_bag` & `trophy` completed!)
  "stamp",
  "gavel",
  "phone",
  "laptop",
  "pointer_stick",
  "golf_club",
  "money_bill",
  "money_bag",
  "shield",
  "coffee",
  "clipboard",
  "chart_card",
  "magnifying_glass",
  "briefcase",
  "lightbulb",
  "trophy",
  "book_ledger",
  "key_golden",
  // 18 New Plan v4.2 Studio/Viral Props
  "podcast_mic",
  "ring_light",
  "megaphone",
  "whiteboard_marker",
  "gold_bar_stack",
  "server_rack",
  "rocket",
  "earth_globe",
  "scales_of_justice",
  "hourglass",
  "credit_card",
  "contract_scroll",
  "sword",
  "clapperboard",
  "newspaper",
  "protest_sign",
  "lab_flask",
  "vr_headset",
]);

export const UPRIGHT_PROPS = Object.freeze(
  new Set([
    "coffee",
    "briefcase",
    "money_bag",
    "phone",
    "laptop",
    "shield",
    "trophy",
    "chart_card",
    "clipboard",
    "book_ledger",
    "podcast_mic",
    "ring_light",
    "gold_bar_stack",
    "server_rack",
    "earth_globe",
    "scales_of_justice",
    "hourglass",
    "clapperboard",
    "newspaper",
    "protest_sign",
    "lab_flask",
    "vr_headset",
  ]),
);

const RTL_CHAR_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;

function fillBidiText(ctx, text, x, y) {
  if (typeof ctx.fillText !== "function") return;
  ctx.save();
  try {
    ctx.direction = RTL_CHAR_RE.test(text) ? "rtl" : "ltr";
  } catch {
    // Minimal mock Canvas2D
  }
  ctx.fillText(text, x, y);
  ctx.restore();
}

function rRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

/**
 * Render one of the 36 studio vector props anchored at the actor's wrist socket.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} x
 * @param {number} y
 * @param {number} angleRad
 * @param {string} propName
 * @param {string} propLabel
 * @param {number} headR
 * @param {string} inkColor
 * @param {number} strokeW
 * @param {{ accentColor?: string, timeMs?: number }} [opts]
 * @returns {boolean} True if a known prop was drawn
 */
export function drawModularProp(
  ctx,
  x,
  y,
  angleRad,
  propName,
  propLabel,
  headR,
  inkColor,
  strokeW,
  opts = {},
) {
  const key = safeString(propName, "").toLowerCase();
  if (!key || !SUPPORTED_PROPS.includes(key)) return false;

  const safeX = finiteClamp(x, -10_000, 10_000, 0);
  const safeY = finiteClamp(y, -10_000, 10_000, 0);
  const safeAngle = finiteClamp(angleRad, -Math.PI * 8, Math.PI * 8, 0);
  const safeHeadR = finiteClamp(headR, 8, 600, 48);
  const safeStrokeW = finiteClamp(strokeW, 0.5, 24, 2.2);
  const u = Math.max(0.5, safeHeadR * 0.022);
  const accent = sanitizeCssColor(opts.accentColor, "#f59e0b");
  const timeMs = finiteClamp(opts.timeMs ?? 0, 0, 3_600_000, 0);

  ctx.save();
  ctx.translate(safeX, safeY);
  if (!UPRIGHT_PROPS.has(key)) {
    ctx.rotate(safeAngle);
    if (Math.cos(safeAngle) < -0.15) {
      ctx.scale(1, -1);
    }
  }
  ctx.strokeStyle = sanitizeCssColor(inkColor, "#18181b");
  ctx.lineWidth = Math.max(1.5, safeStrokeW * 0.85);
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  if (key === "stamp" || key === "gavel") {
    ctx.fillStyle = "#b45309";
    rRect(ctx, -10 * u, -24 * u, 20 * u, 30 * u, 7 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = key === "stamp" ? "#dc2626" : "#78350f";
    rRect(ctx, -22 * u, 4 * u, 44 * u, 14 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "phone") {
    ctx.fillStyle = "#1e293b";
    rRect(ctx, -14 * u, -26 * u, 28 * u, 48 * u, 6 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#38bdf8";
    rRect(ctx, -10 * u, -20 * u, 20 * u, 34 * u, 2 * u);
    ctx.fill();
  } else if (key === "laptop") {
    ctx.fillStyle = "#cbd5e1";
    rRect(ctx, -28 * u, -24 * u, 56 * u, 34 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    rRect(ctx, -23 * u, -19 * u, 46 * u, 24 * u, 2 * u);
    ctx.fill();
    ctx.fillStyle = "#94a3b8";
    rRect(ctx, -34 * u, 10 * u, 68 * u, 7 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "pointer_stick" || key === "golf_club") {
    ctx.strokeStyle = key === "golf_club" ? "#94a3b8" : "#475569";
    ctx.lineWidth = Math.max(2, 4 * u);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(72 * u, 0);
    ctx.stroke();
    ctx.fillStyle = key === "golf_club" ? "#334155" : "#ef4444";
    ctx.beginPath();
    ctx.arc(74 * u, 0, 6 * u, 0, Math.PI * 2);
    ctx.fill();
  } else if (key === "money_bill") {
    ctx.fillStyle = "#22c55e";
    rRect(ctx, -24 * u, -12 * u, 48 * u, 24 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#dcfce7";
    ctx.beginPath();
    ctx.arc(0, 0, 7 * u, 0, Math.PI * 2);
    ctx.fill();
  } else if (key === "money_bag") {
    // G18 FIX: plump canvas sack with cinched neck & bold `$` emblem
    ctx.fillStyle = "#d97706";
    ctx.beginPath();
    ctx.moveTo(-10 * u, -16 * u);
    ctx.lineTo(-16 * u, -28 * u);
    ctx.lineTo(16 * u, -28 * u);
    ctx.lineTo(10 * u, -16 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(0, 6 * u, 23 * u, 24 * u, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(0, 6 * u, 22 * u, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#92400e";
    rRect(ctx, -12 * u, -18 * u, 24 * u, 6 * u, 2 * u);
    ctx.fill();
    ctx.stroke();
    if (typeof ctx.fillText === "function") {
      ctx.fillStyle = "#166534";
      ctx.font = `900 ${Math.round(20 * u)}px Vazirmatn, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      fillBidiText(ctx, "$", 0, 8 * u);
    }
  } else if (key === "trophy") {
    // G18 FIX: gleaming golden championship cup with twin handles & pedestal
    ctx.strokeStyle = "#ca8a04";
    ctx.lineWidth = Math.max(2, 3.5 * u);
    ctx.beginPath();
    ctx.arc(-18 * u, -10 * u, 9 * u, Math.PI * 0.5, Math.PI * 1.5);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(18 * u, -10 * u, 9 * u, -Math.PI * 0.5, Math.PI * 0.5);
    ctx.stroke();
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = Math.max(1.5, strokeW * 0.85);
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.moveTo(-18 * u, -24 * u);
    ctx.lineTo(18 * u, -24 * u);
    ctx.lineTo(12 * u, 4 * u);
    ctx.lineTo(-12 * u, 4 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#eab308";
    ctx.fillRect(-4 * u, 4 * u, 8 * u, 12 * u);
    ctx.strokeRect(-4 * u, 4 * u, 8 * u, 12 * u);
    ctx.fillStyle = "#78350f";
    rRect(ctx, -16 * u, 16 * u, 32 * u, 9 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "shield") {
    ctx.fillStyle = "#0284c7";
    ctx.beginPath();
    ctx.moveTo(0, -34 * u);
    ctx.lineTo(28 * u, -22 * u);
    ctx.lineTo(22 * u, 16 * u);
    ctx.lineTo(0, 34 * u);
    ctx.lineTo(-22 * u, 16 * u);
    ctx.lineTo(-28 * u, -22 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (key === "coffee") {
    ctx.fillStyle = "#f8fafc";
    rRect(ctx, -13 * u, -16 * u, 26 * u, 28 * u, 5 * u);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(14 * u, -2 * u, 7 * u, -Math.PI * 0.5, Math.PI * 0.5);
    ctx.stroke();
  } else if (key === "clipboard" || key === "chart_card") {
    ctx.fillStyle = "#f8fafc";
    rRect(ctx, -22 * u, -30 * u, 44 * u, 56 * u, 5 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#2563eb";
    ctx.fillRect(-14 * u, 6 * u, 7 * u, 12 * u);
    ctx.fillRect(-3 * u, -2 * u, 7 * u, 20 * u);
    ctx.fillStyle = "#22c55e";
    ctx.fillRect(8 * u, -12 * u, 7 * u, 30 * u);
  } else if (key === "magnifying_glass") {
    ctx.strokeStyle = "#78350f";
    ctx.lineWidth = Math.max(2, 5 * u);
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.lineTo(22 * u, 0);
    ctx.stroke();
    ctx.fillStyle = "rgba(186, 230, 253, 0.55)";
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = Math.max(1.5, 3 * u);
    ctx.beginPath();
    ctx.arc(38 * u, 0, 16 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (key === "briefcase") {
    ctx.fillStyle = "#78350f";
    rRect(ctx, -24 * u, 4 * u, 48 * u, 32 * u, 5 * u);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "#451a03";
    rRect(ctx, -10 * u, -4 * u, 20 * u, 9 * u, 3 * u);
    ctx.stroke();
  } else if (key === "lightbulb") {
    ctx.fillStyle = "#fde047";
    ctx.beginPath();
    ctx.arc(0, -16 * u, 15 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    rRect(ctx, -7 * u, -2 * u, 14 * u, 10 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "book_ledger") {
    ctx.fillStyle = "#1e3a8a";
    rRect(ctx, -20 * u, -26 * u, 40 * u, 50 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(-16 * u, -22 * u, 6 * u, 42 * u);
    ctx.fillStyle = "#facc15";
    ctx.fillRect(-4 * u, -10 * u, 18 * u, 6 * u);
  } else if (key === "key_golden") {
    ctx.fillStyle = "#facc15";
    ctx.beginPath();
    ctx.arc(0, 0, 12 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillRect(10 * u, -4 * u, 38 * u, 8 * u);
    ctx.strokeRect(10 * u, -4 * u, 38 * u, 8 * u);
    ctx.fillRect(32 * u, 4 * u, 5 * u, 10 * u);
    ctx.fillRect(42 * u, 4 * u, 5 * u, 10 * u);
  } else if (key === "podcast_mic") {
    ctx.fillStyle = "#334155";
    rRect(ctx, -11 * u, -34 * u, 22 * u, 32 * u, 10 * u);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "#94a3b8";
    for (let gy = -26; gy <= -12; gy += 6) {
      ctx.beginPath();
      ctx.moveTo(-7 * u, gy * u);
      ctx.lineTo(7 * u, gy * u);
      ctx.stroke();
    }
    ctx.strokeStyle = inkColor;
    ctx.beginPath();
    ctx.arc(0, -14 * u, 15 * u, 0.1, Math.PI - 0.1);
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(-3 * u, 0, 6 * u, 14 * u);
    rRect(ctx, -14 * u, 12 * u, 28 * u, 6 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "ring_light") {
    ctx.fillStyle = "#334155";
    ctx.fillRect(-2.5 * u, 2 * u, 5 * u, 26 * u);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = Math.max(4, 7 * u);
    ctx.beginPath();
    ctx.arc(0, -18 * u, 20 * u, 0, Math.PI * 2);
    ctx.stroke();
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = Math.max(1.2, strokeW * 0.65);
    ctx.beginPath();
    ctx.arc(0, -18 * u, 23.5 * u, 0, Math.PI * 2);
    ctx.stroke();
  } else if (key === "megaphone") {
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.moveTo(0, -8 * u);
    ctx.lineTo(44 * u, -24 * u);
    ctx.lineTo(44 * u, 20 * u);
    ctx.lineTo(0, 6 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    rRect(ctx, -8 * u, -8 * u, 14 * u, 14 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#334155";
    rRect(ctx, 2 * u, 6 * u, 8 * u, 18 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "whiteboard_marker") {
    ctx.fillStyle = "#f8fafc";
    rRect(ctx, -6 * u, -5 * u, 42 * u, 10 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = accent;
    rRect(ctx, 32 * u, -4 * u, 12 * u, 8 * u, 2 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "gold_bar_stack") {
    const drawBar = (bx, by) => {
      ctx.fillStyle = "#facc15";
      ctx.beginPath();
      ctx.moveTo(bx - 16 * u, by + 7 * u);
      ctx.lineTo(bx - 11 * u, by - 7 * u);
      ctx.lineTo(bx + 11 * u, by - 7 * u);
      ctx.lineTo(bx + 16 * u, by + 7 * u);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    };
    drawBar(-14 * u, 6 * u);
    drawBar(14 * u, 6 * u);
    drawBar(0, -8 * u);
  } else if (key === "server_rack") {
    ctx.fillStyle = "#0f172a";
    rRect(ctx, -20 * u, -32 * u, 40 * u, 62 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
    for (let i = 0; i < 4; i += 1) {
      const sy = -24 + i * 14;
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(-15 * u, sy * u, 30 * u, 9 * u);
      ctx.fillStyle = (Math.floor(timeMs / 400) + i) % 2 === 0 ? "#22c55e" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(10 * u, (sy + 4.5) * u, 2.2 * u, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (key === "rocket") {
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.moveTo(46 * u, 0);
    ctx.lineTo(14 * u, -14 * u);
    ctx.lineTo(-14 * u, -10 * u);
    ctx.lineTo(-14 * u, 10 * u);
    ctx.lineTo(14 * u, 14 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.moveTo(-6 * u, -10 * u);
    ctx.lineTo(-18 * u, -22 * u);
    ctx.lineTo(-14 * u, -6 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-6 * u, 10 * u);
    ctx.lineTo(-18 * u, 22 * u);
    ctx.lineTo(-14 * u, 6 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    // Deterministic exhaust flame
    const flame = 10 + 5 * Math.sin(timeMs * 0.012);
    ctx.fillStyle = "#f97316";
    ctx.beginPath();
    ctx.moveTo(-14 * u, -6 * u);
    ctx.lineTo((-14 - flame) * u, 0);
    ctx.lineTo(-14 * u, 6 * u);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(12 * u, 0, 5.5 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (key === "earth_globe") {
    ctx.fillStyle = "#0284c7";
    ctx.beginPath();
    ctx.arc(0, -10 * u, 20 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.arc(-6 * u, -14 * u, 7 * u, 0, Math.PI * 2);
    ctx.arc(7 * u, -6 * u, 6 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = inkColor;
    ctx.beginPath();
    ctx.moveTo(0, 10 * u);
    ctx.lineTo(0, 22 * u);
    ctx.moveTo(-12 * u, 22 * u);
    ctx.lineTo(12 * u, 22 * u);
    ctx.stroke();
  } else if (key === "scales_of_justice") {
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = Math.max(2, 3.2 * u);
    ctx.beginPath();
    ctx.moveTo(0, -28 * u);
    ctx.lineTo(0, 18 * u);
    ctx.moveTo(-26 * u, -20 * u);
    ctx.lineTo(26 * u, -20 * u);
    ctx.moveTo(-14 * u, 18 * u);
    ctx.lineTo(14 * u, 18 * u);
    ctx.stroke();
    ctx.fillStyle = "#facc15";
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = Math.max(1.2, strokeW * 0.7);
    for (const sx of [-24, 24]) {
      ctx.beginPath();
      ctx.moveTo(sx * u, -20 * u);
      ctx.lineTo((sx - 8) * u, -2 * u);
      ctx.lineTo((sx + 8) * u, -2 * u);
      ctx.closePath();
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx * u, -2 * u, 9 * u, 0, Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  } else if (key === "hourglass") {
    ctx.fillStyle = "#78350f";
    rRect(ctx, -16 * u, -28 * u, 32 * u, 6 * u, 2 * u);
    ctx.fill();
    ctx.stroke();
    rRect(ctx, -16 * u, 22 * u, 32 * u, 6 * u, 2 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "rgba(186, 230, 253, 0.55)";
    ctx.beginPath();
    ctx.moveTo(-13 * u, -22 * u);
    ctx.lineTo(13 * u, -22 * u);
    ctx.lineTo(2 * u, 0);
    ctx.lineTo(13 * u, 22 * u);
    ctx.lineTo(-13 * u, 22 * u);
    ctx.lineTo(-2 * u, 0);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f59e0b";
    ctx.beginPath();
    ctx.moveTo(-9 * u, 20 * u);
    ctx.lineTo(9 * u, 20 * u);
    ctx.lineTo(0, 6 * u);
    ctx.closePath();
    ctx.fill();
  } else if (key === "credit_card") {
    ctx.fillStyle = "#1d4ed8";
    rRect(ctx, -24 * u, -15 * u, 48 * u, 30 * u, 5 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#facc15";
    rRect(ctx, -17 * u, -5 * u, 11 * u, 8 * u, 2 * u);
    ctx.fill();
    ctx.fillStyle = "#93c5fd";
    ctx.fillRect(-17 * u, 7 * u, 32 * u, 3.5 * u);
  } else if (key === "contract_scroll") {
    ctx.fillStyle = "#fef3c7";
    rRect(ctx, -18 * u, -26 * u, 36 * u, 52 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#d97706";
    rRect(ctx, -22 * u, -29 * u, 44 * u, 7 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
    rRect(ctx, -22 * u, 22 * u, 44 * u, 7 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#dc2626";
    ctx.beginPath();
    ctx.arc(8 * u, 10 * u, 5.5 * u, 0, Math.PI * 2);
    ctx.fill();
  } else if (key === "sword") {
    ctx.fillStyle = "#cbd5e1";
    ctx.beginPath();
    ctx.moveTo(8 * u, -6 * u);
    ctx.lineTo(68 * u, -3 * u);
    ctx.lineTo(78 * u, 0);
    ctx.lineTo(68 * u, 3 * u);
    ctx.lineTo(8 * u, 6 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#eab308";
    rRect(ctx, 2 * u, -16 * u, 7 * u, 32 * u, 2 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#78350f";
    rRect(ctx, -14 * u, -4 * u, 16 * u, 8 * u, 2 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "clapperboard") {
    ctx.fillStyle = "#0f172a";
    rRect(ctx, -24 * u, -18 * u, 48 * u, 36 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    for (let cx = -18; cx <= 14; cx += 12) {
      ctx.fillRect(cx * u, -16 * u, 6 * u, 8 * u);
    }
    ctx.strokeStyle = "#94a3b8";
    ctx.beginPath();
    ctx.moveTo(-18 * u, 2 * u);
    ctx.lineTo(18 * u, 2 * u);
    ctx.moveTo(-18 * u, 10 * u);
    ctx.lineTo(10 * u, 10 * u);
    ctx.stroke();
  } else if (key === "newspaper") {
    ctx.fillStyle = "#f1f5f9";
    rRect(ctx, -24 * u, -26 * u, 48 * u, 50 * u, 3 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#0f172a";
    ctx.fillRect(-18 * u, -20 * u, 36 * u, 7 * u);
    ctx.fillStyle = "#64748b";
    ctx.fillRect(-18 * u, -9 * u, 16 * u, 16 * u);
    ctx.fillRect(2 * u, -9 * u, 16 * u, 4 * u);
    ctx.fillRect(2 * u, -2 * u, 16 * u, 4 * u);
    ctx.fillRect(2 * u, 5 * u, 16 * u, 4 * u);
  } else if (key === "protest_sign") {
    ctx.fillStyle = "#92400e";
    ctx.fillRect(-3 * u, 2 * u, 6 * u, 30 * u);
    ctx.strokeRect(-3 * u, 2 * u, 6 * u, 30 * u);
    ctx.fillStyle = "#fef08a";
    rRect(ctx, -28 * u, -34 * u, 56 * u, 38 * u, 4 * u);
    ctx.fill();
    ctx.stroke();
  } else if (key === "lab_flask") {
    ctx.fillStyle = "rgba(226, 232, 240, 0.72)";
    ctx.beginPath();
    ctx.moveTo(-6 * u, -28 * u);
    ctx.lineTo(6 * u, -28 * u);
    ctx.lineTo(6 * u, -12 * u);
    ctx.lineTo(20 * u, 16 * u);
    ctx.lineTo(-20 * u, 16 * u);
    ctx.lineTo(-6 * u, -12 * u);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#10b981";
    ctx.beginPath();
    ctx.moveTo(-12 * u, 2 * u);
    ctx.lineTo(12 * u, 2 * u);
    ctx.lineTo(17 * u, 14 * u);
    ctx.lineTo(-17 * u, 14 * u);
    ctx.closePath();
    ctx.fill();
  } else if (key === "vr_headset") {
    ctx.fillStyle = "#1e293b";
    rRect(ctx, -26 * u, -14 * u, 52 * u, 28 * u, 9 * u);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#22d3ee";
    rRect(ctx, -20 * u, -7 * u, 40 * u, 12 * u, 5 * u);
    ctx.fill();
  }

  ctx.restore();

  if (propLabel && typeof ctx.fillText === "function") {
    const cleanLabel = sanitizeText(propLabel, 14);
    ctx.save();
    ctx.translate(safeX, safeY);
    ctx.font = `800 ${Math.round(11 * u)}px Vazirmatn, sans-serif`;
    ctx.textAlign = "center";
    if (typeof ctx.strokeText === "function") {
      ctx.save();
      try {
        ctx.direction = RTL_CHAR_RE.test(cleanLabel) ? "rtl" : "ltr";
      } catch {
        // Minimal mock Canvas2D
      }
      ctx.strokeStyle = "rgba(255, 255, 255, 0.94)";
      ctx.lineWidth = Math.max(3, 3.2 * u);
      ctx.lineJoin = "round";
      ctx.strokeText(cleanLabel, 0, -34 * u);
      ctx.restore();
    }
    ctx.fillStyle = "#0f172a";
    fillBidiText(ctx, cleanLabel, 0, -34 * u);
    ctx.restore();
  }
  return true;
}
