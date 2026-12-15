/**
 * Extended 11 Studio Environments (`7 -> 18` total modular sets, Pure ESM, 0 deps).
 *
 * Covers top high-demand archetypes across 40 viral explainer topics:
 *   podcast_studio, street_city, classroom_board, courtroom_stage, space_cosmos,
 *   timeline_corridor, stock_exchange_floor, noir_rainy_alley, newsroom_desk,
 *   history_parchment_map, cyber_server_room.
 *
 * Every renderer is strictly deterministic (`f(t, seed)`), zero non-deterministic RNG,
 * zero forbidden CPU blur filters, and safe under minimal Node mock Canvas2D contexts.
 */

import { finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";
import { fillWithCachedTexture, hash32Unit } from "./textures.mjs";

export const EXTENDED_ENVIRONMENTS = Object.freeze([
  "podcast_studio",
  "street_city",
  "classroom_board",
  "courtroom_stage",
  "space_cosmos",
  "timeline_corridor",
  "stock_exchange_floor",
  "noir_rainy_alley",
  "newsroom_desk",
  "history_parchment_map",
  "cyber_server_room",
]);

function traceRRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

function drawPodcastStudioBg(ctx, w, h, floorY, bgShift, scale, accent) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#141022");
  grad.addColorStop(0.65, "#1f1635");
  grad.addColorStop(1, "#0e0a19");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Acoustic diamond foam panels
  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.45;
  const tile = Math.max(44, Math.round(78 * scale));
  ctx.strokeStyle = "rgba(167, 139, 250, 0.14)";
  ctx.fillStyle = "rgba(30, 22, 54, 0.85)";
  ctx.lineWidth = Math.max(1, 1.5 * scale);
  for (let row = 0; row < 5; row += 1) {
    for (let col = -1; col < Math.ceil(w / tile) + 2; col += 1) {
      const px = col * tile + ox + (row % 2 === 0 ? 0 : tile * 0.5);
      const py = h * 0.08 + row * (tile * 0.72);
      ctx.beginPath();
      ctx.moveTo(px, py - tile * 0.34);
      ctx.lineTo(px + tile * 0.44, py);
      ctx.lineTo(px, py + tile * 0.34);
      ctx.lineTo(px - tile * 0.44, py);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
  }

  // Warm ambient neon back glow (no shadowBlur -> radial gradient)
  const glow = ctx.createRadialGradient(w * 0.5, h * 0.36, 10, w * 0.5, h * 0.36, w * 0.48);
  glow.addColorStop(0, "rgba(244, 63, 94, 0.24)");
  glow.addColorStop(0.55, "rgba(139, 92, 246, 0.12)");
  glow.addColorStop(1, "rgba(15, 23, 42, 0)");
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, w, h);

  // Studio "ON AIR" sign (aspect-adaptive using min(w, h) so 16:9 never squashes!)
  const minDim = Math.min(w, h);
  const signW = Math.max(150, minDim * 0.28);
  const signH = Math.max(36, minDim * 0.052);
  const signX = w * 0.5 - signW * 0.5 + ox * 0.3;
  const signY = h * 0.14;
  ctx.fillStyle = "#1c1917";
  ctx.strokeStyle = sanitizeCssColor(accent, "#f43f5e");
  ctx.lineWidth = Math.max(2, 3 * scale);
  traceRRect(ctx, signX, signY, signW, signH, 10 * scale);
  ctx.fill();
  ctx.stroke();

  ctx.save();
  try {
    ctx.direction = "ltr";
  } catch {
    // Minimal mock ctx
  }
  ctx.fillStyle = "#fda4af";
  ctx.font = `900 ${Math.max(16, Math.round(minDim * 0.024))}px "JetBrains Mono", monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("ON AIR", signX + signW * 0.5, signY + signH * 0.52);
  ctx.restore();

  // Subtle floor line
  ctx.strokeStyle = "rgba(196, 181, 253, 0.24)";
  ctx.lineWidth = Math.max(1.5, 2 * scale);
  ctx.beginPath();
  ctx.moveTo(0, floorY);
  ctx.lineTo(w, floorY);
  ctx.stroke();
  ctx.restore();
}

function drawPodcastStudioFg(ctx, w, h, floorY, scale) {
  const minDim = Math.min(w, h);
  const deskY = floorY - Math.round(minDim * 0.09);
  ctx.save();
  const deskGrad = ctx.createLinearGradient(0, deskY, 0, h);
  deskGrad.addColorStop(0, "#451a03");
  deskGrad.addColorStop(0.25, "#291408");
  deskGrad.addColorStop(1, "#140904");
  ctx.fillStyle = deskGrad;
  ctx.fillRect(0, deskY, w, h - deskY);

  ctx.fillStyle = "#78350f";
  ctx.fillRect(0, deskY, w, Math.max(6, 12 * scale));

  // Dual condenser microphone silhouettes centered directly onto their boom arm tips
  ctx.strokeStyle = "#1e293b";
  ctx.fillStyle = "#334155";
  ctx.lineWidth = Math.max(3, 6 * scale);
  const capW = 26 * scale;
  const capH = 36 * scale;
  for (const side of [0.22, 0.78]) {
    const bx = w * side;
    const dir = side < 0.5 ? 1 : -1;
    const tipX = bx + dir * 24 * scale;
    const tipY = deskY - 62 * scale;
    ctx.beginPath();
    ctx.moveTo(bx - dir * 50 * scale, deskY + 24 * scale);
    ctx.lineTo(tipX, tipY);
    ctx.stroke();
    traceRRect(ctx, tipX - capW * 0.5, tipY - capH * 0.55, capW, capH, 10 * scale);
    ctx.fill();
  }
  ctx.restore();
}

function drawStreetCityBg(ctx, w, h, floorY, bgShift, scale, envCfg) {
  const isNight = envCfg.time_of_day !== "day";
  const sky = ctx.createLinearGradient(0, 0, 0, floorY);
  if (isNight) {
    sky.addColorStop(0, "#0b132b");
    sky.addColorStop(0.6, "#1c2541");
    sky.addColorStop(1, "#3a506b");
  } else {
    sky.addColorStop(0, "#38bdf8");
    sky.addColorStop(0.65, "#bae6fd");
    sky.addColorStop(1, "#fef3c7");
  }
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, floorY);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.55;
  // Distant skyline buildings
  const buildings = [
    { x: -0.05, bw: 0.19, bh: 0.44, col: isNight ? "#111827" : "#64748b" },
    { x: 0.13, bw: 0.21, bh: 0.56, col: isNight ? "#0f172a" : "#475569" },
    { x: 0.33, bw: 0.18, bh: 0.4, col: isNight ? "#1e293b" : "#64748b" },
    { x: 0.5, bw: 0.24, bh: 0.52, col: isNight ? "#0f172a" : "#334155" },
    { x: 0.72, bw: 0.2, bh: 0.46, col: isNight ? "#172554" : "#475569" },
    { x: 0.89, bw: 0.18, bh: 0.38, col: isNight ? "#111827" : "#64748b" },
  ];
  for (let bi = 0; bi < buildings.length; bi += 1) {
    const b = buildings[bi];
    const bx = b.x * w + ox;
    const bw = b.bw * w;
    const bh = b.bh * floorY;
    const by = floorY - bh;
    ctx.fillStyle = b.col;
    ctx.fillRect(bx, by, bw, bh);

    // Warm lit windows
    ctx.fillStyle = isNight ? "rgba(253, 224, 71, 0.52)" : "rgba(224, 242, 254, 0.65)";
    const cols = 3;
    const rows = 5;
    const padX = bw * 0.16;
    const padY = bh * 0.1;
    const winW = (bw - padX * 2) / cols - 6 * scale;
    const winH = Math.max(8, 18 * scale);
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        if (hash32Unit(bi * 97 + r * 17 + c * 7) > 0.38) {
          ctx.fillRect(
            bx + padX + c * ((bw - padX * 2) / cols),
            by + padY + r * (winH + 14 * scale),
            Math.max(4, winW),
            winH,
          );
        }
      }
    }
  }

  // Streetlamp glow pool
  const lampX = w * 0.82 + ox * 0.7;
  const lampY = floorY - 260 * scale;
  ctx.strokeStyle = "#334155";
  ctx.lineWidth = Math.max(3, 6 * scale);
  ctx.beginPath();
  ctx.moveTo(lampX, floorY);
  ctx.lineTo(lampX, lampY);
  ctx.lineTo(lampX - 42 * scale, lampY + 10 * scale);
  ctx.stroke();

  if (isNight) {
    const halo = ctx.createRadialGradient(
      lampX - 42 * scale,
      lampY + 14 * scale,
      4,
      lampX - 42 * scale,
      lampY + 14 * scale,
      150 * scale,
    );
    halo.addColorStop(0, "rgba(253, 224, 71, 0.45)");
    halo.addColorStop(1, "rgba(253, 224, 71, 0)");
    ctx.fillStyle = halo;
    ctx.fillRect(lampX - 200 * scale, lampY - 140 * scale, 320 * scale, 320 * scale);
  }

  // Sidewalk curb + asphalt street
  ctx.fillStyle = isNight ? "#1f2937" : "#94a3b8";
  ctx.fillRect(0, floorY - 12 * scale, w, 24 * scale);
  ctx.fillStyle = isNight ? "#111827" : "#334155";
  ctx.fillRect(0, floorY + 12 * scale, w, h - floorY);

  // Road dashed markings
  ctx.fillStyle = "rgba(250, 204, 21, 0.55)";
  const dashY = floorY + (h - floorY) * 0.38;
  for (let dx = -40; dx < w + 80; dx += 120 * scale) {
    ctx.fillRect(dx + ox * 1.1, dashY, 64 * scale, Math.max(4, 9 * scale));
  }
  ctx.restore();
}

function drawClassroomBoardBg(ctx, w, h, floorY, bgShift, scale) {
  // Warm cream classroom wall
  const wall = ctx.createLinearGradient(0, 0, 0, floorY);
  wall.addColorStop(0, "#f5f0e6");
  wall.addColorStop(1, "#e7dfd1");
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.4;
  // Wood-framed green chalkboard
  const bx = w * 0.08 + ox;
  const by = h * 0.14;
  const bw = w * 0.84;
  const bh = floorY - by - 55 * scale;

  ctx.fillStyle = "#78350f";
  traceRRect(ctx, bx - 14 * scale, by - 14 * scale, bw + 28 * scale, bh + 28 * scale, 10 * scale);
  ctx.fill();

  const boardGrad = ctx.createLinearGradient(bx, by, bx, by + bh);
  boardGrad.addColorStop(0, "#14532d");
  boardGrad.addColorStop(1, "#0f3d21");
  ctx.fillStyle = boardGrad;
  ctx.fillRect(bx, by, bw, bh);

  // Subtle chalk grid & geometric diagram accents
  ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
  ctx.lineWidth = Math.max(1.2, 2 * scale);
  ctx.beginPath();
  ctx.moveTo(bx + bw * 0.1, by + bh * 0.72);
  ctx.lineTo(bx + bw * 0.42, by + bh * 0.72);
  ctx.moveTo(bx + bw * 0.1, by + bh * 0.72);
  ctx.lineTo(bx + bw * 0.1, by + bh * 0.25);
  ctx.moveTo(bx + bw * 0.12, by + bh * 0.65);
  ctx.lineTo(bx + bw * 0.22, by + bh * 0.48);
  ctx.lineTo(bx + bw * 0.31, by + bh * 0.54);
  ctx.lineTo(bx + bw * 0.4, by + bh * 0.3);
  ctx.stroke();

  // Wooden chalk tray + floor wood
  ctx.fillStyle = "#92400e";
  ctx.fillRect(bx - 18 * scale, by + bh + 6 * scale, bw + 36 * scale, 16 * scale);
  ctx.fillStyle = "#d6c3a5";
  ctx.fillRect(0, floorY, w, h - floorY);
  ctx.restore();
}

function drawCourtroomStageBg(ctx, w, h, floorY, bgShift, scale) {
  const wall = ctx.createLinearGradient(0, 0, 0, h);
  wall.addColorStop(0, "#23140b");
  wall.addColorStop(0.65, "#3b2112");
  wall.addColorStop(1, "#1a0e08");
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.4;
  // Wood wainscot recessed wall panels
  const cols = 4;
  const pw = w / cols;
  ctx.strokeStyle = "rgba(217, 119, 6, 0.24)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  for (let i = 0; i < cols; i += 1) {
    traceRRect(ctx, i * pw + 18 * scale + ox * 0.4, h * 0.12, pw - 36 * scale, floorY - h * 0.16, 8 * scale);
    ctx.stroke();
  }

  // Overhead judicial spotlight cone
  const cone = ctx.createRadialGradient(w * 0.5, h * 0.08, 12, w * 0.5, h * 0.38, w * 0.55);
  cone.addColorStop(0, "rgba(253, 230, 138, 0.24)");
  cone.addColorStop(1, "rgba(253, 230, 138, 0)");
  ctx.fillStyle = cone;
  ctx.fillRect(0, 0, w, floorY);

  // Golden Scales of Justice emblem centered behind bench
  const ex = w * 0.5 + ox * 0.5;
  const ey = h * 0.22;
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = Math.max(2, 3.5 * scale);
  ctx.beginPath();
  ctx.moveTo(ex, ey - 28 * scale);
  ctx.lineTo(ex, ey + 34 * scale);
  ctx.moveTo(ex - 48 * scale, ey - 10 * scale);
  ctx.lineTo(ex + 48 * scale, ey - 10 * scale);
  ctx.moveTo(ex - 26 * scale, ey + 34 * scale);
  ctx.lineTo(ex + 26 * scale, ey + 34 * scale);
  ctx.stroke();

  // Floor line
  ctx.fillStyle = "#1c1008";
  ctx.fillRect(0, floorY, w, h - floorY);
  ctx.restore();
}

function drawCourtroomStageFg(ctx, w, h, floorY, scale) {
  const railY = floorY - Math.round(Math.min(w, h) * 0.085);
  ctx.save();
  ctx.fillStyle = "#451a03";
  ctx.fillRect(0, railY, w, h - railY);
  ctx.fillStyle = "#92400e";
  ctx.fillRect(0, railY, w, Math.max(8, 14 * scale));
  ctx.restore();
}

function drawSpaceCosmosBg(ctx, w, h, floorY, bgShift, scale, localTimeMs) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#02030a");
  grad.addColorStop(0.5, "#0b102c");
  grad.addColorStop(1, "#040612");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.3;
  // Soft cosmic nebula gradient
  const neb = ctx.createRadialGradient(w * 0.28 + ox, h * 0.28, 10, w * 0.28 + ox, h * 0.28, w * 0.52);
  neb.addColorStop(0, "rgba(139, 92, 246, 0.28)");
  neb.addColorStop(0.5, "rgba(14, 165, 233, 0.14)");
  neb.addColorStop(1, "rgba(2, 6, 23, 0)");
  ctx.fillStyle = neb;
  ctx.fillRect(0, 0, w, h);

  // Deterministic twinkling starfield (80 stars, SplitMix32 seeded)
  for (let i = 0; i < 80; i += 1) {
    const sx = ((hash32Unit(i * 31 + 7) * w + ox * (0.3 + hash32Unit(i * 19))) % w + w) % w;
    const sy = hash32Unit(i * 53 + 13) * h * 0.88;
    const r = (0.9 + hash32Unit(i * 71) * 2.1) * scale;
    const twinkle = 0.45 + 0.55 * Math.sin(localTimeMs * 0.003 + i * 1.9);
    ctx.fillStyle = `rgba(248, 250, 252, ${(twinkle * 0.85).toFixed(3)})`;
    ctx.beginPath();
    ctx.arc(sx, sy, Math.max(0.8, r), 0, Math.PI * 2);
    ctx.fill();
  }

  // Ringed planet silhouette
  const px = w * 0.76 + ox * 0.55;
  const py = h * 0.24;
  const pr = Math.max(28, 62 * scale);
  const pGrad = ctx.createRadialGradient(px - pr * 0.3, py - pr * 0.3, pr * 0.1, px, py, pr);
  pGrad.addColorStop(0, "#38bdf8");
  pGrad.addColorStop(1, "#1e1b4b");
  ctx.fillStyle = pGrad;
  ctx.beginPath();
  ctx.arc(px, py, pr, 0, Math.PI * 2);
  ctx.fill();

  ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
  ctx.lineWidth = Math.max(2, 4 * scale);
  ctx.beginPath();
  if (typeof ctx.ellipse === "function") {
    ctx.ellipse(px, py, pr * 1.75, pr * 0.42, -0.24, 0, Math.PI * 2);
  } else {
    ctx.arc(px, py, pr * 1.35, 0, Math.PI * 2);
  }
  ctx.stroke();

  // Glowing orbital platform baseline
  ctx.strokeStyle = "rgba(56, 189, 248, 0.48)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.moveTo(w * 0.06, floorY);
  ctx.lineTo(w * 0.94, floorY);
  ctx.stroke();
  ctx.restore();
}

function drawTimelineCorridorBg(ctx, w, h, floorY, bgShift, scale, accent) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#090f21");
  grad.addColorStop(0.55, "#152347");
  grad.addColorStop(1, "#070b18");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const vpX = w * 0.5 + (bgShift?.offsetX || 0) * 0.4;
  const vpY = floorY - 220 * scale;
  const col = sanitizeCssColor(accent, "#38bdf8");

  // 2.5D receding perspective corridor arches
  for (let i = 1; i <= 5; i += 1) {
    const f = i / 5;
    const aw = w * (0.18 + f * 0.78);
    const ah = (floorY - h * 0.12) * (0.28 + f * 0.72);
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.14 + f * 0.28;
    ctx.lineWidth = Math.max(1.2, (1.5 + f * 2.5) * scale);
    traceRRect(ctx, vpX - aw * 0.5, vpY - ah * 0.48, aw, ah, 18 * scale);
    ctx.stroke();
  }

  // Perspective floor radial lines cleanly clipped at horizon `floorY` -> bottom edge `h`
  ctx.globalAlpha = 0.25;
  ctx.lineWidth = Math.max(1, 1.8 * scale);
  const rayOriginY = vpY + 40 * scale;
  const spanY = Math.max(1, h - rayOriginY);
  const tHorizon = finiteClamp((floorY - rayOriginY) / spanY, 0, 1, 0);
  for (let i = -4; i <= 4; i += 1) {
    const endX = vpX + i * (w * 0.22);
    const startX = vpX + (endX - vpX) * tHorizon;
    ctx.beginPath();
    ctx.moveTo(startX, floorY);
    ctx.lineTo(endX, h);
    ctx.stroke();
  }

  // Harmonic horizontal floor bars
  for (let k = 1; k <= 6; k += 1) {
    const y = floorY + Math.pow(k / 6, 1.7) * (h - floorY);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawStockExchangeFloorBg(ctx, w, h, floorY, bgShift, scale, localTimeMs) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#050b14");
  grad.addColorStop(0.68, "#0b192c");
  grad.addColorStop(1, "#040810");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.35;
  // Top LED ticker tape band
  const bandY = h * 0.1;
  const bandH = Math.max(28, 44 * scale);
  ctx.fillStyle = "#020617";
  ctx.fillRect(0, bandY, w, bandH);
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = Math.max(1.2, 2 * scale);
  ctx.beginPath();
  ctx.moveTo(0, bandY + bandH);
  ctx.lineTo(w, bandY + bandH);
  ctx.stroke();

  // Multi-panel candlestick trading screens
  const panels = [0.06, 0.37, 0.68];
  const pw = w * 0.26;
  const ph = Math.max(120, 210 * scale);
  const py = bandY + bandH + 28 * scale;
  for (let p = 0; p < panels.length; p += 1) {
    const px = w * panels[p] + ox;
    ctx.fillStyle = "rgba(15, 23, 42, 0.9)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.3)";
    ctx.lineWidth = Math.max(1.2, 2 * scale);
    traceRRect(ctx, px, py, pw, ph, 10 * scale);
    ctx.fill();
    ctx.stroke();

    // Deterministic candlesticks
    const bars = 8;
    const stepX = (pw - 24 * scale) / bars;
    for (let b = 0; b < bars; b += 1) {
      const v = hash32Unit(p * 101 + b * 23);
      const up = (b + p) % 3 !== 0;
      const bh = (0.18 + v * 0.5) * (ph - 30 * scale);
      const bx = px + 14 * scale + b * stepX;
      const by = py + ph - 18 * scale - bh - Math.sin(localTimeMs * 0.002 + b) * 4 * scale;
      ctx.fillStyle = up ? "#10b981" : "#f43f5e";
      ctx.fillRect(bx, by, Math.max(4, stepX * 0.58), bh);
    }
  }

  ctx.strokeStyle = "rgba(16, 185, 129, 0.38)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.moveTo(0, floorY);
  ctx.lineTo(w, floorY);
  ctx.stroke();
  ctx.restore();
}

function drawNoirRainyAlleyBg(ctx, w, h, floorY, bgShift, scale, localTimeMs) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#05070d");
  grad.addColorStop(0.6, "#111827");
  grad.addColorStop(1, "#03050a");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.5;
  // Converging dark alley brick walls
  ctx.fillStyle = "#0b1120";
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(w * 0.3 + ox, h * 0.18);
  ctx.lineTo(w * 0.3 + ox, floorY);
  ctx.lineTo(0, floorY);
  ctx.closePath();
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(w, 0);
  ctx.lineTo(w * 0.7 + ox, h * 0.18);
  ctx.lineTo(w * 0.7 + ox, floorY);
  ctx.lineTo(w, floorY);
  ctx.closePath();
  ctx.fill();

  // Distant fog backlight + neon reflection on wet street
  const mist = ctx.createRadialGradient(w * 0.5 + ox * 0.6, floorY - 120 * scale, 10, w * 0.5 + ox * 0.6, floorY - 120 * scale, w * 0.45);
  mist.addColorStop(0, "rgba(148, 163, 184, 0.32)");
  mist.addColorStop(1, "rgba(15, 23, 42, 0)");
  ctx.fillStyle = mist;
  ctx.fillRect(0, 0, w, floorY);

  // Wet asphalt puddle reflections
  ctx.fillStyle = "#090d16";
  ctx.fillRect(0, floorY, w, h - floorY);
  const refl = ctx.createLinearGradient(0, floorY, 0, h);
  refl.addColorStop(0, "rgba(244, 63, 94, 0.22)");
  refl.addColorStop(0.5, "rgba(56, 189, 248, 0.12)");
  refl.addColorStop(1, "rgba(2, 6, 23, 0)");
  ctx.fillStyle = refl;
  ctx.fillRect(w * 0.25, floorY, w * 0.5, h - floorY);

  // Deterministic diagonal rain streaks (stateless f(t))
  ctx.strokeStyle = "rgba(203, 213, 225, 0.22)";
  ctx.lineWidth = Math.max(1, 1.3 * scale);
  ctx.beginPath();
  for (let i = 0; i < 48; i += 1) {
    const phase = (localTimeMs * 0.0014 + hash32Unit(i * 41)) % 1;
    const rx = hash32Unit(i * 19 + 5) * w;
    const ry = phase * h;
    ctx.moveTo(rx, ry);
    ctx.lineTo(rx - 8 * scale, ry + 26 * scale);
  }
  ctx.stroke();
  ctx.restore();
}

function drawNewsroomDeskBg(ctx, w, h, floorY, bgShift, scale, accent) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#0a1633");
  grad.addColorStop(0.65, "#172554");
  grad.addColorStop(1, "#090d1e");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.45;
  // Broadcast world-map dot matrix screen
  fillWithCachedTexture(ctx, "dot_grid", w, floorY, {
    size: Math.max(20, Math.round(32 * scale)),
    color: "rgba(96, 165, 250, 0.22)",
    dotRadius: Math.max(1.2, 2.2 * scale),
    offsetX: ox,
  });

  // Curved LED broadcast stripes
  ctx.strokeStyle = sanitizeCssColor(accent, "#ef4444");
  ctx.lineWidth = Math.max(3, 5 * scale);
  ctx.beginPath();
  ctx.moveTo(0, h * 0.16);
  ctx.lineTo(w, h * 0.16);
  ctx.stroke();

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = Math.max(2, 3.5 * scale);
  ctx.beginPath();
  ctx.moveTo(0, floorY - 36 * scale);
  ctx.lineTo(w, floorY - 36 * scale);
  ctx.stroke();
  ctx.restore();
}

function drawNewsroomDeskFg(ctx, w, h, floorY, scale, accent) {
  const deskY = floorY - Math.round(Math.min(w, h) * 0.085);
  ctx.save();
  const deskGrad = ctx.createLinearGradient(0, deskY, 0, h);
  deskGrad.addColorStop(0, "#1e293b");
  deskGrad.addColorStop(0.25, "#0f172a");
  deskGrad.addColorStop(1, "#020617");
  ctx.fillStyle = deskGrad;
  ctx.fillRect(0, deskY, w, h - deskY);

  ctx.fillStyle = sanitizeCssColor(accent, "#38bdf8");
  ctx.fillRect(0, deskY, w, Math.max(5, 8 * scale));
  ctx.restore();
}

function drawHistoryParchmentMapBg(ctx, w, h, floorY, bgShift, scale) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#f5e6c8");
  grad.addColorStop(0.55, "#e9d2a6");
  grad.addColorStop(1, "#d5b57c");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.35;
  fillWithCachedTexture(ctx, "paper_fiber", w, h, {
    size: 128,
    color: "rgba(120, 53, 15, 0.10)",
    offsetX: ox,
  });

  // Cartographic latitude / longitude graticule
  ctx.strokeStyle = "rgba(120, 53, 15, 0.22)";
  ctx.lineWidth = Math.max(1, 1.5 * scale);
  for (let i = 1; i <= 5; i += 1) {
    const gx = (w / 6) * i + ox * 0.4;
    ctx.beginPath();
    ctx.moveTo(gx, 0);
    ctx.lineTo(gx, h);
    ctx.stroke();
  }
  for (let j = 1; j <= 7; j += 1) {
    const gy = (h / 8) * j;
    ctx.beginPath();
    ctx.moveTo(0, gy);
    ctx.lineTo(w, gy);
    ctx.stroke();
  }

  // Compass rose in top-left map quadrant
  const cx = w * 0.18 + ox * 0.5;
  const cy = h * 0.18;
  const cr = Math.max(22, 46 * scale);
  ctx.strokeStyle = "rgba(120, 53, 15, 0.52)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.arc(cx, cy, cr, 0, Math.PI * 2);
  ctx.moveTo(cx - cr * 1.25, cy);
  ctx.lineTo(cx + cr * 1.25, cy);
  ctx.moveTo(cx, cy - cr * 1.25);
  ctx.lineTo(cx, cy + cr * 1.25);
  ctx.stroke();

  // Historic trade route dotted path
  ctx.strokeStyle = "rgba(185, 28, 28, 0.45)";
  ctx.lineWidth = Math.max(2, 3.5 * scale);
  if (typeof ctx.setLineDash === "function") ctx.setLineDash([8 * scale, 8 * scale]);
  ctx.beginPath();
  ctx.moveTo(w * 0.08 + ox, floorY - 120 * scale);
  ctx.lineTo(w * 0.36 + ox, floorY - 190 * scale);
  ctx.lineTo(w * 0.68 + ox, floorY - 140 * scale);
  ctx.lineTo(w * 0.92 + ox, floorY - 220 * scale);
  ctx.stroke();
  if (typeof ctx.setLineDash === "function") ctx.setLineDash([]);

  ctx.strokeStyle = "rgba(120, 53, 15, 0.42)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.moveTo(w * 0.06, floorY);
  ctx.lineTo(w * 0.94, floorY);
  ctx.stroke();
  ctx.restore();
}

function drawCyberServerRoomBg(ctx, w, h, floorY, bgShift, scale, localTimeMs) {
  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, "#030712");
  grad.addColorStop(0.65, "#091526");
  grad.addColorStop(1, "#020617");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  ctx.save();
  const ox = (bgShift?.offsetX || 0) * 0.45;
  const rackPositions = [0.06, 0.25, 0.75, 0.94];
  const rw = w * 0.16;
  const rh = floorY - h * 0.14;
  const ry = h * 0.14;
  const tick = Math.floor(finiteClamp(localTimeMs, 0, 3_600_000, 0) / 180);

  for (let ri = 0; ri < rackPositions.length; ri += 1) {
    const rx = w * rackPositions[ri] - rw * 0.5 + ox;
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = "rgba(34, 211, 238, 0.28)";
    ctx.lineWidth = Math.max(1.2, 2 * scale);
    ctx.fillRect(rx, ry, rw, rh);
    ctx.beginPath();
    ctx.rect(rx, ry, rw, rh);
    ctx.stroke();

    // Deterministic blinking server rack LEDs
    const rows = 9;
    const stepY = (rh - 24 * scale) / rows;
    for (let r = 0; r < rows; r += 1) {
      const ly = ry + 14 * scale + r * stepY;
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(rx + 8 * scale, ly, rw - 16 * scale, Math.max(4, stepY * 0.55));
      for (let d = 0; d < 3; d += 1) {
        const blink = hash32Unit(ri * 131 + r * 29 + d * 7 + tick) > 0.35;
        ctx.fillStyle = blink ? (d === 2 ? "#22d3ee" : "#10b981") : "rgba(51, 65, 85, 0.5)";
        ctx.fillRect(rx + 12 * scale + d * 12 * scale, ly + 4 * scale, 5 * scale, 5 * scale);
      }
    }
  }

  // Center corridor neon floor rails
  ctx.strokeStyle = "rgba(34, 211, 238, 0.5)";
  ctx.lineWidth = Math.max(1.5, 2.5 * scale);
  ctx.beginPath();
  ctx.moveTo(w * 0.34, floorY);
  ctx.lineTo(w * 0.2, h);
  ctx.moveTo(w * 0.66, floorY);
  ctx.lineTo(w * 0.8, h);
  ctx.moveTo(0, floorY);
  ctx.lineTo(w, floorY);
  ctx.stroke();
  ctx.restore();
}

/**
 * Render one of the 11 extended studio environment backgrounds.
 * Returns `true` if `envType` was handled.
 */
export function renderExtendedEnvironmentBackground(ctx, envType, params) {
  const key = safeString(envType, "").toLowerCase();
  const { width: w, height: h, floorY, bgShift, scale, envCfg, localTimeMs, accentColor } = params;
  const safeCfg = safePlainObject(envCfg);

  switch (key) {
    case "podcast_studio":
      drawPodcastStudioBg(ctx, w, h, floorY, bgShift, scale, accentColor);
      return true;
    case "street_city":
      drawStreetCityBg(ctx, w, h, floorY, bgShift, scale, safeCfg);
      return true;
    case "classroom_board":
      drawClassroomBoardBg(ctx, w, h, floorY, bgShift, scale);
      return true;
    case "courtroom_stage":
      drawCourtroomStageBg(ctx, w, h, floorY, bgShift, scale);
      return true;
    case "space_cosmos":
      drawSpaceCosmosBg(ctx, w, h, floorY, bgShift, scale, localTimeMs || 0);
      return true;
    case "timeline_corridor":
      drawTimelineCorridorBg(ctx, w, h, floorY, bgShift, scale, accentColor);
      return true;
    case "stock_exchange_floor":
      drawStockExchangeFloorBg(ctx, w, h, floorY, bgShift, scale, localTimeMs || 0);
      return true;
    case "noir_rainy_alley":
      drawNoirRainyAlleyBg(ctx, w, h, floorY, bgShift, scale, localTimeMs || 0);
      return true;
    case "newsroom_desk":
      drawNewsroomDeskBg(ctx, w, h, floorY, bgShift, scale, accentColor);
      return true;
    case "history_parchment_map":
      drawHistoryParchmentMapBg(ctx, w, h, floorY, bgShift, scale);
      return true;
    case "cyber_server_room":
      drawCyberServerRoomBg(ctx, w, h, floorY, bgShift, scale, localTimeMs || 0);
      return true;
    default:
      return false;
  }
}

/**
 * Render optional foreground elements for extended environments (podcast desk, courtroom rail, newsroom desk).
 */
export function renderExtendedEnvironmentForeground(ctx, envType, params) {
  const key = safeString(envType, "").toLowerCase();
  const { width: w, height: h, floorY, scale, envCfg, accentColor } = params;
  if (safePlainObject(envCfg).desk === false) return false;

  if (key === "podcast_studio") {
    drawPodcastStudioFg(ctx, w, h, floorY, scale);
    return true;
  }
  if (key === "courtroom_stage") {
    drawCourtroomStageFg(ctx, w, h, floorY, scale);
    return true;
  }
  if (key === "newsroom_desk") {
    drawNewsroomDeskFg(ctx, w, h, floorY, scale, accentColor);
    return true;
  }
  return false;
}
