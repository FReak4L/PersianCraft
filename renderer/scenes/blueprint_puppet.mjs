/**
 * Blueprint Puppet Scene — deterministic 2-bone IK presenter over themed drafting grid.
 * Extracted cleanly from the v1.x stage canvas and generalized for ThemePackV2 + multi-aspect.
 */

import { evaluateSpringAt, quantizeOnTwos } from "../engine/spring.mjs";
import { solveTwoBoneIK } from "../engine/ik2bone.mjs";
import { evaluateEyeState } from "../engine/eye_fsm.mjs";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#0b1930",
  bg_mid: "#0f2744",
  bg_end: "#071120",
  surface: "#1e293b",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#f8fafc",
  stroke: "#0f172a",
});

/**
 * Safely clear a host DOM node without raw HTML injection.
 * @param {HTMLElement | null | undefined} el
 */
function clearHost(el) {
  if (!el) {
    return;
  }
  if (typeof el.replaceChildren === "function") {
    el.replaceChildren();
    return;
  }
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

/**
 * Resolve theme colors with legacy blueprint fallbacks.
 * @param {object | null | undefined} theme
 */
function readPalette(theme) {
  const p = theme?.palette && typeof theme.palette === "object" ? theme.palette : {};
  return {
    bg: typeof p.bg === "string" && p.bg ? p.bg : DEFAULT_PALETTE.bg,
    bg_mid: typeof p.bg_mid === "string" && p.bg_mid ? p.bg_mid : p.surface || DEFAULT_PALETTE.bg_mid,
    bg_end: typeof p.bg_end === "string" && p.bg_end ? p.bg_end : DEFAULT_PALETTE.bg_end,
    surface: typeof p.surface === "string" && p.surface ? p.surface : DEFAULT_PALETTE.surface,
    primary: typeof p.primary === "string" && p.primary ? p.primary : DEFAULT_PALETTE.primary,
    accent: typeof p.accent === "string" && p.accent ? p.accent : DEFAULT_PALETTE.accent,
    text: typeof p.text === "string" && p.text ? p.text : DEFAULT_PALETTE.text,
    stroke: DEFAULT_PALETTE.stroke,
  };
}

const VALID_VISEMES = new Set(["A", "B", "C", "D", "E", "F", "G", "H", "X"]);

/**
 * Resolve the active Preston Blair / Rhubarb viseme shape (`A..H, X`) at `timeMs`.
 *
 * @param {Array<{ start_ms?: number, end_ms?: number, viseme?: string, value?: string }> | null | undefined} visemeCues
 * @param {number} timeMs
 * @param {string} [fallbackViseme="X"]
 * @returns {string}
 */
export function resolveVisemeAtTime(visemeCues, timeMs, fallbackViseme = "X") {
  const safeFallback = VALID_VISEMES.has(String(fallbackViseme || "X").toUpperCase())
    ? String(fallbackViseme || "X").toUpperCase()
    : "X";
  if (!Array.isArray(visemeCues) || visemeCues.length === 0) {
    return safeFallback;
  }
  const t = Number.isFinite(timeMs) ? timeMs : 0;
  for (let i = 0; i < visemeCues.length; i += 1) {
    const cue = visemeCues[i];
    if (!cue || typeof cue !== "object") {
      continue;
    }
    const startMs = Number(cue.start_ms ?? 0);
    const endMs = Number(cue.end_ms ?? startMs);
    if (t >= startMs && t < endMs) {
      const code = String(cue.viseme || cue.value || safeFallback).trim().toUpperCase();
      return VALID_VISEMES.has(code) ? code : safeFallback;
    }
  }
  return safeFallback;
}

/**
 * Draw deterministic 2D Preston Blair / Rhubarb lip-sync mouth shape (`A..H, X`) on Canvas2D.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {{ cx: number, mouthY: number, scale: number, viseme: string, palette: object, emotion?: string }} opts
 */
export function drawPuppetMouth(ctx, { cx, mouthY, scale, viseme, palette, emotion = "neutral" }) {
  const shape = VALID_VISEMES.has(String(viseme || "X").toUpperCase())
    ? String(viseme || "X").toUpperCase()
    : "X";
  const stroke = palette?.stroke || DEFAULT_PALETTE.stroke;
  const tongueColor = "#f43f5e";
  const cavityColor = "#1e1b4b";
  const teethColor = "#ffffff";

  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = Math.max(2.2, 5.5 * scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (shape === "X") {
    // Idle closed neutral/smile curve
    const smileLift = emotion === "serious" || emotion === "shocked" ? 0 : 10 * scale;
    ctx.beginPath();
    ctx.moveTo(cx - 26 * scale, mouthY);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(cx, mouthY + smileLift, cx + 26 * scale, mouthY);
    } else {
      ctx.lineTo(cx, mouthY + smileLift * 0.5);
      ctx.lineTo(cx + 26 * scale, mouthY);
    }
    ctx.stroke();
  } else if (shape === "A") {
    // Bilabial closed pressed lips (M/B/P)
    ctx.beginPath();
    ctx.moveTo(cx - 28 * scale, mouthY + 2 * scale);
    ctx.lineTo(cx + 28 * scale, mouthY + 2 * scale);
    ctx.stroke();
  } else if (shape === "B") {
    // Clenched teeth consonants (S/T/K/D/R/N)
    const w = 48 * scale;
    const h = 14 * scale;
    ctx.fillStyle = teethColor;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(cx - w * 0.5, mouthY - h * 0.5, w, h, 5 * scale);
    } else {
      ctx.rect(cx - w * 0.5, mouthY - h * 0.5, w, h);
    }
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - w * 0.45, mouthY);
    ctx.lineTo(cx + w * 0.45, mouthY);
    ctx.stroke();
  } else if (shape === "C") {
    // Mid-open vowel (E/I)
    ctx.fillStyle = cavityColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY + 2 * scale, 26 * scale, 14 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = tongueColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY + 10 * scale, 14 * scale, 5 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
  } else if (shape === "D") {
    // Wide open vowel (A / Ā)
    ctx.fillStyle = cavityColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY + 6 * scale, 30 * scale, 24 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    // Upper teeth bar
    ctx.fillStyle = teethColor;
    ctx.beginPath();
    ctx.rect(cx - 20 * scale, mouthY - 14 * scale, 40 * scale, 8 * scale);
    ctx.fill();
    // Tongue arc at bottom
    ctx.fillStyle = tongueColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY + 20 * scale, 16 * scale, 7 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
  } else if (shape === "E") {
    // Rounded mid vowel (O)
    ctx.fillStyle = cavityColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY + 4 * scale, 18 * scale, 20 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (shape === "F") {
    // Puckered tight O-ring (U/W)
    ctx.fillStyle = cavityColor;
    ctx.beginPath();
    ctx.arc(cx, mouthY + 4 * scale, 12 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (shape === "G") {
    // Upper teeth biting lower lip (F/V)
    ctx.fillStyle = teethColor;
    ctx.beginPath();
    ctx.rect(cx - 22 * scale, mouthY - 6 * scale, 44 * scale, 9 * scale);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - 26 * scale, mouthY + 6 * scale);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(cx, mouthY + 12 * scale, cx + 26 * scale, mouthY + 6 * scale);
    } else {
      ctx.lineTo(cx + 26 * scale, mouthY + 6 * scale);
    }
    ctx.stroke();
  } else if (shape === "H") {
    // Open mouth with raised tongue tip (L)
    ctx.fillStyle = cavityColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY + 4 * scale, 24 * scale, 17 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = tongueColor;
    ctx.beginPath();
    ctx.ellipse(cx, mouthY - 1 * scale, 13 * scale, 7 * scale, 0, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.restore();
}

/**
 * Render the deterministic blueprint puppet scene at `state.localTimeMs`.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{ sceneType: string, puppetEnabled: boolean, scale: number, viseme: string }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Number(state?.fps || 60);
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const seed = Number.isFinite(state?.seed) ? Number(state.seed) : 42;
  const palette = readPalette(state?.theme);
  const scale = Math.min(width / 1080, height / 1920);

  const beatProps = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};
  const bundlePuppet = state?.bundle?.puppet && typeof state.bundle.puppet === "object" ? state.bundle.puppet : {};
  const puppetCfg = {
    ...bundlePuppet,
    ...(beatProps.puppet && typeof beatProps.puppet === "object" ? beatProps.puppet : {}),
  };
  if (typeof beatProps.emotion === "string" && beatProps.emotion) {
    puppetCfg.emotion = beatProps.emotion;
  }
  if (typeof beatProps.enabled === "boolean") {
    puppetCfg.enabled = beatProps.enabled;
  }

  const puppetEnabled = puppetCfg.enabled !== false;
  const explicitViseme =
    typeof puppetCfg.viseme === "string" && puppetCfg.viseme.trim()
      ? puppetCfg.viseme.trim().toUpperCase()
      : null;
  const visemeCues = Array.isArray(puppetCfg.visemeCues)
    ? puppetCfg.visemeCues
    : Array.isArray(beatProps.visemeCues)
      ? beatProps.visemeCues
      : Array.isArray(state?.visemeCues)
        ? state.visemeCues
        : null;
  const activeViseme = explicitViseme && VALID_VISEMES.has(explicitViseme)
    ? explicitViseme
    : resolveVisemeAtTime(visemeCues, localTimeMs, "X");

  if (!ctx) {
    return { sceneType: "blueprint_puppet", puppetEnabled, scale, viseme: activeViseme };
  }

  const timeSec = localTimeMs / 1000;
  const puppetTimeSec = quantizeOnTwos(timeSec, Math.min(30, Math.max(1, fps)));

  // 1. Deterministic themed gradient & subtle blueprint drafting grid
  const bg = ctx.createLinearGradient(0, 0, 0, height);
  bg.addColorStop(0, palette.bg);
  bg.addColorStop(0.55, palette.bg_mid);
  bg.addColorStop(1, palette.bg_end);
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, width, height);

  ctx.save();
  ctx.strokeStyle = palette.primary;
  ctx.globalAlpha = 0.1;
  ctx.lineWidth = Math.max(1, scale);
  const gridStep = Math.max(24, Math.round(60 * scale));
  ctx.beginPath();
  for (let x = 0; x <= width; x += gridStep) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
  }
  for (let y = 0; y <= height; y += gridStep) {
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();
  ctx.restore();

  if (!puppetEnabled) {
    return { sceneType: "blueprint_puppet", puppetEnabled: false, scale, viseme: activeViseme };
  }

  // 2. Entrance spring bounce & quantized proportional puppet rig
  const entry = evaluateSpringAt({
    from: 180 * scale,
    to: 0,
    timeSec: puppetTimeSec,
    stiffness: 180,
    damping: 20,
    mass: 1,
    fps: 30,
  });

  const cx = width * 0.5;
  const bodyY = height * 0.54 + entry.value + Math.sin(puppetTimeSec * 2.4) * (6 * scale);
  const headY = bodyY - 210 * scale;

  // Ambient halo behind presenter
  ctx.save();
  const halo = ctx.createRadialGradient(cx, headY + 40 * scale, 20 * scale, cx, headY + 40 * scale, 340 * scale);
  halo.addColorStop(0, "rgba(56, 189, 248, 0.16)");
  halo.addColorStop(1, "rgba(56, 189, 248, 0)");
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, headY + 40 * scale, 340 * scale, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Torso
  ctx.fillStyle = palette.surface;
  ctx.strokeStyle = palette.primary;
  ctx.lineWidth = Math.max(2, 5 * scale);
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(cx - 120 * scale, bodyY - 90 * scale, 240 * scale, 260 * scale, 48 * scale);
  } else {
    ctx.rect(cx - 120 * scale, bodyY - 90 * scale, 240 * scale, 260 * scale);
  }
  ctx.fill();
  ctx.stroke();

  // Accent lapel stripe
  ctx.fillStyle = palette.accent;
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(cx - 28 * scale, bodyY - 40 * scale, 56 * scale, 12 * scale, 6 * scale);
  } else {
    ctx.rect(cx - 28 * scale, bodyY - 40 * scale, 56 * scale, 12 * scale);
  }
  ctx.fill();

  // Two-bone IK gesture arm
  const shoulder = { x: cx + 110 * scale, y: bodyY - 30 * scale };
  const handTarget = {
    x: cx + (235 + Math.cos(puppetTimeSec * 2.2) * 32) * scale,
    y: bodyY + (-90 + Math.sin(puppetTimeSec * 3.1) * 44) * scale,
  };
  const ik = solveTwoBoneIK({
    root: shoulder,
    target: handTarget,
    len1: 125 * scale,
    len2: 115 * scale,
    bendDir: 1,
  });

  ctx.strokeStyle = palette.text;
  ctx.lineWidth = Math.max(6, 18 * scale);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(shoulder.x, shoulder.y);
  ctx.lineTo(ik.elbow.x, ik.elbow.y);
  ctx.lineTo(ik.end.x, ik.end.y);
  ctx.stroke();

  // Head
  ctx.fillStyle = "#f8fafc";
  ctx.strokeStyle = palette.stroke;
  ctx.lineWidth = Math.max(2, 6 * scale);
  ctx.beginPath();
  ctx.arc(cx, headY, 108 * scale, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Deterministic Eye FSM
  const emotion = String(puppetCfg.emotion || "neutral");
  const eye = evaluateEyeState({
    timeMs: localTimeMs,
    emotion,
    targetGazeX: Math.sin(puppetTimeSec * 0.9) * 0.35,
    targetGazeY: -0.05,
    seed,
  });

  const eyeOffsets = [-38 * scale, 38 * scale];
  for (const ox of eyeOffsets) {
    const ex = cx + ox;
    const ey = headY - 12 * scale;
    const eyeH = Math.max(2 * scale, 22 * scale * eye.openness);

    ctx.fillStyle = palette.stroke;
    ctx.beginPath();
    ctx.ellipse(ex, ey, 16 * scale, eyeH, 0, 0, Math.PI * 2);
    ctx.fill();

    if (eye.openness > 0.25) {
      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(
        ex + eye.pupilX * 5 * scale - 3 * scale,
        ey + eye.pupilY * 4 * scale - 4 * scale,
        4.5 * scale,
        0,
        Math.PI * 2,
      );
      ctx.fill();
    }

    // Eyebrow
    ctx.save();
    ctx.translate(ex, ey - 32 * scale);
    const tiltSign = ox < 0 ? 1 : -1;
    ctx.rotate((tiltSign * eye.browTiltDeg * Math.PI) / 180);
    ctx.strokeStyle = palette.stroke;
    ctx.lineWidth = Math.max(2.5, 7 * scale);
    ctx.beginPath();
    ctx.moveTo(-18 * scale, 0);
    ctx.lineTo(18 * scale, 0);
    ctx.stroke();
    ctx.restore();
  }

  // Deterministic 2D Lip-Sync Viseme Mouth (Preston Blair / Rhubarb A..H, X)
  drawPuppetMouth(ctx, {
    cx,
    mouthY: headY + 46 * scale,
    scale,
    viseme: activeViseme,
    palette,
    emotion,
  });

  return { sceneType: "blueprint_puppet", puppetEnabled: true, scale, viseme: activeViseme };
}
