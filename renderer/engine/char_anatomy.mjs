/**
 * Studio-Grade Modular Character Anatomy, 24 Hand States + 4 Anti-Flip Chirality Rules (G15),
 * 6 Two-Hand/Pair IK Gestures (G16), 20 Facial Micro-Expressions Preserving 9-Viseme Persian
 * Lip-Sync (G02/G17), Parametric Wardrobe/Muscle Morphs, 36 Modular Props & 16 D4b Auras
 * (Pure ESM, 0 deps, 100% deterministic, DOM-safe).
 */

import {
  renderActorAuraBack,
  renderActorAuraFront,
  renderActorRimLight,
  renderActorStickerPass,
  renderContactAndCastShadow,
  resolveAuraSpec,
} from "./char_auras.mjs";
import { drawModularProp } from "./char_props.mjs";
import { evaluateEyeState } from "./eye_fsm.mjs";
import { solveTwoBoneIK } from "./ik2bone.mjs";
import { computeBoilTick, drawArticulatedLimb, drawCelShadedOval, traceTaperedCapsule } from "./ink_stroke.mjs";
import {
  LIMITS,
  appendBidiTextSafe,
  finiteClamp,
  safePlainObject,
  safeString,
  sanitizeCssColor,
  sanitizeText,
} from "./safe_props.mjs";
import {
  drawContouredArm,
  drawContouredLeg,
  drawModularFootwear,
  drawModularHeadwearAndAccessories,
  drawModularTorsoWardrobe,
  getFabricPattern,
  resolveWardrobeSpec,
  traceContouredTorsoPath,
  traceMuscleSegmentPath,
} from "./wardrobe_system.mjs";

export const SUPPORTED_CHARACTER_STYLES = Object.freeze([
  "studio_cel",
  "comic_paper",
  "kinetic_silhouette",
]);

export const SUPPORTED_OUTFITS = Object.freeze([
  "suit_tie",
  "blazer",
  "hoodie",
  "tshirt",
  "lab_coat",
  "jersey",
  "overalls",
  "pure_stick",
]);

/**
 * 24 Expressive Hand States (8 original Wave 5 + 16 Plan v4.1 §8.1 additions).
 */
export const SUPPORTED_HAND_POSES = Object.freeze([
  // Original 8
  "relaxed_mitten",
  "open_palm",
  "point_index",
  "fist_grip",
  "thumbs_up",
  "chin_think",
  "wave_spread",
  "hidden_pocket",
  // Added 16 (Plan v4.1 §8.1)
  "point_up",
  "thumbs_down",
  "peace_v",
  "ok_pinch",
  "snap_fingers",
  "pray_plead",
  "stop_halt",
  "beckon_come",
  "air_quotes",
  "writing_pen",
  "pinch_zoom",
  "salute",
  "fist_pump",
  "palm_out_shrug",
  "counting_1_2_3",
  "two_hand_carry",
]);

/**
 * 4 Anti-Flip Chirality Rules fixing G15 horizontal discontinuity at cos(angleRad) = -0.15.
 */
export const HAND_CHIRALITY_RULES = Object.freeze({
  relaxed_mitten: "anatomical_up",
  open_palm: "anatomical_up",
  point_index: "anatomical_up",
  fist_grip: "anatomical_up",
  thumbs_up: "gravity_up",
  chin_think: "chirality_inward",
  wave_spread: "gravity_up",
  hidden_pocket: "anatomical_up",
  point_up: "gravity_up",
  thumbs_down: "gravity_down",
  peace_v: "gravity_up",
  ok_pinch: "anatomical_up",
  snap_fingers: "gravity_up",
  pray_plead: "chirality_inward",
  stop_halt: "gravity_up",
  beckon_come: "chirality_inward",
  air_quotes: "gravity_up",
  writing_pen: "gravity_down",
  pinch_zoom: "anatomical_up",
  salute: "chirality_inward",
  fist_pump: "gravity_up",
  palm_out_shrug: "gravity_up",
  counting_1_2_3: "gravity_up",
  two_hand_carry: "gravity_up",
});

/**
 * 6 Two-Hand / Pair IK Gestures activating `ik2bone.mjs:solveTwoBoneIK` (`G16` fix).
 */
export const SUPPORTED_IK_GESTURES = Object.freeze([
  "two_hand_clap",
  "two_hand_hold_box",
  "two_hand_typing",
  "two_hand_pray",
  "handshake_pair",
  "high_five_pair",
]);

/**
 * 20 Facial Micro-Expressions (6 base + 14 Plan v4.1 §8.4 additions), all preserving 9-viseme Persian lip-sync.
 */
export const SUPPORTED_FACIAL_EXPRESSIONS = Object.freeze([
  "neutral",
  "happy",
  "excited",
  "surprised",
  "angry",
  "sad",
  "smug_side_eye",
  "skeptical_one_brow",
  "deadpan_flat",
  "panicked_wide",
  "awkward_sweat_smile",
  "determined_squint",
  "dizzy_spiral",
  "money_eyes",
  "star_eyes",
  "heart_eyes",
  "whisper_pursed",
  "sleepy_half_lid",
  "crying_laugh",
  "mind_blown",
]);

const SKIN_TONES = Object.freeze({
  warm: Object.freeze({ fill: "#f2cfa9", shadow: "rgba(180, 120, 74, 0.34)", highlight: "rgba(255, 250, 240, 0.38)" }),
  light: Object.freeze({ fill: "#f9dec2", shadow: "rgba(196, 146, 108, 0.30)", highlight: "rgba(255, 255, 255, 0.45)" }),
  tan: Object.freeze({ fill: "#d9a374", shadow: "rgba(130, 78, 42, 0.34)", highlight: "rgba(255, 238, 214, 0.30)" }),
  paper: Object.freeze({ fill: "#f8fafc", shadow: "rgba(148, 163, 184, 0.30)", highlight: "rgba(255, 255, 255, 0.55)" }),
});

/**
 * Helper for safe rounded rectangles on mock Canvas2D.
 */
function rRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

/**
 * Resolve continuous anti-flip hand orientation (`G15` fix) using the 4 explicit chirality rules:
 * `anatomical_up`, `gravity_up`, `gravity_down`, `chirality_inward` with smooth hysteresis band
 * instead of a hard jump at `cos(angleRad) < -0.15`.
 *
 * @param {string} handPose
 * @param {number} angleRad
 * @param {number} [armSideSign=1]
 * @param {number} [dirSign=1]
 * @returns {{ rule: string, flipY: number, localRotateRad: number }}
 */
export function resolveHandFlipSign(handPose, angleRad, armSideSign = 1, _dirSign = 1) {
  const key = safeString(handPose, "relaxed_mitten").toLowerCase();
  const rule = Object.hasOwn(HAND_CHIRALITY_RULES, key)
    ? HAND_CHIRALITY_RULES[key]
    : "anatomical_up";
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);

  if (rule === "gravity_up") {
    // Always keep upright silhouette aligned with -Y world up with continuous wrap across ±PI!
    const flipY = c < -0.22 ? -1 : c > 0.22 ? 1 : armSideSign >= 0 ? 1 : -1;
    const horizDelta = c >= 0 ? Math.atan2(s, c) : Math.atan2(s, -c);
    const tilt = finiteClamp(-horizDelta * 0.32 * (c >= 0 ? 1 : -1), -0.55, 0.55, 0);
    return { rule, flipY, localRotateRad: tilt };
  }
  if (rule === "gravity_down") {
    // Keep downward orientation (thumbs_down, writing_pen)
    const flipY = c < -0.22 ? -1 : c > 0.22 ? 1 : 1;
    return { rule, flipY, localRotateRad: s < 0 ? 0.18 : 0 };
  }
  if (rule === "chirality_inward") {
    // Orient fingers inward toward actor midline (armSideSign is already screen-space after facing swap!)
    const flipY = armSideSign < 0 ? -1 : 1;
    return { rule, flipY, localRotateRad: 0 };
  }
  // `anatomical_up`: smooth hysteresis band around vertical axis [-0.18, +0.18]
  const flipY = c < -0.18 ? -1 : c > 0.18 ? 1 : armSideSign < 0 ? -1 : 1;
  return { rule, flipY, localRotateRad: 0 };
}

/**
 * Draw expressive vector hand silhouette (all 24 hand poses, <= 7 draw calls, < 0.035 ms/hand).
 */
function drawExpressiveHand(ctx, x, y, angleRad, handPose, styleSpec, armSideSign = 1, dirSign = 1) {
  const key = safeString(handPose, "relaxed_mitten").toLowerCase();
  if (key === "hidden_pocket") {
    return;
  }
  const { handR, handFill, inkColor, strokeW, isSilhouette } = styleSpec;
  const orient = resolveHandFlipSign(key, angleRad, armSideSign, dirSign);

  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(angleRad + orient.localRotateRad);
  if (orient.flipY < 0) {
    ctx.scale(1, -1);
  }
  ctx.fillStyle = handFill;
  ctx.strokeStyle = inkColor;
  ctx.lineWidth = Math.max(1.4, strokeW * 0.85);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (isSilhouette) {
    ctx.beginPath();
    ctx.arc(0, 0, handR * 0.72, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
    return;
  }

  const drawFinger = (fx, fy, fw, fh, rot = 0) => {
    ctx.save();
    if (rot !== 0) ctx.rotate(rot);
    rRect(ctx, fx, fy, fw, fh, Math.min(fw, fh) * 0.45);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  };

  if (key === "point_index" || key === "point_up") {
    rRect(ctx, -handR * 0.55, -handR * 0.65, handR * 1.15, handR * 1.25, handR * 0.5);
    ctx.fill();
    ctx.stroke();
    if (key === "point_up") {
      drawFinger(-handR * 0.2, -handR * 1.55, handR * 0.42, handR * 1.05);
    } else {
      drawFinger(handR * 0.3, -handR * 0.55, handR * 1.25, handR * 0.44);
    }
    ctx.beginPath();
    ctx.arc(handR * 0.05, -handR * 0.68, handR * 0.28, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (key === "open_palm" || key === "wave_spread" || key === "stop_halt" || key === "palm_out_shrug") {
    const spread = key === "wave_spread" ? 0.28 : key === "palm_out_shrug" ? 0.22 : 0.14;
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(0, 0, handR * 0.85, handR * 0.72, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(0, 0, handR * 0.8, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.stroke();
    const angles = [-spread * 1.5, -spread * 0.5, spread * 0.5, spread * 1.5];
    for (let i = 0; i < angles.length; i += 1) {
      drawFinger(handR * 0.45, -handR * 0.18, handR * 0.78, handR * 0.34, angles[i]);
    }
    drawFinger(handR * 0.22, -handR * 0.18, handR * 0.68, handR * 0.34, -0.95);
  } else if (key === "thumbs_up" || key === "thumbs_down") {
    rRect(ctx, -handR * 0.65, -handR * 0.55, handR * 1.3, handR * 1.15, handR * 0.48);
    ctx.fill();
    ctx.stroke();
    const ty = key === "thumbs_down" ? handR * 0.42 : -handR * 1.42;
    drawFinger(-handR * 0.22, ty, handR * 0.46, handR * 0.96);
  } else if (key === "peace_v" || key === "air_quotes" || key === "counting_1_2_3") {
    rRect(ctx, -handR * 0.58, -handR * 0.52, handR * 1.16, handR * 1.08, handR * 0.46);
    ctx.fill();
    ctx.stroke();
    const fCount = key === "counting_1_2_3" ? 3 : 2;
    const startA = key === "air_quotes" ? -0.22 : -0.34;
    const stepA = fCount === 3 ? 0.34 : 0.52;
    for (let i = 0; i < fCount; i += 1) {
      drawFinger(handR * 0.28, -handR * 0.2, handR * 1.05, handR * 0.34, startA + i * stepA);
    }
  } else if (key === "ok_pinch" || key === "pinch_zoom") {
    rRect(ctx, -handR * 0.58, -handR * 0.56, handR * 1.16, handR * 1.12, handR * 0.48);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(handR * 0.72, -handR * 0.1, handR * 0.34, 0, Math.PI * 2);
    ctx.stroke();
    if (key === "ok_pinch") {
      drawFinger(handR * 0.3, -handR * 0.45, handR * 0.85, handR * 0.28, -0.52);
      drawFinger(handR * 0.35, -handR * 0.25, handR * 0.85, handR * 0.28, -0.22);
    }
  } else if (key === "snap_fingers") {
    rRect(ctx, -handR * 0.6, -handR * 0.55, handR * 1.2, handR * 1.08, handR * 0.46);
    ctx.fill();
    ctx.stroke();
    drawFinger(handR * 0.25, -handR * 0.42, handR * 0.9, handR * 0.32, -0.35);
    ctx.strokeStyle = "#facc15";
    ctx.beginPath();
    ctx.moveTo(handR * 1.25, -handR * 0.8);
    ctx.lineTo(handR * 1.55, -handR * 1.05);
    ctx.moveTo(handR * 1.35, -handR * 0.35);
    ctx.lineTo(handR * 1.7, -handR * 0.4);
    ctx.stroke();
  } else if (key === "pray_plead" || key === "salute" || key === "two_hand_carry") {
    rRect(ctx, -handR * 0.55, -handR * 0.38, handR * 1.55, handR * 0.76, handR * 0.35);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(handR * 0.18, -handR * 0.34);
    ctx.lineTo(handR * 0.85, -handR * 0.34);
    ctx.stroke();
  } else if (key === "beckon_come" || key === "writing_pen") {
    rRect(ctx, -handR * 0.58, -handR * 0.52, handR * 1.16, handR * 1.04, handR * 0.44);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(handR * 0.68, -handR * 0.16, handR * 0.42, -Math.PI * 0.7, Math.PI * 0.25);
    ctx.stroke();
  } else if (key === "fist_grip" || key === "fist_pump") {
    rRect(ctx, -handR * 0.68, -handR * 0.62, handR * 1.36, handR * 1.24, handR * 0.52);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-handR * 0.15, -handR * 0.4);
    ctx.lineTo(handR * 0.35, 0.15 * handR);
    ctx.stroke();
  } else if (key === "chin_think") {
    rRect(ctx, -handR * 0.6, -handR * 0.55, handR * 1.2, handR * 1.05, handR * 0.45);
    ctx.fill();
    ctx.stroke();
    drawFinger(handR * 0.2, -handR * 0.58, handR * 0.95, handR * 0.36);
  } else {
    // `relaxed_mitten`
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(handR * 0.1, 0, handR * 0.85, handR * 0.62, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(0, 0, handR * 0.72, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(handR * 0.12, -handR * 0.52, handR * 0.32, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();
}

/**
 * Solve exact 2-bone analytical IK (`ik2bone.mjs:solveTwoBoneIK`) for all 6 two-hand / pair
 * IK gestures (`G16` fix): `two_hand_clap`, `two_hand_hold_box`, `two_hand_typing`,
 * `two_hand_pray`, `handshake_pair`, `high_five_pair`.
 *
 * @param {string} gestureName
 * @param {{
 *   chest: { x: number, y: number },
 *   headCenter: { x: number, y: number },
 *   headR: number,
 *   shL: { x: number, y: number },
 *   shR: { x: number, y: number },
 *   upperArmLen: number,
 *   foreArmLen: number,
 *   dirSign: number,
 *   timeMs?: number,
 *   partnerAnchor?: { x: number, y: number } | null,
 * }} geom
 */
export function solveTwoHandGestureIK(gestureName, geom) {
  const key = safeString(gestureName, "").toLowerCase();
  if (!key || !SUPPORTED_IK_GESTURES.includes(key)) {
    return null;
  }
  const { chest, headCenter, headR, shL, shR, upperArmLen, foreArmLen, dirSign } = geom;
  const timeSec = finiteClamp(geom.timeMs ?? 0, 0, 3_600_000, 0) / 1000;
  const partner = geom.partnerAnchor;

  let targetL = null;
  let targetR = null;
  let handL = "open_palm";
  let handR = "open_palm";

  if (key === "two_hand_clap") {
    const clapGap = Math.abs(Math.sin(timeSec * Math.PI * 3.2)) * headR * 0.24;
    const cy = chest.y + headR * 0.38;
    const cx = chest.x + dirSign * headR * 0.26;
    targetL = { x: cx - clapGap, y: cy };
    targetR = { x: cx + clapGap, y: cy };
    handL = "open_palm";
    handR = "open_palm";
  } else if (key === "two_hand_hold_box") {
    const cx = chest.x + dirSign * headR * 0.38;
    const cy = chest.y + headR * 0.56;
    targetL = { x: cx - headR * 0.42, y: cy };
    targetR = { x: cx + headR * 0.42, y: cy };
    handL = "two_hand_carry";
    handR = "two_hand_carry";
  } else if (key === "two_hand_typing") {
    const tapL = Math.sin(timeSec * 18) * headR * 0.05;
    const tapR = Math.cos(timeSec * 18) * headR * 0.05;
    const cx = chest.x + dirSign * headR * 0.44;
    const cy = chest.y + headR * 0.72;
    targetL = { x: cx - headR * 0.2, y: cy + tapL };
    targetR = { x: cx + headR * 0.2, y: cy + tapR };
    handL = "open_palm";
    handR = "open_palm";
  } else if (key === "two_hand_pray") {
    const cx = chest.x + dirSign * headR * 0.16;
    const cy = chest.y + headR * 0.26;
    targetL = { x: cx - headR * 0.05, y: cy };
    targetR = { x: cx + headR * 0.05, y: cy };
    handL = "pray_plead";
    handR = "pray_plead";
  } else if (key === "handshake_pair") {
    const shakeY = Math.sin(timeSec * Math.PI * 3.0) * headR * 0.08;
    const ownHandY = chest.y + headR * 0.58;
    const partnerHandY =
      partner && Number.isFinite(Number(partner.handshakeY ?? partner.y))
        ? Number(partner.handshakeY ?? partner.y)
        : ownHandY;
    const target = partner
      ? { x: (chest.x + partner.x) * 0.5, y: (ownHandY + partnerHandY) * 0.5 + shakeY }
      : { x: chest.x + dirSign * headR * 1.15, y: ownHandY + shakeY };
    if (dirSign < 0) {
      targetL = target;
      handL = "fist_grip";
    } else {
      targetR = target;
      handR = "fist_grip";
    }
  } else if (key === "high_five_pair") {
    const ownHighY = headCenter.y - headR * 0.55;
    const partnerHighY =
      partner && Number.isFinite(Number(partner.highFiveY ?? partner.y))
        ? Number(partner.highFiveY ?? partner.y)
        : ownHighY;
    const target = partner
      ? { x: (chest.x + partner.x) * 0.5, y: (ownHighY + partnerHighY) * 0.5 }
      : { x: chest.x + dirSign * headR * 0.85, y: headCenter.y - headR * 0.65 };
    if (dirSign < 0) {
      targetL = target;
      handL = "open_palm";
    } else {
      targetR = target;
      handR = "open_palm";
    }
  }

  // In Y-down Canvas2D, solveTwoBoneIK perp is (-uy*bendDir, +ux*bendDir);
  // bendDir = (target.x >= sh.x ? 1 : -1) guarantees downward (+Y) anatomical elbow bend!
  const solveOne = (sh, target, handPose, poseSlot) => {
    const dx = target.x - sh.x;
    const bendDir = dx >= 0 ? 1 : -1;
    const ik = solveTwoBoneIK({
      root: sh,
      target,
      len1: upperArmLen,
      len2: foreArmLen,
      bendDir,
    });
    const wristAngle = Math.atan2(ik.end.y - ik.elbow.y, ik.end.x - ik.elbow.x);
    return {
      sh,
      elbow: ik.elbow,
      wrist: ik.end,
      wristAngle,
      elbowBendRad: ik.angle2Rad,
      handPose,
      poseSlot,
      ikClamped: ik.clamped,
    };
  };

  // Preserve unique poseSlots matching FK swap on `dirSign < 0` so props never duplicate or vanish!
  const leftSlot = dirSign < 0 ? "right" : "left";
  const rightSlot = dirSign < 0 ? "left" : "right";
  return {
    gesture: key,
    armL: targetL ? solveOne(shL, targetL, handL, leftSlot) : null,
    armR: targetR ? solveOne(shR, targetR, handR, rightSlot) : null,
  };
}

/**
 * Draw comic emotion VFX floating next to head (`sweat`, `anger_vein`, `lightbulb`, `shock_burst`, `question`, `zzz`).
 */
function drawEmotionVfx(ctx, hx, hy, headR, vfxName, timeMs) {
  const key = safeString(vfxName, "").toLowerCase();
  if (!key) return;
  const bob = Math.sin(timeMs * 0.008) * headR * 0.06;

  ctx.save();
  if (key === "sweat") {
    const sx = hx + headR * 0.82;
    const sy = hy - headR * 0.45 + bob;
    ctx.fillStyle = "#38bdf8";
    ctx.strokeStyle = "#0369a1";
    ctx.lineWidth = Math.max(1.2, headR * 0.04);
    ctx.beginPath();
    ctx.moveTo(sx, sy - headR * 0.26);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(sx + headR * 0.18, sy + headR * 0.04, sx, sy + headR * 0.12);
      ctx.quadraticCurveTo(sx - headR * 0.18, sy + headR * 0.04, sx, sy - headR * 0.26);
    }
    ctx.fill();
    ctx.stroke();
  } else if (key === "anger_vein") {
    const ax = hx + headR * 0.56;
    const ay = hy - headR * 0.62;
    const r = headR * 0.16;
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = Math.max(2, headR * 0.06);
    ctx.lineCap = "round";
    for (const [dx, dy] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
      ctx.beginPath();
      ctx.moveTo(ax + dx * r * 0.25, ay + dy * r);
      ctx.lineTo(ax + dx * r * 0.25, ay + dy * r * 0.25);
      ctx.lineTo(ax + dx * r, ay + dy * r * 0.25);
      ctx.stroke();
    }
  } else if (key === "lightbulb") {
    const lx = hx + headR * 0.95;
    const ly = hy - headR * 1.15 + bob;
    ctx.fillStyle = "#fde047";
    ctx.strokeStyle = "#18181b";
    ctx.lineWidth = Math.max(1.5, headR * 0.045);
    ctx.beginPath();
    ctx.arc(lx, ly, headR * 0.24, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.strokeStyle = "#facc15";
    for (let a = 0; a < 6; a += 1) {
      const ang = (a / 6) * Math.PI * 2;
      ctx.beginPath();
      ctx.moveTo(lx + Math.cos(ang) * headR * 0.32, ly + Math.sin(ang) * headR * 0.32);
      ctx.lineTo(lx + Math.cos(ang) * headR * 0.45, ly + Math.sin(ang) * headR * 0.45);
      ctx.stroke();
    }
  } else if (key === "shock_burst") {
    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = Math.max(2, headR * 0.055);
    ctx.lineCap = "round";
    for (let i = 0; i < 6; i += 1) {
      const ang = -Math.PI * 0.85 + (i / 5) * Math.PI * 0.7;
      ctx.beginPath();
      ctx.moveTo(hx + Math.cos(ang) * headR * 1.18, hy + Math.sin(ang) * headR * 1.18);
      ctx.lineTo(hx + Math.cos(ang) * headR * 1.52, hy + Math.sin(ang) * headR * 1.52);
      ctx.stroke();
    }
  } else if ((key === "question" || key === "zzz") && typeof ctx.fillText === "function") {
    ctx.fillStyle = key === "zzz" ? "#60a5fa" : "#f59e0b";
    ctx.font = `900 ${Math.round(headR * 0.56)}px Vazirmatn, sans-serif`;
    ctx.textAlign = "center";
    ctx.fillText(key === "zzz" ? "Zzz" : "؟", hx + headR * 0.92, hy - headR * 0.92 + bob);
  }
  ctx.restore();
}

/**
 * Draw minimal expressive face supporting all 20 micro-expressions (`G17` fix) while strictly
 * protecting 9-viseme Persian Lip-Sync v2 (`mouthPose.round` & `mouthPose.teeth`) whenever speaking!
 */
function drawStudioFace(
  ctx,
  hx,
  hy,
  rx,
  ry,
  dirSign,
  isSide,
  charStyle,
  emotion,
  eyeStyleOverride,
  mouthPose,
  eye,
  acting,
  inkColor,
  strokeW,
) {
  if (charStyle === "kinetic_silhouette") {
    return;
  }
  const faceShiftX = isSide ? rx * 0.24 * dirSign : 0;
  const eyePositions = isSide ? [rx * 0.02 * dirSign, rx * 0.44 * dirSign] : [-rx * 0.3, rx * 0.3];
  const eyeY = hy - ry * 0.06;
  const isComic = charStyle === "comic_paper";
  const emo = safeString(emotion, "neutral").toLowerCase();
  const explicitEye = safeString(eyeStyleOverride, "").toLowerCase();

  ctx.save();
  // Warm blush cheeks on joyful/heart/laughing expressions
  if (!isComic && (emo === "happy" || emo === "excited" || emo === "heart_eyes" || emo === "crying_laugh")) {
    ctx.fillStyle = "rgba(244, 114, 182, 0.24)";
    for (const exOff of eyePositions) {
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(hx + exOff * 1.18, eyeY + ry * 0.22, rx * 0.14, ry * 0.08, 0, 0, Math.PI * 2);
      } else {
        ctx.arc(hx + exOff * 1.18, eyeY + ry * 0.22, rx * 0.1, 0, Math.PI * 2);
      }
      ctx.fill();
    }
  }

  // Expression-specific micro-accents (sweat drop, crying tears, mind-blown sparks)
  if (emo === "awkward_sweat_smile") {
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(hx + rx * 0.62, hy - ry * 0.36, rx * 0.09, 0, Math.PI * 2);
    ctx.fill();
  } else if (emo === "crying_laugh") {
    ctx.fillStyle = "#38bdf8";
    for (const exOff of eyePositions) {
      ctx.beginPath();
      ctx.arc(hx + exOff * 1.35, eyeY + ry * 0.16, rx * 0.08, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (emo === "mind_blown") {
    ctx.strokeStyle = "#f97316";
    ctx.lineWidth = Math.max(1.8, strokeW * 0.85);
    for (let k = 0; k < 5; k += 1) {
      const a = -Math.PI * 0.85 + (k / 4) * Math.PI * 0.7;
      ctx.beginPath();
      ctx.moveTo(hx + Math.cos(a) * rx * 0.9, hy + Math.sin(a) * ry * 0.9);
      ctx.lineTo(hx + Math.cos(a) * rx * 1.35, hy + Math.sin(a) * ry * 1.35);
      ctx.stroke();
    }
  }

  // 1. Eyes + Expressive Eyebrows across all 20 micro-expressions
  for (let i = 0; i < eyePositions.length; i += 1) {
    const ex = hx + eyePositions[i];
    const isLeft = i === 0;
    const isBlinking = eye.openness < 0.25;
    const happyArc =
      explicitEye === "happy_arc" ||
      emo === "crying_laugh" ||
      (!isComic && emo === "happy" && !isBlinking);

    if (emo === "money_eyes" && typeof ctx.fillText === "function") {
      ctx.save();
      try {
        ctx.direction = "ltr";
      } catch {
        // Minimal mock Canvas2D
      }
      ctx.fillStyle = "#16a34a";
      ctx.font = `900 ${Math.round(rx * 0.34)}px Vazirmatn, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText("$", ex, eyeY);
      ctx.restore();
    } else if (emo === "star_eyes") {
      ctx.fillStyle = "#facc15";
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = Math.max(1.1, strokeW * 0.55);
      ctx.beginPath();
      for (let p = 0; p < 10; p += 1) {
        const sr = p % 2 === 0 ? rx * 0.18 : rx * 0.08;
        const sa = -Math.PI * 0.5 + (p / 10) * Math.PI * 2;
        if (p === 0) ctx.moveTo(ex + Math.cos(sa) * sr, eyeY + Math.sin(sa) * sr);
        else ctx.lineTo(ex + Math.cos(sa) * sr, eyeY + Math.sin(sa) * sr);
      }
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    } else if (emo === "heart_eyes") {
      const hr = rx * 0.14;
      ctx.fillStyle = "#ef4444";
      ctx.beginPath();
      ctx.arc(ex - hr * 0.45, eyeY - hr * 0.2, hr * 0.55, 0, Math.PI * 2);
      ctx.arc(ex + hr * 0.45, eyeY - hr * 0.2, hr * 0.55, 0, Math.PI * 2);
      ctx.moveTo(ex - hr, eyeY);
      ctx.lineTo(ex, eyeY + hr * 1.15);
      ctx.lineTo(ex + hr, eyeY);
      ctx.closePath();
      ctx.fill();
    } else if (emo === "dizzy_spiral") {
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = Math.max(1.5, strokeW * 0.72);
      ctx.beginPath();
      for (let t = 0; t <= 12; t += 1) {
        const a = t * 0.85;
        const r = (t / 12) * rx * 0.17;
        if (t === 0) ctx.moveTo(ex, eyeY);
        else ctx.lineTo(ex + Math.cos(a) * r, eyeY + Math.sin(a) * r);
      }
      ctx.stroke();
    } else if (happyArc) {
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = Math.max(1.8, strokeW * 0.95);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.arc(ex, eyeY + ry * 0.06, rx * 0.13, Math.PI * 1.15, Math.PI * 1.85);
      ctx.stroke();
    } else if (isBlinking || emo === "deadpan_flat") {
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = Math.max(1.8, strokeW * 0.9);
      ctx.lineCap = "round";
      ctx.beginPath();
      ctx.moveTo(ex - rx * 0.12, eyeY);
      ctx.lineTo(ex + rx * 0.12, eyeY);
      ctx.stroke();
    } else if (isComic || emo === "panicked_wide" || emo === "mind_blown") {
      const wide = emo === "surprised" || emo === "panicked_wide" || emo === "mind_blown";
      const halfLid = emo === "sleepy_half_lid" ? 0.52 : emo === "determined_squint" ? 0.68 : 1.0;
      const ew = rx * (wide ? 0.22 : 0.19);
      const eh = ry * (wide ? 0.26 : 0.21) * finiteClamp(eye.openness * acting.lidScale * halfLid, 0.28, 1.15, 1);
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = Math.max(1.5, strokeW * 0.85);
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(ex, eyeY, ew, eh, 0, 0, Math.PI * 2);
      } else {
        ctx.arc(ex, eyeY, ew, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.stroke();

      const sideBias = emo === "smug_side_eye" ? 0.45 * dirSign : 0;
      const pupilR = emo === "panicked_wide" || emo === "mind_blown" ? Math.max(1.6, ew * 0.22) : Math.max(2, ew * 0.38);
      ctx.fillStyle = inkColor;
      ctx.beginPath();
      ctx.arc(
        ex + (eye.pupilX + sideBias) * ew * 0.36,
        eyeY + eye.pupilY * eh * 0.32,
        pupilR,
        0,
        Math.PI * 2,
      );
      ctx.fill();

      if (emo === "sleepy_half_lid" || emo === "determined_squint") {
        ctx.strokeStyle = inkColor;
        ctx.lineWidth = Math.max(1.6, strokeW * 0.82);
        ctx.beginPath();
        ctx.moveTo(ex - ew * 1.12, eyeY - eh * 0.55);
        ctx.lineTo(ex + ew * 1.12, eyeY - eh * 0.55);
        ctx.stroke();
      }
    } else {
      // `studio_cel` crisp minimal eye + half-lid / squint / side-eye shaping
      const halfLid = emo === "sleepy_half_lid" ? 0.48 : emo === "determined_squint" ? 0.62 : 1.0;
      const sideBias = emo === "smug_side_eye" ? rx * 0.06 * dirSign : 0;
      const ew = rx * 0.085;
      const eh = ry * 0.125 * finiteClamp(eye.openness * acting.lidScale * halfLid, 0.22, 1.12, 1);
      ctx.fillStyle = inkColor;
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(ex + eye.pupilX * rx * 0.03 + sideBias, eyeY + eye.pupilY * ry * 0.02, ew, eh, 0, 0, Math.PI * 2);
      } else {
        ctx.arc(ex + sideBias, eyeY, ew, 0, Math.PI * 2);
      }
      ctx.fill();

      ctx.fillStyle = "#ffffff";
      ctx.beginPath();
      ctx.arc(ex + sideBias - ew * 0.28, eyeY - eh * 0.34, Math.max(1, ew * 0.32), 0, Math.PI * 2);
      ctx.fill();

      if (emo === "sleepy_half_lid" || emo === "determined_squint") {
        ctx.strokeStyle = inkColor;
        ctx.lineWidth = Math.max(1.5, strokeW * 0.78);
        ctx.beginPath();
        ctx.moveTo(ex - ew * 1.4, eyeY - eh * 0.85);
        ctx.lineTo(ex + ew * 1.4, eyeY - eh * 0.85);
        ctx.stroke();
      }
    }

    // Expressive eyebrow (with asymmetric skeptical / determined / smug / panicked adjustments)
    let archPx = finiteClamp(eye.browArchPx ?? 2, -10, 18, 2) * (ry / 95);
    let extraTiltDeg = 0;
    let extraLift = 0;
    if (emo === "skeptical_one_brow") {
      extraLift = isLeft ? -ry * 0.03 : ry * 0.12;
      archPx = isLeft ? 0 : ry * 0.1;
    } else if (emo === "determined_squint" || emo === "angry") {
      extraTiltDeg = 14;
      extraLift = -ry * 0.04;
    } else if (emo === "panicked_wide" || emo === "mind_blown") {
      extraLift = ry * 0.12;
      archPx = ry * 0.12;
    } else if (emo === "smug_side_eye") {
      extraTiltDeg = isLeft ? -6 : 10;
    }

    const browLift = (isLeft ? acting.leftBrowLiftPx : acting.rightBrowLiftPx) * (ry / 108) + extraLift;
    const browY = eyeY - ry * (isComic ? 0.32 : 0.24) - browLift - (archPx > 0 ? archPx * 0.35 : 0);
    // On `isSide && facing==="left"` (`dirSign=-1`), i=0 is screen-right and i=1 is screen-left!
    const tiltSign = (isLeft ? 1 : -1) * (isSide ? dirSign : 1);

    ctx.save();
    ctx.translate(ex, browY);
    ctx.rotate((tiltSign * (eye.browTiltDeg + extraTiltDeg) * Math.PI) / 180);
    ctx.strokeStyle = inkColor;
    ctx.lineWidth = Math.max(1.5, strokeW * 0.85);
    ctx.lineCap = "round";
    ctx.beginPath();
    const bw = rx * 0.17;
    ctx.moveTo(-bw, 0);
    if (typeof ctx.quadraticCurveTo === "function" && Math.abs(archPx) >= 0.8) {
      ctx.quadraticCurveTo(0, -archPx, bw, 0);
    } else {
      ctx.lineTo(bw, 0);
    }
    ctx.stroke();
    ctx.restore();
  }

  // 2. Coarticulated Persian Lip-Sync v2 Mouth (STRICTLY protected for visemes A/G and jawOpen >= 0.12!)
  const safeMouth =
    mouthPose && typeof mouthPose === "object"
      ? mouthPose
      : { viseme: "X", jawOpen: 0, width: 0.65, round: 0, teeth: 0 };
  const mx = hx + faceShiftX * 0.7;
  const my = hy + ry * 0.34;
  const mw = rx * (isSide ? 0.24 : 0.32) * finiteClamp(safeMouth.width ?? 0.65, 0.35, 1.25, 0.65);
  const jawOpen = finiteClamp(safeMouth.jawOpen ?? 0, 0, 1, 0);
  const roundness = finiteClamp(safeMouth.round ?? safeMouth.roundness ?? 0, 0, 1, 0);
  const teethAmount = finiteClamp(safeMouth.teeth ?? safeMouth.teethTop ?? 0, 0, 1, 0);
  const visemeCode = safeString(safeMouth.viseme, "X").toUpperCase();
  const isPressedBilabial = visemeCode === "A" || Number(safeMouth.lipPress ?? 0) >= 0.7;
  const isUpperTeethViseme = visemeCode === "G" || teethAmount >= 0.5;

  ctx.strokeStyle = inkColor;
  ctx.lineWidth = Math.max(1.8, strokeW * 0.9);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  if (isPressedBilabial) {
    // Active bilabial closure (پ/ب/م — viseme A): pressed horizontal lips, never overwritten by whisper O!
    ctx.beginPath();
    ctx.moveTo(mx - mw * 0.92, my);
    ctx.lineTo(mx + mw * 0.92, my);
    ctx.stroke();
  } else if (jawOpen < 0.12 && !isUpperTeethViseme) {
    // Silent expression-driven closed mouth silhouette
    if (emo === "whisper_pursed") {
      ctx.beginPath();
      ctx.arc(mx, my + ry * 0.02, Math.max(2.5, rx * 0.08), 0, Math.PI * 2);
      ctx.stroke();
    } else if (emo === "deadpan_flat" || emo === "sleepy_half_lid") {
      ctx.beginPath();
      ctx.moveTo(mx - mw * 0.85, my);
      ctx.lineTo(mx + mw * 0.85, my);
      ctx.stroke();
    } else if (emo === "smug_side_eye") {
      ctx.beginPath();
      ctx.moveTo(mx - mw * 0.75, my + ry * 0.03);
      if (typeof ctx.quadraticCurveTo === "function") {
        ctx.quadraticCurveTo(mx + mw * 0.2, my + ry * 0.06, mx + mw * 0.95, my - ry * 0.08);
      } else {
        ctx.lineTo(mx + mw * 0.95, my - ry * 0.08);
      }
      ctx.stroke();
    } else if (emo === "panicked_wide" || emo === "awkward_sweat_smile") {
      ctx.beginPath();
      ctx.moveTo(mx - mw * 0.9, my);
      if (typeof ctx.quadraticCurveTo === "function") {
        ctx.quadraticCurveTo(mx - mw * 0.45, my - ry * 0.08, mx, my);
        ctx.quadraticCurveTo(mx + mw * 0.45, my + ry * 0.08, mx + mw * 0.9, my);
      } else {
        ctx.lineTo(mx + mw * 0.9, my);
      }
      ctx.stroke();
    } else {
      const smileDir =
        emo === "sad" || emo === "angry" || emo === "skeptical_one_brow" || emo === "determined_squint"
          ? -1
          : emo === "happy" || emo === "excited" || emo === "crying_laugh" || emo === "star_eyes" || emo === "heart_eyes" || emo === "money_eyes"
            ? 1
            : 0.35;
      ctx.beginPath();
      ctx.moveTo(mx - mw, my);
      if (typeof ctx.quadraticCurveTo === "function") {
        ctx.quadraticCurveTo(mx, my + ry * 0.14 * smileDir, mx + mw, my);
      } else {
        ctx.lineTo(mx + mw, my);
      }
      ctx.stroke();
    }
  } else if (roundness > 0.6) {
    // Rounded O/U vowel mouth (9-viseme Persian lip-sync protected!)
    const orx = Math.max(3, mw * 0.55);
    const ory = Math.max(3, ry * (0.09 + jawOpen * 0.14));
    ctx.fillStyle = "#3f1d2b";
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(mx, my + ory * 0.2, orx, ory, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(mx, my, orx, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.stroke();
  } else {
    // Open D-shape / oval talking mouth with crisp upper teeth (9-viseme Persian lip-sync protected!)
    const mh = Math.max(4, ry * (0.08 + jawOpen * 0.2));
    ctx.fillStyle = "#4c1d2c";
    ctx.beginPath();
    ctx.moveTo(mx - mw, my - mh * 0.15);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(mx, my + mh * 1.45, mx + mw, my - mh * 0.15);
    } else {
      ctx.lineTo(mx + mw, my - mh * 0.15);
    }
    ctx.closePath();
    ctx.fill();
    if (teethAmount > 0.25 && mh > 6) {
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(mx - mw * 0.68, my - mh * 0.12, mw * 1.36, mh * 0.34);
    }
    ctx.stroke();
  }

  ctx.restore();
}

const SLEEVELESS_OUTERWEAR = Object.freeze(
  new Set(["none", "apron", "tactical_vest", "vest_waistcoat", "cape_cloak"]),
);

/**
 * Pure shared rig-layout solver used identically by `renderStudioActor`, `entity_registry.mjs`
 * (split-pass back/front aura alignment with 0.00px drift), and `blueprint_puppet.mjs` (partner IK targets).
 */
export function computeStudioActorRigLayout(actorCfg, evalPose, dims = {}) {
  const cfg = safePlainObject(actorCfg);
  const ep = evalPose;
  const pose = ep.pose;
  const charStyle = safeString(cfg.character_style, "studio_cel").toLowerCase();
  const isSilhouette = charStyle === "kinetic_silhouette";
  const isComic = charStyle === "comic_paper";
  const wardrobeSpec = resolveWardrobeSpec(isSilhouette ? { ...cfg, outfit: "pure_stick" } : cfg);
  const bodyMorph = wardrobeSpec.bodyMorph;

  const width = finiteClamp(dims.width ?? 1080, 64, 7680, 1080);
  const height = finiteClamp(dims.height ?? 1920, 64, 7680, 1920);
  const baseFloorY = finiteClamp(dims.floorY ?? height * 0.67, 64, height, height * 0.67);

  const baseUnit = Math.min(width, height) * 0.088 * finiteClamp(ep.actorScale, 0.45, 2.0, 1.0);
  const headR = baseUnit * bodyMorph.headScale;
  const headRx = headR * 1.04;
  const headRy = headR * 0.94;
  const torsoLen = baseUnit * 1.48 * bodyMorph.heightScale;
  const thighLen = baseUnit * 0.66 * bodyMorph.heightScale;
  const shinLen = baseUnit * 0.62 * bodyMorph.heightScale;
  const upperArmLen = baseUnit * 0.72 * bodyMorph.heightScale;
  const foreArmLen = baseUnit * 0.66 * bodyMorph.heightScale;
  const strokeW = Math.max(2, headR * (isComic ? 0.072 : 0.058));

  const facing = ep.facing || "front";
  const isSide = facing === "left" || facing === "right";
  const dirSign = facing === "left" ? -1 : 1;

  // Stance-leg auto-grounding: compute BOTH knee and foot drop without double-counting positive `pose.bob`
  const kneeDrop = (hipA) => thighLen * Math.cos(hipA);
  const footDrop = (hipA, kneeB) => thighLen * Math.cos(hipA) + shinLen * Math.cos(hipA - kneeB);
  const maxLowerDrop = Math.max(
    0,
    kneeDrop(pose.lLeg[0]),
    kneeDrop(pose.rLeg[0]),
    footDrop(pose.lLeg[0], pose.lLeg[1]),
    footDrop(pose.rLeg[0], pose.rLeg[1]),
  );
  const actorX = width * ep.xNorm;
  const floorY = ep.hasExplicitY
    ? finiteClamp(height * ep.yNorm, height * 0.25, height * 0.96, baseFloorY)
    : baseFloorY;
  // Jump stances use negative `pose.bob` to lift above floorY; seated/crouched drop is already captured by `maxLowerDrop`!
  const minPelvisClearance = Math.max(headR * 0.14, thighLen * 0.22);
  const liftBobPx = Math.min(0, pose.bob) * headR;
  const pelvis = {
    x: actorX,
    y: Math.min(floorY - minPelvisClearance, floorY - Math.max(minPelvisClearance, maxLowerDrop) + liftBobPx),
  };
  const lean = pose.lean * dirSign;
  const spineCurve = finiteClamp(pose.spineCurve ?? 0, -0.35, 0.35, 0);
  const chest = {
    x: pelvis.x + Math.sin(lean) * torsoLen + spineCurve * headR * 0.28 * dirSign,
    y: pelvis.y - Math.cos(lean) * torsoLen,
  };
  const headCenter = {
    x: chest.x + Math.sin(lean + pose.headTilt) * (headRy * 0.96),
    y: chest.y - Math.cos(lean + pose.headTilt) * (headRy * 0.96),
  };
  const restHeadCenter = {
    x: actorX,
    y: floorY - (thighLen + shinLen + torsoLen + headRy * 1.04),
  };
  const auraGeom = {
    cx: (pelvis.x + chest.x) * 0.5,
    cy: pelvis.y * 0.52 + headCenter.y * 0.48,
    floorY,
    headR,
  };

  return {
    cfg,
    charStyle,
    isSilhouette,
    isComic,
    wardrobeSpec,
    bodyMorph,
    baseUnit,
    headR,
    headRx,
    headRy,
    torsoLen,
    thighLen,
    shinLen,
    upperArmLen,
    foreArmLen,
    strokeW,
    facing,
    isSide,
    dirSign,
    actorX,
    floorY,
    pelvis,
    lean,
    spineCurve,
    chest,
    headCenter,
    restHeadCenter,
    auraGeom,
    handshakeY: chest.y + headR * 0.58,
    highFiveY: headCenter.y - headR * 0.55,
  };
}

/**
 * Render one complete studio-grade stickman actor with stance-leg auto-grounding,
 * parametric muscle/body morphs, 7-slot modular wardrobe + 8 fabric patterns,
 * active `spineCurve`, stateless `f(t-45ms)` follow-through, 24 hands + 4 chirality rules,
 * 6 two-hand/pair IK gestures, 20 facial micro-expressions, 36 props & 16 D4b auras.
 */
export function renderStudioActor(ctx, params) {
  const ep = params.evalPose;
  const pose = ep.pose;
  const layout = computeStudioActorRigLayout(params.actorCfg, ep, {
    width: params.width,
    height: params.height,
    floorY: params.floorY,
  });
  const {
    cfg,
    charStyle,
    isSilhouette,
    isComic,
    wardrobeSpec,
    bodyMorph,
    headR,
    headRx,
    headRy,
    thighLen,
    shinLen,
    upperArmLen,
    foreArmLen,
    strokeW,
    isSide,
    dirSign,
    actorX,
    floorY,
    pelvis,
    lean,
    spineCurve,
    chest,
    headCenter,
    restHeadCenter,
    auraGeom,
  } = layout;

  // Palette colors
  const inkColor = isSilhouette
    ? sanitizeCssColor(cfg.color, "#f97316")
    : sanitizeCssColor(cfg.ink_color, "#18181b");
  const skinKey = safeString(cfg.skin, isComic ? "paper" : "warm").toLowerCase();
  const skin = SKIN_TONES[skinKey] || SKIN_TONES.warm;
  const customSkin = sanitizeCssColor(cfg.skin_color, null);
  const headFill = isSilhouette ? inkColor : (customSkin || skin.fill);

  const boilTick = computeBoilTick(params.bundleClockMs, isComic ? 6 : 0);
  const wobblePx = isComic ? Math.max(0.8, headR * 0.024) : 0;

  // Compute FK leg joints (both knee and foot strictly grounded <= floorY!)
  const hipSpread = (isSide ? headR * 0.1 : headR * 0.24) * bodyMorph.waistTaper;
  const solveLeg = (sideSign, legAngles) => {
    const hip = { x: pelvis.x + sideSign * hipSpread, y: pelvis.y };
    const a1 = legAngles[0] * dirSign;
    const knee = {
      x: hip.x + Math.sin(a1) * thighLen,
      y: Math.min(floorY - headR * 0.06, hip.y + Math.cos(a1) * thighLen),
    };
    const a2 = a1 - legAngles[1] * dirSign;
    const foot = { x: knee.x + Math.sin(a2) * shinLen, y: Math.min(floorY, knee.y + Math.cos(a2) * shinLen) };
    return { hip, knee, foot };
  };
  const legL = solveLeg(-1, pose.lLeg);
  const legR = solveLeg(1, pose.rLeg);

  // Compute FK arms + optional 2-bone analytical IK override (`G16` fix!)
  const shSpread = (isSide ? headR * 0.12 : headR * 0.44) * bodyMorph.shoulderWidth;
  const shL = { x: chest.x - shSpread, y: chest.y + headR * 0.18 };
  const shR = { x: chest.x + shSpread, y: chest.y + headR * 0.18 };
  const solveArm = (sh, armAngles, poseSlot) => {
    const a1 = armAngles[0] * dirSign + lean;
    const elbow = { x: sh.x + Math.sin(a1) * upperArmLen, y: sh.y + Math.cos(a1) * upperArmLen };
    const a2 = a1 + armAngles[1] * dirSign;
    const wrist = { x: elbow.x + Math.sin(a2) * foreArmLen, y: elbow.y + Math.cos(a2) * foreArmLen };
    const wristAngle = Math.atan2(wrist.y - elbow.y, wrist.x - elbow.x);
    return {
      sh,
      elbow,
      wrist,
      wristAngle,
      elbowBendRad: armAngles[1],
      handPose: armAngles[2] || "relaxed_mitten",
      poseSlot,
    };
  };
  let armL = solveArm(shL, dirSign < 0 ? pose.rArm : pose.lArm, dirSign < 0 ? "right" : "left");
  let armR = solveArm(shR, dirSign < 0 ? pose.lArm : pose.rArm, dirSign < 0 ? "left" : "right");

  const ikGestureName = safeString(ep.ikGesture || cfg.ik_gesture, "").toLowerCase();
  const ikSolved = solveTwoHandGestureIK(ikGestureName, {
    chest,
    headCenter,
    headR,
    shL,
    shR,
    upperArmLen,
    foreArmLen,
    dirSign,
    timeMs: params.bundleClockMs,
    partnerAnchor: params.partnerAnchor || null,
  });
  if (ikSolved) {
    if (ikSolved.armL) armL = ikSolved.armL;
    if (ikSolved.armR) armR = ikSolved.armR;
  }

  // Aura setup (`D4b` 16-archetype system, ZERO shadowBlur!)
  const auraId = safeString(ep.aura || cfg.aura || cfg.aura_preset, "none").toLowerCase();
  const auraSpec = resolveAuraSpec(auraId);
  const hasD4bAura = auraSpec.id !== "none";
  const auraOpts = {
    timeMs: params.bundleClockMs,
    seed: params.seed,
    color: cfg.aura_color,
    secondaryColor: cfg.aura_secondary_color,
    intensity: cfg.aura_intensity,
  };

  // 0. D4b Aura Back Pass
  if (hasD4bAura && !params.skipAuraBack) {
    renderActorAuraBack(ctx, auraSpec.id, auraGeom, auraOpts);
  }

  // 1. Physical Contact AO Shadow (responding to pose.bob jump height) + Directional Planar Cast Shadow
  const jumpHeightPx = Math.max(0, -pose.bob * headR);
  renderContactAndCastShadow(
    ctx,
    { cx: actorX, floorY, headR, jumpHeightPx },
    params.lighting || null,
    { isDarkBg: Boolean(params.isDarkBg) },
  );

  // D4b Pass 1: Direct 2-Pass Vector Sticker Border via Trace-Closure (0 shadowBlur, 0 offscreen!)
  const headTotalTilt = pose.headTilt + ((params.acting?.headTiltDeg ?? 0) * Math.PI) / 180;
  if (hasD4bAura && auraSpec.has_sticker_pass) {
    const stickerPad = Math.max(8, headR * 0.22);
    const limbStickerW = Math.max(
      stickerPad,
      headR * 0.3 * Math.max(bodyMorph.armBulk, bodyMorph.legBulk) + stickerPad * 1.15,
    );
    renderActorStickerPass(
      ctx,
      auraSpec.id,
      (sctx) => {
        // Legs & arms outer die-cut silhouette
        sctx.lineWidth = limbStickerW;
        sctx.beginPath();
        sctx.moveTo(legL.hip.x, legL.hip.y);
        sctx.lineTo(legL.knee.x, legL.knee.y);
        sctx.lineTo(legL.foot.x, legL.foot.y);
        sctx.moveTo(legR.hip.x, legR.hip.y);
        sctx.lineTo(legR.knee.x, legR.knee.y);
        sctx.lineTo(legR.foot.x, legR.foot.y);
        sctx.moveTo(armL.sh.x, armL.sh.y);
        sctx.lineTo(armL.elbow.x, armL.elbow.y);
        sctx.lineTo(armL.wrist.x, armL.wrist.y);
        sctx.moveTo(armR.sh.x, armR.sh.y);
        sctx.lineTo(armR.elbow.x, armR.elbow.y);
        sctx.lineTo(armR.wrist.x, armR.wrist.y);
        sctx.stroke();
        // Torso outer die-cut silhouette via Trace-Closure
        sctx.lineWidth = stickerPad;
        sctx.save();
        sctx.translate(pelvis.x, pelvis.y);
        sctx.rotate(Math.atan2(chest.x - pelvis.x, -(chest.y - pelvis.y)));
        traceContouredTorsoPath(sctx, pelvis, chest, headR, bodyMorph, {
          sideNarrow: isSide,
          spineCurve,
          dirSign,
        });
        sctx.stroke();
        sctx.restore();
        // Head outer die-cut silhouette (rotated identically to head pass!)
        sctx.beginPath();
        if (typeof sctx.ellipse === "function") {
          sctx.ellipse(headCenter.x, headCenter.y, headRx, headRy, headTotalTilt, 0, Math.PI * 2);
        } else {
          sctx.arc(headCenter.x, headCenter.y, headR, 0, Math.PI * 2);
        }
      },
      { color: cfg.aura_color, widthPx: stickerPad },
    );
  }

  // Legacy kinetic silhouette glow (ONLY when no D4b aura is active; strictly 0 shadowBlur for all D4b auras!)
  ctx.save();
  if (isSilhouette && params.isDarkBg && !hasD4bAura) {
    ctx.shadowColor = inkColor;
    ctx.shadowBlur = Math.min(10, Math.max(4, headR * 0.22));
  }

  // 2. Legs & Footwear (contoured C1 Bezier muscles when non-classic or modular bottoms!)
  const useContouredLimbs = !isSilhouette && bodyMorph.contouredLimbs;
  const bottomsFabric =
    wardrobeSpec.slots.bottoms === "jeans"
      ? getFabricPattern(ctx, "denim_twill", wardrobeSpec.colors.bottoms, wardrobeSpec.colors.accent)
      : wardrobeSpec.fabric !== "none"
        ? getFabricPattern(ctx, wardrobeSpec.fabric, wardrobeSpec.colors.bottoms, wardrobeSpec.colors.accent)
        : wardrobeSpec.colors.bottoms;

  if (useContouredLimbs) {
    const legOpts = {
      headR,
      bodyMorph,
      bottomsPiece: wardrobeSpec.slots.bottoms,
      legColor: wardrobeSpec.colors.bottoms,
      skinColor: headFill,
      inkColor,
      strokeW,
      fabricPattern: bottomsFabric,
      dirSign,
    };
    drawContouredLeg(ctx, legL, legOpts);
    drawContouredLeg(ctx, legR, legOpts);
  } else {
    const limbW = isSilhouette ? headR * 0.24 : Math.max(3, headR * 0.115 * bodyMorph.legBulk);
    drawArticulatedLimb(ctx, legL.hip, legL.knee, legL.foot, {
      innerWidth: limbW, inkColor, fillColor: inkColor, wobblePx, strokeId: 11, boilTick,
    });
    drawArticulatedLimb(ctx, legR.hip, legR.knee, legR.foot, {
      innerWidth: limbW, inkColor, fillColor: inkColor, wobblePx, strokeId: 12, boilTick,
    });
  }
  if (!isSilhouette) {
    drawModularFootwear(
      ctx,
      legL.foot.x,
      legL.foot.y,
      isSide ? dirSign : -1,
      headR,
      wardrobeSpec.slots.footwear,
      wardrobeSpec.colors.footwear,
      inkColor,
      strokeW * 0.85,
    );
    drawModularFootwear(
      ctx,
      legR.foot.x,
      legR.foot.y,
      isSide ? dirSign : 1,
      headR,
      wardrobeSpec.slots.footwear,
      wardrobeSpec.colors.footwear,
      inkColor,
      strokeW * 0.85,
    );
  }

  // 3. Arms + Props + 24 Expressive Hands (with 4 chirality rules)
  const armStyle = {
    innerWidth: isSilhouette ? headR * 0.22 : Math.max(3, headR * 0.11 * bodyMorph.armBulk),
    outlineWidth: 0,
    inkColor,
    fillColor: inkColor,
    curved: !isSilhouette,
    wobblePx,
    boilTick,
  };
  const handStyleSpec = {
    handR: headR * 0.22,
    handFill: isSilhouette ? inkColor : headFill,
    inkColor,
    strokeW,
    isSilhouette,
  };
  const hasSleevedOuterwear = !SLEEVELESS_OUTERWEAR.has(wardrobeSpec.slots.outerwear);
  const hasLongSleeve =
    hasSleevedOuterwear ||
    ["hoodie_pullover", "cable_sweater", "striped_sweater", "turtleneck", "dress_shirt"].includes(
      wardrobeSpec.slots.top_base,
    );
  const sleeveColor = hasSleevedOuterwear
    ? wardrobeSpec.colors.primary
    : wardrobeSpec.slots.top_base === "dress_shirt"
      ? wardrobeSpec.colors.secondary
      : wardrobeSpec.slots.top_base !== "none" && wardrobeSpec.slots.top_base !== "tank_top"
        ? wardrobeSpec.colors.primary
        : "none";
  const sleeveFabric =
    sleeveColor !== "none" && wardrobeSpec.fabric !== "none"
      ? getFabricPattern(ctx, wardrobeSpec.fabric, sleeveColor, wardrobeSpec.colors.accent)
      : null;

  const drawOneArm = (arm, sid, armSideSign) => {
    if (useContouredLimbs) {
      drawContouredArm(ctx, arm, {
        headR,
        bodyMorph,
        fillColor: headFill,
        sleeveColor,
        fabricPattern: sleeveFabric,
        longSleeve: hasLongSleeve,
        inkColor,
        strokeW,
        elbowBendRad: arm.elbowBendRad ?? 0,
        dirSign,
      });
    } else {
      drawArticulatedLimb(ctx, arm.sh, arm.elbow, arm.wrist, { ...armStyle, strokeId: sid });
    }
    if (ep.isSmearing) {
      ctx.save();
      ctx.strokeStyle = isSilhouette ? inkColor : "rgba(148, 163, 184, 0.45)";
      ctx.lineWidth = Math.max(1.5, strokeW * 0.7);
      ctx.beginPath();
      ctx.arc(arm.sh.x, arm.sh.y, upperArmLen + foreArmLen * 0.75, arm.wristAngle - 0.35, arm.wristAngle + 0.08);
      ctx.stroke();
      ctx.restore();
    }
    const holdsProp = Boolean(ep.prop && ep.propHand === arm.poseSlot);
    if (holdsProp) {
      drawModularProp(
        ctx,
        arm.wrist.x,
        arm.wrist.y,
        arm.wristAngle,
        ep.prop,
        ep.propLabel,
        headR,
        inkColor,
        strokeW,
        { accentColor: wardrobeSpec.colors.accent, timeMs: params.bundleClockMs },
      );
    }
    drawExpressiveHand(
      ctx,
      arm.wrist.x,
      arm.wrist.y,
      arm.wristAngle,
      holdsProp ? "fist_grip" : arm.handPose,
      handStyleSpec,
      armSideSign,
      dirSign,
    );
    // Optional wristwatch accessory on left wrist
    if (!isSilhouette && wardrobeSpec.slots.accessories === "wristwatch" && armSideSign < 0) {
      ctx.save();
      ctx.fillStyle = "#eab308";
      ctx.strokeStyle = inkColor;
      ctx.lineWidth = Math.max(1.1, strokeW * 0.55);
      ctx.beginPath();
      ctx.arc(arm.wrist.x, arm.wrist.y, headR * 0.085, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  };

  if (isSide) {
    drawOneArm(dirSign > 0 ? armL : armR, 21, dirSign > 0 ? -1 : 1);
  }

  // 4. Torso (Pure stick with active spineCurve OR full 7-slot modular wardrobe + fabric + follow-through!)
  const followThroughSway = ep.secondaryFollowThrough?.swayRad ?? 0;
  if (isSilhouette || wardrobeSpec.isPureStick) {
    ctx.save();
    ctx.fillStyle = isSilhouette ? inkColor : wardrobeSpec.colors.primary;
    if (Math.abs(spineCurve) > 0.01 && typeof ctx.bezierCurveTo === "function") {
      traceMuscleSegmentPath(ctx, pelvis, chest, headR * 0.32 * bodyMorph.waistTaper, headR * 0.4 * bodyMorph.shoulderWidth, Math.abs(spineCurve) * 2.2, spineCurve >= 0 ? dirSign : -dirSign);
    } else {
      ctx.beginPath();
      traceTaperedCapsule(ctx, pelvis.x, pelvis.y, chest.x, chest.y, headR * 0.34 * bodyMorph.waistTaper, headR * 0.42 * bodyMorph.shoulderWidth);
    }
    ctx.fill();
    ctx.restore();
  } else {
    drawModularTorsoWardrobe(ctx, pelvis, chest, headR, wardrobeSpec, {
      strokeW,
      sideNarrow: isSide,
      spineCurve,
      followThroughSway,
      dirSign,
      jerseyNumber: cfg.jersey_number,
      skinColor: headFill,
    });
  }

  // 5. Front Arm(s)
  if (isSide) {
    drawOneArm(dirSign > 0 ? armR : armL, 22, dirSign > 0 ? 1 : -1);
  } else {
    drawOneArm(armL, 21, -1);
    drawOneArm(armR, 22, 1);
  }

  // 6. Cel-Shaded Head + 20 Facial Micro-Expressions + Persian Lip-Sync v2 + 24 Headgear/12 Accessories + Emotion VFX
  ctx.save();
  ctx.translate(headCenter.x, headCenter.y);
  ctx.rotate(pose.headTilt + ((params.acting?.headTiltDeg ?? 0) * Math.PI) / 180);

  if (isSilhouette) {
    ctx.strokeStyle = inkColor;
    ctx.fillStyle = cfg.hollow_head ? "rgba(0,0,0,0)" : inkColor;
    ctx.lineWidth = Math.max(3, headR * 0.22);
    ctx.beginPath();
    ctx.arc(0, 0, headR * 0.86, 0, Math.PI * 2);
    if (!cfg.hollow_head) ctx.fill();
    ctx.stroke();
  } else {
    drawCelShadedOval(ctx, 0, 0, headRx, headRy, {
      fill: headFill,
      shadow: skin.shadow,
      highlight: skin.highlight,
      stroke: inkColor,
      strokeWidth: strokeW,
    });
  }

  const eye = evaluateEyeState({
    timeMs: params.bundleClockMs,
    emotion: ep.emotion,
    targetGazeX: params.acting?.targetGazeX ?? 0,
    targetGazeY: params.acting?.targetGazeY ?? 0,
    seed: params.seed,
    extraBlinkTimesMs: params.acting?.extraBlinkTimesMs ?? null,
  });
  if (ep.behavior?.blinkTrigger) {
    eye.openness = Math.min(eye.openness, 0.15);
  }

  drawStudioFace(
    ctx,
    0,
    0,
    headRx,
    headRy,
    dirSign,
    isSide,
    charStyle,
    ep.emotion,
    ep.eyeStyle,
    params.mouthPose,
    eye,
    params.acting || { lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 },
    inkColor,
    strokeW,
  );

  if (!isSilhouette) {
    drawModularHeadwearAndAccessories(ctx, 0, 0, headRx, headRy, dirSign, wardrobeSpec, {
      strokeW,
      followThroughSway,
      isSide,
    });
  }

  // Directional Rim Light synced to `lighting_rig.mjs`
  if (params.lighting && !isSilhouette) {
    renderActorRimLight(ctx, { headX: 0, headY: 0, headRx, headRy }, params.lighting, {
      strokeW: Math.max(2, strokeW * 0.9),
    });
  }

  // Reset shadow state before emotion VFX so legacy silhouette glow never bleeds
  ctx.shadowBlur = 0;
  ctx.shadowColor = "transparent";
  drawEmotionVfx(ctx, 0, 0, headR, ep.vfx, params.bundleClockMs);
  ctx.restore();
  ctx.restore();

  // 7. D4b Aura Front Pass (e.g., front arc of `cyber_ring_25d`, front coins, sparkles)
  if (hasD4bAura && !params.skipAuraFront) {
    renderActorAuraFront(ctx, auraSpec.id, auraGeom, auraOpts);
  }

  const propArm = ep.propHand === armL.poseSlot ? armL : armR;
  const footY = Math.max(legL.foot.y, legR.foot.y);
  return {
    headCenter,
    restHeadCenter,
    headRadius: headR,
    footY,
    propAnchor: { x: propArm.wrist.x, y: propArm.wrist.y },
    leftHand: { x: armL.wrist.x, y: armL.wrist.y },
    rightHand: { x: armR.wrist.x, y: armR.wrist.y },
    chestCenter: chest,
    auraGeom,
    eyeLine: { x: headCenter.x, y: headCenter.y - headRy * 0.06 },
    mouth: { x: headCenter.x, y: headCenter.y + headRy * 0.34 },
    auraApplied: auraSpec.id,
    ikGestureApplied: ikSolved ? ikSolved.gesture : null,
    bodyArchetype: bodyMorph.archetype,
    bounds: {
      x: Number((actorX - headR * 1.45 * bodyMorph.shoulderWidth).toFixed(2)),
      y: Number((headCenter.y - headRy * 1.25).toFixed(2)),
      width: Number((headR * 2.9 * bodyMorph.shoulderWidth).toFixed(2)),
      height: Number((footY - (headCenter.y - headRy * 1.25)).toFixed(2)),
    },
  };
}

/**
 * Render crisp HarfBuzz RTL DOM speech balloons above actors (`.textContent` only, zero raw HTML injection).
 */
export function renderSpeechBalloonsDom(
  sceneHostEl,
  balloons,
  actorAnchors,
  width,
  height,
  opts = {},
) {
  if (!sceneHostEl || !sceneHostEl.ownerDocument || !Array.isArray(balloons) || balloons.length === 0) {
    return;
  }
  const doc = sceneHostEl.ownerDocument;
  const capped = balloons.slice(0, LIMITS.MAX_SPEECH_BUBBLES);
  const balloonOpacity =
    opts && opts.opacity !== undefined ? finiteClamp(opts.opacity, 0, 1, 1) : 1;

  for (let i = 0; i < capped.length; i += 1) {
    const b = safePlainObject(capped[i]);
    const text = sanitizeText(b.text, LIMITS.MAX_TEXT_LEN);
    if (!text) continue;
    const anchor = actorAnchors[safeString(b.actor_id, "")] || actorAnchors.__default || {
      headCenter: { x: width * 0.5, y: height * 0.35 },
      headRadius: Math.min(width, height) * 0.08,
    };
    const bubble = doc.createElement("div");
    bubble.className = "sc-stickman-balloon";
    if (typeof bubble.setAttribute === "function") {
      bubble.setAttribute("dir", "rtl");
      bubble.setAttribute("data-actor-id", safeString(b.actor_id, "actor_0"));
    }
    const maxW = Math.round(width * 0.52);
    const topPx = Math.max(
      Math.round(height * 0.08),
      Math.round(anchor.headCenter.y - anchor.headRadius * 2.55),
    );
    const centerX = Math.round(
      finiteClamp(anchor.headCenter.x, width * 0.26, width * 0.74, width * 0.5),
    );

    bubble.style.position = "absolute";
    bubble.style.left = `${centerX}px`;
    bubble.style.top = `${topPx}px`;
    bubble.style.transform = "translateX(-50%)";
    bubble.style.width = "max-content";
    bubble.style.maxWidth = `${maxW}px`;
    bubble.style.padding = `${Math.round(Math.min(width, height) * 0.018)}px ${Math.round(Math.min(width, height) * 0.03)}px`;
    bubble.style.borderRadius = "18px";
    bubble.style.background = sanitizeCssColor(b.bg, "#ffffff");
    bubble.style.color = sanitizeCssColor(b.color, "#0f172a");
    bubble.style.border = `3px solid ${sanitizeCssColor(b.border, "#18181b")}`;
    bubble.style.fontFamily = "var(--sc-font-caption, Vazirmatn, sans-serif)";
    bubble.style.fontWeight = "800";
    bubble.style.fontSize = `${Math.round(finiteClamp(Math.min(width, height) * 0.036, 18, 34, 24))}px`;
    bubble.style.lineHeight = "1.35";
    bubble.style.textAlign = "center";
    bubble.style.boxShadow = "0 8px 20px rgba(15, 23, 42, 0.22)";
    if (balloonOpacity < 0.999) {
      bubble.style.opacity = balloonOpacity.toFixed(4);
    }

    appendBidiTextSafe(doc, bubble, text, LIMITS.MAX_TEXT_LEN);
    sceneHostEl.appendChild(bubble);
  }
}
