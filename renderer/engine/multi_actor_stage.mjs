/**
 * Multi-Actor Stage Formation, Live Eye-Line Matching, 180° Continuity Ledger,
 * Palette-Based Active-Speaker Emphasis (ZERO globalAlpha vector bleed!) &
 * Procedural Crowd Backdrop (`multi_actor_stage.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 7 + v4.3 Phase 2 (`PR C2b`):
 *   - 8 collision-free `stage_formation` layouts (`single`, `duo_dialogue`, `ots_pair`,
 *     `triangle_panel`, `boardroom_4`, `debate_split`, `interview_desk`, `classroom_stage`)
 *   - Exact Eye-Line Matching `targetGazeX = clamp((h_j.x - e_i.x) / sqrt(dx^2 + dy^2 + (2.4*R)^2) * 0.72, -0.62, 0.62)`
 *   - 180-degree Axis Continuity Ledger (`world_id`) preserving left/right screen placement across beats
 *   - Active-Speaker Emphasis via `mixRgbHex` palette dimming (18-24% toward env shadow) + `+3.2%` scale boost
 *     + automatic `speaker_focus` aura (STRICTLY zero `globalAlpha < 1` on actors!)
 *   - Procedural Crowd Backdrop (`5..30` stylized silhouettes on `P1` in `<0.45 ms/f` without breaking `MAX_ACTORS=4`)
 */

import { splitMix32Unit } from "./behavior_fsm.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";
import { resolveWardrobeSpec } from "./wardrobe_system.mjs";

const SKIN_TONE_FILLS = Object.freeze({
  warm: "#f2cfa9",
  light: "#f9dec2",
  tan: "#d9a374",
  paper: "#f8fafc",
});

export const SUPPORTED_STAGE_FORMATIONS = Object.freeze([
  "single",
  "duo_dialogue",
  "ots_pair",
  "triangle_panel",
  "boardroom_4",
  "debate_split",
  "interview_desk",
  "classroom_stage",
]);

export const SUPPORTED_CROWD_PRESETS = Object.freeze([
  "office_murmur",
  "cheering_wave",
  "protest_signs",
  "classroom_rows",
  "audience_clap",
]);

export const ACTIVE_SPEAKER_SCALE_BOOST = 1.032;
export const LISTENER_DIM_FACTOR = 0.21;
export const MAX_CROWD_COUNT = 30;
export const MIN_CROWD_COUNT = 5;

/**
 * 8 collision-free stage formations designed for both `9:16` vertical and `16:9` horizontal stages.
 * Each slot defines `{ x, y, zDepth, scale, facing, depthPlane }`.
 */
export const STAGE_FORMATION_SLOTS = Object.freeze({
  single: Object.freeze([
    Object.freeze({ x: 0.5, y: 0.7, zDepth: 0.72, scale: 1.0, facing: "front", depthPlane: "MIDGROUND" }),
  ]),
  duo_dialogue: Object.freeze([
    Object.freeze({ x: 0.3, y: 0.7, zDepth: 0.72, scale: 0.96, facing: "right", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.7, y: 0.7, zDepth: 0.72, scale: 0.96, facing: "left", depthPlane: "MIDGROUND" }),
  ]),
  ots_pair: Object.freeze([
    // Actor 0: Foreground over-the-shoulder frame anchor (`P4`, larger, closer)
    Object.freeze({ x: 0.22, y: 0.8, zDepth: 0.92, scale: 1.24, facing: "right", depthPlane: "FOREGROUND" }),
    // Actor 1: Midground focus subject (`P3`)
    Object.freeze({ x: 0.66, y: 0.67, zDepth: 0.64, scale: 0.94, facing: "left", depthPlane: "MIDGROUND" }),
  ]),
  triangle_panel: Object.freeze([
    Object.freeze({ x: 0.5, y: 0.63, zDepth: 0.58, scale: 0.88, facing: "front", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.24, y: 0.74, zDepth: 0.78, scale: 0.98, facing: "right", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.76, y: 0.74, zDepth: 0.78, scale: 0.98, facing: "left", depthPlane: "MIDGROUND" }),
  ]),
  boardroom_4: Object.freeze([
    // Staggered 2-row depth layout solving 4-actor crowding in narrow 9:16 frames!
    Object.freeze({ x: 0.32, y: 0.62, zDepth: 0.54, scale: 0.84, facing: "right", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.68, y: 0.62, zDepth: 0.54, scale: 0.84, facing: "left", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.2, y: 0.76, zDepth: 0.84, scale: 0.98, facing: "right", depthPlane: "FOREGROUND" }),
    Object.freeze({ x: 0.8, y: 0.76, zDepth: 0.84, scale: 0.98, facing: "left", depthPlane: "FOREGROUND" }),
  ]),
  debate_split: Object.freeze([
    Object.freeze({ x: 0.25, y: 0.71, zDepth: 0.74, scale: 0.98, facing: "right", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.75, y: 0.71, zDepth: 0.74, scale: 0.98, facing: "left", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.5, y: 0.62, zDepth: 0.52, scale: 0.84, facing: "front", depthPlane: "MIDGROUND" }),
  ]),
  interview_desk: Object.freeze([
    Object.freeze({ x: 0.28, y: 0.69, zDepth: 0.7, scale: 0.95, facing: "right", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.72, y: 0.69, zDepth: 0.7, scale: 0.95, facing: "left", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.5, y: 0.64, zDepth: 0.58, scale: 0.86, facing: "front", depthPlane: "MIDGROUND" }),
  ]),
  classroom_stage: Object.freeze([
    // Instructor front-left, students staggered behind/right
    Object.freeze({ x: 0.24, y: 0.72, zDepth: 0.78, scale: 1.0, facing: "right", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.6, y: 0.65, zDepth: 0.62, scale: 0.86, facing: "left", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.78, y: 0.68, zDepth: 0.68, scale: 0.9, facing: "left", depthPlane: "MIDGROUND" }),
    Object.freeze({ x: 0.52, y: 0.74, zDepth: 0.74, scale: 0.92, facing: "left", depthPlane: "MIDGROUND" }),
  ]),
});

/**
 * Pure RGB/hex color parser supporting `#rgb`, `#rrggbb`, `#rrggbbaa`, `rgb(...)`, and `rgba(...)`
 * used for active-speaker listener palette dimming (18-24% toward shadow) without `globalAlpha < 1`.
 */
function parseColorRgb(colorStr) {
  if (typeof colorStr !== "string") return [30, 58, 95];
  const s = colorStr.trim();
  if (s.startsWith("#")) {
    const h = s.slice(1);
    if (/^[0-9a-f]{3}$/i.test(h)) {
      return [
        parseInt(h[0] + h[0], 16),
        parseInt(h[1] + h[1], 16),
        parseInt(h[2] + h[2], 16),
      ];
    }
    if (/^[0-9a-f]{6}$/i.test(h) || /^[0-9a-f]{8}$/i.test(h)) {
      return [
        parseInt(h.slice(0, 2), 16),
        parseInt(h.slice(2, 4), 16),
        parseInt(h.slice(4, 6), 16),
      ];
    }
    return [30, 58, 95];
  }
  const m = /^rgba?\(\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)/i.exec(s);
  if (m) {
    return [
      Math.max(0, Math.min(255, Math.round(Number(m[1])))),
      Math.max(0, Math.min(255, Math.round(Number(m[2])))),
      Math.max(0, Math.min(255, Math.round(Number(m[3])))),
    ];
  }
  return [30, 58, 95];
}

export function mixRgbHex(colorHex, targetHex, ratio = LISTENER_DIM_FACTOR) {
  const t = finiteClamp(ratio, 0, 1, LISTENER_DIM_FACTOR);
  const a = parseColorRgb(sanitizeCssColor(colorHex, "#1e3a5f"));
  const b = parseColorRgb(sanitizeCssColor(targetHex, "#0f172a"));
  const r = Math.round(a[0] + (b[0] - a[0]) * t);
  const g = Math.round(a[1] + (b[1] - a[1]) * t);
  const bl = Math.round(a[2] + (b[2] - a[2]) * t);
  const toHex = (n) => Math.max(0, Math.min(255, n)).toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(bl)}`;
}

/**
 * Classify normalized horizontal position into `"left" | "center" | "right"`.
 * Center actors (`|x - 0.5| < 0.04`) are NOT pinned to `"right"` so they never collapse
 * onto a right-side partner in a subsequent two-shot!
 */
export function classifyAxisSide(xNorm) {
  const x = Number(xNorm);
  if (!Number.isFinite(x) || Math.abs(x - 0.5) < 0.04) return "center";
  return x < 0.5 ? "left" : "right";
}

/**
 * Resolve 180-degree Axis Continuity screen-side constraints for a `world_id`.
 * Builds a deterministic pure mapping `{ actorId -> "left" | "right" }` from `worldAxisLedger`
 * (or prior beat actors) so characters in the same scene world never jump across the 180° line.
 *
 * @param {string} worldId
 * @param {Array<object>} actors
 * @param {Record<string, Record<string, "left" | "right">> | null} [ledger]
 */
export function resolve180AxisSides(worldId, actors, ledger = null) {
  const wid = safeString(worldId, "");
  const out = Object.create(null);
  if (!wid || !Array.isArray(actors)) return out;
  const existing =
    ledger && typeof ledger === "object" && Object.hasOwn(ledger, wid)
      ? safePlainObject(ledger[wid])
      : Object.create(null);

  for (let i = 0; i < actors.length; i += 1) {
    const a = safePlainObject(actors[i]);
    const id = safeString(a.id, `actor_${i}`);
    if (existing[id] === "left" || existing[id] === "right") {
      out[id] = existing[id];
    } else if (a.x !== undefined && Number.isFinite(Number(a.x))) {
      const side = classifyAxisSide(Number(a.x));
      if (side !== "center") out[id] = side;
    }
  }
  return out;
}

/**
 * Resolve collision-free formation slots for up to `LIMITS.MAX_ACTORS` (4) actors,
 * honoring explicit per-actor overrides (`x`, `y`, `z_depth`, `scale`, `facing`) and 180° ledger.
 *
 * @param {string | null | undefined} formationId
 * @param {Array<object>} rawActors
 * @param {{ width?: number, height?: number, worldId?: string, worldAxisLedger?: object }} [opts]
 */
export function resolveFormationSlots(formationId, rawActors, opts = {}) {
  const actors = Array.isArray(rawActors) ? rawActors.slice(0, LIMITS.MAX_ACTORS) : [];
  const count = actors.length;
  if (count === 0) return [];

  const reqKey = safeString(formationId, "").toLowerCase();
  let key = SUPPORTED_STAGE_FORMATIONS.includes(reqKey) ? reqKey : "";
  if (!key) {
    if (count === 1) key = "single";
    else if (count === 2) key = "duo_dialogue";
    else if (count === 3) key = "triangle_panel";
    else key = "boardroom_4";
  }

  const template = STAGE_FORMATION_SLOTS[key] || STAGE_FORMATION_SLOTS.duo_dialogue;
  const w = finiteClamp(opts.width ?? 1080, 64, 7680, 1080);
  const h = finiteClamp(opts.height ?? 1920, 64, 7680, 1920);
  const isLandscape = w > h * 1.15;
  const isSquare = !isLandscape && Math.abs(w - h) <= Math.max(w, h) * 0.2;
  const axisSides = resolve180AxisSides(opts.worldId, actors, opts.worldAxisLedger);

  // Guard against same-side stacking: if 2 actors are both pinned to the exact same side from a prior
  // 4-actor beat, do not collapse them onto one half of a 2-slot formation!
  let allowAxisFlip = true;
  if (count === 2) {
    const id0 = safeString(safePlainObject(actors[0]).id, "actor_0");
    const id1 = safeString(safePlainObject(actors[1]).id, "actor_1");
    if (axisSides[id0] && axisSides[id0] === axisSides[id1]) {
      allowAxisFlip = false;
    }
  }

  const resolved = actors.map((raw, idx) => {
    const cfg = safePlainObject(raw);
    const id = safeString(cfg.id, `actor_${idx}`);
    const slot = template[idx % template.length];
    let slotX = slot.x;
    let slotY = slot.y;
    let slotScale = slot.scale;
    // Widen spacing subtly on landscape 16:9 stages
    if (isLandscape && count >= 2) {
      slotX = finiteClamp(0.5 + (slot.x - 0.5) * 1.12, 0.12, 0.88, slot.x);
    } else if (isSquare && count >= 3) {
      // Prevent head overlap on 1:1 square stages where headR = min(w,h)*0.088 is taller relative to height
      if (key === "classroom_stage") {
        const sqClassroom = [
          { x: 0.2, y: 0.78, scale: 0.88 },
          { x: 0.62, y: 0.56, scale: 0.76 },
          { x: 0.84, y: 0.68, scale: 0.8 },
          { x: 0.44, y: 0.8, scale: 0.82 },
        ][idx % 4];
        slotX = sqClassroom.x;
        slotY = sqClassroom.y;
        slotScale = sqClassroom.scale;
      } else if (key === "boardroom_4") {
        const sqBoard = [
          { x: 0.32, y: 0.56, scale: 0.76 },
          { x: 0.68, y: 0.56, scale: 0.76 },
          { x: 0.18, y: 0.8, scale: 0.88 },
          { x: 0.82, y: 0.8, scale: 0.88 },
        ][idx % 4];
        slotX = sqBoard.x;
        slotY = sqBoard.y;
        slotScale = sqBoard.scale;
      }
    }

    const hasExplicitX = cfg.x !== undefined && cfg.x !== null && Number.isFinite(Number(cfg.x));
    const hasExplicitY = cfg.y !== undefined && cfg.y !== null && Number.isFinite(Number(cfg.y));
    const hasExplicitZ = cfg.z_depth !== undefined && cfg.z_depth !== null && Number.isFinite(Number(cfg.z_depth));
    const hasExplicitScale = cfg.scale !== undefined && cfg.scale !== null && Number.isFinite(Number(cfg.scale));
    const hasExplicitFacing = typeof cfg.facing === "string" && cfg.facing.trim().length > 0;

    let x = hasExplicitX ? finiteClamp(Number(cfg.x), 0.08, 0.92, slotX) : slotX;
    let facing = hasExplicitFacing ? safeString(cfg.facing, slot.facing).toLowerCase() : slot.facing;

    // Derive inward facing when caller supplies explicit X without explicit facing on multi-actor stages
    if (hasExplicitX && !hasExplicitFacing && count >= 2) {
      facing = x < 0.46 ? "right" : x > 0.54 ? "left" : "front";
    }

    // Enforce 180-degree Axis Continuity when world_id pins this actor to left/right side
    const pinnedSide = allowAxisFlip ? axisSides[id] : null;
    if (pinnedSide === "left" && x > 0.5 && !hasExplicitX) {
      x = Number((1 - x).toFixed(4));
      if (!hasExplicitFacing && facing === "left") facing = "right";
    } else if (pinnedSide === "right" && x < 0.5 && !hasExplicitX) {
      x = Number((1 - x).toFixed(4));
      if (!hasExplicitFacing && facing === "right") facing = "left";
    }

    return {
      id,
      formation: key,
      slotIndex: idx,
      x: Number(x.toFixed(4)),
      y: hasExplicitY ? finiteClamp(Number(cfg.y), 0.25, 0.95, slotY) : slotY,
      hasFormationY: key !== "single" && key !== "duo_dialogue" && !hasExplicitY,
      zDepth: hasExplicitZ ? finiteClamp(Number(cfg.z_depth), 0.1, 1.5, slot.zDepth) : slot.zDepth,
      scale: hasExplicitScale ? finiteClamp(Number(cfg.scale), 0.45, 2.0, slotScale) : slotScale,
      facing,
      depthPlane: slot.depthPlane,
      axisSide: classifyAxisSide(x),
    };
  });

  // Deterministic anti-overlap pass: if two actors on similar Y share X within 0.14, nudge gently apart
  for (let i = 0; i < resolved.length; i += 1) {
    for (let j = i + 1; j < resolved.length; j += 1) {
      const a = resolved[i];
      const b = resolved[j];
      if (Math.abs(a.y - b.y) < 0.08 && Math.abs(a.x - b.x) < 0.14) {
        const mid = (a.x + b.x) * 0.5;
        const dir = a.x <= b.x ? -1 : 1;
        a.x = Number(finiteClamp(mid + dir * 0.08, 0.1, 0.9, a.x).toFixed(4));
        b.x = Number(finiteClamp(mid - dir * 0.08, 0.1, 0.9, b.x).toFixed(4));
      }
    }
  }

  return resolved;
}

/**
 * Exact Eye-Line Matching formula (Plan v4 §4 Axis 7):
 *   targetGazeX_i = clamp(((h_j.x - e_i.x) / sqrt(dx^2 + dy^2 + (2.4 * R_i)^2)) * 0.72, -0.62, 0.62)
 *
 * @param {{ x: number, y: number }} observerEye
 * @param {{ x: number, y: number }} targetHead
 * @param {number} headR
 * @returns {number}
 */
export function computeEyeLineGazeX(observerEye, targetHead, headR) {
  if (!observerEye || !targetHead) return 0;
  const dx = Number(targetHead.x) - Number(observerEye.x);
  const dy = Number(targetHead.y) - Number(observerEye.y);
  const r = Math.max(8, finiteClamp(headR, 8, 600, 48));
  const denom = Math.sqrt(dx * dx + dy * dy + (2.4 * r) * (2.4 * r));
  if (!Number.isFinite(denom) || denom < 1e-6) return 0;
  return Number(finiteClamp((dx / denom) * 0.72, -0.62, 0.62, 0).toFixed(4));
}

/**
 * Compute live Eye-Line gaze targets across all staged actors.
 * Respects explicit `look_at: "actor_id"` or `"camera"`, else listeners automatically look at the active speaker.
 *
 * @param {Array<{ id: string, lookAt?: string, eyePos: { x: number, y: number }, headCenter: { x: number, y: number }, headR: number, isSpeaking?: boolean }>} actorNodes
 * @param {string | null} [activeSpeakerId]
 * @returns {Record<string, { gazeX: number, targetId: string | null }>}
 */
export function solveMultiActorEyeLines(actorNodes, activeSpeakerId = null) {
  const result = Object.create(null);
  if (!Array.isArray(actorNodes) || actorNodes.length === 0) return result;

  const byId = new Map();
  for (const node of actorNodes) {
    if (node && node.id) byId.set(node.id, node);
  }
  const speakerNode =
    (activeSpeakerId && byId.get(activeSpeakerId)) ||
    actorNodes.find((n) => n && n.isSpeaking) ||
    null;

  for (const node of actorNodes) {
    if (!node || !node.id) continue;
    const explicit = safeString(node.lookAt, "");
    if (explicit === "camera" || explicit === "lens") {
      result[node.id] = { gazeX: 0, targetId: "camera" };
      continue;
    }
    let target = null;
    if (explicit && explicit !== node.id && byId.has(explicit)) {
      target = byId.get(explicit);
    } else if (speakerNode && speakerNode.id !== node.id) {
      target = speakerNode;
    } else if (actorNodes.length >= 2) {
      target = actorNodes.find((other) => other && other.id !== node.id) || null;
    }

    if (!target) {
      result[node.id] = { gazeX: 0, targetId: null };
    } else {
      result[node.id] = {
        gazeX: computeEyeLineGazeX(node.eyePos || node.headCenter, target.headCenter, node.headR),
        targetId: target.id,
      };
    }
  }
  return result;
}

/**
 * Compute palette-based Active-Speaker Emphasis (STRICTLY ZERO `ctx.globalAlpha < 1`!).
 * Active speaker gets `+3.2%` scale boost & automatic `speaker_focus` aura; listeners get
 * `18-24%` RGB palette dimming toward the environment shadow color so vector limbs never bleed through!
 *
 * @param {object} actorCfg
 * @param {{ isActiveSpeaker: boolean, hasMultiActors: boolean, envShadowHex?: string, dimRatio?: number }} opts
 */
export function computeActiveSpeakerEmphasis(actorCfg, opts = {}) {
  const cfg = safePlainObject(actorCfg);
  const hasMultiActors = Boolean(opts.hasMultiActors);
  const isActiveSpeaker = Boolean(opts.isActiveSpeaker);
  const envShadowHex = sanitizeCssColor(opts.envShadowHex, "#0f172a");
  const dimRatio = finiteClamp(opts.dimRatio ?? LISTENER_DIM_FACTOR, 0.18, 0.24, LISTENER_DIM_FACTOR);

  if (!hasMultiActors) {
    return {
      actorCfg: cfg,
      scaleMultiplier: 1.0,
      dimmed: false,
      speakerAuraAdded: false,
      globalAlphaUsed: 1.0,
    };
  }

  if (isActiveSpeaker) {
    const existingAura = safeString(cfg.aura || cfg.aura_preset, "").toLowerCase();
    const shouldAddFocusAura = !existingAura || existingAura === "none";
    const emphasized = shouldAddFocusAura ? { ...cfg, aura: "speaker_focus" } : cfg;
    return {
      actorCfg: emphasized,
      scaleMultiplier: ACTIVE_SPEAKER_SCALE_BOOST,
      dimmed: false,
      speakerAuraAdded: shouldAddFocusAura,
      globalAlphaUsed: 1.0,
    };
  }

  // Listener: resolve true preset wardrobe & skin colors first, then dim 18-24% toward shadow (0 globalAlpha!)
  const wCfg = safePlainObject(cfg.wardrobe);
  const resolvedW = resolveWardrobeSpec(cfg);
  const charStyle = safeString(cfg.character_style ?? cfg.style, "studio_cel").toLowerCase();
  const skinKey = safeString(cfg.skin, charStyle === "comic_paper" ? "paper" : "warm").toLowerCase();
  const baseSkin = sanitizeCssColor(cfg.skin_color, SKIN_TONE_FILLS[skinKey] || SKIN_TONE_FILLS.warm);

  const dimmedPrimary = mixRgbHex(resolvedW.colors.primary, envShadowHex, dimRatio);
  const dimmedSecondary = mixRgbHex(resolvedW.colors.secondary, envShadowHex, dimRatio);
  const dimmedAccent = mixRgbHex(resolvedW.colors.accent, envShadowHex, dimRatio);
  const dimmedBottoms = mixRgbHex(resolvedW.colors.bottoms, envShadowHex, dimRatio);
  const dimmedFootwear = mixRgbHex(resolvedW.colors.footwear, envShadowHex, dimRatio);
  const dimmedHair = mixRgbHex(resolvedW.colors.hair, envShadowHex, dimRatio);
  const dimmedHat = mixRgbHex(resolvedW.colors.hat, envShadowHex, dimRatio);
  const hasExplicitColor = typeof cfg.color === "string" && cfg.color.trim().length > 0;

  const dimmedCfg = {
    ...cfg,
    ...(hasExplicitColor ? { color: mixRgbHex(cfg.color, envShadowHex, dimRatio) } : {}),
    skin_color: mixRgbHex(baseSkin, envShadowHex, dimRatio * 0.85),
    outfit_color: dimmedPrimary,
    wardrobe: {
      ...wCfg,
      primary_color: dimmedPrimary,
      secondary_color: dimmedSecondary,
      accent_color: dimmedAccent,
      bottoms_color: dimmedBottoms,
      footwear_color: dimmedFootwear,
      hair_color: dimmedHair,
      hat_color: dimmedHat,
    },
  };

  return {
    actorCfg: dimmedCfg,
    scaleMultiplier: 1.0,
    dimmed: true,
    speakerAuraAdded: false,
    globalAlphaUsed: 1.0,
  };
}

/**
 * Render procedural stylized silhouette crowd backdrop on `P1` (`5..30` figures in `<0.45 ms/f`),
 * strictly deterministic (SplitMix32, 0 Math.random, 0 shadowBlur) without touching `MAX_ACTORS=4`.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {string | object | null | undefined} crowdCfg
 * @param {{ width: number, height: number, floorY: number, timeMs?: number, seed?: number, isDarkBg?: boolean, accentColor?: string }} dims
 */
export function renderProceduralCrowdBackdrop(ctx, crowdCfg, dims = {}) {
  if (!ctx || !crowdCfg) return { rendered: false, preset: null, count: 0 };

  const rawObj = typeof crowdCfg === "string" ? { preset: crowdCfg } : safePlainObject(crowdCfg);
  const rawPreset = safeString(rawObj.preset ?? rawObj.mode ?? rawObj.type, "").toLowerCase();
  if (!rawPreset || !SUPPORTED_CROWD_PRESETS.includes(rawPreset)) {
    return { rendered: false, preset: null, count: 0 };
  }

  const width = finiteClamp(dims.width ?? 1080, 64, 7680, 1080);
  const height = finiteClamp(dims.height ?? 1920, 64, 7680, 1920);
  const floorY = finiteClamp(dims.floorY ?? height * 0.67, 64, height, height * 0.67);
  const timeSec = finiteClamp(dims.timeMs ?? 0, 0, 3_600_000, 0) / 1000;
  const seed = Math.round(finiteClamp(rawObj.seed ?? dims.seed ?? 42, -1e9, 1e9, 42));
  const count = Math.round(finiteClamp(rawObj.count ?? 14, MIN_CROWD_COUNT, MAX_CROWD_COUNT, 14));
  const isDarkBg = Boolean(dims.isDarkBg);
  const baseSil = sanitizeCssColor(
    rawObj.color,
    isDarkBg ? "rgba(148, 163, 184, 0.22)" : "rgba(30, 41, 59, 0.18)",
  );
  const accent = sanitizeCssColor(rawObj.accent_color ?? dims.accentColor, "#f59e0b");

  ctx.save();
  ctx.fillStyle = baseSil;
  ctx.strokeStyle = baseSil;
  ctx.lineCap = "round";

  const unitR = Math.min(width, height) * 0.036;
  const rows = rawPreset === "classroom_rows" ? 3 : 2;
  // Painter's order: draw strictly back-to-front by row so back silhouettes never paint over front ones
  for (let row = 0; row < rows; row += 1) {
    for (let i = row; i < count; i += rows) {
      const depthFrac = row / Math.max(1, rows);
      const uX = (i + 0.5) / count;
      const jitterX = (splitMix32Unit(seed * 131 + i * 29) - 0.5) * (0.45 / count);
      const px = width * finiteClamp(0.08 + (uX + jitterX) * 0.84, 0.06, 0.94, 0.5);
      const scaleRow = 0.72 + depthFrac * 0.28;
      const r = unitR * scaleRow;
      const baseY = floorY - (rows - 1 - row) * r * 1.45 - r * 0.4;
      const phase = splitMix32Unit(seed * 73 + i * 17) * Math.PI * 2;

      let bobY = Math.sin(timeSec * 2.4 + phase) * r * 0.1;
      let armRaise = 0;
      if (rawPreset === "cheering_wave") {
        const wave = Math.sin(timeSec * 3.8 - uX * Math.PI * 2.2);
        bobY = -Math.max(0, wave) * r * 0.55;
        armRaise = Math.max(0, wave);
      } else if (rawPreset === "audience_clap") {
        bobY = Math.abs(Math.sin(timeSec * 5.2 + phase)) * r * 0.14;
        armRaise = 0.45 + 0.25 * Math.sin(timeSec * 9.0 + phase);
      } else if (rawPreset === "protest_signs") {
        bobY = Math.sin(timeSec * 3.2 + phase) * r * 0.22;
        armRaise = 0.85;
      } else if (rawPreset === "classroom_rows") {
        bobY = Math.sin(timeSec * 1.3 + phase) * r * 0.06;
      }

      const headY = baseY - r * 2.35 + bobY;
      // Head silhouette
      ctx.beginPath();
      ctx.arc(px, headY, r * 0.62, 0, Math.PI * 2);
      ctx.fill();

      // Shoulder / torso silhouette
      if (typeof ctx.roundRect === "function") {
        ctx.beginPath();
        ctx.roundRect(px - r * 0.82, headY + r * 0.68, r * 1.64, r * 1.75, r * 0.55);
        ctx.fill();
      } else if (typeof ctx.rect === "function") {
        ctx.beginPath();
        ctx.rect(px - r * 0.82, headY + r * 0.68, r * 1.64, r * 1.75);
        ctx.fill();
      } else if (typeof ctx.fillRect === "function") {
        ctx.fillRect(px - r * 0.82, headY + r * 0.68, r * 1.64, r * 1.75);
      }

      // Coordinated raised arms / protest placards
      if (armRaise > 0.12) {
        ctx.lineWidth = Math.max(2, r * 0.22);
        const liftY = headY + r * (0.5 - armRaise * 1.35);
        ctx.beginPath();
        ctx.moveTo(px - r * 0.68, headY + r * 0.9);
        ctx.lineTo(px - r * 1.05, liftY);
        ctx.moveTo(px + r * 0.68, headY + r * 0.9);
        ctx.lineTo(px + r * 1.05, liftY);
        ctx.stroke();

        if (rawPreset === "protest_signs" && i % 3 === 0) {
          ctx.save();
          ctx.fillStyle = accent;
          const signW = r * 1.9;
          const signH = r * 1.1;
          if (typeof ctx.roundRect === "function") {
            ctx.beginPath();
            ctx.roundRect(px - signW * 0.5, liftY - signH, signW, signH, r * 0.16);
            ctx.fill();
          } else if (typeof ctx.rect === "function") {
            ctx.beginPath();
            ctx.rect(px - signW * 0.5, liftY - signH, signW, signH);
            ctx.fill();
          } else if (typeof ctx.fillRect === "function") {
            ctx.fillRect(px - signW * 0.5, liftY - signH, signW, signH);
          }
          ctx.restore();
        }
      }
    }
  }

  ctx.restore();
  return { rendered: true, preset: rawPreset, count };
}
