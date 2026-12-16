/**
 * Unified Future-Proof Entity Rig Interface & Registry (`EntityRigInterface` v1, Pure ESM, 0 deps).
 *
 * Decouples camera framing, speech balloons, multi-actor staging, auras, choreography,
 * and linter bounds from any single character implementation so non-stickman entities
 * (`cutout_puppet`, `svg_mascot`, `chibi_rig`, `stickman_3d`, `mesh_3d`, `polytope_4d`,
 * `ai_video_plate`) plug in cleanly with ZERO edits to camera, timeline, or overlay code.
 */

import { compileActorMacros } from "./acting_macros.mjs";
import { evaluateActorKeyframes } from "./char_keyframes.mjs";
import { computeStudioActorRigLayout, renderStudioActor } from "./char_anatomy.mjs";
import { renderActorAuraBack, renderActorAuraFront, resolveAuraSpec } from "./char_auras.mjs";
import {
  evaluateDiscreteTrack,
  evaluateObjectTrack,
  resolveKeyframeTimeline,
} from "./keyframes.mjs";
import { map2DPoseTo3DPose, renderStickman3D } from "./stickman_3d.mjs";
import { renderPolytope4D } from "./proj4d.mjs";
import { finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const STANDARD_ENTITY_ANCHORS = Object.freeze([
  "head_center",
  "rest_head_center",
  "eye_line",
  "mouth",
  "left_hand",
  "right_hand",
  "prop_anchor",
  "feet_center",
  "chest_center",
  "top_clearance",
]);

export const SUPPORTED_ENTITY_TYPES = Object.freeze([
  "stickman_2d",
  "stickman_3d",
  "cutout_puppet",
  "svg_mascot",
  "chibi_rig",
  "mesh_3d",
  "polytope_4d",
  "ai_video_plate",
]);

export const REQUIRED_RIG_METHODS = Object.freeze([
  "evaluateKeyframes",
  "computeBounds",
  "renderAuraBack",
  "renderCore",
  "renderAuraFront",
  "getAnchor",
]);

/** @type {Map<string, (spec: object) => object>} */
const _entityRigRegistry = new Map();

/**
 * Validate that an entity rig adapter implements all 6 canonical methods of `EntityRigInterface`.
 * @param {unknown} adapter
 * @returns {{ valid: boolean, missing: string[] }}
 */
export function validateEntityRigAdapter(adapter) {
  const missing = [];
  if (!adapter || typeof adapter !== "object") {
    return { valid: false, missing: [...REQUIRED_RIG_METHODS] };
  }
  for (const method of REQUIRED_RIG_METHODS) {
    if (typeof adapter[method] !== "function") {
      missing.push(method);
    }
  }
  return { valid: missing.length === 0, missing };
}

/**
 * Build a full 10-anchor map from core geometric measurements.
 * @param {{ x: number, y: number, headR: number, footY: number, propX?: number, propY?: number }} geom
 */
function buildStandardAnchorMap(geom) {
  const hx = Number(geom.x || 0);
  const hy = Number(geom.y || 0);
  const r = Math.max(8, Number(geom.headR || 40));
  const footY = Number(geom.footY ?? hy + r * 3.2);
  const chestY = hy + r * 1.15;
  const px = Number(geom.propX ?? hx + r * 1.1);
  const py = Number(geom.propY ?? chestY + r * 0.2);

  return {
    head_center: { x: hx, y: hy },
    rest_head_center: { x: hx, y: hy },
    eye_line: { x: hx, y: hy - r * 0.1 },
    mouth: { x: hx, y: hy + r * 0.34 },
    left_hand: { x: hx - r * 1.05, y: chestY + r * 0.25 },
    right_hand: { x: hx + r * 1.05, y: chestY + r * 0.25 },
    prop_anchor: { x: px, y: py },
    feet_center: { x: hx, y: footY },
    chest_center: { x: hx, y: chestY },
    top_clearance: { x: hx, y: hy - r * 1.35 },
  };
}

/**
 * Built-in `stickman_2d` adapter wrapping PersianCraft's studio keyframed stickman engine.
 * @param {object} spec
 */
function createStickman2DRig(spec) {
  const cfg = safePlainObject(spec);
  let lastEval = null;
  let lastMetrics = null;
  let lastHeadR = 84;
  let lastAnchors = buildStandardAnchorMap({ x: 540, y: 760, headR: 84, footY: 1280 });
  let lastAuraGeom = { cx: 540, cy: 960, floorY: 1280, headR: 84 };
  let lastRenderCtx = null;

  return {
    entityType: "stickman_2d",
    id: safeString(cfg.id, "entity_stickman"),

    evaluateKeyframes(timeMs, evalCtx = {}) {
      const durationMs = Math.max(1, finiteClamp(evalCtx?.durationMs ?? 2500, 1, 3_600_000, 2500));
      const bundleClockMs = Number(evalCtx?.bundleClockMs ?? timeMs ?? 0);
      lastEval = evaluateActorKeyframes(cfg, {
        localTimeMs: finiteClamp(timeMs ?? 0, 0, durationMs, 0),
        bundleClockMs,
        durationMs,
        fps: finiteClamp(evalCtx?.fps ?? 30, 1, 120, 30),
        seed: Number(evalCtx?.seed ?? 42),
        isSpeaking: Boolean(evalCtx?.isSpeaking),
        speakerChangeMs: Number(evalCtx?.speakerChangeMs ?? 0),
        wordTimeline: evalCtx?.wordTimeline ?? evalCtx?.words ?? null,
        beatStartMs: Math.max(0, finiteClamp(evalCtx?.beatStartMs ?? 0, 0, 3_600_000, 0)),
      });
      const w = finiteClamp(evalCtx?.width ?? 1080, 64, 7680, 1080);
      const h = finiteClamp(evalCtx?.height ?? 1920, 64, 7680, 1920);
      const baseFloorY = finiteClamp(evalCtx?.floorY ?? h * 0.67, 64, h, h * 0.67);
      const layout = computeStudioActorRigLayout(cfg, lastEval, { width: w, height: h, floorY: baseFloorY });
      lastHeadR = layout.headR;
      lastAuraGeom = layout.auraGeom;
      lastAnchors = {
        ...buildStandardAnchorMap({
          x: layout.headCenter.x,
          y: layout.headCenter.y,
          headR: layout.headR,
          footY: layout.floorY,
        }),
        rest_head_center: layout.restHeadCenter,
        chest_center: layout.chest,
      };
      lastRenderCtx = { ...safePlainObject(evalCtx), bundleClockMs };
      return lastEval;
    },

    computeBounds() {
      const hc = lastAnchors.head_center;
      const fc = lastAnchors.feet_center;
      const r = Math.max(16, Number(lastMetrics?.headRadius || lastHeadR || 40));
      return {
        x: Number((hc.x - r * 1.4).toFixed(2)),
        y: Number((hc.y - r * 1.15).toFixed(2)),
        width: Number((r * 2.8).toFixed(2)),
        height: Number((fc.y - (hc.y - r * 1.15)).toFixed(2)),
      };
    },

    renderAuraBack(ctx) {
      if (!ctx) return false;
      const auraId = safeString(lastEval?.aura || cfg.aura || cfg.aura_preset, "none").toLowerCase();
      const spec = resolveAuraSpec(auraId);
      if (spec.id !== "none") {
        return renderActorAuraBack(ctx, spec.id, lastAuraGeom, {
          timeMs: Number(lastRenderCtx?.bundleClockMs ?? 0),
          seed: Number(lastRenderCtx?.seed ?? 42),
          color: cfg.aura_color,
          secondaryColor: cfg.aura_secondary_color,
          intensity: cfg.aura_intensity,
        });
      }
      if (!cfg.aura_color) return false;
      const safeAura = sanitizeCssColor(cfg.aura_color, null);
      if (!safeAura || typeof ctx.createRadialGradient !== "function") return false;
      const c = lastAnchors.chest_center;
      const r = Math.max(24, (lastAnchors.feet_center.y - lastAnchors.head_center.y) * 0.45);
      ctx.save();
      const grad = ctx.createRadialGradient(c.x, c.y, r * 0.1, c.x, c.y, r * 1.35);
      grad.addColorStop(0, safeAura);
      grad.addColorStop(1, "rgba(0,0,0,0)");
      const baseAlpha = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
      ctx.globalAlpha = baseAlpha * 0.28;
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(c.x, c.y, r * 1.35, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
      return true;
    },

    renderCore(ctx, renderParams = {}) {
      const merged = { ...safePlainObject(lastRenderCtx), ...safePlainObject(renderParams) };
      if (merged.bundleClockMs === undefined && merged.localTimeMs !== undefined) {
        merged.bundleClockMs = Number(merged.localTimeMs);
      }
      lastRenderCtx = merged;
      const ep = lastEval || this.evaluateKeyframes(merged.localTimeMs ?? 0, merged);
      lastMetrics = renderStudioActor(ctx, {
        actorCfg: cfg,
        evalPose: ep,
        width: finiteClamp(merged.width ?? 1080, 64, 7680, 1080),
        height: finiteClamp(merged.height ?? 1920, 64, 7680, 1920),
        floorY: finiteClamp(merged.floorY ?? 1280, 64, 7680, 1280),
        scale: finiteClamp(merged.scale ?? 1, 0.25, 4, 1),
        mouthPose: merged.mouthPose || { viseme: "X", jawOpen: 0, width: 0.6, round: 0, teeth: 0 },
        acting: merged.acting || { lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 },
        bundleClockMs: Number(merged.bundleClockMs ?? 0),
        seed: Number(merged.seed ?? 42),
        isDarkBg: Boolean(merged.isDarkBg),
        lighting: merged.lighting || null,
        partnerAnchor: merged.partnerAnchor || null,
        skipAuraBack: true,
        skipAuraFront: true,
      });
      lastHeadR = lastMetrics.headRadius;
      if (lastMetrics.auraGeom) {
        lastAuraGeom = lastMetrics.auraGeom;
      }
      lastAnchors = {
        ...buildStandardAnchorMap({
          x: lastMetrics.headCenter.x,
          y: lastMetrics.headCenter.y,
          headR: lastMetrics.headRadius,
          footY: lastMetrics.footY,
          propX: lastMetrics.propAnchor?.x,
          propY: lastMetrics.propAnchor?.y,
        }),
        ...(lastMetrics.restHeadCenter ? { rest_head_center: lastMetrics.restHeadCenter } : {}),
        ...(lastMetrics.leftHand ? { left_hand: lastMetrics.leftHand } : {}),
        ...(lastMetrics.rightHand ? { right_hand: lastMetrics.rightHand } : {}),
        ...(lastMetrics.chestCenter ? { chest_center: lastMetrics.chestCenter } : {}),
        ...(lastMetrics.eyeLine ? { eye_line: lastMetrics.eyeLine } : {}),
        ...(lastMetrics.mouth ? { mouth: lastMetrics.mouth } : {}),
      };
      return lastMetrics;
    },

    renderAuraFront(ctx) {
      if (!ctx) return false;
      const auraId = safeString(lastEval?.aura || cfg.aura || cfg.aura_preset, "none").toLowerCase();
      const spec = resolveAuraSpec(auraId);
      if (!spec.has_front_pass) return false;
      return renderActorAuraFront(ctx, spec.id, lastAuraGeom, {
        timeMs: Number(lastRenderCtx?.bundleClockMs ?? 0),
        seed: Number(lastRenderCtx?.seed ?? 42),
        color: cfg.aura_color,
        secondaryColor: cfg.aura_secondary_color,
        intensity: cfg.aura_intensity,
      });
    },

    getAnchor(part) {
      const key = safeString(part, "head_center");
      const found = Object.hasOwn(lastAnchors, key) ? lastAnchors[key] : lastAnchors.head_center;
      return { x: Number(found.x.toFixed(2)), y: Number(found.y.toFixed(2)) };
    },
  };
}

/**
 * Generic deterministic non-stickman procedural rig adapter (supports `svg_mascot`,
 * `chibi_rig`, `cutout_puppet`, `stickman_3d`, `mesh_3d`, `polytope_4d`, `ai_video_plate`)
 * so non-stickman entities participate cleanly in camera framing, Z-sorting, and balloons.
 *
 * @param {string} entityType
 * @param {object} spec
 */
function createProceduralEntityRig(entityType, spec) {
  const cfg = safePlainObject(spec);
  let state = { x: 540, y: 800, headR: 72, footY: 1200, scale: 1, bobPx: 0 };
  let anchors = buildStandardAnchorMap(state);

  return {
    entityType,
    id: safeString(cfg.id, `entity_${entityType}`),

    evaluateKeyframes(timeMs, evalCtx = {}) {
      const w = finiteClamp(evalCtx?.width ?? 1080, 64, 7680, 1080);
      const h = finiteClamp(evalCtx?.height ?? 1920, 64, 7680, 1920);
      const xNorm = finiteClamp(cfg.x ?? 0.5, 0.05, 0.95, 0.5);
      const hasExplicitY =
        cfg.y !== undefined && cfg.y !== null && Number.isFinite(Number(cfg.y));
      const yNorm = finiteClamp(hasExplicitY ? cfg.y : 0.67, 0.2, 0.95, 0.67);
      const sc = finiteClamp(cfg.scale ?? 1.0, 0.4, 2.2, 1.0);
      const headR = Math.min(w, h) * 0.082 * sc;
      const footY = hasExplicitY ? h * yNorm : finiteClamp(evalCtx?.floorY ?? h * 0.67, 64, h, h * 0.67);
      const bobPx = Math.sin(Number(timeMs || 0) * 0.004) * headR * 0.06;
      const restHeadY = footY - headR * 2.6;
      const headY = restHeadY + bobPx;
      state = { x: w * xNorm, y: headY, restHeadY, headR, footY, scale: sc, bobPx, bundleClockMs: Number(evalCtx?.bundleClockMs ?? timeMs ?? 0), seed: Number(evalCtx?.seed ?? 42) };
      anchors = buildStandardAnchorMap(state);
      anchors.rest_head_center = { x: Number(state.x.toFixed(2)), y: Number(restHeadY.toFixed(2)) };
      return { entityType, ...state, xNorm, yNorm, hasExplicitY };
    },

    computeBounds() {
      const r = state.headR;
      return {
        x: Number((state.x - r * 1.35).toFixed(2)),
        y: Number((state.y - r * 1.2).toFixed(2)),
        width: Number((r * 2.7).toFixed(2)),
        height: Number((state.footY - (state.y - r * 1.2)).toFixed(2)),
      };
    },

    renderAuraBack(ctx) {
      if (!ctx) return false;
      const auraSpec = resolveAuraSpec(cfg.aura || cfg.aura_preset);
      if (auraSpec.id !== "none") {
        const cy = state.y * 0.45 + state.footY * 0.55;
        return renderActorAuraBack(
          ctx,
          auraSpec.id,
          { cx: state.x, cy, floorY: state.footY, headR: state.headR },
          {
            timeMs: Number(state.bundleClockMs ?? 0),
            seed: Number(state.seed ?? 42),
            color: cfg.aura_color,
            secondaryColor: cfg.aura_secondary_color,
            intensity: cfg.aura_intensity,
          },
        );
      }
      if (!cfg.aura_color || typeof ctx.arc !== "function") return false;
      const col = sanitizeCssColor(cfg.aura_color, null);
      if (!col) return false;
      ctx.save();
      ctx.strokeStyle = col;
      const baseAlpha = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
      ctx.globalAlpha = baseAlpha * 0.45;
      ctx.lineWidth = Math.max(3, state.headR * 0.1);
      ctx.beginPath();
      ctx.arc(state.x, state.y + state.headR * 0.6, state.headR * 1.45, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      return true;
    },

    renderCore(ctx, renderParams = {}) {
      const p = safePlainObject(renderParams);
      if (p.bundleClockMs !== undefined) state.bundleClockMs = Number(p.bundleClockMs);
      if (p.seed !== undefined) state.seed = Number(p.seed);
      const auraSpec = resolveAuraSpec(cfg.aura || cfg.aura_preset);
      if (!ctx || typeof ctx.beginPath !== "function") {
        return {
          headCenter: anchors.head_center,
          restHeadCenter: anchors.rest_head_center || anchors.head_center,
          headRadius: state.headR,
          footY: state.footY,
          propAnchor: anchors.prop_anchor,
          auraApplied: auraSpec.id,
        };
      }
      const primary = sanitizeCssColor(cfg.color ?? cfg.outfit_color, "#38bdf8");
      const ink = sanitizeCssColor(cfg.ink_color, "#0f172a");
      const r = state.headR;
      ctx.save();
      // Ground shadow
      ctx.fillStyle = "rgba(2, 6, 23, 0.32)";
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(state.x, state.footY, r * 0.95, r * 0.22, 0, 0, Math.PI * 2);
      } else {
        ctx.arc(state.x, state.footY, r * 0.5, 0, Math.PI * 2);
      }
      ctx.fill();

      // Stylized badge/mascot body (extensible per entityType in Phases 2-3)
      ctx.fillStyle = primary;
      ctx.strokeStyle = ink;
      ctx.lineWidth = Math.max(2.5, r * 0.07);
      ctx.beginPath();
      if (typeof ctx.roundRect === "function") {
        ctx.roundRect(state.x - r * 0.78, state.y + r * 0.65, r * 1.56, r * 1.75, r * 0.45);
      } else {
        ctx.rect(state.x - r * 0.78, state.y + r * 0.65, r * 1.56, r * 1.75);
      }
      ctx.fill();
      ctx.stroke();

      // Expressive mascot head
      ctx.fillStyle = sanitizeCssColor(cfg.skin_color, "#fde68a");
      ctx.beginPath();
      ctx.arc(state.x, state.y, r * 0.92, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Eyes
      ctx.fillStyle = ink;
      ctx.beginPath();
      ctx.arc(state.x - r * 0.3, state.y - r * 0.08, Math.max(3, r * 0.1), 0, Math.PI * 2);
      ctx.arc(state.x + r * 0.3, state.y - r * 0.08, Math.max(3, r * 0.1), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      return {
        headCenter: anchors.head_center,
        restHeadCenter: anchors.rest_head_center || anchors.head_center,
        headRadius: state.headR,
        footY: state.footY,
        propAnchor: anchors.prop_anchor,
        auraApplied: auraSpec.id,
      };
    },

    renderAuraFront(ctx) {
      if (!ctx) return false;
      const auraSpec = resolveAuraSpec(cfg.aura || cfg.aura_preset);
      if (!auraSpec.has_front_pass) return false;
      const cy = state.y * 0.45 + state.footY * 0.55;
      return renderActorAuraFront(
        ctx,
        auraSpec.id,
        { cx: state.x, cy, floorY: state.footY, headR: state.headR },
        {
          timeMs: Number(state.bundleClockMs ?? 0),
          seed: Number(state.seed ?? 42),
          color: cfg.aura_color,
          secondaryColor: cfg.aura_secondary_color,
          intensity: cfg.aura_intensity,
        },
      );
    },

    getAnchor(part) {
      const key = safeString(part, "head_center");
      const found = Object.hasOwn(anchors, key) ? anchors[key] : anchors.head_center;
      return { x: Number(found.x.toFixed(2)), y: Number(found.y.toFixed(2)) };
    },
  };
}

/**
 * `aura_color`-only fallback glow (no D4b preset), mirroring the `stickman_2d` scene fallback:
 * a soft radial gradient behind the entity at 28% of the current alpha (0 shadowBlur).
 */
function renderAuraColorFallback(ctx, color, geom) {
  const safe = sanitizeCssColor(color, null);
  if (!ctx || !safe || typeof ctx.createRadialGradient !== "function") return false;
  const hr = Math.max(8, Number(geom.headR) || 40);
  const cx = Number(geom.cx) || 0;
  const cy = Number(geom.cy) || 0;
  ctx.save();
  const g = ctx.createRadialGradient(cx, cy, hr * 0.15, cx, cy, hr * 2.2);
  g.addColorStop(0, safe);
  g.addColorStop(1, "rgba(0,0,0,0)");
  const baseAlpha = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
  ctx.globalAlpha = baseAlpha * 0.28;
  ctx.fillStyle = g;
  ctx.beginPath();
  ctx.arc(cx, cy, hr * 2.2, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
  return true;
}

/**
 * Merge macro-generated and author-specified keyframes for a 3D entity channel so author entries
 * always win at identical `t_ms` while relative author anchors resolve within the author track.
 */
function merge3DChannelKeyframes(macroTrack, authorTrack, anchorOpts, baselineEntry = null) {
  const hasMacro = Array.isArray(macroTrack) && macroTrack.length > 0;
  const hasAuthor = Array.isArray(authorTrack) && authorTrack.length > 0;
  if (!hasMacro && !hasAuthor) {
    return null;
  }
  if (!hasMacro) {
    return authorTrack;
  }
  if (!hasAuthor) {
    const firstMacroT = Number(macroTrack[0]?.t_ms ?? 0);
    if (baselineEntry && firstMacroT > 0) {
      return [baselineEntry, ...macroTrack];
    }
    return [...macroTrack];
  }
  const resolvedAuthor = resolveKeyframeTimeline(authorTrack, anchorOpts);
  const bakedAuthor = resolvedAuthor.map((entry) => ({
    ...entry.data,
    t_ms: entry.t_ms,
    value: entry.value,
    ease: entry.ease,
    hold: entry.hold,
  }));
  const firstMacroT = Number(macroTrack[0]?.t_ms ?? 0);
  const firstAuthorT = bakedAuthor.length > 0 ? Number(bakedAuthor[0].t_ms ?? 0) : Infinity;
  const earliestT = Math.min(firstMacroT, firstAuthorT);
  if (baselineEntry && earliestT > 0) {
    return [baselineEntry, ...macroTrack, ...bakedAuthor];
  }
  return [...macroTrack, ...bakedAuthor];
}

function normalizePose3DKeyframes(rawList) {
  if (!Array.isArray(rawList) || rawList.length === 0) {
    return null;
  }
  return rawList.map((item) => {
    const raw = safePlainObject(item);
    const poseVal = raw.pose_3d ?? raw.pose ?? raw.upper_pose ?? raw.lower_stance ?? raw.value;
    return { ...raw, value: poseVal };
  });
}

function normalizeGaze2DKeyframes(rawList) {
  if (!Array.isArray(rawList) || rawList.length === 0) {
    return null;
  }
  return rawList.map((item) => {
    const raw = safePlainObject(item);
    const valObj = raw.value && typeof raw.value === "object" ? safePlainObject(raw.value) : null;
    const rawX =
      valObj?.x ?? raw.x ?? raw.gaze_x ?? raw.target_gaze_x ?? raw.gaze ?? raw.value;
    const rawY = valObj?.y ?? raw.y ?? raw.gaze_y ?? raw.target_gaze_y;
    let gx = 0;
    let gy = 0;
    if (typeof rawX === "string") {
      const lowered = rawX.trim().toLowerCase();
      if (lowered === "left") gx = -0.52;
      else if (lowered === "right") gx = 0.52;
      else if (lowered === "up") gy = -0.5;
      else if (lowered === "down") gy = 0.5;
      else if (lowered === "center" || lowered === "camera") gx = 0;
      else gx = finiteClamp(lowered, -1, 1, 0);
    } else if (rawX !== undefined && rawX !== null) {
      gx = finiteClamp(rawX, -1, 1, 0);
    }
    if (typeof rawY === "string") {
      const lowered = rawY.trim().toLowerCase();
      if (lowered === "up") gy = -0.5;
      else if (lowered === "down") gy = 0.5;
      else if (lowered === "center" || lowered === "camera") gy = 0;
      else gy = finiteClamp(lowered, -1, 1, gy);
    } else if (rawY !== undefined && rawY !== null) {
      gy = finiteClamp(rawY, -1, 1, gy);
    }
    return { ...raw, x: gx, y: gy };
  });
}

/**
 * Built-in True 3D Stickman adapter (`stickman_3d`) backed by `stickman_3d.mjs`
 * with full 10-anchor `EntityRigInterface` projection, D4b auras, 4D onion-skin echoes,
 * native 3D transform/pose/face/gaze/aura keyframes, and `acting_macros` integration.
 *
 * @param {object} spec
 */
function createStickman3DRig(spec) {
  const cfg = safePlainObject(spec);
  const macroSourceRef = spec && typeof spec === "object" ? spec : cfg;
  let lastCtx = { width: 1080, height: 1920, timeMs: 0, durationMs: 3000, bundleClockMs: 0, seed: 42 };

  function resolveBaseCfg() {
    const hasWorldX =
      cfg.world_x !== undefined && cfg.world_x !== null && Number.isFinite(Number(cfg.world_x));
    const hasNormX = cfg.x !== undefined && cfg.x !== null && Number.isFinite(Number(cfg.x));
    if (!hasWorldX && hasNormX) {
      return { ...cfg, world_x: (finiteClamp(cfg.x, 0.05, 0.95, 0.5) - 0.5) * 420 };
    }
    return cfg;
  }

  function evaluate3DTracks(timeMs, evalCtx = {}) {
    const baseCfg = resolveBaseCfg();
    const durationMs = Math.max(1, finiteClamp(evalCtx?.durationMs ?? 3000, 1, 3_600_000, 3000));
    const localTimeMs = finiteClamp(timeMs ?? 0, 0, durationMs, 0);
    const fps = finiteClamp(evalCtx?.fps ?? 30, 1, 120, 30);
    const wordTimeline = evalCtx?.wordTimeline ?? evalCtx?.words ?? null;
    const beatStartMs = Math.max(0, finiteClamp(evalCtx?.beatStartMs ?? 0, 0, 3_600_000, 0));
    const anchorOpts = { durationMs, fps, wordTimeline, beatStartMs };
    const nestedKfs = safePlainObject(cfg.keyframes);

    const compiledMacros = compileActorMacros(macroSourceRef, {
      durationMs,
      wordTimeline,
      beatStartMs,
      actorX: cfg.x,
    });
    const macroTracks = compiledMacros.tracks;

    // 1. 3D Transform Keyframes (`world_x`, `world_z`, `yaw_deg`, `scale`)
    const tr3dSource = Array.isArray(cfg.transform_3d_keyframes)
      ? cfg.transform_3d_keyframes
      : Array.isArray(nestedKfs.transform_3d)
        ? nestedKfs.transform_3d
        : null;
    const defaultWorldX = finiteClamp(baseCfg.world_x ?? 0, -2000, 2000, 0);
    const defaultWorldZ = finiteClamp(baseCfg.world_z ?? 0, -2000, 2000, 0);
    const facing = safeString(baseCfg.facing, "").toLowerCase();
    const facingYawDeg = facing === "left" ? -40 : facing === "right" ? 40 : 0;
    const defaultYawDeg = finiteClamp(baseCfg.yaw_deg ?? facingYawDeg, -360, 360, facingYawDeg);
    const defaultScale = finiteClamp(baseCfg.scale ?? 1.0, 0.45, 2.0, 1.0);
    const hasTransform3D = Boolean(tr3dSource && tr3dSource.length > 0);
    const tr3d = hasTransform3D
      ? evaluateObjectTrack(
          tr3dSource,
          localTimeMs,
          {
            world_x: defaultWorldX,
            world_z: defaultWorldZ,
            yaw_deg: defaultYawDeg,
            scale: defaultScale,
          },
          {
            ...anchorOpts,
            bounds: {
              world_x: [-2000, 2000],
              world_z: [-2000, 2000],
              yaw_deg: [-360, 360],
              scale: [0.45, 2.0],
            },
          },
        )
      : {
          world_x: defaultWorldX,
          world_z: defaultWorldZ,
          yaw_deg: defaultYawDeg,
          scale: defaultScale,
        };

    // 2. 3D Pose Keyframes + Acting Macros (`pose_3d_keyframes`, `pose_keyframes`, `upper_pose_keyframes`)
    const basePose3D = map2DPoseTo3DPose(cfg.pose_3d ?? cfg.pose ?? cfg.upper_pose ?? "confident_stand");
    const rawAuthorPoseKf = Array.isArray(cfg.pose_3d_keyframes)
      ? cfg.pose_3d_keyframes
      : Array.isArray(nestedKfs.pose_3d)
        ? nestedKfs.pose_3d
        : Array.isArray(cfg.pose_keyframes)
          ? cfg.pose_keyframes
          : Array.isArray(nestedKfs.pose)
            ? nestedKfs.pose
            : Array.isArray(cfg.upper_pose_keyframes)
              ? cfg.upper_pose_keyframes
              : Array.isArray(nestedKfs.upper_pose)
                ? nestedKfs.upper_pose
                : null;
    const authorPoseKf = normalizePose3DKeyframes(rawAuthorPoseKf);
    const hasMacroUpper = Array.isArray(macroTracks.upper_pose) && macroTracks.upper_pose.length > 0;
    const hasMacroLower =
      Array.isArray(macroTracks.lower_stance) && macroTracks.lower_stance.length > 0;
    let rawMacroPose = null;
    if (hasMacroUpper) {
      rawMacroPose = macroTracks.upper_pose.map((entry) => {
        if (hasMacroLower) {
          const tEntry = Number(entry?.t_ms ?? 0);
          const matchingRun = macroTracks.lower_stance.find(
            (l) =>
              Math.abs(Number(l?.t_ms ?? 0) - tEntry) <= 1 &&
              safeString(l?.lower_stance ?? l?.value, "").toLowerCase() === "run",
          );
          if (matchingRun) {
            return { ...entry, pose_3d: "walk_cycle_3d", value: "walk_cycle_3d" };
          }
        }
        return entry;
      });
    } else if (hasMacroLower) {
      rawMacroPose = macroTracks.lower_stance;
    }
    const macroPoseKf = normalizePose3DKeyframes(rawMacroPose);
    const poseKfSource = merge3DChannelKeyframes(macroPoseKf, authorPoseKf, anchorOpts, {
      t_ms: 0,
      pose_3d: basePose3D,
      value: basePose3D,
      hold: true,
    });
    let poseA = basePose3D;
    let poseB = basePose3D;
    let poseBlend = 1;
    if (poseKfSource) {
      const poseTrack = evaluateDiscreteTrack(poseKfSource, localTimeMs, basePose3D, {
        ...anchorOpts,
        transitionMs: finiteClamp(cfg.pose_transition_ms ?? 220, 0, 1000, 220),
      });
      poseA = map2DPoseTo3DPose(poseTrack.prevValue);
      poseB = map2DPoseTo3DPose(poseTrack.value);
      poseBlend = finiteClamp(poseTrack.transitionProgress, 0, 1, 1);
    }

    // 3. Face / Emotion Keyframes + Acting Macros
    const authorFaceKf = Array.isArray(cfg.face_keyframes)
      ? cfg.face_keyframes
      : Array.isArray(nestedKfs.face)
        ? nestedKfs.face
        : Array.isArray(nestedKfs.emotion)
          ? nestedKfs.emotion
          : null;
    const defaultEmotion = safeString(cfg.emotion, "confident").toLowerCase();
    const faceKfSource = merge3DChannelKeyframes(macroTracks.face, authorFaceKf, anchorOpts, {
      t_ms: 0,
      emotion: defaultEmotion,
      value: defaultEmotion,
      hold: true,
    });
    const hasFaceTrack = Boolean(faceKfSource);
    const emotion = faceKfSource
      ? evaluateDiscreteTrack(faceKfSource, localTimeMs, defaultEmotion, {
          ...anchorOpts,
          field: "emotion",
          transitionMs: 0,
        }).value || defaultEmotion
      : defaultEmotion;

    // 4. 2D Gaze Keyframes (`{ x, y }`) + Acting Macros
    const rawAuthorGazeKf = Array.isArray(cfg.gaze_keyframes)
      ? cfg.gaze_keyframes
      : Array.isArray(nestedKfs.gaze)
        ? nestedKfs.gaze
        : null;
    const authorGazeKf = normalizeGaze2DKeyframes(rawAuthorGazeKf);
    const macroGazeKf = normalizeGaze2DKeyframes(macroTracks.gaze);
    const hasAuthorGaze = Boolean(authorGazeKf && authorGazeKf.length > 0);
    const hasMacroGaze = Boolean(macroGazeKf && macroGazeKf.length > 0);
    const defaultGazeX = finiteClamp(cfg.gaze_x ?? 0, -1, 1, 0);
    const defaultGazeY = finiteClamp(cfg.gaze_y ?? 0, -1, 1, 0);
    let gazeActive = false;
    let gazeX = defaultGazeX;
    let gazeY = defaultGazeY;
    const hasExplicitGazeTarget = safeString(cfg.gaze_target, "").length > 0;
    const gazeWindows = Array.isArray(compiledMacros.gazeWindows) ? compiledMacros.gazeWindows : [];
    const inMacroGazeWindow =
      hasMacroGaze &&
      (gazeWindows.length > 0
        ? gazeWindows.some((w) => localTimeMs >= w.startMs && localTimeMs <= w.endMs)
        : localTimeMs >= Number(macroGazeKf[0]?.t_ms ?? 0));
    if (!hasExplicitGazeTarget && (hasAuthorGaze || inMacroGazeWindow)) {
      const gazeSource = merge3DChannelKeyframes(
        inMacroGazeWindow ? macroGazeKf : null,
        authorGazeKf,
        anchorOpts,
      );
      if (gazeSource) {
        const evaluatedGaze = evaluateObjectTrack(
          gazeSource,
          localTimeMs,
          { x: defaultGazeX, y: defaultGazeY, _release: false },
          {
            ...anchorOpts,
            bounds: { x: [-1, 1], y: [-1, 1] },
          },
        );
        if (evaluatedGaze._release !== true) {
          gazeX = Number(finiteClamp(evaluatedGaze.x, -1, 1, 0).toFixed(4));
          gazeY = Number(finiteClamp(evaluatedGaze.y, -1, 1, 0).toFixed(4));
          gazeActive = true;
        }
      }
    }

    // 5. Aura Keyframes + Acting Macros
    const authorAuraKf = Array.isArray(cfg.aura_keyframes)
      ? cfg.aura_keyframes
      : Array.isArray(nestedKfs.aura)
        ? nestedKfs.aura
        : null;
    const defaultAura = resolveAuraSpec(cfg.aura ?? cfg.aura_preset).id;
    const auraKfSource = merge3DChannelKeyframes(macroTracks.aura, authorAuraKf, anchorOpts, {
      t_ms: 0,
      aura: defaultAura,
      value: defaultAura,
      hold: true,
    });
    const rawAura = auraKfSource
      ? evaluateDiscreteTrack(auraKfSource, localTimeMs, defaultAura, {
          ...anchorOpts,
          field: "aura",
          transitionMs: 0,
        }).value || "none"
      : defaultAura;
    const aura = resolveAuraSpec(rawAura).id;

    const effectiveCfg = {
      ...baseCfg,
      ...(hasTransform3D
        ? {
            world_x: Number(tr3d.world_x),
            world_z: Number(tr3d.world_z),
            yaw_deg: Number(tr3d.yaw_deg),
            scale: Number(tr3d.scale),
          }
        : {}),
      pose_3d: poseB,
      emotion,
      aura,
      ...(gazeActive ? { gaze_x: gazeX, gaze_y: gazeY } : {}),
    };

    return {
      effectiveCfg,
      poseA,
      poseB,
      poseBlend,
      emotion,
      hasFaceTrack,
      gazeActive,
      gaze: { x: gazeX, y: gazeY },
      aura,
      worldTransform3D: {
        world_x: Number(tr3d.world_x),
        world_z: Number(tr3d.world_z),
        yaw_deg: Number(tr3d.yaw_deg),
        scale: Number(tr3d.scale),
      },
      appliedMacros: compiledMacros.appliedMacros,
      tactileImpacts: compiledMacros.tactileImpacts,
      foleyMarkers: compiledMacros.foleyMarkers,
    };
  }

  function attachTrackMetrics(metrics, evalState, finalEmotion) {
    return {
      ...metrics,
      emotion: finalEmotion,
      auraApplied: evalState.aura,
      poseA: evalState.poseA,
      poseB: evalState.poseB,
      poseBlend: Number(evalState.poseBlend.toFixed(4)),
      gaze: evalState.gaze,
      gazeActive: Boolean(evalState.gazeActive),
      worldTransform3D: evalState.worldTransform3D,
      appliedMacros: evalState.appliedMacros,
      tactileImpacts: evalState.tactileImpacts,
      foleyMarkers: evalState.foleyMarkers,
      macroTactileImpacts: evalState.tactileImpacts,
      macroFoleyMarkers: evalState.foleyMarkers,
    };
  }

  let last3DEval = evaluate3DTracks(0, lastCtx);
  let lastMetrics = attachTrackMetrics(
    renderStickman3D(null, {
      actorCfg: last3DEval.effectiveCfg,
      width: 1080,
      height: 1920,
      timeMs: 0,
      poseA: last3DEval.poseA,
      poseB: last3DEval.poseB,
      poseBlend: last3DEval.poseBlend,
    }),
    last3DEval,
    last3DEval.emotion,
  );
  let lastAnchors = buildStandardAnchorMap({
    x: lastMetrics.headCenter.x,
    y: lastMetrics.headCenter.y,
    headR: lastMetrics.headRadius,
    footY: lastMetrics.footY,
  });

  function syncAnchorsFromMetrics(m) {
    lastAnchors = {
      head_center: m.headCenter,
      rest_head_center: m.restHeadCenter || m.headCenter,
      eye_line: m.eyeLine || { x: m.headCenter.x, y: m.headCenter.y - m.headRadius * 0.08 },
      mouth: m.mouth || { x: m.headCenter.x, y: m.headCenter.y + m.headRadius * 0.34 },
      left_hand: m.leftHand || m.propAnchor,
      right_hand: m.rightHand || m.propAnchor,
      prop_anchor: m.propAnchor || m.rightHand || m.headCenter,
      feet_center: m.feetCenter || { x: m.headCenter.x, y: m.footY },
      chest_center: m.chestCenter || { x: m.headCenter.x, y: m.headCenter.y + m.headRadius * 1.2 },
      top_clearance: m.topClearance || { x: m.headCenter.x, y: m.headCenter.y - m.headRadius * 1.35 },
    };
  }
  syncAnchorsFromMetrics(lastMetrics);

  return {
    entityType: "stickman_3d",
    id: safeString(cfg.id, "entity_stickman_3d"),

    evaluateKeyframes(timeMs, evalCtx = {}) {
      const merged = { ...safePlainObject(evalCtx), timeMs: Number(timeMs ?? 0) };
      lastCtx = {
        ...merged,
        width: finiteClamp(merged.width ?? 1080, 64, 7680, 1080),
        height: finiteClamp(merged.height ?? 1920, 64, 7680, 1920),
        durationMs: Math.max(1, finiteClamp(merged.durationMs ?? 3000, 1, 3_600_000, 3000)),
        bundleClockMs: Number(merged.bundleClockMs ?? timeMs ?? 0),
        seed: Number(merged.seed ?? 42),
      };
      last3DEval = evaluate3DTracks(lastCtx.timeMs, lastCtx);
      const rendered = renderStickman3D(null, {
        actorCfg: last3DEval.effectiveCfg,
        width: lastCtx.width,
        height: lastCtx.height,
        timeMs: lastCtx.timeMs,
        camera3D: lastCtx.camera3D || null,
        echoTimesMs: lastCtx.echoTimesMs || [],
        poseA: last3DEval.poseA,
        poseB: last3DEval.poseB,
        poseBlend: last3DEval.poseBlend,
        emotion: last3DEval.emotion,
        gazeX: last3DEval.gazeActive ? last3DEval.gaze.x : undefined,
        gazeY: last3DEval.gazeActive ? last3DEval.gaze.y : undefined,
      });
      lastMetrics = attachTrackMetrics(rendered, last3DEval, last3DEval.emotion);
      syncAnchorsFromMetrics(lastMetrics);
      return lastMetrics;
    },

    computeBounds() {
      return (
        lastMetrics?.bounds || {
          x: Number((lastAnchors.head_center.x - 64).toFixed(2)),
          y: Number((lastAnchors.head_center.y - 50).toFixed(2)),
          width: 128,
          height: 220,
        }
      );
    },

    renderAuraBack(ctx) {
      if (!ctx) return false;
      const auraSpec = resolveAuraSpec(last3DEval.aura || cfg.aura || cfg.aura_preset);
      if (auraSpec.id === "none") {
        return renderAuraColorFallback(ctx, cfg.aura_color, {
          cx: lastAnchors.chest_center.x,
          cy: lastAnchors.chest_center.y,
          headR: lastMetrics.headRadius,
        });
      }
      return renderActorAuraBack(
        ctx,
        auraSpec.id,
        {
          cx: lastAnchors.chest_center.x,
          cy: lastAnchors.chest_center.y,
          floorY: lastMetrics.footY,
          headR: lastMetrics.headRadius,
        },
        {
          timeMs: Number(lastCtx.bundleClockMs ?? lastCtx.timeMs ?? 0),
          seed: Number(lastCtx.seed ?? 42),
          color: cfg.aura_color,
          secondaryColor: cfg.aura_secondary_color,
          intensity: cfg.aura_intensity,
        },
      );
    },

    renderCore(ctx, renderParams = {}) {
      const merged = { ...lastCtx, ...safePlainObject(renderParams) };
      lastCtx = merged;
      const sampleTimeMs = Number(merged.subjectTimeMs ?? merged.timeMs ?? merged.localTimeMs ?? 0);
      last3DEval = evaluate3DTracks(sampleTimeMs, merged);
      const finalEmotion = last3DEval.hasFaceTrack
        ? last3DEval.emotion
        : (merged.emotion ?? last3DEval.emotion);
      const baseActing =
        merged.acting && typeof merged.acting === "object" ? { ...merged.acting } : null;
      const finalActing = last3DEval.gazeActive
        ? {
            ...baseActing,
            targetGazeX: last3DEval.gaze.x,
            targetGazeY: last3DEval.gaze.y,
          }
        : baseActing;

      const rendered = renderStickman3D(ctx, {
        actorCfg: last3DEval.effectiveCfg,
        width: finiteClamp(merged.width ?? 1080, 64, 7680, 1080),
        height: finiteClamp(merged.height ?? 1920, 64, 7680, 1920),
        timeMs: sampleTimeMs,
        camera3D: merged.camera3D || null,
        echoTimesMs: merged.echoTimesMs || [],
        mouthPose: merged.mouthPose || null,
        acting: finalActing,
        emotion: finalEmotion,
        poseA: last3DEval.poseA,
        poseB: last3DEval.poseB,
        poseBlend: last3DEval.poseBlend,
        isDarkBg: merged.isDarkBg === true,
        lighting: merged.lighting || null,
        lightDir: merged.lightDir || null,
      });
      lastMetrics = attachTrackMetrics(rendered, last3DEval, finalEmotion);
      syncAnchorsFromMetrics(lastMetrics);
      return lastMetrics;
    },

    renderAuraFront(ctx) {
      if (!ctx) return false;
      const auraSpec = resolveAuraSpec(last3DEval.aura || cfg.aura || cfg.aura_preset);
      if (!auraSpec.has_front_pass) return false;
      return renderActorAuraFront(
        ctx,
        auraSpec.id,
        {
          cx: lastAnchors.chest_center.x,
          cy: lastAnchors.chest_center.y,
          floorY: lastMetrics.footY,
          headR: lastMetrics.headRadius,
        },
        {
          timeMs: Number(lastCtx.bundleClockMs ?? lastCtx.timeMs ?? 0),
          seed: Number(lastCtx.seed ?? 42),
          color: cfg.aura_color,
          secondaryColor: cfg.aura_secondary_color,
          intensity: cfg.aura_intensity,
        },
      );
    },

    getAnchor(part) {
      const key = safeString(part, "head_center");
      const found = Object.hasOwn(lastAnchors, key) ? lastAnchors[key] : lastAnchors.head_center;
      return { x: Number(found.x.toFixed(2)), y: Number(found.y.toFixed(2)) };
    },
  };
}

/**
 * Built-in 4D Polytope adapter (`polytope_4d`) backed by `proj4d.mjs`
 * supporting `tesseract_8cell`, `pentachoron_5cell`, `hexadecachoron_16cell`, `hypergrid_ai_embedding`.
 *
 * @param {object} spec
 */
function createPolytope4DRig(spec) {
  const cfg = safePlainObject(spec);
  let lastCtx = { width: 1080, height: 1920, timeMs: 0, bundleClockMs: 0, seed: 42 };
  let lastRes = renderPolytope4D(null, resolveEffectiveCfg(), null, {
    width: 1080,
    height: 1920,
    timeMs: 0,
  });
  // Head radius derived from the (viewport-clamped) polytope bounds, capped at 1/4 short side
  const polyHeadR = (r) => {
    const w = finiteClamp(lastCtx.width ?? 1080, 64, 7680, 1080);
    const h = finiteClamp(lastCtx.height ?? 1920, 64, 7680, 1920);
    return Math.min(Math.min(w, h) * 0.25, Math.max(24, Number(r.radius2D || 0) * 0.55));
  };
  let lastAnchors = buildStandardAnchorMap({
    x: lastRes.center2D.x,
    y: lastRes.center2D.y,
    headR: polyHeadR(lastRes),
    footY: lastRes.bounds.y + lastRes.bounds.height,
  });

  function resolveEffectiveCfg() {
    const hasWorldX =
      cfg.world_x !== undefined && cfg.world_x !== null && Number.isFinite(Number(cfg.world_x));
    const hasNormX = cfg.x !== undefined && cfg.x !== null && Number.isFinite(Number(cfg.x));
    if (!hasWorldX && hasNormX) {
      return { ...cfg, world_x: (finiteClamp(cfg.x, 0.05, 0.95, 0.5) - 0.5) * 420 };
    }
    return cfg;
  }

  function syncAnchorsFromRes(r) {
    const rad = polyHeadR(r);
    lastAnchors = buildStandardAnchorMap({
      x: r.center2D.x,
      y: r.center2D.y,
      headR: rad,
      footY: r.bounds.y + r.bounds.height,
    });
  }

  return {
    entityType: "polytope_4d",
    id: safeString(cfg.id, "entity_polytope_4d"),

    evaluateKeyframes(timeMs, evalCtx = {}) {
      const merged = { ...safePlainObject(evalCtx), timeMs: Number(timeMs ?? 0) };
      lastCtx = {
        ...merged,
        width: finiteClamp(merged.width ?? 1080, 64, 7680, 1080),
        height: finiteClamp(merged.height ?? 1920, 64, 7680, 1920),
        bundleClockMs: Number(merged.bundleClockMs ?? timeMs ?? 0),
        seed: Number(merged.seed ?? 42),
      };
      lastRes = renderPolytope4D(null, resolveEffectiveCfg(), lastCtx.camera3D || null, {
        width: lastCtx.width,
        height: lastCtx.height,
        timeMs: lastCtx.timeMs,
      });
      syncAnchorsFromRes(lastRes);
      return lastRes;
    },

    computeBounds() {
      return lastRes.bounds;
    },

    renderAuraBack(ctx) {
      if (!ctx || lastRes.visible === false) return false;
      const auraSpec = resolveAuraSpec(cfg.aura || cfg.aura_preset);
      if (auraSpec.id === "none") {
        return renderAuraColorFallback(ctx, cfg.aura_color, {
          cx: lastRes.center2D.x,
          cy: lastRes.center2D.y,
          headR: polyHeadR(lastRes),
        });
      }
      return renderActorAuraBack(
        ctx,
        auraSpec.id,
        {
          cx: lastRes.center2D.x,
          cy: lastRes.center2D.y,
          floorY: lastRes.bounds.y + lastRes.bounds.height,
          headR: polyHeadR(lastRes),
        },
        {
          timeMs: Number(lastCtx.bundleClockMs ?? lastCtx.timeMs ?? 0),
          seed: Number(lastCtx.seed ?? 42),
          color: cfg.aura_color,
          secondaryColor: cfg.aura_secondary_color,
          intensity: cfg.aura_intensity,
        },
      );
    },

    renderCore(ctx, renderParams = {}) {
      const merged = { ...lastCtx, ...safePlainObject(renderParams) };
      lastCtx = merged;
      lastRes = renderPolytope4D(ctx, resolveEffectiveCfg(), merged.camera3D || null, {
        width: finiteClamp(merged.width ?? 1080, 64, 7680, 1080),
        height: finiteClamp(merged.height ?? 1920, 64, 7680, 1920),
        timeMs: Number(merged.subjectTimeMs ?? merged.timeMs ?? merged.localTimeMs ?? 0),
      });
      syncAnchorsFromRes(lastRes);
      const auraSpec = resolveAuraSpec(cfg.aura || cfg.aura_preset);
      const headR = polyHeadR(lastRes);
      return {
        headCenter: lastAnchors.head_center,
        restHeadCenter: lastAnchors.rest_head_center,
        headRadius: Number(headR.toFixed(2)),
        footY: Number((lastRes.bounds.y + lastRes.bounds.height).toFixed(2)),
        propAnchor: lastAnchors.prop_anchor,
        auraApplied: auraSpec.id,
        bodyArchetype: "polytope_4d",
        visible: lastRes.visible !== false,
        polytopePreset: lastRes.preset,
        vertexCount: lastRes.vertexCount,
        edgeCount: lastRes.edgeCount,
        bounds: lastRes.bounds,
      };
    },

    renderAuraFront(ctx) {
      if (!ctx || lastRes.visible === false) return false;
      const auraSpec = resolveAuraSpec(cfg.aura || cfg.aura_preset);
      if (!auraSpec.has_front_pass) return false;
      return renderActorAuraFront(
        ctx,
        auraSpec.id,
        {
          cx: lastRes.center2D.x,
          cy: lastRes.center2D.y,
          floorY: lastRes.bounds.y + lastRes.bounds.height,
          headR: polyHeadR(lastRes),
        },
        {
          timeMs: Number(lastCtx.bundleClockMs ?? lastCtx.timeMs ?? 0),
          seed: Number(lastCtx.seed ?? 42),
          color: cfg.aura_color,
          secondaryColor: cfg.aura_secondary_color,
          intensity: cfg.aura_intensity,
        },
      );
    },

    getAnchor(part) {
      const key = safeString(part, "head_center");
      const found = Object.hasOwn(lastAnchors, key) ? lastAnchors[key] : lastAnchors.head_center;
      return { x: Number(found.x.toFixed(2)), y: Number(found.y.toFixed(2)) };
    },
  };
}

// Register all 8 built-in entity rig types
_entityRigRegistry.set("stickman_2d", createStickman2DRig);
_entityRigRegistry.set("stickman_3d", createStickman3DRig);
_entityRigRegistry.set("polytope_4d", createPolytope4DRig);
for (const et of SUPPORTED_ENTITY_TYPES) {
  if (!_entityRigRegistry.has(et)) {
    _entityRigRegistry.set(et, (spec) => createProceduralEntityRig(et, spec));
  }
}

/**
 * Register a custom drop-in entity rig factory conforming to `EntityRigInterface`.
 * @param {string} typeId
 * @param {(spec: object) => object} factory
 */
export function registerEntityRig(typeId, factory) {
  const key = safeString(typeId, "").toLowerCase();
  if (!key || !/^[a-z][a-z0-9_]{1,47}$/.test(key)) {
    throw new Error(`Invalid entity rig typeId: ${typeId}`);
  }
  if (typeof factory !== "function") {
    throw new TypeError(`Entity rig factory for '${key}' must be a function`);
  }
  _entityRigRegistry.set(key, factory);
}

/**
 * List currently registered entity rig type IDs.
 * @returns {string[]}
 */
export function listRegisteredEntityRigs() {
  return Array.from(_entityRigRegistry.keys());
}

/**
 * Instantiate an `EntityRigInterface` adapter for `spec` (defaults to `stickman_2d`).
 * @param {object} spec
 */
export function createEntityRig(spec) {
  const cfg = safePlainObject(spec);
  const rawType = safeString(cfg.entity_type ?? cfg.rig_type, "stickman_2d").toLowerCase();
  const factory = _entityRigRegistry.get(rawType) || _entityRigRegistry.get("stickman_2d");
  const adapter = factory(cfg);
  const check = validateEntityRigAdapter(adapter);
  if (!check.valid) {
    throw new Error(`Entity rig '${rawType}' missing required methods: ${check.missing.join(", ")}`);
  }
  return adapter;
}
