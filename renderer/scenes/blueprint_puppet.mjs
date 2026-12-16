/**
 * Blueprint Puppet Scene — deterministic 2-bone IK presenter over themed drafting grid.
 * Extracted cleanly from the v1.x stage canvas and generalized for ThemePackV2 + multi-aspect.
 */

import { evaluateSpringAt, quantizeOnTwos } from "../engine/spring.mjs";
import { solveTwoBoneIK } from "../engine/ik2bone.mjs";
import { evaluateEyeState } from "../engine/eye_fsm.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "../engine/safe_props.mjs";
import { compileActorMacros } from "../engine/acting_macros.mjs";
import { evaluateObjectTrack, resolveWordAnchorMs } from "../engine/keyframes.mjs";
import { evaluateAttentionDirector, renderAttentionOverlay } from "../engine/attention_director.mjs";
import { computeFootfallPlantsMs, evaluateActorKeyframes } from "../engine/char_keyframes.mjs";
import { computeStudioActorRigLayout, renderStudioActor } from "../engine/char_anatomy.mjs";
import { resolveAuraSpec } from "../engine/char_auras.mjs";
import {
  computeActiveSpeakerEmphasis,
  renderProceduralCrowdBackdrop,
  resolveFormationSlots,
  solveMultiActorEyeLines,
} from "../engine/multi_actor_stage.mjs";
import { renderPostCameraSpeechBalloons } from "../engine/balloon_solver.mjs";
import { renderBehindSubjectDepthText, solveSpatialPlacement } from "../engine/placement_solver.mjs";
import {
  renderEnvironmentBackground,
  renderEnvironmentForeground,
  sanitizePlateAssetUrl,
} from "../engine/scene_environments.mjs";
import { evaluateLightingRig } from "../engine/lighting_rig.mjs";
import {
  DEPTH_PLANES,
  computeWorldTextBounds3D,
  createCamera3D,
  renderStage3D,
  renderWorldText3D,
  renderWorldVfx3D,
  sortBoxesFarToNear3D,
  worldToCamera3D,
} from "../engine/proj3d.mjs";
import { resolveLightDir3D } from "../engine/stickman_3d.mjs";
import { renderPolytope4D } from "../engine/proj4d.mjs";
import { evaluateTimeSculpt } from "../engine/time_sculpt.mjs";
import {
  emitTactileFoleyMarkers,
  evaluateTactileHitStop,
  renderTactile4DOverlay,
} from "../engine/tactile_4d.mjs";
import { renderVfxLayer } from "../engine/vfx_engine.mjs";
import { renderTextFx } from "../engine/text_fx.mjs";
import { renderSceneFx } from "../engine/scene_fx.mjs";
import { applyInternalCanvasCamera, projectPointInternalCamera } from "../engine/stage_camera.mjs";
import { evaluateStageChoreography } from "../engine/choreography_timeline.mjs";
import { createEntityRig } from "../engine/entity_registry.mjs";
import { renderPhotoMediaMode } from "../engine/photo_harmony.mjs";
import {
  VALID_VISEMES,
  drawParametricMouth,
  evaluateFacialActingAtTime,
  evaluateMouthAtTime,
  resolveVisemeCueIndexBinary,
  resolveVisemeTrackAndClock,
} from "../engine/mouth_acting.mjs";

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
  const explicitSurface = sanitizeCssColor(p.surface, null);
  const surface = explicitSurface || DEFAULT_PALETTE.surface;
  return {
    bg: sanitizeCssColor(p.bg, DEFAULT_PALETTE.bg) || DEFAULT_PALETTE.bg,
    bg_mid: sanitizeCssColor(p.bg_mid, explicitSurface || DEFAULT_PALETTE.bg_mid) || DEFAULT_PALETTE.bg_mid,
    bg_end: sanitizeCssColor(p.bg_end, DEFAULT_PALETTE.bg_end) || DEFAULT_PALETTE.bg_end,
    surface,
    primary: sanitizeCssColor(p.primary, DEFAULT_PALETTE.primary) || DEFAULT_PALETTE.primary,
    accent: sanitizeCssColor(p.accent, DEFAULT_PALETTE.accent) || DEFAULT_PALETTE.accent,
    text: sanitizeCssColor(p.text, DEFAULT_PALETTE.text) || DEFAULT_PALETTE.text,
    stroke: DEFAULT_PALETTE.stroke,
  };
}

/**
 * Derive normalized positive beat start timestamps (supporting beats that omit `start_ms`
 * and specify only `duration_ms` or `target_duration_ms`, matching `registry.mjs`).
 */
function resolveNormalizedBeatTransitions(beats) {
  if (!Array.isArray(beats) || beats.length === 0) {
    return null;
  }
  const transitions = [];
  let cursorMs = 0;
  for (let i = 0; i < beats.length; i += 1) {
    const b = beats[i];
    if (!b || typeof b !== "object") {
      continue;
    }
    const rawStart = b.start_ms;
    const hasStart = typeof rawStart === "number" && Number.isFinite(rawStart) && rawStart >= 0;
    const startMs = hasStart ? rawStart : cursorMs;
    if (startMs > 0) {
      transitions.push(startMs);
    }
    const rawEnd = b.end_ms;
    const rawDur = b.duration_ms ?? b.target_duration_ms;
    if (typeof rawEnd === "number" && Number.isFinite(rawEnd) && rawEnd > startMs) {
      cursorMs = rawEnd;
    } else if (typeof rawDur === "number" && Number.isFinite(rawDur) && rawDur > 0) {
      cursorMs = startMs + rawDur;
    } else {
      cursorMs = startMs;
    }
  }
  return transitions;
}

/**
 * Resolve the active Preston Blair / Rhubarb viseme shape (`A..H, X`) at `timeMs`.
 * Uses bounded O(log N) binary search via `mouth_acting.mjs`.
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
  const idx = resolveVisemeCueIndexBinary(visemeCues, timeMs);
  if (idx < 0) {
    return safeFallback;
  }
  const cue = visemeCues[idx];
  const code = String(cue?.viseme || cue?.value || safeFallback).trim().toUpperCase();
  return VALID_VISEMES.has(code) ? code : safeFallback;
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
 * Build a shared 6-DOF 3D scene camera combining `beatProps.camera_3d`,
 * optional `beatProps.camera_3d_keyframes` (with `wordTimeline` / `on_word` anchors),
 * `timeSculpt.orbitAngleDeg`, `state.camera.orbitDeg`, and subtle `attentionAimOffset`
 * so 3D stages, `stickman_3d`, and `polytope_4d` orbit in exact lockstep.
 */
function buildSceneCamera3D(beatProps, stateCamera, timeSculpt, width, height, timingCtx = null) {
  const camCfg = safePlainObject(beatProps?.camera_3d);
  const rawTarget = safePlainObject(camCfg.target);
  const baseTargetX = finiteClamp(rawTarget.x ?? 0, -4000, 4000, 0);
  const baseTargetY = finiteClamp(rawTarget.y ?? 125, -4000, 4000, 125);
  const baseTargetZ = finiteClamp(rawTarget.z ?? 0, -4000, 4000, 0);
  const hasExplicitEye = Boolean(camCfg.eye && typeof camCfg.eye === "object");
  const rawEye = hasExplicitEye ? safePlainObject(camCfg.eye) : Object.create(null);

  const cam3dKfs = Array.isArray(beatProps?.camera_3d_keyframes)
    ? beatProps.camera_3d_keyframes
    : Array.isArray(camCfg.keyframes)
      ? camCfg.keyframes
      : null;

  let eval3D = null;
  if (cam3dKfs && cam3dKfs.length > 0) {
    eval3D = evaluateObjectTrack(
      cam3dKfs,
      finiteClamp(timingCtx?.localTimeMs ?? 0, 0, 3_600_000, 0),
      {
        eye_x: finiteClamp(rawEye.x ?? 0, -20000, 20000, 0),
        eye_y: finiteClamp(rawEye.y ?? (camCfg.elevation ?? 165), -20000, 20000, 165),
        eye_z: finiteClamp(rawEye.z ?? (camCfg.radius ?? 540), -20000, 20000, 540),
        target_x: baseTargetX,
        target_y: baseTargetY,
        target_z: baseTargetZ,
        orbit_deg: finiteClamp(camCfg.orbit_deg ?? 0, -720, 720, 0),
        radius: finiteClamp(camCfg.radius ?? 540, 120, 4000, 540),
        elevation: finiteClamp(camCfg.elevation ?? 165, -800, 2000, 165),
        fov_deg: finiteClamp(camCfg.fov_deg ?? 46, 18, 110, 46),
        roll_deg: finiteClamp(camCfg.roll_deg ?? 0, -180, 180, 0),
      },
      {
        durationMs: Math.max(1, finiteClamp(timingCtx?.durationMs ?? 3000, 1, 3_600_000, 3000)),
        fps: finiteClamp(timingCtx?.fps ?? 60, 1, 120, 60),
        wordTimeline: timingCtx?.wordTimeline ?? null,
        beatStartMs: Math.max(0, finiteClamp(timingCtx?.beatStartMs ?? 0, 0, 3_600_000, 0)),
        bounds: {
          eye_x: [-20000, 20000],
          eye_y: [-20000, 20000],
          eye_z: [-20000, 20000],
          target_x: [-4000, 4000],
          target_y: [-4000, 4000],
          target_z: [-4000, 4000],
          orbit_deg: [-720, 720],
          radius: [120, 4000],
          elevation: [-800, 2000],
          fov_deg: [18, 110],
          roll_deg: [-180, 180],
        },
      },
    );
  }

  const target = {
    x: finiteClamp(eval3D ? eval3D.target_x : baseTargetX, -4000, 4000, 0),
    y: finiteClamp(eval3D ? eval3D.target_y : baseTargetY, -4000, 4000, 125),
    z: finiteClamp(eval3D ? eval3D.target_z : baseTargetZ, -4000, 4000, 0),
  };
  const baseOrbitDeg = finiteClamp(eval3D ? eval3D.orbit_deg : (camCfg.orbit_deg ?? 0), -720, 720, 0);
  const sculptOrbitDeg = finiteClamp(timeSculpt?.orbitAngleDeg ?? 0, -720, 720, 0);
  const camOrbitDeg = finiteClamp(stateCamera?.orbitDeg ?? 0, -720, 720, 0);
  const totalOrbitRad = ((baseOrbitDeg + sculptOrbitDeg + camOrbitDeg) * Math.PI) / 180;

  const kfsProvideEye = Boolean(
    cam3dKfs &&
      cam3dKfs.some(
        (k) =>
          k &&
          typeof k === "object" &&
          (k.eye_x !== undefined || k.eye_y !== undefined || k.eye_z !== undefined),
      ),
  );

  let eye;
  if (hasExplicitEye || kfsProvideEye) {
    const ex = finiteClamp(eval3D ? eval3D.eye_x : (rawEye.x ?? 0), -20000, 20000, 0);
    const ey = finiteClamp(eval3D ? eval3D.eye_y : (rawEye.y ?? 165), -20000, 20000, 165);
    const ez = finiteClamp(eval3D ? eval3D.eye_z : (rawEye.z ?? 540), -20000, 20000, 540);
    if (Math.abs(totalOrbitRad) > 1e-4) {
      const dx = ex - target.x;
      const dz = ez - target.z;
      const c = Math.cos(totalOrbitRad);
      const s = Math.sin(totalOrbitRad);
      eye = {
        x: target.x + dx * c + dz * s,
        y: ey,
        z: target.z - dx * s + dz * c,
      };
    } else {
      eye = { x: ex, y: ey, z: ez };
    }
  } else {
    const radius = finiteClamp(eval3D ? eval3D.radius : (camCfg.radius ?? 540), 120, 4000, 540);
    const elevation = finiteClamp(eval3D ? eval3D.elevation : (camCfg.elevation ?? 165), -800, 2000, 165);
    eye = {
      x: target.x + Math.sin(totalOrbitRad) * radius,
      y: elevation,
      z: target.z + Math.cos(totalOrbitRad) * radius,
    };
  }

  const aimOff = timingCtx?.attentionAimOffset;
  const aimShiftX = aimOff ? finiteClamp(aimOff.x ?? 0, -0.04, 0.04, 0) : 0;
  const aimShiftY = aimOff ? finiteClamp(aimOff.y ?? 0, -0.04, 0.04, 0) : 0;
  const baseCenterX = camCfg.center_x !== undefined ? finiteClamp(camCfg.center_x, 0.1, 0.9, 0.5) : 0.5;
  const baseCenterY = camCfg.center_y !== undefined ? finiteClamp(camCfg.center_y, 0.1, 0.9, 0.54) : 0.54;

  return createCamera3D({
    eye,
    target,
    rollDeg: finiteClamp(eval3D ? eval3D.roll_deg : (camCfg.roll_deg ?? 0), -180, 180, 0),
    fovDeg: finiteClamp(eval3D ? eval3D.fov_deg : (camCfg.fov_deg ?? 46), 18, 110, 46),
    width,
    height,
    centerX: width * finiteClamp(baseCenterX - aimShiftX, 0.1, 0.9, baseCenterX),
    centerY: height * finiteClamp(baseCenterY - aimShiftY, 0.1, 0.9, baseCenterY),
  });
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

  const beatProps = safePlainObject(state?.beat?.props ?? state?.beat?.scene_props);
  const beatPuppetState = safePlainObject(state?.beat?.puppet_state);
  const bundlePuppet = safePlainObject(state?.bundle?.puppet);
  const beatPropPuppet = safePlainObject(beatProps.puppet);

  // Merge precedence: bundle.puppet < beat.puppet_state < beat.props.puppet
  const puppetCfg = {
    ...bundlePuppet,
    ...beatPuppetState,
    ...beatPropPuppet,
  };
  if (typeof beatProps.emotion === "string" && beatProps.emotion) {
    puppetCfg.emotion = beatProps.emotion;
  }
  if (typeof beatProps.enabled === "boolean") {
    puppetCfg.enabled = beatProps.enabled;
  }

  const speakerId =
    safeString(puppetCfg.speaker_id) ||
    safeString(beatProps.speaker_id) ||
    safeString(state?.beat?.speaker_id) ||
    "narrator";
  const toneTag =
    safeString(puppetCfg.tone_tag) ||
    safeString(beatProps.tone_tag) ||
    safeString(state?.beat?.tone_tag) ||
    "neutral";

  const puppetEnabled = puppetCfg.enabled !== false;
  const rawExplicitViseme = safeString(puppetCfg.viseme).toUpperCase();
  const explicitViseme = rawExplicitViseme || null;
  const resolvedTrack = resolveVisemeTrackAndClock(state, speakerId, beatProps, puppetCfg, {
    beatPropPuppet,
    beatPuppetState,
    beatProps,
    bundlePuppet,
  });
  const legacyMutedByJlCut = Boolean(
    state?.isJlCutOverlap &&
      state?.activeAudioSpeakerId &&
      speakerId !== state.activeAudioSpeakerId,
  );
  const mouthPose = evaluateMouthAtTime(
    legacyMutedByJlCut ? [] : resolvedTrack.cues,
    resolvedTrack.clockMs,
    {
      toneTag,
      explicitViseme:
        !legacyMutedByJlCut && explicitViseme && VALID_VISEMES.has(explicitViseme)
          ? explicitViseme
          : null,
    },
  );
  const activeViseme = mouthPose.viseme;

  const rigMode = safeString(beatProps.rig_mode ?? puppetCfg.rig_mode, "legacy").toLowerCase();
  const durationMs = Math.max(1, finiteClamp(state?.durationMs ?? 3000, 1, 3_600_000, 3000));

  if (!ctx) {
    return {
      sceneType: "blueprint_puppet",
      rigMode,
      puppetEnabled,
      scale,
      viseme: activeViseme,
      jawOpen: mouthPose.jawOpen,
      speakerId,
      listening: mouthPose.listening,
    };
  }

  const bundleClockMs = Math.max(0, finiteClamp(state?.timeMs ?? localTimeMs, 0, 1e12, localTimeMs));
  const timeSec = localTimeMs / 1000;
  const puppetTimeSec = quantizeOnTwos(timeSec, Math.min(30, Math.max(1, fps)));

  const allPhrases =
    state?.speechPhrases && typeof state.speechPhrases === "object"
      ? state.speechPhrases
      : state?.bundle?.speech_phrases && typeof state.bundle.speech_phrases === "object"
        ? state.bundle.speech_phrases
        : null;
  const speakerPhrases =
    allPhrases && Object.hasOwn(allPhrases, speakerId) ? allPhrases[speakerId] : null;
  const beatTransitions = resolveNormalizedBeatTransitions(state?.bundle?.beats);

  // Opt-in Studio Keyframed Stickman Multi-Actor Engine (`rig_mode === "stickman"` or `"stickman_3d"`).
  // Preserves SCENE_TYPES === 10 and 100% legacy backward compatibility.
  if (rigMode === "stickman" || rigMode === "stickman_3d") {
    const rawWordContainer =
      Array.isArray(state?.timeline?.words)
        ? state.timeline
        : Array.isArray(state?.bundle?.word_timeline?.words)
          ? state.bundle.word_timeline
          : Array.isArray(state?.bundle?.timeline?.words)
            ? state.bundle.timeline
            : null;
    const rawWordArray = rawWordContainer ? rawWordContainer.words : null;
    const explicitWordClock = safeString(
      rawWordContainer?.clockMode ?? rawWordContainer?.clock_mode,
      "",
    ).toLowerCase();
    const isBeatLocalWords =
      rawWordContainer?.local === true ||
      explicitWordClock === "beat_local" ||
      explicitWordClock === "local";
    const wordTimeline = rawWordArray
      ? { words: rawWordArray, clockMode: isBeatLocalWords ? "beat_local" : "global" }
      : null;
    const beatStartMs = Math.max(0, finiteClamp(state?.beat?.start_ms ?? 0, 0, 3_600_000, 0));
    const explicitTactileImpacts = Array.isArray(beatProps.tactile_4d) ? beatProps.tactile_4d : [];
    const beatFallbackMacros = Array.isArray(beatProps.acting_macros)
      ? beatProps.acting_macros
      : beatProps.acting_macro
        ? [beatProps.acting_macro]
        : null;
    const attachBeatFallbackMacros = (actorObj, idx) => {
      if (!beatFallbackMacros || idx !== 0 || !actorObj || typeof actorObj !== "object") {
        return actorObj;
      }
      if (
        (Array.isArray(actorObj.acting_macros) && actorObj.acting_macros.length > 0) ||
        actorObj.acting_macro
      ) {
        return actorObj;
      }
      return { ...actorObj, acting_macros: beatFallbackMacros };
    };
    const preMacroActors =
      Array.isArray(beatProps.actors) && beatProps.actors.length > 0
        ? beatProps.actors.slice(0, LIMITS.MAX_ACTORS)
        : [puppetCfg];
    const preCompiledMacros = [];
    const preMacroImpacts = [];
    for (let mi = 0; mi < preMacroActors.length; mi += 1) {
      const compiledPre = compileActorMacros(attachBeatFallbackMacros(preMacroActors[mi], mi), {
        durationMs,
        wordTimeline,
        beatStartMs,
      });
      preCompiledMacros.push(compiledPre);
      for (let k = 0; k < compiledPre.tactileImpacts.length; k += 1) {
        preMacroImpacts.push(compiledPre.tactileImpacts[k]);
      }
    }
    const hitStopImpacts =
      explicitTactileImpacts.length > 0 || preMacroImpacts.length > 0
        ? [...explicitTactileImpacts, ...preMacroImpacts]
        : null;
    const hitStopState = hitStopImpacts
      ? evaluateTactileHitStop(localTimeMs, hitStopImpacts)
      : { frozen: false, effectiveTimeMs: localTimeMs, impactTimeMs: null, holdMs: 0 };
    const timeSculpt = beatProps.time_sculpt
      ? evaluateTimeSculpt(hitStopState.effectiveTimeMs, beatProps.time_sculpt, { durationMs })
      : {
          mode: "none",
          active: false,
          subjectTimeMs: hitStopState.effectiveTimeMs,
          orbitAngleDeg: 0,
          timeScale: 1.0,
          echoTimesMs: [],
          eraProgress: 0,
        };
    const subjectTimeMs = timeSculpt.subjectTimeMs;
    const hasExplicitEnv = Boolean(
      safeString(beatProps.environment ?? puppetCfg.environment, ""),
    );
    const envType = safeString(beatProps.environment ?? puppetCfg.environment, "office_desk").toLowerCase();
    const envCfg = safePlainObject(beatProps.environment_props ?? beatProps.env_props);
    const isLandscape = width >= height;
    const defaultFloorRatio = isLandscape ? 0.84 : 0.67;
    const floorY = height * finiteClamp(beatProps.floor_y ?? defaultFloorRatio, 0.35, 0.94, defaultFloorRatio);

    const rawPhotoMedia = Array.isArray(beatProps.photo_media)
      ? beatProps.photo_media.slice(0, 4)
      : beatProps.photo_media && typeof beatProps.photo_media === "object"
        ? [beatProps.photo_media]
        : [];
    const bgPhotoModes = new Set(["dof_blurred_photo_bg", "split_photo_reenact"]);
    const hasOpaquePhotoBg = rawPhotoMedia.some(
      (pm) => safeString(pm?.mode, "").toLowerCase() === "dof_blurred_photo_bg",
    );
    const splitPhotoSpec = rawPhotoMedia.find(
      (pm) => safeString(pm?.mode, "").toLowerCase() === "split_photo_reenact",
    );

    const DARK_EXTENDED_ENVS = new Set([
      "dark_hud_stage",
      "studio_spotlight",
      "blueprint_schematic",
      "podcast_studio",
      "courtroom_stage",
      "space_cosmos",
      "timeline_corridor",
      "stock_exchange_floor",
      "noir_rainy_alley",
      "newsroom_desk",
      "cyber_server_room",
    ]);
    const lightingState = envCfg.lighting
      ? evaluateLightingRig(envCfg.lighting, localTimeMs, durationMs, {
          wordTimeline,
          beatStartMs,
        })
      : null;
    const lightingId = lightingState ? safeString(lightingState.id, "").toLowerCase() : "";
    const isDarkBg =
      hasOpaquePhotoBg ||
      DARK_EXTENDED_ENVS.has(envType) ||
      ((envType === "office_desk" || envType === "street_city") && envCfg.time_of_day !== "day") ||
      ["night", "noir", "cyber", "spotlight"].some((k) => lightingId === k || lightingId.endsWith(`->${k}`));

    const choreo = evaluateStageChoreography(localTimeMs, {
      mode: safeString(beatProps.choreography_mode, ""),
      durationMs,
      continuedFromPrev: Boolean(state?.continuity?.continuedFromPrev),
      isHook: Boolean(state?.beat?.is_hook),
    });
    const useInternalCamera = Boolean(
      beatProps.use_internal_camera === true ||
        Math.abs(Number(state?.camera?.dollyStrength || 0)) > 1e-4,
    );
    const envCameraRef = useInternalCamera
      ? { ...state?.camera, x: 0, y: 0, zoom: 1 }
      : state?.camera || null;
    const photoModesRendered = [];
    const bundleAssetsRef = state?.bundleAssets ?? state?.bundle?.assets ?? null;

    ctx.save();
    if (useInternalCamera && state?.camera) {
      applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.BACKGROUND, width, height);
    }
    if (choreo.bgAlpha < 0.999) {
      ctx.globalAlpha = choreo.bgAlpha;
    }
    if (hasOpaquePhotoBg) {
      for (const pm of rawPhotoMedia) {
        if (safeString(pm?.mode, "").toLowerCase() === "dof_blurred_photo_bg") {
          const pr = renderPhotoMediaMode(ctx, pm, {
            width,
            height,
            scale,
            localTimeMs,
            durationMs,
            bundleAssets: bundleAssetsRef,
          });
          photoModesRendered.push(pr.mode);
        }
      }
    }
    const bgPlateInfo = renderEnvironmentBackground(ctx, {
      envType,
      envCfg,
      bundleAssets: bundleAssetsRef,
      width,
      height,
      floorY,
      scale,
      camera: envCameraRef,
      localTimeMs,
      durationMs,
      accentColor: palette.accent,
      skipBackdrop: hasOpaquePhotoBg,
      lightingState,
    });
    for (const pm of rawPhotoMedia) {
      const m = safeString(pm?.mode, "").toLowerCase();
      if (bgPhotoModes.has(m) && m !== "dof_blurred_photo_bg") {
        const pr = renderPhotoMediaMode(ctx, pm, {
          width,
          height,
          scale,
          localTimeMs,
          durationMs,
          bundleAssets: bundleAssetsRef,
        });
        photoModesRendered.push(pr.mode);
      }
    }
    const crowdBackdropInfo = beatProps.crowd_backdrop
      ? renderProceduralCrowdBackdrop(ctx, beatProps.crowd_backdrop, {
          width,
          height,
          floorY,
          timeMs: bundleClockMs,
          seed,
          isDarkBg,
          accentColor: palette.accent,
        })
      : { rendered: false, preset: null, count: 0 };

    ctx.restore();

    const defaultActorX = splitPhotoSpec
      ? safeString(splitPhotoSpec.side, "left").toLowerCase() === "right"
        ? 0.25
        : 0.75
      : 0.5;
    const rawActors =
      Array.isArray(beatProps.actors) && beatProps.actors.length > 0
        ? beatProps.actors
            .slice(0, LIMITS.MAX_ACTORS)
            .map((a, idx) => attachBeatFallbackMacros(a, idx))
        : [
            attachBeatFallbackMacros(
              {
                id: "actor_0",
                speaker_id: speakerId,
                x: defaultActorX,
                ...puppetCfg,
              },
              0,
            ),
          ];

    // 3D/4D detection runs on the resolved actor list (covers `puppet.entity_type` when `actors`
    // is omitted) and accepts `rig_type` as an alias of `entity_type`.
    const defaultEntityType = rigMode === "stickman_3d" ? "stickman_3d" : "stickman_2d";
    const resolveEntityType = (cfgObj) =>
      safeString(cfgObj?.entity_type ?? cfgObj?.rig_type, defaultEntityType).toLowerCase();
    const stage3DId = safeString(beatProps.stage_3d, "").toLowerCase();
    const has3DOr4DContent = Boolean(
      rigMode === "stickman_3d" ||
        stage3DId ||
        beatProps.polytope_4d ||
        rawActors.some((a) => {
          const et = resolveEntityType(a);
          return et === "stickman_3d" || et === "polytope_4d";
        }),
    );

    // Pure deterministic 180-degree Axis Continuity ledger derived from normalized beats (0 mutable state, 100% Seek Parity)
    const worldId = safeString(beatProps.world_id ?? state?.beat?.world_id, "");
    const worldAxisLedger = Object.create(null);
    const rawLedgerSource = Array.isArray(state?.normalizedBeats)
      ? state.normalizedBeats
      : Array.isArray(state?.bundle?.beats)
        ? state.bundle.beats
        : Array.isArray(state?.bundle?.scenes)
          ? state.bundle.scenes
          : Array.isArray(state?.bundle?.composition_graph?.beats)
            ? state.bundle.composition_graph.beats
            : null;
    if (worldId && rawLedgerSource && rawLedgerSource.length > 0) {
      let cursorMs = 0;
      const normLedgerBeats = [];
      for (let bi = 0; bi < rawLedgerSource.length; bi += 1) {
        const b = rawLedgerSource[bi];
        if (!b || typeof b !== "object") continue;
        const hasStart = b.start_ms !== undefined && b.start_ms !== null && Number.isFinite(Number(b.start_ms));
        const bStart = hasStart ? Number(b.start_ms) : cursorMs;
        const bDur = Number(b.duration_ms ?? b.target_duration_ms ?? 0);
        const bEnd =
          b.end_ms !== undefined && b.end_ms !== null && Number.isFinite(Number(b.end_ms))
            ? Number(b.end_ms)
            : bStart + Math.max(0, Number.isFinite(bDur) ? bDur : 0);
        cursorMs = Math.max(cursorMs, bEnd);
        normLedgerBeats.push({
          raw: b,
          origIdx: bi,
          id: safeString(b.id, ""),
          startMs: bStart,
          props: safePlainObject(b.props ?? b.scene_props),
        });
      }
      normLedgerBeats.sort((a, b) => a.startMs - b.startMs || a.origIdx - b.origIdx);

      const curBeatObj = state?.beat || null;
      const curBeatId = safeString(curBeatObj?.id, "");
      const curMatch = normLedgerBeats.find(
        (nb) => nb.raw === curBeatObj || (curBeatId && nb.id === curBeatId),
      );
      const curBeatStart = curMatch
        ? curMatch.startMs
        : Number.isFinite(Number(curBeatObj?.start_ms))
          ? Number(curBeatObj.start_ms)
          : Number.isFinite(Number(state?.timeMs))
            ? Number(state.timeMs)
            : Infinity;

      const sideMap = Object.create(null);
      for (const nb of normLedgerBeats) {
        if (nb.raw === curBeatObj || (curBeatId && nb.id === curBeatId) || nb.startMs >= curBeatStart) {
          break;
        }
        const bWorld = safeString(nb.props.world_id ?? nb.raw.world_id, "");
        if (bWorld !== worldId) continue;
        const bActors = Array.isArray(nb.props.actors) ? nb.props.actors : [];
        const bSlots = resolveFormationSlots(nb.props.stage_formation, bActors, {
          width,
          height,
          worldId,
          worldAxisLedger: { [worldId]: sideMap },
        });
        for (const s of bSlots) {
          if (!sideMap[s.id] && (s.axisSide === "left" || s.axisSide === "right")) {
            sideMap[s.id] = s.axisSide;
          }
        }
      }
      worldAxisLedger[worldId] = sideMap;
    }

    const explicitFormationId = safeString(beatProps.stage_formation, "").toLowerCase();
    const formationSlots = resolveFormationSlots(explicitFormationId || null, rawActors, {
      width,
      height,
      worldId,
      worldAxisLedger,
    });

    // Single stateless Viewer Eye-Tracking Attention Director seam (opt-in; zero drift on legacy beats)
    const primarySlotX = finiteClamp(
      rawActors[0]?.x ?? formationSlots[0]?.x ?? defaultActorX,
      0.05,
      0.95,
      defaultActorX,
    );
    const attentionState = evaluateAttentionDirector(beatProps, {
      localTimeMs: subjectTimeMs,
      durationMs,
      fps,
      wordTimeline,
      beatStartMs,
      seed,
      actorX: primarySlotX,
      actorHeadY: finiteClamp((floorY / Math.max(1, height)) - 0.25, 0.2, 0.72, 0.42),
    });

    const sceneCamera3D = has3DOr4DContent
      ? buildSceneCamera3D(beatProps, state?.camera, timeSculpt, width, height, {
          localTimeMs: subjectTimeMs,
          durationMs,
          fps,
          wordTimeline,
          beatStartMs,
          attentionAimOffset: attentionState.active ? attentionState.cameraAimOffset : null,
        })
      : null;

    const actorAnchors = Object.create(null);
    const evaluatedActors = [];

    for (let i = 0; i < rawActors.length; i += 1) {
      const aCfgRaw = safePlainObject(rawActors[i]);
      const fSlot = formationSlots[i] || null;
      const hasExplicitX = aCfgRaw.x !== undefined && aCfgRaw.x !== null && Number.isFinite(Number(aCfgRaw.x));
      const hasExplicitY = aCfgRaw.y !== undefined && aCfgRaw.y !== null && Number.isFinite(Number(aCfgRaw.y));
      const hasExplicitZ =
        aCfgRaw.z_depth !== undefined && aCfgRaw.z_depth !== null && Number.isFinite(Number(aCfgRaw.z_depth));
      const hasExplicitScale =
        aCfgRaw.scale !== undefined && aCfgRaw.scale !== null && Number.isFinite(Number(aCfgRaw.scale));
      const hasExplicitFacing = typeof aCfgRaw.facing === "string" && aCfgRaw.facing.trim().length > 0;
      const applyFullFormation = Boolean(explicitFormationId) || rawActors.length >= 3;

      let aCfg = aCfgRaw;
      if (
        splitPhotoSpec &&
        rawActors.length === 1 &&
        !hasExplicitX &&
        !aCfgRaw.keyframes &&
        !Array.isArray(aCfgRaw.transform_keyframes)
      ) {
        aCfg = { ...aCfg, x: defaultActorX };
      } else if (fSlot && (applyFullFormation || rawActors.length >= 2)) {
        const patched = { ...aCfg };
        if (!hasExplicitX) patched.x = fSlot.x;
        if (!hasExplicitFacing && fSlot.facing) patched.facing = fSlot.facing;
        if (applyFullFormation) {
          if (!hasExplicitY && fSlot.hasFormationY) patched.y = fSlot.y;
          if (!hasExplicitZ) patched.z_depth = fSlot.zDepth;
          if (!hasExplicitScale) patched.scale = fSlot.scale;
        }
        aCfg = patched;
      }
      const aId = safeString(aCfg.id, `actor_${i}`);
      const aSpeaker = safeString(aCfg.speaker_id, i === 0 ? speakerId : aId);
      const aTone = safeString(aCfg.tone_tag, toneTag);
      const aTrack = resolveVisemeTrackAndClock(state, aSpeaker, beatProps, aCfg, {
        beatPropPuppet: aCfg,
        beatPuppetState,
        beatProps,
        bundlePuppet,
      });
      // Dual-Clock J/L-Cut speaker lock: never leak incoming/outgoing speaker audio onto a listening actor
      const mutedByJlCut = Boolean(
        state?.isJlCutOverlap &&
          state?.activeAudioSpeakerId &&
          aSpeaker !== state.activeAudioSpeakerId,
      );
      const effectiveCues = mutedByJlCut ? [] : aTrack.cues;
      const aExplicitV = safeString(aCfg.viseme).toUpperCase();
      const aMouth = evaluateMouthAtTime(effectiveCues, aTrack.clockMs, {
        toneTag: aTone,
        explicitViseme:
          !mutedByJlCut && aExplicitV && VALID_VISEMES.has(aExplicitV) ? aExplicitV : null,
      });
      const aPhrases =
        allPhrases && Object.hasOwn(allPhrases, aSpeaker) ? allPhrases[aSpeaker] : null;
      const aActing = evaluateFacialActingAtTime({
        timeMs: aTrack.clockMs,
        bundleTimeMs: bundleClockMs,
        cues: effectiveCues,
        phrases: aPhrases,
        allPhrases,
        speakerId: aSpeaker,
        toneTag: aTone,
        gazeTarget: safeString(aCfg.gaze_target) || null,
        partnerDirX: finiteClamp(aCfg.partner_dir_x, -0.8, 0.8, i % 2 === 0 ? 0.36 : -0.36),
        beatTransitions,
        seed: seed + i * 17,
      });

      const isActorSpeaking = Boolean(!aMouth.listening && aMouth.viseme && aMouth.viseme !== "X");
      const lastTransitionMs =
        Array.isArray(beatTransitions) && beatTransitions.length > 0
          ? beatTransitions.reduce(
              (acc, tr) => {
                const tm = Number(tr?.t_ms ?? tr?.time_ms ?? tr ?? 0);
                return Number.isFinite(tm) && tm <= bundleClockMs ? Math.max(acc, tm) : acc;
              },
              0,
            )
          : 0;
      const evalPose = evaluateActorKeyframes(aCfg, {
        localTimeMs: subjectTimeMs,
        bundleClockMs,
        durationMs,
        fps,
        seed: seed + i * 17,
        isSpeaking: isActorSpeaking,
        speakerChangeMs: lastTransitionMs,
        wordTimeline,
        beatStartMs,
        compiledMacros: preCompiledMacros[i] || null,
      });

      let footfallsMs = [];
      const walkKfs = Array.isArray(aCfg.transform_keyframes)
        ? aCfg.transform_keyframes
        : Array.isArray(aCfg.keyframes?.transform)
          ? aCfg.keyframes.transform
          : null;
      if (walkKfs && walkKfs.length >= 2) {
        const wStart = Number(walkKfs[0]?.t_ms ?? 0);
        const wEnd = Number(walkKfs[walkKfs.length - 1]?.t_ms ?? durationMs);
        const stepCount = finiteClamp(aCfg.walk_steps ?? 4, 2, 16, 4);
        if (wEnd > wStart) {
          footfallsMs = computeFootfallPlantsMs(wStart, wEnd, stepCount, fps);
        }
      }

      const rawZ = aCfg.z_depth;
      const zOrder =
        rawZ !== undefined && rawZ !== null && Number.isFinite(Number(rawZ))
          ? Number(rawZ)
          : evalPose.hasExplicitY
            ? evalPose.yNorm
            : 0.72;

      evaluatedActors.push({
        origIndex: i,
        aCfg,
        aId,
        aSpeaker,
        aMouth,
        aActing,
        evalPose,
        isSpeaking: isActorSpeaking,
        footfallsMs,
        axisSide: fSlot ? fSlot.axisSide : evalPose.xNorm < 0.5 ? "left" : "right",
        zOrder,
      });
    }

    const macroTactileImpacts = [];
    const macroFoleyMarkers = [];
    for (let i = 0; i < evaluatedActors.length; i += 1) {
      const ep = evaluatedActors[i].evalPose;
      if (Array.isArray(ep.macroTactileImpacts)) {
        for (let k = 0; k < ep.macroTactileImpacts.length; k += 1) {
          macroTactileImpacts.push(ep.macroTactileImpacts[k]);
        }
      }
      if (Array.isArray(ep.macroFoleyMarkers)) {
        for (let k = 0; k < ep.macroFoleyMarkers.length; k += 1) {
          macroFoleyMarkers.push(ep.macroFoleyMarkers[k]);
        }
      }
    }
    const mergedTactileImpacts =
      explicitTactileImpacts.length > 0 || macroTactileImpacts.length > 0
        ? [...explicitTactileImpacts, ...macroTactileImpacts]
        : null;
    const tactileFoleyMarkers = [
      ...(explicitTactileImpacts.length > 0 ? emitTactileFoleyMarkers(explicitTactileImpacts) : []),
      ...macroFoleyMarkers,
    ].sort((a, b) => Number(a.t_ms ?? 0) - Number(b.t_ms ?? 0));

    // Resolve active speaker, live multi-actor Eye-Line matching & palette-based Active-Speaker Emphasis (0 globalAlpha!)
    const explicitActiveSpeaker = safeString(beatProps.active_speaker_id, "");
    const activeSpeakerEntry =
      (explicitActiveSpeaker &&
        evaluatedActors.find((e) => e.aId === explicitActiveSpeaker || e.aSpeaker === explicitActiveSpeaker)) ||
      (state?.activeAudioSpeakerId &&
        evaluatedActors.find((e) => e.aSpeaker === state.activeAudioSpeakerId || e.aId === state.activeAudioSpeakerId)) ||
      evaluatedActors.find((e) => e.isSpeaking) ||
      null;
    const activeSpeakerActorId = activeSpeakerEntry ? activeSpeakerEntry.aId : null;

    const applySpeakerEmphasis = Boolean(
      evaluatedActors.length >= 2 &&
        activeSpeakerActorId &&
        beatProps.active_speaker_emphasis !== false,
    );
    const applyEmphasisToItem = (item) => {
      if (applySpeakerEmphasis) {
        const emph = computeActiveSpeakerEmphasis(item.aCfg, {
          isActiveSpeaker: item.aId === activeSpeakerActorId,
          hasMultiActors: true,
          envShadowHex: palette.bg_end,
        });
        item.aCfg = emph.actorCfg;
        item.emphasis = emph;
        const hasSpeakerAura = Boolean(emph.speakerAuraAdded);
        const hasScaleBoost = Math.abs(emph.scaleMultiplier - 1) > 1e-4;
        if (hasScaleBoost || hasSpeakerAura) {
          item.evalPose = {
            ...item.evalPose,
            ...(hasScaleBoost
              ? {
                  actorScale: finiteClamp(
                    item.evalPose.actorScale * emph.scaleMultiplier,
                    0.45,
                    2.0,
                    item.evalPose.actorScale,
                  ),
                }
              : {}),
            ...(hasSpeakerAura ? { aura: "speaker_focus" } : {}),
          };
        }
      } else {
        item.emphasis = { dimmed: false, speakerAuraAdded: false, scaleMultiplier: 1.0, globalAlphaUsed: 1.0 };
      }
    };

    const preLayouts = new Map();
    const subjectBoxes = [];
    for (const item of evaluatedActors) {
      item.entityType = resolveEntityType(item.aCfg);
      if (item.entityType === "stickman_3d" || item.entityType === "polytope_4d") {
        // True 3D/4D entities: ONE rig per actor, evaluated with the shared scene camera in this
        // pre-layout pass; its projected bounds/anchors drive subject boxes, eye-lines and the
        // choreography pivot, and the same instance is reused for rendering.
        applyEmphasisToItem(item);
        item.emphasisApplied = true;
        const effScaleMul = Number(item.emphasis?.scaleMultiplier ?? 1.0);
        const rigCfg =
          Math.abs(effScaleMul - 1.0) > 1e-4
            ? {
                ...item.aCfg,
                scale: finiteClamp(
                  finiteClamp(item.aCfg.scale ?? 1.0, 0.4, 2.2, 1.0) * effScaleMul,
                  0.4,
                  2.2,
                  1.0,
                ),
              }
            : item.aCfg;
        item.rig = createEntityRig({ ...rigCfg, entity_type: item.entityType });
        item.rigEval = item.rig.evaluateKeyframes(subjectTimeMs, {
          width,
          height,
          floorY,
          durationMs,
          bundleClockMs,
          fps,
          seed: seed + item.origIndex * 17,
          camera3D: sceneCamera3D,
          echoTimesMs: timeSculpt.echoTimesMs,
          isSpeaking: item.isSpeaking,
          wordTimeline,
          beatStartMs,
          compiledMacros: preCompiledMacros[item.origIndex] || null,
        });
        const rb = item.rig.computeBounds();
        const head = item.rig.getAnchor("head_center");
        const chest = item.rig.getAnchor("chest_center");
        const feet = item.rig.getAnchor("feet_center");
        const evalHeadR = Number(item.rigEval?.headRadius);
        const headR = Number.isFinite(evalHeadR) && evalHeadR > 0
          ? evalHeadR
          : Math.max(24, Math.min(Number(rb.width) || 0, Number(rb.height) || 0) * 0.3);
        preLayouts.set(item.aId, {
          fromRig: true,
          headCenter: head,
          headR,
          actorX: feet.x,
          floorY: feet.y,
          chest,
          handshakeY: chest.y + headR * 0.4,
          highFiveY: head.y - headR * 0.6,
        });
        subjectBoxes.push({
          x: Number(Number(rb.x).toFixed(2)),
          y: Number(Number(rb.y).toFixed(2)),
          width: Number(Math.max(1, Number(rb.width) || 0).toFixed(2)),
          height: Number(Math.max(1, Number(rb.height) || 0).toFixed(2)),
        });
        continue;
      }
      const lay = computeStudioActorRigLayout(item.aCfg, item.evalPose, {
        width,
        height,
        floorY,
      });
      preLayouts.set(item.aId, lay);
      const boxTop = lay.headCenter.y - lay.headR * 1.25;
      const boxBottom = Number.isFinite(Number(lay.floorY)) ? Number(lay.floorY) : floorY;
      subjectBoxes.push({
        x: Number((lay.actorX - lay.headR * 1.45).toFixed(2)),
        y: Number(boxTop.toFixed(2)),
        width: Number((lay.headR * 2.9).toFixed(2)),
        height: Number(Math.max(lay.headR * 2.5, boxBottom - boxTop).toFixed(2)),
      });
    }

    const eyeLineNodes = evaluatedActors.map((item) => {
      const lay = preLayouts.get(item.aId);
      return {
        id: item.aId,
        lookAt: safeString(item.aCfg.look_at, ""),
        eyePos: { x: lay.headCenter.x, y: lay.headCenter.y - lay.headR * 0.06 },
        headCenter: lay.headCenter,
        headR: lay.headR,
        isSpeaking: item.isSpeaking,
      };
    });
    const eyeLineMap = solveMultiActorEyeLines(eyeLineNodes, activeSpeakerActorId);

    for (const item of evaluatedActors) {
      const eyeSolved = eyeLineMap[item.aId];
      if (
        eyeSolved &&
        (evaluatedActors.length >= 2 || safeString(item.aCfg.look_at, "").length > 0) &&
        !safeString(item.aCfg.gaze_target, "")
      ) {
        item.aActing = {
          ...item.aActing,
          targetGazeX: eyeSolved.gazeX,
          eyeLineTargetId: eyeSolved.targetId,
        };
      }
      if (
        item.evalPose.gazeOverride !== null &&
        item.evalPose.gazeOverride !== undefined &&
        !safeString(item.aCfg.gaze_target, "")
      ) {
        item.aActing = {
          ...item.aActing,
          targetGazeX: finiteClamp(item.evalPose.gazeOverride, -0.62, 0.62, 0),
          ...(item.evalPose.gazeOverrideY !== null && item.evalPose.gazeOverrideY !== undefined
            ? { targetGazeY: finiteClamp(item.evalPose.gazeOverrideY, -0.45, 0.45, 0) }
            : {}),
        };
      } else if (
        attentionState.active &&
        !safeString(item.aCfg.gaze_target, "") &&
        !safeString(item.aCfg.look_at, "")
      ) {
        // Scientific Posner +180ms Gaze-Cueing: presenter eyes cue the upcoming focal anchor
        item.aActing = {
          ...item.aActing,
          targetGazeX: finiteClamp(attentionState.cueGaze.x, -0.62, 0.62, 0),
          targetGazeY: finiteClamp(attentionState.cueGaze.y, -0.45, 0.45, 0),
        };
      }
      if (!item.emphasisApplied) {
        applyEmphasisToItem(item);
      }
    }

    // World-space depth proxies for the shared 3D camera: 3D/4D actors + `polytope_4d` prop
    // + true 3D world-space text signs (`world_texts_3d`) are depth-sorted together with `stage_3d`!
    const depthProxies3D = [];
    const resolvedWorldTexts3D = [];
    if (sceneCamera3D) {
      for (const item of evaluatedActors) {
        const wb = item.rigEval?.worldBounds3D;
        if (item.rig && wb && wb.min && wb.max) {
          depthProxies3D.push({ id: item.aId, min: wb.min, max: wb.max, item });
        }
      }
      if (beatProps.polytope_4d) {
        const polyProbe = renderPolytope4D(null, beatProps.polytope_4d, sceneCamera3D, {
          width,
          height,
          timeMs: subjectTimeMs,
        });
        if (polyProbe.worldBounds3D) {
          depthProxies3D.push({
            id: "__polytope_4d_prop",
            min: polyProbe.worldBounds3D.min,
            max: polyProbe.worldBounds3D.max,
            item: null,
          });
        }
      }
      const rawWorldTexts = Array.isArray(beatProps.world_texts_3d)
        ? beatProps.world_texts_3d.slice(0, 12)
        : beatProps.world_texts_3d && typeof beatProps.world_texts_3d === "object"
          ? [beatProps.world_texts_3d]
          : [];
      for (let wi = 0; wi < rawWorldTexts.length; wi += 1) {
        const wt = safePlainObject(rawWorldTexts[wi]);
        if (!safeString(wt.text, "")) continue;
        let resolvedStart = finiteClamp(wt.t_ms ?? wt.start_ms ?? 0, 0, 3_600_000, 0);
        const hasWtWord =
          safeString(wt.on_word, "").length > 0 || (wt.word_idx !== undefined && wt.word_idx !== null);
        if (hasWtWord) {
          const anchorMs = resolveWordAnchorMs(wt, wordTimeline, { beatStartMs, durationMs });
          if (anchorMs !== null) resolvedStart = anchorMs;
        }
        const wtResolved = { ...wt, _resolvedStartMs: resolvedStart };
        const hasEnd = wt.end_ms !== undefined && wt.end_ms !== null && Number.isFinite(Number(wt.end_ms));
        const endMs = hasEnd ? finiteClamp(wt.end_ms, resolvedStart + 60, 3_600_000, 3_600_000) : Infinity;
        if (localTimeMs < resolvedStart || localTimeMs > endMs) continue;
        const wb = computeWorldTextBounds3D(wtResolved, { timeMs: subjectTimeMs, index: wi });
        const proxyId = `__world_text_3d_${wi}`;
        resolvedWorldTexts3D.push({ proxyId, spec: wtResolved, index: wi });
        depthProxies3D.push({
          id: proxyId,
          min: wb.min,
          max: wb.max,
          item: null,
          worldTextSpec: wtResolved,
        });
      }
    }

    // Optional animated 3D stage options (e.g., `chart_arena_3d` growing bars synced to beat / on_word!)
    const rawStage3DAnim = safePlainObject(beatProps.stage_3d_options);
    let computedBarGrowth;
    if (Array.isArray(rawStage3DAnim.bar_growth)) {
      computedBarGrowth = rawStage3DAnim.bar_growth;
    } else if (rawStage3DAnim.bar_growth === "animate" || (rawStage3DAnim.bar_growth && typeof rawStage3DAnim.bar_growth === "object")) {
      const bgCfg = typeof rawStage3DAnim.bar_growth === "object" ? rawStage3DAnim.bar_growth : {};
      const fromG = finiteClamp(bgCfg.from ?? 0.16, 0.12, 1.0, 0.16);
      const toG = finiteClamp(bgCfg.to ?? 1.0, 0.12, 1.35, 1.0);
      const staggerMs = finiteClamp(bgCfg.stagger_ms ?? 260, 0, 2000, 260);
      const riseDur = finiteClamp(bgCfg.duration_ms ?? 900, 120, 10_000, 900);
      let baseStart = finiteClamp(bgCfg.start_ms ?? 120, 0, 60_000, 120);
      if (safeString(bgCfg.on_word, "").length > 0 || bgCfg.word_idx !== undefined) {
        const wMs = resolveWordAnchorMs(bgCfg, wordTimeline, { beatStartMs, durationMs });
        if (wMs !== null) baseStart = wMs;
      }
      computedBarGrowth = [0, 1, 2, 3, 4].map((bi) => {
        const u = finiteClamp((localTimeMs - (baseStart + bi * staggerMs)) / riseDur, 0, 1, 0);
        const eased = 1 - Math.pow(1 - u, 3);
        return Number((fromG + (toG - fromG) * eased).toFixed(4));
      });
    } else if (rawStage3DAnim.bar_growth !== undefined && Number.isFinite(Number(rawStage3DAnim.bar_growth))) {
      computedBarGrowth = finiteClamp(rawStage3DAnim.bar_growth, 0.12, 1.35, 1.0);
    }

    const stage3DOpts = {
      accentColor: palette.accent,
      primaryColor: palette.primary,
      isDarkBg,
      proxies: depthProxies3D,
      ...(computedBarGrowth !== undefined ? { barGrowth: computedBarGrowth } : {}),
      ...(Array.isArray(rawStage3DAnim.bar_heights) ? { barHeights: rawStage3DAnim.bar_heights } : {}),
      ...(Array.isArray(rawStage3DAnim.bar_colors) ? { barColors: rawStage3DAnim.bar_colors } : {}),
      ...(lightingState
        ? {
            lighting: lightingState,
            lightDir: resolveLightDir3D({ lighting: lightingState }).dir,
          }
        : {}),
    };
    // Compute 3D depth split plane for `vfx_3d` (behind vs in-front-of primary 3D actor)
    let vfx3DSplitDepth = 520;
    if (sceneCamera3D) {
      const first3DProxy = depthProxies3D.find((px) => px.item);
      if (first3DProxy) {
        const midPt = {
          x: (first3DProxy.min.x + first3DProxy.max.x) * 0.5,
          y: (first3DProxy.min.y + first3DProxy.max.y) * 0.5,
          z: (first3DProxy.min.z + first3DProxy.max.z) * 0.5,
        };
        const cMid = worldToCamera3D(midPt, sceneCamera3D);
        if (Number.isFinite(cMid.z) && cMid.z >= sceneCamera3D.zNear) {
          vfx3DSplitDepth = cMid.z;
        }
      }
    }
    const rawVfx3DList = Array.isArray(beatProps.vfx_3d)
      ? beatProps.vfx_3d.slice(0, 3)
      : beatProps.vfx_3d
        ? [beatProps.vfx_3d]
        : [];
    const positionalVfx3DIndices = new Set();
    if (sceneCamera3D) {
      for (let vi = 0; vi < rawVfx3DList.length; vi += 1) {
        const vSpec =
          typeof rawVfx3DList[vi] === "string"
            ? { preset: rawVfx3DList[vi] }
            : safePlainObject(rawVfx3DList[vi]);
        if (safeString(vSpec.preset ?? vSpec.id ?? vSpec.type, "").toLowerCase() === "accretion_ring_3d") {
          const cx = finiteClamp(vSpec.cx ?? 0, -2000, 2000, 0);
          const cy = finiteClamp(vSpec.cy ?? 182, -1000, 2000, 182);
          const cz = finiteClamp(vSpec.cz ?? -252, -2000, 2000, -252);
          const rad = finiteClamp(vSpec.radius ?? 46, 16, 200, 46);
          positionalVfx3DIndices.add(vi);
          depthProxies3D.push({
            id: `__vfx_3d_${vi}`,
            min: { x: cx - rad * 1.4, y: cy - rad * 0.8, z: cz - 3 },
            max: { x: cx + rad * 1.4, y: cy + rad * 0.8, z: cz + 3 },
            item: null,
            vfx3DSpec: vSpec,
            vfx3DIndex: vi,
          });
        }
      }
    }
    const vfx3DReports = [];
    // Stage boxes that lie behind every 3D proxy (plus the floor grid) draw first, on the SAME
    // MIDGROUND internal-camera plane as the actors so feet stay planted on the grid.
    let stage3DInfo = { rendered: false, stageId: null, faceCount: 0, vertexCount: 0 };
    if (stage3DId && sceneCamera3D) {
      ctx.save();
      if (useInternalCamera && state?.camera) {
        applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.MIDGROUND, width, height);
      }
      if (choreo.bgAlpha < 0.999) {
        ctx.globalAlpha = choreo.bgAlpha;
      }
      stage3DInfo = renderStage3D(ctx, stage3DId, sceneCamera3D, { ...stage3DOpts, phase: "behind" });
      for (let vi = 0; vi < rawVfx3DList.length; vi += 1) {
        if (positionalVfx3DIndices.has(vi)) continue;
        const vr = renderWorldVfx3D(ctx, rawVfx3DList[vi], sceneCamera3D, {
          phase: "behind",
          splitDepth: vfx3DSplitDepth,
          timeMs: subjectTimeMs,
          seed: seed + vi * 37,
          accentColor: palette.accent,
          primaryColor: palette.primary,
        });
        if (vr.rendered) vfx3DReports.push(vr);
      }
      ctx.restore();
    } else if (sceneCamera3D && rawVfx3DList.length > 0) {
      ctx.save();
      if (useInternalCamera && state?.camera) {
        applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.MIDGROUND, width, height);
      }
      for (let vi = 0; vi < rawVfx3DList.length; vi += 1) {
        if (positionalVfx3DIndices.has(vi)) continue;
        const vr = renderWorldVfx3D(ctx, rawVfx3DList[vi], sceneCamera3D, {
          phase: "behind",
          splitDepth: vfx3DSplitDepth,
          timeMs: subjectTimeMs,
          seed: seed + vi * 37,
          accentColor: palette.accent,
          primaryColor: palette.primary,
        });
        if (vr.rendered) vfx3DReports.push(vr);
      }
      ctx.restore();
    }

    // P2 Behind-Subject Depth Typography (strictly BETWEEN P1 background and P3 foreground actors!)
    const behindTextRaw =
      beatProps.behind_subject_text ??
      (safeString(beatProps.placement_mode, "").toLowerCase() === "behind_subject_depth"
        ? beatProps.headline ?? beatProps.title ?? null
        : null);
    let behindSubjectInfo = { rendered: false, placement: null };
    if (behindTextRaw) {
      ctx.save();
      if (useInternalCamera && state?.camera) {
        applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.MID_BG, width, height);
      }
      behindSubjectInfo = renderBehindSubjectDepthText(ctx, behindTextRaw, {
        width,
        height,
        safeArea: state?.safeArea,
        subjectBoxes,
        opacity: choreo.textAlpha,
        isDarkBg,
        accentColor: palette.accent,
      });
      ctx.restore();
    }
    const resolvedPlacement = beatProps.placement_mode
      ? behindSubjectInfo.placement ||
        solveSpatialPlacement(beatProps.placement_mode, {
          width,
          height,
          safeArea: state?.safeArea,
          subjectBoxes,
        })
      : behindSubjectInfo.placement;

    // Painter's algorithm (back-to-front by z_depth / yNorm, preserving authoring order on ties)
    const drawQueue = [...evaluatedActors].sort(
      (a, b) => a.zOrder - b.zOrder || a.origIndex - b.origIndex,
    );
    const drawOrderIds = [];
    const reportsByOrigIndex = Array.from({ length: evaluatedActors.length });

    const drawActorItem = (item) => {
      const entityType = item.entityType || resolveEntityType(item.aCfg);
      let metrics;
      ctx.save();
      if (
        choreo.mode !== "instant" &&
        !choreo.skippedForContinuity &&
        (choreo.actorOffsetY !== 0 ||
          Math.abs(choreo.actorScaleX - 1) > 1e-4 ||
          Math.abs(choreo.actorScaleY - 1) > 1e-4)
      ) {
        // Choreography pivot: projected 3D feet for rigged 3D/4D actors, 2D layout otherwise
        const rigLay = item.rig ? preLayouts.get(item.aId) : null;
        const ax = rigLay ? rigLay.actorX : width * item.evalPose.xNorm;
        const ay = rigLay ? rigLay.floorY : floorY;
        ctx.translate(ax, ay + choreo.actorOffsetY);
        ctx.scale(choreo.actorScaleX, choreo.actorScaleY);
        ctx.translate(-ax, -ay);
      }
      const partnerId = safeString(item.aCfg.partner_id, "");
      const partnerEntry = partnerId
        ? evaluatedActors.find((e) => e.aId === partnerId && e.aId !== item.aId)
        : evaluatedActors.find((e) => e.aId !== item.aId);
      const partnerLayout = partnerEntry
        ? partnerEntry.rig
          ? preLayouts.get(partnerEntry.aId)
          : computeStudioActorRigLayout(partnerEntry.aCfg, partnerEntry.evalPose, {
              width,
              height,
              floorY,
            })
        : null;
      const partnerAnchor = partnerLayout
        ? {
            x: partnerLayout.chest.x,
            y: partnerLayout.handshakeY,
            handshakeY: partnerLayout.handshakeY,
            highFiveY: partnerLayout.highFiveY,
          }
        : null;
      if (entityType !== "stickman_2d") {
        let rig = item.rig;
        if (!rig) {
          // Legacy procedural entity rigs (`cutout_puppet`, `svg_mascot`, ...): unchanged path
          const effScaleMul = Number(item.emphasis?.scaleMultiplier ?? 1.0);
          const rigCfg =
            Math.abs(effScaleMul - 1.0) > 1e-4
              ? {
                  ...item.aCfg,
                  scale: finiteClamp(
                    finiteClamp(item.aCfg.scale ?? 1.0, 0.4, 2.2, 1.0) * effScaleMul,
                    0.4,
                    2.2,
                    1.0,
                  ),
                }
              : item.aCfg;
          rig = createEntityRig({ ...rigCfg, entity_type: entityType });
          rig.evaluateKeyframes(subjectTimeMs, {
            width,
            height,
            floorY,
            durationMs,
            bundleClockMs,
            fps,
            seed: seed + item.origIndex * 17,
            camera3D: sceneCamera3D,
            echoTimesMs: timeSculpt.echoTimesMs,
            isSpeaking: Boolean(!item.aMouth.listening && item.aMouth.viseme && item.aMouth.viseme !== "X"),
            wordTimeline,
            beatStartMs,
            compiledMacros: preCompiledMacros[item.origIndex] || null,
          });
        }
        rig.renderAuraBack(ctx);
        metrics = rig.renderCore(ctx, {
          width,
          height,
          floorY,
          scale,
          timeMs: subjectTimeMs,
          subjectTimeMs,
          camera3D: sceneCamera3D,
          echoTimesMs: timeSculpt.echoTimesMs,
          mouthPose: item.aMouth,
          acting: item.aActing,
          emotion: item.evalPose.emotion,
          bundleClockMs,
          seed: seed + item.origIndex * 17,
          isDarkBg,
          lighting: lightingState,
          partnerAnchor,
        });
        rig.renderAuraFront(ctx);
      } else {
        const hasD4bAura =
          resolveAuraSpec(item.evalPose.aura || item.aCfg.aura || item.aCfg.aura_preset).id !== "none";
        if (!hasD4bAura && item.aCfg.aura_color && typeof ctx.createRadialGradient === "function") {
          const safeAura = sanitizeCssColor(item.aCfg.aura_color, null);
          if (safeAura) {
            const ax = width * item.evalPose.xNorm;
            const hr = Math.min(width, height) * 0.088 * finiteClamp(item.evalPose.actorScale, 0.45, 2.0, 1.0);
            const effFloorY = item.evalPose.hasExplicitY
              ? finiteClamp(height * item.evalPose.yNorm, height * 0.25, height * 0.96, floorY)
              : floorY;
            const cy = effFloorY - hr * 2.2;
            ctx.save();
            const g = ctx.createRadialGradient(ax, cy, hr * 0.15, ax, cy, hr * 2.2);
            g.addColorStop(0, safeAura);
            g.addColorStop(1, "rgba(0,0,0,0)");
            const baseAlpha = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
            ctx.globalAlpha = baseAlpha * 0.28;
            ctx.fillStyle = g;
            ctx.beginPath();
            ctx.arc(ax, cy, hr * 2.2, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
        metrics = renderStudioActor(ctx, {
          actorCfg: item.aCfg,
          evalPose: item.evalPose,
          width,
          height,
          floorY,
          scale,
          mouthPose: item.aMouth,
          acting: item.aActing,
          bundleClockMs,
          seed: seed + item.origIndex * 17,
          isDarkBg,
          lighting: lightingState,
          partnerAnchor,
        });
            }
      ctx.restore();
      drawOrderIds.push(item.aId);
      actorAnchors[item.aId] = metrics;
      if (item.origIndex === 0) {
        actorAnchors.__default = metrics;
      }
      reportsByOrigIndex[item.origIndex] = {
        id: item.aId,
        entityType,
        speakerId: item.aSpeaker,
        pose: item.rig && metrics.poseName ? metrics.poseName : item.evalPose.poseName,
        emotion: item.evalPose.emotion,
        viseme: item.aMouth.viseme,
        aura: metrics.auraApplied || "none",
        bodyArchetype: metrics.bodyArchetype || "classic_stick",
        ikGesture: metrics.ikGestureApplied || null,
        behavior: item.evalPose.behavior?.archetype || null,
        actingMacros: Array.isArray(item.evalPose.appliedMacros) ? [...item.evalPose.appliedMacros] : [],
        photoOverlay: item.evalPose.photoOverlay ?? null,
        eyeLineTargetId: item.aActing?.eyeLineTargetId ?? null,
        targetGazeX: Number((item.aActing?.targetGazeX ?? 0).toFixed(4)),
        targetGazeY: Number((item.aActing?.targetGazeY ?? 0).toFixed(4)),
        activeSpeaker: item.aId === activeSpeakerActorId,
        paletteDimmed: Boolean(item.emphasis?.dimmed),
        axisSide: item.axisSide,
        footfallsMs: item.footfallsMs,
        xNorm: Number(item.evalPose.xNorm.toFixed(4)),
        zOrder: Number(item.zOrder.toFixed(4)),
        footY: Number(metrics.footY.toFixed(2)),
        headRadius: Number(metrics.headRadius.toFixed(2)),
      };
    };

    ctx.save();
    if (useInternalCamera && state?.camera) {
      applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.MIDGROUND, width, height);
    }
    if (choreo.actorAlpha < 0.999) {
      ctx.globalAlpha = choreo.actorAlpha;
    }
    let polytope4DInfo = { rendered: false, preset: null, vertexCount: 0, edgeCount: 0 };
    const worldTexts3DReports = [];
    const drawPolytopeProp = () => {
      polytope4DInfo = renderPolytope4D(ctx, beatProps.polytope_4d, sceneCamera3D, {
        width,
        height,
        timeMs: subjectTimeMs,
      });
    };
    const drawWorldTextProxy = (spec) => {
      const r = renderWorldText3D(ctx, [spec], sceneCamera3D, {
        timeMs: localTimeMs,
        motionTimeMs: subjectTimeMs,
        lighting: lightingState,
        accentColor: palette.accent,
        primaryColor: palette.primary,
      });
      if (r.items.length > 0) worldTexts3DReports.push(...r.items);
    };
    if (sceneCamera3D) {
      // One far-to-near ordering for stage boxes + 3D/4D actors + 4D prop + 3D world-space signs
      // (camera depth), then foreground 3D VFX in front of actors, then 2D screen-plane actors.
      const proxiesWithDraw = depthProxies3D.map((px) => ({
        ...px,
        draw: () =>
          px.item
            ? drawActorItem(px.item)
            : px.worldTextSpec
              ? drawWorldTextProxy(px.worldTextSpec)
              : px.vfx3DSpec
                ? (() => {
                    const vr = renderWorldVfx3D(ctx, px.vfx3DSpec, sceneCamera3D, {
                      phase: "all",
                      timeMs: subjectTimeMs,
                      seed: seed + (px.vfx3DIndex || 0) * 37,
                      accentColor: palette.accent,
                      primaryColor: palette.primary,
                    });
                    if (vr.rendered) vfx3DReports.push(vr);
                  })()
                : drawPolytopeProp(),
      }));
      const hasPolyProxy = depthProxies3D.some((px) => !px.item && !px.worldTextSpec && !px.vfx3DSpec);
      if (beatProps.polytope_4d && !hasPolyProxy) drawPolytopeProp();
      if (stage3DId) {
        const rest = renderStage3D(ctx, stage3DId, sceneCamera3D, {
          ...stage3DOpts,
          proxies: proxiesWithDraw,
          phase: "rest",
        });
        if (rest.rendered) {
          stage3DInfo = {
            ...stage3DInfo,
            faceCount: stage3DInfo.faceCount + rest.faceCount,
            proxyOrder: rest.proxyOrder,
            sequence: [...(stage3DInfo.sequence || []), ...(rest.sequence || [])],
          };
        }
      } else {
        const order = sortBoxesFarToNear3D(proxiesWithDraw, sceneCamera3D.eye, sceneCamera3D.forward);
        for (const idx of order) proxiesWithDraw[idx].draw();
      }
      // Foreground 3D world VFX (closer to lens than actor for genuine 3D parallax immersion!)
      for (let vi = 0; vi < rawVfx3DList.length; vi += 1) {
        if (positionalVfx3DIndices.has(vi)) continue;
        const vr = renderWorldVfx3D(ctx, rawVfx3DList[vi], sceneCamera3D, {
          phase: "front",
          splitDepth: vfx3DSplitDepth,
          timeMs: subjectTimeMs,
          seed: seed + vi * 37,
          accentColor: palette.accent,
          primaryColor: palette.primary,
        });
        if (vr.rendered) vfx3DReports.push(vr);
      }
      const drawn3D = new Set(depthProxies3D.filter((px) => px.item).map((px) => px.item.aId));
      for (const item of drawQueue) {
        if (!drawn3D.has(item.aId)) drawActorItem(item);
      }
    } else {
      for (const item of drawQueue) drawActorItem(item);
    }
    ctx.restore();
    const actorReports = reportsByOrigIndex;

    ctx.save();
    if (useInternalCamera && state?.camera) {
      applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.FOREGROUND, width, height);
    }
    const suppressDefaultDesk = Boolean(stage3DId) || (hasOpaquePhotoBg && !hasExplicitEnv);
    const fgPlateInfo = renderEnvironmentForeground(ctx, {
      envType,
      envCfg: suppressDefaultDesk ? { ...envCfg, desk: false } : envCfg,
      bundleAssets: bundleAssetsRef,
      camera: envCameraRef,
      width,
      height,
      floorY,
      scale,
      localTimeMs,
      durationMs,
      accentColor: palette.accent,
    });
    for (const pm of rawPhotoMedia) {
      const m = safeString(pm?.mode, "").toLowerCase();
      if (!bgPhotoModes.has(m)) {
        const pr = renderPhotoMediaMode(ctx, pm, {
          width,
          height,
          scale,
          localTimeMs,
          durationMs,
          bundleAssets: bundleAssetsRef,
        });
        photoModesRendered.push(pr.mode);
      }
    }
    // Channel 11 (`photo_overlay`): render ONLY verified plate/bundle assets (never paint a blank fallback rect)
    for (let i = 0; i < evaluatedActors.length; i += 1) {
      const poId = evaluatedActors[i].evalPose?.photoOverlay;
      if (!poId) continue;
      const rawPoRef =
        typeof poId === "object"
          ? (poId.image_url ?? poId.url ?? poId.plate ?? poId.asset_id ?? "")
          : poId;
      const safePoUrl = sanitizePlateAssetUrl(rawPoRef, bundleAssetsRef);
      if (!safePoUrl) continue;
      const poSpec =
        typeof poId === "object"
          ? { ...poId, image_url: safePoUrl }
          : {
              mode: "cutout_sticker_interact",
              image_url: safePoUrl,
              x: finiteClamp(evaluatedActors[i].evalPose.xNorm >= 0.5 ? 0.24 : 0.76, 0.16, 0.84, 0.74),
              y: 0.32,
            };
      const pr = renderPhotoMediaMode(ctx, poSpec, {
        width,
        height,
        scale,
        localTimeMs,
        durationMs,
        bundleAssets: bundleAssetsRef,
      });
      photoModesRendered.push(pr.mode || "cutout_sticker_interact");
    }
    ctx.restore();

    const vfxSpec = beatProps.vfx_preset ?? beatProps.vfx ?? null;
    const vfxInfo = vfxSpec
      ? renderVfxLayer(ctx, vfxSpec, {
          width,
          height,
          timeMs: subjectTimeMs,
          bundleClockMs,
          seed,
        })
      : { rendered: false, preset: null, count: 0, deterministic: true };

    const attentionOverlayInfo = attentionState.active
      ? renderAttentionOverlay(ctx, attentionState, { width, height, isDarkBg })
      : { rendered: false, focalPx: null };

    let textFxInfo = { rendered: false, fxId: null, code: null, text: "", progress: 0 };
    const textFxLayersReports = [];
    const textFxRects = [];
    if (choreo.textAlpha > 0.05) {
      const textFxEntries = [];
      if (beatProps.text_fx) {
        textFxEntries.push({
          raw: beatProps.text_fx,
          isPrimary: true,
        });
      }
      if (Array.isArray(beatProps.text_fx_layers)) {
        for (const entry of beatProps.text_fx_layers.slice(0, 4)) {
          if (entry) textFxEntries.push({ raw: entry, isPrimary: false });
        }
      }
      const safeAreaRef = safePlainObject(state?.safeArea);
      const sx = finiteClamp(safeAreaRef.x ?? Math.round(width * 0.06), 0, width * 0.4, Math.round(width * 0.06));
      const sy = finiteClamp(safeAreaRef.y ?? Math.round(height * 0.13), 0, height * 0.4, Math.round(height * 0.13));
      const sw = finiteClamp(safeAreaRef.width ?? Math.round(width * 0.88), 120, width, Math.round(width * 0.88));
      const textObstacles = [];

      for (let ti = 0; ti < textFxEntries.length; ti += 1) {
        const { raw, isPrimary } = textFxEntries[ti];
        const tfxObj = typeof raw === "string" ? { id: raw } : safePlainObject(raw);
        const tfxText = safeString(
          tfxObj.text ?? (isPrimary ? (beatProps.headline ?? beatProps.title ?? state?.beat?.display_text) : ""),
          "",
        );
        // Optional per-layer time window (`t_ms`/`start_ms`/`on_word` .. `end_ms`)
        let tfxTimeMs = localTimeMs;
        let tfxDurationMs = durationMs;
        let tfxAnchorStartMs = null;
        let tfxVisible = true;
        const hasTfxWordAnchor =
          safeString(tfxObj.on_word, "").length > 0 ||
          (tfxObj.word_idx !== undefined && tfxObj.word_idx !== null);
        const hasExplicitStart =
          tfxObj.t_ms !== undefined || tfxObj.start_ms !== undefined;
        if (hasTfxWordAnchor) {
          const resolvedTfxStart = resolveWordAnchorMs(tfxObj, wordTimeline, {
            beatStartMs,
            durationMs,
          });
          if (resolvedTfxStart !== null) {
            tfxAnchorStartMs = resolvedTfxStart;
            if ((!isPrimary || tfxObj.hide_before_start) && localTimeMs < resolvedTfxStart) tfxVisible = false;
            tfxTimeMs = Math.max(0, localTimeMs - resolvedTfxStart);
            tfxDurationMs = finiteClamp(
              tfxObj.sweep_duration_ms ??
                tfxObj.duration_ms ??
                tfxObj.durationMs ??
                Math.max(240, Math.min(900, durationMs - resolvedTfxStart)),
              100,
              60_000,
              600,
            );
          }
        } else if (hasExplicitStart) {
          const stMs = finiteClamp(tfxObj.t_ms ?? tfxObj.start_ms ?? 0, 0, 3_600_000, 0);
          tfxAnchorStartMs = stMs;
          if (localTimeMs < stMs) tfxVisible = false;
          tfxTimeMs = Math.max(0, localTimeMs - stMs);
          tfxDurationMs = finiteClamp(
            tfxObj.sweep_duration_ms ?? tfxObj.duration_ms ?? tfxObj.durationMs ?? 650,
            100,
            60_000,
            650,
          );
        }
        const hasEndMs = tfxObj.end_ms !== undefined && tfxObj.end_ms !== null && Number.isFinite(Number(tfxObj.end_ms));
        if (hasEndMs && localTimeMs > Number(tfxObj.end_ms)) {
          tfxVisible = false;
        }
        if (!tfxVisible) continue;

        // Dynamic multi-zone spatial placement (supports all 12 `placement_solver` modes, actor anchors & anti-collision!)
        let itemRect;
        let itemRotDeg = finiteClamp(tfxObj.rotation_deg ?? tfxObj.rotationDeg ?? 0, -180, 180, 0);
        let itemPlacementMode = safeString(tfxObj.placement_mode ?? tfxObj.placementMode, "").toLowerCase();
        if (tfxObj.rect && typeof tfxObj.rect === "object") {
          itemRect = tfxObj.rect;
        } else if (itemPlacementMode && itemPlacementMode !== "behind_subject_depth") {
          const anchorActorId = safeString(tfxObj.anchor_actor ?? tfxObj.actor_id, "");
          const anchorMetrics = anchorActorId ? actorAnchors[anchorActorId] : actorAnchors.__default;
          const anchorPart = safeString(tfxObj.anchor_part, "head").toLowerCase();
          const anchorPt = anchorMetrics
            ? anchorPart === "right_hand"
              ? anchorMetrics.rightHand
              : anchorPart === "left_hand"
                ? anchorMetrics.leftHand
                : anchorPart === "chest"
                  ? anchorMetrics.chestCenter
                  : anchorMetrics.headCenter
            : null;
          const solved = solveSpatialPlacement(itemPlacementMode, {
            width,
            height,
            safeArea: state?.safeArea,
            subjectBoxes,
            obstacles: textObstacles,
            anchorPoint: anchorPt,
            side: safeString(tfxObj.side, "right"),
          });
          itemRect =
            solved.subRects && safeString(tfxObj.side, "").toLowerCase() === "left"
              ? solved.subRects.left
              : solved.subRects && safeString(tfxObj.side, "").toLowerCase() === "right"
                ? solved.subRects.right
                : solved.rect;
          if (Math.abs(itemRotDeg) < 0.01 && solved.rotationDeg) {
            itemRotDeg = solved.rotationDeg;
          }
        } else if (isPrimary && resolvedPlacement?.rect && resolvedPlacement.mode !== "behind_subject_depth") {
          itemRect = resolvedPlacement.rect;
          if (Math.abs(itemRotDeg) < 0.01 && resolvedPlacement.rotationDeg) {
            itemRotDeg = resolvedPlacement.rotationDeg;
          }
        } else {
          itemRect = { x: sx, y: sy, width: sw, height: Math.round(height * 0.13) };
        }

        const itemInfo = renderTextFx(ctx, tfxObj, tfxText, itemRect, {
          timeMs: tfxTimeMs,
          durationMs: tfxDurationMs,
          seed: seed + ti * 13,
          accentColor: palette.accent,
          isDarkBg,
          opacity: choreo.textAlpha,
          rotationDeg: itemRotDeg,
        });
        const annotated = {
          ...itemInfo,
          ...(tfxAnchorStartMs !== null ? { anchorStartMs: tfxAnchorStartMs } : {}),
          ...(itemPlacementMode ? { placementMode: itemPlacementMode } : {}),
          rect: itemRect,
        };
        if (isPrimary) {
          textFxInfo = annotated;
        }
        if (annotated.rendered) {
          textFxLayersReports.push(annotated);
          textFxRects.push(itemRect);
          textObstacles.push(itemRect);
        }
      }
    }

    const sceneFxInfo = beatProps.scene_fx
      ? renderSceneFx(ctx, beatProps.scene_fx, {
          width,
          height,
          timeMs: bundleClockMs,
          seed,
          audioEnergy: state?.audioEnergy,
        })
      : { rendered: false, activeIds: [], skippedCount: 0, wcagFlashSafe: true, details: [] };

    const tactile4DInfo = mergedTactileImpacts
      ? renderTactile4DOverlay(ctx, mergedTactileImpacts, {
          width,
          height,
          localTimeMs,
        })
      : { rendered: false, activeRings: 0, chromaticActive: false };

    let balloonPlacements = [];
    const balloonHost =
      state && Object.hasOwn(state, "balloonLayerEl") ? state.balloonLayerEl : sceneHostEl;
    if (choreo.textAlpha > 0.05 && balloonHost) {
      let balloonAnchors = actorAnchors;
      const shouldProjectCamera = Boolean(
        state?.camera && (useInternalCamera || !state.camera.isIdentity),
      );
      if (shouldProjectCamera) {
        balloonAnchors = Object.create(null);
        for (const [k, m] of Object.entries(actorAnchors)) {
          if (!m || !m.headCenter) continue;
          const projHead = projectPointInternalCamera(
            m.headCenter,
            state.camera,
            DEPTH_PLANES.MIDGROUND,
            width,
            height,
          );
          const restPt = m.restHeadCenter || m.headCenter;
          const projRest = projectPointInternalCamera(
            restPt,
            state.camera,
            DEPTH_PLANES.MIDGROUND,
            width,
            height,
          );
          balloonAnchors[k] = {
            ...m,
            headCenter: { x: projHead.x, y: projHead.y },
            restHeadCenter: { x: projRest.x, y: projRest.y },
            headRadius: Number((Number(m.headRadius || 40) * projRest.scale).toFixed(2)),
          };
        }
      }
      const balloonObstacles = [];
      if (behindSubjectInfo.rendered && behindSubjectInfo.placement?.rect) {
        const br = behindSubjectInfo.placement.rect;
        const fs = Number(behindSubjectInfo.fontSize || 110);
        const cy = br.y + br.height * 0.52;
        let obsRect = {
          x: br.x,
          y: Math.round(cy - fs * 0.6),
          width: br.width,
          height: Math.round(fs * 1.2),
        };
        if (shouldProjectCamera && state?.camera) {
          const planeZ = useInternalCamera ? DEPTH_PLANES.MID_BG : DEPTH_PLANES.MIDGROUND;
          const corners = [
            { x: obsRect.x, y: obsRect.y },
            { x: obsRect.x + obsRect.width, y: obsRect.y },
            { x: obsRect.x, y: obsRect.y + obsRect.height },
            { x: obsRect.x + obsRect.width, y: obsRect.y + obsRect.height },
          ].map((pt) => projectPointInternalCamera(pt, state.camera, planeZ, width, height));
          const minPx = Math.min(...corners.map((c) => c.x));
          const maxPx = Math.max(...corners.map((c) => c.x));
          const minPy = Math.min(...corners.map((c) => c.y));
          const maxPy = Math.max(...corners.map((c) => c.y));
          obsRect = {
            x: Math.round(minPx),
            y: Math.round(minPy),
            width: Math.max(1, Math.round(maxPx - minPx)),
            height: Math.max(1, Math.round(maxPy - minPy)),
          };
        }
        balloonObstacles.push(obsRect);
      }
      for (const rectItem of textFxRects) {
        let tfxObs = {
          x: Math.round(Number(rectItem.x || 0)),
          y: Math.round(Number(rectItem.y || 0)),
          width: Math.max(1, Math.round(Number(rectItem.width || 0))),
          height: Math.max(1, Math.round(Number(rectItem.height || 0))),
        };
        // Text FX is painted in canvas space AFTER the internal-camera passes, so it only needs
        // projecting when a CSS camera transforms the canvas (balloon layer is not transformed).
        if (shouldProjectCamera && !useInternalCamera && state?.camera) {
          const corners = [
            { x: tfxObs.x, y: tfxObs.y },
            { x: tfxObs.x + tfxObs.width, y: tfxObs.y },
            { x: tfxObs.x, y: tfxObs.y + tfxObs.height },
            { x: tfxObs.x + tfxObs.width, y: tfxObs.y + tfxObs.height },
          ].map((pt) => projectPointInternalCamera(pt, state.camera, DEPTH_PLANES.MIDGROUND, width, height));
          const minPx = Math.min(...corners.map((c) => c.x));
          const maxPx = Math.max(...corners.map((c) => c.x));
          const minPy = Math.min(...corners.map((c) => c.y));
          const maxPy = Math.max(...corners.map((c) => c.y));
          tfxObs = {
            x: Math.round(minPx),
            y: Math.round(minPy),
            width: Math.max(1, Math.round(maxPx - minPx)),
            height: Math.max(1, Math.round(maxPy - minPy)),
          };
        }
        balloonObstacles.push(tfxObs);
      }
      balloonPlacements = renderPostCameraSpeechBalloons(
        balloonHost,
        beatProps.speech_balloons,
        balloonAnchors,
        {
          width,
          height,
          safeArea: state?.safeArea,
          captionRect: state?.captionRect ?? null,
          obstacles: balloonObstacles,
          opacity: choreo.textAlpha,
        },
      );
    }

    return {
      sceneType: "blueprint_puppet",
      rigMode,
      internalCameraApplied: useInternalCamera,
      choreographyStage: choreo.stageIndex,
      stageFormation: formationSlots[0]?.formation || "single",
      worldId: worldId || null,
      activeSpeakerActorId,
      crowdBackdrop: crowdBackdropInfo,
      stage3D: stage3DInfo,
      worldTexts3D: worldTexts3DReports,
      vfx3D: vfx3DReports,
      polytope4D: polytope4DInfo,
      timeSculpt,
      tactile4D: {
        ...tactile4DInfo,
        hitStopFrozen: hitStopState.frozen,
      },
      tactileFoleyMarkers,
      vfx: vfxInfo,
      attention: attentionState,
      attentionOverlay: attentionOverlayInfo,
      textFx: textFxInfo,
      textFxLayers: textFxLayersReports,
      sceneFx: sceneFxInfo,
      behindSubjectTextRendered: Boolean(behindSubjectInfo.rendered),
      placement: resolvedPlacement,
      balloonCount: balloonPlacements.length,
      balloonPlacements,
      environment: envType,
      dofApplied: Boolean(bgPlateInfo.dofApplied || hasOpaquePhotoBg),
      lightingPreset: bgPlateInfo.lightingPreset || null,
      photoModesRendered,
      bgPlateUrl: bgPlateInfo.bgPlateUrl,
      fgPlateUrl: fgPlateInfo.fgPlateUrl,
      puppetEnabled: true,
      actorCount: actorReports.length,
      drawOrder: drawOrderIds,
      actors: actorReports,
      floorY: Number(floorY.toFixed(2)),
      scale,
      viseme: actorReports[0]?.viseme || activeViseme,
    };
  }

  const acting = evaluateFacialActingAtTime({
    timeMs: resolvedTrack.clockMs,
    bundleTimeMs: bundleClockMs,
    cues: legacyMutedByJlCut ? [] : resolvedTrack.cues,
    phrases: speakerPhrases,
    allPhrases,
    speakerId,
    toneTag,
    gazeTarget: safeString(puppetCfg.gaze_target) || null,
    partnerDirX: finiteClamp(puppetCfg.partner_dir_x, -0.8, 0.8, 0.36),
    beatTransitions,
    seed,
  });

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
  // Skip drop-in bounce when continuing seamlessly inside the same world (`camera_flow` / `world_id`)
  const continuedFromPrev = Boolean(state?.continuity?.continuedFromPrev);
  const entry = continuedFromPrev
    ? { value: 0, velocity: 0, settled: true }
    : evaluateSpringAt({
        from: 180 * scale,
        to: 0,
        timeSec: puppetTimeSec,
        stiffness: 180,
        damping: 20,
        mass: 1,
        fps: 30,
      });

  const cx = width * 0.5;
  const bodyY = height * 0.54 + entry.value + acting.headBobPx * 0.65 * scale;
  const headY = bodyY - 210 * scale + acting.headBobPx * 0.35 * scale;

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

  // Two-bone IK gesture arm — rests calmly when silent, lifts with anticipation on stress/emphasis
  const shoulder = { x: cx + 110 * scale, y: bodyY - 30 * scale };
  const gestureWeight = acting.handLift;
  const restBreathY = Math.sin(puppetTimeSec * 1.6) * 4;
  const handTarget = {
    x: cx + (175 + gestureWeight * 68) * scale,
    y: bodyY + (72 + restBreathY - gestureWeight * 165) * scale,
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

  // Head + facial rig rotated around head pivot by computed nod/headTiltDeg
  ctx.save();
  ctx.translate(cx, headY);
  ctx.rotate((acting.headTiltDeg * Math.PI) / 180);
  ctx.translate(-cx, -headY);

  // Head
  ctx.fillStyle = "#f8fafc";
  ctx.strokeStyle = palette.stroke;
  ctx.lineWidth = Math.max(2, 6 * scale);
  ctx.beginPath();
  ctx.arc(cx, headY, 108 * scale, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();

  // Deterministic Eye FSM on bundle clock with event-triggered blinks & speech-synchronized gaze
  const emotion = safeString(puppetCfg.emotion, "neutral");
  const eye = evaluateEyeState({
    timeMs: bundleClockMs,
    emotion,
    targetGazeX: acting.targetGazeX,
    targetGazeY: acting.targetGazeY,
    seed,
    extraBlinkTimesMs: acting.extraBlinkTimesMs,
  });

  const eyeOffsets = [-38 * scale, 38 * scale];
  for (const ox of eyeOffsets) {
    const ex = cx + ox;
    const ey = headY - 12 * scale;
    const eyeH = Math.max(2 * scale, 22 * scale * finiteClamp(eye.openness * acting.lidScale, 0, 1.15, eye.openness));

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

    // Eyebrow with arched joyful/surprised curve & speech-stress/emphasis lift
    const browLiftPx = ox < 0 ? acting.leftBrowLiftPx : acting.rightBrowLiftPx;
    const archPx = finiteClamp(eye.browArchPx ?? 0, -10, 18, 0);
    const extraArchLift = archPx > 0 ? archPx * 0.45 : 0;
    ctx.save();
    ctx.translate(ex, ey - (32 + browLiftPx + extraArchLift) * scale);
    const tiltSign = ox < 0 ? 1 : -1;
    ctx.rotate((tiltSign * eye.browTiltDeg * Math.PI) / 180);
    ctx.strokeStyle = palette.stroke;
    ctx.lineWidth = Math.max(2.5, 6.5 * scale);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.moveTo(-18 * scale, 0);
    if (typeof ctx.quadraticCurveTo === "function" && Math.abs(archPx) >= 1) {
      ctx.quadraticCurveTo(0, -archPx * scale, 18 * scale, 0);
    } else {
      ctx.lineTo(18 * scale, 0);
    }
    ctx.stroke();
    ctx.restore();
  }

  // Continuous Coarticulated 2D Lip-Sync Mouth (Preston Blair / Rhubarb A..H, X)
  drawParametricMouth(ctx, {
    cx,
    mouthY: headY + 46 * scale,
    scale,
    pose: mouthPose,
    palette,
    emotion,
  });

  ctx.restore();

  return {
    sceneType: "blueprint_puppet",
    puppetEnabled: true,
    scale,
    viseme: activeViseme,
    jawOpen: mouthPose.jawOpen,
    speakerId,
    listening: mouthPose.listening,
  };
}
