/**
 * Blueprint Puppet Scene — deterministic 2-bone IK presenter over themed drafting grid.
 * Extracted cleanly from the v1.x stage canvas and generalized for ThemePackV2 + multi-aspect.
 */

import { evaluateSpringAt, quantizeOnTwos } from "../engine/spring.mjs";
import { solveTwoBoneIK } from "../engine/ik2bone.mjs";
import { evaluateEyeState } from "../engine/eye_fsm.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "../engine/safe_props.mjs";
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
import { renderEnvironmentBackground, renderEnvironmentForeground } from "../engine/scene_environments.mjs";
import { evaluateLightingRig } from "../engine/lighting_rig.mjs";
import { DEPTH_PLANES } from "../engine/proj3d.mjs";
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

  // Opt-in Studio Keyframed Stickman Multi-Actor Engine (`rig_mode === "stickman"`).
  // Preserves SCENE_TYPES === 10 and 100% legacy backward compatibility.
  if (rigMode === "stickman") {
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
      ? evaluateLightingRig(envCfg.lighting, localTimeMs, durationMs)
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
        ? beatProps.actors.slice(0, LIMITS.MAX_ACTORS)
        : [
            {
              id: "actor_0",
              speaker_id: speakerId,
              x: defaultActorX,
              ...puppetCfg,
            },
          ];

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
        localTimeMs,
        bundleClockMs,
        durationMs,
        fps,
        seed: seed + i * 17,
        isSpeaking: isActorSpeaking,
        speakerChangeMs: lastTransitionMs,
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

    const preLayouts = new Map();
    const subjectBoxes = [];
    for (const item of evaluatedActors) {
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
    const applySpeakerEmphasis = Boolean(
      evaluatedActors.length >= 2 &&
        activeSpeakerActorId &&
        beatProps.active_speaker_emphasis !== false,
    );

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

    ctx.save();
    if (useInternalCamera && state?.camera) {
      applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.MIDGROUND, width, height);
    }
    if (choreo.actorAlpha < 0.999) {
      ctx.globalAlpha = choreo.actorAlpha;
    }
    for (const item of drawQueue) {
      const entityType = safeString(item.aCfg.entity_type, "stickman_2d").toLowerCase();
      let metrics;
      ctx.save();
      if (
        choreo.mode !== "instant" &&
        !choreo.skippedForContinuity &&
        (choreo.actorOffsetY !== 0 ||
          Math.abs(choreo.actorScaleX - 1) > 1e-4 ||
          Math.abs(choreo.actorScaleY - 1) > 1e-4)
      ) {
        const ax = width * item.evalPose.xNorm;
        ctx.translate(ax, floorY + choreo.actorOffsetY);
        ctx.scale(choreo.actorScaleX, choreo.actorScaleY);
        ctx.translate(-ax, -floorY);
      }
      const partnerId = safeString(item.aCfg.partner_id, "");
      const partnerEntry = partnerId
        ? evaluatedActors.find((e) => e.aId === partnerId && e.aId !== item.aId)
        : evaluatedActors.find((e) => e.aId !== item.aId);
      const partnerLayout = partnerEntry
        ? computeStudioActorRigLayout(partnerEntry.aCfg, partnerEntry.evalPose, {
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
        const rig = createEntityRig(rigCfg);
        rig.evaluateKeyframes(localTimeMs, {
          width,
          height,
          floorY,
          durationMs,
          bundleClockMs,
          fps,
          seed: seed + item.origIndex * 17,
          isSpeaking: Boolean(!item.aMouth.listening && item.aMouth.viseme && item.aMouth.viseme !== "X"),
        });
        rig.renderAuraBack(ctx);
        metrics = rig.renderCore(ctx, {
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
        pose: item.evalPose.poseName,
        emotion: item.evalPose.emotion,
        viseme: item.aMouth.viseme,
        aura: metrics.auraApplied || "none",
        bodyArchetype: metrics.bodyArchetype || "classic_stick",
        ikGesture: metrics.ikGestureApplied || null,
        behavior: item.evalPose.behavior?.archetype || null,
        eyeLineTargetId: item.aActing?.eyeLineTargetId ?? null,
        targetGazeX: Number((item.aActing?.targetGazeX ?? 0).toFixed(4)),
        activeSpeaker: item.aId === activeSpeakerActorId,
        paletteDimmed: Boolean(item.emphasis?.dimmed),
        axisSide: item.axisSide,
        footfallsMs: item.footfallsMs,
        xNorm: Number(item.evalPose.xNorm.toFixed(4)),
        zOrder: Number(item.zOrder.toFixed(4)),
        footY: Number(metrics.footY.toFixed(2)),
        headRadius: Number(metrics.headRadius.toFixed(2)),
      };
    }
    ctx.restore();
    const actorReports = reportsByOrigIndex;

    ctx.save();
    if (useInternalCamera && state?.camera) {
      applyInternalCanvasCamera(ctx, state.camera, DEPTH_PLANES.FOREGROUND, width, height);
    }
    const suppressDefaultDesk = hasOpaquePhotoBg && !hasExplicitEnv;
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
    ctx.restore();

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
      rigMode: "stickman",
      internalCameraApplied: useInternalCamera,
      choreographyStage: choreo.stageIndex,
      stageFormation: formationSlots[0]?.formation || "single",
      worldId: worldId || null,
      activeSpeakerActorId,
      crowdBackdrop: crowdBackdropInfo,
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
