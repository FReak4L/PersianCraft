/**
 * Polymorphic Scene Registry, Beat Resolver, and Deterministic Spring Transition Engine.
 * Zero external dependencies — pure ESM, 100% deterministic for arbitrary random-access seeking.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import * as blueprintPuppet from "./blueprint_puppet.mjs";
import * as kineticTypo from "./kinetic_typo.mjs";
import * as photoKenburns from "./photo_kenburns.mjs";
import * as splitCompare from "./split_compare.mjs";
import * as dataKpiChart from "./data_kpi_chart.mjs";
import * as whiteboardStroke from "./whiteboard_stroke.mjs";
import * as depthCutout from "./depth_cutout.mjs";
import * as codeWalkthrough from "./code_walkthrough.mjs";
import * as comicDrama from "./comic_drama.mjs";
import * as productShowcase from "./product_showcase.mjs";

export const SCENE_TYPES = Object.freeze([
  "blueprint_puppet",
  "kinetic_typo",
  "photo_kenburns",
  "split_compare",
  "data_kpi_chart",
  "whiteboard_stroke",
  "depth_cutout",
  "code_walkthrough",
  "comic_drama",
  "product_showcase",
]);

export const SUPPORTED_TRANSITIONS = Object.freeze([
  "cut",
  "crossfade",
  "slide_rtl",
  "zoom_through",
  "wipe",
  "camera_flow",
  "whip_pan_rtl",
  "whip_pan_ltr",
  "whip_pan_up",
  "whip_pan_down",
  "match_morph",
  "ink_wipe",
  "iris_reveal",
  "blueprint_wipe",
  "paper_snap",
  "warm_dissolve",
  "smash_cut",
  "freeze_scratch",
  "gutter_zoom",
  "occluder_wipe",
  "light_leak_flash",
  "paper_rip_wipe",
  "venetian_wipe",
  "zoom_punch_beat",
]);

export const SCENE_REGISTRY = Object.freeze({
  blueprint_puppet: blueprintPuppet,
  kinetic_typo: kineticTypo,
  photo_kenburns: photoKenburns,
  split_compare: splitCompare,
  data_kpi_chart: dataKpiChart,
  whiteboard_stroke: whiteboardStroke,
  depth_cutout: depthCutout,
  code_walkthrough: codeWalkthrough,
  comic_drama: comicDrama,
  product_showcase: productShowcase,
});

export const SceneRegistry = SCENE_REGISTRY;

const DEFAULT_THEME_PALETTE = Object.freeze({
  bg: "#0b1930",
  bg_end: "#071120",
  surface: "rgba(15, 23, 42, 0.86)",
  elevated: "rgba(30, 41, 59, 0.92)",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#ffffff",
  text_muted: "#cbd5e1",
  active_word: "#facc15",
  active_ink: "#0f172a",
  border: "rgba(148, 163, 184, 0.35)",
});

const TOKEN_TO_PALETTE_KEY = Object.freeze({
  "--sc-bg": "bg",
  "--sc-bg-end": "bg_end",
  "--sc-surface": "surface",
  "--sc-elevated": "elevated",
  "--sc-primary": "primary",
  "--sc-accent": "accent",
  "--sc-text-color": "text",
  "--sc-text-muted": "text_muted",
  "--sc-active-word": "active_word",
  "--sc-active-ink": "active_ink",
  "--sc-border": "border",
});

/**
 * Clamp a scalar to [min, max].
 * @param {number} v
 * @param {number} min
 * @param {number} max
 */
function clamp(v, min, max, fallback = min) {
  if (!Number.isFinite(v)) {
    return fallback;
  }
  return Math.min(Math.max(v, min), max);
}

const GENERIC_DEFAULT_SCENE_TYPE = "kinetic_typo";

/**
 * Derive a declarative default scene_type from a render_profile, theme, bundle, or scene string.
 * Never hardcodes a single niche scene like `blueprint_puppet`.
 * @param {object | string | null | undefined} context
 * @returns {string}
 */
export function resolveDefaultSceneType(context) {
  if (typeof context === "string") {
    const key = context.trim().toLowerCase();
    if (key && Object.hasOwn(SCENE_REGISTRY, key)) {
      return key;
    }
  } else if (context && typeof context === "object" && !Array.isArray(context)) {
    const candidates = [
      context.default_scene_type,
      context.render_profile && typeof context.render_profile === "object"
        ? context.render_profile.default_scene_type
        : null,
      context.theme_pack &&
      typeof context.theme_pack === "object" &&
      context.theme_pack.render_profile &&
      typeof context.theme_pack.render_profile === "object"
        ? context.theme_pack.render_profile.default_scene_type
        : null,
      context.theme &&
      typeof context.theme === "object" &&
      context.theme.render_profile &&
      typeof context.theme.render_profile === "object"
        ? context.theme.render_profile.default_scene_type
        : null,
    ];
    for (const candidate of candidates) {
      if (typeof candidate === "string") {
        const key = candidate.trim().toLowerCase();
        if (key && Object.hasOwn(SCENE_REGISTRY, key)) {
          return key;
        }
      }
    }
  }
  return GENERIC_DEFAULT_SCENE_TYPE;
}

/**
 * Resolve a scene module by `scene_type`, falling back declaratively to the active
 * `render_profile` / bundle default scene (or generic `kinetic_typo`).
 * @param {string | null | undefined} sceneType
 * @param {object | string | null | undefined} [fallbackContext=null]
 * @returns {{ renderScene: Function }}
 */
export function resolveSceneModule(sceneType, fallbackContext = null) {
  const key = typeof sceneType === "string" ? sceneType.trim().toLowerCase() : "";
  if (key && Object.hasOwn(SCENE_REGISTRY, key)) {
    return SCENE_REGISTRY[key];
  }
  const fallbackKey = resolveDefaultSceneType(fallbackContext);
  return SCENE_REGISTRY[fallbackKey];
}

/**
 * Resolve a scene's `renderScene(ctx, sceneHostEl, state)` function with declarative fallback.
 * @param {string | null | undefined} sceneType
 * @param {object | string | null | undefined} [fallbackContext=null]
 * @returns {Function}
 */
export function getSceneRenderer(sceneType, fallbackContext = null) {
  return resolveSceneModule(sceneType, fallbackContext).renderScene;
}

const PALETTE_KEY_ALIASES = Object.freeze({
  background: "bg",
  background_end: "bg_end",
  bg_color: "bg",
  text_primary: "text",
  text_color: "text",
});

const PALETTE_TO_TOKEN_KEY = Object.freeze(
  Object.fromEntries(
    Object.entries(TOKEN_TO_PALETTE_KEY).map(([cssKey, palKey]) => [palKey, cssKey]),
  ),
);

const CSS_GRADIENT_RE = /^(?:repeating-)?(?:linear|radial|conic)-gradient\s*\(/i;

/**
 * Check whether `v` is a non-null plain object record.
 * @param {unknown} v
 * @returns {v is Record<string, unknown>}
 */
function isPlainObject(v) {
  return Boolean(v && typeof v === "object" && !Array.isArray(v));
}

/**
 * Detect whether an object is a full normalized ThemePackV2 pack object
 * (`{ id?, palette?, css_vars?, motion?, captions? }`) rather than a flat `--sc-*` token dict.
 * @param {unknown} obj
 * @returns {boolean}
 */
function isThemePackObject(obj) {
  if (!isPlainObject(obj)) {
    return false;
  }
  return (
    isPlainObject(obj.palette) ||
    isPlainObject(obj.css_vars) ||
    isPlainObject(obj.motion) ||
    isPlainObject(obj.captions)
  );
}

/**
 * Return true iff `value` is a non-empty solid CSS color safe for Canvas2D color stops
 * (rejecting `linear-gradient(...)`, `radial-gradient(...)`, and `conic-gradient(...)`).
 * @param {unknown} value
 * @returns {value is string}
 */
function isCanvasSolidColor(value) {
  if (typeof value !== "string") {
    return false;
  }
  const trimmed = value.trim();
  if (!trimmed) {
    return false;
  }
  return !CSS_GRADIENT_RE.test(trimmed);
}

/**
 * Copy valid `--sc-*` custom property entries from `source` into `target`.
 * @param {Record<string, string>} target
 * @param {unknown} source
 */
function mergeCssVarEntries(target, source) {
  if (!isPlainObject(source)) {
    return;
  }
  for (const [key, rawVal] of Object.entries(source)) {
    if (!key.startsWith("--sc-")) {
      continue;
    }
    if (typeof rawVal !== "string" && typeof rawVal !== "number") {
      continue;
    }
    const str = String(rawVal).trim();
    if (str) {
      target[key] = str;
    }
  }
}

/**
 * Apply solid palette entries (normalizing ThemePackV2 keys like `background` -> `bg`,
 * `background_end` -> `bg_end`, `text_primary` -> `text`) while rejecting CSS gradients.
 * @param {Record<string, string>} palette
 * @param {unknown} rawPalette
 */
function applySolidPaletteEntries(palette, rawPalette) {
  if (!isPlainObject(rawPalette)) {
    return;
  }
  for (const [rawKey, rawVal] of Object.entries(rawPalette)) {
    if (!isCanvasSolidColor(rawVal)) {
      continue;
    }
    const canonicalKey = PALETTE_KEY_ALIASES[rawKey] || rawKey;
    palette[canonicalKey] = rawVal.trim();
  }
}

/**
 * Apply mapped `--sc-*` solid colors into `palette` (skipping CSS gradient values like `linear-gradient(...)`).
 * @param {Record<string, string>} palette
 * @param {Record<string, string>} cssVars
 */
function applySolidCssVarsToPalette(palette, cssVars) {
  for (const [cssKey, palKey] of Object.entries(TOKEN_TO_PALETTE_KEY)) {
    const val = cssVars[cssKey];
    if (isCanvasSolidColor(val)) {
      palette[palKey] = val.trim();
    }
  }
}

/**
 * Normalize ThemePackV2 (`theme` / `theme_pack`) and `theme_tokens` into a single unified
 * theme object supporting all 3 bundle shapes:
 *   (a) `themePack` is a full pack object + optional flat `--sc-*` `themeTokens` dict
 *   (b) `themePack` is a string ID AND `themeTokens` is a full pack object (`{ palette, css_vars, ... }`)
 *   (c) `themeTokens` is a flat `--sc-*` CSS custom property dict
 *
 * Canvas `palette` strictly contains solid colors (CSS gradients are kept in `css_vars` for stage CSS).
 *
 * @param {object | string | null | undefined} rawTheme
 * @param {object | null | undefined} rawTokens
 * @returns {{
 *   id: string,
 *   palette: Record<string, string>,
 *   cssVars: Record<string, string>,
 *   css_vars: Record<string, string>,
 *   motion: Record<string, unknown>,
 *   captions: Record<string, unknown>,
 * }}
 */
export function normalizeTheme(rawTheme, rawTokens) {
  const themeIdHint = typeof rawTheme === "string" && rawTheme.trim() ? rawTheme.trim() : "";
  const themePackObj = isPlainObject(rawTheme) && isThemePackObject(rawTheme) ? rawTheme : null;
  const flatThemeObj = isPlainObject(rawTheme) && !themePackObj ? rawTheme : null;
  const tokensPackObj = isPlainObject(rawTokens) && isThemePackObject(rawTokens) ? rawTokens : null;
  const flatTokensObj = isPlainObject(rawTokens) && !tokensPackObj ? rawTokens : null;

  /** @type {Record<string, string>} */
  const packCssVars = {};
  if (themePackObj) {
    mergeCssVarEntries(packCssVars, themePackObj.css_vars);
    mergeCssVarEntries(packCssVars, themePackObj);
  }
  if (flatThemeObj) {
    mergeCssVarEntries(packCssVars, flatThemeObj);
  }
  if (tokensPackObj) {
    mergeCssVarEntries(packCssVars, tokensPackObj.css_vars);
    mergeCssVarEntries(packCssVars, tokensPackObj);
  }

  /** @type {Record<string, string>} */
  const overrideCssVars = {};
  if (flatTokensObj) {
    mergeCssVarEntries(overrideCssVars, flatTokensObj);
  }

  /** @type {Record<string, string>} */
  const cssVars = {
    ...packCssVars,
    ...overrideCssVars,
  };

  const palette = { ...DEFAULT_THEME_PALETTE };

  // 1. Apply solid colors from pack `css_vars` (CSS gradients stay in `cssVars`, never Canvas palette)
  applySolidCssVarsToPalette(palette, packCssVars);

  // 2. Apply explicit solid `palette` fields from pack objects (resolving background/text_primary aliases)
  if (themePackObj) {
    applySolidPaletteEntries(palette, themePackObj.palette);
  }
  if (tokensPackObj) {
    applySolidPaletteEntries(palette, tokensPackObj.palette);
  }

  // 3. Apply flat token overrides (`--sc-*` solid values + shorthand direct palette keys)
  applySolidCssVarsToPalette(palette, overrideCssVars);
  const allowedShorthandKeys = new Set([
    ...Object.keys(DEFAULT_THEME_PALETTE),
    ...Object.keys(PALETTE_KEY_ALIASES),
  ]);
  for (const sourceObj of [flatThemeObj, flatTokensObj]) {
    if (!sourceObj) {
      continue;
    }
    for (const key of allowedShorthandKeys) {
      const val = sourceObj[key];
      if (isCanvasSolidColor(val)) {
        const canonicalKey = PALETTE_KEY_ALIASES[key] || key;
        palette[canonicalKey] = val.trim();
      }
    }
  }

  // 4. Backfill missing `--sc-*` CSS vars from explicit palette overrides without clobbering CSS gradients
  for (const [palKey, cssKey] of Object.entries(PALETTE_TO_TOKEN_KEY)) {
    if (!cssVars[cssKey] && isCanvasSolidColor(palette[palKey]) && palette[palKey] !== DEFAULT_THEME_PALETTE[palKey]) {
      cssVars[cssKey] = palette[palKey];
    }
  }

  // 5. Guarantee Canvas `bg` and `bg_end` are always solid colors
  if (!isCanvasSolidColor(palette.bg)) {
    palette.bg = DEFAULT_THEME_PALETTE.bg;
  }
  if (!isCanvasSolidColor(palette.bg_end)) {
    palette.bg_end = DEFAULT_THEME_PALETTE.bg_end;
  }

  const motion = {
    ...(themePackObj && isPlainObject(themePackObj.motion) ? themePackObj.motion : {}),
    ...(tokensPackObj && isPlainObject(tokensPackObj.motion) ? tokensPackObj.motion : {}),
  };
  const captions = {
    ...(themePackObj && isPlainObject(themePackObj.captions) ? themePackObj.captions : {}),
    ...(tokensPackObj && isPlainObject(tokensPackObj.captions) ? tokensPackObj.captions : {}),
  };
  const renderProfile = {
    ...(themePackObj && isPlainObject(themePackObj.render_profile)
      ? themePackObj.render_profile
      : {}),
    ...(tokensPackObj && isPlainObject(tokensPackObj.render_profile)
      ? tokensPackObj.render_profile
      : {}),
  };

  const id = String(
    tokensPackObj?.id ||
      themePackObj?.id ||
      themeIdHint ||
      tokensPackObj?.name ||
      themePackObj?.name ||
      "default",
  );

  return {
    id,
    palette,
    cssVars,
    css_vars: cssVars,
    motion,
    captions,
    render_profile: renderProfile,
  };
}

/**
 * Normalize a beat descriptor array into sorted, non-empty contiguous beat records.
 * @param {unknown} beats
 * @param {number} totalDurationMs
 * @param {object | string | null | undefined} [defaultSceneContext=null]
 */
function normalizeBeats(beats, totalDurationMs, defaultSceneContext = null) {
  const safeTotalMs = Math.max(1, Number(totalDurationMs || 5000));
  const fallbackSceneType = resolveDefaultSceneType(defaultSceneContext);
  if (!Array.isArray(beats) || beats.length === 0) {
    return [
      {
        id: "beat_default",
        scene_type: fallbackSceneType,
        start_ms: 0,
        end_ms: safeTotalMs,
        transition_in: "cut",
        transition_ms: 0,
        props: {},
      },
    ];
  }

  let cursorMs = 0;
  const normalized = beats.map((raw, idx) => {
    const obj = raw && typeof raw === "object" ? raw : {};
    const hasExplicitStart =
      obj.start_ms !== null &&
      obj.start_ms !== undefined &&
      obj.start_ms !== "" &&
      Number.isFinite(Number(obj.start_ms));
    const startMs = hasExplicitStart ? Math.max(0, Number(obj.start_ms)) : cursorMs;
    const hasExplicitEnd =
      obj.end_ms !== null &&
      obj.end_ms !== undefined &&
      obj.end_ms !== "" &&
      Number.isFinite(Number(obj.end_ms));
    const hasExplicitDur =
      obj.duration_ms !== null &&
      obj.duration_ms !== undefined &&
      obj.duration_ms !== "" &&
      Number.isFinite(Number(obj.duration_ms));
    let endMs;
    if (hasExplicitEnd && Number(obj.end_ms) > startMs) {
      endMs = Number(obj.end_ms);
    } else if (hasExplicitDur && Number(obj.duration_ms) > 0) {
      endMs = startMs + Number(obj.duration_ms);
    } else {
      const remaining = Math.max(500, safeTotalMs - startMs);
      const remainingCount = Math.max(1, beats.length - idx);
      endMs = startMs + Math.round(remaining / remainingCount);
    }
    cursorMs = endMs;

    const rawTransition = String(obj.transition_in || obj.transition || "cut").trim().toLowerCase();
    const transitionIn = SUPPORTED_TRANSITIONS.includes(rawTransition) ? rawTransition : "cut";
    const defaultTransitionMs = transitionIn === "cut" || transitionIn === "camera_flow" ? 0 : 350;
    const hasExplicitTrMs =
      obj.transition_ms !== null &&
      obj.transition_ms !== undefined &&
      obj.transition_ms !== "" &&
      Number.isFinite(Number(obj.transition_ms));
    const rawTransitionMs = hasExplicitTrMs ? Number(obj.transition_ms) : Number.NaN;
    const transitionMs =
      transitionIn === "cut" || transitionIn === "camera_flow"
        ? 0
        : Number.isFinite(rawTransitionMs) && rawTransitionMs >= 0
          ? rawTransitionMs
          : defaultTransitionMs;

    const sceneTypeRaw = String(obj.scene_type || obj.type || "").trim().toLowerCase();
    const props =
      obj.props && typeof obj.props === "object"
        ? obj.props
        : obj.scene_props && typeof obj.scene_props === "object"
          ? obj.scene_props
          : {};
    const rawCameraPreset =
      typeof obj.camera_preset === "string" && obj.camera_preset.trim()
        ? obj.camera_preset.trim()
        : typeof props.camera_preset === "string" && props.camera_preset.trim()
          ? props.camera_preset.trim()
          : "static";
    const rawVisualOffset = Number(obj.visual_offset_ms ?? props.visual_offset_ms ?? 0);
    const visualOffsetMs = Number.isFinite(rawVisualOffset)
      ? clamp(Math.round(rawVisualOffset), -600, 600)
      : 0;
    const rawWorldId =
      typeof obj.world_id === "string" && obj.world_id.trim()
        ? obj.world_id.trim().slice(0, 64)
        : typeof props.world_id === "string" && props.world_id.trim()
          ? props.world_id.trim().slice(0, 64)
          : null;

    return {
      ...obj,
      id: String(obj.id || `beat_${idx}`),
      scene_type: sceneTypeRaw || fallbackSceneType,
      start_ms: startMs,
      end_ms: endMs,
      audio_start_ms: startMs,
      audio_end_ms: endMs,
      visual_start_ms: startMs,
      visual_end_ms: endMs,
      speaker_id:
        typeof obj.speaker_id === "string" && obj.speaker_id.trim()
          ? obj.speaker_id.trim()
          : typeof props.speaker_id === "string" && props.speaker_id.trim()
            ? props.speaker_id.trim()
            : Array.isArray(props.actors) &&
                props.actors.length === 1 &&
                typeof props.actors[0]?.speaker_id === "string" &&
                props.actors[0].speaker_id.trim()
              ? props.actors[0].speaker_id.trim()
              : null,
      transition_in: transitionIn,
      transition_ms: transitionMs,
      camera_preset: rawCameraPreset,
      visual_offset_ms: visualOffsetMs,
      world_id: rawWorldId,
      props,
    };
  });

  normalized.sort((a, b) => a.start_ms - b.start_ms);

  // Dual-Clock J/L-Cut: shift visual boundaries (`start_ms`/`visual_start_ms`) while preserving
  // immutable `audio_start_ms` / `audio_end_ms` so narration, captions & speaker lip-sync never drift!
  for (let i = 1; i < normalized.length; i += 1) {
    const offset = normalized[i].visual_offset_ms || 0;
    if (offset === 0) {
      continue;
    }
    const prev = normalized[i - 1];
    const curr = normalized[i];
    const origStart = curr.start_ms;
    const contiguous = Math.abs(prev.end_ms - origStart) <= 1;
    const minBoundary = prev.start_ms + 100;
    const maxBoundary = curr.end_ms - 100;
    if (maxBoundary > minBoundary) {
      const shifted = clamp(origStart + offset, minBoundary, maxBoundary);
      if (contiguous) {
        prev.end_ms = shifted;
        prev.visual_end_ms = shifted;
      } else if (prev.end_ms > shifted) {
        prev.end_ms = shifted;
        prev.visual_end_ms = shifted;
      }
      curr.start_ms = shifted;
      curr.visual_start_ms = shifted;
    }
  }

  return normalized;
}

/**
 * Resolve the active beat (and optional outgoing transition beat) at `timeMs`.
 * Pure and deterministic for arbitrary random-access seeking.
 *
 * @param {Array<object> | null | undefined} beats
 * @param {number} timeMs
 * @param {number} [totalDurationMs=5000]
 * @param {object | string | null | undefined} [defaultSceneContext=null]
 * @returns {{
 *   beat: object,
 *   previousBeat: object | null,
 *   index: number,
 *   localTimeMs: number,
 *   durationMs: number,
 *   progress: number,
 *   prevLocalTimeMs: number,
 *   prevDurationMs: number,
 *   prevProgress: number,
 *   transitionIn: string,
 *   transitionMs: number,
 *   inTransition: boolean,
 * }}
 */
export function resolveActiveBeat(
  beats,
  timeMs,
  totalDurationMs = 5000,
  defaultSceneContext = null,
) {
  const list = normalizeBeats(beats, totalDurationMs, defaultSceneContext);
  const t = Math.max(0, Number.isFinite(Number(timeMs)) ? Number(timeMs) : 0);

  let activeIdx = list.length - 1;
  for (let i = 0; i < list.length; i += 1) {
    const b = list[i];
    if (t < b.start_ms) {
      activeIdx = Math.max(0, i - 1);
      break;
    }
    if (t >= b.start_ms && t < b.end_ms) {
      activeIdx = i;
      break;
    }
  }

  const beat = list[activeIdx];
  const durationMs = Math.max(1, beat.end_ms - beat.start_ms);
  const localTimeMs = clamp(t - beat.start_ms, 0, durationMs);
  const progress = clamp(localTimeMs / durationMs, 0, 1);

  const previousBeat = activeIdx > 0 ? list[activeIdx - 1] : null;
  const sameSceneAsPrev = Boolean(previousBeat && previousBeat.scene_type === beat.scene_type);
  const sharedWorld = Boolean(
    previousBeat && beat.world_id && previousBeat.world_id && beat.world_id === previousBeat.world_id,
  );
  const isContinuousFlow = Boolean(
    previousBeat &&
      sameSceneAsPrev &&
      (beat.transition_in === "camera_flow" || sharedWorld),
  );
  const effectiveTransitionMs =
    previousBeat && beat.transition_in !== "cut" && !isContinuousFlow
      ? Math.min(beat.transition_ms, durationMs)
      : 0;
  const inTransition = Boolean(
    previousBeat &&
      beat.transition_in !== "cut" &&
      !isContinuousFlow &&
      effectiveTransitionMs > 0 &&
      localTimeMs < effectiveTransitionMs,
  );

  const prevDurationMs = previousBeat ? Math.max(1, previousBeat.end_ms - previousBeat.start_ms) : 1;
  const prevLocalTimeMs = previousBeat
    ? clamp(t - previousBeat.start_ms, 0, prevDurationMs)
    : 0;
  const prevProgress = previousBeat ? clamp(prevLocalTimeMs / prevDurationMs, 0, 1) : 1;

  // Walk backward purely over bundle beats to compute deterministic continuous-chain start time.
  let chainStartMs = beat.start_ms;
  if (isContinuousFlow) {
    let cursor = activeIdx;
    while (cursor > 0) {
      const curB = list[cursor];
      const prvB = list[cursor - 1];
      const linked =
        prvB.scene_type === curB.scene_type &&
        (curB.transition_in === "camera_flow" ||
          (curB.world_id && prvB.world_id && curB.world_id === prvB.world_id));
      if (!linked) {
        break;
      }
      chainStartMs = prvB.start_ms;
      cursor -= 1;
    }
  }

  // Resolve audio-clock beat independently of J/L-cut visual boundary shifts
  let audioIdx = list.length - 1;
  for (let i = 0; i < list.length; i += 1) {
    const b = list[i];
    const aStart = b.audio_start_ms ?? b.start_ms;
    const aEnd = b.audio_end_ms ?? b.end_ms;
    if (t < aStart) {
      audioIdx = Math.max(0, i - 1);
      break;
    }
    if (t >= aStart && t < aEnd) {
      audioIdx = i;
      break;
    }
  }
  const audioBeat = list[audioIdx] || beat;
  const audioStartMs = audioBeat.audio_start_ms ?? audioBeat.start_ms;
  const audioDurationMs = Math.max(1, (audioBeat.audio_end_ms ?? audioBeat.end_ms) - audioStartMs);
  const audioLocalTimeMs = clamp(t - audioStartMs, 0, audioDurationMs);
  const isJlCutOverlap = Boolean(audioBeat && audioBeat.id !== beat.id);

  return {
    beat,
    previousBeat,
    audioBeat,
    activeAudioSpeakerId: audioBeat?.speaker_id || null,
    isJlCutOverlap,
    audioLocalTimeMs,
    audioDurationMs,
    index: activeIdx,
    localTimeMs,
    durationMs,
    progress,
    prevLocalTimeMs,
    prevDurationMs,
    prevProgress,
    transitionIn: beat.transition_in,
    transitionMs: effectiveTransitionMs,
    inTransition,
    continuity: {
      continuedFromPrev: isContinuousFlow,
      worldId: beat.world_id || null,
      chainStartMs,
      prevDurationMs,
    },
  };
}

/**
 * Deterministically compute in-stage scene transition alpha, transform, and clip-path
 * via `evaluateSpringAt` from `../engine/spring.mjs`.
 * Zero extra FFmpeg passes — preserves 0.5s closed-GOP Hook A/B splicing!
 *
 * @param {number} localTimeMs
 * @param {string} [transitionIn="cut"]
 * @param {number} [transitionMs=0]
 * @param {{ fps?: number }} [options={}]
 * @returns {{
 *   transition: string,
 *   progress: number,
 *   incomingAlpha: number,
 *   outgoingAlpha: number,
 *   incomingTransform: string,
 *   outgoingTransform: string,
 *   incomingClipPath: string,
 *   outgoingClipPath: string,
 *   incomingSlideXPct: number,
 *   outgoingSlideXPct: number,
 *   incomingScale: number,
 *   outgoingScale: number,
 *   wipeRevealRatio: number,
 *   settled: boolean,
 * }}
 */
export function computeTransitionAlpha(
  localTimeMs,
  transitionIn = "cut",
  transitionMs = 0,
  options = {},
) {
  const kind = String(transitionIn || "cut").trim().toLowerCase();
  const durMs = Math.max(0, Number(transitionMs || 0));
  const tMs = Math.max(0, Number(localTimeMs || 0));
  const fps = Math.max(1, Number(options?.fps || 60));

  if (kind === "cut" || kind === "camera_flow" || durMs <= 0 || tMs >= durMs) {
    return {
      transition: SUPPORTED_TRANSITIONS.includes(kind) ? kind : "cut",
      progress: 1,
      incomingAlpha: 1,
      outgoingAlpha: 0,
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: 1,
      settled: true,
    };
  }

  // Normalize elapsed time to a reference 0.5s critically damped spring horizon so any transitionMs
  // starts cleanly at 0 and reaches 1 right at `durMs` without overshoot glitches.
  const normRatio = clamp(tMs / durMs, 0, 1);
  const springEval = evaluateSpringAt({
    from: 0,
    to: 1,
    timeSec: normRatio * 0.55,
    stiffness: 240,
    damping: 31,
    mass: 1,
    fps: Math.min(60, fps),
  });
  const endEval = evaluateSpringAt({
    from: 0,
    to: 1,
    timeSec: 0.55,
    stiffness: 240,
    damping: 31,
    mass: 1,
    fps: Math.min(60, fps),
  });
  const denom = endEval.value > 1e-6 ? endEval.value : 1;
  const p = clamp(springEval.value / denom, 0, 1);

  if (kind === "slide_rtl") {
    const inX = (1 - p) * 100;
    const outX = -p * 32;
    return {
      transition: "slide_rtl",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.25 + p * 0.75, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.65, 0, 1).toFixed(6)),
      incomingTransform: `translate3d(${inX.toFixed(3)}%, 0, 0)`,
      outgoingTransform: `translate3d(${outX.toFixed(3)}%, 0, 0)`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: Number(inX.toFixed(4)),
      outgoingSlideXPct: Number(outX.toFixed(4)),
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: 1,
      settled: false,
    };
  }

  if (kind === "zoom_through") {
    const inScale = 0.86 + 0.14 * p;
    const outScale = 1.0 + 0.14 * p;
    return {
      transition: "zoom_through",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(p.toFixed(6)),
      outgoingAlpha: Number((1 - p).toFixed(6)),
      incomingTransform: `scale(${inScale.toFixed(4)})`,
      outgoingTransform: `scale(${outScale.toFixed(4)})`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: Number(outScale.toFixed(5)),
      wipeRevealRatio: 1,
      settled: false,
    };
  }

  if (kind === "wipe") {
    // RTL wipe reveals right-to-left via inset(0 0 0 leftInset%)
    const leftInsetPct = (1 - p) * 100;
    return {
      transition: "wipe",
      progress: Number(p.toFixed(6)),
      incomingAlpha: 1,
      outgoingAlpha: Number(clamp(1 - p * 0.15, 0, 1).toFixed(6)),
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: `inset(0 0 0 ${leftInsetPct.toFixed(3)}%)`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "whip_pan_rtl" || kind === "whip_pan_ltr") {
    // Fast directional whip-pan with kinetic horizontal stretch peak at mid-transition
    const dir = kind === "whip_pan_rtl" ? 1 : -1;
    const stretch = 1 + Math.sin(p * Math.PI) * 0.18;
    const inX = dir * (1 - p) * 112;
    const outX = -dir * p * 112;
    return {
      transition: kind,
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.4 + p * 0.6, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.8, 0, 1).toFixed(6)),
      incomingTransform: `translate3d(${inX.toFixed(3)}%, 0, 0) scaleX(${stretch.toFixed(4)})`,
      outgoingTransform: `translate3d(${outX.toFixed(3)}%, 0, 0) scaleX(${stretch.toFixed(4)})`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: Number(inX.toFixed(4)),
      outgoingSlideXPct: Number(outX.toFixed(4)),
      incomingScale: Number(stretch.toFixed(5)),
      outgoingScale: Number(stretch.toFixed(5)),
      wipeRevealRatio: 1,
      settled: false,
    };
  }

  if (kind === "whip_pan_up" || kind === "whip_pan_down") {
    const dir = kind === "whip_pan_up" ? 1 : -1;
    const stretch = 1 + Math.sin(p * Math.PI) * 0.18;
    const inY = dir * (1 - p) * 112;
    const outY = -dir * p * 112;
    return {
      transition: kind,
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.4 + p * 0.6, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.8, 0, 1).toFixed(6)),
      incomingTransform: `translate3d(0, ${inY.toFixed(3)}%, 0) scaleY(${stretch.toFixed(4)})`,
      outgoingTransform: `translate3d(0, ${outY.toFixed(3)}%, 0) scaleY(${stretch.toFixed(4)})`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: Number(stretch.toFixed(5)),
      outgoingScale: Number(stretch.toFixed(5)),
      wipeRevealRatio: 1,
      settled: false,
    };
  }

  if (kind === "match_morph") {
    // Geometric-mean scale & anchor morph cut (Manim-inspired momentum preservation)
    const ax0 = clamp(Number(options?.anchorFromX ?? 0), -25, 25, 0);
    const ay0 = clamp(Number(options?.anchorFromY ?? 0), -25, 25, 0);
    const ax1 = clamp(Number(options?.anchorToX ?? 0), -25, 25, 0);
    const ay1 = clamp(Number(options?.anchorToY ?? 0), -25, 25, 0);
    const r0 = clamp(Number(options?.anchorFromR ?? 1), 0.25, 4, 1);
    const r1 = clamp(Number(options?.anchorToR ?? 1), 0.25, 4, 1);
    const ratio = clamp(r0 / Math.max(0.1, r1), 0.5, 2.0);
    const baseInScale = Math.abs(ratio - 1) > 1e-3 ? Math.pow(ratio, 1 - p) : Math.pow(0.94, 1 - p);
    const baseOutScale = Math.abs(ratio - 1) > 1e-3 ? Math.pow(1 / ratio, p) : Math.pow(1.06, p);
    const inScale = clamp(baseInScale, 0.5, 2.0);
    const outScale = clamp(baseOutScale, 0.5, 2.0);
    const inX = (ax0 - ax1) * (1 - p);
    const inY = (ay0 - ay1 + 3.5) * (1 - p);
    const outX = (ax1 - ax0) * p;
    const outY = (ay1 - ay0 - 3.5) * p;
    return {
      transition: "match_morph",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(p.toFixed(6)),
      outgoingAlpha: Number((1 - p).toFixed(6)),
      incomingTransform: `translate3d(${inX.toFixed(3)}%, ${inY.toFixed(3)}%, 0) scale(${inScale.toFixed(4)})`,
      outgoingTransform: `translate3d(${outX.toFixed(3)}%, ${outY.toFixed(3)}%, 0) scale(${outScale.toFixed(4)})`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: Number(inX.toFixed(4)),
      outgoingSlideXPct: Number(outX.toFixed(4)),
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: Number(outScale.toFixed(5)),
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "ink_wipe" || kind === "blueprint_wipe") {
    // Angled diagonal brush/blueprint reveal right-to-left
    const slant = kind === "blueprint_wipe" ? 12 : 20;
    const edgeTop = (1 - p) * (100 + slant);
    const edgeBot = clamp(edgeTop - slant, 0, 100);
    const topClamped = clamp(edgeTop, 0, 100);
    return {
      transition: kind,
      progress: Number(p.toFixed(6)),
      incomingAlpha: 1,
      outgoingAlpha: Number(clamp(1 - p * 0.2, 0, 1).toFixed(6)),
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: `polygon(${topClamped.toFixed(2)}% 0%, 100% 0%, 100% 100%, ${edgeBot.toFixed(2)}% 100%)`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "iris_reveal") {
    // Focal circular iris opening (supports actor/prop lock via irisX/irisY, corner-safe radius)
    const cx = clamp(Number(options?.irisX ?? 50), 5, 95, 50);
    const cy = clamp(Number(options?.irisY ?? 50), 5, 95, 50);
    const dxMax = Math.max(cx, 100 - cx);
    const dyMax = Math.max(cy, 100 - cy);
    // Cover farthest viewport corner even on 9:16 / 16:9 without snapping open at t=durMs
    const maxRadiusPct = clamp(Math.hypot(dxMax, dyMax) * 1.25, 95, 165);
    const radiusPct = p * maxRadiusPct;
    return {
      transition: "iris_reveal",
      progress: Number(p.toFixed(6)),
      incomingAlpha: 1,
      outgoingAlpha: Number(clamp(1 - p * 0.35, 0, 1).toFixed(6)),
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: `circle(${radiusPct.toFixed(2)}% at ${cx.toFixed(2)}% ${cy.toFixed(2)}%)`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "paper_snap") {
    const inY = (1 - p) * 18;
    const inRot = (1 - p) * -2.2;
    const inScale = 0.96 + 0.04 * p;
    return {
      transition: "paper_snap",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.35 + p * 0.65, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.85, 0, 1).toFixed(6)),
      incomingTransform: `translate3d(0, ${inY.toFixed(3)}%, 0) scale(${inScale.toFixed(4)}) rotate(${inRot.toFixed(3)}deg)`,
      outgoingTransform: `scale(${(1 - p * 0.04).toFixed(4)})`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: Number((1 - p * 0.04).toFixed(5)),
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "warm_dissolve" || kind === "light_leak_flash") {
    const flashBoost = kind === "light_leak_flash" ? Math.sin(p * Math.PI) * 0.06 : 0;
    const inScale = 1.0 + flashBoost;
    return {
      transition: kind,
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(p * (kind === "light_leak_flash" ? 1.15 : 1.0), 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.9, 0, 1).toFixed(6)),
      incomingTransform: flashBoost > 1e-4 ? `scale(${inScale.toFixed(4)})` : "none",
      outgoingTransform: "none",
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "smash_cut" || kind === "zoom_punch_beat") {
    const impact = Math.sin(clamp(p * 1.4, 0, 1) * Math.PI);
    const inScale = kind === "zoom_punch_beat" ? 1.18 - 0.18 * p : 1.0 + impact * 0.08;
    const shakeX = kind === "smash_cut" ? Math.sin(p * 18) * (1 - p) * 1.4 : 0;
    return {
      transition: kind,
      progress: Number(p.toFixed(6)),
      incomingAlpha: 1,
      outgoingAlpha: p < 0.12 ? 1 : 0,
      incomingTransform: `translate3d(${shakeX.toFixed(3)}%, 0, 0) scale(${inScale.toFixed(4)})`,
      outgoingTransform: "none",
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: Number(shakeX.toFixed(4)),
      outgoingSlideXPct: 0,
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: 1,
      wipeRevealRatio: 1,
      settled: false,
    };
  }

  if (kind === "freeze_scratch") {
    const tilt = (1 - p) * -4.2;
    const inScale = 1.14 - 0.14 * p;
    return {
      transition: "freeze_scratch",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.45 + p * 0.55, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.75, 0, 1).toFixed(6)),
      incomingTransform: `scale(${inScale.toFixed(4)}) rotate(${tilt.toFixed(3)}deg)`,
      outgoingTransform: `scale(${(1 + p * 0.08).toFixed(4)}) rotate(${(p * 3.0).toFixed(3)}deg)`,
      incomingClipPath: "none",
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: Number((1 + p * 0.08).toFixed(5)),
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "gutter_zoom") {
    const inset = (1 - p) * 32;
    const inScale = 0.78 + 0.22 * p;
    const outScale = 1.0 + p * 0.24;
    return {
      transition: "gutter_zoom",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.3 + p * 0.7, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.85, 0, 1).toFixed(6)),
      incomingTransform: `scale(${inScale.toFixed(4)})`,
      outgoingTransform: `scale(${outScale.toFixed(4)})`,
      incomingClipPath: `inset(${inset.toFixed(2)}% ${inset.toFixed(2)}% round ${((1 - p) * 28).toFixed(1)}px)`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: Number(inScale.toFixed(5)),
      outgoingScale: Number(outScale.toFixed(5)),
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "occluder_wipe") {
    // Invisible foreground occluder sweep right-to-left
    const leftEdge = (1 - p) * 100;
    return {
      transition: "occluder_wipe",
      progress: Number(p.toFixed(6)),
      incomingAlpha: 1,
      outgoingAlpha: 1,
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: `inset(0 0 0 ${leftEdge.toFixed(3)}%)`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "paper_rip_wipe") {
    // 16-vertex deterministic jagged torn-paper polygon reveal right-to-left (reaches 0% cleanly at p=1)
    const baseEdge = (1 - p) * 108;
    const pts = [];
    for (let k = 0; k <= 12; k += 1) {
      const yPct = (k / 12) * 100;
      const jag = ((k % 2 === 0 ? 1 : -1) * 3.8 + Math.sin(k * 2.1) * 2.2) * (1 - p);
      const xPct = clamp(baseEdge + jag, 0, 100);
      pts.push(`${xPct.toFixed(2)}% ${yPct.toFixed(2)}%`);
    }
    pts.push("100% 100%", "100% 0%");
    return {
      transition: "paper_rip_wipe",
      progress: Number(p.toFixed(6)),
      incomingAlpha: 1,
      outgoingAlpha: Number(clamp(1 - p * 0.15, 0, 1).toFixed(6)),
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: `polygon(${pts.join(", ")})`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  if (kind === "venetian_wipe") {
    // Horizontal slat-inspired crisp progressive wipe (0 CPU blur)
    const insetV = (1 - p) * 50;
    return {
      transition: "venetian_wipe",
      progress: Number(p.toFixed(6)),
      incomingAlpha: Number(clamp(0.4 + p * 0.6, 0, 1).toFixed(6)),
      outgoingAlpha: Number(clamp(1 - p * 0.5, 0, 1).toFixed(6)),
      incomingTransform: "none",
      outgoingTransform: "none",
      incomingClipPath: `inset(${insetV.toFixed(2)}% 0 ${insetV.toFixed(2)}% 0)`,
      outgoingClipPath: "none",
      incomingSlideXPct: 0,
      outgoingSlideXPct: 0,
      incomingScale: 1,
      outgoingScale: 1,
      wipeRevealRatio: Number(p.toFixed(6)),
      settled: false,
    };
  }

  // Default: "crossfade"
  return {
    transition: "crossfade",
    progress: Number(p.toFixed(6)),
    incomingAlpha: Number(p.toFixed(6)),
    outgoingAlpha: Number((1 - p).toFixed(6)),
    incomingTransform: "none",
    outgoingTransform: "none",
    incomingClipPath: "none",
    outgoingClipPath: "none",
    incomingSlideXPct: 0,
    outgoingSlideXPct: 0,
    incomingScale: 1,
    outgoingScale: 1,
    wipeRevealRatio: 1,
    settled: false,
  };
}
