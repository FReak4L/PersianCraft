/**
 * Load-Time Composable Acting Macros Engine (`acting_macros.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4.1 §9.3 + v4.3:
 *   - 5 pre-choreographed multi-channel acting macros expanded at load/compile time:
 *     `double_take`, `desk_slam_reveal`, `mic_drop`, `eureka_jump`, `nervous_glance`
 *   - Supports all hierarchical trigger anchors via `resolveKeyframeTimeline`
 *     (`t_ms`, `at`, `on_word`, `word_idx`, `after_id`, `after_prev_ms`, `offset_ms`)
 *   - WeakMap-cached per-actor compilation (`~0 ms/f` repeat evaluation, 100% Seek Parity)
 *   - Every emitted `sfx_id` is strictly aligned with `config/sfx_manifest.json`
 */

import { resolveKeyframeTimeline } from "./keyframes.mjs";
import { finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

const MAX_TIME_MS = 3_600_000;

export const MAX_ACTING_MACROS_PER_ACTOR = 8;

export const SUPPORTED_ACTING_MACROS = Object.freeze([
  "double_take",
  "desk_slam_reveal",
  "mic_drop",
  "eureka_jump",
  "nervous_glance",
]);

const MACRO_CHANNEL_NAMES = Object.freeze([
  "upper_pose",
  "lower_stance",
  "face",
  "l_hand",
  "r_hand",
  "aura",
  "vfx",
  "gaze",
  "transform",
  "prop",
  "photo_overlay",
]);

export const ACTING_MACRO_SPECS = Object.freeze({
  double_take: Object.freeze({
    id: "double_take",
    durationMs: 520,
    channels: Object.freeze(["gaze", "face", "upper_pose", "vfx"]),
    sfxIds: Object.freeze(["whoosh_whip", "comic_boing"]),
    hasTactileImpact: true,
    description: "Quick anticipation turn, snap-back shock with micro hit-stop, and skeptical settle.",
  }),
  desk_slam_reveal: Object.freeze({
    id: "desk_slam_reveal",
    durationMs: 600,
    channels: Object.freeze(["upper_pose", "r_hand", "face", "aura"]),
    sfxIds: Object.freeze(["slam_desk", "impact_boom"]),
    hasTactileImpact: true,
    description: "Anticipation wind-up into high-impact desk slam with shockwave and confident reveal.",
  }),
  mic_drop: Object.freeze({
    id: "mic_drop",
    durationMs: 670,
    channels: Object.freeze(["upper_pose", "r_hand", "face", "aura"]),
    sfxIds: Object.freeze(["impact_sub_drop", "whoosh_fast"]),
    hasTactileImpact: true,
    description: "Smug pre-drop pause, dramatic mic release with noir spotlight halo, and arms-crossed hold.",
  }),
  eureka_jump: Object.freeze({
    id: "eureka_jump",
    durationMs: 590,
    channels: Object.freeze(["lower_stance", "upper_pose", "r_hand", "face", "aura", "vfx"]),
    sfxIds: Object.freeze(["whoosh_fast", "eureka_sparkle"]),
    hasTactileImpact: true,
    description: "Crouch anticipation into midair lightbulb apex and wide-stance cheer landing.",
  }),
  nervous_glance: Object.freeze({
    id: "nervous_glance",
    durationMs: 560,
    channels: Object.freeze(["gaze", "face", "r_hand", "upper_pose", "vfx"]),
    sfxIds: Object.freeze(["pop_soft", "whoosh_fast"]),
    hasTactileImpact: false,
    description: "Comedic right-left nervous eye darts with sweat drop settling into awkward shrug.",
  }),
});

/**
 * Create an empty frozen channel tracks container.
 */
function createEmptyTracks() {
  return Object.freeze({
    upper_pose: Object.freeze([]),
    lower_stance: Object.freeze([]),
    face: Object.freeze([]),
    l_hand: Object.freeze([]),
    r_hand: Object.freeze([]),
    aura: Object.freeze([]),
    vfx: Object.freeze([]),
    gaze: Object.freeze([]),
    transform: Object.freeze([]),
    prop: Object.freeze([]),
    photo_overlay: Object.freeze([]),
  });
}

const EMPTY_COMPILED_MACROS = Object.freeze({
  appliedMacros: Object.freeze([]),
  compiled: Object.freeze([]),
  tracks: createEmptyTracks(),
  tactileImpacts: Object.freeze([]),
  foleyMarkers: Object.freeze([]),
});

/**
 * Resolve macro type identifier from a string shorthand or macro descriptor object.
 *
 * @param {unknown} macroCfg
 * @returns {string | null}
 */
function resolveMacroId(macroCfg) {
  if (typeof macroCfg === "string") {
    const candidate = safeString(macroCfg, "").toLowerCase();
    return Object.hasOwn(ACTING_MACRO_SPECS, candidate) ? candidate : null;
  }
  if (!macroCfg || typeof macroCfg !== "object") {
    return null;
  }
  const cfg = safePlainObject(macroCfg);
  const candidates = [cfg.macro, cfg.macro_id, cfg.name, cfg.type, cfg.id];
  for (let i = 0; i < candidates.length; i += 1) {
    const candidate = safeString(candidates[i], "").toLowerCase();
    if (candidate && Object.hasOwn(ACTING_MACRO_SPECS, candidate)) {
      return candidate;
    }
  }
  return null;
}

/**
 * Clamp a relative macro timestamp offset against `startMs` into `[0, MAX_TIME_MS]`.
 *
 * @param {number} startMs
 * @param {number} deltaMs
 * @returns {number}
 */
function clampMacroTime(startMs, deltaMs) {
  return finiteClamp(startMs + deltaMs, 0, MAX_TIME_MS, 0);
}

/**
 * Expand a validated macro identifier at an already-resolved `startMs` timestamp.
 *
 * @param {string} macroId
 * @param {string} instanceId
 * @param {number} startMs
 * @param {number} actorX
 */
function expandMacroAt(macroId, instanceId, startMs, actorX) {
  const t = (deltaMs) => clampMacroTime(startMs, deltaMs);
  const spec = ACTING_MACRO_SPECS[macroId];
  const tracks = {
    upper_pose: [],
    lower_stance: [],
    face: [],
    l_hand: [],
    r_hand: [],
    aura: [],
    vfx: [],
    gaze: [],
    transform: [],
    prop: [],
    photo_overlay: [],
  };
  let tactileImpacts = [];
  let foleyMarkers = [];

  if (macroId === "double_take") {
    tracks.gaze = [
      { t_ms: t(0), value: 0.55, hold: true, _macroSource: macroId },
      { t_ms: t(140), value: -0.45, ease: "ease_in_out", _macroSource: macroId },
      { t_ms: t(420), value: 0, hold: true, _macroSource: macroId },
    ];
    tracks.face = [
      { t_ms: t(0), emotion: "surprised", value: "surprised", hold: true, _macroSource: macroId },
      {
        t_ms: t(140),
        emotion: "panicked_wide",
        value: "panicked_wide",
        hold: true,
        _macroSource: macroId,
      },
      {
        t_ms: t(420),
        emotion: "skeptical_one_brow",
        value: "skeptical_one_brow",
        hold: true,
        _macroSource: macroId,
      },
    ];
    tracks.upper_pose = [
      {
        t_ms: t(140),
        upper_pose: "hands_on_head",
        value: "hands_on_head",
        transition_ms: 90,
        ease: "ease_out",
        _macroSource: macroId,
      },
      {
        t_ms: t(420),
        upper_pose: "explain_open",
        value: "explain_open",
        transition_ms: 140,
        ease: "ease_in_out",
        _macroSource: macroId,
      },
    ];
    tracks.vfx = [
      { t_ms: t(140), vfx: "shock_burst", value: "shock_burst", hold: true, _macroSource: macroId },
      { t_ms: t(420), vfx: "", value: "", hold: true, _macroSource: macroId },
    ];
    tactileImpacts = [
      {
        kind: "hit_stop",
        t_ms: Math.round(t(140)),
        hold_ms: 55,
        intensity: 0.75,
        x: actorX,
        y: 0.52,
        macro_id: macroId,
      },
    ];
    foleyMarkers = [
      { t_ms: Math.round(t(0)), sfx_id: "whoosh_whip", gain_db: -5.5, macro_id: macroId },
      { t_ms: Math.round(t(140)), sfx_id: "comic_boing", gain_db: -5.5, macro_id: macroId },
    ];
  } else if (macroId === "desk_slam_reveal") {
    tracks.upper_pose = [
      {
        t_ms: t(-110),
        upper_pose: "point_up_eureka",
        value: "point_up_eureka",
        transition_ms: 85,
        ease: "ease_in",
        _macroSource: macroId,
      },
      {
        t_ms: t(0),
        upper_pose: "stamp_slam",
        value: "stamp_slam",
        transition_ms: 60,
        ease: "ease_out",
        _macroSource: macroId,
      },
      {
        t_ms: t(480),
        upper_pose: "explain_open",
        value: "explain_open",
        transition_ms: 160,
        ease: "ease_in_out",
        _macroSource: macroId,
      },
    ];
    tracks.r_hand = [
      { t_ms: t(0), r_hand: "fist_grip", value: "fist_grip", hold: true, _macroSource: macroId },
      { t_ms: t(480), r_hand: "open_palm", value: "open_palm", hold: true, _macroSource: macroId },
    ];
    tracks.face = [
      {
        t_ms: t(-110),
        emotion: "determined_squint",
        value: "determined_squint",
        hold: true,
        _macroSource: macroId,
      },
      { t_ms: t(0), emotion: "angry", value: "angry", hold: true, _macroSource: macroId },
      { t_ms: t(480), emotion: "confident", value: "confident", hold: true, _macroSource: macroId },
    ];
    tracks.aura = [
      { t_ms: t(0), aura: "eureka_gold", value: "eureka_gold", hold: true, _macroSource: macroId },
    ];
    tactileImpacts = [
      {
        kind: "hit_stop",
        t_ms: Math.round(t(0)),
        hold_ms: 75,
        intensity: 0.92,
        x: actorX,
        y: 0.62,
        macro_id: macroId,
      },
      {
        kind: "shockwave_ring",
        t_ms: Math.round(t(0)),
        duration_ms: 360,
        intensity: 0.9,
        x: actorX,
        y: 0.62,
        color: "#facc15",
        macro_id: macroId,
      },
    ];
    foleyMarkers = [
      { t_ms: Math.round(t(0)), sfx_id: "slam_desk", gain_db: -4.5, macro_id: macroId },
      { t_ms: Math.round(t(0)), sfx_id: "impact_boom", gain_db: -5.5, macro_id: macroId },
    ];
  } else if (macroId === "mic_drop") {
    tracks.upper_pose = [
      {
        t_ms: t(-120),
        upper_pose: "explain_point",
        value: "explain_point",
        transition_ms: 90,
        ease: "ease_in",
        _macroSource: macroId,
      },
      {
        t_ms: t(0),
        upper_pose: "mic_drop",
        value: "mic_drop",
        transition_ms: 70,
        ease: "ease_out",
        _macroSource: macroId,
      },
      {
        t_ms: t(550),
        upper_pose: "arms_crossed",
        value: "arms_crossed",
        transition_ms: 160,
        ease: "ease_in_out",
        _macroSource: macroId,
      },
    ];
    tracks.r_hand = [
      { t_ms: t(0), r_hand: "open_palm", value: "open_palm", hold: true, _macroSource: macroId },
      {
        t_ms: t(550),
        r_hand: "relaxed_mitten",
        value: "relaxed_mitten",
        hold: true,
        _macroSource: macroId,
      },
    ];
    tracks.face = [
      {
        t_ms: t(-120),
        emotion: "smug_side_eye",
        value: "smug_side_eye",
        hold: true,
        _macroSource: macroId,
      },
      {
        t_ms: t(550),
        emotion: "smug_side_eye",
        value: "smug_side_eye",
        hold: true,
        _macroSource: macroId,
      },
    ];
    tracks.aura = [
      {
        t_ms: t(0),
        aura: "spotlight_halo_noir",
        value: "spotlight_halo_noir",
        hold: true,
        _macroSource: macroId,
      },
    ];
    tactileImpacts = [
      {
        kind: "hit_stop",
        t_ms: Math.round(t(0)),
        hold_ms: 60,
        intensity: 0.85,
        x: actorX,
        y: 0.58,
        macro_id: macroId,
      },
      {
        kind: "shockwave_ring",
        t_ms: Math.round(t(0)),
        duration_ms: 400,
        intensity: 0.82,
        x: actorX,
        y: 0.58,
        color: "#f8fafc",
        macro_id: macroId,
      },
    ];
    foleyMarkers = [
      { t_ms: Math.round(t(0)), sfx_id: "impact_sub_drop", gain_db: -4.0, macro_id: macroId },
      { t_ms: Math.round(t(0)), sfx_id: "whoosh_fast", gain_db: -6.0, macro_id: macroId },
    ];
  } else if (macroId === "eureka_jump") {
    tracks.lower_stance = [
      {
        t_ms: t(-130),
        lower_stance: "crouch_hide",
        value: "crouch_hide",
        transition_ms: 95,
        ease: "ease_in",
        _macroSource: macroId,
      },
      {
        t_ms: t(0),
        lower_stance: "jump_midair",
        value: "jump_midair",
        transition_ms: 85,
        ease: "ease_out",
        _macroSource: macroId,
      },
      {
        t_ms: t(460),
        lower_stance: "stand_wide_power",
        value: "stand_wide_power",
        transition_ms: 120,
        ease: "ease_out",
        _macroSource: macroId,
      },
    ];
    tracks.upper_pose = [
      {
        t_ms: t(-130),
        upper_pose: "thinking_chin",
        value: "thinking_chin",
        transition_ms: 95,
        ease: "ease_in",
        _macroSource: macroId,
      },
      {
        t_ms: t(0),
        upper_pose: "point_up_eureka",
        value: "point_up_eureka",
        transition_ms: 80,
        ease: "ease_out",
        _macroSource: macroId,
      },
      {
        t_ms: t(460),
        upper_pose: "cheer_arms_up",
        value: "cheer_arms_up",
        transition_ms: 130,
        ease: "ease_out",
        _macroSource: macroId,
      },
    ];
    tracks.r_hand = [
      { t_ms: t(0), r_hand: "point_up", value: "point_up", hold: true, _macroSource: macroId },
      { t_ms: t(460), r_hand: "fist_pump", value: "fist_pump", hold: true, _macroSource: macroId },
    ];
    tracks.face = [
      { t_ms: t(-130), emotion: "surprised", value: "surprised", hold: true, _macroSource: macroId },
      { t_ms: t(0), emotion: "excited", value: "excited", hold: true, _macroSource: macroId },
      { t_ms: t(460), emotion: "happy", value: "happy", hold: true, _macroSource: macroId },
    ];
    tracks.aura = [
      { t_ms: t(0), aura: "eureka_gold", value: "eureka_gold", hold: true, _macroSource: macroId },
    ];
    tracks.vfx = [
      { t_ms: t(0), vfx: "lightbulb", value: "lightbulb", hold: true, _macroSource: macroId },
      { t_ms: t(460), vfx: "", value: "", hold: true, _macroSource: macroId },
    ];
    tactileImpacts = [
      {
        kind: "shockwave_ring",
        t_ms: Math.round(t(0)),
        duration_ms: 380,
        intensity: 0.85,
        x: actorX,
        y: 0.45,
        color: "#facc15",
        macro_id: macroId,
      },
    ];
    foleyMarkers = [
      { t_ms: Math.round(t(0)), sfx_id: "whoosh_fast", gain_db: -6.0, macro_id: macroId },
      { t_ms: Math.round(t(0)), sfx_id: "eureka_sparkle", gain_db: -6.5, macro_id: macroId },
    ];
  } else if (macroId === "nervous_glance") {
    tracks.gaze = [
      { t_ms: t(0), value: 0.58, hold: true, _macroSource: macroId },
      { t_ms: t(220), value: -0.58, hold: true, _macroSource: macroId },
      { t_ms: t(460), value: 0, hold: true, _macroSource: macroId },
    ];
    tracks.face = [
      {
        t_ms: t(0),
        emotion: "awkward_sweat_smile",
        value: "awkward_sweat_smile",
        hold: true,
        _macroSource: macroId,
      },
      {
        t_ms: t(220),
        emotion: "panicked_wide",
        value: "panicked_wide",
        hold: true,
        _macroSource: macroId,
      },
      {
        t_ms: t(460),
        emotion: "awkward_sweat_smile",
        value: "awkward_sweat_smile",
        hold: true,
        _macroSource: macroId,
      },
    ];
    tracks.r_hand = [
      { t_ms: t(0), r_hand: "chin_think", value: "chin_think", hold: true, _macroSource: macroId },
      {
        t_ms: t(460),
        r_hand: "palm_out_shrug",
        value: "palm_out_shrug",
        hold: true,
        _macroSource: macroId,
      },
    ];
    tracks.upper_pose = [
      {
        t_ms: t(460),
        upper_pose: "shrug",
        value: "shrug",
        transition_ms: 140,
        ease: "ease_out",
        _macroSource: macroId,
      },
    ];
    tracks.vfx = [
      { t_ms: t(0), vfx: "sweat", value: "sweat", hold: true, _macroSource: macroId },
    ];
    tactileImpacts = [];
    foleyMarkers = [
      { t_ms: Math.round(t(0)), sfx_id: "pop_soft", gain_db: -7.0, macro_id: macroId },
      { t_ms: Math.round(t(220)), sfx_id: "whoosh_fast", gain_db: -8.5, macro_id: macroId },
    ];
  }

  return Object.freeze({
    id: instanceId,
    macroId,
    startMs,
    durationMs: spec.durationMs,
    tracks: Object.freeze({
      upper_pose: Object.freeze(tracks.upper_pose),
      lower_stance: Object.freeze(tracks.lower_stance),
      face: Object.freeze(tracks.face),
      l_hand: Object.freeze(tracks.l_hand),
      r_hand: Object.freeze(tracks.r_hand),
      aura: Object.freeze(tracks.aura),
      vfx: Object.freeze(tracks.vfx),
      gaze: Object.freeze(tracks.gaze),
      transform: Object.freeze(tracks.transform),
      prop: Object.freeze(tracks.prop),
      photo_overlay: Object.freeze(tracks.photo_overlay),
    }),
    tactileImpacts: Object.freeze(tactileImpacts),
    foleyMarkers: Object.freeze(foleyMarkers),
  });
}

/**
 * Compile a single acting macro descriptor into multi-channel keyframe tracks, tactile impacts,
 * and manifest-aligned foley markers. Resolves trigger `startMs` via `resolveKeyframeTimeline`
 * so macros support `t_ms`, `at`, `on_word`, `word_idx`, `after_prev_ms`, and `offset_ms`.
 *
 * @param {unknown} macroCfg
 * @param {{ durationMs?: number, wordTimeline?: unknown, words?: unknown, beatStartMs?: number, actorX?: number }} [ctx]
 */
export function compileActingMacro(macroCfg, ctx = {}) {
  const macroId = resolveMacroId(macroCfg);
  if (!macroId) {
    return null;
  }
  const rawCfg = typeof macroCfg === "string" ? { macro: macroId } : safePlainObject(macroCfg);
  const durationMs = Math.max(1, finiteClamp(ctx.durationMs ?? 3000, 1, MAX_TIME_MS, 3000));
  const beatStartMs = Math.max(0, finiteClamp(ctx.beatStartMs ?? 0, 0, MAX_TIME_MS, 0));
  const wordTimeline = ctx.wordTimeline ?? ctx.words ?? null;
  const actorX = finiteClamp(rawCfg.x ?? ctx.actorX ?? 0.5, 0.05, 0.95, 0.5);

  const resolved = resolveKeyframeTimeline([rawCfg], {
    durationMs,
    wordTimeline,
    beatStartMs,
  });
  const startMs = resolved.length > 0 ? resolved[0].t_ms : 0;
  const instanceId = safeString(rawCfg.id, macroId);

  return expandMacroAt(macroId, instanceId, startMs, actorX);
}

/**
 * WeakMap caches for `~0 ms/f` repeat evaluation while preserving 100% Seek Parity.
 * - `_actorMacroCache`: keyed by original `actorCfg` object reference
 * - `_macroListCache`: keyed by `actorCfg.acting_macros` array reference (handles shallow `{ ...aCfg }` clones)
 */
const _actorMacroCache = new WeakMap();
const _macroListCache = new WeakMap();

/**
 * Resolve word-timeline array length for cache invalidation safety.
 *
 * @param {unknown} wordTimeline
 * @returns {number}
 */
function getWordTimelineLength(wordTimeline) {
  if (Array.isArray(wordTimeline)) {
    return wordTimeline.length;
  }
  if (wordTimeline && typeof wordTimeline === "object") {
    const words = /** @type {Record<string, unknown>} */ (wordTimeline).words;
    return Array.isArray(words) ? words.length : 0;
  }
  return 0;
}

/**
 * Compile and merge all acting macros declared on an actor (`actorCfg.acting_macros` capped at `<= 8`,
 * or single `actorCfg.acting_macro`). Cached in a WeakMap keyed on `actorCfg` + timing context for
 * `~0 ms/f` repeat per-frame evaluation.
 *
 * @param {unknown} actorCfg
 * @param {{ durationMs?: number, wordTimeline?: unknown, words?: unknown, beatStartMs?: number, actorX?: number }} [ctx]
 */
export function compileActorMacros(actorCfg, ctx = {}) {
  if (!actorCfg || typeof actorCfg !== "object") {
    return EMPTY_COMPILED_MACROS;
  }
  const obj = /** @type {Record<string, unknown>} */ (actorCfg);
  const rawListRef = Array.isArray(obj.acting_macros) ? obj.acting_macros : null;
  const rawSingleRef = obj.acting_macro ?? null;
  if ((!rawListRef || rawListRef.length === 0) && !rawSingleRef) {
    return EMPTY_COMPILED_MACROS;
  }

  const durationMs = Math.max(1, finiteClamp(ctx.durationMs ?? 3000, 1, MAX_TIME_MS, 3000));
  const beatStartMs = Math.max(0, finiteClamp(ctx.beatStartMs ?? 0, 0, MAX_TIME_MS, 0));
  const wordTimelineRef = ctx.wordTimeline ?? ctx.words ?? null;
  const wordTimelineLen = getWordTimelineLength(wordTimelineRef);
  const actorX = finiteClamp(obj.x ?? ctx.actorX ?? 0.5, 0.05, 0.95, 0.5);
  const listLen = rawListRef ? rawListRef.length : 0;

  const cachedActor = _actorMacroCache.get(obj);
  if (
    cachedActor &&
    cachedActor.durationMs === durationMs &&
    cachedActor.beatStartMs === beatStartMs &&
    cachedActor.wordTimelineRef === wordTimelineRef &&
    cachedActor.wordTimelineLen === wordTimelineLen &&
    cachedActor.actorX === actorX &&
    cachedActor.rawListRef === rawListRef &&
    cachedActor.rawSingleRef === rawSingleRef &&
    cachedActor.listLen === listLen
  ) {
    return cachedActor.result;
  }

  if (rawListRef && !rawSingleRef) {
    const cachedList = _macroListCache.get(rawListRef);
    if (
      cachedList &&
      cachedList.durationMs === durationMs &&
      cachedList.beatStartMs === beatStartMs &&
      cachedList.wordTimelineRef === wordTimelineRef &&
      cachedList.wordTimelineLen === wordTimelineLen &&
      cachedList.actorX === actorX &&
      cachedList.listLen === listLen
    ) {
      _actorMacroCache.set(obj, { ...cachedList, rawListRef, rawSingleRef });
      return cachedList.result;
    }
  }

  const safeCfg = safePlainObject(obj);
  const rawEntries = Array.isArray(safeCfg.acting_macros)
    ? safeCfg.acting_macros.slice(0, MAX_ACTING_MACROS_PER_ACTOR)
    : safeCfg.acting_macro
      ? [safeCfg.acting_macro]
      : [];

  const validDescriptors = [];
  for (let i = 0; i < rawEntries.length; i += 1) {
    const entry = rawEntries[i];
    const macroId = resolveMacroId(entry);
    if (!macroId) {
      continue;
    }
    const anchorObj = typeof entry === "string" ? { macro: macroId } : safePlainObject(entry);
    validDescriptors.push({ macroId, anchorObj });
  }

  if (validDescriptors.length === 0) {
    const emptyEntry = {
      durationMs,
      beatStartMs,
      wordTimelineRef,
      wordTimelineLen,
      actorX,
      rawListRef,
      rawSingleRef,
      listLen,
      result: EMPTY_COMPILED_MACROS,
    };
    _actorMacroCache.set(obj, emptyEntry);
    return EMPTY_COMPILED_MACROS;
  }

  // Resolve all macro trigger anchors together so macros can chain via `after_id` / `after_prev_ms`.
  const resolvedAnchors = resolveKeyframeTimeline(
    validDescriptors.map((d) => d.anchorObj),
    {
      durationMs,
      wordTimeline: wordTimelineRef,
      beatStartMs,
    },
  );
  /** @type {number[]} */
  const startMsByOrigIndex = Array.from({ length: validDescriptors.length }, () => 0);
  for (let i = 0; i < resolvedAnchors.length; i += 1) {
    const item = resolvedAnchors[i];
    if (item._order >= 0 && item._order < startMsByOrigIndex.length) {
      startMsByOrigIndex[item._order] = item.t_ms;
    }
  }

  const appliedMacros = [];
  const compiled = [];
  /** @type {Record<string, Array<Record<string, unknown>>>} */
  const mergedTracks = {};
  for (let c = 0; c < MACRO_CHANNEL_NAMES.length; c += 1) {
    mergedTracks[MACRO_CHANNEL_NAMES[c]] = [];
  }
  const tactileImpacts = [];
  const foleyMarkers = [];

  for (let i = 0; i < validDescriptors.length; i += 1) {
    const { macroId, anchorObj } = validDescriptors[i];
    const instanceId = safeString(anchorObj.id, `${macroId}_${i}`);
    const entryX = finiteClamp(anchorObj.x ?? actorX, 0.05, 0.95, actorX);
    const expanded = expandMacroAt(macroId, instanceId, startMsByOrigIndex[i], entryX);
    appliedMacros.push(macroId);
    compiled.push(expanded);

    for (let c = 0; c < MACRO_CHANNEL_NAMES.length; c += 1) {
      const channelId = MACRO_CHANNEL_NAMES[c];
      const chEntries = expanded.tracks[channelId];
      for (let k = 0; k < chEntries.length; k += 1) {
        mergedTracks[channelId].push(chEntries[k]);
      }
    }
    for (let k = 0; k < expanded.tactileImpacts.length; k += 1) {
      tactileImpacts.push(expanded.tactileImpacts[k]);
    }
    for (let k = 0; k < expanded.foleyMarkers.length; k += 1) {
      foleyMarkers.push(expanded.foleyMarkers[k]);
    }
  }

  /** @type {Record<string, readonly Record<string, unknown>[]>} */
  const frozenTracks = {};
  for (let c = 0; c < MACRO_CHANNEL_NAMES.length; c += 1) {
    const channelId = MACRO_CHANNEL_NAMES[c];
    const list = mergedTracks[channelId];
    list.sort((a, b) => Number(a.t_ms ?? 0) - Number(b.t_ms ?? 0));
    frozenTracks[channelId] = Object.freeze(list);
  }
  tactileImpacts.sort((a, b) => Number(a.t_ms ?? 0) - Number(b.t_ms ?? 0));
  foleyMarkers.sort((a, b) => Number(a.t_ms ?? 0) - Number(b.t_ms ?? 0));

  const result = Object.freeze({
    appliedMacros: Object.freeze(appliedMacros),
    compiled: Object.freeze(compiled),
    tracks: Object.freeze(frozenTracks),
    tactileImpacts: Object.freeze(tactileImpacts),
    foleyMarkers: Object.freeze(foleyMarkers),
  });

  const cacheRecord = {
    durationMs,
    beatStartMs,
    wordTimelineRef,
    wordTimelineLen,
    actorX,
    rawListRef,
    rawSingleRef,
    listLen,
    result,
  };
  _actorMacroCache.set(obj, cacheRecord);
  if (rawListRef && !rawSingleRef) {
    _macroListCache.set(rawListRef, cacheRecord);
  }
  return result;
}
