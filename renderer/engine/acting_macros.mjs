/**
 * Load-Time Composable Acting Macros Engine (`acting_macros.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4.1 §9.3 + v4.3 + v9 Phase 3 C3b:
 *   - 16 declarative, data-driven multi-channel acting macros expanded at load/compile time
 *     from a single frozen `MACRO_BLUEPRINTS` source of truth
 *   - Supports all hierarchical trigger anchors via `resolveKeyframeTimeline`
 *     (`t_ms`, `at`, `on_word`, `word_idx`, `after_id`, `after_prev_ms`, `offset_ms`)
 *   - Overlap tail clipping: later macros clip superseded tail keyframes of earlier macros
 *     on every channel the later macro touches
 *   - Emits merged `gazeWindows: [{ startMs, endMs }]` so macro gaze releases cleanly outside
 *     active macro windows
 *   - Hybrid WeakMap + bounded structural LRU cache (`<= 128` entries) for `~0 ms/f` repeat
 *     evaluation even on shallow/deep cloned actor configs (100% Seek Parity)
 *   - Every emitted `sfx_id` is strictly aligned with `config/sfx_manifest.json`
 */

import { resolveKeyframeTimeline } from "./keyframes.mjs";
import { finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

const MAX_TIME_MS = 3_600_000;
const MAX_SIG_CACHE_ENTRIES = 128;

export const MAX_ACTING_MACROS_PER_ACTOR = 12;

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

const CHANNEL_PRIMARY_FIELD = Object.freeze({
  upper_pose: "upper_pose",
  lower_stance: "lower_stance",
  face: "emotion",
  l_hand: "l_hand",
  r_hand: "r_hand",
  aura: "aura",
  vfx: "vfx",
  prop: "prop",
  photo_overlay: "photo_overlay",
});

/**
 * Helper to freeze nested arrays/objects of a macro blueprint once at module load.
 *
 * @template T
 * @param {T} obj
 * @returns {T}
 */
function deepFreeze(obj) {
  if (!obj || typeof obj !== "object") {
    return obj;
  }
  const keys = Object.keys(obj);
  for (let i = 0; i < keys.length; i += 1) {
    deepFreeze(obj[keys[i]]);
  }
  return Object.freeze(obj);
}

/**
 * Single source of truth for all 16 composable acting macros.
 * Each entry defines relative-offset (`dt` in ms) keyframes, tactile impacts, and
 * `config/sfx_manifest.json`-verified foley markers.
 */
export const MACRO_BLUEPRINTS = deepFreeze({
  // --- Original 5 (100% backwards-compatible) ---
  double_take: {
    id: "double_take",
    durationMs: 520,
    description: "Quick anticipation turn, snap-back shock with micro hit-stop, and skeptical settle.",
    tracks: {
      gaze: [
        { dt: 0, value: 0.55, hold: true },
        { dt: 140, value: -0.45, ease: "ease_in_out" },
        { dt: 420, value: 0, hold: true },
      ],
      face: [
        { dt: 0, value: "surprised", hold: true },
        { dt: 140, value: "panicked_wide", hold: true },
        { dt: 420, value: "skeptical_one_brow", hold: true },
      ],
      upper_pose: [
        { dt: 140, value: "hands_on_head", transition_ms: 90, ease: "ease_out" },
        { dt: 420, value: "explain_open", transition_ms: 140, ease: "ease_in_out" },
      ],
      vfx: [
        { dt: 140, value: "shock_burst", hold: true },
        { dt: 420, value: "", hold: true },
      ],
    },
    tactileImpacts: [
      { dt: 140, kind: "hit_stop", hold_ms: 55, intensity: 0.75, y: 0.52 },
    ],
    foleyMarkers: [
      { dt: 0, sfx_id: "whoosh_whip", gain_db: -5.5 },
      { dt: 140, sfx_id: "comic_boing", gain_db: -5.5 },
    ],
  },

  desk_slam_reveal: {
    id: "desk_slam_reveal",
    durationMs: 600,
    description: "Anticipation wind-up into high-impact desk slam with shockwave and confident reveal.",
    tracks: {
      upper_pose: [
        { dt: -110, value: "point_up_eureka", transition_ms: 85, ease: "ease_in" },
        { dt: 0, value: "stamp_slam", transition_ms: 60, ease: "ease_out" },
        { dt: 480, value: "explain_open", transition_ms: 160, ease: "ease_in_out" },
      ],
      r_hand: [
        { dt: 0, value: "fist_grip", hold: true },
        { dt: 480, value: "open_palm", hold: true },
      ],
      face: [
        { dt: -110, value: "determined_squint", hold: true },
        { dt: 0, value: "angry", hold: true },
        { dt: 480, value: "confident", hold: true },
      ],
      aura: [
        { dt: 0, value: "eureka_gold", hold: true },
      ],
    },
    tactileImpacts: [
      { dt: 0, kind: "hit_stop", hold_ms: 75, intensity: 0.92, y: 0.62 },
      { dt: 0, kind: "shockwave_ring", duration_ms: 360, intensity: 0.9, y: 0.62, color: "#facc15" },
    ],
    foleyMarkers: [
      { dt: 0, sfx_id: "slam_desk", gain_db: -4.5 },
      { dt: 0, sfx_id: "impact_boom", gain_db: -5.5 },
    ],
  },

  mic_drop: {
    id: "mic_drop",
    durationMs: 670,
    description: "Smug pre-drop pause, dramatic mic release with noir spotlight halo, and arms-crossed hold.",
    tracks: {
      upper_pose: [
        { dt: -120, value: "explain_point", transition_ms: 90, ease: "ease_in" },
        { dt: 0, value: "mic_drop", transition_ms: 70, ease: "ease_out" },
        { dt: 550, value: "arms_crossed", transition_ms: 160, ease: "ease_in_out" },
      ],
      r_hand: [
        { dt: 0, value: "open_palm", hold: true },
        { dt: 550, value: "relaxed_mitten", hold: true },
      ],
      face: [
        { dt: -120, value: "smug_side_eye", hold: true },
        { dt: 550, value: "smug_side_eye", hold: true },
      ],
      aura: [
        { dt: 0, value: "spotlight_halo_noir", hold: true },
      ],
    },
    tactileImpacts: [
      { dt: 0, kind: "hit_stop", hold_ms: 60, intensity: 0.85, y: 0.58 },
      { dt: 0, kind: "shockwave_ring", duration_ms: 400, intensity: 0.82, y: 0.58, color: "#f8fafc" },
    ],
    foleyMarkers: [
      { dt: 0, sfx_id: "impact_sub_drop", gain_db: -4.0 },
      { dt: 0, sfx_id: "whoosh_fast", gain_db: -6.0 },
    ],
  },

  eureka_jump: {
    id: "eureka_jump",
    durationMs: 590,
    description: "Crouch anticipation into midair lightbulb apex and wide-stance cheer landing.",
    tracks: {
      lower_stance: [
        { dt: -130, value: "crouch_hide", transition_ms: 95, ease: "ease_in" },
        { dt: 0, value: "jump_midair", transition_ms: 85, ease: "ease_out" },
        { dt: 460, value: "stand_wide_power", transition_ms: 120, ease: "ease_out" },
      ],
      upper_pose: [
        { dt: -130, value: "thinking_chin", transition_ms: 95, ease: "ease_in" },
        { dt: 0, value: "point_up_eureka", transition_ms: 80, ease: "ease_out" },
        { dt: 460, value: "cheer_arms_up", transition_ms: 130, ease: "ease_out" },
      ],
      r_hand: [
        { dt: 0, value: "point_up", hold: true },
        { dt: 460, value: "fist_pump", hold: true },
      ],
      face: [
        { dt: -130, value: "surprised", hold: true },
        { dt: 0, value: "excited", hold: true },
        { dt: 460, value: "happy", hold: true },
      ],
      aura: [
        { dt: 0, value: "eureka_gold", hold: true },
      ],
      vfx: [
        { dt: 0, value: "lightbulb", hold: true },
        { dt: 460, value: "", hold: true },
      ],
    },
    tactileImpacts: [
      { dt: 0, kind: "shockwave_ring", duration_ms: 380, intensity: 0.85, y: 0.45, color: "#facc15" },
    ],
    foleyMarkers: [
      { dt: 0, sfx_id: "whoosh_fast", gain_db: -6.0 },
      { dt: 0, sfx_id: "eureka_sparkle", gain_db: -6.5 },
    ],
  },

  nervous_glance: {
    id: "nervous_glance",
    durationMs: 560,
    description: "Comedic right-left nervous eye darts with sweat drop settling into awkward shrug.",
    tracks: {
      gaze: [
        { dt: 0, value: 0.58, hold: true },
        { dt: 220, value: -0.58, hold: true },
        { dt: 460, value: 0, hold: true },
      ],
      face: [
        { dt: 0, value: "awkward_sweat_smile", hold: true },
        { dt: 220, value: "panicked_wide", hold: true },
        { dt: 460, value: "awkward_sweat_smile", hold: true },
      ],
      r_hand: [
        { dt: 0, value: "chin_think", hold: true },
        { dt: 460, value: "palm_out_shrug", hold: true },
      ],
      upper_pose: [
        { dt: 460, value: "shrug", transition_ms: 140, ease: "ease_out" },
      ],
      vfx: [
        { dt: 0, value: "sweat", hold: true },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "pop_soft", gain_db: -7.0 },
      { dt: 220, sfx_id: "whoosh_fast", gain_db: -8.5 },
    ],
  },

  // --- New 11 Composable Acting Macros (Total: 16) ---
  pointing_reveal: {
    id: "pointing_reveal",
    durationMs: 540,
    description: "Forward lean with gaze cue toward target into crisp index-finger reveal and upbeat chime.",
    tracks: {
      gaze: [
        { dt: -90, value: 0.48, x: 0.48, y: -0.06, hold: true },
        { dt: 0, value: 0.54, x: 0.54, y: -0.08, ease: "ease_out" },
        { dt: 450, value: 0, x: 0, y: 0, ease: "ease_in_out" },
      ],
      upper_pose: [
        { dt: -90, value: "desk_lean", transition_ms: 80, ease: "ease_in" },
        { dt: 0, value: "explain_point", transition_ms: 90, ease: "ease_out" },
        { dt: 450, value: "explain_open", transition_ms: 140, ease: "ease_in_out" },
      ],
      r_hand: [
        { dt: 0, value: "point_index", hold: true },
        { dt: 450, value: "open_palm", hold: true },
      ],
      face: [
        { dt: -90, value: "determined_squint", hold: true },
        { dt: 0, value: "excited", hold: true },
        { dt: 450, value: "happy", hold: true },
      ],
      aura: [
        { dt: 0, value: "speaker_focus", hold: true },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "whoosh_fast", gain_db: -6.5 },
      { dt: 90, sfx_id: "chart_up_chime", gain_db: -6.5 },
    ],
  },

  whiteboard_explain: {
    id: "whiteboard_explain",
    durationMs: 680,
    description: "Focused marker sketch on board turning back into open happy explanation.",
    tracks: {
      upper_pose: [
        { dt: 0, value: "write_board", transition_ms: 110, ease: "ease_out" },
        { dt: 440, value: "explain_open", transition_ms: 150, ease: "ease_in_out" },
      ],
      r_hand: [
        { dt: 0, value: "writing_pen", hold: true },
        { dt: 440, value: "open_palm", hold: true },
      ],
      face: [
        { dt: 0, value: "focused", hold: true },
        { dt: 440, value: "happy", hold: true },
      ],
      gaze: [
        { dt: 0, value: 0.36, x: 0.36, y: -0.14, ease: "ease_out" },
        { dt: 440, value: 0, x: 0, y: 0, ease: "ease_in_out" },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "marker_draw", gain_db: -8.0 },
      { dt: 440, sfx_id: "pop_soft", gain_db: -7.0 },
    ],
  },

  confident_stance: {
    id: "confident_stance",
    durationMs: 520,
    description: "Wide power stance with crossed arms, speaker focus aura, and subtle sub-bass authority drop.",
    tracks: {
      lower_stance: [
        { dt: 0, value: "stand_wide_power", transition_ms: 120, ease: "ease_out" },
      ],
      upper_pose: [
        { dt: -80, value: "explain_open", transition_ms: 75, ease: "ease_in" },
        { dt: 0, value: "arms_crossed", transition_ms: 110, ease: "ease_out" },
      ],
      r_hand: [
        { dt: 0, value: "relaxed_mitten", hold: true },
      ],
      face: [
        { dt: 0, value: "smug_side_eye", hold: true },
      ],
      aura: [
        { dt: 0, value: "speaker_focus", hold: true },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "impact_sub_drop", gain_db: -5.5 },
    ],
  },

  dramatic_turn: {
    id: "dramatic_turn",
    durationMs: 640,
    description: "Low crouch anticipation snapping into dramatic noir spotlight reveal with speedlines.",
    tracks: {
      lower_stance: [
        { dt: -120, value: "crouch_hide", transition_ms: 90, ease: "ease_in" },
        { dt: 0, value: "stand_wide_power", transition_ms: 110, ease: "ease_out" },
      ],
      upper_pose: [
        { dt: -120, value: "shield_block", transition_ms: 90, ease: "ease_in" },
        { dt: 0, value: "spotlight_reveal", transition_ms: 100, ease: "ease_out" },
      ],
      r_hand: [
        { dt: 0, value: "open_palm", hold: true },
      ],
      face: [
        { dt: -120, value: "determined_squint", hold: true },
        { dt: 0, value: "confident", hold: true },
      ],
      aura: [
        { dt: 0, value: "spotlight_halo_noir", hold: true },
      ],
      vfx: [
        { dt: 0, value: "speedlines", hold: true },
        { dt: 480, value: "", hold: true },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "whoosh_whip", gain_db: -5.5 },
    ],
  },

  shock_recoil: {
    id: "shock_recoil",
    durationMs: 620,
    description: "High-impact stagger recoil with hands on head, smoke puffs, hit-stop, and shockwave boom.",
    tracks: {
      lower_stance: [
        { dt: 0, value: "stumble_trip", transition_ms: 75, ease: "ease_out" },
        { dt: 460, value: "stand_confident", transition_ms: 160, ease: "ease_in_out" },
      ],
      upper_pose: [
        { dt: 0, value: "hands_on_head", transition_ms: 70, ease: "ease_out" },
        { dt: 460, value: "shrug", transition_ms: 160, ease: "ease_in_out" },
      ],
      face: [
        { dt: 0, value: "surprised", hold: true },
        { dt: 140, value: "panicked_wide", hold: true },
        { dt: 460, value: "skeptical_one_brow", hold: true },
      ],
      vfx: [
        { dt: 0, value: "smoke_puffs", hold: true },
        { dt: 460, value: "", hold: true },
      ],
    },
    tactileImpacts: [
      { dt: 0, kind: "hit_stop", hold_ms: 65, intensity: 0.88, y: 0.54 },
      { dt: 0, kind: "shockwave_ring", duration_ms: 340, intensity: 0.85, y: 0.54, color: "#ef4444" },
    ],
    foleyMarkers: [
      { dt: 0, sfx_id: "impact_boom", gain_db: -4.5 },
    ],
  },

  slow_realization: {
    id: "slow_realization",
    durationMs: 720,
    description: "Focused chin-rub contemplation blossoming into golden eureka finger raise and sparkle.",
    tracks: {
      upper_pose: [
        { dt: 0, value: "thinking_chin", transition_ms: 140, ease: "ease_in_out" },
        { dt: 420, value: "point_up_eureka", transition_ms: 130, ease: "ease_out" },
      ],
      r_hand: [
        { dt: 0, value: "chin_think", hold: true },
        { dt: 420, value: "point_up", hold: true },
      ],
      face: [
        { dt: 0, value: "focused", hold: true },
        { dt: 420, value: "excited", hold: true },
      ],
      aura: [
        { dt: 420, value: "eureka_gold", hold: true },
      ],
      vfx: [
        { dt: 420, value: "lightbulb", hold: true },
        { dt: 720, value: "", hold: true },
      ],
      gaze: [
        { dt: 0, value: -0.22, x: -0.22, y: -0.2, ease: "ease_in_out" },
        { dt: 420, value: 0, x: 0, y: 0, ease: "ease_out" },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 420, sfx_id: "eureka_sparkle", gain_db: -6.5 },
    ],
  },

  facepalm_sigh: {
    id: "facepalm_sigh",
    durationMs: 580,
    description: "Exasperated downward facepalm settling into skeptical shrug with soft comedic pop.",
    tracks: {
      upper_pose: [
        { dt: 0, value: "facepalm", transition_ms: 130, ease: "ease_out" },
        { dt: 460, value: "shrug", transition_ms: 150, ease: "ease_in_out" },
      ],
      r_hand: [
        { dt: 0, value: "open_palm", hold: true },
        { dt: 460, value: "palm_out_shrug", hold: true },
      ],
      face: [
        { dt: 0, value: "sad", hold: true },
        { dt: 340, value: "skeptical", hold: true },
      ],
      gaze: [
        { dt: 0, value: 0, x: 0, y: 0.24, ease: "ease_out" },
        { dt: 460, value: 0, x: 0, y: 0, ease: "ease_in_out" },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "pop_soft", gain_db: -7.0 },
    ],
  },

  whisper_conspiracy: {
    id: "whisper_conspiracy",
    durationMs: 760,
    description: "Cupped-hand conspiratorial lean with furtive sidelong gaze, stealth aura, and tension riser.",
    tracks: {
      upper_pose: [
        { dt: 0, value: "whisper_cup", transition_ms: 120, ease: "ease_out" },
        { dt: 620, value: "explain_open", transition_ms: 150, ease: "ease_in_out" },
      ],
      r_hand: [
        { dt: 0, value: "open_palm", hold: true },
      ],
      face: [
        { dt: 0, value: "whisper_pursed", hold: true },
        { dt: 420, value: "smug_side_eye", hold: true },
      ],
      gaze: [
        { dt: 0, value: -0.48, x: -0.48, y: 0.04, ease: "ease_out" },
        { dt: 360, value: 0.46, x: 0.46, y: 0.04, ease: "ease_in_out" },
        { dt: 640, value: 0, x: 0, y: 0, ease: "ease_in_out" },
      ],
      aura: [
        { dt: 0, value: "shadow_stealth", hold: true },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "riser_tension", gain_db: -7.5 },
    ],
  },

  triumph_celebrate: {
    id: "triumph_celebrate",
    durationMs: 680,
    description: "Explosive victory jump with arms raised, golden aura, confetti burst, and tactile shockwave.",
    tracks: {
      lower_stance: [
        { dt: -100, value: "crouch_hide", transition_ms: 85, ease: "ease_in" },
        { dt: 0, value: "jump_midair", transition_ms: 80, ease: "ease_out" },
        { dt: 420, value: "stand_wide_power", transition_ms: 120, ease: "ease_out" },
      ],
      upper_pose: [
        { dt: 0, value: "cheer_arms_up", transition_ms: 90, ease: "ease_out" },
      ],
      l_hand: [
        { dt: 0, value: "fist_pump", hold: true },
        { dt: 420, value: "wave_spread", hold: true },
      ],
      r_hand: [
        { dt: 0, value: "fist_pump", hold: true },
        { dt: 420, value: "wave_spread", hold: true },
      ],
      face: [
        { dt: 0, value: "excited", hold: true },
        { dt: 420, value: "happy", hold: true },
      ],
      aura: [
        { dt: 0, value: "eureka_gold", hold: true },
      ],
      vfx: [
        { dt: 0, value: "confetti", hold: true },
        { dt: 580, value: "", hold: true },
      ],
    },
    tactileImpacts: [
      { dt: 0, kind: "shockwave_ring", duration_ms: 420, intensity: 0.88, y: 0.46, color: "#facc15" },
    ],
    foleyMarkers: [
      { dt: 0, sfx_id: "eureka_sparkle", gain_db: -6.0 },
      { dt: 0, sfx_id: "whoosh_fast", gain_db: -7.0 },
    ],
  },

  sprint_entrance: {
    id: "sprint_entrance",
    durationMs: 620,
    description: "High-energy sprint dash kicking up dust motes and crisp footsteps into confident arrival.",
    tracks: {
      lower_stance: [
        { dt: 0, value: "run", transition_ms: 80, ease: "ease_out" },
        { dt: 440, value: "stand_confident", transition_ms: 140, ease: "ease_out" },
      ],
      upper_pose: [
        { dt: 0, value: "desk_lean", transition_ms: 90, ease: "ease_out" },
        { dt: 440, value: "explain_open", transition_ms: 130, ease: "ease_out" },
      ],
      face: [
        { dt: 0, value: "determined_squint", hold: true },
        { dt: 440, value: "happy", hold: true },
      ],
      vfx: [
        { dt: 0, value: "dust_motes", hold: true },
        { dt: 480, value: "", hold: true },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 0, sfx_id: "whoosh_fast", gain_db: -6.0 },
      { dt: 100, sfx_id: "footstep_run", gain_db: -6.5 },
      { dt: 280, sfx_id: "footstep_run", gain_db: -6.5 },
    ],
  },

  thinking_pace: {
    id: "thinking_pace",
    durationMs: 840,
    description: "Reflective paced walk with chin-think pose, left-right gaze scan, and wood footsteps.",
    tracks: {
      lower_stance: [
        { dt: 0, value: "walk", transition_ms: 110, ease: "ease_out" },
        { dt: 720, value: "stand_confident", transition_ms: 140, ease: "ease_out" },
      ],
      upper_pose: [
        { dt: 0, value: "thinking_chin", transition_ms: 120, ease: "ease_out" },
      ],
      r_hand: [
        { dt: 0, value: "chin_think", hold: true },
      ],
      face: [
        { dt: 0, value: "focused", hold: true },
      ],
      gaze: [
        { dt: 0, value: -0.42, x: -0.42, y: -0.08, ease: "ease_in_out" },
        { dt: 360, value: 0.42, x: 0.42, y: -0.08, ease: "ease_in_out" },
        { dt: 720, value: 0, x: 0, y: 0, ease: "ease_in_out" },
      ],
    },
    tactileImpacts: [],
    foleyMarkers: [
      { dt: 120, sfx_id: "footstep_wood", gain_db: -8.0 },
      { dt: 460, sfx_id: "footstep_wood", gain_db: -8.0 },
    ],
  },
});

export const SUPPORTED_ACTING_MACROS = Object.freeze(Object.keys(MACRO_BLUEPRINTS));

/**
 * Derive frozen public macro metadata directly from `MACRO_BLUEPRINTS` (zero drift).
 */
export const ACTING_MACRO_SPECS = Object.freeze(
  Object.fromEntries(
    SUPPORTED_ACTING_MACROS.map((macroId) => {
      const bp = MACRO_BLUEPRINTS[macroId];
      const channels = Object.freeze(
        Object.keys(bp.tracks).filter((ch) => Array.isArray(bp.tracks[ch]) && bp.tracks[ch].length > 0),
      );
      const uniqueSfx = [];
      for (let i = 0; i < bp.foleyMarkers.length; i += 1) {
        const sid = bp.foleyMarkers[i].sfx_id;
        if (!uniqueSfx.includes(sid)) {
          uniqueSfx.push(sid);
        }
      }
      return [
        macroId,
        Object.freeze({
          id: bp.id,
          durationMs: bp.durationMs,
          channels,
          sfxIds: Object.freeze(uniqueSfx),
          hasTactileImpact: bp.tactileImpacts.length > 0,
          description: bp.description,
        }),
      ];
    }),
  ),
);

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
  gazeWindows: Object.freeze([]),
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
    return Object.hasOwn(MACRO_BLUEPRINTS, candidate) ? candidate : null;
  }
  if (!macroCfg || typeof macroCfg !== "object") {
    return null;
  }
  const cfg = safePlainObject(macroCfg);
  const candidates = [cfg.macro, cfg.macro_id, cfg.name, cfg.type, cfg.id];
  for (let i = 0; i < candidates.length; i += 1) {
    const candidate = safeString(candidates[i], "").toLowerCase();
    if (candidate && Object.hasOwn(MACRO_BLUEPRINTS, candidate)) {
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
 * Merge overlapping or adjacent `[startMs, endMs]` gaze windows into sorted frozen intervals.
 *
 * @param {Array<{ startMs: number, endMs: number }>} rawWindows
 * @returns {readonly { startMs: number, endMs: number }[]}
 */
function mergeGazeWindows(rawWindows) {
  if (!rawWindows || rawWindows.length === 0) {
    return Object.freeze([]);
  }
  const sorted = [...rawWindows].sort((a, b) => a.startMs - b.startMs || a.endMs - b.endMs);
  const merged = [];
  let curStart = sorted[0].startMs;
  let curEnd = sorted[0].endMs;
  for (let i = 1; i < sorted.length; i += 1) {
    const next = sorted[i];
    if (next.startMs <= curEnd) {
      if (next.endMs > curEnd) {
        curEnd = next.endMs;
      }
    } else {
      merged.push(Object.freeze({ startMs: curStart, endMs: curEnd }));
      curStart = next.startMs;
      curEnd = next.endMs;
    }
  }
  merged.push(Object.freeze({ startMs: curStart, endMs: curEnd }));
  return Object.freeze(merged);
}

/**
 * Expand a single blueprint entry on `channelId` into a concrete keyframe at `startMs`.
 *
 * @param {string} channelId
 * @param {Record<string, unknown>} item
 * @param {number} startMs
 * @param {string} macroId
 */
function instantiateChannelEntry(channelId, item, startMs, macroId) {
  const kf = {
    t_ms: clampMacroTime(startMs, Number(item.dt ?? 0)),
    _macroSource: macroId,
  };
  const primaryField = CHANNEL_PRIMARY_FIELD[channelId];
  if (primaryField) {
    kf[primaryField] = item.value;
    kf.value = item.value;
  } else {
    kf.value = item.value;
    if (item.x !== undefined) kf.x = item.x;
    if (item.y !== undefined) kf.y = item.y;
    if (item.scale !== undefined) kf.scale = item.scale;
  }
  if (item.hold === true) {
    kf.hold = true;
  }
  if (item.transition_ms !== undefined) {
    kf.transition_ms = item.transition_ms;
  }
  if (item.ease !== undefined) {
    kf.ease = item.ease;
  }
  return Object.freeze(kf);
}

/**
 * Expand a validated macro identifier at an already-resolved `startMs` timestamp using `MACRO_BLUEPRINTS`.
 *
 * @param {string} macroId
 * @param {string} instanceId
 * @param {number} startMs
 * @param {number} actorX
 */
function expandMacroAt(macroId, instanceId, startMs, actorX) {
  const bp = MACRO_BLUEPRINTS[macroId];
  /** @type {Record<string, readonly Record<string, unknown>[]>} */
  const frozenTracks = {};
  for (let c = 0; c < MACRO_CHANNEL_NAMES.length; c += 1) {
    const channelId = MACRO_CHANNEL_NAMES[c];
    const bpTrack = bp.tracks[channelId];
    if (!Array.isArray(bpTrack) || bpTrack.length === 0) {
      frozenTracks[channelId] = Object.freeze([]);
      continue;
    }
    const expandedList = bpTrack.map((item) =>
      instantiateChannelEntry(channelId, item, startMs, macroId),
    );
    frozenTracks[channelId] = Object.freeze(expandedList);
  }

  const tactileImpacts = bp.tactileImpacts.map((imp) => {
    const out = {
      kind: imp.kind,
      t_ms: Math.round(clampMacroTime(startMs, imp.dt)),
      intensity: imp.intensity,
      x: actorX,
      y: imp.y,
      macro_id: macroId,
    };
    if (imp.hold_ms !== undefined) out.hold_ms = imp.hold_ms;
    if (imp.duration_ms !== undefined) out.duration_ms = imp.duration_ms;
    if (imp.color !== undefined) out.color = imp.color;
    return Object.freeze(out);
  });

  const foleyMarkers = bp.foleyMarkers.map((fm) =>
    Object.freeze({
      t_ms: Math.round(clampMacroTime(startMs, fm.dt)),
      sfx_id: fm.sfx_id,
      gain_db: fm.gain_db,
      macro_id: macroId,
    }),
  );

  const gazeTrack = frozenTracks.gaze;
  const gazeWindows =
    gazeTrack.length > 0
      ? Object.freeze([
          Object.freeze({
            startMs: Number(gazeTrack[0].t_ms),
            endMs: Math.max(
              startMs + bp.durationMs,
              Number(gazeTrack[gazeTrack.length - 1].t_ms),
            ),
          }),
        ])
      : Object.freeze([]);

  return Object.freeze({
    id: instanceId,
    macroId,
    startMs,
    durationMs: bp.durationMs,
    tracks: Object.freeze(frozenTracks),
    tactileImpacts: Object.freeze(tactileImpacts),
    foleyMarkers: Object.freeze(foleyMarkers),
    gazeWindows,
  });
}

/**
 * Compile a single acting macro descriptor into multi-channel keyframe tracks, tactile impacts,
 * gaze windows, and manifest-aligned foley markers. Resolves trigger `startMs` via
 * `resolveKeyframeTimeline` so macros support `t_ms`, `at`, `on_word`, `word_idx`,
 * `after_prev_ms`, and `offset_ms`.
 *
 * @param {unknown} macroCfg
 * @param {{ durationMs?: number, wordTimeline?: unknown, words?: unknown, beatStartMs?: number, actorX?: number, clockMode?: string, local?: boolean }} [ctx]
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
    ...(ctx.clockMode !== undefined ? { clockMode: ctx.clockMode } : {}),
    ...(ctx.local !== undefined ? { local: ctx.local } : {}),
  });
  const startMs = resolved.length > 0 ? resolved[0].t_ms : 0;
  const instanceId = safeString(rawCfg.id, macroId);

  return expandMacroAt(macroId, instanceId, startMs, actorX);
}

/**
 * Hybrid caches for `~0 ms/f` repeat evaluation while preserving 100% Seek Parity:
 * - `_actorMacroCache`: WeakMap keyed by original `actorCfg` object reference
 * - `_macroListCache`: WeakMap keyed by `actorCfg.acting_macros` array reference
 * - `_wordDigestCache`: WeakMap caching FNV-1a structural digest of `wordTimeline`
 * - `_macroSignatureCache`: bounded LRU Map (`<= 128` entries) surviving shallow/deep clones
 */
const _actorMacroCache = new WeakMap();
const _macroListCache = new WeakMap();
const _wordDigestCache = new WeakMap();
const _macroSignatureCache = new Map();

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
 * Fast deterministic FNV-1a structural hash of a word-timeline container (cached by WeakMap).
 *
 * @param {unknown} wordTimeline
 * @returns {string}
 */
function getWordTimelineDigest(wordTimeline) {
  if (!wordTimeline || typeof wordTimeline !== "object") {
    return "0";
  }
  const len = getWordTimelineLength(wordTimeline);
  const cached = _wordDigestCache.get(wordTimeline);
  if (cached && cached.len === len) {
    return cached.digest;
  }
  const words = Array.isArray(wordTimeline)
    ? wordTimeline
    : Array.isArray(/** @type {Record<string, unknown>} */ (wordTimeline).words)
      ? /** @type {unknown[]} */ (/** @type {Record<string, unknown>} */ (wordTimeline).words)
      : [];
  const meta = !Array.isArray(wordTimeline) ? /** @type {Record<string, unknown>} */ (wordTimeline) : null;
  let h = 0x811c9dc5;
  const mixStr = (s) => {
    for (let i = 0; i < s.length; i += 1) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
  };
  if (meta) {
    mixStr(`${String(meta.clockMode ?? meta.clock_mode ?? "")}|${String(meta.local ?? "")}`);
  }
  for (let i = 0; i < words.length; i += 1) {
    const w = words[i];
    if (!w || typeof w !== "object") continue;
    const rec = /** @type {Record<string, unknown>} */ (w);
    mixStr(
      `${String(rec.word ?? rec.text ?? rec.display_word ?? rec.token ?? "")}:${String(rec.start_ms ?? rec.t_ms ?? rec.start ?? "")}:${String(rec.end_ms ?? rec.end ?? "")}|`,
    );
  }
  const digest = `${len}:${h.toString(36)}`;
  _wordDigestCache.set(wordTimeline, { len, digest });
  return digest;
}

const MACRO_ANCHOR_FIELDS = Object.freeze([
  "macro",
  "macro_id",
  "name",
  "type",
  "id",
  "t_ms",
  "time_ms",
  "t",
  "at",
  "progress",
  "on_word",
  "word_idx",
  "word_occurrence",
  "match_occurrence",
  "word_edge",
  "offset_ms",
  "after_id",
  "after_prev_ms",
  "delay_ms",
  "clock_mode",
  "clockMode",
  "local",
  "x",
]);

/**
 * Compute a compact canonical cache key for structural LRU lookup across cloned actor configs.
 *
 * @param {Array<{ macroId: string, anchorObj: Record<string, unknown> }>} descriptors
 * @param {number} durationMs
 * @param {number} beatStartMs
 * @param {number} actorX
 * @param {unknown} wordTimelineRef
 * @param {unknown} clockMode
 * @param {unknown} localFlag
 * @returns {string}
 */
function buildMacroSignatureKey(
  descriptors,
  durationMs,
  beatStartMs,
  actorX,
  wordTimelineRef,
  clockMode,
  localFlag,
) {
  let usesWords = false;
  const parts = [];
  for (let i = 0; i < descriptors.length; i += 1) {
    const { macroId, anchorObj } = descriptors[i];
    if (anchorObj.on_word !== undefined || anchorObj.word_idx !== undefined) {
      usesWords = true;
    }
    const fields = [macroId];
    for (let f = 0; f < MACRO_ANCHOR_FIELDS.length; f += 1) {
      const k = MACRO_ANCHOR_FIELDS[f];
      const v = anchorObj[k];
      if (v !== undefined && v !== null) {
        fields.push(`${k}=${String(v)}`);
      }
    }
    parts.push(fields.join(","));
  }
  const wtSig = usesWords ? getWordTimelineDigest(wordTimelineRef) : "0";
  return `${durationMs}|${beatStartMs}|${actorX}|${String(clockMode ?? "")}|${String(localFlag ?? "")}|${wtSig}|${parts.join(";")}`;
}

/**
 * LRU lookup on `_macroSignatureCache`.
 *
 * @param {string} key
 */
function getSignatureCache(key) {
  if (!_macroSignatureCache.has(key)) {
    return null;
  }
  const val = _macroSignatureCache.get(key);
  _macroSignatureCache.delete(key);
  _macroSignatureCache.set(key, val);
  return val;
}

/**
 * Bounded LRU write (`<= MAX_SIG_CACHE_ENTRIES`) on `_macroSignatureCache`.
 *
 * @param {string} key
 * @param {object} value
 */
function setSignatureCache(key, value) {
  if (_macroSignatureCache.has(key)) {
    _macroSignatureCache.delete(key);
  } else if (_macroSignatureCache.size >= MAX_SIG_CACHE_ENTRIES) {
    const oldestKey = _macroSignatureCache.keys().next().value;
    if (oldestKey !== undefined) {
      _macroSignatureCache.delete(oldestKey);
    }
  }
  _macroSignatureCache.set(key, value);
}

/**
 * Compile and merge all acting macros declared on an actor (`actorCfg.acting_macros` capped at
 * `MAX_ACTING_MACROS_PER_ACTOR = 12`, or single `actorCfg.acting_macro`).
 *
 * Overlapping macros clip earlier macros' tail keyframes (`t_ms >= laterMacroCutoffMs`) on every
 * shared channel so a late settle from Macro A never clobbers active Macro B.
 *
 * Cached via WeakMap + bounded structural LRU Map (`<= 128` entries) for `~0 ms/f` repeat
 * evaluation even when callers pass shallow or deep clones of `actorCfg`.
 *
 * @param {unknown} actorCfg
 * @param {{ durationMs?: number, wordTimeline?: unknown, words?: unknown, beatStartMs?: number, actorX?: number, clockMode?: string, local?: boolean }} [ctx]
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
  const clockMode = ctx.clockMode ?? null;
  const localFlag = ctx.local ?? null;
  const listLen = rawListRef ? rawListRef.length : 0;

  const cachedActor = _actorMacroCache.get(obj);
  if (
    cachedActor &&
    cachedActor.durationMs === durationMs &&
    cachedActor.beatStartMs === beatStartMs &&
    cachedActor.wordTimelineRef === wordTimelineRef &&
    cachedActor.wordTimelineLen === wordTimelineLen &&
    cachedActor.actorX === actorX &&
    cachedActor.clockMode === clockMode &&
    cachedActor.localFlag === localFlag &&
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
      cachedList.clockMode === clockMode &&
      cachedList.localFlag === localFlag &&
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
      clockMode,
      localFlag,
      rawListRef,
      rawSingleRef,
      listLen,
      result: EMPTY_COMPILED_MACROS,
    };
    _actorMacroCache.set(obj, emptyEntry);
    return EMPTY_COMPILED_MACROS;
  }

  // Fast structural LRU lookup so shallow/deep cloned actor configs still hit cache (~0 ms/f)
  const sigKey = buildMacroSignatureKey(
    validDescriptors,
    durationMs,
    beatStartMs,
    actorX,
    wordTimelineRef,
    clockMode,
    localFlag,
  );
  const cachedBySig = getSignatureCache(sigKey);
  if (cachedBySig) {
    const sigCacheRec = {
      durationMs,
      beatStartMs,
      wordTimelineRef,
      wordTimelineLen,
      actorX,
      clockMode,
      localFlag,
      rawListRef,
      rawSingleRef,
      listLen,
      result: cachedBySig,
    };
    _actorMacroCache.set(obj, sigCacheRec);
    if (rawListRef && !rawSingleRef) {
      _macroListCache.set(rawListRef, sigCacheRec);
    }
    return cachedBySig;
  }

  // Resolve all macro trigger anchors together so macros can chain via `after_id` / `after_prev_ms`.
  const resolvedAnchors = resolveKeyframeTimeline(
    validDescriptors.map((d) => d.anchorObj),
    {
      durationMs,
      wordTimeline: wordTimelineRef,
      beatStartMs,
      ...(ctx.clockMode !== undefined ? { clockMode: ctx.clockMode } : {}),
      ...(ctx.local !== undefined ? { local: ctx.local } : {}),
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
  const orderedInstances = [];

  for (let i = 0; i < validDescriptors.length; i += 1) {
    const { macroId, anchorObj } = validDescriptors[i];
    const instanceId = safeString(anchorObj.id, `${macroId}_${i}`);
    const entryX = finiteClamp(anchorObj.x ?? actorX, 0.05, 0.95, actorX);
    const expanded = expandMacroAt(macroId, instanceId, startMsByOrigIndex[i], entryX);
    appliedMacros.push(macroId);
    compiled.push(expanded);
    orderedInstances.push({ origIndex: i, expanded });
  }

  // Chronological order for overlap clipping (ties broken by declaration order so later wins).
  orderedInstances.sort(
    (a, b) => a.expanded.startMs - b.expanded.startMs || a.origIndex - b.origIndex,
  );

  /** @type {Record<string, Array<Record<string, unknown>>>} */
  const mergedTracks = {};
  for (let c = 0; c < MACRO_CHANNEL_NAMES.length; c += 1) {
    mergedTracks[MACRO_CHANNEL_NAMES[c]] = [];
  }
  const tactileImpacts = [];
  const foleyMarkers = [];
  const rawGazeWindows = [];

  for (let i = 0; i < orderedInstances.length; i += 1) {
    const cur = orderedInstances[i].expanded;

    for (let c = 0; c < MACRO_CHANNEL_NAMES.length; c += 1) {
      const channelId = MACRO_CHANNEL_NAMES[c];
      const chEntries = cur.tracks[channelId];
      if (chEntries.length === 0) {
        continue;
      }

      // Compute earliest takeover timestamp among all later macros touching this same channel.
      let cutoffMs = Infinity;
      for (let j = i + 1; j < orderedInstances.length; j += 1) {
        const later = orderedInstances[j].expanded;
        const laterCh = later.tracks[channelId];
        if (laterCh.length > 0) {
          const takeOverMs = Math.min(later.startMs, Number(laterCh[0].t_ms));
          if (takeOverMs < cutoffMs) {
            cutoffMs = takeOverMs;
          }
        }
      }

      for (let k = 0; k < chEntries.length; k += 1) {
        const kf = chEntries[k];
        if (Number(kf.t_ms) < cutoffMs) {
          mergedTracks[channelId].push(kf);
        }
      }
    }

    for (let k = 0; k < cur.tactileImpacts.length; k += 1) {
      tactileImpacts.push(cur.tactileImpacts[k]);
    }
    for (let k = 0; k < cur.foleyMarkers.length; k += 1) {
      foleyMarkers.push(cur.foleyMarkers[k]);
    }
    for (let k = 0; k < cur.gazeWindows.length; k += 1) {
      rawGazeWindows.push(cur.gazeWindows[k]);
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
    gazeWindows: mergeGazeWindows(rawGazeWindows),
  });

  setSignatureCache(sigKey, result);
  const cacheRecord = {
    durationMs,
    beatStartMs,
    wordTimelineRef,
    wordTimelineLen,
    actorX,
    clockMode,
    localFlag,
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
