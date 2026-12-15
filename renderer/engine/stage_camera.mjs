/**
 * Unified Cinema Stage Camera & Continuity Layer (Pure ESM, 0 deps).
 *
 * Wires `BeatSpec.camera_preset`, style-pack `camera_presets`, and authored
 * `camera_keyframes[]` into a single deterministic virtual camera with support for:
 *   - 15+ named cinema camera presets (including all legacy aliases)
 *   - Multi-keyframe camera trajectories (`x`, `y`, `zoom`, `rotate_deg`, `bg_blur_px`, `vignette`, `spotlight`)
 *   - Same-world continuous camera carryover (`continuity.continuedFromPrev`) with ZERO snap-back
 *   - Pure seek determinism (`f(beat, localTimeMs)` with zero cross-frame mutation)
 */

import { evaluateObjectTrack } from "./keyframes.mjs";
import { finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

const CAMERA_DEFAULTS = Object.freeze({
  x: 0,
  y: 0,
  zoom: 1,
  rotate_deg: 0,
  bg_blur_px: 0,
  focus_z: 0,
  dolly_strength: 0,
  orbit_deg: 0,
  vignette: 0,
  spotlight: 0,
  spotlight_x: 0.5,
  spotlight_y: 0.45,
  spotlight_radius: 0.36,
  shake: 0,
});

const CAMERA_BOUNDS = Object.freeze({
  x: [-0.45, 0.45],
  y: [-0.45, 0.45],
  zoom: [0.65, 2.4],
  rotate_deg: [-15, 15],
  bg_blur_px: [0, 18],
  focus_z: [-400, 160],
  dolly_strength: [-0.6, 0.6],
  orbit_deg: [-180, 180],
  vignette: [0, 0.92],
  spotlight: [0, 0.95],
  spotlight_x: [0.05, 0.95],
  spotlight_y: [0.05, 0.95],
  spotlight_radius: [0.12, 0.85],
  shake: [0, 24],
});

/**
 * Complete 17-entry Cinema Shot Vocabulary (15 core shots + high_angle/birds_eye split)
 * with aspect-adaptive framing ratios and optical parameters.
 */
export const CINEMA_SHOT_SPECS = Object.freeze({
  ews: Object.freeze({ id: "ews", rhoHead: 0.16, zoom: 0.88, y: -0.02, rotateDeg: 0, bgBlurPx: 0, dollyStrength: 0, orbitClamp2D: 12 }),
  ws: Object.freeze({ id: "ws", rhoHead: 0.19, zoom: 0.96, y: 0.0, rotateDeg: 0, bgBlurPx: 0, dollyStrength: 0, orbitClamp2D: 16 }),
  ms: Object.freeze({ id: "ms", rhoHead: 0.23, zoom: 1.08, y: 0.02, rotateDeg: 0, bgBlurPx: 1.5, dollyStrength: 0, orbitClamp2D: 18 }),
  m2s: Object.freeze({ id: "m2s", rhoHead: 0.21, zoom: 1.02, y: 0.01, rotateDeg: 0, bgBlurPx: 1.0, dollyStrength: 0, orbitClamp2D: 15 }),
  mcu: Object.freeze({ id: "mcu", rhoHead: 0.27, zoom: 1.24, y: 0.04, rotateDeg: 0, bgBlurPx: 3.0, dollyStrength: 0, orbitClamp2D: 20 }),
  cu: Object.freeze({ id: "cu", rhoHead: 0.33, zoom: 1.48, y: 0.06, rotateDeg: 0, bgBlurPx: 5.0, dollyStrength: 0, orbitClamp2D: 18 }),
  ecu: Object.freeze({ id: "ecu", rhoHead: 0.42, zoom: 1.85, y: 0.08, rotateDeg: 0, bgBlurPx: 7.5, dollyStrength: 0, orbitClamp2D: 10 }),
  ots: Object.freeze({ id: "ots", rhoHead: 0.17, zoom: 1.18, y: 0.035, rotateDeg: -0.6, bgBlurPx: 3.5, dollyStrength: 0, orbitClamp2D: 18 }),
  dutch: Object.freeze({ id: "dutch", rhoHead: 0.15, zoom: 1.22, y: 0.02, rotateDeg: 8.5, bgBlurPx: 2.0, dollyStrength: 0, orbitClamp2D: 16 }),
  low_angle: Object.freeze({ id: "low_angle", rhoHead: 0.16, zoom: 1.16, y: -0.05, rotateDeg: 0, bgBlurPx: 2.5, dollyStrength: 0, orbitClamp2D: 20 }),
  high_angle: Object.freeze({ id: "high_angle", rhoHead: 0.12, zoom: 1.06, y: 0.05, rotateDeg: 0, bgBlurPx: 2.0, dollyStrength: 0, orbitClamp2D: 20 }),
  birds_eye: Object.freeze({ id: "birds_eye", rhoHead: 0.09, zoom: 0.94, y: 0.06, rotateDeg: 0, bgBlurPx: 1.0, dollyStrength: 0, orbitClamp2D: 22 }),
  isometric: Object.freeze({ id: "isometric", rhoHead: 0.11, zoom: 1.04, y: 0.0, rotateDeg: 0, bgBlurPx: 0, dollyStrength: 0, orbitClamp2D: 22 }),
  pov_first_person: Object.freeze({ id: "pov_first_person", rhoHead: 0.14, zoom: 1.14, y: 0.03, rotateDeg: 0.4, bgBlurPx: 2.0, dollyStrength: 0, orbitClamp2D: 15 }),
  dolly_zoom: Object.freeze({ id: "dolly_zoom", rhoHead: 0.16, zoom: 1.12, y: 0.02, rotateDeg: 0, bgBlurPx: 3.0, dollyStrength: 0.38, orbitClamp2D: 12 }),
  rack_focus: Object.freeze({ id: "rack_focus", rhoHead: 0.15, zoom: 1.1, y: 0.02, rotateDeg: 0, bgBlurPx: 6.0, dollyStrength: 0, orbitClamp2D: 12 }),
  orbital_arc: Object.freeze({ id: "orbital_arc", rhoHead: 0.14, zoom: 1.1, y: 0.01, rotateDeg: 0, bgBlurPx: 2.0, dollyStrength: 0, orbitClamp2D: 22 }),
});

export const SUPPORTED_CINEMA_SHOTS = Object.freeze(Object.keys(CINEMA_SHOT_SPECS));

/**
 * Built-in camera preset curves expressed as normalized keyframe pairs (`at: 0 -> 1`).
 * Coordinates `x` / `y` are normalized viewport fractions (e.g. `0.06` = 6% of width/height).
 */
export const CAMERA_PRESET_KEYFRAMES = Object.freeze({
  static: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "linear" },
    { at: 1, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "linear" },
  ]),
  slow_push_105: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0, zoom: 1.05, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  slow_zoom_in: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.015, zoom: 1.1, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  dolly_push: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.02, zoom: 1.16, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  dolly_pull: Object.freeze([
    { at: 0, x: 0, y: -0.02, zoom: 1.16, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  pan_rtl: Object.freeze([
    { at: 0, x: 0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: -0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  pan_left: Object.freeze([
    { at: 0, x: 0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: -0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  pan_ltr: Object.freeze([
    { at: 0, x: -0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  pan_right: Object.freeze([
    { at: 0, x: -0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0.045, y: 0, zoom: 1.08, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  zoom_callout: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "snappy" },
    { at: 0.35, x: 0, y: -0.03, zoom: 1.18, rotate_deg: 0, ease: "snappy" },
    { at: 1, x: 0, y: -0.035, zoom: 1.22, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  pan_schematic: Object.freeze([
    { at: 0, x: 0.05, y: -0.015, zoom: 1.1, rotate_deg: 0, ease: "cinema_glide" },
    { at: 1, x: -0.05, y: 0.015, zoom: 1.12, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  puppet_closeup: Object.freeze([
    { at: 0, x: 0, y: 0.005, zoom: 1.04, rotate_deg: 0, ease: "smooth" },
    { at: 0.35, x: 0, y: 0.035, zoom: 1.26, rotate_deg: 0, ease: "smooth" },
    { at: 1, x: 0, y: 0.045, zoom: 1.3, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  two_shot: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 0.98, rotate_deg: 0, ease: "smooth" },
    { at: 1, x: 0, y: 0, zoom: 1.02, rotate_deg: 0, ease: "smooth" },
  ]),
  over_shoulder: Object.freeze([
    { at: 0, x: -0.04, y: 0.03, zoom: 1.14, rotate_deg: -0.8, ease: "smooth" },
    { at: 1, x: -0.055, y: 0.04, zoom: 1.2, rotate_deg: -0.4, ease: "cinema_glide" },
  ]),
  orbit_subtle: Object.freeze([
    { at: 0, x: -0.025, y: -0.01, zoom: 1.06, rotate_deg: -0.9, ease: "cinema_glide" },
    { at: 0.5, x: 0.0, y: 0.012, zoom: 1.09, rotate_deg: 0.0, ease: "cinema_glide" },
    { at: 1, x: 0.025, y: -0.01, zoom: 1.06, rotate_deg: 0.9, ease: "cinema_glide" },
  ]),
  spotlight_dramatic: Object.freeze([
    { at: 0, x: 0, y: 0.01, zoom: 1.05, rotate_deg: 0, vignette: 0.55, spotlight: 0.72, ease: "snappy" },
    { at: 1, x: 0, y: 0.04, zoom: 1.16, rotate_deg: 0, vignette: 0.72, spotlight: 0.85, ease: "cinema_glide" },
  ]),
  // 19 previously unwired style-pack presets (G03 fix — zero silent fallback to static!)
  punch_in_108: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "snappy" },
    { at: 0.25, x: 0, y: -0.01, zoom: 1.08, rotate_deg: 0, ease: "snappy" },
    { at: 1, x: 0, y: -0.015, zoom: 1.09, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  punch_in_112: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, ease: "snappy" },
    { at: 0.22, x: 0, y: -0.015, zoom: 1.12, rotate_deg: 0, ease: "snappy" },
    { at: 1, x: 0, y: -0.02, zoom: 1.14, rotate_deg: 0, ease: "cinema_glide" },
  ]),
  tilt_left_3deg: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.08, rotate_deg: 0, ease: "smooth" },
    { at: 1, x: -0.015, y: 0, zoom: 1.1, rotate_deg: -3.0, ease: "cinema_glide" },
  ]),
  tilt_right_3deg: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.08, rotate_deg: 0, ease: "smooth" },
    { at: 1, x: 0.015, y: 0, zoom: 1.1, rotate_deg: 3.0, ease: "cinema_glide" },
  ]),
  cutaway_orbit: Object.freeze([
    { at: 0, x: -0.035, y: -0.01, zoom: 1.06, rotate_deg: -1.2, orbit_deg: -14, ease: "cinema_glide" },
    { at: 0.5, x: 0, y: 0.01, zoom: 1.12, rotate_deg: 0, orbit_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0.035, y: -0.01, zoom: 1.08, rotate_deg: 1.2, orbit_deg: 14, ease: "cinema_glide" },
  ]),
  macro_push_in: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.02, bg_blur_px: 0, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.025, zoom: 1.24, bg_blur_px: 4.5, ease: "cinema_glide" },
  ]),
  exploded_pullback: Object.freeze([
    { at: 0, x: 0, y: -0.02, zoom: 1.22, bg_blur_px: 3.0, ease: "snappy" },
    { at: 1, x: 0, y: 0, zoom: 0.96, bg_blur_px: 0, ease: "cinema_glide" },
  ]),
  noir_pan_rtl: Object.freeze([
    { at: 0, x: 0.05, y: 0, zoom: 1.08, vignette: 0.48, ease: "cinema_glide" },
    { at: 1, x: -0.05, y: 0, zoom: 1.12, vignette: 0.58, ease: "cinema_glide" },
  ]),
  editorial_closeup: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.04, vignette: 0.25, ease: "smooth" },
    { at: 1, x: 0, y: 0.025, zoom: 1.24, vignette: 0.42, bg_blur_px: 3.5, ease: "cinema_glide" },
  ]),
  kpi_zoom_in: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, ease: "snappy" },
    { at: 0.4, x: 0, y: -0.02, zoom: 1.14, ease: "snappy" },
    { at: 1, x: 0, y: -0.025, zoom: 1.18, ease: "cinema_glide" },
  ]),
  chart_pan_ltr: Object.freeze([
    { at: 0, x: -0.045, y: 0, zoom: 1.08, ease: "cinema_glide" },
    { at: 1, x: 0.045, y: 0, zoom: 1.1, ease: "cinema_glide" },
  ]),
  comic_shake: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.08, rotate_deg: -1.5, shake: 9, ease: "snappy" },
    { at: 0.35, x: 0, y: 0, zoom: 1.12, rotate_deg: 1.2, shake: 4, ease: "snappy" },
    { at: 1, x: 0, y: 0, zoom: 1.08, rotate_deg: 0, shake: 0, ease: "smooth" },
  ]),
  panel_slam: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.26, shake: 11, ease: "snappy" },
    { at: 0.25, x: 0, y: 0, zoom: 1.04, shake: 2, ease: "snappy" },
    { at: 1, x: 0, y: 0, zoom: 1.06, shake: 0, ease: "cinema_glide" },
  ]),
  desk_pan_lr: Object.freeze([
    { at: 0, x: -0.04, y: 0.01, zoom: 1.07, ease: "cinema_glide" },
    { at: 1, x: 0.04, y: 0.01, zoom: 1.07, ease: "cinema_glide" },
  ]),
  focus_rack: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.06, bg_blur_px: 7.0, focus_z: 80, ease: "smooth" },
    { at: 0.5, x: 0, y: 0.01, zoom: 1.1, bg_blur_px: 1.5, focus_z: 0, ease: "smooth" },
    { at: 1, x: 0, y: 0.01, zoom: 1.12, bg_blur_px: 0, focus_z: -180, ease: "cinema_glide" },
  ]),
  grid_shift_rtl: Object.freeze([
    { at: 0, x: 0.035, y: 0, zoom: 1.04, ease: "cinema_glide" },
    { at: 1, x: -0.035, y: 0, zoom: 1.04, ease: "cinema_glide" },
  ]),
  editorial_zoom_104: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.008, zoom: 1.04, ease: "cinema_glide" },
  ]),
  code_focus_zoom: Object.freeze([
    { at: 0, x: 0, y: 0.01, zoom: 1.02, ease: "snappy" },
    { at: 0.35, x: -0.02, y: -0.01, zoom: 1.14, ease: "snappy" },
    { at: 1, x: -0.02, y: -0.015, zoom: 1.16, ease: "cinema_glide" },
  ]),
  terminal_scroll: Object.freeze([
    { at: 0, x: 0, y: 0.035, zoom: 1.06, ease: "linear" },
    { at: 1, x: 0, y: -0.035, zoom: 1.06, ease: "linear" },
  ]),
  // 6 expanded Phase 1 cinema presets + 17 direct cinema shot presets
  whip_focus_snap: Object.freeze([
    { at: 0, x: 0.09, y: 0, zoom: 1.06, shake: 5, ease: "snappy" },
    { at: 0.25, x: 0, y: 0.01, zoom: 1.2, shake: 0, bg_blur_px: 3.5, ease: "snappy" },
    { at: 1, x: 0, y: 0.015, zoom: 1.22, bg_blur_px: 3.5, ease: "cinema_glide" },
  ]),
  top_down_tabletop: Object.freeze([
    { at: 0, x: 0, y: -0.02, zoom: 1.04, rotate_deg: -1.5, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0.02, zoom: 1.12, rotate_deg: 1.5, ease: "cinema_glide" },
  ]),
  hero_low_reveal: Object.freeze([
    { at: 0, x: 0, y: 0.05, zoom: 1.04, vignette: 0.35, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.04, zoom: 1.2, vignette: 0.2, ease: "cinema_glide" },
  ]),
  dramatic_push_in: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.02, vignette: 0.25, spotlight: 0.35, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0.03, zoom: 1.32, vignette: 0.65, spotlight: 0.78, bg_blur_px: 4.5, ease: "cinema_glide" },
  ]),
  calm_drift_out: Object.freeze([
    { at: 0, x: 0.02, y: -0.01, zoom: 1.12, ease: "cinema_glide" },
    { at: 1, x: -0.02, y: 0.01, zoom: 1.0, ease: "cinema_glide" },
  ]),
  suspense_creep: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 0, vignette: 0.35, ease: "linear" },
    { at: 1, x: 0, y: 0.01, zoom: 1.18, rotate_deg: 4.5, vignette: 0.7, ease: "linear" },
  ]),
  ews: Object.freeze([
    { at: 0, x: 0, y: -0.02, zoom: 0.88, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.015, zoom: 0.91, ease: "cinema_glide" },
  ]),
  ws: Object.freeze([
    { at: 0, x: 0, y: 0, zoom: 0.96, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0, zoom: 1.0, ease: "cinema_glide" },
  ]),
  ms: Object.freeze([
    { at: 0, x: 0, y: 0.015, zoom: 1.06, bg_blur_px: 1.5, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0.02, zoom: 1.1, bg_blur_px: 1.5, ease: "cinema_glide" },
  ]),
  m2s: Object.freeze([
    { at: 0, x: 0, y: 0.01, zoom: 1.0, bg_blur_px: 1.0, ease: "smooth" },
    { at: 1, x: 0, y: 0.01, zoom: 1.04, bg_blur_px: 1.0, ease: "smooth" },
  ]),
  mcu: Object.freeze([
    { at: 0, x: 0, y: 0.03, zoom: 1.2, bg_blur_px: 3.0, ease: "smooth" },
    { at: 1, x: 0, y: 0.04, zoom: 1.26, bg_blur_px: 3.0, ease: "cinema_glide" },
  ]),
  cu: Object.freeze([
    { at: 0, x: 0, y: 0.04, zoom: 1.42, bg_blur_px: 5.0, ease: "smooth" },
    { at: 1, x: 0, y: 0.055, zoom: 1.52, bg_blur_px: 5.0, ease: "cinema_glide" },
  ]),
  ecu: Object.freeze([
    { at: 0, x: 0, y: 0.06, zoom: 1.78, bg_blur_px: 7.5, ease: "snappy" },
    { at: 1, x: 0, y: 0.075, zoom: 1.88, bg_blur_px: 7.5, ease: "cinema_glide" },
  ]),
  ots: Object.freeze([
    { at: 0, x: -0.04, y: 0.03, zoom: 1.16, rotate_deg: -0.6, bg_blur_px: 3.5, ease: "smooth" },
    { at: 1, x: -0.05, y: 0.038, zoom: 1.22, rotate_deg: -0.4, bg_blur_px: 3.5, ease: "cinema_glide" },
  ]),
  dutch: Object.freeze([
    { at: 0, x: 0, y: 0.015, zoom: 1.22, rotate_deg: 7.5, bg_blur_px: 2.0, ease: "snappy" },
    { at: 1, x: 0, y: 0.02, zoom: 1.28, rotate_deg: 9.0, bg_blur_px: 2.0, ease: "cinema_glide" },
  ]),
  low_angle: Object.freeze([
    { at: 0, x: 0, y: -0.04, zoom: 1.14, bg_blur_px: 2.5, ease: "cinema_glide" },
    { at: 1, x: 0, y: -0.055, zoom: 1.2, bg_blur_px: 2.5, ease: "cinema_glide" },
  ]),
  high_angle: Object.freeze([
    { at: 0, x: 0, y: 0.04, zoom: 1.04, bg_blur_px: 2.0, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0.055, zoom: 1.08, bg_blur_px: 2.0, ease: "cinema_glide" },
  ]),
  birds_eye: Object.freeze([
    { at: 0, x: 0, y: 0.05, zoom: 0.92, bg_blur_px: 1.0, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0.06, zoom: 0.96, bg_blur_px: 1.0, ease: "cinema_glide" },
  ]),
  isometric: Object.freeze([
    { at: 0, x: -0.02, y: 0, zoom: 1.04, ease: "cinema_glide" },
    { at: 1, x: 0.02, y: 0, zoom: 1.06, ease: "cinema_glide" },
  ]),
  pov_first_person: Object.freeze([
    { at: 0, x: 0, y: 0.02, zoom: 1.12, rotate_deg: -0.5, shake: 1.5, ease: "smooth" },
    { at: 1, x: 0.015, y: 0.03, zoom: 1.16, rotate_deg: 0.5, shake: 1.2, ease: "smooth" },
  ]),
  dolly_zoom: Object.freeze([
    { at: 0, x: 0, y: 0.015, zoom: 1.08, dolly_strength: 0.0, bg_blur_px: 1.5, ease: "cinema_glide" },
    { at: 1, x: 0, y: 0.02, zoom: 1.14, dolly_strength: 0.42, bg_blur_px: 4.0, ease: "cinema_glide" },
  ]),
  rack_focus: Object.freeze([
    { at: 0, x: 0, y: 0.01, zoom: 1.08, bg_blur_px: 7.0, focus_z: 80, ease: "smooth" },
    { at: 1, x: 0, y: 0.015, zoom: 1.12, bg_blur_px: 2.0, focus_z: 0, ease: "cinema_glide" },
  ]),
  orbital_arc: Object.freeze([
    { at: 0, x: -0.03, y: 0, zoom: 1.08, orbit_deg: -18, ease: "cinema_glide" },
    { at: 0.5, x: 0, y: 0.01, zoom: 1.12, orbit_deg: 0, ease: "cinema_glide" },
    { at: 1, x: 0.03, y: 0, zoom: 1.08, orbit_deg: 18, ease: "cinema_glide" },
  ]),
});

export const SUPPORTED_CAMERA_PRESETS = Object.freeze(Object.keys(CAMERA_PRESET_KEYFRAMES));

/**
 * Resolve raw camera keyframes for a beat, preferring explicit `camera_keyframes`
 * over `camera_preset`.
 * @param {object | null | undefined} beat
 */
function resolveBeatCameraKeyframes(beat) {
  const safeBeat = safePlainObject(beat);
  const props = safePlainObject(safeBeat.props);
  const rawTrack = Array.isArray(safeBeat.camera_keyframes)
    ? safeBeat.camera_keyframes
    : Array.isArray(props.camera_keyframes)
      ? props.camera_keyframes
      : null;

  if (rawTrack && rawTrack.length > 0) {
    return rawTrack;
  }

  const presetKey = (
    safeString(safeBeat.shot) ||
    safeString(props.shot) ||
    safeString(safeBeat.camera_preset) ||
    safeString(props.camera_preset) ||
    "static"
  ).toLowerCase();
  return CAMERA_PRESET_KEYFRAMES[presetKey] || CAMERA_PRESET_KEYFRAMES.static;
}

/**
 * Subject-anchored auto-framing solver keeping head strictly above RTL captions
 * and left of vertical Reels UI rail (`x < 900px` on 1080x1920).
 *
 * @param {{ x: number, y: number, headRadius: number }} subject
 * @param {{ width: number, height: number }} viewport
 * @param {{ x?: number, y?: number, width?: number, height?: number } | null} [safeArea=null]
 * @param {string} [shotId="mcu"]
 * @returns {{ zoom: number, targetX: number, targetY: number, txPx: number, tyPx: number }}
 */
export function computeSubjectFraming(subject, viewport, safeArea = null, shotId = "mcu") {
  const w = Math.max(64, finiteClamp(viewport?.width ?? 1080, 64, 7680, 1080));
  const h = Math.max(64, finiteClamp(viewport?.height ?? 1920, 64, 7680, 1920));
  const isPortrait = h > w;
  const spec = CINEMA_SHOT_SPECS[safeString(shotId, "mcu").toLowerCase()] || CINEMA_SHOT_SPECS.mcu;

  const yT = finiteClamp(safeArea?.y ?? (isPortrait ? h * 0.13 : h * 0.06), 0, h * 0.45, h * 0.13);
  const captionTop = isPortrait ? h * 0.598 : h * 0.84;
  const yB = Math.min(captionTop, finiteClamp((safeArea?.y ?? 0) + (safeArea?.height ?? h), yT + 120, h, captionTop));
  const hAct = Math.max(120, yB - yT);
  const r = Math.max(12, finiteClamp(subject?.headRadius ?? Math.min(w, h) * 0.088, 12, Math.min(w, h) * 0.4, 80));

  const zStar = finiteClamp((spec.rhoHead * hAct) / (2 * r), 0.65, 2.4, spec.zoom);
  const eta = 0.24;
  const yTarget = Math.min(yT + eta * hAct + zStar * r, yB - 0.85 * zStar * r);
  const xSafeRight = isPortrait ? Math.min(w * 0.833, (safeArea?.x ?? 60) + (safeArea?.width ?? w * 0.78)) : w * 0.92;
  const xSafeLeft = finiteClamp(safeArea?.x ?? w * 0.055, 0, w * 0.4, w * 0.055);
  const xTarget = finiteClamp((xSafeLeft + xSafeRight) * 0.5, xSafeLeft + zStar * r, xSafeRight - zStar * r, w * 0.5);

  const sx = finiteClamp(subject?.x ?? w * 0.5, 0, w, w * 0.5);
  const sy = finiteClamp(subject?.y ?? h * 0.4, 0, h, h * 0.4);
  const txPx = xTarget - (w * 0.5 + (sx - w * 0.5) * zStar);
  const tyPx = yTarget - (h * 0.5 + (sy - h * 0.5) * zStar);

  return {
    zoom: Number(zStar.toFixed(5)),
    targetX: Number(xTarget.toFixed(2)),
    targetY: Number(yTarget.toFixed(2)),
    txPx: Number(txPx.toFixed(2)),
    tyPx: Number(tyPx.toFixed(2)),
  };
}

/**
 * 2.5D Optical Dolly Zoom (Hitchcock Vertigo): keeps subject plane (`depthZ = 0`) locked at 1.0x
 * while stretching background (`depthZ < 0`) and compressing foreground (`depthZ > 0`).
 *
 * @param {number} depthZ
 * @param {number} dollyStrength
 * @param {number} [d0=900]
 * @returns {number}
 */
export function computeDollyZoomPlaneScale(depthZ, dollyStrength = 0, d0 = 900) {
  const s = finiteClamp(dollyStrength, -0.6, 0.6, 0);
  if (Math.abs(s) < 1e-4) return 1;
  const safeD0 = Math.max(200, finiteClamp(d0, 200, 4000, 900));
  const dT = safeD0 * (1 + s);
  const z = finiteClamp(depthZ, -600, 300, 0);
  const denom = Math.max(120, dT - z);
  const mRel = (dT / safeD0) * ((safeD0 - z) / denom);
  return Number(finiteClamp(mRel, 0.45, 2.25, 1).toFixed(5));
}

/**
 * Apply crisp internal Canvas2D multiplane camera transform for plane `depthZ`.
 * Keeps vectors 100% sharp at arbitrary zoom levels without CSS raster magnification blur.
 *
 * @param {CanvasRenderingContext2D} ctx
 * @param {{ x?: number, y?: number, zoom?: number, rotateDeg?: number, dollyStrength?: number }} camera
 * @param {number} depthZ
 * @param {number} width
 * @param {number} height
 * @param {number} [focalLength=900]
 */
function computeRotationTranslationOverscan(width, height, absRad, txPx, tyPx) {
  const c = Math.cos(absRad);
  const s = Math.sin(absRad);
  const ax = Math.abs(txPx);
  const ay = Math.abs(tyPx);
  const reqW = c + (height / width) * s + (2 * (ax * c + ay * s)) / width;
  const reqH = c + (width / height) * s + (2 * (ax * s + ay * c)) / height;
  return Math.max(reqW, reqH);
}

/**
 * Project a 2D stage point `(x, y)` through the exact internal Canvas2D camera transform
 * used by `applyInternalCanvasCamera` at `depthZ` (keeps DOM speech balloons locked to heads).
 *
 * @param {{ x: number, y: number }} point
 * @param {{ x?: number, y?: number, zoom?: number, rotateDeg?: number, dollyStrength?: number }} camera
 * @param {number} depthZ
 * @param {number} width
 * @param {number} height
 * @param {number} [focalLength=900]
 * @returns {{ x: number, y: number, scale: number }}
 */
export function projectPointInternalCamera(point, camera, depthZ, width, height, focalLength = 900) {
  const camX = finiteClamp(camera?.x ?? 0, -4000, 4000, 0);
  const camY = finiteClamp(camera?.y ?? 0, -4000, 4000, 0);
  const camZoom = finiteClamp(camera?.zoom ?? 1, 0.65, 2.4, 1);
  const rotRad = (finiteClamp(camera?.rotateDeg ?? 0, -15, 15, 0) * Math.PI) / 180;
  const fl = Math.max(200, finiteClamp(focalLength, 200, 4000, 900));
  const z = finiteClamp(depthZ ?? 0, -800, 450, 0);
  const parallax = finiteClamp(fl / Math.max(120, fl - z), 0.08, 2.2, 1);
  const dollyScale = computeDollyZoomPlaneScale(z, camera?.dollyStrength ?? 0, fl);
  let effScale = finiteClamp((1 + (camZoom - 1) * parallax) * dollyScale, 0.35, 3.2, 1);
  const tx = camX * parallax;
  const ty = camY * parallax;
  if (width > 0 && height > 0 && (Math.abs(rotRad) > 1e-3 || z < 0)) {
    const floorZ = computeRotationTranslationOverscan(width, height, Math.abs(rotRad), tx, ty);
    if (effScale < floorZ) effScale = Math.min(3.2, floorZ);
  }
  const dx = (Number(point?.x ?? 0) - width * 0.5) * effScale;
  const dy = (Number(point?.y ?? 0) - height * 0.5) * effScale;
  const c = Math.cos(rotRad);
  const s = Math.sin(rotRad);
  return {
    x: Number((width * 0.5 + tx + dx * c - dy * s).toFixed(2)),
    y: Number((height * 0.5 + ty + dx * s + dy * c).toFixed(2)),
    scale: Number(effScale.toFixed(5)),
  };
}

export function applyInternalCanvasCamera(ctx, camera, depthZ, width, height, focalLength = 900) {
  if (!ctx || typeof ctx.translate !== "function") return;
  const camX = finiteClamp(camera?.x ?? 0, -4000, 4000, 0);
  const camY = finiteClamp(camera?.y ?? 0, -4000, 4000, 0);
  const camZoom = finiteClamp(camera?.zoom ?? 1, 0.65, 2.4, 1);
  const rotRad = (finiteClamp(camera?.rotateDeg ?? 0, -15, 15, 0) * Math.PI) / 180;
  const fl = Math.max(200, finiteClamp(focalLength, 200, 4000, 900));
  const z = finiteClamp(depthZ ?? 0, -800, 450, 0);
  const parallax = finiteClamp(fl / Math.max(120, fl - z), 0.08, 2.2, 1);
  const dollyScale = computeDollyZoomPlaneScale(z, camera?.dollyStrength ?? 0, fl);
  let effScale = finiteClamp((1 + (camZoom - 1) * parallax) * dollyScale, 0.35, 3.2, 1);
  const tx = camX * parallax;
  const ty = camY * parallax;
  if (width > 0 && height > 0 && (Math.abs(rotRad) > 1e-3 || z < 0)) {
    const floorZ = computeRotationTranslationOverscan(width, height, Math.abs(rotRad), tx, ty);
    if (effScale < floorZ) effScale = Math.min(3.2, floorZ);
  }

  ctx.translate(width * 0.5 + tx, height * 0.5 + ty);
  if (Math.abs(rotRad) > 1e-5 && typeof ctx.rotate === "function") {
    ctx.rotate(rotRad);
  }
  if (Math.abs(effScale - 1) > 1e-5 && typeof ctx.scale === "function") {
    ctx.scale(effScale, effScale);
  }
  ctx.translate(-width * 0.5, -height * 0.5);
}

/**
 * Deterministic micro-shake waveform using trigonometric harmonics (PRNG-free).
 * @param {number} timeMs
 * @param {number} ampPx
 * @param {number} seed
 */
function deterministicShake(timeMs, ampPx, seed) {
  if (ampPx <= 0.01) {
    return { dx: 0, dy: 0 };
  }
  const t = timeMs * 0.045;
  const s = (seed % 97) * 0.13;
  return {
    dx: Math.sin(t * 2.7 + s) * ampPx * 0.65 + Math.cos(t * 5.3 + s * 1.7) * ampPx * 0.35,
    dy: Math.cos(t * 3.1 + s * 0.9) * ampPx * 0.65 + Math.sin(t * 4.9 + s * 2.1) * ampPx * 0.35,
  };
}

/**
 * Evaluate the unified virtual camera for the active beat at `localTimeMs`.
 *
 * When `continuity.continuedFromPrev` is true and the previous beat ended on a
 * non-identity camera pose, smoothly blends from the previous beat's end pose
 * during the opening `360ms` so consecutive beats in the same world never snap.
 *
 * @param {{
 *   beat: object | null | undefined,
 *   previousBeat?: object | null,
 *   continuity?: {
 *     continuedFromPrev?: boolean,
 *     prevDurationMs?: number,
 *     prevWordTimeline?: unknown,
 *     prevWords?: unknown,
 *     prevBeatStartMs?: number,
 *   } | null,
 *   localTimeMs: number,
 *   durationMs: number,
 *   width: number,
 *   height: number,
 *   fps?: number,
 *   seed?: number,
 *   wordTimeline?: unknown,
 *   words?: unknown,
 *   beatStartMs?: number,
 *   attentionAimOffset?: { x?: number, y?: number } | null,
 * }} params
 */
export function evaluateStageCamera(params) {
  const width = Math.max(1, finiteClamp(params?.width ?? 1080, 1, 7680, 1080));
  const height = Math.max(1, finiteClamp(params?.height ?? 1920, 1, 7680, 1920));
  const durationMs = Math.max(1, finiteClamp(params?.durationMs ?? 3000, 1, 3_600_000, 3000));
  const localTimeMs = finiteClamp(params?.localTimeMs ?? 0, 0, durationMs, 0);
  const fps = finiteClamp(params?.fps ?? 60, 1, 120, 60);
  const seed = Math.round(finiteClamp(params?.seed ?? 42, -1e9, 1e9, 42));
  const wordTimeline = params?.wordTimeline ?? params?.words ?? null;
  const beatStartMs = Math.max(0, finiteClamp(params?.beatStartMs ?? 0, 0, 3_600_000, 0));

  const kfs = resolveBeatCameraKeyframes(params?.beat);
  const cur = evaluateObjectTrack(kfs, localTimeMs, CAMERA_DEFAULTS, {
    durationMs,
    fps,
    bounds: CAMERA_BOUNDS,
    wordTimeline,
    beatStartMs,
  });

  // Seamless continuous-world camera handoff (no abrupt snap-back between consecutive beats!)
  const continuedFromPrev = Boolean(params?.continuity?.continuedFromPrev && params?.previousBeat);
  if (continuedFromPrev) {
    const prevDur = Math.max(1, finiteClamp(params?.continuity?.prevDurationMs ?? 3000, 1, 3_600_000, 3000));
    const prevWordTimeline =
      params?.continuity?.prevWordTimeline ?? params?.continuity?.prevWords ?? null;
    const prevBeatStartMs = Math.max(
      0,
      finiteClamp(params?.continuity?.prevBeatStartMs ?? 0, 0, 3_600_000, 0),
    );
    const prevKfs = resolveBeatCameraKeyframes(params.previousBeat);
    const prevEnd = evaluateObjectTrack(prevKfs, prevDur, CAMERA_DEFAULTS, {
      durationMs: prevDur,
      fps,
      bounds: CAMERA_BOUNDS,
      wordTimeline: prevWordTimeline,
      beatStartMs: prevBeatStartMs,
    });
    const handoffMs = Math.min(420, durationMs * 0.4);
    if (localTimeMs < handoffMs && handoffMs > 1) {
      const u = finiteClamp(localTimeMs / handoffMs, 0, 1, 1);
      // Smoothstep blend from previous end pose into current curve
      const b = u * u * (3 - 2 * u);
      cur.x = Number(prevEnd.x) + (Number(cur.x) - Number(prevEnd.x)) * b;
      cur.y = Number(prevEnd.y) + (Number(cur.y) - Number(prevEnd.y)) * b;
      cur.zoom = Number(prevEnd.zoom) + (Number(cur.zoom) - Number(prevEnd.zoom)) * b;
      cur.rotate_deg =
        Number(prevEnd.rotate_deg) + (Number(cur.rotate_deg) - Number(prevEnd.rotate_deg)) * b;
      cur.bg_blur_px =
        Number(prevEnd.bg_blur_px) + (Number(cur.bg_blur_px) - Number(prevEnd.bg_blur_px)) * b;
      cur.focus_z = Number(prevEnd.focus_z) + (Number(cur.focus_z) - Number(prevEnd.focus_z)) * b;
      cur.dolly_strength =
        Number(prevEnd.dolly_strength) +
        (Number(cur.dolly_strength) - Number(prevEnd.dolly_strength)) * b;
      cur.orbit_deg =
        Number(prevEnd.orbit_deg) + (Number(cur.orbit_deg) - Number(prevEnd.orbit_deg)) * b;
      cur.vignette =
        Number(prevEnd.vignette) + (Number(cur.vignette) - Number(prevEnd.vignette)) * b;
      cur.spotlight =
        Number(prevEnd.spotlight) + (Number(cur.spotlight) - Number(prevEnd.spotlight)) * b;
      cur.spotlight_x =
        Number(prevEnd.spotlight_x) + (Number(cur.spotlight_x) - Number(prevEnd.spotlight_x)) * b;
      cur.spotlight_y =
        Number(prevEnd.spotlight_y) + (Number(cur.spotlight_y) - Number(prevEnd.spotlight_y)) * b;
      cur.spotlight_radius =
        Number(prevEnd.spotlight_radius) +
        (Number(cur.spotlight_radius) - Number(prevEnd.spotlight_radius)) * b;
      cur.shake = Number(prevEnd.shake) + (Number(cur.shake) - Number(prevEnd.shake)) * b;
    }
  }

  // Optional soft attention-director micro-pan offset (clamped strictly to ±0.05)
  if (params?.attentionAimOffset && typeof params.attentionAimOffset === "object") {
    const aimX = finiteClamp(params.attentionAimOffset.x ?? 0, -0.05, 0.05, 0);
    const aimY = finiteClamp(params.attentionAimOffset.y ?? 0, -0.05, 0.05, 0);
    cur.x = finiteClamp(Number(cur.x) + aimX, CAMERA_BOUNDS.x[0], CAMERA_BOUNDS.x[1], Number(cur.x));
    cur.y = finiteClamp(Number(cur.y) + aimY, CAMERA_BOUNDS.y[0], CAMERA_BOUNDS.y[1], Number(cur.y));
  }

  const shake = deterministicShake(localTimeMs, Number(cur.shake), seed);
  const txPx = Number(cur.x) * width + shake.dx;
  const tyPx = Number(cur.y) * height + shake.dy;
  let zoom = Number(cur.zoom);
  const rotateDeg = Number(cur.rotate_deg);

  // Zero-corner overscan floor for CSS .sc-scene-slot (covers rotation, pan, and zoom-out < 1.0!)
  if (Math.abs(rotateDeg) > 0.01 || Math.abs(txPx) > 0.05 || Math.abs(tyPx) > 0.05 || zoom < 1.0) {
    const rad = (Math.abs(rotateDeg) * Math.PI) / 180;
    const minOverscanZoom = Math.min(
      3.2,
      computeRotationTranslationOverscan(width, height, rad, txPx, tyPx),
    );
    if (zoom < minOverscanZoom) {
      zoom = minOverscanZoom;
    }
  }

  const isIdentity =
    Math.abs(txPx) < 0.05 &&
    Math.abs(tyPx) < 0.05 &&
    Math.abs(zoom - 1) < 1e-4 &&
    Math.abs(rotateDeg) < 1e-4;

  const cssTransform = isIdentity
    ? "none"
    : `translate3d(${txPx.toFixed(2)}px, ${tyPx.toFixed(2)}px, 0) scale(${zoom.toFixed(5)}) rotate(${rotateDeg.toFixed(3)}deg)`;

  const actorList = Array.isArray(params?.beat?.props?.actors)
    ? params.beat.props.actors
    : Array.isArray(params?.beat?.actors)
      ? params.beat.actors
      : [];
  const actors3D = actorList.some((a) =>
    ["stickman_3d", "mesh_3d", "polytope_4d"].includes(
      safeString(a?.entity_type ?? a?.rig_type, "").toLowerCase(),
    ),
  );
  const rigModeLower = safeString(params?.beat?.props?.rig_mode ?? params?.beat?.rig_mode, "").toLowerCase();
  const is3D = Boolean(
    params?.is3D ||
      rigModeLower === "stickman_3d" ||
      rigModeLower === "mesh_3d" ||
      rigModeLower === "polytope_4d" ||
      actors3D,
  );
  const rawPresetOrShot =
    safeString(params?.beat?.shot) ||
    safeString(params?.beat?.props?.shot) ||
    safeString(params?.beat?.camera_preset) ||
    safeString(params?.beat?.props?.camera_preset) ||
    "static";
  const resolvedShotId = CINEMA_SHOT_SPECS[rawPresetOrShot.toLowerCase()]
    ? rawPresetOrShot.toLowerCase()
    : null;
  const max2DOrbit = resolvedShotId ? Number(CINEMA_SHOT_SPECS[resolvedShotId]?.orbitClamp2D ?? 22) : 22;
  const rawOrbitDeg = Number(cur.orbit_deg || 0);
  const orbitDeg = is3D
    ? finiteClamp(rawOrbitDeg, -180, 180, 0)
    : finiteClamp(rawOrbitDeg, -max2DOrbit, max2DOrbit, 0);

  return {
    preset: rawPresetOrShot,
    shotId: resolvedShotId,
    x: Number(txPx.toFixed(3)),
    y: Number(tyPx.toFixed(3)),
    normX: Number(Number(cur.x).toFixed(5)),
    normY: Number(Number(cur.y).toFixed(5)),
    zoom: Number(zoom.toFixed(5)),
    rotateDeg: Number(rotateDeg.toFixed(4)),
    bgBlurPx: Number(Number(cur.bg_blur_px).toFixed(3)),
    focusZ: Number(Number(cur.focus_z).toFixed(3)),
    dollyStrength: Number(Number(cur.dolly_strength).toFixed(4)),
    orbitDeg: Number(orbitDeg.toFixed(3)),
    vignette: Number(Number(cur.vignette).toFixed(4)),
    spotlight: Number(Number(cur.spotlight).toFixed(4)),
    spotlightX: Number(Number(cur.spotlight_x).toFixed(4)),
    spotlightY: Number(Number(cur.spotlight_y).toFixed(4)),
    spotlightRadius: Number(Number(cur.spotlight_radius).toFixed(4)),
    isIdentity,
    cssTransform,
    continuedFromPrev,
  };
}
