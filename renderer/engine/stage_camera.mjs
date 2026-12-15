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
  zoom: [0.65, 2.2],
  rotate_deg: [-15, 15],
  bg_blur_px: [0, 18],
  vignette: [0, 0.92],
  spotlight: [0, 0.95],
  spotlight_x: [0.05, 0.95],
  spotlight_y: [0.05, 0.95],
  spotlight_radius: [0.12, 0.85],
  shake: [0, 24],
});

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

  const presetKey = safeString(
    safeBeat.camera_preset ?? props.camera_preset,
    "static",
  ).toLowerCase();
  return CAMERA_PRESET_KEYFRAMES[presetKey] || CAMERA_PRESET_KEYFRAMES.static;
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
 *   continuity?: { continuedFromPrev?: boolean, prevDurationMs?: number } | null,
 *   localTimeMs: number,
 *   durationMs: number,
 *   width: number,
 *   height: number,
 *   fps?: number,
 *   seed?: number,
 * }} params
 */
export function evaluateStageCamera(params) {
  const width = Math.max(1, finiteClamp(params?.width ?? 1080, 1, 7680, 1080));
  const height = Math.max(1, finiteClamp(params?.height ?? 1920, 1, 7680, 1920));
  const durationMs = Math.max(1, finiteClamp(params?.durationMs ?? 3000, 1, 3_600_000, 3000));
  const localTimeMs = finiteClamp(params?.localTimeMs ?? 0, 0, durationMs, 0);
  const fps = finiteClamp(params?.fps ?? 60, 1, 120, 60);
  const seed = Math.round(finiteClamp(params?.seed ?? 42, -1e9, 1e9, 42));

  const kfs = resolveBeatCameraKeyframes(params?.beat);
  const cur = evaluateObjectTrack(kfs, localTimeMs, CAMERA_DEFAULTS, {
    durationMs,
    fps,
    bounds: CAMERA_BOUNDS,
  });

  // Seamless continuous-world camera handoff (no abrupt snap-back between consecutive beats!)
  const continuedFromPrev = Boolean(params?.continuity?.continuedFromPrev && params?.previousBeat);
  if (continuedFromPrev) {
    const prevDur = Math.max(1, finiteClamp(params?.continuity?.prevDurationMs ?? 3000, 1, 3_600_000, 3000));
    const prevKfs = resolveBeatCameraKeyframes(params.previousBeat);
    const prevEnd = evaluateObjectTrack(prevKfs, prevDur, CAMERA_DEFAULTS, {
      durationMs: prevDur,
      fps,
      bounds: CAMERA_BOUNDS,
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

  const shake = deterministicShake(localTimeMs, Number(cur.shake), seed);
  const txPx = Number(cur.x) * width + shake.dx;
  const tyPx = Number(cur.y) * height + shake.dy;
  let zoom = Number(cur.zoom);
  const rotateDeg = Number(cur.rotate_deg);

  // Dutch-angle zero-corner overscan floor: guarantees rotated frames NEVER expose blank corners
  if (Math.abs(rotateDeg) > 0.05) {
    const rad = (Math.abs(rotateDeg) * Math.PI) / 180;
    const aspectMax = Math.max(height / width, width / height);
    const minOverscanZoom = Math.min(
      CAMERA_BOUNDS.zoom[1],
      Math.cos(rad) + aspectMax * Math.sin(rad),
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

  return {
    preset: safeString(params?.beat?.camera_preset ?? params?.beat?.props?.camera_preset, "static"),
    x: Number(txPx.toFixed(3)),
    y: Number(tyPx.toFixed(3)),
    normX: Number(Number(cur.x).toFixed(5)),
    normY: Number(Number(cur.y).toFixed(5)),
    zoom: Number(zoom.toFixed(5)),
    rotateDeg: Number(rotateDeg.toFixed(4)),
    bgBlurPx: Number(Number(cur.bg_blur_px).toFixed(3)),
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
