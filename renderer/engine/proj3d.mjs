/**
 * Lightweight Pure-Math 2.5D Projection & 3-Plane Parallax Helper (Pure ESM, 0 deps).
 *
 * Provides authentic foreground/midground/background depth separation on CPU Chromium
 * (`--disable-gpu`) without WebGL/Three.js memory overhead. Strictly bounded by
 * `LIMITS.MAX_3D_VERTS` and `LIMITS.MAX_3D_FACES`.
 */

import { LIMITS, finiteClamp } from "./safe_props.mjs";

export const DEPTH_PLANES = Object.freeze({
  SKY: -400,
  BACKGROUND: -180,
  MID_BG: -70,
  MIDGROUND: 0,
  FOREGROUND: 80,
  FOREGROUND_OTS: 135,
});

/**
 * Compute screen-space 2.5D parallax shift and perspective scale for a plane at `depthZ`.
 * Negative `depthZ` recedes into the background (moves slower than midground);
 * positive `depthZ` sits in the foreground (moves faster than midground).
 *
 * @param {{ x?: number, y?: number, zoom?: number }} camera
 * @param {number} depthZ
 * @param {number} [focalLength=900]
 * @returns {{ offsetX: number, offsetY: number, scale: number, parallaxFactor: number }}
 */
export function computeParallaxOffset(camera, depthZ = 0, focalLength = 900) {
  const camX = finiteClamp(camera?.x ?? 0, -4000, 4000, 0);
  const camY = finiteClamp(camera?.y ?? 0, -4000, 4000, 0);
  const camZoom = finiteClamp(camera?.zoom ?? 1, 0.25, 4.0, 1);
  const z = finiteClamp(depthZ, -800, 450, 0);
  const fl = finiteClamp(focalLength, 200, 4000, 900);

  const denom = Math.max(120, fl - z);
  const perspectiveScale = fl / denom;
  const parallaxFactor = finiteClamp(perspectiveScale, 0.08, 2.2, 1);
  const scale = finiteClamp(1 + (camZoom - 1) * parallaxFactor, 0.3, 4.5, 1);

  return {
    offsetX: Number((camX * parallaxFactor).toFixed(3)),
    offsetY: Number((camY * parallaxFactor).toFixed(3)),
    scale: Number(scale.toFixed(5)),
    parallaxFactor: Number(parallaxFactor.toFixed(5)),
  };
}

/**
 * Compute plane-relative parallax counter-shift inside a CSS-camera-transformed `.sc-scene-slot`.
 *
 * Because `stage.html` already applies `1.0 * cam.x` and `1.0 * cam.y` on `.sc-scene-slot`,
 * a plane inside that slot needs a relative Canvas2D delta of `(parallaxFactor - 1.0) * cam`
 * so background planes (`depthZ < 0`) counter-shift cleanly to net `< 1.0x` motion (instead of
 * double-shifting to `1.833x`) while foreground planes (`depthZ > 0`) accelerate past `1.0x`.
 *
 * @param {{ x?: number, y?: number, zoom?: number }} camera
 * @param {number} [depthZ=0]
 * @param {number} [focalLength=900]
 * @returns {{ offsetX: number, offsetY: number, scale: number, parallaxFactor: number, relativeFactor: number }}
 */
export function computeRelativeParallaxShift(camera, depthZ = 0, focalLength = 900) {
  const camX = finiteClamp(camera?.x ?? 0, -4000, 4000, 0);
  const camY = finiteClamp(camera?.y ?? 0, -4000, 4000, 0);
  const base = computeParallaxOffset(camera, depthZ, focalLength);
  const relativeFactor = base.parallaxFactor - 1;
  return {
    offsetX: Number((camX * relativeFactor).toFixed(3)),
    offsetY: Number((camY * relativeFactor).toFixed(3)),
    scale: base.scale,
    parallaxFactor: base.parallaxFactor,
    relativeFactor: Number(relativeFactor.toFixed(5)),
  };
}

/**
 * Project a single 3D point `(x, y, z)` through a lightweight camera with yaw/pitch/roll
 * into 2D viewport pixel coordinates.
 *
 * @param {{ x: number, y: number, z?: number }} point
 * @param {{ x?: number, y?: number, z?: number, yawDeg?: number, pitchDeg?: number, focalLength?: number }} camera3D
 * @param {{ width: number, height: number }} viewport
 * @returns {{ x: number, y: number, depth: number, scale: number, visible: boolean }}
 */
export function projectPoint3D(point, camera3D, viewport) {
  const w = Math.max(1, finiteClamp(viewport?.width ?? 1080, 1, 7680, 1080));
  const h = Math.max(1, finiteClamp(viewport?.height ?? 1920, 1, 7680, 1920));
  const fl = finiteClamp(camera3D?.focalLength ?? Math.min(w, h) * 0.95, 200, 6000, 900);

  let px = finiteClamp(point?.x ?? 0, -10000, 10000, 0) - finiteClamp(camera3D?.x ?? 0, -10000, 10000, 0);
  let py = finiteClamp(point?.y ?? 0, -10000, 10000, 0) - finiteClamp(camera3D?.y ?? 0, -10000, 10000, 0);
  let pz = finiteClamp(point?.z ?? 0, -10000, 10000, 0) - finiteClamp(camera3D?.z ?? -fl, -10000, 10000, -fl);

  const yaw = (finiteClamp(camera3D?.yawDeg ?? 0, -180, 180, 0) * Math.PI) / 180;
  const pitch = (finiteClamp(camera3D?.pitchDeg ?? 0, -85, 85, 0) * Math.PI) / 180;

  if (yaw !== 0) {
    const cy = Math.cos(yaw);
    const sy = Math.sin(yaw);
    const nx = px * cy - pz * sy;
    const nz = px * sy + pz * cy;
    px = nx;
    pz = nz;
  }
  if (pitch !== 0) {
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const ny = py * cp - pz * sp;
    const nz = py * sp + pz * cp;
    py = ny;
    pz = nz;
  }

  const visible = pz > 10;
  const safeDepth = Math.max(10, pz);
  const scale = fl / safeDepth;
  return {
    x: Number((w * 0.5 + px * scale).toFixed(3)),
    y: Number((h * 0.5 + py * scale).toFixed(3)),
    depth: Number(safeDepth.toFixed(3)),
    scale: Number(scale.toFixed(5)),
    visible,
  };
}

/**
 * Project a bounded array of 3D vertices (`<= LIMITS.MAX_3D_VERTS`).
 *
 * @param {Array<{ x: number, y: number, z?: number }>} vertices
 * @param {object} camera3D
 * @param {{ width: number, height: number }} viewport
 */
export function projectVertexList(vertices, camera3D, viewport) {
  if (!Array.isArray(vertices) || vertices.length === 0) {
    return [];
  }
  const capped = vertices.slice(0, LIMITS.MAX_3D_VERTS);
  const out = [];
  for (let i = 0; i < capped.length; i += 1) {
    out.push(projectPoint3D(capped[i], camera3D, viewport));
  }
  return out;
}

/**
 * Painter-sort polygon face indices by average projected depth (far-to-near),
 * bounded by `LIMITS.MAX_3D_FACES`.
 *
 * @param {Array<number[]>} faces
 * @param {Array<{ depth: number, visible: boolean }>} projected
 * @returns {Array<{ indices: number[], avgDepth: number }>}
 */
export function sortFacesFarToNear(faces, projected) {
  if (!Array.isArray(faces) || !Array.isArray(projected)) {
    return [];
  }
  const capped = faces.slice(0, LIMITS.MAX_3D_FACES);
  const sortable = [];
  for (let i = 0; i < capped.length; i += 1) {
    const idxs = capped[i];
    if (!Array.isArray(idxs) || idxs.length < 3) {
      continue;
    }
    let sum = 0;
    let valid = true;
    for (let j = 0; j < idxs.length; j += 1) {
      const v = projected[idxs[j]];
      if (!v || !v.visible) {
        valid = false;
        break;
      }
      sum += v.depth;
    }
    if (valid) {
      sortable.push({ indices: idxs, avgDepth: sum / idxs.length });
    }
  }
  sortable.sort((a, b) => b.avgDepth - a.avgDepth);
  return sortable;
}
