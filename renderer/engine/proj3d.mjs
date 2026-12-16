/**
 * Pure-Math 2.5D & Full 6-DOF 3D Projection, Sutherland-Hodgman Near-Plane Clipping,
 * Cel-Shading, Beer-Lambert Aerial Perspective & 8 Low-Poly Architectural 3D Stages
 * (`proj3d.mjs` v3, Pure ESM, 0 deps).
 *
 * Provides authentic 2.5D parallax + true 6-DOF 3D space on CPU Chromium (`--disable-gpu`)
 * without WebGL/Three.js overhead. Strictly bounded by `LIMITS.MAX_3D_VERTS` (512) and
 * `LIMITS.MAX_3D_FACES` (256), with 0 `Math.random` and 0 `shadowBlur`.
 */

import { computeBeerLambertHaze, mixOklabHex } from "./lighting_rig.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const DEPTH_PLANES = Object.freeze({
  SKY: -400,
  BACKGROUND: -180,
  MID_BG: -70,
  MIDGROUND: 0,
  FOREGROUND: 80,
  FOREGROUND_OTS: 135,
});

export const Z_NEAR_PLANE = 12;

export const SUPPORTED_STAGES_3D = Object.freeze([
  "podcast_couch_3d",
  "room_3d",
  "city_block_3d",
  "chart_arena_3d",
  "cyber_lab_3d",
  "courtroom_3d",
  "bio_dome_3d",
  "space_bridge_3d",
]);

/* ---------- 3D Vector Math Utilities ---------- */

export function vec3Add(a, b) {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

export function vec3Sub(a, b) {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function vec3Scale(a, s) {
  return { x: a.x * s, y: a.y * s, z: a.z * s };
}

export function vec3Dot(a, b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

export function vec3Cross(a, b) {
  return {
    x: a.y * b.z - a.z * b.y,
    y: a.z * b.x - a.x * b.z,
    z: a.x * b.y - a.y * b.x,
  };
}

export function vec3Len(a) {
  return Math.hypot(a.x, a.y, a.z);
}

export function vec3Norm(a, fallback = { x: 0, y: 0, z: 1 }) {
  const len = Math.hypot(a.x, a.y, a.z);
  if (!Number.isFinite(len) || len < 1e-6) return { ...fallback };
  return { x: a.x / len, y: a.y / len, z: a.z / len };
}

/* ---------- Legacy 2.5D Parallax Helpers (100% Preserved) ---------- */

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

export function projectVertexList(vertices, camera3D, viewport) {
  if (!Array.isArray(vertices) || vertices.length === 0) return [];
  const capped = vertices.slice(0, LIMITS.MAX_3D_VERTS);
  const out = [];
  for (let i = 0; i < capped.length; i += 1) {
    out.push(projectPoint3D(capped[i], camera3D, viewport));
  }
  return out;
}

export function sortFacesFarToNear(faces, projected) {
  if (!Array.isArray(faces) || !Array.isArray(projected)) return [];
  const capped = faces.slice(0, LIMITS.MAX_3D_FACES);
  const sortable = [];
  for (let i = 0; i < capped.length; i += 1) {
    const idxs = capped[i];
    if (!Array.isArray(idxs) || idxs.length < 3) continue;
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
    if (valid) sortable.push({ indices: idxs, avgDepth: sum / idxs.length });
  }
  sortable.sort((a, b) => b.avgDepth - a.avgDepth);
  return sortable;
}

/* ---------- v2 Full 6-DOF Camera, lookAt, Sutherland-Hodgman Clipping & Cel Shading ---------- */

/**
 * Create a right-handed 6-DOF 3D camera (`+Y` world up, `lookAt` basis + optional roll).
 *
 * @param {{
 *   eye?: { x?: number, y?: number, z?: number },
 *   target?: { x?: number, y?: number, z?: number },
 *   up?: { x?: number, y?: number, z?: number },
 *   rollDeg?: number,
 *   fovDeg?: number,
 *   focalLength?: number,
 *   width?: number,
 *   height?: number,
 *   centerX?: number,
 *   centerY?: number,
 *   zNear?: number,
 * }} [opts]
 */
export function createCamera3D(opts = {}) {
  const cfg = safePlainObject(opts);
  const width = Math.max(64, finiteClamp(cfg.width ?? 1080, 64, 7680, 1080));
  const height = Math.max(64, finiteClamp(cfg.height ?? 1920, 64, 7680, 1920));
  const rawEye = safePlainObject(cfg.eye);
  const rawTarget = safePlainObject(cfg.target);
  const rawUp = safePlainObject(cfg.up);

  const eye = {
    x: finiteClamp(rawEye.x ?? 0, -20000, 20000, 0),
    y: finiteClamp(rawEye.y ?? 160, -20000, 20000, 160),
    z: finiteClamp(rawEye.z ?? 560, -20000, 20000, 560),
  };
  const target = {
    x: finiteClamp(rawTarget.x ?? 0, -20000, 20000, 0),
    y: finiteClamp(rawTarget.y ?? 120, -20000, 20000, 120),
    z: finiteClamp(rawTarget.z ?? 0, -20000, 20000, 0),
  };
  const worldUp = vec3Norm(
    {
      x: finiteClamp(rawUp.x ?? 0, -10, 10, 0),
      y: finiteClamp(rawUp.y ?? 1, -10, 10, 1),
      z: finiteClamp(rawUp.z ?? 0, -10, 10, 0),
    },
    { x: 0, y: 1, z: 0 },
  );

  // Camera looks from `eye` toward `target` (+forward in camera space = depth > 0)
  const forward = vec3Norm(vec3Sub(target, eye), { x: 0, y: 0, z: -1 });
  let right = vec3Cross(forward, worldUp);
  if (vec3Len(right) < 1e-4) {
    right = vec3Cross(forward, { x: 0, y: 0, z: 1 });
  }
  right = vec3Norm(right, { x: 1, y: 0, z: 0 });
  let up = vec3Norm(vec3Cross(right, forward), { x: 0, y: 1, z: 0 });

  const rollRad = (finiteClamp(cfg.rollDeg ?? 0, -180, 180, 0) * Math.PI) / 180;
  if (Math.abs(rollRad) > 1e-5) {
    const cr = Math.cos(rollRad);
    const sr = Math.sin(rollRad);
    const r2 = vec3Add(vec3Scale(right, cr), vec3Scale(up, sr));
    const u2 = vec3Sub(vec3Scale(up, cr), vec3Scale(right, sr));
    right = vec3Norm(r2, right);
    up = vec3Norm(u2, up);
  }

  const fovDeg = finiteClamp(cfg.fovDeg ?? 46, 15, 115, 46);
  const defaultFl = (Math.min(width, height) * 0.5) / Math.tan((fovDeg * Math.PI) / 360);
  const focalLength = finiteClamp(cfg.focalLength ?? defaultFl, 160, 8000, defaultFl);
  const zNear = finiteClamp(cfg.zNear ?? Z_NEAR_PLANE, 2, 200, Z_NEAR_PLANE);

  return {
    eye,
    target,
    forward,
    right,
    up,
    fovDeg,
    focalLength,
    zNear,
    width,
    height,
    centerX: finiteClamp(cfg.centerX ?? width * 0.5, 0, width, width * 0.5),
    centerY: finiteClamp(cfg.centerY ?? height * 0.54, 0, height, height * 0.54),
  };
}

/**
 * Transform a world-space 3D point (`+Y` up) into camera space (`z > 0` is in front of camera).
 */
export function worldToCamera3D(pt, cam) {
  const dx = finiteClamp(pt?.x ?? 0, -50000, 50000, 0) - cam.eye.x;
  const dy = finiteClamp(pt?.y ?? 0, -50000, 50000, 0) - cam.eye.y;
  const dz = finiteClamp(pt?.z ?? 0, -50000, 50000, 0) - cam.eye.z;
  return {
    x: dx * cam.right.x + dy * cam.right.y + dz * cam.right.z,
    y: dx * cam.up.x + dy * cam.up.y + dz * cam.up.z,
    z: dx * cam.forward.x + dy * cam.forward.y + dz * cam.forward.z,
  };
}

/**
 * Project a camera-space point (`z >= zNear`) into 2D screen coordinates (`+Y` screen down).
 */
export function projectCameraPoint3D(camPt, cam) {
  const zNear = cam.zNear || Z_NEAR_PLANE;
  const visible = camPt.z >= zNear;
  const safeZ = Math.max(zNear, camPt.z);
  const scale = cam.focalLength / safeZ;
  return {
    x: Number((cam.centerX + camPt.x * scale).toFixed(3)),
    y: Number((cam.centerY - camPt.y * scale).toFixed(3)),
    depth: Number(safeZ.toFixed(3)),
    scale: Number(scale.toFixed(5)),
    visible,
  };
}

/**
 * Full 6-DOF world -> camera -> 2D screen projection.
 */
export function projectPoint6DOF(worldPt, cam) {
  const cp = worldToCamera3D(worldPt, cam);
  return { ...projectCameraPoint3D(cp, cam), cam: cp };
}

/**
 * Sutherland-Hodgman near-plane segment clipper (`z >= zNear`) for 3D bones and wireframe edges.
 * Returns clipped `[a', b']` in camera space, or `null` when fully behind `zNear`.
 */
export function clipSegmentNearPlane(a, b, zNear = Z_NEAR_PLANE) {
  if (!a || !b) return null;
  const zN = Math.max(1, Number(zNear || Z_NEAR_PLANE));
  const aIn = a.z >= zN;
  const bIn = b.z >= zN;
  if (!aIn && !bIn) return null;
  if (aIn && bIn) return [a, b];
  const dz = b.z - a.z;
  if (Math.abs(dz) < 1e-8) return null;
  const t = (zN - a.z) / dz;
  const hit = {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: zN,
  };
  return aIn ? [a, hit] : [hit, b];
}

/**
 * Near-plane segment clipper that also reports the clip parameters `t0`/`t1` along the ORIGINAL
 * segment `a -> b` (`0` = `a`, `1` = `b`), so callers can interpolate per-vertex attributes
 * (radius, W depth, ...) at the clipped endpoints. Returns `null` when fully behind `zNear`.
 */
export function clipSegmentNearPlaneT(a, b, zNear = Z_NEAR_PLANE) {
  const seg = clipSegmentNearPlane(a, b, zNear);
  if (!seg) return null;
  const zN = Math.max(1, Number(zNear || Z_NEAR_PLANE));
  const aIn = a.z >= zN;
  const bIn = b.z >= zN;
  if (aIn && bIn) return { a: seg[0], b: seg[1], t0: 0, t1: 1 };
  const t = (zN - a.z) / (b.z - a.z);
  return aIn ? { a: seg[0], b: seg[1], t0: 0, t1: t } : { a: seg[0], b: seg[1], t0: t, t1: 1 };
}

/**
 * Sutherland-Hodgman near-plane polygon clipper (`z >= zNear`) in camera space.
 * Prevents behind-camera vertex inversion / screen-exploding triangles!
 */
export function clipPolygonNearPlane(camVerts, zNear = Z_NEAR_PLANE) {
  if (!Array.isArray(camVerts) || camVerts.length < 3) return [];
  const zN = Math.max(1, Number(zNear || Z_NEAR_PLANE));
  const out = [];
  const n = camVerts.length;
  for (let i = 0; i < n; i += 1) {
    const cur = camVerts[i];
    const prev = camVerts[(i + n - 1) % n];
    const curIn = cur.z >= zN;
    const prevIn = prev.z >= zN;
    if (curIn !== prevIn) {
      const dz = cur.z - prev.z;
      const t = Math.abs(dz) > 1e-8 ? (zN - prev.z) / dz : 0;
      out.push({
        x: prev.x + (cur.x - prev.x) * t,
        y: prev.y + (cur.y - prev.y) * t,
        z: zN,
      });
    }
    if (curIn) out.push(cur);
  }
  return out.length >= 3 ? out : [];
}

/**
 * Compute normalized outward face normal for a 3D polygon (counter-clockwise winding).
 */
export function computeFaceNormal3D(v0, v1, v2) {
  const e1 = vec3Sub(v1, v0);
  const e2 = vec3Sub(v2, v0);
  return vec3Norm(vec3Cross(e1, e2), { x: 0, y: 1, z: 0 });
}

/**
 * Camera-space back-face culling test (`true` when CCW-wound polygon faces toward the camera).
 * Note: `(right, up, forward)` with `+Z` forward is left-handed (`det = -1`), so
 * `cross(ce1, ce2)` equals `-M * N_world`; a front-facing face (`dot(N_world, eye - v0) > 0`)
 * satisfies `dot(cross(ce1, ce2), camVerts[0]) > 0`.
 */
export function isFaceFrontFacing(camVerts) {
  if (!Array.isArray(camVerts) || camVerts.length < 3) return false;
  const e1 = vec3Sub(camVerts[1], camVerts[0]);
  const e2 = vec3Sub(camVerts[2], camVerts[0]);
  const n = vec3Cross(e1, e2);
  return vec3Dot(n, camVerts[0]) > 0;
}

/**
 * 3-band toon Cel-Shading intensity factor (`shadow: 0.62`, `mid: 0.88`, `lit: 1.12`).
 */
export function computeCelShadeBand(normalWorld, lightDirWorld = { x: -0.45, y: 0.78, z: 0.42 }) {
  const n = vec3Norm(normalWorld, { x: 0, y: 1, z: 0 });
  const l = vec3Norm(lightDirWorld, { x: -0.45, y: 0.78, z: 0.42 });
  const ndl = vec3Dot(n, l);
  if (ndl >= 0.48) return { band: "lit", factor: 1.12, ndl: Number(ndl.toFixed(4)) };
  if (ndl >= -0.08) return { band: "mid", factor: 0.88, ndl: Number(ndl.toFixed(4)) };
  return { band: "shadow", factor: 0.62, ndl: Number(ndl.toFixed(4)) };
}

/**
 * Parse a sanitized CSS color (`#rgb`, `#rrggbb[aa]`, `rgb()`, `rgba()`) into `{ r, g, b, a }`.
 * Returns `null` when the input is not one of the allowlisted forms.
 */
export function parseCssColorRgba(color) {
  const s = sanitizeCssColor(color, null);
  if (!s) return null;
  if (s.startsWith("#")) {
    const h = s.slice(1);
    if (h.length === 3 || h.length === 4) {
      return {
        r: parseInt(h[0] + h[0], 16),
        g: parseInt(h[1] + h[1], 16),
        b: parseInt(h[2] + h[2], 16),
        a: 1,
      };
    }
    if (h.length >= 6) {
      return {
        r: parseInt(h.slice(0, 2), 16),
        g: parseInt(h.slice(2, 4), 16),
        b: parseInt(h.slice(4, 6), 16),
        a: 1,
      };
    }
    return null;
  }
  const m = /^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*([\d.]+)\s*)?\)$/.exec(s);
  if (!m) return null;
  const a = m[4] === undefined ? 1 : finiteClamp(Number(m[4]), 0, 1, 1);
  return { r: Number(m[1]), g: Number(m[2]), b: Number(m[3]), a };
}

/**
 * Pure RGB brightness scaler for 3-band Cel-Shading (0 shadowBlur). Accepts hex, `rgb()` and
 * `rgba()` input; translucent `rgba()` keeps its alpha, everything else returns `#rrggbb`.
 */
export function shadeHexCel(baseHex, factor = 1.0) {
  const rgba = parseCssColorRgba(baseHex) || { r: 51, g: 65, b: 85, a: 1 };
  const f = finiteClamp(factor, 0.2, 1.8, 1.0);
  const byte = (v) => Math.max(0, Math.min(255, Math.round(v)));
  const hex2 = (v) => byte(v).toString(16).padStart(2, "0");
  if (rgba.a < 1) {
    return `rgba(${byte(rgba.r * f)}, ${byte(rgba.g * f)}, ${byte(rgba.b * f)}, ${rgba.a})`;
  }
  return `#${hex2(rgba.r * f)}${hex2(rgba.g * f)}${hex2(rgba.b * f)}`;
}

/* ---------- 8 Bounded Architectural Low-Poly 3D Stages ---------- */

/**
 * Painter ordering for disjoint axis-aligned 3D boxes (`{ min, max }` world AABBs) seen from `eye`.
 * Two disjoint boxes always have a separating axis-aligned plane; the box on the eye's side of that
 * plane can never be hidden by the other one, so it must be drawn later. The resulting partial order
 * is resolved with a deterministic Kahn topological sort (ties: farther box center first, then index;
 * a cycle falls back to the farthest remaining box). Returns box indices in far-to-near draw order.
 *
 * @param {Array<{ min: { x: number, y: number, z: number }, max: { x: number, y: number, z: number } }>} boxes
 * @param {{ x: number, y: number, z: number }} eye
 * @param {{ x: number, y: number, z: number } | null} [forward] camera forward (depth tie-break)
 * @returns {number[]}
 */
export function sortBoxesFarToNear3D(boxes, eye, forward = null) {
  const list = Array.isArray(boxes) ? boxes : [];
  const n = list.length;
  const e = { x: Number(eye?.x) || 0, y: Number(eye?.y) || 0, z: Number(eye?.z) || 0 };
  const fwd = forward && Number.isFinite(Number(forward.x)) ? vec3Norm(forward) : null;
  // Tie-break key: camera depth of the box center when `forward` is known, else Euclidean distance
  const centerDist = list.map((b) => {
    const d = {
      x: (b.min.x + b.max.x) * 0.5 - e.x,
      y: (b.min.y + b.max.y) * 0.5 - e.y,
      z: (b.min.z + b.max.z) * 0.5 - e.z,
    };
    return fwd ? vec3Dot(d, fwd) : Math.hypot(d.x, d.y, d.z);
  });
  const EPS = 1e-6;
  // relation(i, j): -1 => draw i before j, 1 => draw j before i, 0 => independent
  const relation = (i, j) => {
    const a = list[i];
    const b = list[j];
    for (const k of ["x", "y", "z"]) {
      if (a.max[k] <= b.min[k] + EPS) {
        if (e[k] <= a.max[k]) return 1; // eye on a's side => a is nearer
        if (e[k] >= b.min[k]) return -1; // eye on b's side => b is nearer
        return 0; // eye inside the gap: the plane through the eye separates them on screen
      }
      if (b.max[k] <= a.min[k] + EPS) {
        if (e[k] >= a.min[k]) return 1;
        if (e[k] <= b.max[k]) return -1;
        return 0;
      }
    }
    // Interpenetrating boxes: farther center first
    return centerDist[i] >= centerDist[j] ? -1 : 1;
  };
  const indeg = Array.from({ length: n }, () => 0);
  const succ = Array.from({ length: n }, () => []);
  for (let i = 0; i < n; i += 1) {
    for (let j = i + 1; j < n; j += 1) {
      const r = relation(i, j);
      if (r < 0) {
        succ[i].push(j);
        indeg[j] += 1;
      } else if (r > 0) {
        succ[j].push(i);
        indeg[i] += 1;
      }
    }
  }
  const done = Array.from({ length: n }, () => false);
  const order = [];
  const better = (a, b) => centerDist[a] > centerDist[b] || (centerDist[a] === centerDist[b] && a < b);
  while (order.length < n) {
    let pick = -1;
    for (let i = 0; i < n; i += 1) {
      if (!done[i] && indeg[i] === 0 && (pick < 0 || better(i, pick))) pick = i;
    }
    if (pick < 0) {
      // Cycle (cannot happen for disjoint AABBs in practice): break it with the farthest box
      for (let i = 0; i < n; i += 1) {
        if (!done[i] && (pick < 0 || better(i, pick))) pick = i;
      }
    }
    done[pick] = true;
    order.push(pick);
    for (const s of succ[pick]) indeg[s] -= 1;
  }
  return order;
}

const STAGE_TILE_SIZE = 120;
const DEFAULT_STAGE_LIGHT_DIR = Object.freeze({ x: -0.45, y: 0.78, z: 0.42 });

/**
 * Compute tight axis-aligned world bounding box `{ min, max }` over a list of 3D points.
 * @param {Array<{ x: number, y: number, z: number }>} pts
 */
function computePointsAABB(pts) {
  const min = { x: Infinity, y: Infinity, z: Infinity };
  const max = { x: -Infinity, y: -Infinity, z: -Infinity };
  for (let i = 0; i < pts.length; i += 1) {
    const p = pts[i];
    if (p.x < min.x) min.x = p.x;
    if (p.y < min.y) min.y = p.y;
    if (p.z < min.z) min.z = p.z;
    if (p.x > max.x) max.x = p.x;
    if (p.y > max.y) max.y = p.y;
    if (p.z > max.z) max.z = p.z;
  }
  return { min, max };
}

/**
 * Build a convex low-poly 3D prism mesh (triangular/rectangular/hexagonal/octagonal columns,
 * tapered pedestals, or slanted console ramps) with verified CCW outward winding.
 *
 * @param {{
 *   cx?: number, cy?: number, cz?: number,
 *   rx?: number, rz?: number, height?: number,
 *   sides?: number, yawDeg?: number,
 *   topScale?: number, slopeX?: number, slopeZ?: number,
 *   color?: string, topColor?: string | null, bottomColor?: string | null,
 * }} [opts]
 */
export function makePrismMesh(opts = {}) {
  const cfg = safePlainObject(opts);
  const cx = finiteClamp(cfg.cx ?? 0, -20000, 20000, 0);
  const cy = finiteClamp(cfg.cy ?? 60, -20000, 20000, 60);
  const cz = finiteClamp(cfg.cz ?? 0, -20000, 20000, 0);
  const rx = finiteClamp(cfg.rx ?? 40, 2, 4000, 40);
  const rz = finiteClamp(cfg.rz ?? rx, 2, 4000, rx);
  const height = finiteClamp(cfg.height ?? 120, 2, 4000, 120);
  const sides = Math.round(finiteClamp(cfg.sides ?? 8, 3, 12, 8));
  const yawRad = (finiteClamp(cfg.yawDeg ?? 0, -360, 360, 0) * Math.PI) / 180;
  const topScale = finiteClamp(cfg.topScale ?? 1.0, 0.25, 1.5, 1.0);
  const rawSlopeX = finiteClamp(cfg.slopeX ?? 0, -1.5, 1.5, 0);
  const rawSlopeZ = finiteClamp(cfg.slopeZ ?? 0, -1.5, 1.5, 0);
  // Keep sloped top plane strictly planar and strictly above the bottom cap
  const maxTilt = Math.abs(rawSlopeX) * rx + Math.abs(rawSlopeZ) * rz;
  const tiltGuard = maxTilt > height * 0.45 ? (height * 0.45) / maxTilt : 1;
  const slopeX = rawSlopeX * tiltGuard;
  const slopeZ = rawSlopeZ * tiltGuard;

  const sideColor = sanitizeCssColor(cfg.color, "#334155");
  const topColor = sanitizeCssColor(cfg.topColor, sideColor);
  const bottomColor = sanitizeCssColor(cfg.bottomColor, sideColor);

  const yBot = cy - height * 0.5;
  const yTop = cy + height * 0.5;
  const bot = [];
  const top = [];
  const hasTaper = Math.abs(topScale - 1) > 1e-4;
  const hasSlope = Math.abs(slopeX) > 1e-4 || Math.abs(slopeZ) > 1e-4;

  for (let i = 0; i < sides; i += 1) {
    const theta = yawRad + (i / sides) * Math.PI * 2;
    const dx = rx * Math.cos(theta);
    const dz = -rz * Math.sin(theta);
    bot.push({ x: cx + dx, y: yBot, z: cz + dz });
    const tdx = dx * topScale;
    const tdz = dz * topScale;
    top.push({
      x: cx + tdx,
      y: yTop + slopeX * tdx + slopeZ * tdz,
      z: cz + tdz,
    });
  }

  const polys = [];
  // Side faces (CCW outward)
  for (let i = 0; i < sides; i += 1) {
    const next = (i + 1) % sides;
    if (hasTaper && hasSlope) {
      // Split warped frustum+slope side into two strictly planar CCW triangles
      polys.push({ pts: [bot[i], bot[next], top[next]], color: sideColor });
      polys.push({ pts: [bot[i], top[next], top[i]], color: sideColor });
    } else {
      polys.push({ pts: [bot[i], bot[next], top[next], top[i]], color: sideColor });
    }
  }
  // Top cap (+Y outward CCW) and bottom cap (-Y outward CCW)
  polys.push({ pts: [...top], color: topColor });
  polys.push({ pts: [...bot].reverse(), color: bottomColor });

  const aabb = computePointsAABB([...bot, ...top]);
  return {
    min: aabb.min,
    max: aabb.max,
    polys,
    vertexCount: sides * 2,
  };
}

/**
 * Build a 3D architectural billboard quad (angled holographic display, window frame, or
 * floating data board) with crisp rim framing and optional double-sided outward winding.
 *
 * @param {{
 *   cx?: number, cy?: number, cz?: number,
 *   width?: number, height?: number,
 *   yawDeg?: number, pitchDeg?: number,
 *   color?: string, backColor?: string, rimColor?: string,
 *   doubleSided?: boolean, emissive?: boolean,
 * }} [opts]
 */
export function makeBillboardQuad3D(opts = {}) {
  const cfg = safePlainObject(opts);
  const cx = finiteClamp(cfg.cx ?? 0, -20000, 20000, 0);
  const cy = finiteClamp(cfg.cy ?? 160, -20000, 20000, 160);
  const cz = finiteClamp(cfg.cz ?? -180, -20000, 20000, -180);
  const hw = finiteClamp(cfg.width ?? 140, 4, 4000, 140) * 0.5;
  const hh = finiteClamp(cfg.height ?? 90, 4, 4000, 90) * 0.5;
  const yawRad = (finiteClamp(cfg.yawDeg ?? 0, -360, 360, 0) * Math.PI) / 180;
  const pitchRad = (finiteClamp(cfg.pitchDeg ?? 0, -85, 85, 0) * Math.PI) / 180;
  const frontColor = sanitizeCssColor(cfg.color, "#0c4a6e");
  const backColor = sanitizeCssColor(cfg.backColor, "#0f172a");
  const rimColor = sanitizeCssColor(cfg.rimColor, "#38bdf8");
  const doubleSided = cfg.doubleSided !== false;
  const emissive = cfg.emissive !== false;

  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);
  const cyaw = Math.cos(yawRad);
  const syaw = Math.sin(yawRad);

  const localPts = [
    { x: -hw, y: -hh, z: 0 }, // 0 bottom-left
    { x: hw, y: -hh, z: 0 }, // 1 bottom-right
    { x: hw, y: hh, z: 0 }, // 2 top-right
    { x: -hw, y: hh, z: 0 }, // 3 top-left
  ];
  const worldPts = localPts.map((p) => {
    const py = p.y * cp - p.z * sp;
    const pz = p.y * sp + p.z * cp;
    return {
      x: cx + p.x * cyaw + pz * syaw,
      y: cy + py,
      z: cz - p.x * syaw + pz * cyaw,
    };
  });

  const polys = [
    {
      pts: [worldPts[0], worldPts[1], worldPts[2], worldPts[3]],
      color: frontColor,
      rimColor,
      isBillboard: true,
      emissive,
    },
  ];
  if (doubleSided) {
    polys.push({
      pts: [worldPts[3], worldPts[2], worldPts[1], worldPts[0]],
      color: backColor,
      rimColor,
      isBillboard: true,
      emissive: false,
    });
  }

  const aabb = computePointsAABB(worldPts);
  return {
    min: aabb.min,
    max: aabb.max,
    polys,
    vertexCount: 4,
  };
}

/**
 * Axis-aligned low-poly box whose faces are subdivided into `<= tileSize` tiles (keeps every
 * projected polygon small, so near-plane clipping and per-face depth sorting stay stable).
 */
function makeBoxMesh(cx, cy, cz, sx, sy, sz, color, tileSize = STAGE_TILE_SIZE) {
  const hx = sx * 0.5;
  const hy = sy * 0.5;
  const hz = sz * 0.5;
  const c = [
    { x: cx - hx, y: cy - hy, z: cz - hz }, // 0 back-bottom-left
    { x: cx + hx, y: cy - hy, z: cz - hz }, // 1 back-bottom-right
    { x: cx + hx, y: cy + hy, z: cz - hz }, // 2 back-top-right
    { x: cx - hx, y: cy + hy, z: cz - hz }, // 3 back-top-left
    { x: cx - hx, y: cy - hy, z: cz + hz }, // 4 front-bottom-left
    { x: cx + hx, y: cy - hy, z: cz + hz }, // 5 front-bottom-right
    { x: cx + hx, y: cy + hy, z: cz + hz }, // 6 front-top-right
    { x: cx - hx, y: cy + hy, z: cz + hz }, // 7 front-top-left
  ];
  // Counter-clockwise outward winding for right-handed (+Y up, +Z toward viewer)
  const quads = [
    [4, 5, 6, 7], // front (+Z)
    [1, 0, 3, 2], // back (-Z)
    [7, 6, 2, 3], // top (+Y)
    [0, 1, 5, 4], // bottom (-Y)
    [5, 1, 2, 6], // right (+X)
    [0, 4, 7, 3], // left (-X)
  ];
  const lerp3 = (p, q, t) => ({ x: p.x + (q.x - p.x) * t, y: p.y + (q.y - p.y) * t, z: p.z + (q.z - p.z) * t });
  const polys = [];
  let vertexCount = 0;
  for (const [i0, i1, i2, i3] of quads) {
    const c0 = c[i0];
    const c1 = c[i1];
    const c2 = c[i2];
    const c3 = c[i3];
    const nu = Math.max(1, Math.min(6, Math.ceil(vec3Len(vec3Sub(c1, c0)) / tileSize - 1e-9)));
    const nv = Math.max(1, Math.min(6, Math.ceil(vec3Len(vec3Sub(c3, c0)) / tileSize - 1e-9)));
    vertexCount += (nu + 1) * (nv + 1);
    const at = (u, v) => lerp3(lerp3(c0, c1, u), lerp3(c3, c2, u), v);
    for (let iv = 0; iv < nv; iv += 1) {
      for (let iu = 0; iu < nu; iu += 1) {
        const u0 = iu / nu;
        const u1 = (iu + 1) / nu;
        const v0 = iv / nv;
        const v1 = (iv + 1) / nv;
        polys.push({ pts: [at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)], color });
      }
    }
  }
  return {
    min: { x: cx - hx, y: cy - hy, z: cz - hz },
    max: { x: cx + hx, y: cy + hy, z: cz + hz },
    polys,
    vertexCount,
  };
}

/**
 * Stage box layouts (`[cx, cy, cz, sx, sy, sz, color]`). Every pair of boxes is disjoint (touching
 * faces allowed): bars/mics sit ON their pedestal/desk, walls abut instead of interpenetrating.
 */
function stageBoxSpecs(stageId, accentColor, primaryColor) {
  if (stageId === "podcast_couch_3d") {
    return [
      [0, 32, -136, 278, 64, 98, "#334155"], // couch base   x[-139,139] y[0,64]   z[-185,-87]
      [0, 101, -172, 278, 74, 26, "#1e293b"], // backrest   x[-139,139] y[64,138] z[-185,-159]
      [-152, 46.5, -136, 26, 93, 98, "#475569"], // left arm  x[-165,-139]
      [152, 46.5, -136, 26, 93, 98, "#475569"], // right arm x[139,165]
      [0, 26, 120, 210, 52, 76, "#7c2d12"], // coffee desk  y[0,52]
      [-55, 64, 120, 18, 24, 18, accentColor], // mic stand L (on the desk top y=52)
      [55, 64, 120, 18, 24, 18, primaryColor], // mic stand R
    ];
  }
  if (stageId === "city_block_3d") {
    return [
      [-230, 140, -240, 110, 280, 110, "#1e293b"],
      [-95, 200, -290, 120, 400, 120, "#0f172a"],
      [95, 170, -270, 115, 340, 115, "#1e3a5f"],
      [235, 120, -220, 105, 240, 105, "#334155"],
      [0, 22, -140, 480, 44, 48, accentColor], // glowing skyline plinth, in front of the towers
    ];
  }
  if (stageId === "chart_arena_3d") {
    const specs = [[0, 8, -165, 450, 16, 110, "#1e293b"]]; // arena pedestal y[0,16]
    const heights = [75, 125, 105, 185, 245];
    for (let i = 0; i < heights.length; i += 1) {
      const bh = heights[i];
      const col = i === heights.length - 1 ? accentColor : primaryColor;
      specs.push([(i - 2) * 86, 16 + bh * 0.5, -165, 56, bh, 56, col]); // bar ON the pedestal
    }
    return specs;
  }
  // `room_3d`: architectural studio corner with plinths & floating desk
  return [
    [0, 140, -240, 540, 280, 16, "#1e293b"], // back wall  z[-248,-232]
    [-268, 140, -36, 16, 280, 392, "#0f172a"], // left wall z[-232,160] (abuts the back wall)
    [-160, 44, -155, 92, 88, 72, primaryColor], // studio pedestal
    [155, 62, -165, 108, 124, 62, accentColor], // accent shelf block
  ];
}

function buildArchitecturalStageObjects(stageId, accentColor, primaryColor, tileSize) {
  if (stageId === "cyber_lab_3d") {
    return [
      // Twin angled server monolith racks (left/right, disjoint X from center)
      makePrismMesh({
        cx: -210, cy: 125, cz: -170, rx: 50, rz: 40, height: 250, sides: 4, yawDeg: 22,
        color: "#0f172a", topColor: primaryColor,
      }),
      makePrismMesh({
        cx: 210, cy: 125, cz: -170, rx: 50, rz: 40, height: 250, sides: 4, yawDeg: -22,
        color: "#0f172a", topColor: primaryColor,
      }),
      // Central octagonal holo-pedestal (y: [0, 64])
      makePrismMesh({
        cx: 0, cy: 32, cz: -185, rx: 74, rz: 64, height: 64, sides: 8, topScale: 0.86,
        color: "#1e293b", topColor: primaryColor,
      }),
      // Glowing floating viewport billboard strictly above pedestal (y: [109, 221])
      makeBillboardQuad3D({
        cx: 0, cy: 165, cz: -185, width: 170, height: 112, yawDeg: 0,
        color: "#0c4a6e", backColor: "#0f172a", rimColor: primaryColor, doubleSided: true, emissive: true,
      }),
      // Tall octagonal energy pillar strictly behind racks & pedestal (z: [-329, -261])
      makePrismMesh({
        cx: 0, cy: 160, cz: -295, rx: 34, rz: 34, height: 320, sides: 8,
        color: accentColor, topColor: "#fef08a",
      }),
      // Twin front data plinths cleanly in front of racks (z: [-87, -43])
      makeBoxMesh(-210, 24, -65, 72, 48, 44, "#1e293b", tileSize),
      makeBoxMesh(210, 24, -65, 72, 48, 44, "#1e293b", tileSize),
    ];
  }
  if (stageId === "courtroom_3d") {
    return [
      // Elevated judge dais (y: [0, 48]) & bench desk sitting on top (y: [48, 124])
      makeBoxMesh(0, 24, -225, 290, 48, 96, "#451a03", tileSize),
      makeBoxMesh(0, 86, -225, 250, 76, 68, "#78350f", tileSize),
      // Twin fluted octagonal classical columns strictly flanking the dais (|x| in [173, 237])
      makePrismMesh({
        cx: -205, cy: 130, cz: -225, rx: 32, rz: 32, height: 260, sides: 8,
        color: "#e2e8f0", topColor: "#cbd5e1",
      }),
      makePrismMesh({
        cx: 205, cy: 130, cz: -225, rx: 32, rz: 32, height: 260, sides: 8,
        color: "#e2e8f0", topColor: "#cbd5e1",
      }),
      // Architectural arch lintel resting atop columns (y: [260, 304]) + pediment crown (y: [304, 328])
      makeBoxMesh(0, 282, -225, 496, 44, 72, "#cbd5e1", tileSize),
      makeBoxMesh(0, 316, -225, 360, 24, 60, accentColor, tileSize),
      // Central witness podium strictly in front of the judge dais (z: [-147, -83])
      makePrismMesh({
        cx: 0, cy: 48, cz: -115, rx: 46, rz: 38, height: 96, sides: 4, yawDeg: 45, slopeZ: -0.18,
        color: "#92400e", topColor: primaryColor,
      }),
    ];
  }
  if (stageId === "bio_dome_3d") {
    return [
      // Terraced stepped octagonal floor plinths (y: [0, 18] and y: [18, 36])
      makePrismMesh({
        cx: 0, cy: 9, cz: -185, rx: 250, rz: 105, height: 18, sides: 8,
        color: "#0f766e", topColor: "#14b8a6",
      }),
      makePrismMesh({
        cx: 0, cy: 27, cz: -185, rx: 170, rz: 80, height: 18, sides: 8,
        color: "#115e59", topColor: "#2dd4bf",
      }),
      // Central sloped hexagonal lab console resting on upper plinth (y: [36, 121])
      makePrismMesh({
        cx: 0, cy: 75, cz: -185, rx: 64, rz: 48, height: 78, sides: 6, slopeZ: -0.15,
        color: "#1e293b", topColor: primaryColor,
      }),
      // Twin tapered hexagonal greenhouse arch pillars on lower plinth (|x| in [182, 234], y: [18, 278])
      makePrismMesh({
        cx: -208, cy: 148, cz: -185, rx: 26, rz: 26, height: 260, sides: 6, topScale: 0.7,
        color: "#0d9488", topColor: accentColor,
      }),
      makePrismMesh({
        cx: 208, cy: 148, cz: -185, rx: 26, rz: 26, height: 260, sides: 6, topScale: 0.7,
        color: "#0d9488", topColor: accentColor,
      }),
      // Greenhouse crown arch beam resting atop pillars (y: [278, 304])
      makeBoxMesh(0, 291, -185, 444, 26, 44, "#14b8a6", tileSize),
      // Twin angled floating bio-display screens cleanly between pillars & console (y: [139, 217])
      makeBillboardQuad3D({
        cx: -124, cy: 178, cz: -170, width: 96, height: 78, yawDeg: 24,
        color: "#064e3b", backColor: "#0f172a", rimColor: primaryColor, doubleSided: true, emissive: true,
      }),
      makeBillboardQuad3D({
        cx: 124, cy: 178, cz: -170, width: 96, height: 78, yawDeg: -24,
        color: "#064e3b", backColor: "#0f172a", rimColor: accentColor, doubleSided: true, emissive: true,
      }),
    ];
  }
  if (stageId === "space_bridge_3d") {
    return [
      // Panoramic orbital viewport billboard (y: [96, 260], z: -265)
      makeBillboardQuad3D({
        cx: 0, cy: 178, cz: -265, width: 390, height: 164, yawDeg: 0,
        color: "#020617", backColor: "#0f172a", rimColor: primaryColor, doubleSided: true, emissive: true,
      }),
      // Viewport lower bulkhead wall (y: [0, 96])
      makeBoxMesh(0, 48, -265, 420, 96, 28, "#1e293b", tileSize),
      // Twin viewport structural ribs strictly flanking bulkhead & viewport (|x| in [210, 246])
      makeBoxMesh(-228, 130, -265, 36, 260, 40, "#334155", tileSize),
      makeBoxMesh(228, 130, -265, 36, 260, 40, "#334155", tileSize),
      // Overhead bridge beam resting cleanly atop ribs & viewport (y: [260, 298])
      makeBoxMesh(0, 279, -265, 512, 38, 52, "#0f172a", tileSize),
      // Central angled starship command console strictly in front of back bulkhead
      makePrismMesh({
        cx: 0, cy: 44, cz: -155, rx: 84, rz: 42, height: 88, sides: 4, yawDeg: 45, slopeZ: -0.22,
        color: "#1e293b", topColor: accentColor,
      }),
      // Left & right tactical prism consoles flanking the command console
      makePrismMesh({
        cx: -185, cy: 48, cz: -145, rx: 64, rz: 44, height: 96, sides: 4, yawDeg: 25, slopeZ: -0.2,
        color: "#0f172a", topColor: primaryColor,
      }),
      makePrismMesh({
        cx: 185, cy: 48, cz: -145, rx: 64, rz: 44, height: 96, sides: 4, yawDeg: -25, slopeZ: -0.2,
        color: "#0f172a", topColor: primaryColor,
      }),
    ];
  }
  return null;
}

function buildStageGeometry3D(stageId, accentColor = "#f59e0b", primaryColor = "#38bdf8") {
  const isArchStage =
    stageId === "cyber_lab_3d" ||
    stageId === "courtroom_3d" ||
    stageId === "bio_dome_3d" ||
    stageId === "space_bridge_3d";
  const maxStageFaces = isArchStage ? Math.min(160, LIMITS.MAX_3D_FACES) : LIMITS.MAX_3D_FACES;
  const maxStageVerts = isArchStage ? Math.min(320, LIMITS.MAX_3D_VERTS) : LIMITS.MAX_3D_VERTS;
  const specs = isArchStage ? null : stageBoxSpecs(stageId, accentColor, primaryColor);

  // Tile as finely as the LIMITS.MAX_3D_VERTS / MAX_3D_FACES budget allows
  let tile = STAGE_TILE_SIZE;
  for (let attempt = 0; attempt < 8; attempt += 1) {
    const objects = isArchStage
      ? buildArchitecturalStageObjects(stageId, accentColor, primaryColor, tile)
      : specs.map((sp) => makeBoxMesh(...sp, tile));
    const faceCount = objects.reduce((n, o) => n + o.polys.length, 0);
    const vertexCount = objects.reduce((n, o) => n + o.vertexCount, 0);
    if (faceCount <= maxStageFaces && vertexCount <= maxStageVerts) {
      return { objects, faceCount, vertexCount };
    }
    tile *= 1.5;
  }
  const objects = isArchStage
    ? buildArchitecturalStageObjects(stageId, accentColor, primaryColor, 1e9)
    : specs.map((sp) => makeBoxMesh(...sp, 1e9));
  return {
    objects,
    faceCount: objects.reduce((n, o) => n + o.polys.length, 0),
    vertexCount: objects.reduce((n, o) => n + o.vertexCount, 0),
  };
}

function resolveStageLightDir(opts) {
  if (opts.lightDir && typeof opts.lightDir === "object") {
    return vec3Norm(opts.lightDir, DEFAULT_STAGE_LIGHT_DIR);
  }
  const deg = Number(opts.lighting?.keyAngleDeg);
  if (Number.isFinite(deg)) {
    const a = (finiteClamp(deg, -180, 180, -38) * Math.PI) / 180;
    return vec3Norm({ x: Math.cos(a), y: -Math.sin(a), z: 0.42 }, DEFAULT_STAGE_LIGHT_DIR);
  }
  return DEFAULT_STAGE_LIGHT_DIR;
}

/**
 * Build the depth-ordered draw list of one of the 8 low-poly 3D stages: back-face culled, near-plane
 * clipped, cel-shaded tiles (with optional dynamic `lighting_rig` direction & Beer-Lambert Oklab
 * aerial-perspective depth haze) grouped per object; objects ordered far-to-near with
 * `sortBoxesFarToNear3D` (optionally together with external `proxies` `{ id, min, max }` such as
 * 3D actors), and tiles ordered far-to-near inside each object. Returns `null` for unknown stages.
 */
export function buildStage3DDrawList(stageId, cam, opts = {}) {
  const key = safeString(stageId, "").toLowerCase();
  if (!cam || !SUPPORTED_STAGES_3D.includes(key)) return null;
  const accent = sanitizeCssColor(opts.accentColor, "#f59e0b");
  const primary = sanitizeCssColor(opts.primaryColor, "#38bdf8");
  const lightDir = resolveStageLightDir(opts);
  const hazeHex = sanitizeCssColor(opts.hazeColor ?? opts.lighting?.hazeHex, null);
  const rawHazeDensity = opts.hazeDensity ?? opts.lighting?.hazeDensity;
  const hazeDensity =
    hazeHex && rawHazeDensity !== undefined && Number.isFinite(Number(rawHazeDensity))
      ? finiteClamp(rawHazeDensity, 0, 0.02, 0)
      : 0;
  const applyDepthHaze = Boolean(hazeHex && hazeHex.startsWith("#") && hazeDensity > 0);
  const geom = buildStageGeometry3D(key, accent, primary);

  const objects = geom.objects.map((obj, objIndex) => {
    const polys = [];
    for (const poly of obj.polys) {
      const cv = poly.pts.map((p) => worldToCamera3D(p, cam));
      if (!isFaceFrontFacing(cv)) continue;
      const clipped = clipPolygonNearPlane(cv, cam.zNear);
      if (clipped.length < 3) continue;
      const normalW = computeFaceNormal3D(poly.pts[0], poly.pts[1], poly.pts[2]);
      const cel = computeCelShadeBand(normalW, lightDir);
      const avgDepth = clipped.reduce((s, p) => s + p.z, 0) / clipped.length;
      let fill = shadeHexCel(poly.color, poly.emissive ? 1.08 : cel.factor);
      if (applyDepthHaze && fill.startsWith("#")) {
        const hazeAlpha = computeBeerLambertHaze(avgDepth, hazeDensity);
        if (hazeAlpha > 0.001) {
          fill = mixOklabHex(fill, hazeHex, hazeAlpha * 0.55);
        }
      }
      polys.push({
        cam: clipped,
        proj: clipped.map((p) => projectCameraPoint3D(p, cam)),
        avgDepth,
        fill,
        rimColor: poly.rimColor || null,
        isBillboard: Boolean(poly.isBillboard),
        objIndex,
      });
    }
    polys.sort((a, b) => b.avgDepth - a.avgDepth);
    return { kind: "stage", index: objIndex, min: obj.min, max: obj.max, polys };
  });

  const proxies = (Array.isArray(opts.proxies) ? opts.proxies : [])
    .filter((p) => p && p.min && p.max)
    .map((p) => ({ kind: "proxy", id: p.id, min: p.min, max: p.max, ref: p }));
  const all = [...objects, ...proxies];
  const order = sortBoxesFarToNear3D(all, cam.eye, cam.forward).map((i) => all[i]);
  return {
    stageId: key,
    order,
    faceCount: objects.reduce((n, o) => n + o.polys.length, 0),
    vertexCount: geom.vertexCount,
  };
}

function drawStageFloorGrid3D(ctx, cam, gridColor) {
  ctx.strokeStyle = gridColor;
  ctx.lineWidth = 1.5;
  const gridHalf = 360;
  const gridStep = 60;
  for (let g = -gridHalf; g <= gridHalf; g += gridStep) {
    const segZ = clipSegmentNearPlane(
      worldToCamera3D({ x: g, y: 0, z: -gridHalf }, cam),
      worldToCamera3D({ x: g, y: 0, z: gridHalf }, cam),
      cam.zNear,
    );
    if (segZ) {
      const a = projectCameraPoint3D(segZ[0], cam);
      const b = projectCameraPoint3D(segZ[1], cam);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    const segX = clipSegmentNearPlane(
      worldToCamera3D({ x: -gridHalf, y: 0, z: g }, cam),
      worldToCamera3D({ x: gridHalf, y: 0, z: g }, cam),
      cam.zNear,
    );
    if (segX) {
      const a = projectCameraPoint3D(segX[0], cam);
      const b = projectCameraPoint3D(segX[1], cam);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }
}

function drawStagePolys3D(ctx, polys, inkColor) {
  ctx.lineJoin = "round";
  for (const poly of polys) {
    ctx.fillStyle = poly.fill;
    ctx.strokeStyle = poly.isBillboard && poly.rimColor ? poly.rimColor : inkColor;
    ctx.lineWidth = poly.isBillboard ? 3 : 2;
    ctx.beginPath();
    ctx.moveTo(poly.proj[0].x, poly.proj[0].y);
    for (let i = 1; i < poly.proj.length; i += 1) {
      ctx.lineTo(poly.proj[i].x, poly.proj[i].y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Crisp inner architectural rim line for holographic / display billboards (0 shadowBlur)
    if (poly.isBillboard && poly.rimColor && poly.proj.length >= 3) {
      let cx = 0;
      let cy = 0;
      for (let i = 0; i < poly.proj.length; i += 1) {
        cx += poly.proj[i].x;
        cy += poly.proj[i].y;
      }
      cx /= poly.proj.length;
      cy /= poly.proj.length;
      const inset = 0.08;
      ctx.strokeStyle = poly.rimColor;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = 0; i < poly.proj.length; i += 1) {
        const px = poly.proj[i].x + (cx - poly.proj[i].x) * inset;
        const py = poly.proj[i].y + (cy - poly.proj[i].y) * inset;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.stroke();
    }
  }
}

/**
 * Render one of the 4 low-poly 3D stages with perspective floor grid, Sutherland-Hodgman near-plane
 * clipping, back-face culling, per-object Painter sorting, and 3-band Cel-Shading (0 shadowBlur,
 * 0 Math.random).
 *
 * Optional depth interleaving: `opts.proxies = [{ id, min, max, draw(ctx) }]` are world AABBs of
 * other 3D entities (actors, polytopes); they are depth-sorted together with the stage boxes and
 * their `draw` callback is invoked at the right position. `opts.phase` selects a slice of that
 * single ordering: `"all"` (default), `"behind"` (floor + boxes before the first proxy, proxies
 * NOT drawn) or `"rest"` (everything from the first proxy on, no floor).
 */
export function renderStage3D(ctx, stageId, cam, opts = {}) {
  const plan = ctx ? buildStage3DDrawList(stageId, cam, opts) : null;
  if (!ctx || !plan) {
    return { rendered: false, stageId: null, faceCount: 0, vertexCount: 0 };
  }
  const phase = safeString(opts.phase, "all").toLowerCase();
  const gridColor = sanitizeCssColor(
    opts.gridColor,
    opts.isDarkBg === false ? "rgba(15, 23, 42, 0.16)" : "rgba(56, 189, 248, 0.22)",
  );
  const inkColor = sanitizeCssColor(opts.inkColor, "#0f172a");
  const firstProxy = plan.order.findIndex((it) => it.kind === "proxy");
  const cut = firstProxy < 0 ? plan.order.length : firstProxy;
  const items =
    phase === "behind" ? plan.order.slice(0, cut) : phase === "rest" ? plan.order.slice(cut) : plan.order;

  ctx.save();
  // 1. Clipped 3D perspective ground floor grid on y = 0 (always the farthest layer)
  if (phase !== "rest") drawStageFloorGrid3D(ctx, cam, gridColor);
  // 2. Boxes (and proxies) far-to-near; tiles far-to-near inside each box
  let drawnFaces = 0;
  const proxyOrder = [];
  for (const item of items) {
    if (item.kind === "stage") {
      drawStagePolys3D(ctx, item.polys, inkColor);
      drawnFaces += item.polys.length;
    } else {
      proxyOrder.push(item.id);
      if (phase !== "behind" && typeof item.ref.draw === "function") {
        ctx.restore();
        item.ref.draw(ctx);
        ctx.save();
      }
    }
  }
  ctx.restore();

  return {
    rendered: true,
    stageId: plan.stageId,
    faceCount: drawnFaces,
    vertexCount: plan.vertexCount,
    proxyOrder,
    sequence: items.map((it) => (it.kind === "stage" ? `stage:${it.index}` : `proxy:${it.id}`)),
  };
}
