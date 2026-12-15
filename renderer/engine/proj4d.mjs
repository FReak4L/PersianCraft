/**
 * Pure-Math `SO(4)` 4D Polytope Engine (`proj4d.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4 §4 Axis 4 + v4.3 §23 (`PR C3a`):
 *   - Exact 6-plane `SO(4)` rotation (`XY`, `XZ`, `XW`, `YZ`, `YW`, `ZW`)
 *   - Safe stereographic `4D -> 3D` projection + `proj3d.mjs` 6-DOF near-plane clipped `3D -> 2D`
 *   - Strictly bounded by `LIMITS.MAX_4D_VERTS` (64), `LIMITS.MAX_4D_EDGES` (128), `LIMITS.MAX_4D_FACES` (64)
 *   - 4 presets: `tesseract_8cell`, `pentachoron_5cell`, `hexadecachoron_16cell`, `hypergrid_ai_embedding`
 *   - Zero `Math.random`, zero `shadowBlur`, 100% deterministic Seek Parity
 */

import {
  clipSegmentNearPlaneT,
  createCamera3D,
  parseCssColorRgba,
  projectCameraPoint3D,
  worldToCamera3D,
} from "./proj3d.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";

export const SUPPORTED_POLYTOPES_4D = Object.freeze([
  "tesseract_8cell",
  "pentachoron_5cell",
  "hexadecachoron_16cell",
  "hypergrid_ai_embedding",
]);

/**
 * Rotate a 4D point `(x, y, z, w)` through all 6 orthogonal `SO(4)` rotation planes (radians).
 */
export function rotate4DPoint(pt, angles = {}) {
  let x = finiteClamp(pt?.x ?? 0, -100, 100, 0);
  let y = finiteClamp(pt?.y ?? 0, -100, 100, 0);
  let z = finiteClamp(pt?.z ?? 0, -100, 100, 0);
  let w = finiteClamp(pt?.w ?? 0, -100, 100, 0);

  const rot2 = (a, b, theta) => {
    if (!theta) return [a, b];
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    return [a * c - b * s, a * s + b * c];
  };

  [x, y] = rot2(x, y, Number(angles.xy || 0));
  [x, z] = rot2(x, z, Number(angles.xz || 0));
  [x, w] = rot2(x, w, Number(angles.xw || 0));
  [y, z] = rot2(y, z, Number(angles.yz || 0));
  [y, w] = rot2(y, w, Number(angles.yw || 0));
  [z, w] = rot2(z, w, Number(angles.zw || 0));

  return { x, y, z, w };
}

/**
 * Stereographically project a 4D point into 3D world space scaled by `radius3D`.
 */
export function project4DTo3D(pt4, wDist = 2.8, radius3D = 110, offset3D = { x: 0, y: 150, z: 0 }) {
  const wd = finiteClamp(wDist, 1.4, 12.0, 2.8);
  const rad = finiteClamp(radius3D, 16, 600, 110);
  const denom = Math.max(0.45, wd - pt4.w);
  const wScale = wd / denom;
  return {
    x: (offset3D?.x ?? 0) + pt4.x * wScale * rad,
    y: (offset3D?.y ?? 150) + pt4.y * wScale * rad,
    z: (offset3D?.z ?? 0) + pt4.z * wScale * rad,
    w: pt4.w,
    wScale: Number(wScale.toFixed(4)),
  };
}

/**
 * Build canonical bounded vertex + edge geometry for any of the 4 supported 4D polytopes.
 */
export function buildPolytope4DGeometry(rawPresetId) {
  const presetId = safeString(rawPresetId, "tesseract_8cell").toLowerCase();
  const vertices = [];
  const edges = [];

  if (presetId === "pentachoron_5cell") {
    const s = 1 / Math.sqrt(5);
    vertices.push(
      { x: 1, y: 1, z: 1, w: -s },
      { x: 1, y: -1, z: -1, w: -s },
      { x: -1, y: 1, z: -1, w: -s },
      { x: -1, y: -1, z: 1, w: -s },
      { x: 0, y: 0, z: 0, w: 4 * s },
    );
    for (let i = 0; i < vertices.length; i += 1) {
      for (let j = i + 1; j < vertices.length; j += 1) {
        edges.push([i, j]);
      }
    }
  } else if (presetId === "hexadecachoron_16cell") {
    // 8 vertices on +-axes in 4D, 24 edges connecting non-opposite vertices
    vertices.push(
      { x: 1.35, y: 0, z: 0, w: 0 },
      { x: -1.35, y: 0, z: 0, w: 0 },
      { x: 0, y: 1.35, z: 0, w: 0 },
      { x: 0, y: -1.35, z: 0, w: 0 },
      { x: 0, y: 0, z: 1.35, w: 0 },
      { x: 0, y: 0, z: -1.35, w: 0 },
      { x: 0, y: 0, z: 0, w: 1.35 },
      { x: 0, y: 0, z: 0, w: -1.35 },
    );
    for (let i = 0; i < vertices.length; i += 1) {
      for (let j = i + 1; j < vertices.length; j += 1) {
        if (Math.floor(i / 2) !== Math.floor(j / 2)) {
          edges.push([i, j]);
        }
      }
    }
  } else if (presetId === "hypergrid_ai_embedding") {
    // 27-node 3x3x3 semantic embedding lattice lifted into W via sinusoidal manifold (54 edges <= 128)
    const idxOf = (ix, iy, iz) => ix * 9 + iy * 3 + iz;
    for (let ix = 0; ix < 3; ix += 1) {
      for (let iy = 0; iy < 3; iy += 1) {
        for (let iz = 0; iz < 3; iz += 1) {
          const x = (ix - 1) * 0.85;
          const y = (iy - 1) * 0.85;
          const z = (iz - 1) * 0.85;
          const w = Math.sin((ix + iy - iz) * 0.9) * 0.72;
          vertices.push({ x, y, z, w });
        }
      }
    }
    for (let ix = 0; ix < 3; ix += 1) {
      for (let iy = 0; iy < 3; iy += 1) {
        for (let iz = 0; iz < 3; iz += 1) {
          const a = idxOf(ix, iy, iz);
          if (ix + 1 < 3) edges.push([a, idxOf(ix + 1, iy, iz)]);
          if (iy + 1 < 3) edges.push([a, idxOf(ix, iy + 1, iz)]);
          if (iz + 1 < 3) edges.push([a, idxOf(ix, iy, iz + 1)]);
        }
      }
    }
  } else {
    // `tesseract_8cell`: 16 vertices (+-1,+-1,+-1,+-1), 32 edges (Hamming distance 1)
    for (let m = 0; m < 16; m += 1) {
      vertices.push({
        x: m & 1 ? 1 : -1,
        y: m & 2 ? 1 : -1,
        z: m & 4 ? 1 : -1,
        w: m & 8 ? 1 : -1,
      });
    }
    for (let i = 0; i < 16; i += 1) {
      for (let bit = 0; bit < 4; bit += 1) {
        const j = i ^ (1 << bit);
        if (j > i) edges.push([i, j]);
      }
    }
  }

  return {
    preset: SUPPORTED_POLYTOPES_4D.includes(presetId) ? presetId : "tesseract_8cell",
    vertices: vertices.slice(0, LIMITS.MAX_4D_VERTS),
    edges: edges.slice(0, LIMITS.MAX_4D_EDGES),
  };
}

/**
 * Mix two hex colors along normalized `t` in `[0, 1]` for W-axis depth cueing (0 shadowBlur).
 */
function lerpHex4D(hexA, hexB, t) {
  const parse = (h) => {
    const c = parseCssColorRgba(h);
    return c ? [c.r, c.g, c.b] : [56, 189, 248];
  };
  const a = parse(hexA);
  const b = parse(hexB);
  const u = finiteClamp(t, 0, 1, 0.5);
  const toH = (v) => Math.max(0, Math.min(255, Math.round(v))).toString(16).padStart(2, "0");
  return `#${toH(a[0] + (b[0] - a[0]) * u)}${toH(a[1] + (b[1] - a[1]) * u)}${toH(a[2] + (b[2] - a[2]) * u)}`;
}

/**
 * Render a deterministic `SO(4)` 4D polytope projected through a 6-DOF 3D camera onto Canvas2D.
 */
export function renderPolytope4D(ctx, cfg = {}, cam3D = null, opts = {}) {
  const c = safePlainObject(cfg);
  const width = Math.max(64, finiteClamp(opts.width ?? 1080, 64, 7680, 1080));
  const height = Math.max(64, finiteClamp(opts.height ?? 1920, 64, 7680, 1920));
  const timeSec = finiteClamp(opts.timeMs ?? c.timeMs ?? 0, 0, 3_600_000, 0) / 1000;
  const speed = finiteClamp(c.speed ?? 0.85, 0, 5.0, 0.85);

  const geom = buildPolytope4DGeometry(c.preset ?? c.polytope ?? "tesseract_8cell");
  const cam =
    cam3D ||
    createCamera3D({
      eye: { x: 0, y: 150, z: 540 },
      target: { x: 0, y: 150, z: 0 },
      width,
      height,
    });
  const radius3D = finiteClamp(c.radius ?? 96, 20, 420, 96);
  const center3D = {
    x: finiteClamp(c.world_x ?? 0, -2000, 2000, 0),
    y: finiteClamp(c.world_y ?? 165, -2000, 2000, 165),
    z: finiteClamp(c.world_z ?? 0, -2000, 2000, 0),
  };
  const angles = {
    xw: finiteClamp(c.xw_rad ?? timeSec * speed * 1.05, -1000, 1000, 0),
    yw: finiteClamp(c.yw_rad ?? timeSec * speed * 0.68, -1000, 1000, 0),
    zw: finiteClamp(c.zw_rad ?? timeSec * speed * 0.42, -1000, 1000, 0),
    xz: finiteClamp(c.xz_rad ?? timeSec * speed * 0.55, -1000, 1000, 0),
    xy: finiteClamp(c.xy_rad ?? 0, -1000, 1000, 0),
    yz: finiteClamp(c.yz_rad ?? 0.22, -1000, 1000, 0.22),
  };

  const wDist = finiteClamp(c.w_dist ?? 2.9, 1.6, 10.0, 2.9);
  const colorNear = sanitizeCssColor(c.color_near ?? c.primary_color, "#38bdf8");
  const colorFar = sanitizeCssColor(c.color_far ?? c.accent_color, "#f59e0b");

  const pts3D = geom.vertices.map((v4) => {
    const rot = rotate4DPoint(v4, angles);
    return project4DTo3D(rot, wDist, radius3D, center3D);
  });
  const camPts = pts3D.map((p3) => ({ ...worldToCamera3D(p3, cam), w: p3.w, wScale: p3.wScale }));

  // Build Painter-sorted edges
  const drawEdges = [];
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  for (const [i, j] of geom.edges) {
    const ca = camPts[i];
    const cb = camPts[j];
    const clipped = clipSegmentNearPlaneT(ca, cb, cam.zNear);
    if (!clipped) continue;
    const pa = projectCameraPoint3D(clipped.a, cam);
    const pb = projectCameraPoint3D(clipped.b, cam);
    minX = Math.min(minX, pa.x, pb.x);
    maxX = Math.max(maxX, pa.x, pb.x);
    minY = Math.min(minY, pa.y, pb.y);
    maxY = Math.max(maxY, pa.y, pb.y);
    const avgZ = (clipped.a.z + clipped.b.z) * 0.5;
    // W depth interpolated at the clip parameters (not the unclipped endpoints)
    const wA = ca.w + (cb.w - ca.w) * clipped.t0;
    const wB = ca.w + (cb.w - ca.w) * clipped.t1;
    const avgW = (wA + wB) * 0.5;
    const wNorm = finiteClamp((avgW + 1.4) / 2.8, 0, 1, 0.5);
    drawEdges.push({
      pa,
      pb,
      avgZ,
      wNorm,
      color: lerpHex4D(colorFar, colorNear, wNorm),
      lineW: Number(finiteClamp(1.6 + wNorm * 2.8, 1.2, 5.5, 2.4).toFixed(2)),
    });
  }
  drawEdges.sort((a, b) => b.avgZ - a.avgZ);

  if (ctx && typeof ctx.beginPath === "function") {
    ctx.save();
    ctx.lineCap = "round";
    for (const e of drawEdges) {
      ctx.strokeStyle = e.color;
      ctx.lineWidth = e.lineW;
      ctx.beginPath();
      ctx.moveTo(e.pa.x, e.pa.y);
      ctx.lineTo(e.pb.x, e.pb.y);
      ctx.stroke();
    }
    // Crisp vertex nodes sorted far-to-near
    const drawNodes = camPts
      .filter((p) => p.z >= cam.zNear)
      .map((p) => ({
        proj: projectCameraPoint3D(p, cam),
        z: p.z,
        wNorm: finiteClamp((p.w + 1.4) / 2.8, 0, 1, 0.5),
      }))
      .sort((a, b) => b.z - a.z);
    for (const nd of drawNodes) {
      ctx.fillStyle = lerpHex4D(colorFar, colorNear, nd.wNorm);
      const nr = finiteClamp(2.8 + nd.wNorm * 3.8, 2.2, 8.0, 4.0);
      ctx.beginPath();
      ctx.arc(nd.proj.x, nd.proj.y, nr, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  // Viewport-clamped bounds: a fully-behind polytope is invisible with zero-area bounds, and a
  // partly-behind one can never report exploded (off-screen) bounds to auras / balloons.
  const clampX = (v) => Number(finiteClamp(v, 0, width, width * 0.5).toFixed(2));
  const clampY = (v) => Number(finiteClamp(v, 0, height, height * 0.5).toFixed(2));
  const visible = drawEdges.length > 0;
  const centerCam = worldToCamera3D(center3D, cam);
  const centerRaw = projectCameraPoint3D(centerCam, cam);
  let bounds;
  let centerProj;
  if (visible) {
    const bx0 = clampX(minX);
    const bx1 = clampX(maxX);
    const by0 = clampY(minY);
    const by1 = clampY(maxY);
    bounds = {
      x: bx0,
      y: by0,
      width: Number(Math.max(1, bx1 - bx0).toFixed(2)),
      height: Number(Math.max(1, by1 - by0).toFixed(2)),
    };
    centerProj = centerRaw.visible
      ? { x: clampX(centerRaw.x), y: clampY(centerRaw.y) }
      : { x: bounds.x + bounds.width * 0.5, y: bounds.y + bounds.height * 0.5 };
  } else {
    centerProj = { x: clampX(centerRaw.x), y: clampY(centerRaw.y) };
    bounds = { x: centerProj.x, y: centerProj.y, width: 0, height: 0 };
  }

  const wMin = { x: Infinity, y: Infinity, z: Infinity };
  const wMax = { x: -Infinity, y: -Infinity, z: -Infinity };
  for (const p of pts3D) {
    for (const k of ["x", "y", "z"]) {
      wMin[k] = Math.min(wMin[k], p[k]);
      wMax[k] = Math.max(wMax[k], p[k]);
    }
  }
  const r2 = (v) => Number(v.toFixed(2));
  const worldBounds3D =
    pts3D.length > 0
      ? {
          min: { x: r2(wMin.x), y: r2(wMin.y), z: r2(wMin.z) },
          max: { x: r2(wMax.x), y: r2(wMax.y), z: r2(wMax.z) },
        }
      : null;

  return {
    rendered: Boolean(ctx && visible),
    visible,
    worldBounds3D,
    preset: geom.preset,
    vertexCount: geom.vertices.length,
    edgeCount: drawEdges.length,
    center2D: { x: centerProj.x, y: centerProj.y },
    radius2D: Number((Math.max(bounds.width, bounds.height) * 0.5).toFixed(2)),
    bounds,
  };
}
