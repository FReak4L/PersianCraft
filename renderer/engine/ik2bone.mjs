/**
 * Exact 2-bone analytical Inverse Kinematics solver for 2D puppet arms and hands.
 * Guarantees exact bone lengths (len1, len2) and clean reach clamping.
 */

/**
 * Clamp a scalar to [min, max].
 * @param {number} val
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
function clamp(val, min, max) {
  return Math.min(Math.max(val, min), max);
}

/**
 * Solve exact 2-bone analytical IK in 2D space.
 *
 * Coordinate convention:
 * - `angle1Rad`: world-space angle of bone 1 (root -> elbow) in radians.
 * - `angle2Rad`: relative joint angle of bone 2 from bone 1 (so forearm world angle is angle1Rad + angle2Rad).
 * - `bendDir`: +1 or -1 controlling elbow bend orientation relative to root->target ray.
 *
 * @param {object} params
 * @param {{ x: number, y: number }} params.root
 * @param {{ x: number, y: number }} params.target
 * @param {number} params.len1
 * @param {number} params.len2
 * @param {number} [params.bendDir=1]
 * @returns {{
 *   elbow: { x: number, y: number },
 *   end: { x: number, y: number },
 *   angle1Rad: number,
 *   angle2Rad: number,
 *   clamped: boolean
 * }}
 */
export function solveTwoBoneIK({ root, target, len1, len2, bendDir = 1 }) {
  if (!root || !target) {
    throw new TypeError("root and target must be { x, y } objects");
  }
  if (!Number.isFinite(len1) || len1 <= 0 || !Number.isFinite(len2) || len2 <= 0) {
    throw new RangeError("len1 and len2 must be positive finite numbers");
  }

  const dir = bendDir >= 0 ? 1 : -1;
  const dx = target.x - root.x;
  const dy = target.y - root.y;
  const rawDist = Math.hypot(dx, dy);

  const maxReach = len1 + len2;
  const minReach = Math.abs(len1 - len2);
  const clamped = rawDist > maxReach || rawDist < minReach;
  const dist = clamp(rawDist, minReach, maxReach);

  const baseAngle = rawDist > 1e-9 ? Math.atan2(dy, dx) : 0;

  // Exact degenerate fold when target coincides with root and len1 === len2
  if (dist <= 1e-9) {
    const angle1Rad = baseAngle;
    const angle2Rad = dir * Math.PI;
    const elbow = {
      x: root.x + Math.cos(angle1Rad) * len1,
      y: root.y + Math.sin(angle1Rad) * len1,
    };
    const end = {
      x: elbow.x + Math.cos(angle1Rad + angle2Rad) * len2,
      y: elbow.y + Math.sin(angle1Rad + angle2Rad) * len2,
    };
    return { elbow, end, angle1Rad, angle2Rad, clamped };
  }

  // Law of cosines for shoulder angle offset `alpha` and interior elbow angle `beta`
  const cosAlpha = clamp((len1 * len1 + dist * dist - len2 * len2) / (2 * len1 * dist), -1, 1);
  const alpha = Math.acos(cosAlpha);

  const cosBeta = clamp((len1 * len1 + len2 * len2 - dist * dist) / (2 * len1 * len2), -1, 1);
  const beta = Math.acos(cosBeta);

  const angle1Rad = baseAngle + dir * alpha;
  const angle2Rad = -dir * (Math.PI - beta);

  const elbow = {
    x: root.x + Math.cos(angle1Rad) * len1,
    y: root.y + Math.sin(angle1Rad) * len1,
  };

  const forearmAngle = angle1Rad + angle2Rad;
  const end = {
    x: elbow.x + Math.cos(forearmAngle) * len2,
    y: elbow.y + Math.sin(forearmAngle) * len2,
  };

  return {
    elbow,
    end,
    angle1Rad,
    angle2Rad,
    clamped,
  };
}
