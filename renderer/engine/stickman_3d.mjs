/**
 * True 3D Stickman Rig Engine (`stickman_3d.mjs`, Pure ESM, 0 deps).
 *
 * Implements Master Plan v4.3 §23 (`PR C3a`):
 *   - 14 kinematic 3D joints + 3 rigid sockets in real right-handed 3D world space `(x, y, z)` (`+Y` up, `y=0` floor)
 *   - Analytical O(1) 3D two-bone inverse kinematics (`solveTwoBoneIK3D`)
 *   - Tapered 3D cylindrical capsules with Sutherland-Hodgman near-plane clipping & camera-relative Painter Z-sorting
 *   - Spherical head with directional shading + automatic back-face face culling (`dot(headForward, toCam) > 0.12`)
 *   - Planar ground shadow projected onto `y = 0`
 *   - 4D Onion-Skin Echoes (`<= 3`, zero offscreen buffers) + full 10-anchor `EntityRigInterface` compatibility
 *   - Zero `Math.random`, zero `shadowBlur`, 100% deterministic Seek Parity
 */

import {
  clipSegmentNearPlaneT,
  createCamera3D,
  projectCameraPoint3D,
  shadeHexCel,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Len,
  vec3Norm,
  vec3Scale,
  vec3Sub,
  worldToCamera3D,
} from "./proj3d.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString, sanitizeCssColor } from "./safe_props.mjs";
import { VISEME_TARGETS } from "./mouth_acting.mjs";

export const STICKMAN_3D_JOINTS = Object.freeze([
  "pelvis",
  "spine",
  "chest",
  "neck",
  "head",
  "lShoulder",
  "lElbow",
  "lWrist",
  "rShoulder",
  "rElbow",
  "rWrist",
  "lHip",
  "lKnee",
  "lFoot",
  "rHip",
  "rKnee",
  "rFoot",
]);

export const SUPPORTED_3D_POSES = Object.freeze([
  "confident_stand",
  "point_forward",
  "power_pose",
  "walk_cycle_3d",
  "eureka_jump",
  "martial_guard",
  "hero_landing",
  "desk_slam_3d",
  "mic_drop_3d",
  "shock_recoil_3d",
  "thinking_chin_3d",
  "whisper_lean_3d",
  "triumph_arms_3d",
  "facepalm_3d",
]);

export const SUPPORTED_3D_PROPS = Object.freeze([
  "laser_pointer",
  "gold_coin",
  "holo_tablet",
  "energy_orb",
  "mic_3d",
  "briefcase_3d",
]);

const POSE_2D_TO_3D_MAP = Object.freeze({
  // Direct 2D pose & acting-macro mappings
  stamp_slam: "desk_slam_3d",
  desk_slam: "desk_slam_3d",
  desk_lean: "desk_slam_3d",
  desk_lean_forward: "desk_slam_3d",
  type_laptop: "desk_slam_3d",
  typing_laptop: "desk_slam_3d",
  desk_open_ledger: "desk_slam_3d",
  open_ledger: "desk_slam_3d",
  mic_drop: "mic_drop_3d",
  hands_on_head: "shock_recoil_3d",
  hands_on_head_panic: "shock_recoil_3d",
  shock_recoil: "shock_recoil_3d",
  shrug: "shock_recoil_3d",
  shrug_confused: "shock_recoil_3d",
  thinking_chin: "thinking_chin_3d",
  hold_phone: "thinking_chin_3d",
  holding_phone: "thinking_chin_3d",
  drink_coffee: "thinking_chin_3d",
  whisper_cup: "whisper_lean_3d",
  whisper_lean: "whisper_lean_3d",
  bow_respect: "whisper_lean_3d",
  cheer_arms_up: "triumph_arms_3d",
  celebrate_arms_up: "triumph_arms_3d",
  celebrate_both_up: "triumph_arms_3d",
  jump_celebrate: "triumph_arms_3d",
  megaphone_shout: "triumph_arms_3d",
  lift_heavy: "triumph_arms_3d",
  facepalm: "facepalm_3d",
  slumped_exhausted: "facepalm_3d",
  explain_point: "point_forward",
  explain_point_right: "point_forward",
  explain_point_left: "point_forward",
  presenting_chart: "point_forward",
  write_board: "point_forward",
  chart_gesture: "point_forward",
  thumbs_up: "point_forward",
  thumbs_up_proud: "point_forward",
  wave_hello: "point_forward",
  handshake: "point_forward",
  spotlight_reveal: "point_forward",
  dramatic_reveal: "point_forward",
  arms_crossed: "power_pose",
  arms_crossed_smug: "power_pose",
  stand_wide_power: "power_pose",
  confident_hands_hips: "power_pose",
  walk: "walk_cycle_3d",
  run: "walk_cycle_3d",
  walk_cycle: "walk_cycle_3d",
  sprint_dash: "walk_cycle_3d",
  sneak_tiptoe: "walk_cycle_3d",
  point_up_eureka: "eureka_jump",
  idea_eureka: "eureka_jump",
  eureka: "eureka_jump",
  jump_midair: "eureka_jump",
  high_five: "eureka_jump",
  shield_block: "martial_guard",
  guard_brace: "martial_guard",
  golf_swing: "martial_guard",
  crouch_hide: "hero_landing",
  kneel: "hero_landing",
  jump_anticipation: "hero_landing",
  stumble_trip: "hero_landing",
  sit_floor_meditate: "hero_landing",
  carry_box: "power_pose",
  idle_confident: "confident_stand",
  explain_open: "confident_stand",
  stand_confident: "confident_stand",
  sit_chair: "confident_stand",
  sit_desk: "confident_stand",
  lean_wall: "confident_stand",
});

/**
 * Map any 2D pose, acting-macro upper/lower pose, or composite `"lower+upper"` name onto
 * one of the 14 canonical 3D kinematic poses so all acting macros animate `stickman_3d`.
 *
 * @param {unknown} poseName
 * @returns {string}
 */
export function map2DPoseTo3DPose(poseName) {
  const raw = safeString(poseName, "confident_stand").toLowerCase();
  if (SUPPORTED_3D_POSES.includes(raw)) {
    return raw;
  }
  if (Object.hasOwn(POSE_2D_TO_3D_MAP, raw)) {
    return POSE_2D_TO_3D_MAP[raw];
  }
  if (raw.includes("+")) {
    const [low, up] = raw.split("+", 2);
    const upMapped = up ? map2DPoseTo3DPose(up) : "confident_stand";
    const lowMapped = low ? map2DPoseTo3DPose(low) : "confident_stand";
    if (upMapped !== "confident_stand") {
      return upMapped;
    }
    return lowMapped;
  }
  return "confident_stand";
}

/**
 * Analytical O(1) 3D two-bone inverse kinematics solver using the Law of Cosines + pole vector.
 * Never produces NaN even on zero-length or fully over-extended targets.
 *
 * @param {{ x: number, y: number, z: number }} root
 * @param {{ x: number, y: number, z: number }} target
 * @param {number} len1
 * @param {number} len2
 * @param {{ x: number, y: number, z: number }} [poleDir]
 */
export function solveTwoBoneIK3D(root, target, len1, len2, poleDir = { x: 0, y: 0, z: 1 }) {
  const l1 = Math.max(1, finiteClamp(len1, 1, 2000, 48));
  const l2 = Math.max(1, finiteClamp(len2, 1, 2000, 44));
  const toTarget = vec3Sub(target, root);
  const rawDist = vec3Len(toTarget);
  const minDist = Math.max(1e-3, Math.abs(l1 - l2) + 0.5);
  const maxDist = l1 + l2 - 0.25;
  const dist = finiteClamp(rawDist, minDist, maxDist, (l1 + l2) * 0.8);
  const dir = vec3Norm(toTarget, { x: 0, y: -1, z: 0 });

  // Law of cosines for shoulder/hip angle
  const cosA = finiteClamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1, 0);
  const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));

  // Orthogonalize pole direction against bone axis
  const poleNorm = vec3Norm(poleDir, { x: 0, y: 0, z: 1 });
  const proj = vec3Scale(dir, vec3Dot(poleNorm, dir));
  let bendAxis = vec3Sub(poleNorm, proj);
  if (vec3Len(bendAxis) < 1e-4) {
    bendAxis = vec3Cross(dir, Math.abs(dir.y) < 0.9 ? { x: 0, y: 1, z: 0 } : { x: 1, y: 0, z: 0 });
  }
  bendAxis = vec3Norm(bendAxis, { x: 0, y: 0, z: 1 });

  const mid = vec3Add(
    root,
    vec3Add(vec3Scale(dir, l1 * cosA), vec3Scale(bendAxis, l1 * sinA)),
  );
  const end = vec3Add(root, vec3Scale(dir, dist));
  return { root, mid, end, clampedDist: dist };
}

/**
 * Rotate a 3D point around the Y axis by `yawRad` around `(originX, originZ)`.
 */
function rotateYPoint(pt, yawRad, ox = 0, oz = 0) {
  if (!yawRad) return pt;
  const c = Math.cos(yawRad);
  const s = Math.sin(yawRad);
  const dx = pt.x - ox;
  const dz = pt.z - oz;
  return {
    x: ox + dx * c + dz * s,
    y: pt.y,
    z: oz - dx * s + dz * c,
  };
}

/**
 * Compute raw pre-IK 3D limb/torso target offsets for any of the 14 canonical 3D poses.
 * Evaluating targets before 2-bone IK allows smooth `poseA -> poseB` blending with 100% rigid bone lengths.
 *
 * @param {string} poseName
 * @param {number} u
 * @param {number} timeSec
 */
function computePose3DTargets(poseName, u, timeSec) {
  let pelvisY = u * 2.48;
  let leanZ = u * 0.06;
  let leanX = 0;

  let lFootTgt = { x: -u * 0.44, y: 0, z: u * 0.04 };
  let rFootTgt = { x: u * 0.44, y: 0, z: -u * 0.04 };
  let lHandTgt = { x: -u * 0.92, y: u * 2.38, z: u * 0.34 };
  let rHandTgt = { x: u * 0.92, y: u * 2.52, z: u * 0.48 };
  let headYawOffset = 0;

  if (poseName === "point_forward") {
    const wave = Math.sin(timeSec * 3.6) * u * 0.14;
    rHandTgt = { x: u * 1.48, y: u * 3.88 + wave, z: u * 1.02 };
    lHandTgt = { x: -u * 0.96, y: u * 2.48 - wave * 0.4, z: u * 0.24 };
    leanZ = u * 0.16;
  } else if (poseName === "power_pose") {
    lFootTgt = { x: -u * 0.65, y: 0, z: u * 0.1 };
    rFootTgt = { x: u * 0.65, y: 0, z: -u * 0.1 };
    lHandTgt = { x: -u * 0.72, y: u * 2.65, z: u * 0.25 };
    rHandTgt = { x: u * 0.72, y: u * 2.65, z: u * 0.25 };
  } else if (poseName === "walk_cycle_3d") {
    const phase = timeSec * 5.2;
    const stride = Math.sin(phase);
    const liftL = Math.max(0, Math.cos(phase));
    const liftR = Math.max(0, -Math.cos(phase));
    pelvisY = u * 2.42 + Math.abs(stride) * u * 0.1;
    lFootTgt = { x: -u * 0.34, y: liftL * u * 0.42, z: stride * u * 0.95 };
    rFootTgt = { x: u * 0.34, y: liftR * u * 0.42, z: -stride * u * 0.95 };
    lHandTgt = { x: -u * 0.78, y: u * 2.45 + Math.abs(stride) * u * 0.16, z: -stride * u * 0.85 };
    rHandTgt = { x: u * 0.78, y: u * 2.45 + Math.abs(stride) * u * 0.16, z: stride * u * 0.85 };
    leanZ = u * 0.16;
  } else if (poseName === "eureka_jump") {
    const hop = Math.abs(Math.sin(timeSec * 3.4));
    pelvisY = u * 2.75 + hop * u * 0.72;
    lFootTgt = { x: -u * 0.52, y: hop * u * 0.65, z: -u * 0.28 };
    rFootTgt = { x: u * 0.52, y: hop * u * 0.85, z: u * 0.32 };
    lHandTgt = { x: -u * 1.48, y: pelvisY + u * 2.35, z: u * 0.14 };
    rHandTgt = { x: u * 1.48, y: pelvisY + u * 2.48, z: u * 0.18 };
  } else if (poseName === "martial_guard") {
    pelvisY = u * 2.15;
    lFootTgt = { x: -u * 0.75, y: 0, z: u * 0.55 };
    rFootTgt = { x: u * 0.65, y: 0, z: -u * 0.55 };
    lHandTgt = { x: -u * 0.35, y: u * 3.35, z: u * 1.25 };
    rHandTgt = { x: u * 0.55, y: u * 2.95, z: u * 0.85 };
    leanX = -u * 0.14;
    headYawOffset = 0.25;
  } else if (poseName === "hero_landing") {
    pelvisY = u * 1.48;
    lFootTgt = { x: -u * 0.68, y: 0, z: u * 0.65 };
    rFootTgt = { x: u * 0.62, y: 0, z: -u * 0.72 };
    rHandTgt = { x: u * 0.42, y: u * 0.15, z: u * 0.95 };
    lHandTgt = { x: -u * 1.18, y: u * 2.15, z: -u * 0.48 };
    leanZ = u * 0.45;
  } else if (poseName === "desk_slam_3d") {
    pelvisY = u * 2.22;
    leanZ = u * 0.42;
    leanX = u * 0.08;
    lFootTgt = { x: -u * 0.56, y: 0, z: -u * 0.16 };
    rFootTgt = { x: u * 0.54, y: 0, z: u * 0.24 };
    lHandTgt = { x: -u * 0.84, y: u * 2.48, z: u * 0.88 };
    rHandTgt = { x: u * 0.52, y: u * 2.05, z: u * 1.15 };
    headYawOffset = 0.06;
  } else if (poseName === "mic_drop_3d") {
    pelvisY = u * 2.46;
    leanZ = -u * 0.18;
    leanX = -u * 0.1;
    lFootTgt = { x: -u * 0.5, y: 0, z: u * 0.12 };
    rFootTgt = { x: u * 0.52, y: 0, z: -u * 0.12 };
    lHandTgt = { x: -u * 0.66, y: u * 2.55, z: u * 0.18 };
    rHandTgt = { x: u * 1.48, y: u * 3.55 + Math.sin(timeSec * 2.8) * u * 0.06, z: u * 0.72 };
    headYawOffset = -0.18;
  } else if (poseName === "shock_recoil_3d") {
    pelvisY = u * 2.24;
    leanZ = -u * 0.32;
    lFootTgt = { x: -u * 0.72, y: 0, z: u * 0.34 };
    rFootTgt = { x: u * 0.68, y: 0, z: -u * 0.24 };
    lHandTgt = { x: -u * 0.82, y: u * 4.48, z: u * 0.22 };
    rHandTgt = { x: u * 0.82, y: u * 4.48, z: u * 0.22 };
  } else if (poseName === "thinking_chin_3d") {
    pelvisY = u * 2.46;
    leanZ = u * 0.08;
    leanX = -u * 0.05;
    lFootTgt = { x: -u * 0.42, y: 0, z: u * 0.06 };
    rFootTgt = { x: u * 0.46, y: 0, z: -u * 0.08 };
    lHandTgt = { x: u * 0.26, y: u * 3.12, z: u * 0.52 };
    rHandTgt = { x: u * 0.12, y: u * 4.22, z: u * 0.62 };
    headYawOffset = -0.14;
  } else if (poseName === "whisper_lean_3d") {
    pelvisY = u * 2.34;
    leanZ = u * 0.48;
    leanX = u * 0.08;
    lFootTgt = { x: -u * 0.48, y: 0, z: -u * 0.22 };
    rFootTgt = { x: u * 0.5, y: 0, z: u * 0.26 };
    lHandTgt = { x: -u * 0.86, y: u * 2.52, z: u * 0.32 };
    rHandTgt = { x: u * 0.36, y: u * 4.26, z: u * 1.02 };
    headYawOffset = 0.12;
  } else if (poseName === "triumph_arms_3d") {
    const pump = Math.abs(Math.sin(timeSec * 3.8));
    pelvisY = u * 2.58 + pump * u * 0.48;
    leanZ = -u * 0.08;
    lFootTgt = { x: -u * 0.56, y: pump * u * 0.42, z: -u * 0.14 };
    rFootTgt = { x: u * 0.56, y: pump * u * 0.42, z: u * 0.14 };
    lHandTgt = { x: -u * 1.52, y: pelvisY + u * 2.68 + pump * u * 0.2, z: u * 0.14 };
    rHandTgt = { x: u * 1.52, y: pelvisY + u * 2.68 + pump * u * 0.2, z: u * 0.14 };
  } else if (poseName === "facepalm_3d") {
    pelvisY = u * 2.36;
    leanZ = u * 0.26;
    leanX = -u * 0.08;
    lFootTgt = { x: -u * 0.44, y: 0, z: u * 0.02 };
    rFootTgt = { x: u * 0.44, y: 0, z: -u * 0.04 };
    lHandTgt = { x: -u * 0.78, y: u * 2.28, z: u * 0.24 };
    rHandTgt = { x: u * 0.04, y: u * 4.62, z: u * 0.76 };
    headYawOffset = 0.18;
  }

  return { pelvisY, leanX, leanZ, lFootTgt, rFootTgt, lHandTgt, rHandTgt, headYawOffset };
}

function lerpScalar(a, b, t) {
  return a + (b - a) * t;
}

function lerpVec3(a, b, t) {
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    z: a.z + (b.z - a.z) * t,
  };
}

/**
 * Evaluate the full 14-joint + 3-socket 3D skeleton at `timeMs` (pure stateless `f(t)`).
 * Supports smooth pre-IK `poseA -> poseB` interpolation (`poseBlend` in `[0, 1]`) so all
 * limb lengths stay strictly rigid with zero stretching.
 */
export function evaluateStickman3DSkeleton(actorCfg = {}, evalCtx = {}) {
  const cfg = safePlainObject(actorCfg);
  const timeSec = finiteClamp(evalCtx.timeMs ?? evalCtx.localTimeMs ?? 0, 0, 3_600_000, 0) / 1000;
  const bodyScale = finiteClamp(cfg.scale ?? 1.0, 0.45, 2.0, 1.0);
  const u = 38 * bodyScale; // 1 head-radius unit in 3D world coords
  const wx = finiteClamp(cfg.world_x ?? 0, -2000, 2000, 0);
  const wz = finiteClamp(cfg.world_z ?? 0, -2000, 2000, 0);
  // 2D `facing: left|right` maps to a 3/4 turn when no explicit `yaw_deg` is authored
  const facing = safeString(cfg.facing, "").toLowerCase();
  const facingYawDeg = facing === "left" ? -40 : facing === "right" ? 40 : 0;
  const yawRad = (finiteClamp(cfg.yaw_deg ?? facingYawDeg, -360, 360, facingYawDeg) * Math.PI) / 180;

  const rawPose = safeString(cfg.pose_3d ?? cfg.pose ?? cfg.upper_pose, "confident_stand").toLowerCase();
  let poseName = map2DPoseTo3DPose(rawPose);
  const emotion = safeString(cfg.emotion, "confident").toLowerCase();

  // Subtle living breathing
  const breath = Math.sin(timeSec * 2.2) * u * 0.055;

  // Optional smooth 3D pose-to-pose interpolation (`poseA -> poseB` at `poseBlend` in [0, 1])
  const rawPoseA = evalCtx.poseA ?? cfg.pose_a ?? cfg.poseA ?? null;
  const rawPoseB = evalCtx.poseB ?? cfg.pose_b ?? cfg.poseB ?? null;
  const rawBlend = evalCtx.poseBlend ?? cfg.pose_blend ?? cfg.poseBlend;
  const hasBlend =
    rawPoseA !== null &&
    rawPoseA !== undefined &&
    rawBlend !== undefined &&
    rawBlend !== null &&
    Number.isFinite(Number(rawBlend));

  let targets;
  if (hasBlend) {
    const resolvedA = map2DPoseTo3DPose(rawPoseA);
    const resolvedB = rawPoseB ? map2DPoseTo3DPose(rawPoseB) : poseName;
    const blend = finiteClamp(rawBlend, 0, 1, 1);
    poseName = resolvedB;
    if (resolvedA === resolvedB || blend >= 0.9999) {
      targets = computePose3DTargets(resolvedB, u, timeSec);
    } else if (blend <= 0.0001) {
      targets = computePose3DTargets(resolvedA, u, timeSec);
    } else {
      const tA = computePose3DTargets(resolvedA, u, timeSec);
      const tB = computePose3DTargets(resolvedB, u, timeSec);
      targets = {
        pelvisY: lerpScalar(tA.pelvisY, tB.pelvisY, blend),
        leanX: lerpScalar(tA.leanX, tB.leanX, blend),
        leanZ: lerpScalar(tA.leanZ, tB.leanZ, blend),
        lFootTgt: lerpVec3(tA.lFootTgt, tB.lFootTgt, blend),
        rFootTgt: lerpVec3(tA.rFootTgt, tB.rFootTgt, blend),
        lHandTgt: lerpVec3(tA.lHandTgt, tB.lHandTgt, blend),
        rHandTgt: lerpVec3(tA.rHandTgt, tB.rHandTgt, blend),
        headYawOffset: lerpScalar(tA.headYawOffset, tB.headYawOffset, blend),
      };
    }
  } else {
    targets = computePose3DTargets(poseName, u, timeSec);
  }

  const { pelvisY, leanX, leanZ, lFootTgt, rFootTgt, lHandTgt, rHandTgt, headYawOffset } = targets;

  const thighLen = u * 1.28;
  const shinLen = u * 1.26;
  const upperArmLen = u * 1.05;
  const foreArmLen = u * 0.98;

  // Keep planted feet on the floor: lower the pelvis whenever a foot target is out of leg reach
  // (prevents the over-extended IK leg from lifting a planted foot off `y = 0`).
  const legReach = thighLen + shinLen - 0.25 - u * 0.03;
  let pelvisBaseY = pelvisY;
  for (const [tgt, side] of [[lFootTgt, -1], [rFootTgt, 1]]) {
    const dx = tgt.x - (leanX * 0.3 + side * u * 0.34);
    const dz = tgt.z;
    const horiz2 = dx * dx + dz * dz;
    if (horiz2 < legReach * legReach) {
      const maxHipY = Math.max(0, tgt.y) + Math.sqrt(legReach * legReach - horiz2);
      pelvisBaseY = Math.min(pelvisBaseY, maxHipY + u * 0.05);
    }
  }
  const pelvis = { x: wx + leanX * 0.3, y: pelvisBaseY + breath * 0.4, z: wz };
  const spine = { x: wx + leanX * 0.65, y: pelvis.y + u * 0.72, z: wz + leanZ * 0.5 };
  const chest = { x: wx + leanX, y: pelvis.y + u * 1.44 + breath, z: wz + leanZ };
  const neck = { x: chest.x, y: chest.y + u * 0.32, z: chest.z + leanZ * 0.15 };
  const head = { x: neck.x, y: neck.y + u * 0.78, z: neck.z + u * 0.04 };
  const restHead = { x: wx + leanX, y: pelvisBaseY + u * 2.54, z: wz + leanZ * 1.15 };

  const shHalf = u * 0.56;
  const hipHalf = u * 0.34;
  const lShoulder = { x: chest.x - shHalf, y: chest.y - u * 0.08, z: chest.z };
  const rShoulder = { x: chest.x + shHalf, y: chest.y - u * 0.08, z: chest.z };
  const lHip = { x: pelvis.x - hipHalf, y: pelvis.y - u * 0.05, z: pelvis.z };
  const rHip = { x: pelvis.x + hipHalf, y: pelvis.y - u * 0.05, z: pelvis.z };

  const absPt = (rel) => ({ x: wx + rel.x, y: Math.max(0, rel.y), z: wz + rel.z });
  const legL = solveTwoBoneIK3D(lHip, absPt(lFootTgt), thighLen, shinLen, { x: -0.15, y: 0.1, z: 1 });
  const legR = solveTwoBoneIK3D(rHip, absPt(rFootTgt), thighLen, shinLen, { x: 0.15, y: 0.1, z: 1 });
  const armL = solveTwoBoneIK3D(lShoulder, absPt(lHandTgt), upperArmLen, foreArmLen, { x: -0.75, y: -0.35, z: -0.55 });
  const armR = solveTwoBoneIK3D(rShoulder, absPt(rHandTgt), upperArmLen, foreArmLen, { x: 0.75, y: -0.35, z: -0.55 });

  const rawJoints = {
    pelvis,
    spine,
    chest,
    neck,
    head,
    lShoulder,
    lElbow: armL.mid,
    lWrist: armL.end,
    rShoulder,
    rElbow: armR.mid,
    rWrist: armR.end,
    lHip,
    lKnee: legL.mid,
    lFoot: legL.end,
    rHip,
    rKnee: legR.mid,
    rFoot: legR.end,
  };

  const joints = {};
  for (const [k, pt] of Object.entries(rawJoints)) {
    joints[k] = rotateYPoint(pt, yawRad, wx, wz);
  }
  const rotRestHead = rotateYPoint(restHead, yawRad, wx, wz);
  const totalHeadYaw = yawRad + headYawOffset;
  const headForward = vec3Norm({ x: Math.sin(totalHeadYaw), y: 0, z: Math.cos(totalHeadYaw) }, { x: 0, y: 0, z: 1 });
  const headRight = vec3Norm({ x: Math.cos(totalHeadYaw), y: 0, z: -Math.sin(totalHeadYaw) }, { x: 1, y: 0, z: 0 });

  return {
    joints,
    restHeadPos: rotRestHead,
    headForward,
    headRight,
    headRadiusWorld: u * 0.86,
    unitWorld: u,
    bodyScale,
    poseName,
    emotion,
  };
}

/**
 * Upper bound for any projected limb / tie / cap radius (a quarter of the short viewport side),
 * so near-plane-clipped geometry can never explode across the frame.
 */
export function maxScreenRadius3D(cam) {
  const w = Number(cam?.width) || 1080;
  const h = Number(cam?.height) || 1920;
  return Math.max(8, Math.min(w, h) * 0.25);
}

const DEFAULT_LIGHT_DIR_3D = Object.freeze({ x: -0.45, y: 0.78, z: 0.42 });

/**
 * Resolve the world-space key light for the 3D rig: explicit `lightDir`, else the evaluated
 * `lighting_rig.mjs` state (`keyAngleDeg`, canvas convention: +y down), else the default key.
 */
export function resolveLightDir3D(opts = {}) {
  if (opts.lightDir && typeof opts.lightDir === "object") {
    return { dir: vec3Norm(opts.lightDir, DEFAULT_LIGHT_DIR_3D), fromRig: true };
  }
  const deg = Number(opts.lighting?.keyAngleDeg);
  if (Number.isFinite(deg)) {
    const a = (finiteClamp(deg, -180, 180, -38) * Math.PI) / 180;
    return { dir: vec3Norm({ x: Math.cos(a), y: -Math.sin(a), z: 0.42 }, DEFAULT_LIGHT_DIR_3D), fromRig: true };
  }
  return { dir: vec3Norm(DEFAULT_LIGHT_DIR_3D, DEFAULT_LIGHT_DIR_3D), fromRig: false };
}

/**
 * Facial expression profile for the 3D head (brow tilt/raise in head radii, mouth curve, lids).
 */
function resolveFace3DEmotion(emotion) {
  const e = safeString(emotion, "neutral").toLowerCase();
  if (e === "angry" || e === "determined_squint") {
    return { browTilt: 0.1, browRaise: -0.02, smile: -0.35, lid: 0.78, openO: false, oneBrow: false };
  }
  if (e === "sad" || e === "awkward_sweat_smile") {
    return { browTilt: -0.09, browRaise: 0.02, smile: -0.85, lid: 0.9, openO: false, oneBrow: false };
  }
  if (e === "surprised" || e === "panicked_wide" || e === "mind_blown" || e === "shocked") {
    return { browTilt: 0, browRaise: 0.1, smile: 0, lid: 1.25, openO: true, oneBrow: false };
  }
  if (
    e === "happy" ||
    e === "excited" ||
    e === "crying_laugh" ||
    e === "heart_eyes" ||
    e === "star_eyes" ||
    e === "money_eyes"
  ) {
    return { browTilt: -0.02, browRaise: 0.05, smile: 1.45, lid: 1, openO: false, oneBrow: false };
  }
  if (e === "sleepy_half_lid") {
    return { browTilt: 0, browRaise: -0.01, smile: 0.2, lid: 0.5, openO: false, oneBrow: false };
  }
  if (e === "skeptical_one_brow" || e === "smug_side_eye") {
    return { browTilt: 0.04, browRaise: 0, smile: 0.35, lid: 0.85, openO: false, oneBrow: true };
  }
  if (e === "deadpan_flat") {
    return { browTilt: 0, browRaise: -0.01, smile: 0, lid: 0.82, openO: false, oneBrow: false };
  }
  // `confident`, `neutral` and unknown ids keep the original friendly smile
  return { browTilt: 0, browRaise: 0, smile: 1, lid: 1, openO: false, oneBrow: false };
}

/**
 * Draw a near-plane clipped tapered 3D cylindrical capsule with directional specular stripe.
 */
export function drawTaperedCapsule3D(ctx, p0Cam, p1Cam, r0World, r1World, cam, style = {}) {
  const clipped = clipSegmentNearPlaneT(p0Cam, p1Cam, cam.zNear);
  if (!clipped) return false;
  const a = projectCameraPoint3D(clipped.a, cam);
  const b = projectCameraPoint3D(clipped.b, cam);
  // Taper radius interpolated at the clip parameters, then clamped to a sane screen radius
  const rA = r0World + (r1World - r0World) * clipped.t0;
  const rB = r0World + (r1World - r0World) * clipped.t1;
  const maxR = maxScreenRadius3D(cam);
  const r0 = Math.min(maxR, Math.max(1.5, rA * a.scale));
  const r1 = Math.min(maxR, Math.max(1.5, rB * b.scale));

  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  const fill = style.fill || "#1e3a5f";
  const highlight = style.highlight || shadeHexCel(fill, 1.24);
  const ink = style.ink || "#0f172a";
  const lineW = Math.max(1.4, finiteClamp(style.lineWidth ?? 2.4, 1, 8, 2.4));

  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = ink;
  ctx.lineWidth = lineW;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  if (len < 1.0) {
    ctx.beginPath();
    ctx.arc(a.x, a.y, Math.max(r0, r1), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
    return true;
  }

  const nx = -dy / len;
  const ny = dx / len;
  const ang = Math.atan2(dy, dx);

  ctx.beginPath();
  ctx.moveTo(a.x + nx * r0, a.y + ny * r0);
  ctx.lineTo(b.x + nx * r1, b.y + ny * r1);
  ctx.arc(b.x, b.y, r1, ang + Math.PI * 0.5, ang - Math.PI * 0.5, true);
  ctx.lineTo(a.x - nx * r0, a.y - ny * r0);
  ctx.arc(a.x, a.y, r0, ang - Math.PI * 0.5, ang + Math.PI * 0.5, true);
  ctx.closePath();
  ctx.fill();
  ctx.stroke();

  // Crisp cylindrical highlight rib (zero shadowBlur!)
  if (!style.isEcho) {
    ctx.strokeStyle = highlight;
    ctx.lineWidth = Math.max(1.2, Math.min(r0, r1) * 0.32);
    ctx.beginPath();
    ctx.moveTo(a.x + nx * r0 * 0.42, a.y + ny * r0 * 0.42);
    ctx.lineTo(b.x + nx * r1 * 0.42, b.y + ny * r1 * 0.42);
    ctx.stroke();
  }
  ctx.restore();
  return true;
}

/**
 * Draw 3D stickman silhouette / full cel-shaded character from a skeleton & 6-DOF camera.
 */
function renderSingleSkeleton3D(ctx, skel, cam, opts = {}) {
  const j = skel.joints;
  const u = skel.unitWorld;
  const isEcho = Boolean(opts.isEcho);
  const echoAlpha = isEcho ? finiteClamp(opts.echoAlpha ?? 0.24, 0.08, 0.5, 0.24) : 1.0;
  const suitColor = sanitizeCssColor(opts.suitColor, "#1e3a8a");
  const limbColor = sanitizeCssColor(opts.limbColor, "#1e293b");
  const skinColor = sanitizeCssColor(opts.skinColor, "#f2cfa9");
  const accentColor = sanitizeCssColor(opts.accentColor, "#f59e0b");
  const inkColor = sanitizeCssColor(opts.inkColor, "#0f172a");
  const echoTint = sanitizeCssColor(opts.echoTint, "#38bdf8");
  const viseme = safeString(opts.viseme, "X").toUpperCase();

  // 1. Planar ground shadow projected onto `y = 0`
  if (!isEcho && ctx && typeof ctx.beginPath === "function") {
    const lightDir = resolveLightDir3D(opts).dir;
    const shadowPts = [j.lFoot, j.rFoot, j.pelvis, j.head].map((p) => {
      const k = p.y / Math.max(0.25, lightDir.y);
      return { x: p.x - lightDir.x * k * 0.45, y: 0.5, z: p.z - lightDir.z * k * 0.45 };
    });
    const avgShadow = shadowPts.reduce(
      (acc, p) => ({ x: acc.x + p.x / shadowPts.length, y: 0.5, z: acc.z + p.z / shadowPts.length }),
      { x: 0, y: 0.5, z: 0 },
    );
    const shCam = worldToCamera3D(avgShadow, cam);
    if (shCam.z >= cam.zNear) {
      const shProj = projectCameraPoint3D(shCam, cam);
      const liftFade = finiteClamp(1 - (j.pelvis.y - u * 2.4) / (u * 3.0), 0.35, 1.0, 1.0);
      const rx = Math.max(12, u * 1.15 * shProj.scale * liftFade);
      const ry = Math.max(4, rx * 0.28);
      ctx.save();
      ctx.fillStyle = opts.isDarkBg === true ? "rgba(0, 0, 0, 0.5)" : "rgba(15, 23, 42, 0.34)";
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(shProj.x, shProj.y, rx, ry, 0, 0, Math.PI * 2);
      } else {
        ctx.arc(shProj.x, shProj.y, rx * 0.5, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.restore();
    }
  }

  // Transform all 17 joints to camera space once
  const camJ = {};
  for (const [k, pt] of Object.entries(j)) {
    camJ[k] = worldToCamera3D(pt, cam);
  }

  // 2. Build depth-sorted 3D render primitives (capsules + spherical head)
  const primitives = [];
  const addBone = (id, aKey, bKey, r0, r1, fill) => {
    const ca = camJ[aKey];
    const cb = camJ[bKey];
    primitives.push({
      kind: "bone",
      id,
      ca,
      cb,
      r0,
      r1,
      fill: isEcho ? echoTint : fill,
      depth: (ca.z + cb.z) * 0.5,
    });
  };

  addBone("torso", "pelvis", "chest", u * 0.34, u * 0.46, suitColor);
  addBone("neck", "chest", "neck", u * 0.14, u * 0.13, skinColor);
  addBone("lThigh", "lHip", "lKnee", u * 0.18, u * 0.15, limbColor);
  addBone("lShin", "lKnee", "lFoot", u * 0.14, u * 0.12, limbColor);
  addBone("rThigh", "rHip", "rKnee", u * 0.18, u * 0.15, limbColor);
  addBone("rShin", "rKnee", "rFoot", u * 0.14, u * 0.12, limbColor);
  addBone("lUpperArm", "lShoulder", "lElbow", u * 0.16, u * 0.13, suitColor);
  addBone("lForeArm", "lElbow", "lWrist", u * 0.12, u * 0.1, skinColor);
  addBone("rUpperArm", "rShoulder", "rElbow", u * 0.16, u * 0.13, suitColor);
  addBone("rForeArm", "rElbow", "rWrist", u * 0.12, u * 0.1, skinColor);

  primitives.push({
    kind: "cap",
    id: "lHand",
    camPt: camJ.lWrist,
    radiusWorld: u * 0.16,
    fill: isEcho ? echoTint : skinColor,
    depth: camJ.lWrist.z - u * 0.08,
  });
  primitives.push({
    kind: "cap",
    id: "rHand",
    camPt: camJ.rWrist,
    radiusWorld: u * 0.16,
    fill: isEcho ? echoTint : skinColor,
    depth: camJ.rWrist.z - u * 0.08,
  });
  primitives.push({
    kind: "cap",
    id: "lShoe",
    camPt: camJ.lFoot,
    radiusWorld: u * 0.2,
    isShoe: true,
    fill: isEcho ? echoTint : inkColor,
    depth: camJ.lFoot.z - u * 0.06,
  });
  primitives.push({
    kind: "cap",
    id: "rShoe",
    camPt: camJ.rFoot,
    radiusWorld: u * 0.2,
    isShoe: true,
    fill: isEcho ? echoTint : inkColor,
    depth: camJ.rFoot.z - u * 0.06,
  });

  primitives.push({
    kind: "head",
    id: "head",
    camPt: camJ.head,
    depth: camJ.head.z - skel.headRadiusWorld * 0.15,
  });

  // Optional articulated 3D hand prop (`prop_3d`) depth-sorted cleanly with limbs & torso
  const rawProp3D = safeString(opts.actorCfg?.prop_3d ?? opts.prop3d, "").toLowerCase();
  const activeProp3D = !isEcho && SUPPORTED_3D_PROPS.includes(rawProp3D) ? rawProp3D : null;
  if (activeProp3D) {
    const useLeft = safeString(opts.actorCfg?.prop_hand ?? opts.propHand, "right").toLowerCase() === "left";
    const wristKey = useLeft ? "lWrist" : "rWrist";
    const elbowKey = useLeft ? "lElbow" : "rElbow";
    const wristCam = camJ[wristKey];
    const elbowCam = camJ[elbowKey];
    primitives.push({
      kind: "prop_3d",
      id: `prop:${activeProp3D}`,
      propId: activeProp3D,
      wristCam,
      elbowCam,
      wristWorld: j[wristKey],
      elbowWorld: j[elbowKey],
      depth: wristCam.z - u * 0.14,
    });
  }

  // Painter's algorithm: far-to-near in camera depth
  primitives.sort((a, b) => b.depth - a.depth);

  // Automatic back-face face culling (`dot(headForward, toCam) > 0.12`)
  const toCam = vec3Norm(vec3Sub(cam.eye, j.head), { x: 0, y: 0, z: 1 });
  const faceDot = vec3Dot(skel.headForward, toCam);
  const faceVisible = faceDot > 0.12;
  const sideDot = vec3Dot(skel.headRight, toCam);

  if (ctx && typeof ctx.beginPath === "function") {
    ctx.save();
    if (isEcho) {
      const baseA = Number.isFinite(Number(ctx.globalAlpha)) ? Number(ctx.globalAlpha) : 1;
      ctx.globalAlpha = baseA * echoAlpha;
    }

    for (const prim of primitives) {
      if (prim.kind === "bone") {
        drawTaperedCapsule3D(ctx, prim.ca, prim.cb, prim.r0, prim.r1, cam, {
          fill: prim.fill,
          ink: isEcho ? echoTint : inkColor,
          isEcho,
        });
        // Structured 3D blazer collar, lapels, tie knot & pocket square on front of torso when facing camera
        const tieSeg =
          !isEcho && prim.id === "torso" && faceVisible
            ? clipSegmentNearPlaneT(camJ.chest, camJ.pelvis, cam.zNear)
            : null;
        if (tieSeg) {
          const tieTop = projectCameraPoint3D(tieSeg.a, cam);
          const tieBot = projectCameraPoint3D(tieSeg.b, cam);
          const capR = maxScreenRadius3D(cam);
          const tS = Math.min(tieTop.scale, capR / Math.max(1e-3, u));
          const bS = Math.min(tieBot.scale, capR / Math.max(1e-3, u));
          const topX = tieTop.x - sideDot * u * 0.14 * tS;
          const topY = tieTop.y + u * 0.04 * tS;
          const botX = tieBot.x - sideDot * u * 0.12 * bS;
          const botY = tieBot.y - u * 0.14 * bS;
          const lapelSpan = u * 0.34 * tS * Math.max(0.45, faceDot);
          const lapelMidY = topY + (botY - topY) * 0.42;

          ctx.save();
          // Crisp white shirt V-insert under jacket collar
          ctx.fillStyle = "#f8fafc";
          ctx.beginPath();
          ctx.moveTo(topX - lapelSpan * 0.62, topY);
          ctx.lineTo(topX + lapelSpan * 0.62, topY);
          ctx.lineTo(topX, lapelMidY + u * 0.12 * tS);
          ctx.closePath();
          ctx.fill();

          // Left & right sculpted blazer lapels
          ctx.fillStyle = shadeHexCel(suitColor, 1.18);
          ctx.strokeStyle = inkColor;
          ctx.lineWidth = Math.max(1.4, u * 0.045 * tS);
          ctx.beginPath();
          ctx.moveTo(topX - lapelSpan * 0.62, topY);
          ctx.lineTo(topX - lapelSpan * 1.05, topY + u * 0.24 * tS);
          ctx.lineTo(topX - lapelSpan * 0.18, lapelMidY + u * 0.16 * tS);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(topX + lapelSpan * 0.62, topY);
          ctx.lineTo(topX + lapelSpan * 1.05, topY + u * 0.24 * tS);
          ctx.lineTo(topX + lapelSpan * 0.18, lapelMidY + u * 0.16 * tS);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          // Tapered tie polygon + crisp center rib stroke (preserves exact near-plane clip contract)
          const tieW = Math.min(capR * 0.24, Math.max(3.5, u * 0.12 * tS));
          const tieStartY = tieTop.y + u * 0.1 * tS;
          const tieEndY = tieBot.y - u * 0.18 * bS;
          ctx.fillStyle = accentColor;
          ctx.strokeStyle = inkColor;
          ctx.lineWidth = Math.max(1.2, tieW * 0.24);
          ctx.beginPath();
          ctx.moveTo(topX - tieW * 0.55, tieStartY);
          ctx.lineTo(topX + tieW * 0.55, tieStartY);
          ctx.lineTo(botX + tieW * 0.85, tieEndY - tieW * 0.7);
          ctx.lineTo(botX, tieEndY);
          ctx.lineTo(botX - tieW * 0.85, tieEndY - tieW * 0.7);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();

          ctx.strokeStyle = accentColor;
          ctx.lineWidth = Math.min(capR * 0.3, Math.max(3, u * 0.14 * tS));
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(topX, tieStartY);
          ctx.lineTo(botX, tieEndY);
          ctx.stroke();

          // Crisp chest pocket square accent
          const pktX = topX + lapelSpan * 0.62;
          const pktY = lapelMidY + u * 0.04 * tS;
          ctx.fillStyle = accentColor;
          ctx.beginPath();
          ctx.moveTo(pktX - tieW * 0.7, pktY);
          ctx.lineTo(pktX + tieW * 0.7, pktY);
          ctx.lineTo(pktX + tieW * 0.25, pktY - tieW * 0.95);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      } else if (prim.kind === "prop_3d" && prim.wristCam.z >= cam.zNear) {
        const wp = projectCameraPoint3D(prim.wristCam, cam);
        const ep =
          prim.elbowCam.z >= cam.zNear
            ? projectCameraPoint3D(prim.elbowCam, cam)
            : { x: wp.x - 10, y: wp.y + 10 };
        const dirAngle = Math.atan2(wp.y - ep.y, wp.x - ep.x);
        const pScale = Math.min(maxScreenRadius3D(cam) / Math.max(1e-3, u), wp.scale);
        const timeSec = finiteClamp(opts.timeMs ?? 0, 0, 3_600_000, 0) / 1000;
        const propId = prim.propId;
        ctx.save();
        if (propId === "laser_pointer") {
          const wandLen = Math.max(14, u * 0.78 * pScale);
          const beamLen = Math.max(48, u * 3.2 * pScale);
          ctx.translate(wp.x, wp.y);
          ctx.rotate(dirAngle);
          // Metallic baton body
          ctx.strokeStyle = "#cbd5e1";
          ctx.lineWidth = Math.max(3, u * 0.11 * pScale);
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(-wandLen * 0.25, 0);
          ctx.lineTo(wandLen, 0);
          ctx.stroke();
          // Bright crisp laser beam + target dot (0 blur!)
          ctx.strokeStyle = "rgba(248, 113, 113, 0.35)";
          ctx.lineWidth = Math.max(5, u * 0.18 * pScale);
          ctx.beginPath();
          ctx.moveTo(wandLen, 0);
          ctx.lineTo(wandLen + beamLen, 0);
          ctx.stroke();
          ctx.strokeStyle = "#fef08a";
          ctx.lineWidth = Math.max(2, u * 0.06 * pScale);
          ctx.beginPath();
          ctx.moveTo(wandLen, 0);
          ctx.lineTo(wandLen + beamLen, 0);
          ctx.stroke();
          ctx.fillStyle = "#ef4444";
          ctx.beginPath();
          ctx.arc(wandLen + beamLen, 0, Math.max(4, u * 0.14 * pScale), 0, Math.PI * 2);
          ctx.fill();
        } else if (propId === "gold_coin") {
          const r = Math.max(10, u * 0.44 * pScale);
          const spin = Math.abs(Math.cos(timeSec * 3.8));
          const rx = Math.max(3, r * Math.max(0.28, spin));
          const cx = wp.x + Math.cos(dirAngle) * r * 0.9;
          const cy = wp.y + Math.sin(dirAngle) * r * 0.5 - r * 0.85;
          ctx.fillStyle = "#b45309";
          ctx.beginPath();
          if (typeof ctx.ellipse === "function") ctx.ellipse(cx + 3, cy, rx, r, 0, 0, Math.PI * 2);
          else ctx.arc(cx + 3, cy, r * 0.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#facc15";
          ctx.strokeStyle = "#fef08a";
          ctx.lineWidth = Math.max(2, r * 0.14);
          ctx.beginPath();
          if (typeof ctx.ellipse === "function") ctx.ellipse(cx, cy, rx, r, 0, 0, Math.PI * 2);
          else ctx.arc(cx, cy, r * 0.8, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          // Inner gleam bar
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(cx - rx * 0.18, cy - r * 0.45, Math.max(2, rx * 0.36), r * 0.9);
        } else if (propId === "holo_tablet") {
          const tw = Math.max(24, u * 1.18 * pScale);
          const th = Math.max(18, u * 0.86 * pScale);
          ctx.translate(wp.x + tw * 0.22, wp.y - th * 0.35);
          ctx.rotate(-0.18);
          ctx.fillStyle = "rgba(8, 47, 73, 0.86)";
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = Math.max(2.2, u * 0.07 * pScale);
          ctx.beginPath();
          if (typeof ctx.roundRect === "function") ctx.roundRect(-tw * 0.5, -th * 0.5, tw, th, 8);
          else ctx.rect(-tw * 0.5, -th * 0.5, tw, th);
          ctx.fill();
          ctx.stroke();
          // Mini holographic chart bars inside tablet
          const barW = tw * 0.16;
          for (let bi = 0; bi < 3; bi += 1) {
            const bh = th * (0.28 + bi * 0.16 + 0.08 * Math.sin(timeSec * 3.5 + bi));
            ctx.fillStyle = bi === 2 ? accentColor : "#38bdf8";
            ctx.fillRect(-tw * 0.32 + bi * barW * 1.5, th * 0.32 - bh, barW, bh);
          }
        } else if (propId === "energy_orb") {
          const r = Math.max(11, u * 0.48 * pScale);
          const pulse = 1 + 0.1 * Math.sin(timeSec * 5.2);
          const ox = wp.x + Math.cos(dirAngle) * r * 1.1;
          const oy = wp.y + Math.sin(dirAngle) * r * 0.6 - r * 0.8;
          ctx.fillStyle = "rgba(56, 189, 248, 0.25)";
          ctx.beginPath();
          ctx.arc(ox, oy, r * 1.45 * pulse, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#0ea5e9";
          ctx.strokeStyle = "#e0f2fe";
          ctx.lineWidth = Math.max(2, r * 0.12);
          ctx.beginPath();
          ctx.arc(ox, oy, r * 0.92 * pulse, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#ffffff";
          ctx.beginPath();
          ctx.arc(ox - r * 0.2, oy - r * 0.2, r * 0.34, 0, Math.PI * 2);
          ctx.fill();
        } else if (propId === "mic_3d") {
          const mLen = Math.max(14, u * 0.68 * pScale);
          const mRad = Math.max(5, u * 0.22 * pScale);
          ctx.translate(wp.x, wp.y);
          ctx.rotate(dirAngle - 0.5);
          ctx.strokeStyle = "#1e293b";
          ctx.lineWidth = Math.max(4, u * 0.15 * pScale);
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.lineTo(mLen, 0);
          ctx.stroke();
          ctx.fillStyle = "#94a3b8";
          ctx.strokeStyle = inkColor;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(mLen + mRad * 0.6, 0, mRad, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.strokeStyle = accentColor;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(mLen + mRad * 0.6, -mRad);
          ctx.lineTo(mLen + mRad * 0.6, mRad);
          ctx.stroke();
        } else if (propId === "briefcase_3d") {
          const bw = Math.max(24, u * 1.25 * pScale);
          const bh = Math.max(18, u * 0.88 * pScale);
          const bx = wp.x - bw * 0.5;
          const by = wp.y + u * 0.12 * pScale;
          ctx.fillStyle = "#451a03";
          ctx.strokeStyle = inkColor;
          ctx.lineWidth = Math.max(2, u * 0.06 * pScale);
          ctx.beginPath();
          if (typeof ctx.roundRect === "function") ctx.roundRect(bx, by, bw, bh, 6);
          else ctx.rect(bx, by, bw, bh);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = accentColor;
          ctx.fillRect(wp.x - bw * 0.12, by + bh * 0.34, bw * 0.24, Math.max(3, bh * 0.14));
        }
        ctx.restore();
      } else if (prim.kind === "cap" && prim.camPt.z >= cam.zNear) {
        const cp = projectCameraPoint3D(prim.camPt, cam);
        const cr = Math.min(maxScreenRadius3D(cam), Math.max(3, prim.radiusWorld * cp.scale));
        ctx.save();
        ctx.fillStyle = prim.fill;
        ctx.strokeStyle = isEcho ? echoTint : inkColor;
        ctx.lineWidth = Math.max(1.5, cr * 0.16);
        ctx.beginPath();
        if (prim.isShoe && typeof ctx.ellipse === "function") {
          ctx.ellipse(cp.x + cr * 0.22, cp.y + cr * 0.12, cr * 1.25, cr * 0.65, 0, 0, Math.PI * 2);
        } else {
          ctx.arc(cp.x, cp.y, cr, 0, Math.PI * 2);
        }
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      } else if (prim.kind === "head" && prim.camPt.z >= cam.zNear) {
        const hp = projectCameraPoint3D(prim.camPt, cam);
        const hr = Math.min(maxScreenRadius3D(cam) * 2, Math.max(8, skel.headRadiusWorld * hp.scale));
        ctx.save();
        ctx.fillStyle = isEcho ? echoTint : skinColor;
        ctx.strokeStyle = isEcho ? echoTint : inkColor;
        ctx.lineWidth = Math.max(2, hr * 0.065);
        ctx.beginPath();
        ctx.arc(hp.x, hp.y, hr, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        // Spherical directional highlight crescent (zero shadowBlur!)
        if (!isEcho) {
          const lit = resolveLightDir3D(opts);
          const lightCam = {
            x: vec3Dot(lit.dir, cam.right),
            y: vec3Dot(lit.dir, cam.up),
          };
          const hlx = lit.fromRig ? finiteClamp(lightCam.x * 0.36, -0.34, 0.34, -0.28) : -0.28;
          const hly = lit.fromRig ? finiteClamp(-lightCam.y * 0.38, -0.34, 0.34, -0.3) : -0.3;
          ctx.fillStyle = "rgba(255, 255, 255, 0.34)";
          ctx.beginPath();
          ctx.arc(hp.x + hr * hlx, hp.y + hr * hly, hr * 0.24, 0, Math.PI * 2);
          ctx.fill();
        }

        // Front facial features ONLY when `dot(headForward, toCam) > 0.12`!
        if (!isEcho && faceVisible) {
          const acting = opts.acting && typeof opts.acting === "object" ? opts.acting : {};
          const emo = resolveFace3DEmotion(opts.emotion ?? skel.emotion);
          // Face roll follows the projected neck -> head axis (camera roll, lean) + acting tilt
          let roll = 0;
          if (camJ.neck.z >= cam.zNear) {
            const np = projectCameraPoint3D(camJ.neck, cam);
            const ndx = hp.x - np.x;
            const ndy = hp.y - np.y;
            if (Math.hypot(ndx, ndy) > 1e-3) roll = Math.atan2(ndx, -ndy);
          }
          roll += (finiteClamp(acting.headTiltDeg ?? 0, -45, 45, 0) * Math.PI) / 180;
          const cR = Math.cos(roll);
          const sR = Math.sin(roll);
          const P = (lx, ly) => ({ x: hp.x + lx * cR - ly * sR, y: hp.y + lx * sR + ly * cR });

          const faceShiftX = -sideDot * hr * 0.48;
          const eyeSpread = hr * 0.26 * Math.max(0.35, faceDot);
          const eyeLY = -hr * 0.08;
          const eyeR = Math.max(2.2, hr * 0.095);
          const lid = finiteClamp(finiteClamp(acting.lidScale ?? 1, 0.1, 1.5, 1) * emo.lid, 0.15, 1.4, 1);
          const rawGazeX =
            acting.targetGazeX ?? acting.gazeX ?? opts.gazeX ?? opts.actorCfg?.gaze_x ?? 0;
          const rawGazeY =
            acting.targetGazeY ?? acting.gazeY ?? opts.gazeY ?? opts.actorCfg?.gaze_y ?? 0;
          const gazeShiftX = finiteClamp(rawGazeX, -1, 1, 0) * eyeR * 0.7;
          const gazeShiftY = finiteClamp(rawGazeY, -1, 1, 0) * eyeR * 0.55;

          ctx.fillStyle = inkColor;
          ctx.beginPath();
          for (const dirSign of [-1, 1]) {
            const e = P(faceShiftX + dirSign * eyeSpread + gazeShiftX, eyeLY + gazeShiftY);
            if (Math.abs(lid - 1) > 1e-3 && typeof ctx.ellipse === "function") {
              ctx.moveTo(e.x + eyeR, e.y);
              ctx.ellipse(e.x, e.y, eyeR, eyeR * lid, roll, 0, Math.PI * 2);
            } else {
              ctx.moveTo(e.x + eyeR, e.y);
              ctx.arc(e.x, e.y, eyeR, 0, Math.PI * 2);
            }
          }
          ctx.fill();

          // Crisp eye specular catchlights (keeps 3D character expressive at phone scale)
          if (lid >= 0.42) {
            const glR = Math.max(1.2, eyeR * 0.34);
            ctx.fillStyle = "#ffffff";
            ctx.beginPath();
            for (const dirSign of [-1, 1]) {
              const gPt = P(
                faceShiftX + dirSign * eyeSpread + gazeShiftX - eyeR * 0.28,
                eyeLY + gazeShiftY - eyeR * 0.28,
              );
              ctx.moveTo(gPt.x + glR, gPt.y);
              ctx.arc(gPt.x, gPt.y, glR, 0, Math.PI * 2);
            }
            ctx.fill();
          }

          // Expressive arched eyebrows (emotion tilt + acting brow lifts in 2D-rig px @ headR 84)
          const browHalf = hr * 0.13 * Math.max(0.45, faceDot);
          const liftScale = hr / 84;
          ctx.strokeStyle = inkColor;
          ctx.lineWidth = Math.max(1.8, hr * 0.055);
          ctx.lineCap = "round";
          for (const dirSign of [-1, 1]) {
            const liftPx = dirSign < 0 ? acting.leftBrowLiftPx : acting.rightBrowLiftPx;
            const lift = finiteClamp(liftPx ?? 0, -40, 60, 0) * liftScale;
            const oneBrowUp = emo.oneBrow && dirSign > 0 ? hr * 0.08 : 0;
            const by = eyeLY - hr * 0.22 - emo.browRaise * hr - lift - oneBrowUp;
            const bx = faceShiftX + dirSign * eyeSpread;
            // inner end is the one closer to the face center
            const innerX = bx - dirSign * browHalf;
            const outerX = bx + dirSign * browHalf;
            const p0 = P(outerX, by + hr * 0.02 - emo.browTilt * hr * 0.5);
            const pc = P(bx, by - hr * 0.07);
            const p1 = P(innerX, by + hr * 0.02 + emo.browTilt * hr);
            ctx.beginPath();
            ctx.moveTo(p0.x, p0.y);
            ctx.quadraticCurveTo(pc.x, pc.y, p1.x, p1.y);
            ctx.stroke();
          }

          // Viseme-aware parametric mouth (jawOpen / width / round / teeth) + emotion curve
          const vTarget = VISEME_TARGETS[viseme] || VISEME_TARGETS.X;
          const mp = opts.mouthPose && Number.isFinite(Number(opts.mouthPose.jawOpen)) ? opts.mouthPose : vTarget;
          const jaw = finiteClamp(mp.jawOpen, 0, 1.25, 0);
          const wMul = finiteClamp(mp.width ?? vTarget.width, 0.3, 1.5, 1);
          const round = finiteClamp(mp.round ?? vTarget.round, 0, 1, 0);
          const teeth = finiteClamp(mp.teeth ?? vTarget.teeth, 0, 1, 0);
          const mouthLY = hr * 0.34;
          const mouthW = hr * 0.34 * Math.max(0.45, faceDot);
          ctx.strokeStyle = inkColor;
          ctx.lineWidth = Math.max(2, hr * 0.055);
          ctx.lineCap = "round";
          if (jaw >= 0.06 || emo.openO) {
            const openJaw = Math.max(jaw, emo.openO ? 0.45 : 0);
            const rx = mouthW * 0.65 * wMul * (1 - 0.45 * round) * (emo.openO ? 0.7 : 1);
            const ry = hr * (0.05 + 0.17 * openJaw);
            const mc = P(faceShiftX, mouthLY + ry * 0.2);
            ctx.fillStyle = "#7f1d1d";
            ctx.beginPath();
            if (typeof ctx.ellipse === "function") {
              ctx.ellipse(mc.x, mc.y, Math.max(1.5, rx), Math.max(1.5, ry), roll, 0, Math.PI * 2);
            } else {
              ctx.arc(mc.x, mc.y, Math.max(1.5, (rx + ry) * 0.5), 0, Math.PI * 2);
            }
            ctx.fill();
            ctx.stroke();
            if (teeth > 0.5) {
              const t0 = P(faceShiftX - rx * 0.7, mouthLY + ry * 0.2 - ry * 0.55);
              const t1 = P(faceShiftX + rx * 0.7, mouthLY + ry * 0.2 - ry * 0.55);
              ctx.save();
              ctx.strokeStyle = "#f8fafc";
              ctx.lineWidth = Math.max(1.5, ry * 0.35);
              ctx.beginPath();
              ctx.moveTo(t0.x, t0.y);
              ctx.lineTo(t1.x, t1.y);
              ctx.stroke();
              ctx.restore();
            }
          } else {
            const pressed = finiteClamp(mp.lipPress ?? vTarget.lipPress ?? 0, 0, 1, 0);
            const halfW = mouthW * 0.7 * finiteClamp(wMul / 0.95, 0.5, 1.4, 1);
            const curve = hr * 0.16 * emo.smile * (1 - 0.6 * pressed);
            const m0 = P(faceShiftX - halfW, mouthLY);
            const mcp = P(faceShiftX, mouthLY + curve);
            const m1 = P(faceShiftX + halfW, mouthLY);
            ctx.beginPath();
            ctx.moveTo(m0.x, m0.y);
            ctx.quadraticCurveTo(mcp.x, mcp.y, m1.x, m1.y);
            ctx.stroke();
          }
        }
        ctx.restore();
      }
    }
    ctx.restore();
  }

  return { faceVisible, faceDot: Number(faceDot.toFixed(4)), prop3D: activeProp3D };
}

/**
 * Render a full 3D Stickman (with optional 4D Onion-Skin Echoes `<= 3`) and return
 * complete 10-anchor `EntityRigInterface` screen-space metrics.
 */
export function renderStickman3D(ctx, opts = {}) {
  const actorCfg = safePlainObject(opts.actorCfg);
  const width = Math.max(64, finiteClamp(opts.width ?? 1080, 64, 7680, 1080));
  const height = Math.max(64, finiteClamp(opts.height ?? 1920, 64, 7680, 1920));
  const timeMs = Math.max(0, finiteClamp(opts.timeMs ?? opts.localTimeMs ?? 0, 0, 3_600_000, 0));

  const cam =
    opts.camera3D ||
    createCamera3D({
      eye: { x: 0, y: 155, z: 540 },
      target: { x: 0, y: 115, z: 0 },
      width,
      height,
    });

  const poseBlendOpts = {
    poseA: opts.poseA,
    poseB: opts.poseB,
    poseBlend: opts.poseBlend,
  };

  // 1. Optional 4D Onion-Skin Echoes (`<= LIMITS.MAX_ONION_ECHOES = 3`, 0 offscreen buffers!)
  const echoTimes = Array.isArray(opts.echoTimesMs)
    ? opts.echoTimesMs.slice(0, LIMITS.MAX_ONION_ECHOES || 3)
    : [];
  const echoTints = ["#38bdf8", "#818cf8", "#f59e0b"];
  for (let ei = echoTimes.length - 1; ei >= 0; ei -= 1) {
    const eSkel = evaluateStickman3DSkeleton(actorCfg, { ...poseBlendOpts, timeMs: echoTimes[ei] });
    renderSingleSkeleton3D(ctx, eSkel, cam, {
      ...opts,
      actorCfg,
      isEcho: true,
      echoAlpha: 0.26 - ei * 0.06,
      echoTint: echoTints[ei % echoTints.length],
    });
  }

  // 2. Primary 3D skeleton
  const skel = opts.skeleton || evaluateStickman3DSkeleton(actorCfg, { ...poseBlendOpts, timeMs });
  const suitColor = sanitizeCssColor(
    actorCfg.wardrobe?.primary_color ?? actorCfg.outfit_color ?? actorCfg.color,
    "#1e3a8a",
  );
  const skinColor = sanitizeCssColor(actorCfg.skin_color, "#f2cfa9");
  const accentColor = sanitizeCssColor(actorCfg.wardrobe?.accent_color ?? actorCfg.accent_color, "#f59e0b");
  const renderInfo = renderSingleSkeleton3D(ctx, skel, cam, {
    ...opts,
    actorCfg,
    isEcho: false,
    suitColor,
    skinColor,
    accentColor,
    viseme: opts.mouthPose?.viseme ?? actorCfg.viseme ?? "X",
  });

  // 3. Project all 10 standard `EntityRigInterface` anchors into screen-space
  const proj = (pt) => projectCameraPoint3D(worldToCamera3D(pt, cam), cam);
  const headP = proj(skel.joints.head);
  const restHeadP = proj(skel.restHeadPos);
  const chestP = proj(skel.joints.chest);
  const lHandP = proj(skel.joints.lWrist);
  const rHandP = proj(skel.joints.rWrist);
  const lFootP = proj(skel.joints.lFoot);
  const rFootP = proj(skel.joints.rFoot);
  const headR = Math.max(12, Number((skel.headRadiusWorld * headP.scale).toFixed(2)));
  const footY = Number(Math.max(lFootP.y, rFootP.y).toFixed(2));
  const feetCenter = { x: Number(((lFootP.x + rFootP.x) * 0.5).toFixed(2)), y: footY };

  // World-space AABB (joints padded by the thickest limb radius) for scene depth ordering
  const pad = skel.unitWorld * 0.5;
  const wMin = { x: Infinity, y: Infinity, z: Infinity };
  const wMax = { x: -Infinity, y: -Infinity, z: -Infinity };
  for (const pt of Object.values(skel.joints)) {
    for (const k of ["x", "y", "z"]) {
      wMin[k] = Math.min(wMin[k], pt[k] - (k === "y" ? 0 : pad));
      wMax[k] = Math.max(wMax[k], pt[k] + pad);
    }
  }
  wMax.y = Math.max(wMax.y, skel.joints.head.y + skel.headRadiusWorld);
  wMin.y = Math.max(0, wMin.y);
  const round2 = (v) => Number(v.toFixed(2));
  const worldBounds3D = {
    min: { x: round2(wMin.x), y: round2(wMin.y), z: round2(wMin.z) },
    max: { x: round2(wMax.x), y: round2(wMax.y), z: round2(wMax.z) },
  };

  const bounds = {
    x: Number((headP.x - headR * 1.6).toFixed(2)),
    y: Number((headP.y - headR * 1.25).toFixed(2)),
    width: Number((headR * 3.2).toFixed(2)),
    height: Number(Math.max(headR * 2.4, footY - (headP.y - headR * 1.25)).toFixed(2)),
  };

  return {
    headCenter: { x: headP.x, y: headP.y },
    restHeadCenter: { x: restHeadP.x, y: restHeadP.y },
    headRadius: headR,
    footY,
    eyeLine: { x: headP.x, y: Number((headP.y - headR * 0.08).toFixed(2)) },
    mouth: { x: headP.x, y: Number((headP.y + headR * 0.34).toFixed(2)) },
    leftHand: { x: lHandP.x, y: lHandP.y },
    rightHand: { x: rHandP.x, y: rHandP.y },
    propAnchor: { x: rHandP.x, y: rHandP.y },
    chestCenter: { x: chestP.x, y: chestP.y },
    feetCenter,
    topClearance: { x: headP.x, y: Number((headP.y - headR * 1.35).toFixed(2)) },
    faceVisible: renderInfo.faceVisible,
    faceDot: renderInfo.faceDot,
    echoCount: echoTimes.length,
    poseName: skel.poseName,
    prop3D: renderInfo.prop3D || null,
    jointCount: STICKMAN_3D_JOINTS.length,
    auraApplied: safeString(actorCfg.aura || actorCfg.aura_preset, "none"),
    bodyArchetype: "stickman_3d",
    bounds,
    worldBounds3D,
  };
}
