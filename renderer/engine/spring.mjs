/**
 * Deterministic critically/under-damped spring physics solver and on-twos quantizer.
 * Pure ES module with zero external dependencies or non-deterministic state.
 */

const MAX_SUBSTEP_SEC = 1 / 240;

/**
 * Compute the exact critical damping coefficient c = 2 * sqrt(k * m).
 * @param {number} stiffness
 * @param {number} [mass=1]
 * @returns {number}
 */
export function criticalDamping(stiffness, mass = 1) {
  if (!(stiffness >= 0) || !(mass > 0)) {
    throw new RangeError("stiffness must be >= 0 and mass must be > 0");
  }
  return 2 * Math.sqrt(stiffness * mass);
}

/**
 * Single 4th-order Runge-Kutta integration step for a damped harmonic oscillator:
 *   x'' = (stiffness * (target - x) - damping * x') / mass
 * @param {number} x
 * @param {number} v
 * @param {number} target
 * @param {number} stiffness
 * @param {number} damping
 * @param {number} mass
 * @param {number} dt
 * @returns {{ value: number, velocity: number }}
 */
function rk4Substep(x, v, target, stiffness, damping, mass, dt) {
  const accel = (pos, vel) => (stiffness * (target - pos) - damping * vel) / mass;

  const k1x = v;
  const k1v = accel(x, v);

  const x2 = x + 0.5 * dt * k1x;
  const v2 = v + 0.5 * dt * k1v;
  const k2x = v2;
  const k2v = accel(x2, v2);

  const x3 = x + 0.5 * dt * k2x;
  const v3 = v + 0.5 * dt * k2v;
  const k3x = v3;
  const k3v = accel(x3, v3);

  const x4 = x + dt * k3x;
  const v4 = v + dt * k3v;
  const k4x = v4;
  const k4v = accel(x4, v4);

  return {
    value: x + (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x),
    velocity: v + (dt / 6) * (k1v + 2 * k2v + 2 * k3v + k4v),
  };
}

/**
 * Advance a spring by `dt` seconds using deterministic RK4 sub-stepping.
 *
 * @param {object} params
 * @param {number} [params.value=0]
 * @param {number} [params.velocity=0]
 * @param {number} [params.target=1]
 * @param {number} [params.stiffness=220]
 * @param {number} [params.damping=22]
 * @param {number} [params.mass=1]
 * @param {number} [params.dt=1/60]
 * @param {number} [params.restDelta=1e-4]
 * @param {number} [params.restSpeed=1e-4]
 * @returns {{ value: number, velocity: number, settled: boolean }}
 */
export function stepSpring({
  value = 0,
  velocity = 0,
  target = 1,
  stiffness = 220,
  damping = 22,
  mass = 1,
  dt = 1 / 60,
  restDelta = 1e-4,
  restSpeed = 1e-4,
} = {}) {
  if (!Number.isFinite(mass) || mass <= 0) {
    throw new RangeError("mass must be a positive finite number");
  }
  if (!Number.isFinite(stiffness) || stiffness < 0) {
    throw new RangeError("stiffness must be a non-negative finite number");
  }
  if (!Number.isFinite(damping) || damping < 0) {
    throw new RangeError("damping must be a non-negative finite number");
  }
  if (!Number.isFinite(dt) || dt < 0) {
    throw new RangeError("dt must be a non-negative finite number");
  }

  let x = Number(value);
  let v = Number(velocity);

  if (dt === 0) {
    const settled = Math.abs(target - x) <= restDelta && Math.abs(v) <= restSpeed;
    return { value: settled ? target : x, velocity: settled ? 0 : v, settled };
  }

  const substeps = Math.max(1, Math.ceil(dt / MAX_SUBSTEP_SEC));
  const subDt = dt / substeps;

  for (let i = 0; i < substeps; i += 1) {
    const next = rk4Substep(x, v, target, stiffness, damping, mass, subDt);
    x = next.value;
    v = next.velocity;
  }

  const settled = Math.abs(target - x) <= restDelta && Math.abs(v) <= restSpeed;
  if (settled) {
    return { value: target, velocity: 0, settled: true };
  }
  return { value: x, velocity: v, settled: false };
}

/**
 * Deterministically evaluate a spring starting at `from` with zero velocity
 * toward `to` at `timeSec` seconds using fixed `1 / fps` stepping.
 *
 * @param {object} params
 * @param {number} [params.from=0]
 * @param {number} [params.to=1]
 * @param {number} [params.timeSec=0]
 * @param {number} [params.stiffness=220]
 * @param {number} [params.damping=22]
 * @param {number} [params.mass=1]
 * @param {number} [params.fps=60]
 * @returns {{ value: number, velocity: number, settled: boolean }}
 */
export function evaluateSpringAt({
  from = 0,
  to = 1,
  timeSec = 0,
  stiffness = 220,
  damping = 22,
  mass = 1,
  fps = 60,
} = {}) {
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new RangeError("fps must be a positive finite number");
  }
  if (!Number.isFinite(timeSec) || timeSec <= 0) {
    return { value: from, velocity: 0, settled: from === to };
  }

  const stepDt = 1 / fps;
  const fullSteps = Math.floor(timeSec * fps + 1e-12);
  const remainder = Math.max(0, timeSec - fullSteps * stepDt);

  let state = { value: from, velocity: 0, settled: from === to };

  for (let i = 0; i < fullSteps; i += 1) {
    if (state.settled) {
      break;
    }
    state = stepSpring({
      value: state.value,
      velocity: state.velocity,
      target: to,
      stiffness,
      damping,
      mass,
      dt: stepDt,
    });
  }

  if (!state.settled && remainder > 1e-12) {
    state = stepSpring({
      value: state.value,
      velocity: state.velocity,
      target: to,
      stiffness,
      damping,
      mass,
      dt: remainder,
    });
  }

  return state;
}

/**
 * Quantize continuous time to "on twos" animation cadence (e.g., 15 poses/sec at 30 FPS).
 * Holds every pose across 2 frames for handcrafted 2D puppet feel.
 *
 * @param {number} timeSec
 * @param {number} [fps=30]
 * @returns {number}
 */
export function quantizeOnTwos(timeSec, fps = 30) {
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new RangeError("fps must be a positive finite number");
  }
  if (!Number.isFinite(timeSec) || timeSec <= 0) {
    return 0;
  }
  const frameIndex = Math.floor(timeSec * fps + 1e-9);
  const quantizedFrame = Math.floor(frameIndex / 2) * 2;
  return quantizedFrame / fps;
}
