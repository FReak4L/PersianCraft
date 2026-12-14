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

/**
 * Evaluate a CSS/AviUtl-style cubic-bezier easing curve `(0,0) -> (x1,y1) -> (x2,y2) -> (1,1)`.
 * Solves `B_x(u) = t` via Newton-Raphson with guaranteed bisection fallback.
 *
 * @param {number} t - Normalized time in `[0, 1]`
 * @param {number} [x1=0.25]
 * @param {number} [y1=0.1]
 * @param {number} [x2=0.25]
 * @param {number} [y2=1.0]
 * @returns {number}
 */
export function evaluateCubicBezier(t, x1 = 0.25, y1 = 0.1, x2 = 0.25, y2 = 1.0) {
  if (!Number.isFinite(t) || t <= 0) {
    return 0;
  }
  if (t >= 1) {
    return 1;
  }
  const cx1 = Math.max(0, Math.min(1, Number.isFinite(x1) ? x1 : 0.25));
  const cy1 = Number.isFinite(y1) ? y1 : 0.1;
  const cx2 = Math.max(0, Math.min(1, Number.isFinite(x2) ? x2 : 0.25));
  const cy2 = Number.isFinite(y2) ? y2 : 1.0;

  // Horner form coefficients for B(u) = ((a*u + b)*u + c)*u
  const ax = 3 * cx1 - 3 * cx2 + 1;
  const bx = 3 * cx2 - 6 * cx1;
  const cx = 3 * cx1;

  const ay = 3 * cy1 - 3 * cy2 + 1;
  const by = 3 * cy2 - 6 * cy1;
  const cy = 3 * cy1;

  const sampleX = (u) => ((ax * u + bx) * u + cx) * u;
  const sampleDX = (u) => (3 * ax * u + 2 * bx) * u + cx;
  const sampleY = (u) => ((ay * u + by) * u + cy) * u;

  // Newton-Raphson solver bounded in [0, 1]; require non-degenerate derivative so small
  // x-residual near flat regions (e.g. x1=x2=0, B_x(u)=u^3) never exits with huge y-error.
  let u = t;
  for (let i = 0; i < 8; i += 1) {
    const err = sampleX(u) - t;
    const dx = sampleDX(u);
    if (Math.abs(dx) < 1e-3) {
      break;
    }
    const step = err / dx;
    if (Math.abs(err) < 1e-7 && Math.abs(step) < 1e-6) {
      return sampleY(u);
    }
    u -= step;
    if (u < 0 || u > 1) {
      break;
    }
  }

  // Monotone bisection fallback bounded on parameter bracket width (converges to <1e-9 in 32 steps).
  let lo = 0;
  let hi = 1;
  for (let i = 0; i < 32; i += 1) {
    u = 0.5 * (lo + hi);
    const x = sampleX(u);
    if (x < t) {
      lo = u;
    } else {
      hi = u;
    }
    if (hi - lo < 1e-7) {
      break;
    }
  }
  return sampleY(0.5 * (lo + hi));
}

/**
 * Evaluate an analytical bounce-out easing curve (inspired by aviutl-plugin-curve_editor).
 *
 * @param {number} t - Normalized time in `[0, 1]`
 * @param {{ bounces?: number, decay?: number }} [opts]
 * @returns {number}
 */
export function evaluateBounce(t, { bounces = 4, decay = 0.5 } = {}) {
  if (!Number.isFinite(t) || t <= 0) {
    return 0;
  }
  if (t >= 1) {
    return 1;
  }
  const nBounces = Math.max(1, Math.min(8, Math.round(Number.isFinite(bounces) ? bounces : 4)));
  const r = Math.max(0.1, Math.min(0.85, Number.isFinite(decay) ? decay : 0.5));

  // Classic Penner / AviUtl 4-bounce parabolic curve when using standard parameters
  if (nBounces === 4 && Math.abs(r - 0.5) < 1e-6) {
    const n1 = 7.5625;
    const d1 = 2.75;
    if (t < 1 / d1) {
      return n1 * t * t;
    }
    if (t < 2 / d1) {
      const u = t - 1.5 / d1;
      return n1 * u * u + 0.75;
    }
    if (t < 2.5 / d1) {
      const u = t - 2.25 / d1;
      return n1 * u * u + 0.9375;
    }
    const u = t - 2.625 / d1;
    return n1 * u * u + 0.984375;
  }

  // Generalized exact multi-bounce interval decomposition: first fall width = 1,
  // each subsequent full bounce k has width = 2 * sqrt(r)^k and rebound height = r^k.
  const sqrtR = Math.sqrt(r);
  const widths = [1];
  for (let k = 1; k < nBounces; k += 1) {
    widths.push(2 * Math.pow(sqrtR, k));
  }
  const totalWidth = widths.reduce((acc, w) => acc + w, 0);
  const scaled = t * totalWidth;
  if (scaled <= 1) {
    return scaled * scaled;
  }
  let cursor = 1;
  for (let k = 1; k < nBounces; k += 1) {
    const w = widths[k];
    if (scaled <= cursor + w || k === nBounces - 1) {
      const half = w * 0.5;
      const center = cursor + half;
      const local = (scaled - center) / half;
      const height = Math.pow(r, k);
      return Math.min(1, Math.max(0, 1 - height * (1 - local * local)));
    }
    cursor += w;
  }
  return 1;
}

/**
 * Evaluate an analytical damped-sine elastic-out easing curve (aviutl-plugin-curve_editor).
 *
 * @param {number} t - Normalized time in `[0, 1]`
 * @param {{ amplitude?: number, period?: number }} [opts]
 * @returns {number}
 */
export function evaluateElastic(t, { amplitude = 1.0, period = 0.3 } = {}) {
  if (!Number.isFinite(t) || t <= 0) {
    return 0;
  }
  if (t >= 1) {
    return 1;
  }
  const p = Math.max(0.05, Number.isFinite(period) ? period : 0.3);
  const a = Math.max(1.0, Number.isFinite(amplitude) ? amplitude : 1.0);
  const s = (p / (2 * Math.PI)) * Math.asin(1 / a);
  return a * Math.pow(2, -10 * t) * Math.sin(((t - s) * (2 * Math.PI)) / p) + 1;
}
