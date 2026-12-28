(function (root) {
  'use strict';

  const DT = 0.005;
  const TOTAL_STEPS = 400;
  const PULSE_STEPS = 24;
  const SAMPLE_STRIDE = 10;
  const INIT_XA = 0.18;
  const INIT_XB = 0.62;
  const RADIUS = 0.055;
  const CONTACT_DIST = 2 * RADIUS;
  const MAX_STIFFNESS = 2200;
  const MIN_FORCE_TENTHS = 10;
  const MAX_FORCE_TENTHS = 80;

  const CANDIDATE_FORCES = (function () {
    const list = [];
    for (let i = MIN_FORCE_TENTHS; i <= MAX_FORCE_TENTHS; i += 1) {
      list.push(i / 10);
    }
    return Object.freeze(list);
  })();

  function isNumericArrayLike(v) {
    return Array.isArray(v) || (ArrayBuffer.isView(v) && !(v instanceof DataView));
  }

  function parsePuck(puck, name) {
    if (!isNumericArrayLike(puck) || puck.length !== 4) {
      throw new TypeError(name + ' must be an array of 4 finite numbers [mass, b, k, T]');
    }
    const m = puck[0];
    const b = puck[1];
    const k = puck[2];
    const T = puck[3];
    if (
      typeof m !== 'number' || !Number.isFinite(m) ||
      typeof b !== 'number' || !Number.isFinite(b) ||
      typeof k !== 'number' || !Number.isFinite(k) ||
      typeof T !== 'number' || !Number.isFinite(T)
    ) {
      throw new TypeError(name + ' parameters must all be finite numbers');
    }
    if (m <= 0) {
      throw new RangeError(name + ' mass must be greater than 0');
    }
    if (b < 0) {
      throw new RangeError(name + ' viscous rate b must be non-negative');
    }
    if (k <= 0) {
      throw new RangeError(name + ' stiffness k must be greater than 0');
    }
    return { m: m, b: b, k: k, T: T };
  }

  function parsePair(pair) {
    if (!Array.isArray(pair) || pair.length !== 2) {
      throw new TypeError('pair must be an array of 2 pucks [pA, pB]');
    }
    return {
      a: parsePuck(pair[0], 'puck A'),
      b: parsePuck(pair[1], 'puck B')
    };
  }

  function validateFiniteNumber(value, name) {
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new TypeError(name + ' must be a finite number');
    }
  }

  function integrate(pA, pB, F, record) {
    const mA = pA.m;
    const bA = pA.b;
    const mB = pB.m;
    const bB = pB.b;
    const invMassSum = 1 / mA + 1 / mB;
    const e = 0.35 + 0.5 * Math.sqrt(Math.min(pA.k, pB.k) / MAX_STIFFNESS);

    let xA = INIT_XA;
    let vA = 0;
    let xB = INIT_XB;
    let vB = 0;

    const rows = record ? [[0, xA, vA, xB, vB]] : null;

    for (let step = 0; step < TOTAL_STEPS; step += 1) {
      const fA = step < PULSE_STEPS ? F : 0;
      vA += DT * (fA / mA - bA * vA);
      vB += DT * (0 - bB * vB);
      xA += DT * vA;
      xB += DT * vB;

      if (xB - xA <= CONTACT_DIST && vA > vB) {
        const j = (1 + e) * (vA - vB) / invMassSum;
        vA -= j / mA;
        vB += j / mB;
        const halfPen = 0.5 * (CONTACT_DIST - (xB - xA));
        xA -= halfPen;
        xB += halfPen;
      }

      if (record && (step + 1) % SAMPLE_STRIDE === 0) {
        const t = ((step + 1) * 5) / 1000;
        rows.push([t, xA, vA, xB, vB]);
      }
    }

    return record ? rows : xB - INIT_XB;
  }

  function rollout(pair, F) {
    const parsed = parsePair(pair);
    validateFiniteNumber(F, 'force F');
    return integrate(parsed.a, parsed.b, F, true);
  }

  function choose(pair, goal) {
    const parsed = parsePair(pair);
    validateFiniteNumber(goal, 'goal');

    let bestForce = CANDIDATE_FORCES[0];
    let bestErr = Infinity;

    for (let i = 0; i < CANDIDATE_FORCES.length; i += 1) {
      const f = CANDIDATE_FORCES[i];
      const disp = integrate(parsed.a, parsed.b, f, false);
      const err = Math.abs(disp - goal);
      if (err < bestErr) {
        bestErr = err;
        bestForce = f;
      }
    }

    return bestForce;
  }

  const physics = Object.freeze({
    rollout: rollout,
    choose: choose
  });

  if (root && typeof root === 'object') {
    root.physics = physics;
  }
  if (typeof module !== 'undefined' && module && module.exports) {
    module.exports = physics;
  }
})(
  typeof window !== 'undefined'
    ? window
    : typeof globalThis !== 'undefined'
      ? globalThis
      : typeof global !== 'undefined'
        ? global
        : this
);
