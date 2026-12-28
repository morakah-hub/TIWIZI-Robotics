'use strict';

const path = require('path');

global.window = global;
require(path.join(__dirname, '../tracker.js'));

const W = 640;
const H = 360;
const R = 12;
const FPS = 30;
const FRAMES = 45;
const HORIZON = 0.3;
const MAX_T = (FRAMES - 1) / FPS;
const BG = [16, 20, 28, 255];
const SWATCHES = [
  [38, 224, 187],
  [248, 153, 41],
];

const BG_BUF = new Uint8ClampedArray(W * H * 4);
for (let i = 0; i < BG_BUF.length; i += 4) {
  BG_BUF[i] = BG[0];
  BG_BUF[i + 1] = BG[1];
  BG_BUF[i + 2] = BG[2];
  BG_BUF[i + 3] = BG[3];
}

function isFin(v) {
  return typeof v === 'number' && Number.isFinite(v);
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function round(v) {
  return Math.round(v * 100) / 100;
}

function summarize(arr) {
  if (!arr.length) return { count: 0, mean: null, median: null, max: null };
  const s = arr.slice().sort((a, b) => a - b);
  const sum = s.reduce((acc, v) => acc + v, 0);
  const mid = Math.floor(s.length / 2);
  const med = s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  return {
    count: s.length,
    mean: round(sum / s.length),
    median: round(med),
    max: round(s[s.length - 1]),
  };
}

function renderFrame(centers) {
  const data = new Uint8ClampedArray(BG_BUF);
  const r2 = R * R;
  for (let k = 0; k < centers.length; k++) {
    const c = centers[k];
    if (!c) continue;
    const col = SWATCHES[k];
    const x0 = Math.max(0, Math.floor(c.x - R));
    const x1 = Math.min(W - 1, Math.ceil(c.x + R));
    const y0 = Math.max(0, Math.floor(c.y - R));
    const y1 = Math.min(H - 1, Math.ceil(c.y + R));
    for (let y = y0; y <= y1; y++) {
      const dy = y - c.y;
      const dy2 = dy * dy;
      const row = y * W;
      for (let x = x0; x <= x1; x++) {
        const dx = x - c.x;
        if (dx * dx + dy2 <= r2) {
          const idx = (row + x) * 4;
          data[idx] = col[0];
          data[idx + 1] = col[1];
          data[idx + 2] = col[2];
          data[idx + 3] = 255;
        }
      }
    }
  }
  return { width: W, height: H, data };
}

function validateStep(out, issues, tag) {
  const fail = (msg) => {
    issues.count++;
    if (issues.samples.length < 12) issues.samples.push(`${tag}: ${msg}`);
  };
  if (!Array.isArray(out) || out.length !== 2) {
    fail('step() must return array of length 2');
    return false;
  }
  let ok = true;
  for (let i = 0; i < 2; i++) {
    const it = out[i];
    if (it === null) continue;
    if (typeof it !== 'object') {
      fail(`obj[${i}] must be null or object`);
      ok = false;
      continue;
    }
    if (!isFin(it.x) || it.x < 0 || it.x > W || !isFin(it.y) || it.y < 0 || it.y > H) {
      fail(`obj[${i}] x/y out of bounds`);
      ok = false;
    }
    if (!isFin(it.r) || it.r <= 0 || it.r >= W) {
      fail(`obj[${i}] invalid radius`);
      ok = false;
    }
    if (!isFin(it.confidence) || it.confidence < 0 || it.confidence > 1) {
      fail(`obj[${i}] confidence outside [0,1]`);
      ok = false;
    }
    if (!isFin(it.speed) || it.speed < 0) {
      fail(`obj[${i}] invalid speed`);
      ok = false;
    }
    if (typeof it.ready !== 'boolean') {
      fail(`obj[${i}] ready must be boolean`);
      ok = false;
    }
    if (!Array.isArray(it.path)) {
      fail(`obj[${i}] path must be array`);
      ok = false;
      continue;
    }
    if (it.ready) {
      if (it.path.length === 0) {
        fail(`obj[${i}] ready=true with empty path`);
        ok = false;
      } else {
        let prevDt = 0;
        for (let p = 0; p < it.path.length; p++) {
          const pt = it.path[p];
          if (!pt || !isFin(pt.x) || !isFin(pt.y) || !isFin(pt.dt) || !isFin(pt.spread)) {
            fail(`obj[${i}] non-finite path point`);
            ok = false;
            break;
          }
          if (pt.dt <= prevDt || pt.spread < 0) {
            fail(`obj[${i}] non-monotonic dt or negative spread`);
            ok = false;
            break;
          }
          prevDt = pt.dt;
        }
        const lastDt = it.path[it.path.length - 1].dt;
        if (Math.abs(lastDt - HORIZON) > 0.06) {
          fail(`obj[${i}] path last dt=${lastDt} not near ${HORIZON}`);
          ok = false;
        }
      }
    }
  }
  return ok;
}

const SCENARIOS = {
  constant: {
    posAt(t) {
      return [
        { x: 80 + 240 * t, y: 100 + 30 * t },
        { x: 560 - 210 * t, y: 280 - 45 * t },
      ];
    },
  },
  parabola: {
    posAt(t) {
      return [
        { x: 80 + 280 * t, y: 150 - 110 * t + 80 * t * t },
        { x: 560 - 260 * t, y: 230 + 110 * t - 75 * t * t },
      ];
    },
  },
  reversal: {
    posAt(t) {
      const tr = 22 / FPS;
      const x0 = t <= tr ? 100 + 260 * t : 100 + 260 * tr - 260 * (t - tr);
      const x1 = t <= tr ? 540 - 220 * t : 540 - 220 * tr + 220 * (t - tr);
      const y1 = t <= tr ? 255 : 255 - 35 * (t - tr);
      return [
        { x: x0, y: 110 },
        { x: x1, y: y1 },
      ];
    },
  },
  loss: {
    lossFrame: [20, 30],
    posAt(t) {
      return [
        t < 20 / FPS - 1e-6 ? { x: 100 + 200 * t, y: 120 } : null,
        t < 30 / FPS - 1e-6 ? { x: 540 - 180 * t, y: 250 } : null,
      ];
    },
  },
  stationary: {
    posAt() {
      return [
        { x: 200, y: 140 },
        { x: 440, y: 230 },
      ];
    },
  },
};

function runScenario(name, spec, issues) {
  const tracker = window.Lookahead.create();
  const objs = [0, 1].map(() => ({
    detected: 0,
    ready: 0,
    detectErr: [],
    forecastErr: [],
    holdErr: [],
    spread: [],
    lastDt: [],
    speed: [],
    preLossReady: 0,
    postLossFrames: 0,
    postLossDetected: 0,
    postLossReady: 0,
    maxPostLossOffset: -1,
    maxPostLossReadyOffset: -1,
  }));

  for (let f = 0; f < FRAMES; f++) {
    const t = f / FPS;
    const truth = spec.posAt(t);
    const img = renderFrame(truth);
    const swatches = SWATCHES.map((s) => s.slice());
    const out = tracker.step(img, t, swatches, HORIZON);
    if (!validateStep(out, issues, `${name}@f${f}`)) continue;

    for (let i = 0; i < 2; i++) {
      const m = objs[i];
      const it = out[i];
      const tr = truth[i];

      if (spec.lossFrame) {
        const lf = spec.lossFrame[i];
        if (f < lf) {
          if (it && it.ready) m.preLossReady++;
        } else {
          m.postLossFrames++;
          if (it !== null) {
            m.postLossDetected++;
            m.maxPostLossOffset = f - lf;
          }
          if (it && it.ready) {
            m.postLossReady++;
            m.maxPostLossReadyOffset = f - lf;
          }
        }
      }

      if (it !== null) {
        m.detected++;
        m.speed.push(it.speed);
        if (tr) m.detectErr.push(dist(it, tr));
        if (it.ready) {
          m.ready++;
          const last = it.path[it.path.length - 1];
          m.lastDt.push(last.dt);
          m.spread.push(last.spread);
          const tf = t + last.dt;
          if (tr && tf <= MAX_T + 1e-6) {
            const fut = spec.posAt(tf)[i];
            if (fut) {
              m.forecastErr.push(dist(last, fut));
              m.holdErr.push(dist(it, fut));
            }
          }
        }
      }
    }
  }

  const perObject = objs.map((m, i) => {
    const fc = summarize(m.forecastErr);
    const hb = summarize(m.holdErr);
    const entry = {
      id: i,
      detectedFrames: m.detected,
      readyFrames: m.ready,
      detectErrPx: summarize(m.detectErr),
      forecastErrPx: fc,
      holdBaselineErrPx: hb,
      beatsHoldBaseline: fc.mean !== null && hb.mean !== null ? fc.mean < hb.mean : null,
      lastDtSec: summarize(m.lastDt),
      spreadPx: summarize(m.spread),
      speedPxPerSec: summarize(m.speed),
    };
    if (spec.lossFrame) {
      entry.loss = {
        lossStartFrame: spec.lossFrame[i],
        preLossReadyFrames: m.preLossReady,
        postLossFrames: m.postLossFrames,
        postLossDetectedFrames: m.postLossDetected,
        postLossReadyFrames: m.postLossReady,
        maxPostLossOffsetFrames: m.maxPostLossOffset,
        maxPostLossReadyOffsetFrames: m.maxPostLossReadyOffset,
        noPersistentHallucination:
          m.preLossReady > 0 && m.maxPostLossOffset <= 4 && m.maxPostLossReadyOffset <= 4,
      };
    }
    return entry;
  });

  const scored = objs[0].forecastErr.length + objs[1].forecastErr.length;
  const bothReady = objs[0].ready > 0 && objs[1].ready > 0;
  let passed = bothReady && scored > 0;
  if (spec.lossFrame) {
    passed = passed && perObject.every((o) => o.loss.noPersistentHallucination);
  }
  return { passed, scoredForecasts: scored, objects: perObject };
}

function runResetTest(issues) {
  const tracker = window.Lookahead.create();
  let preReady = [false, false];
  for (let f = 0; f < 20; f++) {
    const t = f / FPS;
    const out = tracker.step(renderFrame(SCENARIOS.constant.posAt(t)), t, SWATCHES.map((s) => s.slice()), HORIZON);
    if (validateStep(out, issues, `reset_pre@f${f}`)) {
      for (let i = 0; i < 2; i++) if (out[i] && out[i].ready) preReady[i] = true;
    }
  }

  tracker.reset();

  const newPos = [
    { x: 180, y: 260 },
    { x: 460, y: 100 },
  ];
  let immediateReady = false;
  let postReady = [false, false];
  const postDetectErr = [[], []];
  const postForecastErr = [[], []];

  for (let f = 0; f < 25; f++) {
    const t = f / FPS;
    const out = tracker.step(renderFrame(newPos), t, SWATCHES.map((s) => s.slice()), HORIZON);
    if (!validateStep(out, issues, `reset_post@f${f}`)) continue;
    for (let i = 0; i < 2; i++) {
      const it = out[i];
      if (f === 0 && it && it.ready) immediateReady = true;
      if (it) {
        postDetectErr[i].push(dist(it, newPos[i]));
        if (it.ready) {
          postReady[i] = true;
          const last = it.path[it.path.length - 1];
          postForecastErr[i].push(dist(last, newPos[i]));
        }
      }
    }
  }

  const d0 = summarize(postDetectErr[0]);
  const d1 = summarize(postDetectErr[1]);
  const f0 = summarize(postForecastErr[0]);
  const f1 = summarize(postForecastErr[1]);
  const passed =
    preReady[0] &&
    preReady[1] &&
    !immediateReady &&
    postReady[0] &&
    postReady[1] &&
    d0.max !== null &&
    d1.max !== null &&
    d0.max < 15 &&
    d1.max < 15 &&
    f0.max !== null &&
    f1.max !== null &&
    f0.max < 25 &&
    f1.max < 25;

  return {
    passed,
    preResetReady: preReady,
    immediateReadyAfterReset: immediateReady,
    postResetReady: postReady,
    postResetDetectErrPx: [d0, d1],
    postResetForecastErrPx: [f0, f1],
  };
}

function main() {
  if (!window.Lookahead || typeof window.Lookahead.create !== 'function') {
    console.log(JSON.stringify({ ok: false, error: 'window.Lookahead.create missing' }, null, 2));
    process.exitCode = 1;
    return;
  }

  const issues = { count: 0, samples: [] };
  const tests = {};
  for (const name of Object.keys(SCENARIOS)) {
    tests[name] = runScenario(name, SCENARIOS[name], issues);
  }
  tests.reset = runResetTest(issues);

  const allPassed =
    issues.count === 0 && Object.values(tests).every((t) => t.passed === true);

  const report = {
    ok: allPassed,
    config: { width: W, height: H, radius: R, fps: FPS, frames: FRAMES, horizonSec: HORIZON },
    contractIssues: issues,
    tests,
  };

  console.log(JSON.stringify(report, null, 2));
  if (!allPassed) process.exitCode = 1;
}

main();
