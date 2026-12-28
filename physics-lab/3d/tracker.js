(function (root) {
  'use strict';

  var MAX_HIST = 44;
  var MAX_HIST_AGE = 0.85;
  var MIN_READY_N = 5;
  var MIN_READY_SPAN = 0.12;
  var MIN_QUAD_N = 7;
  var MIN_QUAD_SPAN = 0.22;
  var MAX_SPEED = 1800;
  var MAX_ACCEL = 1600;
  var LOST_MAX_FRAMES = 3;
  var LOST_MAX_TIME = 0.25;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function rgbToHsv(r, g, b) {
    var max = r > g ? (r > b ? r : b) : (g > b ? g : b);
    var min = r < g ? (r < b ? r : b) : (g < b ? g : b);
    var d = max - min;
    var h = 0;
    if (d > 0) {
      if (max === r) {
        h = 60 * (((g - b) / d) % 6);
        if (h < 0) h += 360;
      } else if (max === g) {
        h = 60 * ((b - r) / d + 2);
      } else {
        h = 60 * ((r - g) / d + 4);
      }
    }
    return { h: h, s: max > 0 ? d / max : 0, v: max / 255 };
  }

  function hueDiff(a, b) {
    var d = Math.abs(a - b);
    return d > 180 ? 360 - d : d;
  }

  function buildSwatches(swatches) {
    var n = swatches.length;
    var out = new Array(n);
    var i, j, sw, hsv;
    for (i = 0; i < n; i++) {
      sw = swatches[i] || [0, 0, 0];
      hsv = rgbToHsv(sw[0] || 0, sw[1] || 0, sw[2] || 0);
      out[i] = {
        h: hsv.h,
        s: hsv.s,
        v: hsv.v,
        minS: clamp(hsv.s * 0.42, 0.22, 0.40),
        minV: clamp(hsv.v * 0.28, 0.14, 0.30),
        hueTol: 28
      };
    }
    for (i = 0; i < n; i++) {
      for (j = i + 1; j < n; j++) {
        var gap = hueDiff(out[i].h, out[j].h);
        if (gap < 64) {
          var lim = Math.max(12, gap * 0.44);
          if (lim < out[i].hueTol) out[i].hueTol = lim;
          if (lim < out[j].hueTol) out[j].hueTol = lim;
        }
      }
    }
    return out;
  }

  function matchSwatch(r, g, b, sw) {
    var max = r > g ? (r > b ? r : b) : (g > b ? g : b);
    if (max < 36) return -1;
    var min = r < g ? (r < b ? r : b) : (g < b ? g : b);
    var d = max - min;
    if (d * 5 < max) return -1;
    var s = d / max;
    if (s < sw.minS) return -1;
    var v = max / 255;
    if (v < sw.minV) return -1;
    var h;
    if (max === r) {
      h = 60 * (((g - b) / d) % 6);
      if (h < 0) h += 360;
    } else if (max === g) {
      h = 60 * ((b - r) / d + 2);
    } else {
      h = 60 * ((r - g) / d + 4);
    }
    var dh = Math.abs(h - sw.h);
    if (dh > 180) dh = 360 - dh;
    if (dh > sw.hueTol) return -1;
    var sRel = Math.min(1, s / Math.max(0.25, sw.s));
    return (1 - dh / sw.hueTol) * (0.55 + 0.45 * sRel) * (1 - 0.30 * Math.abs(v - sw.v));
  }

  function bestSwatch(r, g, b, sws) {
    var max = r > g ? (r > b ? r : b) : (g > b ? g : b);
    if (max < 36) return -1;
    var min = r < g ? (r < b ? r : b) : (g < b ? g : b);
    var d = max - min;
    if (d * 5 < max) return -1;
    var s = d / max;
    var v = max / 255;
    var h;
    if (max === r) {
      h = 60 * (((g - b) / d) % 6);
      if (h < 0) h += 360;
    } else if (max === g) {
      h = 60 * ((b - r) / d + 2);
    } else {
      h = 60 * ((r - g) / d + 4);
    }
    var best = -1;
    var bestScore = 0;
    for (var i = 0; i < sws.length; i++) {
      var sw = sws[i];
      if (s < sw.minS || v < sw.minV) continue;
      var dh = Math.abs(h - sw.h);
      if (dh > 180) dh = 360 - dh;
      if (dh > sw.hueTol) continue;
      var sRel = Math.min(1, s / Math.max(0.25, sw.s));
      var sc = (1 - dh / sw.hueTol) * (0.55 + 0.45 * sRel) * (1 - 0.30 * Math.abs(v - sw.v));
      if (sc > bestScore) {
        bestScore = sc;
        best = i;
      }
    }
    return best;
  }

  function solveWLS(u, xs, ys, w, n) {
    var s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, sw2 = 0;
    var bx0 = 0, bx1 = 0, bx2 = 0;
    var by0 = 0, by1 = 0, by2 = 0;
    var i, ui, u2, wi, xi, yi;
    for (i = 0; i < n; i++) {
      wi = w[i];
      ui = u[i];
      u2 = ui * ui;
      xi = xs[i];
      yi = ys[i];
      s0 += wi;
      s1 += wi * ui;
      s2 += wi * u2;
      s3 += wi * u2 * ui;
      s4 += wi * u2 * u2;
      sw2 += wi * wi;
      bx0 += wi * xi;
      bx1 += wi * ui * xi;
      bx2 += wi * 0.5 * u2 * xi;
      by0 += wi * yi;
      by1 += wi * ui * yi;
      by2 += wi * 0.5 * u2 * yi;
    }
    if (s0 <= 1e-12) return null;

    var lamV = 1e-4 * s0;
    var lamA = 6e-6 * s0;

    // Linear fit: c0 + c1 * u
    var l11 = s2 + lamV;
    var detL = s0 * l11 - s1 * s1;
    var lx0, lx1, ly0, ly1;
    if (detL > 1e-12) {
      lx0 = (l11 * bx0 - s1 * bx1) / detL;
      lx1 = (s0 * bx1 - s1 * bx0) / detL;
      ly0 = (l11 * by0 - s1 * by1) / detL;
      ly1 = (s0 * by1 - s1 * by0) / detL;
    } else {
      lx0 = bx0 / s0;
      lx1 = 0;
      ly0 = by0 / s0;
      ly1 = 0;
    }
    var rssLin = 0;
    for (i = 0; i < n; i++) {
      var exL = xs[i] - (lx0 + lx1 * u[i]);
      var eyL = ys[i] - (ly0 + ly1 * u[i]);
      rssLin += w[i] * (exL * exL + eyL * eyL);
    }

    // Quadratic fit: c0 + c1 * u + 0.5 * c2 * u^2 via 3x3 Cholesky
    var quad = null;
    var a00 = s0, a01 = s1, a02 = 0.5 * s2;
    var a11 = s2 + lamV, a12 = 0.5 * s3;
    var a22 = 0.25 * s4 + lamA;
    var c00 = Math.sqrt(a00);
    var c10 = a01 / c00;
    var c20 = a02 / c00;
    var d11 = a11 - c10 * c10;
    if (d11 > 1e-12) {
      var c11 = Math.sqrt(d11);
      var c21 = (a12 - c20 * c10) / c11;
      var d22 = a22 - c20 * c20 - c21 * c21;
      if (d22 > 1e-12) {
        var c22 = Math.sqrt(d22);
        var tx0 = bx0 / c00;
        var tx1 = (bx1 - c10 * tx0) / c11;
        var tx2 = (bx2 - c20 * tx0 - c21 * tx1) / c22;
        var qx2 = tx2 / c22;
        var qx1 = (tx1 - c21 * qx2) / c11;
        var qx0 = (tx0 - c10 * qx1 - c20 * qx2) / c00;

        var ty0 = by0 / c00;
        var ty1 = (by1 - c10 * ty0) / c11;
        var ty2 = (by2 - c20 * ty0 - c21 * ty1) / c22;
        var qy2 = ty2 / c22;
        var qy1 = (ty1 - c21 * qy2) / c11;
        var qy0 = (ty0 - c10 * qy1 - c20 * qy2) / c00;

        var rssQuad = 0;
        for (i = 0; i < n; i++) {
          ui = u[i];
          var h2 = 0.5 * ui * ui;
          var exQ = xs[i] - (qx0 + qx1 * ui + qx2 * h2);
          var eyQ = ys[i] - (qy0 + qy1 * ui + qy2 * h2);
          rssQuad += w[i] * (exQ * exQ + eyQ * eyQ);
        }
        quad = { x0: qx0, vx: qx1, ax: qx2, y0: qy0, vy: qy1, ay: qy2, rss: rssQuad };
      }
    }

    return {
      s0: s0,
      nEff: sw2 > 0 ? (s0 * s0) / sw2 : 0,
      lin: { x0: lx0, vx: lx1, y0: ly0, vy: ly1, rss: rssLin },
      quad: quad
    };
  }

  function median(arr, n) {
    var tmp = arr.slice(0, n).sort(function (a, b) { return a - b; });
    var m = n >> 1;
    return n & 1 ? tmp[m] : 0.5 * (tmp[m - 1] + tmp[m]);
  }

  function fitTrajectory(hist, tNow, curR) {
    var n = hist.length;
    var span = n > 1 ? tNow - hist[0].t : 0;
    if (n < MIN_READY_N || span < MIN_READY_SPAN) return null;

    var u = new Array(n);
    var xs = new Array(n);
    var ys = new Array(n);
    var bw = new Array(n);
    var i;
    for (i = 0; i < n; i++) {
      var h = hist[i];
      u[i] = h.t - tNow;
      xs[i] = h.x;
      ys[i] = h.y;
      var dtL = i > 0 ? h.t - hist[i - 1].t : hist[1].t - h.t;
      var dtR = i + 1 < n ? hist[i + 1].t - h.t : h.t - hist[i - 1].t;
      var dtW = clamp(0.5 * (dtL + dtR), 0.008, 0.12);
      bw[i] = Math.exp(u[i] / 0.38) * Math.max(0.2, h.q) * dtW;
    }

    var pass1 = solveWLS(u, xs, ys, bw, n);
    if (!pass1) return null;

    var useQ1 = pass1.quad && n >= MIN_QUAD_N && span >= MIN_QUAD_SPAN && pass1.quad.rss < pass1.lin.rss * 0.82;
    var errs = new Array(n);
    for (i = 0; i < n; i++) {
      var ui = u[i];
      var px, py;
      if (useQ1) {
        var h2 = 0.5 * ui * ui;
        px = pass1.quad.x0 + pass1.quad.vx * ui + pass1.quad.ax * h2;
        py = pass1.quad.y0 + pass1.quad.vy * ui + pass1.quad.ay * h2;
      } else {
        px = pass1.lin.x0 + pass1.lin.vx * ui;
        py = pass1.lin.y0 + pass1.lin.vy * ui;
      }
      errs[i] = Math.hypot(xs[i] - px, ys[i] - py);
    }

    var scale = Math.max(2.5, 1.8 * median(errs, n));
    var w = new Array(n);
    for (i = 0; i < n; i++) {
      var rNorm = errs[i] / scale;
      w[i] = bw[i] / (1 + rNorm * rNorm);
    }

    var sol = solveWLS(u, xs, ys, w, n);
    if (!sol) sol = pass1;

    var lin = sol.lin;
    var quad = sol.quad;
    var alpha = 0;
    if (quad && n >= MIN_QUAD_N && span >= MIN_QUAD_SPAN && sol.nEff >= 5.0) {
      var aQ = Math.hypot(quad.ax, quad.ay);
      if (aQ >= 20) {
        var df2 = Math.max(2, sol.nEff - 3);
        var denom = Math.max(quad.rss, sol.s0 * 1.25) / df2;
        var fStat = ((lin.rss - quad.rss) * 0.5) / denom;
        alpha = clamp((fStat - 3.5) / 5.0, 0, 1);
      }
    }

    var x0 = lin.x0 + (quad ? alpha * (quad.x0 - lin.x0) : 0);
    var y0 = lin.y0 + (quad ? alpha * (quad.y0 - lin.y0) : 0);
    var vx = lin.vx + (quad ? alpha * (quad.vx - lin.vx) : 0);
    var vy = lin.vy + (quad ? alpha * (quad.vy - lin.vy) : 0);
    var ax = quad ? alpha * quad.ax : 0;
    var ay = quad ? alpha * quad.ay : 0;
    var rssBlend = lin.rss + (quad ? alpha * (quad.rss - lin.rss) : 0);
    var rms = Math.sqrt(Math.max(0, rssBlend) / sol.s0);

    var aMag = Math.hypot(ax, ay);
    if (aMag > MAX_ACCEL) {
      var aScale = MAX_ACCEL / aMag;
      ax *= aScale;
      ay *= aScale;
      aMag = MAX_ACCEL;
    }
    var vMag = Math.hypot(vx, vy);
    if (vMag > MAX_SPEED) {
      var vScale = MAX_SPEED / vMag;
      vx *= vScale;
      vy *= vScale;
      vMag = MAX_SPEED;
    }

    // Stationary detection over recent window
    var mx = 0, my = 0, wSum = 0;
    for (i = 0; i < n; i++) {
      mx += w[i] * xs[i];
      my += w[i] * ys[i];
      wSum += w[i];
    }
    mx /= wSum;
    my /= wSum;
    var maxDev = 0;
    for (i = 0; i < n; i++) {
      var dM = Math.hypot(xs[i] - mx, ys[i] - my);
      if (dM > maxDev) maxDev = dM;
    }
    var netD = Math.hypot(xs[n - 1] - xs[0], ys[n - 1] - ys[0]);
    var stationary =
      vMag < 18 &&
      aMag < 45 &&
      netD < Math.max(6, 0.35 * curR) &&
      maxDev < Math.max(7.5, 0.45 * curR) &&
      vMag * span < Math.max(5.5, 2.2 * rms);

    if (stationary) {
      x0 = mx;
      y0 = my;
      vx = 0;
      vy = 0;
      ax = 0;
      ay = 0;
      vMag = 0;
      aMag = 0;
      alpha = 0;
    }

    var dotVA = vx * ax + vy * ay;
    var isGravityLike = ay > 0 && ay > 0.65 * aMag;
    var friction = !stationary && aMag > 20 && vMag > 1 && !isGravityLike && dotVA < -0.82 * vMag * aMag;
    var tStop = friction ? -dotVA / (ax * ax + ay * ay) : Infinity;

    return {
      t: tNow,
      x0: x0,
      y0: y0,
      vx: vx,
      vy: vy,
      ax: ax,
      ay: ay,
      vMag: vMag,
      aMag: aMag,
      rms: rms,
      span: span,
      nEff: sol.nEff,
      alpha: alpha,
      stationary: stationary,
      friction: friction,
      tStop: tStop,
      lin: lin
    };
  }

  function evalFit(fit, dt) {
    var te = fit.friction && dt > fit.tStop ? fit.tStop : dt;
    return {
      x: fit.x0 + fit.vx * te + 0.5 * fit.ax * te * te,
      y: fit.y0 + fit.vy * te + 0.5 * fit.ay * te * te
    };
  }

  function buildPath(fit, horizon, obsQ) {
    var H = typeof horizon === 'number' && horizon > 0 ? horizon : 0.6;
    var steps = clamp(Math.round(H / 0.05), 6, 20);
    var path = new Array(steps);
    var span = Math.max(0.15, fit.span);
    var nFactor = 1.15 + 2.0 / Math.sqrt(Math.max(2, fit.nEff));
    var qFactor = 1.0 + 0.45 * (1 - obsQ);
    var baseErr = Math.max(1.0, fit.rms);
    var prevSpread = 0;

    for (var k = 1; k <= steps; k++) {
      var dt = (k / steps) * H;
      var pt = evalFit(fit, dt);
      var ratio = dt / span;
      var linPart = (baseErr + 0.9) * ratio * nFactor;
      var quadPart = (0.055 * fit.aMag + 0.25 * baseErr * fit.alpha / (span * span)) * dt * dt;
      var disc = 0;
      if (fit.alpha > 0 && fit.lin) {
        var lx = fit.lin.x0 + fit.lin.vx * dt;
        var ly = fit.lin.y0 + fit.lin.vy * dt;
        disc = 0.12 * (1 - fit.alpha * 0.5) * Math.hypot(pt.x - lx, pt.y - ly);
      }
      var raw = (0.75 * baseErr + linPart + quadPart + disc) * qFactor;
      var spread = Math.min(260, Math.max(prevSpread + 0.05, raw));
      prevSpread = spread;
      path[k - 1] = { x: pt.x, y: pt.y, dt: dt, spread: spread };
    }
    return path;
  }

  function create() {
    var bufW = 0, bufH = 0, gw = 0, gh = 0;
    var grid = null, visited = null, queue = null;
    var lastStepT = null;
    var tracks = [];

    function makeTrack() {
      return {
        active: false,
        hist: [],
        lastT: 0,
        lastX: 0,
        lastY: 0,
        lastR: 0,
        emaArea: 0,
        estVx: 0,
        estVy: 0,
        fit: null,
        lostFrames: 0,
        lostSince: 0
      };
    }

    function resetTrack(tr) {
      tr.active = false;
      tr.hist.length = 0;
      tr.lastT = 0;
      tr.lastX = 0;
      tr.lastY = 0;
      tr.lastR = 0;
      tr.emaArea = 0;
      tr.estVx = 0;
      tr.estVy = 0;
      tr.fit = null;
      tr.lostFrames = 0;
      tr.lostSince = 0;
    }

    function reset() {
      lastStepT = null;
      for (var i = 0; i < tracks.length; i++) resetTrack(tracks[i]);
    }

    function ensureBuffers(w, h) {
      if (w === bufW && h === bufH) return;
      bufW = w;
      bufH = h;
      gw = (w + 1) >> 1;
      gh = (h + 1) >> 1;
      grid = new Uint8Array(gw * gh);
      visited = new Int32Array(gw * gh);
      queue = new Int32Array(gw * gh);
    }

    function detectCandidates(img, sws) {
      var w = img.width | 0;
      var h = img.height | 0;
      var data = img.data;
      var numSw = sws.length;
      var cands = new Array(numSw);
      var i;
      for (i = 0; i < numSw; i++) cands[i] = [];
      if (w < 4 || h < 4 || !data || data.length < w * h * 4) return cands;

      ensureBuffers(w, h);
      var counts = new Uint8Array(numSw);
      var gy, gx, idx = 0;

      for (gy = 0; gy < gh; gy++) {
        var y0 = gy << 1;
        var y1 = y0 + 1 < h ? y0 + 1 : y0;
        var row0 = y0 * w;
        var row1 = y1 * w;
        for (gx = 0; gx < gw; gx++, idx++) {
          var x0 = gx << 1;
          var x1 = x0 + 1 < w ? x0 + 1 : x0;
          var p0 = (row0 + x0) << 2;
          var p1 = (row0 + x1) << 2;
          var p2 = (row1 + x0) << 2;
          var p3 = (row1 + x1) << 2;

          var ar = (data[p0] + data[p1] + data[p2] + data[p3]) >> 2;
          var ag = (data[p0 + 1] + data[p1 + 1] + data[p2 + 1] + data[p3 + 1]) >> 2;
          var ab = (data[p0 + 2] + data[p1 + 2] + data[p2 + 2] + data[p3 + 2]) >> 2;

          var lbl = bestSwatch(ar, ag, ab, sws);
          if (lbl >= 0) {
            grid[idx] = lbl + 1;
            continue;
          }

          for (i = 0; i < numSw; i++) counts[i] = 0;
          var m0 = bestSwatch(data[p0], data[p0 + 1], data[p0 + 2], sws);
          if (m0 >= 0) counts[m0]++;
          var m1 = bestSwatch(data[p1], data[p1 + 1], data[p1 + 2], sws);
          if (m1 >= 0) counts[m1]++;
          var m2 = bestSwatch(data[p2], data[p2 + 1], data[p2 + 2], sws);
          if (m2 >= 0) counts[m2]++;
          var m3 = bestSwatch(data[p3], data[p3 + 1], data[p3 + 2], sws);
          if (m3 >= 0) counts[m3]++;

          var bestC = 1;
          var bestK = -1;
          for (i = 0; i < numSw; i++) {
            if (counts[i] > bestC) {
              bestC = counts[i];
              bestK = i;
            }
          }
          grid[idx] = bestK >= 0 ? bestK + 1 : 0;
        }
      }

      visited.fill(0);
      var compId = 0;
      var maxCells = Math.floor(gw * gh * 0.22);
      var maxArea = Math.floor(w * h * 0.22);
      var totalCells = gw * gh;

      for (i = 0; i < totalCells; i++) {
        var label = grid[i];
        if (label === 0 || visited[i] !== 0) continue;
        compId++;
        var head = 0, tail = 0;
        queue[tail++] = i;
        visited[i] = compId;
        var minGX = i % gw, maxGX = minGX;
        var minGY = (i / gw) | 0, maxGY = minGY;

        while (head < tail) {
          var cur = queue[head++];
          var cx = cur % gw;
          var cy = (cur / gw) | 0;
          if (cx < minGX) minGX = cx;
          if (cx > maxGX) maxGX = cx;
          if (cy < minGY) minGY = cy;
          if (cy > maxGY) maxGY = cy;

          var ny0 = cy > 0 ? cy - 1 : 0;
          var ny1 = cy + 1 < gh ? cy + 1 : gh - 1;
          var nx0 = cx > 0 ? cx - 1 : 0;
          var nx1 = cx + 1 < gw ? cx + 1 : gw - 1;
          for (var ny = ny0; ny <= ny1; ny++) {
            var nRow = ny * gw;
            for (var nx = nx0; nx <= nx1; nx++) {
              var ni = nRow + nx;
              if (grid[ni] === label && visited[ni] === 0) {
                visited[ni] = compId;
                queue[tail++] = ni;
              }
            }
          }
        }

        if (tail < 4 || tail > maxCells) continue;

        var swIdx = label - 1;
        var sw = sws[swIdx];
        var bx0 = minGX > 0 ? (minGX << 1) - 1 : 0;
        var by0 = minGY > 0 ? (minGY << 1) - 1 : 0;
        var bx1 = Math.min(w - 1, (maxGX << 1) + 2);
        var by1 = Math.min(h - 1, (maxGY << 1) + 2);

        var area = 0, sumX = 0, sumY = 0, sumScore = 0;
        var minX = w, maxX = -1, minY = h, maxY = -1;

        for (var py = by0; py <= by1; py++) {
          var pRow = py * w;
          var gpy = py >> 1;
          var gRow = gpy * gw;
          for (var px = bx0; px <= bx1; px++) {
            var gpx = px >> 1;
            var gi = gRow + gpx;
            var ok = visited[gi] === compId;
            if (!ok && grid[gi] === 0) {
              ok =
                (gpx > 0 && visited[gi - 1] === compId) ||
                (gpx + 1 < gw && visited[gi + 1] === compId) ||
                (gpy > 0 && visited[gi - gw] === compId) ||
                (gpy + 1 < gh && visited[gi + gw] === compId);
            }
            if (!ok) continue;
            var off = (pRow + px) << 2;
            var sc = matchSwatch(data[off], data[off + 1], data[off + 2], sw);
            if (sc <= 0) continue;
            area++;
            sumX += px;
            sumY += py;
            sumScore += sc;
            if (px < minX) minX = px;
            if (px > maxX) maxX = px;
            if (py < minY) minY = py;
            if (py > maxY) maxY = py;
          }
        }

        if (area < 18 || area > maxArea) continue;
        var bwPx = maxX - minX + 1;
        var bhPx = maxY - minY + 1;
        var fill = area / (bwPx * bhPx);
        var aspect = Math.min(bwPx, bhPx) / Math.max(bwPx, bhPx);
        var nearEdge = minX <= 1 || maxX >= w - 2 || minY <= 1 || maxY >= h - 2;
        if (fill < 0.18 || (!nearEdge && aspect < 0.18)) continue;

        var meanScore = sumScore / area;
        if (meanScore < 0.18) continue;

        var fillQ = clamp((fill - 0.16) / 0.56, 0, 1);
        var aspectQ = clamp((aspect - (nearEdge ? 0.08 : 0.16)) / 0.56, 0, 1);
        var sizeQ = clamp((area - 16) / 72, 0, 1);
        var obsQ = clamp(0.45 * meanScore + 0.25 * fillQ + 0.15 * aspectQ + 0.15 * sizeQ, 0, 1);
        if (obsQ < 0.25) continue;

        cands[swIdx].push({
          x: sumX / area,
          y: sumY / area,
          r: Math.sqrt(area / Math.PI),
          area: area,
          q: obsQ,
          fill: fill
        });
      }

      return cands;
    }

    function updateTrack(tr, cands, t, sameT, horizon) {
      var chosen = null;
      var i, c;

      if (tr.active) {
        var dt = Math.max(0, t - tr.lastT);
        var predX = tr.lastX;
        var predY = tr.lastY;
        var spdEst = Math.hypot(tr.estVx, tr.estVy);

        if (tr.fit) {
          var dtGate = Math.min(0.35, dt);
          var ep = evalFit(tr.fit, dtGate);
          predX = ep.x;
          predY = ep.y;
          spdEst = tr.fit.vMag;
        } else if (dt > 0 && dt < 0.35) {
          predX = tr.lastX + tr.estVx * dt;
          predY = tr.lastY + tr.estVy * dt;
        }

        var gate = Math.max(45, tr.lastR * 3.5) + (spdEst + 220) * dt + 225 * dt * dt;
        var bestCost = Infinity;
        for (i = 0; i < cands.length; i++) {
          c = cands[i];
          if (c.area < 0.35 * tr.emaArea || c.area > 3.0 * tr.emaArea) continue;
          var dist = Math.hypot(c.x - predX, c.y - predY);
          if (dist > gate) continue;
          var areaPen = Math.abs(Math.log(c.area / tr.emaArea));
          var cost = dist / gate + 0.35 * areaPen - 0.30 * c.q;
          if (cost < bestCost) {
            bestCost = cost;
            chosen = c;
          }
        }

        if (!chosen) {
          if (tr.lostFrames === 0) tr.lostSince = t;
          tr.lostFrames++;
          if (tr.lostFrames >= LOST_MAX_FRAMES || t - tr.lostSince >= LOST_MAX_TIME) {
            resetTrack(tr);
          }
          return null;
        }

        var hadGap = tr.lostFrames;
        tr.lostFrames = 0;
        if (dt > 0.004 && dt < 0.4) {
          var ivx = clamp((chosen.x - tr.lastX) / dt, -MAX_SPEED, MAX_SPEED);
          var ivy = clamp((chosen.y - tr.lastY) / dt, -MAX_SPEED, MAX_SPEED);
          tr.estVx = 0.5 * tr.estVx + 0.5 * ivx;
          tr.estVy = 0.5 * tr.estVy + 0.5 * ivy;
        }
        tr.emaArea = 0.78 * tr.emaArea + 0.22 * chosen.area;
        tr.lastT = t;
        tr.lastX = chosen.x;
        tr.lastY = chosen.y;
        tr.lastR = chosen.r;

        if (sameT && tr.hist.length > 0 && tr.hist[tr.hist.length - 1].t === t) {
          tr.hist[tr.hist.length - 1] = { t: t, x: chosen.x, y: chosen.y, r: chosen.r, q: chosen.q };
        } else {
          tr.hist.push({ t: t, x: chosen.x, y: chosen.y, r: chosen.r, q: chosen.q });
        }
        while (tr.hist.length > MAX_HIST || (tr.hist.length > MIN_READY_N && t - tr.hist[0].t > MAX_HIST_AGE)) {
          tr.hist.shift();
        }

        var fit = fitTrajectory(tr.hist, t, chosen.r);
        tr.fit = fit;
        var gapPen = hadGap > 0 ? Math.max(0.7, 1 - 0.12 * hadGap) : 1;

        if (!fit) {
          var span0 = tr.hist.length > 1 ? t - tr.hist[0].t : 0;
          var histQ0 = clamp(span0 / 0.35, 0, 1) * clamp(tr.hist.length / 8, 0, 1);
          var conf0 = clamp(chosen.q * (0.45 + 0.30 * histQ0) * gapPen, 0, 1);
          return {
            x: chosen.x,
            y: chosen.y,
            r: chosen.r,
            confidence: conf0,
            ready: false,
            path: [],
            speed: 0
          };
        }

        var histQ = clamp(fit.span / 0.35, 0, 1) * clamp(tr.hist.length / 8, 0, 1);
        var rScale = Math.max(8, 0.7 * chosen.r);
        var fitQ = 1 / (1 + (fit.rms / rScale) * (fit.rms / rScale));
        var conf = clamp(chosen.q * (0.35 + 0.35 * fitQ + 0.30 * histQ) * gapPen, 0, 1);

        return {
          x: chosen.x,
          y: chosen.y,
          r: chosen.r,
          confidence: conf,
          ready: true,
          path: buildPath(fit, horizon, chosen.q),
          speed: fit.vMag
        };
      }

      // Uninitialized / reacquire state
      var bestScore = -1;
      for (i = 0; i < cands.length; i++) {
        c = cands[i];
        if (c.area < 24 || c.q < 0.30) continue;
        var score = c.q * (0.60 + 0.40 * Math.min(1, c.area / 400)) * (0.5 + 0.5 * Math.min(1, c.fill / 0.75));
        if (score > bestScore) {
          bestScore = score;
          chosen = c;
        }
      }
      if (!chosen) return null;

      tr.active = true;
      tr.hist = [{ t: t, x: chosen.x, y: chosen.y, r: chosen.r, q: chosen.q }];
      tr.lastT = t;
      tr.lastX = chosen.x;
      tr.lastY = chosen.y;
      tr.lastR = chosen.r;
      tr.emaArea = chosen.area;
      tr.estVx = 0;
      tr.estVy = 0;
      tr.fit = null;
      tr.lostFrames = 0;

      return {
        x: chosen.x,
        y: chosen.y,
        r: chosen.r,
        confidence: clamp(chosen.q * 0.45, 0, 1),
        ready: false,
        path: [],
        speed: 0
      };
    }

    function step(img, t, swatches, horizon) {
      var nSw = Array.isArray(swatches) ? swatches.length : 0;
      if (nSw === 0) return [null, null];
      while (tracks.length < nSw) tracks.push(makeTrack());

      if (typeof t !== 'number' || !isFinite(t)) {
        var empty = new Array(nSw);
        for (var k = 0; k < nSw; k++) empty[k] = null;
        return empty;
      }

      if (lastStepT !== null && t < lastStepT) reset();
      var sameT = lastStepT !== null && t === lastStepT;
      lastStepT = t;

      var sws = buildSwatches(swatches);
      var cands = img && img.data ? detectCandidates(img, sws) : null;
      var out = new Array(nSw);
      for (var i = 0; i < nSw; i++) {
        out[i] = updateTrack(tracks[i], cands ? cands[i] : [], t, sameT, horizon);
      }
      return out;
    }

    return { reset: reset, step: step };
  }

  root.Lookahead = { create: create };
})(typeof window !== 'undefined' ? window : globalThis);
