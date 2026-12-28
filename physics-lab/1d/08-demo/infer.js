(function (root) {
  'use strict';

  function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
  }

  function extractFeatures(obs) {
    var x0 = obs[0];
    var x1 = obs[1];
    var x2 = obs[2];
    var x3 = obs[3];
    var x4 = obs[4];
    var x5 = obs[5];
    var x6 = obs[6];
    var x7 = obs[7];
    var x8 = obs[8];
    var x9 = obs[9];
    var x10 = obs[10];
    var x11 = obs[11];
    var x12 = obs[12];
    var c2 = obs[13];
    var c4 = obs[14];

    var p1 = (x2 + x3 + x4) / 3.0;
    var p2 = (x6 + x7 + x8) / 3.0;
    var p3 = (x10 + x11 + x12) / 3.0;

    var d_total = x12 - x0;
    var d_p2 = p2 - 0.1;
    var d_p3 = p3 - 0.1;
    var d_early = p2 - p1;
    var d_late = p3 - p2;
    var d_c1 = x7 - x2;
    var d_c2 = x12 - x7;

    var inv_d_total = 1.0 / Math.max(d_total, 0.02);
    var inv_d_p3 = 1.0 / Math.max(d_p3, 0.02);
    var inv_d_p2 = 1.0 / Math.max(d_p2, 0.015);
    var inv_d_early = 1.0 / Math.max(d_early, 0.01);

    var ratio_smooth = clamp(d_late / Math.max(d_early, 0.01), 0.1, 1.2);
    var b_est_smooth = -5.0 * Math.log(clamp(ratio_smooth, 0.2, 1.1));
    var ratio_half = clamp(d_c2 / Math.max(d_c1, 0.01), 0.1, 1.2);
    var b_est_half = -4.0 * Math.log(clamp(ratio_half, 0.2, 1.1));
    var ratio_p3_p2 = clamp(d_p3 / Math.max(d_p2, 0.015), 1.0, 2.5);

    var inv_c2 = 2.0 / Math.max(c2, 0.0004);
    var inv_c4 = 4.0 / Math.max(c4, 0.0008);
    var k_ls = 20.0 / Math.max(2.0 * c2 + 4.0 * c4, 0.004);

    return [
      x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,
      c2, c4,
      d_total, d_p3, d_early, d_late,
      inv_d_total, inv_d_p3, inv_d_p2, inv_d_early,
      ratio_smooth, b_est_smooth, ratio_half, b_est_half, ratio_p3_p2,
      inv_c2, inv_c4, k_ls
    ];
  }

  function inferSingle(model, obs) {
    var f = extractFeatures(obs);
    var xMean = model.x_mean;
    var xStd = model.x_std;
    var yMean = model.y_mean;
    var yStd = model.y_std;
    var bounds = model.bounds;
    var mlps = model.mlps;
    var tempIndex = typeof model.temp_index === 'number' ? model.temp_index : 15;

    var featureDim = f.length;
    var h = new Array(featureDim);
    for (var i = 0; i < featureDim; i++) {
      h[i] = (f[i] - xMean[i]) / xStd[i];
    }

    var acc = [0.0, 0.0, 0.0];
    var numMlps = mlps.length;

    for (var m = 0; m < numMlps; m++) {
      var layers = mlps[m].layers;
      var numLayers = layers.length;
      var a = h;

      for (var l = 0; l < numLayers; l++) {
        var layer = layers[l];
        var W = layer.W;
        var b = layer.b;
        var inDim = a.length;
        var outDim = b.length;
        var isHidden = l < numLayers - 1;
        var nextA = new Array(outDim);

        for (var j = 0; j < outDim; j++) {
          var sum = 0.0;
          for (var r = 0; r < inDim; r++) {
            sum += a[r] * W[r][j];
          }
          var z = sum + b[j];
          nextA[j] = isHidden ? Math.tanh(z) : z;
        }

        a = nextA;
      }

      acc[0] += a[0];
      acc[1] += a[1];
      acc[2] += a[2];
    }

    var out = new Array(4);
    for (var k = 0; k < 3; k++) {
      var rawY = (acc[k] / numMlps) * yStd[k] + yMean[k];
      out[k] = clamp(rawY, bounds[k][0], bounds[k][1]);
    }
    out[3] = clamp(obs[tempIndex], bounds[3][0], bounds[3][1]);

    return out;
  }

  function isObservationVector(x) {
    return Array.isArray(x) || ArrayBuffer.isView(x);
  }

  function infer(model, obs) {
    if (obs && obs.length > 0 && isObservationVector(obs[0])) {
      var results = new Array(obs.length);
      for (var i = 0; i < obs.length; i++) {
        results[i] = inferSingle(model, obs[i]);
      }
      return results;
    }
    return inferSingle(model, obs);
  }

  root.infer = infer;
})(typeof window !== 'undefined' ? window : (typeof globalThis !== 'undefined' ? globalThis : (typeof global !== 'undefined' ? global : this)));
