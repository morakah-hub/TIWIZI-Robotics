(function () {
  'use strict';
  var TB = [[0.16, 0.65], [0.45, 1.5], [300, 2200], [18, 52]];
  function inRange(v, lo, hi) {
    return typeof v === 'number' && isFinite(v) && v >= lo && v <= hi;
  }
  function okTruth(t) {
    return Array.isArray(t) && t.length === 2 && t.every(function (p) {
      return Array.isArray(p) && p.length === 4 && p.every(function (v, i) {
        return inRange(v, TB[i][0], TB[i][1]);
      });
    });
  }
  function okObs(o) {
    return Array.isArray(o) && o.length === 2 && o.every(function (r) {
      return Array.isArray(r) && r.length === 16 && r.every(function (v, i) {
        return i < 13 ? inRange(v, -0.1, 1.1) : i < 15 ? inRange(v, -0.001, 0.03) : inRange(v, 5, 65);
      });
    });
  }
  window.TIWIZIbridge = {
    send: function (truth, obs) {
      var a = document.getElementById('toRollout');
      if (a) a.href = 'index.html#probe=' + encodeURIComponent(JSON.stringify({ truth: truth, obs: obs }));
    }
  };
  var h = location.hash || '';
  if (!/(^|\/)probe(\.html)?$/i.test(location.pathname || '') && h.startsWith('#probe=') && window.LAB && Array.isArray(window.LAB.cases)) {
    try {
      var d = JSON.parse(decodeURIComponent(h.slice(7)));
      if (d && typeof d === 'object' && okTruth(d.truth) && okObs(d.obs)) {
        window.LAB.cases.unshift({ id: 'Live', truth: d.truth, obs: d.obs, goal: 0.3 });
      }
    } catch (_) {}
  }
})();
