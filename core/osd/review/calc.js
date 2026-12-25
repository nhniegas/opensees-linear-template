"use strict";
// Arithmetic of the page, without the page: checked against Python by tests/test_review.py.
const Calc = (() => {
  const FORCES = ["P", "V2", "V3", "T", "M2", "M3"], FULL = 32767;
  const UNIT = { P: 1e3, V2: 1e3, V3: 1e3, T: 1e6, M2: 1e6, M3: 1e6 };

  // d: { cases, combos, items, llr, F, Fs, x }. Forces of item k under one row of F, in N and N-mm.
  function row(d, k, r, c) {
    const [start, n] = d.items[k].at, all = d.x.length, s = d.Fs[6 * k + c] / FULL, out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = d.F[6 * (r * all + start + i) + c] * s;
    return out;
  }

  // Largest and smallest value at each station under {case: factor}: a stepped case by its extremes, a
  // spectrum both ways, the reducible live load with the factor of the member's design.
  function combine(d, k, c, factors) {
    const n = d.items[k].at[1], hi = new Float64Array(n), lo = new Float64Array(n);
    for (const name in factors) {
      const one = d.cases[d.caseOf[name]];
      let f = factors[name];
      if (one.live) f *= d.llr[d.items[k].name] ?? 1;
      const a = row(d, k, one.rows[0], c), b = one.kind === "steps" ? row(d, k, one.rows[1], c) : a;
      for (let i = 0; i < n; i++) {
        if (one.kind === "spectrum") { const v = Math.abs(f * a[i]); hi[i] += v; lo[i] -= v; }
        else { hi[i] += Math.max(f * a[i], f * b[i]); lo[i] += Math.min(f * a[i], f * b[i]); }
      }
    }
    return { hi, lo };
  }

  // Extremes over combinations, and which one gives each (index in d.combos).
  function envelope(d, k, c, combos) {
    const n = d.items[k].at[1], hi = new Float64Array(n).fill(-Infinity), lo = new Float64Array(n).fill(Infinity);
    const up = new Int32Array(n), down = new Int32Array(n);
    for (const q of combos) {
      const v = combine(d, k, c, d.combos[q].f);
      for (let i = 0; i < n; i++) {
        if (v.hi[i] > hi[i]) { hi[i] = v.hi[i]; up[i] = q; }
        if (v.lo[i] < lo[i]) { lo[i] = v.lo[i]; down[i] = q; }
      }
    }
    if (!combos.length) { hi.fill(0); lo.fill(0); }
    return { hi, lo, up, down };
  }

  // load: {kind: "case" | "combo" | "env", at: index}. Null for a mode shape: it has no forces.
  function forces(d, k, force, load) {
    const c = FORCES.indexOf(force);
    if (load.kind === "env") return envelope(d, k, c, d.strength);
    if (load.kind === "combo") return combine(d, k, c, d.combos[load.at].f);
    if (load.kind === "case") {                        // a load case is shown as analysed, without the reduction
      const one = d.cases[load.at], a = row(d, k, one.rows[0], c);
      if (one.kind === "steps") return { hi: a, lo: row(d, k, one.rows[1], c) };
      return one.kind === "spectrum" ? { hi: a.map(Math.abs), lo: a.map(v => -Math.abs(v)) } : { hi: a, lo: a };
    }
    return null;
  }

  // Shapes of a load as [[row of D, factor]], or a sentence that says why it has none.
  function shape(d, load) {
    if (load.kind === "mode") return [[load.at, 1]];
    if (load.kind === "env") return "An envelope has no deflected shape. Choose a load case or a combination.";
    const f = load.kind === "case" ? { [d.cases[load.at].name]: 1 } : d.combos[load.at].f, out = [];
    for (const name in f) {
      const r = d.shapes.findIndex(s => s.kind === "case" && s.name === name);
      if (r < 0) return "A response spectrum gives largest values without signs, so it has no deflected shape. Choose a static case or a mode.";
      out.push([r, f[name]]);
    }
    return out;
  }

  // The value between stations.
  function at(xs, ys, x) {
    let i = 0;
    while (i < xs.length - 2 && xs[i + 1] < x) i++;
    const w = xs[i + 1] - xs[i];
    return w > 0 ? ys[i] + (ys[i + 1] - ys[i]) * Math.min(1, Math.max(0, (x - xs[i]) / w)) : ys[i];
  }

  // Marks of the file and of this browser: for each member the later one counts. status "" is a mark taken away.
  function merge(...lists) {
    const out = {};
    for (const m of lists.flat()) if (!out[m.member] || (m.date || "") >= (out[m.member].date || "")) out[m.member] = m;
    return out;
  }

  // A mark made on another section or ratio is no longer about what is shown.
  function changed(mark, section, ratio) {
    const out = [];
    if (mark.section && mark.section !== section) out.push(`section was ${mark.section}`);
    if (mark.ratio != null && ratio != null && Math.abs(mark.ratio - ratio) > 0.005) out.push(`ratio was ${mark.ratio.toFixed(2)}`);
    return out.join(", ");
  }

  return { FORCES, UNIT, row, combine, envelope, forces, shape, at, merge, changed };
})();
if (typeof module !== "undefined") module.exports = Calc;
