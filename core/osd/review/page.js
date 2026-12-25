(async () => {
  const $ = id => document.getElementById(id);
  const fail = text => { $("wait").hidden = false; $("wait").textContent = text; };
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const rich = s => esc(s).replace(/_\{([^{}]*)\}/g, "<sub>$1</sub>").replace(/\^\{([^{}]*)\}/g, "<sup>$1</sup>");
  const num = (v, n = 1) => v == null || !isFinite(v) ? "-" : (+v.toFixed(n) || 0).toLocaleString("en-US", { minimumFractionDigits: n, maximumFractionDigits: n });
  const few = v => typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: Math.abs(v) >= 100 ? 1 : 4 }) : v;

  // ---- data ----
  async function open(id) {
    const tag = $("b-" + id), raw = atob(tag.textContent), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    tag.remove();
    return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate")));
  }
  if (typeof DecompressionStream === "undefined") return fail("This browser is too old for the page. Use a current Edge, Chrome, Firefox or Safari.");
  const TYPES = { f4: Float32Array, u4: Uint32Array, i2: Int16Array };
  const load = async id => { const T = TYPES[$("b-" + id).dataset.type]; return new T(await (await open(id)).arrayBuffer()); };
  let d;
  try {
    d = await (await open("json")).json();
    for (const id of ["F", "Fs", "x", "D", "gp", "gt", "ge", "gn"]) d[id] = await load(id);
  } catch (e) { return fail("The data of this page cannot be read: " + e.message); }
  const items = d.items, N = items.length;
  const byName = new Map(items.map((t, k) => [t.name, k]).reverse());          // a name used twice: the member before the slab
  d.caseOf = Object.fromEntries(d.cases.map((c, k) => [c.name, k]));
  d.strength = d.combos.map((c, k) => c.strength ? k : -1).filter(k => k >= 0);
  const design = k => items[k].kind === "slab" ? null : d.design[items[k].name];
  const inFrame = items.map((t, k) => k).filter(k => ["beam", "column", "brace"].includes(items[k].kind));
  const inWall = items.map((t, k) => k).filter(k => items[k].kind === "wall");
  const shapeRow = new Int32Array(N).fill(-1);
  [...inFrame, ...inWall].forEach((k, n) => { shapeRow[k] = n; });
  const m3 = p => [(p[0] - d.centre[0]) / 1e3, (p[1] - d.centre[1]) / 1e3, (p[2] - d.centre[2]) / 1e3];
  const slabFails = k => (d.slabs[items[k].name] || []).some(p => p.Result !== "PASS");

  // ---- state ----
  const KIND = { column: "#257de0", beam: "#f47230", brace: "#3d3d3d", wall: "#00b894", slab: "#b9b9b9" };
  const KINDS = { column: "Columns", beam: "Beams", brace: "Braces", wall: "Walls", slab: "Slabs" };
  const BANDS = [[0.5, "#b6d5f8", "up to 0.50"], [0.7, "#6aabf1", "0.50 to 0.70"], [0.9, "#2370cd", "0.70 to 0.90"], [1, "#0e3d7e", "0.90 to 1.00"], [Infinity, "#dc3c3d", "over 1.00, or fails"]];
  const NONE = "#d9d9d9", POS = "#257de0", NEG = "#ec4647";
  const RAMP = { column: ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"], beam: ["#fcd9c4", "#f47230", "#b1430c", "#5a2003"], brace: ["#cfcfcf", "#919191", "#575757", "#242424"], wall: ["#bdeee4", "#00b894", "#007a62", "#003e32"], slab: ["#e2e2e2", "#8a8a8a"] };
  const MARKS = { checked: ["Checked", "#2370cd"], revise: ["For revision", "#dc3c3d"], question: ["Question", "#f47230"] };
  const FORCE = { M3: "Moment M3", V2: "Shear V2", P: "Axial P", M2: "Moment M2", V3: "Shear V3", T: "Torsion T" };
  const S = { view: "3d", where: "", show: "members", load: { kind: "env", at: 0 }, colour: Object.keys(d.design).length ? "ratio" : "type", labels: "none", scale: 0,
    stories: new Set(d.stories.map(s => s[0])), kinds: new Set(["column", "beam", "brace", "wall", "slab"]), sel: -1, tab: "Forces", sheet: "Summary", alone: false, play: false, table: "", sort: null, filter: "", chart: "Inelastic" };

  // ---- marks: kept in this browser, saved to a file for the job ----
  const KEY = "osd-review:" + d.title + ":" + location.pathname;
  let marks = {}, unsaved = false;
  try { marks = Calc.merge(d.marks, JSON.parse(localStorage.getItem(KEY) || "[]")); } catch { marks = Calc.merge(d.marks); }
  unsaved = JSON.stringify(live(marks)) !== JSON.stringify(live(Calc.merge(d.marks)));
  function live(all) { return Object.values(all).filter(m => m.status).sort((a, b) => a.member < b.member ? -1 : 1); }
  const ratioOf = k => { const q = design(k); return q ? q.use ? q.use[0] : Math.max(...q.checks.map(c => c[1] ?? 0)) : null; };
  const now = () => { const t = new Date(); return new Date(t - t.getTimezoneOffset() * 6e4).toISOString().slice(0, 19); };
  function setMark(k, status, note) {
    marks[items[k].name] = { member: items[k].name, status, note, date: now(), section: items[k].sec, ratio: ratioOf(k) };
    unsaved = true;
    try { localStorage.setItem(KEY, JSON.stringify(Object.values(marks))); } catch { /* private window: the Save button still works */ }
    paint(); drawTabs(); if (S.sheet === "Marks") drawSheet();
  }
  async function saveMarks() {
    const text = JSON.stringify({ job: d.title, model: d.made, saved: now(), marks: live(marks) }, null, 1) + "\n";
    try {
      if (window.showSaveFilePicker) {
        const f = await (await showSaveFilePicker({ suggestedName: "review_marks.json", types: [{ accept: { "application/json": [".json"] } }] })).createWritable();
        await f.write(text); await f.close();
      } else {
        const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([text], { type: "application/json" })); a.download = "review_marks.json"; a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
      }
      unsaved = false; drawTabs(); drawSheet();
    } catch (e) { if (e.name !== "AbortError") alert("The marks were not saved: " + e.message); }
  }
  addEventListener("beforeunload", e => { if (unsaved) e.preventDefault(); });

  // ---- what is visible, and its colour ----
  const lines = [];                                                         // the lines an elevation can be cut on
  for (const [axis, name] of [["x", "Grid "], ["y", "Grid "]]) for (const g in d.grids[axis] || {}) lines.push([axis === "x" ? 0 : 1, d.grids[axis][g], name + g]);
  if (!lines.length) for (const c of [0, 1]) for (const v of [...new Set(items.filter(t => t.kind === "column").map(t => Math.round(t.i[c] / 100) * 100))].sort((a, b) => a - b)) lines.push([c, v, `${"XY"[c]} = ${num(v / 1e3, 1)} m`]);
  const onLine = (t, l) => t.kind !== "slab" && (t.path || [t.i, t.j]).every(p => Math.abs(p[l[0]] - l[1]) < 600);
  const at = (t, x) => {                                                    // the point at a distance along a member, and its local axes there
    if (!t.path) return [t.i.map((v, c) => v + x * t.R[0][c]), t.R];
    let n = 0; while (n < t.ps.length - 2 && t.ps[n + 1] < x) n++;
    const s = (x - t.ps[n]) / (t.ps[n + 1] - t.ps[n]), between = (a, b) => a.map((v, c) => v + s * (b[c] - v));
    return [between(t.path[n], t.path[n + 1]), t.pR[n].map((a, r) => between(a, t.pR[n + 1][r]))];
  };
  const middle = t => m3(t.path ? at(t, t.L / 2)[0] : t.i.map((v, c) => (v + t.j[c]) / 2));
  const near = new Set();
  function neighbours(k) {
    near.clear(); near.add(k);
    const t = items[k], close = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 400;
    const beside = (p, q) => { if (q.path) return q.path.some(r => close(p, r)); const L = q.L || 1, u = [0, 1, 2].map(c => (q.j[c] - q.i[c]) / L), s = Math.max(0, Math.min(L, [0, 1, 2].reduce((a, c) => a + (p[c] - q.i[c]) * u[c], 0))); return close(p, [0, 1, 2].map(c => q.i[c] + s * u[c])); };
    items.forEach((q, n) => { if (q.kind !== "slab" && (beside(t.i, q) || beside(t.j, q) || beside(q.i, t) || beside(q.j, t))) near.add(n); });
  }
  function visible(k) {
    const t = items[k];
    if (!S.kinds.has(t.kind) || (S.alone && S.sel >= 0 && !near.has(k))) return false;
    if (S.view === "plan") return t.story === S.where;
    return S.stories.has(t.story) && (S.view !== "elev" || onLine(t, lines[S.where]));
  }
  const rgb = h => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)];
  const mix = (ramp, s) => { const x = Math.max(0, Math.min(1, s)) * (ramp.length - 1), i = Math.min(ramp.length - 2, Math.floor(x)), a = rgb(ramp[i]), b = rgb(ramp[i + 1]); return a.map((v, c) => Math.round(v + (b[c] - v) * (x - i))); };
  const hex = c => "#" + c.map(v => v.toString(16).padStart(2, "0")).join("");
  const band = (v, failed) => failed ? BANDS[4][1] : v == null ? NONE : BANDS.find(b => v <= b[0] + 1e-9)[1];
  const sizes = {};
  for (const kind in KINDS) {
    const found = [...new Map(items.filter(t => t.kind === kind).map(t => [t.sec, t.kind === "wall" || t.kind === "slab" ? parseFloat(t.sec) : t.w * t.d])).entries()].sort((a, b) => a[1] - b[1]);
    sizes[kind] = new Map(found.map(([s], n) => [s, hex(mix(RAMP[kind], found.length > 1 ? n / (found.length - 1) : 0.4))]));
  }
  const CHECKS = [...new Set(Object.values(d.design).flatMap(q => q.checks.map(c => c[0])))];
  const COLOURS = { ...(Object.keys(d.design).length ? { ratio: "Governing ratio", ...Object.fromEntries(CHECKS.map(c => ["c:" + c, c + " ratio"])) } : {}), type: "Type of member", size: "Size", marks: "Review marks" };
  function valueOf(k) {
    const q = design(k); if (!q) return null;
    return S.colour.startsWith("c:") ? (q.checks.find(c => c[0] === S.colour.slice(2)) || [])[1] ?? null : ratioOf(k);
  }
  function colourOf(k) {
    const t = items[k];
    if (S.colour === "type") return KIND[t.kind];
    if (S.colour === "size") return sizes[t.kind].get(t.sec);
    if (S.colour === "marks") { const m = marks[t.name]; return m && m.status && t.kind !== "slab" ? MARKS[m.status][1] : NONE; }
    if (t.kind === "slab") return slabFails(k) ? BANDS[4][1] : NONE;
    const q = design(k); return band(valueOf(k), S.colour === "ratio" && q && !q.ok);
  }
  function legend() {
    const line = (c, t) => `<div><i style="background:${c}"></i><span>${esc(t)}</span></div>`;
    let out = "";
    if (S.show !== "members") {
      out = S.show === "shape" ? line("#9dc8f7", "small movement") + line("#0e3d7e", "large movement") : line(POS, "positive") + line(NEG, "negative");
    } else if (S.colour === "type") out = Object.keys(KINDS).filter(q => sizes[q].size).map(q => line(KIND[q], KINDS[q])).join("");
    else if (S.colour === "marks") out = Object.values(MARKS).map(m => line(m[1], m[0])).join("") + line(NONE, "not marked");
    else if (S.colour === "size") out = Object.keys(KINDS).filter(q => sizes[q].size).map(q => `<b>${KINDS[q]}</b>` + [...sizes[q]].map(([s, c]) => line(c, s)).join("")).join("");
    else out = BANDS.map(b => line(b[1], S.colour === "ratio" || b[0] < 2 ? b[2] : "over 1.00")).join("") + line(NONE, "no ratio");
    $("legend").innerHTML = out; $("colour").disabled = S.show !== "members";
  }

  // ---- 3D ----
  const gl = $("gl").getContext("webgl2", { antialias: true, alpha: false }), over = $("over").getContext("2d");
  const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform mat4 uM; uniform sampler2D uT;
vec4 item(uint k) { return texelFetch(uT, ivec2(int(k & 1023u), int(k >> 10)), 0); }
`;
  const ZERO = [0, 0, 0], point = i => [d.gp[3 * i], d.gp[3 * i + 1], d.gp[3 * i + 2]];
  let G = null;
  const radius = Math.max(3, Math.hypot(...[0, 1, 2].map(c => { let hi = 0; for (let i = c; i < d.gp.length; i += 3) hi = Math.max(hi, Math.abs(d.gp[i])); return hi; })));
  if (gl) G = setup(); else { $("wait").hidden = true; $("caption").innerHTML = "<b>No 3D here</b><p>This browser has WebGL 2 switched off. The tables and the member panel still work.</p>"; }

  function program(vs, fs) {
    const p = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const s = gl.createShader(type); gl.shaderSource(s, HEAD + text); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      gl.attachShader(p, s);
    }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}; for (const n of ["uM", "uT", "uPass", "uSize", "uS", "uFade", "uAll"]) u[n] = gl.getUniformLocation(p, n);
    return { p, u };
  }
  function setup() {
    const total = d.gp.length / 3, owner = new Uint32Array(total), first = [];
    let p = 0, t = 0, e = 0;
    for (let k = 0; k < N; k++) { first.push([p, t, e]); owner.fill(k, p, p += d.gn[3 * k]); t += d.gn[3 * k + 1]; e += d.gn[3 * k + 2]; }
    const g = { first, triangles: d.gt.length };
    const buffer = (type, data) => { const b = gl.createBuffer(); gl.bindBuffer(type, b); gl.bufferData(type, data, gl.STATIC_DRAW); return b; };
    g.solid = program(`in vec3 aP; in uint aK; uniform int uPass; out vec4 vC; out vec3 vP; flat out uint vK;
void main() { vec4 c = item(aK); vK = aK; vP = aP; vC = c; bool full = c.a > 0.99, some = c.a > 0.0;
  bool on = uPass == 0 ? full : uPass == 1 ? some && !full : some; gl_Position = on ? uM * vec4(aP, 1.0) : vec4(2.0, 2.0, 2.0, 1.0); }`,
      `in vec4 vC; in vec3 vP; flat in uint vK; uniform int uPass; out vec4 o;
void main() { if (uPass >= 2) { uint k = vK + 1u; o = vec4(float(k & 255u), float((k >> 8) & 255u), float((k >> 16) & 255u), 255.0) / 255.0; return; }
  vec3 n = normalize(cross(dFdx(vP), dFdy(vP))); float l = 0.74 + 0.26 * abs(dot(n, normalize(vec3(0.35, -0.5, 0.8)))); o = vec4(vC.rgb * l, vC.a); }`);
    g.vao = gl.createVertexArray(); gl.bindVertexArray(g.vao);
    buffer(gl.ARRAY_BUFFER, d.gp); let a = gl.getAttribLocation(g.solid.p, "aP"); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, 3, gl.FLOAT, false, 0, 0);
    buffer(gl.ARRAY_BUFFER, owner); a = gl.getAttribLocation(g.solid.p, "aK"); gl.enableVertexAttribArray(a); gl.vertexAttribIPointer(a, 1, gl.UNSIGNED_INT, 0, 0);
    buffer(gl.ELEMENT_ARRAY_BUFFER, d.gt);
    // thick lines: one instance is a segment with its movement, 11 numbers: a, b, da, db packed as below
    g.line = program(`in vec3 aA, aB, aDa, aDb; in vec4 aC; in uint aK; in float aW; uniform vec2 uSize; uniform float uS, uFade, uAll; out vec4 vC;
void main() { float s = item(aK).a; bool on = s > 0.0; vC = aC; vC.a *= s < 0.99 ? uFade * uAll : uAll;
  vec4 p = uM * vec4(aA + uS * aDa, 1.0), q = uM * vec4(aB + uS * aDb, 1.0);
  float n = 0.02; if (p.w < n && q.w < n) on = false; if (p.w < n) p = mix(p, q, (n - p.w) / (q.w - p.w)); if (q.w < n) q = mix(q, p, (n - q.w) / (p.w - q.w));
  vec2 v = (q.xy / q.w - p.xy / p.w) * uSize; float L = length(v); v = L > 1e-4 ? v / L : vec2(1.0, 0.0);
  int i = gl_VertexID; bool far = i == 1 || i == 3 || i == 4; float side = (i == 0 || i == 1 || i == 3) ? 1.0 : -1.0;
  vec4 c = far ? q : p; c.xy += (vec2(-v.y, v.x) * side + v * (far ? 0.5 : -0.5)) * aW / uSize * c.w; c.z -= 0.0004 * c.w;
  gl_Position = on ? c : vec4(2.0, 2.0, 2.0, 1.0); }`, `in vec4 vC; out vec4 o; void main() { o = vC; }`);
    g.flat = program(`in vec3 aP; in vec4 aC; in uint aK; out vec4 vC;
void main() { vC = aC; gl_Position = item(aK).a > 0.0 ? uM * vec4(aP, 1.0) : vec4(2.0, 2.0, 2.0, 1.0); }`, `in vec4 vC; out vec4 o; void main() { o = vC; }`);
    g.result = lineSet(g); g.pick = lineSet(g); g.edges = lineSet(g); g.fills = { vao: gl.createVertexArray(), buf: gl.createBuffer(), n: 0 };
    gl.bindVertexArray(g.fills.vao); gl.bindBuffer(gl.ARRAY_BUFFER, g.fills.buf);
    for (const [name, size, type, norm, at] of [["aP", 3, gl.FLOAT, false, 0], ["aC", 4, gl.UNSIGNED_BYTE, true, 12]]) { a = gl.getAttribLocation(g.flat.p, name); gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, size, type, norm, 20, at); }
    a = gl.getAttribLocation(g.flat.p, "aK"); gl.enableVertexAttribArray(a); gl.vertexAttribIPointer(a, 1, gl.UNSIGNED_INT, 20, 16);
    g.rows = Math.ceil(N / 1024) || 1; g.state = new Uint8Array(4096 * g.rows); g.tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, g.tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    g.PICK = 9; g.fbo = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, g.fbo);
    for (const [at, format] of [[gl.COLOR_ATTACHMENT0, gl.RGBA8], [gl.DEPTH_ATTACHMENT, gl.DEPTH_COMPONENT16]]) { const r = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, r); gl.renderbufferStorage(gl.RENDERBUFFER, format, g.PICK, g.PICK); gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, r); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    // the outlines are thick lines too: plain GL lines after triangles came out as black areas on an AMD driver
    fillLines(g.edges, Array.from({ length: d.ge.length / 2 }, (_, i) => [point(d.ge[2 * i]), point(d.ge[2 * i + 1]), ZERO, ZERO, [25, 25, 25, 105], owner[d.ge[2 * i]], 1]));
    return g;
  }
  function lineSet(g) {
    const s = { vao: gl.createVertexArray(), buf: gl.createBuffer(), n: 0 };
    gl.bindVertexArray(s.vao); gl.bindBuffer(gl.ARRAY_BUFFER, s.buf);
    const put = (name, set) => { const a = gl.getAttribLocation(g.line.p, name); gl.enableVertexAttribArray(a); set(a); gl.vertexAttribDivisor(a, 1); };
    ["aA", "aB", "aDa", "aDb"].forEach((n, i) => put(n, a => gl.vertexAttribPointer(a, 3, gl.FLOAT, false, 60, 12 * i)));
    put("aC", a => gl.vertexAttribPointer(a, 4, gl.UNSIGNED_BYTE, true, 60, 48)); put("aK", a => gl.vertexAttribIPointer(a, 1, gl.UNSIGNED_INT, 60, 52)); put("aW", a => gl.vertexAttribPointer(a, 1, gl.FLOAT, false, 60, 56));
    return s;
  }
  function fillLines(set, list) {                                          // [a, b, da, db, [r, g, b, a], item, width]
    const buf = new ArrayBuffer(60 * list.length), f = new Float32Array(buf), u = new Uint32Array(buf), b = new Uint8Array(buf);
    list.forEach((l, n) => { const o = 15 * n; for (let c = 0; c < 3; c++) { f[o + c] = l[0][c]; f[o + 3 + c] = l[1][c]; f[o + 6 + c] = l[2][c]; f[o + 9 + c] = l[3][c]; } for (let c = 0; c < 4; c++) b[4 * (o + 12) + c] = l[4][c]; u[o + 13] = l[5]; f[o + 14] = l[6]; });
    gl.bindBuffer(gl.ARRAY_BUFFER, set.buf); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.DYNAMIC_DRAW); set.n = list.length;
  }

  // camera: where it looks, from where, and how much of it fits
  const C = { target: [0, 0, 0], yaw: -2.1, pitch: 0.42, size: 2 * radius };
  const FOV = 0.55, cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  let M = null, basis = null, W = 1, H = 1, px = 1;
  function frame() {
    if (S.view === "plan") return { r: [1, 0, 0], u: [0, 1, 0], b: [0, 0, 1] };
    if (S.view === "elev") return lines[S.where][0] === 0 ? { r: [0, 1, 0], u: [0, 0, 1], b: [1, 0, 0] } : { r: [1, 0, 0], u: [0, 0, 1], b: [0, -1, 0] };
    const cp = Math.cos(C.pitch), b = [cp * Math.cos(C.yaw), cp * Math.sin(C.yaw), Math.sin(C.pitch)], r = [-Math.sin(C.yaw), Math.cos(C.yaw), 0];
    return { r, u: cross(b, r), b };
  }
  function matrix() {
    const { r, u, b } = basis = frame(), aspect = W / H, flat = S.view !== "3d", far = flat ? 4 * radius : C.size / 2 / Math.tan(FOV / 2);
    const eye = C.target.map((v, c) => v + far * b[c]), t = [-dot(r, eye), -dot(u, eye), -dot(b, eye)];
    if (flat) {
      const sy = 2 / C.size, sx = sy / aspect, sz = -1 / (4 * radius);
      return new Float32Array([sx * r[0], sy * u[0], sz * b[0], 0, sx * r[1], sy * u[1], sz * b[1], 0, sx * r[2], sy * u[2], sz * b[2], 0, sx * t[0], sy * t[1], sz * t[2] - 1, 1]);
    }
    const n = Math.max(0.05, far / 60), f = far + 3 * radius, sy = 1 / Math.tan(FOV / 2), sx = sy / aspect, A = (f + n) / (n - f), B = 2 * f * n / (n - f);
    return new Float32Array([sx * r[0], sy * u[0], A * b[0], -b[0], sx * r[1], sy * u[1], A * b[1], -b[1], sx * r[2], sy * u[2], A * b[2], -b[2], sx * t[0], sy * t[1], A * t[2] + B, -t[2]]);
  }
  function project(p) {
    const w = M[3] * p[0] + M[7] * p[1] + M[11] * p[2] + M[15]; if (w <= 0) return null;
    return [(1 + (M[0] * p[0] + M[4] * p[1] + M[8] * p[2] + M[12]) / w) * W / 2, (1 - (M[1] * p[0] + M[5] * p[1] + M[9] * p[2] + M[13]) / w) * H / 2];
  }
  // grid lines run past the building by this much, to their bubbles
  const gridOf = axis => Object.values(d.grids[axis] || {}), off = Math.max(2500, 0.05 * radius * 1e3);
  function margins() {                                                     // corners that must be in the picture besides the members
    const xs = gridOf("x"), ys = gridOf("y"), z = S.view === "plan" ? d.stories.find(s => s[0] === S.where)[1] : d.base, m = 1.4 * off;
    if (S.view === "elev") { const l = lines[S.where], cut = l[0] === 0 ? ys : xs; if (!cut.length) return []; const v = Math.min(...cut) - m, h = d.base - m; return [l[0] === 0 ? [l[1], v, h] : [v, l[1], h]]; }
    return xs.length && ys.length ? [[Math.min(...xs) - m, Math.min(...ys) - m, z]] : [];
  }
  function fit(only) {
    const { r, u } = basis = frame(), lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    let left = Infinity, right = -Infinity, low = Infinity, top = -Infinity;
    for (let k = 0, p = 0; k < N; k++) {
      const n = d.gn[3 * k], use = only != null ? k === only : visible(k);
      for (let i = p; use && i < p + n; i++) { const q = [d.gp[3 * i], d.gp[3 * i + 1], d.gp[3 * i + 2]]; for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], q[c]); hi[c] = Math.max(hi[c], q[c]); } const a = dot(q, r), b = dot(q, u); left = Math.min(left, a); right = Math.max(right, a); low = Math.min(low, b); top = Math.max(top, b); }
      p += n;
    }
    if (left === Infinity) return;
    if (only == null) for (const q of margins().map(m3)) { const a = dot(q, r), b = dot(q, u); left = Math.min(left, a); right = Math.max(right, a); low = Math.min(low, b); if (S.view !== "3d") top += 0.12 * (top - low); }
    C.target = lo.map((v, c) => (v + hi[c]) / 2);
    const s = (left + right) / 2 - dot(C.target, r), v = (low + top) / 2 - dot(C.target, u);
    C.target = C.target.map((q, c) => q + s * r[c] + v * u[c]);
    C.size = Math.max(only != null ? 6 : 2, (top - low) * (S.view === "3d" ? 1.25 : 1.06), (right - left) * (S.view === "3d" ? 1.2 : 1.02) * H / Math.max(150, W - (S.view === "elev" ? 110 : 40)));
    if (S.view === "3d" && only == null) for (let turn = 0; turn < 12; turn++) {      // the near end of a long building looks larger: step back, and move to the middle of what is seen
      M = matrix(); const box = [1e9, -1e9, 1e9, -1e9], see = q => { const p = project(q); if (p) { box[0] = Math.min(box[0], p[0]); box[1] = Math.max(box[1], p[0]); box[2] = Math.min(box[2], p[1]); box[3] = Math.max(box[3], p[1]); } };
      for (let k = 0, p = 0; k < N; p += d.gn[3 * k++]) if (visible(k)) for (let i = p; i < p + d.gn[3 * k]; i += 3) see(point(i));
      margins().map(m3).forEach(see);
      const s = C.size / H, a = ((box[0] + box[1]) / 2 - W / 2) * s, b = (H / 2 - (box[2] + box[3]) / 2) * s;
      C.target = C.target.map((q, c) => q + a * r[c] + b * u[c]); C.size *= Math.max((box[1] - box[0]) / (0.9 * W), (box[3] - box[2]) / (0.88 * H));
    }
    draw();
  }

  // ---- the result drawn on the members ----
  let made = { labels: [], top: 0, unit: "", scale: 1, note: "" };
  const along = (t, x) => m3(at(t, x)[0]);
  function result() {
    made = { labels: [], top: 0, unit: "", scale: 1, note: "" };
    const list = [], tris = [];
    if (S.show === "shape") {
      const rows = Calc.shape(d, S.load);
      if (typeof rows === "string") { made.note = rows; made.none = true; }
      else {
        const each = 27, per = inFrame.length + inWall.length, all = new Float32Array(per * each);
        for (const [r, f] of rows) { const s = f * d.shapes[r].scale / 32767; for (let i = 0; i < all.length; i++) all[i] += s * d.D[r * per * each + i]; }
        const size = i => Math.hypot(all[i], all[i + 1], all[i + 2]);
        let top = 0; for (let i = 0; i < all.length; i += 3) top = Math.max(top, size(i));
        const want = 0.05 * 2 * radius * 1e3 / (top || 1), ten = 10 ** Math.floor(Math.log10(want));
        made.scale = [5, 2, 1].find(s => s * ten <= want + 1e-12) * ten; made.top = top; made.mode = S.load.kind === "mode";
        const move = i => [all[i] / 1e3, all[i + 1] / 1e3, all[i + 2] / 1e3], tint = v => [...mix(["#9dc8f7", "#338ced", "#0e3d7e"], v / (top || 1)), 255];
        for (const k of inFrame) {
          const t = items[k], at = shapeRow[k] * each; let big = 0, where = 0;
          for (let s = 0; s < 8; s++) { const i = at + 3 * s; list.push([along(t, s * t.L / 8), along(t, (s + 1) * t.L / 8), move(i), move(i + 3), tint((size(i) + size(i + 3)) / 2), k, 3]); }
          for (let s = 0; s < 9; s++) if (size(at + 3 * s) > big) { big = size(at + 3 * s); where = s; }
          made.labels.push([k, big, along(t, where * t.L / 8), move(at + 3 * where)]);
        }
        for (const k of inWall) {
          const t = items[k], at = shapeRow[k] * each, p = [t.i, [t.j[0], t.j[1], t.i[2]], [t.i[0], t.i[1], t.j[2]], t.j].map(m3);
          for (const [a, b] of [[0, 1], [1, 3], [3, 2], [2, 0]]) list.push([p[a], p[b], move(at + 3 * a), move(at + 3 * b), tint((size(at + 3 * a) + size(at + 3 * b)) / 2), k, 2.5]);
        }
      }
    } else if (S.show !== "members") {
      const unit = Calc.UNIT[S.show], got = [];
      if (S.load.kind === "mode") { made.note = "A mode shape has no forces. Choose a load case or a combination."; made.none = true; }
      else for (const k of inFrame) { const v = Calc.forces(d, k, S.show, S.load); got.push([k, v]); if (visible(k)) for (let i = 0; i < v.hi.length; i++) made.top = Math.max(made.top, Math.abs(v.hi[i]), Math.abs(v.lo[i])); }
      const spans = inFrame.map(k => items[k].L).sort((a, b) => a - b), full = 0.3 * (spans[spans.length >> 1] || 1) / 1e3 / (made.top || 1) * 10 ** (S.scale / 2);
      made.unit = "PV".includes(S.show[0]) ? "kN" : "kN-m";
      const flat = S.view === "plan", turn = (t, R) => { const u = R[0], w = t.path ? [t.j[0] - t.i[0], t.j[1] - t.i[1]] : u, s = Math.abs(w[0]) > Math.abs(w[1]) ? Math.sign(w[0]) : Math.sign(w[1]); return [-s * u[1], s * u[0], 0]; };
      if (flat && !made.note) made.note = `Largest ${num(made.top / unit, 1)} ${made.unit}, laid flat beside each beam` + (S.show === "M3" ? ", positive below or to the right." : ".");
      for (const [k, v] of got) {
        const t = items[k], [start, n] = t.at;
        if (flat && t.kind === "column") continue;                          // in plan a column is a point
        const sideOf = R => flat ? turn(t, R).map(q => S.show === "M3" ? -q : q) : S.show === "M3" ? R[1].map(q => -q) : S.show === "M2" ? R[2].map(q => -q) : S.show === "V3" ? R[2] : R[1], straight = sideOf(t.R);
        let big = 0, where = null;
        for (const y of v.hi === v.lo ? [v.hi] : [v.hi, v.lo]) {
          const base = [], tip = [];
          for (let i = 0; i < n; i++) { const side = t.path ? sideOf(at(t, d.x[start + i])[1]) : straight; base.push(along(t, d.x[start + i])); tip.push(base[i].map((q, c) => q + full * y[i] * side[c])); if (Math.abs(y[i]) > Math.abs(big)) { big = y[i]; where = tip[i]; } }
          for (let i = 0; i < n - 1; i++) {
            const a = y[i], b = y[i + 1], put = (p, positive) => { for (const q of p) tris.push([q, positive, k]); };
            if (a * b < 0) { const z = base[i].map((q, c) => q + (base[i + 1][c] - q) * a / (a - b)); put([base[i], z, tip[i]], a > 0); put([z, base[i + 1], tip[i + 1]], b > 0); }
            else if (a || b) put([base[i], base[i + 1], tip[i], base[i + 1], tip[i + 1], tip[i]], a + b > 0);
            list.push([tip[i], tip[i + 1], ZERO, ZERO, [...rgb(a + b > 0 ? "#1757ac" : "#a82022"), 255], k, 1.4]);
          }
          for (let i = 0; i < n - 1; i += t.path ? 1 : n) list.push([base[i], base[t.path ? i + 1 : n - 1], ZERO, ZERO, [90, 90, 90, 255], k, 1.2]);
        }
        if (where) made.labels.push([k, big / unit, where, ZERO]);
      }
      made.top /= unit;
    }
    if (!G) return;
    fillLines(G.result, list);
    const buf = new ArrayBuffer(20 * tris.length), f = new Float32Array(buf), u = new Uint32Array(buf), b = new Uint8Array(buf), up = [...rgb(POS), 105], down = [...rgb(NEG), 105];
    tris.forEach(([p, positive, k], n) => { f.set(p, 5 * n); b.set(positive ? up : down, 20 * n + 12); u[5 * n + 4] = k; });
    gl.bindBuffer(gl.ARRAY_BUFFER, G.fills.buf); gl.bufferData(gl.ARRAY_BUFFER, buf, gl.DYNAMIC_DRAW); G.fills.n = tris.length;
  }
  function paint() {                                                       // the colour and state of every item
    legend(); if (!G) return;
    const ghost = S.show !== "members" && !made.none;
    for (let k = 0; k < N; k++) {
      const on = visible(k), c = rgb(ghost ? "#8a8a8a" : colourOf(k)), a = !on ? 0 : ghost ? (items[k].kind === "slab" ? 10 : 45) : items[k].kind === "slab" ? (S.view === "plan" ? 90 : 60) : 255;
      G.state.set([...c, a], 4 * k);
    }
    gl.bindTexture(gl.TEXTURE_2D, G.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, 1024, G.rows, 0, gl.RGBA, gl.UNSIGNED_BYTE, G.state);
    const list = [];
    if (S.sel >= 0) {
      const e = G.first[S.sel][2], n = d.gn[3 * S.sel + 2];
      for (let i = e; i < e + n; i++) list.push([point(d.ge[2 * i]), point(d.ge[2 * i + 1]), ZERO, ZERO, [244, 114, 48, 255], S.sel, 2.2]);
    }
    fillLines(G.pick, list); draw();
  }

  let waiting = false, phase = 0;
  function draw() { if (!waiting) { waiting = true; requestAnimationFrame(render); } }
  function use(q, m) { gl.useProgram(q.p); gl.uniformMatrix4fv(q.u.uM, false, m); gl.uniform1i(q.u.uT, 0); gl.bindTexture(gl.TEXTURE_2D, G.tex); }
  function render(time) {
    waiting = false;
    const stage = $("stage"); W = stage.clientWidth; H = stage.clientHeight; px = devicePixelRatio || 1;
    for (const c of [$("gl"), $("over")]) if (c.width !== Math.round(W * px) || c.height !== Math.round(H * px)) { c.width = Math.round(W * px); c.height = Math.round(H * px); }
    M = matrix(); if (!G) return overlay(0);
    phase = S.play ? time / 1e3 : 0;
    const move = S.show === "shape" ? made.scale * 10 ** (S.scale / 2) * (S.play ? Math.sin(phase * 3) : 1) : 0;
    gl.viewport(0, 0, $("gl").width, $("gl").height); gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1); gl.disable(gl.BLEND);
    const solid = pass => { use(G.solid, M); gl.bindVertexArray(G.vao); gl.uniform1i(G.solid.u.uPass, pass); gl.drawElements(gl.TRIANGLES, G.triangles, gl.UNSIGNED_INT, 0); };
    const strokes = (set, s, fade, all = 1) => { if (!set.n || all <= 0) return; use(G.line, M); gl.uniform2f(G.line.u.uSize, W / 2, H / 2); gl.uniform1f(G.line.u.uS, s); gl.uniform1f(G.line.u.uFade, fade); gl.uniform1f(G.line.u.uAll, all); gl.bindVertexArray(set.vao); gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, set.n); };
    solid(0);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.depthMask(false); solid(1); strokes(G.edges, 0, 0.45, Math.min(1, (H / C.size - 5) / 25));          // far off, outlines would hide the colours
    if (G.fills.n) { use(G.flat, M); gl.bindVertexArray(G.fills.vao); gl.drawArrays(gl.TRIANGLES, 0, G.fills.n); }
    gl.depthMask(true); strokes(G.result, move, 1); gl.disable(gl.DEPTH_TEST); strokes(G.pick, 0, 1);
    overlay(move); if (S.play && S.show === "shape") draw();
  }
  function overlay(move) {
    const c = over, taken = new Set(); c.setTransform(px, 0, 0, px, 0, 0); c.clearRect(0, 0, W, H); c.textBaseline = "middle"; c.lineJoin = "round";
    const text = (s, x, y, colour = "#191919", bold = false) => { c.font = (bold ? "600 " : "") + '11.5px "Segoe UI", system-ui, sans-serif'; c.textAlign = "center"; c.lineWidth = 3; c.strokeStyle = "#ffffffd9"; c.strokeText(s, x, y); c.fillStyle = colour; c.fillText(s, x, y); };
    const free = (s, x, y) => { const w = s.length * 3.4, cells = []; for (let a = Math.floor((x - w) / 12); a <= (x + w) / 12; a++) for (let b = Math.floor((y - 7) / 12); b <= (y + 7) / 12; b++) cells.push(a + "," + b); if (cells.some(q => taken.has(q))) return false; cells.forEach(q => taken.add(q)); return true; };
    // grid lines with their bubbles, and the levels
    const gx = Object.entries(d.grids.x || {}), gy = Object.entries(d.grids.y || {}), xs = gx.map(g => g[1]), ys = gy.map(g => g[1]), levels = [["Base", d.base], ...d.stories];
    const bubble = (name, a, b) => { const p = project(a), q = project(b); if (!p || !q) return; c.strokeStyle = "#bdbdbd"; c.lineWidth = 1; c.setLineDash([9, 3, 2, 3]); c.beginPath(); c.moveTo(...p); c.lineTo(...q); c.stroke(); c.setLineDash([]);
      if (!free(name, ...p)) return; c.beginPath(); c.arc(p[0], p[1], Math.max(10, name.length * 3.4 + 4), 0, 7); c.fillStyle = "#fff"; c.fill(); c.strokeStyle = "#8a8a8a"; c.stroke(); c.fillStyle = "#191919"; c.font = '11.5px "Segoe UI", system-ui, sans-serif'; c.textAlign = "center"; c.fillText(name, ...p); };
    const z = S.view === "plan" ? (d.stories.find(s => s[0] === S.where) || [0, 0])[1] : d.base;
    if (S.view === "elev") {
      const l = lines[S.where], cut = l[0] === 0 ? gy : gx, top = d.stories.at(-1)[1], at = (v, h) => m3(l[0] === 0 ? [l[1], v, h] : [v, l[1], h]);
      for (const [n, v] of cut) bubble(n, at(v, d.base - off), at(v, top));
      const right = Math.max(...(cut.length ? cut.map(g => g[1]) : [0])), left = Math.min(...(cut.length ? cut.map(g => g[1]) : [0]));
      for (const [n, h] of levels) { const p = project(at(left - off, h)), q = project(at(right, h)); if (p && q && free(n, ...p)) { c.strokeStyle = "#dedede"; c.lineWidth = 1; c.beginPath(); c.moveTo(p[0] + 24, p[1]); c.lineTo(...q); c.stroke(); text(`${n}  ${num(h / 1e3, 2)}`, Math.max(38, p[0]), p[1], "#5d5d5d"); } }
    } else if (gx.length && gy.length) {
      for (const [n, v] of gx) bubble(n, m3([v, Math.min(...ys) - off, z]), m3([v, Math.max(...ys), z]));
      for (const [n, v] of gy) bubble(n, m3([Math.min(...xs) - off, v, z]), m3([Math.max(...xs), v, z]));
      if (S.view === "3d") for (const [n, h] of levels) { const p = project(m3([Math.max(...xs) + off, Math.min(...ys) - off, h])); if (p && free(n, ...p)) text(n, ...p, "#5d5d5d"); }
    }
    for (const [x, y, h] of S.view === "plan" || S.alone || H / C.size < 10 || (S.view === "3d" && C.size < 0.6 * radius) ? [] : d.supports) { if (S.view === "elev" && Math.abs([x, y][lines[S.where][0]] - lines[S.where][1]) > 600) continue; const p = project(m3([x, y, h])); if (p) { c.fillStyle = "#5d5d5d"; c.beginPath(); c.moveTo(p[0], p[1]); c.lineTo(p[0] - 4, p[1] + 7); c.lineTo(p[0] + 4, p[1] + 7); c.fill(); } }
    if (S.labels !== "none") {
      const put = [];
      if (S.labels === "value") for (const [k, v, p, m] of made.labels) { if (visible(k)) put.push([Math.abs(v), S.show === "shape" ? num(v, 1) : num(v, 0), p.map((q, i) => q + move * m[i])]); }
      else for (let k = 0; k < N; k++) if (visible(k) && !(k === S.sel && S.labels === "name") && (items[k].kind !== "slab" || S.view === "plan")) {
        const t = items[k], r = valueOf(k), s = S.labels === "name" ? t.name : S.labels === "size" ? t.size : r == null ? "" : num(r, 2);
        if (s) put.push([k === S.sel ? 1e9 : r ?? 0, s, middle(t)]);
      }
      put.sort((a, b) => b[0] - a[0]);
      for (const [, s, at] of put) { const p = project(at); if (p && p[0] > 0 && p[0] < W && p[1] > 0 && p[1] < H && free(s, ...p)) text(s, ...p); }
    }
    if (S.sel >= 0 && visible(S.sel)) { const t = items[S.sel], p = project(middle(t)); if (p) text(t.name, p[0], p[1] - 14, "#b1430c", true); }
  }
  function pick(x, y) {
    if (!G || !M) return -1;
    const n = G.PICK, sx = W / n, sy = H / n, cx = 1 - 2 * x / W, cy = 2 * y / H - 1, P = new Float32Array(M);      // the window around the pointer fills the small picture
    for (let c = 0; c < 4; c++) { P[4 * c] = sx * (M[4 * c] + cx * M[4 * c + 3]); P[4 * c + 1] = sy * (M[4 * c + 1] + cy * M[4 * c + 3]); }
    gl.bindFramebuffer(gl.FRAMEBUFFER, G.fbo); gl.viewport(0, 0, n, n); gl.disable(gl.BLEND); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); gl.clearColor(0, 0, 0, 0);
    use(G.solid, P); gl.bindVertexArray(G.vao); gl.uniform1i(G.solid.u.uPass, 2);
    const slabs = items.findIndex(t => t.kind === "slab"), split = slabs < 0 ? G.triangles : 3 * G.first[slabs][1], got = new Uint8Array(4 * n * n);
    let best = -1;
    for (const [from, count] of [[0, split], [4 * split, G.triangles - split]]) {                                      // a slab only where there is no member
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); if (count) gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, from);
      gl.readPixels(0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, got); let near = 1e9;
      for (let i = 0; i < n * n; i++) { const id = got[4 * i] + 256 * got[4 * i + 1] + 65536 * got[4 * i + 2], far = Math.hypot(i % n - (n - 1) / 2, Math.floor(i / n) - (n - 1) / 2); if (id && far < near) { near = far; best = id - 1; } }
      if (best >= 0) break;
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); return best;
  }

  // ---- mouse and touch ----
  const held = new Map(); let moved = 0, spread = 0;
  const shift = (dx, dy) => { const s = C.size / H; C.target = C.target.map((v, c) => v - dx * s * basis.r[c] + dy * s * basis.u[c]); };
  function zoom(f, x, y) { const s = C.size / H, a = (x - W / 2) * s, b = (H / 2 - y) * s, g = Math.min(20 * radius, Math.max(0.5, C.size * f)) / C.size; C.size *= g; C.target = C.target.map((v, c) => v + (1 - g) * (a * basis.r[c] + b * basis.u[c])); draw(); }
  const canvas = $("gl"), spot = e => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  canvas.addEventListener("contextmenu", e => e.preventDefault());
  canvas.addEventListener("pointerdown", e => { canvas.setPointerCapture(e.pointerId); held.set(e.pointerId, spot(e)); moved = 0; spread = 0; $("tip").hidden = true; });
  canvas.addEventListener("pointermove", e => {
    const p = spot(e), was = held.get(e.pointerId);
    if (!was) return hover(p);
    const dx = p[0] - was[0], dy = p[1] - was[1]; moved += Math.abs(dx) + Math.abs(dy); held.set(e.pointerId, p);
    if (held.size === 2) { const [a, b] = [...held.values()], s = Math.hypot(a[0] - b[0], a[1] - b[1]); shift(dx / 2, dy / 2); if (spread) zoom(spread / s, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); spread = s; return draw(); }
    if (S.view !== "3d" || e.buttons & 6 || e.shiftKey) shift(dx, dy);
    else { C.yaw -= dx * 0.007; C.pitch = Math.max(-1.5, Math.min(1.55, C.pitch + dy * 0.007)); }
    draw();
  });
  const release = e => { if (held.delete(e.pointerId) && e.type === "pointerup" && e.button === 0 && moved < 5) choose(pick(...spot(e)), false); };
  canvas.addEventListener("pointerup", release); canvas.addEventListener("pointercancel", release); canvas.addEventListener("pointerleave", () => { $("tip").hidden = true; });
  canvas.addEventListener("dblclick", () => { if (S.sel >= 0) fit(S.sel); });
  canvas.addEventListener("wheel", e => { e.preventDefault(); zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY)) * 0.0035), ...spot(e)); }, { passive: false });
  let hovering = false;
  function hover(p) {
    if (hovering) return; hovering = true;
    requestAnimationFrame(() => {
      hovering = false; const k = pick(...p), tip = $("tip"); tip.hidden = k < 0; canvas.style.cursor = k < 0 ? "default" : "pointer"; if (k < 0) return;
      const t = items[k], r = ratioOf(k), l = made.labels.find(q => q[0] === k), q = design(k);
      tip.innerHTML = `<b>${esc(t.name)}</b> ${esc(t.sec)}` + (r != null ? `<br>ratio ${num(r, 2)}${q.use && q.use[1] ? ", " + esc(q.use[1]) : ""}` : "") + (l && S.show !== "members" ? `<br>largest ${num(l[1], 1)} ${S.show === "shape" ? made.mode ? "" : "mm" : made.unit}` : "");
      tip.style.left = Math.min(p[0] + 14, W - tip.offsetWidth - 6) + "px"; tip.style.top = Math.min(p[1] + 14, H - tip.offsetHeight - 6) + "px";
    });
  }

  // ---- choosing ----
  function choose(k, go = true) {
    S.sel = k; $("alone").disabled = k < 0; if (k < 0) S.alone = false; else neighbours(k); $("alone").setAttribute("aria-pressed", S.alone);
    if (k >= 0 && go && !visible(k)) { const t = items[k]; S.kinds.add(t.kind); S.stories.add(t.story); if (S.view === "plan") S.where = t.story; else if (S.view === "elev") { const l = lines.findIndex(q => onLine(t, q)); if (l >= 0) S.where = l; else S.view = "3d"; } controls(); }
    try { history.replaceState(null, "", k >= 0 ? "#" + encodeURIComponent(items[k].name) : location.pathname + location.search); } catch { /* some browsers refuse it on a local file */ }
    paint(); if (go && k >= 0) fit(k); drawPanel(); caption();
    document.querySelectorAll("#sheet tr[data-k]").forEach(r => r.classList.toggle("on", +r.dataset.k === k));
  }
  function caption() {
    const story = S.view === "plan" ? `Plan of ${S.where}` : S.view === "elev" ? `Elevation on ${lines[S.where][2]}` : "", name = loadName();
    let head = "", more = "";
    if (S.show === "shape") {
      const m = S.load.kind === "mode" && d.shapes[S.load.at], step = S.load.kind === "case" && d.shapes.find(s => s.name === name);
      head = m ? `${m.name}, T = ${m.T.toFixed(3)} s` : "Deflected shape, " + name;
      more = made.note || (m ? `Mass taking part: X ${m.mass[0]} %, Y ${m.mass[1]} %, torsion ${m.mass[2]} %` : `Largest movement ${num(made.top, 1)} mm, drawn ${num(made.scale * 10 ** (S.scale / 2), 0)} times larger${step && step.step ? `. Step ${step.step} of the case` : ""}`);
    } else if (S.show !== "members") { head = `${FORCE[S.show]}, ${name}`; more = made.note || `Largest ${num(made.top, 1)} ${made.unit}. ` + (S.show[0] === "M" ? "Moments are on the tension side." : S.show === "P" ? "Negative is compression." : ""); }
    $("caption").innerHTML = (story ? `<b>${esc(story)}</b>` : "") + (head ? `<p>${story ? "" : "<b>"}${esc(head)}${story ? "" : "</b>"}</p>` : "") + (more ? `<p>${esc(more)}</p>` : "");
  }
  const loadName = () => S.load.kind === "env" ? "envelope of the strength combinations" : S.load.kind === "mode" ? d.shapes[S.load.at].name : S.load.kind === "case" ? d.cases[S.load.at].name : d.combos[S.load.at].name;

  // ---- controls ----
  const options = (list, value) => list.map(([v, t]) => `<option value="${esc(v)}"${String(v) === String(value) ? " selected" : ""}>${esc(t)}</option>`).join("");
  function controls() {
    document.querySelectorAll("#views button").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === S.view));
    $("where-box").hidden = S.view === "3d"; $("where-name").textContent = S.view === "plan" ? "Floor" : "On";
    $("where").innerHTML = S.view === "plan" ? options([...d.stories].reverse().filter(s => items.some(t => t.story === s[0])).map(s => [s[0], s[0]]), S.where) : S.view === "elev" ? options(lines.map((l, n) => [n, l[2]]), S.where) : "";
    $("show").innerHTML = options([["members", "Members"], ["shape", "Deflected shape"], ...Object.entries(FORCE)], S.show);
    const group = (name, list) => list.length ? `<optgroup label="${name}">${options(list, S.load.kind + ":" + S.load.at)}</optgroup>` : "";
    $("load").innerHTML = group("Envelope", [["env:0", "Strength combinations"]]) + group("Load cases", d.cases.map((c, n) => ["case:" + n, c.name])) + group("Mode shapes", d.shapes.flatMap((s, n) => s.kind === "mode" ? [["mode:" + n, `${s.name}, ${s.T.toFixed(3)} s`]] : [])) +
      group("Strength combinations", d.strength.map(n => ["combo:" + n, d.combos[n].name])) + group("Other combinations", d.combos.flatMap((c, n) => c.strength ? [] : [["combo:" + n, c.name]]));
    $("scale-box").hidden = S.show === "members"; $("play").hidden = S.show !== "shape"; $("play").setAttribute("aria-pressed", S.play);
    $("colour").innerHTML = options(Object.entries(COLOURS), S.colour);
    $("labels").innerHTML = options([["none", "None"], ["name", "Names"], ["size", "Sizes"], ["ratio", "Ratios"], ...(S.show === "members" ? [] : [["value", "Largest values"]])], S.labels);
    const box = (id, on, name, n) => `<label><input type="checkbox" value="${esc(id)}"${on ? " checked" : ""}> ${esc(name)} <span class="note" style="margin:0">${n}</span></label>`, count = f => items.filter(f).length;
    $("kinds").innerHTML = Object.keys(KINDS).filter(q => sizes[q].size).map(q => box(q, S.kinds.has(q), KINDS[q], count(t => t.kind === q))).join("");
    $("stories").innerHTML = [...d.stories].reverse().filter(s => items.some(t => t.story === s[0])).map(s => box(s[0], S.stories.has(s[0]), s[0], count(t => t.story === s[0]))).join("");
    $("stories").inert = S.view === "plan"; $("stories").style.opacity = S.view === "plan" ? 0.45 : 1;
  }
  function all() { controls(); result(); paint(); caption(); }
  document.querySelectorAll("#views button").forEach(b => b.onclick = () => {
    if (b.dataset.view === "elev" && !lines.length) return; S.view = b.dataset.view;
    const t = items[S.sel]; if (S.view === "plan") S.where = t ? t.story : d.stories.findLast(s => items.some(q => q.story === s[0]))[0]; else if (S.view === "elev") S.where = Math.max(0, t ? lines.findIndex(l => onLine(t, l)) : 0);
    $("help").textContent = S.view === "3d" ? "Drag to turn, right drag to move, wheel to zoom" : "Drag to move, wheel to zoom"; all(); fit();
  });
  $("where").onchange = e => { S.where = S.view === "elev" ? +e.target.value : e.target.value; all(); fit(); };
  $("show").onchange = e => { S.show = e.target.value; if (S.show === "members") { S.play = false; if (S.labels === "value") S.labels = "none"; } if (S.show === "shape" && typeof Calc.shape(d, S.load) === "string") S.load = { kind: "case", at: 0 }; if (S.show in FORCE && S.load.kind === "mode") S.load = { kind: "env", at: 0 }; all(); drawPanel(); };
  $("load").onchange = e => { const [kind, at] = e.target.value.split(":"); setLoad(kind, +at); };
  function setLoad(kind, at) { S.load = { kind, at }; if (kind === "mode") S.show = "shape"; all(); drawPanel(); }
  $("scale").oninput = e => { S.scale = +e.target.value; if (S.show !== "shape") result(); draw(); caption(); };
  $("play").onclick = () => { S.play = !S.play; $("play").setAttribute("aria-pressed", S.play); draw(); };
  $("colour").onchange = e => { S.colour = e.target.value; paint(); }; $("labels").onchange = e => { S.labels = e.target.value; draw(); };
  $("kinds").onchange = e => { S.kinds[e.target.checked ? "add" : "delete"](e.target.value); if (S.show in FORCE) result(); paint(); caption(); };
  $("stories").onchange = e => { S.stories[e.target.checked ? "add" : "delete"](e.target.value); if (S.show in FORCE) result(); paint(); caption(); };
  $("all-stories").onclick = () => { d.stories.forEach(s => S.stories.add(s[0])); all(); }; $("no-stories").onclick = () => { S.stories.clear(); all(); };
  $("fit").onclick = () => fit(); $("alone").onclick = () => { S.alone = !S.alone; $("alone").setAttribute("aria-pressed", S.alone); all(); };
  $("names").innerHTML = [...byName.keys()].map(n => `<option value="${esc(n)}">`).join("");
  $("find").onchange = e => { const v = e.target.value.trim().toLowerCase(), n = [...byName.keys()].find(q => q.toLowerCase() === v) ?? [...byName.keys()].find(q => v && q.toLowerCase().includes(v)); if (n != null) { choose(byName.get(n)); e.target.value = ""; } };
  addEventListener("keydown", e => { if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return; if (e.key === "f" || e.key === "F") fit(); else if (e.key === "Escape") choose(-1); });
  new ResizeObserver(() => draw()).observe($("stage"));
  const grip = (id, set) => { const g = $(id); g.onpointerdown = e => { g.setPointerCapture(e.pointerId); g.onpointermove = set; }; g.onpointerup = () => { g.onpointermove = null; drawPanel(); }; };
  grip("grip-v", e => document.documentElement.style.setProperty("--panel", Math.max(280, Math.min(innerWidth - 420, innerWidth - e.clientX)) + "px"));
  grip("grip-h", e => document.documentElement.style.setProperty("--foot", Math.max(32, Math.min(innerHeight - 220, innerHeight - e.clientY)) + "px"));

  // ---- the member panel ----
  function table(t) {                                                      // few long rows are turned, so they fit the panel
    const turn = t.h.length > 5 && t.r.length < 5, bad = v => /^(FAIL|NG)/i.test(String(v)), cell = (v, tag = "td") => `<${tag}${tag === "td" && bad(v) ? ' class="bad"' : ""}>${rich(few(v))}</${tag}>`;
    const rows = turn ? t.h.slice(1).map((h, n) => `<tr><th>${rich(h)}</th>${t.r.map(r => cell(r[n + 1])).join("")}</tr>`) : t.r.map(r => `<tr>${r.map(v => cell(v)).join("")}</tr>`);
    const head = turn ? `<tr><th>${rich(t.h[0])}</th>${t.r.map(r => cell(r[0], "th")).join("")}</tr>` : `<tr>${t.h.map(h => `<th>${rich(h)}</th>`).join("")}</tr>`;
    return t.r.length ? `<h3>${rich(t.t)}</h3><div class="wide"><table>${head}${rows.join("")}</table></div>${t.n ? `<p class="note">${rich(t.n)}</p>` : ""}` : "";
  }
  const pairs = rows => `<table class="pairs">${rows.filter(r => r[1] !== "" && r[1] != null).map(r => `<tr><td>${esc(r[0])}</td><td>${r[2] ? r[1] : rich(r[1])}</td></tr>`).join("")}</table>`;
  function drawPanel() {
    const box = $("panel"), k = S.sel;
    if (k < 0) { box.innerHTML = `<h2>No member selected</h2><p>Click a member in the picture, a row in the tables below, or type its name in Find a member.</p>`; return; }
    const t = items[k], q = design(k), m = marks[t.name], own = t.kind !== "slab", panels = d.slabs[t.name] || [];
    const tabs = own ? ["Forces", "Checks", "Section", "Model"] : ["Checks", "Model"], tab = tabs.includes(S.tab) ? S.tab : tabs[0];
    const good = own ? q && q.ok : panels.length && !slabFails(k), known = own ? q : panels.length;
    const old = m && m.status && Calc.changed(m, t.sec, ratioOf(k));
    box.innerHTML = `<h2>${esc(t.name)} <span class="state ${known ? good ? "" : "bad" : "none"}">${known ? good ? "Passes" : "Fails" : "Not designed"}</span></h2>
      <p class="sub">${esc(q ? q.role : KINDS[t.kind].slice(0, -1))} on ${esc(t.story)}, ${esc(t.sec)}</p>${q && !q.ok ? `<p class="why">${rich(q.status)}</p>` : ""}
      ${own ? `<div class="mark"><div class="row">${Object.entries(MARKS).map(([s, [n]]) => `<button data-mark="${s}" aria-pressed="${!!m && m.status === s}">${n}</button>`).join("")}</div>
      <textarea id="note" rows="1" placeholder="Note for the designer" aria-label="Note">${esc(m ? m.note : "")}</textarea>${old ? `<p class="old">Changed since this mark: ${esc(old)}</p>` : ""}</div>` : ""}
      <div class="tabs" role="tablist">${tabs.map(n => `<button role="tab" data-tab="${n}" aria-selected="${n === tab}">${{ Forces: "Forces", Checks: "Design checks", Section: t.steel ? "Section" : "Rebar and section", Model: "Model data" }[n]}</button>`).join("")}</div><div id="body"></div>`;
    box.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => { S.tab = b.dataset.tab; drawPanel(); });
    box.querySelectorAll("[data-mark]").forEach(b => b.onclick = () => { const on = marks[t.name] && marks[t.name].status === b.dataset.mark; setMark(k, on ? "" : b.dataset.mark, $("note").value.trim()); drawPanel(); });
    if ($("note")) $("note").onchange = e => { const s = marks[t.name] && marks[t.name].status || (e.target.value.trim() ? "question" : ""); setMark(k, s, e.target.value.trim()); drawPanel(); };
    const body = $("body"), wide = Math.max(240, box.clientWidth - 30);
    if (tab === "Forces") drawForces(body, k, wide); else body.innerHTML = tab === "Checks" ? checks(k, wide) : tab === "Section" ? section(k, wide) : model(k);
  }

  function drawForces(box, k, wide) {
    const t = items[k], [start, n] = t.at;
    if (S.load.kind === "mode") { box.innerHTML = `<p>A mode shape has no forces. Choose a load case or a combination at the top.</p>`; return; }
    if (!n) { box.innerHTML = `<p>This wall has no forces: its pier was not cut in the analysis.</p>`; return; }
    const order = t.kind === "beam" && !t.truss ? ["M3", "V2", "T", "P", "M2", "V3"] : ["P", "M3", "V2", "M2", "V3", "T"], xs = [...d.x.subarray(start, start + n)];
    const got = order.map(f => [f, Calc.forces(d, k, f, S.load)]), env = S.load.kind === "env", main = t.truss || t.kind === "beam" ? 3 : 6, h = 84, pad = 6, L = t.L, X = x => pad + x / L * (wide - 2 * pad);
    const show = got.filter(([f, v], n) => n < main || Math.max(...v.hi.map(Math.abs), ...v.lo.map(Math.abs)) / Calc.UNIT[f] > 0.5);
    const unit = f => "PV".includes(f[0]) ? "kN" : "kN-m";
    let out = `<p class="note" style="margin:8px 0">${esc(loadName()[0].toUpperCase() + loadName().slice(1))}. ${t.kind === "beam" ? "Moments are on the tension side." : t.kind === "column" ? "From the bottom (left) to the top (right); grey is inside the joint." : t.kind === "brace" ? "From its start (left) to its end (right). Negative axial force is compression." : "Forces of the whole pier, bottom (left) to top (right)."}</p>`;
    show.forEach(([f, v], n) => {
      const u = Calc.UNIT[f], top = Math.max(1e-9, ...v.hi.map(Math.abs), ...v.lo.map(Math.abs)), hi = Math.max(0, ...v.hi), lo = Math.min(0, ...v.lo), flip = f === "M3" && t.kind === "beam", span = hi - lo || 1, Y = y => 20 + (flip ? y - lo : hi - y) / span * (h - 26);
      const area = (y, c) => `<path d="M${X(xs[0])},${Y(0)} ${xs.map((x, i) => `L${X(x)},${Y(y[i])}`).join(" ")} L${X(xs.at(-1))},${Y(0)}Z" fill="${c}22" stroke="${c}" stroke-width="1.6"/>`;
      const iu = v.hi.indexOf(Math.max(...v.hi)), id = v.lo.indexOf(Math.min(...v.lo)), same = v.hi === v.lo;
      out += `<div class="dia" data-n="${n}"><svg width="${wide}" height="${h}"><text x="${pad}" y="11" font-weight="600" style="font-weight:600">${FORCE[f]}, ${unit(f)}</text><text class="m" x="${wide - pad}" y="11" text-anchor="end">${top / u < 0.05 ? "zero" : `max ${num(v.hi[iu] / u)}, min ${num(v.lo[id] / u)}`}</text>
        ${[[0, xs[0]], [xs.at(-1), L]].map(([a, b]) => b - a > 1 ? `<rect x="${X(a)}" y="18" width="${X(b) - X(a)}" height="${h - 18}" fill="#ececec"/>` : "").join("")}${top / u < 0.05 ? "" : same ? area(v.hi, POS) : area(v.hi, POS) + area(v.lo, NEG)}<line x1="${pad}" x2="${wide - pad}" y1="${Y(0)}" y2="${Y(0)}" stroke="#191919"/><line class="at" y1="18" y2="${h}" stroke="#5d5d5d" stroke-dasharray="3 2" visibility="hidden"/></svg></div>`;
    });
    box.innerHTML = out + `<div id="read" class="wide"></div>` + (env && d.pattern && t.kind === "beam" ? `<p class="note">The design also places the live load in patterns, at ${d.pattern} of it. Its design moments, under Design checks, can be larger than these.</p>` : "") + (S.load.kind === "case" ? `<p class="note">A load case is shown as analysed, before live load reduction and torsion or redundancy factors in the combinations.</p>` : "");
    const read = x => {
      const name = q => `<td>${esc(d.combos[q].name)}</td>`;
      $("read").innerHTML = `<h3>${x == null ? "Largest values" : `At ${num(x / 1e3, 2)} m of ${num(L / 1e3, 2)} m`}</h3><table><tr><th>Force</th><th class="n">Value</th>${env ? "<th>Combination</th>" : ""}</tr>` + show.map(([f, v]) => {
        const u = Calc.UNIT[f], i = x == null ? null : xs.reduce((b, q, n) => Math.abs(q - x) < Math.abs(xs[b] - x) ? n : b, 0), a = x == null ? v.hi.indexOf(Math.max(...v.hi)) : i, b = x == null ? v.lo.indexOf(Math.min(...v.lo)) : i;
        const y = x == null ? v.hi[a] : Calc.at(xs, v.hi, x), z = x == null ? v.lo[b] : Calc.at(xs, v.lo, x), one = v.hi === v.lo && x != null, w = "";
        return `<tr><td>${f}${one ? "" : " max"}, ${unit(f)}</td><td class="n">${num(y / u)}</td>${env ? name(v.up[a]) : w}</tr>` + (one ? "" : `<tr><td>${f} min, ${unit(f)}</td><td class="n">${num(z / u)}</td>${env ? name(v.down[b]) : w}</tr>`);
      }).join("") + "</table>";
    };
    read(null);
    box.querySelectorAll(".dia").forEach(q => {
      q.onpointermove = e => { const x = Math.max(xs[0], Math.min(xs.at(-1), (e.clientX - q.getBoundingClientRect().left - pad) / (wide - 2 * pad) * L)); box.querySelectorAll(".at").forEach(l => { l.setAttribute("x1", X(x)); l.setAttribute("x2", X(x)); l.setAttribute("visibility", "visible"); }); read(x); };
      q.onpointerleave = () => { box.querySelectorAll(".at").forEach(l => l.setAttribute("visibility", "hidden")); read(null); };
    });
  }

  function pmChart(title, outline, points, size, xlabel) {
    const xs = [...outline.map(p => p[1]), ...points.map(p => p[1])], ys = [...outline.map(p => p[0]), ...points.map(p => p[0])], a = Math.min(0, ...xs), b = Math.max(1, ...xs), c = Math.min(0, ...ys), e = Math.max(1, ...ys), h = size * 1.1, X = v => 8 + (v - a) / (b - a) * (size - 16), Y = v => h - 22 - (v - c) / (e - c) * (h - 42);
    return `<svg width="${size}" height="${h}"><text x="8" y="11" style="font-weight:600">${esc(title)}</text><line x1="8" x2="${size - 8}" y1="${Y(0)}" y2="${Y(0)}" stroke="#b9b9b9"/><line x1="${X(0)}" x2="${X(0)}" y1="18" y2="${h - 20}" stroke="#b9b9b9"/>
      <path d="M${outline.map(p => `${X(p[1]).toFixed(1)},${Y(p[0]).toFixed(1)}`).join("L")}Z" fill="#257de012" stroke="#257de0" stroke-width="1.6"/>${points.map(p => `<circle cx="${X(p[1]).toFixed(1)}" cy="${Y(p[0]).toFixed(1)}" r="${p[3] ? 4.5 : 2.2}" fill="${p[3] ? "#dc3c3d" : "#5d5d5d"}"><title>${esc(p[2])}\nP ${num(p[0])} kN, M ${num(p[1])} kN-m</title></circle>`).join("")}
      <text class="m" x="${size - 8}" y="11" text-anchor="end">P to ${num(e, 0)} kN</text><text class="m" x="${size - 8}" y="${h - 6}" text-anchor="end">${xlabel}, ${num(a, 0)} to ${num(b, 0)} kN-m</text></svg>`;
  }
  function checks(k, wide) {
    const t = items[k], q = design(k);
    if (t.kind === "slab") { const p = d.slabs[t.name] || []; return p.length ? p.map((row, n) => `<h3>Panel ${n + 1} of ${p.length}, mark ${esc(row.Mark)}</h3>${pairs(Object.entries(row).filter(([h]) => !["Mark", "Area objects"].includes(h)).map(([h, v]) => [h, few(v)]))}`).join("") : "<p>This slab was not designed.</p>"; }
    if (!q) return "<p>This member was not designed.</p>";
    const line = (name, v) => v == null ? "" : `<span>${esc(name)}</span><div><i style="width:${Math.min(100, v / 1.25 * 100)}%;background:${band(v)}"></i><u style="left:80%"></u></div><b class="${v > 1.0005 ? "bad" : ""}">${num(v, 2)}</b>`;
    let out = `<h3>Demand over strength</h3><div class="use">${q.checks.map(c => line(c[0], c[1])).join("")}</div>`;
    if (q.scwb != null) out += `<p class="note">Strong column: the least column to beam strength ratio is ${num(q.scwb, 2)}, at least 1.20 is needed (NSCP 418.7.3.2; ACI 18.7.3.2).</p>`;
    if (q.use && q.use[0] != null && t.kind === "beam") out += `<p class="note">The picture is coloured by the use of the section's limits: ${num(q.use[0], 2)}, ${esc(q.use[1])}.${t.steel ? "" : " The bars above are for the bars chosen."}</p>`;
    const half = Math.min(320, (wide - 14) / (wide > 400 ? 2 : 1));
    if (q.pm && q.pm.curve != null) {
      const worst = q.pm.points.reduce((a, b) => b[5] > a[5] ? b : a, q.pm.points[0]), pts = c => q.pm.points.map(p => [p[0], p[c], `${d.pmcombos[p[3]]}, ${p[4] === "I" ? "bottom" : "top"}, ratio ${p[5]}`, p === worst]);
      out += `<h3>P-M diagrams</h3><div class="two">${d.pm[q.pm.curve].map(([p, plus, minus], n) => pmChart(n ? "Bending My" : "Bending Mx", [...p.map((v, i) => [v, plus[i]]), ...p.map((v, i) => [v, minus[i]]).reverse()], pts(n + 1), half, n ? "φMny" : "φMnx")).join("")}</div>
        <p class="note">The line is the design strength with bending in that direction only. The red point is the worst combination in both directions together: ${esc(d.pmcombos[worst[3]])}, ${worst[4] === "I" ? "bottom" : "top"}, ratio ${num(worst[5], 2)}. Hold the pointer on a point for its combination.</p>`;
    }
    if (q.wallpm) out += `<h3>P-M diagrams</h3><div class="two">${q.wallpm.map(w => pmChart(`About the axis at ${w.axis}°`, w.curve, w.points.map(p => [p[0], p[1], p[2], false]), half, "φMn")).join("")}</div><p class="note">Hold the pointer on a point for its combination.</p>`;
    return out + q.tables.map(table).join("");
  }

  function section(k, wide) {
    const t = items[k], q = design(k), dim = (x1, y1, x2, y2, s, up) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#8a8a8a"/><text class="m" x="${(x1 + x2) / 2 + (up ? -4 : 0)}" y="${(y1 + y2) / 2 + (up ? 0 : 12)}" text-anchor="middle"${up ? ` transform="rotate(-90 ${(x1 + x2) / 2 - 4} ${(y1 + y2) / 2})"` : ""}>${s}</text>`;
    if (!q) return "<p>This member was not designed, so it has no bars yet.</p>";
    if (q.steel) {
      const open = t.outline.length > 4, over = k => { const v = t.outline.map(p => p[k]); return [Math.min(...v), Math.max(...v)]; };
      const [l, r] = open ? over(1) : [-t.w / 2, t.w / 2], [lo, hi] = open ? over(0) : [-t.d / 2, t.d / 2], wide2 = r - l, deep = hi - lo;
      const s = Math.min(260, wide - 70) / Math.max(wide2, deep), W2 = wide2 * s, H2 = deep * s, x0 = 34, y0 = 8, X = x => x0 + (x - l) * s, Y = y => y0 + (hi - y) * s, look = 'fill="#dfe6ee" stroke="#191919" stroke-width="1.4"';
      const inner = (dx, dy) => t.round ? `<circle cx="${X(0)}" cy="${Y(0)}" r="${(t.d / 2 - dx) * s}" ${look}/>` : `<rect x="${X(-t.w / 2 + dx)}" y="${Y(t.d / 2 - dy)}" width="${W2 - 2 * dx * s}" height="${H2 - 2 * dy * s}" ${look}/>`;
      const drawn = open ? `<path d="M${t.outline.map(p => `${X(p[1]).toFixed(1)},${Y(p[0]).toFixed(1)}`).join("L")}Z" ${look}/>` : inner(0, 0) + inner(t.wall[0], t.wall[1]).replace("#dfe6ee", "#fff");
      return `<h3>Section, to scale</h3><svg width="${W2 + 60}" height="${H2 + 34}">${drawn}${dim(x0, y0 + H2 + 6, x0 + W2, y0 + H2 + 6, num(wide2, 1))}${dim(x0 - 8, y0, x0 - 8, y0 + H2, num(deep, 1), true)}</svg>
        ${pairs([["Shape", t.size], ["Steel", `${t.mat}, Fy ${num(t.steel[0], 0)} MPa, Fu ${num(t.steel[1], 0)} MPa`], ["Web or wall", `${num(t.wall[0], 1)} mm`], ["Flange", open ? `${num(t.wall[1], 1)} mm` : ""], ["Length", `${num(t.L / 1e3, 2)} m`]])}<p class="note">Without fillets. Connections are not designed: the table Steel end forces has the forces to design them for.</p>`;
    }
    if (q.beam) {
      const b = q.beam, each = Math.min(180, (wide - 20) / 3), s = Math.min((each - 30) / t.w, 190 / t.d), bw = t.w * s, bh = t.d * s, H = bh + 68;
      const one = (zone, name, stirrup) => {
        const [top, bottom] = b.bars[zone], c = (b.cc + b.ds / 2) * s, r = Math.max(1.6, b.dm / 2 * s), x0 = 22, y0 = 18, inset = (b.cc + b.ds + b.dm / 2) * s, dots = [];
        const row = (n, y) => { for (let i = 0; i < n; i++) dots.push(`<circle cx="${x0 + inset + (n > 1 ? i * (bw - 2 * inset) / (n - 1) : (bw - 2 * inset) / 2)}" cy="${y}" r="${r}"/>`); };
        top.forEach((n, l) => row(n, y0 + inset + l * (b.dm + 25) * s)); bottom.forEach((n, l) => row(n, y0 + bh - inset - l * (b.dm + 25) * s));
        for (let i = 1; i <= b.side; i++) for (const x of [x0 + inset, x0 + bw - inset]) dots.push(`<circle cx="${x}" cy="${y0 + inset + i * (bh - 2 * inset) / (b.side + 1)}" r="${Math.max(1.3, (b.dw || 12) / 2 * s)}"/>`);
        const legs = []; for (let i = 1; i < (b.legs || 2) - 1; i++) { const x = x0 + c + i * (bw - 2 * c) / (b.legs - 1); legs.push(`<line x1="${x}" x2="${x}" y1="${y0 + c}" y2="${y0 + bh - c}" stroke="#2370cd" stroke-width="1.4"/>`); }
        const say = n => n.filter(v => v).join(" + ") || "0";
        return `<svg width="${each}" height="${H}"><text x="${x0}" y="11" style="font-weight:600">${name}</text><rect x="${x0}" y="${y0}" width="${bw}" height="${bh}" fill="#f4f4f4" stroke="#191919" stroke-width="1.4"/><rect x="${x0 + c}" y="${y0 + c}" width="${bw - 2 * c}" height="${bh - 2 * c}" rx="3" fill="none" stroke="#2370cd" stroke-width="1.4"/>${legs.join("")}<g fill="#191919">${dots.join("")}</g>
          ${dim(x0, y0 + bh + 4, x0 + bw, y0 + bh + 4, num(t.w, 0))}${dim(x0 - 6, y0, x0 - 6, y0 + bh, num(t.d, 0), true)}<text x="${x0}" y="${y0 + bh + 30}">T ${say(top)}, B ${say(bottom)}</text><text x="${x0}" y="${y0 + bh + 43}">${b.legs} legs @ ${stirrup}</text></svg>`;
      };
      const X = x => 6 + x / t.L * (wide - 12), si = (b.sw[0] || 0) / 2, sj = (b.sw[1] || 0) / 2, z = 2 * t.d, end = t.L - sj, y = 26, h = 34, ticks = [];
      const run = (from, to, step) => { for (let x = from; x <= to + 1; x += step) ticks.push(`<line x1="${X(x)}" x2="${X(x)}" y1="${y + 4}" y2="${y + h - 4}" stroke="#2370cd"/>`); };
      if (b.s[0] && b.s[1]) { if (end - si > 2 * z) { run(si + 50, si + z, b.s[0]); run(si + z + b.s[1], end - z - b.s[1] / 2, b.s[1]); run(end - z, end - 50, b.s[0]); } else run(si + 50, end - 50, b.s[0]); }
      const line = (yy, zone, f) => { const n = b.bars[zone][f].reduce((a, v) => a + v, 0), at = { left: si + 100, mid: t.L / 2, right: end - 100 }[zone]; return `<text x="${X(at)}" y="${yy}" text-anchor="${{ left: "start", mid: "middle", right: "end" }[zone]}">${n} - ${b.dm} mm</text>`; };
      return `<h3>Sections, to scale</h3><div class="two" style="gap:6px">${one("left", "Left end", b.s[0])}${one("mid", "Middle", b.s[1])}${one("right", "Right end", b.s[0])}</div>
        <h3>Along the beam</h3><svg width="${wide}" height="96">${["left", "mid", "right"].map(q => line(18, q, 0) + line(y + h + 14, q, 1)).join("")}<rect x="${X(si)}" y="${y}" width="${X(end) - X(si)}" height="${h}" fill="#f4f4f4" stroke="#191919"/>${ticks.join("")}<line x1="${X(si)}" x2="${X(end)}" y1="${y + 6}" y2="${y + 6}" stroke="#191919" stroke-width="2"/><line x1="${X(si)}" x2="${X(end)}" y1="${y + h - 6}" y2="${y + h - 6}" stroke="#191919" stroke-width="2"/>
        <rect x="${X(0)}" y="${y - 6}" width="${X(si) - X(0)}" height="${h + 12}" fill="#d9d9d9"/><rect x="${X(end)}" y="${y - 6}" width="${X(t.L) - X(end)}" height="${h + 12}" fill="#d9d9d9"/><text class="m" x="${wide / 2}" y="92" text-anchor="middle">clear span ${num(b.ln / 1e3, 2)} m</text></svg>
        ${pairs([["Main bars", `${b.dm} mm, T top and B bottom, from the face inwards`], ["Stirrups", `${b.ds} mm, ${b.legs} legs, @ ${b.s[0]} within 2h of the supports, @ ${b.s[1]} between`], ["Side bars", b.side ? `${b.side} - ${b.dw} mm on each face` : ""], ["Clear cover", `${b.cc} mm`]])}<p class="note">Bars as the design chose them. Splices, cut-offs and hooks are on the drawings.</p>`;
    }
    if (q.column) {
      const c = q.column, w = t.round ? t.d : t.w, s = Math.min(260, wide - 60) / Math.max(w, t.d), W2 = w * s, H2 = t.d * s, x0 = 34, y0 = 8, in1 = (c.cc + c.ds / 2) * s, X = x => x0 + x * s, Y = y => y0 + H2 - y * s, r = Math.max(2, c.dm / 2 * s), ties = [];
      const total = c.bars.reduce((a, b) => a + b[2], 0), near = (list, v) => list.reduce((a, b) => Math.abs(b - v) < Math.abs(a - v) ? b : a, list[0]);
      if (!t.round) for (const [axis, legs, size] of [[0, c.legs[0], w], [1, c.legs[1], t.d]]) {
        const inner = [...new Set(c.bars.map(b => b[axis]))].filter(v => v > c.cc + 2 * c.ds + c.dm && v < size - c.cc - 2 * c.ds - c.dm).sort((a, b) => a - b), used = new Set();
        for (let i = 1; inner.length && i < (legs || 2) - 1; i++) used.add(near(inner, i * size / (legs - 1)));
        for (const v of used) ties.push(axis ? `<line x1="${x0 + in1}" x2="${x0 + W2 - in1}" y1="${Y(v)}" y2="${Y(v)}"/>` : `<line x1="${X(v)}" x2="${X(v)}" y1="${y0 + in1}" y2="${y0 + H2 - in1}"/>`);
      }
      return `<h3>Section, to scale</h3><svg width="${W2 + 60}" height="${H2 + 34}">${t.round ? `<circle cx="${x0 + W2 / 2}" cy="${y0 + H2 / 2}" r="${W2 / 2}" fill="#f4f4f4" stroke="#191919" stroke-width="1.4"/><circle cx="${x0 + W2 / 2}" cy="${y0 + H2 / 2}" r="${W2 / 2 - in1}" fill="none" stroke="#2370cd" stroke-width="1.6"/>` : `<rect x="${x0}" y="${y0}" width="${W2}" height="${H2}" fill="#f4f4f4" stroke="#191919" stroke-width="1.4"/><rect x="${x0 + in1}" y="${y0 + in1}" width="${W2 - 2 * in1}" height="${H2 - 2 * in1}" rx="4" fill="none" stroke="#2370cd" stroke-width="1.6"/>`}
        <g stroke="#2370cd" stroke-width="1.4">${ties.join("")}</g><g fill="#191919">${c.bars.map(b => Array.from({ length: b[2] }, (_, i) => `<circle cx="${X(b[0]) + i * r * 1.9}" cy="${Y(b[1])}" r="${r}"/>`).join("")).join("")}</g>${dim(x0, y0 + H2 + 6, x0 + W2, y0 + H2 + 6, num(w, 0))}${dim(x0 - 8, y0, x0 - 8, y0 + H2, num(t.d, 0), true)}</svg>
        ${pairs([["Vertical bars", `${total} - ${c.dm} mm`], ["Transverse bars", `${c.ds} mm ${c.type.toLowerCase()} @ ${c.s}`], ["Legs", t.round ? "" : `${c.legs[0]} across the width, ${c.legs[1]} across the depth`], ["Clear cover", `${c.cc} mm`], ["Length", `${num(t.L / 1e3, 2)} m`]])}<p class="note">Section with X to the right and Y up. The places of the inner ties are a sketch: their number is from the design. Lap splices are on the drawings.</p>`;
    }
    if (q.wall) {
      const g = q.wall, half = g.legs.flatMap(l => [[l[0], l[1], l[4]], [l[2], l[3], l[4]]]), xa = Math.min(...half.map(p => p[0] - p[2] / 2)), xb = Math.max(...half.map(p => p[0] + p[2] / 2)), ya = Math.min(...half.map(p => p[1] - p[2] / 2)), yb = Math.max(...half.map(p => p[1] + p[2] / 2)), s = Math.min((wide - 20) / (xb - xa), 320 / (yb - ya)), X = x => 10 + (x - xa) * s, Y = y => 10 + (yb - y) * s;
      const mine = q.role;
      return `<h3>${esc(mine)}, plan to scale</h3><svg width="${(xb - xa) * s + 20}" height="${(yb - ya) * s + 20}">${g.legs.map(l => `<line x1="${X(l[0])}" y1="${Y(l[1])}" x2="${X(l[2])}" y2="${Y(l[3])}" stroke="#d9d9d9" stroke-width="${l[4] * s}" stroke-linecap="butt"/>`).join("")}<g fill="#191919">${g.bars.map(b => `<circle cx="${X(b[0])}" cy="${Y(b[1])}" r="${Math.max(1.1, g.db / 2 * s)}"/>`).join("")}</g></svg><ul>${g.text.map(x => `<li>${esc(x)}</li>`).join("")}</ul><p class="note">The bars in the boundary elements are detailed on the drawings.</p>`;
    }
    return "";
  }

  function model(k) {
    const t = items[k], where = p => `${num(p[0] / 1e3, 3)}, ${num(p[1] / 1e3, 3)}, ${num(p[2] / 1e3, 3)} m`, mods = Object.entries(t.mods || {}).map(([a, v]) => `${a} ${v}`).join(", ");
    const NAMES = { J: "torsion", I22: "I22", I33: "I33" };
    const link = n => byName.has(n) ? `<button class="link" data-go="${byName.get(n)}">${esc(n)}</button>` : esc(n);
    let rows = t.kind === "slab" ? [["Thickness", t.sec], ["Concrete", `${t.mat}, f'c ${num(t.fc, 1)} MPa`], ["Area", `${num(t.area, 2)} m²`], ["Load goes", t.one_way ? "one way" : "two ways, by 45 degree lines"], ["Level", `${num(t.i[2] / 1e3, 2)} m`]]
      : [["Section", t.kind === "wall" ? `${t.size} mm` : t.steel ? t.size : `${t.sec}, ${t.size} mm`], [t.steel ? "Steel" : "Concrete", t.steel ? `${t.mat}, Fy ${num(t.steel[0], 0)} MPa, Fu ${num(t.steel[1], 0)} MPa, E ${num(t.E, 0)} MPa` : `${t.mat}, f'c ${num(t.fc, 1)} MPa, E ${num(t.E, 0)} MPa`], ["Bars", t.fy ? `fy ${num(t.fy, 0)} MPa, ties ${num(t.fys, 0)} MPa` : ""], ["Pier", t.pier || ""], ["Truss", t.truss || ""], ["From", where(t.i)], ["To", where(t.j)], ["Length", t.kind === "wall" ? "" : `${num(t.L / 1e3, 3)} m`], ["Curved", t.path ? `in ${t.curved}, ${t.path.length - 1} straight pieces${t.curved === "plan" ? "; designed for its full torsion" : ""}` : ""], ["Height", t.kind === "wall" ? `${num(t.L / 1e3, 3)} m` : ""],
        ["Stiffness used", mods ? mods + " of the gross section" : "gross section"], ["Released at the start", t.rel ? t.rel[0] || "nothing" : ""], ["Released at the end", t.rel ? t.rel[1] || "nothing" : ""], ["Rigid end zones", t.rz != null ? `${t.rz} of the joint` : ""], ["Turned", t.angle ? `${t.angle} degrees` : ""], ["Live load reduction", t.kind === "wall" ? "" : d.llr[t.name] ? `reducible live load times ${d.llr[t.name]} in the design` : "none"], ["Warning", t.loose ? "not joined to the members it crosses" : ""]];
    let out = `<h3>Model</h3>${pairs(rows)}`;
    if (t.loads) out += `<h3>Loads on the slab, without its own weight</h3><table><tr><th>Load</th><th>Kind</th><th class="n">kPa</th></tr>${t.loads.map(l => `<tr><td>${esc(l[0])}</td><td>${esc(l[1])}</td><td class="n">${num(l[2], 2)}</td></tr>`).join("")}</table>`;
    if (t.on && t.on.line.length) out += `<h3>Line loads on the member</h3><table><tr><th>Load</th><th>Direction</th><th class="n">kN/m</th><th class="n">From, m</th><th class="n">To, m</th></tr>${t.on.line.map(l => `<tr><td>${esc(l[0])}</td><td>${esc(l[1])}</td><td class="n">${l[2] === l[3] ? num(l[2], 2) : num(l[2], 2) + " to " + num(l[3], 2)}</td><td class="n">${num(l[4] / 1e3, 2)}</td><td class="n">${num(l[5] / 1e3, 2)}</td></tr>`).join("")}</table>`;
    if (t.on && t.on.slab.length) { const kinds = [...new Set(t.on.slab.flatMap(l => Object.keys(l[2])))]; out += `<h3>What it carries of the slabs</h3><div class="wide"><table><tr><th>Slab</th><th class="n">m²</th>${kinds.map(n => `<th class="n">${esc(n)}, kN</th>`).join("")}</tr>${t.on.slab.map(l => `<tr><td>${link(l[0])}</td><td class="n">${num(l[1], 2)}</td>${kinds.map(n => `<td class="n">${num(l[2][n] ?? 0, 1)}</td>`).join("")}</tr>`).join("")}</table></div><p class="note">The slab's own weight is carried in the same shares.</p>`; }
    return out;
  }
  $("panel").addEventListener("click", e => { const b = e.target.closest("[data-go]"); if (b) choose(+b.dataset.go); });

  // ---- the tables below ----
  const failing = items.map((t, k) => k).filter(k => items[k].kind === "slab" ? slabFails(k) : design(k) && !design(k).ok);
  function drawTabs() {
    const names = ["Summary", "Failing", "Drift", "Irregularity", "Modes", "Marks", "All tables"].filter(n => n !== "Irregularity" || d.sheets.Irregularity).filter(n => n !== "Drift" || d.chart.rows || d.sheets.Drift).filter(n => n !== "Modes" || d.sheets.Modes);
    $("tabs").innerHTML = names.map(n => `<button role="tab" data-s="${n}" aria-selected="${n === S.sheet}">${n}${n === "Failing" ? ` (${failing.length})` : n === "Marks" ? ` (${live(marks).length}${unsaved ? ", not saved" : ""})` : ""}</button>`).join("");
    $("tabs").querySelectorAll("button").forEach(b => b.onclick = () => { S.sheet = b.dataset.s; S.sort = null; S.filter = ""; drawTabs(); drawSheet(); });
  }
  let limit = 300;
  function big(t, key) {                                                   // a sortable table; a row that starts with a member's name selects it
    let rows = t.r.map((r, n) => [r, n]);
    if (S.filter) { const f = S.filter.toLowerCase(); rows = rows.filter(([r]) => r.some(v => String(v).toLowerCase().includes(f))); }
    if (S.sort && S.sort[0] === key) { const [, c, way] = S.sort; rows.sort(([a], [b]) => way * (typeof a[c] === "number" && typeof b[c] === "number" ? a[c] - b[c] : String(a[c]).localeCompare(String(b[c]), "en", { numeric: true }))); }
    const numeric = t.h.map((_, c) => t.r.some(r => typeof r[c] === "number") && t.r.every(r => typeof r[c] === "number" || r[c] === "")), goes = r => byName.get(String(r[0]));
    return `<table class="big" data-key="${esc(key)}"><tr>${t.h.map((h, c) => `<th data-c="${c}"${numeric[c] ? ' class="n"' : ""}>${rich(h)}${S.sort && S.sort[0] === key && S.sort[1] === c ? S.sort[2] > 0 ? " ▲" : " ▼" : ""}</th>`).join("")}</tr>${rows.slice(0, limit).map(([r, n]) => { const k = key === "Modes" ? null : goes(r); return `<tr${k != null ? ` class="go${k === S.sel ? " on" : ""}" data-k="${k}"` : key === "Modes" ? ` class="go" data-mode="${n + 1}"` : ""}>${r.map((v, c) => `<td class="${numeric[c] ? "n" : ""}${/^(FAIL|IRREGULAR|HOLD)/i.test(String(v)) || v === "No" && /pass/i.test(t.h[c]) ? " bad" : ""}">${rich(few(v))}</td>`).join("")}</tr>`; }).join("")}</table>${rows.length > limit ? `<p><button id="more">Show all ${rows.length} rows</button></p>` : ""}`;
  }
  const filterBox = () => `<input id="filter" placeholder="Filter the rows" aria-label="Filter the rows" value="${esc(S.filter)}">`;
  function profile(column, dir, wide) {
    const COLOUR = { "Static seismic": "#257de0", "Response spectrum": "#f47230", Wind: "#00b894" }, at = { Shear: 4, Drift: 5, Displacement: 6, Inelastic: 7 }[column], pct = column === "Drift" || column === "Inelastic" ? 100 : 1;
    const rows = d.chart.rows.filter(r => r[2] === dir && r[at] != null && (column !== "Drift" || r[3] === "Wind")), max = Math.max(1e-9, ...d.chart.rows.filter(r => column !== "Drift" || r[3] === "Wind").map(r => (r[at] || 0) * pct), ...(column === "Inelastic" ? Object.values(d.chart.limits).map(v => v * 100) : [])) * 1.08;
    const levels = [["Base", d.base], ...d.stories], h = Math.max(150, 17 * levels.length + 44), X = v => 52 + v / max * (wide - 62), Y = z => h - 24 - (z - levels[0][1]) / (levels.at(-1)[1] - levels[0][1]) * (h - 48), lim = column === "Inelastic" && d.chart.limits[dir];
    return `<svg width="${wide}" height="${h}"><text x="52" y="11" style="font-weight:600">Direction ${dir}</text>${levels.map(([n, z]) => `<line x1="52" x2="${wide - 8}" y1="${Y(z)}" y2="${Y(z)}" stroke="#e7e7e7"/><text class="m" x="46" y="${Y(z) + 4}" text-anchor="end">${esc(n)}</text>`).join("")}<line x1="52" x2="52" y1="${Y(levels.at(-1)[1])}" y2="${h - 24}" stroke="#8a8a8a"/>
      ${lim ? `<line x1="${X(lim * 100)}" x2="${X(lim * 100)}" y1="18" y2="${h - 24}" stroke="#191919" stroke-dasharray="4 3"/><text x="${X(lim * 100) - 4}" y="26" text-anchor="end">limit ${lim * 100} %</text>` : ""}
      ${Object.keys(COLOUR).map(l => { const p = rows.filter(r => r[3] === l).sort((a, b) => a[1] - b[1]); return p.length ? `<polyline fill="none" stroke="${COLOUR[l]}" stroke-width="2" points="${p.map(r => `${X(r[at] * pct)},${Y(r[1])}`).join(" ")}"/>${p.map(r => `<circle cx="${X(r[at] * pct)}" cy="${Y(r[1])}" r="3.5" fill="${COLOUR[l]}" stroke="#fff"><title>${esc(l)}, ${esc(r[0])}: ${few(+(r[at] * pct).toPrecision(4))}</title></circle>`).join("")}` : ""; }).join("")}<text class="m" x="52" y="${h - 8}">0</text><text class="m" x="${wide - 8}" y="${h - 8}" text-anchor="end">${few(+max.toPrecision(3))}</text></svg>`;
  }
  function drawSheet() {
    const box = $("sheet"), sheet = n => d.sheets[n]; let out = "";
    if (S.sheet === "Summary") {
      const group = kind => { const have = items.map((t, k) => k).filter(k => items[k].kind === kind && (kind === "slab" ? d.slabs[items[k].name] : design(k))), bad = have.filter(k => failing.includes(k)).length; return have.length ? `<div><b class="${bad ? "bad" : ""}">${bad ? `${bad} of ${have.length}` : have.length}</b><span>${KINDS[kind].toLowerCase()} ${bad ? "fail" : "pass"}</span></div>` : ""; };
      const m = d.shapes.filter(s => s.kind === "mode").slice(0, 3), held = live(marks);
      out = `<div class="tiles">${["beam", "column", "brace", "wall", "slab"].map(group).join("")}${m.length ? `<div><b>${m.map(s => s.T.toFixed(2)).join(" / ")}</b><span>first periods, s</span></div>` : ""}<div><b>${d.cases.length} / ${d.combos.length}</b><span>load cases / combinations</span></div>${held.length ? `<div><b>${held.filter(q => q.status === "checked").length} / ${held.filter(q => q.status !== "checked").length}</b><span>marked checked / open</span></div>` : ""}</div>` +
        (d.notes.length ? `<ul>${d.notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : "") + (sheet("Open items") ? `<h3 style="margin:4px 0">Open items</h3>${big(sheet("Open items"), "Open items")}` : Object.keys(d.design).length ? "<p>No open items.</p>" : "<p>This page has the analysis only: the members were not designed.</p>") + `<p class="note">Made ${esc(d.made)} with template ${esc(d.version)}.</p>`;
    } else if (S.sheet === "Failing") {
      const t = { h: ["Member", "Story", "Section", "Ratio", "Why"], r: failing.map(k => { const q = design(k), t = items[k]; return [t.name, t.story, t.sec, ratioOf(k) ?? "", q ? q.status : (d.slabs[t.name] || []).filter(p => p.Result !== "PASS").map(p => p.Flags).join("; ")]; }).sort((a, b) => (b[3] || 0) - (a[3] || 0)) };
      out = t.r.length ? `<div class="bar">${filterBox()}</div>` + big(t, "Failing") : Object.keys(d.design).length ? "<p>Every designed member passes.</p>" : "<p>The members were not designed.</p>";
    } else if (S.sheet === "Drift") {
      const wide = Math.min(430, (box.clientWidth - 60) / 2), kinds = [["Inelastic", "Seismic drift, % of the story height"], ["Drift", "Wind drift, % of the story height"], ["Displacement", "Displacement of the centre of mass, mm"], ["Shear", "Story shear, kN"]];
      out = (d.chart.rows ? `<div class="bar"><select id="chart" aria-label="Chart">${options(kinds, S.chart)}</select><span style="color:#257de0">■ static seismic</span><span style="color:#b1430c">■ response spectrum</span><span style="color:#007a62">■ wind</span></div><div class="two">${profile(S.chart, "X", wide)}${profile(S.chart, "Y", wide)}</div>${S.chart === "Inelastic" ? '<p class="note">Inelastic drift, 0.7 R times the elastic one (NSCP 208.6.4.2), against the limit of NSCP 208.6.5.1. Lateral load alone.</p>' : ""}` : "") + (sheet("Drift") ? `<h3>Drift check with the load combinations</h3>${big(sheet("Drift"), "Drift")}` : "");
    } else if (S.sheet === "Irregularity") {
      const more = Object.keys(d.sheets).filter(n => /^[VP]\d |^P-delta/.test(n));
      out = big(sheet("Irregularity"), "Irregularity") + more.map(n => `<h3>${esc(n.replace(/^[VP](\d) /, (_, q) => `${n[0] === "V" ? "Vertical" : "Plan"} ${q}: `))}</h3>${big(sheet(n), n)}`).join("");
    } else if (S.sheet === "Modes") out = `<p class="note" style="margin:0 0 6px">Click one of the first ${d.shapes.filter(s => s.kind === "mode").length} modes to see its shape.</p>` + big(sheet("Modes"), "Modes");
    else if (S.sheet === "Marks") {
      const list = live(marks);
      out = `<div class="bar"><button id="save"${list.length || unsaved ? "" : " disabled"}>Save marks to a file</button><button id="take">Open a marks file</button><input id="file" type="file" accept=".json" hidden><span class="note" style="margin:0">Save as <b>review_marks.json</b> in the <b>job</b> folder. The next osd review shows them, and Claude or agy can read them. A mark changes nothing in the model.</span></div>` +
        (list.length ? big({ h: ["Member", "Mark", "Note", "Section", "Ratio", "Date", "Since then"], r: list.map(m => { const k = byName.get(m.member); return [m.member, MARKS[m.status][0], m.note, m.section, m.ratio ?? "", m.date.replace("T", " ").slice(0, 16), k == null ? "no longer in the model" : Calc.changed(m, items[k].sec, ratioOf(k))]; }) }, "Marks") : "<p>No marks yet. Select a member and press Checked, For revision or Question.</p>");
    } else { if (!d.sheets[S.table]) S.table = Object.keys(d.sheets)[0]; out = `<div class="bar"><select id="which" aria-label="Table">${options(Object.keys(d.sheets).map(n => [n, n]), S.table)}</select>${filterBox()}</div>${big(sheet(S.table), S.table)}`; }
    box.innerHTML = out;
    const on = (id, what, f) => { if ($(id)) $(id)[what] = f; };
    on("filter", "oninput", e => { S.filter = e.target.value; const p = e.target.selectionStart; drawSheet(); $("filter").focus(); $("filter").setSelectionRange(p, p); });
    on("which", "onchange", e => { S.table = e.target.value; S.sort = null; S.filter = ""; limit = 300; drawSheet(); }); on("chart", "onchange", e => { S.chart = e.target.value; drawSheet(); });
    on("more", "onclick", () => { limit = 1e9; drawSheet(); limit = 300; }); on("save", "onclick", saveMarks); on("take", "onclick", () => $("file").click());
    on("file", "onchange", async e => { try { const got = JSON.parse(await e.target.files[0].text()).marks; if (!Array.isArray(got) || got.some(m => !m.member || !(m.status in MARKS))) throw new Error("it is not a file of review marks"); marks = Calc.merge(Object.values(marks), got); localStorage.setItem(KEY, JSON.stringify(Object.values(marks))); paint(); drawTabs(); drawSheet(); drawPanel(); } catch (x) { alert("The file was not read: " + x.message); } });
    box.querySelectorAll("th[data-c]").forEach(h => h.onclick = () => { const key = h.closest("table").dataset.key, c = +h.dataset.c, same = S.sort && S.sort[0] === key && S.sort[1] === c; S.sort = [key, c, same ? -S.sort[2] : 1]; drawSheet(); });
    box.querySelectorAll("tr[data-k]").forEach(r => r.onclick = () => choose(+r.dataset.k));
    box.querySelectorAll("tr[data-mode]").forEach(r => r.onclick = () => { const n = d.shapes.findIndex(s => s.name === "Mode " + r.dataset.mode); if (n >= 0) setLoad("mode", n); });
  }

  // ---- start ----
  $("wait").hidden = true; W = $("stage").clientWidth; H = $("stage").clientHeight;
  drawTabs(); drawSheet(); all(); fit();
  const asked = byName.get(decodeURIComponent(location.hash.slice(1)));
  if (asked != null) choose(asked); else drawPanel();
  window.review = { d, S, choose, setLoad, pick, project: p => project(m3(p)), get marks() { return marks; }, get made() { return made; } };
})();
