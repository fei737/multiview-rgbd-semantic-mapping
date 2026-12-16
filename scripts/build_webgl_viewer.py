"""Build a self-contained WebGL multi-scene 3D semantic map viewer at docs/index.html."""

from pathlib import Path

REPO_ROOT = Path("/data/pengfei/rgbd-semantic-mapping")
PAYLOAD_PATH = REPO_ROOT / "docs" / "scenes_payload.json"
OUT_HTML = REPO_ROOT / "docs" / "index.html"

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Multi-View RGB-D 3D Semantic Map Viewer</title>
<style>
  :root {
    --bg: #0c1117;
    --panel: #131b24;
    --border: #243040;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #38bdf8;
    --accent-bg: rgba(56, 189, 248, 0.14);
    --green: #34d399;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { height: 100%; background: var(--bg); color: var(--text); font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; }
  .app { display: grid; grid-template-columns: minmax(0, 1fr) 310px; height: 100vh; }
  .stage { position: relative; min-width: 0; min-height: 0; }
  canvas { display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }
  canvas:active { cursor: grabbing; }
  .hud-top {
    position: absolute; top: 14px; left: 16px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
    background: rgba(19, 27, 36, 0.86); backdrop-filter: blur(8px); border: 1px solid var(--border);
    padding: 6px 10px; border-radius: 8px;
  }
  .hud-top .tag { font-weight: 600; color: var(--muted); font-size: 12px; margin-right: 4px; }
  .hud-bottom {
    position: absolute; bottom: 14px; left: 16px; background: rgba(19, 27, 36, 0.8);
    border: 1px solid var(--border); padding: 6px 10px; border-radius: 6px; color: var(--muted); font-size: 12px;
  }
  aside {
    background: var(--panel); border-left: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
  }
  .aside-head { padding: 14px 16px 12px; border-bottom: 1px solid var(--border); }
  .aside-head h1 { font-size: 15px; font-weight: 600; letter-spacing: 0.2px; }
  .aside-head p { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .section { padding: 12px 16px; border-bottom: 1px solid var(--border); }
  .section-title { font-size: 11px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); margin-bottom: 8px; font-weight: 600; }
  .btn-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  button {
    font: inherit; color: var(--text); background: #1b2633; border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 8px; cursor: pointer; transition: 0.12s;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: var(--accent-bg); border-color: var(--accent); color: var(--accent); font-weight: 600; }
  .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
  .card { background: #0e151d; border: 1px solid var(--border); border-radius: 6px; padding: 7px 9px; }
  .card .k { font-size: 11px; color: var(--muted); }
  .card .v { font-size: 14px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .card .v.good { color: var(--green); }
  .slider-row { margin-top: 8px; }
  .slider-row label { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
  .slider-row strong { color: var(--text); font-variant-numeric: tabular-nums; }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .legend-wrap { flex: 1; overflow-y: auto; padding: 10px 16px 14px; }
  .legend-item {
    display: flex; align-items: center; gap: 8px; width: 100%; background: transparent;
    border: 1px solid transparent; padding: 4px 6px; border-radius: 5px; text-align: left; font-size: 12.5px;
  }
  .legend-item:hover { background: #1a2430; border-color: transparent; }
  .legend-item.active { background: var(--accent-bg); border-color: var(--accent); color: var(--accent); }
  .swatch { width: 10px; height: 10px; border-radius: 2px; flex-shrink: 0; }
  .cnt { margin-left: auto; color: var(--muted); font-variant-numeric: tabular-nums; font-size: 11.5px; }
  @media (max-width: 820px) {
    .app { grid-template-columns: 1fr; grid-template-rows: 58% 42%; }
    aside { border-left: 0; border-top: 1px solid var(--border); }
  }
</style>
</head>
<body>
<div class="app">
  <div class="stage">
    <canvas id="gl"></canvas>
    <div class="hud-top">
      <span class="tag">Scene</span>
      <button data-scene="ai_001_001" class="active">ai_001_001</button>
      <button data-scene="ai_001_002">ai_001_002</button>
      <button data-scene="ai_001_003">ai_001_003</button>
      <button id="resetBtn" style="margin-left:6px">Reset View</button>
    </div>
    <div class="hud-bottom" id="statusBar">Drag: orbit · Shift+Drag: pan · Scroll: zoom · Double-click: reset</div>
  </div>
  <aside>
    <div class="aside-head">
      <h1>RGB-D 3D Semantic Map</h1>
      <p>GRSRNet-B + 0.05 m Voxel Fusion (Hypersim)</p>
    </div>
    <div class="section">
      <div class="section-title">Color Mode</div>
      <div class="btn-grid">
        <button data-mode="prob" class="active">Prob. Fusion</button>
        <button data-mode="maj">Majority Vote</button>
        <button data-mode="rgb">Fused RGB</button>
        <button data-mode="hits">View Support</button>
      </div>
      <div class="slider-row">
        <label>Min Observations <strong id="minHitsVal">1</strong></label>
        <input id="minHits" type="range" min="1" max="7" value="1" step="1">
      </div>
      <div class="slider-row">
        <label>Point Size <strong id="ptSizeVal">3.0</strong></label>
        <input id="ptSize" type="range" min="1.2" max="6.5" value="3.0" step="0.2">
      </div>
    </div>
    <div class="section">
      <div class="section-title">Scene Metrics (Hold-out Eval)</div>
      <div class="metrics">
        <div class="card"><div class="k">3D Align Error</div><div class="v" id="mAlign">-</div></div>
        <div class="card"><div class="k">Map Coverage</div><div class="v" id="mCov">-</div></div>
        <div class="card"><div class="k">Single / Maj mIoU</div><div class="v" id="mBase">-</div></div>
        <div class="card"><div class="k">ProbAvg mIoU</div><div class="v good" id="mProb">-</div></div>
      </div>
    </div>
    <div class="legend-wrap">
      <div class="section-title" style="display:flex;justify-content:space-between">
        <span>Classes (Click to Isolate)</span>
        <span id="visCount"></span>
      </div>
      <div id="legend"></div>
    </div>
  </aside>
</div>

<script>
'use strict';
const PAYLOAD = __PAYLOAD__;

const canvas = document.getElementById('gl');
const gl = canvas.getContext('webgl', { antialias: true, alpha: false });
if (!gl) { document.body.innerHTML = '<p style="padding:24px">WebGL not supported in this browser.</p>'; throw new Error('No WebGL'); }

const vsSrc = `
attribute vec3 aPos;
attribute vec3 aCol;
attribute float aVis;
uniform mat4 uMvp;
uniform float uPointSize;
varying vec3 vCol;
varying float vVis;
void main() {
  vCol = aCol;
  vVis = aVis;
  if (aVis < 0.5) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    gl_PointSize = 0.0;
    return;
  }
  gl_Position = uMvp * vec4(aPos, 1.0);
  gl_PointSize = clamp(uPointSize * 2.2 / max(gl_Position.w, 0.4), 1.5, 14.0);
}`;
const fsSrc = `
precision mediump float;
varying vec3 vCol;
varying float vVis;
void main() {
  if (vVis < 0.5) discard;
  vec2 c = gl_PointCoord - 0.5;
  if (dot(c, c) > 0.25) discard;
  gl_FragColor = vec4(vCol, 1.0);
}`;

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, vsSrc));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fsSrc));
gl.linkProgram(prog);
gl.useProgram(prog);

const locPos = gl.getAttribLocation(prog, 'aPos');
const locCol = gl.getAttribLocation(prog, 'aCol');
const locVis = gl.getAttribLocation(prog, 'aVis');
const locMvp = gl.getUniformLocation(prog, 'uMvp');
const locPtSize = gl.getUniformLocation(prog, 'uPointSize');

const bufPos = gl.createBuffer();
const bufCol = gl.createBuffer();
const bufVis = gl.createBuffer();

const decode = (T, b64) => {
  const bin = atob(b64), u8 = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  return new T(u8.buffer);
};

// Heat colormap for view support (1..7 frames)
function heatColor(t) {
  const r = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 3)));
  const g = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 2)));
  const b = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * t - 1)));
  return [r, g, b];
}

let state = {
  sceneKey: 'ai_001_001',
  mode: 'prob',
  minHits: 1,
  selectedClass: -1,
  yaw: 0.72,
  pitch: 0.48,
  dist: 1.55,
  panX: 0,
  panY: 0,
  ptSize: 3.0,
};

let cur = null;

function loadScene(key) {
  state.sceneKey = key;
  state.selectedClass = -1;
  const s = PAYLOAD.scenes[key];
  const xyz = decode(Float32Array, s.xyz);
  const rgb = decode(Uint8Array, s.rgb);
  const prob = decode(Uint8Array, s.prob);
  const maj = decode(Uint8Array, s.maj);
  const hits = decode(Uint8Array, s.hits);
  const n = prob.length;
  const invSpan = 1.0 / (s.span || 1.0);
  const posNorm = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) posNorm[i] = xyz[i] * invSpan;

  cur = { meta: s, n, posNorm, rgb, prob, maj, hits };
  gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
  gl.bufferData(gl.ARRAY_BUFFER, posNorm, gl.STATIC_DRAW);

  document.getElementById('minHits').max = s.max_hits;
  if (state.minHits > s.max_hits) {
    state.minHits = 1;
    document.getElementById('minHits').value = 1;
    document.getElementById('minHitsVal').textContent = '1';
  }
  document.getElementById('mAlign').textContent = s.align_mm.toFixed(2) + ' mm';
  document.getElementById('mCov').textContent = s.coverage_pct.toFixed(1) + '%';
  document.getElementById('mBase').textContent = s.single_miou.toFixed(1) + '% / ' + s.majority_miou.toFixed(1) + '%';
  document.getElementById('mProb').textContent = s.prob_miou.toFixed(1) + '%';

  document.querySelectorAll('[data-scene]').forEach(b => b.classList.toggle('active', b.dataset.scene === key));
  rebuildColorsAndVis();
}

function rebuildColorsAndVis() {
  if (!cur) return;
  const { n, rgb, prob, maj, hits, meta } = cur;
  const cols = new Float32Array(n * 3);
  const vis = new Float32Array(n);
  const pal = PAYLOAD.palette;
  const activeLabels = state.mode === 'maj' ? maj : prob;
  const counts = new Map();
  let shown = 0;

  for (let i = 0; i < n; i++) {
    const lbl = activeLabels[i];
    const okHits = hits[i] >= state.minHits;
    if (okHits) counts.set(lbl, (counts.get(lbl) || 0) + 1);
    const okCls = state.selectedClass < 0 || lbl === state.selectedClass;
    const isVis = okHits && okCls;
    vis[i] = isVis ? 1.0 : 0.0;
    if (isVis) shown++;

    const j = 3 * i;
    if (state.mode === 'rgb') {
      cols[j] = rgb[j] / 255; cols[j+1] = rgb[j+1] / 255; cols[j+2] = rgb[j+2] / 255;
    } else if (state.mode === 'hits') {
      const t = (hits[i] - 1) / Math.max(meta.max_hits - 1, 1);
      const hc = heatColor(t);
      cols[j] = hc[0]; cols[j+1] = hc[1]; cols[j+2] = hc[2];
    } else {
      if (lbl === 255) {
        cols[j] = 0.22; cols[j+1] = 0.25; cols[j+2] = 0.29;
      } else {
        const c = pal[lbl];
        cols[j] = c[0] / 255; cols[j+1] = c[1] / 255; cols[j+2] = c[2] / 255;
      }
    }
  }

  gl.bindBuffer(gl.ARRAY_BUFFER, bufCol);
  gl.bufferData(gl.ARRAY_BUFFER, cols, gl.STATIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, bufVis);
  gl.bufferData(gl.ARRAY_BUFFER, vis, gl.STATIC_DRAW);

  document.getElementById('visCount').textContent = shown.toLocaleString() + ' / ' + meta.total_voxels.toLocaleString();
  renderLegend(counts);
  draw();
}

function renderLegend(counts) {
  const el = document.getElementById('legend');
  el.replaceChildren();
  const entries = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  for (const [id, cnt] of entries) {
    const btn = document.createElement('button');
    btn.className = 'legend-item' + (state.selectedClass === id ? ' active' : '');
    const sw = document.createElement('span');
    sw.className = 'swatch';
    sw.style.background = id === 255 ? '#475569' : 'rgb(' + PAYLOAD.palette[id].join(',') + ')';
    const nm = document.createElement('span');
    nm.textContent = id === 255 ? 'undecided (tie)' : PAYLOAD.class_names[id];
    const cn = document.createElement('span');
    cn.className = 'cnt';
    cn.textContent = cnt.toLocaleString();
    btn.append(sw, nm, cn);
    btn.onclick = () => {
      state.selectedClass = state.selectedClass === id ? -1 : id;
      rebuildColorsAndVis();
    };
    el.appendChild(btn);
  }
}

function mat4Mul(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return out;
}

function buildMvp(aspect) {
  const f = 1.0 / Math.tan(Math.PI / 6);
  const near = 0.05, far = 20.0;
  const proj = new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);
  const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
  const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
  // Z-up orbit camera
  const rX = [cy, -sy * sp, sy * cp];
  const rY = [sy, cy * sp, -cy * cp];
  const rZ = [0, cp, sp];
  const view = new Float32Array([
    rX[0], rX[1], rX[2], 0,
    rY[0], rY[1], rY[2], 0,
    rZ[0], rZ[1], rZ[2], 0,
    state.panX, state.panY, -state.dist, 1,
  ]);
  return mat4Mul(proj, view);
}

function draw() {
  if (!cur) return;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  gl.viewport(0, 0, w, h);
  gl.enable(gl.DEPTH_TEST);
  gl.clearColor(0.047, 0.067, 0.090, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  gl.uniformMatrix4fv(locMvp, false, buildMvp(w / h));
  gl.uniform1f(locPtSize, state.ptSize * dpr);

  gl.bindBuffer(gl.ARRAY_BUFFER, bufPos);
  gl.enableVertexAttribArray(locPos);
  gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, 0, 0);

  gl.bindBuffer(gl.ARRAY_BUFFER, bufCol);
  gl.enableVertexAttribArray(locCol);
  gl.vertexAttribPointer(locCol, 3, gl.FLOAT, false, 0, 0);

  gl.bindBuffer(gl.ARRAY_BUFFER, bufVis);
  gl.enableVertexAttribArray(locVis);
  gl.vertexAttribPointer(locVis, 1, gl.FLOAT, false, 0, 0);

  gl.drawArrays(gl.POINTS, 0, cur.n);
}

// UI wiring
document.querySelectorAll('[data-scene]').forEach(b => b.onclick = () => loadScene(b.dataset.scene));
document.querySelectorAll('[data-mode]').forEach(b => {
  b.onclick = () => {
    state.mode = b.dataset.mode;
    state.selectedClass = -1;
    document.querySelectorAll('[data-mode]').forEach(x => x.classList.toggle('active', x === b));
    rebuildColorsAndVis();
  };
});
document.getElementById('minHits').oninput = e => {
  state.minHits = Number(e.target.value);
  document.getElementById('minHitsVal').textContent = state.minHits;
  rebuildColorsAndVis();
};
document.getElementById('ptSize').oninput = e => {
  state.ptSize = Number(e.target.value);
  document.getElementById('ptSizeVal').textContent = state.ptSize.toFixed(1);
  draw();
};
function resetView() {
  state.yaw = 0.72; state.pitch = 0.48; state.dist = 1.55; state.panX = 0; state.panY = 0;
  draw();
}
document.getElementById('resetBtn').onclick = canvas.ondblclick = resetView;

let drag = null;
canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); drag = { id: e.pointerId, x: e.clientX, y: e.clientY }; };
canvas.onlostpointercapture = () => { drag = null; };
canvas.onpointermove = e => {
  if (!drag || drag.id !== e.pointerId) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (e.shiftKey) {
    state.panX += dx * 0.002 * state.dist;
    state.panY -= dy * 0.002 * state.dist;
  } else {
    state.yaw -= dx * 0.007;
    state.pitch = Math.max(-1.45, Math.min(1.45, state.pitch + dy * 0.007));
  }
  draw();
};
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  state.dist = Math.max(0.35, Math.min(4.5, state.dist * Math.exp(e.deltaY * 0.0012)));
  draw();
}, { passive: false });
window.addEventListener('resize', draw);

loadScene('ai_001_001');
</script>
</body>
</html>
"""

payload_text = PAYLOAD_PATH.read_text(encoding="utf-8")
OUT_HTML.write_text(HTML_TEMPLATE.replace("__PAYLOAD__", payload_text), encoding="utf-8")
PAYLOAD_PATH.unlink()
print(f"Built self-contained WebGL viewer: {OUT_HTML} ({OUT_HTML.stat().st_size / 1024**2:.2f} MB)")
