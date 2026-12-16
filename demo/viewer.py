"""Export an offline, interactive point cloud using NumPy and browser Canvas 2D."""
import base64
import colorsys
import json
from pathlib import Path

import numpy as np


def palette(n=40):
    """Stable class colors shared by the viewer and optional point-cloud exports."""
    colors = [colorsys.hsv_to_rgb((0.49 + 0.618034 * i) % 1, 0.54 + 0.14 * (i % 3),
                                 0.96 - 0.16 * ((i // 3) % 2)) for i in range(n)]
    return np.rint(np.array(colors) * 255).astype(np.uint8)


def write_viewer(path, xyz, rgb, labels, counts, names):
    """Write a portable HTML file from world XYZ (m), uint8 colors and voxel metadata."""
    points = np.asarray(xyz, dtype=np.float64)
    colors, ids, hits = map(np.asarray, (rgb, labels, counts))
    n = len(points)
    if not n or points.shape != (n, 3) or not np.isfinite(points).all():
        raise ValueError('Expected finite, nonempty XYZ data of shape (N, 3)')
    if colors.shape != (n, 3) or ids.shape != (n,) or hits.shape != (n,):
        raise ValueError('Each point must have RGB, a class ID and an observation count')
    if ids.min() < 0 or ids.max() >= len(names) or hits.min() < 1:
        raise ValueError('Unknown class or invalid observation count')

    # Center before float32 conversion. A few far-away points should not dominate the view.
    low, high = np.percentile(points, (0.5, 99.5), axis=0)
    centered = points - (low + high) / 2
    span = float(np.linalg.norm(high - low)) or 1.0

    def encode(values, dtype):
        return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode('ascii')

    data = dict(xyz=encode(centered, '<f4'), rgb=encode(colors, 'u1'),
                ids=encode(ids, '<u4'), hits=encode(hits, '<u4'), span=span,
                names=list(names), palette=palette(len(names)).tolist(), maxHits=int(hits.max()))
    packed = json.dumps(data, ensure_ascii=True).replace('<', r'\u003c')
    Path(path).write_text(_PAGE.replace('__DATA__', packed), encoding='utf-8')


_PAGE = r'''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>多视角三维点云</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1621;color:#ecf4ff;font:15px/1.5 system-ui,sans-serif}
main{display:grid;grid-template-columns:minmax(0,1fr) 254px;grid-template-rows:minmax(0,1fr);height:100vh;height:100dvh}
canvas{display:block;width:100%;height:100%;min-width:0;min-height:0;cursor:grab;touch-action:none}
canvas:active{cursor:grabbing}aside{padding:21px;overflow:auto;background:#152535;border-left:1px solid #2d4153}
h1{font-size:21px;margin:0}p,small{color:#b9ccdd}button{font:inherit;color:inherit;background:#263b50;
 border:0;border-radius:7px;padding:7px 12px;cursor:pointer}button[aria-pressed=true]{background:#76e1cd;color:#082827}
button:hover{box-shadow:0 0 0 1px #76e1cd}label{display:block;margin:14px 0}input{display:block;width:100%;accent-color:#76e1cd}
#legend button{display:flex;gap:8px;align-items:center;width:100%;padding:4px 6px;background:transparent;font-size:14px}
#legend button[aria-pressed=true]{color:#76e1cd;background:#0b1621}i{width:11px;height:11px;border-radius:3px}
#legend span{margin-left:auto;font-variant-numeric:tabular-nums}hr{border:0;border-top:1px solid #314858}
@media(max-width:680px){main{grid-template-columns:100%;grid-template-rows:58% 42%}aside{padding:12px 18px}h1{font-size:18px}p{margin:6px 0}}
</style>
<main><canvas id="map" aria-label="三维点云，拖动旋转，滚轮缩放"></canvas>
<aside><h1>多视角三维点云</h1><p id="stat"></p>
<button id="sem">语义</button> <button id="photo">RGB</button> <button id="reset">重置</button>
<label>缩放 <input id="zoom" type="range" min="0.25" max="6" value="1" step="0.01"></label>
<label>至少观测 <strong id="minFrames"></strong> 帧<input id="frames" type="range" min="1" value="1"></label>
<small>拖动旋转，滚轮缩放。按住 Shift 拖动可平移。双击画布复位。</small>
<p><small>示例数据改编自 Apple Hypersim · CC BY-SA 3.0</small></p><hr><p>点击类别单独查看，再点恢复</p><div id="legend"></div></aside></main>
<script>
'use strict';
const data = __DATA__;
const $ = id => document.getElementById(id);
const decode = (type, encoded) => new type(Uint8Array.from(atob(encoded), c => c.charCodeAt(0)).buffer);
const xyz = decode(Float32Array, data.xyz), rgb = decode(Uint8Array, data.rgb);
const ids = decode(Uint32Array, data.ids), hits = decode(Uint32Array, data.hits);
const canvas = $('map'), ctx = canvas.getContext('2d', {alpha:false});
let yaw, pitch, dx, dy, selected, semantic, drag, image, depths, pending = false;
$('frames').max = data.maxHits;
function schedule() {
  if (!pending) requestAnimationFrame(draw);
  pending = true;
}
function draw() {
  pending = false;
  const w = canvas.width, h = canvas.height, ratio = w / (canvas.clientWidth || 1);
  const scale = Math.min(w,h) * 1.15 * Number($('zoom').value) / data.span;
  const cs = Math.cos(yaw), sn = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const size = Math.max(1, Math.round(0.82 * scale * data.span / Math.sqrt(ids.length)));
  const min = Number($('frames').value), buf = image.data;
  depths.fill(-Infinity);
  for (let p=0; p<buf.length; p+=4) {buf[p]=11; buf[p+1]=22; buf[p+2]=33; buf[p+3]=255;}
  let visible = 0;
  // Orthographic projection with Z up. The nearest point wins at each screen pixel.
  for (let i=0; i<ids.length; i++) {
    if (hits[i]<min || (selected>=0 && ids[i]!==selected)) continue;
    visible++;
    const j=3*i, x=xyz[j], y=xyz[j+1], z=xyz[j+2], v=y*cs-x*sn;
    const u0=Math.round((w-size)/2+dx*ratio+scale*(x*cs+y*sn));
    const v0=Math.round((h-size)/2+dy*ratio-scale*(v*sp+z*cp));
    if (u0>=w || v0>=h || u0+size<=0 || v0+size<=0) continue;
    const depth=z*sp-v*cp, color=data.palette[ids[i]];
    for (let row=Math.max(0,v0); row<Math.min(h,v0+size); row++) {
      for (let col=Math.max(0,u0); col<Math.min(w,u0+size); col++) {
        const p=row*w+col;
        if (depth<=depths[p]) continue;
        depths[p]=depth;
        for (let c=0; c<3; c++) buf[4*p+c]=semantic ? color[c] : rgb[j+c];
      }
    }
  }
  ctx.putImageData(image,0,0);
  $('stat').textContent=visible.toLocaleString()+' / '+ids.length.toLocaleString()+' 个体素';
  $('minFrames').textContent=min;
  $('sem').setAttribute('aria-pressed',semantic);
  $('photo').setAttribute('aria-pressed',!semantic);
  for (const b of $('legend').children) b.setAttribute('aria-pressed',Number(b.value)===selected);
}
function legend() {
  const totals = new Map();
  for(let i=0;i<ids.length;i++) if(hits[i]>=Number($('frames').value)) totals.set(ids[i],1+(totals.get(ids[i])||0));
  if(!totals.has(selected)) selected=-1;
  $('legend').replaceChildren();
  for (const [id,n] of [...totals].sort((a,b)=>b[1]-a[1])) {
    const b=document.createElement('button'), dot=document.createElement('i'), count=document.createElement('span');
    b.value=id; dot.style.background='rgb('+data.palette[id].join(',')+')'; count.textContent=n.toLocaleString();
    b.append(dot,data.names[id],count);
    b.onclick=()=>{ selected=selected===id ? -1 : id; schedule(); };
    $('legend').append(b);
  }
  schedule();
}
function reset() {
  yaw=0.55; pitch=0.86; dx=dy=0; semantic=true; selected=-1;
  $('frames').value=$('zoom').value=1; legend();
}
function resize() {
  const ratio=Math.min(2,window.devicePixelRatio||1);
  canvas.width=Math.max(1,Math.round(canvas.clientWidth*ratio));
  canvas.height=Math.max(1,Math.round(canvas.clientHeight*ratio));
  image=ctx.createImageData(canvas.width,canvas.height); depths=new Float32Array(canvas.width*canvas.height);
  schedule();
}
$('sem').onclick=()=>{ semantic=true; schedule(); };
$('photo').onclick=()=>{ semantic=false; schedule(); };
$('frames').oninput=legend; $('zoom').oninput=schedule;
$('reset').onclick=canvas.ondblclick=reset;
canvas.onpointerdown=e=>{ canvas.setPointerCapture(e.pointerId); drag=e; };
canvas.onlostpointercapture=()=>{ drag=null; };
canvas.onpointermove=e=>{
  if(!drag || drag.pointerId!==e.pointerId) return;
  const x=e.clientX-drag.clientX, y=e.clientY-drag.clientY;
  if(e.shiftKey) {dx+=x; dy+=y;}
  else {yaw-=x*0.008; pitch=Math.max(-Math.PI/2, Math.min(Math.PI/2,pitch+y*0.008));}
  drag=e; schedule();
};
canvas.addEventListener('wheel',e=>{
  e.preventDefault(); $('zoom').value *= Math.exp(-0.0015*e.deltaY); schedule();
},{passive:false});
window.addEventListener('resize',resize); resize(); reset();
</script></html>'''
