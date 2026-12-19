#!/usr/bin/env python3
"""在已保存的 ROS 占用地图上交互式标定巡检过程点。

浏览器本地画图（不需要 tkinter/第三方 GUI）：
    .venv/bin/python scripts/annotate_waypoints.py \
        --map maps/my_map_auto.yaml --out maps/my_waypoints.yaml

左键点击安全区域添加点；相邻点（及 loop 回程）立即用项目 A* 校验。
脚本按相邻线段的转向角把点标为 start / turn / pass，所有点都按顺序保留。
保存接口在服务端重新校验后写 YAML，并生成 .audit.json 存档。
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planning.a_star import Astar
from scripts.map_builder import DEFAULT_MARGIN, DEFAULT_ROBOT_RADIUS, load_map, load_map_info, to_gridmap


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _turn_angle_deg(prev, cur, nxt):
    ax, ay = cur["x"] - prev["x"], cur["y"] - prev["y"]
    bx, by = nxt["x"] - cur["x"], nxt["y"] - cur["y"]
    if math.hypot(ax, ay) < 1e-9 or math.hypot(bx, by) < 1e-9:
        return 0.0
    return abs(math.degrees(wrap_angle(math.atan2(by, bx) - math.atan2(ay, ax))))


class AnnotationState:
    def __init__(self, map_yaml, out_path, loop=True, turn_threshold=30.0,
                 snap_radius=0.12, robot_radius=DEFAULT_ROBOT_RADIUS, margin=DEFAULT_MARGIN):
        self.map_yaml = Path(map_yaml).expanduser().resolve()
        self.out_path = Path(out_path).expanduser().resolve()
        self.loop = bool(loop)
        self.turn_threshold = float(turn_threshold)
        self.snap_radius = float(snap_radius)
        self.robot_radius = float(robot_radius)
        self.margin = float(margin)
        self.info = load_map_info(self.map_yaml)
        self.occ = load_map(None, self.map_yaml)
        self.grid = to_gridmap(self.occ, self.info["resolution"], self.info["origin"],
                               robot_radius=self.robot_radius, margin=self.margin)
        self.clearance = distance_transform_edt(self.grid.grid == 0) * self.grid.resolution
        self.points = []
        self.saved = False
        self.lock = threading.Lock()

    def _astar_leg(self, a, b):
        path, expansions = Astar((a["x"], a["y"]), (b["x"], b["y"]), self.grid)
        if path is None:
            return None
        arr = np.asarray(path, dtype=float)
        length = float(np.sum(np.hypot(*np.diff(arr, axis=0).T))) if len(arr) > 1 else 0.0
        # Sub-sample only for browser transport; planning used the full path.
        step = max(1, len(arr) // 500)
        shown = arr[::step]
        if len(shown) == 0 or not np.allclose(shown[-1], arr[-1]):
            shown = np.vstack([shown, arr[-1]])
        return {"points": int(len(arr)), "length_m": length, "astar_expansions": int(expansions),
                "path": [[float(p[0]), float(p[1])] for p in shown]}

    def _leg_specs(self):
        pts = self.points
        specs = [(i, i + 1) for i in range(len(pts) - 1)]
        if self.loop and len(pts) >= 2:
            specs.append((len(pts) - 1, 0))
        return specs

    def _refresh_labels_and_clearance(self):
        n = len(self.points)
        for i, p in enumerate(self.points):
            p["name"] = f"W{i + 1}"
            p["clearance_m"] = float(self.clearance[self.grid.coor_to_index((p["x"], p["y"]))])
            p["kind"] = "start" if i == 0 else "pass"
            p["turn_deg"] = None
            if i == 0:
                continue
            if i + 1 < n:
                nxt = self.points[i + 1]
            elif self.loop:
                nxt = self.points[0]
            else:
                continue
            p["turn_deg"] = float(_turn_angle_deg(self.points[i - 1], p, nxt))
            p["kind"] = "turn" if p["turn_deg"] >= self.turn_threshold else "pass"

    def payload(self, ok=True, message=""):
        self._refresh_labels_and_clearance()
        legs = []
        if len(self.points) >= 2:
            for i, j in self._leg_specs():
                r = self._astar_leg(self.points[i], self.points[j])
                entry = {"from": self.points[i]["name"], "to": self.points[j]["name"], "ok": r is not None}
                if r:
                    entry.update(r)
                else:
                    entry["reason"] = "no_path"
                legs.append(entry)
        return {"ok": ok, "message": message, "map": str(self.map_yaml),
                "out": str(self.out_path), "loop": self.loop,
                "turn_threshold_deg": self.turn_threshold, "snap_radius": self.snap_radius,
                "waypoints": self.points, "legs": legs,
                "total_length_m": float(sum(l.get("length_m", 0.0) for l in legs)),
                "saved": self.saved}

    def _snap_click(self, x, y):
        res = self.grid.resolution
        if not (math.isfinite(x) and math.isfinite(y)):
            return None, "点击坐标无效"
        row, col = self.grid.coor_to_index((x, y))
        if not self.grid.is_valid_index((row, col)):
            return None, "点击位置在地图外"
        if self.grid.grid[row, col] == 0:
            # Already safe: only snap to the centre of the same cell.
            sx, sy = self.grid.index_to_coor((row, col))
            return (sx, sy), None
        if self.snap_radius <= 0:
            return None, "该点在占用/未知或膨胀区内；没有开启吸附"
        rc = int(math.ceil(self.snap_radius / res))
        candidates = []
        for rr in range(max(0, row - rc), min(self.grid.grid_height, row + rc + 1)):
            for cc in range(max(0, col - rc), min(self.grid.grid_width, col + rc + 1)):
                if self.grid.grid[rr, cc] != 0:
                    continue
                cx, cy = self.grid.index_to_coor((rr, cc))
                d = math.hypot(cx - x, cy - y)
                if d <= self.snap_radius + 1e-9:
                    candidates.append((d, -float(self.clearance[rr, cc]), rr, cc, cx, cy))
        if not candidates:
            return None, f"该点不安全，且 {self.snap_radius:.2f} m 内无可站立的空闲格"
        candidates.sort()
        _, _, _, _, cx, cy = candidates[0]
        return (cx, cy), None

    def add(self, x, y):
        with self.lock:
            snapped, err = self._snap_click(float(x), float(y))
            if err:
                return self.payload(ok=False, message=err), 400
            sx, sy = snapped
            candidate = {"x": float(sx), "y": float(sy)}
            if self.points:
                if self._astar_leg(self.points[-1], candidate) is None:
                    return self.payload(ok=False, message="上一个过程点到该点 A* 不可达，未添加"), 409
                if self.loop and len(self.points) >= 1:
                    if self._astar_leg(candidate, self.points[0]) is None:
                        return self.payload(ok=False, message="该点回起点不可达，loop 路线无法闭合，未添加"), 409
            self.points.append(candidate)
            dist_shift = math.hypot(sx - float(x), sy - float(y))
            return self.payload(ok=True, message=f"已添加新过程点；吸附位移 {dist_shift:.3f} m"), 200

    def undo(self):
        with self.lock:
            if self.points:
                self.points.pop()
                return self.payload(message="已撤销最后一个点"), 200
            return self.payload(ok=False, message="还没有点可撤销"), 400

    def clear(self):
        with self.lock:
            self.points = []
            return self.payload(message="已清空"), 200

    def save(self):
        with self.lock:
            if len(self.points) < 2:
                return self.payload(ok=False, message="至少需要2个过程点才能保存"), 400
            self._refresh_labels_and_clearance()
            for i, p in enumerate(self.points):
                if not self.grid.is_free_world(p["x"], p["y"]) or self.grid.cell_status_at(p["x"], p["y"]) != 0:
                    return self.payload(ok=False, message=f"{p['name']} 不在安全空闲区，不能保存"), 400
            for i, j in self._leg_specs():
                if self._astar_leg(self.points[i], self.points[j]) is None:
                    return self.payload(ok=False, message=f"{self.points[i]['name']}->{self.points[j]['name']} 无可行路径"), 409
            payload = self.payload(ok=True, message="校验通过，已保存")
            rows = []
            for p in self.points:
                row = {"name": p["name"], "x": round(float(p["x"]), 6), "y": round(float(p["y"]), 6),
                       "kind": p["kind"]}
                if p["turn_deg"] is not None:
                    row["turn_deg"] = round(float(p["turn_deg"]), 2)
                row["clearance_m"] = round(float(p["clearance_m"]), 4)
                rows.append(row)
            document = {"frame_id": "map", "loop": self.loop,
                        "turn_threshold_deg": self.turn_threshold, "waypoints": rows}
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self.out_path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
                                     encoding="utf-8")
            audit = self.out_path.with_suffix(".audit.json")
            audit.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.saved = True
            payload["saved"] = True
            payload["message"] = f"已保存 {self.out_path}（审计 {audit.name}）"
            return payload, 200


HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>LIMO 巡检过程点标定</title>
<style>
body{margin:0;background:#12161c;color:#e8edf2;font:14px/1.5 system-ui,"Microsoft YaHei",sans-serif}
.wrap{display:flex;gap:18px;padding:16px;flex-wrap:wrap}
.left{flex:0 0 auto}.right{flex:1 1 330px;max-width:440px}
h1{font-size:19px;margin:0 0 8px}.hint{color:#aab6c4;margin:4px 0}
canvas{background:#20262e;border:1px solid #394451;border-radius:6px;cursor:crosshair;max-width:100%;height:auto;display:block}
.bar{display:flex;gap:8px;margin:10px 0;flex-wrap:wrap}
button{border:0;border-radius:6px;padding:8px 14px;font-size:14px;font-weight:600;cursor:pointer}
#undoBtn{background:#64748b;color:white}#clearBtn{background:#8b3a3a;color:white}
#saveBtn{background:#1f9d61;color:white}button:disabled{opacity:.45;cursor:default}
#msg{min-height:24px;margin:8px 0;padding:7px 10px;border-radius:5px;background:#252d37}
#msg.ok{color:#7ee2a8}#msg.err{color:#ff8d8d}
.card{background:#1c232c;border:1px solid #303b48;border-radius:8px;padding:10px 12px;margin-bottom:12px}
.row{display:flex;justify-content:space-between;gap:8px;border-bottom:1px solid #2c3540;padding:4px 0}
.row:last-child{border-bottom:0}.pill{padding:1px 7px;border-radius:10px;font-size:12px}
.start{background:#11794d}.turn{background:#c06b12}.pass{background:#3b5f8a}
table{width:100%;border-collapse:collapse;font-size:12px}th,td{padding:3px 4px;text-align:right;border-bottom:1px solid #2c3540}
th:first-child,td:first-child{text-align:left}.legend span{margin-right:12px;white-space:nowrap}
.sw{display:inline-block;width:11px;height:11px;margin-right:4px;vertical-align:-1px;border:1px solid #555}
</style></head><body>
<div class="wrap">
 <div class="left">
  <h1>LIMO 巡检过程点标定</h1>
  <div class="hint">左键按顺序点击关键点：<b>建议点在每个转弯处</b>。每点都会成为 run_patrol 的顺序到达点。</div>
  <div class="hint legend"><span><i class="sw" style="background:#fff"></i>空闲</span><span><i class="sw" style="background:#888"></i>占用/墙</span><span><i class="sw" style="background:#657d80"></i>未知</span><span><i class="sw" style="background:#ff6a6a"></i>安全膨胀禁区</span><span><i class="sw" style="background:#20e585"></i>已标过程点</span></div>
  <canvas id="cv"></canvas>
  <div class="bar"><button id="undoBtn">撤销上一点 (Z)</button><button id="clearBtn">清空 (C)</button><button id="saveBtn">校验并保存 (S)</button></div>
  <div id="msg">正在载入地图…</div>
 </div>
 <div class="right">
  <div class="card" id="summary"></div>
  <div class="card"><b>过程点</b><div id="points"></div></div>
  <div class="card"><b>A* 路径校验</b><div id="legs"></div></div>
 </div>
</div>
<script>
const INIT = __ANNOTATION_DATA__;
let state = null, busy=false;
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
const msg=document.getElementById('msg');
const PADL=54, PADT=14, PADB=42, PADRGB=0; const PADR=18;
const W=INIT.width,H=INIT.height,res=INIT.resolution,ox=INIT.origin[0],oy=INIT.origin[1];
let S=Math.max(2,Math.min(6,Math.floor(Math.min(900/W,680/H))));
cv.width=Math.round(W*S+PADL+PADR); cv.height=Math.round(H*S+PADT+PADB);
const raw=new Uint8Array(INIT.occ_b64.length); // replaced below by atob
const rawBytes=Uint8Array.from(atob(INIT.occ_b64),c=>c.charCodeAt(0));
const img=ctx.createImageData(W,H);
function baseColors(){
 for(let r=0;r<H;r++)for(let c=0;c<W;c++){
  const i=r*W+c, v=rawBytes[i]; // 0 free,1 occupied,2 unknown,3 inflated-free
  let rgb = v===1?[26,29,32]:v===0?[242,242,242]:v===2?[95,117,121]:[255,159,159];
  img.data[i*4]=rgb[0];img.data[i*4+1]=rgb[1];img.data[i*4+2]=rgb[2];img.data[i*4+3]=255;
 }
}
baseColors();
function redraw(){
 ctx.clearRect(0,0,cv.width,cv.height);
 ctx.fillStyle='#20262e';ctx.fillRect(0,0,cv.width,cv.height);
 // pixel data: r=0 is TOP occupancy row; inflated-free overlay cell colored pink
 // Build temporary canvas W x H then scale nearest-neighbour.
 const off=document.createElement('canvas');off.width=W;off.height=H;
 const o=off.getContext('2d'),id=o.createImageData(W,H);
 id.data.set(img.data);
 for(let r=0;r<H;r++)for(let c=0;c<W;c++){
  const ii=r*W+c;const k=r*W+c; // INIT.grid is already flipped to top-down image order
  const rawv=rawBytes[ii];
  if(INIT.grid[k]===1 && rawv===0){ // free but inflated -> pink overlay
   const a=.62;
   id.data[ii*4]=Math.round(242*(1-a)+255*a);id.data[ii*4+1]=Math.round(242*(1-a)+105*a);id.data[ii*4+2]=Math.round(242*(1-a)+105*a);
  }
 }
 o.putImageData(id,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(off,PADL,PADT,W*S,H*S);
 // world grid lines & ticks
 ctx.font='11px sans-serif';ctx.textAlign='center';ctx.textBaseline='top';
 for(let xm=Math.ceil(ox);xm<=ox+W*res+1e-9;xm++){
  const px=PADL+(xm-ox)/res*S;
  ctx.strokeStyle='rgba(60,80,95,.38)';ctx.beginPath();ctx.moveTo(px,PADT);ctx.lineTo(px,PADT+H*S);ctx.stroke();
  ctx.fillStyle='#b0bbc8';ctx.fillText(String(xm),px,PADT+H*S+7);
 }
 ctx.textAlign='right';ctx.textBaseline='middle';
 for(let ym=Math.ceil(oy);ym<=oy+H*res+1e-9;ym++){
  const py=PADT+(oy+H*res-ym)/res*S;
  ctx.strokeStyle='rgba(60,80,95,.38)';ctx.beginPath();ctx.moveTo(PADL,py);ctx.lineTo(PADL+W*S,py);ctx.stroke();
  ctx.fillStyle='#b0bbc8';ctx.fillText(String(ym),PADL-7,py);
 }
 ctx.fillStyle='#d7dee7';ctx.textAlign='center';ctx.textBaseline='alphabetic';ctx.font='12px sans-serif';
 ctx.fillText('map x [m]',PADL+W*S/2,cv.height-4);
 if(!state)return;
 // A* preview legs
 for(const leg of (state.legs||[])){
  if(!leg.path||leg.path.length<2)continue;
  ctx.strokeStyle=leg.ok?'#20e585':'#ff4646';ctx.lineWidth=2.2;ctx.lineJoin='round';ctx.beginPath();
  leg.path.forEach((p,i)=>{const px=PADL+(p[0]-ox)/res*S,py=PADT+(oy+H*res-p[1])/res*S;i?ctx.lineTo(px,py):ctx.moveTo(px,py)});ctx.stroke();
 }
 // points
 state.waypoints.forEach((p,i)=>{
  const px=PADL+(p.x-ox)/res*S,py=PADT+(oy+H*res-p.y)/res*S;
  const fill=p.kind==='turn'?'#ffb020':p.kind==='start'?'#18c980':'#2e9bff';
  ctx.beginPath();ctx.arc(px,py,7.5,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();ctx.lineWidth=1.6;ctx.strokeStyle='#071015';ctx.stroke();
  ctx.font='bold 12px sans-serif';ctx.textAlign='left';ctx.textBaseline='bottom';ctx.fillStyle='#17202a';
  ctx.lineWidth=3;ctx.strokeStyle='rgba(255,255,255,.9)';ctx.strokeText(p.name+' '+p.kind,px+9,py-5);ctx.fillText(p.name+' '+p.kind,px+9,py-5);
 });
}
function worldFromEvent(e){
 const rc=cv.getBoundingClientRect();const cx=(e.clientX-rc.left)*cv.width/rc.width;const cy=(e.clientY-rc.top)*cv.height/rc.height;
 const px=cx-PADL,py=cy-PADT;if(px<0||py<0||px>=W*S||py>=H*S)return null;
 return {x:ox+px/S*res,y:oy+(H-py/S)*res};
}
function showMessage(text,ok=true){msg.textContent=text;msg.className=ok?'ok':'err';}
function render(){
 redraw();
 const ps=(state.waypoints||[]);
 const total=(state.legs||[]).filter(l=>l.ok).reduce((a,l)=>a+l.length_m,0);
 document.getElementById('summary').innerHTML=`<div class="row"><span>地图</span><b>${W}×${H} @ ${res} m</b></div>`+
 `<div class="row"><span>origin</span><span>[${ox}, ${oy}]</span></div>`+
 `<div class="row"><span>loop</span><b>${state.loop}</b></div>`+
 `<div class="row"><span>转角判定阈值</span><b>${state.turn_threshold_deg}°</b></div>`+
 `<div class="row"><span>过程点数</span><b>${ps.length}</b></div>`+
 `<div class="row"><span>A* 总长</span><b>${total.toFixed(3)} m</b></div>`+
 `<div class="row"><span>吸附半径</span><span>${state.snap_radius} m</span></div>`;
 document.getElementById('points').innerHTML=ps.length?`<table><tr><th>点</th><th>类型</th><th>x / y [m]</th><th>转向角</th><th>净距</th></tr>`+
 ps.map(p=>`<tr><td><b>${p.name}</b></td><td><span class="pill ${p.kind}">${p.kind}</span></td><td>${(+p.x).toFixed(3)} / ${(+p.y).toFixed(3)}</td><td>${p.turn_deg==null?'—':(+p.turn_deg).toFixed(1)+'°'}</td><td>${(+p.clearance_m).toFixed(2)}m</td></tr>`).join('')+`</table>`:'<span style="color:#99a">还没有点。先点起点，再依次点每个转弯处。</span>';
 document.getElementById('legs').innerHTML=(state.legs||[]).length?`<table><tr><th>段</th><th>结果</th><th>规划长度</th><th>点数</th></tr>`+
 state.legs.map(l=>`<tr><td>${l.from}→${l.to}</td><td style="color:${l.ok?'#75e6a5':'#ff7b7b'}">${l.ok?'OK':'失败'}</td><td>${l.ok?l.length_m.toFixed(3)+'m':'—'}</td><td>${l.ok?l.points:'—'}</td></tr>`).join('')+`</table>`:'<span style="color:#99a">至少2个点后显示 A* 校验。</span>';
 document.getElementById('undoBtn').disabled=!ps.length||busy;document.getElementById('clearBtn').disabled=!ps.length||busy;
}
async function api(path,body){
 if(busy)return;busy=true;try{
  const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});
  const j=await r.json();state=j;
  showMessage(j.message||'',j.ok===true);render();
  if(j.ok===true && j.saved===true){document.getElementById('saveBtn').disabled=true;}
 }catch(e){showMessage('请求失败: '+e,false)}finally{busy=false;if(state)render();}
}
cv.addEventListener('click',e=>{if(!state||state.saved)return;const p=worldFromEvent(e);if(!p){showMessage('点击在地图外',false);return}api('/api/add',{x:p.x,y:p.y})});
document.getElementById('undoBtn').onclick=()=>api('/api/undo');
document.getElementById('clearBtn').onclick=()=>api('/api/clear');
document.getElementById('saveBtn').onclick=()=>api('/api/save');
window.addEventListener('keydown',e=>{
 if(e.target.tagName==='INPUT')return;const k=e.key.toLowerCase();
 if(k==='z'||e.key==='Backspace'){e.preventDefault();if(state&&state.waypoints.length&&!state.saved)api('/api/undo')}
 else if(k==='c'){if(state&&state.waypoints.length&&!state.saved)api('/api/clear')}
 else if(k==='s'){e.preventDefault();if(state&&!state.saved&&state.waypoints.length>=2)api('/api/save')}
});
fetch('/api/state').then(r=>r.json()).then(j=>{state=j;showMessage('请按顺序点击巡检过程点（第一个点为起点，loop 时最后自动回到它）。',true);render()});
</script></body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description="交互式标定 ROS 地图上的巡检过程点（本地浏览器 UI）")
    ap.add_argument("--map", required=True, help="maps/my_map_auto.yaml")
    ap.add_argument("--out", default=str(ROOT / "maps" / "my_waypoints.yaml"))
    ap.add_argument("--loop", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--turn-threshold-deg", type=float, default=30.0)
    ap.add_argument("--snap-radius", type=float, default=0.12,
                    help="点击落在不安全处时，在附近半径内吸附到最近安全格；0=关闭。安全区点击只吸附到本格中心")
    ap.add_argument("--robot-radius", type=float, default=DEFAULT_ROBOT_RADIUS)
    ap.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    state = AnnotationState(args.map, args.out, args.loop, args.turn_threshold_deg,
                            args.snap_radius, args.robot_radius, args.margin)
    occ_up = state.occ[::-1, :]
    # Raw top-down bytes: 0 free,1 occupied,2 unknown,3 unused.
    display = np.full(state.occ.shape, 2, dtype=np.uint8)
    display[state.occ == 0] = 0
    display[state.occ == 1] = 1
    data = {"width": int(state.occ.shape[1]), "height": int(state.occ.shape[0]),
            "resolution": state.info["resolution"], "origin": state.info["origin"][:2],
            "occ_b64": base64.b64encode(display.tobytes()).decode("ascii"),
            "grid": state.grid.grid[::-1, :].astype(int).ravel().tolist()}
    html = HTML.replace("__ANNOTATION_DATA__", json.dumps(data).replace("</", "<\\/"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass
        def _send(self, code, body, content_type):
            raw = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)
        def _json(self, payload, code=200):
            self._send(code, json.dumps(payload, ensure_ascii=False), "application/json; charset=utf-8")
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, html, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._json(state.payload(message="ready"))
            else:
                self._send(404, "not found", "text/plain")
        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if n > 1000000:
                    raise ValueError("body too large")
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/add":
                    payload, code = state.add(body["x"], body["y"])
                elif self.path == "/api/undo":
                    payload, code = state.undo()
                elif self.path == "/api/clear":
                    payload, code = state.clear()
                elif self.path == "/api/save":
                    payload, code = state.save()
                    if code == 200:
                        threading.Timer(0.6, server.shutdown).start()
                else:
                    payload, code = {"ok": False, "message": "unknown endpoint"}, 404
                self._json(payload, code)
            except Exception as exc:
                self._json({"ok": False, "message": f"{type(exc).__name__}: {exc}"}, 400)

    server = None
    port = args.port
    while server is None:
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        except OSError:
            port += 1
            if port > args.port + 20:
                raise
    url = f"http://127.0.0.1:{port}/"
    print(f"[annotate] map={state.map_yaml}", flush=True)
    print(f"[annotate] 安全膨胀半径={state.grid.inflation_radius:.4f} m；世界坐标输出={state.out_path}", flush=True)
    print(f"[annotate] 浏览器打开: {url}", flush=True)
    print("[annotate] 左键按顺序点过程点；Z/Backspace 撤销；C 清空；S 或页面按钮保存。", flush=True)
    print("[annotate] 保存成功后本地服务会自动退出；也可在本终端 Ctrl+C 放弃。", flush=True)
    if not args.no_browser:
        try:
            webbrowser.open(url, new=2)
        except Exception:
            pass
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\n[annotate] 已取消，未保存。", flush=True)
        return 1
    finally:
        server.server_close()
    if state.saved:
        print(f"[annotate] 已保存 {state.out_path}（{len(state.points)} 个过程点）", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
