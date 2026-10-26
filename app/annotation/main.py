"""Standalone local annotation web application; it never starts the realtime pipeline."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse

from app.annotation.store import AnnotationStore, AnnotationUpdate

DATASET = Path("data/debug/rtsp_quality_step6")


def create_annotation_app(dataset_dir: Path = DATASET, *, manifest: Path | None = None,
                          ground_truth: Path | None = None) -> FastAPI:
    store = AnnotationStore(dataset_dir, manifest=manifest, ground_truth=ground_truth)
    app = FastAPI(title="ALPR Ground Truth Annotation")
    app.state.annotations = store

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTML

    @app.get("/api/frames")
    def frames(camera_id: str | None = None):
        return store.list_frames(camera_id)

    @app.get("/api/progress")
    def progress():
        return store.progress()

    @app.get("/api/images/{raw_image}")
    def image(raw_image: str):
        try:
            return FileResponse(store.image_path(raw_image), media_type="image/jpeg")
        except KeyError:
            raise HTTPException(404, "Image not found")

    @app.get("/api/predictions/{raw_image}")
    def predictions(raw_image: str, image_size: int = Query(960), confidence: float = Query(.25)):
        try:
            store.get(raw_image)
        except KeyError:
            raise HTTPException(404, "Frame not found")
        return store.predictions(raw_image, image_size, confidence)

    @app.put("/api/annotations/{raw_image}")
    def save(raw_image: str, update: AnnotationUpdate):
        try:
            return store.save(raw_image, update)
        except KeyError:
            raise HTTPException(404, "Frame not found")
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        except OSError:
            raise HTTPException(500, "Save failed; previous labels retained. Retry saving.")

    return app


app = create_annotation_app()


HTML = r'''<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>ALPR Ground Truth</title>
<style>body{font:14px system-ui;margin:0;background:#111;color:#eee}header,footer{padding:10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap}canvas{display:block;max-width:100%;max-height:78vh;margin:auto;background:#222;cursor:crosshair;touch-action:none}button,select,input{padding:7px}.active{background:#2b8;color:#000}#wrap{position:relative;text-align:center}.danger{background:#b33;color:white}</style></head>
<body><header><select id="camera" aria-label="Camera"></select><button id="prev">◀ Trước</button><span id="position"></span><button id="next">Tiếp ▶</button><span id="progress"></span>
<label><input id="overlay" type="checkbox"> Prediction</label><select id="profile"><option value="960,.25">960/.25</option><option value="1280,.10">1280/.10</option><option value="1600,.10">1600/.10</option></select></header>
<div id="cameraProgress" aria-live="polite"></div><div id="wrap"><canvas id="canvas"></canvas></div>
<footer><button id="unlabeled">Chưa gán</button><button id="noPlate">Không có biển</button><button id="labeled">Đã gán box</button><button id="delete" class="danger">Xóa box chọn</button><button id="save">Lưu (Ctrl+S)</button><span id="message"></span></footer>
<script>
const c=document.querySelector('#canvas'),ctx=c.getContext('2d'),img=new Image();let frames=[],idx=0,boxes=[],selected=-1,start=null,mode='draw',pred=[],dirty=false,loading=false;
const q=s=>document.querySelector(s);
function point(e){const r=c.getBoundingClientRect();return{x:Math.max(0,Math.min(c.width,(e.clientX-r.left)*c.width/r.width)),y:Math.max(0,Math.min(c.height,(e.clientY-r.top)*c.height/r.height))}}
function draw(){ctx.drawImage(img,0,0);pred.forEach(d=>stroke(d.bbox,'#ff0',1));boxes.forEach((b,i)=>{stroke(b,i===selected?'#0ff':'#0f0',3);if(i===selected)[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]].forEach(p=>{ctx.fillStyle='#0ff';ctx.fillRect(p[0]-6,p[1]-6,12,12)})});}
function stroke(b,color,w){ctx.strokeStyle=color;ctx.lineWidth=w;ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1])}
async function load(){loading=true;dirty=false;const f=frames[idx];boxes=f.plate_boxes.map(x=>[...x]);selected=-1;pred=[];q('#position').textContent=`${idx+1}/${frames.length} ${f.raw_image} [${f.status}]`;img.onload=async()=>{c.width=img.naturalWidth;c.height=img.naturalHeight;loading=false;draw();if(q('#overlay').checked)await loadPred()};img.onerror=()=>{loading=false;q('#message').textContent='Kh?ng t?i ???c ?nh';};img.src=`/api/images/${encodeURIComponent(f.raw_image)}?v=${Date.now()}`;await refreshProgress()}
async function loadPred(){const name=frames[idx].raw_image,[s,cf]=q('#profile').value.split(',');const data=await fetch(`/api/predictions/${encodeURIComponent(name)}?image_size=${s}&confidence=${cf}`).then(r=>r.json());if(name===frames[idx].raw_image&&q('#overlay').checked){pred=data;draw()}}
function canLeave(){return !loading&&(!dirty||confirm('Nh?n ch?a l?u. B? thay ??i?'))}
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=''}};
function hit(p){for(let i=boxes.length-1;i>=0;i--){const b=boxes[i];if(p.x>=b[0]&&p.x<=b[2]&&p.y>=b[1]&&p.y<=b[3])return i}return-1}
function corner(p,b){const cs=[[b[0],b[1]],[b[2],b[1]],[b[2],b[3]],[b[0],b[3]]];return cs.findIndex(x=>Math.abs(p.x-x[0])<15&&Math.abs(p.y-x[1])<15)}
c.onpointerdown=e=>{if(loading||!img.complete)return;dirty=true;const p=point(e),h=hit(p);start=p;selected=h;if(h>=0){start.box=[...boxes[h]];start.corner=corner(p,boxes[h]);mode=start.corner>=0?'resize':'move'}else{mode='draw';boxes.push([p.x,p.y,p.x,p.y]);selected=boxes.length-1}c.setPointerCapture(e.pointerId);draw()};
c.onpointermove=e=>{if(!start)return;const p=point(e);if(mode==='draw')boxes[selected]=[Math.min(start.x,p.x),Math.min(start.y,p.y),Math.max(start.x,p.x),Math.max(start.y,p.y)];else if(mode==='resize'){const b=[...start.box],opposite=[[b[2],b[3]],[b[0],b[3]],[b[0],b[1]],[b[2],b[1]]][start.corner];boxes[selected]=[Math.max(0,Math.min(p.x,opposite[0])),Math.max(0,Math.min(p.y,opposite[1])),Math.min(c.width,Math.max(p.x,opposite[0])),Math.min(c.height,Math.max(p.y,opposite[1]))]}else{const b=start.box,dx=p.x-start.x,dy=p.y-start.y,w=b[2]-b[0],h=b[3]-b[1],x=Math.max(0,Math.min(c.width-w,b[0]+dx)),y=Math.max(0,Math.min(c.height-h,b[1]+dy));boxes[selected]=[x,y,x+w,y+h]}draw()};
c.onpointerup=()=>{if(selected>=0&&(boxes[selected][2]-boxes[selected][0]<2||boxes[selected][3]-boxes[selected][1]<2))boxes.splice(selected,1);start=null;draw()};
q('#delete').onclick=()=>{if(loading)return;if(selected>=0){dirty=true;boxes.splice(selected,1);}selected=-1;draw()};q('#prev').onclick=()=>{if(!canLeave())return;idx=Math.max(0,idx-1);load()};q('#next').onclick=()=>{if(!canLeave())return;idx=Math.min(frames.length-1,idx+1);load()};
async function save(status){if(loading)return;if(status==='labeled'&&!boxes.length){q('#message').textContent='C?n ?t nh?t m?t box';return}const f=frames[idx],savedBoxes=status==='labeled'?boxes:[];loading=true;try{const r=await fetch(`/api/annotations/${encodeURIComponent(f.raw_image)}`,{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({status,scene_tags:f.scene_tags||[],plate_boxes:savedBoxes})});if(!r.ok)throw Error(await r.text());frames[idx]=await r.json();dirty=false;q('#message').textContent='?? l?u';await load()}catch(e){loading=false;q('#message').textContent='L?u th?t b?i: '+e.message}}
q('#save').onclick=()=>save(boxes.length?'labeled':frames[idx].status==='no_plate'?'no_plate':'unlabeled');q('#unlabeled').onclick=()=>save('unlabeled');q('#noPlate').onclick=()=>save('no_plate');q('#labeled').onclick=()=>save('labeled');
q('#overlay').onchange=()=>q('#overlay').checked?loadPred():(pred=[],draw());q('#profile').onchange=()=>{if(q('#overlay').checked)loadPred()};
async function refreshProgress(){const p=await fetch('/api/progress').then(r=>r.json());q('#cameraProgress').textContent=Object.entries(p.cameras).map(([id,v])=>`${id}: ${v.completed}/${v.total}`).join(' | ');q('#progress').textContent=`Đã xong ${p.completed}/${p.total}, còn ${p.remaining}`}
let currentCamera='';async function init(){const all=await fetch('/api/frames').then(r=>r.json()),ids=[...new Set(all.map(x=>x.camera_id))];q('#camera').innerHTML='<option value="">Tất cả camera</option>'+ids.map(x=>`<option>${x}</option>`).join('');async function filter(){if(!canLeave()){q('#camera').value=currentCamera;return}currentCamera=q('#camera').value;frames=await fetch('/api/frames'+(q('#camera').value?'?camera_id='+q('#camera').value:'')).then(r=>r.json());idx=0;load()}q('#camera').onchange=filter;frames=all;load()}document.onkeydown=e=>{if(e.ctrlKey&&e.key==='s'){e.preventDefault();q('#save').click()}else if(e.key==='Delete')q('#delete').click()};init();
</script></body></html>'''
