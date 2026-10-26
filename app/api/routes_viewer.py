from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

VIEWER_HTML = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ALPR 6-Camera Viewer</title><style>
body{margin:0;background:#111;color:#eee;font-family:system-ui}header{padding:10px 16px;background:#1c1c1c}
#grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;padding:8px}
.card{background:#222;border:1px solid #444;min-height:220px}.head{display:flex;justify-content:space-between;padding:7px 9px}
.media{position:relative;aspect-ratio:16/9;background:#080808;display:grid;place-items:center}.media img{width:100%;height:100%;object-fit:contain}
.placeholder{position:absolute;color:#aaa}.meta{padding:6px 9px;font-size:13px;color:#bbb}.online{color:#55df76}.offline{color:#ff6868}.connecting{color:#ffcc65}
@media(max-width:900px){#grid{grid-template-columns:repeat(2,minmax(0,1fr))}}@media(max-width:560px){#grid{grid-template-columns:1fr}}
</style></head><body><header><b>Shared YOLO — annotated inference frames</b> <small>(không phải live overlay)</small></header>
<main id="grid"></main><script>
const grid=document.getElementById('grid'); const cards=new Map();
function card(c){const el=document.createElement('section');el.className='card';el.innerHTML=`<div class="head"><b>${c.camera_id}</b><span class="state"></span></div><div class="media"><span class="placeholder">Đang chờ frame inference…</span><img alt="${c.camera_id}"></div><div class="meta"></div>`;grid.appendChild(el);cards.set(c.camera_id,el);el.querySelector('img').src=`/cameras/${c.camera_id}/stream`;return el}
async function refresh(){try{const data=await fetch('/cameras',{cache:'no-store'}).then(r=>r.json());for(const c of data){const el=cards.get(c.camera_id)||card(c);const state=el.querySelector('.state'),img=el.querySelector('img'),ph=el.querySelector('.placeholder');state.textContent=c.state;state.className='state '+c.state;const visible=c.online&&c.annotated_fresh;img.style.visibility=visible?'visible':'hidden';ph.style.display=visible?'none':'block';ph.textContent=c.online?'Đang chờ frame inference…':'Camera '+c.state;el.querySelector('.meta').textContent=`source=${c.source_type} | AI FPS=${c.ai_fps.toFixed(2)} | detections=${c.detections} | frame=${c.annotated_frame_seq??'-'} | latency=${c.inference_latency_ms?.toFixed(0)??'-'} ms | ${c.annotated_at??'-'}`}}catch(e){console.error(e)}}
refresh();setInterval(refresh,1000);
</script></body></html>"""


@router.get("/viewer", response_class=HTMLResponse)
def viewer():
    return VIEWER_HTML
