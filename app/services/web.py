import os
import time

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from services.config import settings
from services.unified_pipeline import MODES, UnifiedWorker


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
# IMAGES_DIR = os.path.join(BASE_DIR, "data", "images")  # moved to static/images/


CAPTURE_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Crop capture</title>
<style>
 body{background:#111;color:#eee;font-family:sans-serif;text-align:center}
 img{max-width:90%;border:2px solid #444}
 button{font-size:1.4em;margin:6px;padding:10px 22px;border-radius:8px;border:0;cursor:pointer}
 #st{font-size:1.6em;margin:10px;min-height:1.6em}
 table{margin:8px auto;border-collapse:collapse} td,th{padding:4px 14px;border:1px solid #444}
</style></head><body>
<h2>Capture of labeled crops</h2>
<p>Press a class, you have 3 s to place your hand with the antenna and it records for 30 s.
Move your hand (position, angle, distance) while recording.</p>
<div id="st">stopped</div>
<div>
 <button onclick="go('A')">A</button><button onclick="go('B')">B</button>
 <button onclick="go('C')">C</button><button onclick="go('D')">D</button>
 <button onclick="go('E')">E (empty hand)</button>
 <button onclick="stop()" style="background:#a33;color:#fff">Stop</button>
</div>
<table><tr><th>A</th><th>B</th><th>C</th><th>D</th><th>E</th></tr>
<tr id="cnt"><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr></table>
<img src="/video_feed" alt="video">
<script>
function go(l){fetch('/api/capture',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({label:l,delay:3,duration:30})});}
function stop(){fetch('/api/capture/stop',{method:'POST'});}
function poll(){fetch('/api/capture').then(r=>r.json()).then(s=>{
 var t=s.state==='stopped'?'stopped':(s.state==='waiting'?'Place your hand ('+s.label+') in '+s.remaining+' s'
   :'RECORDING '+s.label+' - '+s.remaining+' s left');
 document.getElementById('st').textContent=t;
 document.getElementById('st').style.color=s.state==='recording'?'#4f4':'#eee';
 var c=document.getElementById('cnt').children, k=['A','B','C','D','E'];
 for(var i=0;i<5;i++)c[i].textContent=s.counts[k[i]];
});}
setInterval(poll,500);poll();
</script></body></html>"""


def create_app():
    app = FastAPI(title="Kria KV260 MediaPipe Hands")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    # Category images now served from /static/images/ (no extra mount needed)
    templates = Jinja2Templates(directory=TEMPLATES_DIR)

    worker = UnifiedWorker(settings)

    app.state.worker = worker
    app.state.templates = templates

    @app.on_event("startup")
    def startup_event():
        app.state.worker.start()

    @app.on_event("shutdown")
    def shutdown_event():
        app.state.worker.stop()

    # -----------------------------------------------------------------------
    # Main (and only) view
    # -----------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        models = app.state.worker.list_models()
        current = app.state.worker.classifier.model_path
        # Modern Starlette signature: (request, name, context).
        # The old one (name, context-with-request) was removed in Starlette 1.x and
        # caused "TypeError: unhashable type: 'dict'" when rendering.
        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "title": "Kria KV260 MediaPipe Hands",
                "models": models,
                "current_model": current,
                "current_mode": app.state.worker.mode,
            },
        )

    # -----------------------------------------------------------------------
    # Video feed (single MJPEG stream)
    # -----------------------------------------------------------------------

    @app.get("/video_feed")
    def video_feed():
        def generate():
            boundary = b"--frame\r\n"
            content_type = b"Content-Type: image/jpeg\r\n\r\n"
            last = None
            while True:
                frame = app.state.worker.get_latest_jpeg()
                if frame is None or frame is last:   # do not resend the same frame
                    time.sleep(0.02)
                    continue
                last = frame
                yield boundary + content_type + frame + b"\r\n"

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # -----------------------------------------------------------------------
    # Crop debug feed (MJPEG stream of hand crops — detection mode)
    # -----------------------------------------------------------------------

    @app.get("/crop_feed")
    def crop_feed():
        def generate():
            boundary = b"--frame\r\n"
            content_type = b"Content-Type: image/jpeg\r\n\r\n"
            last = None
            while True:
                frame = app.state.worker.get_latest_crop_jpeg()
                if frame is None or frame is last:   # do not resend the same frame
                    time.sleep(0.02)
                    continue
                last = frame
                yield boundary + content_type + frame + b"\r\n"

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # -----------------------------------------------------------------------
    # Clean video feed (no overlays — for demo mode)
    # -----------------------------------------------------------------------

    @app.get("/video_feed_clean")
    def video_feed_clean():
        def generate():
            boundary = b"--frame\r\n"
            content_type = b"Content-Type: image/jpeg\r\n\r\n"
            last = None
            while True:
                frame = app.state.worker.get_latest_clean_jpeg()
                if frame is None or frame is last:   # do not resend the same frame
                    time.sleep(0.02)
                    continue
                last = frame
                yield boundary + content_type + frame + b"\r\n"

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # -----------------------------------------------------------------------
    # API
    # -----------------------------------------------------------------------

    @app.get("/healthz")
    def healthz():
        status = app.state.worker.get_status()
        return {"ok": True, "vision": status.get("ok", False)}

    @app.get("/api/status")
    def api_status():
        return JSONResponse(app.state.worker.get_status())

    @app.get("/api/mode")
    def api_get_mode():
        return JSONResponse({"mode": app.state.worker.mode})

    @app.post("/api/mode")
    async def api_set_mode(request: Request):
        body = await request.json()
        mode = body.get("mode", "")
        if mode not in MODES:
            return JSONResponse(
                {"error": "Invalid mode %r, must be one of %s" % (mode, MODES)},
                status_code=400,
            )
        app.state.worker.set_mode(mode)
        return JSONResponse({"ok": True, "mode": mode})

    @app.get("/api/models")
    def api_models():
        models = app.state.worker.list_models()
        current = app.state.worker.classifier.model_path
        return JSONResponse({"models": models, "current": current})

    @app.post("/api/models/select")
    async def api_select_model(request: Request):
        body = await request.json()
        model_path = body.get("path", "")
        if not model_path or not os.path.isfile(model_path):
            return JSONResponse(
                {"error": "Invalid model path"}, status_code=400
            )
        try:
            app.state.worker.select_model(model_path)
            return JSONResponse({"ok": True, "path": model_path})
        except Exception as exc:
            return JSONResponse(
                {"error": str(exc)}, status_code=500
            )

    # -----------------------------------------------------------------------
    # Labeled crop capture (/capture page)
    # -----------------------------------------------------------------------

    @app.get("/capture", response_class=HTMLResponse)
    def capture_page():
        return HTMLResponse(CAPTURE_HTML)

    @app.get("/api/capture")
    def api_capture_status():
        return JSONResponse(app.state.worker.capture_status())

    @app.post("/api/capture")
    async def api_capture_start(request: Request):
        body = await request.json()
        try:
            app.state.worker.start_capture(
                str(body.get("label", "")),
                delay=float(body.get("delay", 3)),
                duration=float(body.get("duration", 30)),
            )
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"ok": True})

    @app.post("/api/capture/stop")
    def api_capture_stop():
        app.state.worker.stop_capture()
        return JSONResponse({"ok": True})

    @app.get("/api/pause")
    def api_get_pause():
        return JSONResponse({"paused": app.state.worker.paused})

    @app.post("/api/pause")
    async def api_set_pause(request: Request):
        body = await request.json()
        paused = bool(body.get("paused", False))
        app.state.worker.set_paused(paused)
        return JSONResponse({"ok": True, "paused": paused})

    @app.get("/api/crop_box")
    def api_get_crop_box():
        return JSONResponse({"enabled": app.state.worker.draw_crop_box})

    @app.post("/api/crop_box")
    async def api_set_crop_box(request: Request):
        body = await request.json()
        enabled = bool(body.get("enabled", False))
        app.state.worker.set_draw_crop_box(enabled)
        return JSONResponse({"ok": True, "enabled": enabled})

    return app


app = create_app()
