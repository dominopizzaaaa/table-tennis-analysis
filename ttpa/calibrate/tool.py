"""Browser-based table calibration tool.

Serves one video frame; the user clicks the 4 table corners; we preview
the derived analysis regions and persist ``calibration.json``.
"""

from __future__ import annotations

import importlib.resources
from pathlib import Path

import cv2
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from ..schema import Workspace
from .regions import build_calibration


def grab_frame(video_path: str, t: float):
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_MSEC, 0)
            ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read a frame from {video_path}")
        return frame
    finally:
        cap.release()


def create_app(match_dir: str) -> FastAPI:
    ws = Workspace(match_dir)
    meta = ws.load_meta()
    default_t = meta.duration * 0.25 if meta.duration else 30.0

    app = FastAPI(title="ttpa calibration")

    @app.get("/", response_class=HTMLResponse)
    def index(t: float | None = None):
        html = (importlib.resources.files("ttpa.web") / "calibrate.html").read_text()
        query = f"?t={t}" if t is not None else ""
        return html.replace("{QUERY}", query)

    @app.get("/frame.jpg")
    def frame(t: float | None = None):
        img = grab_frame(meta.video_path, t if t is not None else default_t)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return Response(content=buf.tobytes(), media_type="image/jpeg")

    def _calib_from(body: dict):
        corners = [(float(x), float(y)) for x, y in body["corners"]]
        return build_calibration(corners, meta.width, meta.height,
                                 frame_time=float(body.get("t", default_t)))

    @app.post("/preview")
    async def preview(request: Request):
        calib = _calib_from(await request.json())
        return JSONResponse({"regions": calib.regions})

    @app.post("/save")
    async def save(request: Request):
        calib = _calib_from(await request.json())
        ws.calibration_path.write_text(calib.model_dump_json(indent=2))
        # motion cache is invalid once geometry changes
        if ws.motion_path.exists():
            ws.motion_path.unlink()
        return JSONResponse({"ok": True})

    return app


def run(match_dir: str, host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn
    print(f"Calibration UI: http://{host}:{port}/  "
          f"(add ?t=SECONDS to pick a different frame)")
    uvicorn.run(create_app(match_dir), host=host, port=port, log_level="warning")
