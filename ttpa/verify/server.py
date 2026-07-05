"""Human-verification UI.

One keyboard-driven pass per match: the reviewer watches each point clip
(sorted by decoder confidence if they prefer), flips anything wrong, and
hits re-decode.  Corrections become *hard constraints* in the score
decoder, so fixing one low-confidence point often snaps several
neighbouring points into place for free.
"""

from __future__ import annotations

import importlib.resources
import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse

from ..config import PipelineConfig
from ..io.clips import clip_path, extract_clip
from ..pipeline import (load_decisions, load_segments, run_analytics,
                        run_decode)
from ..schema import Workspace


def create_app(match_dir: str, cfg: PipelineConfig | None = None) -> FastAPI:
    ws = Workspace(match_dir)
    cfg = cfg or PipelineConfig()
    meta = ws.load_meta()

    app = FastAPI(title="ttpa verify")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (importlib.resources.files("ttpa.web") / "verify.html").read_text()

    @app.get("/api/state")
    def state():
        decisions = load_decisions(ws)
        segments = {s.index: s for s in load_segments(ws)}
        pts = []
        for d in decisions:
            seg = segments.get(d.segment_index)
            pts.append({
                "segment_index": d.segment_index,
                "is_point": d.is_point,
                "winner": d.winner.value if d.winner else None,
                "winner_side": d.winner_side.value if d.winner_side else None,
                "ending": d.ending.value,
                "server": d.server.value if d.server else None,
                "game_index": d.game_index,
                "score_before": list(d.score_before),
                "confidence": d.confidence,
                "verified": d.verified,
                "is_ace": d.is_ace,
                "est_strokes": seg.est_strokes if seg else None,
                "t_start": seg.t_start if seg else 0,
                "t_end": seg.t_end if seg else 0,
            })
        analytics = (json.loads(ws.analytics_path.read_text())
                     if ws.analytics_path.exists() else {})
        return JSONResponse({
            "points": pts,
            "players": {"A": meta.player_near, "B": meta.player_far},
            "match_score": analytics.get("match_score", {"A": "?", "B": "?"}),
        })

    @app.get("/clips/{seg_index}")
    def clip(seg_index: int):
        path = clip_path(ws, seg_index)
        if not path.exists():
            segments = {s.index: s for s in load_segments(ws)}
            seg = segments.get(seg_index)
            if seg is None:
                raise HTTPException(404, "unknown segment")
            extract_clip(meta.video_path, seg, path)
        return FileResponse(path, media_type="video/mp4")

    @app.post("/api/points/{seg_index}")
    async def correct(seg_index: int, request: Request):
        patch = await request.json()
        corrections = {}
        if ws.corrections_path.exists():
            corrections = json.loads(ws.corrections_path.read_text())
        entry = corrections.get(str(seg_index), {})
        for key in ("winner_side", "ending", "is_point"):
            if key in patch:
                entry[key] = patch[key]
        if patch.get("is_point") is False:
            entry["is_point"] = False
        elif "winner_side" in patch:
            entry["is_point"] = True
        entry["confirmed"] = True
        corrections[str(seg_index)] = entry
        ws.corrections_path.write_text(json.dumps(corrections, indent=2))
        return JSONResponse({"ok": True, "entry": entry})

    @app.post("/api/redecode")
    def redecode():
        run_decode(ws, cfg)
        run_analytics(ws)
        return JSONResponse({"ok": True})

    @app.post("/api/recompute")
    def recompute():
        return JSONResponse({"ok": True, "analytics": run_analytics(ws)})

    return app


def run(match_dir: str, host: str = "127.0.0.1", port: int = 8766,
        cfg: PipelineConfig | None = None) -> None:
    import uvicorn
    print(f"Verification UI: http://{host}:{port}/")
    uvicorn.run(create_app(match_dir, cfg), host=host, port=port,
                log_level="warning")
