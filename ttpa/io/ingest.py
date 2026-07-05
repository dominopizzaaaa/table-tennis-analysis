"""Video ingest: probe metadata, stage the workspace, extract audio."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from ..schema import MatchMeta, Workspace


def probe_video(path: str) -> dict:
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return json.loads(out)


def ingest(video_path: str, match_dir: str, match_id: str | None = None,
           player_near: str = "Near player", player_far: str = "Far player",
           best_of: int = 5, copy_video: bool = False,
           sample_rate: int = 32000) -> MatchMeta:
    video_path = str(Path(video_path).resolve())
    ws = Workspace(match_dir).ensure()

    info = probe_video(video_path)
    vstream = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if vstream is None:
        raise ValueError(f"no video stream in {video_path}")
    fps = 30.0
    if vstream.get("avg_frame_rate") and vstream["avg_frame_rate"] != "0/0":
        num, den = vstream["avg_frame_rate"].split("/")
        if float(den):
            fps = float(num) / float(den)
    duration = float(info.get("format", {}).get("duration", 0.0))

    stored = video_path
    if copy_video:
        dest = ws.root / ("source" + Path(video_path).suffix)
        shutil.copy2(video_path, dest)
        stored = str(dest)

    meta = MatchMeta(
        match_id=match_id or Path(match_dir).name,
        video_path=stored,
        fps=fps,
        duration=duration,
        width=int(vstream.get("width", 0)),
        height=int(vstream.get("height", 0)),
        player_near=player_near,
        player_far=player_far,
        best_of=best_of,
    )
    ws.save_meta(meta)

    # audio for click detection
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", video_path,
           "-map", "a:0", "-ac", "1", "-ar", str(sample_rate),
           str(ws.audio_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    return meta
