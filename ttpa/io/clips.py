"""Per-point clip extraction for the verification UI."""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..schema import Segment, Workspace


def clip_path(ws: Workspace, seg_index: int) -> Path:
    return ws.clips_dir / f"point_{seg_index:04d}.mp4"


def extract_clip(video_path: str, seg: Segment, out_path: Path,
                 pad: float = 0.4, overwrite: bool = False) -> Path:
    """Fast, seekable clip around one rally (re-encoded for exact cuts +
    browser compatibility)."""
    if out_path.exists() and not overwrite:
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = max(0.0, seg.t_start - pad)
    dur = seg.t_end - seg.t_start + 2 * pad
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-ss", f"{t0:.3f}", "-i", str(video_path), "-t", f"{dur:.3f}",
        "-vf", "scale=854:-2",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
        "-c:a", "aac", "-b:a", "64k",
        "-movflags", "+faststart",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_path


def extract_all_clips(video_path: str, segments: list[Segment],
                      ws: Workspace, progress=None) -> None:
    for i, seg in enumerate(segments):
        extract_clip(video_path, seg, clip_path(ws, seg.index))
        if progress:
            progress((i + 1) / len(segments))
