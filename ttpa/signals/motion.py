"""Frame-differencing activity in calibrated table regions.

We don't try to track the ball — from behind the table a 40 mm ball at
30 fps is unreliable.  Instead we measure *where motion happens*: activity
in the net band right before silence means a net error; activity beyond an
endline means the ball flew off; per-half table activity tells us which
side the last bounce was on.  Cheap, robust, and it degrades gracefully.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import MotionConfig
from ..schema import Calibration


@dataclass
class MotionTrack:
    times: np.ndarray                       # seconds, one per analysed frame
    activity: dict[str, np.ndarray]         # region name -> mean |diff| series

    def save(self, path: str) -> None:
        np.savez_compressed(path, times=self.times,
                            **{f"region_{k}": v for k, v in self.activity.items()})

    @classmethod
    def load(cls, path: str) -> "MotionTrack":
        data = np.load(path)
        activity = {k[len("region_"):]: data[k] for k in data.files
                    if k.startswith("region_")}
        return cls(times=data["times"], activity=activity)

    def window_mean(self, region: str, t0: float, t1: float) -> float:
        if region not in self.activity or len(self.times) == 0:
            return 0.0
        sel = (self.times >= t0) & (self.times <= t1)
        if not sel.any():
            return 0.0
        return float(self.activity[region][sel].mean())

    def window_max(self, region: str, t0: float, t1: float) -> float:
        if region not in self.activity or len(self.times) == 0:
            return 0.0
        sel = (self.times >= t0) & (self.times <= t1)
        if not sel.any():
            return 0.0
        return float(self.activity[region][sel].max())

    def quantile(self, region: str, q: float) -> float:
        if region not in self.activity or len(self.activity[region]) == 0:
            return 0.0
        return float(np.quantile(self.activity[region], q))


def _region_masks(calib: Calibration, w: int, h: int) -> dict[str, np.ndarray]:
    sx = w / calib.image_width
    sy = h / calib.image_height
    masks = {}
    for name, poly in calib.regions.items():
        pts = np.array([[x * sx, y * sy] for x, y in poly], dtype=np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)
        masks[name] = mask > 0
    return masks


def compute_motion(video_path: str, calib: Calibration,
                   cfg: MotionConfig | None = None,
                   progress=None) -> MotionTrack:
    cfg = cfg or MotionConfig()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, round(src_fps / cfg.analysis_fps))

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = cfg.analysis_width / max(src_w, 1)
    w = cfg.analysis_width
    h = max(1, int(src_h * scale))
    masks = _region_masks(calib, w, h)

    times: list[float] = []
    series: dict[str, list[float]] = {k: [] for k in masks}
    prev = None
    frame_idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if frame_idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            if cfg.diff_blur > 1:
                gray = cv2.GaussianBlur(gray, (cfg.diff_blur, cfg.diff_blur), 0)
            gray = gray.astype(np.float32)
            if prev is not None:
                diff = np.abs(gray - prev)
                t = frame_idx / src_fps
                times.append(t)
                for name, m in masks.items():
                    series[name].append(float(diff[m].mean()) if m.any() else 0.0)
            prev = gray
            if progress and n_total and frame_idx % (step * 200) == 0:
                progress(frame_idx / n_total)
        frame_idx += 1
    cap.release()

    return MotionTrack(
        times=np.array(times, dtype=np.float32),
        activity={k: np.array(v, dtype=np.float32) for k, v in series.items()},
    )
