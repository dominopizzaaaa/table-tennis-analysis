"""Optional pose/kinematics signal: which side swung last?

Uses MediaPipe Pose if installed (``pip install ttpa[pose]``); otherwise
every call degrades to "no evidence" and the rest of the pipeline carries
on.  We only extract one robust scalar per rally ending: comparative wrist
speed of the near vs far player in the final second, which votes on who
hit the last ball.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

try:  # pragma: no cover - optional dependency
    import mediapipe as mp
    _POSE_AVAILABLE = True
except Exception:  # pragma: no cover
    mp = None
    _POSE_AVAILABLE = False


def pose_available() -> bool:
    return _POSE_AVAILABLE


@dataclass
class LastHitterVote:
    p_near_last_hitter: float   # 0.5 = no information
    detail: dict


def last_hitter_vote(video_path: str, t_end: float, table_mid_y: float,
                     window_s: float = 1.2, fps: float = 10.0) -> Optional[LastHitterVote]:
    """Estimate who swung in the final ``window_s`` before ``t_end``.

    ``table_mid_y``: image-space y of the net line; people above it are the
    far player, below it the near player (behind-the-table framing).
    """
    if not _POSE_AVAILABLE:
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0)
    t0 = max(0.0, t_end - window_s)
    speeds = {"near": [], "far": []}
    prev_wrists: dict[str, tuple[float, float]] = {}
    try:
        t = t0
        while t <= t_end:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                for wrist_idx in (15, 16):  # left/right wrist
                    w = lm[wrist_idx]
                    if w.visibility < 0.3:
                        continue
                    side = "far" if w.y * frame.shape[0] < table_mid_y else "near"
                    key = f"{side}_{wrist_idx}"
                    if key in prev_wrists:
                        px, py = prev_wrists[key]
                        speeds[side].append(float(np.hypot(w.x - px, w.y - py)))
                    prev_wrists[key] = (w.x, w.y)
            t += 1.0 / fps
    finally:
        cap.release()
        pose.close()
    near = max(speeds["near"]) if speeds["near"] else 0.0
    far = max(speeds["far"]) if speeds["far"] else 0.0
    total = near + far
    if total <= 1e-6:
        return None
    # squash toward 0.5: pose from a single camera is weak evidence
    raw = near / total
    p = 0.5 + 0.5 * (raw - 0.5)
    return LastHitterVote(p_near_last_hitter=p,
                          detail={"near_speed": near, "far_speed": far})
