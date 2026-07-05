"""Rally / point segmentation.

A rally is a dense train of ball-contact clicks; points are separated by
several seconds of click silence (retrieving the ball, toweling, serving
ritual).  We cluster clicks by gap, filter clusters by click count and
duration, and optionally gate on table-region motion so that applause,
coaching chatter or a dropped ball between points don't fabricate rallies.

Every candidate gets an ``is_point_score`` in [0,1] — the decoder treats
low-scoring segments as probably-null rather than dropping them, so a
borderline call is never fatal.
"""

from __future__ import annotations

import numpy as np

from ..config import SegmentConfig, ServeConfig
from ..schema import Segment
from ..signals.audio import ClickTrack
from ..signals.motion import MotionTrack


def _cluster_clicks(times: np.ndarray, max_gap: float) -> list[tuple[int, int]]:
    """Return [start_idx, end_idx) spans of click clusters."""
    if len(times) == 0:
        return []
    spans = []
    start = 0
    for i in range(1, len(times)):
        if times[i] - times[i - 1] > max_gap:
            spans.append((start, i))
            start = i
    spans.append((start, len(times)))
    return spans


def _is_point_score(n_clicks: int, duration: float, cfg: SegmentConfig,
                    motion_ok: bool) -> float:
    """Heuristic prior that a cluster is a scoring rally."""
    score = 1.0
    if n_clicks < cfg.min_clicks:
        score *= 0.25
    elif n_clicks == cfg.min_clicks:
        score *= 0.7
    if duration < cfg.min_duration_s:
        score *= 0.3
    if duration > cfg.max_duration_s:
        score *= 0.5
    if not motion_ok:
        score *= 0.35
    return max(0.02, min(1.0, score))


def estimate_strokes(click_times: list[float], serve_cfg: ServeConfig | None = None) -> int:
    """Rough stroke count from the click train.

    Clicks mix racket hits and table bounces.  A legal shot cycle is
    hit->bounce (~2 clicks); the serve is hit->bounce->bounce (~3).  So
    strokes ~= (clicks + 1) // 2, floored at 1.
    """
    n = len(click_times)
    if n <= 1:
        return 1
    return max(1, (n + 1) // 2)


def segment_rallies(clicks: ClickTrack,
                    motion: MotionTrack | None = None,
                    cfg: SegmentConfig | None = None) -> list[Segment]:
    cfg = cfg or SegmentConfig()
    times = np.asarray(clicks.times)
    strengths = np.asarray(clicks.strengths)

    motion_floor = None
    if motion is not None and cfg.motion_gate and "table" in motion.activity:
        motion_floor = motion.quantile("table", cfg.motion_gate_quantile)

    segments: list[Segment] = []
    for a, b in _cluster_clicks(times, cfg.max_click_gap_s):
        ct = times[a:b]
        cs = strengths[a:b] if len(strengths) else np.ones(b - a)
        span = float(ct[-1] - ct[0])
        n = len(ct)
        # discard clearly-nothing blips (single isolated click)
        if n < 2 and span < cfg.min_duration_s:
            continue
        t_start = max(0.0, float(ct[0]) - cfg.pre_roll_s)
        t_end = min(clicks.duration, float(ct[-1]) + cfg.post_roll_s)

        motion_ok = True
        if motion_floor is not None:
            motion_ok = motion.window_mean("table", float(ct[0]), float(ct[-1])) >= motion_floor

        segments.append(Segment(
            index=len(segments),
            t_start=t_start,
            t_end=t_end,
            click_times=[float(t) for t in ct],
            click_strengths=[float(s) for s in cs],
            est_strokes=estimate_strokes([float(t) for t in ct]),
            is_point_score=_is_point_score(n, span, cfg, motion_ok),
        ))

    # gaps between consecutive segments (used as game-boundary evidence)
    for i in range(len(segments)):
        if i + 1 < len(segments):
            segments[i].gap_after = max(0.0, segments[i + 1].t_start - segments[i].t_end)
        else:
            segments[i].gap_after = max(0.0, clicks.duration - segments[i].t_end)
    return segments
