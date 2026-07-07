"""Audio-free rally detection from player-engagement motion.

When the soundtrack is missing or too muffled for click detection, rallies
are still visually unmistakable: BOTH players are simultaneously in
high-energy motion (stroke cycles, lateral footwork) in the zones where
they stand.  Between points at least one of them idles — toweling,
retrieving a ball, resetting position.

We z-score the frame-diff activity of the two player zones against their
own rolling baselines (robust to constant background motion like crowd),
take the *minimum* of the two — both must move for a rally — and apply
hysteresis thresholding with gap-closing.  The table region adds a small
bonus when available (ball streaks / arm reach over the table).

Output segments carry no click times; stroke counts fall back to a
duration-based estimate and ``is_point_score`` reflects engagement
strength and plausible duration.
"""

from __future__ import annotations

import numpy as np

from ..config import SegmentConfig
from ..schema import Segment
from ..signals.motion import MotionTrack


def _robust_z(x: np.ndarray, times: np.ndarray, baseline_s: float) -> np.ndarray:
    """z-score against a rolling low quantile so bursts stand out even when
    the zone has steady background motion (crowd, camera shimmer)."""
    if len(x) == 0:
        return x
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.1
    win = max(5, int(baseline_s / max(dt, 1e-3)) | 1)
    pad = win // 2
    xp = np.pad(x, pad, mode="edge")
    sw = np.lib.stride_tricks.sliding_window_view(xp, win)
    floor = np.quantile(sw, 0.3, axis=1)
    resid = x - floor
    mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
    return resid / (1.4826 * mad)


def engagement_signal(motion: MotionTrack, cfg: SegmentConfig) -> np.ndarray:
    """Combined both-players-active score per motion frame."""
    t = motion.times
    zn = _robust_z(motion.activity.get("near_player_zone", np.zeros(len(t))),
                   t, cfg.visual_baseline_s)
    zf = _robust_z(motion.activity.get("far_player_zone", np.zeros(len(t))),
                   t, cfg.visual_baseline_s)
    eng = np.minimum(zn, zf)
    if "table" in motion.activity:
        zt = _robust_z(motion.activity["table"], t, cfg.visual_baseline_s)
        eng = eng + 0.4 * np.clip(zt, 0, 4)
    # short smoothing so single-frame dropouts don't split rallies
    k = max(1, int(0.4 / max(float(np.median(np.diff(t))) if len(t) > 1 else 0.1, 1e-3)))
    if k > 1:
        eng = np.convolve(eng, np.ones(k) / k, mode="same")
    return eng


def segment_rallies_visual(motion: MotionTrack,
                           cfg: SegmentConfig | None = None) -> list[Segment]:
    cfg = cfg or SegmentConfig()
    t = motion.times
    if len(t) < 10:
        return []
    if ("near_player_zone" not in motion.activity
            or "far_player_zone" not in motion.activity):
        return []
    eng = engagement_signal(motion, cfg)

    hi, lo = cfg.visual_on_z, cfg.visual_off_z
    on = False
    spans: list[list[float]] = []
    for i, v in enumerate(eng):
        if not on and v >= hi:
            on = True
            spans.append([float(t[i]), float(t[i])])
        elif on:
            if v >= lo:
                spans[-1][1] = float(t[i])
            else:
                on = False

    # close small gaps (a lob, a net-cord wobble, a missed frame)
    merged: list[list[float]] = []
    for s in spans:
        if merged and s[0] - merged[-1][1] <= cfg.visual_close_gap_s:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))

    duration_total = float(t[-1])
    segments: list[Segment] = []
    for a, b in merged:
        dur = b - a
        if dur < cfg.visual_min_duration_s:
            continue
        sel = (t >= a) & (t <= b)
        strength = float(np.mean(eng[sel])) if sel.any() else 0.0
        score = min(1.0, max(0.05, strength / (2 * hi)))
        if dur > cfg.max_duration_s:
            score *= 0.5
        est = max(1, int(round(dur / cfg.visual_seconds_per_stroke)))
        segments.append(Segment(
            index=len(segments),
            t_start=max(0.0, a - cfg.pre_roll_s * 0.5),
            t_end=min(duration_total, b + cfg.post_roll_s * 0.5),
            click_times=[],
            click_strengths=[],
            est_strokes=est,
            is_point_score=score,
        ))
    for i in range(len(segments)):
        nxt = segments[i + 1].t_start if i + 1 < len(segments) else duration_total
        segments[i].gap_after = max(0.0, nxt - segments[i].t_end)
    return segments


def merge_segment_lists(audio_segs: list[Segment],
                        visual_segs: list[Segment],
                        total_duration: float) -> list[Segment]:
    """Fuse audio- and vision-derived rally candidates.

    Overlapping candidates confirm each other (boosted ``is_point_score``,
    audio timing kept — clicks are sharper than motion edges).  Candidates
    seen by only one detector survive with a discounted score, so a rally
    the microphone missed (or fabricated) is decided by the decoder's null
    handling rather than dropped on the floor.
    """
    if not audio_segs:
        out = [s.model_copy(deep=True) for s in visual_segs]
    elif not visual_segs:
        out = [s.model_copy(deep=True) for s in audio_segs]
    else:
        out = []
        used_v: set[int] = set()
        for a in audio_segs:
            best_j, best_ov = None, 0.0
            for j, v in enumerate(visual_segs):
                ov = min(a.t_end, v.t_end) - max(a.t_start, v.t_start)
                if ov > best_ov:
                    best_ov, best_j = ov, j
            s = a.model_copy(deep=True)
            if best_j is not None and best_ov > 0.3 * min(a.duration,
                                                          visual_segs[best_j].duration):
                used_v.add(best_j)
                v = visual_segs[best_j]
                # both detectors fired: confirmed
                s.is_point_score = 1 - (1 - a.is_point_score) * (1 - v.is_point_score)
                if not s.click_times:
                    s.est_strokes = v.est_strokes
            else:
                # audio-only: plausible, but crowd noise fabricates these
                s.is_point_score = a.is_point_score * 0.65
            out.append(s)
        for j, v in enumerate(visual_segs):
            if j not in used_v:
                s = v.model_copy(deep=True)
                s.is_point_score = v.is_point_score * 0.75  # vision-only
                out.append(s)
        out.sort(key=lambda s: s.t_start)

    for i, s in enumerate(out):
        s.index = i
        nxt = out[i + 1].t_start if i + 1 < len(out) else total_duration
        s.gap_after = max(0.0, nxt - s.t_end)
    return out
