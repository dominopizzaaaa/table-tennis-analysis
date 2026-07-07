"""Per-segment features for outcome classification.

All features are camera-frame (near/far); mapping to players is the
decoder's job.
"""

from __future__ import annotations

from ..config import PipelineConfig
from ..schema import Segment
from ..signals.motion import MotionTrack

#: seconds around the last click that we treat as "the ending"
END_WINDOW = 0.9
#: baseline window earlier in the rally used to normalise region activity
BASE_PAD = 0.4


def extract_features(seg: Segment, motion: MotionTrack | None,
                     cfg: PipelineConfig) -> dict:
    f: dict = {
        "n_clicks": len(seg.click_times),
        "duration": seg.duration,
        "est_strokes": seg.est_strokes,
    }
    clicks = seg.click_times
    if clicks:
        f["last_click"] = clicks[-1]
        f["first_click"] = clicks[0]
        if len(clicks) >= 2:
            f["last_gap"] = clicks[-1] - clicks[-2]
            f["serve_gap1"] = clicks[1] - clicks[0]
        if len(clicks) >= 3:
            f["serve_gap2"] = clicks[2] - clicks[1]
        # serve pattern: hit -> own bounce -> far bounce, tightly spaced
        sc = cfg.serve
        f["serve_pattern_ok"] = bool(
            len(clicks) >= 3
            and (clicks[1] - clicks[0]) <= sc.max_hit_to_bounce_s
            and (clicks[2] - clicks[1]) <= sc.max_bounce_to_bounce_s
        )

    if motion is not None:
        # without clicks (visual-only segment) anchor the ending window just
        # before the detected motion drop-off
        t_last = clicks[-1] if clicks else max(seg.t_start, seg.t_end - 0.8)
        t0, t1 = t_last - 0.15, t_last + END_WINDOW
        # baseline: mid-rally activity level for each ending region
        b0, b1 = seg.t_start + BASE_PAD, max(seg.t_start + BASE_PAD + 0.1,
                                             t_last - 1.0)
        for region in ("net_band", "beyond_far", "beyond_near",
                       "near_half", "far_half", "table"):
            end_act = motion.window_max(region, t0, t1)
            base_act = motion.window_mean(region, b0, b1)
            f[f"end_{region}"] = end_act
            f[f"base_{region}"] = base_act
            f[f"rel_{region}"] = end_act / (base_act + 1e-6)
        # which half was livelier at the very end (last bounce side hint)
        nh = motion.window_mean("near_half", t_last - 0.5, t_last + 0.3)
        fh = motion.window_mean("far_half", t_last - 0.5, t_last + 0.3)
        f["end_half_near_share"] = nh / (nh + fh + 1e-6)
    return f
