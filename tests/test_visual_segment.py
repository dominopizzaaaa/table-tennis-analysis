import numpy as np

from ttpa.config import SegmentConfig
from ttpa.schema import Segment
from ttpa.segment.visual import (engagement_signal, merge_segment_lists,
                                 segment_rallies_visual)
from ttpa.signals.motion import MotionTrack


def _synthetic_motion(rallies, duration=180.0, fps=15.0, seed=0):
    """Both player zones burst with stroke-frequency energy during rallies;
    between rallies only ONE player wanders (the classic failure mode a
    min() combination must reject)."""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration, 1.0 / fps)
    near = rng.random(len(t)) * 0.3
    far = rng.random(len(t)) * 0.3 + 0.2   # steady crowd shimmer behind far end
    table = rng.random(len(t)) * 0.1
    for a, b in rallies:
        sel = (t >= a) & (t <= b)
        osc = 2.5 + 1.5 * np.sin(2 * np.pi * 1.2 * t[sel])
        near[sel] += osc
        far[sel] += osc * 0.8
        table[sel] += 1.0
    # a between-points wander: only the near player moves hard
    wander = (t >= rallies[0][1] + 3) & (t <= rallies[0][1] + 8)
    near[wander] += 3.0
    return MotionTrack(times=t.astype(np.float32), activity={
        "near_player_zone": near.astype(np.float32),
        "far_player_zone": far.astype(np.float32),
        "table": table.astype(np.float32),
    })


RALLIES = [(10.0, 16.0), (30.0, 34.5), (60.0, 72.0), (100.0, 103.0), (140.0, 152.0)]


def test_visual_segments_recover_rallies():
    motion = _synthetic_motion(RALLIES)
    segs = segment_rallies_visual(motion, SegmentConfig())
    assert len(segs) == len(RALLIES), [(s.t_start, s.t_end) for s in segs]
    for (a, b), s in zip(RALLIES, segs):
        assert abs(s.t_start - a) < 2.5
        assert abs(s.t_end - b) < 2.5
        assert s.is_point_score > 0.3
        assert s.est_strokes >= 2


def test_single_player_wander_rejected():
    """The solo near-player burst after rally 1 must NOT become a rally."""
    motion = _synthetic_motion(RALLIES)
    segs = segment_rallies_visual(motion, SegmentConfig())
    for s in segs:
        assert not (RALLIES[0][1] + 3.5 < s.t_start < RALLIES[0][1] + 8)


def test_engagement_requires_both_players():
    motion = _synthetic_motion(RALLIES)
    eng = engagement_signal(motion, SegmentConfig())
    t = motion.times
    wander = (t >= RALLIES[0][1] + 4) & (t <= RALLIES[0][1] + 7)
    rally = (t >= 60.5) & (t <= 71.5)
    assert eng[rally].mean() > 3 * max(eng[wander].mean(), 0.1)


def _seg(i, a, b, score=0.9, clicks=True):
    return Segment(index=i, t_start=a, t_end=b,
                   click_times=[a + 0.5, (a + b) / 2, b - 0.5] if clicks else [],
                   est_strokes=3, is_point_score=score)


def test_merge_confirms_overlapping_candidates():
    audio = [_seg(0, 10, 16, 0.8), _seg(1, 30, 35, 0.8)]
    visual = [_seg(0, 10.5, 16.5, 0.7, clicks=False)]
    merged = merge_segment_lists(audio, visual, 200.0)
    assert len(merged) == 2
    assert merged[0].is_point_score > 0.9          # confirmed by both
    assert merged[1].is_point_score < 0.8          # audio-only, discounted
    assert merged[0].click_times                    # audio timing kept


def test_merge_keeps_vision_only_candidates():
    audio = [_seg(0, 10, 16, 0.8)]
    visual = [_seg(0, 10, 16, 0.7, clicks=False), _seg(1, 50, 57, 0.8, clicks=False)]
    merged = merge_segment_lists(audio, visual, 200.0)
    assert len(merged) == 2
    v_only = merged[1]
    assert not v_only.click_times
    assert 0.4 < v_only.is_point_score < 0.8       # kept but discounted
    assert merged[0].gap_after > 30


def test_merge_handles_missing_audio_entirely():
    visual = [_seg(0, 10, 16, 0.7, clicks=False), _seg(1, 50, 57, 0.8, clicks=False)]
    merged = merge_segment_lists([], visual, 100.0)
    assert len(merged) == 2
    assert merged[-1].gap_after > 40
