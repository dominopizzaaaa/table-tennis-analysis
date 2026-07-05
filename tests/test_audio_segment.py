import numpy as np

from ttpa.config import AudioConfig, SegmentConfig
from ttpa.schema import Segment
from ttpa.segment import segment_rallies
from ttpa.signals.audio import ClickTrack, detect_clicks


def _synth_clicks(click_times, duration=30.0, sr=32000, noise=0.02, seed=0):
    """White-noise floor + short bright bursts at the given times."""
    rng = np.random.default_rng(seed)
    y = (rng.standard_normal(int(duration * sr)) * noise).astype(np.float32)
    t = np.arange(int(0.008 * sr)) / sr
    burst = (np.sin(2 * np.pi * 4200 * t) + 0.6 * np.sin(2 * np.pi * 7000 * t))
    burst *= np.exp(-t * 600) * 0.9
    for ct in click_times:
        i = int(ct * sr)
        y[i:i + len(burst)] += burst.astype(np.float32)[:max(0, len(y) - i)]
    return y


def test_detect_clicks_on_synthetic_audio():
    truth = [2.0, 2.4, 2.9, 3.3, 3.8, 10.0, 10.5, 11.0]
    y = _synth_clicks(truth)
    cfg = AudioConfig()
    track = detect_clicks(y, cfg)
    assert len(track.times) >= len(truth) - 1
    # every true click should have a detection within 30 ms
    for ct in truth:
        assert np.min(np.abs(track.times - ct)) < 0.03


def test_detect_clicks_quiet_audio_no_peaks():
    rng = np.random.default_rng(1)
    y = (rng.standard_normal(32000 * 5) * 0.02).astype(np.float32)
    track = detect_clicks(y, AudioConfig())
    # a handful of stray MAD outliers is fine (segmentation's min-click
    # filter removes them); a click train would be dozens
    assert len(track.times) <= 5


def _track(times, duration=120.0):
    times = np.asarray(times, dtype=float)
    return ClickTrack(times=times, strengths=np.ones(len(times)),
                      duration=duration)


def test_segment_rallies_splits_on_gaps():
    rally1 = [5.0, 5.4, 5.9, 6.3, 6.8]
    rally2 = [15.0, 15.5, 16.1, 16.4]
    clicks = _track(rally1 + rally2)
    segs = segment_rallies(clicks, motion=None, cfg=SegmentConfig())
    assert len(segs) == 2
    assert segs[0].click_times == rally1
    assert segs[1].click_times == rally2
    assert segs[0].gap_after > 5


def test_single_blip_discarded_and_short_cluster_downweighted():
    clicks = _track([5.0, 20.0, 20.3, 40.0, 40.4, 40.9, 41.3])
    segs = segment_rallies(clicks, motion=None, cfg=SegmentConfig())
    # the lone click at 5.0 disappears; the 2-click cluster survives with a
    # low is_point_score; the 4-click cluster scores high
    assert len(segs) == 2
    assert segs[0].is_point_score < 0.5
    assert segs[1].is_point_score >= 0.7


def test_gap_after_computed_for_last_segment():
    clicks = _track([5.0, 5.5, 6.0], duration=100.0)
    segs = segment_rallies(clicks, motion=None, cfg=SegmentConfig())
    assert len(segs) == 1
    assert segs[0].gap_after > 80


def test_est_strokes():
    clicks = _track([1.0, 1.2, 1.5, 1.9, 2.2, 2.6])  # 6 clicks ~ 3 strokes
    segs = segment_rallies(clicks, motion=None, cfg=SegmentConfig())
    assert segs[0].est_strokes == 3
