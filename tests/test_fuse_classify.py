import pytest

from ttpa.classify.fuse import fuse_evidence, pick_ending
from ttpa.classify.heuristics import heuristic_evidence
from ttpa.classify.vlm import VLMJudgment, _parse_judgment, judgment_to_evidence
from ttpa.config import FusionConfig
from ttpa.schema import Ending, Evidence, Segment


def _seg(**kw):
    d = dict(index=0, t_start=10.0, t_end=16.0,
             click_times=[11, 11.4, 11.9, 12.3, 12.8, 13.2],
             est_strokes=3, is_point_score=1.0)
    d.update(kw)
    return Segment(**d)


def test_fusion_normalises_and_marginalises():
    ev = Evidence(source="vlm", joint={"near:out_error": 0.8,
                                       "far:out_error": 0.1,
                                       "null:not_a_point": 0.1})
    obs = fuse_evidence(_seg(), [ev], FusionConfig())
    assert 0.5 < obs.p_winner_near < 1.0
    assert 0.0 < obs.p_null < 0.5
    assert pytest.approx(sum(obs.ending_probs.values()), abs=1e-6) == 1.0


def test_fusion_weights_matter():
    strong_near = Evidence(source="vlm", joint={"near:unreturned": 1.0})
    weak_far = Evidence(source="heuristic", joint={"far:unreturned": 1.0})
    cfg = FusionConfig(w_vlm=2.0, w_heuristic=0.5)
    obs = fuse_evidence(_seg(), [strong_near, weak_far], cfg)
    assert obs.p_winner_near > 0.5


def test_low_is_point_score_raises_null():
    ev = Evidence(source="heuristic", joint={"near:unreturned": 1.0})
    hi = fuse_evidence(_seg(is_point_score=1.0), [ev], FusionConfig())
    lo = fuse_evidence(_seg(is_point_score=0.1), [ev], FusionConfig())
    assert lo.p_null > hi.p_null * 3


def test_heuristic_net_spike_blames_last_hitter():
    feats = {"n_clicks": 8, "duration": 6.0,
             "rel_net_band": 4.0, "end_net_band": 2.0,
             "rel_beyond_far": 1.0, "end_beyond_far": 0.0,
             "rel_beyond_near": 1.0, "end_beyond_near": 0.0,
             "end_half_near_share": 0.5}
    # near player hit last -> near loses -> far wins on the net error
    ev = heuristic_evidence(feats, p_near_last_hitter=0.9)
    assert ev.joint["far:net_error"] > ev.joint["near:net_error"]


def test_heuristic_beyond_far_means_near_hit_out():
    feats = {"n_clicks": 9, "duration": 7.0,
             "rel_net_band": 1.0, "end_net_band": 0.0,
             "rel_beyond_far": 5.0, "end_beyond_far": 3.0,
             "rel_beyond_near": 1.0, "end_beyond_near": 0.0,
             "end_half_near_share": 0.5}
    ev = heuristic_evidence(feats)
    assert "far:out_error" in ev.joint          # far wins, near erred
    assert "near:out_error" not in ev.joint


def test_heuristic_unreturned_from_bounce_side():
    feats = {"n_clicks": 7, "duration": 5.0,
             "rel_net_band": 1.0, "end_net_band": 0.0,
             "rel_beyond_far": 1.0, "end_beyond_far": 0.0,
             "rel_beyond_near": 1.0, "end_beyond_near": 0.0,
             "end_half_near_share": 0.9}   # final bounce on the near half
    ev = heuristic_evidence(feats)
    # near failed to return -> far wins the unreturned ball
    assert ev.joint["far:unreturned"] > ev.joint["near:unreturned"]


def test_vlm_json_parsing_robust():
    j = _parse_judgment('Sure! {"winner":"far","how":"net","last_hitter":"near","server":"far"} done')
    assert j.winner == "far" and j.how == "net"
    j2 = _parse_judgment("no json at all")
    assert j2.winner == "unclear"


def test_vlm_judgment_to_evidence_reliability():
    j = VLMJudgment(winner="near", how="out", server="near")
    ev = judgment_to_evidence(j, reliability=0.8)
    assert ev.joint["near:out_error"] == pytest.approx(0.8)
    assert ev.server_side["near"] > 0.5
    # shrunk, not raw
    assert ev.server_side["near"] < 0.8


def test_pick_ending_consistent_with_winner():
    ev = Evidence(source="vlm", joint={"far:net_error": 0.7,
                                       "near:unreturned": 0.3})
    obs = fuse_evidence(_seg(), [ev], FusionConfig())
    assert pick_ending(obs, "far") is Ending.NET_ERROR
    assert pick_ending(obs, "near") is Ending.UNRETURNED
    ev2 = Evidence(source="vlm", joint={"null:let": 0.9, "null:not_a_point": 0.1})
    obs2 = fuse_evidence(_seg(), [ev2], FusionConfig())
    assert pick_ending(obs2, None) is Ending.LET
