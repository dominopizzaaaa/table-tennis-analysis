"""Log-linear fusion of per-segment evidence into decoder emissions.

Each signal contributes an unnormalised joint likelihood over
``(winning_side, ending)`` plus optional serve-side evidence.  We combine
them in log space with per-source weights, normalise, and marginalise into
what the decoder needs: P(near won), P(null), an ending distribution and
serve-side probabilities.
"""

from __future__ import annotations

import math

from ..config import FusionConfig
from ..schema import Ending, Evidence, PointObservation, Segment

_ALL_KEYS = (
    [f"{side}:{e.value}" for side in ("near", "far")
     for e in (Ending.NET_ERROR, Ending.OUT_ERROR, Ending.UNRETURNED,
               Ending.SERVE_FAULT, Ending.UNKNOWN)]
    + ["null:let", "null:not_a_point"]
)

_SOURCE_WEIGHT_ATTR = {"heuristic": "w_heuristic", "vlm": "w_vlm", "pose": "w_pose"}


def fuse_evidence(seg: Segment, evidence: list[Evidence],
                  cfg: FusionConfig, features: dict | None = None) -> PointObservation:
    logp = {k: 0.0 for k in _ALL_KEYS}

    for ev in evidence:
        w = getattr(cfg, _SOURCE_WEIGHT_ATTR.get(ev.source, "w_heuristic")) * ev.weight
        if not ev.joint:
            continue
        total = sum(ev.joint.values())
        if total <= 0:
            continue
        # smooth: every key keeps a floor so one source can't zero a label
        floor = 0.04
        for k in logp:
            p = ev.joint.get(k, 0.0) / total
            p = (1 - floor * len(logp)) * p + floor if p > 0 else floor
            logp[k] += w * math.log(p) / max(cfg.temperature, 1e-3)

    # segmentation prior: is_point_score shifts mass between point and null
    null_prior = cfg.null_prior + (1 - seg.is_point_score) * 0.6
    null_prior = min(max(null_prior, 0.01), 0.9)
    for k in logp:
        prior = null_prior / 2 if k.startswith("null:") else (1 - null_prior) / (len(logp) - 2)
        logp[k] += math.log(prior)

    m = max(logp.values())
    probs = {k: math.exp(v - m) for k, v in logp.items()}
    z = sum(probs.values())
    probs = {k: v / z for k, v in probs.items()}

    p_null = probs["null:let"] + probs["null:not_a_point"]
    p_near = sum(v for k, v in probs.items() if k.startswith("near:"))
    p_far = sum(v for k, v in probs.items() if k.startswith("far:"))
    p_near_given_point = p_near / (p_near + p_far) if (p_near + p_far) > 0 else 0.5

    ending_probs: dict[str, float] = {}
    for k, v in probs.items():
        _, ending = k.split(":")
        ending_probs[ending] = ending_probs.get(ending, 0.0) + v

    # serve-side: weighted geometric pooling, shrunk toward 0.5
    srv_log = {"near": 0.0, "far": 0.0}
    any_srv = False
    for ev in evidence:
        if ev.server_side:
            any_srv = True
            w = getattr(cfg, _SOURCE_WEIGHT_ATTR.get(ev.source, "w_heuristic")) * ev.weight
            for s in ("near", "far"):
                srv_log[s] += w * math.log(max(ev.server_side.get(s, 0.5), 1e-6))
    if any_srv:
        mx = max(srv_log.values())
        e = {s: math.exp(v - mx) for s, v in srv_log.items()}
        zz = sum(e.values())
        server_probs = {s: v / zz for s, v in e.items()}
    else:
        server_probs = {}

    return PointObservation(
        segment=seg,
        evidence=evidence,
        p_winner_near=p_near_given_point,
        p_null=p_null,
        ending_probs=ending_probs,
        server_side_probs=server_probs,
        features=features or {},
    )


def pick_ending(obs: PointObservation, winner_side: str | None) -> Ending:
    """Choose the ending most consistent with the decoded winner.

    A near-side win means either near hit an unreturned ball or far made
    the error, so only endings compatible with that direction compete.
    """
    if winner_side is None:
        # decoded null: choose between let and spurious
        joint = _sum_joint(obs)
        let = joint.get("null:let", 0.0)
        nap = joint.get("null:not_a_point", 0.0)
        return Ending.LET if let > nap else Ending.NOT_A_POINT

    joint = _sum_joint(obs)
    best_key, best_v = None, -1.0
    for k, v in joint.items():
        side, ending = k.split(":")
        if side != winner_side:
            continue
        if v > best_v:
            best_key, best_v = k, v
    if best_key is None:
        return Ending.UNKNOWN
    return Ending(best_key.split(":")[1])


def _sum_joint(obs: PointObservation) -> dict[str, float]:
    """Recompose an (approximate) fused joint from stored evidence."""
    joint: dict[str, float] = {}
    for ev in obs.evidence:
        total = sum(ev.joint.values()) or 1.0
        for k, v in ev.joint.items():
            joint[k] = joint.get(k, 0.0) + ev.weight * v / total
    if not joint:
        joint = {"near:unknown": 0.5, "far:unknown": 0.5}
    return joint
