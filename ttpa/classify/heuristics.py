"""Rule-based outcome evidence from cheap physical signals.

Emits soft joint likelihoods over ``(winning_side, ending)`` in camera
frame.  The physical logic:

* net-band motion spike at the end  -> ball hit the net; the last hitter
  loses.  Direction of travel is ambiguous from motion alone, so we split
  the vote using whichever last-hitter hint we have.
* beyond_far spike  -> ball flew past the far endline; only the NEAR
  player can send it there, so near committed an out error -> far wins.
* beyond_near spike -> mirror image -> near wins.
* nothing beyond, last event is a bounce on X's half then silence ->
  unreturned ball -> the *other* side won... i.e. the side that hit it wins.
  The last bounce is ON the loser's half, so a final near-half bounce
  means far failed to return: near wins.
* 2-3 clicks with net/short motion -> likely serve fault by the server.

These are soft votes, deliberately under-confident; the VLM and the score
decoder carry the rest.
"""

from __future__ import annotations

from ..schema import Ending, Evidence

# how "spiky" a region must be relative to its rally baseline to count
REL_SPIKE = 2.2
ABS_FLOOR = 0.6


def _spike(f: dict, region: str) -> float:
    """0..1 spikiness of an ending region."""
    rel = f.get(f"rel_{region}", 0.0)
    absv = f.get(f"end_{region}", 0.0)
    if absv < ABS_FLOOR:
        return 0.0
    return min(1.0, max(0.0, (rel - 1.0) / (REL_SPIKE - 1.0)))


def heuristic_evidence(features: dict,
                       p_near_last_hitter: float = 0.5) -> Evidence:
    """Build a joint likelihood table from motion/audio features."""
    f = features
    joint: dict[str, float] = {}

    net = _spike(f, "net_band")
    out_far = _spike(f, "beyond_far")
    out_near = _spike(f, "beyond_near")
    p_nl = min(max(p_near_last_hitter, 0.05), 0.95)

    short_rally = f.get("n_clicks", 0) <= 3
    serve_ok = f.get("serve_pattern_ok", False)

    # --- net error ---------------------------------------------------------
    if net > 0:
        ending = Ending.SERVE_FAULT if (short_rally and not serve_ok) else Ending.NET_ERROR
        # last hitter loses; winner is the opposite side
        joint[f"far:{ending.value}"] = joint.get(f"far:{ending.value}", 0) + net * p_nl
        joint[f"near:{ending.value}"] = joint.get(f"near:{ending.value}", 0) + net * (1 - p_nl)
        # a net-cord serve is a let
        if short_rally:
            joint["null:let"] = joint.get("null:let", 0) + 0.25 * net

    # --- out past an endline -------------------------------------------------
    if out_far > 0:
        # ball left the table at the far end: near player hit it out
        ending = Ending.SERVE_FAULT if (short_rally and serve_ok is False) else Ending.OUT_ERROR
        joint[f"far:{ending.value}"] = joint.get(f"far:{ending.value}", 0) + out_far
    if out_near > 0:
        ending = Ending.SERVE_FAULT if (short_rally and serve_ok is False) else Ending.OUT_ERROR
        joint[f"near:{ending.value}"] = joint.get(f"near:{ending.value}", 0) + out_near

    # --- unreturned ball -------------------------------------------------------
    if net == 0 and out_far == 0 and out_near == 0:
        share = f.get("end_half_near_share", 0.5)
        # final bounce on near half => near failed to return => far wins
        w = abs(share - 0.5) * 2  # confidence from the asymmetry
        base = 0.5 + 0.5 * w
        if share >= 0.5:
            joint["far:unreturned"] = base
            joint["near:unreturned"] = 1 - base
        else:
            joint["near:unreturned"] = base
            joint["far:unreturned"] = 1 - base

    # --- spurious-segment hint ---------------------------------------------------
    if f.get("n_clicks", 0) < 3 or f.get("duration", 0) < 0.8:
        joint["null:not_a_point"] = joint.get("null:not_a_point", 0) + 0.6

    if not joint:
        joint = {"near:unreturned": 0.5, "far:unreturned": 0.5}

    # --- serve side hint: the first click is the server's racket; if the
    # near half is where the first bounce lands, the server is near.  Motion
    # can't see single bounces reliably, so this is intentionally weak and
    # only emitted when the serve pattern is clean.
    server_side: dict[str, float] = {}
    if serve_ok and "end_half_near_share" in f:
        pass  # reserved for a future serve-side audio cue

    return Evidence(source="heuristic", joint=joint, server_side=server_side,
                    detail={"net": net, "out_far": out_far, "out_near": out_near})
