"""Outcome analytics over the decoded (and human-verified) point sequence.

Everything here consumes only ``PointDecision`` + light segment stats, so
it can be recomputed instantly after every correction in the verify UI.
"""

from __future__ import annotations

from collections import defaultdict

from ..rules import GameState, is_deuce, is_game_point, is_pressure_point
from ..schema import Ending, MatchMeta, Player, PointDecision, Segment

RALLY_BUCKETS = [(1, 2, "serve+receive (1-2)"), (3, 5, "short (3-5)"),
                 (6, 9, "medium (6-9)"), (10, 999, "long (10+)")]


def _rate(won: int, played: int) -> dict:
    return {"won": won, "played": played,
            "rate": round(won / played, 4) if played else None}


def compute_analytics(decisions: list[PointDecision],
                      segments: list[Segment],
                      meta: MatchMeta) -> dict:
    seg_by_idx = {s.index: s for s in segments}
    points = [d for d in decisions if d.is_point and d.winner is not None]

    players = {Player.A: meta.player_near, Player.B: meta.player_far}
    out: dict = {
        "players": {"A": players[Player.A], "B": players[Player.B]},
        "total_points": len(points),
    }

    # ---- score line -----------------------------------------------------------
    games: list[dict] = []
    cur: dict | None = None
    for d in points:
        if cur is None or d.game_index != cur["game_index"]:
            if cur is not None:
                games.append(cur)
            cur = {"game_index": d.game_index, "points": 0,
                   "score": [0, 0], "point_log": []}
        cur["points"] += 1
        w = 0 if d.winner is Player.A else 1
        cur["score"][w] += 1
        cur["point_log"].append({
            "segment": d.segment_index,
            "winner": d.winner.value,
            "server": d.server.value if d.server else None,
            "ending": d.ending.value,
            "score_before": list(d.score_before),
            "is_ace": d.is_ace,
        })
    if cur is not None:
        games.append(cur)
    out["games"] = [{"game": g["game_index"] + 1,
                     "score": {"A": g["score"][0], "B": g["score"][1]},
                     "winner": "A" if g["score"][0] > g["score"][1] else "B",
                     "points": g["point_log"]} for g in games]
    out["match_score"] = {
        "A": sum(1 for g in games if g["score"][0] > g["score"][1]),
        "B": sum(1 for g in games if g["score"][1] > g["score"][0]),
    }

    # ---- per-player aggregates ---------------------------------------------------
    stats = {p: defaultdict(int) for p in (Player.A, Player.B)}
    for d in points:
        seg = seg_by_idx.get(d.segment_index)
        strokes = seg.est_strokes if seg else 0
        w, l = d.winner, d.winner.other
        st_w, st_l = stats[w], stats[l]
        st_w["points_won"] += 1
        st_l["points_lost"] += 1
        if d.server is not None:
            if d.server is w:
                st_w["serve_won"] += 1; st_w["serve_played"] += 1
                st_l["receive_lost"] += 1; st_l["receive_played"] += 1
            else:
                st_w["receive_won"] += 1; st_w["receive_played"] += 1
                st_l["serve_lost"] += 1; st_l["serve_played"] += 1
        # ending attribution
        if d.ending in (Ending.NET_ERROR, Ending.OUT_ERROR, Ending.SERVE_FAULT):
            st_l[f"errors_{d.ending.value}"] += 1
            st_l["errors_total"] += 1
            st_w["points_from_opponent_errors"] += 1
        elif d.ending is Ending.UNRETURNED:
            st_w["winners_hit"] += 1
        if d.is_ace:
            st_w["aces"] += 1
        # rally length buckets
        for lo, hi, name in RALLY_BUCKETS:
            if lo <= strokes <= hi:
                st_w[f"rally_won::{name}"] += 1
                st_w[f"rally_played::{name}"] += 1
                st_l[f"rally_played::{name}"] += 1
                break
        # pressure situations (state at the START of the point)
        state = GameState(d.game_index, d.score_before[0], d.score_before[1],
                          d.games_before[0], d.games_before[1])
        if is_pressure_point(state):
            st_w["pressure_won"] += 1; st_w["pressure_played"] += 1
            st_l["pressure_played"] += 1
        if is_game_point(state):
            st_w["gamepoint_won"] += 1; st_w["gamepoint_played"] += 1
            st_l["gamepoint_played"] += 1
        if is_deuce(state):
            st_w["deuce_won"] += 1; st_w["deuce_played"] += 1
            st_l["deuce_played"] += 1

    per_player = {}
    for p in (Player.A, Player.B):
        st = stats[p]
        played = st["points_won"] + st["points_lost"]
        per_player[p.value] = {
            "name": players[p],
            "points": _rate(st["points_won"], played),
            "serve": _rate(st["serve_won"], st["serve_played"]),
            "receive": _rate(st["receive_won"], st["receive_played"]),
            "pressure": _rate(st["pressure_won"], st["pressure_played"]),
            "game_points": _rate(st["gamepoint_won"], st["gamepoint_played"]),
            "deuce": _rate(st["deuce_won"], st["deuce_played"]),
            "winners_hit": st["winners_hit"],
            "aces": st["aces"],
            "errors": {
                "net": st["errors_net_error"],
                "out": st["errors_out_error"],
                "serve_fault": st["errors_serve_fault"],
                "total": st["errors_total"],
            },
            "points_from_opponent_errors": st["points_from_opponent_errors"],
            "rally_lengths": {
                name: _rate(st[f"rally_won::{name}"], st[f"rally_played::{name}"])
                for _, _, name in RALLY_BUCKETS
            },
        }
    out["per_player"] = per_player

    # ---- streaks & momentum ------------------------------------------------------
    streaks = {"A": 0, "B": 0}
    best = {"A": 0, "B": 0}
    run_holder = None
    run_len = 0
    lead_changes = 0
    prev_leader = None
    sa = sb = 0
    for d in points:
        w = d.winner.value
        if w == run_holder:
            run_len += 1
        else:
            run_holder, run_len = w, 1
        best[w] = max(best[w], run_len)
        if d.winner is Player.A:
            sa += 1
        else:
            sb += 1
        leader = "A" if sa > sb else ("B" if sb > sa else prev_leader)
        if prev_leader is not None and leader is not None and leader != prev_leader:
            lead_changes += 1
        prev_leader = leader
    out["longest_run"] = best
    out["lead_changes_cumulative_points"] = lead_changes

    # ---- ending mix ------------------------------------------------------------
    mix = defaultdict(int)
    for d in points:
        mix[d.ending.value] += 1
    out["ending_mix"] = dict(mix)

    # ---- verification coverage ----------------------------------------------------
    n_ver = sum(1 for d in decisions if d.verified)
    out["verification"] = {
        "verified_segments": n_ver,
        "total_segments": len(decisions),
        "mean_confidence": round(
            sum(d.confidence for d in decisions) / len(decisions), 4)
        if decisions else None,
    }
    return out
