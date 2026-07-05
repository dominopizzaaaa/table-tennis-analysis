"""Synthetic match generator for tests, benchmarks and demos.

Simulates a legal match, then produces the kind of noisy per-segment
evidence the real pipeline emits, so we can measure how much the
rules-constrained decoder recovers over trusting each guess alone.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..rules import GameState, START, apply_point, match_over, near_player, server_of_point, side_of
from ..schema import Player, Side
from .score import EmissionInput


@dataclass
class SimPoint:
    state: GameState
    winner: Player
    winner_side: Side
    server: Player
    is_spurious: bool = False


@dataclass
class SimMatch:
    points: list[SimPoint] = field(default_factory=list)   # includes spurious
    emissions: list[EmissionInput] = field(default_factory=list)
    initial_server: Player = Player.A
    best_of: int = 5
    game_scores: list[tuple[int, int]] = field(default_factory=list)


def simulate_match(
    seed: int = 0,
    best_of: int = 5,
    p_a_wins_point: float = 0.55,
    winner_obs_accuracy: float = 0.78,   # P(evidence points the right way)
    obs_strength: float = 0.80,          # how confident the (possibly wrong) evidence is
    spurious_rate: float = 0.06,         # extra non-point segments
    server_obs_accuracy: float = 0.0,    # 0 disables serve evidence
    initial_server: Player | None = None,
) -> SimMatch:
    rng = random.Random(seed)
    srv0 = initial_server or rng.choice([Player.A, Player.B])
    sim = SimMatch(initial_server=srv0, best_of=best_of)

    state = START
    game_pts: list[tuple[int, int]] = []
    prev_scores = (0, 0)
    while not match_over(state, best_of):
        # occasionally inject a spurious segment
        if rng.random() < spurious_rate:
            sim.points.append(SimPoint(state, Player.A, Side.NEAR,
                                       server_of_point(state, srv0), is_spurious=True))
        winner = Player.A if rng.random() < p_a_wins_point else Player.B
        sim.points.append(SimPoint(
            state, winner, side_of(winner, state, best_of),
            server_of_point(state, srv0)))
        new = apply_point(state, winner, best_of)
        assert new is not None
        if new.game_index != state.game_index:
            fa = state.score_a + (1 if winner is Player.A else 0)
            fb = state.score_b + (1 if winner is Player.B else 0)
            game_pts.append((fa, fb))
        state = new
    sim.game_scores = game_pts

    # ---- emissions -----------------------------------------------------------
    for idx, pt in enumerate(sim.points):
        game_end = False
        if not pt.is_spurious:
            nxt = apply_point(pt.state, pt.winner, best_of)
            game_end = nxt is None or nxt.game_index != pt.state.game_index
        gap = rng.uniform(60, 120) if game_end else rng.uniform(6, 20)

        if pt.is_spurious:
            p_near = rng.uniform(0.3, 0.7)
            p_null = rng.uniform(0.35, 0.8)
        else:
            correct = rng.random() < winner_obs_accuracy
            toward_near = (pt.winner_side is Side.NEAR) == correct
            spread = rng.uniform(0.55, obs_strength + 0.15)
            spread = min(spread, 0.97)
            p_near = spread if toward_near else 1 - spread
            p_null = rng.uniform(0.01, 0.10)

        srv_probs = None
        if server_obs_accuracy > 0 and not pt.is_spurious:
            srv_side = side_of(pt.server, pt.state, best_of)
            correct = rng.random() < server_obs_accuracy
            side = srv_side if correct else Side(srv_side.other)
            p = rng.uniform(0.7, 0.9)
            srv_probs = {side.value: p, side.other.value: 1 - p}

        sim.emissions.append(EmissionInput(
            p_winner_near=p_near, p_null=p_null, gap_after=gap,
            server_side_probs=srv_probs))
    return sim


def argmax_accuracy(sim: SimMatch) -> float:
    """Baseline: trust each per-point guess independently (side space)."""
    scored = [(pt, em) for pt, em in zip(sim.points, sim.emissions)
              if not pt.is_spurious]
    if not scored:
        return 0.0
    ok = 0
    for pt, em in scored:
        guess = Side.NEAR if em.p_winner_near >= 0.5 else Side.FAR
        ok += guess is pt.winner_side
    return ok / len(scored)


def decoded_accuracy(sim: SimMatch, labels: list[str]) -> float:
    """Fraction of true scoring points the decoder labels with the right player."""
    ok = total = 0
    for pt, lab in zip(sim.points, labels):
        if pt.is_spurious:
            continue
        total += 1
        ok += lab == pt.winner.value
    return ok / max(total, 1)
