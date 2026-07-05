"""Rules-constrained score decoding.

We observe a sequence of candidate rallies.  For each we have a noisy
estimate of which *camera side* won and a probability that the segment is
not a scoring point at all.  The hidden truth is a legal table-tennis match.

The decoder runs Viterbi (and forward-backward for confidences) over the
lattice of legal score states:

    state = (initial_server, game_index, score_a, score_b, games_a, games_b)

Per segment there are three labels: ``A`` scored, ``B`` scored, or ``null``
(a let / spurious segment — score unchanged).  The rules enter in three ways:

1. *Transitions* only follow legal scoring (11, win-by-2, game/match end).
2. *Orientation*: the mapping from camera side to player flips between games
   and at 5 in the decider, so a "near side won" observation means A or B
   depending on where the decoder believes the match is — parity errors get
   corrected by every subsequent observation.
3. *Serve rotation* is deterministic given the state, so any per-point serve
   evidence (VLM, audio serve pattern) anchors the score phase.

Long gaps between segments carry a prior for game boundaries; user-supplied
final game scores (if any) prune the lattice; human-verified points are hard
constraints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from ..config import DecodeConfig
from ..rules import (
    GameState,
    START,
    apply_point,
    completes_game,
    match_over,
    near_player,
    server_of_point,
    side_of,
)
from ..schema import Player, Side

NEG_INF = float("-inf")
LABELS = ("A", "B", "null")


@dataclass
class EmissionInput:
    """Decoder-facing view of one segment."""

    p_winner_near: float                 # P(near side won | scoring point)
    p_null: float                        # P(not a scoring point)
    gap_after: float = 0.0               # silence after this segment (s)
    server_side_probs: Optional[dict] = None   # {"near": p, "far": p} or None
    forced: Optional[str] = None         # "near" | "far" | "null" | None


@dataclass
class DecodeResult:
    labels: list[str]                    # "A" | "B" | "null" per segment
    states: list[GameState]              # state at the START of each segment
    servers: list[Optional[Player]]
    winner_sides: list[Optional[Side]]
    confidences: list[float]             # posterior of the decoded label
    initial_server: Player
    loglik: float
    final_state: GameState
    label_posteriors: list[dict] = field(default_factory=list)


def _log(p: float) -> float:
    return math.log(max(p, 1e-9))


def _logsumexp(values) -> float:
    m = max(values)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in values))


class _Lattice:
    """Materialised transitions for one match decode."""

    def __init__(self, emissions: list[EmissionInput], best_of: int,
                 cfg: DecodeConfig,
                 initial_server: Optional[Player],
                 known_game_scores: Optional[list[tuple[int, int]]]):
        self.emissions = emissions
        self.best_of = best_of
        self.cfg = cfg
        self.known = known_game_scores
        servers = [Player.A, Player.B] if initial_server is None else [initial_server]
        # state key: (server0, GameState tuple)
        self.start_states = {(s, START.key()): _log(1.0 / len(servers)) for s in servers}
        # steps[i]: list of (from_key, label, to_key, logweight)
        self.steps: list[list[tuple]] = []
        self._build()

    # -- emission terms ------------------------------------------------------
    def _label_logp(self, i: int, label: str, srv0: Player, state: GameState) -> float:
        em = self.emissions[i]
        p_null = min(max(em.p_null, self.cfg.null_floor), 0.95)
        if em.forced is not None:
            near = near_player(state, self.best_of)
            allowed = {
                "near": {near.value},
                "far": {near.other.value},
                "null": {"null"},
            }[em.forced]
            if label not in allowed:
                return NEG_INF
        if label == "null":
            logp = _log(p_null)
            if em.server_side_probs and self.cfg.server_evidence_weight > 0:
                # under "not a point" the serve observation is uninformative
                logp += self.cfg.server_evidence_weight * _log(0.5)
            return logp
        player = Player(label)
        p_near = min(max(em.p_winner_near, 1e-6), 1 - 1e-6)
        p_side = p_near if side_of(player, state, self.best_of) is Side.NEAR else 1 - p_near
        logp = _log((1 - p_null) * p_side)
        if em.server_side_probs and self.cfg.server_evidence_weight > 0:
            srv = server_of_point(state, srv0)
            srv_side = side_of(srv, state, self.best_of)
            p_srv = em.server_side_probs.get(srv_side.value, 0.5)
            logp += self.cfg.server_evidence_weight * _log(max(p_srv, 1e-6))
        return logp

    def _boundary_bonus(self, i: int) -> float:
        """Bonus/penalty for a game ending right after segment i."""
        gap = self.emissions[i].gap_after
        if i == len(self.emissions) - 1:
            return 0.0  # no gap info at the very end
        if gap >= self.cfg.game_gap_threshold_s:
            return self.cfg.game_gap_bonus
        return -self.cfg.game_no_gap_penalty

    def terminal_bonus(self, key: tuple) -> float:
        """Prior over where the recording stops: match complete >> game
        complete >> mid-game."""
        state = GameState(*key[1])
        if match_over(state, self.best_of):
            return self.cfg.end_match_bonus
        if (state.score_a, state.score_b) == (0, 0) and state.game_index > 0:
            return self.cfg.end_game_bonus
        return 0.0

    def _known_scores_ok(self, state: GameState, winner: Player) -> bool:
        if not self.known or not completes_game(state, winner):
            return True
        g = state.game_index
        if g >= len(self.known):
            return False  # more games than the user said the match had
        ka, kb = self.known[g]
        fa = state.score_a + (1 if winner is Player.A else 0)
        fb = state.score_b + (1 if winner is Player.B else 0)
        return (fa, fb) == (ka, kb)

    # -- lattice construction --------------------------------------------------
    def _build(self) -> None:
        frontier = {k for k in self.start_states}
        for i in range(len(self.emissions)):
            step = []
            nxt = set()
            for key in frontier:
                srv0, st_t = key
                state = GameState(*st_t)
                # null: state unchanged
                lp = self._label_logp(i, "null", srv0, state)
                if lp > NEG_INF:
                    step.append((key, "null", key, lp))
                    nxt.add(key)
                for label, player in (("A", Player.A), ("B", Player.B)):
                    lp = self._label_logp(i, label, srv0, state)
                    if lp == NEG_INF:
                        continue
                    if not self._known_scores_ok(state, player):
                        continue
                    new = apply_point(state, player, self.best_of,
                                      self.cfg.max_game_points)
                    if new is None:
                        continue
                    w = lp
                    if completes_game(state, player):
                        w += self._boundary_bonus(i)
                    to_key = (srv0, new.key())
                    step.append((key, label, to_key, w))
                    nxt.add(to_key)
            if not nxt:
                raise RuntimeError(
                    f"Score decode dead-ended at segment {i}: constraints are "
                    "inconsistent (check forced labels / known game scores)."
                )
            self.steps.append(step)
            frontier = nxt


def decode_match(emissions: list[EmissionInput],
                 best_of: int = 5,
                 cfg: Optional[DecodeConfig] = None,
                 initial_server: Optional[Player] = None,
                 known_game_scores: Optional[list[tuple[int, int]]] = None,
                 ) -> DecodeResult:
    """Viterbi decode + forward-backward confidences."""
    cfg = cfg or DecodeConfig()
    if not emissions:
        raise ValueError("no segments to decode")
    lat = _Lattice(emissions, best_of, cfg, initial_server, known_game_scores)
    n = len(emissions)

    # ---- Viterbi -------------------------------------------------------------
    best = dict(lat.start_states)         # key -> best logprob
    back: list[dict] = []                 # per step: to_key -> (from_key, label)
    for step in lat.steps:
        new_best: dict = {}
        new_back: dict = {}
        for from_key, label, to_key, w in step:
            base = best.get(from_key)
            if base is None or base == NEG_INF:
                continue
            cand = base + w
            if cand > new_best.get(to_key, NEG_INF):
                new_best[to_key] = cand
                new_back[to_key] = (from_key, label)
        best = new_best
        back.append(new_back)

    final_scores = {k: v + lat.terminal_bonus(k) for k, v in best.items()}
    final_key = max(final_scores, key=final_scores.get)
    loglik = final_scores[final_key]

    labels: list[str] = []
    key = final_key
    for i in range(n - 1, -1, -1):
        from_key, label = back[i][key]
        labels.append(label)
        key = from_key
    labels.reverse()
    srv0 = key[0]

    # replay to recover per-point states
    states, servers, sides = [], [], []
    state = START
    for label in labels:
        states.append(state)
        if label == "null":
            servers.append(None)
            sides.append(None)
        else:
            player = Player(label)
            servers.append(server_of_point(state, srv0))
            sides.append(side_of(player, state, best_of))
            state = apply_point(state, player, best_of, cfg.max_game_points)

    # ---- forward-backward for confidences -------------------------------------
    alpha = dict(lat.start_states)
    alphas = [alpha]
    for step in lat.steps:
        acc: dict[tuple, list] = {}
        for from_key, _label, to_key, w in step:
            a = alpha.get(from_key)
            if a is not None and a > NEG_INF:
                acc.setdefault(to_key, []).append(a + w)
        alpha = {k: _logsumexp(v) for k, v in acc.items()}
        alphas.append(alpha)
    log_z = _logsumexp([v + lat.terminal_bonus(k) for k, v in alphas[-1].items()])

    beta: dict = {k: lat.terminal_bonus(k) for k in alphas[-1]}
    posteriors: list[dict] = [None] * n  # type: ignore[list-item]
    for i in range(n - 1, -1, -1):
        lbl_acc = {l: [] for l in LABELS}
        new_beta: dict[tuple, list] = {}
        for from_key, label, to_key, w in lat.steps[i]:
            b = beta.get(to_key)
            a = alphas[i].get(from_key)
            if b is None or a is None:
                continue
            lbl_acc[label].append(a + w + b)
            new_beta.setdefault(from_key, []).append(w + b)
        posteriors[i] = {
            l: (math.exp(_logsumexp(v) - log_z) if v else 0.0)
            for l, v in lbl_acc.items()
        }
        beta = {k: _logsumexp(v) for k, v in new_beta.items()}

    confidences = [posteriors[i].get(labels[i], 0.0) for i in range(n)]

    return DecodeResult(
        labels=labels,
        states=states,
        servers=servers,
        winner_sides=sides,
        confidences=confidences,
        initial_server=srv0,
        loglik=loglik,
        final_state=state,
        label_posteriors=posteriors,
    )
