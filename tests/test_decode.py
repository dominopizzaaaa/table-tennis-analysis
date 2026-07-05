import pytest

from ttpa.config import DecodeConfig
from ttpa.decode import EmissionInput, decode_match
from ttpa.decode.simulate import (argmax_accuracy, decoded_accuracy,
                                  simulate_match)
from ttpa.rules import GameState
from ttpa.schema import Player


def _decoded_game_scores(res):
    seq = res.states + [res.final_state]
    out = []
    for i in range(1, len(seq)):
        if seq[i].game_index != seq[i - 1].game_index:
            sa, sb = seq[i - 1].score_a, seq[i - 1].score_b
            lab = res.labels[i - 1]
            out.append((sa + (lab == "A"), sb + (lab == "B")))
    return out


def test_perfect_evidence_recovers_truth_exactly():
    sim = simulate_match(seed=7, winner_obs_accuracy=1.0, obs_strength=0.95,
                         spurious_rate=0.0)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    assert decoded_accuracy(sim, res.labels) == 1.0
    assert _decoded_game_scores(res) == sim.game_scores


def test_noisy_evidence_yields_legal_scoreline():
    sim = simulate_match(seed=3, winner_obs_accuracy=0.7, spurious_rate=0.1)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    # every decoded game score must be a legal game
    for sa, sb in _decoded_game_scores(res):
        assert max(sa, sb) >= 11 and abs(sa - sb) >= 2


def test_decode_confidences_are_probabilities():
    sim = simulate_match(seed=5, winner_obs_accuracy=0.8, spurious_rate=0.05)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    assert all(0.0 <= c <= 1.0 + 1e-9 for c in res.confidences)
    # posteriors should roughly sum to 1 over the three labels
    for po in res.label_posteriors:
        assert sum(po.values()) == pytest.approx(1.0, abs=1e-6)


def test_spurious_segments_get_nulled():
    sim = simulate_match(seed=11, winner_obs_accuracy=0.85, spurious_rate=0.15)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    spurious = [(pt, lab) for pt, lab in zip(sim.points, res.labels)
                if pt.is_spurious]
    assert spurious, "sim should contain spurious segments"
    nulled = sum(1 for _, lab in spurious if lab == "null")
    assert nulled / len(spurious) >= 0.7


def test_known_game_scores_snap_scoreline():
    n_exact = 0
    for seed in range(6):
        sim = simulate_match(seed=seed + 40, winner_obs_accuracy=0.75,
                             spurious_rate=0.08)
        res = decode_match(sim.emissions, best_of=sim.best_of,
                           known_game_scores=sim.game_scores)
        n_exact += _decoded_game_scores(res) == sim.game_scores
    assert n_exact == 6


def test_serve_evidence_recovers_initial_server():
    ok = 0
    for seed in range(6):
        sim = simulate_match(seed=seed, winner_obs_accuracy=0.75,
                             spurious_rate=0.05, server_obs_accuracy=0.85)
        res = decode_match(sim.emissions, best_of=sim.best_of)
        ok += res.initial_server == sim.initial_server
    assert ok >= 5


def test_forced_corrections_are_respected():
    sim = simulate_match(seed=9, winner_obs_accuracy=0.65, spurious_rate=0.05)
    # force the truth on every 3rd segment, as a human verifier would
    for i, pt in enumerate(sim.points):
        if i % 3 == 0:
            sim.emissions[i].forced = ("null" if pt.is_spurious
                                       else pt.winner_side.value)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    for i, pt in enumerate(sim.points):
        if i % 3 == 0:
            if pt.is_spurious:
                assert res.labels[i] == "null"
            else:
                assert res.labels[i] == pt.winner.value
    # corrections should raise overall accuracy well above raw evidence
    assert decoded_accuracy(sim, res.labels) >= 0.8


def test_corrections_improve_overall_accuracy_without_harming_rest():
    """Verifying a third of the points must lift overall accuracy, and on
    average must not damage the unverified points (they are only weakly
    coupled through the score lattice, so per-seed jitter is expected)."""
    overall_deltas, unverified_deltas = [], []
    for seed in range(8):
        sim = simulate_match(seed=seed + 200, winner_obs_accuracy=0.68,
                             spurious_rate=0.05)
        base = decode_match(sim.emissions, best_of=sim.best_of)

        def acc(labels, only_unverified):
            ok = tot = 0
            for i, pt in enumerate(sim.points):
                if pt.is_spurious or (only_unverified and i % 3 == 0):
                    continue
                tot += 1
                ok += labels[i] == pt.winner.value
            return ok / tot

        for i, pt in enumerate(sim.points):
            if i % 3 == 0:
                sim.emissions[i].forced = ("null" if pt.is_spurious
                                           else pt.winner_side.value)
        fixed = decode_match(sim.emissions, best_of=sim.best_of)
        overall_deltas.append(acc(fixed.labels, False) - acc(base.labels, False))
        unverified_deltas.append(acc(fixed.labels, True) - acc(base.labels, True))

    assert sum(overall_deltas) / len(overall_deltas) > 0.03
    assert sum(unverified_deltas) / len(unverified_deltas) > -0.02


def test_game_boundaries_follow_long_gaps():
    sim = simulate_match(seed=2, winner_obs_accuracy=0.9, spurious_rate=0.08)
    res = decode_match(sim.emissions, best_of=sim.best_of)
    true_ends = []
    from ttpa.rules import START, apply_point
    st = START
    for i, pt in enumerate(sim.points):
        if pt.is_spurious:
            continue
        nxt = apply_point(st, pt.winner, sim.best_of)
        if nxt is None or nxt.game_index != st.game_index:
            true_ends.append(i)
        st = nxt if nxt else st
    dec_ends = [i for i in range(len(res.labels) - 1)
                if res.states[i + 1].game_index !=
                (res.states[i].game_index if res.labels[i] != "null"
                 else res.states[i + 1].game_index)]
    # decoded boundaries should coincide with true boundaries
    seq = res.states + [res.final_state]
    dec_ends = [i for i in range(len(res.labels))
                if seq[i + 1].game_index != seq[i].game_index]
    assert dec_ends == true_ends


def test_inconsistent_constraints_raise():
    # Every segment forced "near side won".  With end swaps, the near side
    # alternates players each game (and mid-decider), so the match runs
    # 11-0, 0-11, 11-0, 0-11, then 5-11 in the decider (swap at 5): match
    # over after 60 points.  A 61st forced scoring point is impossible and
    # forcing forbids the null escape -> dead end.
    ems = [EmissionInput(p_winner_near=0.9, p_null=0.05, forced="near")
           for _ in range(70)]
    with pytest.raises(RuntimeError):
        decode_match(ems, best_of=5)


def test_match_over_forces_trailing_nulls():
    """Segments after the match ends can only be null."""
    # construct a 3-0 sweep for A (best of 5): 33 straight A points.
    # A is near in games 1 and 3, far in game 2 (ends swap between games).
    ems = [EmissionInput(p_winner_near=0.95 if not 11 <= i <= 21 else 0.05,
                         p_null=0.02, gap_after=5.0)
           for i in range(33)]
    # long gaps at the true game ends
    ems[10].gap_after = ems[21].gap_after = 90.0
    # then noise after the match
    ems += [EmissionInput(p_winner_near=0.6, p_null=0.3, gap_after=4.0)
            for _ in range(3)]
    res = decode_match(ems, best_of=5, initial_server=Player.A)
    assert res.final_state.games_a == 3 or res.final_state.games_b == 3
    assert all(lab == "null" for lab in res.labels[33:])
