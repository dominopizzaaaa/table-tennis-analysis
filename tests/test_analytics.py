from ttpa.analytics import compute_analytics
from ttpa.rules import START, GameState, apply_point, server_of_point
from ttpa.schema import Ending, MatchMeta, Player, PointDecision, Segment


def _build_match(winners: list[str], endings: list[Ending] | None = None):
    """Turn a winner sequence into consistent decisions + segments."""
    meta = MatchMeta(match_id="t", video_path="x.mp4",
                     player_near="Dom", player_far="Alex", best_of=5)
    decisions, segments = [], []
    state = START
    for i, w in enumerate(winners):
        player = Player(w)
        ending = endings[i] if endings else Ending.UNRETURNED
        segments.append(Segment(index=i, t_start=i * 10.0, t_end=i * 10.0 + 6,
                                click_times=[i * 10.0 + 1, i * 10.0 + 2],
                                est_strokes=4))
        decisions.append(PointDecision(
            segment_index=i, is_point=True, winner=player,
            ending=ending, server=server_of_point(state, Player.A),
            game_index=state.game_index,
            score_before=(state.score_a, state.score_b),
            games_before=(state.games_a, state.games_b),
            confidence=0.9))
        state = apply_point(state, player, 5)
    return decisions, segments, meta


def test_basic_scoreline():
    winners = ["A"] * 11 + ["B"] * 11 + ["A"] * 11 + ["A"] * 11
    d, s, m = _build_match(winners)
    a = compute_analytics(d, s, m)
    assert a["match_score"] == {"A": 3, "B": 1}
    assert [g["score"] for g in a["games"]] == [
        {"A": 11, "B": 0}, {"A": 0, "B": 11},
        {"A": 11, "B": 0}, {"A": 11, "B": 0}]
    assert a["total_points"] == 44
    assert a["longest_run"]["A"] >= 22


def test_serve_receive_split():
    # A wins every point; serve alternates every 2 -> half won on serve
    winners = ["A"] * 22
    d, s, m = _build_match(winners)
    a = compute_analytics(d, s, m)
    pa = a["per_player"]["A"]
    assert pa["serve"]["played"] + pa["receive"]["played"] == 22
    # game 1: A serves 6 of 11 (starts serving); game 2: B starts, A serves 5
    assert pa["serve"]["played"] == 11
    assert pa["points"]["rate"] == 1.0
    assert a["per_player"]["B"]["points"]["won"] == 0


def test_error_attribution():
    # B nets a ball: A wins the point, B is charged the error
    winners = ["A", "B"]
    endings = [Ending.NET_ERROR, Ending.OUT_ERROR]
    d, s, m = _build_match(winners, endings)
    a = compute_analytics(d, s, m)
    assert a["per_player"]["B"]["errors"]["net"] == 1
    assert a["per_player"]["A"]["errors"]["out"] == 1
    assert a["per_player"]["A"]["points_from_opponent_errors"] == 1


def test_pressure_and_gamepoint_tracking():
    # take a game to 10-10 then A wins 2
    winners = ["A"] * 10 + ["B"] * 10 + ["A", "A"]
    d, s, m = _build_match(winners)
    a = compute_analytics(d, s, m)
    pa = a["per_player"]["A"]
    assert pa["deuce"]["played"] >= 2
    assert pa["deuce"]["won"] == 2
    assert pa["game_points"]["played"] >= 1


def test_nulls_and_unverified_excluded():
    d, s, m = _build_match(["A", "B", "A"])
    d.append(PointDecision(segment_index=3, is_point=False,
                           ending=Ending.NOT_A_POINT, confidence=0.5))
    s.append(Segment(index=3, t_start=100, t_end=101, click_times=[100.5]))
    a = compute_analytics(d, s, m)
    assert a["total_points"] == 3
    assert a["verification"]["total_segments"] == 4


def test_report_renders():
    from ttpa.analytics.report import render_report
    d, s, m = _build_match(["A"] * 11 + ["B"] * 11 + ["A"] * 11 + ["A"] * 11)
    html = render_report(compute_analytics(d, s, m), title="Dom vs Alex")
    assert "Dom" in html and "Alex" in html and "<html" in html
