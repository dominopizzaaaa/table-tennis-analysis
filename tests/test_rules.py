from ttpa.rules import (GameState, START, apply_point, game_over, is_deuce,
                        is_game_point, is_pressure_point, match_over,
                        near_player, server_of_point)
from ttpa.schema import Player, Side


def test_game_over():
    assert game_over(11, 5)
    assert not game_over(11, 10)
    assert game_over(12, 10)
    assert not game_over(10, 10)
    assert game_over(15, 13)


def test_serve_rotation_basic():
    # server changes every 2 points
    st = START
    servers = []
    for _ in range(8):
        servers.append(server_of_point(st, Player.A))
        st = apply_point(st, Player.A, 5) if st.score_a < 10 else st
    assert [s.value for s in servers[:8]] == list("AABBAABB")


def test_serve_rotation_deuce():
    # at 10-10 serve alternates every point
    st = GameState(0, 10, 10, 0, 0)
    s1 = server_of_point(st, Player.A)
    st2 = GameState(0, 11, 10, 0, 0)
    s2 = server_of_point(st2, Player.A)
    st3 = GameState(0, 11, 11, 0, 0)
    s3 = server_of_point(st3, Player.A)
    assert s1 != s2 != s3 or (s1 != s2 and s2 != s3)


def test_serve_alternates_between_games():
    g0 = server_of_point(GameState(0, 0, 0, 0, 0), Player.A)
    g1 = server_of_point(GameState(1, 0, 0, 1, 0), Player.A)
    g2 = server_of_point(GameState(2, 0, 0, 1, 1), Player.A)
    assert g0 is Player.A and g1 is Player.B and g2 is Player.A


def test_end_swap_between_games():
    assert near_player(GameState(0, 3, 2, 0, 0), 5) is Player.A
    assert near_player(GameState(1, 0, 0, 1, 0), 5) is Player.B
    assert near_player(GameState(2, 0, 0, 1, 1), 5) is Player.A


def test_deciding_game_mid_swap():
    # game 5 of best-of-5 (index 4): A near until someone reaches 5
    assert near_player(GameState(4, 4, 4, 2, 2), 5) is Player.A
    assert near_player(GameState(4, 5, 4, 2, 2), 5) is Player.B
    assert near_player(GameState(4, 3, 5, 2, 2), 5) is Player.B


def test_apply_point_game_and_match():
    st = GameState(0, 10, 5, 0, 0)
    nxt = apply_point(st, Player.A, 5)
    assert nxt == GameState(1, 0, 0, 1, 0)
    # match point
    st = GameState(4, 10, 8, 2, 2)
    nxt = apply_point(st, Player.A, 5)
    assert nxt.games_a == 3 and match_over(nxt, 5)
    # no play after match over
    assert apply_point(nxt, Player.A, 5) is None


def test_pressure_predicates():
    assert is_game_point(GameState(0, 10, 7, 0, 0))
    assert not is_game_point(GameState(0, 10, 10, 0, 0))
    assert is_game_point(GameState(0, 11, 10, 0, 0))
    assert is_deuce(GameState(0, 10, 10, 0, 0))
    assert is_pressure_point(GameState(0, 8, 8, 0, 0))
    assert not is_pressure_point(GameState(0, 5, 2, 0, 0))
