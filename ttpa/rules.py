"""The rules of table tennis as pure functions.

These are the "free error-correcting code" the whole system leans on:

* games to 11, win by 2;
* serve alternates every 2 points, every point from 10-10 (deuce);
* the starting server alternates each game;
* players change ends after every game, and additionally in the deciding
  game when the first player reaches 5 points (which flips what "near"
  and "far" mean in camera terms mid-game).

Player ``A`` is *defined* as the player at the NEAR end in game 1.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

from .schema import Player, Side

GAME_TARGET = 11


class GameState(NamedTuple):
    """Score state at the START of a point."""

    game_index: int      # 0-based
    score_a: int
    score_b: int
    games_a: int
    games_b: int

    def key(self) -> tuple:
        return tuple(self)


START = GameState(0, 0, 0, 0, 0)


def game_over(sa: int, sb: int) -> bool:
    return (sa >= GAME_TARGET or sb >= GAME_TARGET) and abs(sa - sb) >= 2


def games_to_win(best_of: int) -> int:
    return best_of // 2 + 1


def match_over(state: GameState, best_of: int) -> bool:
    need = games_to_win(best_of)
    return state.games_a >= need or state.games_b >= need


def server_of_point(state: GameState, initial_server: Player) -> Player:
    """Who serves the point that starts from ``state``.

    Serve changes hands every 2 points until 10-10, then every point.
    The starting server of each game alternates.
    """
    t = state.score_a + state.score_b
    if t <= 20:  # before/at 10-10 the 2-point blocks apply
        shifts = t // 2
    else:        # in deuce every point shifts service
        shifts = 10 + (t - 20)
    game_shift = state.game_index % 2
    flip = (shifts + game_shift) % 2
    return initial_server if flip == 0 else initial_server.other


def near_player(state: GameState, best_of: int) -> Player:
    """Which player is at the NEAR (camera) end for a point from ``state``.

    Ends swap after every game; in the deciding game they also swap the
    moment either player reaches 5.
    """
    flip = state.game_index % 2
    deciding = state.game_index == best_of - 1
    if deciding and max(state.score_a, state.score_b) >= 5:
        flip ^= 1
    return Player.A if flip == 0 else Player.B


def side_of(player: Player, state: GameState, best_of: int) -> Side:
    return Side.NEAR if near_player(state, best_of) is player else Side.FAR


def apply_point(state: GameState, winner: Player, best_of: int,
                max_game_points: int = 40) -> Optional[GameState]:
    """Advance the state by one scored point.

    Returns ``None`` for impossible transitions (match already over, or the
    deuce cap exceeded — the cap only bounds the decoder lattice).
    """
    if match_over(state, best_of):
        return None
    sa = state.score_a + (1 if winner is Player.A else 0)
    sb = state.score_b + (1 if winner is Player.B else 0)
    if game_over(sa, sb):
        ga = state.games_a + (1 if winner is Player.A else 0)
        gb = state.games_b + (1 if winner is Player.B else 0)
        return GameState(state.game_index + 1, 0, 0, ga, gb)
    # deuce cap: only bounds a *still-running* game so the decoder lattice
    # stays finite; it must never block a legal game completion
    if sa + sb > 2 * max_game_points:
        return None
    return GameState(state.game_index, sa, sb, state.games_a, state.games_b)


def completes_game(state: GameState, winner: Player) -> bool:
    sa = state.score_a + (1 if winner is Player.A else 0)
    sb = state.score_b + (1 if winner is Player.B else 0)
    return game_over(sa, sb)


def is_game_point(state: GameState) -> bool:
    """Either player can end the game by winning this point."""
    sa, sb = state.score_a, state.score_b
    return (sa >= GAME_TARGET - 1 and sa - sb >= 1) or \
           (sb >= GAME_TARGET - 1 and sb - sa >= 1)


def is_deuce(state: GameState) -> bool:
    return state.score_a >= 10 and state.score_b >= 10


def is_pressure_point(state: GameState) -> bool:
    """Game point for either side, deuce, or tight endgame (>=8-8 within 1)."""
    if is_game_point(state) or is_deuce(state):
        return True
    sa, sb = state.score_a, state.score_b
    return min(sa, sb) >= 8 and abs(sa - sb) <= 1
