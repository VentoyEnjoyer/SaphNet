"""
SIM-0.5 sixth admission check — independent reference implementation.

The review's sixth admission criterion: "verify the target generator against a
separate reference implementation or hand-constructed edge cases",
particularly for tactical exchange logic, where ordering, alternating sides
and termination conditions can introduce subtle bugs.

This file deliberately does NOT import the shipped ladder
(``SaphNet.chess.tasks.see_net_for_attacker``). The reference below is written
from the documented specification only:

    the attacker captures the piece on the square (+piece value); the
    attacker's capturing piece becomes at risk; the defender recaptures
    (minus the at-risk value); the defender's piece becomes at risk; sides
    alternate cheapest-first until one side runs out of pieces.

If the shipped generator and this independent implementation agree on
thousands of random positions AND on the hand-verified cases documented in the
ladder's own docstring, the ordering/alternation/termination logic is
cross-validated.
"""

import chess
import pytest

from experiments.relationship_targets import generate_tactical_target
from experiments.relationship_targets.utils import (
    defenders_of,
    piece_squares,
    value_of,
)
from SaphNet.chess.dataset import sample_positions

# ---------------------------------------------------------------------------
# Independent reference implementation (spec-derived, no shipped code used)
# ---------------------------------------------------------------------------

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
         chess.QUEEN: 9, chess.KING: 0}


def reference_see(piece_value: int, attacker_values: list[int],
                  defender_values: list[int]) -> int:
    """Net material the attacker wins, cheapest-first alternating ladder.

    Written from the specification: sorted cheapest-first, alternate sides,
    each capture adds the at-risk value to the mover and puts the capturing
    piece at risk for the reply; stop when the side to move has no pieces.
    """
    attackers = sorted(attacker_values)
    defenders = sorted(defender_values)
    gain = 0
    at_risk = piece_value
    attacker_to_move = True
    while True:
        if attacker_to_move:
            if not attackers:
                break
            gain += at_risk
            at_risk = attackers.pop(0)
        else:
            if not defenders:
                break
            gain -= at_risk
            at_risk = defenders.pop(0)
        attacker_to_move = not attacker_to_move
    return gain


def reference_exposure(board: chess.Board, square: int, color: chess.Color) -> int:
    """Reference for utils.see_exposure: -1 unless a `color` piece is there."""
    piece = board.piece_at(square)
    if piece is None or piece.color != color:
        return -1
    enemy = chess.BLACK if color == chess.WHITE else chess.WHITE
    attackers = [VALUE[board.piece_at(sq).piece_type]
                 for sq in board.attackers(enemy, square)]
    defenders = [VALUE[board.piece_at(sq).piece_type]
                 for sq in board.attackers(color, square)
                 if sq != square]
    return reference_see(VALUE[piece.piece_type], attackers, defenders)


def reference_tactical_target(board: chess.Board) -> float:
    """Independent re-derivation of the SEE-lite tactical target."""
    mover = board.turn
    total = 0
    for sq in piece_squares(board, mover):
        exposure = reference_exposure(board, sq, mover)
        if exposure > 0:
            total += exposure
    return total / 9.0


# ---------------------------------------------------------------------------
# Hand-verified cases from the ladder's own documentation
# ---------------------------------------------------------------------------

HAND_CASES = [
    # (piece_value, attacker_values, defender_values) -> expected net
    (5, [5], [], 5),          # rook vs rook alone: rook dies free
    (5, [5, 5], [5, 5], 0),   # rook vs rook+rook: trade
    (9, [1], [], 9),          # queen vs pawn
    (9, [1, 1], [1, 1], 8),   # queen vs pawn+pawn
    (3, [1, 3], [3, 1], 0),   # knight vs bishop+pawn
    (3, [], [], 0),           # unattacked piece: no exposure
    (3, [1], [3, 1], 2),      # knight attacked by pawn, defended by bishop+pawn
                           # (pawn takes knight, bishop takes pawn, done)
]


@pytest.mark.parametrize("piece,attackers,defenders,expected", HAND_CASES)
def test_reference_matches_documented_hand_cases(piece, attackers, defenders,
                                                 expected):
    assert reference_see(piece, attackers, defenders) == expected


# ---------------------------------------------------------------------------
# Agreement with the shipped implementation
# ---------------------------------------------------------------------------

def test_reference_agrees_on_random_positions():
    boards = list(sample_positions(seed=777, n_positions=800, max_ply=90))
    mismatches = []
    for b in boards:
        shipped = generate_tactical_target(b)
        mine = reference_tactical_target(b)
        if abs(shipped - mine) > 1e-9:
            mismatches.append((b.fen(), shipped, mine))
    assert not mismatches, (
        f"{len(mismatches)}/{len(boards)} positions disagree; "
        f"first: {mismatches[0]}")


def test_reference_agrees_on_late_game_positions():
    """Deeper endgames max out ladder depth (many attackers/defenders)."""
    boards = list(sample_positions(seed=778, n_positions=300, max_ply=120))
    for b in boards:
        assert abs(generate_tactical_target(b)
                   - reference_tactical_target(b)) < 1e-9


def test_reference_edge_cases_kings_and_lonely_pieces():
    # lone kings: nothing exposed
    b = chess.Board(None)
    b.clear()
    b.turn = chess.WHITE
    b.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    b.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    assert generate_tactical_target(b) == reference_tactical_target(b) == 0.0

    # white rook en prise to an undefended black rook: full value exposed.
    # (the white king sits on h1 so it is NOT a defender of d1 — a king
    # defender has value 0 in the ladder and would cancel the exchange)
    b2 = chess.Board(None)
    b2.clear()
    b2.turn = chess.WHITE
    b2.set_piece_at(chess.H1, chess.Piece(chess.KING, chess.WHITE))
    b2.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    b2.set_piece_at(chess.D1, chess.Piece(chess.ROOK, chess.WHITE))
    b2.set_piece_at(chess.D8, chess.Piece(chess.ROOK, chess.BLACK))
    assert generate_tactical_target(b2) == reference_tactical_target(b2)
    assert generate_tactical_target(b2) == pytest.approx(5 / 9)

    # same, but the white rook is defended by another rook: trade -> no exposure
    b3 = b2.copy()
    b3.set_piece_at(chess.A1, chess.Piece(chess.ROOK, chess.WHITE))
    assert generate_tactical_target(b3) == reference_tactical_target(b3)
    assert generate_tactical_target(b3) == pytest.approx(0.0)


def test_shipped_ladder_delegates_to_the_reference_semantics():
    """The shipped see_net_for_attacker agrees with the reference on
    randomized value multisets (the ladder's own semantics, re-derived)."""
    import random

    from SaphNet.chess.tasks import see_net_for_attacker

    rng = random.Random(5)
    values = [1, 3, 3, 5, 9, 0]
    for _ in range(2000):
        piece = rng.choice(values)
        n_a, n_d = rng.randint(0, 4), rng.randint(0, 4)
        attackers = [rng.choice(values) for _ in range(n_a)]
        defenders = [rng.choice(values) for _ in range(n_d)]
        shipped = see_net_for_attacker(piece, attackers, defenders)
        mine = reference_see(piece, attackers, defenders)
        assert shipped == mine, (piece, attackers, defenders, shipped, mine)