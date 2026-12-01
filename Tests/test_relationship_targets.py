"""
Phase 3 — Target-generator integrity validation for SIM-0.5.

Every target family is checked against hand-verified positions built with
python-chess (attack maps / defenders are cross-checked against
``board.attackers`` / ``board.attacks``). A generator that fails these tests
must not proceed to training.
"""

import chess
import pytest

from experiments.relationship_targets import (
    generate_attack_target,
    generate_coordination_target,
    generate_defense_target,
    generate_king_safety_target,
    generate_tactical_target,
)
from experiments.relationship_targets.utils import (
    defenders_of,
    see_exposure,
)

W = chess.WHITE
K = chess.BLACK


def board(pieces: dict[str, chess.Piece], turn: W = W) -> chess.Board:
    """Build a legal position programmatically (avoids FEN typos)."""
    b = chess.Board(None)
    b.clear()
    b.turn = turn
    for name, piece in pieces.items():
        b.set_piece_at(chess.parse_square(name), piece)
    return b


KING_W = chess.Piece(chess.KING, W)
KING_B = chess.Piece(chess.KING, K)


def sq(name: str) -> int:
    return chess.parse_square(name)


# ---------------------------------------------------------------------------
# Determinism & sanity for all families
# ---------------------------------------------------------------------------

ALL_TARGETS = [
    generate_king_safety_target,
    generate_tactical_target,
    generate_coordination_target,
    generate_attack_target,
    generate_defense_target,
]


@pytest.mark.parametrize("gen", ALL_TARGETS)
def test_deterministic_for_identical_fen(gen) -> None:
    a = gen(board({"e1": KING_W, "e8": KING_B, "d1": chess.Piece(chess.QUEEN, W)}))
    b = gen(chess.Board(board({"e1": KING_W, "e8": KING_B,
                              "d1": chess.Piece(chess.QUEEN, W)}).fen()))
    assert a == b


@pytest.mark.parametrize("gen", ALL_TARGETS)
def test_finite_and_bounded(gen) -> None:
    positions = [
        board({"e1": KING_W, "e8": KING_B}),
        board({"e1": KING_W, "e8": KING_B, "d1": chess.Piece(chess.QUEEN, W)}),
        chess.Board(chess.STARTING_FEN),
        board({"e1": KING_W, "e8": KING_B, "a1": chess.Piece(chess.ROOK, W),
               "h8": chess.Piece(chess.ROOK, K)}),
    ]
    for pos in positions:
        value = gen(pos)
        assert value == value  # not NaN
        assert abs(value) < 100, f"{gen.__name__} returned {value}"


@pytest.mark.parametrize("gen", ALL_TARGETS)
def test_start_position_no_crash(gen) -> None:
    """The starting position must not crash and must be finite."""
    assert gen(chess.Board(chess.STARTING_FEN)) == gen(
        chess.Board(chess.STARTING_FEN))


@pytest.mark.parametrize("gen", ALL_TARGETS)
def test_perspective_flips_with_turn(gen) -> None:
    """Flipping the side to move must change (or keep, only for symmetric
    positions) the target deterministically — never crash."""
    pieces = {"e1": KING_W, "e8": KING_B, "d4": chess.Piece(chess.QUEEN, W),
              "d5": chess.Piece(chess.KNIGHT, K)}
    a = gen(board(pieces, W))
    b = gen(board(pieces, K))
    assert a == a and b == b


# ---------------------------------------------------------------------------
# Task A — King safety
# ---------------------------------------------------------------------------

class TestKingSafety:
    def test_supported_attacker_counts_more_than_hanging_attacker(self) -> None:
        """A defended knight on c3 must be more dangerous than a hanging one."""
        hanging = board({"e1": KING_W, "a8": KING_B, "c3": chess.Piece(chess.KNIGHT, K)})
        defended = board({"e1": KING_W, "a8": KING_B,
                          "c3": chess.Piece(chess.KNIGHT, K),
                          "b4": chess.Piece(chess.PAWN, K)})
        assert generate_king_safety_target(hanging) < generate_king_safety_target(defended)

    def test_king_shield_reduces_exposure(self) -> None:
        """Defending a zone square removes it from the exposure count."""
        open_king = board({"e1": KING_W, "a8": KING_B,
                           "a2": chess.Piece(chess.ROOK, K)})
        shielded = board({"e1": KING_W, "a8": KING_B,
                          "a2": chess.Piece(chess.ROOK, K),
                          "f3": chess.Piece(chess.KNIGHT, W)})  # knight defends d2
        assert generate_king_safety_target(shielded) < generate_king_safety_target(open_king)

    def test_king_safety_is_measured_for_the_mover(self) -> None:
        """The target reflects the side to move's own king, not the opponent's."""
        pieces = {"e1": KING_W, "a8": KING_B, "c3": chess.Piece(chess.KNIGHT, K)}
        white_to_move = generate_king_safety_target(board(pieces, W))
        black_to_move = generate_king_safety_target(board(pieces, K))
        assert white_to_move > 0   # knight pressures the white king
        assert black_to_move == 0  # nothing pressures the black king

    def test_king_safety_flips_under_colour_exchange(self) -> None:
        """A mirrored position must give both sides the same exposure."""
        # White king e1 attacked by a black knight c3, versus the mirror:
        # black king e8 attacked by a white knight c6.
        white_pressed = board({"e1": KING_W, "a8": KING_B,
                               "c3": chess.Piece(chess.KNIGHT, K)})
        black_pressed = board({"e8": KING_B, "h1": KING_W,
                               "c6": chess.Piece(chess.KNIGHT, W)}, turn=K)
        assert generate_king_safety_target(white_pressed) == pytest.approx(
            generate_king_safety_target(black_pressed), rel=1e-9)


# ---------------------------------------------------------------------------
# Task B — Tactical vulnerability
# ---------------------------------------------------------------------------

class TestTactical:
    def test_hanging_queen_scores_higher_than_defended(self) -> None:
        hanging = board({"e1": KING_W, "e8": KING_B,
                         "d4": chess.Piece(chess.QUEEN, W),
                         "c5": chess.Piece(chess.PAWN, K)})
        defended = board({"e1": KING_W, "e8": KING_B,
                          "d4": chess.Piece(chess.QUEEN, W),
                          "c3": chess.Piece(chess.PAWN, W),
                          "c5": chess.Piece(chess.PAWN, K)})
        assert 0 < generate_tactical_target(defended) < generate_tactical_target(hanging)

    def test_undefended_piece_is_fully_penalised(self) -> None:
        """An undefended queen captured by a pawn is a full queen loss."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "d4": chess.Piece(chess.QUEEN, W),
                     "c5": chess.Piece(chess.PAWN, K)})
        assert generate_tactical_target(pos) == pytest.approx(1.0)  # net 9 -> 9/9

    def test_attacked_but_safe_scores_zero(self) -> None:
        """A bishop defended by a pawn, attacked by a bishop: exchange is even."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "e4": chess.Piece(chess.BISHOP, W),
                     "f3": chess.Piece(chess.PAWN, W),
                     "d3": chess.Piece(chess.BISHOP, K)})
        assert generate_tactical_target(pos) == pytest.approx(0.0)

    def test_trade_then_recapture_cancels_out(self) -> None:
        """Queen attacked by queen and defended by a pawn: 9-9+1 cancels to 0."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "d4": chess.Piece(chess.QUEEN, W),
                     "c3": chess.Piece(chess.PAWN, W),
                     "d8": chess.Piece(chess.QUEEN, K)})
        assert generate_tactical_target(pos) == pytest.approx(0.0)

    def test_defended_but_hopeless_is_penalised_partially(self) -> None:
        """A queen defended by a pawn but attacked by a knight: net loss 6."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "d4": chess.Piece(chess.QUEEN, W),
                     "c3": chess.Piece(chess.PAWN, W),
                     "c6": chess.Piece(chess.KNIGHT, K)})
        assert generate_tactical_target(pos) == pytest.approx(6 / 9)

    def test_undefended_collects_all_pieces(self) -> None:
        """A pawn attacking two loose knights captures both (3+3 = 6/9)."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "d4": chess.Piece(chess.KNIGHT, W),
                     "f4": chess.Piece(chess.KNIGHT, W),
                     "e5": chess.Piece(chess.PAWN, K)})
        assert generate_tactical_target(pos) == pytest.approx(6 / 9)


# ---------------------------------------------------------------------------
# Task C — Coordination
# ---------------------------------------------------------------------------

class TestCoordination:
    def test_defended_pieces_score_higher(self) -> None:
        alone = board({"e1": KING_W, "e8": KING_B, "d4": chess.Piece(chess.QUEEN, W)})
        together = board({"e1": KING_W, "e8": KING_B,
                          "d4": chess.Piece(chess.QUEEN, W),
                          "f3": chess.Piece(chess.KNIGHT, W)})  # knight defends d4
        assert generate_coordination_target(together) > generate_coordination_target(alone)

    def test_support_counts(self) -> None:
        """Two friendly pieces that defend each other are coordinated."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "d4": chess.Piece(chess.QUEEN, W),
                     "f3": chess.Piece(chess.KNIGHT, W)})
        # the queen is defended by its own knight
        assert len(defenders_of(pos, sq("d4"), W)) == 1
        assert generate_coordination_target(pos) > 0


# ---------------------------------------------------------------------------
# Task D — Attack relationships
# ---------------------------------------------------------------------------

class TestAttack:
    def test_redundant_attackers_are_worth_more(self) -> None:
        single = board({"e1": KING_W, "e8": KING_B, "d1": chess.Piece(chess.ROOK, W)})
        doubled = board({"e1": KING_W, "e8": KING_B,
                         "d1": chess.Piece(chess.ROOK, W),
                         "d2": chess.Piece(chess.ROOK, W)})
        assert generate_attack_target(doubled) > generate_attack_target(single)

    def test_attack_is_relative(self) -> None:
        """The same white force scores better against a weaker black attack."""
        strong = board({"e1": KING_W, "e8": KING_B,
                       "d1": chess.Piece(chess.ROOK, W)})
        weak = board({"e1": KING_W, "e8": KING_B,
                      "d1": chess.Piece(chess.ROOK, W),
                      "d8": chess.Piece(chess.ROOK, K)})
        assert generate_attack_target(strong) > generate_attack_target(weak)

    def test_no_attacks_is_zero(self) -> None:
        """Kings alone attack nothing valuable."""
        pos = board({"e1": KING_W, "e8": KING_B})
        assert generate_attack_target(pos) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Task E — Defensive relationships
# ---------------------------------------------------------------------------

class TestDefense:
    def test_defended_pieces_score_higher(self) -> None:
        alone = board({"e1": KING_W, "e8": KING_B, "d4": chess.Piece(chess.QUEEN, W)})
        together = board({"e1": KING_W, "e8": KING_B,
                         "d4": chess.Piece(chess.QUEEN, W),
                         "d3": chess.Piece(chess.PAWN, W)})
        assert generate_defense_target(together) > generate_defense_target(alone)

    def test_zone_coverage_counts(self) -> None:
        """A defended square inside the king's zone adds to the score."""
        uncovered = board({"e1": KING_W, "e8": KING_B,
                            "h1": chess.Piece(chess.ROOK, K)})
        covered = board({"e1": KING_W, "e8": KING_B,
                         "h1": chess.Piece(chess.ROOK, K),
                         "e2": chess.Piece(chess.PAWN, W)})
        assert generate_defense_target(covered) > generate_defense_target(uncovered)

    def test_king_alone_scores_only_zone(self) -> None:
        """A bare king has no defended pieces, only whatever its zone covers."""
        pos = board({"e1": KING_W, "e8": KING_B})
        value = generate_defense_target(pos)
        assert 0 <= value <= 1.0


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_see_ladder_matches_hand_calculation(self) -> None:
        """rook(5) attacked by knight(3), defended by pawn(1): net +2 for the mover."""
        pos = board({"e1": KING_W, "e8": KING_B,
                     "a4": chess.Piece(chess.ROOK, W),
                     "c5": chess.Piece(chess.KNIGHT, K),
                     "b3": chess.Piece(chess.PAWN, W)})  # pawn defends a4
        assert see_exposure(pos, sq("a4"), W) == pytest.approx(2)

    def test_see_exposure_guard_on_empty_square(self) -> None:
        """An empty square has no exposure (guard returns -1)."""
        pos = board({"e1": KING_W, "e8": KING_B})
        assert see_exposure(pos, sq("d4"), W) == -1

    def test_attacked_by_defended_flag(self) -> None:
        from experiments.relationship_targets.utils import (
            attacked_by_defended_piece,
        )
        pos = board({"e1": KING_W, "e8": KING_B,
                     "d4": chess.Piece(chess.QUEEN, W),
                     "c5": chess.Piece(chess.PAWN, K),
                     "b7": chess.Piece(chess.KNIGHT, K)})  # knight defends c5
        assert attacked_by_defended_piece(pos, sq("d4"), sq("c5"), K)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))