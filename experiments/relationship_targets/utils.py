"""
Shared deterministic chess helpers for the SIM-0.5 relationship targets.

Nothing here is random. Every function is a pure function of a python-chess
`Board`, so identical FENs always produce identical results.

Key rule enforced throughout: **attacked ≠ lost**. All tactical reasoning goes
through `see_ladder_net`, the cheapest-first capture ladder in
`SaphNet/chess/tasks.py`, which handles recapture.
"""

from __future__ import annotations

import chess

from SaphNet.chess.tasks import PIECE_VALUES, see_net_for_attacker

KING_VAL = PIECE_VALUES[chess.KING]
PAWN_VAL = PIECE_VALUES[chess.PAWN]
KNIGHT_VAL = PIECE_VALUES[chess.KNIGHT]
BISHOP_VAL = PIECE_VALUES[chess.BISHOP]
ROOK_VAL = PIECE_VALUES[chess.ROOK]
QUEEN_VAL = PIECE_VALUES[chess.QUEEN]


def opponent(color: chess.Color) -> chess.Color:
    """The other side."""
    return chess.BLACK if color == chess.WHITE else chess.WHITE


def piece_squares(board: chess.Board, color: chess.Color,
                  piece_type: chess.PieceType | None = None) -> list[int]:
    """Squares of `color`'s pieces, optionally filtered by type."""
    return [sq for sq, p in board.piece_map().items()
            if p.color == color and (piece_type is None or p.piece_type == piece_type)]


def king_zone_squares(board: chess.Board, color: chess.Color) -> list[int]:
    """3×3 squares around `color`'s king (empty list if king is missing)."""
    king_sq = board.king(color)
    if king_sq is None:
        return []
    kf, kr = chess.square_file(king_sq), chess.square_rank(king_sq)
    zone = []
    for f in range(max(0, kf - 1), min(8, kf + 2)):
        for r in range(max(0, kr - 1), min(8, kr + 2)):
            zone.append(chess.square(f, r))
    return zone


def attackers_of(board: chess.Board, square: int, color: chess.Color) -> list[int]:
    """Squares of `color`'s pieces attacking `square` (geometric, pin-independent)."""
    return list(board.attackers(color, square))


def defenders_of(board: chess.Board, square: int, color: chess.Color) -> list[int]:
    """Squares of `color`'s pieces attacking a square occupied by `color`."""
    return [sq for sq in attackers_of(board, square, color) if sq != square]


def value_of(board: chess.Board, square: int) -> int:
    """Piece value on `square` (0 if empty)."""
    piece = board.piece_at(square)
    return PIECE_VALUES[piece.piece_type] if piece is not None else 0


def ladder_values(board: chess.Board, squares: list[int]) -> list[int]:
    """Values of the pieces on `squares` (for SEE ladders)."""
    return [value_of(board, sq) for sq in squares]


def is_defended(board: chess.Board, square: int, color: chess.Color) -> bool:
    """Is a `color` piece on `square` defended by a friendly piece?"""
    piece = board.piece_at(square)
    if piece is None or piece.color != color:
        return False
    return len(defenders_of(board, square, color)) > 0


def attacked_by_defended_piece(
    board: chess.Board,
    target_sq: int,
    attacker_sq: int,
    attacker_color: chess.Color,
) -> bool:
    """
    Is the attacker at `attacker_sq` itself defended by a friendly piece?

    This is the difference between "attacked by a hanging piece" (usually
    harmless) and "attacked by a supported piece" (usually serious), and it is
    why these targets are not mere counting tasks.
    """
    return is_defended(board, attacker_sq, attacker_color)


def see_exposure(board: chess.Board, square: int, color: chess.Color) -> int:
    """
    Net material the opponent wins by capturing the `color` piece on `square`
    through the cheapest-first capture ladder (positive = the piece is lost
    in material).

    Uses geometric attackers/defenders; pins and x-rays are not modelled
    (documented limitation of every tactical target in this package).
    """
    piece = board.piece_at(square)
    if piece is None or piece.color != color:
        return -1
    enemy = opponent(color)
    attackers = attackers_of(board, square, enemy)
    defenders = defenders_of(board, square, color)
    return see_net_for_attacker(
        PIECE_VALUES[piece.piece_type],
        ladder_values(board, attackers),
        ladder_values(board, defenders),
    )