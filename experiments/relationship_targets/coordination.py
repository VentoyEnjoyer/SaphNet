"""
SIM-0.5 Task C — Piece coordination.

Target definition (deterministic, side-to-move relative)
-------------------------------------------------------
```
coordination = 0.1 · (support(S) / |S|) - 0.05 · (support(O) / |O|)
support(C)   = Σ_{piece ∘ C} value(piece) · defenders(piece)
```

* `defenders(piece)` is the number of friendly pieces attacking that piece's
  square, so `support` measures how much of a side's material is *connected
  and supported* (as opposed to isolated, which is what the other proxy
  targets in the suite weight).
* The per-side sum is **normalized by the side's own piece count** (the
  eligible pair count): without the divisor the target grows monotonically
  with the amount of material on the board, and a piece-count-only baseline
  solves it. With the divisor the score is "support per piece", so adding a
  lone unsupported piece lowers the score and adding a connected one raises
  it — the quantity cannot be reconstructed from material composition alone.
* The opponent term is subtracted at half weight, so a position where the
  mover's pieces are better connected than the enemy's scores positive.

What it measures: friendly support / connected-rooks / defended-piece
structure *relative to the material present*.

What it does not measure: shared attacks on a common enemy target (that is
the attack family), pawn chains specifically, or coordination with future
moves.

Expected descriptor dependencies: defense, pawn_structure, alignment
(defended pawn chains are the canonical connected structure).

Known edge cases: a lone defended king contributes 0 (king value 0); a side
with a single piece has divisor 1 by convention (never a divide-by-zero);
the scale stays in queen-equivalents per piece.
"""

from __future__ import annotations

import chess

from experiments.relationship_targets.utils import defenders_of, piece_squares, value_of


def _support(board: chess.Board, color: chess.Color) -> tuple[float, int]:
    """(value-weighted defended material, piece count) for `color`."""
    squares = piece_squares(board, color)
    score = 0
    for sq in squares:
        score += value_of(board, sq) * len(defenders_of(board, sq, color))
    return score, len(squares)


def generate_coordination_target(board: chess.Board) -> float:
    """Side-to-move coordination score in (rough) queen-equivalents per piece."""
    mover = board.turn
    enemy = chess.BLACK if mover == chess.WHITE else chess.WHITE

    own_score, own_pieces = _support(board, mover)
    enemy_score, enemy_pieces = _support(board, enemy)

    own = own_score / max(1, own_pieces)
    theirs = enemy_score / max(1, enemy_pieces)
    return 0.1 * own - 0.05 * theirs