"""
SIM-0.5 Task C — Piece coordination.

Target definition (deterministic, side-to-move relative)
-------------------------------------------------------
```
coordination = 0.1 · Σ_{piece ∘ S} value(piece) · defenders(piece) - 0.05 · (same for O)
```

* `defenders(piece)` is the number of friendly pieces attacking that piece's
  square, so the term measures how much of the mover's material is
  *connected and supported* (as opposed to isolated, which is what the other
  two proxy targets in the suite weight).
* The opponent term is subtracted at half weight, so a position where the
  mover's pieces are better connected than the enemy's scores positive.

What it measures: friendly support / connected-rooks / defended-piece
structure.

What it does not measure: shared attacks on a common enemy target (that is
the attack family), pawn chains specifically, or coordination with future
moves.

Expected descriptor dependencies: defense, pawn_structure, alignment
(defended pawn chains are the canonical connected structure).

Known edge cases: a lone defended king contributes 0 (king value 0); the
divisor is fixed so the scale is in queen-equivalents only by convention,
since the count of defenders is unbounded — capped implicitly by material
present.
"""

from __future__ import annotations

import chess

from experiments.relationship_targets.utils import defenders_of, piece_squares, value_of


def generate_coordination_target(board: chess.Board) -> float:
    """Side-to-move coordination score in (rough) queen-equivalents."""
    mover = board.turn
    enemy = chess.BLACK if mover == chess.WHITE else chess.WHITE

    own_score = 0
    for sq in piece_squares(board, mover):
        own_score += value_of(board, sq) * len(defenders_of(board, sq, mover))

    enemy_score = 0
    for sq in piece_squares(board, enemy):
        enemy_score += value_of(board, sq) * len(defenders_of(board, sq, enemy))

    return 0.1 * own_score - 0.05 * enemy_score