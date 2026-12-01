"""
SIM-0.5 Task E — Defensive relationships.

Target definition (deterministic, side-to-move relative)
-------------------------------------------------------
```
coverage = 0.1 · Σ_{S.piece p} (value(p) + Σ_{sq ∈ zone(S.king)} 1[sq defended])
```

* The first term weights how much of the mover's own material is defended
  (`see_exposure ≤ 0`, i.e. not losing material if captured).
* The second term counts controlled squares inside the king's zone, so
  protecting the king's escape squares contributes to the score.
* The enemy's equivalent is not subtracted — the target is deliberately
  one-sided, since "my defensive structure" is a property of the position
  that does not depend on the opponent's equivalent structure being better
  or worse.

What it measures: defensive redundancy over own pieces and covered king-zone
squares.

What it does not measure: prophylaxis, defensive timing, or pawn shelter
quality beyond zone coverage.

Expected descriptor dependencies: defense, control, king_safety.
"""

from __future__ import annotations

import chess

from experiments.relationship_targets.utils import (
    defenders_of,
    king_zone_squares,
    piece_squares,
    see_exposure,
    value_of,
)


def generate_defense_target(board: chess.Board) -> float:
    """Side-to-move defensive strength (queen-equivalents, scaled)."""
    mover = board.turn
    score = 0

    for sq in piece_squares(board, mover):
        piece_val = value_of(board, sq)
        if piece_val == 0:
            continue
        if see_exposure(board, sq, mover) <= 0:
            score += piece_val
        score += len(defenders_of(board, sq, mover))

    zone = king_zone_squares(board, mover)
    for zsq in zone:
        if len(defenders_of(board, zsq, mover)) > 0:
            score += 1

    return score * 0.1