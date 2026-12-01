"""
SIM-0.5 Task D — Attack relationships.

Target definition (deterministic, side-to-move relative)
-------------------------------------------------------
```
force = Σ_{S.piece p} value(p) · (1 + redundancy(p))
loss  = Σ_{O.piece q} value(q) · (1 + redundancy(q))
target = 0.1 · (force - loss)
```

* `redundancy(p)` is the number of *other* friendly pieces that attack the
  same squares `p` attacks — so a doubled rook pair or a queen+knight volley
  scores higher than a lone attacker.
* The subtraction of the opponent's own force is weighted equally, so the
  target measures **relative** attacking pressure rather than raw material.

What it measures: supported, redundant attacking force vs the opponent's.

What it does not measure: mate threats, whether attacks are actually
playable, or discovered attacks.

Expected descriptor dependencies: attack (who attacks what), control
(redundancy is aggregated over controlled squares).
"""

from __future__ import annotations

import chess

from experiments.relationship_targets.utils import opponent, piece_squares


def _redundancy_weighted_force(board: chess.Board, color: chess.Color) -> int:
    """Σ value · (1 + # other friendly pieces attacking the same squares)."""
    total = 0
    squares_of_color = piece_squares(board, color)

    for sq in squares_of_color:
        attacker_val = board.piece_at(sq).piece_type
        value = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                 chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}[attacker_val]
        if value == 0:
            continue

        attacked = set(board.attacks(sq))
        redundancy = 0
        for other_sq in squares_of_color:
            if other_sq == sq:
                continue
            if attacked & set(board.attacks(other_sq)):
                redundancy += 1
        total += value * (1 + redundancy)
    return total


def generate_attack_target(board: chess.Board) -> float:
    """Side-to-move relative attack pressure (queen-equivalents, scaled)."""
    mover = board.turn
    enemy = opponent(mover)
    force = _redundancy_weighted_force(board, mover)
    loss = _redundancy_weighted_force(board, enemy)
    return 0.1 * (force - loss)