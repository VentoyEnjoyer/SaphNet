"""
SIM-0.5 Task A — King safety.

Target definition (deterministic, side-to-move relative)
-------------------------------------------------------
For the side to move `S` and its opponent `O`:

```
exposure = Σ_{sq ∈ zone(S.king)} w(sq) · attack_weight(sq)
```

* `zone(S.king)` = the 3×3 squares around the moving side's king.
* `attack_weight(sq)` = value of the opponent attacker of `sq` if that
  attacker is itself defended, else 0.25 × its value. Attacking with an
  undefended piece is far less dangerous than attacking with a supported
  one, so undefended attackers are discounted to a quarter.
* `w(sq)` = 0 if the square is defended by a friendly piece, else
  (0.4 if the square is occupied by a friendly piece, else 1.0). Covered
  squares are safe; friendly-occupied squares still leak information through
  the attackers; empty uncovered squares are fully exposed.
* The whole sum is scaled by 0.1 so the final value is expressed in
  queen-equivalents, matching the other families' scale.

What it measures: the strength of *supported* enemy pressure on the squares
the moving king actually needs.

What it does not measure: mating patterns, king shelter by pawns
specifically, castling rights, or anything requiring search.

Expected descriptor dependencies: attack (who attacks what), defense (who
defends the zone), king_safety (zone geometry), occupancy.

Known edge cases: a missing king (impossible in a legal position — the
descriptor generator requires legal FENs) yields 0; a castled king's zone is
as exposed as an open king's.
"""

from __future__ import annotations

import chess

from experiments.relationship_targets.utils import (
    attacked_by_defended_piece,
    attackers_of,
    defenders_of,
    king_zone_squares,
    opponent,
    value_of,
)


def generate_king_safety_target(board: chess.Board) -> float:
    """Side-to-move king exposure in queen-equivalents (higher = weaker king)."""
    mover = board.turn
    enemy = opponent(mover)
    king_sq = board.king(mover)
    if king_sq is None:
        return 0.0

    zone = king_zone_squares(board, mover)

    exposure = 0.0
    for sq in zone:
        # A square is "covered" only by defenders other than the king itself:
        # the king is the piece being sheltered, so its own adjacency does not
        # count as protection.
        square_defenders = defenders_of(board, sq, mover)
        covered = len(square_defenders) > 0 and square_defenders != [king_sq]
        occupied_by_mover = (
            board.piece_at(sq) is not None and board.piece_at(sq).color == mover
        )
        if covered:
            continue
        sq_weight = 0.4 if occupied_by_mover else 1.0

        for attacker_sq in attackers_of(board, sq, enemy):
            attacker_val = value_of(board, attacker_sq)
            if attacker_val == 0:
                continue  # king "attacks"
            is_supported = attacked_by_defended_piece(board, sq, attacker_sq, enemy)
            attack_factor = 1.0 if is_supported else 0.25
            exposure += sq_weight * attack_factor * attacker_val

    return exposure * 0.1