"""
SIM-0.5 Task B — Tactical vulnerability.

Target definition (deterministic, side-to-move relative)
-------------------------------------------------------
For every piece of the side to move `S`:

```
exposure = Σ_{piece ∘ S} max(0, see_exposure(board, sq, S))
```

* `see_exposure` is the cheapest-first capture ladder
  (`SaphNet/chess/tasks.see_net_for_attacker`): a defended piece that wins
  the exchange contributes 0 or negative, a piece that is attacked *and*
  undefended contributes its full value, and a defended piece whose defender
  would lose the exchange contributes the net loss.
* Only positive (losing) exposure is summed, so a piece that is attacked but
  tactically sound contributes nothing — this is the "attacked ≠ lost" rule.

What it measures: the material the moving side stands to lose to immediate
captures.

What it does not measure: pins, skewers, discovered attacks, x-rays,
forcing sequences beyond the immediate capture ladder, or king safety.

Expected descriptor dependencies: attack (who attacks what), defense (who
defends the attacked pieces).

Known edge cases: an attacked king is not scored (its value is 0 in the
ladder, and positions where the king is capturable are illegal); a piece
protected by a pinned defender is scored as if the defender counted, since
pins are outside the ladder model.
"""

from __future__ import annotations

import chess

from experiments.relationship_targets.utils import (
    piece_squares,
    see_exposure,
)


def generate_tactical_target(board: chess.Board) -> float:
    """Side-to-move tactical exposure in queen-equivalents (higher = more loose)."""
    mover = board.turn
    total = 0
    for sq in piece_squares(board, mover):
        exposure = see_exposure(board, sq, mover)
        if exposure > 0:
            total += exposure
    return total / 9.0  # queen-equivalents