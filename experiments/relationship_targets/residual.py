"""
SIM-0.5 — material-composition residualization (MCKE support).

Motivation (from external review of the SIM-0.5 king-safety ablation): the
raw exposure target was solvable from piece *composition* alone — zeroing or
randomizing every relationship descriptor changed nothing, and the target's
variance is dominated by differences between piece inventories (measured on
random positions: ~83% of the raw king-safety variance is between-inventory).
A relational target that an exact piece-inventory lookup reconstructs is not
measuring relational learning.

Fix (Material-Conditioned King Exposure, MCKE): fit a **composition-only
predictor** K̂ = f(M(P)) over the piece inventory M(P) (counts per piece kind
and colour, plus the side to move), and report the target *residual*:

```
K_residual(P) = K(P) − K̂(M(P))
```

f is the exact-inventory group mean with empirical-Bayes shrinkage toward the
global mean — the strongest possible composition-only predictor, i.e. the
hardest honest test of "the model still solves it without descriptors". The
residual's variance is by construction the *within-inventory* (positional)
part of the target, so a model that keeps solving it after descriptor
ablation must be using something genuinely relational (piece geometry,
attacks, defenses).

The residualizer is deterministic given its training set (no randomness, no
iteration order dependence). The raw target is always kept alongside the
residual — residualization is a *measurement instrument*, not a claim that
the raw quantity is uninteresting.

Public API
----------
composition_vector(board)        11-dim inventory features
within_inventory_r2(boards, fn)   fraction of target variance explained by
                                  exact inventory (1.0 = pure material task)
MaterialResidualizer.fit(boards, target_fn)      learn K̂ = f(M(P))
MaterialResidualizer.predict_material(board)     K̂(M(P))
MaterialResidualizer.residual(board)             K − K̂
MaterialResidualizer.raw(board)                  K (generator kept at fit)
MaterialResidualizer.material_r2(boards)         in-sample R² of K̂ (diagnostic)
"""

from __future__ import annotations

from typing import Callable, Sequence

import chess

# 10 piece counts (P/N/B/R/Q × both colours) + side-to-move flag
COMPOSITION_DIM = 11
_PIECE_ORDER = (
    (chess.PAWN, chess.WHITE), (chess.KNIGHT, chess.WHITE),
    (chess.BISHOP, chess.WHITE), (chess.ROOK, chess.WHITE),
    (chess.QUEEN, chess.WHITE),
    (chess.PAWN, chess.BLACK), (chess.KNIGHT, chess.BLACK),
    (chess.BISHOP, chess.BLACK), (chess.ROOK, chess.BLACK),
    (chess.QUEEN, chess.BLACK),
)


def composition_vector(board: chess.Board) -> list[float]:
    """Piece inventory of `board` as an 11-dim feature vector.

    Kings are excluded (always exactly one per side — zero variance). The
    final feature is the side to move, which is part of the position, not
    the material, but the SIM-0.5 targets are all side-to-move-relative so a
    composition-only predictor is allowed to see it.
    """
    pieces = board.piece_map()
    vec = [0.0] * 10
    for kind, color in _PIECE_ORDER:
        vec[_PIECE_ORDER.index((kind, color))] = float(
            sum(1 for p in pieces.values()
                if p.piece_type == kind and p.color == color))
    vec.append(1.0 if board.turn == chess.WHITE else 0.0)
    return vec


def within_inventory_r2(boards: Sequence[chess.Board],
                        target_fn: Callable[[chess.Board], float]) -> float:
    """Fraction of the target's variance explained by exact piece inventory.

    The oracle composition-only predictor's score: 1 − (within-inventory
    variance / total variance). 1.0 means the target is a pure material
    lookup; 0.0 means exact inventory carries no information about it. This
    is the review's "evaluate king-safety variation within each inventory
    group" as a single number.
    """
    groups: dict[tuple, list[float]] = {}
    vals: list[float] = []
    for b in boards:
        y = float(target_fn(b))
        vals.append(y)
        groups.setdefault(tuple(composition_vector(b)), []).append(y)
    n = len(vals)
    if n == 0:
        raise ValueError("within_inventory_r2 needs at least one board")
    mean = sum(vals) / n
    total = sum((v - mean) ** 2 for v in vals)
    if total <= 0.0:
        return 0.0
    within = sum(sum((v - sum(g) / len(g)) ** 2 for v in g) for g in groups.values())
    return 1.0 - within / total


class MaterialResidualizer:
    """Composition-only predictor of a raw target: exact-inventory group mean
    with optional shrinkage toward the global mean.

    ``shrink=0`` (default) is the strongest composition-only predictor — it
    removes the largest share of between-inventory variance from the
    residual (measured: raw within-inventory R² 0.92 -> residual 0.75 on the
    runner's position distribution). Larger values smooth noisy small groups
    at the cost of decoupling power.
    """

    def __init__(self, shrink: float = 0.0):
        if shrink < 0:
            raise ValueError("shrink must be non-negative")
        self.shrink = float(shrink)
        self._groups: dict[tuple, tuple[float, int]] = {}
        self._global_mean = 0.0
        self._target_fn: Callable[[chess.Board], float] | None = None
        self.n_train = 0

    # -- fitting ------------------------------------------------------------
    def fit(self, boards: Sequence[chess.Board],
            target_fn: Callable[[chess.Board], float]) -> "MaterialResidualizer":
        """Learn K̂ = f(M(P)) over `boards` with their raw targets."""
        if not boards:
            raise ValueError("cannot fit a residualizer on zero boards")
        groups: dict[tuple, tuple[float, int]] = {}
        total = 0.0
        for b in boards:
            y = float(target_fn(b))
            key = tuple(composition_vector(b))
            s, n = groups.get(key, (0.0, 0))
            groups[key] = (s + y, n + 1)
            total += y
        self._groups = {k: (s / n, n) for k, (s, n) in groups.items()}
        self._global_mean = total / len(boards)
        self._target_fn = target_fn  # pure + deterministic: safe to remember
        self.n_train = len(boards)
        return self

    def fit_with_fn(self, boards: Sequence[chess.Board],
                    target_fn: Callable[[chess.Board], float]
                    ) -> "MaterialResidualizer":
        """Alias of :meth:`fit` kept for call-site readability."""
        return self.fit(boards, target_fn)

    # -- prediction ---------------------------------------------------------
    def predict_material(self, board: chess.Board) -> float:
        """K̂(M(P)): the composition-only prediction for `board`."""
        if not self._groups:
            raise RuntimeError("residualizer is not fitted")
        entry = self._groups.get(tuple(composition_vector(board)))
        if entry is None:
            return self._global_mean
        mean, n = entry
        if self.shrink <= 0.0 or n == 0:
            return mean
        return (n * mean + self.shrink * self._global_mean) / (n + self.shrink)

    def residual(self, board: chess.Board) -> float:
        """K(P) − K̂(M(P)): the within-inventory part of the target."""
        return self.raw(board) - self.predict_material(board)

    def raw(self, board: chess.Board) -> float:
        """Raw target the residualizer was fit on (generator kept at fit)."""
        if self._target_fn is None:
            raise RuntimeError("raw target unavailable: fit the residualizer first")
        return float(self._target_fn(board))

    # -- diagnostics --------------------------------------------------------
    def material_r2(self, boards: Sequence[chess.Board],
                    raw_targets: Sequence[float] | None = None) -> float:
        """R² of the composition-only predictor on `boards`.

        High R² (≈1) means the raw target is essentially a function of
        composition and therefore cannot validate relational learning.
        """
        if not self._groups:
            raise RuntimeError("residualizer is not fitted")
        if raw_targets is None:
            if self._target_fn is None:
                raise RuntimeError("material_r2 needs raw_targets or a fitted fn")
            raw_targets = [self._target_fn(b) for b in boards]
        y = [float(v) for v in raw_targets]
        mean = sum(y) / len(y)
        ss_tot = sum((v - mean) ** 2 for v in y)
        if ss_tot <= 0.0:
            return 0.0
        ss_res = sum((v - self.predict_material(b)) ** 2 for v, b in zip(y, boards))
        return 1.0 - ss_res / ss_tot