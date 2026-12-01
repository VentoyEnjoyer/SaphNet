"""
SIM-0.5 — how linearly decodable is each target from the descriptors?

The SIM-0.5 targets are generated from the same chess quantities the
relationship descriptors encode. The earlier review called this a circularity
risk: if a target is a (weighted) sum of descriptor channels, a *linear probe
over those channels* solves it and no relational architecture is required.

This script measures it directly: for each target family it builds the same
7,104-dim pooled descriptor features the ``baseline`` arm uses (mean-pooled
sq_sq/sq_pc/pc_sq/pc_pc channels) and fits a closed-form ridge to the target.
Holdout R² answers "how much of this target is linearly decodable from the
descriptors alone", per family. A family with R² ≈ 1 cannot validate relational
learning; a family with low R² and a positive descriptor-ablation result
(like tactical) is a genuine instrument.

Also reports the composition-only within-inventory R² for contrast, and writes
`experiments/results/sim05_target_linearity.txt`.

Usage:
  python -m experiments.exp_target_linearity [--positions 400] [--seed 21]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from experiments.relationship_targets import (
    generate_attack_target,
    generate_coordination_target,
    generate_defense_target,
    generate_king_safety_target,
    generate_tactical_target,
)
from experiments.relationship_targets.residual import (
    composition_vector,
    within_inventory_r2,
)
from experiments.sim03_harness import PositionRecord
from SaphNet.chess.dataset import sample_positions

RESULTS_FILE = "experiments/results/sim05_target_linearity.txt"

TARGETS = {
    "king_safety": generate_king_safety_target,
    "tactical": generate_tactical_target,
    "coordination": generate_coordination_target,
    "attack": generate_attack_target,
    "defense": generate_defense_target,
}


def pooled_features(rec: PositionRecord) -> np.ndarray:
    """The linear-probe feature vector: mean-pooled descriptor channels.

    Mirrors ``LinearProbe.forward`` exactly, but on unbatched per-record
    tensors: sq_sq [64,64,37] and sq_pc [64,32,37] pool over dim 1
    (target-square/ piece partners), pc_sq [32,64,37] and pc_pc [32,32,37]
    pool over dim 1 (square/ piece partners) as well.
    """
    t = rec.tensors
    feats = [
        t.sq_sq_rel.mean(dim=1).flatten().numpy(),   # 64×37 = 2368
        t.sq_pc_rel.mean(dim=1).flatten().numpy(),   # 64×37 = 2368
        t.pc_sq_rel.mean(dim=1).flatten().numpy(),   # 32×37 = 1184
        t.pc_pc_rel.mean(dim=1).flatten().numpy(),   # 32×37 = 1184
    ]
    return np.concatenate(feats)


def ridge_r2(X: np.ndarray, y: np.ndarray, alpha: float) -> float:
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    pred = Xc @ w + y.mean()
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positions", type=int, default=400)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--alpha", type=float, default=None,
                        help="single ridge penalty; default sweeps "
                             "1/10/100 because the ranking is alpha-sensitive")
    args = parser.parse_args()

    boards = list(sample_positions(seed=args.seed, n_positions=args.positions,
                                   max_ply=90))
    lines = []
    out = lines.append
    out("SIM-0.5 target linearity — how much of each target is linearly")
    out("decodable from the pooled descriptor channels (closed-form ridge,")
    out(f" holdout = last {args.positions // 4} positions)")
    out(f"positions: {len(boards)}\n")

    X_all = []
    for b in boards:
        rec = PositionRecord(b, with_target=False)
        X_all.append(pooled_features(rec))
    X = np.array(X_all)
    cut = len(boards) - len(boards) // 4
    Xtr, Xho = X[:cut], X[cut:]

    alphas = [args.alpha] if args.alpha else [1.0, 10.0, 100.0]
    holdout: dict[str, dict[float, float]] = {name: {} for name in TARGETS}
    for alpha in alphas:
        for name, fn in TARGETS.items():
            y = np.array([fn(b) for b in boards])
            ytr, yho = y[:cut], y[cut:]
            Xc = Xtr - Xtr.mean(axis=0)
            yc = ytr - ytr.mean()
            w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(Xtr.shape[1]),
                                Xc.T @ yc)
            pred = (Xho - Xtr.mean(axis=0)) @ w + ytr.mean()
            ss_res = float(((yho - pred) ** 2).sum())
            ss_tot = float(((yho - yho.mean()) ** 2).sum())
            r2_ho = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            holdout[name][alpha] = r2_ho

    out(f"{'target':16s} " + " ".join(f"{'R²@' + str(int(a)):>10s}"
                                       for a in alphas)
        + f" {'within-inv R²':>16s}")
    for name, fn in TARGETS.items():
        inv = within_inventory_r2(boards, fn)
        cells = " ".join(f"{holdout[name][a]:10.3f}" for a in alphas)
        out(f"{name:16s} {cells} {inv:16.3f}")

    out("\nreading: holdout R² > 0 means a linear readout over the existing")
    out("descriptor channels reconstructs the target on unseen positions")
    out("(circularity — no relational machinery needed). The ranking IS")
    out("alpha-sensitive: a high R² at small alpha means broad-but-weak")
    out("linear structure spread over many channels; survival at large")
    out("alpha means narrow-but-strong mass-univariate structure.")
    out("within-inventory R² is the composition-only oracle (exact piece")
    out("inventory -> target).")
    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()