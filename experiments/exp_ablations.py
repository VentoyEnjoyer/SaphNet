"""
SIM-0.3 descriptor-group ablations.

Removes one descriptor channel group at a time (attack / defense /
alignment / control / pawn_structure / king_safety) from the chess-aware
descriptors and re-runs Task A (hanging-piece classification) and Task B
(pawn-structure regression). The full-descriptor arm is the reference.

Feature importance is inferred from controlled removal performance, not from
attention weights or gradient magnitudes.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_ablations
"""

import statistics
from dataclasses import dataclass

import torch

from SaphNet.chess import sample_positions, RELATIONSHIP_DIM
from SaphNet.chess.tasks import DESCRIPTOR_GROUPS, NUM_HANGING_CLASSES
from experiments.sim03_harness import (
    PieceCountBaseline,
    classification_report,
    PositionRecord,
    regression_report,
    sim_with_head,
    train_arm,
)

GROUPS = list(DESCRIPTOR_GROUPS.keys())


@dataclass
class Cfg:
    n_train_a: int = 220
    n_val_a: int = 60
    n_test_a: int = 60
    n_train_b: int = 340
    n_val_b: int = 90
    n_test_b: int = 90
    max_ply_a: int = 90
    max_ply_b: int = 120
    hidden_dim_a: int = 48
    hidden_dim_b: int = 64
    num_blocks_a: int = 1
    num_blocks_b: int = 2
    dropout: float = 0.1
    epochs_a: int = 6
    epochs_b: int = 22
    lr_a: float = 3e-3
    lr_b: float = 1e-3
    seed: int = 0


def dedup(boards, seen):
    out = []
    for b in boards:
        if b.fen() not in seen:
            seen.add(b.fen())
            out.append(b)
    return out


def build_splits(device, cfg: Cfg):
    """Build both task splits (Task A records carry per-piece labels)."""
    from SaphNet.chess.tasks import hanging_label, task_b_target
    from SaphNet.chess.features import compute_position_features

    seen = set()
    a_boards = {"train": dedup(sample_positions(seed=1000, n_positions=cfg.n_train_a, max_ply=cfg.max_ply_a), seen),
                "val": dedup(sample_positions(seed=2000, n_positions=cfg.n_val_a, max_ply=cfg.max_ply_a), seen),
                "test": dedup(sample_positions(seed=3000, n_positions=cfg.n_test_a, max_ply=cfg.max_ply_a), seen)}
    b_recs = {}
    for split in ("train", "val", "test"):
        boards = sample_positions(seed={"train": 4000, "val": 5000, "test": 6000}[split],
                                  n_positions={"train": cfg.n_train_b, "val": cfg.n_val_b,
                                               "test": cfg.n_test_b}[split],
                                  max_ply=cfg.max_ply_b)
        b_recs[split] = [PositionRecord(b) for b in boards]

    a_recs = {}
    for split, boards in a_boards.items():
        recs = []
        for board in boards:
            rec = PositionRecord(board, with_target=False)
            feats = compute_position_features(board)
            for i in range(32):
                if bool(rec.tensors.piece_mask[i]):
                    square = int(feats.piece_slot_squares[i])
                    rec.slots.append(i)
                    rec.labels.append(hanging_label(board, square))
            recs.append(rec)
        a_recs[split] = recs
    return a_recs, b_recs


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    print(f"Descriptor ablations on {dev}", flush=True)
    cfg = Cfg()
    a_recs, b_recs = build_splits(device, cfg)
    print(f"Task A splits: {[len(a_recs[k]) for k in ('train','val','test')]} positions; "
          f"Task B splits: {[len(b_recs[k]) for k in ('train','val','test')]}",
          flush=True)

    def sim_a() -> torch.nn.Module:
        return sim_with_head(relationship_dim=RELATIONSHIP_DIM,
                             hidden_dim=cfg.hidden_dim_a, num_blocks=cfg.num_blocks_a,
                             n_out=NUM_HANGING_CLASSES, dropout=cfg.dropout)

    def sim_b() -> torch.nn.Module:
        return sim_with_head(relationship_dim=RELATIONSHIP_DIM,
                             hidden_dim=cfg.hidden_dim_b, num_blocks=cfg.num_blocks_b,
                             n_out=1, dropout=cfg.dropout)

    print("\n================ TASK A (hanging piece) ================", flush=True)
    a_summary = {}
    ref = train_arm(a_recs["train"], a_recs["val"], a_recs["test"], device,
                    arm="full", task="A", model_factory=sim_a,
                    epochs=cfg.epochs_a, lr=cfg.lr_a, seed=cfg.seed)
    rep = classification_report(ref.extra["test_pred"], ref.extra["test_gold"],
                                NUM_HANGING_CLASSES)
    a_summary["full"] = (ref.final_test, rep["accuracy"], rep["per_class"][3]["f1"])
    print(f"  full               test_loss={ref.final_test:.4f} "
          f"acc={rep['accuracy']:.4f} F1(hang)={rep['per_class'][3]['f1']:.4f}", flush=True)

    for group in GROUPS:
        r = train_arm(a_recs["train"], a_recs["val"], a_recs["test"], device,
                      arm=f"ablate:{group}", task="A", model_factory=sim_a,
                      epochs=cfg.epochs_a, lr=cfg.lr_a, seed=cfg.seed,
                      ablate_group=group)
        rep = classification_report(r.extra["test_pred"], r.extra["test_gold"],
                                    NUM_HANGING_CLASSES)
        a_summary[f"no_{group}"] = (r.final_test, rep["accuracy"],
                                    rep["per_class"][3]["f1"])
        print(f"  no_{group:14s} test_loss={r.final_test:.4f} "
              f"acc={rep['accuracy']:.4f} F1(hang)={rep['per_class'][3]['f1']:.4f}",
              flush=True)

    print("\n================ TASK B (pawn structure) ================", flush=True)
    b_summary = {}
    ref = train_arm(b_recs["train"], b_recs["val"], b_recs["test"], device,
                    arm="full", task="B", model_factory=sim_b,
                    epochs=cfg.epochs_b, lr=cfg.lr_b, seed=cfg.seed)
    rep = regression_report(ref.extra["test_pred"], ref.extra["test_gold"])
    b_summary["full"] = (ref.final_test, rep["mae"], rep["rmse"])
    print(f"  full               test_mse={ref.final_test:.6f} "
          f"mae={rep['mae']:.4f} rmse={rep['rmse']:.4f}", flush=True)

    for group in GROUPS:
        r = train_arm(b_recs["train"], b_recs["val"], b_recs["test"], device,
                      arm=f"ablate:{group}", task="B", model_factory=sim_b,
                      epochs=cfg.epochs_b, lr=cfg.lr_b, seed=cfg.seed,
                      ablate_group=group)
        rep = regression_report(r.extra["test_pred"], r.extra["test_gold"])
        b_summary[f"no_{group}"] = (r.final_test, rep["mae"], rep["rmse"])
        print(f"  no_{group:14s} test_mse={r.final_test:.6f} "
              f"mae={rep['mae']:.4f} rmse={rep['rmse']:.4f}", flush=True)

    print("\n================ ranking by damage (bigger = more important) ================",
          flush=True)
    print("Task A (test loss; full = "
          f"{a_summary['full'][0]:.4f}):")
    for k, v in sorted(a_summary.items(), key=lambda kv: -kv[1][0]):
        if k == "full":
            continue
        print(f"   remove {k:24s}: {v[0]:.4f}  (delta {v[0]-a_summary['full'][0]:+.4f})")
    print("Task B (test MSE; full = "
          f"{b_summary['full'][0]:.6f}):")
    for k, v in sorted(b_summary.items(), key=lambda kv: -kv[1][0]):
        if k == "full":
            continue
        print(f"   remove {k:24s}: {v[0]:.6f}  (delta {v[0]-b_summary['full'][0]:+.6f})")


if __name__ == "__main__":
    main()