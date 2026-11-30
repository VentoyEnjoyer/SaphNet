"""
SIM-0.3 Task A: hanging-piece detection.

Question: can SIM, fed chess-aware descriptors, classify which pieces are
tactically vulnerable (hanging) better than it can with the descriptors
zeroed / randomized / or removed entirely?

Arms (identical splits, budgets, seeds):
  full          chess descriptors (all 37 channels)
  zeroed        descriptors zero (square+piece identity only)
  random        same shunt, uncorrelated values
  baseline      piece-count linear model (no relationships at all)

Targets are deterministic SEE-lite labels (0 safe / 1 attacked_safe /
2 unfavourable_exchange / 3 hanging) - see SaphNet.chess.tasks.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_task_a
"""

import statistics
import sys
from dataclasses import dataclass

import torch

from SaphNet.chess import sample_positions, RELATIONSHIP_DIM
from SaphNet.chess.tasks import NUM_HANGING_CLASSES, LABEL_STRINGS
from experiments.sim03_harness import (
    ArmResult,
    NUM_PIECE_TYPES,
    PieceCountBaseline,
    classification_report,
    PositionRecord,
    sim_with_head,
    train_arm,
)


@dataclass
class Cfg:
    n_train: int = 260
    n_val: int = 70
    n_test: int = 70
    max_ply: int = 90
    hidden_dim: int = 48
    num_blocks: int = 1
    dropout: float = 0.1
    epochs: int = 8
    lr: float = 3e-3
    seeds: tuple = (0, 1)


def build_records(boards, cfg: Cfg):
    records = []
    for board in boards:
        rec = PositionRecord(board)
        feats_slots, feats_labels = [], []
        for i in range(32):
            if bool(rec.tensors.piece_mask[i]):
                from SaphNet.chess.features import compute_position_features
                square = int(compute_position_features(board).piece_slot_squares[i])
                from SaphNet.chess.tasks import hanging_label
                feats_slots.append(i)
                feats_labels.append(hanging_label(board, square))
        rec.slots, rec.labels = feats_slots, feats_labels
        records.append(rec)
    return records


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    print(f"Task A (hanging-piece detection) on {dev}", flush=True)

    boards = {"train": sample_positions(seed=1000, n_positions=Cfg.n_train, max_ply=Cfg.max_ply),
              "val": sample_positions(seed=2000, n_positions=Cfg.n_val, max_ply=Cfg.max_ply),
              "test": sample_positions(seed=3000, n_positions=Cfg.n_test, max_ply=Cfg.max_ply)}
    fens = [{b.fen() for b in boards[k]} for k in ("train", "val", "test")]
    assert not (fens[0] & fens[1]) and not (fens[0] & fens[2]) and not (fens[1] & fens[2]), \
        "position leakage between splits"
    print(f"splits: train={len(boards['train'])} val={len(boards['val'])} "
          f"test={len(boards['test'])} positions (disjoint)", flush=True)

    recs = {k: build_records(boards[k], Cfg) for k in boards}
    n_queries = sum(len(r.labels) for r in recs["train"])
    from collections import Counter
    dist = Counter(label for r in recs["train"] for label in r.labels)
    print(f"train piece queries: {n_queries} | label distribution: "
          f"{ {LABEL_STRINGS[k]: v for k, v in sorted(dist.items())} }", flush=True)
    majority = max(dist.values()) / sum(dist.values())
    print(f"majority-class baseline accuracy: {majority:.4f}\n", flush=True)

    cfg = Cfg()

    def sim_factory() -> torch.nn.Module:
        return sim_with_head(relationship_dim=RELATIONSHIP_DIM,
                             hidden_dim=cfg.hidden_dim,
                             num_blocks=cfg.num_blocks, n_out=NUM_HANGING_CLASSES,
                             dropout=cfg.dropout, param_mode="shared")

    arms = {
        "full": sim_factory,
        "zeroed": sim_factory,
        "random": sim_factory,
        "baseline": lambda: PieceCountBaseline(NUM_HANGING_CLASSES),
    }

    results: dict[str, list[ArmResult]] = {}
    for arm, factory in arms.items():
        runs = []
        for seed in cfg.seeds:
            r = train_arm(recs["train"], recs["val"], recs["test"], device,
                          arm=arm, task="A", model_factory=factory,
                          epochs=cfg.epochs, lr=cfg.lr, seed=seed)
            runs.append(r)
            print(f"  [{arm:8s}] seed={seed} params={r.params:,} "
                  f"train={r.final_train:.4f} val={r.final_val:.4f} "
                  f"test={r.final_test:.4f}", flush=True)
        results[arm] = runs

    print("\n--- summary (mean +- std over seeds) ---")
    for arm, runs in results.items():
        acc_test = []
        f1_hang = []
        for r in runs:
            rep = classification_report(r.extra["test_pred"], r.extra["test_gold"],
                                        NUM_HANGING_CLASSES)
            acc_test.append(rep["accuracy"])
            f1_hang.append(rep["per_class"][3]["f1"])
        print(f"  {arm:9s} loss={statistics.mean(r.final_test for r in runs):.4f}"
              f"+-{statistics.pstdev(r.final_test for r in runs):.4f}  "
              f"acc={statistics.mean(acc_test):.4f}  "
              f"F1(hanging)={statistics.mean(f1_hang):.4f}  "
              f"params={runs[0].params:,}  fwd={runs[0].fwd_ms:.2f}ms "
              f"peak={runs[0].peak_mb:.0f}MB", flush=True)

    best_run = [r for r in results["full"]][0]
    rep = classification_report(best_run.extra["test_pred"], best_run.extra["test_gold"],
                                NUM_HANGING_CLASSES)
    print("\n--- full-descriptor confusion matrix (rows=gold, cols=pred, seed 0) ---")
    names = LABEL_STRINGS
    print(f"{'':>20s}" + "".join(f"{n[:12]:>14s}" for n in names))
    for i, row in enumerate(rep["confusion"]):
        print(f"{names[i][:18]:>20s}" + "".join(f"{v:>14d}" for v in row))
    print("\nper-class P/R/F1 (seed 0):")
    for c, m in rep["per_class"].items():
        print(f"  {LABEL_STRINGS[c]:22s} P={m['precision']:.3f} R={m['recall']:.3f} "
              f"F1={m['f1']:.3f} support={m['support']}", flush=True)


if __name__ == "__main__":
    main()