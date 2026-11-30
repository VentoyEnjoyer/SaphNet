"""
SIM-0.4 Task F: experimental validation of Task C (Stockfish evaluation
prediction as the training target).

Task C's target generator (``SaphNet.chess.tasks.stockfish_target``/
``task_c_targets``) was implemented and unit-tested in SIM-0.3 but had never
been exercised in a chess experiment. It differs from the pipeline target
used by the SIM-0.2 baseline in one documented way:

  pipeline target (runs/sim02-baseline):  evaluation_white_cp / 100
      -- the cleaned CSV already folds mate scores into the +/-1500 clamp
         (1,118 of 50,489 rows are decided positions).
  Task C target: mate-aware, sign * (1 - (N-1)/9) for N in 1..9
      -- 2.2% of rows therefore have a different (explicitly mate-derived)
         target than the clamped centipawn value.

This script verifies Task C's assumptions before training, then runs an
*initial* SIM experiment with the Task C target and the existing (unmodified)
SaphNetSIM architecture, recording target definition, dataset size, target
distribution, configuration, validation metrics and training time.

Usage:
    python -m experiments.exp_task_c [--epochs 2] [--output-dir runs/sim04-task-c]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections import Counter

import chess
import torch
import torch.nn as nn

from SaphNet.chess.tasks import (
    load_stockfish_csv,
    stockfish_target_pawn_units,
    task_c_targets_pawn_units,
)
from SaphNet.pipeline.config import ModelConfig
from SaphNet.pipeline.dataset import (
    ChessEvalDataset,
    PrefetchedLoader,
    batch_to_device,
)
from SaphNet.pipeline.engine import build_loss, build_model
from SaphNet.pipeline.metrics import evaluate_metrics

DATASET = "/home/oliver/Downloads/dataset_clamped.csv"
MODEL = ModelConfig()  # chess-aware SIM-0.2 defaults (94,529 params)


def verify_targets(rows: list[dict]) -> dict:
    """Pre-training integrity checks on Task C's targets."""
    boards = [chess.Board(r["fen"]) for r in rows]  # raises on any bad FEN
    report = {
        "n_rows": len(rows),
        "n_unique_fens": len({r["fen"] for r in rows}),
        "mate_rows": sum(1 for r in rows if r["stm_mate"] is not None),
        "rows_missing_cp": sum(1 for r in rows if r["stm_cp"] is None),
        "n_unique_position_keys": len({r["position_key"] for r in rows}),
    }
    # determinism: regenerating targets must reproduce them exactly
    t1 = task_c_targets_pawn_units(rows)
    t2 = task_c_targets_pawn_units(rows)
    report["targets_deterministic"] = torch.equal(t1, t2)
    # perspective: a White-favourable position must give a positive target
    # (compare against the White-perspective column, not stm_cp)
    signs = []
    for i, r in enumerate(rows):
        if r["stm_mate"] is None and r["white_cp"] is not None:
            signs.append((r["white_cp"] > 0, float(t1[i]) > 0))
    report["perspective_consistent"] = all(a == b for a, b in signs)
    report["perspective_rows_checked"] = len(signs)
    # range
    report["target_min"] = float(t1.min())
    report["target_max"] = float(t1.max())
    report["target_mean"] = float(t1.mean())
    report["target_std"] = float(t1.std(unbiased=False))
    # agreement with the pipeline target used by the SIM-0.2 baseline run
    # (evaluation_white_cp / 100, already clamped to +/-1500)
    pipeline = torch.tensor([[r["white_cp"] or 0] for r in rows],
                            dtype=torch.float32) / 100.0
    report["rows_differing_from_pipeline_target"] = int(
        ((t1 - pipeline).abs() > 1e-6).sum())
    return report


class TaskCDataset(ChessEvalDataset):
    """Chess dataset whose targets come from Task C's generator."""

    def __init__(self, rows: list[dict]):
        # Dataset rows are built from FENs; targets are set below.
        super().__init__([{"fen": r["fen"], "white_cp": 0,
                           "position_key": r["position_key"]} for r in rows])
        self.targets = task_c_targets_pawn_units(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default="runs/sim04-task-c")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    verbose = print

    rows = load_stockfish_csv(DATASET)
    if args.limit:
        rows = rows[:args.limit]
    verbose(f"[task-c] dataset: {len(rows)} rows from {DATASET}")

    checks = verify_targets(rows)
    verbose(f"[task-c] integrity checks: {json.dumps(checks, indent=2)}")
    for key, expected in (("targets_deterministic", True),
                          ("perspective_consistent", True)):
        if checks[key] is not expected:
            raise RuntimeError(f"Task C integrity check failed: {key}")
    if checks["rows_differing_from_pipeline_target"] > checks["mate_rows"]:
        raise RuntimeError("more rows differ from the pipeline target than "
                           "there are mate rows - unexpected target semantics")

    # deterministic split, same protocol as the pipeline (first four FEN
    # fields identify a position)
    from SaphNet.chess.tasks import position_splits
    boards = [chess.Board(r["fen"]) for r in rows]
    split = position_splits(boards, fractions=(0.7, 0.15, 0.15), seed=1234)
    index_by_key = {b.fen(): i for i, b in enumerate(boards)}
    row_of = {i: r for i, r in enumerate(rows)}
    train_rows = [row_of[index_by_key[b.fen()]] for b in split["train"]]

    train_ds = TaskCDataset(train_rows)
    from SaphNet.pipeline.config import TrainConfig
    val_rows = [row_of[index_by_key[b.fen()]] for b in split["val"]]
    val_ds = TaskCDataset(val_rows)
    test_rows = [row_of[index_by_key[b.fen()]] for b in split["test"]]
    test_ds = TaskCDataset(test_rows)
    verbose(f"[task-c] split: {len(train_ds)} train / {len(val_ds)} val / "
            f"{len(test_ds)} test (seed 1234)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(1234)
    model = build_model(MODEL).to(device)
    params = model.count_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    loss_fn = build_loss("smoothl1")

    def loader(ds, shuffle):
        return PrefetchedLoader(ds, args.batch_size, shuffle=shuffle, seed=1234)

    def run_split(ds, train: bool) -> tuple[float, torch.Tensor, torch.Tensor]:
        model.train(train)
        preds, targets = [], []
        for batch in loader(ds, shuffle=train):
            if train:
                optimizer.zero_grad(set_to_none=True)
            batch = batch_to_device(batch, device)
            out = model(batch["square_indices"], batch["piece_indices"],
                        batch["piece_mask"], batch["sq_sq_rel"],
                        batch["sq_pc_rel"], batch["pc_sq_rel"], batch["pc_pc_rel"])
            loss = loss_fn(out, batch["target"])
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            preds.append(out.detach().cpu())
            targets.append(batch["target"].cpu())
        return float(loss.detach().item()), torch.cat(preds), torch.cat(targets)

    start = time.perf_counter()
    history = []
    best_val, best_epoch = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        train_loss, _p, _t = run_split(train_ds, train=True)
        val_loss, vp, vt = run_split(val_ds, train=False)
        metrics = evaluate_metrics(vp, vt, loss_fn)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5),
                        "val_loss": round(val_loss, 5),
                        "val_mae_cp": round(metrics.mae * 100, 1),
                        "val_rmse_cp": round(metrics.rmse * 100, 1)})
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            torch.save({"model_state": model.state_dict(),
                        "model_config": MODEL.to_model_kwargs(),
                        "epoch": epoch, "val_loss": val_loss},
                       os.path.join(args.output_dir, "best.pt"))
        verbose(f"[task-c] epoch {epoch}/{args.epochs} | train {train_loss:.5f} "
                f"| val {val_loss:.5f} | MAE {metrics.mae*100:.1f}cp")

    total = time.perf_counter() - start
    test_loss, tp, tt = run_split(test_ds, train=False)
    test_metrics = evaluate_metrics(tp, tt, loss_fn)

    report = {
        "task": ("C - Stockfish evaluation prediction "
                 "(mate-aware target, pawn-like units)"),
        "target_definition": (
            "centipawn: white_cp/100 (identical to the pipeline target); "
            "mate in N: sign*(15-(N-1)), N clamped 1..15, replacing the "
            "dataset's +/-1500 clamp. White perspective. Mate rows differ from "
            "the pipeline target in "
            f"{checks['rows_differing_from_pipeline_target']} rows"),
        "dataset": DATASET,
        "integrity_checks": checks,
        "split": {"seed": 1234, "train": len(train_ds), "val": len(val_ds),
                  "test": len(test_ds)},
        "model_config": MODEL.to_model_kwargs(),
        "parameters": params,
        "training": {"epochs": args.epochs, "best_epoch": best_epoch,
                     "optimizer": "AdamW(lr=3e-4, wd=0.01)",
                     "loss": "SmoothL1", "batch_size": args.batch_size},
        "history": history,
        "best_val_loss": best_val,
        "final_val_metrics": metrics.as_dict(),
        "test_metrics": test_metrics.as_dict(),
        "train_time_s": round(total, 1),
    }
    with open(os.path.join(args.output_dir, "task_c_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    verbose(f"[task-c] done in {total/60:.1f} min | best val {best_val:.5f} "
            f"| test MAE {test_metrics.mae*100:.1f}cp")
    verbose(f"[task-c] wrote {args.output_dir}/task_c_report.json")


if __name__ == "__main__":
    main()