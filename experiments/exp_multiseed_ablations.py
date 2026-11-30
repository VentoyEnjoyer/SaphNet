"""
SIM-0.4 Task E: multi-seed verification of the SIM-0.3 descriptor ablations.

SIM-0.3's 14 ablation arms used a single seed. This script re-runs the
prioritized ablations with several seeds each and reports mean, standard
deviation and per-seed results, so the descriptor-importance ranking can be
checked for consistency.

The original methodology is preserved exactly: same tasks, same descriptor
channel groups, same training budget, same metric; only the seed varies.

Usage:
    # full sweep (Task A: 8 arms x N seeds, Task B: 8 arms x N seeds)
    python -m experiments.exp_multiseed_ablations --seeds 0 1 2

    # reduced sweep for compute-constrained sessions
    python -m experiments.exp_multiseed_ablations --seeds 0 1 2 \
        --arms pawn_strure king_safety
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from SaphNet.chess import RELATIONSHIP_DIM
from SaphNet.chess.features import compute_position_features
from SaphNet.chess.tasks import hanging_label, task_b_target
from SaphNet.pipeline.config import ModelConfig
from SaphNet.pipeline.engine import build_loss, build_model
from SaphNet.pipeline.metrics import evaluate_metrics
from experiments.sim03_harness import PositionRecord

MODEL = ModelConfig()
RESULTS_FILE = "experiments/results/sim04_multiseed_ablations.csv"


def _f1_for_class(pred: torch.Tensor, target: torch.Tensor, cls: int) -> float:
    """F1 of one predicted class (used for the 'hanging' class in Task A)."""
    predicted = pred.argmax(-1)
    tp = int(((predicted == cls) & (target == cls)).sum())
    fp = int(((predicted == cls) & (target != cls)).sum())
    fn = int(((predicted != cls) & (target == cls)).sum())
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


@dataclass
class _AccuracyMetric:
    """Minimal metric holder for classification accuracy."""
    mean_loss: float
    mae: float = 0.0
    rmse: float = 0.0
    n: int = 0
ARMS_A = ["full", "no_occupancy", "no_alignment", "no_defense", "no_attack",
          "no_king_safety", "no_pawn_structure", "no_control"]
ARMS_B = ["full", "no_attack", "no_pawn_structure", "no_alignment",
          "no_control", "no_defense", "no_king_safety", "no_occupancy"]


@dataclass
class Cfg:
    n_train_a: int = 219
    n_val_a: int = 60
    n_test_a: int = 60
    n_train_b: int = 340
    n_val_b: int = 90
    n_test_b: int = 90
    hidden_dim_a: int = 48
    hidden_dim_b: int = 64
    num_blocks_a: int = 1
    num_blocks_b: int = 2
    epochs_a: int = 6
    epochs_b: int = 22
    lr_a: float = 3e-3
    lr_b: float = 1e-3


def build_records(task: str, seed: int, cfg: Cfg) -> dict:
    """Build task records (descriptors + labels) for one seed."""
    from SaphNet.chess import sample_positions
    if task == "a":
        n_train, n_val, n_test, max_ply = cfg.n_train_a, cfg.n_val_a, cfg.n_test_a, 90
    else:
        n_train, n_val, n_test, max_ply = cfg.n_train_b, cfg.n_val_b, cfg.n_test_b, 120

    seen: set[str] = set()
    splits: dict[str, list] = {}
    for name, n in (("train", n_train), ("val", n_val), ("test", n_test)):
        boards = []
        for board in sample_positions(
                seed=seed * 1000 + {"train": 1, "val": 2, "test": 3}[name],
                n_positions=n, max_ply=max_ply):
            if board.fen() not in seen:
                seen.add(board.fen())
                boards.append(board)
        splits[name] = boards

    records = {}
    for name, boards in splits.items():
        recs = []
        for board in boards:
            recs.append(PositionRecord(board, with_target=False))
            feats = compute_position_features(board)
            if task == "a":
                rec = recs[-1]
                for i in range(32):
                    if bool(rec.tensors.piece_mask[i]):
                        square = int(feats.piece_slot_squares[i])
                        rec.slots.append(i)
                        rec.labels.append(hanging_label(board, square))
            else:
                recs[-1].target = task_b_target(board)
        records[name] = recs
    return records


def run_arm(model, records, cfg: Cfg, task: str, device,
            ablate_group: str | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Train on the train split and return (test predictions, test targets)."""
    expose_single = (task == "a")
    loss_fn = nn.CrossEntropyLoss() if task == "a" else nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr_a if task == "a" else cfg.lr_b)
    epochs = cfg.epochs_a if task == "a" else cfg.epochs_b

    for _epoch in range(epochs):
        model.train()
        for rec in records["train"]:
            batch, targets, _mask = rec.to(device, ablate_group=ablate_group,
                                           expose_single_piece=expose_single)
            optimizer.zero_grad(set_to_none=True)
            out = model(batch.square_indices, batch.piece_indices,
                        batch.piece_mask, batch.sq_sq_rel, batch.sq_pc_rel,
                        batch.pc_sq_rel, batch.pc_pc_rel)
            loss_fn(out, targets).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    pred_list, target_list = [], []
    with torch.no_grad():
        for rec in records["test"]:
            batch, targets, _mask = rec.to(device, ablate_group=ablate_group,
                                           expose_single_piece=expose_single)
            out = model(batch.square_indices, batch.piece_indices,
                        batch.piece_mask, batch.sq_sq_rel, batch.sq_pc_rel,
                        batch.pc_sq_rel, batch.pc_pc_rel)
            pred_list.append(out.detach().cpu())
            target_list.append(targets.cpu())
    return torch.cat(pred_list), torch.cat(target_list)


def build_task_model(task: str, cfg: Cfg, device) -> torch.nn.Module:
    """A SIM-0.2 model sized for the task (task-appropriate width only)."""
    from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig
    hidden = cfg.hidden_dim_a if task == "a" else cfg.hidden_dim_b
    blocks = cfg.num_blocks_a if task == "a" else cfg.num_blocks_b
    model = build_model(__import__("SaphNet.pipeline.config", fromlist=["x"])
                        .ModelConfig(hidden_dim=hidden, relationship_dim=RELATIONSHIP_DIM,
                                     num_sim_blocks=blocks))
    if task == "a":
        model.eval_head[-1] = nn.Linear(hidden // 2, 4)
        nn.init.xavier_uniform_(model.eval_head[-1].weight)
        nn.init.zeros_(model.eval_head[-1].bias)
    return model.to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--arms", type=str, nargs="*", default=None,
                        help="subset of arms (besides 'full') to run")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Cfg()
    print(f"Multi-seed descriptor ablations on {device} "
          f"(seeds: {args.seeds})", flush=True)

    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    write_header = not os.path.exists(RESULTS_FILE)
    summary: dict = {}

    for task, arms in (("a", ARMS_A), ("b", ARMS_B)):
        if args.arms:
            wanted = {a.removeprefix("no_") for a in args.arms}
            arms = ["full"] + [a for a in arms
                               if a.removeprefix("no_") in wanted]
        print(f"\n======== TASK {'A' if task == 'a' else 'B'} "
              f"({len(arms)} arms x {len(args.seeds)} seeds) ========", flush=True)

        for seed in args.seeds:
            records = build_records(task, seed, cfg)
            for arm in arms:
                group = None if arm == "full" else arm.replace("no_", "")
                model = build_task_model(task, cfg, device)
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                pred, target = run_arm(model, records, cfg, task=task,
                                       device=device, ablate_group=group)
                loss_fn = (nn.CrossEntropyLoss() if task == "a"
                           else nn.SmoothL1Loss())
                row = {
                    "task": "A" if task == "a" else "B", "seed": seed,
                    "arm": arm, "group": group or "full",
                    "accuracy": "", "f1_hanging": "",
                    "runtime_s": round(time.perf_counter() - t0, 1),
                }
                if task == "a":
                    # classification: cross-entropy loss + accuracy + F1 on the
                    # hanging class, matching the SIM-0.3 report's protocol
                    ce = float(loss_fn(pred, target).item())
                    acc = float((pred.argmax(-1) == target).float().mean().item())
                    row["loss"] = round(ce, 6)
                    row["accuracy"] = round(acc, 4)
                    row["f1_hanging"] = round(_f1_for_class(pred, target, 3), 4)
                    row["n"] = target.numel()
                    row["mae"] = round(1 - acc, 6)
                    row["rmse"] = round((1 - acc) ** 2, 6)
                else:
                    metrics = evaluate_metrics(pred, target, loss_fn)
                    row["loss"] = round(metrics.mean_loss, 6)
                    row["mae"] = round(metrics.mae, 6)
                    row["rmse"] = round(metrics.rmse, 6)
                    row["n"] = metrics.n
                with open(RESULTS_FILE, "a", newline="") as fh:
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    if write_header:
                        writer.writeheader()
                        write_header = False
                    writer.writerow(row)
                print(f"  seed={seed} {arm:16s} loss={row['loss']:.5f} "
                      f"mae={row['mae']:.4f}"
                      + (f" acc={row['accuracy']}" if row['accuracy'] != "" else ""),
                      flush=True)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # ---- mean/std per arm -------------------------------------------------
    rows = list(csv.DictReader(open(RESULTS_FILE)))
    print("\n======== SUMMARY (mean +- std over seeds) ========")
    for task_key in ("A", "B"):
        print(f"Task {task_key}:")
        arms = sorted({r["arm"] for r in rows if r["task"] == task_key})
        for arm in arms:
            vals = [float(r["loss"]) for r in rows
                    if r["task"] == task_key and r["arm"] == arm]
            if len(vals) < 2:
                continue
            extra = ""
            accs = [float(r["accuracy"]) for r in rows
                    if r["task"] == task_key and r["arm"] == arm
                    and r["accuracy"] != ""]
            if accs:
                extra = f" | acc {statistics.mean(accs):.4f} +- {statistics.pstdev(accs):.4f}"
            print(f"  {arm:16s} {statistics.mean(vals):.5f} "
                  f"+- {statistics.pstdev(vals):.5f} (n={len(vals)}){extra}")
    print(f"\nwrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()