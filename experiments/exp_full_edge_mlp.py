"""
SIM-0.4: full-edge descriptor MLP baselines.

Trains the conventional (DeepSets-style) full-edge MLP from
``experiments/full_edge_model.py`` on the *same* dataset, split (seed 1234,
45,440 train / 5,049 val), target (``evaluation_white_cp / 100``) and
optimiser settings (AdamW 3e-4, weight decay 0.01, grad clip 1.0, SmoothL1)
as the SIM-0.3 comparison, and compares it against SIM-0.2's best
checkpoint.

Configurations (parameter counts measured on the real model):

  parameter_matched  edge_d=2 head_d=3 W=105   92,821 params
                     (SIM-0.2 has 94,529 -> -1.8%, within +/-5%)
  capacity_matched   edge_d=2 head_d=3 W=235  452,141 params
                     (SIM-0.3 pooled MLP had 456,833 -> -1.0%)

Usage:
  python -m experiments.exp_full_edge_mlp --config parameter_matched \
      --epochs 60 --patience 10 --output-dir runs/sim04-full-edge/param_matched
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import torch
import torch.nn as nn

from experiments.full_edge_model import FullEdgeConfig, FullEdgeMLP
from SaphNet.pipeline.config import TrainConfig
from SaphNet.pipeline.dataset import batch_to_device, build_datasets
from SaphNet.pipeline.engine import _make_loader
from SaphNet.pipeline.metrics import evaluate_metrics

DATASET = "/home/oliver/Downloads/dataset_clamped.csv"

CONFIGS = {
    # pool_norm="layer" on all: without it the masked mean over ~9k edges
    # produces such small activations that the output MLP cannot learn at the
    # shared lr=3e-4 (measured: 2.21 -> 2.12 vs 2.74 -> 1.97 over 300 steps).
    # LayerNorm is the same standard component SIM itself uses, and adds no
    # information.
    "parameter_matched": FullEdgeConfig(edge_width=105, edge_depth=2,
                                        head_width=105, head_depth=3,
                                        pool_norm="layer"),
    "capacity_matched": FullEdgeConfig(edge_width=235, edge_depth=2,
                                       head_width=235, head_depth=3,
                                       pool_norm="layer"),
    # Depth study: total hidden layers 1..4, comparable widths so the
    # comparison is about depth rather than width.
    "depth_1": FullEdgeConfig(edge_width=105, edge_depth=0, head_width=105,
                              head_depth=1),
    "depth_2": FullEdgeConfig(edge_width=105, edge_depth=1, head_width=105,
                              head_depth=1),
    "depth_3": FullEdgeConfig(edge_width=90, edge_depth=1, head_width=90,
                              head_depth=2),
    "depth_4": FullEdgeConfig(edge_width=80, edge_depth=2, head_width=80,
                              head_depth=2),
}


def evaluate(model, loader, loss_fn, device) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Validation metrics in the same protocol as the SIM pipeline."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch_to_device(batch, device)
            out = model(batch["square_indices"], batch["piece_indices"],
                        batch["piece_mask"], batch["sq_sq_rel"],
                        batch["sq_pc_rel"], batch["pc_sq_rel"], batch["pc_pc_rel"])
            preds.append(out.detach().cpu())
            targets.append(batch["target"].cpu())
    metrics = evaluate_metrics(torch.cat(preds), torch.cat(targets), loss_fn)
    return metrics.mean_loss, torch.cat(preds), torch.cat(targets)


def train(config_name: str, *, epochs: int, patience: int, output_dir: str,
          seed: int = 1234, batch_size: int = 8, log=print) -> dict:
    cfg = CONFIGS[config_name]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(output_dir, exist_ok=True)
    log_file = open(os.path.join(output_dir, "train.log"), "a")

    def log_line(message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        log(f"[{stamp}] {message}")
        log_file.write(f"[{stamp}] {message}\n")
        log_file.flush()

    data_cfg = TrainConfig(dataset=DATASET, seed=seed, val_fraction=0.1,
                           output_dir=output_dir)
    train_ds, val_ds, info = build_datasets(data_cfg, verbose=True)
    train_loader = _make_loader(train_ds, batch_size, shuffle=True,
                                cfg=data_cfg, seed=seed)
    val_loader = _make_loader(val_ds, batch_size, shuffle=False,
                              cfg=data_cfg, seed=seed)

    torch.manual_seed(seed)
    model = FullEdgeMLP(cfg).to(device)
    param_count = model.count_parameters()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    loss_fn = nn.SmoothL1Loss()

    summary = {
        "config": config_name, "model": cfg.describe(),
        "parameters": param_count, "dataset": DATASET,
        "n_train": info["n_train"], "n_val": info["n_val"],
        "split_seed": seed, "batch_size": batch_size,
        "optimizer": "AdamW(lr=3e-4, weight_decay=0.01)",
        "loss": "SmoothL1", "device": str(device),
        "sim02_params": 94_529, "pooled_mlp_params": 456_833,
    }
    log_line(f"config {config_name}: {cfg.describe()}")
    log_line(f"parameters {param_count:,} (SIM-0.2 = 94,529; "
             f"pooled MLP = 456,833)")

    rows = []
    best_val = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    run_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        seen = 0
        loss_sum, loss_n = 0.0, 0
        t_epoch = time.perf_counter()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch = batch_to_device(batch, device)
            out = model(batch["square_indices"], batch["piece_indices"],
                        batch["piece_mask"], batch["sq_sq_rel"],
                        batch["sq_pc_rel"], batch["pc_sq_rel"], batch["pc_pc_rel"])
            loss = loss_fn(out, batch["target"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            seen += batch["target"].shape[0]
            loss_sum += float(loss.detach().item()) * batch["target"].shape[0]
            loss_n += batch["target"].shape[0]
        epoch_time = time.perf_counter() - t_epoch
        train_loss_mean = loss_sum / max(1, loss_n)

        val_loss, _preds, _targets = evaluate(model, val_loader, loss_fn, device)
        rows.append({"epoch": epoch, "train_loss": round(train_loss_mean, 6),
                     "val_loss": val_loss, "epoch_s": round(epoch_time, 1),
                     "positions_per_s": round(seen / epoch_time, 1)})
        improved = val_loss < best_val - 1e-6
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({"model_state": model.state_dict(),
                        "config": {"edge_width": cfg.edge_width,
                                   "edge_depth": cfg.edge_depth,
                                   "head_width": cfg.head_width,
                                   "head_depth": cfg.head_depth,
                                   "activation": cfg.activation},
                        "epoch": epoch, "val_loss": val_loss,
                        "parameters": param_count},
                       os.path.join(output_dir, "best.pt"))
            log_line(f"epoch {epoch}/{epochs} | val {val_loss:.5f} | NEW BEST")
        else:
            epochs_without_improvement += 1
            log_line(f"epoch {epoch}/{epochs} | val {val_loss:.5f} "
                     f"({epoch_time:.0f}s, {seen/epoch_time:.0f} pos/s)")

        with open(os.path.join(output_dir, "metrics.csv"), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        if epochs_without_improvement >= patience:
            log_line(f"early stopping at epoch {epoch} "
                     f"(no improvement for {patience} epochs)")
            break

    total_time = time.perf_counter() - run_start
    _, preds, targets = evaluate(model, val_loader, loss_fn, device)
    metrics = evaluate_metrics(preds, targets, loss_fn)

    summary.update({
        "epochs_completed": epoch,
        "early_stopped": epochs_without_improvement >= patience,
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "final_val_metrics": metrics.as_dict(),
        "total_train_time_s": round(total_time, 1),
    })
    with open(os.path.join(output_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    # append a machine-readable line for cross-config comparison
    results_file = "experiments/results/sim04_baselines.csv"
    header = ["model", "parameters", "best_epoch", "epochs_completed",
              "best_val_loss", "mae_cp", "rmse_cp", "train_time_s"]
    line = {"model": f"full_edge_mlp_{config_name}",
            "parameters": param_count, "best_epoch": best_epoch,
            "epochs_completed": epoch, "best_val_loss": round(best_val, 5),
            "mae_cp": round(metrics.mae * 100, 1),
            "rmse_cp": round(metrics.rmse * 100, 1),
            "train_time_s": round(total_time, 1)}
    write_header = not os.path.exists(results_file) or os.path.getsize(results_file) == 0
    with open(results_file, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        if write_header:
            writer.writeheader()
        writer.writerow(line)

    log_line(f"finished: best epoch {best_epoch}, val {best_val:.5f}, "
             f"MAE {metrics.mae*100:.1f}cp, total {total_time/60:.1f} min")
    log_file.close()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", choices=list(CONFIGS),
                        default="parameter_matched")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    output_dir = args.output_dir or os.path.join("runs/sim04-full-edge",
                                                 args.config)
    train(args.config, epochs=args.epochs, patience=args.patience,
          output_dir=output_dir, seed=args.seed, batch_size=args.batch_size)


if __name__ == "__main__":
    main()