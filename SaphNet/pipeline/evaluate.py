"""
Held-out evaluation command.

Loads a checkpoint, rebuilds the exact model configuration it was trained
with, evaluates on the validation split (never updating parameters), reports
metrics in pawn-like units, and writes:

    predictions.csv   — fen, position_key, target, prediction
    evaluation_report.json — metrics + configuration + split info
"""

from __future__ import annotations

import csv
import json
import os

import torch

from SaphNet.pipeline.config import ModelConfig, TrainConfig
from SaphNet.pipeline.dataset import build_datasets, make_dataloader
from SaphNet.pipeline.engine import build_loss, build_optimizer
from SaphNet.pipeline.metrics import evaluate_metrics
from SaphNet.pipeline.checkpoint import load_checkpoint


def evaluate(checkpoint_path: str, *, dataset: str | None = None,
             limit: int | None = None, output_dir: str | None = None,
             device: str = "auto", log_fn=print) -> dict:
    """Evaluate a checkpoint on held-out positions and write the report."""
    payload = load_checkpoint(checkpoint_path)
    recorded = TrainConfig.from_dict(payload["train_config"])
    model_config = ModelConfig(**payload["model_config"])

    # Allow overriding the dataset/limit from the CLI, but keep everything
    # else (splits, seed, model) exactly as trained.
    eval_cfg = TrainConfig(
        dataset=dataset or recorded.dataset,
        target_column=recorded.target_column,
        fen_column=recorded.fen_column,
        limit=limit if limit is not None else recorded.limit,
        val_fraction=recorded.val_fraction,
        seed=recorded.seed,
        group_split=getattr(recorded, "group_split", False),
        use_cache=recorded.use_cache,
        cache_dir=recorded.cache_dir,
        device=device,
        batch_size=recorded.batch_size,
        loss=recorded.loss,
        output_dir=output_dir or os.path.join(os.path.dirname(checkpoint_path)
                                              or ".", "evaluation"),
    )
    torch_device = torch.device(eval_cfg.resolved_device())
    log_fn(f"loading checkpoint {checkpoint_path}")

    from SaphNet.pipeline.engine import build_model
    model = build_model(model_config)
    model.load_state_dict(payload["model_state"])
    model.to(torch_device)
    model.eval()
    loss_fn = build_loss(eval_cfg.loss)

    # Rebuild the *validation* split exactly (same seed → same positions).
    train_ds, val_ds, info = build_datasets(eval_cfg, verbose=True)
    from SaphNet.pipeline.engine import _make_loader
    val_loader = _make_loader(val_ds, eval_cfg.batch_size, shuffle=False, cfg=eval_cfg)

    predictions = []
    with torch.no_grad():
        for batch in val_loader:
            sample = {k: (v.to(torch_device) if torch.is_tensor(v) else v)
                      for k, v in batch.items()}
            out = model(sample["square_indices"], sample["piece_indices"],
                        sample["piece_mask"], sample["sq_sq_rel"],
                        sample["sq_pc_rel"], sample["pc_sq_rel"],
                        sample["pc_pc_rel"])
            predictions.append(out.detach().cpu())

    val_keys = [row["position_key"] for row in val_ds.rows]
    val_fens = [row["fen"] for row in val_ds.rows]
    val_targets = val_ds.targets
    pred_tensor = torch.cat(predictions, dim=0)
    metrics = evaluate_metrics(pred_tensor, val_targets, loss_fn)

    os.makedirs(eval_cfg.output_dir, exist_ok=True)
    rows = []
    for fen, key, target, prediction in zip(val_fens, val_keys,
                                            val_targets.flatten().tolist(),
                                            pred_tensor.flatten().tolist()):
        rows.append({"fen": fen, "position_key": key, "target": target,
                     "prediction": prediction,
                     "error": prediction - target})
    pred_path = os.path.join(eval_cfg.output_dir, "predictions.csv")
    with open(pred_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["fen", "position_key",
                                                    "target", "prediction",
                                                    "error"])
        writer.writeheader()
        writer.writerows(rows)

    report = {
        "checkpoint": os.path.abspath(checkpoint_path),
        "dataset": eval_cfg.dataset,
        "n_evaluated": len(rows),
        "metrics": metrics.as_dict(),
        "model_parameters": model.count_parameters(),
        "model_config": model_config.to_model_kwargs(),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_global_step": payload.get("global_step"),
        "best_val_loss_at_train_time": payload.get("best_val_loss"),
        "split": {"seed": eval_cfg.seed, "val_fraction": eval_cfg.val_fraction,
                  "n_train": info["n_train"], "n_val": info["n_val"]},
        "units": "pawn-like (target = evaluation_white_cp / 100, "
                  "White's perspective)",
        "predictions_csv": os.path.abspath(pred_path),
    }
    report_path = os.path.join(eval_cfg.output_dir, "evaluation_report.json")
    with open(report_path, "w") as handle:
        json.dump(report, handle, indent=2, default=str)

    log_fn(f"evaluation: {metrics.format()}")
    log_fn(f"wrote {pred_path} and {report_path}")
    return report


__all__ = ["evaluate"]