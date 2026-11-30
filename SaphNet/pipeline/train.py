"""
Training run orchestration: directories, logging, checkpoints, the loop.

Writes into a run directory:
    config.json          — model + training configuration + dataset/split info
    metrics.csv          — per-epoch train/val metrics
    train.log            — human-readable log
    latest.pt / best.pt  — checkpoints (atomic writes)
    final.pt             — checkpoint after the last epoch
    evaluation_report.json — filled by `pipeline evaluate`
"""

from __future__ import annotations

import csv
import json
import os
import time

import torch

from SaphNet.pipeline.checkpoint import save_checkpoint
from SaphNet.pipeline.config import ModelConfig, TrainConfig
from SaphNet.pipeline.dataset import build_datasets, make_dataloader
from SaphNet.pipeline.engine import (
    TrainLogbook,
    build_loss,
    build_model,
    build_optimizer,
    train_one_epoch,
    validate_one_epoch,
)
from SaphNet.pipeline.metrics import RegressionMetrics


def _write_json(path: str, payload: dict) -> None:
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2, default=str)


def _write_csv(path: str, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _setup_run_dir(output_dir: str, cfg: TrainConfig, model_config: ModelConfig,
                   info: dict, log_path_write: bool = True) -> str:
    os.makedirs(output_dir, exist_ok=True)
    config_payload = {
        "model": model_config.to_model_kwargs(),
        "training": cfg.to_dict(),
        "data": info,
        "target_semantics": (
            "target = evaluation_white_cp / 100.0, White's perspective "
            "(positive = good for White). Pawn-like units."
        ),
    }
    _write_json(os.path.join(output_dir, "config.json"), config_payload)
    return output_dir


def train(cfg: TrainConfig, model_config: ModelConfig | None = None,
          log_fn=print) -> dict:
    """
    Run (or resume) a training session and return the final summary dict.

    ``log_fn`` lets callers redirect progress output (used by tests).
    """
    model_config = model_config or ModelConfig()
    device = torch.device(cfg.resolved_device())
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True  # safe, default in recent torch
    run_dir = cfg.output_dir
    os.makedirs(run_dir, exist_ok=True)
    log_file = open(os.path.join(run_dir, "train.log"), "a")

    def log(message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        log_fn(line)
        log_file.write(line + "\n")
        log_file.flush()

    # ---- data ------------------------------------------------------------
    train_ds, val_ds, info = build_datasets(cfg, verbose=True)
    from SaphNet.pipeline.engine import _make_loader
    val_loader = _make_loader(val_ds, cfg.batch_size, shuffle=False, cfg=cfg)
    log(f"dataloader: {'prefetch thread' if not cfg.num_workers else str(cfg.num_workers) + ' workers'}, "
        f"queue {cfg.prefetch_factor}, pin_memory {cfg.pin_memory and device.type == 'cuda'}")
    _setup_run_dir(run_dir, cfg, model_config, info)

    model = build_model(model_config)
    param_count = model.count_parameters()
    log(f"model: SaphNetSIM ({param_count:,} trainable parameters)")
    log(f"config: {model_config.summary()}")
    log(f"training: {cfg.describe()}")
    log(f"device: {device}")

    # ---- resume ----------------------------------------------------------
    start_epoch, global_step, best_val = 0, 0, float("inf")
    if cfg.resume:
        from SaphNet.pipeline.checkpoint import restore
        model, optimizer, start_epoch, global_step, best_val, payload = restore(
            cfg.resume, device=str(device), lr=cfg.lr, weight_decay=cfg.weight_decay)
        log(f"resumed from {cfg.resume} (epoch {start_epoch}, step {global_step}, "
            f"best val {best_val:.5f}, lr {cfg.lr}, wd {cfg.weight_decay})")
    else:
        optimizer = build_optimizer(model, cfg)
    model.to(device)

    loss_fn = build_loss(cfg.loss)
    logbook = TrainLogbook()
    run_start = time.perf_counter()
    final_summary: dict = {}

    # Mid-epoch checkpointing: make an interrupted run lose at most one step.
    def _on_step(step: int) -> None:
        if not cfg.save_steps or step % cfg.save_steps:
            return
        save_checkpoint(
            os.path.join(run_dir, "latest.pt"), model=model, optimizer=optimizer,
            epoch=epoch + 1, global_step=step, best_val_loss=best_val,
            model_config=model_config, train_config=cfg, seed=cfg.seed,
            metrics={"partial_epoch": epoch + 1, "partial_step": step})
        log(f"    epoch {epoch + 1} | mid-epoch checkpoint (step {step})")

    for epoch in range(start_epoch, cfg.epochs):
        epoch_start = time.perf_counter()
        # A fresh in-process loader per epoch: deterministic-but-varying order
        # (seed = config seed + epoch), rebuilt after any resume.
        train_loader = _make_loader(train_ds, cfg.batch_size, shuffle=True,
                                    cfg=cfg, seed=cfg.seed + epoch)
        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, cfg,
            global_step, log, on_step=_on_step)
        train_metrics, _train_preds = validate_one_epoch(
            model, train_loader, loss_fn, device, cfg)
        val_metrics, _val_preds = validate_one_epoch(
            model, val_loader, loss_fn, device, cfg)
        elapsed = time.perf_counter() - run_start
        positions_seen = (epoch + 1) * info["n_train"]

        lr = optimizer.param_groups[0]["lr"]
        logbook.add(epoch=epoch + 1, split="train", loss=train_metrics.mean_loss,
                    mae=train_metrics.mae, rmse=train_metrics.rmse,
                    mean_prediction=train_metrics.mean_prediction,
                    mean_target=train_metrics.mean_target,
                    max_abs_error=train_metrics.max_abs_error, lr=lr,
                    elapsed_s=round(elapsed, 2))
        logbook.add(epoch=epoch + 1, split="val", loss=val_metrics.mean_loss,
                    mae=val_metrics.mae, rmse=val_metrics.rmse,
                    mean_prediction=val_metrics.mean_prediction,
                    mean_target=val_metrics.mean_target,
                    max_abs_error=val_metrics.max_abs_error, lr=lr,
                    elapsed_s=round(elapsed, 2))
        _write_csv(os.path.join(run_dir, "metrics.csv"), TrainLogbook.columns,
                   logbook.rows)

        log(f"epoch {epoch + 1}/{cfg.epochs} | {time.perf_counter()-epoch_start:.1f}s | "
            f"train loss {train_loss:.5f} | val {val_metrics.format()}")

        metrics_payload = {
            "train_loss_batch_mean": train_loss,
            "train_metrics": train_metrics.as_dict(),
            "val_metrics": val_metrics.as_dict(),
        }

        # Update the best-so-far BEFORE saving `latest.pt`, otherwise a later
        # resume restores `best_val_loss = inf` and can overwrite best.pt with
        # a worse model.
        improved = val_metrics.mean_loss < best_val
        if improved:
            best_val = val_metrics.mean_loss

        if cfg.save_every and (epoch + 1) % cfg.save_every == 0:
            save_checkpoint(
                os.path.join(run_dir, "latest.pt"), model=model, optimizer=optimizer,
                epoch=epoch + 1, global_step=global_step,
                best_val_loss=best_val, model_config=model_config,
                train_config=cfg, seed=cfg.seed, metrics=metrics_payload)

        if improved:
            save_checkpoint(
                os.path.join(run_dir, "best.pt"), model=model, optimizer=optimizer,
                epoch=epoch + 1, global_step=global_step, best_val_loss=best_val,
                model_config=model_config, train_config=cfg, seed=cfg.seed,
                metrics=metrics_payload)
            log(f"epoch {epoch + 1}/{cfg.epochs} | new best val {best_val:.5f}")

        final_summary = {
            "run_dir": run_dir,
            "epochs_completed": epoch + 1,
            "global_step": global_step,
            "parameters": param_count,
            "best_val_loss": best_val,
            "final_val_metrics": val_metrics.as_dict(),
            "final_train_metrics": train_metrics.as_dict(),
            "throughput_positions_per_s": positions_seen / max(1e-9, elapsed),
            "device": str(device),
        }

    # final checkpoint
    save_checkpoint(os.path.join(run_dir, "final.pt"), model=model,
                    optimizer=optimizer,
                    epoch=cfg.epochs, global_step=global_step,
                    best_val_loss=best_val, model_config=model_config,
                    train_config=cfg, seed=cfg.seed,
                    metrics={"train": final_summary.get("final_train_metrics", {}),
                             "val": final_summary.get("final_val_metrics", {})})
    _write_json(os.path.join(run_dir, "final_summary.json"),
                {**final_summary,
                 "data": info,
                 "target_semantics":
                     "evaluation_white_cp/100, White perspective (pawn-like units)"})
    log(f"training finished: best val {best_val:.5f}; "
        f"throughput {final_summary['throughput_positions_per_s']:.1f} positions/s")
    log_file.close()
    return final_summary


__all__ = ["train"]