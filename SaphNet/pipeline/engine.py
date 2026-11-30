"""
Training / validation engine for the SaphNet pipeline.

Key properties:

* The model is the **existing** ``SaphNetSIM`` (never a bare ``SIMLayer``),
  constructed from ``ModelConfig`` (chess defaults = 94,529 parameters).
* Every forward call passes all seven inputs through the model's own
  ``forward`` signature; no architecture behaviour is changed here.
* Training uses AdamW, SmoothL1Loss by default (MSE selectable), optional
  gradient clipping and gradient accumulation.
* Validation runs under ``torch.no_grad()`` with ``model.eval()``.
* CUDA out-of-memory is handled gracefully: the batch is halved (down to a
  single sample) before skipping, so one hard sample cannot abort a run.
* Gradients are zeroed with ``set_to_none=True`` and no computation graph is
  retained across batches.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from SaphNet.pipeline.config import ModelConfig, TrainConfig
from SaphNet.pipeline.dataset import (
    ChessEvalDataset,
    PrefetchedLoader,
    batch_to_device,
    collate_samples,
    make_dataloader,
)
from SaphNet.pipeline.metrics import RegressionMetrics, evaluate_metrics
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig


def build_model(model_config: ModelConfig) -> SaphNetSIM:
    """Construct the model through ``SaphNetSIM(SaphNetSIMConfig(...))``."""
    return SaphNetSIM(SaphNetSIMConfig(**model_config.to_model_kwargs()))


def build_loss(name: str) -> torch.nn.Module:
    if name == "smoothl1":
        return torch.nn.SmoothL1Loss()
    if name == "mse":
        return torch.nn.MSELoss()
    raise ValueError(f"unknown loss {name!r} (expected 'smoothl1' or 'mse')")


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig
                    ) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                             weight_decay=cfg.weight_decay)


@dataclass
class TrainLogbook:
    """In-memory record of epoch metrics (also written to disk as CSV)."""

    columns = ("epoch", "split", "loss", "mae", "rmse", "mean_prediction",
               "mean_target", "max_abs_error", "lr", "elapsed_s")

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, **values) -> None:
        self.rows.append(values)

    def to_csv(self) -> str:
        lines = [",".join(self.columns)]
        for row in self.rows:
            lines.append(",".join(f"{row.get(c, '')}" for c in self.columns))
        return "\n".join(lines) + "\n"


def _forward_batch(model, batch: dict, device) -> torch.Tensor:
    """One forward pass with all seven model inputs (async when pinned)."""
    non_blocking = batch["sq_sq_rel"].is_pinned() and device.type == "cuda"
    sample = batch_to_device(batch, device, non_blocking=non_blocking)
    return model(
        sample["square_indices"], sample["piece_indices"], sample["piece_mask"],
        sample["sq_sq_rel"], sample["sq_pc_rel"], sample["pc_sq_rel"],
        sample["pc_pc_rel"],
    )


def _split_batch_until_fits(model, batch: dict, device, loss_fn,
                            accumulate: bool = False):
    """
    Forward+loss with OOM back-off. Returns (predictions, targets, loss).
    """
    n = batch["square_indices"].shape[0]
    for size in (n, max(1, n // 2), max(1, n // 4), 1):
        sub = {k: v[:size] for k, v in batch.items()}
        try:
            predictions = _forward_batch(model, sub, device)
            loss = loss_fn(predictions, sub["target"].to(device))
            return predictions, sub["target"], loss
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
    raise torch.cuda.OutOfMemoryError(
        "batch could not be processed even at size 1")


def _make_loader(dataset, batch_size: int, shuffle: bool, cfg: TrainConfig,
                 seed: int = 0):
    """
    Build the pipeline's loader.

    Default path (``num_workers == 0``): the in-process prefetch thread, which
    overlaps CPU descriptor generation with GPU compute and was measured to be
    the fastest option for ~11 MB descriptor batches. ``num_workers > 0``
    falls back to a classic multi-worker DataLoader (kept for experiments;
    it is slower here because the batches are large).
    """
    if cfg.num_workers and cfg.num_workers > 0:
        return make_dataloader(dataset, batch_size, shuffle,
                               num_workers=cfg.num_workers,
                               pin_memory=cfg.pin_memory and device_is_cuda(cfg),
                               prefetch_factor=cfg.prefetch_factor)
    return PrefetchedLoader(dataset, batch_size, shuffle=shuffle, seed=seed,
                            queue_size=max(1, cfg.prefetch_factor + 2))


def device_is_cuda(cfg: TrainConfig) -> bool:
    try:
        return cfg.resolved_device() == "cuda"
    except Exception:
        return False


def train_one_epoch(model, loader, optimizer, loss_fn, device, cfg: TrainConfig,
                    start_step: int, log, on_step=None) -> tuple[float, int]:
    """
    Train one epoch. Returns (mean batch loss, final global step).

    ``on_step(global_step)`` is called after each optimizer step; the pipeline
    uses it for mid-epoch checkpointing so an interrupted run loses at most
    one step rather than a whole epoch.
    """
    model.train()
    loss_sum, loss_count, steps = 0.0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    accum = max(1, cfg.grad_accum)

    for batch in loader:
        try:
            predictions, targets, loss = _split_batch_until_fits(
                model, batch, device, loss_fn)
        except torch.cuda.OutOfMemoryError:
            log("    [oom] skipped one unprocessable batch")
            continue

        batch_loss = float(loss.detach().item())
        n = targets.shape[0]
        scaled = loss / accum
        scaled.backward()
        # Drop graph references immediately; nothing is retained across batches.
        del predictions, targets, loss, scaled

        steps += 1
        global_step = start_step + steps
        if global_step % accum == 0:
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if on_step is not None:
                on_step(global_step)

        loss_sum += batch_loss * n
        loss_count += n
        if cfg.log_interval and global_step % cfg.log_interval == 0:
            log(f"    step {global_step} | batch {batch_loss:.5f} | seen {loss_count}")

    # flush a partial accumulation window at the end of the epoch
    if steps % accum != 0:
        if cfg.grad_clip and cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return (loss_sum / max(1, loss_count), start_step + steps)


def validate_one_epoch(model, loader, loss_fn, device, cfg: TrainConfig
                       ) -> tuple[RegressionMetrics, list[dict]]:
    """Validate without updating parameters. Returns (metrics, predictions)."""
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for batch in loader:
            try:
                pred = _forward_batch(model, batch, device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                size = batch["square_indices"].shape[0]
                sub = {k: v[:max(1, size // 4)] for k, v in batch.items()}
                pred = _forward_batch(model, sub, device)
            predictions.append(pred.detach().cpu())
            targets.append(batch["target"])
    if not predictions:
        raise RuntimeError("validation produced no predictions")
    pred_tensor = torch.cat(predictions, dim=0)
    target_tensor = torch.cat(targets, dim=0)
    metrics = evaluate_metrics(pred_tensor, target_tensor, loss_fn)
    records = [
        {"prediction": float(p), "target": float(t)}
        for p, t in zip(pred_tensor.flatten().tolist(),
                        target_tensor.flatten().tolist())
    ]
    return metrics, records


__all__ = [
    "build_model", "build_loss", "build_optimizer", "TrainLogbook",
    "train_one_epoch", "validate_one_epoch",
]