"""
Atomic checkpoint save / load with resume support for the training pipeline.

A checkpoint contains everything needed to resume exactly:

* ``model_state``        — model ``state_dict``
* ``optimizer_state``    — optimizer ``state_dict``
* ``epoch``              — last completed epoch
* ``global_step``        — optimizer steps taken
* ``best_val_loss``      — best validation loss seen so far
* ``model_config``       — architecture settings (reconstruct the model)
* ``train_config``       — full training configuration
* ``metrics``            — latest epoch metrics
* ``seed``               — training seed used for the split
* ``torch_version``      — for diagnostics

Writes are atomic: the payload is serialized to a temporary file in the
target directory and then ``os.replace``-d into place, so an interrupted
write can never corrupt the previous checkpoint.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import torch

from SaphNet.pipeline.config import ModelConfig, TrainConfig

CHECKPOINT_VERSION = 1


def atomic_save(payload: dict, path: str) -> None:
    """Serialize ``payload`` to ``path`` atomically."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".ckpt-", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def save_checkpoint(path: str, *, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer,
                    epoch: int, global_step: int, best_val_loss: float,
                    model_config: ModelConfig, train_config: TrainConfig,
                    seed: int, metrics: dict | None = None) -> None:
    atomic_save(
        {
            "version": CHECKPOINT_VERSION,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_val_loss": float(best_val_loss),
            "model_config": model_config.to_model_kwargs(),
            "train_config": train_config.to_dict(),
            "seed": int(seed),
            "metrics": metrics or {},
            "torch_version": torch.__version__,
        },
        path,
    )


def load_checkpoint(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"{path} is not a valid SaphNet checkpoint")
    if "model_config" not in payload or "train_config" not in payload:
        raise ValueError(
            f"{path} is missing the configuration needed to rebuild the model")
    return payload


def restore(path: str, *, device: str,
            lr: float | None = None,
            weight_decay: float | None = None
            ) -> tuple[torch.nn.Module, torch.optim.Optimizer,
                       int, int, float, dict]:
    """
    Rebuild model and optimizer from a checkpoint.

    Returns ``(model, optimizer, epoch, global_step, best_val_loss, payload)``.

    Resume semantics (documented so there is no ambiguity):
      * the optimizer's learning rate / weight decay are restored from the
        **saved optimizer state** — a resume continues exactly where the run
        left off, even if the recorded ``train_config`` used a different value;
      * pass ``lr`` / ``weight_decay`` to deliberately override them (e.g. a
        resumed run with a new ``--lr``).
    """
    from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig

    payload = load_checkpoint(path)
    model_config = ModelConfig(**payload["model_config"])
    model = SaphNetSIM(SaphNetSIMConfig(**model_config.to_model_kwargs()))
    model.load_state_dict(payload["model_state"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)  # lr from state
    optimizer.load_state_dict(payload["optimizer_state"])
    if lr is not None:
        for group in optimizer.param_groups:
            group["lr"] = lr
    if weight_decay is not None:
        for group in optimizer.param_groups:
            group["weight_decay"] = weight_decay

    model.to(device)
    return (model, optimizer, int(payload["epoch"]), int(payload["global_step"]),
            float(payload["best_val_loss"]), payload)


__all__ = ["save_checkpoint", "load_checkpoint", "restore", "atomic_save",
           "CHECKPOINT_VERSION"]