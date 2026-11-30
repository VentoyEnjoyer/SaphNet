"""
Regression metrics for the SaphNet evaluation pipeline.

All metrics are computed in the **model's target units** (pawn-like units,
i.e. ``evaluation_white_cp / 100``). Centipawn equivalents are provided for
readability; no metric is a measure of playing strength.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import torch


@dataclass
class RegressionMetrics:
    """Aggregate regression metrics for a set of predictions."""

    n: int
    mean_loss: float          # model's loss units (same as training loss)
    mae: float                # mean absolute error, pawn-like units
    rmse: float               # root mean squared error, pawn-like units
    mean_prediction: float    # mean of predictions, pawn-like units
    mean_target: float        # mean of targets, pawn-like units
    max_abs_error: float      # max |prediction - target|, pawn-like units

    def as_dict(self) -> dict:
        data = asdict(self)
        data["mae_centipawns"] = self.mae * 100.0
        data["rmse_centipawns"] = self.rmse * 100.0
        data["max_abs_error_centipawns"] = self.max_abs_error * 100.0
        return data

    def format(self) -> str:
        return (
            f"n={self.n} loss={self.mean_loss:.5f} "
            f"MAE={self.mae:.4f}p ({self.mae*100:.1f}cp) "
            f"RMSE={self.rmse:.4f}p ({self.rmse*100:.1f}cp) "
            f"pred={self.mean_prediction:+.4f}p tgt={self.mean_target:+.4f}p "
            f"maxAE={self.max_abs_error:.4f}p ({self.max_abs_error*100:.1f}cp)"
        )


def evaluate_metrics(predictions: torch.Tensor, targets: torch.Tensor,
                     loss_fn: torch.nn.Module | None = None) -> RegressionMetrics:
    """
    Compute metrics from stacked predictions/targets of shape [N, 1].

    ``loss_fn`` is the same loss used for training (so ``mean_loss`` is
    comparable to the training loss); defaults to SmoothL1 (beta=1.0).
    """
    if predictions.shape != targets.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {tuple(predictions.shape)} vs "
            f"{tuple(targets.shape)}")
    if predictions.numel() == 0:
        raise ValueError("cannot compute metrics on an empty set")
    predictions = predictions.detach().float().view(-1)
    targets = targets.detach().float().view(-1)
    if loss_fn is None:
        loss_fn = torch.nn.SmoothL1Loss()
    mean_loss = float(loss_fn(predictions, targets).item())
    abs_err = (predictions - targets).abs()
    return RegressionMetrics(
        n=targets.numel(),
        mean_loss=mean_loss,
        mae=float(abs_err.mean().item()),
        rmse=float(((predictions - targets) ** 2).mean().sqrt().item()),
        mean_prediction=float(predictions.mean().item()),
        mean_target=float(targets.mean().item()),
        max_abs_error=float(abs_err.max().item()),
    )


__all__ = ["RegressionMetrics", "evaluate_metrics"]