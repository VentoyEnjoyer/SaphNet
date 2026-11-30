"""SaphNet training pipeline.

A standalone training system around the **existing** architecture
(`SaphNet.training.saphnet_sim.SaphNetSIM`). Nothing here reimplements or
modifies the model; the pipeline only supplies data, optimisation,
checkpointing, metrics and a CLI.

Modules:
    config     — training/model configuration dataclasses and defaults
    dataset    — chess-aware CSV dataset, splitting, caching
    metrics    — regression metrics in pawn-like units (+ centipawns)
    checkpoint — atomic checkpoint save/load with resume support
    engine     — training/validation loops
    evaluate   — held-out evaluation report + predictions dump
    cli        — command-line entry point (train / evaluate)
"""

from SaphNet.pipeline.config import (
    DEFAULT_CHESS_MODEL_CONFIG,
    ModelConfig,
    TrainConfig,
)
from SaphNet.pipeline.metrics import RegressionMetrics, evaluate_metrics
from SaphNet.pipeline.dataset import ChessEvalDataset, load_dataset_rows, split_rows

__all__ = [
    "DEFAULT_CHESS_MODEL_CONFIG",
    "ModelConfig",
    "TrainConfig",
    "ChessEvalDataset",
    "load_dataset_rows",
    "split_rows",
    "RegressionMetrics",
    "evaluate_metrics",
]