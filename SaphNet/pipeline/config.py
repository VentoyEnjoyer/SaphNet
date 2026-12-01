"""
Configuration for the SaphNet training pipeline.

Two dataclasses:

* ``ModelConfig``  — the architecture settings the pipeline uses. The chess
  defaults are the SIM-0.1.1 defaults with ``relationship_dim=37`` for the
  chess-aware descriptor frontend, and they reproduce the verified
  94,529-parameter model.
* ``TrainConfig``  — optimisation / I-O settings (data, batch, lr, epochs,
  checkpointing, logging).

Neither dataclass changes the architecture implementation; the model is
always constructed as ``SaphNetSIM(SaphNetSIMConfig(**asdict(ModelConfig)))``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from SaphNet.chess.descriptors import RELATIONSHIP_DIM as CHESS_RELATIONSHIP_DIM


@dataclass
class ModelConfig:
    """
    Architecture configuration passed straight to ``SaphNetSIMConfig``.

    The chess defaults below are the mandated SIM-0.2 settings and yield
    exactly 94,529 trainable parameters (verified by the test suite).
    """

    num_square_tokens: int = 64
    num_piece_tokens: int = 32
    n_piece_types: int = 12
    hidden_dim: int = 64
    relationship_dim: int = CHESS_RELATIONSHIP_DIM  # 37
    num_sim_blocks: int = 2
    dropout: float = 0.1
    param_mode: str = "shared"
    degree_mode: str = "gate_sum"
    use_bias: bool = False
    residual: str = "post_ln"
    piece_self: bool = True

    def to_model_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for ``SaphNetSIMConfig(**kwargs)``."""
        return asdict(self)

    def summary(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in asdict(self).items())


#: The default chess-aware model configuration (94,529 parameters).
DEFAULT_CHESS_MODEL_CONFIG = ModelConfig()


#: Where a fresh run writes its artifacts by default.
DEFAULT_OUTPUT_DIR = os.path.join("Alphinet-runs", "run")

#: Dataset columns the pipeline reads.
TARGET_COLUMN = "evaluation_white_cp"
FEN_COLUMN = "fen"
POSITION_KEY_FIELDS = 4  # first four FEN fields identify the position


@dataclass
class TrainConfig:
    """Everything needed to run (or resume) a training session."""

    # --- data -------------------------------------------------------------
    dataset: str = "/home/oliver/Downloads/dataset_clamped.csv"
    target_column: str = TARGET_COLUMN
    fen_column: str = FEN_COLUMN
    limit: int | None = None          # cap positions after filtering (None = all)
    val_fraction: float = 0.1
    seed: int = 1234
    # Off by default so existing runs reproduce exactly. On: whole groups
    # (game provenance, or caller-provided group_fn) go to one split only —
    # no position is within one ply of the opposite split. The audit
    # (experiments/results/sim05_dataset_audit.txt) measured the row-wise
    # split leaking 1.94% of val positions as 1-ply successors of train.
    group_split: bool = False         # group-aware (game-level) split
    # Descriptor caching is OFF by default: each position is visited once per
    # epoch, so an in-memory cache buys nothing while each position costs
    # ~1.36 MB (the whole cleaned dataset would need ~62 GB).
    use_cache: bool = False           # FEN -> descriptor cache (bounded LRU)
    cache_max_entries: int = 256      # LRU bound when caching in memory
    cache_dir: str | None = None      # optional on-disk descriptor cache root

    # --- optimisation ------------------------------------------------------
    epochs: int = 1
    batch_size: int = 8               # conservative for the 4 GB T600
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 1.0            # <= 0 disables clipping
    grad_accum: int = 1
    loss: str = "smoothl1"            # smoothl1 | mse
    device: str = "auto"              # auto | cpu | cuda
    amp: bool = False                 # mixed precision, off by default
    # Descriptor generation is CPU-bound python-chess; these only change how
    # fast data arrives, never what is trained on.
    num_workers: int = 0               # 0 = in-process prefetch thread (fastest)
    prefetch_factor: int = 4          # batches queued ahead
    pin_memory: bool = True           # pinned host memory for async H2D copies

    # --- checkpointing / logging -------------------------------------------
    output_dir: str = DEFAULT_OUTPUT_DIR
    resume: str | None = None
    save_every: int = 1               # save latest every N epochs (0 = only final)
    save_steps: int = 0               # also save latest every N optimizer steps
    log_interval: int = 50            # progress lines every N optimizer steps

    def resolved_device(self) -> str:
        if self.device == "auto":
            return "cuda" if torch_cuda_available() else "cpu"
        return self.device

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def describe(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in asdict(self).items())


def torch_cuda_available() -> bool:
    """Isolated import so ``config`` can be used without a CUDA stack."""
    import torch
    return torch.cuda.is_available()


__all__ = [
    "ModelConfig", "DEFAULT_CHESS_MODEL_CONFIG", "TrainConfig",
    "DEFAULT_OUTPUT_DIR", "TARGET_COLUMN", "FEN_COLUMN", "POSITION_KEY_FIELDS",
]