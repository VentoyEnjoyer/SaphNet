"""
SIM-0.3 experiment harness: descriptor arms, baselines, metrics, timing.

Shared by Task A (hanging-piece classification), Task B (pawn-structure
regression) and the descriptor ablations. All arms get identical splits,
budgets and seeds. No engine labels are generated here (Task C is deferred).

Task models reuse SaphNetSIM unchanged except for the final output-head width,
which an experiment must adapt to the task (regression stays 1).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn as nn

from SaphNet.chess import build_relationship_tensors_from_board
from SaphNet.chess.tasks import ablate
from SaphNet.chess.features import compute_position_features
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig

DESCRIPTOR_DIM = 37
NUM_PIECE_TYPES = 12          # STM-relative piece types (0..11)
PADDING_INDEX = 12            # unused-slot index


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class Batch:
    """Batched SIM inputs with task targets."""
    square_indices: torch.Tensor      # [B, 64]
    piece_indices: torch.Tensor       # [B, 32]
    piece_mask: torch.Tensor          # [B, 32]
    sq_sq_rel: torch.Tensor           # [B, 64, 64, 37]
    sq_pc_rel: torch.Tensor           # [B, 64, 32, 37]
    pc_sq_rel: torch.Tensor           # [B, 32, 64, 37]
    pc_pc_rel: torch.Tensor           # [B, 32, 32, 37]

    def to(self, device) -> "Batch":
        return Batch(
            square_indices=self.square_indices.to(device),
            piece_indices=self.piece_indices.to(device),
            piece_mask=self.piece_mask.to(device),
            sq_sq_rel=self.sq_sq_rel.to(device),
            sq_pc_rel=self.sq_pc_rel.to(device),
            pc_sq_rel=self.pc_sq_rel.to(device),
            pc_pc_rel=self.pc_pc_rel.to(device),
        )


class PositionRecord:
    """One position: cached descriptors + task target(s)."""

    def __init__(self, board, with_target: bool = True):
        self.board = board
        self.tensors = build_relationship_tensors_from_board(board)
        self.slots: list[int] = []      # Task A: queried piece slots
        self.labels: list[int] = []     # Task A: per-slot labels
        self.target: float | None = None  # Task B: scalar target
        if with_target:
            from SaphNet.chess.tasks import task_b_target
            self.target = task_b_target(board)

    def to(self, device, ablate_group: str | None = None,
           expose_single_piece: bool = False, randomize: bool = False) -> tuple[Batch, torch.Tensor, torch.Tensor]:
        """Return (batch, targets, slot_mask) for this record."""
        t = self.tensors
        rows = self.slots if self.slots else list(range(0, 1))
        B = len(rows)

        rels = {"sq_sq_rel": t.sq_sq_rel, "sq_pc_rel": t.sq_pc_rel,
                "pc_sq_rel": t.pc_sq_rel, "pc_pc_rel": t.pc_pc_rel}
        if ablate_group is not None:
            rels = ablate(rels, ablate_group)
        if randomize:
            rels = {k: (torch.randn(v.shape) * v.std().item()
                        + v.mean().item()).clamp(0.0, 1.0)
                    for k, v in rels.items()}

        if expose_single_piece and self.slots:
            piece_indices = torch.full((B, 32), PADDING_INDEX, dtype=torch.long)
            piece_mask = torch.zeros(B, 32, dtype=torch.bool)
            for b, slot in enumerate(self.slots):
                piece_indices[b, slot] = t.piece_indices[slot]
                piece_mask[b, slot] = True
            labels = torch.tensor(self.labels, dtype=torch.long)
        else:
            piece_indices = t.piece_indices.unsqueeze(0)
            piece_mask = t.piece_mask.unsqueeze(0)
            labels = torch.tensor([[self.target]], dtype=torch.float32)

        batch = Batch(
            square_indices=t.square_indices.unsqueeze(0).expand(B, 64),
            piece_indices=piece_indices,
            piece_mask=piece_mask,
            sq_sq_rel=rels["sq_sq_rel"].unsqueeze(0).expand(B, 64, 64, 37),
            sq_pc_rel=rels["sq_pc_rel"].unsqueeze(0).expand(B, 64, 32, 37),
            pc_sq_rel=rels["pc_sq_rel"].unsqueeze(0).expand(B, 32, 64, 37),
            pc_pc_rel=rels["pc_pc_rel"].unsqueeze(0).expand(B, 32, 32, 37),
        )
        return batch.to(device), labels.to(device), t.piece_mask.to(device)


# ---------------------------------------------------------------------------
# Task models (SIM is untouched apart from the output-head width)
# ---------------------------------------------------------------------------

def sim_with_head(*, relationship_dim: int, hidden_dim: int, num_blocks: int,
                  n_out: int, dropout: float, param_mode: str = "shared") -> SaphNetSIM:
    """SaphNetSIM whose final linear outputs `n_out` values."""
    model = SaphNetSIM(SaphNetSIMConfig(
        hidden_dim=hidden_dim, relationship_dim=relationship_dim,
        num_sim_blocks=num_blocks, dropout=dropout, param_mode=param_mode))
    model.eval_head[-1] = nn.Linear(hidden_dim // 2, n_out)
    for m in model.eval_head:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return model


class PieceCountBaseline(nn.Module):
    """Piece-identity-only baseline (cannot see attacks, defenses or pawns)."""

    def __init__(self, n_out: int = 1):
        super().__init__()
        self.net = nn.Linear(NUM_PIECE_TYPES, n_out)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def forward(self, square_indices, piece_indices, piece_mask, *args):
        B = piece_indices.shape[0]
        counts = torch.zeros(B, NUM_PIECE_TYPES, device=piece_indices.device)
        counts.scatter_add_(1, piece_indices.clamp(max=NUM_PIECE_TYPES - 1),
                            piece_mask.float())
        return self.net(counts)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class PieceCountMLP(nn.Module):
    """Nonlinear composition-only baseline.

    Same piece-count histogram input as :class:`PieceCountBaseline` (no
    descriptors, no geometry), but with a hidden layer — the "can a small
    material-only MLP do it?" probe. A linear probe cannot expose
    non-additive inventory effects; this one can, while remaining ~2 orders
    of magnitude cheaper than SIM.
    """

    def __init__(self, n_out: int = 1, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NUM_PIECE_TYPES, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_out),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, square_indices, piece_indices, piece_mask, *args):
        B = piece_indices.shape[0]
        counts = torch.zeros(B, NUM_PIECE_TYPES, device=piece_indices.device)
        counts.scatter_add_(1, piece_indices.clamp(max=NUM_PIECE_TYPES - 1),
                            piece_mask.float())
        return self.net(counts)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class ArmResult:
    arm: str
    task: str
    params: int
    final_train: float
    final_val: float
    final_test: float
    best_val: float
    fwd_ms: float = 0.0
    fb_ms: float = 0.0
    peak_mb: float = 0.0
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

def train_arm(records_train, records_val, records_test, device, *,
              arm: str, task: str, model_factory: Callable[[], nn.Module],
              epochs: int, lr: float, seed: int, ablate_group: str | None = None,
              log=None) -> ArmResult:
    """
    Train one arm. `arm` selects the descriptor treatment:
      full | zeroed | random | piece_only | ablate:<group> | baseline
    """
    torch.manual_seed(seed)
    model = model_factory().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    is_class = task == "A"
    expose_single = task == "A"
    loss_fn = nn.CrossEntropyLoss() if is_class else nn.MSELoss()

    def forward_split(records, train: bool) -> tuple[float, list, list]:
        model.train(train)
        tot, cnt = 0.0, 0
        preds, golds = [], []
        for rec in records:
            ab = ablate_group if arm.startswith("ablate:") else None
            batch, targets, _mask = rec.to(
                device, ablate_group=ab,
                expose_single_piece=expose_single,
                randomize=(arm == "random"))
            if arm == "zeroed":
                batch.sq_sq_rel = torch.zeros_like(batch.sq_sq_rel)
                batch.sq_pc_rel = torch.zeros_like(batch.sq_pc_rel)
                batch.pc_sq_rel = torch.zeros_like(batch.pc_sq_rel)
                batch.pc_pc_rel = torch.zeros_like(batch.pc_pc_rel)
            if train:
                opt.zero_grad(set_to_none=True)
            out = model(batch.square_indices, batch.piece_indices, batch.piece_mask,
                        batch.sq_sq_rel, batch.sq_pc_rel, batch.pc_sq_rel, batch.pc_pc_rel)
            if is_class:
                loss = loss_fn(out, targets)
                preds.extend(out.argmax(-1).tolist())
                golds.extend(targets.tolist())
            else:
                loss = loss_fn(out, targets)
                preds.extend(out.flatten().tolist())
                golds.extend(targets.flatten().tolist())
            if train:
                loss.backward()
                opt.step()
            n = targets.shape[0]
            tot += loss.item() * n
            cnt += n
        return tot / max(1, cnt), preds, golds

    best_val = float("inf")
    for epoch in range(epochs):
        forward_split(records_train, train=True)
        if (epoch + 1) % max(1, epochs // 4) == 0 or epoch == epochs - 1:
            vl = forward_split(records_val, train=False)[0]
            best_val = min(best_val, vl)
            if log:
                log(f"      epoch {epoch + 1}/{epochs}: val={vl:.5f}")

    tr_loss = forward_split(records_train, train=False)[0]
    va_loss, va_pred, va_gold = forward_split(records_val, train=False)
    te_loss, te_pred, te_gold = forward_split(records_test, train=False)

    result = ArmResult(arm=arm, task=task, params=model.count_parameters(),
                       final_train=tr_loss, final_val=va_loss, final_test=te_loss,
                       best_val=best_val)

    # timing on one representative position batch
    rep = records_val[0] if records_val else records_train[0]
    batch, _t, _m = rep.to(device, expose_single_piece=expose_single)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        for _ in range(3):
            model(batch.square_indices, batch.piece_indices, batch.piece_mask,
                  batch.sq_sq_rel, batch.sq_pc_rel, batch.pc_sq_rel, batch.pc_pc_rel)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            model(batch.square_indices, batch.piece_indices, batch.piece_mask,
                  batch.sq_sq_rel, batch.sq_pc_rel, batch.pc_sq_rel, batch.pc_pc_rel)
        if device.type == "cuda":
            torch.cuda.synchronize()
        result.fwd_ms = (time.perf_counter() - t0) / 10 * 1000
    model.train()
    t0 = time.perf_counter()
    for _ in range(5):
        model.zero_grad(set_to_none=True)
        out = model(batch.square_indices, batch.piece_indices, batch.piece_mask,
                    batch.sq_sq_rel, batch.sq_pc_rel, batch.pc_sq_rel, batch.pc_pc_rel)
        out.sum().backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    result.fb_ms = (time.perf_counter() - t0) / 5 * 1000
    result.peak_mb = (torch.cuda.max_memory_allocated() / 1e6
                      if device.type == "cuda" else 0.0)

    if task == "A":
        result.extra["val_pred"] = va_pred
        result.extra["val_gold"] = va_gold
    result.extra["test_pred"] = te_pred
    result.extra["test_gold"] = te_gold

    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def classification_report(pred: list, gold: list, num_classes: int) -> dict:
    """Accuracy, per-class precision/recall/F1 and the confusion matrix."""
    correct = sum(1 for p, g in zip(pred, gold) if p == g)
    acc = correct / max(1, len(gold))
    confusion = [[0] * num_classes for _ in range(num_classes)]
    for p, g in zip(pred, gold):
        confusion[g][p] += 1
    per_class = {}
    for c in range(num_classes):
        tp = confusion[c][c]
        fp = sum(confusion[r][c] for r in range(num_classes)) - tp
        fn = sum(confusion[c][p] for p in range(num_classes)) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        per_class[c] = {"precision": precision, "recall": recall, "f1": f1,
                       "support": sum(confusion[c])}
    return {"accuracy": acc, "per_class": per_class, "confusion": confusion}


def regression_report(pred: list, gold: list) -> dict:
    mae = sum(abs(p - g) for p, g in zip(pred, gold)) / max(1, len(gold))
    rmse = (sum((p - g) ** 2 for p, g in zip(pred, gold)) / max(1, len(gold))) ** 0.5
    return {"mae": mae, "rmse": rmse}