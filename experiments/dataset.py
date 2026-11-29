"""
Controlled synthetic dataset for SIM architecture experiments.

Task: "Cross-stream affinity aggregation"

The target depends on deliberately constructed relationships between the
square and piece token streams, requiring the model to use all four
interaction pathways:

  A = mean over valid pieces of tanh(<q_a, mean over squares of f(t_p, s)>)   (Square->Piece)
  B = mean over squares of tanh(<q_b, sum over valid pieces of f(t_p, s)>)    (Piece->Square)
  C = mean over valid piece pairs of tanh(<q_c, g(t_p, t_q)>)                 (Piece->Piece)

The square-square pathway is exercised via a fixed background feature set.

The dataset is deterministic given the seed. All relationship tensors are
generated from a small set of seeded tensors; NO chess semantics are used.
"""

from dataclasses import dataclass

import torch


@dataclass
class DatasetConfig:
    n_train: int = 512
    n_val: int = 128
    relationship_dim: int = 12
    min_pieces: int = 2
    max_pieces: int = 16
    noise: float = 0.01
    seed: int = 12345


class SyntheticBatch:
    """Container for a batch of synthetic samples."""

    def __init__(self, square_indices, piece_indices, piece_mask,
                 sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel, targets):
        self.square_indices = square_indices
        self.piece_indices = piece_indices
        self.piece_mask = piece_mask
        self.sq_sq_rel = sq_sq_rel
        self.sq_pc_rel = sq_pc_rel
        self.pc_sq_rel = pc_sq_rel
        self.pc_pc_rel = pc_pc_rel
        self.targets = targets

    def to(self, device):
        return SyntheticBatch(
            self.square_indices.to(device), self.piece_indices.to(device),
            self.piece_mask.to(device), self.sq_sq_rel.to(device),
            self.sq_pc_rel.to(device), self.pc_sq_rel.to(device),
            self.pc_pc_rel.to(device), self.targets.to(device),
        )

    def __len__(self):
        return self.targets.shape[0]


def _compute_targets(pc_sq_rel, sq_pc_rel, pc_pc_rel, piece_mask, q_a, q_b, q_c):
    """Compute targets from relationship tensors (all before normalization)."""
    # A: per-piece aggregation over squares -> masked mean over pieces
    # pc_sq_rel: [B, 32, 64, R] -> [B, 32, 64] -> mean over squares -> [B, 32]
    per_piece_a = torch.tanh((pc_sq_rel * q_a).sum(-1)).mean(dim=2)  # [B, 32]
    pm = piece_mask.float()
    a = (per_piece_a * pm).sum(1) / pm.sum(1).clamp(min=1.0)

    # B: per-square sum over valid pieces -> mean over squares
    # sq_pc_rel: [B, 64, 32, R] -> [B, 64, 32] -> sum over pieces -> [B, 64]
    valid_only = sq_pc_rel * piece_mask.unsqueeze(1).unsqueeze(-1)  # [B, 64, 32, R]
    per_sq_b = torch.tanh((valid_only * q_b).sum(-1)).sum(dim=2)    # [B, 64]
    b = per_sq_b.mean(dim=1)

    # C: valid piece pairs (excluding diagonal) -> mean
    pair_mask = (piece_mask.unsqueeze(2) & piece_mask.unsqueeze(1)).float()  # [B, 32, 32]
    pair_mask = pair_mask * (1.0 - torch.eye(32, device=pc_pc_rel.device))
    n_pairs = pair_mask.sum(dim=(1, 2)).clamp(min=1.0)
    pairs = pair_mask * torch.tanh((pc_pc_rel * q_c).sum(-1))  # [B, 32, 32]
    c = pairs.sum(dim=(1, 2)) / n_pairs

    return a + 0.5 * b + 0.5 * c


def make_dataset(cfg: DatasetConfig, split: str, device=None) -> SyntheticBatch:
    """Generate a split of the synthetic dataset.

    IMPORTANT: the world tensors (f(t,s), g(t,t'), and the readout vectors
    q_a/q_b/q_c) are FIXED across splits, derived from cfg.seed. Only the
    sampled positions differ, so train/val measure generalization over
    positions rather than over different target functions. Splitting on the
    target function itself would make the task unlearnable by construction.
    """
    device = device or torch.device("cpu")
    n = cfg.n_train if split == "train" else cfg.n_val
    g = torch.Generator().manual_seed(cfg.seed if split == "train" else cfg.seed + 1)
    world = torch.Generator().manual_seed(cfg.seed)  # fixed target rule
    R = cfg.relationship_dim

    # Fixed world tensors (identical for every split)
    piece_sq = torch.randn(13, 64, R, generator=world) * 0.5        # f(t, s)
    sq_sq = torch.randn(64, 64, R, generator=world) * 0.3
    pc_pc = torch.randn(13, 13, R, generator=world) * 0.3
    q_a = torch.randn(R, generator=world)
    q_b = torch.randn(R, generator=world)
    q_c = torch.randn(R, generator=world)

    # Sample generation
    square_indices = torch.arange(64).unsqueeze(0).expand(n, 64).contiguous()
    piece_indices = torch.full((n, 32), 12, dtype=torch.long)  # padding index 12
    piece_mask = torch.zeros(n, 32, dtype=torch.bool)

    n_pieces = torch.randint(cfg.min_pieces, cfg.max_pieces + 1, (n,), generator=g)
    for i in range(n):
        k = int(n_pieces[i])
        # random slot positions for pieces (tests mask handling, not just prefix)
        slots = torch.randperm(32, generator=g)[:k]
        types = torch.randint(0, 12, (k,), generator=g)
        piece_mask[i, slots] = True
        piece_indices[i, slots] = types

    # Relationship tensors
    pc_sq_rel = piece_sq[piece_indices]                       # [n, 32, 64, R]
    sq_pc_rel = pc_sq_rel.transpose(1, 2)                    # [n, 64, 32, R]
    sq_sq_rel = sq_sq.unsqueeze(0).expand(n, 64, 64, R).contiguous()
    pc_pc_rel = pc_pc[piece_indices.unsqueeze(2), piece_indices.unsqueeze(1)]  # [n,32,32,R]

    targets = _compute_targets(pc_sq_rel, sq_pc_rel, pc_pc_rel, piece_mask, q_a, q_b, q_c)

    # Add small noise
    if cfg.noise > 0:
        targets = targets + torch.randn(n, generator=g) * cfg.noise

    return SyntheticBatch(square_indices, piece_indices, piece_mask,
                          sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel,
                          targets.unsqueeze(1))