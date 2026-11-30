"""
Conventional full-edge descriptor MLP baseline for SIM-0.4.

This is a *conventional feedforward / set-function* architecture (DeepSets
style). It consumes the same 37-channel chess descriptors SIM receives,
with **no** target/source token conditioning, no gates, no messages, no
relationship encoder and no residual stream updates:

    per-edge transform  phi: R^37 -> R^h      (shared weights, ReLU)
    masked mean aggregation per edge set
    output MLP          rho: R^(4h) -> R^1

Because phi is shared across edges and the aggregation is a masked mean, all
9,216 (target, source) pairs per position contribute through a nonlinear
function of their 37 raw channels -- the pooled SIM-0.3 baseline instead
averaged the *channels* per target (7,104 features) and could not express
any per-edge interaction.

Edge sets (per position) and their validity:

    sq_sq_rel [B,64,64,37]  -> 4,096 edges, always valid
    sq_pc_rel [B,64,32,37]  -> 2,048 edges, valid where the piece slot is valid
    pc_sq_rel [B,32,64,37]  -> 2,048 edges, valid where the piece slot is valid
    pc_pc_rel [B,32,32,37]  -> 1,024 edges, valid where both slots are valid

Padded entries are already zeroed to zero (all 37 channels), and the
validity masks below are derived from `piece_mask`, so they contribute
exactly nothing to the aggregation -- mirroring how SIM excludes invalid
piece tokens.

Because a position has 1..32 pieces, the number of *valid* edges varies;
the masked mean keeps the output invariant to padding and to the number of
pieces (the same property SIM's masked pooling provides).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class FullEdgeConfig:
    """Configuration of the full-edge MLP baseline."""

    edge_width: int = 288        # hidden width of the per-edge MLP phi
    edge_depth: int = 1          # hidden layers inside phi
    head_width: int = 288        # hidden width of the output MLP rho
    head_depth: int = 3          # hidden layers inside rho
    activation: str = "relu"
    # LayerNorm on the aggregated (masked-mean) features. Without it the mean
    # over ~9,000 edges produces a very small activ scale, which starves the
    # output MLP at the shared learning rate. LayerNorm is a standard MLP
    # component that adds no information (and SIM itself uses LayerNorm in its
    # residual updates), so it does not constitute an unfair advantage.
    pool_norm: str = "layer"     # "layer" | "none"

    def describe(self) -> str:
        return (f"phi=Linear(37->{self.edge_width})+{'ReLU+' * self.edge_depth}"
                f"{self.edge_width}@{self.edge_depth} hidden) + "
                f"masked-mean over 4 edge sets + rho(MLP {self.edge_width*4}->"
                f"{self.head_width}@{self.head_depth} hidden -> 1)")


def _activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU(), "gelu": nn.GELU(), "silu": nn.SiLU(),
            "tanh": nn.Tanh()}[name]


def _mlp(in_dim: int, width: int, depth: int, out_dim: int,
         activation: str) -> nn.Sequential:
    """A conventional MLP: `depth` hidden layers of `width`, then output."""
    layers: list[nn.Module] = []
    if depth <= 0:
        layers.append(nn.Linear(in_dim, out_dim))
    else:
        layers.append(nn.Linear(in_dim, width))
        layers.append(_activation(activation))
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(_activation(activation))
        layers.append(nn.Linear(width, out_dim))
    return nn.Sequential(*layers)


class FullEdgeMLP(nn.Module):
    """
    Conventional MLP over the complete per-edge descriptor representation.

    Inputs are the same seven tensors as SIM's; only the four descriptor
    tensors are used (square/piece indices and the mask are used solely to
    derive edge validity, exactly as SIM uses them for masking).
    """

    def __init__(self, config: FullEdgeConfig):
        super().__init__()
        self.config = config
        self.phi = _mlp(37, config.edge_width, config.edge_depth,
                        config.edge_width, config.activation)
        self.pool_norm: nn.Module = (
            nn.LayerNorm(config.edge_width * 4) if config.pool_norm == "layer"
            else nn.Identity()
        )
        self.rho = _mlp(config.edge_width * 4, config.head_width,
                        config.head_depth, 1, config.activation)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    # -- edge validity -------------------------------------------------------
    @staticmethod
    def edge_masks(piece_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Validity of every edge, derived from the piece mask.

        Returns tensors broadcastable to the four descriptor tensors:
            sq_sq: [B, 64, 64, 1]     all True
            sq_pc: [B, 64, 32, 1]     True where the piece slot is valid
            pc_sq: [B, 32, 64, 1]     True where the piece slot is valid
            pc_pc: [B, 32, 32, 1]     True where both slots are valid
        """
        B, P = piece_mask.shape
        pm = piece_mask                                     # [B, P]
        ones = torch.ones(B, 64, 64, 1, dtype=torch.bool, device=pm.device)
        sq_pc = pm[:, None, :, None].expand(B, 64, P, 1)    # [B,64,P,1]
        pc_sq = pm[:, :, None, None].expand(B, P, 64, 1)    # [B,P,64,1]
        pc_pc = (pm[:, None, :] & pm[:, :, None])[:, :, :, None]  # [B,P,P,1]
        return {"sq_sq": ones, "sq_pc": sq_pc, "pc_sq": pc_sq, "pc_pc": pc_pc}

    def forward(self, square_indices, piece_indices, piece_mask,
                sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel) -> torch.Tensor:
        pooled = []
        masks = self.edge_masks(piece_mask)
        for name, tensor in (("sq_sq", sq_sq_rel), ("sq_pc", sq_pc_rel),
                             ("pc_sq", pc_sq_rel), ("pc_pc", pc_pc_rel)):
            B = tensor.shape[0]
            edges = tensor.flatten(1, -2)                       # [B, E, 37]
            mask = masks[name].expand(B, *tensor.shape[1:-1], 1)  # [B, E_shape, 1]
            mask = mask.reshape(B, -1, 1).to(edges.dtype)        # [B, E, 1]
            features = self.phi(edges)                          # [B, E, h]
            masked = features * mask
            count = mask.sum(dim=1).clamp(min=1.0)              # [B, 1]
            pooled.append(masked.sum(dim=1) / count)           # [B, h]
        aggregated = self.pool_norm(torch.cat(pooled, dim=-1))  # [B, 4h]
        return self.rho(aggregated)                             # [B, 1]

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)