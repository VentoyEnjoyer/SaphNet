"""
Experimental variants of the SIM layer for controlled comparison.

This module parameterizes the architecture so experiments can compare:
- Shared vs independent pathway parameters (C1)
- Degree normalization: gate-sum vs mask-sum (C2)
- Biases on/off (C3)
- Post-LN vs Pre-LN residual updates
- Piece-piece self-interactions on/off

Variant semantics:
  param_mode: "shared" | "independent" | "cross_split"
      shared      -> one set of gate/message params for all 4 pathways
      independent -> separate params for each of the 4 pathways
      cross_split -> separate params for cross-stream (sq->pc, pc->sq) vs
                     intra-stream (pc->pc, sq->sq)
  degree_mode: "gate_sum" | "mask_sum"
  use_bias: bool for gating/message/update projections
  residual: "post_ln" | "pre_ln"
  piece_self: True -> include diagonal in pc_pc mask
"""

from dataclasses import dataclass, replace as _dc_replace
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class VariantConfig:
    num_squares: int = 64
    num_pieces: int = 32
    n_piece_types: int = 12  # 12 types + 1 padding index
    hidden_dim: int = 64
    relationship_dim: int = 12
    param_mode: str = "shared"        # shared | independent | cross_split
    degree_mode: str = "gate_sum"     # gate_sum | mask_sum
    use_bias: bool = False
    residual: str = "post_ln"         # post_ln | pre_ln
    piece_self: bool = True
    dropout: float = 0.0              # experiments use 0.0 by default


class _PathwayParams(nn.Module):
    """Parameter set for one or a group of pathways."""

    def __init__(self, hidden_dim: int, use_bias: bool) -> None:
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim, bias=use_bias)
        self.W_b = nn.Linear(hidden_dim, hidden_dim, bias=use_bias)
        self.W_r = nn.Linear(hidden_dim, hidden_dim, bias=use_bias)
        self.w_g = nn.Linear(hidden_dim, 1, bias=use_bias)
        self.W_m = nn.Linear(hidden_dim * 2, hidden_dim, bias=use_bias)


class VariantSIMLayer(nn.Module):
    """
    Parameterized SIM layer variant for experimental comparison.

    Pathways:
      0: Square -> Piece  (target=pieces, source=squares)
      1: Piece -> Square  (target=squares, source=pieces)
      2: Piece -> Piece   (target=pieces, source=pieces)
      3: Square -> Square (target=squares, source=squares)
    """

    def __init__(self, config: VariantConfig) -> None:
        super().__init__()
        self.cfg = config
        d = config.hidden_dim
        self.num_squares = config.num_squares
        self.num_pieces = config.num_pieces

        self.rel_encoder = nn.Sequential(
            nn.Linear(config.relationship_dim, d),
            nn.LayerNorm(d),
        )

        # Pathway parameter sets based on param_mode
        if config.param_mode == "shared":
            self.pathway_params = nn.ModuleList([_PathwayParams(d, config.use_bias)])
            self._pathway_index = [0, 0, 0, 0]
        elif config.param_mode == "independent":
            self.pathway_params = nn.ModuleList(
                [_PathwayParams(d, config.use_bias) for _ in range(4)]
            )
            self._pathway_index = [0, 1, 2, 3]
        elif config.param_mode == "cross_split":
            self.pathway_params = nn.ModuleList(
                [_PathwayParams(d, config.use_bias) for _ in range(2)]
            )
            # cross-stream: sq->pc, pc->sq -> set 0 | intra: pc->pc, sq->sq -> set 1
            self._pathway_index = [0, 0, 1, 1]
        else:
            raise ValueError(f"unknown param_mode: {config.param_mode}")

        # Update networks
        bias = config.use_bias
        self.W_g = nn.Linear(d * 2, d, bias=bias)
        self.W_u = nn.Linear(d * 2, d, bias=bias)
        self.norm = nn.LayerNorm(d)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

        # self-loop exclusion mask (registered lazily via buffer for device tracking)
        if not config.piece_self:
            self.register_buffer(
                "not_self",
                ~torch.eye(config.num_pieces, dtype=torch.bool),
            )
        else:
            self.register_buffer("not_self", None) if False else None
            self.not_self = None

    # ---- gate / message helpers -------------------------------------------

    def _gate_and_message(
        self,
        params: nn.Module,
        x_i: torch.Tensor,   # [B, N_i, d]
        x_j: torch.Tensor,  # [B, N_j, d]
        r_ij: torch.Tensor,  # [B, N_i, N_j, d]
        mask: torch.Tensor,  # [B, N_i, N_j] bool
    ) -> torch.Tensor:
        """Compute degree-normalized aggregate message M_i: [B, N_i, d]."""
        gate_input = torch.tanh(
            params.W_a(x_i).unsqueeze(-2)
            + params.W_b(x_j).unsqueeze(-3)
            + params.W_r(r_ij)
        )
        gate = torch.sigmoid(params.w_g(gate_input).squeeze(-1))  # [B, N_i, N_j]

        # Message content
        x_j_expanded = x_j.unsqueeze(-3).expand_as(r_ij)
        messages = params.W_m(torch.cat([x_j_expanded, r_ij], dim=-1))
        gated = messages * gate.unsqueeze(-1)

        # Degree normalization
        if self.cfg.degree_mode == "gate_sum":
            degree = gate.sum(dim=-1).clamp(min=1.0)
        else:  # mask_sum
            degree = mask.float().sum(dim=-1).clamp(min=1.0)
        M_i = gated.sum(dim=-2) / degree.unsqueeze(-1).sqrt()
        return M_i

    def _update(
        self,
        x_i: torch.Tensor,     # [B, N_i, d]
        M_i: torch.Tensor,     # [B, N_i, d]
    ) -> torch.Tensor:
        upd_in = torch.cat([x_i, M_i], dim=-1)
        gate_u = torch.sigmoid(self.W_g(upd_in))
        cand = torch.tanh(self.W_u(upd_in))
        if self.cfg.residual == "post_ln":
            x_new = self.norm(x_i + gate_u * cand)
        else:  # pre_ln
            x_new = x_i + self.norm(gate_u * cand)
        return self.dropout(x_new)

    # ---- forward ----------------------------------------------------------

    def forward(
        self,
        squares: torch.Tensor,   # [B, S, d]
        pieces: torch.Tensor,   # [B, P, d]
        piece_mask: torch.Tensor,  # [B, P] bool
        sq_sq_rel: torch.Tensor,  # [B, S, S, R]
        sq_pc_rel: torch.Tensor,  # [B, S, P, R]
        pc_sq_rel: torch.Tensor,  # [B, P, S, R]
        pc_pc_rel: torch.Tensor,  # [B, P, P, R]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = squares.shape[0]
        device = squares.device
        S, P = self.num_squares, self.num_pieces

        sq_sq_e = self.rel_encoder(sq_sq_rel)                       # [B, S, S, d]
        sq_pc_e = self.rel_encoder(sq_pc_rel).transpose(1, 2)        # [B, P, S, d] (pc<-sq)
        pc_sq_e = self.rel_encoder(pc_sq_rel).transpose(1, 2)        # [B, S, P, d] (sq<-pc)
        pc_pc_e = self.rel_encoder(pc_pc_rel)                       # [B, P, P, d]

        sq_valid = torch.ones(B, S, S, dtype=torch.bool, device=device)
        mask_sq_pc = piece_mask.unsqueeze(1).expand(B, S, P).transpose(1, 2)  # [B, P, S]
        mask_pc_sq = piece_mask.unsqueeze(2).expand(B, P, S).transpose(1, 2)  # [B, S, P]
        mask_pc_pc = piece_mask.unsqueeze(2) & piece_mask.unsqueeze(1)
        if not self.cfg.piece_self:
            mask_pc_pc = mask_pc_pc & self.not_self

        # Pathway 0: Square -> Piece  (target pieces)
        M_pc_sq = self._gate_and_message(
            self.pathway_params[self._pathway_index[0]], pieces, squares, sq_pc_e, mask_sq_pc
        )
        # Pathway 1: Piece -> Square (target squares)
        M_sq_pc = self._gate_and_message(
            self.pathway_params[self._pathway_index[1]], squares, pieces, pc_sq_e, mask_pc_sq
        )
        # Pathway 2: Piece -> Piece
        M_pc_pc = self._gate_and_message(
            self.pathway_params[self._pathway_index[2]], pieces, pieces, pc_pc_e, mask_pc_pc
        )
        # Pathway 3: Square -> Square
        M_sq_sq = self._gate_and_message(
            self.pathway_params[self._pathway_index[3]], squares, squares, sq_sq_e, sq_valid
        )

        pieces_new = self._update(pieces, M_pc_sq + M_pc_pc)
        squares_new = self._update(squares, M_sq_pc + M_sq_sq)

        pieces_new = pieces_new * piece_mask.unsqueeze(-1).float()
        return squares_new, pieces_new


class VariantModel(nn.Module):
    """Full model wrapper around VariantSIMLayer for experiments."""

    def __init__(self, hidden_dim: int = 64, relationship_dim: int = 12,
                 num_blocks: int = 2, cfg: Optional[VariantConfig] = None) -> None:
        super().__init__()
        if cfg is None:
            cfg = VariantConfig(hidden_dim=hidden_dim, relationship_dim=relationship_dim)
        else:
            # Keep explicit constructor dims authoritative; copy to avoid
            # mutating a shared config object across calls.
            cfg = _dc_replace(cfg, hidden_dim=hidden_dim,
                              relationship_dim=relationship_dim)
        self.cfg = cfg
        S, P, d = cfg.num_squares, cfg.num_pieces, hidden_dim
        self.square_embedding = nn.Embedding(S, d)
        self.piece_type_embedding = nn.Embedding(cfg.n_piece_types + 1, d)
        self.blocks = nn.ModuleList([VariantSIMLayer(cfg) for _ in range(num_blocks)])
        self.head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.ReLU(),
            nn.Linear(d, d // 2),
            nn.ReLU(),
            nn.Linear(d // 2, 1),
        )

    def forward(
        self,
        square_indices: torch.Tensor,
        piece_indices: torch.Tensor,
        piece_mask: torch.Tensor,
        sq_sq_rel: torch.Tensor,
        sq_pc_rel: torch.Tensor,
        pc_sq_rel: torch.Tensor,
        pc_pc_rel: torch.Tensor,
    ) -> torch.Tensor:
        squares = self.square_embedding(square_indices)
        pieces = self.piece_type_embedding(piece_indices)
        pieces = pieces * piece_mask.unsqueeze(-1).float()
        for blk in self.blocks:
            squares, pieces = blk(squares, pieces, piece_mask,
                                  sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel)
        sq_pooled = squares.mean(dim=1)
        pc_sum = (pieces * piece_mask.unsqueeze(-1).float()).sum(dim=1)
        pc_count = piece_mask.unsqueeze(-1).float().sum(dim=1).clamp(min=1.0)
        pc_pooled = pc_sum / pc_count
        return self.head(torch.cat([sq_pooled, pc_pooled], dim=-1))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)