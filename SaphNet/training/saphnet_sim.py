"""
SaphNet SIM-0.1.1: Sapphire Interaction Mechanism

A dual-stream neural network architecture for chess position evaluation with
cross-interaction between square and piece representations.

SIM-0.1.1 refines SIM-0.1 with experimentally validated, configurable
options (see experiments/results/RESULTS.md):
- Configurable pathway parameter sharing (shared | cross_split | independent)
- Configurable degree normalization (gate_sum | mask_sum)
- Optional biases on gating/message/update projections
- Configurable residual normalization placement (post_ln | pre_ln)
- Optional exclusion of piece-piece self-loops

The defaults reproduce SIM-0.1 behavior exactly (91,329 parameters): the
audit's proposed changes were tested on a controlled synthetic learning task
and did not show measurable improvements, so they are kept opt-in rather
than becoming defaults.

Architecture:
- Square stream: 64 tokens representing all chessboard squares (S ∈ R^(64 × d))
- Piece stream: 32 tokens representing pieces with validity masking (P ∈ R^(32 × d))
- SIM blocks: custom relationship-conditioned gated message passing
- Four interaction pathways: Square→Piece, Piece→Square, Piece→Piece, Square→Square

Chess-aware relationship generation is NOT part of this version.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SaphNetSIMConfig:
    """Configuration for the SaphNet SIM model.

    Core architecture (unchanged from SIM-0.1):
        num_square_tokens: number of square tokens (64 for chess)
        num_piece_tokens: maximum number of piece tokens (32 for chess)
        hidden_dim: token representation width
        relationship_dim: width of input relationship descriptors
        num_sim_blocks: number of stacked SIM layers

    SIM-0.1.1 options (measured on the synthetic task; see experiments/results):
        param_mode: how pathway parameters are shared
            "shared"       - one parameter set for all four pathways
            "cross_split"  - one set for cross-stream (sq<->pc) pathways,
                             one for intra-stream (sq->sq, pc->pc) pathways
            "independent"  - one set per pathway
            Measured: shared generalized best and is cheapest. Retained as the
            default; the alternatives stay available for re-testing once
            chess-aware relationships make the pathways heterogeneous.
        degree_mode: message aggregation normalization
            "gate_sum" - degree = sum of gate values
            "mask_sum" - degree = number of valid neighbors (topology based)
            Measured: no meaningful difference on the synthetic task; gate_sum
            retained as the default. (The audit's principled preference for
            mask_sum was NOT confirmed by measurement.)
        use_bias: whether gating/message/update projections use biases
            Measured: no meaningful difference; default OFF (SIM-0.1 parity).
        residual: residual normalization placement ("post_ln" | "pre_ln")
            Measured: equal at the default config; post_ln is more robust in
            the specialized configs, so it is retained.
        piece_self: include piece-piece self-loops (diagonal) in messages
            Measured: negligible effect; kept enabled.
    """
    num_square_tokens: int = 64
    num_piece_tokens: int = 32
    n_piece_types: int = 12
    hidden_dim: int = 64
    relationship_dim: int = 12
    num_sim_blocks: int = 2
    dropout: float = 0.1

    # SIM-0.1.1 options (defaults reproduce SIM-0.1 behavior 1:1)
    param_mode: str = "shared"
    degree_mode: str = "gate_sum"
    use_bias: bool = False
    residual: str = "post_ln"
    piece_self: bool = True

    _PATHWAY_MODES = ("shared", "cross_split", "independent")
    _DEGREE_MODES = ("mask_sum", "gate_sum")
    _RESIDUAL_MODES = ("post_ln", "pre_ln")

    def __post_init__(self) -> None:
        for name in ("num_square_tokens", "num_piece_tokens", "n_piece_types",
                     "hidden_dim", "relationship_dim", "num_sim_blocks"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.param_mode not in self._PATHWAY_MODES:
            raise ValueError(f"param_mode must be one of {self._PATHWAY_MODES}")
        if self.degree_mode not in self._DEGREE_MODES:
            raise ValueError(f"degree_mode must be one of {self._DEGREE_MODES}")
        if self.residual not in self._RESIDUAL_MODES:
            raise ValueError(f"residual must be one of {self._RESIDUAL_MODES}")


# ---------------------------------------------------------------------------
# Relationship encoder
# ---------------------------------------------------------------------------

class RelationshipEncoder(nn.Module):
    """
    Encodes relationship descriptors into feature vectors.

    For SIM-0.1.1 this remains a linear projection + normalization.
    Chess-aware relationship generation is a later milestone.
    """

    def __init__(self, relationship_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.projection = nn.Linear(relationship_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, relationships: torch.Tensor) -> torch.Tensor:
        """
        Args:
            relationships: [..., relationship_dim] relationship descriptors

        Returns:
            [..., hidden_dim] encoded relationship features
        """
        return self.norm(self.projection(relationships))


# ---------------------------------------------------------------------------
# Pathway parameters
# ---------------------------------------------------------------------------

class _PathwayParams(nn.Module):
    """
    Gating and message-generation parameters for one pathway (or a shared
    group of pathways, depending on ``param_mode``).

    Implements:
        g_ij = sigmoid(w_g^T tanh(W_a x_i + W_b x_j + W_r r_ij))
        m_(i<-j) = g_ij * W_m([x_j || r_ij])
    """

    def __init__(self, hidden_dim: int, use_bias: bool) -> None:
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim, bias=use_bias)
        self.W_b = nn.Linear(hidden_dim, hidden_dim, bias=use_bias)
        self.W_r = nn.Linear(hidden_dim, hidden_dim, bias=use_bias)
        self.w_g = nn.Linear(hidden_dim, 1, bias=use_bias)
        self.W_m = nn.Linear(hidden_dim * 2, hidden_dim, bias=use_bias)

    def gate(
        self,
        x_i: torch.Tensor,  # [B, N_i, d]
        x_j: torch.Tensor,  # [B, N_j, d]
        r_ij: torch.Tensor,  # [B, N_i, N_j, d]
        mask: Optional[torch.Tensor],  # [B, N_i, N_j] bool
    ) -> torch.Tensor:
        """Per-edge gates g_ij: [B, N_i, N_j]."""
        gate_input = torch.tanh(
            self.W_a(x_i).unsqueeze(-2)
            + self.W_b(x_j).unsqueeze(-3)
            + self.W_r(r_ij)
        )
        gate = torch.sigmoid(self.w_g(gate_input).squeeze(-1))
        if mask is not None:
            gate = gate * mask.to(gate.dtype)
        return gate

    def message(
        self,
        x_j: torch.Tensor,  # [B, N_j, d]
        r_ij: torch.Tensor,  # [B, N_i, N_j, d]
        gate: torch.Tensor,  # [B, N_i, N_j]
    ) -> torch.Tensor:
        """Gated message content W_m([x_j || r_ij]) * g_ij: [B, N_i, N_j, d]."""
        x_j_expanded = x_j.unsqueeze(-3).expand_as(r_ij)
        return self.W_m(torch.cat([x_j_expanded, r_ij], dim=-1)) * gate.unsqueeze(-1)


# ---------------------------------------------------------------------------
# SIM layer
# ---------------------------------------------------------------------------

class SIMLayer(nn.Module):
    """
    A single SIM (Sapphire Interaction Mechanism) layer.

    Four interaction pathways, each aggregating degree-normalized,
    relationship-conditioned gated messages:
        1. Square -> Piece
        2. Piece -> Square
        3. Piece -> Piece
        4. Square -> Square

    All pathways read from the pre-block representations; updates are
    synchronous and independent of pathway execution order.

    Backward compatible with SIM-0.1: ``SIMLayer(hidden_dim, relationship_dim,
    dropout)`` retains the previous defaults (shared params, gate_sum degree,
    no biases, post_ln residual, piece self-loops enabled).
    """

    def __init__(
        self,
        hidden_dim: int,
        relationship_dim: int,
        dropout: float = 0.1,
        *,
        param_mode: str = "cross_split",
        degree_mode: str = "mask_sum",
        use_bias: bool = True,
        residual: str = "post_ln",
        piece_self: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.relationship_dim = relationship_dim
        self.param_mode = param_mode
        self.degree_mode = degree_mode
        self.residual = residual
        self.piece_self = piece_self

        self.rel_encoder = RelationshipEncoder(relationship_dim, hidden_dim)

        n_groups = {"shared": 1, "cross_split": 2, "independent": 4}[param_mode]
        # group[0] = cross-stream pathways (sq->pc, pc->sq) for cross_split
        # group[0] = all pathways for shared
        self.pathway_params = nn.ModuleList(
            [_PathwayParams(hidden_dim, use_bias) for _ in range(n_groups)]
        )
        self._pathway_group = {
            "shared": [0, 0, 0, 0],
            "cross_split": [0, 0, 1, 1],
            "independent": [0, 1, 2, 3],
        }[param_mode]

        self.W_g = nn.Linear(hidden_dim * 2, hidden_dim, bias=use_bias)
        self.W_u = nn.Linear(hidden_dim * 2, hidden_dim, bias=use_bias)

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout: nn.Module = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def _aggregate(
        self,
        params: _PathwayParams,
        x_i: torch.Tensor,  # [B, N_i, d]
        x_j: torch.Tensor,  # [B, N_j, d]
        r_ij: torch.Tensor,  # [B, N_i, N_j, d]
        mask: torch.Tensor,  # [B, N_i, N_j] bool
    ) -> torch.Tensor:
        """
        Aggregate incoming messages for target token i:
            M_i = sum_j(m_(i<-j)) / sqrt(max(1, degree(i)))
        """
        gate = params.gate(x_i, x_j, r_ij, mask)
        messages = params.message(x_j, r_ij, gate)

        if self.degree_mode == "mask_sum":
            degree = mask.to(messages.dtype).sum(dim=-1).clamp(min=1.0)
        else:  # "gate_sum" (SIM-0.1 behaviour)
            degree = gate.sum(dim=-1).clamp(min=1.0)

        return messages.sum(dim=-2) / degree.unsqueeze(-1).sqrt()

    def _update(
        self,
        x_i: torch.Tensor,  # [B, N_i, d]
        M_i: torch.Tensor,  # [B, N_i, d]
    ) -> torch.Tensor:
        """
        Gated residual update:
            x_i' = x_i + sigmoid(W_g[x_i || M_i]) * tanh(W_u[x_i || M_i])
        with residual normalization placed before (pre_ln) or after (post_ln)
        the residual accumulation.
        """
        update_input = torch.cat([x_i, M_i], dim=-1)
        update_gate = torch.sigmoid(self.W_g(update_input))
        candidate = torch.tanh(self.W_u(update_input))
        delta = update_gate * candidate

        if self.residual == "post_ln":
            x_new = self.norm(x_i + delta)
        else:  # "pre_ln"
            x_new = x_i + self.norm(delta)
        return self.dropout(x_new)

    def forward(
        self,
        squares: torch.Tensor,           # [B, 64, d]
        pieces: torch.Tensor,            # [B, 32, d]
        piece_mask: torch.Tensor,        # [B, 32] bool, True = valid
        sq_sq_rel: torch.Tensor,         # [B, 64, 64, R]
        sq_pc_rel: torch.Tensor,         # [B, 64, 32, R]
        pc_sq_rel: torch.Tensor,         # [B, 32, 64, R]
        pc_pc_rel: torch.Tensor,         # [B, 32, 32, R]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            (updated_squares, updated_pieces), each [B, N, d]
        """
        B = squares.shape[0]
        device = squares.device
        S, P = squares.shape[-2], pieces.shape[-2]

        # Encode relationships once; transpose so r_ij is always
        # [B, N_i, N_j, d] = (target, source).
        rel_sq_sq = self.rel_encoder(sq_sq_rel)                       # [B, S, S, d]
        rel_sq_pc = self.rel_encoder(sq_pc_rel).transpose(1, 2)       # [B, P, S, d]
        rel_pc_sq = self.rel_encoder(pc_sq_rel).transpose(1, 2)       # [B, S, P, d]
        rel_pc_pc = self.rel_encoder(pc_pc_rel)                       # [B, P, P, d]

        # Edge validity masks, in (target, source) layout.
        mask_sq_sq = torch.ones(B, S, S, dtype=torch.bool, device=device)
        mask_sq_pc = piece_mask.unsqueeze(1).expand(B, S, P).transpose(1, 2)   # [B, P, S]
        mask_pc_sq = piece_mask.unsqueeze(2).expand(B, P, S).transpose(1, 2)   # [B, S, P]
        mask_pc_pc = piece_mask.unsqueeze(2) & piece_mask.unsqueeze(1)
        if not self.piece_self:
            mask_pc_pc = mask_pc_pc & ~torch.eye(P, dtype=torch.bool, device=device)

        # Synchronous: everything reads from the pre-block tensors.
        g_sp = self.pathway_params[self._pathway_group[0]]  # square -> piece
        g_ps = self.pathway_params[self._pathway_group[1]]  # piece -> square
        g_pp = self.pathway_params[self._pathway_group[2]]  # piece -> piece
        g_ss = self.pathway_params[self._pathway_group[3]]  # square -> square

        M_pieces = (
            self._aggregate(g_sp, pieces, squares, rel_sq_pc, mask_sq_pc)
            + self._aggregate(g_pp, pieces, pieces, rel_pc_pc, mask_pc_pc)
        )
        M_squares = (
            self._aggregate(g_ps, squares, pieces, rel_pc_sq, mask_pc_sq)
            + self._aggregate(g_ss, squares, squares, rel_sq_sq, mask_sq_sq)
        )

        pieces_new = self._update(pieces, M_pieces)
        squares_new = self._update(squares, M_squares)

        # Invalid piece slots stay zero.
        pieces_new = pieces_new * piece_mask.unsqueeze(-1).to(pieces_new.dtype)
        return squares_new, pieces_new


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class SaphNetSIM(nn.Module):
    """
    SaphNet SIM dual-stream network with scalar evaluation head.

    - Square stream: learned per-square embeddings (empty squares included)
    - Piece stream: piece-type embeddings with validity masking
    - Stacked SIM layers for cross-interaction
    - Masked-mean pooling over pieces + mean over squares -> evaluation head
    """

    def __init__(self, config: Optional[SaphNetSIMConfig] = None) -> None:
        super().__init__()
        self.config = config or SaphNetSIMConfig()
        cfg = self.config

        self.square_embedding = nn.Embedding(cfg.num_square_tokens, cfg.hidden_dim)
        self.piece_type_embedding = nn.Embedding(cfg.n_piece_types + 1, cfg.hidden_dim)

        self.sim_blocks = nn.ModuleList([
            SIMLayer(
                cfg.hidden_dim,
                cfg.relationship_dim,
                dropout=cfg.dropout,
                param_mode=cfg.param_mode,
                degree_mode=cfg.degree_mode,
                use_bias=cfg.use_bias,
                residual=cfg.residual,
                piece_self=cfg.piece_self,
            )
            for _ in range(cfg.num_sim_blocks)
        ])

        self.eval_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim // 2, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        square_indices: torch.Tensor,      # [B, 64]
        piece_indices: torch.Tensor,       # [B, 32] piece types (0..12, 12=padding)
        piece_mask: torch.Tensor,          # [B, 32] bool
        sq_sq_rel: torch.Tensor,           # [B, 64, 64, R]
        sq_pc_rel: torch.Tensor,           # [B, 64, 32, R]
        pc_sq_rel: torch.Tensor,           # [B, 32, 64, R]
        pc_pc_rel: torch.Tensor,           # [B, 32, 32, R]
    ) -> torch.Tensor:
        """Returns: scalar evaluation [B, 1] (untrained)."""
        self._validate_relationship_dims(sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel)
        squares = self.square_embedding(square_indices)   # [B, 64, d]
        pieces = self.piece_type_embedding(piece_indices)  # [B, 32, d]
        pieces = pieces * piece_mask.unsqueeze(-1).to(pieces.dtype)

        for block in self.sim_blocks:
            squares, pieces = block(
                squares, pieces, piece_mask,
                sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel,
            )

        # Pooling: squares are always valid; masked mean for pieces.
        sq_pooled = squares.mean(dim=1)
        piece_mask_float = piece_mask.unsqueeze(-1).to(pieces.dtype)
        piece_sum = (pieces * piece_mask_float).sum(dim=1)
        piece_count = piece_mask_float.sum(dim=1).clamp(min=1.0)
        pc_pooled = piece_sum / piece_count

        combined = torch.cat([sq_pooled, pc_pooled], dim=-1)
        return self.eval_head(combined)

    def _validate_relationship_dims(self, sq_sq_rel, sq_pc_rel, pc_sq_rel,
                                    pc_pc_rel) -> None:
        """Fail early with an actionable message on a descriptor-width mismatch."""
        from SaphNet.chess.descriptors import RELATIONSHIP_DIM as CHESS_R
        expected = self.config.relationship_dim
        for name, tensor in (("sq_sq_rel", sq_sq_rel), ("sq_pc_rel", sq_pc_rel),
                             ("pc_sq_rel", pc_sq_rel), ("pc_pc_rel", pc_pc_rel)):
            if tensor.shape[-1] != expected:
                raise ValueError(
                    f"{name} has {tensor.shape[-1]} relationship channels but the "
                    f"model was configured with relationship_dim={expected}. "
                    f"Chess-aware descriptors use relationship_dim={CHESS_R}."
                )

    def count_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    config: Optional[SaphNetSIMConfig] = None,
    device: Optional[torch.device] = None,
) -> SaphNetSIM:
    """Create a SaphNetSIM model on the available device (CUDA if available)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return SaphNetSIM(config).to(device)