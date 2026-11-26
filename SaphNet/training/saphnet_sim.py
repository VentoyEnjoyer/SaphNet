"""
SaphNet SIM-0.1: Sapphire Interaction Mechanism

A dual-stream neural network architecture for chess position evaluation with
cross-interaction between square and piece representations.

Architecture:
- Square stream: 64 tokens representing all chessboard squares (S ∈ R^(64 × d))
- Piece stream: 32 tokens representing pieces with validity masking (P ∈ R^(32 × d))
- SIM blocks: Custom relationship-conditioned gated message passing
- Four interaction pathways: Square→Piece, Piece→Square, Piece→Piece, Square→Square
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SaphNetSIMConfig:
    """Configuration for SaphNet SIM-0.1 model."""
    num_square_tokens: int = 64
    num_piece_tokens: int = 32
    hidden_dim: int = 64
    relationship_dim: int = 12
    num_sim_blocks: int = 2
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.num_square_tokens <= 0:
            raise ValueError("num_square_tokens must be positive")
        if self.num_piece_tokens <= 0:
            raise ValueError("num_piece_tokens must be positive")
        if self.relationship_dim <= 0:
            raise ValueError("relationship_dim must be positive")
        if self.num_sim_blocks <= 0:
            raise ValueError("num_sim_blocks must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class RelationshipEncoder(nn.Module):
    """
    Encodes relationship descriptors into feature vectors.

    For SIM-0.1, this is a pass-through linear projection.
    Future versions will embed structured chess relationships.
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


class SIMLayer(nn.Module):
    """
    Single SIM (Sapphire Interaction Mechanism) layer.

    Implements four interaction pathways with relationship-conditioned gated
    message passing:
    1. Square → Piece
    2. Piece → Square
    3. Piece → Piece
    4. Square → Square

    All pathways read from pre-block representations and update synchronously.
    """

    def __init__(
        self,
        hidden_dim: int,
        relationship_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.relationship_dim = relationship_dim

        # Relationship encoder
        self.rel_encoder = RelationshipEncoder(relationship_dim, hidden_dim)

        # Gate networks: g_ij = sigmoid(w_g^T tanh(W_a x_i + W_b x_j + W_r r_ij))
        self.W_a = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_b = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_r = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_g = nn.Linear(hidden_dim, 1, bias=False)

        # Message networks: m_(i←j) = g_ij * W_m([x_j || r_ij])
        self.W_m = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)

        # Update networks: x_i' = LayerNorm(x_i + sigmoid(W_g[x_i || M_i]) * tanh(W_u[x_i || M_i]))
        self.W_g = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.W_u = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)

        # Output normalization
        self.norm = nn.LayerNorm(hidden_dim)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

    def _compute_gate(
        self,
        x_i: torch.Tensor,      # [..., N_i, hidden_dim]
        x_j: torch.Tensor,      # [..., N_j, hidden_dim]
        r_ij: torch.Tensor,     # [..., N_i, N_j, hidden_dim] encoded relationships
        mask: Optional[torch.Tensor] = None,  # [..., N_i, N_j] boolean mask
    ) -> torch.Tensor:
        """
        Compute gating values for all pairs (i, j).

        Returns:
            [..., N_i, N_j] gate values in [0, 1]
        """
        # W_a x_i: [..., N_i, hidden_dim] -> [..., N_i, 1, hidden_dim]
        # W_b x_j: [..., N_j, hidden_dim] -> [..., 1, N_j, hidden_dim]
        # W_r r_ij: [..., N_i, N_j, hidden_dim]

        Wa_xi = self.W_a(x_i).unsqueeze(-2)      # [..., N_i, 1, hidden_dim]
        Wb_xj = self.W_b(x_j).unsqueeze(-3)      # [..., 1, N_j, hidden_dim]
        Wr_rij = self.W_r(r_ij)                   # [..., N_i, N_j, hidden_dim]

        # tanh(W_a x_i + W_b x_j + W_r r_ij)
        gate_input = torch.tanh(Wa_xi + Wb_xj + Wr_rij)  # [..., N_i, N_j, hidden_dim]

        # w_g^T gate_input -> [..., N_i, N_j, 1] -> [..., N_i, N_j]
        gate_logits = self.w_g(gate_input).squeeze(-1)
        gate = torch.sigmoid(gate_logits)

        if mask is not None:
            gate = gate * mask

        return gate

    def _compute_messages(
        self,
        x_j: torch.Tensor,      # [..., N_j, hidden_dim]
        r_ij: torch.Tensor,     # [..., N_i, N_j, hidden_dim]
        gate: torch.Tensor,     # [..., N_i, N_j]
    ) -> torch.Tensor:
        """
        Compute messages from j to i.

        Returns:
            [..., N_i, hidden_dim] aggregated messages M_i
        """
        N_i = r_ij.shape[-3]
        N_j = x_j.shape[-2]

        # Expand x_j to [..., N_i, N_j, hidden_dim]
        x_j_expanded = x_j.unsqueeze(-3).expand(*r_ij.shape[:-1], self.hidden_dim)

        # Concatenate [x_j || r_ij]
        msg_input = torch.cat([x_j_expanded, r_ij], dim=-1)  # [..., N_i, N_j, 2*hidden_dim]

        # W_m([x_j || r_ij])
        messages = self.W_m(msg_input)  # [..., N_i, N_j, hidden_dim]

        # Apply gate: g_ij * W_m([x_j || r_ij])
        gated_messages = messages * gate.unsqueeze(-1)

        # Aggregate: sum over j, degree-normalized
        # degree(i) = number of valid incoming edges
        if gate.dim() == 3:  # [..., N_i, N_j]
            degree = gate.sum(dim=-1).clamp(min=1.0)  # [..., N_i]
            M_i = gated_messages.sum(dim=-2) / degree.unsqueeze(-1).sqrt()
        else:
            # Should not happen with proper masking
            M_i = gated_messages.sum(dim=-2)

        return M_i

    def _update_representation(
        self,
        x_i: torch.Tensor,      # [..., N_i, hidden_dim]
        M_i: torch.Tensor,      # [..., N_i, hidden_dim]
    ) -> torch.Tensor:
        """
        Update token representations with gated residual update.

        x_i' = LayerNorm(x_i + sigmoid(W_g[x_i || M_i]) * tanh(W_u[x_i || M_i]))
        """
        # Concatenate [x_i || M_i]
        update_input = torch.cat([x_i, M_i], dim=-1)  # [..., N_i, 2*hidden_dim]

        # Gate: sigmoid(W_g[x_i || M_i])
        update_gate = torch.sigmoid(self.W_g(update_input))

        # Candidate: tanh(W_u[x_i || M_i])
        candidate = torch.tanh(self.W_u(update_input))

        # Gated residual update
        x_i_new = x_i + update_gate * candidate

        # Normalize and apply dropout
        x_i_new = self.norm(x_i_new)
        x_i_new = self.dropout(x_i_new)

        return x_i_new

    def forward(
        self,
        squares: torch.Tensor,           # [B, 64, hidden_dim]
        pieces: torch.Tensor,            # [B, 32, hidden_dim]
        piece_mask: torch.Tensor,        # [B, 32] boolean, True = valid
        sq_sq_rel: torch.Tensor,         # [B, 64, 64, relationship_dim]
        sq_pc_rel: torch.Tensor,         # [B, 64, 32, relationship_dim]
        pc_sq_rel: torch.Tensor,         # [B, 32, 64, relationship_dim]
        pc_pc_rel: torch.Tensor,         # [B, 32, 32, relationship_dim]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through one SIM layer.

        All interactions read from pre-block representations and update synchronously.

        Args:
            squares: Square token representations [B, 64, hidden_dim]
            pieces: Piece token representations [B, 32, hidden_dim]
            piece_mask: Valid piece mask [B, 32]
            sq_sq_rel: Square→Square relationships [B, 64, 64, relationship_dim]
            sq_pc_rel: Square→Piece relationships [B, 64, 32, relationship_dim]
            pc_sq_rel: Piece→Square relationships [B, 32, 64, relationship_dim]
            pc_pc_rel: Piece→Piece relationships [B, 32, 32, relationship_dim]

        Returns:
            (updated_squares, updated_pieces) each [B, N, hidden_dim]
        """
        B = squares.shape[0]
        device = squares.device

        # Encode relationships
        sq_sq_rel_enc = self.rel_encoder(sq_sq_rel)   # [B, 64, 64, hidden_dim]
        sq_pc_rel_enc = self.rel_encoder(sq_pc_rel)   # [B, 64, 32, hidden_dim]
        pc_sq_rel_enc = self.rel_encoder(pc_sq_rel)   # [B, 32, 64, hidden_dim]
        pc_pc_rel_enc = self.rel_encoder(pc_pc_rel)   # [B, 32, 32, hidden_dim]

        # Build masks for valid interactions
        # Square→Square: all valid (64x64)
        sq_sq_mask = torch.ones(B, 64, 64, dtype=torch.bool, device=device)

        # Square→Piece: piece must be valid
        sq_pc_mask = piece_mask.unsqueeze(1).expand(B, 64, 32)  # [B, 64, 32]

        # Piece→Square: piece must be valid (source)
        pc_sq_mask = piece_mask.unsqueeze(2).expand(B, 32, 64)  # [B, 32, 64]

        # Piece→Piece: both source and target pieces must be valid
        pc_pc_mask = (
            piece_mask.unsqueeze(2) & piece_mask.unsqueeze(1)
        )  # [B, 32, 32]

        # Store pre-block representations for synchronous updates
        squares_pre = squares
        pieces_pre = pieces

        # Transpose relationship tensors to match [B, N_i, N_j, hidden_dim] convention
        # where N_i = target tokens, N_j = source tokens
        # sq_pc_rel_enc: [B, 64, 32, hidden_dim] (src=sq, tgt=pc) -> [B, 32, 64, hidden_dim] for pc as target
        sq_pc_rel_enc_t = sq_pc_rel_enc.transpose(1, 2)  # [B, 32, 64, hidden_dim]
        # pc_sq_rel_enc: [B, 32, 64, hidden_dim] (src=pc, tgt=sq) -> [B, 64, 32, hidden_dim] for sq as target
        pc_sq_rel_enc_t = pc_sq_rel_enc.transpose(1, 2)  # [B, 64, 32, hidden_dim]
        # sq_sq_rel_enc: [B, 64, 64, hidden_dim] - already correct
        # pc_pc_rel_enc: [B, 32, 32, hidden_dim] - already correct

        # Corresponding masks need transposition too
        sq_pc_mask_t = sq_pc_mask.transpose(1, 2)  # [B, 32, 64]
        pc_sq_mask_t = pc_sq_mask.transpose(1, 2)  # [B, 64, 32]

        # ===== Pathway 1: Square → Piece =====
        # Target: pieces (32), Source: squares (64)
        # r_ij: [B, 32, 64, hidden_dim], mask: [B, 32, 64]
        gate_sq_pc = self._compute_gate(pieces_pre, squares_pre, sq_pc_rel_enc_t, sq_pc_mask_t)
        M_pc_from_sq = self._compute_messages(squares_pre, sq_pc_rel_enc_t, gate_sq_pc)

        # ===== Pathway 2: Piece → Square =====
        # Target: squares (64), Source: pieces (32)
        # r_ij: [B, 64, 32, hidden_dim], mask: [B, 64, 32]
        gate_pc_sq = self._compute_gate(squares_pre, pieces_pre, pc_sq_rel_enc_t, pc_sq_mask_t)
        M_sq_from_pc = self._compute_messages(pieces_pre, pc_sq_rel_enc_t, gate_pc_sq)

        # ===== Pathway 3: Piece → Piece =====
        # For each piece, aggregate messages from other valid pieces
        gate_pc_pc = self._compute_gate(pieces_pre, pieces_pre, pc_pc_rel_enc, pc_pc_mask)
        M_pc_from_pc = self._compute_messages(pieces_pre, pc_pc_rel_enc, gate_pc_pc)

        # ===== Pathway 4: Square → Square =====
        # For each square, aggregate messages from all squares
        gate_sq_sq = self._compute_gate(squares_pre, squares_pre, sq_sq_rel_enc, sq_sq_mask)
        M_sq_from_sq = self._compute_messages(squares_pre, sq_sq_rel_enc, gate_sq_sq)

        # Combine messages for each stream
        M_pieces = M_pc_from_sq + M_pc_from_pc
        M_squares = M_sq_from_pc + M_sq_from_sq

        # Synchronous updates
        pieces_updated = self._update_representation(pieces_pre, M_pieces)
        squares_updated = self._update_representation(squares_pre, M_squares)

        # Apply piece mask to zero out invalid piece representations
        pieces_updated = pieces_updated * piece_mask.unsqueeze(-1).float()

        return squares_updated, pieces_updated


class SaphNetSIM(nn.Module):
    """
    SaphNet SIM-0.1: Dual-stream neural network with Sapphire Interaction Mechanism.

    Architecture:
    - Square stream: 64 learned square embeddings
    - Piece stream: 32 piece embeddings with validity masking
    - Multiple SIM blocks for cross-interaction
    - Masked pooling + evaluation head for scalar output
    """

    def __init__(self, config: Optional[SaphNetSIMConfig] = None) -> None:
        super().__init__()
        self.config = config or SaphNetSIMConfig()

        # Token embeddings
        self.square_embedding = nn.Embedding(
            self.config.num_square_tokens, self.config.hidden_dim
        )
        # Piece type embeddings (12 piece types + 1 padding)
        self.piece_type_embedding = nn.Embedding(13, self.config.hidden_dim)

        # SIM blocks
        self.sim_blocks = nn.ModuleList([
            SIMLayer(
                hidden_dim=self.config.hidden_dim,
                relationship_dim=self.config.relationship_dim,
                dropout=self.config.dropout,
            )
            for _ in range(self.config.num_sim_blocks)
        ])

        # Output head
        # Combine: pooled squares (64) + pooled pieces (32, masked) -> 2*hidden_dim
        self.eval_head = nn.Sequential(
            nn.Linear(self.config.hidden_dim * 2, self.config.hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.hidden_dim // 2, 1),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize model weights."""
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
        square_indices: torch.Tensor,      # [B, 64] square indices (0-63)
        piece_indices: torch.Tensor,       # [B, 32] piece type indices (0-12)
        piece_mask: torch.Tensor,          # [B, 32] boolean, True = valid piece
        sq_sq_rel: torch.Tensor,           # [B, 64, 64, relationship_dim]
        sq_pc_rel: torch.Tensor,           # [B, 64, 32, relationship_dim]
        pc_sq_rel: torch.Tensor,           # [B, 32, 64, relationship_dim]
        pc_pc_rel: torch.Tensor,           # [B, 32, 32, relationship_dim]
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            square_indices: Square token indices [B, 64], typically 0-63
            piece_indices: Piece type indices [B, 32], 0-12 (12=padding)
            piece_mask: Valid piece mask [B, 32]
            sq_sq_rel: Square→Square relationship features [B, 64, 64, rel_dim]
            sq_pc_rel: Square→Piece relationship features [B, 64, 32, rel_dim]
            pc_sq_rel: Piece→Square relationship features [B, 32, 64, rel_dim]
            pc_pc_rel: Piece→Piece relationship features [B, 32, 32, rel_dim]

        Returns:
            Scalar evaluation [B, 1]
        """
        B = square_indices.shape[0]
        device = square_indices.device

        # Initialize square representations: learned embeddings per square
        squares = self.square_embedding(square_indices)  # [B, 64, hidden_dim]

        # Initialize piece representations: piece type embeddings only
        # (no slot positional embeddings to preserve permutation invariance)
        pieces = self.piece_type_embedding(piece_indices)  # [B, 32, hidden_dim]

        # Apply piece mask
        pieces = pieces * piece_mask.unsqueeze(-1).float()

        # Pass through SIM blocks
        for sim_block in self.sim_blocks:
            squares, pieces = sim_block(
                squares, pieces, piece_mask,
                sq_sq_rel, sq_pc_rel, pc_sq_rel, pc_pc_rel
            )

        # Pool square representations: mean over 64 squares
        sq_pooled = squares.mean(dim=1)  # [B, hidden_dim]

        # Pool piece representations: masked mean over valid pieces
        piece_mask_float = piece_mask.unsqueeze(-1).float()
        piece_sum = (pieces * piece_mask_float).sum(dim=1)  # [B, hidden_dim]
        piece_count = piece_mask_float.sum(dim=1).clamp(min=1.0)  # [B, 1]
        pc_pooled = piece_sum / piece_count  # [B, hidden_dim]

        # Combine and evaluate
        combined = torch.cat([sq_pooled, pc_pooled], dim=-1)  # [B, 2*hidden_dim]
        evaluation = self.eval_head(combined)  # [B, 1]

        return evaluation

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    config: Optional[SaphNetSIMConfig] = None,
    device: Optional[torch.device] = None,
) -> SaphNetSIM:
    """
    Factory function to create and initialize SaphNetSIM model.

    Args:
        config: Model configuration, uses defaults if None
        device: Target device, auto-detects CUDA if available

    Returns:
        Initialized SaphNetSIM model on target device
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SaphNetSIM(config).to(device)
    return model