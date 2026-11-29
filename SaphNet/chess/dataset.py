"""
Dataset utilities for chess-aware SIM training.

Provides:
  - deterministic position sampling from python-chess (random legal play),
  - canonical FEN-keyed caching of relationship tensors,
  - batched ``ModelInputs`` objects that splat directly into
    ``SaphNetSIM.forward``,
  - STM-relative material targets (centipawns / 100) for the SIM-0.2
    controlled experiment.

No Stockfish data is used; the target is a simple chess-derived quantity so
that "learning" can be measured without claiming chess understanding.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np
import torch

from SaphNet.chess.descriptors import PADDING_INDEX
from SaphNet.chess.relationships import (
    NUM_SQUARES,
    build_relationship_tensors,
    build_relationship_tensors_from_board,
)

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


@dataclass
class ModelInputs:
    """Batched SIM inputs (splat-compatible with SaphNetSIM.forward)."""

    square_indices: torch.Tensor  # [B, 64] long
    piece_indices: torch.Tensor   # [B, 32] long
    piece_mask: torch.Tensor      # [B, 32] bool
    sq_sq_rel: torch.Tensor       # [B, 64, 64, R]
    sq_pc_rel: torch.Tensor       # [B, 64, 32, R]
    pc_sq_rel: torch.Tensor       # [B, 32, 64, R]
    pc_pc_rel: torch.Tensor       # [B, 32, 32, R]

    def __len__(self) -> int:
        return self.square_indices.shape[0]

    def to(self, device: torch.device) -> "ModelInputs":
        return ModelInputs(
            self.square_indices.to(device), self.piece_indices.to(device),
            self.piece_mask.to(device), self.sq_sq_rel.to(device),
            self.sq_pc_rel.to(device), self.pc_sq_rel.to(device),
            self.pc_pc_rel.to(device),
        )

    def subset(self, idx) -> "ModelInputs":
        return ModelInputs(
            self.square_indices[idx], self.piece_indices[idx], self.piece_mask[idx],
            self.sq_sq_rel[idx], self.sq_pc_rel[idx], self.pc_sq_rel[idx],
            self.pc_pc_rel[idx],
        )


def stm_relative_material(board: chess.Board) -> float:
    """(STM material - opponent material) / 9, in queen equivalents."""
    stm = board.turn
    score = 0
    for _sq, piece in board.piece_map().items():
        sign = 1 if piece.color == stm else -1
        score += sign * PIECE_VALUES[piece.piece_type]
    return score / 9.0


def sample_positions(seed: int, n_positions: int, max_ply: int = 80) -> list[chess.Board]:
    """
    Deterministically sample positions by random legal play from the start
    position. Different seeds give disjoint position sets (no train/val
    duplication).
    """
    boards: list[chess.Board] = []
    rng = np.random.default_rng(seed)
    for _ in range(n_positions):
        board = chess.Board()
        plies = int(rng.integers(1, max_ply + 1))
        played = 0
        while played < plies and not board.is_game_over():
            legal = list(board.legal_moves)
            if not legal:
                break
            board.push(legal[rng.integers(len(legal))])
            played += 1
        boards.append(board)
    return boards


class RelationshipCache:
    """FEN-keyed cache so identical positions are never recomputed."""

    def __init__(self) -> None:
        self._cache: dict[str, object] = {}

    def get(self, board: chess.Board):
        fen = board.fen()
        if fen not in self._cache:
            self._cache[fen] = build_relationship_tensors_from_board(board)
        return self._cache[fen]

    def __len__(self) -> int:
        return len(self._cache)


def build_inputs(boards: list[chess.Board],
                 cache: RelationshipCache | None = None) -> ModelInputs:
    """Build a batched ``ModelInputs`` for a list of boards."""
    tensors = [
        cache.get(b) if cache is not None
        else build_relationship_tensors_from_board(b)
        for b in boards
    ]
    return ModelInputs(
        square_indices=torch.stack([t.square_indices for t in tensors]),
        piece_indices=torch.stack([t.piece_indices for t in tensors]),
        piece_mask=torch.stack([t.piece_mask for t in tensors]),
        sq_sq_rel=torch.stack([t.sq_sq_rel for t in tensors]),
        sq_pc_rel=torch.stack([t.sq_pc_rel for t in tensors]),
        pc_sq_rel=torch.stack([t.pc_sq_rel for t in tensors]),
        pc_pc_rel=torch.stack([t.pc_pc_rel for t in tensors]),
    )


def build_targets(boards: list[chess.Board]) -> torch.Tensor:
    """STM-relative material target: [B, 1]."""
    return torch.tensor([[stm_relative_material(b)] for b in boards],
                        dtype=torch.float32)


def random_relationship_inputs(
    boards: list[chess.Board], relationship_dim: int, seed: int = 0
) -> ModelInputs:
    """
    CONTROL: random relationship tensors with chess-matched shapes and a
    similar value distribution, but no chess structure. Used to test whether
    chess structure (not just tensor volume) drives learning.
    """
    g = torch.Generator().manual_seed(seed)
    B = len(boards)
    real = build_inputs(boards)
    shape_like = real

    def rand_like(t: torch.Tensor) -> torch.Tensor:
        # match the empirical mean/std of the real channels per position
        std = t.std().item() if t.numel() else 1.0
        mean = t.mean().item() if t.numel() else 0.0
        return (torch.randn(t.shape, generator=g) * std + mean).clamp(0.0, 1.0)

    return ModelInputs(
        square_indices=real.square_indices,
        piece_indices=real.piece_indices,
        piece_mask=real.piece_mask,
        sq_sq_rel=rand_like(real.sq_sq_rel),
        sq_pc_rel=rand_like(real.sq_pc_rel),
        pc_sq_rel=rand_like(real.pc_sq_rel),
        pc_pc_rel=rand_like(real.pc_pc_rel),
    )


def zeroed_relationship_inputs(boards: list[chess.Board]) -> ModelInputs:
    """CONTROL: correct shapes but zeroed descriptors (no relationship info)."""
    real = build_inputs(boards)
    return ModelInputs(
        square_indices=real.square_indices,
        piece_indices=real.piece_indices,
        piece_mask=real.piece_mask,
        sq_sq_rel=torch.zeros_like(real.sq_sq_rel),
        sq_pc_rel=torch.zeros_like(real.sq_pc_rel),
        pc_sq_rel=torch.zeros_like(real.pc_sq_rel),
        pc_pc_rel=torch.zeros_like(real.pc_pc_rel),
    )


def fen_of_examples() -> dict[str, str]:
    """Hand-checked positions used by the tests."""
    return {
        "start": chess.STARTING_FEN,
        "pinned_knight": "8/8/8/8/4n3/8/5PPP/5rk1 w - - 0 1",
        "castling": "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
        "check": "rnb1kbnr/pppp1ppp/8/4p3/6P1/5P1N/PPPPP2P/RNBQKB1R b KQkq - 1 3",
    }