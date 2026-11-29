"""
Build SIM-compatible relationship tensors from real chess positions.

Output contract (identical to the synthetic dataset used by SIM-0.1/0.1.1):

    square_indices : [64]        long    - always 0..63 (identity layout)
    piece_indices  : [32]        long    - STM-relative piece types, 12 = padding
    piece_mask     : [32]        bool    - True where the slot holds a piece
    sq_sq_rel      : [64, 64, R] float   - square -> square
    sq_pc_rel      : [64, 32, R] float   - square -> piece
    pc_sq_rel      : [32, 64, R] float   - piece -> square
    pc_pc_rel      : [32, 32, R] float   - piece -> piece

R = 32 channels, layout documented in ``SaphNet/chess/descriptors.py``.
All descriptors are STM-relative (colour class 0 = side to move).
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np
import torch

from SaphNet.chess.descriptors import (
    ADJACENT,
    BACKWARD_PAWN,
    CHEBYSHEV_DIST,
    CONNECTED_PAWN,
    CONTESTED,
    DEFENDED,
    DOUBLED_PAWN,
    ISOLATED_PAWN,
    KNIGHT_ATTACK,
    KNIGHT_REL,
    N_DEFENDERS_TGT,
    N_OPP_ATTACKERS_TGT,
    N_STM_ATTACKERS_SUBJ,
    N_STM_ATTACKERS_TGT,
    OPEN_DIAG_TO_STM_KING,
    OPEN_FILE_TO_STM_KING,
    OPP_BACKWARD_PAWN,
    OPP_CONNECTED_PAWN,
    OPP_DOUBLED_PAWN,
    OPP_ISOLATED_PAWN,
    OPP_PASSED_PAWN,
    PAWN_ATTACK,
    PASSED_PAWN,
    PADDING_INDEX,
    RELATIONSHIP_DIM,
    SLIDER_ATTACK,
    SAME_COLOR_CLASS,
    SAME_DIAG,
    SAME_FILE,
    SAME_RANK,
    STM_CASTLE_KSIDE,
    STM_CASTLE_QSIDE,
    SUBJ_ATTACKS_TGT,
    TGT_ATTACKS_SUBJ,
    TGT_CENTRAL,
    TGT_IN_OPP_KINGZONE,
    TGT_IN_STM_KINGZONE,
    TGT_OCC_OPP,
    TGT_OCC_STM,
    color_class_of,
)
from SaphNet.chess.features import PositionFeatures, compute_position_features

NUM_SQUARES = 64
NUM_PIECE_SLOTS = 32

# --- precomputed square geometry (module level: built once) ----------------
_FILES = np.array([s % 8 for s in range(NUM_SQUARES)], dtype=np.int8)
_RANKS = np.array([s // 8 for s in range(NUM_SQUARES)], dtype=np.int8)
_DF = np.abs(_FILES[:, None] - _FILES[None, :])   # [64, 64] file distance
_DR = np.abs(_RANKS[:, None] - _RANKS[None, :])   # [64, 64] rank distance
_CHEB = np.maximum(_DF, _DR)
_SAME_RANK = _DR == 0
_SAME_FILE = _DF == 0
_SAME_DIAG = (_DF == _DR) & (_DF > 0)
_ADJACENT = _CHEB == 1
_KNIGHT_REL = (((_DF == 1) & (_DR == 2)) | ((_DF == 2) & (_DR == 1)))
_CENTRAL = np.array(
    [2 <= chess.square_file(s) <= 5 and 2 <= chess.square_rank(s) <= 5 for s in range(64)]
)
_DIAGS_AROUND = ((_DF == _DR) & (_DF > 0))
_RAYS = ((_DF == 0) | (_DR == 0) | _DIAGS_AROUND)


@dataclass
class RelationshipTensors:
    """SIM input tensors for one position (CPU tensors, unbatched)."""

    square_indices: torch.Tensor  # [64] long
    piece_indices: torch.Tensor   # [32] long
    piece_mask: torch.Tensor      # [32] bool
    sq_sq_rel: torch.Tensor       # [64, 64, R]
    sq_pc_rel: torch.Tensor       # [64, 32, R]
    pc_sq_rel: torch.Tensor       # [32, 64, R]
    pc_pc_rel: torch.Tensor       # [32, 32, R]


def _geometry_block(subj_sq: np.ndarray, tgt_sq: np.ndarray) -> dict[int, np.ndarray]:
    """
    Geometry channels shared by every relationship type.

    Args:
        subj_sq: [N] array of subject square indices
        tgt_sq:  [M] array of target square indices
    Returns:
        same_rank [N,M], same_file, same_diag, adjacent, knight_rel, cheb
    """
    df = np.abs(_FILES[subj_sq][:, None] - _FILES[tgt_sq][None, :])
    dr = np.abs(_RANKS[subj_sq][:, None] - _RANKS[tgt_sq][None, :])
    cheb = np.maximum(df, dr)
    return {
        9: (dr == 0),
        10: (df == 0),
        11: (df == dr) & (df > 0),
        12: cheb == 1,
        13: ((df == 1) & (dr == 2)) | ((df == 2) & (dr == 1)),
        14: cheb / 7.0,
    }


def build_relationship_tensors(fen: str) -> RelationshipTensors:
    """
    Build all SIM relationship tensors for a position given by FEN.

    Deterministic: the same FEN always produces identical tensors.
    """
    board = chess.Board(fen)
    features = compute_position_features(board)
    return _build_from_features(features)


def build_relationship_tensors_from_board(
    board: chess.Board,
) -> RelationshipTensors:
    """Build relationship tensors directly from a python-chess Board."""
    return _build_from_features(compute_position_features(board))


def _build_from_features(f: PositionFeatures) -> RelationshipTensors:
    # ---- slot metadata ----------------------------------------------------
    slot_squares = f.piece_slot_squares          # [32], -1 for padding
    has_slot = slot_squares >= 0                 # [32]
    slot_piece = f.piece_slots                  # [32] 0..11 / 12
    valid_sq = slot_squares[has_slot]           # [n]
    n_valid = valid_sq.shape[0]

    square_indices = torch.arange(NUM_SQUARES, dtype=torch.long)
    piece_indices = torch.from_numpy(slot_piece.astype(np.int64))
    piece_mask = torch.from_numpy(f.piece_mask.astype(bool))

    # Per-square ownership / piece / attacker counts
    owner = f.square_owner                       # [64] 0 none, 1 STM, 2 OPP
    piece_idx = f.square_piece_idx               # [64]
    is_stm_piece = owner == 1
    is_opp_piece = owner == 2

    n_stm_att = f.n_stm_attackers.astype(np.float32) / 8.0
    n_opp_att = f.n_opp_attackers.astype(np.float32) / 8.0
    n_def = f.n_defenders.astype(np.float32) / 8.0

    castling_ks = float(f.castling_kingside)
    castling_qs = float(f.castling_queenside)

    # colour class per square ([-1, 0, 1]) -> same-colour-class occupancy mask
    cc = f.square_color_class
    same_class = (cc[:, None] == cc[None, :]) & (cc[:, None] >= 0)

    # ---- sq_sq_rel: subject = every square (64), target = every square (64)
    sq_sq = np.zeros((NUM_SQUARES, NUM_SQUARES, RELATIONSHIP_DIM), dtype=np.float32)
    geo = _geometry_block(np.arange(NUM_SQUARES), np.arange(NUM_SQUARES))
    for ch, value in geo.items():
        sq_sq[:, :, ch] = value.astype(np.float32)

    is_stm_piece = cc == 0
    is_opp_piece = cc == 1
    tgt_is_stm_piece = is_stm_piece[None, :]
    tgt_is_opp_piece = is_opp_piece[None, :]
    sq_sq[:, :, TGT_OCC_STM] = tgt_is_stm_piece
    sq_sq[:, :, TGT_OCC_OPP] = tgt_is_opp_piece

    a_st = f.attacks_subject_target.astype(np.float32)   # piece on row attacks col
    a_ts = f.attacks_target_subject.astype(np.float32)
    sq_sq[:, :, SUBJ_ATTACKS_TGT] = a_st
    sq_sq[:, :, TGT_ATTACKS_SUBJ] = a_ts

    kind = f.attack_kind_row.astype(np.int8)
    sq_sq[:, :, PAWN_ATTACK] = (kind == 2) & (a_st > 0)
    sq_sq[:, :, KNIGHT_ATTACK] = (kind == 3) & (a_st > 0)
    sq_sq[:, :, SLIDER_ATTACK] = (kind == 4) & (a_st > 0)

    # defended: occupant of target defended by occupant of subject
    sq_sq[:, :, DEFENDED] = (a_st > 0) & same_class
    sq_sq[:, :, SAME_COLOR_CLASS] = same_class

    sq_sq[:, :, N_OPP_ATTACKERS_TGT] = np.broadcast_to(n_opp_att, (64, 64))
    sq_sq[:, :, N_STM_ATTACKERS_TGT] = np.broadcast_to(n_stm_att, (64, 64))
    sq_sq[:, :, N_DEFENDERS_TGT] = np.broadcast_to(n_def, (64, 64))
    sq_sq[:, :, N_STM_ATTACKERS_SUBJ] = np.broadcast_to(n_stm_att[:, None], (64, 64))

    sq_sq[:, :, PASSED_PAWN] = np.broadcast_to(f.pawn_flags_stm[:, 0], (64, 64))
    sq_sq[:, :, ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_stm[:, 1], (64, 64))
    sq_sq[:, :, DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_stm[:, 2], (64, 64))
    sq_sq[:, :, CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_stm[:, 3], (64, 64))
    sq_sq[:, :, BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_stm[:, 4], (64, 64))
    sq_sq[:, :, OPP_PASSED_PAWN] = np.broadcast_to(f.pawn_flags_opp[:, 0], (64, 64))
    sq_sq[:, :, OPP_ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_opp[:, 1], (64, 64))
    sq_sq[:, :, OPP_DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_opp[:, 2], (64, 64))
    sq_sq[:, :, OPP_CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_opp[:, 3], (64, 64))
    sq_sq[:, :, OPP_BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_opp[:, 4], (64, 64))

    sq_sq[:, :, TGT_IN_STM_KINGZONE] = np.broadcast_to(f.king_zone_stm, (64, 64))
    sq_sq[:, :, TGT_IN_OPP_KINGZONE] = np.broadcast_to(f.king_zone_opp, (64, 64))
    sq_sq[:, :, OPEN_FILE_TO_STM_KING] = np.broadcast_to(
        f.open_file_to_stm_king, (64, 64))
    sq_sq[:, :, OPEN_DIAG_TO_STM_KING] = np.broadcast_to(
        f.open_diag_to_stm_king, (64, 64))
    sq_sq[:, :, STM_CASTLE_KSIDE] = castling_ks
    sq_sq[:, :, STM_CASTLE_QSIDE] = castling_qs
    sq_sq[:, :, TGT_CENTRAL] = np.broadcast_to(_CENTRAL, (64, 64))
    sq_sq[:, :, CONTESTED] = np.broadcast_to(
        (n_stm_att > 0) & (n_opp_att > 0), (64, 64))

    # ---- sq_pc_rel: subject = 64 squares, target = 32 piece slots --------
    sq_pc = np.zeros((NUM_SQUARES, NUM_PIECE_SLOTS, RELATIONSHIP_DIM),
                     dtype=np.float32)
    tgt_sq = np.where(has_slot, slot_squares, 0).astype(np.int64)  # fake 0 when pad
    geo_sp = _geometry_block(np.arange(NUM_SQUARES), tgt_sq)
    for ch, value in geo_sp.items():
        sq_pc[:, :, ch] = value.astype(np.float32)

    tgt_owner = np.where(has_slot, owner[tgt_sq], 0)      # [32]
    tgt_is_stm = tgt_owner == 1
    tgt_is_opp = tgt_owner == 2
    sq_pc[:, :, TGT_OCC_STM] = np.broadcast_to(tgt_is_stm, (64, 32))
    sq_pc[:, :, TGT_OCC_OPP] = np.broadcast_to(tgt_is_opp, (64, 32))

    # piece (target) attacks square (subject): attacks_target_subject[subj, tgt]
    a_pc_attacks_sq = f.attacks_target_subject[:, tgt_sq]   # [64, 32]
    a_sq_attacks_pc = f.attacks_subject_target[:, tgt_sq]   # [64, 32]
    sq_pc[:, :, TGT_ATTACKS_SUBJ] = a_pc_attacks_sq
    sq_pc[:, :, SUBJ_ATTACKS_TGT] = a_sq_attacks_pc

    kind_col = f.attack_kind_row[:, tgt_sq]                # [64, 32] target's kind
    sq_pc[:, :, PAWN_ATTACK] = (kind_col == 2) & a_pc_attacks_sq
    sq_pc[:, :, KNIGHT_ATTACK] = (kind_col == 3) & a_pc_attacks_sq
    sq_pc[:, :, SLIDER_ATTACK] = (kind_col == 4) & a_pc_attacks_sq

    # same colour class: subject square occupant vs target piece occupant
    subj_class = np.zeros(NUM_SQUARES, dtype=np.int8)
    subj_class[is_stm_piece] = 0
    subj_class[is_opp_piece] = 1
    tgt_class = np.full(NUM_PIECE_SLOTS, -1, dtype=np.int8)
    tgt_class[tgt_is_stm] = 0
    tgt_class[tgt_is_opp] = 1
    both_class = (subj_class[:, None] == tgt_class[None, :]) & (subj_class[:, None] >= 0)
    sq_pc[:, :, SAME_COLOR_CLASS] = both_class
    sq_pc[:, :, DEFENDED] = a_sq_attacks_pc & both_class

    sq_pc[:, :, N_OPP_ATTACKERS_TGT] = np.broadcast_to(n_opp_att[tgt_sq], (64, 32))
    sq_pc[:, :, N_STM_ATTACKERS_TGT] = np.broadcast_to(n_stm_att[tgt_sq], (64, 32))
    sq_pc[:, :, N_DEFENDERS_TGT] = np.broadcast_to(n_def[tgt_sq], (64, 32))
    sq_pc[:, :, N_STM_ATTACKERS_SUBJ] = np.broadcast_to(n_stm_att[:, None], (64, 32))

    sq_pc[:, :, PASSED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 0], (64, 32))
    sq_pc[:, :, ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 1], (64, 32))
    sq_pc[:, :, DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 2], (64, 32))
    sq_pc[:, :, CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 3], (64, 32))
    sq_pc[:, :, BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 4], (64, 32))
    sq_pc[:, :, OPP_PASSED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 0], (64, 32))
    sq_pc[:, :, OPP_ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 1], (64, 32))
    sq_pc[:, :, OPP_DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 2], (64, 32))
    sq_pc[:, :, OPP_CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 3], (64, 32))
    sq_pc[:, :, OPP_BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 4], (64, 32))
    sq_pc[:, :, TGT_IN_STM_KINGZONE] = np.broadcast_to(f.king_zone_stm[tgt_sq], (64, 32))
    sq_pc[:, :, TGT_IN_OPP_KINGZONE] = np.broadcast_to(f.king_zone_opp[tgt_sq], (64, 32))
    sq_pc[:, :, OPEN_FILE_TO_STM_KING] = np.broadcast_to(
        f.open_file_to_stm_king[tgt_sq], (64, 32))
    sq_pc[:, :, OPEN_DIAG_TO_STM_KING] = np.broadcast_to(
        f.open_diag_to_stm_king[tgt_sq], (64, 32))
    sq_pc[:, :, STM_CASTLE_KSIDE] = castling_ks
    sq_pc[:, :, STM_CASTLE_QSIDE] = castling_qs
    sq_pc[:, :, TGT_CENTRAL] = np.broadcast_to(_CENTRAL[tgt_sq], (64, 32))
    sq_pc[:, :, CONTESTED] = np.broadcast_to(
        (n_stm_att[tgt_sq] > 0) & (n_opp_att[tgt_sq] > 0), (64, 32))

    # ---- pc_sq_rel: subject = 32 slots, target = 64 squares ---------------
    # padded [32, 64] / [32, 32] slot x square attack matrices
    valid_idx = np.where(has_slot)[0]
    a_slot_attacks_sq = np.zeros((NUM_PIECE_SLOTS, NUM_SQUARES), dtype=bool)
    a_sq_attacks_slot = np.zeros((NUM_PIECE_SLOTS, NUM_SQUARES), dtype=bool)
    a_slot_attacks_sq[valid_idx] = f.attacks_subject_target[valid_sq, :]
    a_sq_attacks_slot[valid_idx] = f.attacks_target_subject[valid_sq, :]
    kind_row_pad = np.zeros((NUM_PIECE_SLOTS, NUM_SQUARES), dtype=np.int8)
    kind_row_pad[valid_idx] = f.attack_kind_row[valid_sq, :]
    slot_owner = np.zeros(NUM_PIECE_SLOTS, dtype=np.int8)
    slot_owner[has_slot] = owner[valid_sq]

    pc_sq = np.zeros((NUM_PIECE_SLOTS, NUM_SQUARES, RELATIONSHIP_DIM),
                     dtype=np.float32)
    geo_ps = _geometry_block(tgt_sq, np.arange(NUM_SQUARES))
    for ch, value in geo_ps.items():
        pc_sq[:, :, ch] = value.astype(np.float32)

    pc_sq[:, :, TGT_OCC_STM] = np.broadcast_to(is_stm_piece[None, :], (32, 64))
    pc_sq[:, :, TGT_OCC_OPP] = np.broadcast_to(is_opp_piece[None, :], (32, 64))

    a_slot_attacks_sq_f = a_slot_attacks_sq.astype(np.float32)
    a_sq_attacks_slot_f = a_sq_attacks_slot.astype(np.float32)
    pc_sq[:, :, SUBJ_ATTACKS_TGT] = a_slot_attacks_sq_f
    pc_sq[:, :, TGT_ATTACKS_SUBJ] = a_sq_attacks_slot_f

    kind_row = kind_row_pad                                    # [32, 64]
    pc_sq[:, :, PAWN_ATTACK] = (kind_row == 2) & a_slot_attacks_sq
    pc_sq[:, :, KNIGHT_ATTACK] = (kind_row == 3) & a_slot_attacks_sq
    pc_sq[:, :, SLIDER_ATTACK] = (kind_row == 4) & a_slot_attacks_sq

    # square occupant class vs slot occupant class
    sq_class = np.zeros(NUM_SQUARES, dtype=np.int8)
    sq_class[is_stm_piece] = 0
    sq_class[is_opp_piece] = 1
    subj_class_slots = np.where(has_slot, subj_class[np.clip(slot_squares, 0, 63)], -1)
    both = (subj_class_slots[:, None] == sq_class[None, :]) & (subj_class_slots[:, None] >= 0)
    pc_sq[:, :, SAME_COLOR_CLASS] = both
    pc_sq[:, :, DEFENDED] = a_slot_attacks_sq & both

    pc_sq[:, :, N_OPP_ATTACKERS_TGT] = np.broadcast_to(n_opp_att[None, :], (32, 64))
    pc_sq[:, :, N_STM_ATTACKERS_TGT] = np.broadcast_to(n_stm_att[None, :], (32, 64))
    pc_sq[:, :, N_DEFENDERS_TGT] = np.broadcast_to(n_def[None, :], (32, 64))
    slot_stm_att = np.zeros(NUM_PIECE_SLOTS, dtype=np.float32)
    slot_stm_att[valid_idx] = n_stm_att[valid_sq]
    pc_sq[:, :, N_STM_ATTACKERS_SUBJ] = np.broadcast_to(
        slot_stm_att[:, None], (32, 64))

    pc_sq[:, :, PASSED_PAWN] = np.broadcast_to(f.pawn_flags_stm[None, :, 0], (32, 64))
    pc_sq[:, :, ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_stm[None, :, 1], (32, 64))
    pc_sq[:, :, DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_stm[None, :, 2], (32, 64))
    pc_sq[:, :, CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_stm[None, :, 3], (32, 64))
    pc_sq[:, :, BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_stm[None, :, 4], (32, 64))
    pc_sq[:, :, OPP_PASSED_PAWN] = np.broadcast_to(f.pawn_flags_opp[None, :, 0], (32, 64))
    pc_sq[:, :, OPP_ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_opp[None, :, 1], (32, 64))
    pc_sq[:, :, OPP_DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_opp[None, :, 2], (32, 64))
    pc_sq[:, :, OPP_CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_opp[None, :, 3], (32, 64))
    pc_sq[:, :, OPP_BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_opp[None, :, 4], (32, 64))
    pc_sq[:, :, TGT_IN_STM_KINGZONE] = np.broadcast_to(f.king_zone_stm[None, :], (32, 64))
    pc_sq[:, :, TGT_IN_OPP_KINGZONE] = np.broadcast_to(f.king_zone_opp[None, :], (32, 64))
    pc_sq[:, :, OPEN_FILE_TO_STM_KING] = np.broadcast_to(
        f.open_file_to_stm_king[None, :], (32, 64))
    pc_sq[:, :, OPEN_DIAG_TO_STM_KING] = np.broadcast_to(
        f.open_diag_to_stm_king[None, :], (32, 64))
    pc_sq[:, :, STM_CASTLE_KSIDE] = castling_ks
    pc_sq[:, :, STM_CASTLE_QSIDE] = castling_qs
    pc_sq[:, :, TGT_CENTRAL] = np.broadcast_to(_CENTRAL[None, :], (32, 64))
    pc_sq[:, :, CONTESTED] = np.broadcast_to(
        (n_stm_att > 0) & (n_opp_att > 0), (32, 64))

    # ---- pc_pc_rel: subject = 32 slots, target = 32 slots -----------------
    pc_pc = np.zeros((NUM_PIECE_SLOTS, NUM_PIECE_SLOTS, RELATIONSHIP_DIM),
                     dtype=np.float32)
    geo_pp = _geometry_block(tgt_sq, tgt_sq)
    for ch, value in geo_pp.items():
        pc_pc[:, :, ch] = value.astype(np.float32)

    pc_pc[:, :, TGT_OCC_STM] = np.broadcast_to(tgt_is_stm, (32, 32))
    pc_pc[:, :, TGT_OCC_OPP] = np.broadcast_to(tgt_is_opp, (32, 32))

    # padded [32, 32] slot x slot attack matrices
    a_slot_attacks_slot = np.zeros((NUM_PIECE_SLOTS, NUM_PIECE_SLOTS), dtype=bool)
    a_slot_attacked_by = np.zeros((NUM_PIECE_SLOTS, NUM_PIECE_SLOTS), dtype=bool)
    kind_slot_pad = np.zeros((NUM_PIECE_SLOTS, NUM_PIECE_SLOTS), dtype=np.int8)
    a_slot_attacks_slot[valid_idx[:, None], valid_idx[None, :]] = \
        f.attacks_subject_target[valid_sq[:, None], valid_sq[None, :]]
    a_slot_attacked_by[valid_idx[:, None], valid_idx[None, :]] = \
        f.attacks_target_subject[valid_sq[:, None], valid_sq[None, :]]
    kind_slot_pad[valid_idx[:, None], valid_idx[None, :]] = \
        f.attack_kind_row[valid_sq[:, None], valid_sq[None, :]]

    pc_pc[:, :, SUBJ_ATTACKS_TGT] = a_slot_attacks_slot
    pc_pc[:, :, TGT_ATTACKS_SUBJ] = a_slot_attacked_by

    kind_slot = kind_slot_pad
    pc_pc[:, :, PAWN_ATTACK] = (kind_slot == 2) & a_slot_attacks_slot
    pc_pc[:, :, KNIGHT_ATTACK] = (kind_slot == 3) & a_slot_attacks_slot
    pc_pc[:, :, SLIDER_ATTACK] = (kind_slot == 4) & a_slot_attacks_slot

    slot_class_pp = np.where(has_slot, subj_class[np.clip(slot_squares, 0, 63)], -1)
    both_pp = (slot_class_pp[:, None] == tgt_class[None, :]) & (slot_class_pp[:, None] >= 0)
    pc_pc[:, :, SAME_COLOR_CLASS] = both_pp
    pc_pc[:, :, DEFENDED] = a_slot_attacks_slot & both_pp

    pc_pc[:, :, N_OPP_ATTACKERS_TGT] = np.broadcast_to(n_opp_att[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, N_STM_ATTACKERS_TGT] = np.broadcast_to(n_stm_att[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, N_DEFENDERS_TGT] = np.broadcast_to(n_def[tgt_sq][:, None], (32, 32))
    slot_stm_att_pp = np.zeros(NUM_PIECE_SLOTS, dtype=np.float32)
    slot_stm_att_pp[valid_idx] = n_stm_att[valid_sq]
    pc_pc[:, :, N_STM_ATTACKERS_SUBJ] = np.broadcast_to(
        slot_stm_att_pp[:, None], (32, 32))

    pc_pc[:, :, PASSED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 0][:, None], (32, 32))
    pc_pc[:, :, ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 1][:, None], (32, 32))
    pc_pc[:, :, DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 2][:, None], (32, 32))
    pc_pc[:, :, CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 3][:, None], (32, 32))
    pc_pc[:, :, BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_stm[tgt_sq, 4][:, None], (32, 32))
    pc_pc[:, :, OPP_PASSED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 0][:, None], (32, 32))
    pc_pc[:, :, OPP_ISOLATED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 1][:, None], (32, 32))
    pc_pc[:, :, OPP_DOUBLED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 2][:, None], (32, 32))
    pc_pc[:, :, OPP_CONNECTED_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 3][:, None], (32, 32))
    pc_pc[:, :, OPP_BACKWARD_PAWN] = np.broadcast_to(f.pawn_flags_opp[tgt_sq, 4][:, None], (32, 32))
    pc_pc[:, :, TGT_IN_STM_KINGZONE] = np.broadcast_to(
        f.king_zone_stm[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, TGT_IN_OPP_KINGZONE] = np.broadcast_to(
        f.king_zone_opp[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, OPEN_FILE_TO_STM_KING] = np.broadcast_to(
        f.open_file_to_stm_king[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, OPEN_DIAG_TO_STM_KING] = np.broadcast_to(
        f.open_diag_to_stm_king[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, STM_CASTLE_KSIDE] = castling_ks
    pc_pc[:, :, STM_CASTLE_QSIDE] = castling_qs
    pc_pc[:, :, TGT_CENTRAL] = np.broadcast_to(_CENTRAL[tgt_sq][:, None], (32, 32))
    pc_pc[:, :, CONTESTED] = np.broadcast_to(
        ((n_stm_att[tgt_sq] > 0) & (n_opp_att[tgt_sq] > 0))[:, None], (32, 32))

    # Padding slots: mask out zero channels so invalid slots carry no signal.
    slot_valid = has_slot.astype(np.float32)
    sq_pc *= slot_valid[None, :, None]
    pc_sq *= slot_valid[:, None, None]
    pc_pc *= slot_valid[:, None, None] * slot_valid[None, :, None]

    return RelationshipTensors(
        square_indices=square_indices,
        piece_indices=piece_indices,
        piece_mask=piece_mask,
        sq_sq_rel=torch.from_numpy(sq_sq),
        sq_pc_rel=torch.from_numpy(sq_pc),
        pc_sq_rel=torch.from_numpy(pc_sq),
        pc_pc_rel=torch.from_numpy(pc_pc),
    )