"""
Per-position chess feature computation.

All features are derived from a real board position via python-chess.
Nothing here is fabricated or randomly assigned.

CRITICAL SEMANTIC DISTINCTION
-----------------------------
Attack relations are GEOMETRIC (ray/step based) and are independent of
legality. A pinned piece still attacks the squares its rays/geometry cover,
even though moving there would expose its own king. python-chess provides
this via ``Board.attackers`` / ``Board.attacks`` (attack masks), NOT via
``Board.legal_moves`` or ``Board.pseudo_legal_moves``. The test suite
verifies the distinction explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

import chess
import numpy as np

from SaphNet.chess.descriptors import (
    BACKWARD_PAWN,
    CONNECTED_PAWN,
    DOUBLED_PAWN,
    ISOLATED_PAWN,
    N_DEFENDERS_TGT,
    N_OPP_ATTACKERS_TGT,
    N_STM_ATTACKERS_SUBJ,
    N_STM_ATTACKERS_TGT,
    OPEN_DIAG_TO_STM_KING,
    OPEN_FILE_TO_STM_KING,
    OPP_COLOR_CLASS,
    PASSED_PAWN,
    PADDING_INDEX,
    STM_COLOR_CLASS,
    TGT_IN_OPP_KINGZONE,
    TGT_IN_STM_KINGZONE,
    color_class_of,
    piece_index_for,
)

NUM_SQUARES = 64
KING_ZONE_RADIUS = 1  # 3x3 around the king


@dataclass
class PositionFeatures:
    """
    Feature arrays for one position. All int/float arrays are numpy with a
    fixed, deterministic layout (they are converted to torch tensors by the
    caller).

    Shapes (per position):
        stm_color              : int (0 = STM class perspective fixed by board)
        square_owner           : [64] int8  - 0 none, 1 STM-owned, 2 opp-owned
        square_piece_idx       : [64] int8  - 0..11 piece index, 12 = unoccupied
        piece_slots            : [32] int8  - piece index (12 = padding)
        piece_slot_squares     : [32] int16 - square of each slot (-1 if padding)
        piece_mask             : [32] bool
        attacks_subject_target : [64, 64] bool - piece on row attacks column
        attacks_target_subject : [64, 64] bool - piece on column attacks row
        attack_kind_row        : [64, 64] int8 - kind of the row's attack
                                        (0 none, 2 pawn, 3 knight, 4 slider)
        n_stm_attackers        : [64] int8
        n_opp_attackers        : [64] int8
        n_defenders            : [64] int8 (defenders of the occupant)
        pawn_flags_stm          : [64, 5] bool - STM pawn passed/iso/doubled/conn/backward
        pawn_flags_opp          : [64, 5] bool - same for opponent pawns
        king_zone_stm          : [64] bool
        king_zone_opp          : [64] bool
        open_file_to_stm_king  : [64] bool
        open_diag_to_stm_king  : [64] bool
    """
    stm_is_white: bool
    square_color_class: np.ndarray  # [64] int8: -1 empty, 0 STM, 1 opponent
    castling_kingside: bool         # STM may castle kingside
    castling_queenside: bool         # STM may castle queenside
    square_owner: np.ndarray
    square_piece_idx: np.ndarray
    piece_slots: np.ndarray
    piece_slot_squares: np.ndarray
    piece_mask: np.ndarray
    attacks_subject_target: np.ndarray
    attacks_target_subject: np.ndarray
    attack_kind_row: np.ndarray
    n_stm_attackers: np.ndarray
    n_opp_attackers: np.ndarray
    n_defenders: np.ndarray
    pawn_flags_stm: np.ndarray
    pawn_flags_opp: np.ndarray
    king_zone_stm: np.ndarray
    king_zone_opp: np.ndarray
    open_file_to_stm_king: np.ndarray
    open_diag_to_stm_king: np.ndarray


def _square_coords(sq: int) -> tuple[int, int]:
    """(file, rank) 0..7 each."""
    return chess.square_file(sq), chess.square_rank(sq)


def _king_zone_mask(king_square: int) -> np.ndarray:
    zone = np.zeros(NUM_SQUARES, dtype=bool)
    if king_square is None:
        return zone
    kf, kr = _square_coords(king_square)
    for f in range(max(0, kf - KING_ZONE_RADIUS), min(8, kf + KING_ZONE_RADIUS + 1)):
        for r in range(max(0, kr - KING_ZONE_RADIUS), min(8, kr + KING_ZONE_RADIUS + 1)):
            zone[chess.square(f, r)] = True
    return zone


def _attack_kind(piece: chess.Piece) -> int:
    """0 = none, 2 = pawn, 3 = knight, 4 = slider (B/R/Q)."""
    return {
        chess.PAWN: 2,
        chess.KNIGHT: 3,
        chess.BISHOP: 4,
        chess.ROOK: 4,
        chess.QUEEN: 4,
    }.get(piece.piece_type, 0)


def compute_position_features(board: chess.Board) -> PositionFeatures:
    """
    Compute all relationship features for a legal position.

    Deterministic: identical boards produce identical arrays.
    """
    stm_is_white = board.turn == chess.WHITE
    piece_map = board.piece_map()

    # ---- ownership and piece indices (STM-relative) -----------------------
    square_owner = np.zeros(NUM_SQUARES, dtype=np.int8)
    square_color_class = np.full(NUM_SQUARES, -1, dtype=np.int8)
    square_piece_idx = np.full(NUM_SQUARES, PADDING_INDEX, dtype=np.int8)
    for sq, piece in piece_map.items():
        is_stm = (piece.color == chess.WHITE) == stm_is_white
        square_owner[sq] = 1 if is_stm else 2
        square_color_class[sq] = color_class_of(is_stm)
        square_piece_idx[sq] = piece_index_for(is_stm, piece.piece_type)

    # ---- canonical, deterministic piece slots ----------------------------
    ordered = sorted(piece_map.items())  # by square index
    n_pieces = len(ordered)
    piece_slots = np.full(32, PADDING_INDEX, dtype=np.int8)
    piece_slot_squares = np.full(32, -1, dtype=np.int16)
    piece_mask = np.zeros(32, dtype=bool)
    for i, (sq, _piece) in enumerate(ordered[:32]):
        piece_slots[i] = square_piece_idx[sq]
        piece_slot_squares[i] = sq
        piece_mask[i] = True
    assert n_pieces <= 32

    # ---- geometric attack maps -------------------------------------------
    # attacks_from[sq] = set of squares attacked by the piece ON sq (pin-free).
    attacks_subject_target = np.zeros((NUM_SQUARES, NUM_SQUARES), dtype=bool)
    attacks_target_subject = np.zeros((NUM_SQUARES, NUM_SQUARES), dtype=bool)
    attack_kind_row = np.zeros((NUM_SQUARES, NUM_SQUARES), dtype=np.int8)
    for sq, piece in piece_map.items():
        attacked = board.attacks(sq)
        kind = _attack_kind(piece)
        for target in attacked:
            attacks_subject_target[sq, target] = True
            attacks_target_subject[target, sq] = True
            attack_kind_row[sq, target] = kind

    # ---- per-square attacker counts (geometric, pin-independent) ---------
    n_stm_attackers = np.zeros(NUM_SQUARES, dtype=np.int8)
    n_opp_attackers = np.zeros(NUM_SQUARES, dtype=np.int8)
    n_defenders = np.zeros(NUM_SQUARES, dtype=np.int8)
    stm_color = board.turn
    opp_color = not stm_color
    for sq in range(NUM_SQUARES):
        stm_count = len(board.attackers(stm_color, sq))
        opp_count = len(board.attackers(opp_color, sq))
        n_stm_attackers[sq] = stm_count
        n_opp_attackers[sq] = opp_count
        occupant = board.piece_at(sq)
        if occupant is not None:
            n_defenders[sq] = len(board.attackers(occupant.color, sq))

    # ---- pawn structure (computed symmetrically for both colour classes) -----
    # pawn_flags_stm / pawn_flags_opp: [64, 5] bool columns
    # [passed, isolated, doubled, connected, backward] for the pawn ON that
    # square, per colour class. Non-pawn squares are all-False.
    pawn_flags_stm = np.zeros((NUM_SQUARES, 5), dtype=bool)
    pawn_flags_opp = np.zeros((NUM_SQUARES, 5), dtype=bool)

    # friendly pawn ranks per file, per colour class
    pawns_by_file_class = {
        STM_COLOR_CLASS: {f: [] for f in range(8)},
        OPP_COLOR_CLASS: {f: [] for f in range(8)},
    }
    for sq, piece in piece_map.items():
        if piece.piece_type != chess.PAWN:
            continue
        cls = color_class_of((piece.color == chess.WHITE) == stm_is_white)
        pawns_by_file_class[cls][chess.square_file(sq)].append(chess.square_rank(sq))

    for sq, piece in piece_map.items():
        if piece.piece_type != chess.PAWN:
            continue
        cls = color_class_of((piece.color == chess.WHITE) == stm_is_white)
        enemy_class = OPP_COLOR_CLASS if cls == STM_COLOR_CLASS else STM_COLOR_CLASS
        own_by_file = pawns_by_file_class[cls]
        enemy_by_file = pawns_by_file_class[enemy_class]

        f, r = _square_coords(sq)
        forward = 1 if piece.color == chess.WHITE else -1

        # doubled: >= 2 own pawns on this file
        doubled = len(own_by_file[f]) >= 2

        # isolated: no own pawn on an adjacent file
        isolated = not (own_by_file.get(f - 1) or own_by_file.get(f + 1))

        # passed: no enemy pawn on this or an adjacent file ahead of it
        passed = True
        for df in (-1, 0, 1):
            nf = f + df
            if 0 <= nf <= 7:
                for er in enemy_by_file[nf]:
                    if (er - r) * forward > 0:
                        passed = False

        # connected: an own pawn attacks this pawn's square
        connected = False
        for t_sq, t_piece in piece_map.items():
            if t_piece.piece_type != chess.PAWN or t_sq == sq:
                continue
            t_is_stm = (t_piece.color == chess.WHITE) == stm_is_white
            t_cls = color_class_of(t_is_stm)
            if t_cls == cls and sq in board.attacks(t_sq):
                connected = True
                break

        # backward (conservative): advance blocked, no own pawn behind,
        # not connected
        blocked = False
        support_behind = False
        pawn_move = sq + 8 * forward
        if 0 <= pawn_move < 64 and chess.square_file(pawn_move) == f:
            if piece_map.get(pawn_move) is not None:
                blocked = True
            nr = chess.square_rank(pawn_move)
            for df in (-1, 0, 1):
                nf = f + df
                if 0 <= nf <= 7:
                    for br in own_by_file[nf]:
                        # exclude the pawn itself (by square, not rank)
                        if nf + br * 8 == sq:
                            continue
                        if (br - nr) * forward < 0:
                            support_behind = True
        backward = blocked and not support_behind and not connected

        flags = (passed, isolated, doubled, connected, backward)
        if cls == STM_COLOR_CLASS:
            pawn_flags_stm[sq] = flags
        else:
            pawn_flags_opp[sq] = flags

    # ---- king zone / open lines / castling -------------------------------
    stm_king_sq = board.king(stm_color)
    opp_king_sq = board.king(opp_color)
    king_zone_stm = _king_zone_mask(stm_king_sq)
    king_zone_opp = _king_zone_mask(opp_king_sq)

    open_file_to_stm_king = np.zeros(NUM_SQUARES, dtype=bool)
    open_diag_to_stm_king = np.zeros(NUM_SQUARES, dtype=bool)
    if stm_king_sq is not None:
        kf, kr = _square_coords(stm_king_sq)
        for sq in range(NUM_SQUARES):
            f, r = _square_coords(sq)
            if f == kf:
                step = 1 if r > kr else -1
                clear = True
                for br in range(kr + step, r, step):
                    if piece_map.get(chess.square(f, br)) is not None:
                        clear = False
                        break
                open_file_to_stm_king[sq] = clear
            if abs(f - kf) == abs(r - kr) and f != kf:
                df = 1 if f > kf else -1
                dr = 1 if r > kr else -1
                clear = True
                for d in range(1, abs(f - kf)):
                    if piece_map.get(chess.square(kf + d * df, kr + d * dr)) is not None:
                        clear = False
                        break
                open_diag_to_stm_king[sq] = clear

    return PositionFeatures(
        stm_is_white=stm_is_white,
        square_color_class=square_color_class,
        castling_kingside=bool(board.has_kingside_castling_rights(board.turn)),
        castling_queenside=bool(board.has_queenside_castling_rights(board.turn)),
        square_owner=square_owner,
        square_piece_idx=square_piece_idx,
        piece_slots=piece_slots,
        piece_slot_squares=piece_slot_squares,
        piece_mask=piece_mask,
        attacks_subject_target=attacks_subject_target,
        attacks_target_subject=attacks_target_subject,
        attack_kind_row=attack_kind_row,
        n_stm_attackers=n_stm_attackers,
        n_opp_attackers=n_opp_attackers,
        n_defenders=n_defenders,
        pawn_flags_stm=pawn_flags_stm,
        pawn_flags_opp=pawn_flags_opp,
        king_zone_stm=king_zone_stm,
        king_zone_opp=king_zone_opp,
        open_file_to_stm_king=open_file_to_stm_king,
        open_diag_to_stm_king=open_diag_to_stm_king,
    )