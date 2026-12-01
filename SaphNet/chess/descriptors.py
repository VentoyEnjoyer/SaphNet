"""
Relationship descriptor specification for SaphNet chess relationships.

The four relationship tensors consumed by SIM all share the SAME channel
layout, so SIM's shared ``RelationshipEncoder`` sees consistent semantics no
matter which pathway it is used in:

    sq_sq_rel[b, s, t]  : subject = square s,        target = square t
    sq_pc_rel[b, s, p]  : subject = square s,        target = piece p (square sp)
    pc_sq_rel[b, p, s]  : subject = piece p (sp),    target = square s
    pc_pc_rel[b, p, q]  : subject = piece p (sp),    target = piece q (sq)

Unified per-channel semantics (``subj_sq`` = subject's square, ``tgt_sq`` =
target's square; either may be empty):

  ch   name                  dtype   meaning
  0    tgt_occ_stm           float   tgt_sq occupied by a side-to-move (STM) piece
  1    tgt_occ_opp           float   tgt_sq occupied by an opponent piece
  2    subj_attacks_tgt      float   piece on subj_sq attacks tgt_sq (geometric)
  3    tgt_attacks_subj      float   piece on tgt_sq attacks subj_sq (geometric)
  4    pawn_attack           float   ch2/3 attack comes from a pawn
  5    knight_attack         float   ch2/3 attack comes from a knight
  6    slider_attack         float   ch2/3 attack comes from a slider (B/R/Q on ray)
  7    defended             float    occupant of tgt_sq is defended by occupant of
                                         subj_sq (attack + same colour class)
  8    same_color_class      float   both occupants STM, or both opponent
  9    same_rank              float  subj_sq, tgt_sq share a rank
  10   same_file              float  share a file
  11   same_diag              float  share a diagonal (|df| == |dr| != 0)
  12   adjacent               float  Chebyshev distance == 1
  13   knight_rel             float  (|df|,|dr|) is (1,2) or (2,1)
  14   chebyshev_dist         float  Chebyshev distance / 7  (0..1)
  15   n_opp_attackers_tgt    float  count of opponent attackers of tgt_sq / 8
  16   n_stm_attackers_tgt    float  count of STM attackers of tgt_sq / 8
  17   n_defenders_tgt        float  count of defenders of tgt_sq's occupant / 8
  18   n_stm_attackers_subj   float  count of STM attackers of subj_sq / 8
  19   passed_pawn           float   STM pawn on tgt_sq (or subj_sq) is passed
  20   isolated_pawn          float  STM pawn there is isolated
  21   doubled_pawn          float  STM pawn there is doubled (file count >= 2)
  22   connected_pawn         float  STM pawn there is connected
  23   backward_pawn         float  STM pawn there is backward
  24   tgt_in_stm_kingzone   float  tgt_sq inside the STM king's 3x3 zone
  25   tgt_in_opp_kingzone   float  tgt_sq inside the opponent king's 3x3 zone
  26   open_file_to_stm_king float  tgt_sq and STM king share a file, ray clear
  27   open_diag_to_stm_king float  tgt_sq and STM king share a diagonal, ray clear
  28   stm_castle_kside      float  STM has kingside castling rights (position global)
  29   stm_castle_qside      float  STM has queenside castling rights (global)
  30   tgt_central            float  tgt_sq in the central 4 files / 4 ranks
  31   contested              float  tgt_sq controlled by both sides
  32   opp_passed_pawn       float   OPPONENT pawn there is passed
  33   opp_isolated_pawn     float   opponent pawn there is isolated
  34   opp_doubled_pawn      float   opponent pawn there is doubled
  35   opp_connected_pawn    float   opponent pawn there is connected
  36   opp_backward_pawn     float   opponent pawn there is backward

Both colours' pawn structure are described (STM pawns at 19-23, opponent
pawns at 32-36), because the opponent's structure is part of the position.
"""

# --- channel indices -------------------------------------------------------
CH_NAMES = (
    "tgt_occ_stm", "tgt_occ_opp", "subj_attacks_tgt", "tgt_attacks_subj",
    "pawn_attack", "knight_attack", "slider_attack", "defended",
    "same_color_class", "same_rank", "same_file", "same_diag", "adjacent",
    "knight_rel", "chebyshev_dist", "n_opp_attackers_tgt", "n_stm_attackers_tgt",
    "n_defenders_tgt", "n_stm_attackers_subj", "passed_pawn", "isolated_pawn",
    "doubled_pawn", "connected_pawn", "backward_pawn", "tgt_in_stm_kingzone",
    "tgt_in_opp_kingzone", "open_file_to_stm_king", "open_diag_to_stm_king",
    "stm_castle_kside", "stm_castle_qside", "tgt_central", "contested",
    "opp_passed_pawn", "opp_isolated_pawn", "opp_doubled_pawn",
    "opp_connected_pawn", "opp_backward_pawn",
)
CHANNEL_COUNT = len(CH_NAMES)  # 37
RELATIONSHIP_DIM = CHANNEL_COUNT

#: Version of the relationship-descriptor *generation* (the 37 channels above,
#: STM-relative piece-type ordering and value conventions). Recorded verbatim
#: in ``.saphnet`` files so a native runtime can refuse files whose descriptor
#: generation it does not implement. Bump when channel semantics change.
DESCRIPTOR_VERSION = "chess-37-1.0"

# Convenience handles (avoid magic numbers at call sites)
TGT_OCC_STM = CH_NAMES.index("tgt_occ_stm")
TGT_OCC_OPP = CH_NAMES.index("tgt_occ_opp")
SUBJ_ATTACKS_TGT = CH_NAMES.index("subj_attacks_tgt")
TGT_ATTACKS_SUBJ = CH_NAMES.index("tgt_attacks_subj")
PAWN_ATTACK = CH_NAMES.index("pawn_attack")
KNIGHT_ATTACK = CH_NAMES.index("knight_attack")
SLIDER_ATTACK = CH_NAMES.index("slider_attack")
DEFENDED = CH_NAMES.index("defended")
SAME_COLOR_CLASS = CH_NAMES.index("same_color_class")
SAME_RANK = CH_NAMES.index("same_rank")
SAME_FILE = CH_NAMES.index("same_file")
SAME_DIAG = CH_NAMES.index("same_diag")
ADJACENT = CH_NAMES.index("adjacent")
KNIGHT_REL = CH_NAMES.index("knight_rel")
CHEBYSHEV_DIST = CH_NAMES.index("chebyshev_dist")
N_OPP_ATTACKERS_TGT = CH_NAMES.index("n_opp_attackers_tgt")
N_STM_ATTACKERS_TGT = CH_NAMES.index("n_stm_attackers_tgt")
N_DEFENDERS_TGT = CH_NAMES.index("n_defenders_tgt")
N_STM_ATTACKERS_SUBJ = CH_NAMES.index("n_stm_attackers_subj")
PASSED_PAWN = CH_NAMES.index("passed_pawn")
ISOLATED_PAWN = CH_NAMES.index("isolated_pawn")
DOUBLED_PAWN = CH_NAMES.index("doubled_pawn")
CONNECTED_PAWN = CH_NAMES.index("connected_pawn")
BACKWARD_PAWN = CH_NAMES.index("backward_pawn")
TGT_IN_STM_KINGZONE = CH_NAMES.index("tgt_in_stm_kingzone")
TGT_IN_OPP_KINGZONE = CH_NAMES.index("tgt_in_opp_kingzone")
OPEN_FILE_TO_STM_KING = CH_NAMES.index("open_file_to_stm_king")
OPEN_DIAG_TO_STM_KING = CH_NAMES.index("open_diag_to_stm_king")
STM_CASTLE_KSIDE = CH_NAMES.index("stm_castle_kside")
STM_CASTLE_QSIDE = CH_NAMES.index("stm_castle_qside")
TGT_CENTRAL = CH_NAMES.index("tgt_central")
CONTESTED = CH_NAMES.index("contested")
OPP_PASSED_PAWN = CH_NAMES.index("opp_passed_pawn")
OPP_ISOLATED_PAWN = CH_NAMES.index("opp_isolated_pawn")
OPP_DOUBLED_PAWN = CH_NAMES.index("opp_doubled_pawn")
OPP_CONNECTED_PAWN = CH_NAMES.index("opp_connected_pawn")
OPP_BACKWARD_PAWN = CH_NAMES.index("opp_backward_pawn")

# --- piece encoding --------------------------------------------------------
# STM-relative piece types. Colour class 0 = side to move, 1 = opponent.
# 0..11 : (color class, piece kind) -> STM pawn/knight/bishop/rook/queen/king,
#         then opponent pawn/knight/bishop/rook/queen/king.
# 12    : padding (unused piece slot)
STM_COLOR_CLASS = 0
OPP_COLOR_CLASS = 1
PADDING_INDEX = 12
NUM_PIECE_TYPES = 12  # 6 kinds x 2 colour classes (12 + 1 padding row)


def piece_index_for(piece_color_is_stm: bool, piece_kind: int) -> int:
    """Map (colour class, kind 1..6) to the STM-relative 0..11 piece index."""
    if not 1 <= piece_kind <= 6:
        raise ValueError(f"piece kind must be 1..6, got {piece_kind}")
    base = 0 if piece_color_is_stm else 6
    return base + (piece_kind - 1)


def color_class_of(is_stm: bool) -> int:
    """0 = STM-owned, 1 = opponent-owned."""
    return STM_COLOR_CLASS if is_stm else OPP_COLOR_CLASS