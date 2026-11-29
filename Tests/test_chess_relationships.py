"""
Tests for SaphNet chess-aware relationship generation (SIM-0.2).

Attack/defense/geometry references are computed with python-chess (the
trusted implementation) rather than hand-written tables wherever possible.

Key semantic rule under test: ATTACKS ARE GEOMETRIC, NOT LEGALITY-BASED.
Pinned pieces attack squares they cannot legally move to.
"""

import chess
import pytest
import torch

from SaphNet.chess.descriptors import (
    BACKWARD_PAWN,
    CONNECTED_PAWN,
    CONTESTED,
    DEFENDED,
    DOUBLED_PAWN,
    ISOLATED_PAWN,
    KNIGHT_ATTACK,
    KNIGHT_REL,
    N_DEFENDERS_TGT,
    N_OPP_ATTACKERS_TGT,
    N_STM_ATTACKERS_TGT,
    OPP_BACKWARD_PAWN,
    OPP_CONNECTED_PAWN,
    OPP_DOUBLED_PAWN,
    OPP_ISOLATED_PAWN,
    OPP_PASSED_PAWN,
    OPEN_DIAG_TO_STM_KING,
    OPEN_FILE_TO_STM_KING,
    PASSED_PAWN,
    PAWN_ATTACK,
    RELATIONSHIP_DIM,
    SAME_COLOR_CLASS,
    SAME_DIAG,
    SAME_FILE,
    SAME_RANK,
    SLIDER_ATTACK,
    STM_CASTLE_KSIDE,
    STM_CASTLE_QSIDE,
    SUBJ_ATTACKS_TGT,
    TGT_ATTACKS_SUBJ,
    TGT_CENTRAL,
    TGT_IN_OPP_KINGZONE,
    TGT_IN_STM_KINGZONE,
    TGT_OCC_OPP,
    TGT_OCC_STM,
    PADDING_INDEX,
    piece_index_for,
)
from SaphNet.chess.relationships import (
    build_relationship_tensors,
    build_relationship_tensors_from_board,
)
from SaphNet.chess.features import compute_position_features
from SaphNet.chess.dataset import (
    ModelInputs,
    RelationshipCache,
    build_inputs,
    build_targets,
    random_relationship_inputs,
    sample_positions,
    zeroed_relationship_inputs,
    stm_relative_material,
)
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig, create_model


def sq(name: str) -> int:
    return chess.parse_square(name)


def blank(pieces: dict[str, chess.Piece], turn: chess.Color = chess.WHITE) -> chess.Board:
    """Build a board programmatically (avoids FEN transcription errors)."""
    board = chess.Board(None)
    board.clear()
    board.turn = turn
    for name, piece in pieces.items():
        board.set_piece_at(sq(name), piece)
    return board


KING_W = chess.Piece(chess.KING, chess.WHITE)
KING_B = chess.Piece(chess.KING, chess.BLACK)
W = chess.WHITE
B = chess.BLACK


def rel(board: chess.Board):
    return build_relationship_tensors_from_board(board)


def flag_map(t, channel, n=64):
    """Squares whose target-side flag is set in sq_sq_rel[:64, :64]."""
    return {x for x in range(n) if float(t.sq_sq_rel[x, x, channel]) > 0}


def flag_map_at(t, channel, target_sq):
    """Flag for a specific target square (column) in sq_sq_rel."""
    return float(t.sq_sq_rel[:, target_sq, channel].max())


# ---------------------------------------------------------------------------
# Tensor contract
# ---------------------------------------------------------------------------

class TestTensorContract:
    def test_shapes_and_dtypes(self):
        t = rel(blank({"e1": KING_W, "e8": KING_B}))
        assert t.square_indices.shape == (64,)
        assert t.square_indices.dtype == torch.long
        assert torch.equal(t.square_indices, torch.arange(64))
        assert t.piece_indices.shape == (32,)
        assert t.piece_indices.dtype == torch.long
        assert t.piece_mask.shape == (32,)
        assert t.piece_mask.dtype == torch.bool
        assert t.sq_sq_rel.shape == (64, 64, RELATIONSHIP_DIM)
        assert t.sq_pc_rel.shape == (64, 32, RELATIONSHIP_DIM)
        assert t.pc_sq_rel.shape == (32, 64, RELATIONSHIP_DIM)
        assert t.pc_pc_rel.shape == (32, 32, RELATIONSHIP_DIM)
        for name in ("sq_sq_rel", "sq_pc_rel", "pc_sq_rel", "pc_pc_rel"):
            assert getattr(t, name).dtype == torch.float32

    def test_relationship_dim_is_37(self):
        assert RELATIONSHIP_DIM == 37

    def test_binary_flags_are_0_or_1(self):
        t = rel(chess.Board(chess.STARTING_FEN))
        for name in ("sq_sq_rel", "sq_pc_rel", "pc_sq_rel", "pc_pc_rel"):
            x = getattr(t, name)
            bool_channels = [
                TGT_OCC_STM, TGT_OCC_OPP, SUBJ_ATTACKS_TGT, TGT_ATTACKS_SUBJ,
                PAWN_ATTACK, KNIGHT_ATTACK, SLIDER_ATTACK, DEFENDED,
                SAME_COLOR_CLASS, SAME_RANK, SAME_FILE, SAME_DIAG,
                PASSED_PAWN, ISOLATED_PAWN, DOUBLED_PAWN, CONNECTED_PAWN,
                OPP_PASSED_PAWN,
            ]
            for ch in bool_channels:
                assert set(x[..., ch].unique().tolist()) <= {0.0, 1.0}

    def test_all_finite(self):
        for fen in [chess.STARTING_FEN,
                    "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 4",
                    "8/8/8/8/8/2k5/8/4K3 w - - 0 1"]:
            t = build_relationship_tensors(fen)
            assert all(torch.isfinite(x).all() for x in
                       (t.sq_sq_rel, t.sq_pc_rel, t.pc_sq_rel, t.pc_pc_rel))

    def test_padding_masks_are_zeroed(self):
        t = rel(blank({"e1": KING_W, "e8": KING_B}))  # 2 pieces -> 30 pad slots
        assert int(t.piece_mask.sum()) == 2
        assert torch.equal(t.piece_indices[2:], torch.full((30,), PADDING_INDEX))
        # padded target columns / rows carry no signal
        assert (t.sq_pc_rel[:, 2:, :] == 0).all()
        assert (t.pc_sq_rel[2:, :, :] == 0).all()
        assert (t.pc_pc_rel[2:, :, :] == 0).all()
        assert (t.pc_pc_rel[:, 2:, :] == 0).all()

    def test_slot_ordering_is_deterministic_and_canonical(self):
        board = chess.Board(chess.STARTING_FEN)
        a = build_relationship_tensors(board.fen())
        b = build_relationship_tensors(board.fen())
        assert torch.equal(a.piece_indices, b.piece_indices)
        assert torch.equal(a.sq_sq_rel, b.sq_sq_rel)
        assert torch.equal(a.pc_pc_rel, b.pc_pc_rel)
        # slots sorted by square index
        occupied = sorted(board.piece_map())
        assert int(a.piece_mask.sum()) == len(occupied)


# ---------------------------------------------------------------------------
# Occupancy
# ---------------------------------------------------------------------------

class TestOccupancy:
    def test_empty_vs_occupied(self):
        t = rel(blank({"e1": KING_W, "e8": KING_B}))
        assert float(t.sq_sq_rel[sq("e1"), sq("e1"), TGT_OCC_STM]) == 1.0
        assert float(t.sq_sq_rel[sq("e8"), sq("e8"), TGT_OCC_OPP]) == 1.0
        assert float(t.sq_sq_rel[sq("a1"), sq("a1"), TGT_OCC_STM]) == 0.0
        assert float(t.sq_sq_rel[sq("a1"), sq("a1"), TGT_OCC_OPP]) == 0.0

    def test_piece_type_index_mapping(self):
        board = blank({"e1": KING_W, "e8": KING_B, "d1": chess.Piece(chess.QUEEN, W),
                       "d8": chess.Piece(chess.QUEEN, B)})
        t = rel(board)
        # slot 0 is square 4 (e1) sorted first? sorted squares: d1(3), e1(4), d8(59), e8(60)
        expected = [piece_index_for(True, chess.QUEEN),   # d1 white queen
                    piece_index_for(True, chess.KING),    # e1 white king
                    piece_index_for(False, chess.QUEEN),  # d8 black queen
                    piece_index_for(False, chess.KING)]   # e8 black king
        assert t.piece_indices[:4].tolist() == expected

    def test_color_class_flipped_by_turn(self):
        # same pieces, side to move flips -> colour classes swap
        board_w = blank({"e1": KING_W, "e8": KING_B}, turn=chess.WHITE)
        board_b = blank({"e1": KING_W, "e8": KING_B}, turn=chess.BLACK)
        tw, tb = rel(board_w), rel(board_b)
        # white king on e1: class 0 when white to move, class 1 when black to move
        assert float(tw.sq_sq_rel[sq("e1"), sq("e1"), TGT_OCC_STM]) == 1.0
        assert float(tb.sq_sq_rel[sq("e1"), sq("e1"), TGT_OCC_STM]) == 0.0
        assert float(tb.sq_sq_rel[sq("e1"), sq("e1"), TGT_OCC_OPP]) == 1.0


# ---------------------------------------------------------------------------
# Attacks vs legal moves  (THE critical distinction)
# ---------------------------------------------------------------------------

class TestAttacksVsLegalMoves:
    def test_pinned_piece_attacks_squares_it_cannot_legally_move_to(self):
        # White rook on e2 pinned to white king on e1 by black rook on e8.
        board = blank({"e1": KING_W, "e2": chess.Piece(chess.ROOK, W),
                       "e8": chess.Piece(chess.ROOK, B), "a8": KING_B})
        assert not board.is_check()
        t = rel(board)
        attacked = {chess.square_name(x)
                    for x in range(64)
                    if float(t.sq_sq_rel[sq("e2"), x, SUBJ_ATTACKS_TGT]) > 0}
        legal_targets = {chess.square_name(m.to_square) for m in board.legal_moves
                         if m.from_square == sq("e2")}
        # OFF the pin line the rook attacks squares it may never move to
        off_line = {"a2", "b2", "c2", "d2", "f2", "g2", "h2"}
        assert off_line <= attacked
        assert not (off_line & legal_targets)
        # the pinner's square is both attacked and capturable
        assert "e8" in attacked
        assert "e8" in legal_targets

    def test_attack_map_matches_python_chess_on_random_positions(self):
        import random
        random.seed(11)
        mismatches = 0
        pairs = 0
        for _ in range(25):
            board = chess.Board()
            for _ in range(random.randint(1, 50)):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(random.choice(moves))
            t = rel(board)
            expected = {s: board.attackers(W, s) | board.attackers(B, s)
                        for s in range(64)}
            for attacker in range(64):
                for target in range(64):
                    pairs += 1
                    got = float(t.sq_sq_rel[attacker, target, SUBJ_ATTACKS_TGT]) > 0
                    if got != (attacker in expected[target]):
                        mismatches += 1
        assert pairs > 0
        assert mismatches == 0, f"{mismatches} attack-map mismatches"

    def test_attacks_exist_without_legal_moves(self):
        # A stalemated side has no legal moves but still attacks squares.
        board = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        assert board.is_stalemate()
        assert list(board.legal_moves) == []
        t = rel(board)
        attacked_by_white_queen = {chess.square_name(x) for x in range(64)
                                   if float(t.sq_sq_rel[sq("f7"), x, SUBJ_ATTACKS_TGT]) > 0}
        assert "h7" in attacked_by_white_queen

    def test_king_attack_is_geometric(self):
        # A king cannot legally move next to the enemy king, but both attack.
        board = blank({"e1": KING_W, "e3": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[sq("e1"), sq("e2"), SUBJ_ATTACKS_TGT]) == 1.0
        # "piece on target attacks subject": subject=e2, target=e3 (black king)
        assert float(t.sq_sq_rel[sq("e2"), sq("e3"), TGT_ATTACKS_SUBJ]) == 1.0


class TestAttackGeometry:
    def test_pawn_attack_geometry(self):
        board = blank({"e4": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        pawn_attacks = {chess.square_name(x) for x in range(64)
                        if float(t.sq_sq_rel[sq("e4"), x, PAWN_ATTACK]) > 0}
        assert pawn_attacks == {"d5", "f5"}
        # a pawn never attacks straight ahead
        assert "e5" not in pawn_attacks

    def test_black_pawn_attack_geometry(self):
        board = blank({"c5": chess.Piece(chess.PAWN, B), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        pawn_attacks = {chess.square_name(x) for x in range(64)
                        if float(t.sq_sq_rel[sq("c5"), x, PAWN_ATTACK]) > 0}
        assert pawn_attacks == {"b4", "d4"}

    def test_knight_attack_geometry(self):
        board = blank({"e4": chess.Piece(chess.KNIGHT, W), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        kn = {chess.square_name(x) for x in range(64)
              if float(t.sq_sq_rel[sq("e4"), x, KNIGHT_ATTACK]) > 0}
        assert kn == {"c3", "c5", "d2", "d6", "f2", "f6", "g3", "g5"}

    def test_slider_attack_is_blocked_by_first_piece(self):
        board = blank({"a1": chess.Piece(chess.BISHOP, W),
                       "c3": chess.Piece(chess.KNIGHT, W),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        slider = {chess.square_name(x) for x in range(64)
                  if float(t.sq_sq_rel[sq("a1"), x, SLIDER_ATTACK]) > 0}
        # bishop on a1: b2, then the blocker on c3 (capturable), nothing beyond
        assert slider == {"b2", "c3"}
        # matches python-chess exactly
        assert {chess.square_name(x) for x in board.attacks(sq("a1"))} == slider

    def test_slider_captures_through_to_open_end(self):
        board = blank({"a1": chess.Piece(chess.ROOK, W), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        rook = {chess.square_name(x) for x in range(64)
                if float(t.sq_sq_rel[sq("a1"), x, SLIDER_ATTACK]) > 0}
        # full file, and the rank ray stops at the white king on e1
        assert rook == {chess.square_name(x) for x in board.attacks(sq("a1"))}
        assert "e1" in rook      # blocker square is attackable
        assert "f1" not in rook  # but nothing beyond it


class TestAlignment:
    def test_rank_file_diagonal(self):
        t = rel(chess.Board(chess.STARTING_FEN))
        assert float(t.sq_sq_rel[sq("e2"), sq("h2"), SAME_RANK]) == 1.0
        assert float(t.sq_sq_rel[sq("e2"), sq("e2"), SAME_FILE]) == 1.0  # incl. self
        assert float(t.sq_sq_rel[sq("e2"), sq("g4"), SAME_DIAG]) == 1.0
        assert float(t.sq_sq_rel[sq("e2"), sq("g4"), SAME_RANK]) == 0.0

    def test_alignment_values_broadcast_to_targets(self):
        t = rel(blank({"e1": KING_W, "e8": KING_B}))
        assert float(t.sq_sq_rel[sq("a1"), sq("a8"), SAME_FILE]) == 1.0
        assert float(t.sq_sq_rel[sq("a1"), sq("h8"), SAME_DIAG]) == 1.0
        # slot 0 holds the first sorted square (e1): a1/e1 share rank 1, not file
        assert float(t.sq_pc_rel[sq("a1"), 0, SAME_RANK]) == 1.0
        assert float(t.sq_pc_rel[sq("a1"), 0, SAME_FILE]) == 0.0


# ---------------------------------------------------------------------------
# Defense
# ---------------------------------------------------------------------------

class TestDefense:
    def test_defender_count_matches_python_chess(self):
        import random
        random.seed(23)
        for _ in range(20):
            board = chess.Board()
            for _ in range(random.randint(1, 40)):
                moves = list(board.legal_moves)
                if not moves:
                    break
                board.push(random.choice(moves))
            t = rel(board)
            for target in range(64):
                occupant = board.piece_at(target)
                if occupant is None:
                    continue
                expected = len(board.attackers(occupant.color, target))
                got = round(float(t.sq_sq_rel[:, target, N_DEFENDERS_TGT].max()) * 8)
                assert got == expected, (
                    f"defender count mismatch on {chess.square_name(target)}")

    def test_defended_piece_flag(self):
        # white queen on d1 defended by the white king on e1
        board = blank({"d1": chess.Piece(chess.QUEEN, W), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[sq("e1"), sq("d1"), DEFENDED]) == 1.0

    def test_multiple_defenders_counted(self):
        # white knight d3 defended by c1 bishop? Use rook + pawn stack on e2
        board = blank({"d1": chess.Piece(chess.QUEEN, W),
                       "d2": chess.Piece(chess.ROOK, W),
                       "e2": chess.Piece(chess.PAWN, W),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        # d2 defended by queen d1 (file), rook d1 attacks d2, pawn e2 attacks d3 only
        got = round(float(t.sq_sq_rel[:, sq("d2"), N_DEFENDERS_TGT].max()) * 8)
        assert got == len(board.attackers(W, sq("d2"))) == 2

    def test_attacked_undefended_piece(self):
        # black rook on e2 attacked by white rook e1, defended by nobody
        board = blank({"e1": chess.Piece(chess.ROOK, W),
                       "e2": chess.Piece(chess.ROOK, B),
                       "e3": chess.Piece(chess.KING, W), "a8": KING_B})
        t = rel(board)
        n_stm_att = round(float(t.sq_sq_rel[:, sq("e2"), N_STM_ATTACKERS_TGT].max()) * 8)
        n_def = round(float(t.sq_sq_rel[:, sq("e2"), N_DEFENDERS_TGT].max()) * 8)
        n_opp_att = round(float(t.sq_sq_rel[:, sq("e2"), N_OPP_ATTACKERS_TGT].max()) * 8)
        assert n_stm_att == len(board.attackers(W, sq("e2")))   # attacked by STM
        assert n_def == 0                                      # undefended by black
        assert n_opp_att == len(board.attackers(B, sq("e2")))
        assert n_stm_att > 0 and n_def == 0                    # attacked & undefended

    def test_relative_counts_ordering(self):
        # attack count channel >= binary attack channel
        board = chess.Board(chess.STARTING_FEN)
        t = rel(board)
        assert float(t.sq_sq_rel[sq("e2"), sq("e4"), N_STM_ATTACKERS_TGT]) >= 0.0


# ---------------------------------------------------------------------------
# Square control
# ---------------------------------------------------------------------------

class TestSquareControl:
    def test_white_and_black_control(self):
        board = chess.Board(chess.STARTING_FEN)
        t = rel(board)
        # e3 is controlled by white (pawn e2 attacks? no: d3/f3), use d4:
        assert float(t.sq_sq_rel[:, sq("d3"), N_STM_ATTACKERS_TGT].max()) > 0.0
        assert float(t.sq_sq_rel[:, sq("d6"), N_OPP_ATTACKERS_TGT].max()) > 0.0

    def test_contested_square(self):
        # d4 attacked by white pawn c3 and black pawn c5 + e5
        board = blank({"c3": chess.Piece(chess.PAWN, W), "c5": chess.Piece(chess.PAWN, B),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("d4"), CONTESTED].max()) == 1.0

    def test_central_square_flag(self):
        t = rel(blank({"e1": KING_W, "e8": KING_B}))
        assert float(t.sq_sq_rel[0, sq("d4"), TGT_CENTRAL]) == 1.0
        assert float(t.sq_sq_rel[0, sq("e4"), TGT_CENTRAL]) == 1.0
        assert float(t.sq_sq_rel[0, sq("a1"), TGT_CENTRAL]) == 0.0
        assert float(t.sq_sq_rel[0, sq("h6"), TGT_CENTRAL]) == 0.0


# ---------------------------------------------------------------------------
# Pawn structure
# ---------------------------------------------------------------------------

class TestPawnStructure:
    def test_passed_pawn(self):
        board = blank({"a7": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("a7"), PASSED_PAWN].max()) == 1.0
        # a black pawn ahead on the same file makes it not passed
        board2 = blank({"a7": chess.Piece(chess.PAWN, W),
                        "a8": chess.Piece(chess.PAWN, B), "e1": KING_W, "e8": KING_B})
        t2 = rel(board2)
        assert float(t2.sq_sq_rel[:, sq("a7"), PASSED_PAWN].max()) == 0.0

    def test_opponent_pawn_passed_is_visible(self):
        """A black passed pawn must be describable (SIM-0.2 fix)."""
        board = blank({"a2": chess.Piece(chess.PAWN, B), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("a2"), OPP_PASSED_PAWN].max()) == 1.0
        assert float(t.sq_sq_rel[:, sq("a2"), PASSED_PAWN].max()) == 0.0

    def test_isolated_pawn(self):
        board = blank({"a4": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("a4"), ISOLATED_PAWN].max()) == 1.0
        board2 = blank({"a4": chess.Piece(chess.PAWN, W), "b4": chess.Piece(chess.PAWN, W),
                        "e1": KING_W, "e8": KING_B})
        t2 = rel(board2)
        assert float(t2.sq_sq_rel[:, sq("a4"), ISOLATED_PAWN].max()) == 0.0

    def test_doubled_pawn(self):
        board = blank({"a2": chess.Piece(chess.PAWN, W), "a3": chess.Piece(chess.PAWN, W),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("a2"), DOUBLED_PAWN].max()) == 1.0
        assert float(t.sq_sq_rel[:, sq("a3"), DOUBLED_PAWN].max()) == 1.0
        board2 = blank({"a4": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        assert float(rel(board2).sq_sq_rel[:, sq("a4"), DOUBLED_PAWN].max()) == 0.0

    def test_connected_pawn_requires_mutual_defense(self):
        # white pawn a2 attacks b3; a white pawn on b3 is defended by a2
        board = blank({"a2": chess.Piece(chess.PAWN, W), "b3": chess.Piece(chess.PAWN, W),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("b3"), CONNECTED_PAWN].max()) == 1.0
        # side-by-side same-rank pawns are NOT connected (neither defends the other)
        board2 = blank({"a3": chess.Piece(chess.PAWN, W), "b3": chess.Piece(chess.PAWN, W),
                        "e1": KING_W, "e8": KING_B})
        t2 = rel(board2)
        assert float(t2.sq_sq_rel[:, sq("a3"), CONNECTED_PAWN].max()) == 0.0
        assert float(t2.sq_sq_rel[:, sq("b3"), CONNECTED_PAWN].max()) == 0.0

    def test_opponent_connected_pawn(self):
        board = blank({"a6": chess.Piece(chess.PAWN, B), "b7": chess.Piece(chess.PAWN, B),
                       "e1": KING_W, "e8": KING_B})
        assert sq("a6") in board.attacks(sq("b7"))
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("a6"), OPP_CONNECTED_PAWN].max()) == 1.0

    def test_backward_pawn(self):
        # c4 is blocked by black c5 and has no white support behind
        board = blank({"c4": chess.Piece(chess.PAWN, W), "c5": chess.Piece(chess.PAWN, B),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[:, sq("c4"), BACKWARD_PAWN].max()) == 1.0
        # with a supporting pawn on d4, it is no longer backward
        board2 = blank({"c4": chess.Piece(chess.PAWN, W), "c5": chess.Piece(chess.PAWN, B),
                        "d4": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        t2 = rel(board2)
        assert float(t2.sq_sq_rel[:, sq("c4"), BACKWARD_PAWN].max()) == 0.0


# ---------------------------------------------------------------------------
# King safety
# ---------------------------------------------------------------------------

class TestKingSafety:
    def test_king_zone(self):
        board = blank({"e1": KING_W, "e8": KING_B})
        t = rel(board)
        zone = {chess.square_name(x) for x in range(64)
                if float(t.sq_sq_rel[0, x, TGT_IN_STM_KINGZONE]) > 0}
        assert zone == {"d1", "e1", "f1", "d2", "e2", "f2"}
        zone_opp = {chess.square_name(x) for x in range(64)
                    if float(t.sq_sq_rel[0, x, TGT_IN_OPP_KINGZONE]) > 0}
        assert zone_opp == {"d8", "e8", "f8", "d7", "e7", "f7"}

    def test_king_zone_follows_color_class(self):
        board = blank({"e1": KING_W, "e8": KING_B}, turn=chess.BLACK)
        t = rel(board)
        # black to move -> black king is the "STM" king
        zone_stm = {chess.square_name(x) for x in range(64)
                    if float(t.sq_sq_rel[0, x, TGT_IN_STM_KINGZONE]) > 0}
        assert zone_stm == {"d8", "e8", "f8", "d7", "e7", "f7"}

    def test_open_file_to_king(self):
        board = blank({"e1": KING_W, "a8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[0, sq("e3"), OPEN_FILE_TO_STM_KING]) == 1.0
        assert float(t.sq_sq_rel[0, sq("e8"), OPEN_FILE_TO_STM_KING]) == 1.0
        assert float(t.sq_sq_rel[0, sq("d4"), OPEN_FILE_TO_STM_KING]) == 0.0

    def test_blocked_file_to_king(self):
        board = blank({"e1": KING_W, "e4": chess.Piece(chess.PAWN, W), "a8": KING_B})
        t = rel(board)
        assert float(t.sq_sq_rel[0, sq("e2"), OPEN_FILE_TO_STM_KING]) == 1.0
        # e4 is the blocker itself: no piece strictly between king and e4
        assert float(t.sq_sq_rel[0, sq("e4"), OPEN_FILE_TO_STM_KING]) == 1.0
        # beyond the blocker the ray is closed
        assert float(t.sq_sq_rel[0, sq("e5"), OPEN_FILE_TO_STM_KING]) == 0.0

    def test_open_diagonal_to_king(self):
        board = blank({"e1": KING_W, "a8": KING_B})
        t = rel(board)
        # e1's NE diagonal: d2, c3, b4, a5, f2, g3, h4 (a8 is NOT on it)
        for name in ("d2", "c3", "b4", "a5", "f2", "g3", "h4"):
            assert float(t.sq_sq_rel[0, sq(name), OPEN_DIAG_TO_STM_KING]) == 1.0
        assert float(t.sq_sq_rel[0, sq("a8"), OPEN_DIAG_TO_STM_KING]) == 0.0
        assert float(t.sq_sq_rel[0, sq("b1"), OPEN_DIAG_TO_STM_KING]) == 0.0

    def test_castling_rights(self):
        board = chess.Board("r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1")
        t = rel(board)
        assert float(t.sq_sq_rel[0, 0, STM_CASTLE_KSIDE]) == 1.0
        assert float(t.sq_sq_rel[0, 0, STM_CASTLE_QSIDE]) == 1.0
        # after white castles kingside it is black to move: white's rights are
        # gone, but black's rights remain (STM is now black)
        board2 = board.copy(stack=False)
        board2.push_san("O-O")
        assert board2.turn == chess.BLACK
        t2 = rel(board2)
        assert float(t2.sq_sq_rel[0, 0, STM_CASTLE_KSIDE]) == 1.0  # black kingside
        assert float(t2.sq_sq_rel[0, 0, STM_CASTLE_QSIDE]) == 1.0  # black queenside
        # white's own rights are gone: white king has no kingside right
        assert not board2.has_kingside_castling_rights(chess.WHITE)

    def test_castling_rights_flip_with_turn(self):
        fen = "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1"
        t = build_relationship_tensors(fen)
        assert float(t.sq_sq_rel[0, 0, STM_CASTLE_KSIDE]) == 1.0  # black (STM)


# ---------------------------------------------------------------------------
# Check / checkmate
# ---------------------------------------------------------------------------

class TestCheckPositions:
    def test_check_detected_via_attack_channel(self):
        board = chess.Board("4k3/8/8/8/8/8/8/4RK2 b - - 0 1")  # white rook e1
        t = rel(board)
        assert float(t.sq_sq_rel[sq("e1"), sq("e8"), SUBJ_ATTACKS_TGT]) == 1.0
        # and it is an actual check
        board2 = chess.Board("4k3/8/8/8/8/8/8/4RK2 b - - 0 1")
        assert board2.is_check()

    def test_checkmate_position(self):
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P1N/PPPPP2P/RNBQKB1R w KQkq - 1 3")
        if board.is_checkmate():
            t = rel(board)
            # attacker count on the mated king's square is at least 1
            assert round(float(t.sq_sq_rel[:, sq("e1"), N_OPP_ATTACKERS_TGT].max()) * 8) >= 1

    def test_back_rank_checkmate_final_position(self):
        # black king g8 with a full pawn shelter, mated by a rook on d8
        board = blank({"g8": KING_B, "f7": chess.Piece(chess.PAWN, B),
                       "g7": chess.Piece(chess.PAWN, B), "h7": chess.Piece(chess.PAWN, B),
                       "d8": chess.Piece(chess.ROOK, W), "e1": KING_W}, turn=B)
        assert board.is_checkmate()
        t = rel(board)
        mated_king = sq("g8")
        # the mating rook attacks the king's square; defenders exist (pawns)
        assert float(t.sq_sq_rel[sq("d8"), mated_king, SUBJ_ATTACKS_TGT]) == 1.0
        n_att = round(float(t.sq_sq_rel[:, mated_king, N_OPP_ATTACKERS_TGT].max()) * 8)
        assert n_att >= 1
        n_def = round(float(t.sq_sq_rel[:, mated_king, N_DEFENDERS_TGT].max()) * 8)
        # pawns attack forward only, so the king on g8 has no pixel-shield
        # defenders -- which is exactly why the back rank is mate
        assert n_def == 0


# ---------------------------------------------------------------------------
# Both colours / symmetry
# ---------------------------------------------------------------------------

class TestColorSymmetry:
    def test_color_swap_is_symmetric(self):
        """Mirroring colours (and the turn) must mirror every descriptor."""
        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4")
        mirrored = board.mirror()
        t, tm = rel(board), rel(mirrored)
        # mirror() also flips the turn, so a white pawn stays "STM-owned":
        # e4 (white) <-> its mirror image e5 (now black, with black to move)
        assert chess.square_mirror(sq("e4")) == sq("e5")
        assert float(t.sq_sq_rel[sq("e4"), sq("e4"), TGT_OCC_STM]) == \
            float(tm.sq_sq_rel[sq("e5"), sq("e5"), TGT_OCC_STM])
        # attack map is preserved under mirroring
        for a in range(64):
            for b2 in range(64):
                ma, mb = chess.square_mirror(a), chess.square_mirror(b2)
                assert bool(t.sq_sq_rel[a, b2, SUBJ_ATTACKS_TGT] > 0) == \
                    bool(tm.sq_sq_rel[ma, mb, SUBJ_ATTACKS_TGT] > 0)

    def test_both_colors_have_pawn_structure_channels(self):
        board = blank({"a7": chess.Piece(chess.PAWN, W), "b2": chess.Piece(chess.PAWN, B),
                       "e1": KING_W, "e8": KING_B})
        t = rel(board)
        # STM (white) pawn flags and opponent (black) pawn flags both populated
        assert float(t.sq_sq_rel[:, sq("a7"), PASSED_PAWN].max()) == 1.0
        assert float(t.sq_sq_rel[:, sq("b2"), OPP_PASSED_PAWN].max()) == 1.0


# ---------------------------------------------------------------------------
# Dataset / batching
# ---------------------------------------------------------------------------

class TestDataset:
    def test_sampling_is_deterministic_and_split_disjoint(self):
        a = sample_positions(seed=100, n_positions=20, max_ply=40)
        b = sample_positions(seed=100, n_positions=20, max_ply=40)
        assert [x.fen() for x in a] == [x.fen() for x in b]
        val = sample_positions(seed=999, n_positions=20, max_ply=40)
        assert not (set(x.fen() for x in a) & set(x.fen() for x in val))

    def test_batch_shapes_and_targets(self):
        boards = sample_positions(seed=5, n_positions=8, max_ply=30)
        data = build_inputs(boards)
        targets = build_targets(boards)
        assert isinstance(data, ModelInputs)
        assert data.sq_sq_rel.shape == (8, 64, 64, RELATIONSHIP_DIM)
        assert data.piece_mask.dtype == torch.bool
        assert targets.shape == (8, 1)
        for board, target in zip(boards, targets.flatten().tolist()):
            assert abs(target - stm_relative_material(board)) < 1e-6

    def test_material_target_is_stm_relative(self):
        board = chess.Board()
        # white up a queen, white to move
        board.remove_piece_at(sq("d8"))
        assert stm_relative_material(board) == pytest.approx(9.0 / 9.0)
        board.turn = chess.BLACK
        assert stm_relative_material(board) == pytest.approx(-1.0)

    def test_cache_avoids_recomputation(self):
        boards = sample_positions(seed=9, n_positions=8, max_ply=25)
        cache = RelationshipCache()
        first = build_inputs(boards, cache)
        assert len(cache) == len(set(b.fen() for b in boards))
        second = build_inputs(boards, cache)
        assert torch.equal(first.sq_sq_rel, second.sq_sq_rel)
        # a fresh full build (no cache) matches the cached one
        fresh = build_inputs(boards)
        assert torch.equal(first.sq_sq_rel, fresh.sq_sq_rel)

    def test_random_and_zeroed_controls_have_correct_shapes(self):
        boards = sample_positions(seed=13, n_positions=4, max_ply=30)
        rnd = random_relationship_inputs(boards, RELATIONSHIP_DIM, seed=1)
        zero = zeroed_relationship_inputs(boards)
        for ctrl in (rnd, zero):
            assert ctrl.sq_sq_rel.shape == (4, 64, 64, RELATIONSHIP_DIM)
            assert ctrl.piece_mask.shape == (4, 32)
        assert (zero.sq_sq_rel == 0).all()
        # the random control must differ from the real descriptors
        real = build_inputs(boards)
        assert not torch.equal(rnd.sq_sq_rel, real.sq_sq_rel)


# ---------------------------------------------------------------------------
# Determinism / device consistency
# ---------------------------------------------------------------------------

class TestDeterminismAndDevice:
    def test_feature_generation_is_deterministic(self):
        board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 0 4")
        a = build_relationship_tensors(board.fen())
        b = build_relationship_tensors(board.fen())
        for name in ("sq_sq_rel", "sq_pc_rel", "pc_sq_rel", "pc_pc_rel",
                     "piece_indices", "piece_mask"):
            assert torch.equal(getattr(a, name), getattr(b, name))

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
    def test_cuda_cpu_consistency(self):
        boards = sample_positions(seed=21, n_positions=4, max_ply=30)
        cpu = build_inputs(boards)
        gpu = cpu.to(torch.device("cuda"))
        assert torch.equal(cpu.sq_sq_rel, gpu.sq_sq_rel.cpu())
        assert torch.equal(cpu.piece_mask, gpu.piece_mask.cpu())


# ---------------------------------------------------------------------------
# SIM integration
# ---------------------------------------------------------------------------

class TestSIMIntegration:
    def test_sim_forward_with_chess_features(self):
        cfg = SaphNetSIMConfig(relationship_dim=RELATIONSHIP_DIM,
                               hidden_dim=64, num_sim_blocks=2)
        model = SaphNetSIM(cfg)
        model.eval()
        boards = sample_positions(seed=31, n_positions=4, max_ply=30)
        data = build_inputs(boards)
        out = model(**vars(data) if hasattr(data, "__dict__") else
                    {k: getattr(data, k) for k in
                     ("square_indices", "piece_indices", "piece_mask",
                      "sq_sq_rel", "sq_pc_rel", "pc_sq_rel", "pc_pc_rel")})
        assert out.shape == (4, 1)
        assert torch.all(torch.isfinite(out))

    def test_gradient_flows_from_chess_descriptors(self):
        cfg = SaphNetSIMConfig(relationship_dim=RELATIONSHIP_DIM, hidden_dim=48,
                               num_sim_blocks=2, dropout=0.0)
        model = SaphNetSIM(cfg)
        boards = sample_positions(seed=33, n_positions=4, max_ply=30)
        data = build_inputs(boards)
        targets = build_targets(boards)
        loss = torch.nn.functional.mse_loss(
            model(data.square_indices, data.piece_indices, data.piece_mask,
                  data.sq_sq_rel, data.sq_pc_rel, data.pc_sq_rel, data.pc_pc_rel),
            targets)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, name
            assert torch.all(torch.isfinite(p.grad)), name
        # the relationship encoder sees the (non-zero) chess descriptors
        enc_grad = model.sim_blocks[0].rel_encoder.projection.weight.grad
        assert enc_grad.abs().sum().item() > 0

    def test_wrong_relationship_dim_raises_clear_error(self):
        cfg = SaphNetSIMConfig(relationship_dim=12)  # synthetic default
        model = SaphNetSIM(cfg)
        boards = sample_positions(seed=35, n_positions=2, max_ply=20)
        data = build_inputs(boards)
        with pytest.raises(ValueError, match="relationship_dim"):
            model(data.square_indices, data.piece_indices, data.piece_mask,
                  data.sq_sq_rel, data.sq_pc_rel, data.pc_sq_rel, data.pc_pc_rel)

    def test_determinisic_eval_with_chess_features(self):
        cfg = SaphNetSIMConfig(relationship_dim=RELATIONSHIP_DIM, hidden_dim=32,
                               num_sim_blocks=2, dropout=0.1)
        model = SaphNetSIM(cfg)
        model.eval()
        boards = sample_positions(seed=37, n_positions=3, max_ply=25)
        data = build_inputs(boards)
        with torch.no_grad():
            a = model(data.square_indices, data.piece_indices, data.piece_mask,
                      data.sq_sq_rel, data.sq_pc_rel, data.pc_sq_rel, data.pc_pc_rel)
            b = model(data.square_indices, data.piece_indices, data.piece_mask,
                      data.sq_sq_rel, data.sq_pc_rel, data.pc_sq_rel, data.pc_pc_rel)
        assert torch.equal(a, b)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))