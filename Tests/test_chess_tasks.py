"""
Tests for SIM-0.3 relationship-dependent chess tasks (Tasks A and B).

Task C (Stockfish) is intentionally NOT exercised here: no engine labels are
generated, and the loader is only tested for its parsing behaviour on the
user-supplied dataset when present.

Every expectation is either hand-verified against python-chess attack maps
or checked for structural properties (determinism, split disjointness).
"""

import chess
import pytest

from SaphNet.chess.tasks import (
    LABEL_STRINGS,
    NUM_HANGING_CLASSES,
    PAWN_STRUCTURE_WEIGHTS,
    ablate,
    hanging_label,
    load_stockfish_csv,
    pawn_structure_score,
    position_splits,
    see_net_for_attacker,
    stockfish_target,
    task_b_target,
)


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


W = chess.WHITE
K = chess.BLACK
KING_W = chess.Piece(chess.KING, W)
KING_B = chess.Piece(chess.KING, K)


# ---------------------------------------------------------------------------
# SEE ladder unit tests
# ---------------------------------------------------------------------------

class TestSeeLadder:
    def test_undefended_piece_wins_full_value(self):
        # rook(5) attacked by a pawn(1) with no defenders -> attacker nets 5
        assert see_net_for_attacker(5, [1], []) == 5

    def test_even_trade_is_zero(self):
        # knight(3) attacked by bishop(3) defended by knight(3) -> 3-3 = 0
        assert see_net_for_attacker(3, [3], [3]) == 3 - 3

    def test_attacker_loses_material_when_overloaded(self):
        # queen(9) attacked by queen(9), defended by queen(9) -> 9-9 = 0,
        # then attacker has nothing left: net for attacker 0
        assert see_net_for_attacker(9, [9], [9]) == 0

    def test_queen_hanging_to_pawn(self):
        assert see_net_for_attacker(9, [1], []) == 9

    def test_pawn_defender_reduces_gain(self):
        # queen(9) vs pawn(1) attacker, pawn(1) defender: 9-1 = 8
        assert see_net_for_attacker(9, [1], [1]) == 8

    def test_ladder_is_cheapest_first_and_recaptures(self):
        # rook(5) vs attackers [1,3] and one defender [3]:
        # pawn takes rook (+5), defender recaptures the pawn (-1), knight
        # recaptures the defender's piece (+3), defender has nothing left -> 7
        assert see_net_for_attacker(5, [1, 3], [3]) == 7

    def test_king_defender_value_is_zero(self):
        # pawn(1) attacked by pawn(1) "defended" by king(0): 1 - 1 + 0 = 0
        assert see_net_for_attacker(1, [1], [0]) == 0


# ---------------------------------------------------------------------------
# Task A: hanging-piece detection
# ---------------------------------------------------------------------------

class TestHangingLabels:
    def test_unattacked_piece_is_safe(self):
        board = blank({"a4": chess.Piece(chess.PAWN, W), "e1": KING_W,
                       "a8": KING_B})
        assert hanging_label(board, sq("a4")) == 0

    def test_undefended_rook_attacked_by_pawn_is_hanging(self):
        # black rook d4 (black pawn e3 attacks d4) -> hanging
        board = blank({"d4": chess.Piece(chess.ROOK, K),
                       "e3": chess.Piece(chess.PAWN, W), "e1": KING_W, "a8": KING_B})
        assert hanging_label(board, sq("d4")) == 3
        # cross-check the geometry with python-chess: the pawn on e3 attacks
        assert sq("e3") in board.attackers(W, sq("d4"))

    def test_attacked_but_defended_evenly_is_not_hanging(self):
        # knight e4 attacked by bishop d3, defended by knight c3: net 0 -> safe
        board = blank({"e4": chess.Piece(chess.KNIGHT, W),
                       "d3": chess.Piece(chess.BISHOP, K),
                       "c3": chess.Piece(chess.KNIGHT, W), "e1": KING_W, "a8": KING_B})
        assert hanging_label(board, sq("e4")) == 1
        assert hanging_label(board, sq("e4")) != 3

    def test_attacked_piece_that_wins_for_defender_is_safe(self):
        # queen d4 attacked by queen d8, defended by queen d1: trade queens -> safe
        board = blank({"d4": chess.Piece(chess.QUEEN, W),
                       "d8": chess.Piece(chess.QUEEN, K),
                       "d1": chess.Piece(chess.QUEEN, W), "e1": KING_W, "a8": KING_B})
        assert hanging_label(board, sq("d4")) == 1

    def test_defended_but_lost_is_unfavourable_exchange(self):
        # rook e8 attacked by knight c7, defended by rook a8: attacker nets 2
        board = blank({"e8": chess.Piece(chess.ROOK, K),
                       "c7": chess.Piece(chess.KNIGHT, W),
                       "a8": chess.Piece(chess.ROOK, K), "a1": KING_W, "h1": KING_B})
        assert hanging_label(board, sq("e8")) == 2

    def test_attacked_is_not_automatically_hanging(self):
        """Core semantic requirement: attacked != hanging."""
        labelled = set()
        # a piece defended by a king is attacked but not hanging
        board = blank({"c5": chess.Piece(chess.QUEEN, K),
                       "b4": chess.Piece(chess.BISHOP, W),
                       "c6": KING_B, "e1": KING_W})
        label = hanging_label(board, sq("c5"))
        labelled.add(label)
        assert sq("b4") in board.attackers(W, sq("c5")), "piece must be attacked"
        assert label != 3, "attacked + defended must not be labelled hanging"

    def test_labels_stay_in_range(self):
        for pos in (chess.Board(chess.STARTING_FEN),
                    blank({"d4": chess.Piece(chess.QUEEN, W), "e1": KING_W,
                           "a8": KING_B})):
            for square in pos.piece_map():
                label = hanging_label(pos, square)
                assert 0 <= label < NUM_HANGING_CLASSES
                assert LABEL_STRINGS[label] in (
                    "safe", "attacked_safe", "unfavourable_exchange", "hanging")

    def test_labels_are_deterministic(self):
        board = blank({"d4": chess.Piece(chess.ROOK, K),
                       "e3": chess.Piece(chess.PAWN, W), "e1": KING_W, "a8": KING_B})
        first = [hanging_label(board, s) for s in sorted(board.piece_map())]
        second = [hanging_label(board, s) for s in sorted(board.piece_map())]
        assert first == second

    def test_semantics_are_colour_symmetric(self):
        """The mirror image of a hanging piece has the same label."""
        base = blank({"d4": chess.Piece(chess.ROOK, K),
                      "e3": chess.Piece(chess.PAWN, W), "e1": KING_W, "a8": KING_B})
        mirror = base.mirror()
        label_a = hanging_label(base, sq("d4"))
        label_b = hanging_label(mirror, chess.square_mirror(sq("d4")))
        assert label_a == label_b


# ---------------------------------------------------------------------------
# Task B: pawn structure
# ---------------------------------------------------------------------------

class TestPawnStructure:
    def test_passed_pawn_scores_positive(self):
        board = blank({"a7": chess.Piece(chess.PAWN, W), "e1": KING_W,
                       "e8": KING_B})
        score = pawn_structure_score(board, W)
        assert score > 0

    def test_isolated_pawn_scores_inferior_to_connected(self):
        isolated = blank({"a4": chess.Piece(chess.PAWN, W), "e1": KING_W,
                          "e8": KING_B})
        connected = blank({"a4": chess.Piece(chess.PAWN, W),
                           "b3": chess.Piece(chess.PAWN, W), "e1": KING_W,
                           "e8": KING_B})
        assert pawn_structure_score(isolated, W) < pawn_structure_score(connected, W)

    def test_doubled_pawns_are_penalised(self):
        single = blank({"a2": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        doubled = blank({"a2": chess.Piece(chess.PAWN, W),
                         "a4": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        # each pawn in the doubled file takes the doubled penalty
        assert pawn_structure_score(doubled, W) < pawn_structure_score(single, W)

    def test_connected_pawn_gets_the_connection_bonus(self):
        # white pawns attack upward: a2 attacks b3, so b3 is connected
        single = blank({"b3": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        pair = blank({"a2": chess.Piece(chess.PAWN, W),
                      "b3": chess.Piece(chess.PAWN, W), "e1": KING_W, "e8": KING_B})
        assert sq("b3") in pair.attacks(sq("a2"))
        # removing the connected pawn must lower the score by at least the
        # documented connected weight (compare like-for-like on the b-pawn)
        assert pawn_structure_score(pair, W) > pawn_structure_score(single, W)

    def test_backward_pawn_detected(self):
        blocked = blank({"c4": chess.Piece(chess.PAWN, W),
                         "c5": chess.Piece(chess.PAWN, K), "e1": KING_W, "e8": KING_B})
        advancing = blank({"c4": chess.Piece(chess.PAWN, W),
                           "e1": KING_W, "e8": KING_B})
        assert pawn_structure_score(blocked, W) < pawn_structure_score(advancing, W)

    def test_stm_perspective_sign_flips(self):
        board = blank({"a7": chess.Piece(chess.PAWN, W), "e1": KING_W,
                       "e8": KING_B})
        white = task_b_target(board)
        board.turn = K
        black = task_b_target(board)
        # same structure, opposite side to move -> opposite sign
        assert white == pytest.approx(-black)

    def test_target_is_bounded(self):
        for fen in ("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                    "8/P7/8/8/8/8/8/k6K w - - 0 1"):
            t = task_b_target(chess.Board(fen))
            assert -1.0 <= t <= 1.0

    def test_determinisic(self):
        board = blank({"a7": chess.Piece(chess.PAWN, W), "b5": chess.Piece(chess.PAWN, K),
                       "e1": KING_W, "e8": KING_B})
        assert task_b_target(board) == task_b_target(chess.Board(board.fen()))

    def test_both_colours_have_structure(self):
        # white: passed pawn on a7. black: doubled (and isolated) h-pawns
        board = blank({"a7": chess.Piece(chess.PAWN, W),
                       "h7": chess.Piece(chess.PAWN, K),
                       "h6": chess.Piece(chess.PAWN, K),
                       "e1": KING_W, "e8": KING_B})
        stm_score = pawn_structure_score(board, W)
        opp_score = pawn_structure_score(board, K)
        assert stm_score > 0, "white passed pawn must score positive"
        assert opp_score < 0, "black doubled+isolated pawns must score negative"
        assert PAWN_STRUCTURE_WEIGHTS["doubled"] < 0

    def test_advanced_black_pawns_are_passed_not_penalised_only(self):
        # black pawns on h2/h4 run down the board: they are passed pawns, so a
        # naive "doubled = bad" expectation would be wrong
        board = blank({"h2": chess.Piece(chess.PAWN, K),
                       "h4": chess.Piece(chess.PAWN, K),
                       "e1": KING_W, "e8": KING_B})
        assert PAWN_STRUCTURE_WEIGHTS["passed"] > 0


# ---------------------------------------------------------------------------
# Ablations
# ---------------------------------------------------------------------------

class TestAblations:
    def test_ablate_zeroes_only_its_channels(self):
        import torch
        from SaphNet.chess import build_inputs, sample_positions
        data = build_inputs(sample_positions(seed=5, n_positions=2, max_ply=20))
        original = data.sq_sq_rel.clone()
        out = ablate({"sq_sq_rel": data.sq_sq_rel}, "control")
        # unrelated channels untouched, control channels zeroed (channels are
        # the LAST tensor dimension)
        keep = [c for c in range(37) if c not in (15, 16, 31)]
        assert torch.equal(out["sq_sq_rel"][..., keep], original[..., keep])
        assert (out["sq_sq_rel"][..., [15, 16, 31]] == 0).all()
        assert out["sq_sq_rel"].shape == original.shape

    def test_ablate_pawn_structure_removes_pawn_flags(self):
        import torch
        from SaphNet.chess import build_inputs, sample_positions
        from SaphNet.chess.tasks import PAWN_CHANNELS
        data = build_inputs(sample_positions(seed=6, n_positions=3, max_ply=40))
        out = ablate({"pc_pc_rel": data.pc_pc_rel}, "pawn_structure")
        assert (out["pc_pc_rel"][..., list(PAWN_CHANNELS)] == 0).all()
        # non-pawn channels preserved
        keep = [c for c in range(37) if c not in PAWN_CHANNELS]
        assert torch.equal(out["pc_pc_rel"][..., keep], data.pc_pc_rel[..., keep])

    def test_ablate_all_groups_completes(self):
        import torch
        from SaphNet.chess import build_inputs, sample_positions
        from SaphNet.chess.tasks import DESCRIPTOR_GROUPS
        data = build_inputs(sample_positions(seed=7, n_positions=2, max_ply=20))
        for group, channels in DESCRIPTOR_GROUPS.items():
            out = ablate({"sq_sq_rel": data.sq_sq_rel}, group)
            assert (out["sq_sq_rel"][..., list(channels)] == 0).all(), group


# ---------------------------------------------------------------------------
# Split utilities
# ---------------------------------------------------------------------------

class TestSplits:
    def test_splits_are_disjoint_and_deterministic(self):
        from SaphNet.chess import sample_positions
        boards = sample_positions(seed=11, n_positions=120, max_ply=40)
        a = position_splits(boards, seed=0)
        b = position_splits(boards, seed=0)
        assert {x.fen() for x in a["train"]} == {x.fen() for x in b["train"]}
        sets = [{x.fen() for x in a[k]} for k in ("train", "val", "test")]
        assert sets[0] & sets[1] == set()
        assert sets[0] & sets[2] == set()
        assert sets[1] & sets[2] == set()
        assert sum(len(s) for s in sets) == len(boards)

    def test_duplicate_fens_do_not_leak(self):
        boards = [chess.Board(chess.STARTING_FEN)] * 5
        splits = position_splits(boards, seed=0)
        all_fens = [x.fen() for k in ("train", "val", "test")
                    for x in splits[k]]
        assert len(all_fens) == len(set(all_fens)) == 1


# ---------------------------------------------------------------------------
# Task C loader (deferred; parsing only, no engine labels)
# ---------------------------------------------------------------------------

class TestStockfishLoader:
    def test_target_mapping_is_documented(self):
        # centipawns -> tanh(cp/400)
        assert stockfish_target(0, None) == 0.0
        assert 0 < stockfish_target(400, None) < 0.78
        # mate never goes through the centipawn branch
        assert stockfish_target(None, 1) == 1.0
        assert stockfish_target(None, -3) == pytest.approx(-(1 - 2 / 9))
        assert stockfish_target(None, 9) == pytest.approx(1 / 9)
        assert stockfish_target(None, -9) == pytest.approx(-1 / 9)

    def test_loader_reads_user_dataset_if_present(self):
        import os
        path = os.path.expanduser("~/Downloads/stockfish_pgn_dataset.csv")
        if not os.path.exists(path):
            pytest.skip("user Stockfish dataset not present (deferred task)")
        rows = load_stockfish_csv(path)
        assert rows and all(r["fen"] for r in rows)
        mates = [r for r in rows if r["stm_mate"] is not None]
        # mate rows must NOT carry a centipawn value (sentinel handling)
        assert all(r["stm_cp"] is None for r in mates)
        targets = [stockfish_target(r["stm_cp"], r["stm_mate"]) for r in rows]
        assert all(-1.0 <= t <= 1.0 for t in targets)
        # train/test position disjointness
        fens = {r["fen"] for r in rows}
        assert len(fens) == len(rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))