"""
Tests for the SIM-0.4 full-edge descriptor MLP baseline and Task C.

Covers: input dimensions, descriptor ordering, mask handling, padded edge
handling, parameter-count calculations, forward passes, output dimensions,
loss calculation, reproducibility, checkpoint save/load, evaluation metrics,
and Task C integration.
"""

import chess
import pytest
import torch
import torch.nn as nn

from experiments.full_edge_model import FullEdgeConfig, FullEdgeMLP
from SaphNet.chess import build_inputs, sample_positions
from SaphNet.chess.descriptors import RELATIONSHIP_DIM
from SaphNet.chess.tasks import (
    load_stockfish_csv,
    stockfish_target,
    stockfish_target_pawn_units,
    task_c_targets_pawn_units,
)
from SaphNet.pipeline.config import ModelConfig
from SaphNet.pipeline.metrics import evaluate_metrics

CHESS_CFG = ModelConfig()


# ---------------------------------------------------------------------------
# Full-edge MLP
# ---------------------------------------------------------------------------

@pytest.fixture
def batch_data():
    boards = sample_positions(seed=5, n_positions=3, max_ply=40)
    return build_inputs(boards)


@pytest.fixture
def model() -> FullEdgeMLP:
    return FullEdgeMLP(FullEdgeConfig(edge_width=105, edge_depth=2,
                                      head_width=105, head_depth=3))


class TestFullEdgeInput:
    def test_edges_are_9216(self, batch_data):
        """64*64 + 64*32 + 32*64 + 32*32 = 9216 edges per position."""
        total = (batch_data.sq_sq_rel.shape[1] * batch_data.sq_sq_rel.shape[2]
                 + batch_data.sq_pc_rel.shape[1] * batch_data.sq_pc_rel.shape[2]
                 + batch_data.pc_sq_rel.shape[1] * batch_data.pc_sq_rel.shape[2]
                 + batch_data.pc_pc_rel.shape[1] * batch_data.pc_pc_rel.shape[2])
        assert total == 9216

    def test_channel_order_is_37(self, batch_data):
        assert RELATIONSHIP_DIM == 37
        assert batch_data.sq_sq_rel.shape[-1] == 37
        assert batch_data.pc_pc_rel.shape[-1] == 37

    def test_forward_shape_and_dtype(self, model, batch_data):
        out = model(batch_data.square_indices, batch_data.piece_indices,
                    batch_data.piece_mask, batch_data.sq_sq_rel,
                    batch_data.sq_pc_rel, batch_data.pc_sq_rel, batch_data.pc_pc_rel)
        assert out.shape == (3, 1)
        assert out.dtype == torch.float32
        assert torch.all(torch.isfinite(out))


class TestMaskHandling:
    def test_padded_edges_contribute_nothing(self, batch_data, model):
        """
        Descriptor values in padded (invalid) piece slots must not change the
        prediction: they are zeroed in the descriptor tensor AND excluded by
        the model's edge masks.
        """
        data = batch_data

        def run(sq_pc, pc_sq, pc_pc):
            return model(data.square_indices, data.piece_indices,
                          data.piece_mask, data.sq_sq_rel, sq_pc, pc_sq, pc_pc)

        with torch.no_grad():
            base = run(data.sq_pc_rel, data.pc_sq_rel, data.pc_pc_rel)
            # garbage in each position's own padded slots must be ignored
            noisy_pc = data.pc_sq_rel.clone()
            noisy_pc_2 = data.sq_pc_rel.clone()
            for b in range(noisy_pc.shape[0]):
                n = int(data.piece_mask[b].sum())
                noisy_pc[b, n:, :] = torch.randn_like(noisy_pc[b, n:, :])
                noisy_pc_2[b, :, n:, :] = torch.randn_like(noisy_pc_2[b, :, n:, :])
            changed = run(noisy_pc_2, noisy_pc, data.pc_pc_rel)
        assert torch.allclose(base, changed, atol=1e-6), \
            "padded (invalid) edge rows influenced the prediction"

    def test_masking_a_piece_changes_output(self, batch_data, model):
        data = batch_data
        n_valid = int(data.piece_mask[0].sum())
        mask = data.piece_mask.clone()
        mask[:, n_valid - 1] = False  # invalidate one real piece
        with torch.no_grad():
            a = model(data.square_indices, data.piece_indices,
                      data.piece_mask, data.sq_sq_rel, data.sq_pc_rel,
                      data.pc_sq_rel, data.pc_pc_rel)
            b = model(data.square_indices, data.piece_indices, mask,
                      data.sq_sq_rel, data.sq_pc_rel, data.pc_sq_rel,
                      data.pc_pc_rel)
        assert not torch.allclose(a, b, atol=1e-5), \
            "removing a valid piece had no effect"

    def test_edge_mask_shapes(self, model, batch_data):
        masks = model.edge_masks(batch_data.piece_mask)
        assert masks["sq_sq"].shape == (3, 64, 64, 1)
        assert masks["sq_pc"].shape == (3, 64, 32, 1)
        assert masks["pc_sq"].shape == (3, 32, 64, 1)
        assert masks["pc_pc"].shape == (3, 32, 32, 1)
        n_valid = int(batch_data.piece_mask[0].sum())
        assert bool(masks["sq_pc"][0, 0, n_valid, 0]) is False
        assert bool(masks["sq_pc"][0, 0, 0, 0]) is True
        assert bool(masks["pc_pc"][0, 0, 0, 0]) is True


class TestParameterCounts:
    def test_matched_config_is_within_5_percent_of_sim(self):
        cfg = FullEdgeConfig(edge_width=105, edge_depth=2, head_width=105,
                             head_depth=3)
        params = FullEdgeMLP(cfg).count_parameters()
        assert abs(params - 94_529) / 94_529 <= 0.05, f"{params:,} outside +/-5%"

    def test_capacity_config_is_within_5_percent_of_pooled_mlp(self):
        cfg = FullEdgeConfig(edge_width=235, edge_depth=2, head_width=235,
                             head_depth=3)
        params = FullEdgeMLP(cfg).count_parameters()
        assert abs(params - 456_833) / 456_833 <= 0.05, \
            f"{params:,} outside +/-5%"

    def test_parameter_count_is_independent_of_piece_count(self, model):
        """A conventional MLP's parameter count cannot depend on the input."""
        assert model.count_parameters() == FullEdgeMLP(
            FullEdgeConfig(edge_width=105, edge_depth=2,
                           head_width=105, head_depth=3)).count_parameters()
        assert model.count_parameters() == 93_661

    def test_all_parameters_trainable(self, model):
        assert all(p.requires_grad for p in model.parameters())


class TestForwardAndLoss:
    def test_backward_reaches_every_parameter(self, model, batch_data):
        targets = torch.zeros(3, 1)
        out = model(batch_data.square_indices, batch_data.piece_indices,
                    batch_data.piece_mask, batch_data.sq_sq_rel,
                    batch_data.sq_pc_rel, batch_data.pc_sq_rel,
                    batch_data.pc_pc_rel)
        nn.SmoothL1Loss()(out, targets).backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, name
            assert torch.all(torch.isfinite(param.grad)), name

    def test_loss_decreases_on_one_batch(self, batch_data):
        torch.manual_seed(0)
        model = FullEdgeMLP(FullEdgeConfig(edge_width=32, edge_depth=1,
                                           head_width=32, head_depth=1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        targets = torch.tensor([[0.5], [-0.3], [1.2]])
        loss_fn = nn.SmoothL1Loss()
        first = loss_fn(model(batch_data.square_indices, batch_data.piece_indices,
                              batch_data.piece_mask, batch_data.sq_sq_rel,
                              batch_data.sq_pc_rel, batch_data.pc_sq_rel,
                              batch_data.pc_pc_rel), targets).item()
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            out = model(batch_data.square_indices, batch_data.piece_indices,
                        batch_data.piece_mask, batch_data.sq_sq_rel,
                        batch_data.sq_pc_rel, batch_data.pc_sq_rel,
                        batch_data.pc_pc_rel)
            loss_fn(out, targets).backward()
            optimizer.step()
        last = loss_fn(model(batch_data.square_indices, batch_data.piece_indices,
                             batch_data.piece_mask, batch_data.sq_sq_rel,
                             batch_data.sq_pc_rel, batch_data.pc_sq_rel,
                             batch_data.pc_pc_rel), targets).item()
        assert last < first

    def test_deterministic_reproducibility(self, batch_data):
        cfg = FullEdgeConfig(edge_width=32, edge_depth=1, head_width=32,
                             head_depth=1)
        torch.manual_seed(11)
        a = FullEdgeMLP(cfg)
        torch.manual_seed(11)
        b = FullEdgeMLP(cfg)
        a.eval(); b.eval()
        with torch.no_grad():
            assert torch.equal(
                a(batch_data.square_indices, batch_data.piece_indices,
                  batch_data.piece_mask, batch_data.sq_sq_rel,
                  batch_data.sq_pc_rel, batch_data.pc_sq_rel, batch_data.pc_pc_rel),
                b(batch_data.square_indices, batch_data.piece_indices,
                  batch_data.piece_mask, batch_data.sq_sq_rel,
                  batch_data.sq_pc_rel, batch_data.pc_sq_rel, batch_data.pc_pc_rel))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_metrics_matches_manual(self):
        pred = torch.tensor([[1.0], [2.0], [3.0]])
        target = torch.tensor([[0.0], [0.0], [0.0]])
        m = evaluate_metrics(pred, target)
        assert m.mae == pytest.approx(2.0)
        assert m.rmse == pytest.approx((14 / 3) ** 0.5)
        assert m.max_abs_error == pytest.approx(3.0)
        assert m.mean_prediction == pytest.approx(2.0)
        assert m.mean_target == pytest.approx(0.0)

    def test_metrics_can_be_the_training_loss(self):
        pred = torch.tensor([[1.0], [-1.0]])
        target = torch.tensor([[0.5], [-0.5]])
        loss_fn = nn.SmoothL1Loss()
        m = evaluate_metrics(pred, target, loss_fn)
        assert m.mean_loss == pytest.approx(float(loss_fn(pred, target)))


# ---------------------------------------------------------------------------
# Task C integration
# ---------------------------------------------------------------------------

class TestTaskC:
    def test_target_matches_pipeline_for_centipawn_rows(self):
        # the pipeline target is evaluation_white_cp / 100 (White's perspective)
        cp, mate = 347, None
        assert stockfish_target_pawn_units(cp, mate) == pytest.approx(3.47)
        assert stockfish_target_pawn_units(-cp, mate) == pytest.approx(-3.47)
        assert stockfish_target_pawn_units(0, mate) == 0.0

    def test_mate_targets_stay_in_the_pipeline_range(self):
        for n in range(1, 16):
            pos = stockfish_target_pawn_units(None, n)
            neg = stockfish_target_pawn_units(None, -n)
            assert 0 < pos <= 15.0, n
            assert -15.0 <= neg < 0, n
            assert pos == pytest.approx(-neg)
        # mate speed ordering: faster mates are worth more
        fast = stockfish_target_pawn_units(None, 1)
        slow = stockfish_target_pawn_units(None, 9)
        assert fast > slow > 0
        assert stockfish_target_pawn_units(None, 1) == pytest.approx(15.0)

    def test_mate_and_pipeline_targets_differ_only_on_mate_rows(self):
        rows = [{"white_cp": 1500, "stm_mate": 4, "stm_cp": None},
                {"white_cp": -1500, "stm_mate": -3, "stm_cp": None},
                {"white_cp": 123, "stm_mate": None, "stm_cp": 123},
                {"white_cp": -45, "stm_mate": None, "stm_cp": -45}]
        targets = task_c_targets_pawn_units(rows)
        pipeline = torch.tensor([[r["white_cp"] / 100.0] for r in rows])
        differing = ((targets - pipeline).abs() > 1e-6).sum()
        assert differing == 2  # exactly the two mate rows

    def test_historical_task_c_target_kept_for_compatibility(self):
        # SIM-0.3's original normalisation is preserved unchanged.
        assert stockfish_target(0, None) == 0.0
        assert stockfish_target(None, 1) == 1.0
        assert stockfish_target(None, -3) == pytest.approx(-(1 - 2 / 9))

    def test_loader_exposes_white_perspective(self):
        import os
        path = os.path.expanduser("~/Downloads/dataset_clamped.csv")
        if not os.path.exists(path):
            pytest.skip("cleaned Stockfish dataset not present")
        rows = load_stockfish_csv(path)
        assert rows and all("white_cp" in r for r in rows[:100])
        mates = [r for r in rows if r["stm_mate"] is not None]
        # mate rows have a clamped white_cp of +/-1500 (the cleaned dataset
        # folds decided positions into the clamp)
        assert mates
        assert all(r["white_cp"] in (-1500, 1500) for r in mates)

    def test_perspective_of_corrected_target(self):
        rows = [{"white_cp": 400, "stm_mate": None, "stm_cp": -400},  # black to move
                {"white_cp": -400, "stm_mate": None, "stm_cp": 400}]  # white to move
        t = task_c_targets_pawn_units(rows)
        # White-favourable stays positive regardless of side to move
        assert float(t[0]) > 0 and float(t[1]) < 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))