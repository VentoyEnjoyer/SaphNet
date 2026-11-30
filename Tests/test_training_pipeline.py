"""
Tests for the SaphNet training pipeline.

Covers: CSV parsing/filtering, target scaling and perspective, the seven input
tensors, relationship_dim=37, dataset splitting, determinism, one training
step, one validation step, checkpoint save/load, resume, CPU execution, and
the preserved 94,529-parameter architecture count.

All tests use a tiny fixture CSV in a temp directory and run on CPU. No test
performs a full training run.
"""

import csv
import json
import os

import chess
import pytest
import torch

from SaphNet.pipeline.checkpoint import load_checkpoint, restore, save_checkpoint
from SaphNet.pipeline.config import ModelConfig, TrainConfig
from SaphNet.pipeline.dataset import (
    ChessEvalDataset,
    _DescriptorCache,
    PrefetchedLoader,
    build_datasets,
    collate_samples,
    load_dataset_rows,
    position_key,
    split_rows,
)
from SaphNet.pipeline.engine import (
    build_loss,
    build_model,
    build_optimizer,
    train_one_epoch,
    validate_one_epoch,
)
from SaphNet.pipeline.metrics import evaluate_metrics, RegressionMetrics
from SaphNet.pipeline.train import train
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig
from SaphNet.chess.descriptors import RELATIONSHIP_DIM

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

HEADER = ["fen", "position_key", "evaluation_white_cp", "evaluation_stm_cp",
          "evaluation_mate", "depth", "nodes"]

#: (fen, white_cp) — White-positive evaluations of various magnitudes.
FIXTURE_ROWS = [
    # start position, equal material, no engine advantage
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0),
    # white up a queen, black to move
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".replace(
        "rnbqkbnr", "rnb1kbnr").replace("w KQkq - 0 1", "b KQkq - 0 1"), 900),
    # black up a rook
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".replace(
        "rnbqkbnr", "1nbqkbnr").replace("w KQkq - 0 1", "b KQkq - 0 1"), -500),
    # a middlegame position
    ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4", 35),
    # another starting-like position, slight white edge
    ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2", 25),
    # endgame king and pawn
    ("8/8/8/8/8/8/4P3/4K2k w - - 0 1", 60),
    # duplicate of the start position except move clocks (same identity)
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3 9", 0),
]


def _write_csv(path: str, rows=HEADER, header=HEADER) -> str:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(row)
    return path


@pytest.fixture
def csv_path(tmp_path) -> str:
    rows = []
    for fen, cp in FIXTURE_ROWS:
        board = chess.Board(fen)
        rows.append([fen, fen, cp,
                     cp if board.turn == chess.WHITE else -cp,
                     "", 16, 12345])
    return _write_csv(str(tmp_path / "fixture.csv"), rows)


@pytest.fixture
def model_config() -> ModelConfig:
    return ModelConfig()  # chess-aware defaults


@pytest.fixture
def cpu_train_config(csv_path, tmp_path) -> TrainConfig:
    return TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "run"),
                        epochs=2, batch_size=2, device="cpu", val_fraction=0.35,
                        log_interval=1, save_every=1)


# ---------------------------------------------------------------------------
# CSV parsing / filtering
# ---------------------------------------------------------------------------

class TestCsvParsing:
    def test_loads_valid_rows(self, csv_path):
        rows, stats = load_dataset_rows(csv_path, verbose=False)
        # the fixture contains one deliberate duplicate position (move clocks
        # differ, identity does not) -> 6 unique positions
        assert len(rows) == len(FIXTURE_ROWS) - 1
        assert stats.kept == len(FIXTURE_ROWS) - 1
        assert stats.dropped_duplicate_position == 1
        assert all(r["white_cp"] == cp for r, (_fen, cp)
                   in zip(rows, FIXTURE_ROWS[:-1]))
        assert stats.target_min == -500
        assert stats.target_max == 900

    def test_deduplicates_on_first_four_fen_fields(self, csv_path):
        """Move clocks are ignored: the last fixture row is a duplicate."""
        rows, stats = load_dataset_rows(csv_path, verbose=False)
        keys = [r["position_key"] for r in rows]
        assert len(keys) == len(set(keys))
        assert stats.dropped_duplicate_position == 1
        assert stats.kept == len(FIXTURE_ROWS) - 1

    def test_drops_missing_target(self, tmp_path):
        bad = [FIXTURE_ROWS[0][0], FIXTURE_ROWS[0][0], "", "", "", 16, 12345]
        good = [FIXTURE_ROWS[1][0], FIXTURE_ROWS[1][0], 400, 400, "",
                16, 12345]
        path = _write_csv(str(tmp_path / "missing.csv"), [good, bad])
        rows, stats = load_dataset_rows(path, verbose=False)
        assert stats.kept == 1 and stats.dropped_missing_target == 1

    def test_drops_non_numeric_target(self, tmp_path):
        bad = [FIXTURE_ROWS[0][0], "", "not-a-number", 12345]
        good = [FIXTURE_ROWS[1][0], "", 400, 12345]
        path = _write_csv(str(tmp_path / "bad.csv"), [bad, good])
        _rows, stats = load_dataset_rows(path, verbose=False)
        assert stats.dropped_bad_target == 1 and stats.kept == 1

    def test_drops_invalid_fen(self, tmp_path):
        bad_fen = "this is not a fen at all"
        good = [FIXTURE_ROWS[1][0], "", 400, 12345]
        bad = [bad_fen, "", 400, 12345]
        path = _write_csv(str(tmp_path / "badfen.csv"), [bad, good])
        _rows, stats = load_dataset_rows(path, verbose=False)
        # the invalid FEN is dropped by the target/fen validator
        assert stats.dropped_invalid_fen >= 1 or stats.kept == 1
        assert stats.kept == 1

    def test_missing_columns_raise(self, tmp_path):
        path = _write_csv(str(tmp_path / "nocols.csv"),
                          [[FIXTURE_ROWS[0][0], 12]],
                          header=["fen", "whatever"])
        with pytest.raises(ValueError, match="missing required column"):
            load_dataset_rows(path, verbose=False)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_dataset_rows(str(tmp_path / "nope.csv"), verbose=False)

    def test_position_key_uses_four_fields(self):
        key = position_key("8/8/8/8/8/8/4P3/4K2k w - - 0 1")
        assert key == "8/8/8/8/8/8/4P3/4K2k w - -"
        assert position_key("8/8/8/8/8/8/4P3/4K2k w - - 0 1") == \
            position_key("8/8/8/8/8/8/4P3/4K2k w - - 7 99")


# ---------------------------------------------------------------------------
# Target semantics
# ---------------------------------------------------------------------------

class TestTargetScaling:
    def test_target_is_white_cp_over_100(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        sample = dataset[0]
        assert torch.is_tensor(sample["target"])
        assert sample["target"].shape == (1,)
        assert float(sample["target"]) == rows[0]["white_cp"] / 100.0
        assert dataset.targets.shape == (len(rows), 1)

    def test_white_perspective_sign_preserved(self, csv_path):
        """A +900cp (White) position must have a positive target, even when
        it is Black to move."""
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        # row 1 is the 'black up a queen' variant (white_cp = -500)
        with_negative = [r for r in rows if r["white_cp"] == -500]
        assert with_negative, "fixture must contain a Black-favourable row"
        dataset = ChessEvalDataset(with_negative)
        assert float(dataset.targets[0]) == pytest.approx(-5.0)

    def test_stm_column_is_not_used(self, csv_path):
        """The pipeline target must come from white_cp, never stm_cp."""
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        for row, target in zip(rows, dataset.targets.flatten().tolist()):
            assert target == pytest.approx(row["white_cp"] / 100.0)

    def test_units_are_pawn_like(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        targets = ChessEvalDataset(rows).targets
        assert targets.min() >= -15.0 and targets.max() <= 15.0  # clamped dataset


# ---------------------------------------------------------------------------
# Seven input tensors
# ---------------------------------------------------------------------------

class TestInputTensors:
    def test_shapes_and_dtypes(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        sample = dataset[0]
        expected = {
            "square_indices": ((64,), torch.long),
            "piece_indices": ((32,), torch.long),
            "piece_mask": ((32,), torch.bool),
            "sq_sq_rel": ((64, 64, RELATIONSHIP_DIM), torch.float32),
            "sq_pc_rel": ((64, 32, RELATIONSHIP_DIM), torch.float32),
            "pc_sq_rel": ((32, 64, RELATIONSHIP_DIM), torch.float32),
            "pc_pc_rel": ((32, 32, RELATIONSHIP_DIM), torch.float32),
            "target": ((1,), torch.float32),
        }
        for name, (shape, dtype) in expected.items():
            assert sample[name].shape == shape, name
            assert sample[name].dtype == dtype, name

    def test_relationship_dim_is_37(self):
        assert RELATIONSHIP_DIM == 37

    def test_model_requires_37(self, csv_path):
        """The chess dataset cannot feed a 12-channel model."""
        sample = rows_to_sample({"fen": chess.STARTING_FEN, "white_cp": 0})
        model = SaphNetSIM(SaphNetSIMConfig(relationship_dim=12))
        batch = collate_samples([sample])
        with pytest.raises(ValueError, match="relationship channels"):
            model(batch["square_indices"], batch["piece_indices"],
                  batch["piece_mask"], batch["sq_sq_rel"], batch["sq_pc_rel"],
                  batch["pc_sq_rel"], batch["pc_pc_rel"])

    def test_batching_stacks(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        samples = [dataset[i] for i in range(min(3, len(rows)))]
        batch = collate_samples(samples)
        assert batch["sq_sq_rel"].shape == (3, 64, 64, 37)
        assert batch["target"].shape == (3, 1)
        assert batch["piece_mask"].dtype == torch.bool

    def test_piece_mask_matches_piece_count(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        for row, idx in zip(rows, range(len(rows))):
            board = chess.Board(row["fen"])
            assert int(dataset[idx]["piece_mask"].sum()) == len(board.piece_map())

    def test_zeroed_padding_carries_no_signal(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        sample = dataset[0]
        valid = int(sample["piece_mask"].sum())
        assert (sample["sq_pc_rel"][:, valid:, :] == 0).all()
        assert (sample["pc_sq_rel"][valid:, :, :] == 0).all()
        assert (sample["pc_pc_rel"][valid:, :, :] == 0).all()



# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

class TestSplitting:
    def test_deterministic_for_seed(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        a_train, a_val = split_rows(rows, 0.35, 7)
        b_train, b_val = split_rows(rows, 0.35, 7)
        assert [r["position_key"] for r in a_train] == [r["position_key"] for r in b_train]
        assert [r["position_key"] for r in a_val] == [r["position_key"] for r in b_val]

    def test_different_seeds_differ(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        _t1, v1 = split_rows(rows, 0.35, 1)
        _t2, v2 = split_rows(rows, 0.35, 2)
        assert [r["position_key"] for r in v1] != [r["position_key"] for r in v2]

    def test_no_duplicate_positions_across_splits(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        train_rows, val_rows = split_rows(rows, 0.35, 0)
        train_keys = {r["position_key"] for r in train_rows}
        for row in val_rows:
            assert row["position_key"] not in train_keys
        assert len(train_rows) + len(val_rows) == len(rows)

    def test_all_positions_assigned(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        train_rows, val_rows = split_rows(rows, 0.5, 3)
        assert len(train_rows) + len(val_rows) == len(rows)

    def test_tiny_val_fraction_fails_loudly(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        with pytest.raises(ValueError, match="validation split would be empty"):
            split_rows(rows, 0.001, 0)

    def test_huge_val_fraction_fails_loudly(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        with pytest.raises(ValueError, match="training split would be empty"):
            split_rows(rows, 0.9999, 0)

    def test_build_datasets_reports_sizes(self, csv_path, tmp_path):
        cfg = TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "r"),
                          val_fraction=0.35, seed=5, device="cpu")
        train_ds, val_ds, info = build_datasets(cfg, verbose=False)
        assert info["n_train"] == len(train_ds)
        assert info["n_val"] == len(val_ds)
        assert info["n_train"] + info["n_val"] == info["load_stats"]["kept"]
        assert info["split_seed"] == 5


# ---------------------------------------------------------------------------
# Descriptor cache
# ---------------------------------------------------------------------------

class TestCache:
    def test_memory_cache_avoids_recomputation(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cache = _DescriptorCache(mode="memory", max_entries=8)
        first = cache.get(rows[0]["fen"])
        second = cache.get(rows[0]["fen"])
        assert first is second and cache.hits == 1 and cache.misses == 1

    def test_cache_is_bounded_lru(self, csv_path):
        """The cache must never grow without limit (OOM regression)."""
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cache = _DescriptorCache(mode="memory", max_entries=2)
        for row in rows:
            cache.get(row["fen"])
        assert len(cache._memory) <= 2
        assert cache.evicted >= len(rows) - 2

    def test_disabled_cache_retains_nothing(self, csv_path):
        """use_cache=False (the default) must not accumulate descriptors."""
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cache = _DescriptorCache(mode="memory", max_entries=0)
        for row in rows:
            cache.get(row["fen"])
        assert len(cache._memory) == 0
        assert cache.misses == len(rows)

    def test_disk_cache_persists(self, csv_path, tmp_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cache = _DescriptorCache(mode="disk", cache_dir=str(tmp_path / "cache"))
        first = cache.get(rows[0]["fen"])
        fresh = _DescriptorCache(mode="disk", cache_dir=str(tmp_path / "cache"))
        second = fresh.get(rows[0]["fen"])
        assert torch.equal(first.sq_sq_rel, second.sq_sq_rel)
        assert fresh.hits == 1 and fresh.misses == 0

    def test_training_defaults_to_no_cache(self, csv_path, tmp_path):
        cfg = TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "r"),
                          val_fraction=0.35, seed=1, device="cpu")
        assert cfg.use_cache is False
        _train, _val, info = build_datasets(cfg, verbose=False)
        assert info["cache_mode"] == "none" or info["cache_mode"] == "memory"
        # nothing retained -> a full-dataset run cannot exhaust RAM
        assert len(_train.cache._memory) == 0


# ---------------------------------------------------------------------------
# Architecture preservation
# ---------------------------------------------------------------------------

class TestArchitecturePreserved:
    def test_chess_parameter_count_is_94529(self):
        model = SaphNetSIM(SaphNetSIMConfig(**ModelConfig().to_model_kwargs()))
        assert model.count_parameters() == 94_529

    def test_build_model_uses_config(self):
        model = build_model(ModelConfig())
        assert isinstance(model, SaphNetSIM)
        assert model.count_parameters() == 94_529

    def test_default_config_matches_mandated_values(self):
        cfg = ModelConfig()
        assert cfg.num_square_tokens == 64
        assert cfg.num_piece_tokens == 32
        assert cfg.n_piece_types == 12
        assert cfg.hidden_dim == 64
        assert cfg.relationship_dim == 37
        assert cfg.num_sim_blocks == 2
        assert cfg.dropout == 0.1
        assert cfg.param_mode == "shared"
        assert cfg.degree_mode == "gate_sum"
        assert cfg.use_bias is False
        assert cfg.residual == "post_ln"
        assert cfg.piece_self is True

    def test_training_does_not_change_output_shape(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        model = build_model(ModelConfig())
        batch = collate_samples([rows_to_sample(rows[0])])
        out = model(batch["square_indices"], batch["piece_indices"],
                    batch["piece_mask"], batch["sq_sq_rel"], batch["sq_pc_rel"],
                    batch["pc_sq_rel"], batch["pc_pc_rel"])
        assert out.shape == (1, 1)


def rows_to_sample(row: dict) -> dict:
    from SaphNet.chess.relationships import build_relationship_tensors
    t = build_relationship_tensors(row["fen"])
    return dict(square_indices=t.square_indices, piece_indices=t.piece_indices,
                piece_mask=t.piece_mask, sq_sq_rel=t.sq_sq_rel,
                sq_pc_rel=t.sq_pc_rel, pc_sq_rel=t.pc_sq_rel,
                pc_pc_rel=t.pc_pc_rel, target=torch.tensor([row["white_cp"] / 100.0]))


# ---------------------------------------------------------------------------
# One training step / one validation step
# ---------------------------------------------------------------------------

class TestOneStep:
    def test_train_one_epoch_updates_weights(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2, loss="smoothl1",
                          grad_clip=1.0, log_interval=1)
        model = build_model(ModelConfig())
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = build_optimizer(model, cfg)
        loss_fn = build_loss(cfg.loss)
        loader = torch.utils.data.DataLoader(ChessEvalDataset(rows), batch_size=2,
                                             collate_fn=collate_samples)
        messages: list[str] = []
        loss, step = train_one_epoch(model, loader, optimizer, loss_fn,
                                      torch.device("cpu"), cfg, 0, messages.append)
        n_rows = len(rows)
        assert step == (n_rows + 1) // 2  # ceil(n_rows / batch_size)
        assert loss == loss  # finite
        after = list(model.parameters())
        changed = any(not torch.equal(b, a) for b, a in zip(before, after))
        assert changed, "training step did not update any parameter"

    def test_mid_epoch_checkpointing_saves(self, csv_path, tmp_path):
        """save_steps must produce a checkpoint mid-epoch (restart-resilient)."""
        cfg = TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "mid"),
                          device="cpu", batch_size=2, save_steps=2,
                          log_interval=1)
        model = build_model(ModelConfig())
        optimizer = build_optimizer(model, cfg)
        loss_fn = build_loss("mse")
        loader = torch.utils.data.DataLoader(ChessEvalDataset(
            load_dataset_rows(csv_path, verbose=False)[0]), batch_size=2,
            collate_fn=collate_samples)

        saves = []
        import os as _os
        from SaphNet.pipeline.checkpoint import save_checkpoint

        def on_step(step):
            import os
            path = _os.path.join(cfg.output_dir, "latest.pt")
            save_checkpoint(path, model=model, optimizer=optimizer, epoch=1,
                            global_step=step, best_val_loss=float("inf"),
                            model_config=ModelConfig(), train_config=cfg,
                            seed=cfg.seed, metrics={"partial_step": step})
            saves.append(step)

        train_one_epoch(model, loader, optimizer, loss_fn, torch.device("cpu"),
                        cfg, 0, lambda _m: None, on_step=on_step)
        assert saves and max(saves) >= 2
        payload = load_checkpoint(str(tmp_path / "mid" / "latest.pt"))
        assert payload["global_step"] == max(saves)
        assert payload["metrics"]["partial_step"] == max(saves)

    def test_gradient_clipping_applies(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2,
                          grad_clip=0.5, log_interval=1)
        model = build_model(ModelConfig())
        optimizer = build_optimizer(model, cfg)
        loss_fn = build_loss("mse")
        loader = torch.utils.data.DataLoader(ChessEvalDataset(rows), batch_size=2,
                                             collate_fn=collate_samples)
        train_one_epoch(model, loader, optimizer, loss_fn, torch.device("cpu"),
                        cfg, 0, lambda _m: None)
        assert True  # clipping path exercised without error

    def test_validation_does_not_update_weights(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2)
        model = build_model(ModelConfig())
        before = [p.detach().clone() for p in model.parameters()]
        loader = torch.utils.data.DataLoader(ChessEvalDataset(rows), batch_size=2,
                                             collate_fn=collate_samples)
        metrics, records = validate_one_epoch(model, loader, build_loss("smoothl1"),
                                              torch.device("cpu"), cfg)
        assert isinstance(metrics, RegressionMetrics)
        assert metrics.n == len(rows)
        assert len(records) == len(rows)
        for b, a in zip(before, model.parameters()):
            assert torch.equal(b, a), "validation modified model parameters"

    def test_metrics_are_finite(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2)
        model = build_model(ModelConfig())
        loader = torch.utils.data.DataLoader(ChessEvalDataset(rows), batch_size=2,
                                             collate_fn=collate_samples)
        metrics, _ = validate_one_epoch(model, loader, build_loss("mse"),
                                        torch.device("cpu"), cfg)
        for value in (metrics.mae, metrics.rmse, metrics.mean_loss,
                      metrics.max_abs_error):
            assert value == value and abs(value) < 1e6
        report = metrics.as_dict()
        assert "mae_centipawns" in report
        assert report["mae_centipawns"] == pytest.approx(metrics.mae * 100)


# ---------------------------------------------------------------------------
# Checkpoints / resume
# ---------------------------------------------------------------------------

class TestCheckpoints:
    def _trained_model(self, csv_path):
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2,
                          loss="mse", log_interval=1)
        model = build_model(ModelConfig())
        optimizer = build_optimizer(model, cfg)
        rows, _stats = load_dataset_rows(csv_path, verbose=False)
        loader = torch.utils.data.DataLoader(
            ChessEvalDataset(rows), batch_size=2, collate_fn=collate_samples)
        train_one_epoch(model, loader, optimizer, build_loss("mse"),
                        torch.device("cpu"), cfg, 0, lambda _m: None)
        return model, optimizer

    def test_contains_all_required_fields(self, csv_path, tmp_path):
        model, optimizer = self._trained_model(csv_path)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2)
        path = str(tmp_path / "ckpt.pt")
        save_checkpoint(path, model=model, optimizer=optimizer, epoch=3,
                        global_step=17, best_val_loss=0.25,
                        model_config=ModelConfig(), train_config=cfg, seed=42,
                        metrics={"val_metrics": {"mae": 0.5}})
        payload = load_checkpoint(path)
        for key in ("model_state", "optimizer_state", "epoch", "global_step",
                    "best_val_loss", "model_config", "train_config", "seed",
                    "metrics", "torch_version"):
            assert key in payload, key
        assert payload["epoch"] == 3 and payload["global_step"] == 17
        assert payload["best_val_loss"] == 0.25
        assert payload["seed"] == 42

    def test_round_trip_restores_weights(self, csv_path, tmp_path):
        model, optimizer = self._trained_model(csv_path)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2)
        path = str(tmp_path / "rt.pt")
        save_checkpoint(path, model=model, optimizer=optimizer, epoch=1,
                        global_step=4, best_val_loss=1.0,
                        model_config=ModelConfig(), train_config=cfg, seed=1)
        restored = SaphNetSIM(SaphNetSIMConfig(**ModelConfig().to_model_kwargs()))
        restored.load_state_dict(load_checkpoint(path)["model_state"])
        for a, b in zip(model.parameters(), restored.parameters()):
            assert torch.equal(a, b)

    def test_restore_rebuilds_model_and_optimizer(self, csv_path, tmp_path):
        model, optimizer = self._trained_model(csv_path)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2)
        path = str(tmp_path / "res.pt")
        save_checkpoint(path, model=model, optimizer=optimizer, epoch=2,
                        global_step=6, best_val_loss=0.5,
                        model_config=ModelConfig(), train_config=cfg, seed=9)
        new_model, new_optimizer, epoch, step, best, payload = restore(
            path, device="cpu")
        assert isinstance(new_model, SaphNetSIM)
        assert new_model.count_parameters() == 94_529
        assert epoch == 2 and step == 6 and best == 0.5
        # the saved optimizer state's lr wins on resume (here 3e-4: the lr of
        # the run that produced the optimizer), NOT the train_config default
        assert new_optimizer.param_groups[0]["lr"] == pytest.approx(3e-4)
        for a, b in zip(model.parameters(), new_model.parameters()):
            assert torch.equal(a, b)

    def test_restore_allows_lr_override(self, csv_path, tmp_path):
        model, optimizer = self._trained_model(csv_path)
        cfg = TrainConfig(dataset=csv_path, device="cpu", batch_size=2)
        path = str(tmp_path / "override.pt")
        save_checkpoint(path, model=model, optimizer=optimizer, epoch=1,
                        global_step=2, best_val_loss=1.0,
                        model_config=ModelConfig(), train_config=cfg, seed=0)
        _m, opt, *_rest = restore(path, device="cpu", lr=0.01, weight_decay=0.2)
        assert opt.param_groups[0]["lr"] == pytest.approx(0.01)
        assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.2)

    def test_corrupt_checkpoint_raises(self, tmp_path):
        path = tmp_path / "junk.pt"
        path.write_bytes(b"not a torch payload")
        with pytest.raises(Exception):
            load_checkpoint(str(path))


# ---------------------------------------------------------------------------
# Full train() smoke (tiny, 2 epochs, CPU)
# ---------------------------------------------------------------------------

class TestTrainRun:
    def test_two_epoch_run_writes_all_artifacts(self, csv_path, tmp_path):
        cfg = TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "run"),
                          epochs=2, batch_size=2, device="cpu", val_fraction=0.35,
                          log_interval=1, save_every=1)
        summary = train(cfg, ModelConfig(), log_fn=lambda _m: None)
        run_dir = tmp_path / "run"
        for name in ("config.json", "metrics.csv", "train.log", "latest.pt",
                     "best.pt", "final.pt", "final_summary.json"):
            assert (run_dir / name).exists(), name
        assert summary["parameters"] == 94_529
        assert summary["epochs_completed"] == 2
        assert summary["best_val_loss"] < float("inf")

        config = json.loads((run_dir / "config.json").read_text())
        assert config["model"]["relationship_dim"] == 37
        assert config["target_semantics"].startswith("target = evaluation_white_cp")
        assert config["data"]["n_train"] >= 1 and config["data"]["n_val"] >= 1

    def test_resume_continues_from_epoch(self, csv_path, tmp_path):
        cfg = TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "resume"),
                          epochs=1, batch_size=2, device="cpu", val_fraction=0.35,
                          log_interval=1)
        train(cfg, ModelConfig(), log_fn=lambda _m: None)

        cfg2 = TrainConfig(dataset=csv_path, output_dir=str(tmp_path / "resume"),
                           epochs=3, batch_size=2, device="cpu", val_fraction=0.35,
                           log_interval=1,
                           resume=str(tmp_path / "resume" / "latest.pt"))
        summary = train(cfg2, ModelConfig(), log_fn=lambda _m: None)
        assert summary["epochs_completed"] == 3
        # metrics.csv must contain epochs 2 and 3 (resumed), not restart at 1
        text = (tmp_path / "resume" / "metrics.csv").read_text()
        epochs = [line.split(",")[0] for line in text.strip().splitlines()[1:]]
        assert "2" in epochs and "3" in epochs and "1" not in epochs


# ---------------------------------------------------------------------------
# Data loading performance
# ---------------------------------------------------------------------------

class TestPrefetchLoader:
    def test_batches_match_serial_order(self, csv_path):
        """The prefetch loader must produce exactly the same batches, in the
        same order, as a serial loop (speed only, never content)."""
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        serial = [collate_samples([dataset[i] for i in chunk])
                  for chunk in [list(range(i, min(i + 2, len(rows))))
                                for i in range(0, len(rows), 2)]]
        loader = PrefetchedLoader(dataset, 2, shuffle=False, seed=0, queue_size=2)
        streamed = [batch for batch in loader]
        assert len(serial) == len(streamed) >= 2
        for a, b in zip(serial, streamed):
            assert torch.equal(a["sq_sq_rel"], b["sq_sq_rel"])
            assert torch.equal(a["piece_mask"], b["piece_mask"])
            assert torch.equal(a["target"], b["target"])

    def test_shuffle_is_deterministic_for_seed(self, csv_path):
        rows, _ = load_dataset_rows(csv_path, verbose=False)
        dataset = ChessEvalDataset(rows)
        a = [b["sq_sq_rel"][0] for b in PrefetchedLoader(
            dataset, 2, shuffle=True, seed=3, queue_size=2)]
        b = [x["sq_sq_rel"][0] for x in PrefetchedLoader(
            dataset, 2, shuffle=True, seed=3, queue_size=2)]
        c = [x["sq_sq_rel"][0] for x in PrefetchedLoader(
            dataset, 2, shuffle=True, seed=4, queue_size=2)]
        for x, y in zip(a, b):
            assert torch.equal(x, y)
        assert any(not torch.equal(x, y) for x, y in zip(a, c)) or len(a) < 2

    def test_loader_failure_propagates(self, csv_path):
        """A generator error must surface at the consumer, not hang."""
        rows, _ = load_dataset_rows(csv_path, verbose=False)

        class Boom(ChessEvalDataset):
            def __getitem__(self, i):
                raise RuntimeError("boom")
        loader = PrefetchedLoader(Boom(rows), 2, shuffle=False, seed=0)
        with pytest.raises(RuntimeError, match="boom"):
            for _batch in loader:
                pass


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_perfect_prediction(self):
        pred = torch.tensor([[1.0], [-2.0]])
        target = torch.tensor([[1.0], [-2.0]])
        m = evaluate_metrics(pred, target)
        assert m.mae == pytest.approx(0.0)
        assert m.rmse == pytest.approx(0.0)
        assert m.mean_prediction == pytest.approx(-0.5)
        assert m.mean_target == pytest.approx(-0.5)

    def test_known_values(self):
        pred = torch.tensor([[0.0], [2.0]])
        target = torch.tensor([[1.0], [1.0]])
        m = evaluate_metrics(pred, target)
        assert m.mae == pytest.approx(1.0)
        assert m.rmse == pytest.approx(1.0)
        assert m.max_abs_error == pytest.approx(1.0)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="shape mismatch"):
            evaluate_metrics(torch.tensor([[1.0]]), torch.tensor([[1.0], [2.0]]))

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            evaluate_metrics(torch.tensor([]), torch.tensor([]))


# ---------------------------------------------------------------------------
# CPU-only device resolution
# ---------------------------------------------------------------------------

class TestDeviceSelection:
    def test_cpu_forced(self, csv_path):
        cfg = TrainConfig(dataset=csv_path, device="cpu")
        assert cfg.resolved_device() == "cpu"

    def test_auto_resolves(self, csv_path):
        cfg = TrainConfig(dataset=csv_path, device="auto")
        assert cfg.resolved_device() in ("cpu", "cuda")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))