"""
SIM-0.5 protocol-fix validation.

Each test corresponds to one flaw identified in external review and fixed in
code; a failing test means the corresponding fix regressed:

1. coordination target must not be reconstructible from piece count
   (eligible-pair normalization),
2. the material-composition residualizer must be deterministic and must
   orthogonalize a composition-explainable target,
3. position-wise tensor permutation must swap whole inputs while keeping
   targets attached to their own position (the sharp descriptor instrument),
4. component-aware splits must never straddle a game fragment,
5. the successor-hash key must ignore move counters (else adjacency is
   under-detected),
6. the residualized king-safety pipeline must actually reduce the target.

These tests use the real (unmodified) SaphNet code paths — the fixes live in
experiments and in the additive ``group_split_rows`` pipeline function.
"""

import chess
import pytest
import torch
import torch.nn as nn

from experiments.relationship_targets import generate_coordination_target
from experiments.relationship_targets import generate_king_safety_target
from experiments.relationship_targets.utils import (
    defenders_of,
    piece_squares,
    value_of,
)
from experiments.relationship_targets.residual import (
    COMPOSITION_DIM,
    MaterialResidualizer,
    composition_vector,
    within_inventory_r2,
)
from experiments.exp_relationship_ablations import (
    Cfg,
    RESIDUAL_TARGETS,
    build_records,
    evaluate_split,
)
from experiments.exp_dataset_audit import position_key, successor_keys
from experiments.sim03_harness import PositionRecord
from SaphNet.chess.dataset import sample_positions
from SaphNet.pipeline.dataset import group_split_rows, split_rows

W = chess.WHITE
K = chess.BLACK


def make_board(pieces: dict, turn: chess.Color = W) -> chess.Board:
    b = chess.Board(None)
    b.clear()
    b.turn = turn
    for name, piece in pieces.items():
        b.set_piece_at(chess.parse_square(name), piece)
    return b


# ---------------------------------------------------------------------------
# 1. coordination: piece-count independence
# ---------------------------------------------------------------------------

def test_coordination_deterministic():
    boards = list(sample_positions(seed=7, n_positions=40, max_ply=60))
    for b in boards[:10]:
        assert generate_coordination_target(b) == generate_coordination_target(b)


def test_coordination_not_predictable_from_composition():
    """Coordination is validated with the same composition-only instruments
    used for MCKE.

    Measured outcome (recorded in the report, not assumed): the pre-fix
    target was already NOT linearly composition-predictable — the flaw the
    review flagged ("solvable from piece count") never applied to this
    family. The eligible-pair normalization is kept as defensive scale
    control, and the decisive property tested here is that a model can only
    solve the fixed target by reading relationships, not material.

    Instruments: (a) the composition-only predictor's holdout R², (b) the
    exact-inventory oracle's within-inventory R².
    """
    boards = list(sample_positions(seed=11, n_positions=300, max_ply=70))
    train, holdout = boards[:220], boards[220:]

    def raw_unnormalized(b: chess.Board) -> float:
        # the pre-fix formula, reproduced exactly
        mover = b.turn
        enemy = chess.BLACK if mover == W else W
        own = sum(value_of(b, sq) * len(defenders_of(b, sq, mover))
                  for sq in piece_squares(b, mover))
        other = sum(value_of(b, sq) * len(defenders_of(b, sq, enemy))
                     for sq in piece_squares(b, enemy))
        return 0.1 * own - 0.05 * other

    raw_model = MaterialResidualizer().fit(train, raw_unnormalized)
    norm_model = MaterialResidualizer().fit(train, generate_coordination_target)
    r2_raw = raw_model.material_r2(holdout)
    r2_norm = norm_model.material_r2(holdout)
    inv_raw = within_inventory_r2(train, raw_unnormalized)
    inv_norm = within_inventory_r2(train, generate_coordination_target)
    print(f"\ncoordination: composition R^2 raw={r2_raw:.3f} norm={r2_norm:.3f}; "
          f"within-inventory R^2 raw={inv_raw:.3f} norm={inv_norm:.3f}")
    # the fixed target must not be solvable by a composition-only model
    assert r2_norm < 0.15, (
        f"coordination is composition-solvable: R^2={r2_norm:.3f}")
    # normalizing by eligible pieces must not have made it *more* material-driven
    assert inv_norm <= inv_raw + 0.05, (
        f"normalization increased material dominance: {inv_raw:.3f} -> {inv_norm:.3f}")


def test_coordination_single_piece_no_division_error():
    b = make_board({"e1": chess.Piece(chess.KING, W),
                    "e8": chess.Piece(chess.KING, K)})
    assert generate_coordination_target(b) == 0.0


def test_coordination_connected_structure_beats_isolated():
    """Pawn chain (defended pawns) scores above loose pawns, same material."""
    connected = make_board({
        "e1": chess.Piece(chess.KING, W),
        "e8": chess.Piece(chess.KING, K),
        "d2": chess.Piece(chess.PAWN, W),
        "e3": chess.Piece(chess.PAWN, W),
        "d6": chess.Piece(chess.PAWN, K),
        "e7": chess.Piece(chess.PAWN, K),
    })
    loose = make_board({
        "e1": chess.Piece(chess.KING, W),
        "e8": chess.Piece(chess.KING, K),
        "a2": chess.Piece(chess.PAWN, W),
        "h2": chess.Piece(chess.PAWN, W),
        "a7": chess.Piece(chess.PAWN, K),
        "h7": chess.Piece(chess.PAWN, K),
    })
    assert generate_coordination_target(connected) > generate_coordination_target(loose)


# ---------------------------------------------------------------------------
# 2. material residualizer
# ---------------------------------------------------------------------------

def test_composition_vector_counts_and_stm():
    b = make_board({"e1": chess.Piece(chess.KING, W),
                    "d1": chess.Piece(chess.QUEEN, W),
                    "a2": chess.Piece(chess.PAWN, W),
                    "e8": chess.Piece(chess.KING, K),
                    "d8": chess.Piece(chess.QUEEN, K)})
    vec = composition_vector(b)
    assert len(vec) == COMPOSITION_DIM
    assert vec[:5] == [1.0, 0.0, 0.0, 0.0, 1.0]   # white P count, white Q count
    assert vec[10] == 1.0                          # white to move
    b.turn = K
    assert composition_vector(b)[10] == 0.0


def test_residualizer_recovers_known_composition_function():
    boards = list(sample_positions(seed=3, n_positions=120, max_ply=60))
    # target = exactly a function of composition -> unshrunk residual must vanish
    fn = lambda b: 0.5 * composition_vector(b)[0] - 0.25 * composition_vector(b)[10]
    resid = MaterialResidualizer(shrink=0.0).fit_with_fn(boards, fn)
    residuals = [abs(resid.residual(b)) for b in boards]
    assert max(residuals) < 1e-3
    assert resid.material_r2(boards) > 0.999


def test_residualizer_shrinkage_interpolates_to_global_mean():
    boards = list(sample_positions(seed=3, n_positions=120, max_ply=60))
    fn = generate_king_safety_target
    resid = MaterialResidualizer(shrink=5.0).fit(boards, fn)
    unshrunk = MaterialResidualizer(shrink=0.0).fit(boards, fn)
    b = boards[0]
    entry_key = tuple(composition_vector(b))
    group_mean = unshrunk.predict_material(b)
    global_mean = resid._global_mean
    shrunk = resid.predict_material(b)
    # lies strictly between the exact group mean and the global mean
    lo, hi = sorted((group_mean, global_mean))
    assert lo - 1e-9 <= shrunk <= hi + 1e-9
    assert shrunk != group_mean or group_mean == global_mean


def test_residualizer_deterministic():
    boards = list(sample_positions(seed=5, n_positions=80, max_ply=50))
    r1 = MaterialResidualizer().fit(boards, generate_king_safety_target)
    r2 = MaterialResidualizer().fit(boards, generate_king_safety_target)
    for b in boards[:20]:
        assert r1.predict_material(b) == r2.predict_material(b)
        assert r1.residual(b) == r2.residual(b)


def test_residualizer_requires_fit():
    r = MaterialResidualizer()
    b = chess.Board()
    with pytest.raises(RuntimeError):
        r.predict_material(b)
    with pytest.raises(RuntimeError):
        r.material_r2([b])


def test_residualizer_rejects_bad_shrink_and_empty_fit():
    with pytest.raises(ValueError):
        MaterialResidualizer(shrink=-1.0)
    with pytest.raises(ValueError):
        MaterialResidualizer().fit([], generate_king_safety_target)


def test_king_safety_target_is_material_explainable():
    """Diagnostic behind the MCKE fix: the RAW king-safety target is largely
    explained by exact piece inventory — that is what motivated residualizing.

    Uses the runner's own sampling configuration (max_ply=90).
    """
    boards = list(sample_positions(seed=21, n_positions=800, max_ply=90))
    train, holdout = boards[:600], boards[200:]
    inv = within_inventory_r2(holdout, generate_king_safety_target)
    resid = MaterialResidualizer().fit(train, generate_king_safety_target)
    r2 = resid.material_r2(holdout)
    print(f"\nking safety: within-inventory R^2={inv:.3f}, "
          f"composition-predictor holdout R^2={r2:.3f}")
    # the oracle inventory predictor explains most of the variance...
    assert inv > 0.6, f"raw king-safety target not inventory-dominated: {inv:.3f}"
    # ...and residualization removes a large part of it
    inv_resid = within_inventory_r2(holdout, resid.residual)
    assert inv_resid < inv - 0.15, (
        f"MCKE residual still inventory-dominated: {inv:.3f} -> {inv_resid:.3f}")


def test_mcke_residual_not_degenerate():
    """The residual must keep positional variance to be a learnable target."""
    boards = list(sample_positions(seed=21, n_positions=600, max_ply=90))
    resid = MaterialResidualizer().fit(boards, generate_king_safety_target)
    values = [resid.residual(b) for b in boards]
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    raw_values = [resid.raw(b) for b in boards]
    raw_std = (sum((v - sum(raw_values) / len(raw_values)) ** 2
                   for v in raw_values) / len(raw_values)) ** 0.5
    assert std > 0.05 * raw_std, "residual collapsed: no positional signal left"
    assert std < raw_std, "residual did not remove any composition variance"


# ---------------------------------------------------------------------------
# 3. position-wise tensor permutation instrument
# ---------------------------------------------------------------------------

class _DescriptorEcho(nn.Module):
    """Dummy model whose output is the mean descriptor value of the position."""

    def forward(self, si, pi, pm, a, b_, c, d_):
        return d_.mean(dim=(1, 2, 3)).reshape(-1, 1)


def _records(n: int, seed: int = 1):
    recs = []
    seen = set()
    for b in sample_positions(seed=seed, n_positions=4 * n, max_ply=40):
        if b.fen() in seen:
            continue
        seen.add(b.fen())
        rec = PositionRecord(b, with_target=False)
        rec.target = float(len(recs))  # distinct targets expose mis-pairing
        recs.append(rec)
        if len(recs) == n:
            break
    return recs


def test_permuted_eval_swaps_inputs_keeps_targets():
    n = 6
    records = {"val": _records(n)}
    model = _DescriptorEcho()
    ref_p, ref_t = evaluate_split(model, records, cfg=None, device=torch.device("cpu"))
    perm_p, perm_t = evaluate_split(model, records, cfg=None,
                                    device=torch.device("cpu"),
                                    ablate_group="permuted", seed=0)
    # same multiset of predictions (inputs merely reordered between positions)
    assert torch.allclose(torch.sort(perm_p.flatten()).values,
                          torch.sort(ref_p.flatten()).values)
    # every target stays attached to its own position
    assert torch.allclose(perm_t, ref_t)
    # and the pairing really did change (otherwise the test proves nothing)
    assert not torch.allclose(perm_p, ref_p)


def test_zeroed_eval_kills_descriptor_dependence():
    records = {"val": _records(4)}
    model = _DescriptorEcho()
    p, t = evaluate_split(model, records, cfg=None, device=torch.device("cpu"),
                          ablate_group="__all__")
    assert torch.allclose(p, torch.zeros_like(p))


# ---------------------------------------------------------------------------
# 4. component-aware (group) split
# ---------------------------------------------------------------------------

def _rows(n_groups: int, per_group: int):
    rows = []
    for g in range(n_groups):
        for i in range(per_group):
            rows.append({"position_key": f"g{g}_{i}", "group": g,
                         "event": f"e{g}", "site": "s", "date": "d",
                         "round": "-"})
    return rows


def test_group_split_never_straddles_a_group():
    rows = _rows(50, 4)
    train, val = group_split_rows(rows, 0.2, seed=1, group_fn=lambda r: r["group"])
    assert train and val
    train_groups = {r["group"] for r in train}
    assert not (train_groups & {r["group"] for r in val})
    assert len(val) >= 4  # at least one whole group


def test_group_split_deterministic_and_fraction_reasonable():
    rows = _rows(200, 3)
    t1, v1 = group_split_rows(rows, 0.1, seed=1234, group_fn=lambda r: r["group"])
    t2, v2 = group_split_rows(rows, 0.1, seed=1234, group_fn=lambda r: r["group"])
    assert [r["position_key"] for r in v1] == [r["position_key"] for r in v2]
    assert abs(len(v1) / len(rows) - 0.1) <= 3 / len(rows) + 1e-9


def test_group_split_rejects_bad_fraction_and_empty():
    rows = _rows(3, 2)
    with pytest.raises(ValueError):
        group_split_rows(rows, 1.5, seed=0, group_fn=lambda r: r["group"])
    with pytest.raises(ValueError):
        group_split_rows([], 0.1, seed=0, group_fn=lambda r: r["group"])


def test_group_split_default_key_uses_pgn_provenance():
    rows = _rows(6, 2)  # group column present, but default key ignores it
    train, val = group_split_rows(rows, 0.3, seed=2)
    assert train and val
    train_keys = {r["position_key"] for r in train}
    overlap = [r for r in val if r["position_key"] in train_keys]
    assert not overlap


def test_row_split_still_enforces_no_exact_duplicates():
    rows = _rows(10, 5)
    train, val = split_rows(rows, 0.2, seed=3)
    train_keys = {r["position_key"] for r in train}
    assert not [r for r in val if r["position_key"] in train_keys]


# ---------------------------------------------------------------------------
# 5. successor-hash key ignores move counters
# ---------------------------------------------------------------------------

def test_position_key_ignores_move_counters():
    a = position_key("8/8/8/8/8/8/8/K6k w - - 0 1")
    b = position_key("8/8/8/8/8/8/8/K6k w - - 7 99")
    assert a == b


def test_successor_keys_are_legal_positions():
    b = chess.Board()
    keys = successor_keys(b)
    assert len(keys) == 20  # the tactical truth every engine agrees on
    for key in keys:
        chess.Board(key)  # must parse
    stalemate = make_board({"a8": chess.Piece(chess.KING, K),
                            "h8": chess.Piece(chess.KING, W),
                            "b6": chess.Piece(chess.QUEEN, W),
                            "c7": chess.Piece(chess.ROOK, W)})
    # black to move is not stalemated; but a true stalemate has no successors
    mate = make_board({"a8": chess.Piece(chess.KING, K),
                       "b6": chess.Piece(chess.ROOK, W),
                       "c7": chess.Piece(chess.QUEEN, W),
                       "h8": chess.Piece(chess.KING, W)}, turn=K)
    if mate.is_stalemate() or mate.is_checkmate():
        assert successor_keys(mate) == []


# ---------------------------------------------------------------------------
# 6. residualized king-safety pipeline
# ---------------------------------------------------------------------------

def test_residualized_target_is_smaller_than_raw():
    """End-to-end: the residualized pipeline produces a smaller-variance
    (composition-stripped) target that is still non-degenerate."""
    cfg = Cfg(n_train=60, n_val=12, epochs=1)
    records = build_records("king_safety_residual", 0, cfg)
    resid = [r.target for r in records["train"]]
    raw = [generate_king_safety_target(r.board) for r in records["train"]]
    resid_mean = sum(resid) / len(resid)
    resid_std = (sum((v - resid_mean) ** 2 for v in resid) / len(resid)) ** 0.5
    raw_mean = sum(raw) / len(raw)
    raw_std = (sum((v - raw_mean) ** 2 for v in raw) / len(raw)) ** 0.5
    assert resid_std < raw_std
    assert resid_std > 0.0


def test_residual_target_registered():
    assert "king_safety_residual" in RESIDUAL_TARGETS


# ---------------------------------------------------------------------------
# 7. nonlinear composition baseline + inventory-split reporting
# ---------------------------------------------------------------------------

def test_piece_count_mlp_is_a_composition_only_probe():
    from experiments.sim03_harness import NUM_PIECE_TYPES, PieceCountMLP

    model = PieceCountMLP()
    B = 3
    si = torch.zeros(B, 64, dtype=torch.long)
    pi = torch.full((B, 32), 12, dtype=torch.long)
    pi[0, 0] = 0
    pi[1, 0] = 1
    pi[2, 1] = 0
    pm = torch.zeros(B, 32, dtype=torch.bool)
    pm[0, 0] = True
    pm[1, 0] = True
    pm[2, 1] = True
    out = model(si, pi, pm)
    assert out.shape == (B, 1)
    assert model.count_parameters() == 12 * 48 + 48 + 48 + 1  # 673
    # zero-initialized like the linear probe: starts at the target mean
    assert torch.allclose(out, torch.zeros_like(out))


def test_inventory_split_smoke_run(monkeypatch, tmp_path):
    """Full CLI path with the new MLP arm and inventory-split reporting,
    writing to throwaway files (canonical results stay untouched)."""
    import csv
    import sys

    import experiments.exp_relationship_ablations as runner

    results = tmp_path / "results.csv"
    detail = tmp_path / "inventory.csv"
    monkeypatch.setattr(runner, "RESULTS_FILE", str(results))
    monkeypatch.setattr(runner, "INVENTORY_SPLIT_FILE", str(detail))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", [
        "exp", "--target", "coordination", "--seeds", "0", "--epochs", "1",
        "--arm", "material_only_mlp", "--limit-train", "16",
        "--inventory-split",
    ])
    runner.main()

    rows = list(csv.DictReader(open(results)))
    assert len(rows) == 1
    assert rows[0]["arm"] == "material_only_mlp"
    assert rows[0]["params"] == "673"
    assert rows[0]["n"] == "120"

    detail_rows = list(csv.DictReader(open(detail)))
    subsets = {r["subset"] for r in detail_rows}
    assert subsets <= {"seen", "unseen"}
    assert detail_rows  # at least one subset recorded
    # subsets must partition the val set
    assert sum(int(r["n"]) for r in detail_rows) == 120

# ---------------------------------------------------------------------------
# 8. pipeline opt-in group-aware split (leakage fix, usable in future runs)
# ---------------------------------------------------------------------------

def _provenance_csv(path: str, n_games: int = 4, per_game: int = 5) -> str:
    """Tiny dataset with PGN provenance columns and legal FENs."""
    import csv as _csv
    boards = list(sample_positions(seed=42, n_positions=n_games * per_game,
                                   max_ply=40))
    with open(path, "w", newline="") as fh:
        writer = _csv.writer(fh)
        writer.writerow(["fen", "position_key", "evaluation_white_cp",
                         "event", "site", "date", "round"])
        for i, b in enumerate(boards):
            fen = b.fen()
            writer.writerow([fen, " ".join(fen.split()[:4]), (i % 7) - 3,
                             f"game{i // per_game}", "site", "2025.01.01", "-"])
    return path


def test_pipeline_group_split_keeps_game_fragments_whole(tmp_path):
    from SaphNet.pipeline.config import TrainConfig
    from SaphNet.pipeline.dataset import build_datasets

    path = _provenance_csv(str(tmp_path / "prov.csv"))
    cfg = TrainConfig(dataset=path, group_split=True, val_fraction=0.25,
                      seed=7, limit=None)
    train_ds, val_ds, info = build_datasets(cfg, verbose=False)
    assert info["group_split"] is True
    assert len(train_ds) > 0 and len(val_ds) > 0
    train_games = {r["event"] for r in train_ds.rows}
    overlap = [r for r in val_ds.rows if r["event"] in train_games]
    assert not overlap, f"{len(overlap)} val rows share a game key with train"


def test_pipeline_default_split_unchanged(tmp_path):
    """group_split defaults to False (historical split preserved)."""
    from SaphNet.pipeline.config import TrainConfig
    from SaphNet.pipeline.dataset import build_datasets, load_dataset_rows, split_rows

    path = _provenance_csv(str(tmp_path / "prov2.csv"))
    cfg = TrainConfig(dataset=path, val_fraction=0.25, seed=7, limit=None)
    train_ds, val_ds, info = build_datasets(cfg, verbose=False)
    assert info["group_split"] is False
    rows, _ = load_dataset_rows(path, dedupe=True, verbose=False)
    ref_train, ref_val = split_rows(rows, 0.25, 7)
    assert len(train_ds) == len(ref_train)
    assert len(val_ds) == len(ref_val)


def test_pipeline_cli_exposes_group_split_flag():
    from SaphNet.pipeline.cli import build_parser
    args = build_parser().parse_args(
        ["train", "--group-split", "--dataset", "x.csv", "--epochs", "1"])
    assert args.group_split is True
    args = build_parser().parse_args(["train", "--dataset", "x.csv"])
    assert args.group_split is False


# ---------------------------------------------------------------------------
# 9. SIM-0.5.1 per-group instruments (tactical pawn-structure investigation)
# ---------------------------------------------------------------------------

def test_parse_arm_treatments():
    from experiments.exp_relationship_ablations import parse_arm

    assert parse_arm("full")["train"] == parse_arm("full")["eval"]
    assert parse_arm("full")["train"]["ablate_group"] is None
    for arm in ("zeroed", "randomized", "no_defense"):
        assert parse_arm(arm)["train"] == parse_arm(arm)["eval"]
    assert parse_arm("no_defense")["train"]["ablate_group"] == "defense"
    # eval-only arms train full and disable at eval
    assert parse_arm("eval_zeroed")["train"]["ablate_group"] is None
    assert parse_arm("eval_zeroed")["eval"]["ablate_group"] == "__all__"
    assert parse_arm("eval_permuted")["eval"]["ablate_group"] == "permuted"
    assert parse_arm("eval_zeroed:pawn_structure")["eval"]["ablate_group"] == "pawn_structure"
    assert parse_arm("eval_permuted:pawn_structure")["eval"]["ablate_group"] == "permuted:pawn_structure"
    # train-scrambled-one-group evaluates with full descriptors
    t = parse_arm("randomized:pawn_structure")
    assert t["train"]["randomize"] is True
    assert t["train"]["randomize_group"] == "pawn_structure"
    assert t["eval"] == {"ablate_group": None, "randomize": False,
                         "randomize_group": None}
    with pytest.raises(ValueError):
        parse_arm("not_an_arm")


def test_group_mask_and_mix_group():
    from experiments.exp_relationship_ablations import group_mask, mix_group
    from SaphNet.chess.tasks import DESCRIPTOR_GROUPS

    mask = group_mask("pawn_structure")
    assert mask.shape == (37,)
    assert int(mask.sum()) == len(DESCRIPTOR_GROUPS["pawn_structure"])
    channels = DESCRIPTOR_GROUPS["pawn_structure"]
    for c in channels:
        assert mask[c] == 1.0
    others = [c for c in range(37) if c not in channels]
    assert all(mask[c] == 0.0 for c in others)

    own = torch.randn(2, 3, 37)
    donor = torch.randn(2, 3, 37)
    mixed = mix_group(own, donor, "pawn_structure")
    assert torch.equal(mixed[..., others], own[..., others])
    assert torch.equal(mixed[..., channels], donor[..., channels])


def test_randomize_channels_touches_only_the_group():
    from experiments.exp_relationship_ablations import (
        group_mask,
        randomize_channels,
    )
    from SaphNet.chess.tasks import DESCRIPTOR_GROUPS

    gen = torch.Generator().manual_seed(0)
    t = torch.rand(1, 4, 4, 37, generator=gen)
    before_other = t[..., [c for c in range(37)
                           if c not in DESCRIPTOR_GROUPS["pawn_structure"]]].clone()
    out = randomize_channels(t, "pawn_structure", gen)
    assert out.shape == t.shape
    assert torch.equal(out[..., [c for c in range(37)
                                 if c not in DESCRIPTOR_GROUPS["pawn_structure"]]],
                       before_other)
    assert (out >= 0).all() and (out <= 1).all()
    assert not torch.equal(out[..., DESCRIPTOR_GROUPS["pawn_structure"]],
                           t[..., DESCRIPTOR_GROUPS["pawn_structure"]])


def test_per_group_permuted_eval_keeps_other_channels_attached():
    """eval_permuted:<group>: only that group's channels move between
    positions; models can detect the wiring because a descriptor echo on the
    group sees the donor's values while everything else stays put."""
    import experiments.exp_relationship_ablations as runner

    class _PawnEcho(nn.Module):
        def forward(self, si, pi, pm, a, b_, c, d_):
            from experiments.exp_relationship_ablations import group_mask
            m = group_mask("pawn_structure")
            return (d_ * m).sum(dim=(1, 2, 3)).reshape(-1, 1)

    n = 5
    records = {"val": _records(n)}
    model = _PawnEcho()
    ref_p, ref_t = evaluate_split(model, records, cfg=None,
                                  device=torch.device("cpu"))
    perm_p, perm_t = evaluate_split(model, records, cfg=None,
                                    device=torch.device("cpu"),
                                    ablate_group="permuted:pawn_structure",
                                    seed=0)
    assert not torch.allclose(perm_p, ref_p)
    assert torch.allclose(perm_t, ref_t)
    # every permuted prediction equals SOME position's unpermuted pawn sum
    for v in perm_p.flatten().tolist():
        assert any(abs(v - r) < 1e-6 for r in ref_p.flatten().tolist())


# ---------------------------------------------------------------------------
# 10. per-seed paired-difference analysis
# ---------------------------------------------------------------------------

def test_paired_diffs_pairs_by_seed():
    from experiments.analyze_sim05_fixes import fmt_paired, paired_diffs

    rows = []
    for seed, (full, arm) in enumerate([(0.10, 0.12), (0.20, 0.18),
                                        (0.30, 0.33)]):
        rows.append({"target": "t", "seed": str(seed), "arm": "full",
                     "loss": full})
        rows.append({"target": "t", "seed": str(seed), "arm": "zeroed",
                     "loss": arm})
    diffs = paired_diffs(rows, "t", "zeroed")
    assert len(diffs) == 3
    assert abs(diffs[0] - 0.02) < 1e-9
    assert abs(diffs[1] + 0.02) < 1e-9     # seed 1 goes the other way
    assert abs(diffs[2] - 0.03) < 1e-9
    out = fmt_paired(diffs)
    assert out.startswith("\u0394\u0304 +0.01000")
    assert "[mixed signs]" in out          # mixed signs must be flagged
    # a consistent effect reports a single sign
    assert "[consistent +]" in fmt_paired([0.01, 0.02, 0.03])
    assert "[consistent -]" in fmt_paired([-0.01, -0.02, -0.03])
    # no reference rows -> no diffs
    assert paired_diffs(rows, "t", "material_only") == []


def test_paired_diffs_ignores_other_targets_and_arms():
    from experiments.analyze_sim05_fixes import paired_diffs

    rows = [{"target": "t", "seed": "0", "arm": "full", "loss": 1.0},
            {"target": "t", "seed": "0", "arm": "zeroed", "loss": 1.1},
            {"target": "other", "seed": "0", "arm": "full", "loss": 5.0}]
    diffs = paired_diffs(rows, "t", "zeroed")
    assert len(diffs) == 1 and abs(diffs[0] - 0.1) < 1e-9


# ---------------------------------------------------------------------------
# 11. target-linearity (circularity) probe
# ---------------------------------------------------------------------------

def test_pooled_features_match_the_linear_probe_dimension():
    from experiments.exp_target_linearity import pooled_features
    from experiments.sim03_harness import PositionRecord
    from SaphNet.chess.dataset import sample_positions

    board = next(iter(sample_positions(seed=1, n_positions=1, max_ply=5)))
    feats = pooled_features(PositionRecord(board, with_target=False))
    assert feats.shape == (37 * (64 + 64 + 32 + 32),)


def test_ridge_r2_perfect_on_noise_free_linear_target():
    import numpy as np

    from experiments.exp_target_linearity import ridge_r2

    rng = np.random.default_rng(0)
    X = rng.random((50, 5))
    y = X @ np.array([1.0, -2.0, 0.5, 0.0, 3.0]) + 0.25
    r2 = ridge_r2(X, y, alpha=1e-8)
    assert r2 > 0.999
