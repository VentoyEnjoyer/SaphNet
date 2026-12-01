"""
SIM-0.5 Phase 4 — relationship-sensitive ablations.

For each target family, trains the **unmodified** SIM-0.2 model under:

  full                 full descriptors (reference)
  zeroed               all descriptors zero
  randomized           same shapes, shuffled values (no chess structure)
  no_<group>           one descriptor group zeroed
  no_expected          every group the target is expected to need, zeroed
  baseline             linear probe over the pooled descriptor channels

Multiple seeds per arm; per-seed rows plus a mean/std summary are written to
`experiments/results/sim05_ablations.csv`.

Usage:
  python -m experiments.exp_relationship_ablations --target king_safety \
      --seeds 0 1 2 --epochs 4 --arm full
  python -m experiments.exp_relationship_ablations --target tactical \
      --seeds 0 1 2 --epochs 4          # all arms
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from SaphNet.chess import RELATIONSHIP_DIM, build_inputs, sample_positions
from SaphNet.pipeline.config import ModelConfig
from SaphNet.pipeline.engine import build_loss, build_model
from SaphNet.pipeline.metrics import evaluate_metrics
from experiments.relationship_targets import (
    generate_attack_target,
    generate_coordination_target,
    generate_defense_target,
    generate_king_safety_target,
    generate_tactical_target,
)
from experiments.sim03_harness import PositionRecord

MODEL = ModelConfig()
RESULTS_FILE = "experiments/results/sim05_ablations.csv"
ARM_ORDER = ["full", "zeroed", "randomized", "baseline"]
ARM_ORDER += [f"no_{g}" for g in ("occupancy", "attack", "defense",
                                 "alignment", "control", "pawn_structure",
                                 "king_safety")]

TARGETS = {
    "king_safety": generate_king_safety_target,
    "tactical": generate_tactical_target,
    "coordination": generate_coordination_target,
    "attack": generate_attack_target,
    "defense": generate_defense_target,
}

# groups each target is *expected* to depend on (falsifiable prediction)
EXPECTED_GROUPS = {
    "king_safety": ["attack", "defense", "king_safety"],
    "tactical": ["attack", "defense"],
    "coordination": ["defense", "pawn_structure", "alignment"],
    "attack": ["attack", "control"],
    "defense": ["defense", "control", "king_safety"],
}


@dataclass
class Cfg:
    n_train: int = 600
    n_val: int = 120
    max_ply: int = 90
    hidden_dim: int = 48
    num_blocks: int = 2
    epochs: int = 4
    lr: float = 1e-3
    batch: int = 16


def build_records(target_name: str, seed: int, cfg: Cfg):
    """Build task records (descriptors + relationship target) for one seed."""
    gen = TARGETS[target_name]
    seen: set[str] = set()
    splits: dict[str, list] = {}
    for name, n in (("train", cfg.n_train), ("val", cfg.n_val)):
        boards = []
        for board in sample_positions(
                seed=seed * 1000 + {"train": 1, "val": 2}[name],
                n_positions=n, max_ply=cfg.max_ply):
            if board.fen() not in seen:
                seen.add(board.fen())
                boards.append(board)
        splits[name] = boards

    records = {}
    for name, boards in splits.items():
        recs = []
        for board in boards:
            rec = PositionRecord(board, with_target=False)
            rec.target = gen(board)
            recs.append(rec)
        records[name] = recs
    return records


class LinearProbe(nn.Module):
    """Conventional baseline: one linear layer over pooled descriptor channels."""

    def __init__(self, dim: int = 37 * (64 + 64 + 32 + 32)):
        super().__init__()
        self.net = nn.Linear(dim, 1)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def forward(self, _si, _pi, piece_mask, sq_sq_rel, sq_pc_rel,
                pc_sq_rel, pc_pc_rel):
        pooled = torch.cat([
            sq_sq_rel.mean(dim=2).flatten(1),
            sq_pc_rel.mean(dim=2).flatten(1),
            pc_sq_rel.mean(dim=2).flatten(1),
            pc_pc_rel.mean(dim=2).flatten(1),
        ], dim=-1)
        return self.net(pooled)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def apply_arm(batch, device, ablate_group=None, randomize=False):
    """
    Apply the requested descriptor treatment to a ``sim03_harness.Batch`` and
    return the flat argument tuple for the model.
    """
    from SaphNet.chess.tasks import ablate

    rels = {k: getattr(batch, k).to(device) for k in
            ("sq_sq_rel", "sq_pc_rel", "pc_sq_rel", "pc_pc_rel")}
    if ablate_group == "__all__":
        rels = {k: torch.zeros_like(v) for k, v in rels.items()}
    elif ablate_group is not None:
        rels = ablate(rels, ablate_group)
    if randomize:
        g = torch.Generator(device="cpu").manual_seed(123)
        rels = {k: (torch.randn(v.shape, generator=g).to(v.device) * v.std()
                    + v.mean()).clamp(0.0, 1.0) for k, v in rels.items()}
    return (
        batch.square_indices.to(device), batch.piece_indices.to(device),
        batch.piece_mask.to(device), rels["sq_sq_rel"], rels["sq_pc_rel"],
        rels["pc_sq_rel"], rels["pc_pc_rel"],
    )

def run_arm(model, records, cfg: Cfg, *, device, arm: str
            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Train and evaluate one ablation arm (returns val predictions, targets)."""
    ablate_group = None
    randomize = False
    if arm == "zeroed":
        ablate_group = "__all__"
    elif arm == "randomized":
        randomize = True
    elif arm.startswith("no_"):
        ablate_group = arm.replace("no_", "")

    loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=0.01)

    for _epoch in range(cfg.epochs):
        model.train()
        for rec in records["train"]:
            batch, targets, _mask = rec.to(device)
            si, pi, pm, a, b_, c, d_ = apply_arm(batch, device, ablate_group,
                                                 randomize)
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(si, pi, pm, a, b_, c, d_), targets).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    model.eval()
    pred_list, target_list = [], []
    with torch.no_grad():
        for rec in records["val"]:
            batch, targets, _mask = rec.to(device)
            si, pi, pm, a, b_, c, d_ = apply_arm(batch, device, ablate_group,
                                                 randomize)
            out = model(si, pi, pm, a, b_, c, d_)
            pred_list.append(out.detach().cpu())
            target_list.append(targets.cpu())
    return torch.cat(pred_list), torch.cat(target_list)


def build_model_for_arm(arm: str, cfg: Cfg, device):
    if arm == "baseline":
        return LinearProbe().to(device)
    return build_model(ModelConfig(hidden_dim=cfg.hidden_dim,
                                   relationship_dim=RELATIONSHIP_DIM,
                                   num_sim_blocks=cfg.num_blocks)).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=list(TARGETS), default="king_safety")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--arm", default=None, help="run only one arm")
    parser.add_argument("--limit-train", type=int, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Cfg(epochs=args.epochs)
    if args.limit_train:
        cfg.n_train = args.limit_train
    arms = [args.arm] if args.arm else list(ARM_ORDER)

    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    write_header = not os.path.exists(RESULTS_FILE)

    print(f"SIM-0.5 relationship ablations: target={args.target} "
          f"seeds={args.seeds} on {device}", flush=True)
    print(f"architecture: unmodified SIM-0.2 (hidden_dim={cfg.hidden_dim}, "
          f"{cfg.num_blocks} blocks)", flush=True)

    for seed in args.seeds:
        records = build_records(args.target, seed, cfg)
        for arm in arms:
            model = build_model_for_arm(arm, cfg, device)
            torch.manual_seed(seed)
            t0 = time.perf_counter()
            p, t = run_arm(model, records, cfg, device=device, arm=arm)
            metrics = evaluate_metrics(p, t, nn.SmoothL1Loss())
            row = {"target": args.target, "seed": seed, "arm": arm,
                   "loss": round(metrics.mean_loss, 6),
                   "mae": round(metrics.mae, 6),
                   "rmse": round(metrics.rmse, 6),
                   "params": model.count_parameters(),
                   "n": metrics.n,
                   "runtime_s": round(time.perf_counter() - t0, 1)}
            with open(RESULTS_FILE, "a", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                if write_header:
                    writer.writeheader()
                    write_header = False
                writer.writerow(row)
            print(f"  seed={seed} {arm:16s} loss={row['loss']:.5f}", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---- summary -----------------------------------------------------------
    rows = list(csv.DictReader(open(RESULTS_FILE)))
    print("\n======== SUMMARY (mean ± std over seeds) ========")
    ref = statistics.mean([float(r["loss"]) for r in rows
                           if r["target"] == args.target and r["arm"] == "full"
                           and r["seed"] in {str(s) for s in args.seeds}])
    arms_present = sorted({r["arm"] for r in rows
                            if r["target"] == args.target})
    for arm in arms_present:
        vals = [float(r["loss"]) for r in rows
                if r["target"] == args.target and r["arm"] == arm]
        if len(vals) < 2:
            continue
        print(f"  {arm:16s} {statistics.mean(vals):.5f} ± "
              f"{statistics.pstdev(vals):.5f} (n={len(vals)}) "
              f"Δ {statistics.mean(vals) - ref:+.5f}")
    print(f"\nwrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()