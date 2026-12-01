"""
SIM-0.5 Phase 4 — relationship-sensitive ablations.

For each target family, trains the **unmodified** SIM-0.2 model under:

  full                 full descriptors (reference)
  material_only        piece-count histogram only (composition-only baseline)
  baseline             linear probe over the pooled descriptor channels
  zeroed               all descriptors zero (train *and* eval)
  randomized           same shapes, shuffled values, independent per channel
                       (train *and* eval; known flaw: can build impossible
                       channel combinations → distribution shift)
  eval_zeroed          trained on full descriptors, evaluated with every
                       descriptor tensor zeroed
  eval_permuted        trained on full descriptors, evaluated with whole
                       position inputs swapped between validation positions
                       (position-wise tensor permutation: within-position
                       consistency is preserved, cross-position identity is
                       broken — the sharp instrument for "does the model read
                       the descriptors at all?")
  no_<group>           one descriptor group zeroed (train and eval)

SIM-0.5.1 adds per-group variants of the same instruments (currently used for
the tactical pawn-structure investigation):

  eval_zeroed:<group>     train full, zero ONE group at eval only
  eval_permuted:<group>   train full, permute ONE group's channels between
                          validation positions at eval only (all other
                          channels stay attached to their own position)
  randomized:<group>      train with ONE group's channels scrambled (same
                          distribution, no chess structure), evaluate full

Multiple seeds per arm; per-seed rows plus a mean/std summary are written to
`experiments/results/sim05_ablations.csv`.

Targets ending in ``_residual`` (currently ``king_safety_residual``) first fit
the material-composition residualizer (see
``experiments/relationship_targets/residual.py``) on the *training* boards, so
the model regresses the composition-orthogonal part of the raw target.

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
from experiments.relationship_targets.residual import (
    MaterialResidualizer,
    composition_vector,
    within_inventory_r2,
)
from experiments.sim03_harness import (
    PieceCountBaseline,
    PieceCountMLP,
    PositionRecord,
)

MODEL = ModelConfig()
RESULTS_FILE = "experiments/results/sim05_ablations.csv"
INVENTORY_SPLIT_FILE = "experiments/results/sim05_inventory_split.csv"
ARM_ORDER = ["full", "material_only", "material_only_mlp", "baseline",
             "zeroed", "randomized", "eval_zeroed", "eval_permuted"]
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

# targets whose labels are material-residualized before training
RESIDUAL_TARGETS = {"king_safety_residual": "king_safety"}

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


def build_records(target_name: str, seed: int, cfg: Cfg, inventory_split: bool = False):
    """Build task records (descriptors + relationship target) for one seed.

    For ``*_residual`` targets the material-composition residualizer is fit on
    the *training* boards only (never on validation), and every record's
    target becomes K − K̂(M(P)).

    With ``inventory_split`` every record carries ``inventory_seen``: whether
    its exact piece inventory also occurs in the training split. Validation
    rows can then be scored separately for seen vs unseen inventories, which
    measures how much of a residual target's apparent solvability is just
    inventory memorization.
    """
    residualize = target_name in RESIDUAL_TARGETS
    gen = TARGETS[RESIDUAL_TARGETS.get(target_name, target_name)]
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

    if residualize:
        residualizer = MaterialResidualizer().fit_with_fn(
            splits["train"], gen)
        r2_inv = within_inventory_r2(splits["train"], gen)
        r2_model = residualizer.material_r2(splits["train"])
        raw = [gen(b) for b in splits["train"]]
        resid = [residualizer.residual(b) for b in splits["train"]]
        raw_std = (sum((v - sum(raw) / len(raw)) ** 2 for v in raw)
                   / len(raw)) ** 0.5
        resid_std = (sum((v - sum(resid) / len(resid)) ** 2 for v in resid)
                     / len(resid)) ** 0.5
        print(f"  [mcke] raw target: within-inventory R^2 = {r2_inv:.3f} "
              f"(material explains {r2_inv:.0%} of variance), "
              f"composition-predictor train R^2 = {r2_model:.3f}; "
              f"residual std = {resid_std:.5f} vs raw std = {raw_std:.5f}",
              flush=True)
        gen = residualizer.residual

    records = {}
    train_inventories = ({tuple(composition_vector(b)) for b in splits["train"]}
                         if inventory_split else None)
    for name, boards in splits.items():
        recs = []
        for board in boards:
            rec = PositionRecord(board, with_target=False)
            rec.target = gen(board)
            if inventory_split:
                rec.inventory_seen = (tuple(composition_vector(board))
                                      in train_inventories)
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


def apply_arm(batch, device, ablate_group=None, randomize=False,
              randomize_group=None):
    """
    Apply the requested descriptor treatment to a ``sim03_harness.Batch`` and
    return the flat argument tuple for the model.

    ``randomize_group`` restricts randomization to ONE descriptor group's
    channels (SIM-0.5.1 instrument: "does training with this group scrambled
    hurt?"), leaving all other channels untouched.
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
        if randomize_group is None:
            rels = {k: (torch.randn(v.shape, generator=g).to(v.device) * v.std()
                        + v.mean()).clamp(0.0, 1.0) for k, v in rels.items()}
        else:
            rels = {k: randomize_channels(v, randomize_group, g)
                    for k, v in rels.items()}
    return (
        batch.square_indices.to(device), batch.piece_indices.to(device),
        batch.piece_mask.to(device), rels["sq_sq_rel"], rels["sq_pc_rel"],
        rels["pc_sq_rel"], rels["pc_pc_rel"],
    )


# channel mask cache for the per-group instruments
_GROUP_MASKS: dict[str, torch.Tensor] = {}


def group_mask(group: str) -> torch.Tensor:
    """37-dim mask: 1.0 on `group`'s channels, 0.0 elsewhere (cached)."""
    if group not in _GROUP_MASKS:
        from SaphNet.chess.tasks import DESCRIPTOR_GROUPS
        mask = torch.zeros(37)
        for c in DESCRIPTOR_GROUPS[group]:
            mask[c] = 1.0
        _GROUP_MASKS[group] = mask
    return _GROUP_MASKS[group]


def randomize_channels(t: torch.Tensor, group: str, gen) -> torch.Tensor:
    """Scramble ONLY `group`'s channels of `t`; all other channels pass
    through unchanged. Within-channel distribution is preserved."""
    mask = group_mask(group).to(t.device)
    scrambled = (torch.randn(t.shape, generator=gen).to(t.device) * t.std()
                 + t.mean()).clamp(0.0, 1.0)
    return mask * scrambled + (1.0 - mask) * t

def evaluate_split(model, records, cfg: Cfg, *, device, ablate_group=None,
                   randomize=False, seed=0) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate on the validation records under an explicit descriptor
    treatment, independent of what the model was trained on.

    ``ablate_group="permuted"`` implements position-wise tensor permutation:
    every validation position's *entire input* (tokens + all four descriptor
    tensors) is swapped with another validation position's, keeping each
    target attached to its own position. Within-position structure stays
    internally consistent (unlike per-channel randomization, which can build
    impossible descriptor combinations); what breaks is the correspondence
    between descriptors and target.
    """
    model.eval()
    batches = []
    for rec in records["val"]:
        batch, targets, _mask = rec.to(device)
        batches.append((batch, targets))

    perm = None
    if ablate_group == "permuted":
        # whole-position permutation (SIM-0.5 instrument)
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(batches), generator=g).tolist()
        batches = [(batches[perm[i]][0], batches[i][1])
                   for i in range(len(batches))]

    group_permuted = None
    if isinstance(ablate_group, str) and ablate_group.startswith("permuted:"):
        # per-group permutation (SIM-0.5.1 instrument): only this group's
        # channels come from the swapped position; every other channel stays
        # attached to its own position.
        group_permuted = ablate_group.split(":", 1)[1]
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(batches), generator=g).tolist()

    pred_list, target_list = [], []
    with torch.no_grad():
        for i, (batch, targets) in enumerate(batches):
            if group_permuted is not None:
                donor = batches[perm[i]][0]
                si = batch.square_indices
                pi = batch.piece_indices
                pm = batch.piece_mask
                a = mix_group(batch.sq_sq_rel, donor.sq_sq_rel,
                              group_permuted)
                b_ = mix_group(batch.sq_pc_rel, donor.sq_pc_rel,
                               group_permuted)
                c = mix_group(batch.pc_sq_rel, donor.pc_sq_rel,
                              group_permuted)
                d_ = mix_group(batch.pc_pc_rel, donor.pc_pc_rel,
                               group_permuted)
            elif ablate_group != "permuted":
                si, pi, pm, a, b_, c, d_ = apply_arm(batch, device,
                                                     ablate_group, randomize)
            else:
                si = batch.square_indices
                pi = batch.piece_indices
                pm = batch.piece_mask
                a = batch.sq_sq_rel
                b_ = batch.sq_pc_rel
                c = batch.pc_sq_rel
                d_ = batch.pc_pc_rel
            out = model(si, pi, pm, a, b_, c, d_)
            pred_list.append(out.detach().cpu())
            target_list.append(targets.cpu())
    return torch.cat(pred_list), torch.cat(target_list)


def mix_group(own: torch.Tensor, donor: torch.Tensor, group: str) -> torch.Tensor:
    """`own` tensor with only `group`'s channels taken from `donor`."""
    mask = group_mask(group).to(own.device)
    return mask * donor + (1.0 - mask) * own


def parse_arm(arm: str) -> dict:
    """Map an arm name to its train-time and eval-time descriptor treatments.

    Treatments are dicts with keys ``ablate_group``, ``randomize``,
    ``randomize_group``; the eval treatment may differ from the train
    treatment (the eval-only instruments). Accepted forms:
      full | baseline | material_only*      no treatment anywhere
      zeroed | randomized | no_<group>      same treatment at train and eval
      eval_zeroed | eval_permuted           train full, disable at eval
      eval_zeroed:<group>                   train full, zero ONE group at eval
      eval_permuted:<group>                 train full, permute ONE group at eval
      randomized:<group>                    train with ONE group scrambled,
                                            evaluate with full descriptors
    """
    def plan(ablate_group=None, randomize=False, randomize_group=None) -> dict:
        return {"ablate_group": ablate_group, "randomize": randomize,
                "randomize_group": randomize_group}

    if arm in ("full", "baseline", "material_only", "material_only_mlp"):
        return {"train": plan(), "eval": plan()}
    if arm == "zeroed":
        both = plan(ablate_group="__all__")
        return {"train": dict(both), "eval": dict(both)}
    if arm == "randomized":
        both = plan(randomize=True)
        return {"train": dict(both), "eval": dict(both)}
    if arm.startswith("randomized:"):
        group = arm.split(":", 1)[1]
        return {"train": plan(randomize=True, randomize_group=group),
                "eval": plan()}
    if arm.startswith("no_"):
        group = arm[len("no_"):]
        both = plan(ablate_group=group)
        return {"train": dict(both), "eval": dict(both)}
    if arm == "eval_zeroed":
        return {"train": plan(), "eval": plan(ablate_group="__all__")}
    if arm == "eval_permuted":
        return {"train": plan(), "eval": plan(ablate_group="permuted")}
    if arm.startswith("eval_zeroed:"):
        return {"train": plan(), "eval": plan(ablate_group=arm.split(":", 1)[1])}
    if arm.startswith("eval_permuted:"):
        return {"train": plan(),
                "eval": plan(ablate_group="permuted:" + arm.split(":", 1)[1])}
    raise ValueError(f"unknown arm: {arm!r}")


def run_arm(model, records, cfg: Cfg, *, device, arm: str, seed: int = 0
            ) -> tuple[torch.Tensor, torch.Tensor]:
    """Train and evaluate one ablation arm (returns val predictions, targets).

    Training-time and evaluation-time descriptor treatments are separate:
    ``eval_*`` arms train on full descriptors and disable them only at
    evaluation, isolating "how much does the *trained* model read the
    descriptors" from "what can a model trained without them learn".
    """
    treatments = parse_arm(arm)
    tr = treatments["train"]
    ev = treatments["eval"]

    loss_fn = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=0.01)

    for _epoch in range(cfg.epochs):
        model.train()
        for rec in records["train"]:
            batch, targets, _mask = rec.to(device)
            si, pi, pm, a, b_, c, d_ = apply_arm(
                batch, device, tr["ablate_group"], tr["randomize"],
                tr["randomize_group"])
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(si, pi, pm, a, b_, c, d_), targets).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return evaluate_split(model, records, cfg, device=device,
                          ablate_group=ev["ablate_group"],
                          randomize=ev["randomize"], seed=seed)


def build_model_for_arm(arm: str, cfg: Cfg, device):
    if arm == "baseline":
        return LinearProbe().to(device)
    if arm == "material_only":
        # composition-only baseline: 12-dim piece-count histogram, no
        # descriptors, no geometry. Decisive for the "was the target solvable
        # from composition alone?" question.
        return PieceCountBaseline().to(device)
    if arm == "material_only_mlp":
        # nonlinear composition-only baseline (retained per review): can a
        # small material MLP with no descriptors solve the target?
        return PieceCountMLP().to(device)
    return build_model(ModelConfig(hidden_dim=cfg.hidden_dim,
                                   relationship_dim=RELATIONSHIP_DIM,
                                   num_sim_blocks=cfg.num_blocks)).to(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=list(TARGETS) + list(RESIDUAL_TARGETS),
                        default="king_safety")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--arm", default=None, help="run only one arm")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--inventory-split", action="store_true",
                        help="also score val rows split by seen/unseen "
                             "inventory (written to "
                             f"{INVENTORY_SPLIT_FILE})")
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
        records = build_records(args.target, seed, cfg,
                                inventory_split=args.inventory_split)
        seen_flags = ([bool(getattr(r, "inventory_seen", True))
                       for r in records["val"]]
                      if args.inventory_split else None)
        for arm in arms:
            model = build_model_for_arm(arm, cfg, device)
            torch.manual_seed(seed)
            t0 = time.perf_counter()
            p, t = run_arm(model, records, cfg, device=device, arm=arm,
                           seed=seed)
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
            if seen_flags is not None:
                seen = torch.tensor(seen_flags, dtype=torch.bool)
                detail_header = not os.path.exists(INVENTORY_SPLIT_FILE)
                with open(INVENTORY_SPLIT_FILE, "a", newline="") as fh:
                    for subset, mask in (("seen", seen), ("unseen", ~seen)):
                        n_sub = int(mask.sum())
                        if n_sub == 0:
                            continue
                        m2 = evaluate_metrics(p[mask], t[mask],
                                              nn.SmoothL1Loss())
                        writer = csv.DictWriter(fh, fieldnames=[
                            "target", "seed", "arm", "subset", "loss", "mae",
                            "n"])
                        if detail_header:
                            writer.writeheader()
                            detail_header = False
                        writer.writerow({
                            "target": args.target, "seed": seed, "arm": arm,
                            "subset": subset, "loss": round(m2.mean_loss, 6),
                            "mae": round(m2.mae, 6), "n": m2.n})
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---- summary -----------------------------------------------------------
    rows = list(csv.DictReader(open(RESULTS_FILE)))
    print("\n======== SUMMARY (mean ± std over seeds) ========")
    ref_rows = [float(r["loss"]) for r in rows
                if r["target"] == args.target and r["arm"] == "full"
                and r["seed"] in {str(s) for s in args.seeds}]
    ref = statistics.mean(ref_rows) if ref_rows else None
    arms_present = sorted({r["arm"] for r in rows
                            if r["target"] == args.target})
    for arm in arms_present:
        sel = [r for r in rows
               if r["target"] == args.target and r["arm"] == arm]
        vals = [float(r["loss"]) for r in sel]
        if len(vals) < 2 and ref is None:
            print(f"  {arm:16s} "
                  f"{statistics.mean(vals):.5f} (n={len(vals)}, no reference)")
            continue
        if len(vals) < 2:
            continue
        cost = (statistics.mean(float(r["runtime_s"]) for r in sel)
                if all(r.get("runtime_s") for r in sel) else float("nan"))
        params = int(sel[0]["params"])
        delta = (f"Δ {statistics.mean(vals) - ref:+.5f}"
                 if ref is not None else "Δ n/a")
        print(f"  {arm:16s} {statistics.mean(vals):.5f} ± "
              f"{statistics.pstdev(vals):.5f} (n={len(vals)}) "
              f"{delta} "
              f"[{params:,} params, {cost:.1f}s train/eval]")
    print(f"\nwrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()