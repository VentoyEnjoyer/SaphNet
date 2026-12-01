"""
SIM-0.5 protocol-fix campaign — comparison report generator.

Reads `experiments/results/sim05_ablations.csv` (per-seed ablation rows) and
`experiments/results/sim05_inventory_split.csv` (seen/unseen inventory rows)
and prints the complete comparison, organized by the four questions the
instruments answer:

  material-only training    can composition alone solve the target?
  zeroed evaluation         does the trained model use descriptors at all?
  permuted evaluation       does correct descriptor↔position correspondence
                            matter?
  zeroed training           can SIM learn the target without descriptors?

Mean ± std over seeds are always reported (3 seeds only — small differences
must not be over-read).

Usage: python -m experiments.analyze_sim05_fixes [--csv ...] [--detail ...]
"""

from __future__ import annotations

import argparse
import csv
import statistics

RESULTS_FILE = "experiments/results/sim05_ablations.csv"
INVENTORY_FILE = "experiments/results/sim05_inventory_split.csv"

TARGET_ORDER = ["king_safety", "king_safety_residual", "tactical",
                "coordination", "attack", "defense"]
ARM_ORDER = ["full", "material_only", "material_only_mlp", "baseline",
             "zeroed", "randomized", "eval_zeroed", "eval_permuted",
             "no_pawn_structure", "eval_zeroed:pawn_structure",
             "eval_permuted:pawn_structure", "randomized:pawn_structure"]
ARM_QUESTION = {
    "full": "reference (SIM + full descriptors)",
    "material_only": "composition-only LINEAR (13 params)",
    "material_only_mlp": "composition-only MLP (673 params)",
    "baseline": "linear probe over descriptors (7,105 params)",
    "zeroed": "trained AND evaluated zeroed",
    "randomized": "trained AND evaluated per-channel randomized",
    "eval_zeroed": "trained full, evaluated zeroed",
    "eval_permuted": "trained full, evaluated position-wise permuted",
    "no_pawn_structure": "pawn_structure group zeroed (train+eval)",
    "eval_zeroed:pawn_structure": "trained full, pawn group zeroed at eval",
    "eval_permuted:pawn_structure": "trained full, pawn group permuted at eval",
    "randomized:pawn_structure": "trained with pawn group scrambled, eval full",
}


def fmt(vals: list[float]) -> str:
    if not vals:
        return "  --  "
    mean = statistics.mean(vals)
    if len(vals) < 2:
        return f"{mean:.5f} (n=1)"
    return f"{mean:.5f} ± {statistics.pstdev(vals):.5f}"


def paired_diffs(rows: list[dict], target: str, arm: str,
                 ref_arm: str = "full") -> list[float]:
    """Per-seed paired differences Δ_i = L(arm, i) − L(ref, i).

    Pairing by seed removes seed-to-seed variation from the comparison: a
    consistent intervention shows all-same-sign Δ_i, while a seed-specific
    optimization effect shows sign changes.
    """
    ref = {r["seed"]: float(r["loss"]) for r in rows
           if r["target"] == target and r["arm"] == ref_arm}
    out = []
    for r in rows:
        if r["target"] == target and r["arm"] == arm and r["seed"] in ref:
            out.append(float(r["loss"]) - ref[r["seed"]])
    return out


def fmt_paired(diffs: list[float]) -> str:
    if not diffs:
        return "--"
    mean = statistics.mean(diffs)
    sd = statistics.pstdev(diffs) if len(diffs) > 1 else 0.0
    if all(d > 0 for d in diffs):
        verdict = "consistent +"
    elif all(d < 0 for d in diffs):
        verdict = "consistent -"
    else:
        verdict = "mixed signs"
    return f"Δ̄ {mean:+.5f} ± {sd:.5f} [{verdict}] (n={len(diffs)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=RESULTS_FILE)
    parser.add_argument("--detail", default=INVENTORY_FILE)
    parser.add_argument("--targets", nargs="+", default=TARGET_ORDER)
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    print("SIM-0.5 protocol-fix campaign — complete comparison")
    print("loss = SmoothL1 on the validation split (lower is better)")
    print("arms: " + ", ".join(f"{a} = {ARM_QUESTION[a]}" for a in ARM_ORDER
                               if any(a == r["arm"] for r in rows)))
    print()

    for target in args.targets:
        trows = [r for r in rows if r["target"] == target]
        if not trows:
            continue
        arms = [a for a in ARM_ORDER if any(r["arm"] == a for r in trows)]
        print(f"===== {target} =====")
        full = [float(r["loss"]) for r in trows if r["arm"] == "full"]
        for arm in arms:
            sel = [r for r in trows if r["arm"] == arm]
            vals = [float(r["loss"]) for r in sel]
            params = int(sel[0]["params"])
            cost = statistics.mean(float(r["runtime_s"]) for r in sel)
            line = f"  {arm:16s} {fmt(vals):34s}"
            if arm != "full" and full:
                delta = statistics.mean(vals) - statistics.mean(full)
                rel = statistics.mean(vals) / statistics.mean(full) - 1.0
                line += f"  Δ {delta:+.5f} ({rel:+.1%})"
            line += f"  [{params:,} params, {cost:.1f}s]"
            print(line)
        # per-seed paired differences vs the full arm (same seeds)
        paired_arms = [a for a in arms if a != "full"]
        for arm in paired_arms:
            diffs = paired_diffs(rows, target, arm)
            if diffs:
                print(f"    paired {arm:28s} {fmt_paired(diffs)}")
        print()

    try:
        detail = list(csv.DictReader(open(args.detail)))
    except FileNotFoundError:
        return
    if not detail:
        return
    print("===== inventory split (seen vs unseen val inventories) =====")
    for target in args.targets:
        drows = [r for r in detail if r["target"] == target]
        if not drows:
            continue
        print(f"  {target}:")
        for arm in sorted({r["arm"] for r in drows}):
            for subset in ("seen", "unseen"):
                sel = [r for r in drows if r["arm"] == arm
                       and r["subset"] == subset]
                if not sel:
                    continue
                vals = [float(r["loss"]) for r in sel]
                n = int(sel[0]["n"])
                print(f"    {arm:16s} {subset:7s} {fmt(vals):34s} (n≈{n})")
        print()


if __name__ == "__main__":
    main()