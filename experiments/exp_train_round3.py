"""
Focused isolation sweep to determine SIM-0.1.1 defaults.

Varies ONE option at a time from the best-performing base configuration
(shared params, post_ln residual), so each change's effect is unconfounded:

  base:     shared, bias=False, post_ln, gate_sum  -> measured 0.00316 (sweep 1)
  + bias:   shared, bias=True,  post_ln, gate_sum  (isolates C3)
  + mask:   shared, bias=False, post_ln, mask_sum  (isolates C2)
  + pre_ln: shared, bias=False, pre_ln,  gate_sum  (isolates residual)

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_train_round3
"""

import gc
import statistics
import time
from dataclasses import dataclass

import torch

from experiments.dataset import DatasetConfig, make_dataset
from experiments.variants import VariantConfig, VariantModel
from experiments.exp_train import train_variant


@dataclass
class TrainConfig:
    hidden_dim: int = 48
    relationship_dim: int = 6
    num_blocks: int = 2
    epochs: int = 150
    batch_size: int = 16
    lr: float = 1e-3
    seed: int = 0
    device: str = "cuda"


VARIANTS = {
    "BASE shared bias=F post gate": VariantConfig(param_mode="shared",
                                                   use_bias=False,
                                                   residual="post_ln",
                                                   degree_mode="gate_sum"),
    "BIAS shared bias=T post gate": VariantConfig(param_mode="shared",
                                                  use_bias=True,
                                                  residual="post_ln",
                                                  degree_mode="gate_sum"),
    "MASK shared bias=F post mask": VariantConfig(param_mode="shared",
                                                  use_bias=False,
                                                  residual="post_ln",
                                                  degree_mode="mask_sum"),
    "PRE  shared bias=F pre  gate": VariantConfig(param_mode="shared",
                                                  use_bias=False,
                                                  residual="pre_ln",
                                                  degree_mode="gate_sum"),
}

SEEDS = [0, 1, 2]


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dc = DatasetConfig(n_train=256, n_val=64, relationship_dim=6, seed=12345)
    train_ds, val_ds = make_dataset(dc, "train"), make_dataset(dc, "val")
    baseline = val_ds.targets.var(unbiased=False).item()
    print(f"Device: {dev} | baseline (constant) val MSE = {baseline:.5f}\n",
          flush=True)

    results = {}
    for name, vcfg in VARIANTS.items():
        runs = [train_variant(vcfg, TrainConfig(seed=s, device=dev), train_ds, val_ds)
                for s in SEEDS]
        fv = [r["final_val"] for r in runs]
        bv = [r["best_val"] for r in runs]
        results[name] = (statistics.mean(bv), statistics.pstdev(bv))
        print(f"  {name:30s} params={runs[0]['params']:>8,}  "
              f"final_val={statistics.mean(fv):.5f}±{statistics.pstdev(fv):.5f}  "
              f"best_val={statistics.mean(bv):.5f}±{statistics.pstdev(bv):.5f}",
              flush=True)

    print("\nDelta vs BASE (negative = better):", flush=True)
    base = results["BASE shared bias=F post gate"][0]
    for name, (bv, sd) in results.items():
        print(f"  {name:30s} {bv - base:+.5f} (std {sd:.5f})", flush=True)


if __name__ == "__main__":
    main()