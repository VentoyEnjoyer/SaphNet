"""
Overfit-to-one-batch experiment.

Verifies each architectural variant has enough capacity to memorize a single
batch (loss should approach ~0). A variant that cannot overfit has a
structural problem (dead pathways, saturated gates, broken gradients).

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_overfit
"""

import time

import torch

from experiments.dataset import DatasetConfig, make_dataset
from experiments.variants import VariantConfig, VariantModel


def overfit(vcfg: VariantConfig, batch=64, steps=300, hidden=64, rel=12, blocks=2,
            device=torch.device("cpu"), seed=0):
    dc = DatasetConfig(n_train=batch, n_val=64, relationship_dim=rel, seed=77)
    ds = make_dataset(dc, "train").to(device)

    torch.manual_seed(seed)
    model = VariantModel(hidden_dim=hidden, relationship_dim=rel,
                         num_blocks=blocks, cfg=vcfg).to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = torch.nn.MSELoss()

    t0 = time.perf_counter()
    first = None
    last = None
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        pred = model(ds.square_indices, ds.piece_indices, ds.piece_mask,
                     ds.sq_sq_rel, ds.sq_pc_rel, ds.pc_sq_rel, ds.pc_pc_rel)
        loss = loss_fn(pred, ds.targets)
        if first is None:
            first = loss.item()
        loss.backward()
        opt.step()
        last = loss.item()
    return first, last, time.perf_counter() - t0


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Overfit to one batch (batch=64, steps=300, lr=3e-3) on {dev}")
    print(f"{'variant':26s} {'start loss':>11s} {'final loss':>11s} {'time s':>8s}  status")

    variants = {
        "shared  bias=F post gate": VariantConfig(param_mode="shared", use_bias=False,
                                                    residual="post_ln", degree_mode="gate_sum"),
        "shared  bias=T post mask": VariantConfig(param_mode="shared", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        "cross   bias=T post mask": VariantConfig(param_mode="cross_split", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        "indep   bias=T post mask": VariantConfig(param_mode="independent", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        "indep   bias=T post gate": VariantConfig(param_mode="independent", use_bias=True,
                                                  residual="post_ln", degree_mode="gate_sum"),
        "indep   bias=T pre  mask": VariantConfig(param_mode="independent", use_bias=True,
                                                  residual="pre_ln", degree_mode="mask_sum"),
    }
    for name, vcfg in variants.items():
        f, l, t = overfit(vcfg, device=torch.device(dev))
        ok = "OVERFITS" if l < 1e-3 else ("partial" if l < 1e-2 else "FAILS")
        print(f"{name:26s} {f:>11.5f} {l:>11.6f} {t:>8.1f}  {ok}")


if __name__ == "__main__":
    main()