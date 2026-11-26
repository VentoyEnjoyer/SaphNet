"""
Training comparison across SIM architecture variants on the synthetic task.

Memory-efficient configuration for the 4 GB T600:
- batch_size 16 (was 64, which OOM-thrashed the allocator)
- hidden_dim 48, relationship_dim 6 (architecture comparison does not
  require the full production width)
- 64 square / 32 piece tokens retained for structural realism
- torch.cuda.empty_cache() + gc between variants

Metrics: parameter count, final train/val loss, best val loss, seed variation.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_train
"""

import gc
import statistics
import time
from dataclasses import dataclass

import torch

from experiments.dataset import DatasetConfig, make_dataset
from experiments.variants import VariantConfig, VariantModel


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


def train_variant(vcfg: VariantConfig, tcfg: TrainConfig, train_ds, val_ds) -> dict:
    torch.manual_seed(tcfg.seed)
    device = torch.device(tcfg.device)
    model = VariantModel(hidden_dim=tcfg.hidden_dim,
                         relationship_dim=tcfg.relationship_dim,
                         num_blocks=tcfg.num_blocks, cfg=vcfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    loss_fn = torch.nn.MSELoss()

    train_ds = train_ds.to(device)
    val_ds = val_ds.to(device)
    n_train = len(train_ds)
    n_batches = (n_train + tcfg.batch_size - 1) // tcfg.batch_size

    best_val = float("inf")
    best_epoch = -1
    t0 = time.perf_counter()
    for epoch in range(tcfg.epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for bi in range(n_batches):
            idx = perm[bi * tcfg.batch_size:(bi + 1) * tcfg.batch_size]
            opt.zero_grad(set_to_none=True)
            pred = model(
                train_ds.square_indices[idx], train_ds.piece_indices[idx],
                train_ds.piece_mask[idx], train_ds.sq_sq_rel[idx],
                train_ds.sq_pc_rel[idx], train_ds.pc_sq_rel[idx], train_ds.pc_pc_rel[idx],
            )
            loss = loss_fn(pred, train_ds.targets[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vp = model(val_ds.square_indices, val_ds.piece_indices, val_ds.piece_mask,
                       val_ds.sq_sq_rel, val_ds.sq_pc_rel, val_ds.pc_sq_rel,
                       val_ds.pc_pc_rel)
            vloss = loss_fn(vp, val_ds.targets).item()
            tp = model(train_ds.square_indices, train_ds.piece_indices, train_ds.piece_mask,
                       train_ds.sq_sq_rel, train_ds.sq_pc_rel, train_ds.pc_sq_rel,
                       train_ds.pc_pc_rel)
            tloss = loss_fn(tp, train_ds.targets).item()
        if vloss < best_val:
            best_val = vloss
            best_epoch = epoch
    dt = time.perf_counter() - t0

    out = {
        "final_train": tloss,
        "final_val": vloss,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "params": model.count_parameters(),
        "train_time_s": dt,
    }
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}", flush=True)
    dc = DatasetConfig(n_train=256, n_val=64, relationship_dim=6, seed=12345)
    train_ds = make_dataset(dc, "train")
    val_ds = make_dataset(dc, "val")
    baseline_mse = train_ds.targets.var(unbiased=False).item()
    print(f"Synthetic task: target mean={train_ds.targets.mean().item():.4f} "
          f"std={baseline_mse**0.5:.4f} (baseline MSE of constant prediction = "
          f"{baseline_mse:.5f})", flush=True)
    print(f"train={len(train_ds)} val={len(val_ds)}\n", flush=True)

    variants = {
        # SIM-0.1 baseline
        "shared  bias=F post gate": VariantConfig(param_mode="shared", use_bias=False,
                                                    residual="post_ln", degree_mode="gate_sum"),
        # C3: shared + biases + mask degree (isolates bias + degree effects)
        "shared  bias=T post mask": VariantConfig(param_mode="shared", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        # C1: cross-stream split
        "cross   bias=T post mask": VariantConfig(param_mode="cross_split", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        # C1: fully independent
        "indep   bias=T post mask": VariantConfig(param_mode="independent", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
    }
    tcfg = TrainConfig(device=dev)
    seeds = [0, 1, 2]

    print("Variant comparison (3 seeds each):", flush=True)
    results = {}
    for name, vcfg in variants.items():
        runs = [train_variant(vcfg, TrainConfig(**{**tcfg.__dict__, "seed": s}),
                              train_ds, val_ds) for s in seeds]
        fv = [r["final_val"] for r in runs]
        bv = [r["best_val"] for r in runs]
        results[name] = {
            "final_val_mean": statistics.mean(fv),
            "final_val_std": statistics.pstdev(fv),
            "best_val_mean": statistics.mean(bv),
            "params": runs[0]["params"],
            "time": statistics.mean(r["train_time_s"] for r in runs),
        }
        print(f"  {name:26s} params={runs[0]['params']:>8,}  "
              f"final_val={statistics.mean(fv):.5f}±{statistics.pstdev(fv):.5f}  "
              f"best_val={statistics.mean(bv):.5f}  "
              f"t={statistics.mean(r['train_time_s'] for r in runs):.1f}s", flush=True)

    # Isolated C2 and residual ablations on the chosen parameter mode
    print("\nSecond-round ablations (3 seeds each):", flush=True)
    ablations = {
        "cross   bias=T post gate": VariantConfig(param_mode="cross_split", use_bias=True,
                                                  residual="post_ln", degree_mode="gate_sum"),
        "cross   bias=T pre  mask": VariantConfig(param_mode="cross_split", use_bias=True,
                                                  residual="pre_ln", degree_mode="mask_sum"),
    }
    for name, vcfg in ablations.items():
        runs = [train_variant(vcfg, TrainConfig(**{**tcfg.__dict__, "seed": s}),
                              train_ds, val_ds) for s in seeds]
        fv = [r["final_val"] for r in runs]
        bv = [r["best_val"] for r in runs]
        print(f"  {name:26s} params={runs[0]['params']:>8,}  "
              f"final_val={statistics.mean(fv):.5f}±{statistics.pstdev(fv):.5f}  "
              f"best_val={statistics.mean(bv):.5f}", flush=True)

    print(f"\nBaseline (constant prediction) MSE = {baseline_mse:.5f}", flush=True)
    best = min(results.items(), key=lambda kv: kv[1]["best_val_mean"])
    print(f"Best by val loss: {best[0]} (best_val={best[1]['best_val_mean']:.5f})",
          flush=True)


if __name__ == "__main__":
    main()