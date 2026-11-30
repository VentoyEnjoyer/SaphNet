"""
SIM-0.3 descriptor baselines: how much of the learning signal is in the
descriptors alone, without SIM's message-passing machinery?

Two baselines consume the **same 37-channel chess descriptors**, the same
train/validation split (seed 1234) and the same target
(``evaluation_white_cp / 100``) as the SIM run:

  * LinearProbe  — one ``Linear(7072 -> 1)`` on pooled descriptor channels.
  * DescriptorMLP— a small MLP (7072 -> 64 -> 32 -> 1).

Both use per-target channel pooling over the *source* axis of each
relationship tensor (documented below); neither uses SIM blocks, the
relationship encoder, gates, messages or pathways.

Pooling (per position, deterministic): every relationship tensor is
``[B, target, source, 37]`` so the source axis is axis 2 for all four:
    sq_sq_rel [B,64,64,37] -> mean(axis 2) -> [B,64,37]
    sq_pc_rel [B,64,32,37] -> mean(axis 2) -> [B,64,37]
    pc_sq_rel [B,32,64,37] -> mean(axis 2) -> [B,32,37]
    pc_pc_rel [B,32,32,37] -> mean(axis 2) -> [B,32,37]
    flatten (37 x (64+64+32+32) = 7104) -> Linear/MLP -> [1]

Padded piece slots contribute zero rows (the descriptors zero them), so the
feature vector is fixed-size regardless of piece count.

Usage:
    python -m experiments.exp_descriptor_baselines
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from SaphNet.pipeline.config import ModelConfig, TrainConfig
from SaphNet.pipeline.dataset import ChessEvalDataset, build_datasets, PrefetchedLoader
from SaphNet.pipeline.metrics import evaluate_metrics

CHESS_CONFIG = ModelConfig()
FEATURE_DIM = 37 * (64 + 64 + 32 + 32)  # 7104


def pool_descriptors(dataset: ChessEvalDataset, device, batch: int = 64,
                     log=print) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pool descriptors into fixed-size features for every position in
    ``dataset``. Uses the same in-process prefetch loader as training so the
    (CPU-bound) python-chess generation is overlapped with the pooling.
    """
    loader = PrefetchedLoader(dataset, batch, shuffle=False, seed=0, queue_size=4)
    features, targets = [], []
    t0 = time.perf_counter()
    done = 0
    for b in loader:
        # Every relationship tensor is [B, target, source, 37], so the source
        # axis is axis 2 for all four (verified against the actual shapes).
        sq_sq = b["sq_sq_rel"].to(device).mean(dim=2)          # [B,64,37]
        sq_pc = b["sq_pc_rel"].to(device).mean(dim=2)          # [B,64,37]
        pc_sq = b["pc_sq_rel"].to(device).mean(dim=2)          # [B,32,37]
        pc_pc = b["pc_pc_rel"].to(device).mean(dim=2)          # [B,32,37]
        features.append(torch.cat([
            sq_sq.flatten(1), sq_pc.flatten(1),
            pc_sq.flatten(1), pc_pc.flatten(1)], dim=1).cpu())
        targets.append(b["target"])
        done += b["target"].shape[0]
        if log and done % 4096 == 0:
            log(f"    pooled {done}/{len(dataset)} "
                f"({time.perf_counter()-t0:.0f}s)")
    if not features:
        raise RuntimeError("no features produced")
    return torch.cat(features, dim=0), torch.cat(targets, dim=0)


class LinearProbe(nn.Module):
    """One linear layer on the pooled descriptors (no SIM machinery)."""

    def __init__(self, dim: int = FEATURE_DIM):
        super().__init__()
        self.net = nn.Linear(dim, 1)
        nn.init.zeros_(self.net.weight)
        nn.init.zeros_(self.net.bias)

    def forward(self, x):
        return self.net(x)


class DescriptorMLP(nn.Module):
    """Small MLP on the same pooled descriptors."""

    def __init__(self, dim: int = FEATURE_DIM, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def train_baseline(model, train_x, train_y, val_x, val_y, *, device, epochs=10,
                   batch_size=512, lr=3e-4, weight_decay=0.01, log=print):
    """Train a baseline on precomputed features (AdamW, SmoothL1)."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.SmoothL1Loss()
    n = train_x.shape[0]
    generator = torch.Generator().manual_seed(1234)
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=generator)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(train_x[idx].to(device)),
                           train_y[idx].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if (epoch + 1) % 2 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                vl = loss_fn(model(val_x.to(device)), val_y.to(device)).item()
            log(f"    epoch {epoch + 1}/{epochs} | val {vl:.5f}")
    train_time = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        pred = model(val_x.to(device)).cpu()
    metrics = evaluate_metrics(pred, val_y, loss_fn)
    return metrics, train_time, model


def main() -> None:
    import os
    import sys
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    feature_cache = os.environ.get("BASELINE_FEATURE_CACHE",
                                   "/tmp/opencode/baseline_features.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Descriptor baselines on {device} "
          f"(feature dim {FEATURE_DIM}, no SIM machinery, epochs={epochs})",
          flush=True)

    cfg = TrainConfig(dataset="/home/oliver/Downloads/dataset_clamped.csv",
                      seed=1234, val_fraction=0.1, use_cache=False)

    if os.path.exists(feature_cache):
        cached = torch.load(feature_cache, weights_only=False)
        train_x, train_y, val_x, val_y = (
            cached["train_x"], cached["train_y"], cached["val_x"],
            cached["val_y"])
        info = cached["info"]
        print(f"loaded cached pooled features from {feature_cache}", flush=True)
    else:
        train_ds, val_ds, info = build_datasets(cfg, verbose=True)
        print("pooling train descriptors...", flush=True)
        train_x, train_y = pool_descriptors(train_ds, device, log=lambda m: print(m, flush=True))
        print("pooling validation descriptors...", flush=True)
        val_x, val_y = pool_descriptors(val_ds, device, log=lambda m: print(m, flush=True))
        torch.save({"train_x": train_x, "train_y": train_y, "val_x": val_x,
                    "val_y": val_y, "info": info}, feature_cache)
        print(f"cached pooled features to {feature_cache}", flush=True)

    print(f"features: train {tuple(train_x.shape)} val {tuple(val_x.shape)} "
          f"({train_x.element_size() * train_x.nelement() / 1e6:.0f} MB in RAM)",
          flush=True)

    results = {}
    for name, model in (("linear_probe", LinearProbe()),
                        ("descriptor_mlp", DescriptorMLP())):
        print(f"\ntraining {name}...", flush=True)
        metrics, train_time, _ = train_baseline(
            model, train_x, train_y, val_x, val_y, device=device, log=print)
        results[name] = (metrics, train_time)
        print(f"  {name}: {metrics.format()} | params "
              f"{sum(p.numel() for p in model.parameters()):,} | "
              f"{train_time:.1f}s", flush=True)

    print("\n================ SUMMARY ================")
    for name, (metrics, train_time) in results.items():
        print(f"  {name:16s} val_loss={metrics.mean_loss:.5f} "
              f"MAE={metrics.mae*100:.1f}cp RMSE={metrics.rmse*100:.1f}cp "
              f"params={sum(p.numel() for p in (LinearProbe() if name=='linear_probe' else DescriptorMLP()).parameters()):,} "
              f"train_time={train_time:.1f}s")

    import os
    out_dir = "experiments/results"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "descriptor_baselines.txt"), "w") as fh:
        fh.write(f"device={device}\n")
        fh.write(f"dataset={cfg.dataset} seed={cfg.seed} "
                 f"val_fraction={cfg.val_fraction}\n")
        fh.write(f"split: {info['n_train']} train / {info['n_val']} val "
                 f"(identical to the SIM run)\n")
        fh.write(f"feature_dim={FEATURE_DIM} (per-target channel pooling)\n\n")
        for name, (metrics, train_time) in results.items():
            fh.write(f"{name}: {metrics.format()} train_time={train_time:.1f}s\n")
    print(f"\nwrote {out_dir}/descriptor_baselines.txt")


if __name__ == "__main__":
    main()