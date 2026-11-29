"""
SIM-0.2 chess-aware learning experiment.

Task: predict STM-relative material (queen equivalents) from real chess
positions. Positions come from seeded random legal play; train and val use
disjoint seeds so no position is duplicated.

Controls (identical budgets):
  1. SIM + chess-aware descriptors (R=37)
  2. SIM + random descriptors (same shape/distribution, no chess structure)
  3. SIM + zeroed descriptors (piece identity only)
  4. Baseline MLP on piece counts (the exact linear solution for material)

Metrics per arm: parameter count, final/best train/val loss, forward latency,
forward+backward latency, peak GPU memory, feature-generation latency.

No Stockfish data is used; no chess understanding is claimed from loss alone.
"""

import gc
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from SaphNet.chess import (
    RELATIONSHIP_DIM,
    build_inputs,
    build_targets,
    random_relationship_inputs,
    sample_positions,
    zeroed_relationship_inputs,
)
from SaphNet.chess.descriptors import PADDING_INDEX
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig


@dataclass
class TrainConfig:
    hidden_dim: int = 64
    relationship_dim: int = RELATIONSHIP_DIM
    num_blocks: int = 2
    epochs: int = 150
    batch_size: int = 16
    lr: float = 1e-3
    seed: int = 0
    device: str = "cuda"


def load_splits(n_train: int = 512, n_val: int = 128):
    train_boards = sample_positions(seed=1000, n_positions=n_train, max_ply=80)
    val_boards = sample_positions(seed=2000, n_positions=n_val, max_ply=80)
    assert not (set(b.fen() for b in train_boards) & set(b.fen() for b in val_boards))
    return train_boards, val_boards


def prepare(train_boards, val_boards):
    train_x = build_inputs(train_boards)
    train_y = build_targets(train_boards)
    val_x = build_inputs(val_boards)
    val_y = build_targets(val_boards)
    rand_x = random_relationship_inputs(train_boards, RELATIONSHIP_DIM, seed=7)
    rand_vx = random_relationship_inputs(val_boards, RELATIONSHIP_DIM, seed=8)
    zero_x = zeroed_relationship_inputs(train_boards)
    zero_vx = zeroed_relationship_inputs(val_boards)
    return {
        "chess": (train_x, val_x),
        "random": (rand_x, rand_vx),
        "zeroed": (zero_x, zero_vx),
    }, train_y, val_y


class PieceCountBaseline(nn.Module):
    """Counts pieces per STM-relative type -> linear. Exact for material."""

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(PADDING_INDEX, 1)  # 12 types (padding row = 0)

    def forward(self, square_indices, piece_indices, piece_mask, *_args) -> torch.Tensor:
        """Same call shape as SaphNetSIM.forward; descriptors are ignored."""
        B = piece_indices.shape[0]
        counts = torch.zeros(B, PADDING_INDEX, device=piece_indices.device)
        counts.scatter_add_(1, piece_indices.clamp(max=PADDING_INDEX - 1),
                            piece_mask.float())
        return self.net(counts)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def evaluate(model, data, x, y, device, batch=64, train_mode=False):
    loss_fn = nn.MSELoss()
    if train_mode:
        model.train()
    else:
        model.eval()
    tot = 0.0
    with torch.set_grad_enabled(train_mode):
        for i in range(0, len(x), batch):
            sub = x.subset(slice(i, i + batch))
            out = model(sub.square_indices, sub.piece_indices, sub.piece_mask,
                        sub.sq_sq_rel, sub.sq_pc_rel, sub.pc_sq_rel, sub.pc_pc_rel)
            tot += ((out - y[i:i + batch]) ** 2).sum().item()
    return tot / len(x)


def train_arm(name: str, variants: dict, train_y, val_y, tcfg: TrainConfig,
              seed: int, model_kind: str = "chess") -> dict:
    """Train one arm. Only the needed descriptor variant is moved to the GPU
    (holding all variants simultaneously OOMs the 4 GB card)."""
    device = torch.device(tcfg.device)
    torch.manual_seed(seed)
    if model_kind == "baseline":
        model = PieceCountBaseline().to(device)
    else:
        cfg = SaphNetSIMConfig(hidden_dim=tcfg.hidden_dim,
                               relationship_dim=tcfg.relationship_dim,
                               num_sim_blocks=tcfg.num_blocks, dropout=0.0)
        model = SaphNetSIM(cfg).to(device)
    # move this arm's descriptor variant to the device now (the baseline
    # only reads piece_indices, which every variant shares)
    arm_key = model_kind if model_kind in variants else "chess"
    train_x = variants[arm_key][0].to(device)
    val_x = variants[arm_key][1].to(device)

    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    n = len(train_x)
    best_val = float("inf")
    best_epoch = -1
    t0 = time.perf_counter()
    for epoch in range(tcfg.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, tcfg.batch_size):
            idx = perm[i:i + tcfg.batch_size]
            sub = train_x.subset(idx)
            opt.zero_grad(set_to_none=True)
            pred = model(sub.square_indices, sub.piece_indices, sub.piece_mask,
                         sub.sq_sq_rel, sub.sq_pc_rel, sub.pc_sq_rel, sub.pc_pc_rel)
            loss = nn.functional.mse_loss(pred, train_y[idx])
            loss.backward()
            opt.step()
        if (epoch + 1) % 10 == 0 or epoch == 0:
            vl = evaluate(model, val_x.square_indices, val_x, val_y, device)
            if vl < best_val:
                best_val, best_epoch = vl, epoch
    dt = time.perf_counter() - t0

    final_train = evaluate(model, train_x.square_indices, train_x, train_y, device)
    final_val = evaluate(model, val_x.square_indices, val_x, val_y, device)

    # latency + peak memory (benchmark sub-batch of 64)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    bench = train_x.subset(slice(0, 64))
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            model(bench.square_indices, bench.piece_indices, bench.piece_mask,
                  bench.sq_sq_rel, bench.sq_pc_rel, bench.pc_sq_rel, bench.pc_pc_rel)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(20):
            model(bench.square_indices, bench.piece_indices, bench.piece_mask,
                  bench.sq_sq_rel, bench.sq_pc_rel, bench.pc_sq_rel, bench.pc_pc_rel)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t1) / 20 * 1000
    model.train()
    with torch.enable_grad():
        t1 = time.perf_counter()
        for _ in range(10):
            model.zero_grad(set_to_none=True)
            out = model(bench.square_indices, bench.piece_indices, bench.piece_mask,
                        bench.sq_sq_rel, bench.sq_pc_rel, bench.pc_sq_rel,
                        bench.pc_pc_rel)
            out.sum().backward()
        if device.type == "cuda":
            torch.cuda.synchronize()
        fb_ms = (time.perf_counter() - t1) / 10 * 1000

    peak = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
    out = {"name": name, "params": model.count_parameters(),
           "final_train": final_train, "final_val": final_val,
           "best_val": best_val, "best_epoch": best_epoch,
           "train_s": dt, "fwd_ms": fwd_ms, "fb_ms": fb_ms, "peak_mb": peak}
    del model, opt, train_x, val_x, bench
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev}", flush=True)

    t0 = time.perf_counter()
    train_boards, val_boards = load_splits()
    variants, train_y, val_y = prepare(train_boards, val_boards)  # stays on CPU
    device = torch.device(dev)
    train_y = train_y.to(device)
    val_y = val_y.to(device)
    feat_s = time.perf_counter() - t0
    print(f"positions: {len(train_boards)} train / {len(val_boards)} val | "
          f"feature generation {feat_s:.1f}s total "
          f"({feat_s/len(train_boards)*1000:.1f} ms/position)", flush=True)
    baseline_mse = val_y.var(unbiased=False).item()
    print(f"constant-prediction baseline val MSE = {baseline_mse:.5f}\n", flush=True)

    tcfg = TrainConfig(device=dev)
    arms = [
        ("SIM + chess descriptors", "chess"),
        ("SIM + random descriptors", "random"),
        ("SIM + zeroed descriptors", "zeroed"),
        ("MLP baseline (piece counts)", "baseline"),
    ]
    results = {}
    for name, kind in arms:
        runs = [train_arm(name, variants, train_y, val_y, tcfg, seed=s,
                          model_kind=kind if kind != "baseline" else "baseline")
                for s in (0, 1)]
        results[kind] = runs
        for r, s in zip(runs, (0, 1)):
            print(f"  {name:28s} seed={s} params={r['params']:>8,} "
                  f"final_train={r['final_train']:.5f} final_val={r['final_val']:.5f} "
                  f"best_val={r['best_val']:.5f}", flush=True)
        print("", flush=True)

    print("Summary (mean over 2 seeds):")
    for kind, runs in results.items():
        print(f"  {runs[0]['name']:28s} val={statistics.mean(r['final_val'] for r in runs):.5f} "
              f"params={runs[0]['params']:,} fwd={runs[0]['fwd_ms']:.1f}ms "
              f"f+b={runs[0]['fb_ms']:.1f}ms peak={runs[0]['peak_mb']:.0f}MB", flush=True)


if __name__ == "__main__":
    main()