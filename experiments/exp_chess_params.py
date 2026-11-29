"""
SIM-0.2: re-test pathway parameter sharing with CHESS descriptors.

SIM-0.1.1 found shared parameters best on a homogeneous synthetic task.
Chess descriptors make the four pathways semantically different, so the
verdict must be re-measured rather than assumed.

Identical splits, budgets and seeds across arms; 2 seeds per arm.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_chess_params
"""

import gc
import statistics
import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from SaphNet.chess import RELATIONSHIP_DIM, build_inputs, build_targets, sample_positions
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig


@dataclass
class TrainConfig:
    hidden_dim: int = 64
    relationship_dim: int = RELATIONSHIP_DIM
    num_blocks: int = 2
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-3
    seed: int = 0
    device: str = "cuda"


def load_splits(n_train: int = 384, n_val: int = 96):
    train_boards = sample_positions(seed=1000, n_positions=n_train, max_ply=80)
    val_boards = sample_positions(seed=2000, n_positions=n_val, max_ply=80)
    assert not (set(b.fen() for b in train_boards) & set(b.fen() for b in val_boards))
    return train_boards, val_boards


def run(param_mode: str, tcfg: TrainConfig, train_x, val_x, train_y, val_y):
    device = torch.device(tcfg.device)
    torch.manual_seed(tcfg.seed)
    cfg = SaphNetSIMConfig(hidden_dim=tcfg.hidden_dim,
                           relationship_dim=tcfg.relationship_dim,
                           num_sim_blocks=tcfg.num_blocks, dropout=0.0,
                           param_mode=param_mode)
    model = SaphNetSIM(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    n = len(train_x)
    best_val = float("inf")
    for _ in range(tcfg.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, tcfg.batch_size):
            idx = perm[i:i + tcfg.batch_size]
            sub = train_x.subset(idx)
            opt.zero_grad(set_to_none=True)
            pred = model(sub.square_indices, sub.piece_indices, sub.piece_mask,
                         sub.sq_sq_rel, sub.sq_pc_rel, sub.pc_sq_rel, sub.pc_pc_rel)
            nn.functional.mse_loss(pred, train_y[idx]).backward()
            opt.step()
        if (_ + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                vp = model(val_x.square_indices, val_x.piece_indices, val_x.piece_mask,
                           val_x.sq_sq_rel, val_x.sq_pc_rel, val_x.pc_sq_rel,
                           val_x.pc_pc_rel)
                vl = nn.functional.mse_loss(vp, val_y).item()
            best_val = min(best_val, vl)

    model.eval()
    with torch.no_grad():
        tp = model(train_x.square_indices, train_x.piece_indices, train_x.piece_mask,
                   train_x.sq_sq_rel, train_x.sq_pc_rel, train_x.pc_sq_rel,
                   train_x.pc_pc_rel)
        vp = model(val_x.square_indices, val_x.piece_indices, val_x.piece_mask,
                   val_x.sq_sq_rel, val_x.sq_pc_rel, val_x.pc_sq_rel, val_x.pc_pc_rel)
        final_train = nn.functional.mse_loss(tp, train_y).item()
        final_val = nn.functional.mse_loss(vp, val_y).item()
    out = {"param_mode": param_mode, "params": model.count_parameters(),
           "final_train": final_train, "final_val": final_val, "best_val": best_val}
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    print(f"Device: {dev}", flush=True)
    train_boards, val_boards = load_splits()
    print(f"positions: {len(train_boards)} train / {len(val_boards)} val", flush=True)
    train_x = build_inputs(train_boards).to(device)
    val_x = build_inputs(val_boards).to(device)
    train_y = build_targets(train_boards).to(device)
    val_y = build_targets(val_boards).to(device)

    tcfg = TrainConfig(device=dev)
    results = {}
    for mode in ("shared", "cross_split", "independent"):
        runs = [run(mode, TrainConfig(**{**tcfg.__dict__, "seed": s}),
                    train_x, val_x, train_y, val_y) for s in (0, 1)]
        results[mode] = runs
        for r in runs:
            print(f"  {mode:12s} params={r['params']:>8,} "
                  f"final_train={r['final_train']:.5f} final_val={r['final_val']:.5f} "
                  f"best_val={r['best_val']:.5f}", flush=True)
    print("\nMean over 2 seeds:")
    for mode, runs in results.items():
        print(f"  {mode:12s} val={statistics.mean(r['final_val'] for r in runs):.5f} "
              f"best={statistics.mean(r['best_val'] for r in runs):.5f} "
              f"params={runs[0]['params']:,}", flush=True)


if __name__ == "__main__":
    main()