"""
SIM-0.2 benchmarks: chess descriptor generation + SIM forward/backward.

Measures on the T600 (4 GB):
  - feature-generation latency (CPU python-chess, per position, batched)
  - forward latency (CPU and CUDA), batched
  - forward+backward latency (CUDA)
  - peak GPU memory
  - cache effect on repeated positions

Methodology: warmup, multiple timed iterations, torch.cuda.synchronize().
No NPS or engine-strength claims.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.bench_chess
"""

import gc
import time
from dataclasses import dataclass

import torch

from SaphNet.chess import (
    RELATIONSHIP_DIM,
    RelationshipCache,
    build_inputs,
    sample_positions,
)
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig


@dataclass
class BenchConfig:
    n_positions: int = 256
    batch_size: int = 16
    warmup: int = 5
    iters: int = 20
    hidden_dim: int = 64
    num_blocks: int = 2


def timeit(fn, warmup: int, iters: int, cuda: bool) -> float:
    for _ in range(warmup):
        fn()
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main() -> None:
    cfg = BenchConfig()
    print(f"Chess features: R={RELATIONSHIP_DIM}, model d={cfg.hidden_dim}, "
          f"blocks={cfg.num_blocks}, batch={cfg.batch_size}")

    # ---- feature generation (CPU) --------------------------------------
    boards = sample_positions(seed=777, n_positions=cfg.n_positions, max_ply=80)
    t_feat = timeit(lambda: build_inputs(boards), warmup=2, iters=3, cuda=False)
    print(f"\nFeature generation (uncached, CPU, {cfg.n_positions} positions): "
          f"{t_feat*1000:.1f} ms total -> {t_feat/cfg.n_positions*1000:.2f} ms/position")

    data = build_inputs(boards)
    cache = RelationshipCache()
    t_cache = timeit(lambda: build_inputs(boards, cache), warmup=1, iters=3, cuda=False)
    print(f"Feature generation (cached, same {cfg.n_positions} positions): "
          f"{t_cache*1000:.1f} ms total ({t_cache/t_feat*100:.1f}% of uncached)")

    # per-batch counts
    B = cfg.batch_size
    batches = [data.subset(slice(i, i + B)) for i in range(0, cfg.n_positions, B)]
    print(f"Batch count for B={B}: {len(batches)}")

    # ---- model forward/backward -----------------------------------------
    model_cfg = SaphNetSIMConfig(hidden_dim=cfg.hidden_dim,
                                 relationship_dim=RELATIONSHIP_DIM,
                                 num_sim_blocks=cfg.num_blocks, dropout=0.0)
    model = SaphNetSIM(model_cfg)
    print(f"\nParameters (R={RELATIONSHIP_DIM}): {model.count_parameters():,}")

    bench = batches[0]
    fwd_cpu = timeit(lambda: model(bench.square_indices, bench.piece_indices,
                                   bench.piece_mask, bench.sq_sq_rel, bench.sq_pc_rel,
                                   bench.pc_sq_rel, bench.pc_pc_rel),
                     cfg.warmup, cfg.iters, cuda=False)
    print(f"CPU forward:  {fwd_cpu*1000:.1f} ms/batch of {B} "
          f"({fwd_cpu/B*1000:.2f} ms/position)")

    model.train()
    def fwdbwd_cpu():
        model.zero_grad(set_to_none=True)
        out = model(bench.square_indices, bench.piece_indices, bench.piece_mask,
                    bench.sq_sq_rel, bench.sq_pc_rel, bench.pc_sq_rel, bench.pc_pc_rel)
        out.sum().backward()
    fb_cpu = timeit(fwdbwd_cpu, cfg.warmup, max(3, cfg.iters // 4), cuda=False)
    print(f"CPU fwd+bwd:  {fb_cpu*1000:.1f} ms/batch")

    if not torch.cuda.is_available():
        print("\nCUDA unavailable - GPU benchmarks skipped")
        return

    dev = torch.device("cuda")
    model = SaphNetSIM(model_cfg).to(dev)
    gbench = bench.to(dev)

    def fwd_gpu():
        with torch.no_grad():
            model(gbench.square_indices, gbench.piece_indices, gbench.piece_mask,
                  gbench.sq_sq_rel, gbench.sq_pc_rel, gbench.pc_sq_rel, gbench.pc_pc_rel)

    torch.cuda.reset_peak_memory_stats()
    fwd_gpu()
    fwd_cuda = timeit(fwd_gpu, cfg.warmup, cfg.iters, cuda=True)
    peak_fwd = torch.cuda.max_memory_allocated() / 1e6
    print(f"\nCUDA forward: {fwd_cuda*1000:.2f} ms/batch of {B} "
          f"({fwd_cuda/B*1000:.2f} ms/position)")
    print(f"CUDA peak memory (forward, B={B}): {peak_fwd:.0f} MB")

    torch.cuda.reset_peak_memory_stats()
    def fwdbwd_gpu():
        model.zero_grad(set_to_none=True)
        out = model(gbench.square_indices, gbench.piece_indices, gbench.piece_mask,
                    gbench.sq_sq_rel, gbench.sq_pc_rel, gbench.pc_sq_rel, gbench.pc_pc_rel)
        out.sum().backward()
    fb_cuda = timeit(fwdbwd_gpu, cfg.warmup, cfg.iters, cuda=True)
    peak_fb = torch.cuda.max_memory_allocated() / 1e6
    print(f"CUDA fwd+bwd: {fb_cuda*1000:.2f} ms/batch")
    print(f"CUDA peak memory (fwd+bwd, B={B}): {peak_fb:.0f} MB")

    # ---- batch scaling (peak memory vs batch) ---------------------------
    print("\nBatch scaling (CUDA, peak fwd+bwd memory):")
    for bs in (8, 16, 32, 64):
        b = data.subset(slice(0, bs)).to(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            out = model(b.square_indices, b.piece_indices, b.piece_mask,
                        b.sq_sq_rel, b.sq_pc_rel, b.pc_sq_rel, b.pc_pc_rel)
            out.sum().backward()
            torch.cuda.synchronize()
            pk = torch.cuda.max_memory_allocated() / 1e6
            t_b = timeit(lambda: (model.zero_grad(set_to_none=True),
                                  model(b.square_indices, b.piece_indices, b.piece_mask,
                                        b.sq_sq_rel, b.sq_pc_rel, b.pc_sq_rel,
                                        b.pc_pc_rel).sum().backward()),
                         2, 10, cuda=True)
            print(f"  B={bs:>3d}: peak {pk:>7.0f} MB | fwd+bwd {t_b*1000:>7.2f} ms "
                  f"({t_b/bs*1000:.2f} ms/position)")
        except torch.cuda.OutOfMemoryError:
            print(f"  B={bs:>3d}: OOM")
        del b
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()