"""
Performance benchmark for SIM variants on CPU and CUDA.

Measures:
- Forward latency (CPU, CUDA)
- Forward+backward latency (CPU, CUDA)
- Peak GPU memory
- Parameter count

Methodology: warmup iterations, multiple timed iterations, torch.cuda.synchronize()
for GPU timings. Models are in eval mode for forward; train mode for backward.
"""

import time
from dataclasses import dataclass

import torch

from experiments.variants import VariantConfig, VariantModel


@dataclass
class BenchConfig:
    hidden_dim: int = 64
    relationship_dim: int = 12
    num_blocks: int = 2
    batch_size: int = 32
    warmup: int = 10
    iters: int = 50


def make_batch_inputs(bcfg: BenchConfig, device):
    B = bcfg.batch_size
    si = torch.arange(64, device=device).unsqueeze(0).expand(B, 64)
    pi = torch.randint(0, 12, (B, 32), device=device)
    pm = torch.ones(B, 32, dtype=torch.bool, device=device)
    rel = {
        "sq_sq_rel": torch.randn(B, 64, 64, bcfg.relationship_dim, device=device) * 0.3,
        "sq_pc_rel": torch.randn(B, 64, 32, bcfg.relationship_dim, device=device) * 0.3,
        "pc_sq_rel": torch.randn(B, 32, 64, bcfg.relationship_dim, device=device) * 0.3,
        "pc_pc_rel": torch.randn(B, 32, 32, bcfg.relationship_dim, device=device) * 0.3,
    }
    return si, pi, pm, rel


def bench(fn, warmup: int, iters: int, cuda: bool):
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


def bench_variant(name: str, vcfg: VariantConfig, bcfg: BenchConfig, device):
    model = VariantModel(hidden_dim=bcfg.hidden_dim, relationship_dim=bcfg.relationship_dim,
                         num_blocks=bcfg.num_blocks, cfg=vcfg).to(device)
    model.eval()
    si, pi, pm, rel = make_batch_inputs(bcfg, device)
    cuda = device.type == "cuda"

    def fwd():
        with torch.no_grad():
            model(si, pi, pm, **rel)

    fwd_ms = bench(fwd, bcfg.warmup, bcfg.iters, cuda) * 1000

    model.train()

    def fwdbwd():
        model.zero_grad(set_to_none=True)
        out = model(si, pi, pm, **rel)
        out.sum().backward()

    fb_ms = bench(fwdbwd, bcfg.warmup, bcfg.iters, cuda) * 1000

    peak = torch.cuda.max_memory_allocated() / 1e6 if cuda else 0.0
    return {
        "name": name,
        "params": model.count_parameters(),
        "fwd_ms": fwd_ms,
        "fwdbwd_ms": fb_ms,
        "peak_mb": peak,
    }


def main() -> None:
    bcfg = BenchConfig(batch_size=32)
    configs = {
        "shared  bias=F post gate": VariantConfig(param_mode="shared", use_bias=False,
                                                    residual="post_ln", degree_mode="gate_sum"),
        "shared  bias=T post mask": VariantConfig(param_mode="shared", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        "cross   bias=T post mask": VariantConfig(param_mode="cross_split", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        "indep   bias=T post mask": VariantConfig(param_mode="independent", use_bias=True,
                                                  residual="post_ln", degree_mode="mask_sum"),
        "indep   bias=T pre  mask": VariantConfig(param_mode="independent", use_bias=True,
                                                  residual="pre_ln", degree_mode="mask_sum"),
    }

    for dev_name, device in [("CPU", torch.device("cpu")),
                             ("CUDA", torch.device("cuda") if torch.cuda.is_available() else "cpu")]:
        if dev_name == "CUDA" and not torch.cuda.is_available():
            continue
        print(f"\n{'='*78}\nBenchmark on {dev_name} (batch={bcfg.batch_size}, "
              f"warmup={bcfg.warmup}, iters={bcfg.iters})\n{'='*78}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        print(f"{'variant':26s} {'params':>9s} {'fwd ms':>9s} {'fwd+bwd ms':>11s} {'peak MB':>9s}")
        for name, vcfg in configs.items():
            r = bench_variant(name, vcfg, bcfg, device)
            print(f"{r['name']:26s} {r['params']:>9,} {r['fwd_ms']:>9.3f} "
                  f"{r['fwdbwd_ms']:>11.3f} {r['peak_mb']:>9.1f}")
            if device.type == "cuda":
                del r


if __name__ == "__main__":
    main()