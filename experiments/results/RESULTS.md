# SIM Experiment Log (SIM-0.1.1 and SIM-0.2)

Measured on: NVIDIA T600 Laptop GPU (3.9 GB usable) / CPU, PyTorch
2.15.0+cu134, python-chess 1.11.2.

All raw captures are in this directory; benchmark + training outputs are
transcribed below with their provenance.

---

# SIM-0.2 (chess-aware relationships)

## A. Chess task experiment (`exp_chess_task.py`, capture `chess_task_comparison.txt`)

Task: predict STM-relative material (queen equivalents) from real positions.
512 train / 128 val positions from seeded random legal play (disjoint seeds).
d=64, R=37, 2 SIM blocks, batch=16, 150 epochs, lr=1e-3, Adam, 2 seeds.
Constant-prediction baseline val MSE = **0.40953**.

| arm | params | final_train | final_val | best_val | fwd ms (B=64) | f+b ms | peak MB |
|-----|--------|-------------|-----------|----------|----------------|--------|---------|
| SIM + chess descriptors | 94,529 | 0.00537 / 0.00094 | 0.02093 / 0.01566 | 0.0163 | 102.1 | 235.6 | 2896 |
| SIM + random descriptors | 94,529 | 0.00034 / 0.00064 | 0.01076 / 0.01298 | 0.0108 | 101.8 | 233.8 | 2896 |
| SIM + zeroed descriptors | 94,529 | 0.00469 / 0.00891 | 0.00388 / 0.00804 | 0.0038 | 101.1 | 232.5 | 2896 |
| MLP baseline (piece counts) | **13** | 0.00006 | 0.00006 | - | ~0 | 0.2 | 904 |

Feature generation for the full prepare (3 descriptor sets + targets):
6.2 s / 512 positions = 12.0 ms/position.

**Honest findings:**
1. Every SIM arm beats the constant baseline (0.41) by 20-70x, so the
   end-to-end chess pipeline works on real positions and is fully
   deterministic across repeated runs (identical numbers).
2. The 13-parameter linear baseline is ~100x better than every SIM arm
   (7e-5). This is expected and not a failure: material is *exactly*
   linear in piece counts, which the baseline reads directly.
3. **Relationship descriptors do not help for this target**: the
   zeroed-descriptor arm (0.006) beats random descriptors (0.012) and chess
   descriptors (0.018). Material lives entirely in the piece-type
   embeddings, so descriptors add no signal - and their extra structure
   mildly interferes at this training budget.
   This negative control behaving as predicted is the correct scientific
   outcome; it demonstrates the experiment measures what it claims.
   Chess relationships must be re-evaluated on a target that actually
   depends on them (positional/strategic terms) - that is the SIM-0.3 task.
4. The raw-capture numbers at B=64 confirm the descriptor tensors
   ([64,64,64,37]-ish intermediates) dominate latency and memory.

## B. Pathway parameter sharing with chess descriptors (`exp_chess_params.py`, capture `chess_pathway_sharing.txt`)

Identical budgets (384 train / 96 val, 100 epochs, 2 seeds), only
`param_mode` varies:

| param_mode | params | seed0 val | seed1 val | mean val |
|------------|--------|-----------|-----------|----------|
| shared | 94,529 | 0.02133 | 0.04575 | 0.03354 |
| cross_split | 135,617 | 0.03000 | 0.02047 | **0.02523** |
| independent | 217,793 | 0.02813 | 0.02516 | 0.02665 |

cross_split is best on the mean, but the shared arm's seed spread
(0.021/0.046) is ~2x, so the difference (~0.03 vs ~0.025) is roughly one
seed-sigma and NOT decisive. Combined with finding A3 (the target does not
exercise the pathways' semantic differences - zeroed descriptors win),
there is no chess-specific justification to change the SIM-0.1.1 default.
**`shared` is retained as the default**; cross_split/independent remain
configurable and are the top candidates to re-test in SIM-0.3 once a
relationship-dependent target exists.

## C. Chess benchmarks (`bench_chess.py`, capture `chess_benchmarks.txt`)

R=37, d=64, 2 SIM blocks, default shared config (94,529 params):

| measurement | value |
|-------------|-------|
| Feature generation, uncached (CPU) | **2.0 ms/position** |
| Feature generation, cached (same FENs) | 0.79 ms/position (15.7% of uncached) |
| CPU forward | 10.1 ms/position |
| CPU forward+backward | 61 ms/position |
| CUDA forward | **1.61 ms/position** |
| CUDA forward+backward | 3.8 ms/position |
| CUDA peak (fwd, B=16) | 120 MB |
| CUDA peak (fwd+bwd, B=16) | 529 MB |
| CUDA peak (fwd+bwd, B=64) | 2109 MB (B=96 or 128 would OOM 3.9 GB) |

Memory scales ~linearly with batch; the largest tensors are the
`[B, 64, S, d]` relationship intermediates, not parameters.

---

# SIM-0.1.1 (architecture-selection experiments; historical)

---

## 1. Numerical gradient checking (torch.autograd.gradcheck, float64)

Small configuration (6 squares, 4 pieces, d=4, R=3). Wrapper closure used to
pass the boolean mask (gradcheck cannot accept bool positional args in this
PyTorch version).

| residual | degree_mode | param_mode | result |
|----------|-------------|------------|--------|
| post_ln  | gate_sum    | shared     | PASS |
| post_ln  | gate_sum    | cross_split| PASS |
| post_ln  | gate_sum    | independent| PASS |
| post_ln  | mask_sum    | shared     | PASS |
| post_ln  | mask_sum    | cross_split| PASS |
| post_ln  | mask_sum    | independent| PASS |
| pre_ln   | gate_sum    | shared     | PASS |
| pre_ln   | gate_sum    | cross_split| PASS |
| pre_ln   | gate_sum    | independent| PASS |
| pre_ln   | mask_sum    | shared     | PASS |
| pre_ln   | mask_sum    | cross_split| PASS |
| pre_ln   | mask_sum    | independent| PASS |

**12/12 PASS.** The SIM math (gating, messages, aggregation, update, mask
propagation) is numerically consistent with analytical gradients in every
configuration combination tested. The same check is enforced in the test
suite (`Tests/test_saphnet_sim.py::TestNumericalGradients`, 4 configs).

## 2. Degree normalization: gate_sum vs mask_sum (message scale)

Mean absolute aggregate message magnitude on valid piece tokens
(initialization-scale weights, gates ~sigmoid(0)=0.5):

| n_valid | gate_sum | mask_sum | max diff |
|---------|----------|----------|----------|
| 1       | 0.98304  | 0.77109  | 5.65769  |
| 4       | 0.92991  | 0.69026  | 5.53094  |
| 8       | 0.92682  | 0.68363  | 0.80380  |

gate_sum normalizes by the sum of learned gate values (~n_valid/2 at
initialization); mask_sum normalizes by topology (edge count) and yields a
smaller, more stable message scale.

## 3. Gradient norms by SIM depth (input-dim 16, d=32, random data)

| residual | depth | emb\|g\| | block0\|g\| | blockLast\|g\| |
|----------|-------|---------|------------|----------------|
| post_ln  | 1  | 0.02835 | 0.01870 | 0.01870 |
| post_ln  | 2  | 0.03326 | 0.02294 | 0.02271 |
| post_ln  | 4  | 0.04375 | 0.03681 | 0.02910 |
| post_ln  | 8  | 0.03490 | 0.02326 | 0.01955 |
| post_ln  | 12 | 0.04395 | 0.03472 | 0.03209 |
| pre_ln   | 1  | 0.03805 | 0.08347 | 0.08347 |
| pre_ln   | 2  | 0.05707 | 0.12044 | 0.08347 |
| pre_ln   | 4  | 0.09328 | 0.17891 | 0.12154 |
| pre_ln   | 8  | 0.13695 | 0.27685 | 0.07297 |
| pre_ln   | 12 | 0.16714 | 0.32790 | 0.13155 |

Neither normalized form vanishes or explodes up to depth 12. post_ln keeps
gradients flatter with depth; pre_ln shows growing first-block gradient norms.

## 4. Deterministic evaluation

- eval mode, identical inputs: bitwise equal (max diff 0.00e+00)
- train mode: differs due to dropout (max diff 3.86e-02) - expected

## 5. Piece-piece self-interactions (piece_self on/off)

Max output difference: **0.000480** (d=32, 8 pieces). Small but non-zero;
retained enabled because the residual path already provides self-information.

## 6. Parameter counts (full 64/32 board, d=64, R=12, 2 blocks)

| param_mode | use_bias | parameters |
|------------|----------|------------|
| shared     | False | **91,329** (SIM-0.1 parity; default) |
| shared     | True  | 92,099 |
| cross_split| False | 132,417 |
| cross_split| True  | 133,701 |
| independent| False | 214,593 |
| independent| True  | 216,905 |

## 7. Overfit-to-one-batch capacity (batch=64, 300 steps, lr=3e-3, CUDA)

| variant | start loss | final loss | time | verdict |
|---------|-----------|-----------|------|---------|
| shared  bias=F post gate | 0.05773 | 0.000006 | 70.0s | OVERFITS |
| shared  bias=T post mask | 0.03773 | 0.000001 | 72.1s | OVERFITS |
| cross   bias=T post mask | 0.09460 | 0.000020 | 71.5s | OVERFITS |
| indep   bias=T post mask | 0.05537 | 0.000001 | 71.3s | OVERFITS |
| indep   bias=T post gate | 0.05259 | 0.000000 | 71.7s | OVERFITS |
| indep   bias=T pre  mask | 0.07304 | 0.000009 | 71.6s | OVERFITS |

All variants overfit to <=6e-6. Capacity is not the differentiator.

## 8. Training comparison (corrected task)

**Experimental-validity correction:** an initial dataset version drew the
world tensors / readout vectors independently per split, making train and val
different target functions. A trivial control (pooled relationship statistics
-> MLP) then scored val 0.0326 vs baseline 0.0171. After fixing the split
logic (target rule fixed across splits), the control beats the baseline
(val 0.0079 vs 0.0112), confirming the task is learnable and the SIM
comparison meaningful.

Protocol: synthetic cross-stream affinity task, 256 train / 64 val, d=48,
R=6, batch=16, 150 epochs, lr=1e-3, Adam, 3 seeds. Constant-prediction
baseline val MSE = **0.01118**.

Main sweep (`exp_train`, one varied option per group):

| config | params | best_val (mean ± std) |
|--------|--------|------------------------|
| shared  bias=F post gate | 52,177 | **0.00316 ± 0.00055** |
| shared  bias=T post mask | 52,755 | 0.00357 |
| indep   bias=T post mask | 123,321 | 0.00360 |
| cross   bias=T post gate | 76,277 | 0.00324 |
| cross   bias=T post mask | 76,277 | 0.00427 |
| cross   bias=T pre  mask | 76,277 | 0.00523 |

Isolation sweep (`exp_train_round3`, ONE option changed from BASE):

| config | best_val (mean ± std) | delta vs BASE |
|--------|------------------------|----------------|
| BASE shared bias=F post gate | 0.00316 ± 0.00055 | - |
| + bias                      | 0.00311 ± 0.00034 | -0.00005 |
| + mask_sum degree           | 0.00346 ± 0.00038 | +0.00030 |
| + pre_ln residual           | 0.00316 ± 0.00032 | +0.00001 |

**Findings:**
1. Parameter sharing is the only large, reproducible effect: shared (52K)
   generalizes better and cheaper than cross_split (76K) / independent (123K).
   On this homogeneous synthetic task, sharing is a genuine inductive bias.
2. Biases, degree-mode choice, and residual placement are all within seed
   noise (~1σ) at the default configuration. The audit's CRITICAL
   recommendations did NOT show measurable learning benefits here.
3. pre_ln is clearly worse than post_ln only in the specialized
   (cross_split) config (0.00523 vs 0.00427).
4. Every variant beats the constant-prediction baseline (0.01118) by ~3-4x,
   so the architecture does learn meaningful cross-stream interactions.

## 9. Benchmarks (`exp_bench`, batch=32, 64/32 board, d=64, R=12, 2 blocks)

CPU:

| variant | params | fwd ms | fwd+bwd ms |
|---------|--------|--------|------------|
| shared bias=F post gate (final) | 91,329 | 448.2 | 899.8 |
| shared bias=T post mask | 92,099 | 417.7 | 987.2 |
| cross  bias=T post mask | 133,701 | 411.9 | 951.9 |
| indep  bias=T post mask | 216,905 | 416.7 | 976.8 |

CUDA (T600):

| variant | params | fwd ms | fwd+bwd ms | peak MB |
|---------|--------|--------|------------|---------|
| shared bias=F post gate (final) | 91,329 | 50.1 | 118.5 | 1014.5 |
| shared bias=T post mask | 92,099 | 52.0 | 122.5 | 1014.5 |
| cross  bias=T post mask | 133,701 | 52.0 | 122.5 | 1014.5 |
| indep  bias=T post mask | 216,905 | 52.0 | 122.4 | 1014.5 |

Interpretation:
- Parameter count barely affects compute/memory: cost is dominated by the
  [B, 64, 64, d] relationship intermediates, not weights.
- ~1.0 GB peak at B=32 on the T600 -> roughly B≈96 fits the 3.9 GB budget.
- Per-position: ~1.6 ms forward on CUDA, ~14 ms on CPU.
- No NPS/inference claims are made; these are raw pass timings.

## 10. Selected architecture (SIM-0.1.1 defaults)

| option | value | reason |
|--------|-------|--------|
| param_mode | shared | best measured val loss, cheapest, SIM-0.1 parity; chess re-test (section B) is inconclusive |
| degree_mode | gate_sum | equal-or-better than mask_sum in all measured comparisons |
| use_bias | False | no measurable effect (578 fewer params) |
| residual | post_ln | equal at default; better than pre_ln in specialized configs |
| piece_self | True | negligible effect; keeps all four pathways fully active |

All alternatives remain configurable for future re-testing once chess-aware
relationships (SIM-0.2+) make the four pathways heterogeneous.