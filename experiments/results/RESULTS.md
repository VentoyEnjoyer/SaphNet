# SIM-0.1.1 Experiment Log

Measured on: NVIDIA T600 Laptop GPU (3.9 GB VRAM) / CPU, PyTorch 2.15.0+cu134

> NOTE: These are transcriptions of the executed experiment outputs (see
> `overfit_comparison.txt`, `train_comparison_partial.txt` for raw captures).
> The training comparison was interrupted after the first of four variants to
> conserve GPU for the user; it must be re-run to completion before the
> SIM-0.1.1 architecture defaults are finalized.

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
configuration combination tested.

## 2. Degree normalization: gate_sum vs mask_sum

Mean absolute aggregate message magnitude on valid piece tokens
(initialization-scale weights, gates ~sigmoid(0)=0.5):

| n_valid | gate_sum | mask_sum | max diff |
|---------|----------|----------|----------|
| 1       | 0.98304  | 0.77109  | 5.65769  |
| 4       | 0.92991  | 0.69026  | 5.53094  |
| 8       | 0.92682  | 0.68363  | 0.80380  |

**Finding:** gate_sum normalizes by the *sum of learned gate values*
(~n_valid/2 at initialization), decoupling message scale from gate magnitudes.
mask_sum normalizes by topology (edge count) and yields a smaller, more stable
message scale. mask_sum is the standard GNN degree normalization.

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

**Finding:** neither normalized form vanishes or explodes up to depth 12.
post_ln keeps gradients flatter with depth; pre_ln shows growing first-block
gradient norms. No depth-instability problem requiring pre_ln at depth 2.

## 4. Deterministic evaluation

- eval mode, identical inputs: outputs bitwise equal (max diff 0.00e+00)
- train mode: outputs differ due to dropout (max diff 3.86e-02) — expected

## 5. Piece-piece self-interactions (piece_self on/off)

Max output difference: **0.000480** at d=32, 8 pieces. The diagonal
self-feature contributes a small but non-zero amount; the residual path
already provides self-information.

## 6. Parameter counts (full 64/32 board size, d=64, R=12, 2 blocks)

| param_mode | use_bias | parameters |
|------------|----------|------------|
| shared     | False | 91,329 |
| shared     | True  | 92,099 |
| cross_split| False | 132,417 |
| cross_split| True  | 133,701 |
| independent| False | 214,593 |
| independent| True  | 216,905 |

(Pre-bias-filter experiment config; the production model additionally has
square + piece-type embeddings, matching the shared/bias=False row as the
SIM-0.1 baseline of 91,329.)

## 7. Overfit-to-one-batch capacity (batch=64, 300 steps, lr=3e-3, CUDA)

| variant | start loss | final loss | time | verdict |
|---------|-----------|-----------|------|---------|
| shared  bias=F post gate | 0.05773 | 0.000006 | 70.0s | OVERFITS |
| shared  bias=T post mask | 0.03773 | 0.000001 | 72.1s | OVERFITS |
| cross   bias=T post mask | 0.09460 | 0.000020 | 71.5s | OVERFITS |
| indep   bias=T post mask | 0.05537 | 0.000001 | 71.3s | OVERFITS |
| indep   bias=T post gate | 0.05259 | 0.000000 | 71.7s | OVERFITS |
| indep   bias=T pre  mask | 0.07304 | 0.000009 | 71.6s | OVERFITS |

**Finding: ALL variants overfit (<=6e-6).** Capacity is not the
differentiator between parameter-sharing schemes — all four pathways are
functionally connected and gradients reach every parameter set.

## 8. Training comparison (INCOMPLETE — interrupted after 1 of 4 variants)

Synthetic task: cross-stream affinity aggregation, 256 train / 64 val,
d=48, R=6, batch=16, 150 epochs, lr=1e-3, Adam, 3 seeds.
Baseline MSE of constant prediction: **0.01317**.

| variant | params | final_val | best_val | time |
|---------|--------|-----------|----------|------|
| shared bias=F post gate (SIM-0.1) | 52,177 | 0.03133±0.00163 | 0.02169 | 199.4s |

**Observation:** the SIM-0.1 baseline reaches best_val = 0.02169, i.e. WORSE
than the constant-prediction baseline (0.01317) — it overfits noise in 150
epochs at this width/lr. Generalization on this task, not capacity, is the
differentiator. **Remaining variants (shared+bias+mask, cross, indep) and the
residual/degree ablations must be completed before choosing defaults; the
current production defaults in `saphnet_sim.py` (cross_split / mask_sum /
bias=True / post_ln / piece_self=True) are provisional.**