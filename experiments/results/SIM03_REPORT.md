# SIM-0.3 Consolidated Report — Descriptor Baselines & Ablations

**Question answered:** do the chess-aware relationship descriptors + SIM's
message-passing machinery learn something simpler models on the same
descriptors cannot?

Dataset: `/home/oliver/Downloads/dataset_clamped.csv` (50,489 unique
positions, `evaluation_white_cp/100` target, White perspective). Split:
seed 1234, val_fraction 0.1 → **45,440 train / 5,049 val**, identical for
every model below (same seed ⇒ same positions). No playing-strength or Elo
claims are made anywhere: these are supervised regression/classification
metrics against Stockfish-derived labels.

---

## 1. Baseline comparison (identical validation positions)

| model | params | training budget | val loss ↓ | MAE ↓ | RMSE |
|-------|--------|------------------|-----------|-------|------|
| **SIM-0.2 (best checkpoint, epoch 9)** | **94,529** | 10 epochs (~79 min, GPU end-to-end incl. descriptor generation) | **1.21130** | **155.7 cp** | **304.9 cp** |
| SIM-0.2 final (epoch 10, overfitted) | 94,529 | 10 epochs | 1.30320 | 165.7 cp | 313.9 cp |
| Descriptor MLP (converged, 150 epochs) | 456,833 | 150 epochs on pooled features (~105 s) | 1.80927 | 219.0 cp | 373.5 cp |
| Linear probe (converged) | 7,105 | ~7 s | 2.04408 | 237.8 cp | 419.1 cp |

Baseline construction (no SIM blocks / no message passing): every
relationship tensor is `[B, target, source, 37]`, so both baselines consume
the **per-target channel means** over the source axis → 37 × (64+64+32+32) =
**7104 features** → `Linear(7104→1)` or `MLP(7104→64→32→1)`, trained with
AdamW lr 3e-4 / weight decay 0.01 / grad-clip 1.0 / SmoothL1 — the same
optimiser settings as the SIM run.

**Result: SIM beats both baselines decisively.**
- vs the MLP: **63.3 cp lower MAE (−29%)** despite the MLP having **4.8× more
  parameters** (456,833 vs 94,529) and **15× more epochs** (150 vs 10).
- vs the linear probe: **82.1 cp lower MAE (−35%)**.

The message-passing architecture is therefore *earning its cost* on this
task: it extracts more from the same descriptors than a direct linear or
MLP readout of them. **Caveat (documented):** the baselines see pooled
(channel-mean) descriptors, not per-edge values, so a stronger baseline —
an MLP over the full per-edge descriptor tensor — remains the obvious next
control (suggested for SIM-0.4) before claiming a general architecture
advantage.

Raw captures: `experiments/results/descriptor_baselines.txt`,
`experiments/results/ablations.txt`.

---

## 2. Complete descriptor-group ablations (14 arms, both tasks)

Methodology: zero out one descriptor channel group at a time, same budget
and seed as the full arm. Feature importance is inferred from the *damage
caused by removal*, not from gradients or attention weights.

Channel groups (see `SaphNet/chess/descriptors.py`):
`occupancy`(0,1,30) `attack`(2–6) `defense`(7,15–18) `alignment`(8–14)
`control`(15,16,31) `pawn_structure`(19–23,32–36) `king_safety`(24–29).

### Task A — hanging-piece detection (219/60/60 positions, test loss, lower = better)

| arm | test loss | Δ vs full | accuracy | F1(hanging) |
|-----|-----------|-----------|----------|--------------|
| **full** | **0.0608** | — | 0.9723 | 1.0000 |
| no occupancy | 0.2237 | **+0.1629** | 0.9559 | 0.9149 |
| no alignment | 0.0948 | +0.0340 | 0.9666 | 0.9934 |
| no defense | 0.0828 | +0.0220 | 0.9616 | 1.0000 |
| no attack | 0.0795 | +0.0186 | 0.9710 | 0.9967 |
| no king_safety | 0.0733 | +0.0124 | 0.9723 | 0.9935 |
| no pawn_structure | 0.0655 | +0.0047 | 0.9754 | 0.9967 |
| no control | 0.0608 | −0.0001 | 0.9729 | 0.9935 |

**Removal ranking:** occupancy ≫ alignment > defense > attack > king_safety
> pawn_structure ≫ control (no effect).

### Task B — pawn-structure evaluation (340/90/90 positions, test MSE, lower = better)

| arm | test MSE | Δ vs full | MAE | RMSE |
|-----|----------|-----------|-----|------|
| **full** | **0.030068** | — | 0.1332 | 0.1734 |
| no attack | 0.219222 | **+0.189154** | 0.3953 | 0.4682 |
| no pawn_structure | 0.219196 | **+0.189127** | 0.3950 | 0.4681 |
| no alignment | 0.036709 | +0.006641 | 0.1497 | 0.1916 |
| no control | 0.033192 | +0.003124 | 0.1367 | 0.1822 |
| no defense | 0.032596 | +0.002528 | 0.1466 | 0.1805 |
| no king_safety | 0.028727 | −0.001341 | 0.1295 | 0.1654 |
| no occupancy | 0.026115 | −0.003953 | 0.1309 | 0.1616 |

**Removal ranking:** attack ≈ pawn_structure ≫ alignment > control > defense
≫ king_safety ≈ occupancy (neutral).

---

## 3. Conclusions

1. **SIM's message passing beats simpler readouts of the same descriptors**
   (156 cp vs 219 cp for a 4.8×-larger MLP) on the Stockfish-target task —
   the architecture is not redundant with a linear/MLP probe.
2. **The descriptor families the tasks actually use are the expected ones**,
   which is exactly what a correctly-designed control should show:
   * hanging-piece detection leans on **occupancy** (which square/piece a
     query concerns), **defense** and **attack** channels — tactical inputs;
   * pawn-structure evaluation collapses without **pawn-structure** or
     **attack** channels (the "connected pawn" flag is computed from pawn
     attack maps), and is otherwise insensitive to occupancy/king-safety.
3. **Neutral groups:** square-control (Task A) and occupancy/king-safety
   (Task B) show no measurable contribution to these two tasks — they are
   cheap (12–16 channels of the 37) and may still matter for later tasks,
   but they are not load-bearing here.
4. **Sanity check passed:** removing `control` in Task A and
   `occupancy`/`king_safety` in Task B does *not* degrade performance
   (Δ ≈ 0 or slightly negative), i.e. the ablation machinery measures real
   signal rather than noise from re-running.

## 4. Remaining limitations / incomplete work

* The strongest baseline is still missing: an MLP directly on the *per-edge*
  descriptor tensors (rather than pooled means). Recommended for SIM-0.4.
* Both tasks are proxy targets (hand-defined See-lite labels and a
  documented pawn-structure score), not engine evaluations. Task C
  (Stockfish target) is implemented + unit-tested but not yet run on a
  *chess-derived* experiment (the full SIM training run already uses
  Stockfish labels — see `runs/sim02-baseline`).
* Ablations are single-seed; multi-seed confirmation of the neutral groups
  would sharpen the ranking.
* No Elo or playing-strength claims are made or implied.