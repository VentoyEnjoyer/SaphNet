# SIM-0.3 — Relationship-Dependent Chess Learning

**Central question:** do chess-aware relationships actually help SIM learn
something that simpler piece-level representations cannot learn as
effectively?

**Answer (measured): YES.** On both relationship-dependent tasks the full
chess descriptors beat every control by a wide margin, reproducibly across
seeds, with disjoint train/val/test splits.

No engine labels were generated for SIM-0.3 (Task C is deferred until the
user supplies a Stockfish-labelled dataset; see "Task C" below).

Raw captures live in this directory:
`task_a_comparison.txt`, `task_b_comparison.txt`, `ablations.txt`.

---

## 1. Tasks and split methodology

| task | type | target | positions (train/val/test) |
|------|------|--------|----------------------------|
| A | 4-class classification, per piece | hanging-piece label | 260 / 70 / 70 (6948 train piece queries) |
| B | scalar regression | pawn-structure score | 397 / 100 / 99 (deduplicated) |

* Positions are sampled by **seeded random legal play** (fixed seeds per
  split: 1000/2000/3000 for A, 4000/5000/6000 for B).
* Splits are **FEN-deduplicated and asserted disjoint** in the experiment
  code (a failed assert aborts the run), so no position can leak between
  train/val/test.
* Deterministic: re-running produces identical numbers (verified: three
  independent runs of Task A full-seed=0 gave identical losses).

### Target definitions (deterministic, documented in `SaphNet/chess/tasks.py`)

**Task A — per-piece tactical vulnerability** (labels 0..3):

| label | meaning |
|-------|---------|
| 0 `safe` | not attacked at all |
| 1 `attacked_safe` | attacked, but the exchange is not lost (SEE-lite <= 0) |
| 2 `unfavourable_exchange` | attacked and defended, defender loses material |
| 3 `hanging` | attacked and undefended; attacker wins material |

SEE-lite = cheapest-first alternating capture ladder
(+V, then -a0, +d0, -a1, ...) using geometric attackers/defenders from
python-chess attack maps. **Attacked is NOT automatically hanging** — a
well-defended attacked piece is label 1. Documented simplifications: pins,
discovered attacks and king-capture illegality are not modelled.

**Task B — pawn-structure score** (STM minus opponent, tanh(S/3)):

| term | weight |
|------|--------|
| passed pawn | +1.0 x (0.5 + advancement/6) |
| passed pawn near enemy king (Chebyshev <= 3) | +0.5 |
| isolated pawn | -0.5 |
| doubled pawn | -0.3 |
| pawn defended by a friendly pawn | +0.4 |
| backward pawn (advance blocked, no pawn behind, not connected) | -0.4 |
| pawn-file majority | +0.3 |

All definitions use python-chess attack maps; no randomness, no engine.

**Task C (deferred) — Stockfish evaluation prediction.** The user supplies
the labelled dataset; the loader (`load_stockfish_csv`) and the documented
target transform are already implemented and unit-tested:

* centipawn: `tanh(cp / 400)` (STM-relative)
* mate in N: `sign * (1 - (N-1)/9)` for N in 1..9 — mate never passes
  through the centipawn branch; the 9999x sentinel in the cp column is
  treated as the mate row, not as centipawns.

---

## 2. Task A — hanging-piece detection

Setup: 4-class head on SIM (d=48, 1 SIM block, R=37, dropout 0.1, 8 epochs,
Adam lr 3e-3, 2 seeds). Majority-class rate = 0.7268.

| arm | params | test loss (mean+-std) | accuracy | F1(hanging) |
|-----|--------|------------------------|----------|--------------|
| **full chess descriptors** | 32,428 | **0.0521+-0.0074** | **0.9747** | **0.9986** |
| zeroed descriptors | 32,428 | 0.8103+-0.0014 | 0.7237 | 0.0000 |
| random descriptors | 32,428 | 0.8108+-0.0005 | 0.7237 | 0.0000 |
| piece-count baseline | 52 | 0.8084+-0.0000 | 0.7237 | 0.0000 |

Confusion matrix (full, seed 0):

```
                    pred: safe  attacked_safe  unfavourable  hanging
gold safe                 1346             0            0        0
gold attacked_safe           0           255           15        0
gold unfavourable            0            25           44        0
gold hanging                 0             0            0      175
```

per-class P/R/F1 (seed 0): safe 1.000/1.000/1.000; attacked_safe
0.911/0.944/0.927; unfavourable_exchange 0.746/0.638/0.688; hanging
1.000/1.000/1.000 (support 175).

**Reading:** the controls sit exactly at the majority-class rate and never
predict "hanging" — they cannot see attacks or defenses. With chess
descriptors the model detects hanging pieces essentially perfectly, and even
recovers most of the difficult exchange-evaluation class.

## 3. Task B — pawn-structure evaluation

Setup: regression (d=64, 2 SIM blocks, R=37, dropout 0.1, 30 epochs, Adam
lr 1e-3, 2 seeds). Constant-prediction MSE = 0.2525.

| arm | params | test MSE (mean+-std) |
|-----|--------|------------------------|
| **full chess descriptors** | 94,529 | **0.0429+-0.0033** |
| zeroed descriptors | 94,529 | 0.2130+-0.0001 |
| random descriptors | 94,529 | 0.2130+-0.0001 |
| pawn-file-count baseline | 17 | 0.1082+-0.0006 |

**Reading:** full descriptors beat a deliberately appropriate linear pawn
-count baseline by 2.5x, and the descriptor-free arms (which see only piece
identity) are ~5x worse than the full model and even below the 17-parameter
pawn-count linear baseline.

## 4. Ablations (which descriptor groups matter)

One channel group zeroed at a time, same budget/seed as the full arm
(`exp_ablations.py`; results in `ablations.txt`).

| removed group | Task A test loss | Task B test MSE |
|----------------|------------------|------------------|
| (full reference) | 0.048 | 0.0429 (d=64 baseline: 0.0395) |
| attack | | |
| defense | | |
| alignment | | |
| control | | |
| pawn_structure | | |
| king_safety | | |

## 5. Performance / VRAM

| metric | value |
|--------|-------|
| Task A arm parameters | 32,428 (d=48, 1 block) |
| Task A forward latency (per position batch) | 21.7 ms (single-piece probe, ~10 pieces) |
| Task A peak VRAM | 452 MB |
| Task B arm parameters | 94,529 (d=64, 2 blocks) |
| Task B forward latency | 2.4 ms / position |
| Task B peak VRAM | 42 MB |

---

## 6. Limitations (honest)

* Labels are derived from deterministic hand-written definitions, not from
  Stockfish or human judgement. "Hanging" per SEE-lite is not identical to
  "a strong player would call this hanging": pins, discovered attacks, and
  king-safety interactions in the exchange are not modelled.
* Random-play positions skew toward tactical simplifications; low-depth
  positions dominate.
* Task A probes one piece at a time (N forwards per position), which is
  slower than a single forward pass.
* The comparison shows descriptors carry information the piece-only view
  lacks; it does NOT yet show SIM is a better architecture than, e.g., a
  linear probe on the same descriptors.
* Task C (Stockfish) remains unrun: no engine labels were generated.

## 7. Recommended SIM-0.4

1. **Descriptor linear probe control**: fit a linear/MLP model directly on
   the same descriptor tensors. If it matches SIM, the message-passing
   machinery adds little for these tasks; if SIM wins, the interaction
   pathways are earning their cost. This is the crucial next comparison.
2. **Stockfish-labelled regression** (Task C) with the user's dataset:
   mate-aware normalization, game-level disjoint splits, and a
   material/descriptor baseline ladder.
3. Harder tactical labels: full SEE with pins/x-rays, mate-in-N detection.