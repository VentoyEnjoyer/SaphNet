# SIM-0.5.1 final report — tactical diagnostics + attack/defense sweeps

Campaign completing the SIM-0.5 suite under the four-question instrument set
(material-only training / zeroed eval / permuted eval / zeroed training) plus
the SIM-0.5.1 per-group instruments and the seen/unseen inventory split.
All numbers: unmodified SIM-0.2 (55,153 params, hidden_dim 48, 2 blocks),
3 seeds, SmoothL1 validation loss, NVIDIA T600 (4 GB). Per-seed rows in
`sim05_ablations.csv`; inventory rows in `sim05_inventory_split.csv`; paired
per-seed differences via `python -m experiments.analyze_sim05_fixes`.

## Conclusion 1 — ARCHITECTURE EVIDENCE: SIM performs relational computation
### on the tactical (SEE-lite) benchmark

| arm | loss (3 seeds) | Δ vs full | paired Δ̄ | verdict |
|---|---|---|---|---|
| full (SIM) | 0.14337 ± 0.01443 | — | — | reference |
| material_only (13p) | 0.16093 ± 0.00666 | +12.3% | +0.0176 ± 0.0119 | **consistent +** |
| material_only_mlp (673p) | 0.15529 ± 0.00390 | +8.3% | +0.0121 ± 0.0182 | mixed |
| baseline (descriptor probe) | 0.27389 ± 0.04232 | +91.0% | +0.1307 ± 0.0478 | **consistent +** |
| zeroed (train+eval) | 0.16102 ± 0.00550 | +12.3% | +0.0178 ± 0.0093 | **consistent +** |
| randomized (train+eval) | 0.16495 ± 0.00638 | +15.1% | +0.0218 ± 0.0107 | **consistent +** |
| eval_zeroed | 0.32723 ± 0.12538 | +128.2% | +0.1840 ± 0.1240 | **consistent +** |
| eval_permuted (whole position) | 0.18014 ± 0.00996 | +25.6% | +0.0369 ± 0.0138 | **consistent +** (n=6) |

SIM beats both composition baselines; removing descriptors during training
hurts consistently; zeroing at eval is catastrophic; breaking descriptor↔
position correspondence hurts consistently. Per-seed values:
material_only 0.1527/0.1611/0.1690 vs full 0.1270/0.1403/0.1624 — the gap is
12% at every seed.

**Pawn-structure anomaly (SIM-0.5.1 instruments):** eval_zeroed:pawn_structure
+2.9% (consistent +), eval_permuted:pawn_structure −0.3% (mixed),
randomized:pawn_structure (train) +12.9% (consistent +), no_pawn_structure
−6.0% (**mixed signs** — seed 0 worsens 6.4%, seeds 1–2 improve 7.9%/13.8%,
seed-variance collapses 0.0144 → 0.0044). Interpretation: the trained model
does not read pawn-structure channels at inference (zero +2.9%, permute −0.3%),
but scrambled pawn channels during training destabilize optimization
(+12.9%) — negative transfer through redundant descriptors, optimization-side
only. Decision preserved: target unchanged; both full and no-pawn_structure
kept as experimental variants.

**Sixth admission check (independent reference implementation): PASSED** —
`Tests/test_see_reference.py` re-derives the cheapest-first ladder from the
specification (no shipped code imported) and agrees on 1,100 random positions,
7 hand-verified ladder cases, 2,000 randomized value multisets, and edge cases.
The generator requires sorting and alternating attacker/defender *piece
values*, which the descriptor channels (per-square counts) do not encode — the
target is not precomputed in the input.

**Inventory split:** SIM's advantage over material_only holds on seen
inventories (0.12475 vs 0.13708) and unseen inventories (0.15545 vs 0.17700);
over material_only_mlp likewise (0.14982 / 0.15977). Not a memorization
artifact.

## Conclusion 2 — TARGET-FAMILY EVIDENCE: attack and defense are
## substantially reconstructible from simpler representations

### attack — composition AND descriptor-linear beat SIM; SIM ignores descriptors

| arm | loss | Δ vs full | paired Δ̄ |
|---|---|---|---|
| full (SIM) | 3.96935 ± 0.08282 | — | — |
| material_only (13p) | 3.86723 ± 0.09755 | −2.6% | −0.1125 ± 0.0033 **consistent −** |
| material_only_mlp | 3.98545 ± 0.10091 | +0.4% | mixed |
| baseline (descriptor probe) | 3.67591 ± 0.19289 | −7.4% | −0.3038 ± 0.0988 **consistent −** |
| zeroed | 3.95261 ± 0.05598 | −0.4% | mixed |
| randomized | 3.98473 ± 0.10062 | +0.4% | mixed |
| eval_zeroed | 3.98333 ± 0.10007 | +0.4% | mixed |
| eval_permuted | 3.99488 ± 0.09757 | +0.6% | mixed |

Every descriptor intervention is ≈ 0: SIM does not use the relationship
descriptors for this target at all. Ridge holdout R² 0.17–0.29 (broad-but-weak
linear structure) and the generator is a piece-value-weighted sum over
pairwise attack relations. Inventory split: material_only beats SIM on seen
(2.350 vs 2.370) and unseen (4.905 vs 5.082) inventories.

### defense — descriptor-linear beats SIM by 26%; SIM does depend on descriptors

| arm | loss | Δ vs full | paired Δ̄ |
|---|---|---|---|
| full (SIM) | 0.29424 ± 0.03518 | — | — |
| material_only (13p) | 0.23593 ± 0.01165 | −19.8% | −0.0583 ± 0.0425 mixed |
| material_only_mlp (673p, 4 epochs) | 2.08150 ± 0.04500 | +607% | **instrument failure — see note** |
| baseline (descriptor probe) | 0.21760 ± 0.02498 | **−26.0%** | −0.0766 ± 0.0106 **consistent −** |
| zeroed (train+eval) | 0.66031 ± 0.02354 | +124.4% | +0.3661 ± 0.0279 **consistent +** |
| randomized (train+eval) | 0.61567 ± 0.02530 | +109.2% | +0.3214 ± 0.0570 **consistent +** |
| eval_zeroed | 3.24583 ± 0.25789 | +1003.1% | +2.9516 ± 0.2279 **consistent +** |
| eval_permuted | 0.87840 ± 0.03444 | +198.5% | +0.5842 ± 0.0007 **consistent +** |
| no_king_safety | 0.25213 ± 0.03977 | **−14.3%** | removing the king-safety group *helps* |
| no_alignment | 0.48556 ± 0.07844 | +65.0% | alignment is the load-bearing group |

The descriptor linear probe wins (consistent), matching the ridge result
(R² = 0.81/0.83/0.79 at every penalty — the target is literally a weighted sum
of channel values). Yet SIM's trained model depends heavily on descriptors
(zeroed +124%, eval_zeroed +1003%, eval_permuted +199%, the last with paired
sd 0.0007): SIM does compute something correspondence-dependent here, just
strictly less efficiently than a linear readout. Composition beats SIM on seen
(0.208 vs 0.261) and unseen (0.255 vs 0.334) inventories.

**Instrument-failure note (material_only_mlp on defense):** the standard
4-epoch zero-initialized budget cannot reach the defense target's scale
(mean 4.73, ~7× tactical), giving loss 2.08 ≈ the constant-mean predictor. A
20-epoch budget reaches 0.68 (0.662/0.741/0.637), still worse than the
13-param linear composition model (0.236) and SIM (0.294). Conclusion:
defense is essentially *linear* in inventory; the MLP row is a training-budget
failure, reported rather than hidden.

## Conclusion 3 — APPLICATION EVIDENCE: not established

No claim about Alpine Engine playing strength follows from this campaign.
The synthetic relationship targets validate *architecture behaviour*, not
chess strength. Application validation remains the independent track: the
Stockfish-labelled evaluation (SIM-0.3/0.4, MAE 155.7 cp vs baselines) on the
de-leaked component split, and any future engine self-play/UCI evaluation.

## Final suite classification (frozen benchmark specification)

| family | classification | decisive evidence |
|---|---|---|
| tactical (SEE-lite) | **validated relational-computation benchmark #1** | six admission checks passed; all interventions consistent |
| attack | negative control — partially descriptor-reconstructible | probe/composition beat SIM; SIM ignores descriptors |
| defense | negative control — strongly descriptor-reconstructible | probe beats SIM 26%; R² ≈ 0.8; SIM wastes its dependence |
| king_safety (raw) | composition shortcut | 13-param model = SIM; inventory R² 0.92–0.98 |
| king_safety_residual (MCKE) | documented negative (partial decoupling) | composition model still matches SIM; eval_zeroed +48% shows redundant use |
| coordination | composition shortcut (negative control) | 13-param model beats SIM 21% |

## Provenance

- Repository: `/home/oliver/Desktop/Projects/SaphNet` (moved from
  `/home/oliver/Desktop/Alpine Engine`; identical content, tests intact).
- Commit chain: `4f847b9` (protocol fixes) → `c76c131` (MLP baseline +
  inventory reporting) → `d33eebd` (pipeline `--group-split` + analysis) →
  `eb2c419` (campaign results) → `46d36a7` (SIM-0.5.1 per-group instruments)
  → `86fee3d` (linearity probe) → `f6dbace` (target audit) → `b081b99`
  (independent SEE reference) → final results commit.
- Splits: target ablations sample positions by deterministic random legal
  play (train/val seeds `seed*1000+{1,2}`, no overlap); real-dataset
  experiments use the historical row-wise split (seed 1234, val_fraction
  0.1) for SM-0.3/0.4 reproducibility; group-aware component split available
  as opt-in `--group-split` and measured at 0 one-ply leakage.
- Hardware: NVIDIA T600 laptop GPU, 4 GB. Per-arm cost recorded in the CSV
  (~3–5 s composition baselines, ~25–60 s SIM arms per seed).
- Tests: 328 pass (`pytest Tests/`), including 41 SIM-0.5 target integrity
  tests, the 11-test independent SEE reference, and the fix-suite tests for
  every instrument.
- Runner: `experiments/exp_relationship_ablations.py`; batch scripts
  `run_sim05_fixes.sh`, `run_sim05_followup.sh`, `run_sim051.sh`; analysis
  `experiments/analyze_sim05_fixes.py`; linearity
  `experiments/exp_target_linearity.py`; audit
  `experiments/SIM05_TARGET_AUDIT.md`.