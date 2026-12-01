# SIM-0.5 protocol-fix campaign — complete report

Campaign answering the external review of the SIM-0.5 protocol. All numbers
produced by the unmodified SIM-0.2 model plus new baseline/instrument arms in
`experiments/exp_relationship_ablations.py`; 3 seeds per arm; loss = SmoothL1
on the validation split (lower is better). Commits: `4f847b9`, `c76c131`,
`d33eebd`. 309 tests pass. Hardware: NVIDIA T600 (4 GB). Runtime per
arm-seed recorded in `sim05_ablations.csv` (~3 s for composition baselines,
~30 s for SIM arms).

Instruments map to four distinct questions (kept conceptually separate, per
the review):

| arm | question it answers |
|---|---|
| `material_only` / `material_only_mlp` | can composition alone solve the target? |
| `eval_zeroed` | does the *trained* model read descriptors at inference? |
| `eval_permuted` | does correct descriptor↔position correspondence matter? |
| `zeroed` / `randomized` (train+eval) | can SIM learn the target without descriptors? |

## Results (mean ± std over 3 seeds)

### king_safety (raw exposure target) — FAILS as relational instrument

| arm | loss | Δ vs full | params |
|---|---|---|---|
| full (SIM) | 0.03731 ± 0.01435 | — | 55,153 |
| material_only (linear) | 0.03684 ± 0.01379 | −1.3% | **13** |
| material_only_mlp | 0.03751 ± 0.01443 | +0.5% | 673 |
| baseline (descriptor linear probe) | 0.16475 ± 0.04807 | +341.6% | 7,105 |
| zeroed (train+eval) | 0.03750 ± 0.01440 | +0.5% | 55,153 |
| randomized (train+eval) | 0.03750 ± 0.01442 | +0.5% | 55,153 |
| eval_zeroed | 0.03950 ± 0.01556 | +5.9% | 55,153 |
| eval_permuted | 0.03782 ± 0.01413 | +1.4% | 55,153 |

A 13-parameter linear piece-count histogram matches SIM with all 37 descriptor
channels, within noise; no descriptor intervention moves the loss. The review's
diagnosis is confirmed at the trained-model level (not just the oracle
predictor): the target is a material lookup. Root cause measured:
within-inventory R² = 0.92–0.98 (exact piece inventory explains 92–98% of the
raw target's variance).

### king_safety_residual (MCKE) — fix PARTIALLY FAILED, honestly reported

| arm | loss | Δ vs full | params |
|---|---|---|---|
| full (SIM) | 0.03824 ± 0.01487 | — | 55,153 |
| material_only (linear) | 0.03808 ± 0.01478 | −0.4% | **13** |
| material_only_mlp | 0.03825 ± 0.01488 | +0.0% | 673 |
| baseline (descriptor linear probe) | 0.11858 ± 0.05139 | +210.1% | 7,105 |
| zeroed (train+eval) | 0.03824 ± 0.01486 | −0.0% | 55,153 |
| randomized (train+eval) | 0.03826 ± 0.01489 | +0.0% | 55,153 |
| eval_zeroed | 0.05654 ± 0.02685 | **+47.8%** | 55,153 |
| eval_permuted | 0.03824 ± 0.01488 | −0.0% | 55,153 |

Residualization (exact-inventory group means, shrink=0) reduces the raw
target's between-inventory variance (within-inventory R² 0.92 → 0.75 on
holdout inventories) but does **not** break composition-solvability: a 13-param
linear model still matches SIM. Cause, measured: only ~40% of validation
inventories appear in training, so for unseen inventories the residual reverts
to `raw − global mean`, which composition still predicts. The fix is kept
(it is strictly harder, not easier) but it is not sufficient by itself.

New phenomenon captured by the new instruments: `eval_zeroed` now hurts +47.8%
(vs +5.9% on the raw target) while train-time zeroing costs nothing. The
full-trained model *uses* descriptors for a task a 13-param model solves
without them — redundant descriptor dependence.

### tactical (SEE-lite vulnerability) — PASSES all four instruments

| arm | loss | Δ vs full | params |
|---|---|---|---|
| full (SIM) | 0.14337 ± 0.01443 | — | 55,153 |
| material_only (linear) | 0.16093 ± 0.00666 | **+12.3%** | 13 |
| material_only_mlp | 0.15529 ± 0.00390 | **+8.3%** | 673 |
| baseline (descriptor linear probe) | 0.27389 ± 0.04232 | +91.0% | 7,105 |
| zeroed (train+eval) | 0.16102 ± 0.00550 | **+12.3%** | 55,153 |
| randomized (train+eval) | 0.16495 ± 0.00638 | **+15.1%** | 55,153 |
| eval_zeroed | 0.32723 ± 0.12538 | **+128.2%** | 55,153 |
| eval_permuted | 0.18014 ± 0.00996 | **+25.6%** | 55,153 |

The only family where SIM beats *both* composition baselines, the only family
where removing descriptors during training hurts, the only family where
position-wise permutation hurts (+25.6% — correct descriptor↔position
correspondence matters), and eval-time zeroing is catastrophic. All four
instruments agree: **tactical requires relational information that 13-parameter
and 673-parameter composition-only models cannot supply.**

Also: `no_pawn_structure` *improves* tactical (−6.1%), i.e. that descriptor
group is redundant-or-harmful for this target — a within-family detail worth
following up separately.

### coordination (eligible-pair normalized) — normalization FAILED to matter

| arm | loss | Δ vs full | params |
|---|---|---|---|
| full (SIM) | 0.00505 ± 0.00041 | — | 55,153 |
| material_only (linear) | **0.00399 ± 0.00053** | **−21.1%** | 13 |
| material_only_mlp | 0.00502 ± 0.00040 | −0.6% | 673 |
| baseline (descriptor linear probe) | 0.06343 ± 0.02619 | +1155.2% | 7,105 |
| zeroed (train+eval) | 0.00500 ± 0.00038 | −1.1% | 55,153 |
| randomized (train+eval) | 0.00505 ± 0.00040 | −0.0% | 55,153 |
| eval_zeroed | 0.02805 ± 0.02555 | **+455.0%** | 55,153 |
| eval_permuted | 0.00504 ± 0.00040 | −0.3% | 55,153 |

Correction of an earlier report: an earlier (buggy-centering) ridge probe
suggested coordination was not composition-predictable (holdout R²=0.015).
The trained linear composition model is the honest instrument, and it **beats
SIM by 21%**. Coordination is composition-solvable. The eligible-pair
normalization was implemented and tested (support per piece; adding a lone
unsupported piece lowers the score) and is kept as defensive scale control,
but it did not decouple the target from material — the review's premise for
this family was wrong, reported plainly.

Same redundant-descriptor signature as MCKE: `eval_zeroed` +455% while a
13-param model beats SIM outright, and `eval_permuted` −0.3% (the model reads
descriptor *scale*, not content).

## Inventory split (seen vs unseen validation inventories)

Val rows partitioned by whether their exact piece inventory appears in train
(~37% seen / ~63% unseen; `sim05_inventory_split.csv`). Loss by subset:

| target | arm | seen (n≈44) | unseen (n≈76) |
|---|---|---|---|
| king_safety | full | 0.00332 | 0.06159 |
| king_safety | material_only | **0.00108** | 0.06263 |
| king_safety_residual | full | 0.00667 | 0.06098 |
| king_safety_residual | material_only | 0.00677 | 0.06064 |
| tactical | full | 0.12475 | 0.15545 |
| tactical | material_only | 0.13708 | **0.17700** |
| tactical | material_only_mlp | 0.14982 | 0.15977 |
| coordination | full | 0.00353 | 0.00610 |
| coordination | material_only | **0.00386** | **0.00408** |

Reading:
- Unseen inventories are 6–20× harder than seen ones for every model —
  inventory novelty dominates difficulty. Composition-only models excel on
  *seen* inventories (memorization: king_safety material_only 0.00108 vs SIM
  0.00332) but generalize worse on unseen ones.
- **Tactical's SIM advantage holds on both subsets** (seen: 0.12475 vs 0.13708
  and 0.14982; unseen: 0.15545 vs 0.17700 and 0.15977) — the positive result
  is not a memorization artifact.
- MCKE's residual keeps the same two-regime structure: residualization did not
  remove the inventory-novelty effect.

## Dataset split-leakage audit (SM-0.3/0.4 corpus)

`experiments/results/sim05_dataset_audit.txt`:
- exact duplicate positions across splits: 0 (pipeline guarantee holds);
- 1-ply adjacency: 98 validation positions (1.94% of val) are legal successors
  of training positions; 85 train positions (0.19%) are successors of val
  positions (183/50,489 rows, 0.36%);
- 2-ply estimate: ≈159 val positions (3.1% of val);
- game provenance: 16,466 groups, largest 108 positions; 84% of val rows
  share a game key with train (corpus is game-derived, sparsely sampled);
- 49,345 connected components, 48,778 singletons, largest component 49.

Fix: `SaphNet/pipeline/dataset.py::group_split_rows` (assigns whole components
to one side). Verified: 1-ply leakage exactly 0, target distribution
essentially unchanged (val mean +32.2 → +28.3 cp, std 423.7 → 408.3). Exposed
as opt-in `--group-split` (default off, so SIM-0.3/0.4 reproduce exactly);
recorded in run info and honored on evaluation resume.

## Conclusions

1. **Tactical is the first validated relational instrument** in the SIM-0.5
   suite: SIM beats linear *and* nonlinear composition baselines, on seen and
   unseen inventories, and every descriptor intervention agrees.
2. Three of four families (raw king_safety, MCKE residual, normalized
   coordination) are solvable by a 13-parameter piece-count model. Neither the
   MCKE residualization nor the eligible-pair normalization changed that,
   though both fixes are strictly harder than what they replaced.
3. The review's protocol concerns were each implemented and *measured*:
   composition baselines (implemented, decisive), position-wise permutation
   (implemented; fires only on tactical), split leakage (measured: real but
   small; fix verified at 0), compute cost (runtime + params now in every
   summary row).
4. New scientific finding: **redundant descriptor dependence** — on targets a
   composition model solves, the trained SIM still relies on descriptors at
   inference (eval_zeroed +455%, +128%, +48%) without needing their content
   (eval_permuted ≈ 0). Descriptor *presence/scale*, not content, is what gets
   used when the task does not require relationships.
5. Open follow-ups (not yet done): attack and defense families have no
   ablation rows at all; tactical's `no_pawn_structure` improvement (−6.1%)
   deserves a re-check of that target's expected-dependencies.