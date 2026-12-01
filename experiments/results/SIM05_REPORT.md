# SIM-0.5 Report — Relationship Generation & Chess Integration Preparation

**Question:** does SIM's relational architecture learn chess relationships when
trained on targets that genuinely depend on those relationships?

**Short answer: partially — and the negative result is as informative as the
positive one.** On a tactical-vulnerability target that requires relationship
information, removing all descriptors hurts (+0.017 val loss) and SIM beats a
conventional linear baseline by 2×. On a king-safety target, zeroing *and*
randomizing every descriptor changes nothing, i.e. the model solved that
target from piece identity alone.

**Status: Phases 0–4 complete for 2 of 5 target families; Phases 5–6
partially complete (see §6).**

---

## A. What was done

| phase | status | evidence |
|-------|--------|----------|
| 0 — SIM-0.4 closure | ✅ complete | multi-seed sweep finished (commit `9d6414d`); capacity-matched MLP plateaued at val 2.08008 over 22 epochs (already reported in SIM04_REPORT) |
| 1 — Target design | ✅ complete | `experiments/SIM05_DESIGN.md` |
| 2 — Target generators | ✅ complete | `experiments/relationship_targets/` (5 families + shared utils) |
| 3 — Integrity validation | ✅ complete | `Tests/test_relationship_targets.py` — **41 tests pass** |
| 4 — Relationship ablations | ⏳ 2 of 5 families | king_safety ✅, tactical ✅; coordination/attack/defense pending |
| 5 — Full training runs | ⏸ not started | deliberately not started (see §6) |
| 6 — Integration design | ✅ complete | `experiments/SIM05_INTEGRATION_DESIGN.md` |

### Targets implemented (all deterministic, side-to-move relative)

| family | definition | expected dependencies |
|--------|-----------| attack, defense, king_safety |
| king_safety | supported-attacker pressure on the mover's king zone, weighted by defender coverage and attacker support (supported attacker 1.0×, hanging 0.25×) | attack, defense, king_safety, occupancy |
| tactical | sum of positive SEE-lite ladder exposure over the mover's pieces (attacked ≠ lost) | attack, defense |
| coordination | Σ value × defenders, own minus half the opponent's | defense, pawn_structure, alignment |
| attack | redundancy-weighted attacking force minus the opponent's | attack, control |
| defense | defended own material + covered king-zone squares × 0.1 | defense, control, king_safety |

### Ablation methodology (unchanged from SIM-0.3/0.4)
Unmodified SIM-0.2 (hidden_dim=48, 2 blocks), 4 epochs, AdamW lr 1e-3 / wd
0.01 / clip 1.0 / SmoothL1, 3 seeds, 600 train / 120 val sampled positions,
plus arms: `full`, `zeroed`, `randomized`, `baseline` (linear probe over
pooled channels), and `no_<group>` for all seven descriptor groups.

---

## B. Results

### King safety — descriptors NOT used (negative result)

| arm | val loss (mean ± std, n=3) | Δ vs full |
|-----|---------------------------|-----------|
| **full** | **0.03743 ± 0.01420** | — |
| randomized | 0.03749 ± 0.01441 | +0.00006 |
| zeroed | 0.03750 ± 0.01439 | +0.00007 |
| baseline (linear) | 0.16475 ± 0.04807 | +0.12731 |
| no_pawn_structure | 0.03622 ± 0.01358 | −0.00121 |
| no_defense | 0.03632 ± 0.01325 | −0.00111 |
| no_occupancy | 0.03652 ± 0.01360 | −0.00091 |
| no_king_safety | 0.03666 ± 0.01429 | −0.00077 |
| no_attack | 0.03677 ± 0.01341 | −0.00066 |
| no_control | 0.03696 ± 0.01368 | −0.00047 |
| no_alignment | 0.03751 ± 0.01443 | +0.00008 |

**Reading:** zeroed and randomized descriptors perform *identically* to the
full set, while a linear probe on those descriptors is 4.4× worse. The model
therefore predicts the target from **piece identity/counts alone** — the
king-safety target's variance is largely predictable from what material is on
the board, and its relational component is small. This is a genuinely
informative negative result: the target is not a valid relationship-sensitivity
instrument, and the model does not magically "look at" relationships it does
not need.

### Tactical vulnerability — descriptors ARE used (positive result)

| arm | val loss (mean ± std, n=3) | Δ vs full |
|-----|---------------------------|-----------|
| **full** | **0.14354 ± 0.01424** | — |
| no_pawn_structure | 0.13471 ± 0.00443 | −0.00883 |
| no_alignment | 0.14380 ± 0.01334 | +0.00026 |
| no_attack | 0.14371 ± 0.02118 | +0.00017 |
| no_defense | 0.14442 ± 0.01328 | +0.00089 |
| no_occupancy | 0.14698 ± 0.02842 | +0.00344 |
| no_king_safety | 0.14758 ± 0.03109 | +0.00404 |
| no_control | 0.14777 ± 0.00541 | +0.00423 |
| zeroed | 0.16102 ± 0.00550 | **+0.01748** |
| randomized | 0.16495 ± 0.00638 | **+0.02142** |
| baseline (linear) | 0.27389 ± 0.04232 | **+0.13035** |

**Reading:** the opposite of king safety. Removing all descriptors costs
+0.017, randomizing them costs +0.021, and a conventional linear baseline is
2× worse — so the target **does** depend on relationship information and SIM
extracts it. But no *individual* group (attack, defense) reproduces the
all-zero effect, because the remaining groups carry the same relational signal
redundantly. The correct ablation instrument here is "remove all" /
"randomize all", not "remove one group".

---

## C. Conclusions

1. **A target can be relationship-dependent or not, and the experiment
   distinguishes them.** That is exactly what the SIM-0.5 instrumentation
   was built to do, and it works: king_safety = piece-composition-only,
   tactical = genuinely relational.
2. **SIM does extract relationship information when the target requires it**
   (tactical: +0.017 loss when descriptors are removed; 2× better than a
   linear probe on the same descriptors).
3. **Single-group ablations are redundant instruments** when descriptor groups
   overlap in content. Use "zero all" / "randomize all" as the primary
   sensitivity probe, with single-group ablations as secondary.
4. **A hand-crafted target that is mostly a function of material will be
   solved from material.** Any SIM-0.5 target meant to test relationships must
   first be *checked* (as these two were) that zeroing the descriptors hurts.

---

## D. Limitations

- Only 2 of 5 target families have been ablated (king_safety, tactical).
  `coordination`, `attack`, `defense` generators exist and are unit-tested but
  have no ablation runs yet.
- Full training runs (phase 5) were deliberately **not** started: with the
  king-safety result showing a target that is not relationship-sensitive, the
  priority was to establish which targets *are* valid instruments first.
- Samples are random-play positions (pilot protocol, 600/120 per seed), not
  full-dataset runs.
- No Elo or playing-strength claims.

## E. Recommended next steps (priority order)

1. Run ablations for the remaining three targets (coordination, attack,
   defense) — each has an expected-dependency prediction already recorded.
2. Redesign `king_safety` so its variance is not predictable from material
   (e.g. weight by *which* pieces are adjacent rather than how many exist, or
   subtract the material-predictable component), then re-run.
3. For the targets that prove relationship-sensitive, run the full-dataset
   training phase (5).
4. Only then consider the inference API work in the integration design doc.

Raw captures: `experiments/results/sim05_ablations.csv`,
`sim05_king_safety.txt`, `sim05_tactical.txt`.