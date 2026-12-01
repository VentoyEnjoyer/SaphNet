# SIM-0.5 target audit — generator-to-descriptor reconstruction

Purpose (from external review): prevent future targets whose answers are
already embedded in the input representation. For each family we document:

| property | question |
|---|---|
| generator inputs | what information produces the target? |
| descriptor overlap | which channels encode that information? |
| composition dependence | can piece inventory reconstruct it? (within-inventory R²) |
| linear reconstructibility | can pooled descriptor channels reconstruct it? (ridge holdout R²) |
| SIM dependence | does relational correspondence matter? (campaign interventions) |

Channel map (`SaphNet/chess/descriptors.py`): 0–1 occupancy;
2–6 attacks (pairwise + attack-type); 7 defended; 8–14 geometry
(same rank/file/diag/adjacent/knight rel/chebyshev); 15–18 attacker and
defender *counts* per square; 19–23 STM pawn structure; 24–29 king-zone and
castling flags; 30 centrality; 31 contested; 32–36 opponent pawn structure.

## Measured summary

| family | within-inventory R² | ridge R² (@1/@10/@100) | verdict |
|---|---|---|---|
| king_safety (raw) | 0.795 | −0.45 / −0.11 / 0.02 | composition shortcut |
| coordination | 0.849 | −0.29 / 0.01 / 0.09 | composition shortcut |
| tactical | 0.850 | −0.34 / 0.01 / 0.21 | **validated relational instrument** |
| attack | 0.892 | 0.17 / 0.29 / 0.17 | descriptor-reconstructible in part |
| defense | 0.957 | 0.81 / 0.83 / 0.79 | clearest circularity case |

R² sources: `experiments/results/sim05_target_linearity.txt` (ridge over the
7,104-dim pooled channels, holdout, three penalties) and the campaign's
composition baselines.

## Family-by-family analysis

### king_safety (raw) — composition shortcut
Generator: Σ over king-zone squares of attacker *piece values* (discounted
when the attacker is undefended), weighted by friendly cover of the square.
Descriptor overlap: attacks (2–6), defense (7, 15–18), king-zone flags
(24–27), occupancy (0–1, 30) — everything the generator reads is a channel.
Composition dependence: exact piece inventory explains 80–98% of the raw
target's variance (campaign diagnostic 0.92–0.98 across seeds). Linear
reconstructibility: ≈ 0. SIM dependence: eval_zeroed +5.9%, eval_permuted
+1.4% — none. **Verdict: the target is a material lookup.** MCKE
residualization was attempted, partially failed (see SIM05_FIXES_REPORT.md),
and is retained as a documented negative result.

### coordination — composition shortcut
Generator: 0.1·(support(mover)/|mover|) − 0.05·(support(opp)/|opp|), where
support = Σ piece value × defender count. Descriptor overlap: channel 17
(n_defenders_tgt) plus piece identity/occupancy. Linear reconstructibility
≈ 0 — but the *trained linear composition model beats SIM by 21%*, so the
shortcut is at the material level, not the descriptor level. **Verdict:
composition shortcut; kept as a negative control** (demonstrates the
instruments do not auto-declare success).

### tactical (SEE-lite) — validated relational instrument
Generator: Σ over the mover's pieces of max(0, see_exposure), where
see_exposure runs the cheapest-first capture ladder
(`SaphNet/chess/tasks.see_net_for_attacker`): attacker and defender piece
values are each **sorted**, then alternated cheapest-first, and the net
exchange is accumulated.

Descriptor overlap analysis — the decisive part:
- channels 15–17 give *counts* of attackers/defenders per square, not their
  **piece values** and not their order;
- the ladder is a sequential computation over the ordered value multisets
  (sort → alternate → accumulate), with a sign-rectification (max(0, ·)) on
  top;
- therefore the target is **not precomputed in the input representation**:
  the model must (1) identify *which* pieces attack and defend each own
  piece (pairwise attack channels 2–6 composed with piece identity),
  (2) weight them by value, (3) order the two multisets and alternate, and
  (4) rectify. That is a computation the input makes *possible* but does not
  already contain — the exact test the review asked for ("is the model
  learning a computation that the input makes possible, rather than copying a
  precomputed target?").

Measured confirmation:
- linear reconstructibility ≈ 0 (R² −0.34/0.01/0.21 — no penalty level makes
  the pooled channels reconstruct it);
- composition-only baselines are 8–12% worse than SIM;
- zeroed training +12.3% (consistent across seeds), randomized +15.1%,
  eval_zeroed +128.2%, whole-position eval_permuted +25.6% (all consistent
  in the paired analysis);
- advantage holds on seen *and* unseen inventories.
**Verdict: benchmark #1.** No channel-leakage shortcut detected: the only
quantity shared with the descriptors is the attacker/defender *relation*,
not the exchange computation derived from it.

### attack — descriptor-reconstructible in part
Generator: 0.1·[Σ_p value(p)·(1 + |{other friendly pieces whose attack sets
intersect p's}|)] − same for the opponent. Descriptor overlap: this is a
piece-value-weighted sum over *pairwise attack relations* — exactly what
channels 2–6 (pairwise attack + attack type) and 15–17 (counts) encode.
Reconstructibility: R² 0.17–0.29 (broad-but-weak: many channels each carry a
little). The trained descriptor linear probe beat SIM consistently in the
campaign (paired Δ̄ −0.283). **Verdict: partially reconstructible; kept as a
negative control, no redesign** (per the review's decision).

### defense — clearest circularity case
Generator: 0.1·[Σ over own pieces of (piece value if not loose) + defender
count, plus defended king-zone squares]. Descriptor overlap: channel 17
(defender counts) + piece values + occupancy — the target is *literally* a
weighted sum of channel values, so a linear readout reconstructs it.
Reconstructibility: R² 0.81/0.83/0.79 at every penalty (narrow-but-strong).
Composition dependence: 0.957. **Verdict: circularity confirmed — the
relationships are already explicitly encoded in the descriptors and can be
aggregated without SIM's message passing.** Useful as the strongest negative
control of the suite.

## Standing rule for future targets

Before a new target family enters the suite it must pass all five checks:
(1) its generator must not read only quantities the descriptors already
encode as per-square aggregates; (2) within-inventory R² must be < 0.9;
(3) ridge R² over pooled channels must be < 0.3 at every penalty;
(4) SIM must beat both composition baselines by a consistent paired margin;
(5) whole-position permutation must cause a consistent paired degradation.
Tactical is currently the only family passing all five.