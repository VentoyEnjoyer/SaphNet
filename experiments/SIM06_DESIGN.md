# SIM-0.6 — Real-Position Application Validation

Status: DESIGN (per the SIM-0.5.1 verdict; not yet run).
Benchmark frozen at tag `sim05-benchmark-v1`.

## Primary hypothesis

SIM's relationship-conditioned message passing provides measurable predictive
value on real chess positions beyond composition-only, linear, and
conventional pooled nonlinear baselines.

Success condition: SIM demonstrates a reproducible advantage on a
leakage-controlled Stockfish evaluation dataset, with evidence that its
advantage depends on correct position-specific relational information.
Failure condition: SIM loses to simpler models, or its apparent advantage
disappears under controlled evaluation. Either outcome is informative.

Hard constraint from the verdict: do **not** change architecture and target
simultaneously. SIM, the target (Stockfish evaluation) and the input
representation stay exactly as SIM-0.3/0.4; only the *evaluation protocol*
change.

## The four tracks (identical positions, targets, splits, metrics)

| track | model | purpose |
|---|---|---|
| A | material-only (piece-count histogram, linear + MLP) | composition baseline |
| B | descriptor linear probe (pooled 7,104 channels) | linear reconstructibility |
| C | pooled descriptor MLP (conventional nonlinear) | conventional nonlinear processing |
| D | SIM (unmodified, 55,153 params at hidden_dim 48 / 2 blocks) | relational message passing |

Track C and B exist from SIM-0.3 (`experiments/exp_descriptor_baselines.py`);
track A is new for real positions; track D is the pipeline's own model. All
four are trained with the same optimizer, schedule, batch size and seed.

## Splits

- **Primary evaluation split: the component-aware (game-fragment) split**
  (`--group-split`), measured at 0 one-ply leakage with an unchanged target
  distribution. Headline numbers come from this split.
- Historical row-wise split (seed 1234, val_fraction 0.1) re-run for
  continuity with SM-0.3/0.4 and reported separately; never mixed into the
  same headline comparison.

## Critical measurements (per track, per seed)

1. validation MAE in centipawns (the SM-0.3 metric) and validation loss;
2. per-position paired prediction errors (paired by position across tracks);
3. performance by material inventory (seen/unseen inventories in train);
4. training and inference cost (wall-clock per epoch, forward/backward ms,
   peak memory — the harness already records these);
5. multiple seeds (≥3; the campaign's paired-difference reporting applies).

Report overall performance and component-split performance side by side.

## Correspondence-dependence experiment (the SIM-0.5.1 instruments on chess
## evaluation)

Train SIM on the real target, then evaluate under: normal descriptors /
all-zeroed descriptors / descriptor tensors permuted between validation
positions (targets stay attached) / descriptors randomized during training.
Caveat carried from the verdict: zeroing/permuting creates distribution
shift, so these are diagnostics, not standalone proof. If normal SIM beats the
baselines AND permutation consistently damages its performance, that is
considerably stronger evidence.

## Explicitly out of scope

- no new synthetic target families;
- no architectural redesign;
- no tactical-only modifications;
- no hyperparameter tuning on the final validation set;
- no playing-strength claims from prediction MAE alone — engine-level match
  testing is a separate, later question.

## Expected cost

Real-dataset runs are ~25–60 s per epoch-arm at the ablation scale, but the
full 45,440-position dataset is ~75× larger: budget hours per seed per track
on the T600 (4 GB). Plan: 3 seeds for tracks A/B first (cheap), then D and C.