# SIM-0.5 — Relationship Generation & Chess Integration Preparation

## Motivation

SIM-0.4 established that SIM-0.2 beats conventional baselines at equal
parameter budget on the Stockfish evaluation target. But the multi-seed
ablation verification showed that our two proxy tasks (hanging-piece
classification, pawn-structure regression) are **weak instruments** for
measuring descriptor importance:

- Task A: only `defense` showed a defensible effect (+0.017 CE); the
  reference model's own seed spread (±0.0077) exceeds every other
  between-arm difference, and occupancy/alignment/control removals were
  *neutral*.
- Task B (partial): only `pawn_structure` mattered; every other removal
  *improved* the model.

That is not evidence that the descriptors are useless — it is evidence that
**the targets do not depend on them**. SIM-0.5 fixes the experiment, not the
architecture.

## Design principles

1. **Do not redesign SIM-0.2.** Every experiment in SIM-0.5 trains the
   unmodified architecture (`SaphNetSIM`, 94,529 params, shared/gate_sum/
   no-bias/post_ln/self-loops).
2. **Targets must be chess-derived and deterministic.** Every label must be
   reproducible from a FEN by python-chess alone; no engine search, no
   Stockfish values, no learned surrogates, no randomness.
3. **Targets must actually require the descriptor group they should require.**
   Each family has an explicit *expected descriptor dependency* recorded in
   its module docstring, so the ablation has a falsifiable prediction.
4. **Attacked ≠ lost.** Tactical labels must be produced by an exchange
   procedure (SEE-lite ladder already in `SaphNet/chess/tasks.py`), never by
   "is attacked".
5. **Perspective is explicit.** Each target declares White-relative or
   side-to-move-relative; labels are stored in the units declared in its
   module. Default: side-to-move-relative for tactical tasks (the mover's
   own exposure), White-relative for structural tasks.
6. **Multi-seed only.** No architectural conclusion may come from a single
   seed (SIM-0.4 lesson).

## Target families

All targets are per-position *scalar regression* targets unless stated, so
they can be consumed by the existing SIM training loop unchanged, and so
ablations are measured with the same MAE/RMSE protocol used in SIM-0.3/0.4.

| family | target | unit | perspective | expected descriptor dependencies |
|--------|--------|------|-------------|----------------------------------|
| A — King safety | weighted king-attack pressure (stalemate-safe) | queen-equivalents | side-to-move | attack, defense, king_safety, occupancy |
| B — Tactical vulnerability | SEE-lite exposure of the mover's pieces | queen-equivalents | side-to-move | attack, defense |
| C — Piece coordination | supported-piece value on both sides | queen-equivalents | side-to-move | defense, pawn_structure, alignment |
| D — Attack relationships | redundancy-weighted attacking force vs enemy pieces | queen-equivalents | side-to-move | attack, control |
| E — Defensive relationships | defensive redundancy over own pieces + defended squares | queen-equivalents | side-to-move | defense, control |

### Why these are *not* mere counting tasks

Each formula multiplies by piece values, weights attackers by whether they
are *themselves* defended (so "attacked by a defended piece" ≠ "attacked by a
hanging piece"), and normalizes by a divisor that depends on the position
(piece count or king zone size). Counting adjacent pieces is exactly what
the specification forbids, and what makes the target sensitive to
attack/defense channels rather than to occupancy alone.

## Evaluation protocol

- Split: seed 1234, 80/20 train/val, no FEN overlap (deduplicated by the
  first four FEN fields), same as the pipeline.
- Architecture: unmodified SIM-0.2 (94,529 params).
- Optimiser: AdamW lr 3e-4, weight decay 0.01, grad clip 1.0, SmoothL1
  (unchanged from SIM-0.3/0.4 so numbers stay comparable).
- Budget: 4 epochs for the pilot, then a documented budget for the full
  runs; early stopping on validation with patience.
- Seeds: 3 minimum for every primary comparison.
- Arms: full / zeroed / randomized / ablate-one-group / ablate-expected-
  groups / a conventional baseline (linear probe over the pooled channels).

## Deliverables and order

1. Close SIM-0.4 (background jobs finish; append results).
2. `experiments/relationship_targets/` — one module per family, each with
   `generate(board) -> float` and unit tests against hand-verified
   positions.
3. Target integrity validation report (all tests green before any training).
4. `experiments/exp_relationship_ablations.py` — the ablation runner.
5. Multi-seed runs → `experiments/results/SIM05_REPORT.md`.
6. `experiments/SIM05_INTEGRATION_DESIGN.md` — inference/integration
   requirements only (no UCI/BCI implementation).