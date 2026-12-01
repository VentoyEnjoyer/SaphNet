# SaphNet versioning

Two axes are tracked **separately**, so a validation campaign can never be
mistaken for a new model generation:

* **generation** — architecture or trained evaluation network. Changing one
  of these is the only thing that bumps a generation number.
* **campaign** (`V1`, `V2`, `V3`, …) — validation work against a frozen
  architecture. Campaigns produce evidence, not artifacts.

## Current generation: SIM 1.0.0

**SIM 1.0.0 is the architecture internally labeled SIM-0.2** — nothing about
the model changed; the label changed because this is the first generation
that is validated, deployable, and documented:

| property | SIM 1.0.0 |
|---|---|
| architecture | dual-stream relational network, 64 square tokens + 32 piece slots, 4 relationship-conditioned gated-message-passing pathways |
| config | `hidden_dim=64`, `relationship_dim=37`, `num_sim_blocks=2`, `param_mode=shared`, `degree_mode=gate_sum`, `residual=post_ln` |
| parameters | 94,529 |
| evaluation network | `runs/sim02-baseline/best.pt` — Stockfish-labelled dataset, val loss 1.21130, MAE 155.7 cp (epoch 9) |
| native artifact | `SaphNet/export/sn-15db97f7336a.saphnet` (`.saphnet` format v1, `arch_version=1`) |
| validation | baselines beaten at equal parameters (SIM-0.3/0.4 campaigns); relational behaviour benchmarked and frozen (`sim05-benchmark-v1`) |
| descriptors | `chess-37-1.0` |

## Campaign map (validation work, frozen architecture)

| campaign | internal label | what it established |
|---|---|---|
| V1 | SIM-0.3 | full-dataset baselines: SIM 155.7 cp vs pooled MLP 219.0 cp, linear probe 237.8 cp |
| V2 | SIM-0.4 | parameter-matched full-edge MLP 240.8 cp; capacity-matched; depth study; multi-seed ablation instrumentation |
| V3 | SIM-0.5 / 0.5.1 | relationship-target suite: tactical = validated relational benchmark; attack/defense = negative controls; king-safety/coordination = composition shortcuts; six-check admission policy |

## Generation rules

* `1.x.y` — same architecture, retrained or extended artifacts (e.g. a
  retrained evaluation network). The `.saphnet` `arch_version` stays `1`
  while the format's architecture contract holds.
* `2.0.0` — an architecture change (pathway structure, descriptor
  generation, degree/residual semantics) — requires experimental evidence
  from the frozen suite before it is proposed, per the standing protocol.
* `.saphnet` `format_version` is independent of the generation: a file
  records the generation it was exported from via its architecture
  metadata, and readers accept only the format version they implement.
* Network files stay content-addressed (`sn-<sha256[:12]>.saphnet`), so
  every generation coexists without name collisions.

## Release tags

* `sim05-benchmark-v1` — frozen validation benchmark (target suite + six-check
  admission policy).
* `sim-1.0.0` — first deployable generation: the checkpoint, its
  `.saphnet` export, and the format specification.