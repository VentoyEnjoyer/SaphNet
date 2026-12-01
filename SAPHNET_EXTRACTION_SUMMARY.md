# SaphNet — Extraction Summary

One-page brief for an engineer building a separate PyTorch training pipeline
around the existing architecture. Everything here is verified against the
source (`SAPHNET_ARCHITECTURE.md`, `SAPHNET_PARAMETERS.md`,
`SAPHNET_FORWARD_PASS.md`, `SAPHNET_SOURCE_MAP.md` carry the detail).

---

## 1. What it is

| property | value |
|----------|-------|
| Network | **SaphNet SIM** — a dual-stream (squares + pieces) relationship-conditioned gated message-passing network |
| Version in source | SIM-0.1.1 core (`SaphNet/training/saphnet_sim.py`), SIM-0.2 chess front end (`SaphNet/chess/`) |
| Framework | PyTorch `nn.Module`, no custom ops, CPU/CUDA parity verified |
| Trainable parameters (default) | **91,329** (`S=64, P=32, d=64, R=12, 2 blocks, shared/gate_sum/no-bias/post_ln`) |
| Trainable parameters (chess descriptors R=37) | **94,529** |
| Buffers | none (BatchNorm-free; all norms are LayerNorm) |
| Output | `float32 [B, 1]` unbounded scalar |

## 2. Input contract (what the trainer must supply)

```
square_indices : [B, 64]          int64     values 0..63
piece_indices  : [B, 32]          int64     0..11 STM-relative piece types, 12 = padding
piece_mask     : [B, 32]          bool      True = real piece
sq_sq_rel      : [B, 64, 64, R]   float32
sq_pc_rel      : [B, 64, 32, R]   float32
pc_sq_rel      : [B, 32, 64, R]   float32
pc_pc_rel      : [B, 32, 32, R]   float32
```

`R` must equal `SaphNetSIMConfig.relationship_dim` (else `ValueError`).
Two supported sources:
* **Synthetic/placeholder descriptors** — any float tensor of width `R`.
* **Chess-aware descriptors** — `build_inputs(boards)` from
  `SaphNet.chess`, `R = RELATIONSHIP_DIM = 37` channels (occupancy,
  attacks + attacker-type, defence counts, alignment/geometry, control,
  pawn structure for both colours, king safety).

Descriptors are **inputs, not internal representations**: the model never
regenerates or updates them. Permuting piece slots changes the output
*unless* `piece_indices`, `piece_mask` and all piece-indexed relationship
channels are permuted consistently.

## 3. Forward pass in one paragraph

Embed squares (64×d lookup table) and piece types (13×d lookup, then
multiply by the mask). For each of `num_sim_blocks`: encode the four raw
descriptor tensors with one shared `Linear(R→d)+LayerNorm`, transposing
`sq_pc_rel`/`pc_sq_rel` so every relationship is `(target, source)`; build
edge masks from `piece_mask`; for each of the four pathways (sq→pc, pc→pc,
pc→sq, sq→sq) compute `g_ij = sigmoid(w_gᵀ tanh(W_a x_i + W_b x_j + W_r r_ij))·mask`,
`m_ij = W_m([x_j ⊕ r_ij])·g_ij`, aggregate `M_i = Σ_j m_ij / sqrt(max(1, Σ_j g_ij))`,
sum the two pathways feeding each stream, and update each token with
`LayerNorm(x + sigmoid(W_g[x⊕M])·tanh(W_u[x⊕M]))`, re-zeroing invalid piece
slots. Finally: mean-pool the 64 square tokens, masked-mean-pool the piece
tokens, concatenate (`[B, 2d]`) and run
`Linear(2d→d) → ReLU → Dropout → Linear(d→d/2) → ReLU → Dropout → Linear(d/2→1)`.

## 4. Reproducing it faithfully — checklist

Config-driven knobs a faithful reproduction must support (defaults in
parentheses):

| knob | values | default |
|------|--------|---------|
| `param_mode` | shared / cross_split / independent | `shared` |
| `degree_mode` | gate_sum / mask_sum | `gate_sum` (**sums gate values**, not edge counts) |
| `use_bias` | bool | `False` (bias-free gate/message/update projections) |
| `residual` | post_ln / pre_ln | `post_ln` |
| `piece_self` | bool | `True` (diagonal retained in pc→pc) |

Pitfalls reverse-engineered from the code (each caught real bugs or
misprints during extraction):

1. `sq_pc_rel` and `pc_sq_rel` are **transposed after encoding** — every
   relationship must be `(target, source)`.
2. The mask is applied **after the sigmoid** on the gate, not inside the
   logits.
3. The degree divisor is the **gate sum** by default, so it is a learned
   quantity, not a topology count.
4. `piece_type_embedding` has `n_piece_types + 1` rows (12 + padding).
5. `SaphNetSIMConfig()` and a bare `SIMLayer(...)` **do not** agree — see
   the mismatch note below.
6. `evaluate()` (eval mode) disables dropout; nothing is frozen between
   training and inference — a single set of weights is used.

## 5. Verified facts worth relying on

* `SaphNetSIM(SaphNetSIMConfig()).count_parameters() == 91_329` (asserted in
  the test suite).
* `torch.autograd.gradcheck` passes in float64 for 4 config combinations.
* Eval-mode forward passes are bitwise deterministic; train-mode differs
  only through dropout.
* Masked piece slots contribute zero gradient to the padding embedding row
  and cannot influence the output.
* CPU and CUDA produce identical tensors for identical inputs.
* Per-block parameter cost is 38,016; head 10,369; embeddings 4,928
  (parameter count is independent of the piece-stream width).

## 6. Documented implementation↔documentation mismatches

| # | mismatch | impact on reimplementation |
|---|----------|----------------------------|
| 1 | `SIMLayer(...)` standalone kwargs default to `cross_split/mask_sum/use_bias=True`, while its own docstring and `SaphNetSIMConfig()` claim `shared/gate_sum/False` | **High**: a bare `SIMLayer` gives a different architecture (133,701 params) than the documented default. Always build through `SaphNetSIM(SaphNetSIMConfig())`. |
| 2 | `CHANNEL_COUNT = len(CH_NAMES)  # 32` — the trailing comment says 32 but the value is **37** | Cosmetic only: use `RELATIONSHIP_DIM`. |
| 3 | Stale docstrings: model header and `RelationshipEncoder` say chess-aware generation is "not part of this version / a later milestone" | Documentation only — the chess pipeline exists in `SaphNet/chess/`. |
| 4 | `import torch.nn.functional as F` unused | None. |
| 5 | `_validate_relationship_dims` imports the chess package from inside forward | Model only needs python-chess for that error message, not for inference. |
| 6 | `torch.eye(P)` allocated per forward when `piece_self=False` | Minor efficiency. |

## 7. What a PyTorch training pipeline needs to add

Nothing about the architecture — the module is already pure PyTorch and
differentiable. A pipeline must supply:

1. **A data loader** producing the 7 input tensors (use
   `SaphNet.chess.dataset.build_inputs` / `RelationshipCache` for chess, or
   its own descriptor generator).
2. **A loss**: for regression, plain MSE against a target scalar (the
   network output is unbounded and untrained-normalized — apply any tanh /
   centipawn mapping **outside** the model, as the experiments do).
3. **A task head** only if not scalar regression: the experiments widen
   `eval_head[-1]` to the class count (see `experiments/sim03_harness.py`,
   `sim_with_head`). No other architecture change is needed.
4. **Seed control**: `torch.manual_seed` before construction, since weights
   are initialised randomly (xavier / normal(0, 0.02)).
5. **Memory budgeting**: descriptors cost ≈1.36 MB/position on GPU; the
   square→square pathway costs `[B, 64, 64, d]` intermediates
   (33.6 MB fp32 per tensor at `B=32, d=64`), which dominates both memory
   and latency.

## 8. Extracted from

* `SaphNet/training/saphnet_sim.py` — read in full (467 lines).
* `SaphNet/training/__init__.py` — read in full.
* `SaphNet/chess/{descriptors,features,relationships,dataset,tasks}.py`,
  `SaphNet/chess/__init__.py`, `SaphNet/chess/README.md` — read in full.
* `Tests/test_saphnet_sim.py`, `Tests/test_chess_relationships.py`,
  `Tests/test_chess_tasks.py` — read in full (164 tests).
* Executed verification: parameter inventory for 8 configs, a hooked
  forward-pass shape trace, default-config `inspect.signature` check.

**Extraction status: complete for the architecture as implemented.** The
only things *not* re-verified here are the still-running SIM-0.3 experiment
outputs (Task A/B arms are complete and saved; the descriptor-ablation sweep
was interrupted by a server restart after 6 of 14 arms) — those are
experiment results, not architecture facts.