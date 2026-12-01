# SaphNet Architecture Specification (complete extraction)

**Status of this document:** extracted from source by inspection, not from
design intent. Every shape, count and equation below was read from the code
and verified by executing the model. Anything not verifiable from source is
explicitly marked **[UNVERIFIED]**.

---

## 1. Architecture overview

### 1.1 Identity

| item | value |
|------|-------|
| Network name | **SaphNet** (Sapphire Network) |
| Core mechanism | **SIM** — Sapphire Interaction Mechanism |
| Version in `SaphNet/training/saphnet_sim.py` docstring | **SIM-0.1.1** (the same module header also notes it "reproduces SIM-0.1 behavior exactly" for defaults) |
| Chess-front-end version | SIM-0.2 (`SaphNet/chess/`) |
| Experiment version | SIM-0.3 (`experiments/`) |
| Framework | PyTorch 2.15.0+cu134 (`nn.Module` only; no custom C++/CUDA extensions) |
| Default trainable parameter count | **91,329** (default config; see `SAPHNET_PARAMETERS.md`) |

### 1.2 Design in one paragraph

SaphNet is a **dual-stream message-passing network**. Two parallel token
streams are maintained: 64 *square* tokens (every board square, including
empty squares) and up to 32 *piece* tokens (masked to the number of pieces
on the board). Each SIM block takes the two streams plus four precomputed
**relationship tensors** (square→square, square→piece, piece→square,
piece→piece) and performs four relationship-conditioned **gated
message-passing** pathways. Both streams are then updated by a gated residual
update, synchronously. After the SIM blocks, the square stream is average-
pooled and the piece stream is masked-mean-pooled; the concatenation feeds a
small MLP head that emits a single unbounded scalar.

### 1.3 Component list and purpose

| component | class | purpose |
|-----------|-------|---------|
| `SaphNetSIMConfig` | dataclass | architecture configuration + validation |
| `square_embedding` | `nn.Embedding` | learned per-square identity representation |
| `piece_type_embedding` | `nn.Embedding` | learned per-piece-type representation (12 STM-relative types + 1 padding row) |
| `sim_blocks` | `nn.ModuleList[SIMLayer]` | `num_sim_blocks` stacked interaction blocks |
| `eval_head` | `nn.Sequential` | pooled representation → scalar |
| `RelationshipEncoder` | `nn.Module` (inside each `SIMLayer`) | linear projection + LayerNorm of raw relationship descriptors |
| `_PathwayParams` | `nn.Module` (inside each `SIMLayer`) | gate + message weights for one pathway group |
| `W_g`, `W_u` | `nn.Linear` (inside each `SIMLayer`) | update gate and update candidate |
| `norm` | `nn.LayerNorm` (inside each `SIMLayer`) | residual normalization |
| `create_model` | function | factory that selects CUDA when available |

### 1.4 Information flow

```
square_indices[B,64] ──Embedding──► squares[S] ─────────────┐
piece_indices[B,32] ──Embedding──► pieces[P] × piece_mask ──┤
                                                             ▼
sq_sq_rel[B,64,64,R] ─┐                                    ┌──────────────┐
sq_pc_rel[B,64,32,R] ─┤├─RelationshipEncoder (Linear+LN)──►│  SIMLayer ×N │
pc_sq_rel[B,32,64,R] ─┤   (transposed to [B,N_i,N_j,d])     │  4 pathways  │
pc_pc_rel[B,32,32,R] ─┘                                    └──────────────┘
                                                             │
                              squares' ──mean(dim=1)─────────┤
                              pieces' ──masked-mean(dim=1)───┤
                                                             ▼
                                          cat([sq_pooled, pc_pooled])[B,2d]
                                                             ▼
                                          eval_head (MLP) → [B,1] scalar
```

### 1.5 Learned vs deterministic

| component | learned? | notes |
|-----------|----------|-------|
| `square_embedding`, `piece_type_embedding` | **yes** | `nn.init.normal_(0, 0.02)` |
| `RelationshipEncoder.projection` (weight + bias) | **yes** | xavier + zeros |
| `RelationshipEncoder.norm` (weight + bias) | **yes** | ones + zeros (PyTorch default, re-applied) |
| `_PathwayParams.{W_a,W_b,W_r,w_g,W_m}` | **yes** | xavier; **no biases** by default (`use_bias=False`) |
| `SIMLayer.W_g`, `W_u` | **yes** | xavier; **no biases** by default |
| `SIMLayer.norm` | **yes** (affine) | ones + zeros |
| `eval_head` Linears | **yes** | xavier + zeros |
| mask construction (`mask_sq_sq`, …) | no | deterministic function of `piece_mask` |
| degree normalization | no | `max(1, degree)` and `sqrt` |
| transposes of relationship tensors | no | deterministic |
| pooling (mean / masked-mean) | no | deterministic |
| descriptor generation (`SaphNet/chess/`) | no | deterministic from the board |
| `nn.Dropout` (SIMLayer, eval_head) | no | random mask only, active in `train()` mode |

---

## 2. Full configuration surface

`SaphNetSIMConfig` (dataclass, all fields with defaults):

| field | default | validated | meaning |
|-------|---------|-----------|---------|
| `num_square_tokens` | 64 | `> 0` | square-stream width (board squares) |
| `num_piece_tokens` | 32 | `> 0` | piece-stream width (max pieces) |
| `n_piece_types` | 12 | `> 0` | piece-type vocabulary **excluding** the padding row; embedding has `n_piece_types + 1` rows |
| `hidden_dim` | 64 | `> 0` | token width `d` |
| `relationship_dim` | 12 | `> 0` | width `R` of the relationship descriptors (**37** for chess-aware descriptors) |
| `num_sim_blocks` | 2 | `> 0` | number of stacked `SIMLayer`s |
| `dropout` | 0.1 | `0 <= p < 1` | dropout in blocks and head |
| `param_mode` | `"shared"` | in `("shared","cross_split","independent")` | how the four pathways share weights |
| `degree_mode` | `"gate_sum"` | in `("mask_sum","gate_sum")` | normalization basis |
| `use_bias` | `False` | — | biases on gate/message/update projections |
| `residual` | `"post_ln"` | in `("post_ln","pre_ln")` | residual normalization placement |
| `piece_self` | `True` | — | include piece→piece self-loops (diagonal) |

Class-level constants used only for validation: `_PATHWAY_MODES`,
`_DEGREE_MODES`, `_RESIDUAL_MODES` (tuples; **not** dataclass fields).

### 2.1 Parameter-sharing modes (`param_mode`)

| mode | `_PathwayParams` instances | group map `[sq→pc, pc→sq, pc→pc, sq→sq]` |
|------|---------------------------|------------------------------------------|
| `shared` | 1 | `[0, 0, 0, 0]` |
| `cross_split` | 2 | `[0, 0, 1, 1]` (cross-stream vs intra-stream) |
| `independent` | 4 | `[0, 1, 2, 3]` |

### 2.2 Degree normalization modes (`degree_mode`)

| mode | formula (per target token `i`) |
|------|--------------------------------|
| `gate_sum` (default) | `degree(i) = clamp(sum_j g_ij, min=1)` — sums **gate values** |
| `mask_sum` | `degree(i) = clamp(sum_j mask_ij, min=1)` — counts **valid edges** |

### 2.3 Residual modes (`residual`)

| mode | formula |
|------|---------|
| `post_ln` (default) | `x' = LayerNorm(x + delta)` |
| `pre_ln` | `x' = x + LayerNorm(delta)` |

---

## 3. Layer-by-layer inventory (default config: d=64, R=12, 2 blocks)

Every module instantiated for `SaphNetSIM(SaphNetSIMConfig())`, in
construction order. Full parameter table with element counts is in
`SAPHNET_PARAMETERS.md`.

| # | path | class | in shape | out shape | params | act | norm | bias | residual | init |
|---|------|-------|----------|-----------|--------|-----|------|------|----------|------|
| 1 | `square_embedding` | `nn.Embedding` | `[B,64]` int64 | `[B,64,64]` | 64×64 | none | none | none | no | `normal_(0, 0.02)` |
| 2 | `piece_type_embedding` | `nn.Embedding` | `[B,32]` int64 | `[B,32,64]` | 13×64 | none | none | none | no | `normal_(0, 0.02)` |
| 3 | `sim_blocks.{b}.rel_encoder.projection` | `nn.Linear` | `[…,R]` | `[…,d]` | 64×12 (+12×1 bias) | none | none | **yes** (`nn.Linear` default) | no | xavier_uniform; bias zeros |
| 4 | `sim_blocks.{b}.rel_encoder.norm` | `nn.LayerNorm` | `[…,d]` | `[…,d]` | 2×64 | none | LayerNorm(d) | yes (affine) | no | ones / zeros |
| 5 | `sim_blocks.{b}.pathway_params.0.W_a` | `nn.Linear` | `[B,N_i,d]` | `[B,N_i,d]` | 64×64 | none (tanh applied outside) | none | **no** (default) | no | xavier_uniform |
| 6 | `…pathway_params.0.W_b` | `nn.Linear` | `[B,N_j,d]` | `[B,N_j,d]` | 64×64 | — | none | no | no | xavier_uniform |
| 7 | `…pathway_params.0.W_r` | `nn.Linear` | `[B,N_i,N_j,d]` | same | 64×64 | — | none | no | no | xavier_uniform |
| 8 | `…pathway_params.0.w_g` | `nn.Linear` | `[B,N_i,N_j,d]` | `[B,N_i,N_j,1]` | 1×64 | — | none | no | no | xavier_uniform |
| 9 | `…pathway_params.0.W_m` | `nn.Linear` | `[B,N_i,N_j,2d]` | `[B,N_i,N_j,d]` | 64×128 | — | none | no | no | xavier_uniform |
| 10 | `sim_blocks.{b}.W_g` | `nn.Linear` | `[B,N,2d]` | `[B,N,d]` | 64×128 | — | none | no | no | xavier_uniform |
| 11 | `sim_blocks.{b}.W_u` | `nn.Linear` | `[B,N,2d]` | `[B,N,d]` | 64×128 | — | none | no | no | xavier_uniform |
| 12 | `sim_blocks.{b}.norm` | `nn.LayerNorm` | `[B,N,d]` | `[B,N,d]` | 2×64 | none | LayerNorm(d) | yes (affine) | **yes** (post_ln) | ones / zeros |
| 13 | `sim_blocks.{b}.dropout` | `nn.Dropout` (=`nn.Identity` when p=0) | `[B,N,d]` | `[B,N,d]` | 0 | — | — | — | — | — |
| 14 | `eval_head.0` | `nn.Linear` | `[B,2d]` | `[B,d]` | 64×128 (+128 bias) | — | none | **yes** | no | xavier; bias zeros |
| 15 | `eval_head.1` | `nn.ReLU` | `[B,d]` | `[B,d]` | 0 | ReLU | — | — | — | — |
| 16 | `eval_head.2` | `nn.Dropout` | `[B,d]` | `[B,d]` | 0 | — | — | — | — | — |
| 17 | `eval_head.3` | `nn.Linear` | `[B,d]` | `[B,d/2]` | 32×64 (+64 bias) | — | none | **yes** | no | xavier; bias zeros |
| 18 | `eval_head.4` | `nn.ReLU` | `[B,d/2]` | `[B,d/2]` | 0 | ReLU | — | — | — | — |
| 19 | `eval_head.5` | `nn.Dropout` | `[B,d/2]` | `[B,d/2]` | 0 | — | — | — | — | — |
| 20 | `eval_head.6` | `nn.Linear` | `[B,d/2]` | `[B,1]` | 1×32 (+1 bias) | — | none | **yes** | no | xavier; bias zeros |

`{b}` = 0…`num_sim_blocks-1` (two blocks by default); rows 3–13 are
instantiated per block. Rows 5–9 exist once per **pathway group** (once for
`shared`, twice for `cross_split`, four times for `independent`).

Non-module operations used in `forward` (no parameters): `torch.tanh`,
`torch.sigmoid`, `torch.cat`, `.transpose`, `unsqueeze`/`expand`,
`.sum(dim=…)`, `.clamp(min=1.0)`, `torch.sqrt` (via `.sqrt()`),
elementwise multiply by float-cast masks, `.mean(dim=1)`.

---

## 4. Per-component shape table (default config)

Let `B` = batch size, `S` = 64 squares, `P` = 32 piece slots, `d` = 64,
`R` = relationship width (12 synthetic / 37 chess).

| tensor | shape | dtype |
|--------|-------|-------|
| `square_indices` (input) | `[B, S]` | int64 |
| `piece_indices` (input) | `[B, P]` | int64 |
| `piece_mask` (input) | `[B, P]` | **bool** |
| `sq_sq_rel` (input) | `[B, S, S, R]` | float32 |
| `sq_pc_rel` (input) | `[B, S, P, R]` | float32 |
| `pc_sq_rel` (input) | `[B, P, S, R]` | float32 |
| `pc_pc_rel` (input) | `[B, P, P, R]` | float32 |
| `squares` (after embedding) | `[B, S, d]` | float32 |
| `pieces` (after embedding × mask) | `[B, P, d]` | float32 |
| `rel_sq_sq` | `[B, S, S, d]` | float32 |
| `rel_sq_pc` (after transpose) | `[B, P, S, d]` | float32 |
| `rel_pc_sq` (after transpose) | `[B, S, P, d]` | float32 |
| `rel_pc_pc` | `[B, P, P, d]` | float32 |
| `mask_sq_sq` | `[B, S, S]` | bool |
| `mask_sq_pc` (target=piece) | `[B, P, S]` | bool |
| `mask_pc_sq` (target=square) | `[B, S, P]` | bool |
| `mask_pc_pc` | `[B, P, P]` | bool |
| `gate` (any pathway) | `[B, N_i, N_j]` | float32 |
| `messages` | `[B, N_i, N_j, d]` | float32 |
| `M_pieces`, `M_squares` | `[B, P, d]` / `[B, S, d]` | float32 |
| `squares_new`, `pieces_new` | `[B, S, d]` / `[B, P, d]` | float32 |
| `sq_pooled` | `[B, d]` | float32 |
| `pc_pooled` | `[B, d]` | float32 |
| `combined` | `[B, 2d]` | float32 |
| **output** | **`[B, 1]`** | float32 |

---

## 5. The four interaction pathways (exact call order)

Inside `SIMLayer.forward`, for each block:

```python
rel_sq_sq = rel_encoder(sq_sq_rel)                       # [B,S,S,d]
rel_sq_pc = rel_encoder(sq_pc_rel).transpose(1, 2)       # [B,P,S,d]
rel_pc_sq = rel_encoder(pc_sq_rel).transpose(1, 2)       # [B,S,P,d]
rel_pc_pc = rel_encoder(pc_pc_rel)                       # [B,P,P,d]

mask_sq_sq = ones(B, S, S)                               # all squares valid
mask_sq_pc = piece_mask.unsqueeze(1).expand(B,S,P).transpose(1,2)  # [B,P,S]
mask_pc_sq = piece_mask.unsqueeze(2).expand(B,P,S).transpose(1,2)  # [B,S,P]
mask_pc_pc = piece_mask.unsqueeze(2) & piece_mask.unsqueeze(1)
# if not piece_self: mask_pc_pc &= ~eye(P)

g_sp = pathway_params[group[0]]   # sq -> pc
g_ps = pathway_params[group[1]]   # pc -> sq
g_pp = pathway_params[group[2]]   # pc -> pc
g_ss = pathway_params[group[3]]   # sq -> sq

M_pieces  = aggregate(g_sp, pieces,  squares, rel_sq_pc, mask_sq_pc)
          + aggregate(g_pp, pieces,  pieces,  rel_pc_pc, mask_pc_pc)
M_squares = aggregate(g_ps, squares, pieces,  rel_pc_sq, mask_pc_sq)
          + aggregate(g_ss, squares, squares, rel_sq_sq, mask_sq_sq)

pieces_new  = update(pieces,  M_pieces)
squares_new = update(squares, M_squares)
pieces_new  = pieces_new * piece_mask.unsqueeze(-1)      # invalid slots stay zero
```

Both streams read the **pre-block** tensors (`squares`, `pieces`) — the
updates are synchronous and independent of the Python evaluation order.

Note on mask semantics (verified by tracing): `mask_sq_pc` is
`[B, P, S]` — dim 1 indexes *pieces* (targets), dim 2 *squares* (sources).
It is built by expanding `piece_mask` along the square axis and transposing.
`mask_pc_sq` is `[B, S, P]`. Both correctly exclude invalid piece tokens;
the padding-target rows/columns are additionally zeroed at the end of each
block by the `pieces_new * piece_mask` multiplication.

---

## 6. Known implementation/documentation mismatches

Recorded here for the reimplementation, **without** changing the source
(extraction task constraints):

1. **`SIMLayer` standalone defaults contradict its own docstring and
   `SaphNetSIMConfig`.**
   `SIMLayer(hidden_dim, relationship_dim, dropout)` defaults to
   `param_mode="cross_split", degree_mode="mask_sum", use_bias=True`
   (verified by `inspect.signature`), while its docstring claims "retains
   the previous defaults (shared params, gate_sum degree, no biases, post_ln
   residual, piece self-loops enabled)" and `SaphNetSIMConfig()` defaults to
   `shared / gate_sum / use_bias=False`.
   *Consequence:* constructing a bare `SIMLayer(...)` and passing it to
   `SaphNetSIM` yields a **different architecture** (133,701 vs 91,329
   parameters at d=64, R=12, 2 blocks) than `SaphNetSIM()`'s default.
   Reproductions must always take the config from `SaphNetSIMConfig`.
2. **Stale module docstrings:** `saphnet_sim.py` header says "Chess-aware
   relationship generation is NOT part of this version", and
   `RelationshipEncoder` says it is "a later milestone" — both predate
   SIM-0.2, which does ship chess descriptors in `SaphNet/chess/`.
3. **Unused import:** `import torch.nn.functional as F` in
   `saphnet_sim.py` is never used.
4. **`torch.eye(P)` is allocated on every forward** when
   `piece_self=False` (minor inefficiency, not an error).
5. **`_validate_relationship_dims` imports the chess package lazily**
   (`from SaphNet.chess.descriptors import RELATIONSHIP_DIM`) purely to
   build a helpful error message; this creates a runtime dependency on the
   chess package from the model's forward path.
6. **`nn.Dropout` in `eval_head` is always constructed**, even with
   `dropout=0.0` (no-op module), whereas `SIMLayer` substitutes
   `nn.Identity` when `dropout == 0` — a harmless asymmetry.

Everything else inspected matched its documentation: tensor shapes,
transposes, mask layouts, pooling, head layout, initialization, and the
91,329-parameter default count are exactly as implemented.

---

## 7. Reproducion checklist (for a separate PyTorch pipeline)

To rebuild faithfully, all of the following must be reproduced exactly:

- [ ] the two embedding tables (64×d and 13×d) with `normal_(0, 0.02)` init;
- [ ] the four relationship transposes (including the **asymmetric**
      transposes of `sq_pc_rel` / `pc_sq_rel`);
- [ ] gate formula `sigmoid(w_g^T tanh(W_a x_i + W_b x_j + W_r r_ij)) * mask`
      (note the **multiplicative** mask applied after the sigmoid);
- [ ] message formula `W_m([x_j ‖ r_ij]) * g_ij` with `expand_as`;
- [ ] degree normalization `sqrt(max(1, degree))` where `degree` is the
      **gate sum** by default (not the edge count);
- [ ] update `LayerNorm(x + sigmoid(W_g[x‖M]) * tanh(W_u[x‖M]))` (post-LN);
- [ ] the piece-stream re-mask after every block;
- [ ] mean-over-squares and masked-mean-over-pieces pooling with
      `clamp(min=1.0)` on the denominator;
- [ ] head `Linear(2d→d) → ReLU → Dropout → Linear(d→d/2) → ReLU → Dropout → Linear(d/2→1)`;
- [ ] `SaphNetSIMConfig` option semantics (`param_mode` group map, etc.);
- [ ] initialization order (`_init_weights()` runs after all modules exist).