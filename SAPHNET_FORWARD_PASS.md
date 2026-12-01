# SaphNet — Complete Forward-Pass Walkthrough

Mathematical and tensor-shape trace of `SaphNetSIM.forward` with
`SaphNetSIMConfig()` defaults (S=64, P=32, d=64, R=12, 2 SIM blocks,
`param_mode="shared"`, `degree_mode="gate_sum"`, `use_bias=False`,
`residual="post_ln"`, `piece_self=True`). Shapes verified by instrumenting a
real forward pass on CPU; the chess-descriptor variant (R=37) differs only in
the last dimension of the relationship tensors and therefore in
`rel_encoder.projection`'s input width.

Notation: `B` batch, `S=64`, `P=32`, `d=64`, `R` relationship width,
`g_ij` gate, `m_ij` message, `M_i` aggregated message for target token `i`.

---

## 0. Inputs

```
square_indices : [B, 64]          int64     values 0..63 (identity)
piece_indices  : [B, 32]          int64     values 0..11 (STM-relative types), 12 = padding
piece_mask     : [B, 32]          bool      True = slot holds a real piece
sq_sq_rel      : [B, 64, 64, R]   float32
sq_pc_rel      : [B, 64, 32, R]   float32
pc_sq_rel      : [B, 32, 64, R]   float32
pc_pc_rel      : [B, 32, 32, R]   float32
```

Guard: `_validate_relationship_dims` raises `ValueError` unless every
`*_rel` tensor's last dimension equals `config.relationship_dim`
(the error text mentions the chess width 37 for convenience).

---

## 1. Token embeddings

```
squares = square_embedding(square_indices)            # [B, 64, 64]
pieces  = piece_type_embedding(piece_indices)         # [B, 32, 64]
pieces  = pieces * piece_mask.unsqueeze(-1).float()   # [B, 32, 64]
```

Mathematically, `squares[b,s,:] = E_sq[s]` (a lookup, no positional
arithmetic) and `pieces[b,p,:] = E_pc[piece_indices[b,p]] · mask[b,p]`.
Empty board squares keep their learned embeddings; invalid piece slots are
exactly the zero vector.

---

## 2. Per SIM block (repeated `num_sim_blocks` times)

Input to block *t*: `squares`, `pieces` (the **pre-block** tensors) and the
four raw relationship tensors (identical for every block — they are not
evolved).

### 2.1 Relationship encoding (once per block)

```
rel_sq_sq = rel_encoder(sq_sq_rel)                       # [B, S, S, d]
rel_sq_pc = rel_encoder(sq_pc_rel).transpose(1, 2)       # [B, P, S, d]
rel_pc_sq = rel_encoder(pc_sq_rel).transpose(1, 2)       # [B, S, P, d]
rel_pc_pc = rel_encoder(pc_pc_rel)                       # [B, P, P, d]
```

where `rel_encoder(r) = LayerNorm_d(r Wᵀ + b)`,
`W ∈ R^{R×d}`, `b ∈ R^d`.

Note the **asymmetric transposes**: for `sq_pc_rel[b, s, p, :]`
(source = square *s*, target = piece *p*) the encoded tensor is transposed
to `[b, p, s, d]` so every downstream `r_ij` is indexed
`(target, source)`. `pc_sq_rel` is transposed the same way. This is the
single most error-prone detail to reproduce.

### 2.2 Edge-validity masks

```
mask_sq_sq[B,S,S]      = ones                                          # all squares valid
mask_sq_pc[B,P,S]      = piece_mask expanded along S, then transposed    # target=piece
mask_pc_sq[B,S,P]      = piece_mask expanded along S, then transposed    # target=square
mask_pc_pc[B,P,P]      = piece_mask[P,1] & piece_mask[1,P]
if not piece_self: mask_pc_pc &= ~eye(P)
```

### 2.3 The four gated message-passing pathways

For a pathway with target `x_i ∈ R^{N_i×d}`, source `x_j ∈ R^{N_j×d}` and
encoded relationships `r_ij ∈ R^{N_i×N_j×d}`:

**Gate** (per edge, with `mask ∈ {0,1}^{N_i×N_j}`):

```
z_ij   = tanh( W_a x_i ⊕ W_b x_j ⊕ W_r r_ij )        # broadcast over pairs
g_ij   = sigmoid( w_gᵀ z_ij )                        # scalar per edge
g_ij   = g_ij * mask_ij                              # hard mask AFTER sigmoid
```
with `W_a, W_b, W_r ∈ R^{d×d}`, `w_g ∈ R^d`, all **bias-free by default**.

**Message** (per edge):

```
m_ij   = ( W_m [ x_j ⊕ r_ij ] ) * g_ij
```
where `x_j` is `expand`-ed to `[N_i, N_j, d]` (no copy), `⊕` is
concatenation along the last axis, and `W_m ∈ R^{2d×d}`.

**Degree-normalized aggregation** (per target token):

```
M_i = ( Σ_j m_ij ) / sqrt( max(1, degree_i) )

degree_mode = "gate_sum" (default): degree_i = Σ_j g_ij      # sums gates
degree_mode = "mask_sum":           degree_i = Σ_j mask_ij   # counts edges
```

The four calls, in source order:

| # | pathway | target `x_i` | source `x_j` | relationships | mask | `M` |
|---|---------|--------------|--------------|---------------|------|-----|
| 1 | Square → Piece | `pieces` `[B,P,d]` | `squares` `[B,S,d]` | `rel_sq_pc` `[B,P,S,d]` | `mask_sq_pc` `[B,P,S]` | `M_pc_from_sq` `[B,P,d]` |
| 2 | Piece → Piece | `pieces` | `pieces` | `rel_pc_pc` `[B,P,P,d]` | `mask_pc_pc` `[B,P,P]` | `M_pc_from_pc` `[B,P,d]` |
| 3 | Piece → Square | `squares` | `pieces` | `rel_pc_sq` `[B,S,P,d]` | `mask_pc_sq` `[B,S,P]` | `M_sq_from_pc` `[B,S,d]` |
| 4 | Square → Square | `squares` | `squares` | `rel_sq_sq` `[B,S,S,d]` | `mask_sq_sq` `[B,S,S]` | `M_sq_from_sq` `[B,S,d]` |

```
M_pieces  = M_pc_from_sq + M_pc_from_pc
M_squares = M_sq_from_pc + M_sq_from_sq
```

Both sums use the **pre-block** `x_i` (`squares`, `pieces`) — updates are
synchronous.

### 2.4 Gated residual update

Per token of each stream:

```
u    = [ x_i ⊕ M_i ]                                # [B, N, 2d]
δ    = sigmoid(W_g u) ⊙ tanh(W_u u)                  # [B, N, d]
x'_i = LayerNorm_d( x_i + δ )        # residual = "post_ln" (default)
     # residual = "pre_ln":  x_i + LayerNorm_d(δ)
x'   = Dropout(x')                  # identity when dropout == 0
```

with `W_g, W_u ∈ R^{2d×d}` (bias-free by default) and the LayerNorm affine
parameters `γ, β ∈ R^d`.

Finally, invalid piece slots are re-zeroed:

```
pieces_new = pieces_new * piece_mask.unsqueeze(-1).float()
```

The block returns `(squares_new, pieces_new)`, which become the next block's
`squares` and `pieces`. The four relationship tensors are passed through
**unchanged** to every block (the raw descriptors are not updated by the
network).

---

## 3. Pooling

```
sq_pooled      = squares.mean(dim=1)                                  # [B, d]
piece_sum      = (pieces * piece_mask.unsqueeze(-1)).sum(dim=1)       # [B, d]
piece_count    = piece_mask.float().sum(dim=1).clamp(min=1.0)         # [B, 1]
pc_pooled      = piece_sum / piece_count                              # [B, d]
combined       = cat([sq_pooled, pc_pooled], dim=-1)                  # [B, 2d]
```

The piece pooling is a **masked mean** (division by the number of valid
pieces, floored at 1), which is what makes the model invariant to which
slots are occupied and to their order *given* consistently permuted inputs.

---

## 4. Evaluation head

```
h = Linear(2d → d)(combined)      # [B, d]
h = ReLU(h)
h = Dropout(h)
h = Linear(d → d/2)(h)            # [B, d/2]
h = ReLU(h)
h = Dropout(h)
out = Linear(d/2 → 1)(h)          # [B, 1]
```

No output activation, no scaling, no clamping. Output dtype `float32`.

---

## 5. Full tensor-shape trace (executed, B=2, chess descriptors R=37)

```
INPUT
square_indices  (2, 64)          int64
piece_indices   (2, 32)          int64
piece_mask      (2, 32)          bool
sq_sq_rel       (2, 64, 64, 37)  float32
sq_pc_rel       (2, 64, 32, 37)  float32
pc_sq_rel       (2, 32, 64, 37)  float32
pc_pc_rel       (2, 32, 32, 37)  float32

EMBED
squares         (2, 64, 64)      float32
pieces          (2, 32, 64)      float32   (invalid slots = 0)

BLOCK 0
rel_sq_sq       (2, 64, 64, 64)
rel_sq_pc       (2, 32, 64, 64)   <- transpose(1,2) of [2,64,32,64]
rel_pc_sq       (2, 64, 32, 64)   <- transpose(1,2) of [2,32,64,64]
rel_pc_pc       (2, 32, 32, 64)

pathway 1 (sq->pc): x_i (2,32,64)  x_j (2,64,64)  r_ij (2,32,64,64)  mask (2,32,64)  -> M (2,32,64)
pathway 2 (pc->pc): x_i (2,32,64)  x_j (2,32,64)  r_ij (2,32,32,64)  mask (2,32,32)  -> M (2,32,64)
pathway 3 (pc->sq): x_i (2,64,64)  x_j (2,32,64)  r_ij (2,64,32,64)  mask (2,64,32)  -> M (2,64,64)
pathway 4 (sq->sq): x_i (2,64,64)  x_j (2,64,64)  r_ij (2,64,64,64)  mask (2,64,64)  -> M (2,64,64)

pieces_new      (2, 32, 64)      float32
squares_new     (2, 64, 64)      float32

BLOCK 1  (identical shapes)

POOL
sq_pooled       (2, 64)
pc_pooled       (2, 64)
combined        (2, 128)

HEAD
out             (2, 1)
```

---

## 6. Peaked memory / cost notes (observed)

- The dominant intermediate is `r_ij` and the gate/message tensors of the
  square→square pathway: `[B, 64, 64, d]`. At `d=64` that is
  **16.8 MB (B=16) / 33.6 MB (B=32) / 67 MB (B=64) per tensor** in fp32, and
  several such tensors are alive simultaneously for autograd (encoded
  relationships, gate input, messages, gated messages).
- Measured on the T600 (4 GB): B=16 peak ≈ 529 MB, B=32 ≈ 1.07 GB,
  B=64 ≈ 2.1 GB (fwd+bwd) — memory scales ~linearly in `B`.
- Compute is dominated by the `W_m`/`W_g` projections applied to
  `[B, N_i, N_j, 2d]`, i.e. `O(B·64²·2d²)` per pathway, not by the
  parameter count.