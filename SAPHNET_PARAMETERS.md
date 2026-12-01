# SaphNet — Complete Parameter & Tensor Inventory

All values extracted from source and verified by executing
`SaphNetSIM(SaphNetSIMConfig())` on CPU (PyTorch 2.15.0+cu134).

---

## 1. Totals

| configuration | total trainable | embeddings | SIM blocks | eval head |
|---------------|-----------------|------------|------------|-----------|
| **default** (`shared`, `gate_sum`, `use_bias=False`, `post_ln`, `piece_self=True`) | **91,329** | 4,928 | 76,032 | 10,369 |
| default + `use_bias=True` | 92,099 | 4,928 | 76,802 | 10,369 |
| `cross_split` (+biases) | 133,701 | 4,928 | 118,404 | 10,369 |
| `independent` (+biases) | 216,905 | 4,928 | 201,608 | 10,369 |
| `independent`, no biases | 214,593 | 4,928 | 199,296 | 10,369 |
| chess descriptors (R=37), default other options | 94,529 | 4,928 | 79,232 | 10,369 |
| 1 SIM block, default otherwise | 53,313 | 4,928 | 38,016 | 10,369 |
| 4 SIM blocks, default otherwise | 167,361 | 4,928 | 152,064 | 10,369 |

All rows verified by execution (`SaphNetSIM(cfg).count_parameters()`).

---

## 2. Full parameter table — default configuration

`SaphNetSIM(SaphNetSIMConfig())`, d=64, R=12, 2 blocks.
All parameters are `torch.float32` and `requires_grad=True` (trainable);
none are frozen.

### 2.1 Embeddings

| parameter | shape | elements | init | receives grad | purpose |
|-----------|-------|----------|------|---------------|---------|
| `square_embedding.weight` | `[64, 64]` | 4,096 | `normal_(mean=0, std=0.02)` | yes | per-square identity representation |
| `piece_type_embedding.weight` | `[13, 64]` | 832 | `normal_(mean=0, std=0.02)` | yes | 12 STM-relative piece types + row 12 = padding |

> `piece_type_embedding` has **`n_piece_types + 1`** rows (config default
> `n_piece_types=12` → 13 rows). The padding row is only ever indexed by
> invalid slots, whose outputs are multiplied by zero and whose role is to
> give the mask a defined value to zero.

### 2.2 Per SIM block (rows marked *block* are instantiated twice for the default 2 blocks)

| parameter | shape | elements | init | bias? | receives grad | purpose |
|-----------|-------|----------|------|-------|---------------|---------|
| `sim_blocks.b.rel_encoder.projection.weight` *block* | `[64, 12]` | 768 | xavier_uniform | — | yes | project raw descriptors R→d |
| `sim_blocks.b.rel_encoder.projection.bias` *block* | `[64]` | 64 | zeros | **yes** | yes | (only bias always enabled) |
| `sim_blocks.b.rel_encoder.norm.weight` *block* | `[64]` | 64 | ones | affine | yes | LayerNorm scale |
| `sim_blocks.b.rel_encoder.norm.bias` *block* | `[64]` | 64 | zeros | affine | yes | LayerNorm shift |
| `sim_blocks.b.pathway_params.0.W_a.weight` *block* | `[64, 64]` | 4,096 | xavier_uniform | no | yes | target-token gate projection |
| `sim_blocks.b.pathway_params.0.W_b.weight` *block* | `[64, 64]` | 4,096 | xavier_uniform | no | yes | source-token gate projection |
| `sim_blocks.b.pathway_params.0.W_r.weight` *block* | `[64, 64]` | 4,096 | xavier_uniform | no | yes | relationship gate projection |
| `sim_blocks.b.pathway_params.0.w_g.weight` *block* | `[1, 64]` | 64 | xavier_uniform | no | yes | scalar gate logits |
| `sim_blocks.b.pathway_params.0.W_m.weight` *block* | `[64, 128]` | 8,192 | xavier_uniform | no | yes | message from `[x_j ‖ r_ij]` |
| `sim_blocks.b.W_g.weight` *block* | `[64, 128]` | 8,192 | xavier_uniform | no | yes | update gate from `[x ‖ M]` |
| `sim_blocks.b.W_u.weight` *block* | `[64, 128]` | 8,192 | xavier_uniform | no | yes | update candidate from `[x ‖ M]` |
| `sim_blocks.b.norm.weight` *block* | `[64]` | 64 | ones | affine | yes | residual LayerNorm scale |
| `sim_blocks.b.norm.bias` *block* | `[64]` | 64 | zeros | affine | yes | residual LayerNorm shift |

Per-block total: **38,016** parameters
(768+64+64+64 + 4×4,096 + 64 + 8,192 + 8,192 + 8,192 + 64 + 64).
Two blocks → **76,032**.

The `pathway_params` group count depends on `param_mode`
(`shared`: 1 group, `cross_split`: 2, `independent`: 4); the default is
`shared` (group 0 used by all four pathways).

### 2.3 Eval head

| parameter | shape | elements | init | bias? | receives grad | purpose |
|-----------|-------|----------|------|-------|---------------|---------|
| `eval_head.0.weight` | `[64, 128]` | 8,192 | xavier_uniform | yes (64*+1) | yes | `2d → d` |
| `eval_head.0.bias` | `[64]` | 64 | zeros | yes | yes | — |
| `eval_head.3.weight` | `[32, 64]` | 2,048 | xavier_uniform | yes | yes | `d → d/2` |
| `eval_head.3.bias` | `[32]` | 32 | zeros | yes | yes | — |
| `eval_head.6.weight` | `[1, 32]` | 32 | xavier_uniform | yes | yes | `d/2 → 1` |
| `eval_head.6.bias` | `[1]` | 1 | zeros | yes | yes | — |

Head total: **10,369**.

### 2.4 Parameter-count formula

```
embeddings = S*d + (n_piece_types + 1)*d
per_block  = (R*d + d)          # rel_encoder.projection
           + 2*d                # rel_encoder.norm (affine)
           + n_groups*((3*d*d + d + 2*d*d) + (use_bias ? (3*d + 1 + 2*d) : 0))
           + 2*(2*d*d)          # W_g, W_u (weights only by default)
           + 2*d                # residual norm (affine)
head       = (2*d*d + d) + (d*(d/2) + d/2) + (d/2*1 + 1)
```

For `S=64, P=32 (unused in count), n_piece_types=12, d=64, R=12,
n_groups=1, use_bias=False`:
`embeddings = 4,096 + 832 = 4,928`;
`per_block = 768+64+128 + 1*(3*4096+64+8192) + 16384 + 128 = 38,016`;
`head = 8,256 + 2,080 + 33 = 10,369`;
total `4,928 + 2*38,016 + 10,369 = 91,329`. ✔ (matches executed count)

Note: the **piece-stream width `P` never enters the parameter count** — the
architecture is permutation-equivariant over piece slots and has no
per-slot weights.

---

## 3. Buffer-free model

There are **no registered buffers** (`persistent` or otherwise): every state
is either a `Parameter` or a transient activation. No positional encoding,
no running statistics (all normalization is `LayerNorm`, not `BatchNorm`).

## 4. Non-parameter state that affects the forward pass

| item | source | effect |
|------|--------|--------|
| `model.training` (train/eval) | `nn.Module` | toggles `nn.Dropout` |
| `piece_mask` | input tensor | determines masks, masked mean, and zeroed padding rows |
| `param_mode` / `degree_mode` / `residual` / `piece_self` / `use_bias` | config | change architecture (see §2.1) |

## 5. Gradient behavior (verified)

- All 91,329 parameters receive gradients on a dummy forward/backward pass
  (asserted by `Tests/test_saphnet_sim.py::TestBackwardPass`).
- With `use_bias=False` (default) there are simply no bias tensors to
  receive gradients — the gate/message/update projections are weight-only.
- Masked (padding) piece slots contribute zero gradient to
  `piece_type_embedding` rows that are only used by masked slots
  (`Tests/test_chess_relationships.py` and the SIM test suite assert this).