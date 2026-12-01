# SaphNet — Source Map (component → file/line)

Line numbers are from the working tree at extraction time
(`git status` showed the following as untracked/modified work in progress:
`SaphNet/chess/*`, `SaphNet/chess/tasks.py`, `Tests/test_chess_tasks.py`,
`experiments/`). They will drift as the code evolves; the class/function
names are the stable anchors.

**Verification method used:** every entry below was located by
`grep -n` over the source and cross-checked against executed behaviour
(parameter counts, shapes, a traced forward pass).

---

## 1. Core model — `SaphNet/training/saphnet_sim.py` (467 lines)

| component | class / function | method | line (def) | key constants |
|-----------|------------------|--------|-----------|----------------|
| Configuration | `SaphNetSIMConfig` (dataclass) | `__post_init__` (validation) | 41 / 93 | defaults `S=64, P=32, n_piece_types=12, d=64, R=12, blocks=2, dropout=0.1, shared/gate_sum/no-bias/post_ln/piece_self=True`; validators `_PATHWAY_MODES`, `_DEGREE_MODES`, `_RESIDUAL_MODES` (89–91) |
| Descriptor encoder | `RelationshipEncoder` | `__init__`, `forward` | 112 / 120 / 125 | `projection = Linear(R → d)` with bias; `norm = LayerNorm(d)` |
| Gate + message weights | `_PathwayParams` | `__init__` | 140 / 150 | `W_a`, `W_b`, `W_r`: `Linear(d→d)`; `w_g`: `Linear(d→1)`; `W_m`: `Linear(2d→d)`; all `bias=use_bias` (default False) |
| Gate computation | `_PathwayParams` | `gate` | 158 | `tanh(W_a x_i ⊕ W_b x_j ⊕ W_r r_ij)` → `sigmoid(w_gᵀ·)` → `× mask` |
| Message computation | `_PathwayParams` | `message` | 176 | `expand_as` of `x_j`, `cat([x_j, r_ij])`, `W_m`, `× g_ij` |
| One interaction block | `SIMLayer` | `__init__` | 191 / 210 | `n_groups = {shared:1, cross_split:2, independent:4}[param_mode]`; `_pathway_group` maps (`[0,0,0,0]` / `[0,0,1,1]` / `[0,1,2,3]`); `W_g`/`W_u = Linear(2d→d)`; `norm = LayerNorm(d)`; `dropout = Dropout(p) if p>0 else Identity()` |
| Aggregation | `SIMLayer` | `_aggregate` | 250 | `degree = mask_sum ? mask.sum(-1) : gate.sum(-1)`, `clamp(min=1)`, `.sqrt()` |
| Update | `SIMLayer` | `_update` | 272 | `post_ln: norm(x + sigmoid(W_g u)·tanh(W_u u))`; `pre_ln: x + norm(…)` |
| Block forward | `SIMLayer` | `forward` | 294 | 4 encodings + 4 transposes; masks; pathway groups; sums; final piece re-mask |
| Full model | `SaphNetSIM` | `__init__` | 354 / 364 | embeddings; `sim_blocks = ModuleList([SIMLayer(…)×num_sim_blocks])`; `eval_head = Sequential(Linear(2d→d), ReLU, Dropout, Linear(d→d/2), ReLU, Dropout, Linear(d/2→1))` |
| Weight init | `SaphNetSIM` | `_init_weights` | 398 | xavier_uniform for all `Linear` weights, zeros biases; `normal_(0, 0.02)` for `Embedding`; ones/zeros for `LayerNorm` |
| Model forward | `SaphNetSIM` | `forward` | 410 | embeddings → blocks → pooling → head |
| Shape guard | `SaphNetSIM` | `_validate_relationship_dims` | 442 | raises `ValueError` on `relationship_dim` mismatch; lazily imports `RELATIONSHIP_DIM` from the chess package |
| Param count | `SaphNetSIM` | `count_parameters` | 456 | sums `p.numel()` where `requires_grad` |
| Factory | — | `create_model` | 461 | device = `cuda` if available |

**Package exports** — `SaphNet/training/__init__.py`: exports
`SaphNetSIM`, `SaphNetSIMConfig` only (5 lines).

**Unused / dead code:** `import torch.nn.functional as F` (line 19) is never
referenced.

---

## 2. Chess descriptor pipeline — `SaphNet/chess/`

### 2.1 `descriptors.py` — channel layout and piece encoding

| item | line | note |
|------|------|------|
| Channel layout docstring (channels 0–36 with semantics) | 1–58 | authoritative channel reference |
| `CH_NAMES` | 61 | **37** entries (0..36) |
| `CHANNEL_COUNT = len(CH_NAMES)` | 73 | = **37**; trailing comment says `# 32` — **stale comment, value used at runtime is 37** |
| `RELATIONSHIP_DIM = CHANNEL_COUNT` | 74 | the width to pass as `relationship_dim` |
| Channel index constants (`TGT_OCC_STM` … `OPP_BACKWARD_PAWN`) | 77–113 | `CH_NAMES.index("…")` handles |
| `STM_COLOR_CLASS = 0`, `OPP_COLOR_CLASS = 1`, `PADDING_INDEX = 12`, `NUM_PIECE_TYPES = 12` | 120–123 | STM-relative piece-id space |
| `piece_index_for(is_stm, kind)` | 126 | `base + (kind-1)`, base 0 or 6 → 0..11 |
| `color_class_of(is_stm)` | 134 | 0 / 1 |

### 2.2 `features.py` — per-position feature computation (python-chess)

| item | line |
|------|------|
| `NUM_SQUARES = 64`, `KING_ZONE_RADIUS = 1` | 45–46 |
| `PositionFeatures` dataclass (the full per-position feature bundle) | 49–98 |
| `_square_coords` | 100 |
| `_king_zone_mask` (3×3) | 105 |
| `_attack_kind` (2=pawn, 3=knight, 4=slider, 0=king) | 116 |
| `compute_position_features(board)` — the only entry point | 127 |
| internals used by `relationships.py`: `square_owner`, `square_color_class`, `square_piece_idx`, `piece_slots`, `piece_slot_squares`, `piece_mask`, `attacks_subject_target`, `attacks_target_subject`, `attack_kind_row`, `n_stm_attackers`, `n_opp_attackers`, `n_defenders`, `pawn_flags_stm`, `pawn_flags_opp`, `king_zone_stm`, `king_zone_opp`, `open_file_to_stm_king`, `open_diag_to_stm_king`, `castling_kingside`, `castling_queenside`, `connected_pawn` | inside 127 |

### 2.3 `relationships.py` — tensor construction (the model's input contract)

| item | line |
|------|------|
| `NUM_SQUARES = 64`, `NUM_PIECE_SLOTS = 32` | 70–71 |
| Module-level geometry `_FILES`, `_RANKS`, `_DF`, `_DR`, `_CHEB`, `_SAME_RANK`, `_SAME_FILE`, `_SAME_DIAG`, `_ADJACENT`, `_KNIGHT_REL`, `_CENTRAL`, `_DIAGS_AROUND`, `_RAYS` | 74–89 |
| `RelationshipTensors` dataclass (7 tensors, unbatched) | 91–102 |
| `_geometry_block(subj_sq, tgt_sq)` → channels 9–14 | 104 |
| `build_relationship_tensors(fen)` | 127 |
| `build_relationship_tensors_from_board(board)` | 138 |
| `_build_from_features(f)` — fills all 37 channels for the 4 tensors, transposes, zeroes padding | 145 |
| padding zeroing (`* slot_valid`) | end of 145 |

### 2.4 `dataset.py` — batching, caching, sampling, controls

| item | line |
|------|------|
| `PIECE_VALUES` (1/3/3/5/9/0) | 31 |
| `ModelInputs` dataclass (batched 7 tensors + `to`/`subset`) | 41–69 |
| `stm_relative_material(board)` | 72 |
| `sample_positions(seed, nPLACEHOLDER_positions, max_ply)` — seeded random legal play | 82 |
| `RelationshipCache` (FEN-keyed) | 104 |
| `build_inputs(boards)` (batching, optional cache) | 120 |
| `build_targets(boards)` | 139 |
| `random_relationship_inputs` / `zeroed_relationship_inputs` (experiment controls) | 145 / 175 |
| `fen_of_examples()` (test fixtures) | 189 |

### 2.5 `tasks.py` — SIM-0.3 relationship-dependent targets (untracked work in progress)

| item | line |
|------|------|
| Descriptor group channel tuples + `DESCRIPTOR_GROUPS` | 20–53 |
| `ablate(tensors, group)` — zeroes a channel group | 64 |
| `LABEL_STRINGS`, `NUM_HANGING_CLASSES=4` | 90–91 |
| `see_net_for_attacker(...)` — SEE-lite exchange ladder | 94 |
| `hanging_label(board, square)` — Task A labels 0..3 | 141 |
| `PAWN_STRUCTURE_WEIGHTS` | 179 |
| `pawn_structure_score(board, color)` | 190 |
| `task_b_target(board)` — Task B tanh-bounded target | 263 |
| `CP_SCALE = 400`, `MATE_SPEED_CAP = 9` | 274–275 |
| `stockfish_target(cp, mate)` — Task C transform | 278 |
| `load_stockfish_csv(path)`, `task_c_targets(rows)` | 295 / 320 |
| `position_splits(...)` — FEN-deduped splits | 329 |

### 2.6 `SaphNet/chess/__init__.py`
Re-exports the descriptor/relationship/dataset surface (37-line `__all__`
includes `RELATIONSHIP_DIM`, `CHANNEL_COUNT`, `PositionFeatures`,
`compute_position_features`, `RelationshipTensors`, the two builders,
`ModelInputs`, `RelationshipCache`, `build_inputs`, `build_targets`,
`random_relationship_inputs`, `sample_positions`,
`zeroed_relationship_inputs`).

### 2.7 `SaphNet/chess/README.md`
Human-facing 37-channel reference, tensor contract, memory table
(≈1.36 MB/position), deterministic guarantees, known limits.

---

## 3. Tests

| file | tests | what they pin down |
|------|-------|--------------------|
| `Tests/test_saphnet_sim.py` | 73 | architecture behaviour: shapes, gradcheck (4 configs), masking/padding, permutation equivariance (eval + train w/o dropout), determinism, depth 1/2/4 gradient stability, overfit capacity, CUDA, SIM-0.1 API compatibility, **default parameter parity 91,329** |
| `Tests/test_chess_relationships.py` | 58 | descriptor tensor contract, attack-vs-legality distinction, attack-map agreement with python-chess, pawn/knight/slider geometry, defence counts, pawn-structure categories, king safety, castling, check/mate, colour mirror symmetry, determinism, CPU/CUDA equality, SIM integration |
| `Tests/test_chess_tasks.py` | 33 | SEE ladder, hanging labels (safe/attacked_safe/unfavourable/hanging), pawn-structure targets & colour symmetry, ablation channel zeroing, split disjointness, Task C mate/cp transform |

**Combined: 164 tests.**

---

## 4. Experiments (untracked work in progress)

| file | purpose |
|------|---------|
| `experiments/variants.py` | parameterised SIM layer for A/B tests (shared/cross_split/independent, gate_sum/mask_sum, bias, post/pre-LN, piece_self) |
| `experiments/dataset.py` | synthetic cross-stream affinity task |
| `experiments/exp_structural.py`, `exp_overfit.py`, `exp_train.py`, `exp_train_round3.py`, `exp_control.py`, `exp_bench.py` | SIM-0.1.1 architecture selection + benchmarks |
| `experiments/exp_chess_task.py` | SIM-0.2 real-position learning with full/random/zeroed/baseline arms |
| `experiments/exp_chess_params.py` | pathway-sharing re-comparison with chess descriptors |
| `experiments/bench_chess.py` | descriptor-generation + SIM latency/VRAM benchmarks |
| `experiments/exp_task_a.py`, `exp_task_b.py` | SIM-0.3 Task A / Task B arms |
| `experiments/sim03_harness.py` | shared trainer/metrics; `PositionRecord`, `sim_with_head` (replaces only the final head width), `PieceCountBaseline`, `classification_report`, `regression_report` |
| `experiments/exp_ablations.py` | descriptor-group ablations |
| `experiments/results/*` | raw captures + `RESULTS.md`, `RESULTS_SIM03.md` |

> Note for reimplementers: `sim_with_head` in the harness mutates
> `model.eval_head[-1]` to widen the output to the task class count. That is
> **experiment-only scaffolding** — the library model always outputs 1.

---

## 5. External dependency

`SaphNet/chess/*` requires **python-chess ≥ 1.11.2** (`pip install chess`).
The core model (`SaphNet/training/`) imports it only lazily inside
`_validate_relationship_dims`, so the model can be constructed and run
without the chess package as long as descriptors are supplied externally.