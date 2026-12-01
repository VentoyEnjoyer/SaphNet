# SaphNet: Sapphire Neural Network for Alpine Chess Engine

## Overview

**SaphNet** (Sapphire Network) is the original neural network architecture for the **Alpine** chess engine. It is designed from the ground up as a dual-stream architecture with a custom interaction mechanism called **SIM** (Sapphire Interaction Mechanism).

This is an **experimental prototype (SIM-0.2)**. It does not play chess, produce meaningful evaluations, or claim chess playing strength. SIM-0.2 adds **chess-aware relationship generation** (in `SaphNet/chess/`) on top of the SIM-0.1.1 architecture; the network itself is still untrained and its defaults are unchanged (see `experiments/` for the measurements behind every architectural choice).

> **Requires python-chess** for chess-aware descriptors:
> `pip install chess` (installed at version 1.11.2 in the project venv).

---

## Chess-aware relationship descriptors (SIM-0.2)

`SaphNet/chess/` derives real chess relationships from positions with
python-chess and returns them in SIM's exact input contract:

```
chess.Board -> SaphNet/chess/relationships.py -> sq_sq_rel, sq_pc_rel,
                                                 pc_sq_rel, pc_pc_rel, ...
```

| Descriptor family | channels |
|-------------------|----------|
| Occupancy (STM/opponent, empty squares kept) | 0-1 |
| Attacks (geometric, pawn/knight/slider classified) | 2-6 |
| Defense (defended pieces, attacker/defender counts) | 7, 15-18 |
| Alignment (rank/file/diagonal, adjacency, distance) | 8-14, 30 |
| Square control (STM/opponent, contested) | 15-16, 31 |
| Pawn structure (passed/isolated/doubled/connected/backward, **both colours**) | 19-23, 32-36 |
| King safety (king zone, open file/diagonal, castling) | 24-29 |

The full 37-channel reference is in
[`SaphNet/chess/README.md`](chess/README.md).

**Attacks are geometric, not legality-based** — pinned pieces attack squares
they may not legally move to (verified against python-chess in the tests).

Chess models are built with a matching descriptor width:

```python
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig
from SaphNet.chess import RELATIONSHIP_DIM, build_inputs, sample_positions

model = SaphNetSIM(SaphNetSIMConfig(relationship_dim=RELATIONSHIP_DIM))  # 37
data = build_inputs(sample_positions(seed=1, n_positions=16, max_ply=60))
evaluation = model(**vars(data))          # [16, 1] untrained scalar
```

A width mismatch raises an explicit `ValueError` naming the expected
dimension.

---

## SIM-0.1.1 configuration options (unchanged by SIM-0.2)

`SaphNetSIMConfig` gained five experiment-driven options. Defaults keep
SIM-0.1 parity:

| option | values | default | measured outcome |
|--------|--------|---------|------------------|
| `param_mode` | `shared` \| `cross_split` \| `independent` | `shared` | Best val loss and cheapest parameterization on the controlled synthetic task |
| `degree_mode` | `gate_sum` \| `mask_sum` | `gate_sum` | No measurable difference at the default config; `gate_sum` retained (equal or better in all comparisons) |
| `use_bias` | bool | `False` | No measurable effect (578 extra params) |
| `residual` | `post_ln` \| `pre_ln` | `post_ln` | Equal at default; clearly better than `pre_ln` in specialized configs |
| `piece_self` | bool | `True` | Negligible effect; keeps all four pathways fully active |

Every option remains available so alternatives can be re-tested once
chess-aware relationships (SIM-0.2) make the four pathways semantically
heterogeneous.

---

## What is SIM?

**SIM (Sapphire Interaction Mechanism)** is a custom relationship-conditioned gated message passing mechanism that replaces conventional all-to-all self-attention.

### Key Properties

- **Dual token streams**: Squares (64) and Pieces (32) maintain separate representation spaces
- **Four interaction pathways**: Cross-stream and intra-stream message passing
- **Relationship-conditioned**: Gates and messages depend on explicit relationship descriptors
- **Synchronous updates**: All pathways read from pre-block state; no execution-order dependence
- **Degree-normalized aggregation**: Incoming messages normalized by square root of valid degree
- **Gated residual updates**: LayerNorm(x + σ(W_g[x||M]) ⊙ tanh(W_u[x||M]))

---

## Four Interaction Pathways

| Pathway | Source → Target | Description |
|---------|----------------|-------------|
| 1 | Square → Piece | Squares send information to pieces (e.g., square occupancy, control) |
| 2 | Piece → Square | Pieces send information to squares (e.g., piece attacks, defense) |
| 3 | Piece → Piece | Piece-to-piece relationships (e.g., coordination, pinning) |
| 4 | Square → Square | Square-to-square relationships (e.g., proximity, alignment) |

All four pathways operate **in parallel** on the same pre-block representations.

---

## Token Representations

### Square Stream
- **Shape**: `S ∈ ℝ^(B × 64 × d)`
- **64 tokens**: One per chessboard square (a1=0 ... h8=63)
- **Always active**: Empty squares maintain representations
- **Initialization**: Learned embeddings per square index

### Piece Stream
- **Shape**: `P ∈ ℝ^(B × 32 × d)`
- **32 tokens**: Maximum pieces on board
- **Validity mask**: Boolean mask `M ∈ {0,1}^(B × 32)` for unused slots
- **Permutation invariance**: Piece ordering must not affect output (enforced by masked pooling + symmetric interactions)
- **Initialization**: Piece-type embeddings (12 types + padding)

---

## Expected Tensor Dimensions

| Tensor | Shape | Description |
|--------|-------|-------------|
| `square_indices` | `[B, 64]` | Square indices (0-63) |
| `piece_indices` | `[B, 32]` | Piece type indices (0-12) |
| `piece_mask` | `[B, 32]` | Boolean validity mask |
| `sq_sq_rel` | `[B, 64, 64, R]` | Square→Square relationships |
| `sq_pc_rel` | `[B, 64, 32, R]` | Square→Piece relationships |
| `pc_sq_rel` | `[B, 32, 64, R]` | Piece→Square relationships |
| `pc_pc_rel` | `[B, 32, 32, R]` | Piece→Piece relationships |
| **Output** | `[B, 1]` | Scalar evaluation |

Where:
- `B` = batch size
- `d` = hidden dimension (default: 64)
- `R` = relationship dimension (default: 12)

---

## Relationship Descriptors (Interface Only)

SIM-0.1 **accepts** relationship descriptors as inputs but does **not** generate them. The initial descriptor categories are designed to support:

1. **Occupancy** — Is the square/piece occupied?
2. **Attack** — Does piece attack square? Does square threaten piece?
3. **Defense** — Is piece defended? Does square defend piece?
4. **Alignment** — Ray alignment (rank, file, diagonal)
5. **Proximity** — Chebyshev/Manhattan distance
6. **Control** — Square control / piece influence maps
7. **Pawn & positional structure** — Pawn shields, chains, islands, etc.

**Chess-aware relationship generation will be implemented in a later milestone.** For this prototype, relationships are random or zero tensors.

---

## Installation

```bash
# Use the project virtual environment
cd /home/oliver/Desktop/Alpine\ Engine
source ../Alpine-Engine/.venv/bin/activate

# Verify PyTorch and CUDA
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

Required:
- Python 3.10+
- PyTorch 2.0+ (tested with 2.15.0+cu134)
- CUDA 11.8+ (optional, for GPU acceleration)

---

## Execution

### Run Smoke Test
```bash
cd /home/oliver/Desktop/Alpine\ Engine
python -m Tests.test_saphnet_sim
```

### Run Full Test Suite
```bash
cd /home/oliver/Desktop/Alpine\ Engine
python -m pytest Tests/ -v
```

### Run with Coverage
```bash
cd /home/oliver/Desktop/Alpine\ Engine
python -m pytest Tests/ --cov=SaphNet.training --cov-report=term-missing
```

---

## Test Suite

The test suite (131 tests) validates:

`Tests/test_saphnet_sim.py` (73 tests):

| Test Category | Description |
|---------------|-------------|
| **Model Construction** | Instantiation, parameter count (incl. param-mode ordering), factory |
| **Config Validation** | All option combinations and invalid-value rejection |
| **SIM-0.1 Compatibility** | Legacy positional `SIMLayer(...)` signature; default parameter parity |
| **Forward Pass** | Output shapes, finite values, every option combination |
| **Backward Pass** | Gradient flow through blocks, embeddings, head, relationship encoder, all pathway groups |
| **Numerical Gradients** | `torch.autograd.gradcheck` (float64) on 4 config combinations |
| **Masking** | Invalid tokens zeroed in output AND gradient; masked type indices cannot influence output |
| **Padding Index** | Explicit padding-row semantics (zero gradient for masked-only slots) |
| **Sparse Relationships** | Zero/empty relationship graphs |
| **Empty Neighborhoods** | All-masked targets produce no division-by-zero (both degree modes) |
| **Normalization Behavior** | `degree_mode` is wired and measurably different |
| **Permutation Equivariance** | Forward and gradients, in eval mode and in train mode with dropout disabled |
| **Determinism** | Bitwise-identical eval outputs; seeded model equality |
| **NaN/Inf Propagation** | No NaN/Inf produced; input NaN is not silently swallowed |
| **Depth Stability** | Gradients remain finite and non-vanishing at depths 1/2/4 |
| **Overfit Capacity** | Model drives one batch's loss down by >100x in 80 steps |
| **CUDA** | Forward/backward on GPU (if available) |

`Tests/test_chess_relationships.py` (58 tests):

| Test Category | Description |
|---------------|-------------|
| **Tensor Contract** | Shapes, dtypes, 0/1 flag values, canonical slot order, padding zeroing |
| **Attacks vs Legal Moves** | Pinned pieces attack squares they cannot move to; attack maps match python-chess square-for-square on random real positions; stalemate attacked squares |
| **Attack Geometry** | Pawn, knight, slider (blocked + open) all verified |
| **Alignment** | rank/file/diagonal, broadcast to piece-slot targets |
| **Defense** | Defender counts match python-chess; defended/undefended pieces |
| **Square Control** | STM/opponent control, contested squares, centrality |
| **Pawn Structure** | passed / isolated / doubled / connected / backward, for BOTH colours |
| **King Safety** | King zone (incl. turn-flip), open file/diagonal, castling rights |
| **Check / Mate** | Attack channels detect check; back-rank mate position |
| **Colour Symmetry** | Mirror swaps colour classes; attack map preserved |
| **Determinism / CUDA** | Bitwise determinism, CPU/CUDA tensor equality |
| **SIM Integration** | Forward, gradient flow, explicit shape-mismatch error |

**Do not weaken tests to make them pass.** If tests fail, the implementation is incorrect.

---

## Current Limitations (SIM-0.2)

| Limitation | Status |
|------------|--------|
| Untrained network, no playing strength | By design for the prototype |
| No training loop or dataset pipeline | Later milestone |
| No Stockfish supervision | Later milestone |
| Move legality / en passant / clock not encoded | Future descriptor work |
| Search-level feature generation too slow (~13 ms/position, CPU) | Caching + GPU generation at SIM-0.3 |
| Parameter-mode evidence is synthetic-task only | Chess-specific re-comparison in `experiments/exp_chess_task.py` |
| No incremental/NNUE-style updates | Not planned (different paradigm) |
| No C++ inference engine | Later milestone |
| No UCI/ACI integration | Separate components |

---

## Future Research Milestones

| Milestone | Focus |
|-----------|-------|
| **SIM-0.2** | Chess-aware relationship descriptor generation |
| **SIM-0.3** | Training pipeline with Stockfish evaluations |
| **SIM-0.4** | Architectural search: dimension scaling, block depth |
| **SIM-0.5** | Integration with Alpine search (UCI/ACI) |
| **SIM-1.0** | Production inference optimization (quantization, C++) |

---

## Project Structure

```
SaphNet/
├── training/
│   ├── saphnet_sim.py      # Core implementation
│   └── __init__.py         # Package exports
├── dataset/                # Future: training datasets
├── export/                 # Future: exported models (ONNX, etc.)
├── README.md               # This file
Tests/
├── test_saphnet_sim.py     # 73 tests (see section above)
└── __init__.py
experiments/                # Controlled comparison experiments
├── variants.py             # Parameterized SIM layer for A/B testing
├── dataset.py              # Synthetic cross-stream affinity task
├── exp_structural.py       # gradcheck / normalization / depth / determinism
├── exp_overfit.py          # Overfit-to-one-batch capacity
├── exp_train.py            # Variant training comparison
├── exp_train_round3.py     # One-option-at-a-time isolation sweep
├── exp_control.py          # Task-learnability control
├── exp_bench.py            # CPU/CUDA benchmarks
├── exp_chess_task.py       # SIM-0.2 real-position learning experiment
└── results/                # Measured outputs and interpretation
```

## Measured performance (T600 Laptop GPU, 4 GB VRAM)

Batch = 32, 64 squares x 32 pieces, d=64, R=12, 2 SIM blocks (default config):

| backend | forward | forward+backward | peak GPU memory |
|---------|---------|------------------|-----------------|
| CUDA | 50 ms | 119 ms | ~1.0 GB |
| CPU | 448 ms | 900 ms | - |

Cost is dominated by the [B, 64, 64, d] relationship intermediates, not
parameter count. These are raw pass timings, not NPS or playing-strength
claims.

---

## License

Part of the Alpine Chess Engine project. Experimental research code.

---

## Disclaimer

> **This is an experimental prototype (SIM-0.1.1).**
>
> - The model does **not** understand chess.
> - The output scalar is **not** a meaningful evaluation.
> - Relationship tensors are **placeholders**, not chess features.
> - No training has been performed.
> - Playing strength: **zero**.
>
> The sole purpose of this prototype is to verify architectural executability: forward pass, backward pass, gradient flow, masking correctness, and permutation invariance.