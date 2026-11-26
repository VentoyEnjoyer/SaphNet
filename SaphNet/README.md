# SaphNet: Sapphire Neural Network for Alpine Chess Engine

## Overview

**SaphNet** (Sapphire Network) is the original neural network architecture for the **Alpine** chess engine. It is designed from the ground up as a dual-stream architecture with a custom interaction mechanism called **SIM** (Sapphire Interaction Mechanism).

This is an **experimental prototype (SIM-0.1)**. It does not play chess, produce meaningful evaluations, or incorporate chess knowledge beyond the structural priors encoded in its architecture. It exists solely to validate that the proposed dual-stream, cross-interaction architecture can execute forward and backward passes correctly.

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

The test suite (`Tests/test_saphnet_sim.py`) validates:

| Test Category | Description |
|---------------|-------------|
| **Model Construction** | Instantiation, parameter count, factory function |
| **Forward Pass** | Output shapes, finite values, various batch sizes |
| **Backward Pass** | Gradient flow through all components |
| **Masking** | Invalid piece tokens zeroed, all-masked case |
| **Sparse Relationships** | Zero/empty relationship graphs |
| **Permutation Invariance** | Piece reordering with consistent graph permutation |
| **NaN/Inf Propagation** | No NaN/Inf in forward or backward |
| **Component Tests** | Individual SIMLayer, RelationshipEncoder |
| **CUDA** | Forward/backward on GPU (if available) |

**Do not weaken tests to make them pass.** If tests fail, the implementation is incorrect.

---

## Current Limitations (SIM-0.1)

| Limitation | Status |
|------------|--------|
| No chess-aware relationship generation | Planned for SIM-0.2 |
| No training loop or dataset | Later milestone |
| No FEN parsing or position encoding | Later milestone |
| No Stockfish supervision | Later milestone |
| No incremental/NNUE-style updates | Not planned (different paradigm) |
| No C++ inference engine | Later milestone |
| No UCI/BCI integration | Separate components |
| Untrained random weights | By design for prototype |

---

## Future Research Milestones

| Milestone | Focus |
|-----------|-------|
| **SIM-0.2** | Chess-aware relationship descriptor generation |
| **SIM-0.3** | Training pipeline with Stockfish evaluations |
| **SIM-0.4** | Architectural search: dimension scaling, block depth |
| **SIM-0.5** | Integration with Alpine search (UCI/BCI) |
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
├── Tests/
│   ├── test_saphnet_sim.py # Comprehensive test suite
│   └── __init__.py
└── README.md               # This file
```

---

## License

Part of the Alpine Chess Engine project. Experimental research code.

---

## Disclaimer

> **This is an experimental prototype (SIM-0.1).**
>
> - The model does **not** understand chess.
> - The output scalar is **not** a meaningful evaluation.
> - Relationship tensors are **placeholders**, not chess features.
> - No training has been performed.
> - Playing strength: **zero**.
>
> The sole purpose of this prototype is to verify architectural executability: forward pass, backward pass, gradient flow, masking correctness, and permutation invariance.