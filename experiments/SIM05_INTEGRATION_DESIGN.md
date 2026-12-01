# SIM-0.5 — Inference & Engine Integration Design

**Scope:** requirements and design for later engine integration. **No UCI or
ACI implementation in SIM-0.5.**

This document records what a future caller (Alpine search) needs from
SaphNet, based on the *existing* implementation as measured in the SIM-0.4/
0.5 runs.

---

## 1. Current inference path (already available)

```
SaphNet.chess.relationships.build_relationship_tensors_from_board(board)
   -> RelationshipTensors (7 tensors, unbatched)
SaphNetSIM.forward(...)
   -> [1, 1] scalar in pawn-like units (whatever the training target used)
```

Available today:

| capability | status | notes |
|------------|--------|-------|
| single-position inference | ✅ | `build_relationship_tensors_from_board` + forward |
| batch inference | ✅ | `SaphNet.chess.dataset.build_inputs([boards])` then forward |
| FEN → features | ✅ | python-chess; ~2 ms/position (CPU) |
| CPU inference | ✅ | full parity with CUDA (tensor equality is asserted in tests) |
| GPU inference | ✅ | ~1.6 ms/position at batch 8 (SIM-0.2 benchmark) |
| model serialization | ⚠️ basic | checkpoint `.pt` (dict with model_state/config); no ONNX export |
| stable loading API | ⚠️ partial | `scripts` load weights; no versioned public API yet |

## 2. Gaps that must be closed before engine integration

| gap | why it matters | recommended approach |
|-----|----------------|----------------------|
| **Inference-only package** | an engine must not import the training package | extract `SaphNet/chess/relationships.py` + `SaphNet/training/saphnet_sim.py` into an inference module with no python-chess *training* dependency... note: python-chess is already required for feature generation, so the dependency remains. Provide `saphnet_infer.py` exposing `load(path) -> eval_fn(board) -> float`. |
| **Descriptor precomputation** | search touches the same positions repeatedly | FEN → descriptor cache on disk (the `RelationshipCache` pattern already used in training); for search, the *incremental* update path (only recomputing changed relationships) is the real win — that is a SIM-0.5+ research item, not a SIM-0.2 change. |
| **Batched search inference** | a search node needs one evaluation per position | latency is dominated by descriptor generation (~2 ms), not the forward (~1.6 ms at batch 8). Batching across sibling nodes (e.g. root move candidates) is the correct optimization. |
| **C++ inference** | CPU search needs C++ | requires: weight export (ONNX or raw), LayerNorm/Linear/matmul implementation, and a C++ descriptor generator for the 37 channels. Out of scope for SIM-0.5; design constraint recorded. |
| **Output scaling contract** | search needs to know what the scalar means | the current head is an unbounded linear scalar in *training-target units* (pawn-like for the Stockfish target). The engine contract must be "predicted evaluation in pawns, side-to-move perspective" — which requires retraining with the STM target and asserting it in tests. |
| **Numerical consistency** | CPU vs GPU drift | current weights are small (91K–94K params); double-check CPU/CUDA parity after quantization work. |

## 3. Proposed inference API (for SIM-0.6+)

```python
from saphnet_infer import SaphNetEvaluator

ev = SaphNetEvaluator.from_checkpoint("best.pt")   # rebuilds config + weights
score = ev.evaluate_board(board: chess.Board) -> float  # pawns, side to move
scores = ev.evaluate_batch(boards: list[chess.Board]) -> list[float]
```

Requirements to satisfy before freezing this API:
1. A `model_version` field in checkpoints (SIM-0.2 vs later).
2. Target-units metadata in checkpoints (`target_units: "pawns"`,
   `perspective: "side_to_move"`).
3. `evaluate_board` latency budget: < 5 ms on CPU (dominated by descriptor
   generation today; measurable with the existing benchmark).
4. A test asserting `evaluate_board` equals a direct forward pass on the same
   board (no double-conversion).

## 4. Non-goals

- No UCI protocol.
- No ACI protocol (the engine's Alpine Chess Interface).
- No search integration.
- No NNUE-style incremental updates.
- No C++ implementation.

## 5. Measured numbers this design relies on

| measurement | value | source |
|-------------|-------|--------|
| descriptor generation (CPU) | ~2.0 ms/position | `experiments/bench_chess.py` |
| SIM-0.2 forward (CUDA, batch 8) | ~1.6 ms/position | `experiments/results/bench_chess.txt` |
| descriptor bytes/position | 1.36 MB float32 | `experiments/bench_chess.py` |
| model size | 94,529 params (~365 KB fp32) | parameter inventory |
| CPU/CUDA parity | asserted bitwise in tests | `Tests/test_chess_relationships.py` |