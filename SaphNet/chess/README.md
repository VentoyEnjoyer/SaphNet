# SaphNet Chess-Aware Relationship Generation (SIM-0.2)

This package derives **real chess-board relationships** for SIM from actual
positions via [python-chess](https://python-chess.readthedocs.io/). It is a
standalone, NN-independent module: every function can be tested without
training or a model.

**It is an experimental prototype. The network it feeds is untrained; no
chess playing strength is claimed anywhere in this package.**

---

## 1. Pipeline

```
chess.Board
   -> compute_position_features()   # python-chess derived per-square/per-piece data
      (_build_from_features)
   -> 4 relationship tensors in SIM's exact input contract
   -> SaphNetSIM.forward(...)
```

Public entry points:

| function | purpose |
|----------|---------|
| `build_relationship_tensors(fen)` | all tensors for one position (FEN) |
| `build_relationship_tensors_from_board(board)` | same, from a `Board` |
| `build_inputs(boards)` | batched `ModelInputs` (splat-compatible with SIM) |
| `build_targets(boards)` | STM-relative material targets, `[B, 1]` |
| `sample_positions(seed, n)` | deterministic random-play positions |
| `RelationshipCache` | FEN-keyed cache (no recompute for repeats) |
| `random_relationship_inputs` / `zeroed_relationship_inputs` | experiment controls |

---

## 2. Output tensor contract

| tensor | shape | dtype | notes |
|--------|-------|-------|-------|
| `square_indices` | `[64]` | long | always identity `0..63` (a1=0 .. h8=63) |
| `piece_indices` | `[32]` | long | STM-relative type `0..11`, `12`=padding |
| `piece_mask` | `[32]` | bool | True = slot holds a real piece |
| `sq_sq_rel` | `[64, 64, 37]` | float32 | subject=square, target=square |
| `sq_pc_rel` | `[64, 32, 37]` | float32 | subject=square, target=piece |
| `pc_sq_rel` | `[32, 64, 37]` | float32 | subject=piece, target=square |
| `pc_pc_rel` | `[32, 32, 37]` | float32 | subject=piece, target=piece |

Batched variants insert a leading `B` axis.

**All descriptors are STM-relative** (colour class 0 = the side to move,
class 1 = the opponent), matching the intended side-to-move evaluation
perspective.

### Piece type indices (STM-relative)

| index | meaning | index | meaning |
|-------|---------|-------|---------|
| 0 | STM pawn | 6 | opponent pawn |
| 1 | STM knight | 7 | opponent knight |
| 2 | STM bishop | 8 | opponent bishop |
| 3 | STM rook | 9 | opponent rook |
| 4 | STM queen | 10 | opponent queen |
| 5 | STM king | 11 | opponent king |
| 12 | padding (unused slot) | | |

Slot assignment is **canonical and deterministic**: slots 0..n-1 are filled
in `(square index)` order; the remaining slots get `piece_index=12`,
`piece_mask=False`, and their relationship rows/columns are multiplied to
zero.

---

## 3. Relationship descriptor channels (R = 37)

The four relationship tensors share one channel layout so SIM's shared
`RelationshipEncoder` sees consistent semantics in every pathway.
`subj_sq` = subject's square, `tgt_sq` = target's square.

| ch | name | type | meaning |
|----|------|------|---------|
| 0 | `tgt_occ_stm` | 0/1 | target occupied by an STM piece |
| 1 | `tgt_occ_opp` | 0/1 | target occupied by an opponent piece |
| 2 | `subj_attacks_tgt` | 0/1 | piece on `subj_sq` attacks `tgt_sq` (geometric) |
| 3 | `tgt_attacks_subj` | 0/1 | piece on `tgt_sq` attacks `subj_sq` (geometric) |
| 4 | `pawn_attack` | 0/1 | that attack comes from a pawn |
| 5 | `knight_attack` | 0/1 | that attack comes from a knight |
| 6 | `slider_attack` | 0/1 | that attack comes from a slider (B/R/Q on a ray) |
| 7 | `defended` | 0/1 | `tgt_sq` defended by occupant of `subj_sq` (attack + same class) |
| 8 | `same_color_class` | 0/1 | both occupants STM, or both opponent |
| 9 | `same_rank` | 0/1 | shares a rank |
| 10 | `same_file` | 0/1 | shares a file |
| 11 | `same_diag` | 0/1 | shares a diagonal |
| 12 | `adjacent` | 0/1 | Chebyshev distance 1 |
| 13 | `knight_rel` | 0/1 | file/rank offsets (1,2) or (2,1) |
| 14 | `chebyshev_dist` | 0..1 | Chebyshev distance / 7 |
| 15 | `n_opp_attackers_tgt` | 0..1 | opponent attackers of `tgt_sq`, / 8 |
| 16 | `n_stm_attackers_tgt` | 0..1 | STM attackers of `tgt_sq`, / 8 |
| 17 | `n_defenders_tgt` | 0..1 | defenders of `tgt_sq`'s occupant, / 8 |
| 18 | `n_stm_attackers_subj` | 0..1 | STM attackers of `subj_sq`, / 8 |
| 19 | `passed_pawn` | 0/1 | STM pawn there is passed |
| 20 | `isolated_pawn` | 0/1 | STM pawn there is isolated |
| 21 | `doubled_pawn` | 0/1 | STM pawn there is doubled |
| 22 | `connected_pawn` | 0/1 | STM pawn there is connected |
| 23 | `backward_pawn` | 0/1 | STM pawn there is backward (conservative) |
| 24 | `tgt_in_stm_kingzone` | 0/1 | `tgt_sq` inside the STM king's 3x3 zone |
| 25 | `tgt_in_opp_kingzone` | 0/1 | `tgt_sq` inside the opponent king's 3x3 zone |
| 26 | `open_file_to_stm_king` | 0/1 | `tgt_sq` and STM king share a file, ray clear |
| 27 | `open_diag_to_stm_king` | 0/1 | same diagonal, ray clear |
| 28 | `stm_castle_kside` | 0/1 | STM has kingside castling rights (position-global) |
| 29 | `stm_castle_qside` | 0/1 | STM has queenside castling rights (global) |
| 30 | `tgt_central` | 0/1 | `tgt_sq` in the central 4 files / 4 ranks |
| 31 | `contested` | 0/1 | `tgt_sq` controlled by both sides |
| 32 | `opp_passed_pawn` | 0/1 | opponent pawn there is passed |
| 33 | `opp_isolated_pawn` | 0/1 | opponent pawn there is isolated |
| 34 | `opp_doubled_pawn` | 0/1 | opponent pawn there is doubled |
| 35 | `opp_connected_pawn` | 0/1 | opponent pawn there is connected |
| 36 | `opp_backward_pawn` | 0/1 | opponent pawn there is backward |

Both colour classes' pawn structure is described (19-23 and 32-36), because
the opponent's structure is part of the position.

---

## 4. Semantic guarantees (and honest limits)

**Guaranteed (verified against python-chess in the tests):**

- **Attacks are geometric, not legality-based.** A pinned piece attacks the
  squares its rays/geometry cover, including squares it may not legally
  move to. Attack maps are compared square-for-square against
  `Board.attacks` / `Board.attackers` on random real positions (0
  mismatches over ~800k pairs) and on pinned-piece/stalemate edge cases.
- Sliders attack up to **and including** the first blocker (matching
  python-chess); nothing beyond it.
- King attacks are geometric: an enemy king "attacks" squares it can never
  legally occupy.
- Pawn structure uses exact standard definitions (passed = no enemy pawn on
  own/adjacent files ahead; isolated = no friendly pawn on adjacent
  files; doubled = friendly file count >= 2; connected = a friendly pawn
  attacks this pawn's square). Backward pawns use a **conservative**
  definition (advance blocked, no friendly pawn behind, not connected)
  and are documented as such rather than over-claimed.
- Determinism: identical FEN -> bitwise-identical tensors.
- Padding slots carry zero signal in all four tensors.

**Known limits (deliberate, not bugs):**

- Descriptors are **perceptual**: they describe what is on the board, not
  what is legal. Tactical facts (checks, pins) must be inferred from
  combinations (e.g. `subj_attacks_tgt` + king zone), not read directly.
- En passant legality, 50-move clock, and move history are not encoded.
- Castling rights appear only as two position-global flags.
- The chess descriptor generator is ~13 ms/position on CPU — fast enough
  for research-scale data preparation, not for per-move search use.

---

## 5. Memory footprint

Per position, `float32`:

| tensor | bytes |
|--------|-------|
| `sq_sq_rel` | 64*64*37*4 = **606 KB** |
| `sq_pc_rel` | 64*32*37*4 = 303 KB |
| `pc_sq_rel` | 303 KB |
| `pc_pc_rel` | 32*32*37*4 = 152 KB |
| **total/position** | **~1.36 MB** |

A batch of B positions costs `B * 1.36 MB` on GPU. For the 4 GB T600,
`B=64` costs ~87 MB of descriptor tensors (plus SIM's `[B,64,64,d]`
intermediates, which dominate).

---

## 6. Tests

`Tests/test_chess_relationships.py` (58 tests) covers the tensor contract,
occupancy, attack-vs-legality distinction, attack geometry, alignment,
defense counts (compared against python-chess), square control, all five
pawn-structure categories for both colours, king safety and castling,
check/checkmate positions, colour-swap symmetry, determinism, CPU/CUDA
consistency, dataset/batching/cache behaviour, and SIM integration
(forward, gradients, shape mismatch).