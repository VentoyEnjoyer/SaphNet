# SaphNet Training Pipeline

A standalone training system around the **existing** architecture
(`SaphNet.training.saphnet_sim.SaphNetSIM`). Nothing here reimplements or
modifies the model: the pipeline only supplies data, optimisation,
checkpointing, metrics and a CLI. Architecture contracts (relationship
transposes, gate masking, gate-sum degree normalization, piece masking,
synchronous updates, pooling, evaluation head, initialization) are untouched
and are pinned by the test suite.

```
SaphNet/pipeline/
├── __init__.py       # package exports
├── __main__.py       # `python -m SaphNet.pipeline`
├── config.py         # ModelConfig (architecture) + TrainConfig (I/O)
├── dataset.py        # CSV loading, filtering, splitting, descriptor cache
├── engine.py         # train/validate one epoch, OOM back-off, loss/optimizer
├── metrics.py        # MAE/RMSE/mean/max-error (+ centipawn equivalents)
├── checkpoint.py     # atomic save/load, resume
├── train.py          # run orchestration, logging, run directory
├── evaluate.py       # held-out evaluation + predictions dump
└── cli.py            # argparse CLI (train / evaluate / info)
```

## 1. Model

Constructed **only** as `SaphNetSIM(SaphNetSIMConfig(**ModelConfig()))`.
The chess defaults (the mandated SIM-0.2 settings) are:

| field | value |
|-------|-------|
| `num_square_tokens` | 64 |
| `num_piece_tokens` | 32 |
| `n_piece_types` | 12 |
| `hidden_dim` | 64 |
| `relationship_dim` | **37** (chess-aware descriptors) |
| `num_sim_blocks` | 2 |
| `dropout` | 0.1 |
| `param_mode` | `shared` |
| `degree_mode` | `gate_sum` |
| `use_bias` | `False` |
| `residual` | `post_ln` |
| `piece_self` | `True` |

→ **94,529 trainable parameters** (asserted in `Tests/test_training_pipeline.py`).
A bare `SIMLayer` is never used as the model.

## 2. Dataset and target semantics

**Target** = `evaluation_white_cp / 100.0`

* `evaluation_white_cp` is Stockfish centipawns from **White's** point of view,
  so White-favourable positions are positive and Black-favourable negative,
  independent of side to move.
* The units of the target and of every reported metric are therefore
  **pawn-like** (queen ≈ 9, rook ≈ 5); centipawn equivalents are reported
  alongside (×100).
* The side-to-move column `evaluation_stm_cp` is **deliberately not used**.
* In `dataset_clamped.csv` the centipawn column is clamped to ±1500 and the
  1,118 mate positions carry that clamped value (their `evaluation_mate` /
  `evaluation_stm_cp` sentinel columns are ignored), so no separate mate
  handling is required.

**Position identity** = the first four FEN fields (board, side to move,
castling rights, en passant) — move clocks are ignored, so positions differing
only in clocks are duplicates and are removed before splitting.

**Splitting**: deterministic shuffle (seeded torch generator) into
train/validation, asserted disjoint by position key. An empty split raises a
`ValueError` instead of proceeding silently.

**Descriptors** are produced by the existing frontend
(`SaphNet.chess.relationships.build_relationship_tensors_from_board`), batched
by `SaphNet.chess.dataset.build_inputs`-compatible code, and cached
FEN-keyed in memory or on disk (`--no-cache`, `--cache-dir`). No descriptor
format is reinvented.

## 3. Quick start

```bash
# inspect the dataset (no training)
python -m SaphNet.pipeline info

# train (defaults: 1 epoch, batch 8, CPU)
python -m SaphNet.pipeline train \
  --dataset /home/oliver/Downloads/dataset_clamped.csv \
  --output-dir runs/sim02-baseline \
  --epochs 10 --batch-size 8 --device cuda

# resume
python -m SaphNet.pipeline train \
  --dataset /home/oliver/Downloads/dataset_clamped.csv \
  --output-dir runs/sim02-baseline \
  --resume runs/sim02-baseline/latest.pt

# evaluate the best checkpoint on the held-out split
python -m SaphNet.pipeline evaluate \
  --checkpoint runs/sim02-baseline/best.pt
```

## 4. CLI reference

`python -m SaphNet.pipeline --help` lists all subcommands; `--help` on each
subcommand lists every flag with its default. Highlights:

| flag | default | notes |
|------|---------|-------|
| `--dataset` | `dataset_clamped.csv` | must contain `fen` and `evaluation_white_cp` |
| `--limit` | all | cap positions after filtering (smoke tests) |
| `--val-fraction` | 0.1 | held-out fraction |
| `--seed` | 1234 | controls the split (and any ordering) |
| `--epochs` | 1 | |
| `--batch-size` | 8 | conservative for the 4 GB T600 |
| `--lr` | 3e-4 | AdamW |
| `--weight-decay` | 0.01 | AdamW |
| `--grad-clip` | 1.0 | 0 disables |
| `--grad-accum` | 1 | effective batch = batch-size × accum |
| `--loss` | smoothl1 | or `mse` |
| `--device` | auto | `cpu` forces CPU |
| `--amp` | off | mixed precision is **off** until numerical stability is verified |
| `--no-cache` / `--cache-dir` | cache on, memory | descriptor caching |
| `--resume` | none | resume from a `.pt` |
| `--relationship-dim` | 37 | must match the descriptor width |
| `--param-mode`, `--degree-mode`, `--use-bias`, `--no-self-loops`, `--blocks`, `--hidden-dim`, `--dropout` | SIM-0.1.1 defaults | architecture overrides for experiments |

## 5. What a run writes

```
<output-dir>/
├── config.json             # model + training config, split info, target semantics
├── metrics.csv             # per-epoch train/val metrics
├── train.log               # timestamped log
├── latest.pt               # after every epoch (atomic write)
├── best.pt                 # whenever validation improves
├── final.pt                # after the last epoch
└── final_summary.json      # best val loss, throughput, device, parameters
```

`evaluate` additionally writes `predictions.csv` (`fen, position_key, target,
prediction, error`) and `evaluation_report.json`.

A checkpoint contains model state, optimizer state, epoch, global step, best
validation loss, model config, training config, seed and metrics — everything
needed to resume exactly. Writes are atomic (temp file + `os.replace`), so an
interrupted write cannot corrupt the previous checkpoint.

## 6. Metrics

Reported for train and validation: mean loss, MAE, RMSE, mean prediction,
mean target, maximum absolute error — all in **pawn-like units**, with
centipawn equivalents. These are supervised-regression metrics against
Stockfish labels: **they are not a measure of playing strength**, and nothing
here measures how well the network plays chess.

## 7. Memory and performance (NVIDIA T600 Laptop, 4 GB)

Measured with the default configuration (94,529 params, R=37, 2 blocks):

| measurement | value |
|-------------|-------|
| descriptor bytes/position | 1.36 MB (CPU or GPU) |
| peak VRAM, training step, B=8 | **269 MB** |
| peak VRAM, evaluation forward, B=8 | 65 MB |
| fwd+bwd latency, B=8 (pre-resident) | ~31 ms/batch (~3.9 ms/position) |
| end-to-end throughput incl. CPU descriptor generation | ~87 positions/s (B=8, B=200 smoke run) |

Descriptors are generated lazily on CPU (~2 ms/position) and moved to the
device per batch; that cost dominates the end-to-end throughput, not the
GPU. If training ever hits OOM the engine halves the batch (down to size 1)
before skipping a sample, and clears the CUDA cache only when OOM actually
occurs.

## 8. Limitations

* The pipeline optimises against ** Stockfish evaluations**, which are labels,
  not ground truth; the model's output is an untrained-normalized scalar and
  no claim of chess strength is made or implied.
* Descriptor generation is single-process Python (python-chess); a
  multi-worker or on-disk precomputed cache is the obvious next step for
  faster epochs.
* `--amp` is intentionally disabled by default.
* Mate positions are folded into the ±15.00 pawn clamp rather than modelled
  separately (documented choice; revisit if mate handling matters).

## 9. Tests

`Tests/test_training_pipeline.py` (48 tests, CPU-only, tiny fixtures) covers
CSV parsing/filtering, target scaling and White perspective, the seven input
tensors, `relationship_dim=37`, split determinism and duplicate prevention,
one training step, one validation step (asserting parameters are unchanged),
checkpoint save/load and resume, CPU execution and the 94,529-parameter
count.

Run everything:

```bash
python -m pytest Tests/ -q
```