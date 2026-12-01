"""
Chess-aware dataset for the SaphNet training pipeline.

Responsibilities:

* load the cleaned Stockfish CSV (`fen`, `evaluation_white_cp`, ...),
* filter/validate rows (invalid FENs, missing or unparsable targets) and
  report statistics,
* reduce each position to its identity (first four FEN fields),
* produce deterministic train/validation splits with no duplicate positions,
* convert positions into the seven model input tensors **via the existing
  chess frontend** (``SaphNet.chess.relationships`` /
  ``SaphNet.chess.dataset.build_inputs``), with configurable caching,
* expose the target ``evaluation_white_cp / 100.0`` (pawn-like units,
  White's perspective).

The target unit is documented in the README and in the run's ``config.json``:
``evaluation_white_cp`` is centipawns from **White's** point of view, so the
pipeline target is ``white_cp / 100`` — White-positive stays positive. The
side-to-move column is deliberately NOT used (see ``evaluation_stm_cp`` in
the CSV).
"""

from __future__ import annotations

import csv
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterator

import chess
import torch
from torch.utils.data import Dataset

from SaphNet.chess.dataset import ModelInputs, build_inputs
from SaphNet.chess.relationships import build_relationship_tensors_from_board
from SaphNet.pipeline.config import POSITION_KEY_FIELDS, TrainConfig


# ---------------------------------------------------------------------------
# Row loading / filtering
# ---------------------------------------------------------------------------

@dataclass
class LoadStats:
    """Filtering statistics recorded in the run's config.json."""

    total_rows: int = 0
    kept: int = 0
    dropped_missing_fen: int = 0
    dropped_invalid_fen: int = 0
    dropped_missing_target: int = 0
    dropped_bad_target: int = 0
    dropped_duplicate_position: int = 0
    target_min: float | None = None
    target_max: float | None = None
    target_mean: float | None = None
    target_std: float | None = None

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def position_key(fen: str) -> str:
    """First four FEN fields: board, side to move, castling, en-passant."""
    return " ".join(fen.split()[:POSITION_KEY_FIELDS])


def load_dataset_rows(path: str, *, target_column: str = "evaluation_white_cp",
                      fen_column: str = "fen", dedupe: bool = True,
                      verbose: bool = True) -> tuple[list[dict], LoadStats]:
    """
    Read the CSV and return validated rows plus filtering statistics.

    Each row dict holds ``fen`` (str), ``white_cp`` (int) and
    ``position_key`` (str).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"dataset not found: {path}")

    stats = LoadStats()
    seen_keys: set[str] = set()
    rows: list[dict] = []

    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        missing_cols = [c for c in (fen_column, target_column) if c not in reader.fieldnames]
        if missing_cols:
            raise ValueError(
                f"dataset {path} is missing required column(s): {missing_cols}; "
                f"available columns: {reader.fieldnames}")

        for raw in reader:
            stats.total_rows += 1
            fen = (raw.get(fen_column) or "").strip()
            if not fen:
                stats.dropped_missing_fen += 1
                continue
            key = position_key(fen)
            if dedupe:
                if key in seen_keys:
                    stats.dropped_duplicate_position += 1
                    continue
                seen_keys.add(key)

            target_text = (raw.get(target_column) or "").strip()
            if target_text in ("", "None", "nan", "NaN", "null"):
                stats.dropped_missing_target += 1
                continue
            try:
                white_cp = int(float(target_text))
            except ValueError:
                stats.dropped_bad_target += 1
                continue
            try:
                chess.Board(fen)
            except ValueError:
                stats.dropped_invalid_fen += 1
                continue

            row = {"fen": fen, "white_cp": white_cp, "position_key": key}
            # PGN provenance, when present, is carried through so that
            # group-aware splits can keep whole games on one side of the
            # boundary (see group_split_rows).
            for col in ("event", "site", "date", "round"):
                if col in reader.fieldnames:
                    row[col] = (raw.get(col) or "").strip()
            rows.append(row)
            stats.kept += 1

    if rows:
        values = [row["white_cp"] for row in rows]
        stats.target_min = float(min(values))
        stats.target_max = float(max(values))
        stats.target_mean = float(sum(values)) / len(values)
        stats.target_std = float(
            (sum((v - stats.target_mean) ** 2 for v in values) / len(values)) ** 0.5)

    if verbose:
        print(f"[dataset] {path}: kept {stats.kept:,} of {stats.total_rows:,} rows "
              f"(dedup {stats.dropped_duplicate_position:,}, "
              f"missing target {stats.dropped_missing_target:,}, "
              f"bad target {stats.dropped_bad_target:,}, "
              f"invalid fen {stats.dropped_invalid_fen:,})")
        if stats.target_mean is not None:
            print(f"[dataset] target (pawn-like units): min {stats.target_min/100:.2f} "
                  f"max {stats.target_max/100:.2f} mean {stats.target_mean/100:+.4f} "
                  f"std {stats.target_std/100:.4f}")
    return rows, stats


def split_rows(rows: list[dict], val_fraction: float, seed: int
               ) -> tuple[list[dict], list[dict]]:
    """
    Deterministic train/validation split.

    Rows are shuffled with a seeded torch generator (so the same seed always
    yields the same split on the same input), and no position key may appear
    in both halves (callers should pass deduplicated rows; ``dedupe`` is
    applied in :func:`load_dataset_rows`).
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(rows), generator=generator).tolist()
    n_val = int(round(len(rows) * val_fraction))
    if n_val == 0:
        raise ValueError(
            f"validation split would be empty ({len(rows)} rows, val_fraction="
            f"{val_fraction:.4f}); use a larger dataset or a larger val_fraction")
    if len(rows) - n_val == 0:
        raise ValueError(
            f"training split would be empty ({len(rows)} rows, val_fraction="
            f"{val_fraction:.4f}); use a smaller val_fraction")
    val_idx = order[:n_val]
    train_idx = order[n_val:]
    train_rows = [rows[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]

    train_keys = {r["position_key"] for r in train_rows}
    overlap = [r["position_key"] for r in val_rows if r["position_key"] in train_keys]
    if overlap:
        raise RuntimeError(
            f"split leakage: {len(overlap)} position(s) appear in both splits")
    return train_rows, val_rows


def group_split_rows(rows: list[dict], val_fraction: float, seed: int,
                     group_fn=None) -> tuple[list[dict], list[dict]]:
    """
    Group-aware deterministic train/validation split.

    Row-wise shuffling splits *positions*; when positions are drawn from games,
    two rows one ply apart can land in opposite halves, and a model that has
    seen a position's immediate predecessor has effectively seen the position.
    This variant assigns whole **groups** (game-provenance, or any partition
    ``group_fn`` provides) to one side or the other, so no group is ever split
    across the boundary. Groups are shuffled with the same seeded generator
    semantics as :func:`split_rows` and greedily assigned to validation until
    the requested row fraction is reached (deterministic given ``seed``).

    ``group_fn(row)`` must return a hashable group key. Defaults to the PGN
    provenance tuple (event, site, date, round) when those columns exist.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    if not rows:
        raise ValueError("cannot split an empty dataset")

    def default_group(row: dict) -> tuple:
        return (row.get("event"), row.get("site"), row.get("date"),
                row.get("round"))

    key_fn = group_fn or default_group

    groups: "OrderedDict[tuple, list[dict]]" = OrderedDict()
    for row in rows:
        groups.setdefault(key_fn(row), []).append(row)

    generator = torch.Generator().manual_seed(seed)
    keys = list(groups.keys())
    order = torch.randperm(len(keys), generator=generator).tolist()

    n_val_target = int(round(len(rows) * val_fraction))
    val_rows: list[dict] = []
    val_keys: set = set()
    n_val = 0
    for i in order:
        if n_val >= n_val_target and val_keys:
            break
        key = keys[i]
        val_keys.add(key)
        val_rows.extend(groups[key])
        n_val += len(groups[key])
    if not val_rows:
        raise ValueError(
            f"validation split would be empty ({len(rows)} rows, val_fraction="
            f"{val_fraction:.4f}); groups are too coarse for this fraction")
    if n_val == len(rows):
        raise ValueError(
            f"training split would be empty ({len(rows)} rows, val_fraction="
            f"{val_fraction:.4f}); groups are too coarse for this fraction")

    val_ids = {id(r) for r in val_rows}
    train_rows = [r for r in rows if id(r) not in val_ids]

    train_keys = {r["position_key"] for r in train_rows}
    overlap = [r["position_key"] for r in val_rows
               if r["position_key"] in train_keys]
    if overlap:
        raise RuntimeError(
            f"split leakage: {len(overlap)} position(s) appear in both splits")
    return train_rows, val_rows


# ---------------------------------------------------------------------------
# Tensor generation with caching
# ---------------------------------------------------------------------------

class _DescriptorCache:
    """
    FEN-keyed descriptor cache with a BOUNDED in-memory LRU.

    Memory is the hard constraint: each position's descriptors cost ~1.36 MB,
    so caching 45k positions would need ~62 GB. The in-memory backend keeps at
    most ``max_entries`` positions (default 256 ≈ 350 MB) and evicts the
    least-recently-used entry; the disk backend stores one file per position.

    Note that within a single epoch every position is visited exactly once, so
    the cache mainly pays off for repeated runs (disk) or repeated access
    (small in-memory LRU). Full-dataset caching is NOT supported on purpose.
    """

    def __init__(self, mode: str = "memory", cache_dir: str | None = None,
                 max_entries: int = 256) -> None:
        if mode not in ("memory", "disk"):
            raise ValueError(f"unknown cache mode {mode!r}")
        self.mode = mode
        self.cache_dir = cache_dir
        self.max_entries = max(0, int(max_entries))
        self._memory: "OrderedDict[str, object]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evicted = 0
        if mode == "disk":
            if cache_dir is None:
                raise ValueError("disk cache requires cache_dir")
            os.makedirs(cache_dir, exist_ok=True)

    def _disk_path(self, fen: str) -> str:
        import hashlib
        digest = hashlib.sha1(fen.encode()).hexdigest()[:24]
        return os.path.join(self.cache_dir, f"{digest}.npy")

    def _remember(self, fen: str, tensors) -> None:
        if self.max_entries == 0:
            return
        self._memory[fen] = tensors
        self._memory.move_to_end(fen)
        while len(self._memory) > self.max_entries:
            self._memory.popitem(last=False)
            self.evicted += 1

    def get(self, fen: str):
        if self.mode == "memory":
            if fen in self._memory:
                self.hits += 1
                self._memory.move_to_end(fen)
                return self._memory[fen]
            self.misses += 1
            tensors = build_relationship_tensors_from_board(chess.Board(fen))
            self._remember(fen, tensors)
            return tensors

        path = self._disk_path(fen)
        if os.path.exists(path):
            self.hits += 1
            return torch.load(path, weights_only=False)
        self.misses += 1
        tensors = build_relationship_tensors_from_board(chess.Board(fen))
        torch.save(tensors, path)
        return tensors

    def stats(self) -> dict:
        return {"mode": self.mode, "hits": self.hits, "misses": self.misses,
                "evicted": self.evicted, "max_entries": self.max_entries}


class ChessEvalDataset(Dataset):
    """
    Torch dataset returning one sample per position.

    Sample dict keys are exactly the seven model inputs plus ``target``:

        square_indices [64] long, piece_indices [32] long, piece_mask [32] bool,
        sq_sq_rel [64,64,37] float, sq_pc_rel [64,32,37] float,
        pc_sq_rel [32,64,37] float, pc_pc_rel [32,32,37] float,
        target [1] float  (== evaluation_white_cp / 100.0, White's perspective)

    Descriptor generation is lazy (one position at a time) so memory stays
    bounded regardless of dataset size; the cache avoids recomputation.
    """

    def __init__(self, rows: list[dict], *, cache: _DescriptorCache | None = None,
                 limit: int | None = None):
        super().__init__()
        if limit is not None:
            rows = rows[:limit]
        self.rows = rows
        self.cache = cache or _DescriptorCache(mode="memory")
        # Precompute targets; the cache only holds descriptors.
        self.targets = torch.tensor([[r["white_cp"] / 100.0] for r in self.rows],
                                    dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        fen = self.rows[index]["fen"]
        tensors = self.cache.get(fen)
        return {
            "square_indices": tensors.square_indices,
            "piece_indices": tensors.piece_indices,
            "piece_mask": tensors.piece_mask,
            "sq_sq_rel": tensors.sq_sq_rel,
            "sq_pc_rel": tensors.sq_pc_rel,
            "pc_sq_rel": tensors.pc_sq_rel,
            "pc_pc_rel": tensors.pc_pc_rel,
            "target": self.targets[index],
        }


def collate_samples(samples: list[dict]) -> dict:
    """Stack per-sample dicts into a batched dict of tensors."""
    keys = samples[0].keys()
    return {k: torch.stack([s[k] for s in samples]) for k in keys}


def batch_to_device(batch: dict, device, non_blocking: bool = False) -> dict:
    """Move a batch to ``device`` (async when the source tensors are pinned)."""
    return {k: (v.to(device, non_blocking=non_blocking)
                if torch.is_tensor(v) else v) for k, v in batch.items()}


class PrefetchedLoader:
    """
    Batches from ``dataset`` in a background thread, fully overlapped with GPU
    compute.

    Why not ``DataLoader(num_workers=N)``: a batch of chess descriptors is
    ~11 MB, so shipping it through worker pipes costs more than generating it
    (measured: workers were *slower* than serial). A thread in the same process
    hands over tensors by reference with zero copying, and python-chess runs
    while the CUDA kernels hold the GIL.

    This changes only how fast data arrives — the order, batch composition and
    values are identical to a serial loop over the same indices.
    """

    def __init__(self, dataset: ChessEvalDataset, batch_size: int, *,
                 shuffle: bool, seed: int, queue_size: int = 8):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.queue_size = max(1, queue_size)
        self._thread = None
        self._stop = False

    def _indices(self) -> list[int]:
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed)
            return torch.randperm(len(self.dataset), generator=generator).tolist()
        return list(range(len(self.dataset)))

    def _produce(self, out: "queue.Queue") -> None:
        indices = self._indices()
        step = self.batch_size
        try:
            for start in range(0, len(indices), step):
                if self._stop:
                    break
                chunk = indices[start:start + step]
                out.put(collate_samples([self.dataset[i] for i in chunk]))
        except Exception as exc:  # noqa: BLE001 - forwarded to the consumer
            out.put(exc)
        finally:
            out.put(None)

    def __iter__(self) -> Iterator:
        import queue as _queue
        import threading
        queue: "_queue.Queue" = _queue.Queue(maxsize=self.queue_size)
        self._stop = False
        self._thread = threading.Thread(target=self._produce, args=(queue,),
                                        daemon=True)
        self._thread.start()
        remaining = True
        while remaining:
            item = queue.get()
            if item is None or isinstance(item, BaseException):
                remaining = False
                if isinstance(item, BaseException):
                    raise item
            else:
                yield item
        self._thread.join(timeout=5)

    def close(self) -> None:
        self._stop = True


def make_dataloader(dataset: ChessEvalDataset, batch_size: int, shuffle: bool,
                    num_workers: int = 0, pin_memory: bool = False,
                    prefetch_factor: int | None = None
                    ) -> torch.utils.data.DataLoader:
    """
    DataLoader for the pipeline.

    Descriptor generation is CPU-bound (python-chess, ~1.8 ms/position), so
    dataloading is parallelised across workers and the batches are pinned so
    the host->device copy overlaps with GPU compute. None of this changes what
    is trained on, only how fast it arrives:
      * ``num_workers``       - 0 keeps the original serial behaviour;
      * ``pin_memory``        - pinned host memory for async copies;
      * ``prefetch_factor``   - batches queued ahead per worker.

    ``prefetch_factor`` is only valid with ``num_workers > 0``.
    """
    kwargs: dict = {}
    if num_workers > 0 and prefetch_factor is not None:
        kwargs["prefetch_factor"] = max(2, prefetch_factor)
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        collate_fn=collate_samples,
        pin_memory=bool(pin_memory and num_workers >= 0),
        persistent_workers=bool(num_workers > 0),
        **kwargs,
    )


def build_datasets(cfg: TrainConfig, verbose: bool = True
                   ) -> tuple[ChessEvalDataset, ChessEvalDataset, dict]:
    """
    Load the CSV, split it deterministically, and build both datasets.

    Returns ``(train_dataset, val_dataset, info)`` where ``info`` carries the
    load statistics, split sizes and cache settings for the run's config.json.
    """
    rows, stats = load_dataset_rows(
        cfg.dataset, target_column=cfg.target_column, fen_column=cfg.fen_column,
        dedupe=True, verbose=verbose)
    if getattr(cfg, "group_split", False):
        # Group-aware split: no game fragment straddles the boundary.
        # Game provenance (event, site, date, round) is the default group key.
        train_rows, val_rows = group_split_rows(rows, cfg.val_fraction, cfg.seed)
        if verbose:
            print("[split] group-aware split (game provenance groups; "
                  "no group straddles train/val)")
    else:
        train_rows, val_rows = split_rows(rows, cfg.val_fraction, cfg.seed)
    if cfg.limit is not None:
        n_train = min(len(train_rows), cfg.limit)
        n_val = max(1, min(len(val_rows), max(1, cfg.limit // 10))
                    if len(val_rows) else 0)
        train_rows = train_rows[:n_train]
        val_rows = val_rows[:n_val]
        if verbose:
            print(f"[dataset] --limit {cfg.limit}: using {len(train_rows):,} train / "
                  f"{len(val_rows):,} val positions")

    cache_mode = "memory" if cfg.use_cache else "none"
    if cfg.use_cache and cfg.cache_dir:
        cache_mode = "disk"
    if cfg.use_cache:
        train_cache = _DescriptorCache(mode=cache_mode, cache_dir=cfg.cache_dir,
                                        max_entries=cfg.cache_max_entries)
    else:
        # max_entries=0: no retention, no unbounded memory growth
        train_cache = _DescriptorCache(mode="memory", cache_dir=None, max_entries=0)
    val_cache = _DescriptorCache(mode=train_cache.mode, cache_dir=cfg.cache_dir,
                                  max_entries=cfg.cache_max_entries)

    train_ds = ChessEvalDataset(train_rows, cache=train_cache)
    val_ds = ChessEvalDataset(val_rows, cache=val_cache)
    info = {
        "dataset_path": cfg.dataset,
        "load_stats": stats.as_dict(),
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "val_fraction": cfg.val_fraction,
        "split_seed": cfg.seed,
        "group_split": bool(getattr(cfg, "group_split", False)),
        "cache_mode": train_cache.mode,
        "cache_dir": cfg.cache_dir,
    }
    if verbose:
        print(f"[split] seed={cfg.seed} val_fraction={cfg.val_fraction}: "
              f"{len(train_ds):,} train / {len(val_ds):,} val positions")
    return train_ds, val_ds, info


__all__ = [
    "LoadStats", "load_dataset_rows", "position_key", "split_rows",
    "ChessEvalDataset", "collate_samples", "batch_to_device",
    "make_dataloader", "build_datasets",
]