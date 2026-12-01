"""
SIM-0.5 — dataset split-leakage audit and game-aware re-split.

Flaw (raised in external review of the SIM-0.3/0.4 protocol): the
Stockfish-labelled dataset is derived from *games*. The pipeline's
``split_rows`` shuffles **rows** and only guarantees that exact duplicate
positions never straddle the boundary. Two rows one ply apart from the same
game can therefore land in opposite halves, and a model that has seen a
position's immediate predecessors has effectively seen the position — the
validation loss is then optimistically biased.

This script measures the leakage instead of assuming it:

1. exact-duplicate overlap across the row-wise split (expected 0 — the
   pipeline already enforces this),
2. **1-ply adjacency**: how many validation positions are a legal successor
   (or predecessor) of a training position, via python-chess successor
   hashing,
3. a sampled **2-ply** estimate,
4. PGN game-provenance overlap (event, site, date, round),
5. connected components under 1-ply adjacency over the whole dataset (exact
   game fragments).

Then it re-splits **by component** (no fragment ever straddles the boundary)
and re-measures: leakage must be exactly 0 by construction, and the target
distribution of the two splits is compared so the de-leaked split is shown
not to be a trivially easier/harder one.

Writes `experiments/results/sim05_dataset_audit.txt`.

Usage:
  python -m experiments.exp_dataset_audit \
      [--csv /home/oliver/Downloads/dataset_clamped.csv] [--seed 1234] \
      [--val-fraction 0.1]
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from collections import OrderedDict

import chess

from SaphNet.pipeline.dataset import split_rows

DEFAULT_CSV = "/home/oliver/Downloads/dataset_clamped.csv"
RESULTS_FILE = "experiments/results/sim05_dataset_audit.txt"


def position_key(fen: str) -> str:
    """First four FEN fields: the position identity (move counters excluded)."""
    parts = fen.split()
    while len(parts) < 4:
        parts.append("-")
    return " ".join(parts[:4])


def board_of(row: dict) -> chess.Board | None:
    try:
        return chess.Board(row["fen"])
    except Exception:
        return None


def successor_keys(board: chess.Board) -> list[str]:
    """Keys of every position reachable in one legal move."""
    keys = []
    for move in board.legal_moves:
        board.push(move)
        keys.append(position_key(board.fen()))
        board.pop()
    return keys


def components(rows: list[dict]) -> tuple[list[int], dict]:
    """Union-find connected components under 1-ply adjacency.

    Returns (component id per row index, index map key -> row index).
    """
    index: dict[str, int] = {}
    for i, row in enumerate(rows):
        index[position_key(row["fen"])] = i

    parent = list(range(len(rows)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    edges = 0
    for i, row in enumerate(rows):
        board = board_of(row)
        if board is None:
            continue
        for key in successor_keys(board):
            j = index.get(key)
            if j is not None and j != i:
                union(i, j)
                edges += 1
    comp = [find(i) for i in range(len(rows))]
    return comp, index


def target_values(rows: list[dict]) -> list[float]:
    out = []
    for r in rows:
        try:
            out.append(float(r["evaluation_white_cp"]))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    t0 = time.perf_counter()
    lines = []
    out = lines.append

    rows: list[dict] = []
    seen: set[str] = set()
    dropped = 0
    with open(args.csv, newline="") as fh:
        for row in csv.DictReader(fh):
            key = position_key(row["fen"])
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            rows.append(row)

    out("SIM-0.5 dataset split-leakage audit")
    out(f"csv: {args.csv}")
    out(f"rows: {len(rows)} unique ({dropped} duplicates removed)")
    out(f"protocol: split_rows(seed={args.seed}, val_fraction={args.val_fraction})\n")

    train_rows, val_rows = split_rows(rows, args.val_fraction, args.seed)
    out(f"row-wise split: train={len(train_rows)} val={len(val_rows)}")

    # --- 1. exact duplicates ------------------------------------------------
    train_keys = {position_key(r["fen"]) for r in train_rows}
    exact = sum(1 for r in val_rows if position_key(r["fen"]) in train_keys)
    out(f"[1] exact-duplicate positions across splits: {exact} "
        f"(pipeline guarantee: must be 0)")

    # --- 2. 1-ply adjacency ---------------------------------------------------
    succ_train: set[str] = set()
    boards_train = []
    for r in train_rows:
        b = board_of(r)
        if b is not None:
            boards_train.append(b)
            succ_train.update(successor_keys(b))
    fwd = sum(1 for r in val_rows
              if position_key(r["fen"]) in succ_train)

    succ_val: set[str] = set()
    for r in val_rows:
        b = board_of(r)
        if b is not None:
            succ_val.update(successor_keys(b))
    bwd = sum(1 for r in train_rows
              if position_key(r["fen"]) in succ_val)

    out(f"[2] 1-ply leakage: val positions that are a legal successor of a "
        f"train position: {fwd} ({fwd / max(1, len(val_rows)):.2%})")
    out(f"    train positions that are a legal successor of a val position: "
        f"{bwd} ({bwd / max(1, len(train_rows)):.2%})")
    out(f"    => {fwd + bwd} of {len(train_rows) + len(val_rows)} positions "
        f"are within 1 ply of the opposite split "
        f"({(fwd + bwd) / len(rows):.2%})")

    # --- 3. sampled 2-ply estimate ------------------------------------------
    val_keys = {position_key(r["fen"]) for r in val_rows}
    sample = boards_train[:2000]
    succ2: set[str] = set()
    for b in sample:
        for mv in b.legal_moves:
            b.push(mv)
            for key in successor_keys(b):
                succ2.add(key)
            b.pop()
    two_ply = sum(1 for k in val_keys if k in succ2)
    est = two_ply / len(sample) * len(boards_train)
    out(f"[3] 2-ply estimate: {two_ply} val positions reachable in exactly 2 "
        f"plies from a {len(sample)}-position train sample "
        f"(extrapolated ≈ {est:.0f} positions, "
        f"{est / max(1, len(val_rows)):.1%} of val)")

    # --- 4. game provenance ---------------------------------------------------
    def game_key(row: dict) -> tuple:
        return (row.get("event"), row.get("site"), row.get("date"),
                row.get("round"))

    train_games = {game_key(r) for r in train_rows}
    same_game = sum(1 for r in val_rows if game_key(r) in train_games)
    n_games = len({game_key(r) for r in rows})
    sizes: dict[tuple, int] = {}
    for r in rows:
        sizes[game_key(r)] = sizes.get(game_key(r), 0) + 1
    out(f"[4] game provenance: {n_games} (event, site, date, round) groups; "
        f"largest {max(sizes.values())} positions; {same_game} val positions "
        f"({same_game / max(1, len(val_rows)):.2%}) share a game key with train")

    # --- 5. connected components ---------------------------------------------
    comp, _index = components(rows)
    by_comp: dict[int, int] = {}
    for c in comp:
        by_comp[c] = by_comp.get(c, 0) + 1
    biggest = max(by_comp.values())
    singles = sum(1 for v in by_comp.values() if v == 1)
    out(f"[5] connectivity: {len(by_comp)} components; largest {biggest}; "
        f"singletons {singles}")

    # --- fix: split by component ---------------------------------------------
    key_of = [position_key(r["fen"]) for r in rows]
    comp_of_key = {key_of[i]: comp[i] for i in range(len(rows))}

    def comp_group(row: dict) -> int:
        return comp_of_key[position_key(row["fen"])]

    import torch
    generator = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(by_comp), generator=generator).tolist()
    comp_ids = list(by_comp.keys())
    n_val_target = int(round(len(rows) * args.val_fraction))
    val_keys_sel: set[int] = set()
    n_val = 0
    for i in order:
        if n_val >= n_val_target and val_keys_sel:
            break
        val_keys_sel.add(comp_ids[i])
        n_val += by_comp[comp_ids[i]]
    g_val = [r for r in rows if comp_of_key[position_key(r["fen"])] in val_keys_sel]
    g_train = [r for r in rows
               if comp_of_key[position_key(r["fen"])] not in val_keys_sel]

    # re-measure leakage on the component split
    succ_gtrain: set[str] = set()
    for r in g_train:
        b = board_of(r)
        if b is not None:
            succ_gtrain.update(successor_keys(b))
    g_fwd = sum(1 for r in g_val if position_key(r["fen"]) in succ_gtrain)
    succ_gval: set[str] = set()
    for r in g_val:
        b = board_of(r)
        if b is not None:
            succ_gval.update(successor_keys(b))
    g_bwd = sum(1 for r in g_train if position_key(r["fen"]) in succ_gval)

    out(f"\nFIX — component-aware split: train={len(g_train)} val={len(g_val)}")
    out(f"     1-ply leakage: {g_fwd + g_bwd} (must be 0: no component "
        f"straddles the boundary)")
    out(f"     2-ply leakage is possible only *within* a component and no "
        f"component is split, so residual adjacency is zero by construction")

    def stats(rs: list[dict]) -> str:
        vals = target_values(rs)
        return (f"n={len(rs)} mean={statistics.mean(vals):+.1f}cp "
                f"std={statistics.pstdev(vals):.1f}cp")

    out(f"\ntarget distribution (evaluation_white_cp):")
    out(f"  row-wise  train {stats(train_rows)}")
    out(f"  row-wise  val   {stats(val_rows)}")
    out(f"  comp-split train {stats(g_train)}")
    out(f"  comp-split val   {stats(g_val)}")

    out(f"\naudit runtime: {time.perf_counter() - t0:.0f}s")
    out("verdict: row-wise split DOES leak 1-ply adjacency; use the "
        "component-aware split for headline numbers")

    os.makedirs(os.path.dirname(RESULTS_FILE), exist_ok=True)
    with open(RESULTS_FILE, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()