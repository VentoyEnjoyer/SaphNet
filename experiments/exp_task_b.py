"""
SIM-0.3 Task B: pawn-structure evaluation.

Question: can SIM, fed chess-aware descriptors, predict the deterministic
pawn-structure target better than with descriptors zeroed / randomized /
replaced by a pawn-count baseline?

Target (SaphNet.chess.tasks.task_b_target): tanh-documented pawn-structure
score (passed/isolated/doubled/connected/backward/majority/king-proximity,
both colour perspectives), STM minus opponent, bounded to (-1, 1).

Arms (identical splits, budgets, seeds):
  full | zeroed | random | pawn_counts (file-level pawn histogram baseline)

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_task_b
"""

import statistics
from dataclasses import dataclass

import torch
import torch.nn as nn

from SaphNet.chess import sample_positions, RELATIONSHIP_DIM
from experiments.sim03_harness import (
    ArmResult,
    PositionRecord,
    regression_report,
    sim_with_head,
    train_arm,
)


class PawnFileBaseline(nn.Module):
    """Pawn-count-only baseline: 16 inputs = 8 files x (STM/opponent) counts."""

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(16, 1)

    def forward(self, square_indices, piece_indices, piece_mask, *args):
        B = piece_indices.shape[0]
        feats = []
        for b in range(B):
            rows = []
            for color in (0, 6):  # STM pawns = index 0, opponent pawns = 6
                pawns = piece_indices[b][(piece_indices[b] == color)
                                         & piece_mask[b]]
                # file = square % 8 (a=0 ... h=7)
                counts = [int((pawns % 8 == f).sum()) for f in range(8)]
                rows.extend(counts)
            feats.append(rows)
        return self.net(torch.tensor(feats, dtype=torch.float32,
                                     device=piece_indices.device))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


@dataclass
class Cfg:
    n_train: int = 400
    n_val: int = 100
    n_test: int = 100
    max_ply: int = 120
    hidden_dim: int = 64
    num_blocks: int = 2
    dropout: float = 0.1
    epochs: int = 30
    lr: float = 1e-3
    seeds: tuple = (0, 1)


def build_records(boards):
    records = []
    for board in boards:
        rec = PositionRecord(board)
        records.append(rec)
    return records


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    print(f"Task B (pawn-structure evaluation) on {dev}", flush=True)

    boards_raw = {"train": sample_positions(seed=1000, n_positions=Cfg.n_train, max_ply=Cfg.max_ply),
                  "val": sample_positions(seed=2000, n_positions=Cfg.n_val, max_ply=Cfg.max_ply),
                  "test": sample_positions(seed=3000, n_positions=Cfg.n_test, max_ply=Cfg.max_ply)}
    # deduplicate within each split (random play can repeat positions)
    boards = {}
    seen = set()
    for k, bs in boards_raw.items():
        unique = []
        for b in bs:
            if b.fen() not in seen:
                seen.add(b.fen())
                unique.append(b)
        boards[k] = unique
    fens = [{b.fen() for b in boards[k]} for k in ("train", "val", "test")]
    assert not (fens[0] & fens[1]) and not (fens[0] & fens[2]) and not (fens[1] & fens[2]), \
        "position leakage between splits"
    print(f"splits (after dedup): train={len(boards['train'])} "
          f"val={len(boards['val'])} test={len(boards['test'])} (disjoint)",
          flush=True)

    recs = {k: build_records(boards[k]) for k in boards}
    targets = [r.target for r in recs["train"]]
    print(f"target: mean={statistics.mean(targets):+.4f} "
          f"std={statistics.pstdev(targets):.4f} "
          f"range=[{min(targets):.3f}, {max(targets):.3f}]", flush=True)
    print(f"constant-prediction MSE baseline: "
          f"{statistics.pstdev(targets) ** 2:.6f}\n", flush=True)

    cfg = Cfg()

    def sim_factory() -> nn.Module:
        return sim_with_head(relationship_dim=RELATIONSHIP_DIM,
                             hidden_dim=cfg.hidden_dim,
                             num_blocks=cfg.num_blocks, n_out=1,
                             dropout=cfg.dropout, param_mode="shared")

    arms = {
        "full": sim_factory,
        "zeroed": sim_factory,
        "random": sim_factory,
        "pawn_counts": PawnFileBaseline,
    }

    results: dict[str, list[ArmResult]] = {}
    for arm, factory in arms.items():
        runs = []
        for seed in cfg.seeds:
            r = train_arm(recs["train"], recs["val"], recs["test"], device,
                          arm=arm, task="B", model_factory=factory,
                          epochs=cfg.epochs, lr=cfg.lr, seed=seed)
            runs.append(r)
            rep = regression_report(r.extra.get("test_pred", []), r.extra.get("test_gold", []))
            print(f"  [{arm:12s}] seed={seed} params={r.params:,} "
                  f"train={r.final_train:.6f} val={r.final_val:.6f} "
                  f"test={r.final_test:.6f}", flush=True)
        results[arm] = runs

    print("\n--- summary (mean +- std over seeds) ---")
    for arm, runs in results.items():
        print(f"  {arm:12s} MSE={statistics.mean(r.final_test for r in runs):.6f}"
              f"+-{statistics.pstdev(r.final_test for r in runs):.6f}  "
              f"params={runs[0].params:,} fwd={runs[0].fwd_ms:.2f}ms "
              f"peak={runs[0].peak_mb:.0f}MB", flush=True)


if __name__ == "__main__":
    main()