"""
Control experiment: is the synthetic task learnable at all?

If a trivial model (mean-pooled relationship statistics -> MLP) cannot beat
the constant-prediction baseline, the synthetic task is mis-specified and the
SIM variant comparison would be meaningless.

Run: /home/oliver/Alpine-Engine/.venv/bin/python -m experiments.exp_control
"""

import torch
import torch.nn as nn

from experiments.dataset import DatasetConfig, make_dataset


class PooledStatsModel(nn.Module):
    """Mean-pool per-piece / per-square relationship statistics -> MLP.

    Uses the same information available to SIM (piece mask, pc_sq_rel,
    sq_pc_rel) with no message passing.
    """

    def __init__(self, relationship_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(relationship_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, data) -> torch.Tensor:
        # pc_sq_rel: [B, 32, 64, R] -> masked mean over squares -> [B, 32, R]
        pm = data.piece_mask.unsqueeze(-1).unsqueeze(-1).float()  # [B, 32, 1, 1]
        pc_stats = (data.pc_sq_rel * pm).sum(2) / pm.sum(2).clamp(min=1.0)  # [B, 32, R]
        pc_stats = (pc_stats * data.piece_mask.unsqueeze(-1).float()).sum(1) / \
            data.piece_mask.float().sum(1, keepdim=True).clamp(min=1.0)  # [B, R]
        # sq_pc_rel: [B, 64, 32, R] -> masked sum over valid pieces -> mean over
        # squares -> [B, R]
        weights = data.piece_mask.float().unsqueeze(1).unsqueeze(-1)  # [B, 1, 32, 1]
        n_valid = data.piece_mask.float().sum(1).clamp(min=1.0)  # [B]
        sq_stats = (data.sq_pc_rel * weights).sum(2) / n_valid.view(-1, 1, 1)  # [B, 64, R]
        sq_stats = sq_stats.mean(1)  # [B, R]
        return self.net(torch.cat([pc_stats, sq_stats], dim=-1))


def main() -> None:
    dc = DatasetConfig(n_train=256, n_val=64, relationship_dim=6, seed=12345)
    train, val = make_dataset(dc, "train"), make_dataset(dc, "val")
    baseline = val.targets.var(unbiased=False).item()
    print(f"baseline (constant prediction) val MSE = {baseline:.5f}")

    for lr, epochs, wd in [(1e-3, 150, 0.0), (1e-3, 150, 1e-2), (3e-3, 300, 1e-2)]:
        torch.manual_seed(0)
        model = PooledStatsModel(6)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
        loss_fn = nn.MSELoss()
        n = len(train)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 16):
                idx = perm[i:i + 16]
                opt.zero_grad(set_to_none=True)
                pred = model(
                    type(train)(train.square_indices[idx], train.piece_indices[idx],
                                train.piece_mask[idx], train.sq_sq_rel[idx],
                                train.sq_pc_rel[idx], train.pc_sq_rel[idx],
                                train.pc_pc_rel[idx], train.targets[idx])
                )
                loss = loss_fn(pred, train.targets[idx])
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            tr = loss_fn(model(train), train.targets).item()
            va = loss_fn(model(val), val.targets).item()
        print(f"lr={lr} epochs={epochs} weight_decay={wd}: "
              f"train={tr:.5f} val={va:.5f} {'BEATS BASELINE' if va < baseline else 'worse than baseline'}")


if __name__ == "__main__":
    main()