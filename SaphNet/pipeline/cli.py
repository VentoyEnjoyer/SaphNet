"""
Command-line interface for the SaphNet training pipeline.

Usage:
    python -m SaphNet.pipeline train     --dataset PATH --output-dir DIR [options]
    python -m SaphNet.pipeline evaluate  --checkpoint CKPT [options]
    python -m SaphNet.pipeline info      --dataset PATH

Every flag has a default; `--help` documents them.
"""

from __future__ import annotations

import argparse
import sys

from SaphNet.pipeline.config import ModelConfig, TrainConfig
from SaphNet.pipeline.dataset import load_dataset_rows, split_rows


def _add_training_args(parser: argparse.ArgumentParser) -> None:
    g = parser.add_argument_group("data")
    g.add_argument("--dataset", default=TrainConfig.dataset,
                   help="CSV with `fen` and `evaluation_white_cp` columns "
                        f"(default: {TrainConfig.dataset})")
    g.add_argument("--target-column", default=TrainConfig.target_column,
                   help=f"target column name (default: {TrainConfig.target_column})")
    g.add_argument("--fen-column", default=TrainConfig.fen_column,
                   help=f"FEN column name (default: {TrainConfig.fen_column})")
    g.add_argument("--limit", type=int, default=None,
                   help="cap the number of positions after filtering "
                        "(useful for smoke tests; default: all)")
    g.add_argument("--val-fraction", type=float, default=TrainConfig.val_fraction,
                   help=f"fraction held out for validation "
                        f"(default: {TrainConfig.val_fraction})")
    g.add_argument("--seed", type=int, default=TrainConfig.seed,
                   help="seed controlling the train/validation split and any "
                        f"data ordering (default: {TrainConfig.seed})")
    g.add_argument("--group-split", action="store_true",
                   help="group-aware split: whole game-provenance groups go "
                        "to one split only, so no validation position is "
                        "within one ply of a training position (default: off, "
                        "the row-wise split used by SIM-0.3/0.4)")

    g = parser.add_argument_group("model")
    g.add_argument("--relationship-dim", type=int,
                   default=ModelConfig.relationship_dim,
                   help="descriptor width; 37 = chess-aware descriptors "
                        f"(default: {ModelConfig.relationship_dim})")
    g.add_argument("--hidden-dim", type=int, default=ModelConfig.hidden_dim,
                   help=f"token width (default: {ModelConfig.hidden_dim})")
    g.add_argument("--blocks", type=int, default=ModelConfig.num_sim_blocks,
                   help="SIM blocks (default: "
                        f"{ModelConfig.num_sim_blocks})")
    g.add_argument("--dropout", type=float, default=ModelConfig.dropout,
                   help=f"dropout (default: {ModelConfig.dropout})")
    g.add_argument("--param-mode", default=ModelConfig.param_mode,
                   choices=["shared", "cross_split", "independent"],
                   help="pathway parameter sharing (default: shared)")
    g.add_argument("--degree-mode", default=ModelConfig.degree_mode,
                   choices=["gate_sum", "mask_sum"],
                   help="degree normalization (default: gate_sum)")
    g.add_argument("--use-bias", action="store_true", default=ModelConfig.use_bias,
                   help="enable biases on gate/message/update projections "
                        "(default: off)",
                   )
    g.add_argument("--no-self-loops", dest="piece_self", action="store_false",
                   default=ModelConfig.piece_self,
                   help="exclude piece-piece diagonal self-loops")

    g = parser.add_argument_group("optimization")
    g.add_argument("--epochs", type=int, default=TrainConfig.epochs,
                   help=f"number of epochs (default: {TrainConfig.epochs})")
    g.add_argument("--batch-size", type=int, default=TrainConfig.batch_size,
                   help=f"mini-batch size (default: {TrainConfig.batch_size}; "
                        "8 is conservative for the 4 GB T600)")
    g.add_argument("--lr", type=float, default=TrainConfig.lr,
                   help=f"AdamW learning rate (default: {TrainConfig.lr})")
    g.add_argument("--weight-decay", type=float, default=TrainConfig.weight_decay,
                   help=f"AdamW weight decay (default: {TrainConfig.weight_decay})")
    g.add_argument("--grad-clip", type=float, default=TrainConfig.grad_clip,
                   help="max gradient norm (0 disables) "
                        f"(default: {TrainConfig.grad_clip})")
    g.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum,
                   help="gradient accumulation steps "
                        f"(default: {TrainConfig.grad_accum})")
    g.add_argument("--loss", default=TrainConfig.loss,
                   choices=["smoothl1", "mse"],
                   help=f"regression loss (default: {TrainConfig.loss})")

    g = parser.add_argument_group("device / memory")
    g.add_argument("--device", default=TrainConfig.device,
                   choices=["auto", "cpu", "cuda"],
                   help="device selection (default: auto)")
    g.add_argument("--amp", action="store_true", default=TrainConfig.amp,
                   help="enable mixed precision (OFF by default; not yet "
                        "verified for numerical stability)")

    g = parser.add_argument_group("data loading performance")
    g.add_argument("--num-workers", type=int, default=TrainConfig.num_workers,
                   help="0 (default) = in-process prefetch thread, which "
                        "overlaps CPU descriptor generation with GPU compute "
                        "(fastest: batches are ~11 MB and shipping them over "
                        "worker pipes costs more than generating them); >0 = "
                        "classic multi-worker DataLoader")
    g.add_argument("--prefetch-factor", type=int,
                   default=TrainConfig.prefetch_factor,
                   help="batches queued ahead")
    g.add_argument("--no-pin-memory", dest="pin_memory", action="store_false",
                   default=TrainConfig.pin_memory,
                   help="disable pinned host memory for async H2D copies")

    g = parser.add_argument_group("caching")
    g.add_argument("--cache", dest="use_cache", action="store_true",
                   default=TrainConfig.use_cache,
                   help="enable the FEN->descriptor cache (bounded LRU, "
                        "~350 MB default). OFF by default: each position is "
                        "visited once per epoch, so caching costs RAM without "
                        "speeding anything up")
    g.add_argument("--no-cache", dest="use_cache", action="store_false",
                   help="explicitly disable caching (default)")
    g.add_argument("--cache-max-entries", type=int,
                   default=TrainConfig.cache_max_entries,
                   help="max positions retained by the in-memory LRU cache")
    g.add_argument("--cache-dir", default=None,
                   help="optional on-disk descriptor cache directory (persists "
                        "across runs; use with --cache)")

    g = parser.add_argument_group("output / resume")
    g.add_argument("--output-dir", default=TrainConfig.output_dir,
                   help=f"run directory (default: {TrainConfig.output_dir})")
    g.add_argument("--resume", default=None,
                   help="resume from a checkpoint (.pt)")
    g.add_argument("--save-every", type=int, default=TrainConfig.save_every,
                   help="save `latest.pt` every N epochs (0 = only at the end)")
    g.add_argument("--save-steps", type=int, default=TrainConfig.save_steps,
                   help="also save `latest.pt` every N optimizer steps "
                        "(0 = off). Recommended for long epochs so an "
                        "interrupted run resumes without losing the epoch")
    g.add_argument("--log-interval", type=int, default=TrainConfig.log_interval,
                   help="progress logging every N optimizer steps")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m SaphNet.pipeline",
        description="Train or evaluate the existing SaphNet SIM chess-evaluation "
                    "network on Stockfish-labelled positions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="run a training session",
                             formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _add_training_args(p_train)

    p_eval = sub.add_parser("evaluate", help="evaluate a checkpoint",
                            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p_eval.add_argument("--checkpoint", required=True,
                        help="path to a .pt checkpoint")
    p_eval.add_argument("--dataset", default=None,
                        help="override the dataset path (default: the one in "
                             "the checkpoint)")
    p_eval.add_argument("--limit", type=int, default=None,
                        help="cap evaluated positions")
    p_eval.add_argument("--output-dir", default=None,
                        help="where to write predictions/evaluation_report.json")
    p_eval.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="device selection")

    p_info = sub.add_parser("info", help="print dataset statistics and exit",
                            formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p_info.add_argument("--dataset", default=TrainConfig.dataset,
                        help=f"path (default: {TrainConfig.dataset})")
    return parser


def _model_config_from_args(args) -> ModelConfig:
    field_map = {
        "relationship_dim": "relationship_dim",
        "hidden_dim": "hidden_dim",
        "blocks": "num_sim_blocks",
        "dropout": "dropout",
        "param_mode": "param_mode",
        "degree_mode": "degree_mode",
        "use_bias": "use_bias",
        "piece_self": "piece_self",
    }
    overrides = {dest: getattr(args, attr) for attr, dest in field_map.items()
                 if hasattr(args, attr)}
    return ModelConfig(**overrides)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        rows, stats = load_dataset_rows(args.dataset)
        print(f"[info] {stats.kept:,} usable positions")
        print(f"[info] target (pawn-like): {stats.target_min/100:.2f} .. "
              f"{stats.target_max/100:.2f} (mean {stats.target_mean/100:+.4f}, "
              f"std {stats.target_std/100:.4f})")
        if stats.kept >= 2:
            train_rows, val_rows = split_rows(rows, 0.1, 0)
            print(f"[info] example split (seed 0, val_fraction 0.1): "
                  f"{len(train_rows):,} train / {len(val_rows):,} val")
        return 0

    if args.command == "train":
        from SaphNet.pipeline.train import train
        cfg = TrainConfig(
            dataset=args.dataset, target_column=args.target_column,
            fen_column=args.fen_column, limit=args.limit,
            val_fraction=args.val_fraction, seed=args.seed,
            group_split=args.group_split,
            use_cache=args.use_cache, cache_dir=args.cache_dir,
            cache_max_entries=args.cache_max_entries,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            weight_decay=args.weight_decay, grad_clip=args.grad_clip,
            grad_accum=args.grad_accum, loss=args.loss, device=args.device,
            amp=args.amp, num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor, pin_memory=args.pin_memory,
            output_dir=args.output_dir, resume=args.resume,
            save_every=args.save_every, save_steps=args.save_steps,
            log_interval=args.log_interval,
        )
        model_config = _model_config_from_args(args)
        train(cfg, model_config)
        return 0

    if args.command == "evaluate":
        from SaphNet.pipeline.evaluate import evaluate
        evaluate(args.checkpoint, dataset=args.dataset, limit=args.limit,
                 output_dir=args.output_dir, device=args.device)
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())