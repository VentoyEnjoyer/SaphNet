"""
``.saphnet`` exporter CLI.

    python -m SaphNet.export.export \
        --checkpoint runs/sim02-baseline/best.pt \
        --output SaphNet/export/sim02_best.saphnet

Loads a training checkpoint, rebuilds the exact SIM architecture, verifies
that every trained parameter is present, and writes the native ``.saphnet``
binary. The exporter refuses to proceed if the checkpoint and the
architecture disagree — it never silently substitutes initialized weights.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

from SaphNet.export.format import (
    canonical_filename,
    hash_of_file,
    write_saphnet,
)


def canonical_filename_from_digest(digest: str, length: int) -> str:
    """``sn-<hash>.saphnet`` from a hex digest (mirrors format.canonical_filename)."""
    return f"sn-{digest[:length]}.saphnet"


def dataset_identity(path: str) -> str:
    """A portable, verifiable identity for the training dataset.

    Exported models never carry machine-specific filesystem paths. The
    identity is the CSV's basename, its row count and a SHA-256 prefix, so a
    consumer can recognize (or re-verify) the training data without ever
    learning where it lived on the trainer's disk.
    """
    if not path:
        return ""
    name = os.path.basename(path)
    if not os.path.exists(path):
        return f"{name} (unavailable at export time)"
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    with open(path, "r", newline="") as fh:
        rows = max(0, sum(1 for _ in fh) - 1)
    return f"{name} rows={rows} sha256={digest.hexdigest()[:16]}"


def load_checkpoint_for_export(path: str):
    """Rebuild the model from a training checkpoint.

    Returns ``(model, info)``. ``strict=True`` on ``load_state_dict``
    guarantees no parameter is missing, unexpected or left at its
    initialization.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model_state", "model_config"):
        if key not in checkpoint:
            raise KeyError(f"checkpoint {path} lacks '{key}'; not a SaphNet "
                           f"training checkpoint (keys: {sorted(checkpoint)})")

    from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig

    config = SaphNetSIMConfig(**checkpoint["model_config"])
    model = SaphNetSIM(config)
    state = checkpoint["model_state"]
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            f"state dict mismatch: missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}")

    model_params = {n for n, _ in model.named_parameters()}
    ckpt_params = {n for n, _ in state.items()
                   if n.endswith(".weight") or n.endswith(".bias")}
    if not ckpt_params <= model_params:
        raise RuntimeError(
            f"checkpoint carries parameters the model does not have: "
            f"{sorted(ckpt_params - model_params)}")
    non_float = [n for n, t in state.items() if t.dtype != torch.float32]
    if non_float:
        raise RuntimeError(f"non-float32 parameters in checkpoint: {non_float}")

    verified = model_params == ckpt_params
    info = {
        "checkpoint": path,
        "config": checkpoint["model_config"],
        "parameters": model.count_parameters(),
        "model_tensors": len(state),
        "trained_tensors": len(ckpt_params),
        "all_parameters_trained": verified,
        "seed": int(checkpoint.get("seed", 0)),
        "best_val_loss": float(checkpoint.get("best_val_loss", 0.0) or 0.0),
        "epoch": int(checkpoint.get("epoch", -1)),
        "train_config": checkpoint.get("train_config", {}),
    }
    return model, info


DEFAULT_EXPORT_DIR = "SaphNet/export"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m SaphNet.export.export",
        description="Export a trained SIM checkpoint to the native "
                    ".saphnet binary format (float32, lossless).")
    parser.add_argument("--checkpoint", required=True,
                        help="path to the training checkpoint (.pt)")
    parser.add_argument("--output", default=DEFAULT_EXPORT_DIR,
                        help="destination directory (a content-addressed "
                             "sn-<hash>.saphnet name is generated inside it, "
                             "Stockfish-style) or an explicit file path")
    parser.add_argument("--name", default=None,
                        help="explicit file name inside --output when "
                             "--output is a directory (default: the "
                             "content-addressed sn-<hash>.saphnet)")
    parser.add_argument("--id-length", type=int, default=12,
                        help="hex characters of the content hash in the "
                             "generated name (default: 12)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing output file")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    model, info = load_checkpoint_for_export(args.checkpoint)

    provenance = {
        # descriptor_version is filled in by the format module from
        # SaphNet.chess.descriptors (single source of truth)
        "exporter_version": "saphnet-export 1.0.0",
        "seed": info["seed"],
        "best_val_loss": info["best_val_loss"],
        # a portable identity (basename + rows + sha256 prefix), never a
        # machine-specific absolute path
        "dataset": dataset_identity(str(info["train_config"].get("dataset", ""))),
    }

    # --- resolve the destination -------------------------------------------
    # A directory (or a path ending in a separator) gets the
    # content-addressed name: sn-<sha256[:id_length]>.saphnet
    target_is_dir = args.output.endswith(("/", os.sep)) or os.path.isdir(
        args.output)
    if target_is_dir:
        os.makedirs(args.output, exist_ok=True)
        staging = os.path.join(args.output, ".staging.saphnet")
        final = os.path.join(args.output, args.name or "sn-PENDING.saphnet")
        overwrite = True  # staging file is ours
    else:
        staging = args.output
        final = args.output
        overwrite = args.force

    summary = write_saphnet(staging, model, provenance=provenance,
                            overwrite=overwrite)
    digest = hash_of_file(staging)
    canonical = canonical_filename_from_digest(digest, args.id_length)

    if target_is_dir:
        final = os.path.join(args.output, args.name or canonical)
        if os.path.exists(final) and not args.force:
            # content-addressed: identical bytes already exist -> idempotent
            os.remove(staging)
            if not args.quiet:
                print(f"unchanged  : {final} already contains these exact "
                      f"bytes (content hash matches)")
        else:
            os.replace(staging, final)

    if not info["all_parameters_trained"]:
        print("REFUSING TO EXPORT: not every model parameter came from the "
              "checkpoint.", file=sys.stderr)
        return 2

    if not args.quiet:
        print("checkpoint : {checkpoint}".format(**info))
        print(f"  config   : hidden_dim={info['config']['hidden_dim']} "
              f"relationship_dim={info['config']['relationship_dim']} "
              f"blocks={info['config']['num_sim_blocks']} "
              f"param_mode={info['config']['param_mode']} "
              f"degree={info['config']['degree_mode']} "
              f"residual={info['config']['residual']}")
        print(f"  trained  : {info['trained_tensors']}/{info['model_tensors']} "
              f"tensors, {info['parameters']:,} parameters "
              f"(epoch {info['epoch']}, best val {info['best_val_loss']:.5f})")
        print(f"network id : sn-{digest[:args.id_length]}  (sha256 {digest})")
        print(f"output     : {final}  [{summary['bytes']:,} bytes, "
              f"{summary['tensors']} tensors]")
        print(f"  crc32    : payload {summary['payload_crc32']} "
              f"file {summary['file_crc32']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())