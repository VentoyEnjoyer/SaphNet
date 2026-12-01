"""
``.saphnet`` verifier CLI — inspect and verify an artifact end to end.

    python -m SaphNet.export.verify --file SaphNet/export/sn-15db97f7336a.saphnet
    python -m SaphNet.export.verify --file ... --checkpoint runs/.../best.pt

Performs, in order:

1. **structure** — header, metadata, pathway table, tensor count/dtypes;
2. **integrity** — recomputes the payload and whole-file CRC-32 from the
   bytes and compares them to the trailer;
3. **content-addressed name** — recomputes SHA-256 and compares it with the
   ``sn-<hash>`` filename (when the name follows the convention);
4. **parameter completeness** — against the source checkpoint, bitwise
   (with ``--checkpoint``);
5. **inference parity** — rebuild the model from the file alone and compare
   outputs on real positions (with ``--checkpoint``; ``--skip-parity`` to
   omit).
"""

from __future__ import annotations

import argparse
import os
import struct
import zlib

import torch

from SaphNet.export.format import (
    DTYPE_F32,
    MAGIC,
    TRAILER_SIZE,
    hash_of_file,
    read_saphnet,
)


def verify_file(path: str, *, verbose: bool = True) -> int:
    """Structure + integrity + name verification. Returns an exit code."""
    ok = True

    def say(message: str = "") -> None:
        if verbose:
            print(message)

    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        blob = fh.read()
    digest = hash_of_file(path)

    say(f"file        : {path}")
    say(f"  size      : {size:,} bytes")
    say(f"  sha256    : {digest}")
    say(f"  magic     : {blob[:8]!r} "
        f"({'OK' if blob[:8] == MAGIC else 'BAD'})")
    if blob[:8] != MAGIC:
        return 1

    f = read_saphnet(path)  # raises on any structural problem
    h = f.header
    say(f"  version   : format={h['format_version']} "
        f"arch={h['arch_version']} header={h['header_size']}")
    say(f"  sections  : metadata={h['metadata_offset']} "
        f"directory={h['directory_offset']} "
        f"payload={h['payload_offset']} trailer={h['trailer_offset']}")

    m = f.metadata
    say(f"model       : {m.arch_name} — {m.arch_generation}")
    say(f"  config    : hidden={m.hidden_dim} rel={m.relationship_dim} "
        f"blocks={m.num_sim_blocks} param_mode={m.param_mode} "
        f"degree={m.degree_mode} ({m.degree_normalization}) "
        f"residual={m.residual_mode}")
    say(f"  tokens    : {m.num_square_tokens} square / "
        f"{m.num_piece_tokens} piece (padding index {m.padding_index})")
    say(f"  head      : {m.eval_head}")
    say(f"descriptors : {m.descriptor_version}")
    say(f"  layout    : {m.descriptor_layout}")
    say(f"  ordering  : {m.token_ordering}")
    say("pathways    :")
    for p in m.pathways:
        say(f"  {p.name:17s} target={p.n_target_tokens:3d} "
            f"source={p.n_source_tokens:3d} group={p.param_group} "
            f"rel={p.relationship_tensor:9s} "
            f"{'transposed' if p.transpose else 'as-is     '} "
            f"mask={p.mask_rule}")
    say(f"provenance  : seed={m.provenance_seed} "
        f"best_val={m.provenance_best_val:.5f} "
        f"dataset={m.provenance_dataset!r} "
        f"exporter={m.provenance_exporter!r}")

    # --- integrity: recompute both CRCs ------------------------------------
    payload = blob[h["payload_offset"]:h["trailer_offset"]]
    payload_crc, file_crc, trailer_size, _reserved = struct.unpack(
        "<IIII", blob[h["trailer_offset"]:h["trailer_offset"] + 16])
    payload_actual = zlib.crc32(payload) & 0xFFFFFFFF
    file_actual = zlib.crc32(blob[:h["trailer_offset"]]) & 0xFFFFFFFF
    say("integrity   :")
    say(f"  payload crc32 {payload_actual:08x} vs trailer "
        f"{payload_crc:08x} "
        f"{'OK' if payload_actual == payload_crc else 'MISMATCH'}")
    say(f"  file    crc32 {file_actual:08x} vs trailer "
        f"{file_crc:08x} "
        f"{'OK' if file_actual == file_crc else 'MISMATCH'}")
    say(f"  trailer size {trailer_size} "
        f"{'OK' if trailer_size == TRAILER_SIZE else 'MISMATCH'}")
    ok &= (payload_actual == payload_crc and file_actual == file_crc
           and trailer_size == TRAILER_SIZE)

    # --- content-addressed name --------------------------------------------
    name = os.path.basename(path)
    if name.startswith("sn-") and name.endswith(".saphnet"):
        claimed = name[3:-len(".saphnet")]
        actual = digest[:len(claimed)]
        match = claimed == actual
        say(f"  name     : sn-{claimed} vs content sn-{actual} "
            f"{'OK' if match else 'MISMATCH'}")
        ok &= match
    else:
        say(f"  name     : {name} (not the content-addressed convention; "
            f"canonical name would be "
            f"{'sn-' + digest[:12] + '.saphnet'})")

    # --- tensor directory ---------------------------------------------------
    say(f"tensors     : {len(f.directory)} entries, "
        f"{f.parameter_count():,} parameters")
    dtypes = {e.dtype for e in f.directory}
    say(f"  dtypes    : {sorted(dtypes)} "
        f"({'float32 only' if dtypes == {DTYPE_F32} else 'MIXED'})")
    finite = all(bool(torch.isfinite(t).all()) for t in f.tensors.values())
    say(f"  values    : {'all finite' if finite else 'NON-FINITE PRESENT'}")
    ok &= finite
    say(f"verdict     : {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m SaphNet.export.verify",
        description="Verify a .saphnet artifact: structure, integrity, "
                    "content-addressed name, and (optionally) parameter "
                    "completeness and inference parity against its "
                    "checkpoint.")
    parser.add_argument("--file", required=True, help="path to the .saphnet file")
    parser.add_argument("--checkpoint", default=None,
                        help="source checkpoint: enables bitwise parameter "
                             "completeness and inference-parity checks")
    parser.add_argument("--skip-parity", action="store_true",
                        help="skip inference parity even with --checkpoint")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    code = verify_file(args.file, verbose=not args.quiet)
    if code:
        return code

    if args.checkpoint:
        from SaphNet.export.export import load_checkpoint_for_export
        from SaphNet.export.validate import compare_with_checkpoint, \
            inference_parity

        model, info = load_checkpoint_for_export(args.checkpoint)
        print(f"checkpoint  : {args.checkpoint}")
        print(f"  parameters: {info['parameters']:,} across "
              f"{info['trained_tensors']} trained tensors")
        problems = compare_with_checkpoint(model, args.file)
        print(f"  completeness: {'PASS — bitwise tensor equality' if not problems else 'FAIL'}")
        for p in problems:
            print(f"    - {p}")
        if problems:
            return 1
        if not args.skip_parity:
            failures, worst = inference_parity(model, args.file)
            print(f"  parity     : {'PASS' if not failures else 'FAIL'} — "
                  f"worst abs deviation {worst:.2e} on 8 real positions "
                  f"(float tolerance 1e-5; parameters bitwise exact)")
            if failures:
                for f_ in failures:
                    print(f"    - {f_}")
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())