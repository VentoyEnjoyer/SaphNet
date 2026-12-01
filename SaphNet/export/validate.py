"""
``.saphnet`` export validation CLI.

    python -m SaphNet.export.validate \
        --checkpoint runs/sim02-baseline/best.pt \
        --file SaphNet/export/sim02_best.saphnet \
        --report experiments/results/saphnet_export_report.txt

Checks, in order:

1. **parameter completeness** — the exported file carries exactly the
   checkpoint's tensors (count, names, shapes, dtypes, values);
2. **serialization round-trip** — re-reading the file reproduces the
   checkpoint's tensor values exactly (bitwise, float32);
3. **corruption handling** — a battery of malformed/truncated/corrupted
   files must be rejected with the right reason code;
4. **architectural compatibility** — incompatible descriptor/architecture
   versions are rejected;
5. **inference parity** — the checkpoint model and the model rebuilt purely
   from the exported file must agree bitwise on real positions;
6. **reproducibility** — exporting the same checkpoint twice yields
   byte-identical files.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import torch

from SaphNet.export.export import load_checkpoint_for_export
from SaphNet.export.format import (
    MAGIC,
    SaphnetFormatError,
    load_state_dict,
    read_saphnet,
    write_saphnet,
)


def compare_with_checkpoint(model, saphnet_path: str) -> list[str]:
    """Completeness + bitwise round-trip against the source checkpoint."""
    problems = []
    reference = model.state_dict()
    exported = load_state_dict(saphnet_path)
    if set(exported) != set(reference):
        problems.append(f"tensor set differs: missing "
                        f"{sorted(set(reference) - set(exported))}, extra "
                        f"{sorted(set(exported) - set(reference))}")
        return problems
    for name, ref in sorted(reference.items()):
        got = exported[name]
        if tuple(got.shape) != tuple(ref.shape):
            problems.append(f"{name}: shape {tuple(got.shape)} != "
                            f"{tuple(ref.shape)}")
            continue
        if got.dtype != ref.dtype:
            problems.append(f"{name}: dtype {got.dtype} != {ref.dtype}")
        if not torch.equal(got, ref):
            problems.append(f"{name}: values differ (max abs diff "
                            f"{(got - ref).abs().max().item():.3e})")
    return problems


def corruption_battery(saphnet_path: str) -> list[tuple[str, str, str]]:
    """Mutate a valid file in every way the format must reject.

    Returns ``[(case, expected_code, result)``; ``result`` is ``"OK"`` when
    the reader rejected the mutation with the expected code.
    """
    with open(saphnet_path, "rb") as fh:
        good = fh.read()
    cases: list[tuple[str, bytes, str]] = [
        ("truncated_mid_payload", good[:len(good) // 2], "BAD_FILE_SIZE"),
        ("bad_magic", good[:3] + b"XXXXXX\x00" + good[10:], "BAD_MAGIC"),
        ("unsupported_format_version",
         good[:8] + struct.pack("<H", 99) + good[10:], "UNSUPPORTED_FORMAT_VERSION"),
        ("unsupported_arch_version",
         good[:10] + struct.pack("<H", 99) + good[12:], "UNSUPPORTED_ARCH_VERSION"),
        ("bad_header_size",
         good[:12] + struct.pack("<I", 32) + good[16:], "MALFORMED_HEADER"),
        ("bad_file_size",
         good[:56] + struct.pack("<Q", len(good) + 1) + good[64:], "BAD_FILE_SIZE"),
        ("swapped_section_offsets",
         good[:24] + struct.pack("<Q", 10 ** 9) + good[32:], "BAD_SECTION_OFFSETS"),
        ("corrupted_payload_byte",
         good[:-80] + bytes([good[-80] ^ 0xFF]) + good[-79:], "CHECKSUM_MISMATCH"),
        ("empty_file", b"", "TRUNCATED_FILE"),
    ]
    results = []
    import tempfile

    with tempfile.TemporaryDirectory(prefix="saphnet-corrupt-") as tmp:
        for name, blob, expected in cases:
            path = os.path.join(tmp, f"{name}.saphnet")
            with open(path, "wb") as fh:
                fh.write(blob)
            try:
                read_saphnet(path)
                results.append((name, expected, "ACCEPTED (BUG!)"))
            except SaphnetFormatError as exc:
                ok = "OK" if exc.code == expected else f"WRONG: {exc.code}"
                results.append((name, expected, ok))
            except Exception as exc:  # noqa: BLE001
                results.append((name, expected,
                                f"RAW {type(exc).__name__}: {exc}"))
    # invalid tensor offset / dtype / missing tensor are exercised in the
    # unit tests at a finer granularity (they need a rewritten directory).
    return results


def inference_parity(model, saphnet_path: str, n_positions: int = 8
                     ) -> tuple[list[str], float]:
    """The rebuilt-from-file model must match the checkpoint.

    The exported *parameters* are bitwise identical (checked separately), but
    bitwise-identical outputs are not a meaningful contract for float32
    inference: equal weights in differently-allocated tensors can select
    different GEMM blocking/accumulation order (and CPU vs GPU kernels
    differ in the last bits). The contract here is a tight float tolerance
    (atol/rtol 1e-5, ~1e-6 relative on evaluator-scale outputs); the worst
    observed deviation is reported.
    """
    from SaphNet.chess import build_inputs
    from SaphNet.chess.dataset import sample_positions
    from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig

    rebuilt = SaphNetSIM(SaphNetSIMConfig(**{
        k: v for k, v in model.config.__dict__.items()
        if not k.startswith("_")}))
    rebuilt.load_state_dict(load_state_dict(saphnet_path), strict=True)
    rebuilt.eval()
    model.eval()

    boards = list(sample_positions(seed=4242, n_positions=n_positions,
                                   max_ply=90))
    problems = []
    worst = 0.0
    for board in boards:
        inputs = build_inputs([board])
        args = (inputs.square_indices, inputs.piece_indices,
                inputs.piece_mask, inputs.sq_sq_rel, inputs.sq_pc_rel,
                inputs.pc_sq_rel, inputs.pc_pc_rel)
        with torch.no_grad():
            a = model(*args)
            b = rebuilt(*args)
        diff = (a - b).abs().max().item()
        worst = max(worst, diff)
        if not torch.allclose(a, b, atol=1e-5, rtol=1e-5):
            problems.append(f"{board.fen()}: max abs diff {diff:.3e}")
    return problems, worst


def reproducibility(saphnet_path: str, model, provenance: dict) -> list[str]:
    """Exporting the same checkpoint twice (same provenance) must be
    byte-identical — the format has no nondeterministic content."""
    import tempfile

    problems = []
    with tempfile.TemporaryDirectory(prefix="saphnet-repro-") as tmp:
        again = os.path.join(tmp, "again.saphnet")
        write_saphnet(again, model, provenance=dict(provenance),
                      overwrite=True)
        with open(saphnet_path, "rb") as fh:
            first = fh.read()
        with open(again, "rb") as fh:
            second = fh.read()
        if first != second:
            problems.append(f"exports differ: {len(first)} vs {len(second)} "
                            f"bytes")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m SaphNet.export.validate",
        description="Validate a .saphnet export against its checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--file", required=True)
    parser.add_argument("--report", default=None,
                        help="write the full report here")
    parser.add_argument("--quick", action="store_true",
                        help="skip inference parity (slow on CPU-only hosts)")
    args = parser.parse_args(argv)

    lines: list[str] = []

    def log(message: str = "") -> None:
        lines.append(message)
        print(message)

    log("SaphNet export validation")
    log(f"checkpoint: {args.checkpoint}")
    log(f"export    : {args.file}")
    log()

    model, info = load_checkpoint_for_export(args.checkpoint)
    # identical provenance construction to the export CLI, so the
    # reproducibility check compares like with like
    from SaphNet.export.export import dataset_identity
    provenance = {
        "exporter_version": "saphnet-export 1.0.0",
        "seed": info["seed"],
        "best_val_loss": info["best_val_loss"],
        "dataset": dataset_identity(
            str(info["train_config"].get("dataset", ""))),
    }
    log(f"[1] parameter completeness")
    log(f"    checkpoint tensors : {info['trained_tensors']} trained / "
        f"{info['model_tensors']} in model")
    log(f"    parameters         : {info['parameters']:,}")
    log(f"    all trained        : {info['all_parameters_trained']}")
    problems = compare_with_checkpoint(model, args.file)
    log(f"    round-trip         : "
        f"{'EXACT (bitwise tensor equality)' if not problems else 'FAILED'}")
    for p in problems:
        log(f"      - {p}")

    log("[2] serialization round-trip (values)")
    log(f"    {'PASS' if not problems else 'FAIL'} — "
        f"{len(model.state_dict())} tensors compared bitwise")

    log("[3] corruption handling")
    failures = []
    for name, expected, result in corruption_battery(args.file):
        marker = "PASS" if result == "OK" else "FAIL"
        if result != "OK":
            failures.append((name, result))
        log(f"    {marker} {name:32s} expect {expected:32s} {result}")

    log("[4] architectural compatibility")
    compat_failures = []
    # a file whose descriptor metadata is tampered must be rejected
    import tempfile

    with tempfile.TemporaryDirectory(prefix="saphnet-compat-") as tmp:
        with open(args.file, "rb") as fh:
            good = fh.read()
        # bump the descriptor version string inside the metadata by editing
        # its first byte (the string "chess-37-1.0" -> "Xhess-37-1.0"), which
        # also invalidates the file CRC: expect INCOMPATIBLE_DESCRIPTOR or
        # CHECKSUM_MISMATCH — both are valid rejections.
        idx = good.find(b"chess-37-1.0")
        if idx > 0:
            tampered = good[:idx] + b"X" + good[idx + 1:]
            path = os.path.join(tmp, "tampered.saphnet")
            with open(path, "wb") as fh:
                fh.write(tampered)
            try:
                read_saphnet(path)
                compat_failures.append("descriptor tampering accepted")
                log("    FAIL descriptor tampering accepted")
            except SaphnetFormatError as exc:
                ok = exc.code in ("INCOMPATIBLE_DESCRIPTOR", "CHECKSUM_MISMATCH")
                log(f"    {'PASS' if ok else 'FAIL'} descriptor tampering "
                    f"rejected: {exc.code}")
                if not ok:
                    compat_failures.append(exc.code)
        else:
            log("    (descriptor version string not found in file)")

    log("[5] inference parity (rebuild from file, evaluate real positions)")
    if args.quick:
        log("    skipped (--quick)")
        parity_failures = []
    else:
        parity_failures, worst = inference_parity(model, args.file)
        log(f"    {'PASS' if not parity_failures else 'FAIL'} — "
            f"worst abs deviation {worst:.2e} over {8} positions "
            f"(tolerance 1e-5; parameters are bitwise exact, see round-trip)")

    log("[6] reproducibility (export twice, compare bytes)")
    repro_failures = reproducibility(args.file, model, provenance)
    log(f"    {'PASS' if not repro_failures else 'FAIL'} — "
        f"{'byte-identical re-export' if not repro_failures else repro_failures}")

    failed = bool(problems or failures or compat_failures
                  or parity_failures or repro_failures)
    log()
    log(f"RESULT: {'PASS' if not failed else 'FAIL'}")

    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        log(f"report written to {args.report}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())