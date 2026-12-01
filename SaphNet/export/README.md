# SaphNet export — `.saphnet` native model format

PyTorch is the training environment; `.saphnet` is the portable deployment
artifact for the native inference runtime (Alpine Engine 1.0.0 / Breeze 6).
See `FORMAT_SPEC.md` for the normative binary specification (header layout,
metadata, tensor directory, payload, integrity, the computation contract,
and C++ loader pseudocode).

## Export

```bash
# content-addressed name, Stockfish-style: sn-<sha256[:12]>.saphnet
python -m SaphNet.export.export \
    --checkpoint runs/sim02-baseline/best.pt \
    --output SaphNet/export/

# explicit path and name
python -m SaphNet.export.export \
    --checkpoint runs/sim02-baseline/best.pt \
    --output SaphNet/export/my-network.saphnet --force
```

The exporter rebuilds the architecture from the checkpoint's recorded
config, loads the trained weights with `strict=True` (so nothing can be
silently dropped or substituted), verifies all 34 parameter tensors, and
writes lossless float32. Re-exporting the same checkpoint is idempotent:
identical bytes, identical name.

## Validate

```bash
python -m SaphNet.export.validate \
    --checkpoint runs/sim02-baseline/best.pt \
    --file SaphNet/export/sn-8d35557800a7.saphnet \
    --report experiments/results/saphnet_export_report.txt
```

Checks parameter completeness, bitwise round-trip, a corruption battery
(truncation, magic, versions, header/size/offset tampering, checksums),
descriptor/architecture compatibility, inference parity against the source
checkpoint, and byte-identical reproducibility.

## Verify an artifact (no checkpoint needed)

```bash
python -m SaphNet.export.verify --file SaphNet/export/sn-8d35557800a7.saphnet
python -m SaphNet.export.verify --file SaphNet/export/sn-8d35557800a7.saphnet \
    --checkpoint runs/sim02-baseline/best.pt     # adds parity
```

Re-parses the file, recomputes both CRC-32s from the bytes and compares
them with the trailer, verifies the content-addressed filename against
SHA-256, prints the recovered architecture/pathways/provenance, and checks
tensor finiteness. With `--checkpoint`, it additionally proves bitwise
parameter completeness and inference parity.

## Read from Python (validation only — inference is native C++)

```python
from SaphNet.export import read_saphnet, load_state_dict

f = read_saphnet("SaphNet/export/sn-15db97f7336a.saphnet")
state = f.state_dict()          # drop-in for SaphNetSIM.load_state_dict
model.load_state_dict(state, strict=True)
```

## Notes

* v1 is float32 and lossless; fp16/int8 are future format revisions, not
  in-place changes.
* No third-party dependencies (`struct`, `zlib`, `hashlib`, `torch`).
* The format carries the computation contract (pathway binding, mask rules,
  `sqrt`-normalized degree aggregation, residual mode), not just weights:
  parameters alone do not implement SIM's relational message passing.
* Provenance is portable: the training dataset is identified by
  basename + row count + sha256 prefix — never a filesystem path.
* The reference export (SIM 1.0.0 evaluation network) is
  `sn-8d35557800a7.saphnet`.