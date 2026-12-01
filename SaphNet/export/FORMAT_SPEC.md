# `.saphnet` — SaphNet native model format (specification v1)

**Status:** normative. Implemented by `SaphNet/export/format.py` (writer and
reader), exercised by `Tests/test_saphnet_export.py`.

PyTorch is SaphNet's *training* environment. `.saphnet` is the *deployment*
artifact: a self-describing, versioned binary consumed directly by the native
inference runtime (Alpine Engine 1.0.0 / Breeze 6). It carries the trained
parameters **and** the computation contract — the relational architecture's
binding, masks, and normalization conventions — because parameters alone do
not implement inference.

This document is written so that an independent C++ implementation can be
built from it alone: no access to PyTorch, to the training pipeline, or to
the original checkpoint is required.

---

## 1. Conventions

| item | rule |
|---|---|
| byte order | **little-endian** everywhere (`<` in struct terms) |
| integers | unsigned: `u8`, `u16`, `u32`, `u64` |
| floats | IEEE-754 binary32 (`f32`) |
| strings | `u16` byte length + UTF-8 bytes; no NUL terminator |
| padding | zero bytes; never part of any logical field |
| offsets/sizes | absolute from the start of the file unless stated |
| alignment | **64 bytes** for every section start and every tensor |
| max file size (v1) | 4 GiB (u64 offsets are used, but v1 readers may reject larger) |
| dtype codes (v1) | `1` = float32 (4 bytes). All other codes reserved. |

Notation: `[a, b)` denotes a half-open byte range.

---

## 2. File layout

```text
offset 0                     offset 381,568 (example)
   |                              |
   v                              v
+--------+---------+----------+------------------+---------+
| HEADER | METADATA| DIRECTORY|     PAYLOAD      | TRAILER |
| 64 B   | var     | var      | var (aligned)    | 48 B    |
+--------+---------+----------+------------------+---------+
   fixed   section starts are 64-byte aligned; inter-section
            zero padding counts as part of the *preceding* section
```

Section starts (`metadata_offset`, `directory_offset`, `payload_offset`,
`trailer_offset`) come from the header and must satisfy

```
64 == header_size
    <= metadata_offset <= directory_offset <= payload_offset <= trailer_offset
trailer_offset + 48 == file_size
```

Every tensor's `offset` must lie in `[payload_offset, trailer_offset)`, be
64-byte aligned, and its `[offset, offset + align(nbytes))` span must not
overlap any other tensor's. Alignment means a native loader can index the
payload directly, with no per-tensor fixups.

---

## 3. Header (fixed 64 bytes)

| offset | size | field | notes |
|---|---|---|---|
| 0 | 8 | `magic` | ASCII `SAPHNET\0` (`53 41 50 48 4E 45 54 00`) |
| 8 | 2 | `format_version` | `1` for this spec |
| 10 | 2 | `arch_version` | `1` = SIM chess-aware architecture generation |
| 12 | 4 | `header_size` | must be `64` |
| 16 | 4 | `tensor_count` | number of directory entries == payload tensors |
| 20 | 4 | `flags` | bit 0 = integrity trailer present (`1`); all other bits reserved `0` |
| 24 | 8 | `metadata_offset` | |
| 32 | 8 | `directory_offset` | |
| 40 | 8 | `payload_offset` | |
| 48 | 8 | `trailer_offset` | |
| 56 | 8 | `file_size` | must equal the real file size |

Worked example (the shipped reference export `sn-15db97f7336a.saphnet`):
`tensor_count=34`, `metadata_offset=64`, `directory_offset=1408`,
`payload_offset=3392`, `trailer_offset=381568`, `file_size=381616`.

---

## 4. Metadata

Variable-length, parsed sequentially. Strings are `u16` length + UTF-8.

| order | field | type | meaning |
|---|---|---|---|
| 1 | `arch_id` | u32 | `1` = SaphNet SIM (chess-aware) |
| 2 | `num_square_tokens` | u32 | square stream width (64) |
| 3 | `num_piece_tokens` | u32 | piece stream slots (32) |
| 4 | `n_piece_types` | u32 | STM-relative piece types (12) |
| 5 | `padding_index` | u32 | invalid-slot piece index (12) |
| 6 | `hidden_dim` | u32 | token width d |
| 7 | `relationship_dim` | u32 | descriptor channels R (37) |
| 8 | `num_sim_blocks` | u32 | stacked SIM blocks |
| 9 | `arch_name` | str | `"SaphNet SIM"` |
| 10 | `arch_generation` | str | human description |
| 11 | `param_mode` | str | `shared` \\| `cross_split` \\| `independent` |
| 12 | `degree_mode` | str | `mask_sum` \\| `gate_sum` |
| 13 | `degree_normalization` | str | `divide_by_sqrt_clamped_degree` |
| 14 | `residual_mode` | str | `post_ln` \\| `pre_ln` |
| 15 | `piece_self` | u8 | include piece→piece self-loops |
| 16 | `use_bias` | u8 | gating/message/update projections carry biases |
| 17 | `dropout` | f32 | training dropout (inactive at inference; recorded for provenance) |
| 18 | `eval_head` | str | e.g. `Linear(128->64)-ReLU-Linear(64->32)-ReLU-Linear(32->1)` |
| 19 | `descriptor_version` | str | e.g. `chess-37-1.0`; must match the loader's descriptor generation |
| 20 | `descriptor_layout` | str | the four tensor shapes/conventions |
| 21 | `token_ordering` | str | square indexing + STM-relative piece types |
| 22 | `masking_convention` | str | mask semantics (see §7) |
| 23 | `pathway_count` | u32 | `4` |
| 24 | ×4 pathway entries | see below | canonical order below |
| 25 | `total_parameters` | u64 | sum of all tensor elements |
| 26 | `provenance_seed` | u32 | training seed of the source checkpoint |
| 27 | `provenance_best_val` | f32 | best validation loss of the source checkpoint |
| 28 | `provenance_dataset` | str | **dataset identity, never a filesystem path**: `"<basename> rows=<n> sha256=<16 hex>"` (e.g. `dataset_clamped.csv rows=50489 sha256=948e92fa78d36f7e`); when the file was unavailable at export time, `"<basename> (unavailable at export time)"` |
| 29 | `provenance_exporter` | str | exporter version |

### 4.1 Pathway entry (repeated 4×, canonical order)

| field | type | meaning |
|---|---|---|
| `name` | str | pathway name |
| `n_target_tokens` | u32 | target stream size |
| `n_source_tokens` | u32 | source stream size |
| `param_group` | u32 | index into the block's `pathway_params` ModuleList (post `param_mode` resolution) |
| `relationship_tensor` | str | which descriptor tensor the pathway consumes |
| `transpose` | u32 (0/1) | whether the encoded relationship is transposed to (target, source) layout |
| `mask_rule` | str | edge-validity rule (see §7) |

Canonical order and binding (from `SaphNet/training/saphnet_sim.py`,
`SIMLayer.forward`):

| # | name | target | source | rel tensor | transposed | mask rule |
|---|---|---|---|---|---|---|
| 0 | `square_to_piece` | pieces (32) | squares (64) | `sq_pc_rel` | yes | `target_piece_valid` |
| 1 | `piece_to_square` | squares (64) | pieces (32) | `pc_sq_rel` | yes | `source_piece_valid` |
| 2 | `piece_to_piece` | pieces (32) | pieces (32) | `pc_pc_rel` | no | `both_pieces_valid` |
| 3 | `square_to_square` | squares (64) | squares (64) | `sq_sq_rel` | no | `all_valid` |

`param_mode` resolves the parameter-group binding: `shared` → all four use
group 0 (one `_PathwayParams` per block); `cross_split` → `[0,0,1,1]`;
`independent` → `[0,1,2,3]`. The file records the *resolved* group index per
pathway, so the loader never has to re-derive the mode.

---

## 5. Tensor directory

`tensor_count` entries, sequential, each:

| field | type |
|---|---|
| `name_len` | u16 |
| `name` | UTF-8 bytes (the SIM state-dict name, e.g. `sim_blocks.0.pathway_params.0.W_a.weight`) |
| `dtype` | u8 (`1` = float32) |
| `ndim` | u8 (≤ 8) |
| `shape[ndim]` | u32 each, row-major (C order) |
| `offset` | u64, absolute file offset of the tensor's first byte |
| `nbytes` | u64, must equal `4 * Π shape` for float32 |

The directory is sorted by name for deterministic exports. Names are unique.

---

## 6. Payload

Tensor bytes, in directory order, each starting on the 64-byte grid; the
tail of each tensor's region is zero-padded to the next multiple of 64.
Values are row-major, little-endian float32 — i.e. exactly the memory layout
of `tensor.contiguous().cpu()` in PyTorch.

---

## 7. The computation contract (normative for the native runtime)

The four relationship tensors are inputs to the runtime (produced by the
runtime's own descriptor generator, `descriptor_version` above), **not**
payload contents. Given them plus the tensors, the runtime must compute:

**Per block (each of `num_sim_blocks`):**

1. **Encode relationships** (once per tensor):
   `r = LayerNorm(Linear(r_raw))` with the block's `rel_encoder.projection`
   and `rel_encoder.norm`, applied pointwise along the last axis of each
   `[.., R]` tensor.
2. **Transpose** the encoded `sq_pc_rel` and `pc_sq_rel` from `[S, P, d]` /
   `[P, S, d]` to `(target, source)` layout so `r_ij` is always
   `[N_i(target), N_j(source), d]`. (`sq_sq_rel`, `pc_pc_rel` are used
   as-is.)
3. **Per-edge gate** (per pathway, with that pathway's parameter group):
   ```
   g_ij = sigmoid( w_gᵀ · tanh( W_a x_i + W_b x_j + W_r r_ij ) )
   ```
   `W_a x_i` broadcasts over sources, `W_b x_j` over targets; the mask rule
   zeroes gates of invalid edges.
4. **Per-edge message:**
   ```
   m(i←j) = g_ij · W_m([ x_j ‖ r_ij ])
   ```
   (concatenate along the feature axis, then the linear map).
5. **Aggregation** — note the square root, it is part of the contract:
   ```
   degree(i) = Σ_j g_ij                    (degree_mode = gate_sum)
             = Σ_j 1[mask_ij]              (degree_mode = mask_sum)
   M_i = Σ_j m(i←j) / sqrt(clamp(degree(i), min = 1))
   ```
6. **Gate/residual update** (per stream):
   ```
   x_i' = x_i + sigmoid(W_g[x_i ‖ M_i]) · tanh(W_u[x_i ‖ M_i])
   ```
   with `post_ln`: `x' = LayerNorm(x + δ)`, `δ` the gated candidate;
   `pre_ln`: `x' = x + LayerNorm(δ)`. Dropout is inactive at inference.
7. **Piece stream aggregation** sums the `square_to_piece` and
   `piece_to_piece` pathway results; the **square stream** sums
   `piece_to_square` and `square_to_square`. Pathways read the *pre-block*
   representations (synchronous update).
8. **Re-zero** invalid piece slots: `pieces ← pieces * piece_mask`.

**Model level:**

1. `squares ← square_embedding(square_indices)`; `pieces ←
   piece_type_embedding(piece_indices) * piece_mask`.
2. Run all `num_sim_blocks` blocks.
3. Pool: `sq_pooled = mean_t(squares)`; `pc_pooled = sum(pieces *
   piece_mask) / clamp(count(piece_mask), min=1)`.
4. `eval_head(concat[sq_pooled, pc_pooled])` → scalar evaluation.

**Edge-validity rules** (`mask_rule`): `target_piece_valid` — the gate is
zeroed when the *target* piece slot is invalid; `source_piece_valid` — when
the *source* piece slot is invalid; `both_pieces_valid` — when either
endpoint is invalid (and, when `piece_self == 0`, the diagonal — piece to
itself — is excluded); `all_valid` — no mask.

---

## 8. Integrity trailer (fixed 48 bytes)

| offset (rel.) | size | field |
|---|---|---|
| 0 | 4 | `payload_crc32` — CRC-32 of `[payload_offset, trailer_offset)` |
| 4 | 4 | `file_crc32` — CRC-32 of all bytes `[0, trailer_offset)` |
| 8 | 4 | `trailer_size` — must be `48` |
| 12 | 4 | reserved `0` |
| 16 | 24 | reserved zeros |

### 8.1 Exact CRC-32 definition

The checksum is the standard reflected CRC-32 (ISO-HDLC / zlib / PKZIP):
polynomial `0xEDB88320` (reflected form of `0x04C11DB7`), init `0xFFFFFFFF`,
input and output reflected, final XOR `0xFFFFFFFF`. It is bit-for-bit
identical to Python's `zlib.crc32`, Linux `crc32(3)`, and C++ Boost
`crc_32<0x04C11DB7, 0xFFFFFFFF, 0xFFFFFFFF, true, true>`. Reference
implementation (table-free, matches the spec):

```c
uint32_t crc32_iso_hdlc(const uint8_t* data, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b)
            crc = (crc >> 1) ^ (0xEDB88320u & (~((crc & 1u) - 1u)));
    }
    return crc ^ 0xFFFFFFFFu;
}
// payload_crc32 = crc32_iso_hdlc(&bytes[payload_offset], trailer_offset - payload_offset);
// file_crc32    = crc32_iso_hdlc(bytes.data(),          trailer_offset);
```

CRC-32 is cheap, dependency-free, and sufficient to detect corruption; the
content-addressed file name (§10) provides a stronger, external digest.

---

## 9. Loader validation checklist

A conforming loader **must** reject (with a distinguishable error) a file
that violates any of these, in a safe order (no reads past the claimed
sections before the size checks):

1. `size >= 64`, `magic == "SAPHNET\0"` → else `BAD_MAGIC` / `TRUNCATED_FILE`
2. `format_version == 1`, `arch_version == 1` → else `UNSUPPORTED_*_VERSION`
3. `header_size == 64` → else `MALFORMED_HEADER`
4. `file_size == actual size` and `trailer_offset + 48 == file_size`
   → else `BAD_FILE_SIZE`
5. section offsets ordered and in-range → else `BAD_SECTION_OFFSETS`
6. every directory entry parses; unique names → else `MALFORMED_HEADER`
7. per tensor: known `dtype` (`UNSUPPORTED_DTYPE`), `ndim <= 8` and
   plausible dims (`INVALID_TENSOR_SHAPE`), `nbytes == 4·Πshape`
   (`INVALID_TENSOR_SHAPE`), aligned and in-payload span
   (`UNALIGNED_TENSOR` / `INVALID_TENSOR_OFFSET`), no overlap
   (`TENSOR_OVERLAP`)
8. architecture compatibility: `arch_id == 1` (`ARCH_MISMATCH`);
   `descriptor_version` equals the loader's descriptor generation
   (`INCOMPATIBLE_DESCRIPTOR`); metadata is internally consistent —
   building the described model from the tensor directory must reproduce
   exactly the manifest of §11 (`MISSING_TENSOR` / `UNEXPECTED_TENSOR` /
   `SHAPE_MISMATCH`)
9. CRCs match → else `CHECKSUM_MISMATCH`

---

## 10. Content-addressed names

Like Stockfish's `nn-<hash>.nnue`, an exported network is named

```text
sn-<sha256[:12]>.saphnet
```

where `<sha256>` is the SHA-256 of the complete file bytes. Properties:

* **idempotent** — exporting the same checkpoint twice produces the same
  name and identical bytes (the exporter detects the match and keeps one copy);
* **verifiable** — a consumer recomputes the hash and compares it to the
  name, with no registry involved;
* **collision-safe** — 12 hex chars (48 bits) is ample for a model archive;
* `--id-length` can extend it, and an explicit file name is always allowed.

The reference export in this repository is `sn-8d35557800a7.saphnet`
(sha256 `8d35557800a79f8189225fcb710619fe52ad34102d9bcd3d114095c9325cf041`).

## 10.1 Standalone verification

```bash
python -m SaphNet.export.verify --file SaphNet/export/sn-8d35557800a7.saphnet \
    --checkpoint runs/sim02-baseline/best.pt
```

re-parses the file, recomputes both CRC-32s from the bytes and compares them
to the trailer, verifies the content-addressed name, lists the recovered
architecture/pathways/provenance, and (with `--checkpoint`) proves bitwise
parameter completeness and inference parity against the source checkpoint.
This is the command an integrator runs before trusting an artifact.

---

## 11. Required tensor manifest (arch_version 1, chess-aware)

34 tensors, 94,529 parameters, `hidden_dim=64`, `relationship_dim=37`,
`num_sim_blocks=2`, `param_mode=shared`, `use_bias=0`. The manifest is
generated from the model itself; shapes marked `[b]` repeat per block (`b` =
`0 … num_sim_blocks-1`).

| name | shape |
|---|---|
| `square_embedding.weight` | `[64, 64]` |
| `piece_type_embedding.weight` | `[13, 64]` |
| `sim_blocks.{b}.rel_encoder.projection.weight` | `[64, 37]` |
| `sim_blocks.{b}.rel_encoder.projection.bias` | `[64]` |
| `sim_blocks.{b}.rel_encoder.norm.weight` | `[64]` |
| `sim_blocks.{b}.rel_encoder.norm.bias` | `[64]` |
| `sim_blocks.{b}.pathway_params.{g}.W_a.weight` | `[64, 64]` |
| `sim_blocks.{b}.pathway_params.{g}.W_b.weight` | `[64, 64]` |
| `sim_blocks.{b}.pathway_params.{g}.W_r.weight` | `[64, 64]` |
| `sim_blocks.{b}.pathway_params.{g}.w_g.weight` | `[1, 64]` |
| `sim_blocks.{b}.pathway_params.{g}.W_m.weight` | `[64, 128]` |
| `sim_blocks.{b}.W_g.weight` | `[64, 128]` |
| `sim_blocks.{b}.W_u.weight` | `[64, 128]` |
| `sim_blocks.{b}.norm.weight` | `[64]` |
| `sim_blocks.{b}.norm.bias` | `[64]` |
| `eval_head.0.weight` / `.bias` | `[64, 128]` / `[64]` |
| `eval_head.3.weight` / `.bias` | `[32, 64]` / `[32]` |
| `eval_head.6.weight` / `.bias` | `[1, 32]` / `[1]` |

`{g}` ranges over the parameter groups the resolved `param_mode` creates
(1 for `shared`, 2 for `cross_split`, 4 for `independent`). With
`use_bias = 1`, the five `_PathwayParams` projections, `W_g`, `W_u` also
carry `.bias` tensors of their output width.

---

## 12. C++ loader pseudocode

```cpp
// Sketched against the normative spec; no Python, PyTorch or ONNX Runtime.
struct Error { std::string code; std::string what; };

static constexpr uint8_t  kMagic[8] = {'S','A','P','H','N','E','T',0};
static constexpr uint16_t kFormatVersion = 1;
static constexpr uint16_t kArchVersion   = 1;
static constexpr uint32_t kHeaderSize    = 64;
static constexpr uint32_t kTrailerSize   = 48;
static constexpr size_t   kAlign         = 64;

std::expected<Network, Error> Network::load(const std::string& path) {
  std::vector<uint8_t> bytes = read_file(path);           // whole file
  if (bytes.size() < kHeaderSize)
    return unexpected({"TRUNCATED_FILE", "shorter than the 64-byte header"});

  Network net;
  // ---- header ---------------------------------------------------------
  std::memcpy(&net.magic, bytes.data(), 8);
  if (std::memcmp(net.magic, kMagic, 8) != 0)
    return unexpected({"BAD_MAGIC", "not a .saphnet file"});
  auto u16 = [&](size_t o) { uint16_t v; std::memcpy(&v, &bytes[o], 2); return v; };
  auto u32 = [&](size_t o) { uint32_t v; std::memcpy(&v, &bytes[o], 4); return v; };
  auto u64 = [&](size_t o) { uint64_t v; std::memcpy(&v, &bytes[o], 8); return v; };

  uint16_t format_version = u16(8), arch_version = u16(10);
  if (format_version != kFormatVersion)
    return unexpected({"UNSUPPORTED_FORMAT_VERSION", ...});
  if (arch_version != kArchVersion)
    return unexpected({"UNSUPPORTED_ARCH_VERSION", ...});
  if (u32(12) != kHeaderSize)
    return unexpected({"MALFORMED_HEADER", ...});

  uint32_t tensor_count = u32(16), flags = u32(20);
  uint64_t meta_off  = u64(24), dir_off = u64(32);
  uint64_t pay_off   = u64(40), trl_off = u64(48), file_size = u64(56);

  if (file_size != bytes.size() || trl_off + kTrailerSize != file_size)
    return unexpected({"BAD_FILE_SIZE", ...});
  if (!(kHeaderSize <= meta_off && meta_off <= dir_off &&
        dir_off <= pay_off && pay_off <= trl_off))
    return unexpected({"BAD_SECTION_OFFSETS", ...});

  // ---- tensor directory ------------------------------------------------
  size_t pos = dir_off;
  for (uint32_t i = 0; i < tensor_count; ++i) {
    uint16_t name_len; std::memcpy(&name_len, &bytes[pos], 2); pos += 2;
    TensorEntry e;
    e.name.assign(reinterpret_cast<const char*>(&bytes[pos]), name_len);
    pos += name_len;
    e.dtype = bytes[pos++];                        // must be 1 (f32)
    uint8_t ndim = bytes[pos++];
    e.shape.resize(ndim);
    for (auto& d : e.shape) { std::memcpy(&d, &bytes[pos], 4); pos += 4; }
    std::memcpy(&e.offset, &bytes[pos], 8); pos += 8;
    std::memcpy(&e.nbytes, &bytes[pos], 8); pos += 8;

    size_t numel = 1; for (int d : e.shape) numel *= d;
    if (e.dtype != 1)               return unexpected({"UNSUPPORTED_DTYPE", ...});
    if (e.nbytes != numel * 4)      return unexpected({"INVALID_TENSOR_SHAPE", ...});
    if (e.offset % kAlign)          return unexpected({"UNALIGNED_TENSOR", ...});
    if (e.offset < pay_off || e.offset + e.nbytes > trl_off)
      return unexpected({"INVALID_TENSOR_OFFSET", ...});
    // (overlap check across entries omitted for brevity - see checklist)
    net.directory.push_back(std::move(e));
  }

  // ---- integrity -------------------------------------------------------
  uint32_t payload_crc = u32(trl_off), file_crc = u32(trl_off + 4);
  if (crc32(&bytes[pay_off], trl_off - pay_off) != payload_crc)
    return unexpected({"CHECKSUM_MISMATCH", "payload"});
  if (crc32(bytes.data(), trl_off) != file_crc)
    return unexpected({"CHECKSUM_MISMATCH", "file"});

  // ---- metadata + weights ----------------------------------------------
  net.parse_metadata(bytes, meta_off, dir_off);       // per section 4
  if (net.metadata.arch_id != 1 || net.metadata.descriptor_version != kDescriptorVersion)
    return unexpected({"INCOMPATIBLE_DESCRIPTOR", ...});
  for (auto& e : net.directory) {                     // zero-copy views
    net.tensors[e.name] = TensorView{                  // float32 [shape]
        reinterpret_cast<const float*>(&bytes[e.offset]), e.shape};
  }
  if (!net.manifest_complete())                        // per section 11
    return unexpected({"MISSING_TENSOR", ...});

  // (optional) verify the content-addressed name:
  //   sha256(bytes)[:12] == basename(path).substr(3, 12)
  return net;
}
```

---

## 13. Compatibility rules

* **Forward compatible readers are not assumed.** A reader accepts exactly
  `format_version = 1`; a writer never writes anything else. Future
  revisions (fp16/int8 payloads, additional pathway modes) ship as
  `format_version = 2` with their own spec revisions, never as silent
  in-place changes.
* A file is loadable only if the reader implements **the same descriptor
  generation** (`descriptor_version`) and the same architecture generation
  (`arch_version`). Both are recorded so mismatch is detectable, not fatal.
* Existing training checkpoints (`.pt`) remain the input to the exporter;
  nothing about training changes.
* **Non-goals (explicit):** the format does not encode NNUE semantics,
  does not quantize (v1 is lossless float32), and does not attempt to make
  the weights alone sufficient for inference — the computation contract of
  §7 is part of the artifact.

## 14. Change log

* **v1.0 (this spec)** — initial format. Provisional correction made before
  any external consumer existed: `provenance_dataset` carries a *dataset
  identity* (basename, row count, sha256 prefix), never a filesystem path.
  Wire layout is unaffected.