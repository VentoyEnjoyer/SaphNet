"""
``.saphnet`` native binary format — reader/writer/validator.

SaphNet owns its own deployment format. PyTorch remains the *training*
environment; ``.saphnet`` is the portable artifact consumed later by the
native inference runtime (Alpine Engine / Breeze 6).

Design constraints (see ``SaphNet/export/FORMAT_SPEC.md`` for the normative
specification):

* little-endian, explicitly sized fields (no pickle, no Python-only types);
* self-describing: a native loader can validate the file with no access to
  PyTorch or to the original checkpoint;
* lossless: float32 storage, exact tensor values (deterministic, byte-stable
  exports for a given checkpoint);
* fail loudly: truncated, misaligned, overlapping, corrupted or
  incompatible files raise :class:`SaphnetFormatError` with a machine-readable
  code;
* no third-party dependencies (``struct``, ``zlib``, ``torch`` only).

Layout (offsets are absolute, from the start of the file)::

    [ 0]  HEADER    64 B, fixed
    [..]  METADATA  structured, variable
    [..]  DIRECTORY one entry per tensor, variable
    [..]  PAYLOAD   tensor bytes, each 64-byte aligned
    [..]  TRAILER   48 B, integrity (payload CRC32 + whole-file CRC32)

The four relational pathways, their parameter-group binding, relationship
tensor layouts, per-pathway mask rules, degree normalization (including the
square root in the denominator) and the residual-update convention are all
recorded in the metadata: parameters alone do NOT implement inference, and
the file must carry the computation contract, not just weights.
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from dataclasses import dataclass, field
from typing import Optional

import torch

# ---------------------------------------------------------------------------
# Format constants
# ---------------------------------------------------------------------------

MAGIC = b"SAPHNET\x00"
FORMAT_VERSION = 1
ARCH_VERSION = 1
ARCH_ID_SIM_CHESS = 1

HEADER_SIZE = 64
TRAILER_SIZE = 48
PAYLOAD_ALIGN = 64
MAX_TENSOR_NDIM = 8
MAX_FILE_SIZE = 1 << 32  # v1: 4 GiB (offsets are u64 but v1 caps the file)

#: Supported dtypes: (code, byte width, human name). v1 supports float32 only;
#: further codes are reserved for future compatible revisions (fp16/int8).
DTYPE_F32 = 1
_DTYPES = {DTYPE_F32: (4, "float32")}

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class SaphnetFormatError(ValueError):
    """A ``.saphnet`` file is structurally invalid or incompatible.

    ``code`` is a stable machine-readable reason (see the class-level table);
    the message is human-readable.
    """

    CODES = (
        "BAD_MAGIC", "UNSUPPORTED_FORMAT_VERSION", "UNSUPPORTED_ARCH_VERSION",
        "MALFORMED_HEADER", "BAD_FILE_SIZE", "BAD_SECTION_OFFSETS",
        "TRUNCATED_FILE", "INVALID_TENSOR_OFFSET", "TENSOR_OVERLAP",
        "UNALIGNED_TENSOR", "UNSUPPORTED_DTYPE", "INVALID_TENSOR_SHAPE",
        "MISSING_TENSOR", "UNEXPECTED_TENSOR", "SHAPE_MISMATCH",
        "INCOMPATIBLE_DESCRIPTOR", "ARCH_MISMATCH", "CHECKSUM_MISMATCH",
        "WRITE_REFUSED",
    )

    def __init__(self, code: str, message: str):
        assert code in self.CODES, f"unknown error code {code!r}"
        super().__init__(f"[{code}] {message}")
        self.code = code


# ---------------------------------------------------------------------------
# In-memory representation
# ---------------------------------------------------------------------------

@dataclass
class TensorEntry:
    """One tensor directory entry."""

    name: str
    dtype: int
    shape: tuple[int, ...]
    offset: int
    nbytes: int

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class PathwayEntry:
    """One relational pathway's binding (order: sq→pc, pc→sq, pc→pc, sq→sq)."""

    name: str
    n_target_tokens: int
    n_source_tokens: int
    param_group: int
    relationship_tensor: str
    transpose: bool
    mask_rule: str


@dataclass
class Metadata:
    """Architecture + descriptor metadata (self-describing contract)."""

    arch_id: int
    arch_name: str
    arch_generation: str
    num_square_tokens: int
    num_piece_tokens: int
    n_piece_types: int
    padding_index: int
    hidden_dim: int
    relationship_dim: int
    num_sim_blocks: int
    param_mode: str
    degree_mode: str
    degree_normalization: str
    residual_mode: str
    piece_self: bool
    use_bias: bool
    dropout: float
    eval_head: str
    descriptor_version: str
    descriptor_layout: str
    token_ordering: str
    masking_convention: str
    pathways: list[PathwayEntry] = field(default_factory=list)
    total_parameters: int = 0
    provenance_seed: int = 0
    provenance_best_val: float = 0.0
    provenance_dataset: str = ""
    provenance_exporter: str = ""


@dataclass
class SaphnetFile:
    """A parsed (and validated) ``.saphnet`` file."""

    header: dict
    metadata: Metadata
    directory: list[TensorEntry]
    tensors: dict[str, torch.Tensor]

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Tensor name -> float32 tensor, ready for ``load_state_dict``."""
        return dict(self.tensors)

    def parameter_count(self) -> int:
        return sum(t.numel() for t in self.tensors.values())


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _pack_str(value: str) -> bytes:
    raw = value.encode("utf-8")
    if len(raw) > 0xFFFF:
        raise SaphnetFormatError("WRITE_REFUSED",
                                 f"string {value[:40]!r}... too long for u16 "
                                 f"length ({len(raw)} bytes)")
    return struct.pack("<H", len(raw)) + raw


class _Reader:
    """Cursor over the file bytes with bounds-checked reads."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int, what: str) -> bytes:
        if self.pos + n > len(self.data):
            raise SaphnetFormatError(
                "TRUNCATED_FILE",
                f"need {n} bytes for {what} at offset {self.pos}, only "
                f"{len(self.data) - self.pos} remain")
        chunk = self.data[self.pos:self.pos + n]
        self.pos += n
        return chunk

    def u8(self, what: str) -> int:
        return self.take(1, what)[0]

    def u16(self, what: str) -> int:
        return struct.unpack("<H", self.take(2, what))[0]

    def u32(self, what: str) -> int:
        return struct.unpack("<I", self.take(4, what))[0]

    def u64(self, what: str) -> int:
        return struct.unpack("<Q", self.take(8, what))[0]

    def f32(self, what: str) -> float:
        return struct.unpack("<f", self.take(4, what))[0]

    def string(self, what: str) -> str:
        n = self.u16(f"{what} length")
        return self.take(n, f"{what} bytes").decode("utf-8")


# ---------------------------------------------------------------------------
# Metadata serialization
# ---------------------------------------------------------------------------

_PATHWAY_ORDER = (
    # name, target tokens, source tokens, param-group index in
    # SIMLayer._pathway_group, relationship tensor, transposed encoding,
    # mask rule (validity semantics).
    ("square_to_piece", "pieces", "squares", 0, "sq_pc_rel", True,
     "target_piece_valid"),
    ("piece_to_square", "squares", "pieces", 1, "pc_sq_rel", True,
     "source_piece_valid"),
    ("piece_to_piece", "pieces", "pieces", 2, "pc_pc_rel", False,
     "both_pieces_valid"),
    ("square_to_square", "squares", "squares", 3, "sq_sq_rel", False,
     "all_valid"),
)


def _metadata_bytes(model, provenance: dict) -> tuple[bytes, Metadata]:
    """Serialize metadata for ``model`` (a SaphNetSIM) and return it."""
    cfg = model.config
    pathway_group = list(model.sim_blocks[0]._pathway_group)
    pathways = []
    for (name, targets, sources, group_idx, rel_tensor, transpose, mask_rule) \
            in _PATHWAY_ORDER:
        n_t = cfg.num_piece_tokens if targets == "pieces" else cfg.num_square_tokens
        n_s = cfg.num_square_tokens if sources == "squares" else cfg.num_piece_tokens
        pathways.append(PathwayEntry(
            name=name, n_target_tokens=n_t, n_source_tokens=n_s,
            param_group=pathway_group[group_idx],
            relationship_tensor=rel_tensor, transpose=transpose,
            mask_rule=mask_rule))
    meta = Metadata(
        arch_id=ARCH_ID_SIM_CHESS,
        arch_name="SaphNet SIM",
        arch_generation="SIM dual-stream relational network "
                        "(chess-aware relationships)",
        num_square_tokens=cfg.num_square_tokens,
        num_piece_tokens=cfg.num_piece_tokens,
        n_piece_types=cfg.n_piece_types,
        padding_index=cfg.n_piece_types,
        hidden_dim=cfg.hidden_dim,
        relationship_dim=cfg.relationship_dim,
        num_sim_blocks=cfg.num_sim_blocks,
        param_mode=cfg.param_mode,
        degree_mode=cfg.degree_mode,
        degree_normalization="divide_by_sqrt_clamped_degree",
        residual_mode=cfg.residual,
        piece_self=bool(cfg.piece_self),
        use_bias=bool(cfg.use_bias),
        dropout=float(cfg.dropout),
        eval_head=(f"Linear({2 * cfg.hidden_dim}->{cfg.hidden_dim})-ReLU-"
                   f"Linear({cfg.hidden_dim}->{cfg.hidden_dim // 2})-ReLU-"
                   f"Linear({cfg.hidden_dim // 2}->1)"),
        descriptor_version=provenance["descriptor_version"],
        descriptor_layout=(
            "four row-major [target, source, R] float32 tensors in [0,1]: "
            "sq_sq_rel [S,S,R], sq_pc_rel [S,P,R], pc_sq_rel [P,S,R], "
            "pc_pc_rel [P,P,R] with S=num_square_tokens, "
            "P=num_piece_tokens, R=relationship_dim"),
        token_ordering=(
            "square stream: 64 squares, index 0..63 (a1=0 ... h8=63); "
            "piece stream: 32 slots, STM-relative piece types 0..11 "
            "(P,N,B,R,Q of the side to move, then the same for the "
            "opponent), 12 = padding/invalid slot"),
        masking_convention=(
            "piece_mask[b, p] is true iff slot p is valid; gates of masked "
            "edges are zeroed; per-pathway mask rules in the pathway table; "
            "when piece_self is true the piece->piece diagonal is removed "
            "when false; invalid piece slots are re-zeroed after every block "
            "update; pooling is masked-mean over pieces with "
            "clamp(count, min=1)"),
        pathways=pathways,
        total_parameters=sum(p.numel() for p in model.parameters()),
        provenance_seed=int(provenance.get("seed", 0)),
        provenance_best_val=float(provenance.get("best_val_loss", 0.0) or 0.0),
        provenance_dataset=str(provenance.get("dataset", "")),
        provenance_exporter=str(provenance.get("exporter_version", "")),
    )
    return _serialize_metadata(meta), meta


def _serialize_metadata(m: Metadata) -> bytes:
    out = bytearray()
    out += struct.pack("<IIII", m.arch_id, m.num_square_tokens,
                       m.num_piece_tokens, m.n_piece_types)
    out += struct.pack("<IIII", m.padding_index, m.hidden_dim,
                       m.relationship_dim, m.num_sim_blocks)
    out += _pack_str(m.arch_name)
    out += _pack_str(m.arch_generation)
    out += _pack_str(m.param_mode)
    out += _pack_str(m.degree_mode)
    out += _pack_str(m.degree_normalization)
    out += _pack_str(m.residual_mode)
    out += struct.pack("<BBf", 1 if m.piece_self else 0,
                       1 if m.use_bias else 0, m.dropout)
    out += _pack_str(m.eval_head)
    out += _pack_str(m.descriptor_version)
    out += _pack_str(m.descriptor_layout)
    out += _pack_str(m.token_ordering)
    out += _pack_str(m.masking_convention)
    out += struct.pack("<I", len(m.pathways))
    for p in m.pathways:
        out += _pack_str(p.name)
        out += struct.pack("<IIII", p.n_target_tokens, p.n_source_tokens,
                           p.param_group, 1 if p.transpose else 0)
        out += _pack_str(p.relationship_tensor)
        out += _pack_str(p.mask_rule)
    out += struct.pack("<QIf", m.total_parameters, m.provenance_seed,
                       m.provenance_best_val)
    out += _pack_str(m.provenance_dataset)
    out += _pack_str(m.provenance_exporter)
    return bytes(out)


def _parse_metadata(r: _Reader) -> Metadata:
    (arch_id, n_sq, n_pc, n_types) = struct.unpack("<IIII", r.take(16, "arch dims"))
    (padding_index, hidden, rel_dim, n_blocks) = struct.unpack(
        "<IIII", r.take(16, "arch dims"))
    m = Metadata(arch_id=arch_id, arch_name=r.string("arch_name"),
                 arch_generation=r.string("arch_generation"),
                 num_square_tokens=n_sq, num_piece_tokens=n_pc,
                 n_piece_types=n_types, padding_index=padding_index,
                 hidden_dim=hidden, relationship_dim=rel_dim,
                 num_sim_blocks=n_blocks,
                 param_mode=r.string("param_mode"),
                 degree_mode=r.string("degree_mode"),
                 degree_normalization=r.string("degree_normalization"),
                 residual_mode=r.string("residual_mode"),
                 piece_self=bool(r.u8("piece_self")),
                 use_bias=bool(r.u8("use_bias")),
                 dropout=r.f32("dropout"),
                 eval_head=r.string("eval_head"),
                 descriptor_version=r.string("descriptor_version"),
                 descriptor_layout=r.string("descriptor_layout"),
                 token_ordering=r.string("token_ordering"),
                 masking_convention=r.string("masking_convention"))
    n_pathways = r.u32("pathway_count")
    for _ in range(n_pathways):
        name = r.string("pathway name")
        n_t, n_s, group, transpose = struct.unpack("<IIII", r.take(16, "pathway"))
        m.pathways.append(PathwayEntry(
            name=name, n_target_tokens=n_t, n_source_tokens=n_s,
            param_group=group, relationship_tensor=r.string("rel tensor"),
            transpose=bool(transpose), mask_rule=r.string("mask_rule")))
    m.total_parameters, m.provenance_seed, m.provenance_best_val = \
        struct.unpack("<QIf", r.take(16, "provenance"))
    m.provenance_dataset = r.string("provenance_dataset")
    m.provenance_exporter = r.string("provenance_exporter")
    return m


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def _align(n: int) -> int:
    return (n + PAYLOAD_ALIGN - 1) // PAYLOAD_ALIGN * PAYLOAD_ALIGN


def write_saphnet(path: str, model, *, provenance: Optional[dict] = None,
                  overwrite: bool = False) -> dict:
    """Write ``model`` (a ``SaphNetSIM``) to ``path`` in ``.saphnet`` format.

    Deterministic: the same checkpoint always produces byte-identical output
    (tensors are written in sorted-name order). Returns a summary dict.
    """
    import os

    provenance = dict(provenance or {})
    provenance.setdefault("descriptor_version", _descriptor_version())
    provenance.setdefault("exporter_version", "saphnet-export 1.0.0")

    if os.path.exists(path) and not overwrite:
        raise SaphnetFormatError("WRITE_REFUSED",
                                 f"{path} exists (pass overwrite=True)")
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

    state = model.state_dict()
    # The model is the source of truth: sorted for determinism, and every
    # parameter is written -- nothing is silently dropped or substituted.
    entries: list[tuple[str, torch.Tensor]] = sorted(state.items())

    metadata_bytes, meta = _metadata_bytes(model, provenance)

    # --- layout (single pass: sizes are computable up front) --------------
    raw_payloads: list[tuple[str, torch.Tensor, bytes]] = []
    for name, tensor in entries:
        raw = tensor.detach().to("cpu", torch.float32).contiguous() \
                     .numpy().tobytes()
        raw_payloads.append((name, tensor, raw))

    metadata_offset = HEADER_SIZE  # 64: already on the alignment grid
    # Sections start on the 64-byte grid: zero padding between sections
    # belongs to the preceding section, so every tensor offset is itself
    # aligned and the native loader can index the payload directly.
    metadata_padded = _align(len(metadata_bytes))
    metadata_bytes += b"\x00" * (metadata_padded - len(metadata_bytes))
    directory_offset = metadata_offset + len(metadata_bytes)
    # directory entries' sizes do not depend on the offsets they contain
    dir_size = sum(_directory_entry_size(name, tensor.shape)
                   for name, tensor, _ in raw_payloads)
    payload_offset = _align(directory_offset + dir_size)

    directory_bytes = bytearray()
    payload_bytes = bytearray()
    payload_cursor = 0
    for name, tensor, raw in raw_payloads:
        padded = _align(len(raw))
        directory_bytes += _directory_entry(
            name, tensor.shape, payload_offset, payload_cursor, len(raw))
        payload_bytes += raw + b"\x00" * (padded - len(raw))
        payload_cursor += padded
    # zero padding so the payload starts exactly at payload_offset
    directory_bytes += b"\x00" * (payload_offset - directory_offset
                                  - len(directory_bytes))

    trailer_offset = payload_offset + len(payload_bytes)
    file_size = trailer_offset + TRAILER_SIZE
    if file_size > MAX_FILE_SIZE:
        raise SaphnetFormatError("WRITE_REFUSED",
                                 f"file would be {file_size} bytes, above the "
                                 f"v1 limit of {MAX_FILE_SIZE}")

    # --- header -----------------------------------------------------------
    header = struct.pack(
        "<8sHHIIIQQQQQ",
        MAGIC, FORMAT_VERSION, ARCH_VERSION, HEADER_SIZE, len(entries),
        0x1,  # flags bit0: integrity trailer present
        metadata_offset, directory_offset, payload_offset, trailer_offset,
        file_size,
    )
    assert len(header) == HEADER_SIZE

    # --- trailer ----------------------------------------------------------
    payload_crc = zlib.crc32(bytes(payload_bytes)) & 0xFFFFFFFF
    body = bytearray()
    body += header
    body += metadata_bytes
    body += directory_bytes
    body += payload_bytes
    file_crc = zlib.crc32(bytes(body)) & 0xFFFFFFFF
    trailer = struct.pack("<IIII", payload_crc, file_crc, TRAILER_SIZE, 0)
    trailer += b"\x00" * (TRAILER_SIZE - len(trailer))

    with open(path, "wb") as fh:
        fh.write(body)
        fh.write(trailer)

    return {
        "path": path, "bytes": file_size, "tensors": len(entries),
        "parameters": meta.total_parameters,
        "payload_crc32": f"{payload_crc:08x}",
        "file_crc32": f"{file_crc:08x}",
    }


def _directory_entry_size(name: str, shape) -> int:
    return (2 + len(name.encode("utf-8")) + 1 + 1 + 4 * len(shape) + 16)


def _directory_entry(name: str, shape, base_offset: int, rel_offset: int,
                     nbytes: int) -> bytes:
    raw_name = name.encode("utf-8")
    if len(raw_name) > 0xFFFF:
        raise SaphnetFormatError("WRITE_REFUSED", f"tensor name {name!r} too long")
    if len(shape) > MAX_TENSOR_NDIM:
        raise SaphnetFormatError("WRITE_REFUSED",
                                 f"tensor {name!r} has {len(shape)} dims, above "
                                 f"the v1 limit of {MAX_TENSOR_NDIM}")
    out = bytearray(struct.pack("<H", len(raw_name)))
    out += raw_name
    out += struct.pack("<BB", DTYPE_F32, len(shape))
    out += struct.pack(f"<{len(shape)}I", *shape)
    out += struct.pack("<QQ", base_offset + rel_offset, nbytes)
    return bytes(out)


def _descriptor_version() -> str:
    from SaphNet.chess.descriptors import DESCRIPTOR_VERSION
    return DESCRIPTOR_VERSION


# ---------------------------------------------------------------------------
# Reader / validator
# ---------------------------------------------------------------------------

def read_saphnet(path: str, *, verify_checksums: bool = True) -> SaphnetFile:
    """Parse and fully validate a ``.saphnet`` file.

    Raises :class:`SaphnetFormatError` for any structural, integrity or
    compatibility problem. Corruption tests rely on every field being
    checked, so the order is: header -> size -> section layout -> directory
    -> payload bounds -> required tensors -> checksums.
    """
    with open(path, "rb") as fh:
        data = fh.read()
    size = len(data)
    if size < HEADER_SIZE:
        raise SaphnetFormatError("TRUNCATED_FILE",
                                 f"file is {size} bytes, shorter than the "
                                 f"{HEADER_SIZE}-byte header")

    magic, fmt_version, arch_version, header_size, tensor_count, flags = \
        struct.unpack("<8sHHIII", data[:24])
    if magic != MAGIC:
        raise SaphnetFormatError("BAD_MAGIC",
                                 f"magic is {magic!r}, expected {MAGIC!r}")
    if fmt_version != FORMAT_VERSION:
        raise SaphnetFormatError("UNSUPPORTED_FORMAT_VERSION",
                                 f"format version {fmt_version}, this reader "
                                 f"supports {FORMAT_VERSION}")
    if arch_version != ARCH_VERSION:
        raise SaphnetFormatError("UNSUPPORTED_ARCH_VERSION",
                                 f"architecture version {arch_version}, this "
                                 f"reader supports {ARCH_VERSION}")
    if header_size != HEADER_SIZE:
        raise SaphnetFormatError("MALFORMED_HEADER",
                                 f"header size {header_size}, expected "
                                 f"{HEADER_SIZE}")

    (metadata_offset, directory_offset, payload_offset, trailer_offset,
     file_size) = struct.unpack("<QQQQQ", data[24:64])

    if file_size != size:
        raise SaphnetFormatError(
            "BAD_FILE_SIZE",
            f"header claims {file_size} bytes, file is {size} bytes "
            f"(truncated or extended)")
    if size != trailer_offset + TRAILER_SIZE:
        raise SaphnetFormatError("BAD_FILE_SIZE",
                                 f"trailer offset {trailer_offset} does not "
                                 f"match file size {size}")
    if not (HEADER_SIZE <= metadata_offset <= directory_offset
            <= payload_offset <= trailer_offset):
        raise SaphnetFormatError(
            "BAD_SECTION_OFFSETS",
            f"sections out of order: header={HEADER_SIZE}, metadata="
            f"{metadata_offset}, directory={directory_offset}, payload="
            f"{payload_offset}, trailer={trailer_offset}")

    r = _Reader(data)
    r.pos = metadata_offset
    metadata = _parse_metadata(r)
    if r.pos > directory_offset:
        raise SaphnetFormatError("MALFORMED_HEADER",
                                 "metadata overruns the directory section")

    # --- directory --------------------------------------------------------
    r.pos = directory_offset
    directory: list[TensorEntry] = []
    for i in range(tensor_count):
        try:
            name_len = r.u16(f"tensor {i} name length")
            if r.pos + name_len > len(data):
                raise SaphnetFormatError("TRUNCATED_FILE", "tensor name")
            name = data[r.pos:r.pos + name_len].decode("utf-8")
            r.pos += name_len
            dtype, ndim = struct.unpack("<BB", r.take(2, f"tensor {i} header"))
            if ndim > MAX_TENSOR_NDIM:
                raise SaphnetFormatError("INVALID_TENSOR_SHAPE",
                                         f"tensor {name!r} declares {ndim} dims")
            shape = struct.unpack(f"<{ndim}I",
                                  r.take(4 * ndim, f"tensor {i} shape"))
            offset, nbytes = struct.unpack("<QQ", r.take(16, f"tensor {i} extent"))
        except (UnicodeDecodeError, struct.error) as exc:
            raise SaphnetFormatError("TRUNCATED_FILE",
                                     f"directory entry {i} malformed: {exc}")
        if dtype not in _DTYPES:
            raise SaphnetFormatError("UNSUPPORTED_DTYPE",
                                     f"tensor {name!r} has dtype code "
                                     f"{dtype}, known: {sorted(_DTYPES)}")
        if any(d == 0 for d in shape) or any(d > (1 << 28) for d in shape):
            raise SaphnetFormatError("INVALID_TENSOR_SHAPE",
                                     f"tensor {name!r} has implausible shape "
                                     f"{shape}")
        directory.append(TensorEntry(name=name, dtype=dtype, shape=shape,
                                     offset=offset, nbytes=nbytes))
    if r.pos > payload_offset:
        raise SaphnetFormatError("BAD_SECTION_OFFSETS",
                                 "directory overruns the payload section")

    # names must be unique
    names = [e.name for e in directory]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise SaphnetFormatError("MALFORMED_HEADER",
                                 f"duplicate tensor names: {dup}")

    # --- payload bounds, alignment, overlap -------------------------------
    occupied: list[tuple[int, int, str]] = []
    for e in directory:
        width = _DTYPES[e.dtype][0]
        expected = width * e.numel()
        if e.nbytes != expected:
            raise SaphnetFormatError("INVALID_TENSOR_SHAPE",
                                     f"tensor {e.name!r}: declared {e.nbytes} "
                                     f"bytes but shape {e.shape} at dtype "
                                     f"{_DTYPES[e.dtype][1]} needs {expected}")
        if e.offset < payload_offset or e.offset + e.nbytes > trailer_offset:
            raise SaphnetFormatError(
                "INVALID_TENSOR_OFFSET",
                f"tensor {e.name!r} spans [{e.offset}, {e.offset + e.nbytes}) "
                f"outside the payload region [{payload_offset}, {trailer_offset})")
        if e.offset % PAYLOAD_ALIGN:
            raise SaphnetFormatError("UNALIGNED_TENSOR",
                                     f"tensor {e.name!r} at offset {e.offset} "
                                     f"is not {PAYLOAD_ALIGN}-byte aligned")
        start, end = e.offset, e.offset + _align(e.nbytes)
        for (s, e2, other) in occupied:
            if start < e2 and s < end:
                raise SaphnetFormatError(
                    "TENSOR_OVERLAP",
                    f"tensor {e.name!r} overlaps {other!r}")
        occupied.append((start, end, e.name))

    # --- architecture / descriptor compatibility --------------------------
    if metadata.arch_id != ARCH_ID_SIM_CHESS:
        raise SaphnetFormatError("ARCH_MISMATCH",
                                 f"architecture id {metadata.arch_id}, this "
                                 f"reader implements {ARCH_ID_SIM_CHESS} "
                                 f"(SIM chess-aware)")
    if metadata.relationship_dim != _expected_relationship_dim():
        raise SaphnetFormatError(
            "INCOMPATIBLE_DESCRIPTOR",
            f"file expects relationship_dim={metadata.relationship_dim}, "
            f"this build generates "
            f"{_expected_relationship_dim()}-channel descriptors")
    if metadata.descriptor_version != _descriptor_version():
        raise SaphnetFormatError(
            "INCOMPATIBLE_DESCRIPTOR",
            f"file descriptor version {metadata.descriptor_version!r}, this "
            f"build implements {_descriptor_version()!r}")
    _check_required_tensors(directory, metadata)

    # --- integrity --------------------------------------------------------
    if verify_checksums:
        payload = data[payload_offset:trailer_offset]
        payload_crc, file_crc, trailer_size, _reserved = struct.unpack(
            "<IIII", data[trailer_offset:trailer_offset + 16])
        if trailer_size != TRAILER_SIZE:
            raise SaphnetFormatError("MALFORMED_HEADER",
                                     f"trailer size {trailer_size}")
        if zlib.crc32(payload) & 0xFFFFFFFF != payload_crc:
            raise SaphnetFormatError("CHECKSUM_MISMATCH",
                                     "payload CRC32 does not match the trailer")
        if zlib.crc32(data[:trailer_offset]) & 0xFFFFFFFF != file_crc:
            raise SaphnetFormatError("CHECKSUM_MISMATCH",
                                     "whole-file CRC32 does not match the trailer")

    # --- tensor views -----------------------------------------------------
    tensors: dict[str, torch.Tensor] = {}
    for e in directory:
        raw = bytearray(data[e.offset:e.offset + e.nbytes])
        tensors[e.name] = torch.frombuffer(
            raw, dtype=torch.float32).reshape(e.shape).clone()

    header = {"magic": magic, "format_version": fmt_version,
              "arch_version": arch_version, "header_size": header_size,
              "tensor_count": tensor_count, "flags": flags,
              "metadata_offset": metadata_offset,
              "directory_offset": directory_offset,
              "payload_offset": payload_offset,
              "trailer_offset": trailer_offset, "file_size": file_size}
    return SaphnetFile(header=header, metadata=metadata, directory=directory,
                       tensors=tensors)


def load_state_dict(path: str) -> dict[str, torch.Tensor]:
    """Convenience: a parsed file's tensors as a load-ready state dict."""
    return read_saphnet(path).state_dict()


# ---------------------------------------------------------------------------
# Content-addressed naming (Stockfish-style)
# ---------------------------------------------------------------------------

def content_sha256(data: bytes) -> str:
    """SHA-256 of the file bytes (hex)."""
    return hashlib.sha256(data).hexdigest()


def hash_of_file(path: str) -> str:
    """SHA-256 of an existing ``.saphnet`` file (hex)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_filename(data: bytes, length: int = 12) -> str:
    """``sn-<hash>.saphnet`` — the canonical, content-addressed file name.

    Same convention as Stockfish's ``nn-<hash>.nnue``: the name embeds a
    prefix of the content hash, so identical exports are idempotent and a
    consumer can verify a file's name against its contents by recomputing
    the hash (no central registry, no version collisions).
    """
    return f"sn-{content_sha256(data)[:length]}.saphnet"


def _expected_relationship_dim() -> int:
    from SaphNet.chess.descriptors import RELATIONSHIP_DIM
    return RELATIONSHIP_DIM


def _check_required_tensors(directory: list[TensorEntry],
                            metadata: Metadata) -> None:
    """Every tensor the SIM-0.2 chess-aware architecture needs must be present.

    The expected set is derived from a freshly constructed reference model of
    the file's own configuration, so a mismatch means the file cannot
    implement the model it claims to describe.
    """
    from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig

    cfg = SaphNetSIMConfig(
        num_square_tokens=metadata.num_square_tokens,
        num_piece_tokens=metadata.num_piece_tokens,
        n_piece_types=metadata.n_piece_types,
        hidden_dim=metadata.hidden_dim,
        relationship_dim=metadata.relationship_dim,
        num_sim_blocks=metadata.num_sim_blocks,
        param_mode=metadata.param_mode,
        degree_mode=metadata.degree_mode,
        use_bias=metadata.use_bias,
        residual=metadata.residual_mode,
        piece_self=metadata.piece_self,
        dropout=0.0,
    )
    try:
        reference = {name: tuple(t.shape) for name, t
                     in SaphNetSIM(cfg).state_dict().items()}
    except Exception as exc:  # inconsistent config combination
        raise SaphnetFormatError("ARCH_MISMATCH",
                                 f"metadata describes an unbuildable model: "
                                 f"{exc}")
    present = {e.name: e.shape for e in directory}
    missing = sorted(set(reference) - set(present))
    if missing:
        raise SaphnetFormatError("MISSING_TENSOR",
                                 f"file omits required tensors: {missing}")
    extra = sorted(set(present) - set(reference))
    if extra:
        raise SaphnetFormatError("UNEXPECTED_TENSOR",
                                 f"file carries tensors the architecture does "
                                 f"not use: {extra}")
    for name, shape in reference.items():
        if tuple(present[name]) != shape:
            raise SaphnetFormatError(
                "SHAPE_MISMATCH",
                f"tensor {name!r}: file has shape {present[name]}, "
                f"architecture requires {shape}")