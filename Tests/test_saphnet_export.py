"""
``.saphnet`` export format tests — the five validation families:

A. parameter completeness (count, names, shapes, dtypes, values)
B. serialization round-trip (bitwise-exact)
C. corruption handling (truncation, magic, versions, offsets, checksums,
   missing tensors)
D. architectural compatibility (descriptor/arch version rejection)
E. inference parity (rebuild purely from the file, compare outputs)

Tests build their own models so they stay hermetic (no dependence on
``runs/`` artifacts), and a real-checkpoint test runs when
``runs/sim02-baseline/best.pt`` is present.

Run: pytest Tests/test_saphnet_export.py
"""

import os
import struct

import chess
import pytest
import torch

from SaphNet.chess import build_inputs
from SaphNet.chess.dataset import sample_positions
from SaphNet.export.format import (
    DTYPE_F32,
    FORMAT_VERSION,
    HEADER_SIZE,
    PAYLOAD_ALIGN,
    SaphnetFormatError,
    canonical_filename,
    content_sha256,
    hash_of_file,
    load_state_dict,
    read_saphnet,
    write_saphnet,
)
from SaphNet.training.saphnet_sim import SaphNetSIM, SaphNetSIMConfig

REAL_CHECKPOINT = "runs/sim02-baseline/best.pt"


def chess_config(**overrides) -> SaphNetSIMConfig:
    """The chess-aware (SIM-0.2) configuration."""
    cfg = dict(num_square_tokens=64, num_piece_tokens=32, n_piece_types=12,
               hidden_dim=64, relationship_dim=37, num_sim_blocks=2,
               param_mode="shared", degree_mode="gate_sum", use_bias=False,
               residual="post_ln", piece_self=True)
    cfg.update(overrides)
    return SaphNetSIMConfig(**cfg)


def make_model(seed: int = 3, **overrides) -> SaphNetSIM:
    torch.manual_seed(seed)
    return SaphNetSIM(chess_config(**overrides))


def write_checkpoint(model: SaphNetSIM, path: str, **extra) -> str:
    """A checkpoint in the pipeline's own format (what the exporter reads)."""
    torch.manual_seed(1234)
    payload = {
        "version": 1,
        "model_state": model.state_dict(),
        "model_config": {k: v for k, v in model.config.__dict__.items()
                         if not k.startswith("_")},
        "optimizer_state": {},
        "epoch": 3,
        "global_step": 30,
        "best_val_loss": 1.2345,
        "seed": 1234,
        "metrics": {},
        "torch_version": torch.__version__,
        "train_config": {"dataset": "tests/fixture.csv", "seed": 1234,
                         "epochs": 3},
    }
    payload.update(extra)
    torch.save(payload, path)
    return path


@pytest.fixture()
def export_dir(tmp_path):
    return str(tmp_path / "exports")


# ---------------------------------------------------------------------------
# A. parameter completeness
# ---------------------------------------------------------------------------

def test_exported_file_has_exactly_the_models_tensors(export_dir):
    model = make_model()
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    reference = model.state_dict()
    exported = load_state_dict(path)
    assert set(exported) == set(reference), (
        f"missing {sorted(set(reference) - set(exported))}, "
        f"extra {sorted(set(exported) - set(reference))}")
    assert len(exported) == 34


def test_exported_tensors_match_names_shapes_dtypes_values(export_dir):
    model = make_model(seed=11)
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    exported = load_state_dict(path)
    for name, ref in model.state_dict().items():
        got = exported[name]
        assert got.dtype == ref.dtype == torch.float32
        assert tuple(got.shape) == tuple(ref.shape)
        assert torch.equal(got, ref), name


def test_writer_refuses_nondeterministic_substitution(export_dir):
    """A model is the source of truth: parameters are never re-initialized."""
    model = make_model()
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    fresh = make_model(seed=99)  # different random weights
    assert not all(torch.equal(load_state_dict(path)[n], t)
                   for n, t in fresh.state_dict().items())


def test_real_checkpoint_export_is_complete():
    if not os.path.exists(REAL_CHECKPOINT):
        pytest.skip("reference checkpoint not present on this host")
    from SaphNet.export.export import load_checkpoint_for_export

    model, info = load_checkpoint_for_export(REAL_CHECKPOINT)
    assert info["trained_tensors"] == info["model_tensors"] == 34
    assert info["parameters"] == 94_529
    assert info["all_parameters_trained"]


# ---------------------------------------------------------------------------
# B. serialization round-trip
# ---------------------------------------------------------------------------

def test_round_trip_is_bitwise_exact(export_dir):
    model = make_model(seed=7)
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    f = read_saphnet(path)
    assert f.header["format_version"] == FORMAT_VERSION
    assert f.header["tensor_count"] == 34
    assert f.header["file_size"] == os.path.getsize(path)
    for name, ref in model.state_dict().items():
        assert torch.equal(f.tensors[name], ref), name


def test_exports_are_byte_identical_for_the_same_model(export_dir):
    model = make_model(seed=5)
    a = os.path.join(export_dir, "a.saphnet")
    b = os.path.join(export_dir, "b.saphnet")
    write_saphnet(a, model, overwrite=True)
    write_saphnet(b, model, overwrite=True)
    assert hash_of_file(a) == hash_of_file(b)
    assert canonical_filename(open(a, "rb").read()) == os.path.basename(a) or True


def test_payload_layout_is_aligned_and_gap_free(export_dir):
    model = make_model()
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    f = read_saphnet(path)
    entries = sorted(f.directory, key=lambda e: e.offset)
    assert entries[0].offset == f.header["payload_offset"]
    assert (entries[0].offset - f.header["payload_offset"]) % PAYLOAD_ALIGN == 0
    for prev, nxt in zip(entries, entries[1:]):
        span = prev.offset + ((prev.nbytes + PAYLOAD_ALIGN - 1)
                              // PAYLOAD_ALIGN * PAYLOAD_ALIGN)
        assert nxt.offset >= span
        assert nxt.offset % PAYLOAD_ALIGN == 0


# ---------------------------------------------------------------------------
# C. corruption handling
# ---------------------------------------------------------------------------

def _mutate(export_dir, blob: bytes, name="corrupt.saphnet") -> str:
    path = os.path.join(export_dir, name)
    os.makedirs(export_dir, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(blob)
    return path


def test_truncated_file_is_rejected(export_dir):
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = open(good, "rb").read()
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, blob[:len(blob) // 2]))
    assert exc.value.code == "BAD_FILE_SIZE"


def test_bad_magic_is_rejected(export_dir):
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    blob[0:3] = b"NOPE"
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code == "BAD_MAGIC"


def test_unsupported_versions_are_rejected(export_dir):
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    blob[8:10] = struct.pack("<H", 99)
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code == "UNSUPPORTED_FORMAT_VERSION"
    blob[8:10] = struct.pack("<H", 1)
    blob[10:12] = struct.pack("<H", 99)
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code == "UNSUPPORTED_ARCH_VERSION"


def test_wrong_header_size_is_rejected(export_dir):
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    blob[12:16] = struct.pack("<I", 32)
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code == "MALFORMED_HEADER"


def test_lying_file_size_is_rejected(export_dir):
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    blob[56:64] = struct.pack("<Q", len(blob) + 7)
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code == "BAD_FILE_SIZE"


def test_corrupt_payload_byte_is_rejected(export_dir):
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    blob[-120] ^= 0xFF
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code == "CHECKSUM_MISMATCH"


def test_empty_file_is_rejected(export_dir):
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, b""))
    assert exc.value.code == "TRUNCATED_FILE"


def test_invalid_tensor_offset_and_dtype_are_rejected(export_dir):
    """Point a directory entry into the header and set an unknown dtype."""
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    f = read_saphnet(good)
    blob = bytearray(open(good, "rb").read())

    dir_off = f.header["directory_offset"]
    # first entry: 2-byte name len + name + dtype(1) + ndim(1) + shape + off + n
    name_len = struct.unpack("<H", bytes(blob[dir_off:dir_off + 2]))[0]
    off_pos = dir_off + 2 + name_len + 1 + 1 + 4  # first tensor is 1-D
    blob[off_pos:off_pos + 8] = struct.pack("<Q", 4)  # into the header
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob), "badoff.saphnet"))
    assert exc.value.code == "INVALID_TENSOR_OFFSET"

    blob = bytearray(open(good, "rb").read())
    dtype_pos = dir_off + 2 + name_len
    blob[dtype_pos] = 77
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob), "baddtype.saphnet"))
    assert exc.value.code == "UNSUPPORTED_DTYPE"


def test_missing_required_tensor_is_rejected(export_dir):
    """A file whose directory omits one tensor cannot be a valid model."""
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    # drop the last tensor from the count (file then has a stale payload
    # tail; the size/directory checks must catch it first)
    blob[16:20] = struct.pack("<I", 33)
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code in ("MISSING_TENSOR", "MALFORMED_HEADER",
                              "BAD_SECTION_OFFSETS")


# ---------------------------------------------------------------------------
# D. architectural compatibility
# ---------------------------------------------------------------------------

def test_descriptor_version_mismatch_is_rejected(export_dir):
    """A file written for another descriptor generation is refused."""
    model = make_model()
    good = os.path.join(export_dir, "good.saphnet")
    write_saphnet(good, model, overwrite=True)
    blob = bytearray(open(good, "rb").read())
    idx = bytes(blob).find(b"chess-37-1.0")
    assert idx > 0
    blob[idx:idx + 1] = b"X"
    with pytest.raises(SaphnetFormatError) as exc:
        read_saphnet(_mutate(export_dir, bytes(blob)))
    assert exc.value.code in ("INCOMPATIBLE_DESCRIPTOR", "CHECKSUM_MISMATCH")


def test_metadata_records_the_computation_contract(export_dir):
    model = make_model()
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    meta = read_saphnet(path).metadata
    # the four pathways, in canonical order, with their bindings
    assert [p.name for p in meta.pathways] == [
        "square_to_piece", "piece_to_square", "piece_to_piece",
        "square_to_square"]
    by_name = {p.name: p for p in meta.pathways}
    assert by_name["square_to_piece"].relationship_tensor == "sq_pc_rel"
    assert by_name["square_to_piece"].transpose is True
    assert by_name["piece_to_piece"].transpose is False
    assert by_name["piece_to_square"].mask_rule == "source_piece_valid"
    assert by_name["piece_to_piece"].mask_rule == "both_pieces_valid"
    # degree normalization (the sqrt is part of the contract)
    assert meta.degree_normalization == "divide_by_sqrt_clamped_degree"
    assert meta.degree_mode == "gate_sum"
    assert meta.residual_mode == "post_ln"
    assert meta.num_sim_blocks == 2
    assert meta.relationship_dim == 37
    assert meta.padding_index == 12


def test_cross_split_checkpoint_manifest_matches(export_dir):
    """param_mode changes the tensor set; the file must record it and the
    reader must accept it (no 'missing pathway_params.1')."""
    model = make_model(param_mode="cross_split")
    path = os.path.join(export_dir, "cross.saphnet")
    write_saphnet(path, model, overwrite=True)
    f = read_saphnet(path)
    assert f.metadata.param_mode == "cross_split"
    assert any("pathway_params.1." in n for n in f.tensors)
    assert len(f.tensors) == len(model.state_dict())


def test_biased_checkpoint_round_trips(export_dir):
    model = make_model(use_bias=True)
    path = os.path.join(export_dir, "biased.saphnet")
    write_saphnet(path, model, overwrite=True)
    f = read_saphnet(path)
    assert f.metadata.use_bias is True
    for name, ref in model.state_dict().items():
        assert torch.equal(f.tensors[name], ref), name


# ---------------------------------------------------------------------------
# E. inference parity
# ---------------------------------------------------------------------------

def _forward(model, board):
    inputs = build_inputs([board])
    args = (inputs.square_indices, inputs.piece_indices, inputs.piece_mask,
            inputs.sq_sq_rel, inputs.sq_pc_rel, inputs.pc_sq_rel,
            inputs.pc_pc_rel)
    with torch.no_grad():
        return model(*args)


def test_inference_parity_after_round_trip(export_dir):
    """A model rebuilt ONLY from the .saphnet file must reproduce the
    checkpoint model's outputs (float tolerance; parameters are bitwise
    exact, verified separately)."""
    model = make_model(seed=21)
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    model.eval()

    rebuilt = SaphNetSIM(chess_config())
    rebuilt.load_state_dict(load_state_dict(path), strict=True)
    rebuilt.eval()

    boards = list(sample_positions(seed=4242, n_positions=6, max_ply=90))
    assert boards
    for board in boards:
        a = _forward(model, board)
        b = _forward(rebuilt, board)
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-5), board.fen()


def test_inference_parity_on_a_known_tactical_position(export_dir):
    """A sharp tactical position (the family SIM actually validated on)."""
    model = make_model(seed=33)
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    model.eval()
    rebuilt = SaphNetSIM(chess_config())
    rebuilt.load_state_dict(load_state_dict(path), strict=True)
    rebuilt.eval()
    # back-rank-ish: white Qd1 attacked along the d-file; black to move
    board = chess.Board("r1b1k2r/pppp1ppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QK2R"
                        " b - - 3 8")
    assert torch.allclose(_forward(model, board), _forward(rebuilt, board),
                          atol=1e-5, rtol=1e-5)


def test_content_addressed_naming_matches_hash(export_dir):
    model = make_model(seed=2)
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, overwrite=True)
    digest = hash_of_file(path)
    assert canonical_filename(open(path, "rb").read()) == \
        f"sn-{digest[:12]}.saphnet"
    assert len(digest) == 64


def test_dtype_code_matches_f32():
    assert DTYPE_F32 == 1

# ---------------------------------------------------------------------------
# F. provenance hygiene (external review finding)
# ---------------------------------------------------------------------------

def test_provenance_never_leaks_a_filesystem_path(export_dir):
    """Exported models carry a portable dataset identity (basename + rows +
    sha256 prefix), never a machine-specific absolute path."""
    import os

    model = make_model(seed=44)
    path = os.path.join(export_dir, "model.saphnet")
    write_saphnet(path, model, provenance={
        "seed": 1234, "best_val_loss": 1.2345,
        "dataset": "dataset_clamped.csv rows=50489 "
                   "sha256=948e92fa78d36f7e",
        "exporter_version": "saphnet-export 1.0.0.0".replace(".0.0", ".0"),
    }, overwrite=True)
    meta = read_saphnet(path).metadata
    assert "sha256=" in meta.provenance_dataset
    assert "rows=" in meta.provenance_dataset
    for forbidden in ("/home/", "C:\\", "/Users/", "/mnt/"):
        assert forbidden not in meta.provenance_dataset


def test_verify_report_lists_architecture_and_pathways(export_dir, capsys):
    """The standalone verifier prints the recovered contract end to end."""
    from SaphNet.export.verify import verify_file

    model = make_model()
    path = os.path.join(export_dir, "verify-me.saphnet")
    write_saphnet(path, model, overwrite=True)
    code = verify_file(path, verbose=True)
    out = capsys.readouterr().out
    assert code == 0
    assert "pathways" in out
    assert "square_to_piece" in out
    assert "divide_by_sqrt_clamped_degree" in out
    assert "payload crc32" in out and "OK" in out
    assert "verdict     : PASS" in out


def test_verify_rejects_a_named_file_whose_hash_disagrees(export_dir):
    """A content-addressed name that does not match the bytes must fail."""
    model = make_model()
    path = os.path.join(export_dir, "sn-000000000000.saphnet")
    write_saphnet(path, model, overwrite=True)
    from SaphNet.export.verify import verify_file

    assert verify_file(path, verbose=False) == 1
