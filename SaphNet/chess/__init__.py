"""Chess-aware relationship generation for SaphNet (SIM-0.2)."""

from SaphNet.chess.descriptors import (
    CHANNEL_COUNT,
    RELATIONSHIP_DIM,
    color_class_of,
    piece_index_for,
)
from SaphNet.chess.features import PositionFeatures, compute_position_features
from SaphNet.chess.relationships import (
    RelationshipTensors,
    build_relationship_tensors,
    build_relationship_tensors_from_board,
)
from SaphNet.chess.dataset import (
    ModelInputs,
    RelationshipCache,
    build_inputs,
    build_targets,
    random_relationship_inputs,
    sample_positions,
    zeroed_relationship_inputs,
)

__all__ = [
    "CHANNEL_COUNT", "RELATIONSHIP_DIM", "color_class_of", "piece_index_for",
    "PositionFeatures", "compute_position_features",
    "RelationshipTensors", "build_relationship_tensors",
    "build_relationship_tensors_from_board",
    "ModelInputs", "RelationshipCache", "build_inputs", "build_targets",
    "random_relationship_inputs", "sample_positions", "zeroed_relationship_inputs",
]