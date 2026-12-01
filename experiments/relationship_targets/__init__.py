"""Relationship-target generators for SIM-0.5."""

from experiments.relationship_targets.king_safety import generate_king_safety_target
from experiments.relationship_targets.tactical import generate_tactical_target
from experiments.relationship_targets.coordination import generate_coordination_target
from experiments.relationship_targets.attack import generate_attack_target
from experiments.relationship_targets.defense import generate_defense_target

__all__ = [
    "generate_king_safety_target",
    "generate_tactical_target",
    "generate_coordination_target",
    "generate_attack_target",
    "generate_defense_target",
]