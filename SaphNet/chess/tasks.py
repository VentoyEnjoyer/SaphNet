"""
SIM-0.3 relationship-dependent chess tasks.

Three independently testable tasks whose targets cannot be computed from
piece counts alone - they require board geometry, attacks, defenses, pawn
structure, or engine evaluation.

Task A: hanging-piece detection (per-piece classification)
Task B: pawn-structure evaluation (scalar regression)
Task C: Stockfish evaluation prediction (scalar regression)

All target definitions are deterministic and documented here; tests verify
each against hand-checked positions.

NOTHING in this module modifies the SIM architecture or the SIM-0.2
descriptor generator.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterator

import chess
import torch

from SaphNet.chess.features import compute_position_features
from SaphNet.chess.relationships import build_relationship_tensors_from_board

# ---------------------------------------------------------------------------
# Descriptor channel groups (used by ablations)
# ---------------------------------------------------------------------------

ATTACK_CHANNELS = (2, 3, 4, 5, 6)           # attacks + attack-type
DEFENSE_CHANNELS = (7, 15, 16, 17, 18)      # defended + attacker/defender counts
ALIGNMENT_CHANNELS = (8, 9, 10, 11, 12, 13, 14)
CONTROL_CHANNELS = (15, 16, 31)             # control + contested
PAWN_CHANNELS = (19, 20, 21, 22, 23, 32, 33, 34, 35, 36)
KING_CHANNELS = (24, 25, 26, 27, 28, 29)
OCCUPANCY_CHANNELS = (0, 1, 30)

DESCRIPTOR_GROUPS = {
    "occupancy": OCCUPANCY_CHANNELS,
    "attack": ATTACK_CHANNELS,
    "defense": DEFENSE_CHANNELS,
    "alignment": ALIGNMENT_CHANNELS,
    "control": CONTROL_CHANNELS,
    "pawn_structure": PAWN_CHANNELS,
    "king_safety": KING_CHANNELS,
}

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def ablate(tensors, group: str):
    """Zero out one descriptor group inside batched relationship tensors.

    Args:
        tensors: dict with sq_sq_rel/sq_pc_rel/pc_sq_rel/pc_pc_rel (or a tuple)
        group: key of DESCRIPTOR_GROUPS
    Returns:
        same-shaped structure with those channels multiplied by 0.
    """
    channels = set(DESCRIPTOR_GROUPS[group])
    mask = torch.ones(37)
    for c in channels:
        mask[c] = 0.0

    def zero(t: torch.Tensor) -> torch.Tensor:
        return t * mask.to(t.device) if t.shape[-1] == 37 else t

    if isinstance(tensors, dict):
        return {k: zero(v) for k, v in tensors.items()}
    return tuple(zero(t) if torch.is_tensor(t) else t for t in tensors)


# ---------------------------------------------------------------------------
# Task A: hanging-piece detection
# ---------------------------------------------------------------------------

LABEL_STRINGS = ("safe", "attacked_safe", "unfavourable_exchange", "hanging")
NUM_HANGING_CLASSES = 4


def see_net_for_attacker(piece_value: int, attacker_values: list[int],
                         defender_values: list[int]) -> int:
    """
    Static-exchange approximation (SEE-lite): net material the attacking side
    wins by capturing the piece and continuing the cheapest-first capture
    ladder.

    Simulated as an exchange of capturable "at-risk" values:

        attacker captures the piece on the square (+at_risk), then his own
        capturing piece becomes at_risk; the defender recaptures
        (-at_risk), and so on until one side runs out of pieces.

    Positive     -> attacker wins material by capturing.
    Non-positive -> the defender comes out even or better.

    Verified by hand: rook(5) vs rook alone -> +5 (rook dies free);
    rook vs rook+rook -> 0 (trade); queen(9) vs pawn -> +9;
    queen vs pawn+pawn -> +8; knight(3) vs bishop(3)+pawn(1) -> 0.

    Documented simplification: captures are geometric (pins, discovered
    attacks, x-rays and king-capture illegality are not modelled).
    """
    a = sorted(attacker_values)
    d = sorted(defender_values)
    gain = 0
    at_risk = float(piece_value)
    attacker_to_move = True
    i = j = 0
    while True:
        if attacker_to_move:
            if i >= len(a):
                break
            gain += at_risk      # attacker captures what stands on the square
            at_risk = a[i]       # his own capturing piece is now at risk
            i += 1
            attacker_to_move = False
        else:
            if j >= len(d):
                break
            gain -= at_risk      # defender captures the attacker's piece
            at_risk = d[j]       # the defender's piece is now at risk
            j += 1
            attacker_to_move = True
    return int(gain)


def hanging_label(board: chess.Board, square: int) -> int:
    """
    Per-piece tactical-vulnerability label for the piece ON `square`.

    0 safe                 - not attacked at all
    1 attacked_safe        - attacked but the exchange is not lost (net <= 0)
    2 unfavourable_exchange- attacked, defended, but the defender loses material
    3 hanging              - attacked, undefended, attacker wins material

    Distinguishes attacked-but-tactically-safe pieces from genuinely hanging
    ones (an attacked piece is NOT automatically hanging).
    """
    piece = board.piece_at(square)
    if piece is None:
        raise ValueError(f"no piece on {square}")
    enemy = not piece.color
    attacker_squares = list(board.attackers(enemy, square))
    if not attacker_squares:
        return 0

    defender_squares = [sq for sq in board.attackers(piece.color, square)
                        if sq != square]
    attacker_values = [PIECE_VALUES[board.piece_at(sq).piece_type]
                       for sq in attacker_squares]
    defender_values = [PIECE_VALUES[board.piece_at(sq).piece_type]
                       for sq in defender_squares]

    net = see_net_for_attacker(PIECE_VALUES[piece.piece_type],
                               attacker_values, defender_values)
    if net > 0:
        return 3 if not defender_values else 2
    return 1


# ---------------------------------------------------------------------------
# Task B: pawn-structure evaluation
# ---------------------------------------------------------------------------

PAWN_STRUCTURE_WEIGHTS = {
    "passed": 1.0,
    "isolated": -0.5,
    "doubled": -0.3,
    "connected": 0.4,
    "backward": -0.4,
    "majority": 0.3,
    "king_proximity_passed": 0.5,
}


def pawn_structure_score(board: chess.Board, color: chess.Color) -> float:
    """
    Documented deterministic pawn-structure score for one colour.

    passed      +1.0 * (0.5 + advancement/6) per passed pawn
    isolated    -0.5 per isolated pawn
    doubled     -0.3 per pawn in a doubled file
    connected   +0.4 per pawn defended by a friendly pawn
    backward    -0.4 per backward pawn (advance blocked, no pawn behind,
                not connected)
    majority    +0.3 if this colour has strictly more pawns than the opponent
    king zone   +0.5 per passed pawn within 3 squares (Chebyshev) of the
                enemy king

    Uses python-chess attack maps; no randomness, no engine calls.
    """
    pawns = [sq for sq, p in board.piece_map().items()
             if p.piece_type == chess.PAWN and p.color == color]
    enemy_king = board.king(not color)
    files = {chess.square_file(sq) for sq in pawns}
    score = 0.0
    fwd = 1 if color == chess.WHITE else -1

    # pawn-attack masks of friendly pawns (geometry, not legality)
    friendly_attacked = set()
    for sq in pawns:
        friendly_attacked.update(board.attacks(sq))

    for sq in pawns:
        f, r = chess.square_file(sq), chess.square_rank(sq)

        # passed: no enemy pawn ahead on this or an adjacent file
        passed = True
        for df in (-1, 0, 1):
            nf = f + df
            if not 0 <= nf <= 7:
                continue
            for t, p in board.piece_map().items():
                if p.piece_type == chess.PAWN and p.color != color \
                        and chess.square_file(t) == nf \
                        and (chess.square_rank(t) - r) * fwd > 0:
                    passed = False
        if passed:
            advance = r if color == chess.WHITE else 7 - r
            score += PAWN_STRUCTURE_WEIGHTS["passed"] * (0.5 + advance / 6.0)
            if enemy_king is not None:
                if max(abs(chess.square_file(enemy_king) - f),
                       abs(chess.square_rank(enemy_king) - r)) <= 3:
                    score += PAWN_STRUCTURE_WEIGHTS["king_proximity_passed"]

        if not ({f - 1, f + 1} & files):
            score += PAWN_STRUCTURE_WEIGHTS["isolated"]
        if sum(1 for t in pawns if chess.square_file(t) == f) >= 2:
            score += PAWN_STRUCTURE_WEIGHTS["doubled"]
        if sq in friendly_attacked:
            score += PAWN_STRUCTURE_WEIGHTS["connected"]

        adv = sq + 8 * fwd
        blocked = (0 <= adv < 64 and chess.square_file(adv) == f
                   and board.piece_at(adv) is not None)
        behind = any(chess.square_rank(t) != r
                     and (chess.square_rank(t) - r) * -fwd > 0
                     and abs(chess.square_file(t) - f) <= 1 for t in pawns)
        if blocked and not behind and sq not in friendly_attacked:
            score += PAWN_STRUCTURE_WEIGHTS["backward"]

    enemy_pawns = sum(1 for _sq, p in board.piece_map().items()
                      if p.piece_type == chess.PAWN and p.color != color)
    if len(pawns) > enemy_pawns:
        score += PAWN_STRUCTURE_WEIGHTS["majority"]
    return score


def task_b_target(board: chess.Board) -> float:
    """tanh-bounded pawn-structure score: STM colour minus opponent colour."""
    stm = board.turn
    return math.tanh((pawn_structure_score(board, stm)
                      - pawn_structure_score(board, not stm)) / 3.0)


# ---------------------------------------------------------------------------
# Task C: Stockfish evaluation prediction
# ---------------------------------------------------------------------------

CP_SCALE = 400.0
MATE_SPEED_CAP = 9


def stockfish_target(stm_cp: int | None, stm_mate: int | None) -> float:
    """
    Normalized STM-relative evaluation in (-1, 1).

    centipawn: tanh(cp / 400)
    mate in N : sign * (1 - (N-1)/9), with N clamped to 1..9
                (mate in 1 -> +-1.0, mate in 9 -> +-0.111)

    Mate scores never pass through the centipawn transform.
    """
    if stm_mate is not None:
        n = max(1, min(abs(stm_mate), MATE_SPEED_CAP))
        base = 1.0 - (n - 1) / 9.0
        return math.copysign(base, stm_mate)
    return math.tanh((stm_cp or 0) / CP_SCALE)


def stockfish_target_pawn_units(white_cp: int | None, mate: int | None) -> float:
    """
    Task C target in the **pipeline's pawn-like units**, White perspective.

    This is the corrected Task C generator used by ``experiments/exp_task_c.py``:

      * centipawn rows: ``white_cp / 100`` — identical to the pipeline target
        used by the SIM-0.2 baseline, so the comparison is like-for-like;
      * mate rows: ``sign * (15 - (N-1))`` for N in 1..15 — an explicit
        mate-speed-scaled value inside the pipeline's +/-15 range, instead of
        the dataset's +/-1500 clamp.

    ``stockfish_target`` (above) is kept for historical SIM-0.3 parity; it
    applied the side-to-move centipawn column as if it were White-perspective
    (wrong sign for Black-to-move positions) and normalised into (-1, 1),
    which is neither the pipeline's unit nor its perspective.
    """
    if mate is not None:
        n = max(1, min(abs(mate), 15))
        return math.copysign(15.0 - (n - 1), mate)
    return (white_cp or 0) / 100.0


def task_c_targets_pawn_units(rows: list[dict]) -> torch.Tensor:
    return torch.tensor([[stockfish_target_pawn_units(r["white_cp"], r["stm_mate"])]
                         for r in rows], dtype=torch.float32)


def load_stockfish_csv(path: str | Path) -> list[dict]:
    """Load a depth-16 Stockfish-labelled dataset (FEN + scores + metadata)."""
    rows = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            mate_raw = row["evaluation_mate"].strip()
            stm_mate = int(float(mate_raw)) if mate_raw else None
            cp_raw = row["evaluation_stm_cp"].strip()
            # mate rows carry the 9999x sentinel in the cp column
            stm_cp = None if (stm_mate is not None or not cp_raw) else int(float(cp_raw))
            white_raw = row["evaluation_white_cp"].strip()
            # the cleaned CSV clamps the White-perspective column to +/-1500
            white_cp = None if not white_raw else int(float(white_raw))
            rows.append({
                "fen": row["fen"],
                "position_key": row["position_key"],
                "stm_cp": stm_cp,
                "white_cp": white_cp,
                "stm_mate": stm_mate,
                "depth": int(row["depth"]),
                "nodes": int(row["nodes"]),
                "game_phase": row["game_phase"],
                "best_move": row["best_move"],
                "game_signature": (row["date"], row["site"], row["white_elo"],
                                   row["black_elo"], row["game_result"]),
            })
    return rows


def task_c_targets(rows: list[dict]) -> torch.Tensor:
    return torch.tensor([[stockfish_target(r["stm_cp"], r["stm_mate"])]
                         for r in rows], dtype=torch.float32)


# ---------------------------------------------------------------------------
# Shared split utilities
# ---------------------------------------------------------------------------

def position_splits(boards: list[chess.Board],
                    fractions=(0.7, 0.15, 0.15), seed: int = 0
                    ) -> dict[str, list[chess.Board]]:
    """
    Deterministic, position-disjoint splits. Deduplicates by FEN first, so no
    position can appear in two splits.
    """
    seen: set[str] = set()
    unique = []
    for b in boards:
        if b.fen() not in seen:
            seen.add(b.fen())
            unique.append(b)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(unique), generator=g).tolist()
    n = len(unique)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    return {
        "train": [unique[i] for i in perm[:n_train]],
        "val": [unique[i] for i in perm[n_train:n_train + n_val]],
        "test": [unique[i] for i in perm[n_train + n_val:]],
    }