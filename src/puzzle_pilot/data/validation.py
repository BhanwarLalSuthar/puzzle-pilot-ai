"""Validate policy samples and, when provided, their source observations."""

import re

import numpy as np

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.environment.rules import is_integer

from .encoding import FEATURE_SCHEMA_VERSION, FeatureChannel, encode_state
from .sample import SamplingMethod, StateIdentity, TrainingSample, state_identity


def _check_array(
    name: str, array: np.ndarray, shape: tuple[int, ...], dtype: type[np.generic]
) -> None:
    if not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != dtype:
        raise ValueError(
            f"{name} must be a NumPy array of shape {shape} and dtype {dtype.__name__}"
        )


def validate_sample(sample: TrainingSample, board: PuzzleBoard | None = None) -> None:
    """Raise ValueError for invalid structure, targets, or optional board semantics."""
    if (
        not is_integer(sample.feature_schema_version)
        or sample.feature_schema_version != FEATURE_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported feature schema version")
    size = sample.board_size
    if not is_integer(size) or size < 4:
        raise ValueError("board_size must be an integer >= 4")
    size = int(size)
    features = sample.features
    _check_array("features", features, (len(FeatureChannel), size, size), np.float32)
    if not features.flags.c_contiguous:
        raise ValueError("features must be C-contiguous")
    if not np.all((features == 0) | (features == 1)):
        raise ValueError("features must contain only finite binary values")

    legal, correct, distribution = (
        sample.legal_action_mask,
        sample.correct_action_mask,
        sample.target_distribution,
    )
    _check_array("legal_action_mask", legal, (size**2,), np.bool_)
    _check_array("correct_action_mask", correct, (size**2,), np.bool_)
    _check_array("target_distribution", distribution, (size**2,), np.float32)
    if not np.array_equal(legal, features[FeatureChannel.LEGAL_PLACEMENTS].ravel()):
        raise ValueError("legal_action_mask disagrees with feature channel 1")
    if np.any(correct & ~legal):
        raise ValueError("Correct actions must be legal")

    queens = features[FeatureChannel.QUEENS].ravel()
    if np.any(legal & (queens == 1)):
        raise ValueError("An occupied cell cannot have a legal placement")
    placed = tuple(np.flatnonzero(queens).tolist())
    remaining = size - len(placed)
    if (
        not is_integer(sample.placed_queen_count)
        or not is_integer(sample.remaining_queen_count)
        or sample.placed_queen_count != len(placed)
        or sample.remaining_queen_count != remaining
        or not 0 < remaining <= size
        or np.count_nonzero(correct) != remaining
    ):
        raise ValueError(
            "Queen counts and number of correct actions must describe a nonterminal state"
        )

    if not np.isfinite(distribution).all() or np.any(distribution < 0):
        raise ValueError("target_distribution must be finite and non-negative")
    if np.any(distribution[~correct] != 0) or not np.allclose(distribution[correct], 1 / remaining):
        raise ValueError("target_distribution must be uniform over correct actions only")
    if not np.isclose(distribution.sum(dtype=np.float64), 1.0):
        raise ValueError("target_distribution must sum to 1")

    if not isinstance(sample.sampling_method, SamplingMethod):
        raise ValueError("Invalid sampling_method")
    expert = sample.expert_action_id
    if expert is not None and (
        not is_integer(expert)
        or not 0 <= int(expert) < size**2
        or not correct[expert]
        or sample.sampling_method is not SamplingMethod.TRAJECTORY
    ):
        raise ValueError("Expert action must be a correct action on a trajectory sample")

    identity = sample.state_id
    if not isinstance(identity, StateIdentity) or not all(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
        for value in (identity.puzzle_id, identity.oriented_layout_id)
    ):
        raise ValueError("State identity must contain stable puzzle and oriented layout digests")
    if identity.placed_action_ids != placed:
        raise ValueError("State identity disagrees with the queen feature plane")
    if board is not None:
        if not np.array_equal(features, encode_state(board)):
            raise ValueError("Feature tensor disagrees with the observable board")
        if identity != state_identity(board):
            raise ValueError("State identity disagrees with the supplied board")
