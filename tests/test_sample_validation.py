"""Validation errors for broken sample payloads and observable semantics."""

from dataclasses import replace

import numpy as np
import pytest

from puzzle_pilot.data import (
    FeatureChannel,
    TrainingSample,
    VerifiedSolution,
    trajectory_samples,
    validate_sample,
)
from puzzle_pilot.environment import PuzzleBoard


@pytest.fixture
def empty_sample(verified_solution: VerifiedSolution) -> TrainingSample:
    return trajectory_samples(verified_solution)[0]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("features", np.zeros((9, 4, 4), dtype=np.float32), "features"),
        ("features", np.zeros((10, 4, 4), dtype=np.float64), "features"),
        ("features", np.full((10, 4, 4), np.nan, dtype=np.float32), "finite binary"),
        ("features", np.ones((10, 4, 4), dtype=np.float32)[:, :, ::-1], "C-contiguous"),
        ("legal_action_mask", np.ones(15, dtype=bool), "legal_action_mask"),
        ("legal_action_mask", np.ones(16, dtype=np.int8), "legal_action_mask"),
        ("legal_action_mask", np.zeros(16, dtype=bool), "disagrees"),
        ("correct_action_mask", np.ones(16, dtype=np.float32), "correct_action_mask"),
        ("correct_action_mask", np.zeros(16, dtype=bool), "Queen counts"),
        ("target_distribution", np.ones(16, dtype=np.float64), "target_distribution"),
        ("target_distribution", np.full(16, np.inf, dtype=np.float32), "finite"),
        ("target_distribution", -np.ones(16, dtype=np.float32), "non-negative"),
        ("target_distribution", np.full(16, 1 / 16, dtype=np.float32), "uniform"),
        ("target_distribution", np.zeros(16, dtype=np.float32), "uniform"),
        ("expert_action_id", 0, "Expert action"),
        ("expert_action_id", True, "Expert action"),
        ("placed_queen_count", 1, "Queen counts"),
        ("remaining_queen_count", 0, "Queen counts"),
        ("feature_schema_version", 99, "schema"),
        ("sampling_method", "seed:42", "sampling_method"),
    ],
)
def test_sample_rejects_invalid_fields(
    empty_sample: TrainingSample, field: str, value: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_sample(replace(empty_sample, **{field: value}))


def test_correct_subset_mask_and_observable_feature_semantics(
    empty_sample: TrainingSample, corrected_board: PuzzleBoard
) -> None:
    legal = empty_sample.legal_action_mask.copy()
    legal[1] = False
    features = empty_sample.features.copy()
    features[FeatureChannel.LEGAL_PLACEMENTS] = legal.reshape(4, 4)
    with pytest.raises(ValueError, match="Correct actions must be legal"):
        validate_sample(replace(empty_sample, features=features, legal_action_mask=legal))

    empty_sample.features[FeatureChannel.TOP_BOUNDARY, 0, 0] = 0
    validate_sample(empty_sample)
    with pytest.raises(ValueError, match="observable board"):
        validate_sample(empty_sample, corrected_board)


def test_metadata_and_payload_separation(empty_sample: TrainingSample) -> None:
    identity = replace(empty_sample.state_id, placed_action_ids=(1,))
    with pytest.raises(ValueError, match="queen feature plane"):
        validate_sample(replace(empty_sample, state_id=identity))
    identity = replace(empty_sample.state_id, puzzle_id="seed-and-hidden-queen-information")
    with pytest.raises(ValueError, match="digests"):
        validate_sample(replace(empty_sample, state_id=identity))
