"""Deterministic trajectory, unique subset sampling, and oriented deduplication."""

import random
from collections import Counter

import numpy as np
import pytest

from puzzle_pilot.data import (
    SamplingMethod,
    VerifiedSolution,
    deduplicate_samples,
    random_subset_samples,
    state_identity,
    stratified_samples,
    trajectory_samples,
    validate_sample,
)
from puzzle_pilot.data.sampling import _combination_mask, _combination_rank, _draw_ranks
from puzzle_pilot.environment import PuzzleBoard, decode_action


def test_expert_sequence_uses_preplacement_states(
    corrected_board: PuzzleBoard, verified_solution: VerifiedSolution
) -> None:
    samples = trajectory_samples(verified_solution)
    assert len(samples) == corrected_board.size == 4
    assert [s.expert_action_id for s in samples] == [1, 7, 8, 14]
    assert [s.placed_queen_count for s in samples] == [0, 1, 2, 3]
    assert [s.remaining_queen_count for s in samples] == [4, 3, 2, 1]
    assert not corrected_board.queens.any()
    replay = corrected_board.copy()
    for sample, action in zip(samples, verified_solution.action_ids, strict=True):
        assert sample.sampling_method is SamplingMethod.TRAJECTORY
        validate_sample(sample, replay)
        replay.place_queen(*decode_action(action, 4))
    assert replay.is_solved()


@pytest.mark.parametrize("sampler", [random_subset_samples, stratified_samples])
def test_all_fifteen_subsets(sampler, verified_solution: VerifiedSolution) -> None:
    samples = sampler(verified_solution, 15, seed=9)
    assert len({s.state_id for s in samples}) == 15
    assert Counter(s.placed_queen_count for s in samples) == {0: 1, 1: 4, 2: 6, 3: 4}
    assert all(s.expert_action_id is None for s in samples)
    assert len(sampler(verified_solution, 14, seed=9, include_empty=False)) == 14
    with pytest.raises(ValueError, match="only 14"):
        sampler(verified_solution, 15, seed=9, include_empty=False)


@pytest.mark.parametrize("sampler", [random_subset_samples, stratified_samples])
def test_reproducibility_and_rng_isolation(sampler, verified_solution: VerifiedSolution) -> None:
    python_state = random.getstate()
    old_numpy = np.random.get_state()
    first = sampler(verified_solution, 7, seed=8)
    other = sampler(verified_solution, 7, seed=8)
    assert [s.state_id for s in first] == [s.state_id for s in other]
    assert first[0].placed_queen_count == 0
    assert len({s.state_id for s in first}) == 7
    assert random.getstate() == python_state
    newer_numpy = np.random.get_state()
    assert old_numpy[0] == newer_numpy[0] and old_numpy[2:] == newer_numpy[2:]
    np.testing.assert_array_equal(newer_numpy[1], old_numpy[1])


@pytest.mark.parametrize("sampler", [random_subset_samples, stratified_samples])
@pytest.mark.parametrize("count", [0, -1, True, 1.0, 16])
def test_invalid_or_exhausted_count(
    sampler, count: int, verified_solution: VerifiedSolution
) -> None:
    with pytest.raises(ValueError, match="count|only 15"):
        sampler(verified_solution, count, seed=0)


@pytest.mark.parametrize("seed", [-1, True, 1.0])
def test_invalid_seed(seed: int, verified_solution: VerifiedSolution) -> None:
    with pytest.raises(ValueError, match="seed"):
        stratified_samples(verified_solution, 1, seed=seed)


def test_stratification_redistributes_capped_depths(verified_solution: VerifiedSolution) -> None:
    depths = Counter(s.placed_queen_count for s in stratified_samples(verified_solution, 8, seed=9))
    assert depths == {0: 1, 1: 3, 2: 2, 3: 2}


@pytest.mark.parametrize("sampler", [random_subset_samples, stratified_samples])
def test_deduplicate_or_exclude_trajectory_states(
    sampler, verified_solution: VerifiedSolution
) -> None:
    trajectory = trajectory_samples(verified_solution)
    all_subsets = sampler(verified_solution, 15, seed=12)
    merged = deduplicate_samples(trajectory, all_subsets)
    assert len(merged) == 15
    assert all(merged[i] is sample for i, sample in enumerate(trajectory))
    excluded = {sample.state_id for sample in trajectory}
    remaining = sampler(verified_solution, 11, seed=12, exclude=excluded)
    assert len({sample.state_id for sample in remaining}) == 11
    assert all(sample.state_id not in excluded for sample in remaining)
    with pytest.raises(ValueError, match="only 11"):
        sampler(verified_solution, 12, seed=12, exclude=excluded)


def test_orientation_and_placed_coordinates_in_identity(corrected_board: PuzzleBoard) -> None:
    rotated = PuzzleBoard(np.rot90(corrected_board.regions))
    original = state_identity(corrected_board)
    shifted = state_identity(rotated)
    assert original.puzzle_id == shifted.puzzle_id
    assert original.oriented_layout_id != shifted.oriented_layout_id
    corrected_board.place_queen(0, 1)
    corrected_board.place_queen(1, 3)
    another = corrected_board.copy()
    another.reset()
    another.place_queen(1, 3)
    another.place_queen(0, 1)
    assert state_identity(corrected_board) == state_identity(another) != original
    assert state_identity(another).placed_action_ids == (1, 7)


def test_payload_arrays_are_independent_between_samples(
    verified_solution: VerifiedSolution,
) -> None:
    samples = trajectory_samples(verified_solution)
    for name in ("features", "legal_action_mask", "correct_action_mask", "target_distribution"):
        array = getattr(samples[0], name)
        other = getattr(samples[1], name)
        assert not np.shares_memory(array, other)
        before = other.copy()
        array[:] = 0
        np.testing.assert_array_equal(other, before)
    assert samples[1].payload_bytes == 46 * 4**2


def test_rank_sampling_works_with_arbitrary_precision_populations() -> None:
    maximum = 1 << 100
    ranks = _draw_ranks(random.Random(82), maximum, 30, {0, 1, maximum - 1})
    assert len(set(ranks)) == 30 and all(1 < rank < maximum - 1 for rank in ranks)
    for mask in range(1 << 7):
        assert _combination_mask(7, mask.bit_count(), _combination_rank(mask)) == mask
