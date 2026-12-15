"""In-memory trajectory, uniform subset, and depth-stratified sampling."""

from bisect import bisect_right
from collections import deque
from collections.abc import Iterable
from math import comb
from random import Random

import numpy as np

from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.environment.rules import is_integer

from .encoding import FEATURE_SCHEMA_VERSION, FeatureChannel, encode_state
from .sample import SamplingMethod, StateIdentity, TrainingSample
from .targets import VerifiedSolution, build_targets
from .validation import validate_sample


def _make_sample(
    board: PuzzleBoard,
    solution: VerifiedSolution,
    method: SamplingMethod,
    expert_action_id: int | None = None,
) -> TrainingSample:
    features = encode_state(board)
    targets = build_targets(board, solution)
    placed = tuple(np.flatnonzero(features[FeatureChannel.QUEENS]).tolist())
    sample = TrainingSample(
        FEATURE_SCHEMA_VERSION,
        StateIdentity(solution.puzzle_id, solution.oriented_layout_id, placed),
        board.size,
        features,
        targets.legal_action_mask,
        targets.correct_action_mask,
        targets.target_distribution,
        expert_action_id,
        len(placed),
        board.size - len(placed),
        method,
    )
    validate_sample(sample)
    return sample


def trajectory_samples(solution: VerifiedSolution) -> list[TrainingSample]:
    """Return one validated nonterminal sample before each original expert action."""
    board = solution.empty_board()
    samples = []
    for action in solution.action_ids:
        samples.append(_make_sample(board, solution, SamplingMethod.TRAJECTORY, action))
        board.place_queen(*decode_action(action, board.size))
    if not board.is_solved():
        raise RuntimeError("Verified trajectory failed to reach a solved board")
    return samples


def _sampling_rng(count: int, seed: int, include_empty: bool) -> Random:
    if not is_integer(count) or count <= 0:
        raise ValueError("count must be a positive integer")
    if not is_integer(seed) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(include_empty, bool):
        raise ValueError("include_empty must be a bool")
    return Random(int(seed))


def _excluded_masks(solution: VerifiedSolution, exclude: Iterable[StateIdentity]) -> set[int]:
    bits = {action: 1 << i for i, action in enumerate(solution.action_ids)}
    result = set()
    for identity in exclude:
        if (
            identity.puzzle_id == solution.puzzle_id
            and identity.oriented_layout_id == solution.oriented_layout_id
            and len(identity.placed_action_ids) < solution.size
            and bits.keys() >= set(identity.placed_action_ids)
        ):
            result.add(sum(bits[action] for action in set(identity.placed_action_ids)))
    return result


def _check_capacity(count: int, available: int) -> None:
    if count > available:
        raise ValueError(f"Requested {count} samples but only {available} states are available")


def _draw_ranks(rng: Random, population: int, count: int, excluded: set[int]) -> list[int]:
    """Draw unique ranks with Floyd's algorithm, then skip excluded slots."""
    available = population - len(excluded)
    chosen: set[int] = set()
    adjusted = [rank - i for i, rank in enumerate(sorted(excluded))]
    ranks = []
    for last in range(available - count, available):
        draw = rng.randrange(last + 1)
        rank = last if draw in chosen else draw
        chosen.add(rank)
        ranks.append(rank + bisect_right(adjusted, rank))
    return ranks


def _samples_for_masks(
    solution: VerifiedSolution, masks: Iterable[int], method: SamplingMethod
) -> list[TrainingSample]:
    empty = solution.empty_board()
    cells = [decode_action(action, empty.size) for action in solution.action_ids]
    samples = []
    for mask in masks:
        board = empty.copy()
        while mask:
            lowest = mask & -mask
            board.place_queen(*cells[lowest.bit_length() - 1])
            mask ^= lowest
        samples.append(_make_sample(board, solution, method))
    return samples


def random_subset_samples(
    solution: VerifiedSolution,
    count: int,
    *,
    seed: int,
    include_empty: bool = True,
    exclude: Iterable[StateIdentity] = (),
) -> list[TrainingSample]:
    """Reserve the empty state if requested and available, then draw uniformly."""
    rng = _sampling_rng(count, seed, include_empty)
    count = int(count)
    excluded = _excluded_masks(solution, exclude)
    # The full board is never a candidate. The empty state is handled separately.
    nonempty = (1 << solution.size) - 2
    blocked = {mask - 1 for mask in excluded if mask}
    empty = include_empty and 0 not in excluded
    _check_capacity(count, nonempty - len(blocked) + empty)
    masks = [0] if empty else []
    masks.extend(rank + 1 for rank in _draw_ranks(rng, nonempty, count - len(masks), blocked))
    return _samples_for_masks(solution, masks, SamplingMethod.RANDOM_SUBSET)


def _combination_rank(mask: int) -> int:
    """Rank a subset within its depth in increasing bitmask order."""
    rank = 0
    for ordinal in range(1, mask.bit_count() + 1):
        lowest = mask & -mask
        rank += comb(lowest.bit_length() - 1, ordinal)
        mask ^= lowest
    return rank


def _combination_mask(size: int, depth: int, rank: int) -> int:
    """Invert a depth-specific rank without enumerating other combinations."""
    mask = 0
    bit = size - 1
    while depth:
        while comb(bit, depth) > rank:
            bit -= 1
        rank -= comb(bit, depth)
        mask |= 1 << bit
        depth -= 1
        bit -= 1
    return mask


def stratified_samples(
    solution: VerifiedSolution,
    count: int,
    *,
    seed: int,
    include_empty: bool = True,
    exclude: Iterable[StateIdentity] = (),
) -> list[TrainingSample]:
    """Draw without replacement within depths, cycling from shallow to deep."""
    rng = _sampling_rng(count, seed, include_empty)
    size = solution.size
    blocked: list[set[int]] = [set() for _ in range(size)]
    for mask in _excluded_masks(solution, exclude):
        blocked[mask.bit_count()].add(_combination_rank(mask))
    if not include_empty:
        blocked[0].add(0)
    capacities = [comb(size, depth) - len(blocked[depth]) for depth in range(size)]
    _check_capacity(count, sum(capacities))

    # Each nonexhausted depth gets one slot per round. A capped depth drops out.
    active = deque(depth for depth, available in enumerate(capacities) if available)
    quotas = [0] * size
    for _ in range(count):
        depth = active.popleft()
        quotas[depth] += 1
        if quotas[depth] < capacities[depth]:
            active.append(depth)

    masks = (
        _combination_mask(size, depth, rank)
        for depth, quota in enumerate(quotas)
        for rank in _draw_ranks(rng, comb(size, depth), quota, blocked[depth])
    )
    return _samples_for_masks(solution, masks, SamplingMethod.STRATIFIED)


def deduplicate_samples(*groups: Iterable[TrainingSample]) -> list[TrainingSample]:
    """Merge groups by oriented state identity, keeping the first occurrence."""
    unique: dict[StateIdentity, TrainingSample] = {}
    for group in groups:
        for sample in group:
            unique.setdefault(sample.state_id, sample)
    return list(unique.values())
