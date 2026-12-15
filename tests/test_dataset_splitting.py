"""Deterministic seed domains and board-size split quotas."""

from collections import Counter

import pytest

from puzzle_pilot.data.splitting import assign_splits, derive_seed, split_counts
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import puzzle_fingerprint


def test_largest_remainder_rounding_and_ties() -> None:
    assert split_counts(100, (0.8, 0.1, 0.1)) == {"train": 80, "validation": 10, "test": 10}
    assert split_counts(5, (0.8, 0.1, 0.1)) == {"train": 4, "validation": 1, "test": 0}
    assert split_counts(2, (0.4, 0.3, 0.3)) == {"train": 1, "validation": 1, "test": 0}


def test_stratification_and_order_independence() -> None:
    rows = [(size, f"{size}:{i}") for size, count in [(4, 10), (8, 20)] for i in range(count)]
    assignments = assign_splits(rows, 42, (0.8, 0.1, 0.1))
    assert assignments == assign_splits(reversed(rows), 42, (0.8, 0.1, 0.1))
    assert Counter(assignments[fp] for size, fp in rows if size == 4) == {
        "train": 8,
        "validation": 1,
        "test": 1,
    }
    assert Counter(assignments[fp] for size, fp in rows if size == 8) == {
        "train": 16,
        "validation": 2,
        "test": 2,
    }
    fours = [(size, fp) for size, fp in rows if size == 4]
    assert assign_splits(fours, 42, (0.8, 0.1, 0.1)) == {fp: assignments[fp] for _, fp in fours}


def test_symmetry_equivalent_puzzles_cannot_cross_splits(corrected_board: PuzzleBoard) -> None:
    a = puzzle_fingerprint(corrected_board.regions)
    b = puzzle_fingerprint(corrected_board.regions.T[::-1])
    assert a == b
    with pytest.raises(ValueError, match="Duplicate canonical"):
        assign_splits([(4, a), (4, b)], 42, (0.8, 0.1, 0.1))


def test_domain_separated_seeds_are_stable_and_do_not_depend_on_call_order() -> None:
    a = derive_seed(42, "sample", 4, "a")
    related = [
        derive_seed(42, "sample", 4, "b"),
        derive_seed(42, "candidate", 4),
        derive_seed(42, "candidate", 5),
        derive_seed(42, "split", 4, "a"),
        derive_seed(43, "sample", 4, "a"),
    ]
    assert len(set([a, *related])) == 6
    assert derive_seed(42, "sample", 4, "a") == a
