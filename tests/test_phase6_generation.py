"""Alternative layout strategies preserve legacy reproducibility and planted answers."""

import numpy as np
import pytest

from puzzle_pilot.data.targets import VerifiedSolution
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.generation.regions import grow_regions, mutate_boundaries, plant_queens


def test_explicit_half_delay_matches_legacy_candidate_sequence():
    old = PuzzleGenerator(3, protect_seeds=True).generate_batch(4, size=6, max_attempts=50)
    new = PuzzleGenerator(3, mode="delayed", delayed_fraction=0.5).generate_batch(
        4, size=6, max_attempts=50
    )
    assert old.complete and new.complete
    assert [p.metrics.fingerprint for p in old.puzzles] == [
        p.metrics.fingerprint for p in new.puzzles
    ]
    assert [p.metadata.candidate_seed for p in old.puzzles] == [
        p.metadata.candidate_seed for p in new.puzzles
    ]
    lower = PuzzleGenerator(3, mode="delayed", delayed_fraction=0.2).generate_batch(
        4, size=6, max_attempts=50
    )
    assert [p.metrics.fingerprint for p in lower.puzzles] != [
        p.metrics.fingerprint for p in new.puzzles
    ]
    with pytest.raises(ValueError, match="delayed fraction"):
        PuzzleGenerator(3, mode="balanced", delayed_fraction=0.3)


def test_boundary_mutation_and_balance_keep_regions_connected_and_anchored():
    rng = np.random.default_rng(42)
    columns = plant_queens(8, rng, 10000)
    assert columns is not None
    source = grow_regions(columns, rng, protect_seeds=True)
    mutation = mutate_boundaries(source, columns, rng, 50)
    assert not np.array_equal(source, mutation)
    old_size = np.bincount(source.ravel()).std()
    assert np.bincount(mutation.ravel()).std() <= old_size
    balanced = grow_regions(columns, rng, balanced=True)
    for layout in (mutation, balanced):
        board = PuzzleBoard(layout)
        for row, col in enumerate(columns):
            assert layout[row, col] == row
            board.place_queen(row, col)
        assert board.is_solved()


def test_bounded_pool_excludes_canonical_equivalents_and_verifies_uniqueness():
    config = {"mode": "mutation"}
    full = PuzzleGenerator(31, **config).generate_batch(4, size=5, max_attempts=80)
    exclude = {p.metrics.fingerprint for p in full.puzzles}
    selected = PuzzleGenerator(31, **config).generate_batch(
        20,
        size=5,
        max_attempts=20,
        exclude_fingerprints=exclude,
    )
    assert selected.stats.attempts == 20 and selected.stats.duplicate_rejections
    assert not (exclude & {p.metrics.fingerprint for p in selected.puzzles})
    for puzzle in selected.puzzles:
        solution = VerifiedSolution.from_generated(puzzle)
        assert puzzle.metrics.is_unique and solution.puzzle_id == puzzle.metrics.fingerprint
