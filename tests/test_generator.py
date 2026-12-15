"""Reproducible generation, solver agreement, isolation and budget handling."""

import random

import numpy as np
import pytest

from puzzle_pilot.generation import GenerationExhausted, PuzzleGenerator, puzzle_fingerprint
from puzzle_pilot.generation.regions import grow_regions, plant_queens
from puzzle_pilot.solvers import BacktrackingSolver, CountResult, SearchStats
from test_solution_counting import reference_count


@pytest.mark.parametrize("size", [4, 5, 6, 8])
def test_unique_puzzles_with_replay_and_independent_counts(size: int) -> None:
    puzzle = PuzzleGenerator(42 + size).generate(size, max_attempts=150)
    board = puzzle.board
    assert puzzle.metrics.is_unique
    assert puzzle.metrics.bounded_solution_count == 1
    assert board.queen_count == 0 and board.get_action_mask().all()
    assert len({board.regions[cell] for cell in puzzle.planted_solution}) == size
    assert puzzle.metrics.fingerprint == puzzle_fingerprint(board.regions)
    if size <= 6:
        assert reference_count(board.regions.tolist(), ()) == 1

    replay = board.copy()
    for action in puzzle.expert.actions:
        replay.place_queen(action.row, action.col)
    assert replay.is_solved()
    assert puzzle.expert.board is not None
    np.testing.assert_array_equal(replay.queens, puzzle.expert.board.queens)
    assert set(puzzle.planted_solution) == {(a.row, a.col) for a in puzzle.expert.actions}


def test_larger_structural_generation() -> None:
    puzzle = PuzzleGenerator(53).generate(10, require_unique=False, max_attempts=5)
    assert puzzle.board.size == 10 and puzzle.board.queen_count == 0
    for move in puzzle.planted_solution:
        puzzle.board.place_queen(*move)
    assert puzzle.board.is_solved()


def test_multiple_solution_rejection_and_opt_in() -> None:
    with pytest.raises(GenerationExhausted) as failure:
        PuzzleGenerator(42).generate(4, max_attempts=1)
    stats = failure.value.batch.stats
    assert stats.attempts == stats.valid_candidates == stats.multiple_solution_rejections == 1
    assert stats.accepted == 0
    puzzle = PuzzleGenerator(42).generate(4, require_unique=False, max_attempts=1)
    assert not puzzle.metrics.is_unique
    assert puzzle.metrics.bounded_solution_count == 2
    assert reference_count(puzzle.board.regions.tolist(), ()) == 2


def test_zero_count_is_an_invariant_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_count(self: BacktrackingSolver, board: object, limit: int) -> CountResult:
        return CountResult(0, limit, SearchStats())

    monkeypatch.setattr(BacktrackingSolver, "count_with_stats", broken_count)
    with pytest.raises(RuntimeError, match="invariant failed"):
        PuzzleGenerator(42).generate(4, max_attempts=1)


def test_rng_streams_reproduce_and_global_rngs_stay_unchanged() -> None:
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    first, second = PuzzleGenerator(91), PuzzleGenerator(91)
    left = [first.generate(4) for _ in range(3)]
    right = [second.generate(4) for _ in range(3)]
    assert [p.metadata for p in left] == [p.metadata for p in right]
    assert [p.metrics.fingerprint for p in left] == [p.metrics.fingerprint for p in right]
    assert len({p.metadata.candidate_seed for p in left}) == 3
    assert left[0].metadata.candidate_index < left[1].metadata.candidate_index
    assert len({p.metrics.fingerprint for p in left}) > 1
    actual = np.random.get_state()
    np.testing.assert_array_equal(actual[1], numpy_state[1])
    assert actual[0] == numpy_state[0] and actual[2:] == numpy_state[2:]
    assert random.getstate() == python_state


def test_accepted_candidate_can_be_recreated_from_seed() -> None:
    puzzle = PuzzleGenerator(42).generate(6)
    meta = puzzle.metadata
    rng = np.random.default_rng(meta.candidate_seed)
    columns = plant_queens(puzzle.board.size, rng, meta.max_plant_nodes)
    assert columns is not None
    assert tuple(enumerate(columns)) == puzzle.planted_solution
    layout = grow_regions(columns, rng, protect_seeds=meta.protect_seeds)
    assert puzzle_fingerprint(layout) == puzzle.metrics.fingerprint


def test_batch_rejects_duplicates_and_respects_overall_attempt_budget() -> None:
    batch = PuzzleGenerator(46, protect_seeds=True).generate_batch(20, size=4, max_attempts=20)
    assert not batch.complete and batch.stop_reason == "attempt limit"
    stats = batch.stats
    assert stats.attempts == stats.valid_candidates == 20
    assert stats.duplicate_rejections > 0
    assert len({p.metrics.fingerprint for p in batch.puzzles}) == stats.accepted
    assert stats.accepted + stats.duplicate_rejections + stats.multiple_solution_rejections == 20


def test_batch_time_budget_without_wall_clock_assumptions(monkeypatch: pytest.MonkeyPatch) -> None:
    times = iter([0.0, 2.0, 3.0])
    monkeypatch.setattr("puzzle_pilot.generation.generator.perf_counter", lambda: next(times))
    batch = PuzzleGenerator(42).generate_batch(2, size=4, max_seconds=1.0)
    assert not batch.complete and batch.stop_reason == "time limit"
    assert batch.stats.attempts == batch.stats.accepted == 0


def test_planting_budget_failures_are_reported() -> None:
    batch = PuzzleGenerator(42, max_plant_nodes=3).generate_batch(2, size=4, max_attempts=2)
    assert batch.stats.attempts == batch.stats.planting_failures == 2
    assert batch.stats.valid_candidates == batch.stats.accepted == 0


def test_mutating_a_returned_puzzle_keeps_future_results_independent() -> None:
    generator, control = PuzzleGenerator(17), PuzzleGenerator(17)
    initial = generator.generate(4)
    control.generate(4)
    snapshot = initial.board.regions
    snapshot.flags.writeable = True
    snapshot[:] = 0
    assert len(set(initial.board.regions.flat)) == 4
    assert initial.expert.board is not None
    initial.expert.board.reset()
    initial.board.place_queen(*initial.planted_solution[0])
    assert initial.expert.board.queen_count == 0
    next_puzzle = generator.generate(4)
    assert next_puzzle.metrics.fingerprint == control.generate(4).metrics.fingerprint
    assert next_puzzle.board.queen_count == 0


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"size": 3}, "size"),
        ({"size": 4.0}, "size"),
        ({"size": True}, "size"),
        ({"max_attempts": 0}, "max_attempts"),
        ({"max_attempts": 1.5}, "max_attempts"),
        ({"count": 0}, "count"),
        ({"count": True}, "count"),
        ({"require_unique": 1}, "require_unique"),
        ({"max_seconds": float("inf")}, "max_seconds"),
        ({"max_seconds": 0}, "max_seconds"),
        ({"max_seconds": "1"}, "max_seconds"),
    ],
)
def test_invalid_request(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        PuzzleGenerator(42).generate_batch(**({"count": 1, "size": 4} | kwargs))


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"seed": -1}, "seed"),
        ({"seed": True}, "seed"),
        ({"seed": 1.0}, "seed"),
        ({"max_plant_nodes": 0}, "max_plant_nodes"),
        ({"solver": "first"}, "solver"),
        ({"protect_seeds": 1}, "protect_seeds"),
    ],
)
def test_invalid_constructor(kwargs: dict[str, object], field: str) -> None:
    with pytest.raises(ValueError, match=field):
        PuzzleGenerator(**({"seed": 42} | kwargs))
