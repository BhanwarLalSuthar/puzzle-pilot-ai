"""Layout metrics, measured uniqueness search, and batch accounting."""

import pytest

from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.solvers import BacktrackingSolver, RowStrategy


def test_layout_metrics_and_counting_stats_are_distinct_from_first_solution() -> None:
    solver = BacktrackingSolver(RowStrategy.FIRST, forward_checking=False)
    puzzle = PuzzleGenerator(42, solver=solver).generate(4, max_attempts=3)
    m = puzzle.metrics
    assert m.region_sizes == (7, 4, 2, 3)
    assert m.min_region_size == 2 and m.max_region_size == 7
    assert m.mean_region_size == 4 and m.std_region_size == pytest.approx(3.5**0.5)
    assert m.singleton_regions == 0 and m.attempts == 3
    assert m.solver_strategy is RowStrategy.FIRST and not m.forward_checking
    fresh = solver.count_with_stats(puzzle.board, limit=2)
    assert fresh.count == 1 and fresh.limit == 2
    assert m.uniqueness_stats.nodes_visited == fresh.stats.nodes_visited
    assert m.uniqueness_stats.nodes_visited > puzzle.expert.stats.nodes_visited
    assert m.uniqueness_stats.candidate_columns >= m.uniqueness_stats.placements_attempted
    assert 0 < m.uniqueness_stats.forced_nodes < m.uniqueness_stats.nodes_visited
    assert m.elapsed_seconds >= m.uniqueness_stats.elapsed_seconds >= 0


def test_successful_batch_attempt_accounting() -> None:
    result = PuzzleGenerator(88).generate_batch(3, size=6, max_attempts=100)
    assert result.complete and result.stop_reason == "complete"
    assert result.requested == result.stats.accepted == 3
    assert sum(p.metrics.attempts for p in result.puzzles) == result.stats.attempts
    assert result.puzzles[-1].metadata.candidate_index == result.stats.attempts
