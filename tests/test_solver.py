"""Solver result, expert replay, and board isolation tests."""

import numpy as np
import pytest

from puzzle_pilot.environment import PuzzleBoard, encode_action
from puzzle_pilot.solvers import BacktrackingSolver, RowStrategy


@pytest.mark.parametrize("fixed", [(), ((2, 0),), ((0, 1), (1, 3), (2, 0), (3, 2))])
def test_replay_and_isolation(
    original_layout: list[list[int]], fixed: tuple[tuple[int, int], ...]
) -> None:
    original_layout[3][2] = 2
    board = PuzzleBoard(original_layout)
    for move in fixed:
        board.place_queen(*move)
    initial = board.queens

    solver = BacktrackingSolver(RowStrategy.FIRST, forward_checking=False)
    result = solver.solve(board)
    solved = result.board
    assert result.found and solved is not None and solved.is_solved()
    assert solved is not board
    np.testing.assert_array_equal(board.queens, initial)
    assert len(result.actions) == board.size - len(fixed)
    replay = board.copy()
    for action in result.actions:
        assert action.action_id == encode_action(action.row, action.col, board.size)
        replay.place_queen(action.row, action.col)
    np.testing.assert_array_equal(replay.queens, solved.queens)
    if not fixed:
        assert result.stats.backtracks > 0
        assert [action.action_id for action in result.actions] == [1, 7, 8, 14]
    if len(fixed) == board.size:
        assert result.stats.nodes_visited == 1
        assert result.stats.placements_attempted == result.stats.max_depth == 0
        assert solver.count_solutions(board) == 1
    solved.reset()
    np.testing.assert_array_equal(board.queens, initial)
    assert replay.is_solved()


def test_dead_end_has_no_result(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    for move in [(0, 1), (1, 3), (2, 0)]:
        board.place_queen(*move)
    assert board.is_dead_end()
    result = BacktrackingSolver().solve(board)
    assert not result.found and result.board is None and result.actions == ()
    assert board.queen_count == 3
    assert result.stats.nodes_visited == result.stats.pruned_branches == 1
    assert (
        result.stats.placements_attempted == result.stats.backtracks == result.stats.max_depth == 0
    )


@pytest.mark.parametrize("size", [6, 8, 10])
def test_larger_board_is_deterministic_and_stats_reset(size: int) -> None:
    board = PuzzleBoard([[row] * size for row in range(size)])
    solver = BacktrackingSolver()
    first, second = solver.solve(board), solver.solve(board)
    assert first.board is not None and second.board is not None
    assert first.board.is_solved() and second.board.is_solved()
    assert first.board is not second.board and first.stats is not second.stats
    assert first.actions == second.actions and len(first.actions) == size
    for result in (first, second):
        stats = result.stats
        assert stats.nodes_visited == stats.placements_attempted + 1
        assert stats.max_depth == size
        assert stats.backtracks == stats.placements_attempted - size
        assert 0 <= stats.pruned_branches <= stats.backtracks
        assert stats.elapsed_seconds >= 0
    assert first.stats.nodes_visited == second.stats.nodes_visited
    assert first.stats.backtracks == second.stats.backtracks
    assert first.stats.pruned_branches == second.stats.pruned_branches
    first.board.reset()
    assert second.board.is_solved() and board.queen_count == 0
