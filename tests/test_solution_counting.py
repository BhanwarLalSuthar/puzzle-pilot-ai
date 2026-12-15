"""Compare production search with an independent permutation reference."""

from itertools import permutations

import numpy as np
import pytest

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.solvers import BacktrackingSolver, RowStrategy


def reference_count(layout: list[list[int]], fixed: tuple[tuple[int, int], ...]) -> int:
    """Count small completions from the raw layout without calling engine rules."""
    size = len(layout)
    count = 0
    for columns in permutations(range(size)):
        if any(columns[row] != col for row, col in fixed):
            continue
        if len({layout[row][col] for row, col in enumerate(columns)}) != size:
            continue
        # The permutation supplies distinct rows and columns. Only consecutive
        # rows can have queens that touch diagonally.
        if any(abs(left - right) == 1 for left, right in zip(columns, columns[1:], strict=False)):
            continue
        count += 1
    return count


@pytest.mark.parametrize(
    ("case", "fixed", "expected"),
    [
        ("original", (), 0),
        ("corrected", (), 1),
        ("rows", (), 2),
        ("rows", ((2, 0),), 1),
        ("corrected", ((0, 1), (2, 0)), 1),
        ("original", ((0, 1), (1, 3), (2, 0)), 0),
        ("columns5", (), 14),
        ("rows6", ((0, 1),), None),
    ],
)
def test_search_agrees_with_reference(
    original_layout: list[list[int]],
    case: str,
    fixed: tuple[tuple[int, int], ...],
    expected: int | None,
) -> None:
    corrected = [row.copy() for row in original_layout]
    corrected[3][2] = 2
    layouts = {
        "original": original_layout,
        "corrected": corrected,
        "rows": [[row] * 4 for row in range(4)],
        "columns5": [list(range(5)) for _ in range(5)],
        "rows6": [[row] * 6 for row in range(6)],
    }
    layout = layouts[case]
    reference = reference_count(layout, fixed)
    if expected is not None:
        assert reference == expected

    board = PuzzleBoard(layout)
    for cell in fixed:
        board.place_queen(*cell)
    before = board.queens
    for strategy in RowStrategy:
        for forward_checking in (False, True):
            solver = BacktrackingSolver(strategy, forward_checking)
            assert solver.count_solutions(board, limit=1000) == reference
            assert solver.count_solutions(board) == min(2, reference)
            assert solver.has_solution(board) is (reference > 0)
            assert solver.has_unique_solution(board) is (reference == 1)
    np.testing.assert_array_equal(board.queens, before)


@pytest.mark.parametrize("limit", [0, -1, 1.0, True, np.bool_(True), None, "2"])
def test_invalid_limit(limit: int) -> None:
    board = PuzzleBoard([[row] * 4 for row in range(4)])
    with pytest.raises(ValueError, match="positive integer"):
        BacktrackingSolver().count_solutions(board, limit)


def test_cutoff_stops_visiting_solutions_and_restores_working_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    board = PuzzleBoard([[row] * 5 for row in range(5)])
    visited_solutions = 0
    working: PuzzleBoard | None = None
    original_check = PuzzleBoard.is_solved

    def count_leaves(candidate: PuzzleBoard) -> bool:
        nonlocal visited_solutions, working
        working = candidate
        solved = original_check(candidate)
        visited_solutions += solved
        return solved

    monkeypatch.setattr(PuzzleBoard, "is_solved", count_leaves)
    assert BacktrackingSolver().count_solutions(board, np.int64(2)) == 2
    assert visited_solutions == 2
    assert working is not None and working is not board
    assert working.queen_count == board.queen_count == 0
