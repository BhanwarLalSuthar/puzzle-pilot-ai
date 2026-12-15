"""Row ordering and sound branch pruning."""

import pytest

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.solvers import BacktrackingSolver, RowStrategy


def test_mrv_uses_fewest_candidates_then_lowest_row() -> None:
    board = PuzzleBoard([[row] * 4 for row in range(4)])
    board.place_queen(2, 0)
    # Row 0 has three candidates; rows 1 and 3 tie with two each.
    assert board.get_valid_moves() == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (3, 2), (3, 3)]
    first = BacktrackingSolver(RowStrategy.FIRST, False).solve(board)
    mrv = BacktrackingSolver(RowStrategy.MRV, False).solve(board)
    assert first.actions[0].row == 0
    assert mrv.actions[0].row == 1
    assert [(action.row, action.col) for action in mrv.actions] == [(1, 3), (0, 1), (3, 2)]


def test_mrv_explores_columns_in_ascending_order() -> None:
    board = PuzzleBoard([[row] * 4 for row in range(4)])
    # Each row ties at the root. Col 0 fails, and col 1 completes before col 2.
    result = BacktrackingSolver().solve(board)
    assert [(a.row, a.col) for a in result.actions] == [(0, 1), (1, 3), (2, 0), (3, 2)]
    assert result.stats.backtracks > 0


@pytest.mark.parametrize(
    ("missing", "fixed", "legal"),
    [
        ("row", [(0, 0), (1, 2)], [(3, 1), (3, 3)]),
        ("column", [(0, 2)], [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)]),
        ("region", [(0, 0), (3, 3)], [(1, 2), (2, 1)]),
    ],
)
def test_forward_checking_prunes_each_missing_constraint(
    original_layout: list[list[int]],
    missing: str,
    fixed: list[tuple[int, int]],
    legal: list[tuple[int, int]],
) -> None:
    board = PuzzleBoard(original_layout)
    for move in fixed:
        board.place_queen(*move)
    assert board.get_valid_moves() == legal
    checked = BacktrackingSolver(RowStrategy.FIRST, True).solve(board)
    unchecked = BacktrackingSolver(RowStrategy.FIRST, False).solve(board)
    assert not checked.found and not unchecked.found
    assert checked.stats.nodes_visited == checked.stats.pruned_branches == 1
    assert checked.stats.placements_attempted == 0
    assert unchecked.stats.pruned_branches == 0
    if missing == "row":
        # The first unfilled row is already empty of candidates.
        assert unchecked.stats.nodes_visited == 1
    else:
        assert unchecked.stats.nodes_visited > checked.stats.nodes_visited


def test_invalid_strategy() -> None:
    with pytest.raises(ValueError):
        BacktrackingSolver(strategy="unknown")
