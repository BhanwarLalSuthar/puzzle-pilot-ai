"""Behavior of partial and completed puzzle states."""

import numpy as np
import pytest

from puzzle_pilot.environment import GameStatus, PuzzleBoard, rules


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ((0, 1), (0, 1)),  # Duplicate.
        ((0, 1), (0, 3)),  # Row.
        ((0, 1), (2, 1)),  # Column.
        ((0, 2), (2, 3)),  # Region.
        ((0, 1), (1, 2)),  # Adjacent diagonal only.
    ],
)
def test_conflicts_preserve_state(
    original_layout: list[list[int]], first: tuple[int, int], second: tuple[int, int]
) -> None:
    board = PuzzleBoard(original_layout)
    board.place_queen(*first)
    before = board.queens
    assert not board.can_place(*second)
    with pytest.raises(ValueError, match="Cannot place"):
        board.place_queen(*second)
    np.testing.assert_array_equal(board.queens, before)


def test_distant_diagonal_is_legal(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    board.place_queen(0, 0)
    assert board.can_place(2, 2)
    board.place_queen(2, 2)
    assert rules.is_valid_partial(board.regions, board.queens)
    assert board.queen_count == 2


def test_partial_validation_detects_conflicting_input(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    queens = np.zeros((4, 4), dtype=bool)
    queens[0, 1] = queens[1, 2] = True
    assert not rules.is_valid_partial(board.regions, queens)


def test_original_board_reaches_dead_end(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    assert board.status is GameStatus.IN_PROGRESS
    assert not board.is_solved()
    for move in [(0, 1), (1, 3), (2, 0)]:
        assert board.status is GameStatus.IN_PROGRESS
        board.place_queen(*move)
    assert board.is_dead_end()
    assert board.status is GameStatus.DEAD_END
    assert not board.is_solved()
    assert board.get_valid_moves() == []
    assert not board.get_action_mask().any()
    with pytest.raises(ValueError, match="Cannot place"):
        board.place_queen(3, 2)
    board.remove_queen(2, 0)
    assert board.status is GameStatus.IN_PROGRESS


def test_solved_variant_is_not_a_dead_end(original_layout: list[list[int]]) -> None:
    original_layout[3][2] = 2
    board = PuzzleBoard(original_layout)
    for move in [(0, 1), (1, 3), (2, 0), (3, 2)]:
        board.place_queen(*move)
    assert board.is_solved()
    assert not board.is_dead_end()
    assert board.status is GameStatus.SOLVED
    assert not board.get_action_mask().any()
    board.remove_queen(3, 2)
    assert board.status is GameStatus.IN_PROGRESS
    assert board.get_valid_moves() == [(3, 2)]
