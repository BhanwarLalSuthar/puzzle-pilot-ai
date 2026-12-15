"""Board validation and state management."""

import numpy as np
import pytest

from puzzle_pilot.environment import PuzzleBoard


@pytest.mark.parametrize("size", [4, 6, 8, 10, 11])
def test_board_sizes(size: int) -> None:
    board = PuzzleBoard([[100 * row] * size for row in range(size)])
    assert board.size == size
    assert board.region_ids == tuple(100 * row for row in range(size))
    assert board.queen_count == 0
    assert board.queens.shape == (size, size)
    assert board.queens.dtype == np.bool_


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ([], "non-empty"),
        ([1, 2], "square"),
        ([[0], [1]], "square"),
        ([[0], [1, 1]], "square"),
        (np.zeros((4, 4, 1), dtype=int), "square"),
        ([[0] * 3] * 3, "at least 4"),
        ([[0] * 4] * 4, "exactly 4"),
        ([[0, 1, 2, 3], [4] * 4, [4] * 4, [4] * 4], "exactly 4"),
        ([[0, 1, 1, 1], [1, 0, 1, 1], [2] * 4, [3] * 4], "orthogonally connected"),
        ("layout", "square"),
        (None, "square"),
    ],
)
def test_invalid_layout(layout: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PuzzleBoard(layout)


@pytest.mark.parametrize("bad", [-1, 1.0, True, np.bool_(False), None, "1", np.nan])
def test_invalid_region_id(original_layout: list[list[int]], bad: object) -> None:
    layout = np.array(original_layout, dtype=object)
    layout[0, 0] = bad
    with pytest.raises(ValueError, match="non-negative integer"):
        PuzzleBoard(layout)


def test_arbitrarily_large_region_ids() -> None:
    labels = [2**100, 2**64, 900, 0]
    board = PuzzleBoard([[label] * 4 for label in labels])
    assert board.region_ids == tuple(labels)
    assert board.regions[:, 0].tolist() == [0, 1, 2, 3]


def test_external_mutation_protection(original_layout: list[list[int]]) -> None:
    layout = np.array(original_layout)
    board = PuzzleBoard(layout)
    layout[:] = 99
    for snapshot in (board.regions, board.queens):
        with pytest.raises(ValueError, match="read-only"):
            snapshot[0, 0] = 1
        snapshot.flags.writeable = True
        snapshot[:] = 1
    assert board.regions.tolist() == original_layout
    assert board.queen_count == 0


def test_copy_remove_and_reset(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    board.place_queen(0, 1)
    other = board.copy()
    board.remove_queen(0, 1)
    assert board.queen_count == 0
    assert other.queens[0, 1]
    other.place_queen(1, 3)
    other.reset()
    assert other.queen_count == 0
    np.testing.assert_array_equal(other.regions, board.regions)
    board.place_queen(0, 0)
    assert not other.queens.any()


@pytest.mark.parametrize("move", [(-1, 0), (0, -1), (4, 0), (0, 4), (True, 0), (0.0, 0)])
def test_bad_coordinates_preserve_state(
    original_layout: list[list[int]], move: tuple[int, int]
) -> None:
    board = PuzzleBoard(original_layout)
    board.place_queen(0, 1)
    before = board.queens
    for operation in (board.can_place, board.place_queen, board.remove_queen):
        with pytest.raises(ValueError, match="Invalid coordinate"):
            operation(*move)
        np.testing.assert_array_equal(board.queens, before)


def test_remove_empty_cell_preserves_state(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    board.place_queen(0, 1)
    before = board.queens
    with pytest.raises(ValueError, match="No queen"):
        board.remove_queen(2, 0)
    np.testing.assert_array_equal(board.queens, before)
