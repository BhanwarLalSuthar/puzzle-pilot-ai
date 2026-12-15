"""Placement encoding and mask behavior."""

import numpy as np
import pytest

from puzzle_pilot.environment import PuzzleBoard, decode_action, encode_action


@pytest.mark.parametrize("size", [4, 6, 8, 10])
def test_round_trips(size: int) -> None:
    for action_id, (row, col) in enumerate(np.ndindex(size, size)):
        assert decode_action(np.int64(action_id), size) == (row, col)
        assert encode_action(row, col, size) == action_id


@pytest.mark.parametrize("action_id", [-1, 16, 100, True, 0.0])
def test_invalid_action_ids(action_id: int) -> None:
    with pytest.raises(ValueError, match="Invalid action ID"):
        decode_action(action_id, 4)


@pytest.mark.parametrize("row,col", [(-1, 0), (0, 4), (True, 0)])
def test_invalid_encoding_coordinates(row: int, col: int) -> None:
    with pytest.raises(ValueError, match="Invalid coordinate"):
        encode_action(row, col, 4)


@pytest.mark.parametrize("size", [0, -1, True, 4.0])
def test_invalid_action_space_size(size: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        decode_action(0, size)
    with pytest.raises(ValueError, match="positive integer"):
        encode_action(0, 0, size)


def test_manually_checked_partial_mask(original_layout: list[list[int]]) -> None:
    board = PuzzleBoard(original_layout)
    assert board.get_action_mask().all()
    board.place_queen(0, 1)
    mask = board.get_action_mask()
    assert mask.shape == (16,)
    assert mask.dtype == np.bool_
    assert np.flatnonzero(mask).tolist() == [7, 8, 10, 11, 12, 14, 15]
    assert board.get_valid_moves() == [(1, 3), (2, 0), (2, 2), (2, 3), (3, 0), (3, 2), (3, 3)]
    mask[:] = False
    assert board.get_action_mask().sum() == 7
    board.remove_queen(0, 1)
    assert board.get_action_mask().all()
