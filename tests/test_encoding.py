"""Observable encoding against hand-checked states and square symmetries."""

import numpy as np
import pytest

from puzzle_pilot.data import FeatureChannel as C
from puzzle_pilot.data import (
    VerifiedSolution,
    build_targets,
    encode_state,
    state_identity,
    trajectory_samples,
)
from puzzle_pilot.environment import PuzzleBoard, decode_action

DIRECTIONS = {
    C.TOP_BOUNDARY: (-1, 0),
    C.BOTTOM_BOUNDARY: (1, 0),
    C.LEFT_BOUNDARY: (0, -1),
    C.RIGHT_BOUNDARY: (0, 1),
}


@pytest.mark.parametrize(
    ("placed", "legal"),
    [
        ((), tuple(range(16))),
        ((1,), (7, 8, 10, 11, 12, 14, 15)),
        ((1, 7), (8, 12, 14)),
        ((1, 7, 8), (14,)),
    ],
)
def test_planes_for_manually_checked_positions(
    corrected_board: PuzzleBoard, placed: tuple[int, ...], legal: tuple[int, ...]
) -> None:
    # Read the original region partition rather than a production conflict helper.
    layout = [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 2, 1]]
    queens = {divmod(i, 4) for i in placed}
    for cell in queens:
        corrected_board.place_queen(*cell)
    expected = np.zeros((10, 4, 4), dtype=np.float32)
    for row, col in np.ndindex(4, 4):
        expected[:6, row, col] = (
            (row, col) in queens,
            row * 4 + col in legal,
            any(row == r for r, _ in queens),
            any(col == c for _, c in queens),
            any(layout[row][col] == layout[r][c] for r, c in queens),
            any(max(abs(row - r), abs(col - c)) == 1 for r, c in queens),
        )
        for channel, (dr, dc) in DIRECTIONS.items():
            r, c = row + dr, col + dc
            expected[channel, row, col] = (
                not (0 <= r < 4 and 0 <= c < 4) or layout[r][c] != layout[row][col]
            )
    actual = encode_state(corrected_board)
    assert actual.dtype == np.float32 and actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("size", range(4, 9))
def test_shapes_edges_and_opposing_boundaries(size: int) -> None:
    board = PuzzleBoard([[row] * size for row in range(size)])
    board.place_queen(0, 0)
    actual = encode_state(board)
    assert actual.shape == (10, size, size)
    neighbors = set(map(tuple, np.argwhere(actual[C.NEIGHBORING_QUEENS])))
    assert neighbors == {(0, 1), (1, 0), (1, 1)}
    assert not actual[C.LEGAL_PLACEMENTS, 0, 0]
    assert actual[C.TOP_BOUNDARY, 0].all() and actual[C.BOTTOM_BOUNDARY, -1].all()
    assert actual[C.LEFT_BOUNDARY, :, 0].all() and actual[C.RIGHT_BOUNDARY, :, -1].all()
    np.testing.assert_array_equal(actual[C.TOP_BOUNDARY, 1:], actual[C.BOTTOM_BOUNDARY, :-1])
    np.testing.assert_array_equal(actual[C.LEFT_BOUNDARY, :, 1:], actual[C.RIGHT_BOUNDARY, :, :-1])


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("reflect", [False, True])
def test_symmetries_remap_inputs_and_targets(
    corrected_board: PuzzleBoard, verified_solution: VerifiedSolution, reflect: bool, turns: int
) -> None:
    def transform(grid: np.ndarray) -> np.ndarray:
        return np.rot90(np.fliplr(grid) if reflect else grid, turns)

    rotated = PuzzleBoard(transform(corrected_board.regions))
    action_map = np.argsort(transform(np.arange(16).reshape(4, 4)).ravel())
    rotated_solution = VerifiedSolution(rotated, action_map[list(verified_solution.action_ids)])
    corrected_board.place_queen(0, 1)
    rotated.place_queen(*decode_action(action_map[1], 4))
    original, actual = encode_state(corrected_board), encode_state(rotated)
    for channel in (C.QUEENS, C.LEGAL_PLACEMENTS, C.OCCUPIED_REGIONS, C.NEIGHBORING_QUEENS):
        np.testing.assert_array_equal(actual[channel], transform(original[channel]))
    row_channel, col_channel = (
        (C.OCCUPIED_COLUMNS, C.OCCUPIED_ROWS)
        if turns % 2
        else (C.OCCUPIED_ROWS, C.OCCUPIED_COLUMNS)
    )
    np.testing.assert_array_equal(actual[row_channel], transform(original[C.OCCUPIED_ROWS]))
    np.testing.assert_array_equal(actual[col_channel], transform(original[C.OCCUPIED_COLUMNS]))
    for channel, (dr, dc) in DIRECTIONS.items():
        if reflect:
            dc = -dc
        for _ in range(turns):
            dr, dc = -dc, dr
        mapped = next(key for key, delta in DIRECTIONS.items() if delta == (dr, dc))
        np.testing.assert_array_equal(actual[mapped], transform(original[channel]))
    before, after = (
        build_targets(corrected_board, verified_solution),
        build_targets(rotated, rotated_solution),
    )
    for name in ("legal_action_mask", "correct_action_mask", "target_distribution"):
        np.testing.assert_array_equal(
            getattr(after, name), transform(getattr(before, name).reshape(4, 4)).ravel()
        )
    assert rotated_solution.puzzle_id == verified_solution.puzzle_id


def test_region_relabeling_preserves_observation_and_state_identity(
    corrected_board: PuzzleBoard,
) -> None:
    other = PuzzleBoard(np.array([500, 7, 210, 42])[corrected_board.regions])
    for board in (corrected_board, other):
        board.place_queen(0, 1)
        board.place_queen(1, 3)
    np.testing.assert_array_equal(encode_state(other), encode_state(corrected_board))
    assert state_identity(other) == state_identity(corrected_board)


def test_expert_order_changes_the_expert_label_without_changing_model_inputs(
    corrected_board: PuzzleBoard, verified_solution: VerifiedSolution
) -> None:
    reversed_order = VerifiedSolution(corrected_board, reversed(verified_solution.action_ids))
    normal = trajectory_samples(verified_solution)[0]
    alternate = trajectory_samples(reversed_order)[0]
    np.testing.assert_array_equal(normal.features, alternate.features)
    np.testing.assert_array_equal(normal.target_distribution, alternate.target_distribution)
    assert normal.state_id == alternate.state_id
    assert normal.expert_action_id == 1 and alternate.expert_action_id == 14
