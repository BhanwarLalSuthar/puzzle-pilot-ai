"""Stable puzzle identity across labels and spatial transformations."""

import numpy as np
import pytest

from puzzle_pilot.generation import canonical_layout, puzzle_fingerprint


@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("reflect", [False, True])
def test_all_square_symmetries_and_relabeling(
    original_layout: list[list[int]], turns: int, reflect: bool
) -> None:
    board = np.array(original_layout)
    orient = np.fliplr(board) if reflect else board
    transformed = np.rot90(orient, turns)
    relabeled = np.array([83, 42, 9, 1024])[transformed]
    assert canonical_layout(transformed) == canonical_layout(board)
    assert canonical_layout(relabeled) == canonical_layout(board)
    assert puzzle_fingerprint(relabeled) == puzzle_fingerprint(board)


def test_combined_transformations(original_layout: list[list[int]]) -> None:
    layout = np.array(original_layout)
    transformed = np.flipud(np.rot90(layout.T, 3))
    large_labels = np.array([2**100, 1, 500, 33], dtype=object)
    assert puzzle_fingerprint(large_labels[transformed]) == puzzle_fingerprint(layout)


def test_fingerprint_distinguishes_sizes_and_region_shapes(
    original_layout: list[list[int]],
) -> None:
    assert canonical_layout(original_layout)[0] == 4
    assert puzzle_fingerprint(original_layout) != puzzle_fingerprint([[r] * 5 for r in range(5)])
    changed = [row.copy() for row in original_layout]
    changed[3][2] = 2
    assert puzzle_fingerprint(original_layout) != puzzle_fingerprint(changed)

    # Equal region sizes do not imply equal connectivity patterns or identity.
    bent = [[0, 0, 0, 1], [2, 0, 1, 1], [2, 2, 3, 1], [2, 3, 3, 3]]
    assert puzzle_fingerprint(bent) != puzzle_fingerprint([[r] * 4 for r in range(4)])


def test_fingerprint_matches_stable_digest() -> None:
    layout = [[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 2, 2], [1, 3, 3, 3]]
    assert puzzle_fingerprint(layout) == (
        "513710f629d068d944a8c186e2703980d508bd358c91b7b437705460ff20e529"
    )


@pytest.mark.parametrize("layout", [[], [0, 1], [[0, 0]], [[-1]], [[True]], [[2.0]]])
def test_invalid_fingerprint_input(layout: object) -> None:
    with pytest.raises(ValueError):
        canonical_layout(layout)
