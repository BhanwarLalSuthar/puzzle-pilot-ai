"""Original puzzle fixture for engine tests."""

import pytest

from puzzle_pilot.data import VerifiedSolution
from puzzle_pilot.environment import PuzzleBoard


@pytest.fixture
def original_layout() -> list[list[int]]:
    """Return a fresh copy of the original region layout."""
    return [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 3, 1]]


@pytest.fixture
def corrected_board(original_layout: list[list[int]]) -> PuzzleBoard:
    """The corrected 4x4 regression puzzle with one solution."""
    original_layout[3][2] = 2
    return PuzzleBoard(original_layout)


@pytest.fixture
def verified_solution(corrected_board: PuzzleBoard) -> VerifiedSolution:
    """The known placements, in the expert's replay order."""
    return VerifiedSolution(corrected_board, (1, 7, 8, 14))
