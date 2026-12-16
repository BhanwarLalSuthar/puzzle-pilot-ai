"""Original puzzle fixture for engine tests."""

from pathlib import Path

import pytest

from puzzle_pilot.data import VerifiedSolution
from puzzle_pilot.environment import PuzzleBoard


@pytest.fixture(scope="session")
def torch_dataset_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a small verified dataset with two sizes for loader and evaluation tests."""
    from puzzle_pilot.data.builder import build_dataset
    from puzzle_pilot.data.dataset_config import DatasetConfig
    from test_dataset_builder import small_config

    root = tmp_path_factory.mktemp("torch-dataset") / "dataset"
    build_dataset(
        DatasetConfig.from_dict(
            small_config(root, puzzle_counts={"4": 5, "5": 5}, max_candidate_attempts=100)
        )
    )
    return root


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


@pytest.fixture
def training_batch() -> dict:
    """Small board-shaped observations with different legal supports."""
    import torch

    rng = torch.Generator().manual_seed(19)
    features = torch.rand((2, 10, 4, 4), generator=rng)
    legal = torch.zeros(2, 16, dtype=torch.bool)
    legal[:, :4] = True
    legal[1, 3] = False
    target = torch.zeros(2, 16)
    target[0, :2] = 0.5
    target[1, 2] = 1
    return {
        "features": features,
        "legal_action_mask": legal,
        "correct_action_mask": target > 0,
        "target_distribution": target,
    }
