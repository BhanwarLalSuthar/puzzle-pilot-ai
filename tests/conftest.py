"""Original puzzle fixture for engine tests."""

from pathlib import Path

import pytest

from puzzle_pilot.data import VerifiedSolution
from puzzle_pilot.environment import PuzzleBoard


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--live-browser", action="store_true", help="Test the running local app")
    parser.addoption("--browser-channel", choices=("chrome", "chromium"), default="chrome")
    parser.addoption("--browser-url", default="http://127.0.0.1:5173")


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
def ppo_fixture(corrected_board):
    """Tiny deterministic on-policy workload with a single real fixture layout."""
    from puzzle_pilot.models import ActorCriticConfig, PolicyConfig, PuzzleActorCritic
    from puzzle_pilot.rl.ppo_config import PPOConfig
    from puzzle_pilot.rl.puzzle_source import PuzzleSource

    source = PuzzleSource.from_fixtures(4, [corrected_board.regions])
    config = PPOConfig(
        num_envs=2,
        rollout_horizon=5,
        minibatch_size=5,
        ppo_epochs=2,
        optimization_device="cpu",
        target_kl=None,
    )
    actor = PolicyConfig(hidden_channels=8, groups=2, residual_blocks=1)
    return PuzzleActorCritic(ActorCriticConfig(actor=actor, critic_hidden=8)), config, source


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
