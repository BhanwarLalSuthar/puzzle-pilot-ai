"""Observable policies, conditional accuracy, and real terminal rollouts."""

from pathlib import Path
from random import Random

import numpy as np
import pytest

from puzzle_pilot.environment import GameStatus, PuzzleBoard
from puzzle_pilot.evaluation.baselines import (
    Baseline,
    Observation,
    action_support,
    choose_action,
    forced_actions,
    rollout,
)
from puzzle_pilot.evaluation.metrics import (
    evaluate_actions,
    evaluate_rollouts,
    expected_correctness,
)


def test_singleton_policy_uses_only_geometry_and_legal_mask() -> None:
    board = PuzzleBoard([[0, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 1], [2, 2, 2, 3]])
    obs = Observation.from_board(board)
    assert not hasattr(obs, "correct_mask") and not hasattr(obs, "target_distribution")
    assert action_support(Baseline.SINGLETON, obs).tolist() == [15]
    board.place_queen(3, 3)
    obs = Observation.from_board(board)
    np.testing.assert_array_equal(
        action_support(Baseline.SINGLETON, obs), np.flatnonzero(obs.legal_action_mask)
    )


def test_forced_row_column_and_region_detection() -> None:
    striped = np.repeat(np.arange(4)[:, None], 4, axis=1)
    legal = np.zeros((4, 4), dtype=np.bool_)
    legal[0, 0] = legal[1, 0] = legal[1, 1] = legal[2, 1] = legal[2, 2] = True
    assert forced_actions(Observation(striped, legal.ravel())).tolist() == [0, 10]
    assert forced_actions(Observation(striped, legal.T.ravel())).tolist() == [0, 10]
    regions = PuzzleBoard([[0, 1, 1, 1], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]).regions
    legal[:, :2] = True
    legal[:, 2:] = False
    observation = Observation(regions, legal.ravel())
    assert forced_actions(observation).tolist() == [0]
    assert action_support(Baseline.FORCED, observation).tolist() == [0]


def test_baselines_are_legal_on_partial_board(corrected_board: PuzzleBoard) -> None:
    corrected_board.place_queen(0, 1)
    obs = Observation.from_board(corrected_board)
    expected = np.flatnonzero(obs.legal_action_mask)
    for policy in Baseline:
        support = action_support(policy, obs)
        assert set(support) <= set(expected)
        assert obs.legal_action_mask[choose_action(policy, obs, Random(42))]
    label = np.isin(np.arange(16), [7, 8, 14])
    assert expected_correctness(action_support(Baseline.RANDOM, obs), label) == pytest.approx(3 / 7)
    assert expected_correctness(action_support(Baseline.FIRST, obs), label) == 1.0


def test_rollouts_check_real_termination_and_leave_input_empty(
    corrected_board: PuzzleBoard,
) -> None:
    solved_actions = iter((1, 7, 8, 14))
    solved = rollout(corrected_board, lambda _: next(solved_actions))
    assert solved.status is GameStatus.SOLVED and solved.moves == 4 and not solved.invalid_action
    failed = rollout(corrected_board, lambda _: 16)
    assert failed.invalid_action and failed.moves == 0
    a, b = Random(21), Random(21)
    first = rollout(corrected_board, lambda obs: choose_action(Baseline.RANDOM, obs, a))
    second = rollout(corrected_board, lambda obs: choose_action(Baseline.RANDOM, obs, b))
    assert first.status in (GameStatus.SOLVED, GameStatus.DEAD_END)
    assert not first.invalid_action and 0 < first.moves <= corrected_board.size
    assert (first.status, first.moves) == (second.status, second.moves)
    assert corrected_board.queen_count == 0


def test_validation_reports_and_test_isolation(torch_dataset_root: Path) -> None:
    with pytest.raises(ValueError, match="train and validation"):
        evaluate_actions(torch_dataset_root, "test")
    report = evaluate_actions(torch_dataset_root, "validation")
    assert report["random"]["overall"]["samples"] == 10
    assert report["random"]["empty"]["samples"] == 2
    assert report["random"]["empty"]["accuracy"] == pytest.approx((1 / 4 + 1 / 5) / 2)
    first = evaluate_rollouts(torch_dataset_root, trials=3, seed=11)
    second = evaluate_rollouts(torch_dataset_root, trials=3, seed=11)
    for policy in Baseline:
        key = policy.value
        assert first[key]["overall"]["distinct_puzzles"] == 2
        assert first[key]["overall"]["episodes"] == (2 if policy is Baseline.FIRST else 6)
        assert first[key]["overall"]["solve_rate"] == second[key]["overall"]["solve_rate"]
        assert first[key]["overall"]["mean_moves"] == second[key]["overall"]["mean_moves"]
