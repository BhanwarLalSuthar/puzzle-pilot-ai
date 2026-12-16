"""Policy metrics, observable slices and weighted aggregation."""

import math

import pytest
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.training import decision_slices, merge_metrics, policy_metrics


def test_soft_target_metrics_and_empty_groups() -> None:
    probabilities = torch.tensor(
        [[0.1, 0.2, 0.4, 0.3], [0.25, 0.25, 0.25, 0.25]], dtype=torch.double
    )
    legal = torch.tensor([[True, True, True, True], [False, True, False, False]])
    target = torch.tensor([[0.5, 0.5, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=torch.double)
    results = policy_metrics(
        probabilities.log(),
        legal,
        target > 0,
        target,
        slices={
            "empty": torch.tensor([True, False]),
            "no_forced": torch.tensor([False, False]),
        },
    )
    all_rows = results["all"]
    assert all_rows.samples == 2 and all_rows.informative_states == 1
    assert all_rows.top1_accuracy == 0.5 and all_rows.top3_accuracy == 1
    assert all_rows.correct_mass == pytest.approx(0.65)
    assert all_rows.incorrect_legal_mass == pytest.approx(0.35)
    assert all_rows.target_entropy == pytest.approx(0.5 * math.log(2))
    assert all_rows.cross_entropy == pytest.approx(1.9560115 / 2)
    assert all_rows.kl_divergence == pytest.approx((1.9560115 - math.log(2)) / 2)
    assert all_rows.prediction_entropy == pytest.approx(
        -0.5 * sum(p * math.log(p) for p in (0.1, 0.2, 0.4, 0.3))
    )
    assert all_rows.invalid_action_rate == 0
    assert results["mixed_choice"] == results["empty"]
    assert results["no_forced"].samples == 0 and results["no_forced"].cross_entropy is None
    assert merge_metrics(
        [all_rows, results["mixed_choice"], results["no_forced"]]
    ).top1_accuracy == (pytest.approx(1 / 3))


def test_observable_slices_come_from_board_geometry() -> None:
    regions = [[0, 1, 1, 1], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]]
    board = PuzzleBoard(regions)
    features = [encode_state(board)]
    legal = [board.get_action_mask()]
    board.place_queen(0, 0)
    features.append(encode_state(board))
    legal.append(board.get_action_mask())
    slices = decision_slices(
        {
            "features": torch.stack([torch.from_numpy(x) for x in features]),
            "legal_action_mask": torch.stack([torch.from_numpy(x) for x in legal]),
            "puzzle_index": torch.tensor([9, 9]),
        },
        {9: regions},
    )
    assert slices["empty"].tolist() == [True, False]
    assert slices["no_singleton"].tolist() == [False, True]
    assert not slices["no_forced"][0]
