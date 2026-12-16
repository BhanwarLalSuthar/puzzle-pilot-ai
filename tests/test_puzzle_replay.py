"""Replay engine-consistent saved decisions and classify only the first error."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from puzzle_pilot.evaluation.held_out_analysis import analyze_failures
from puzzle_pilot.evaluation.replay import inspect_trace, record_episode


class FixedPolicy(nn.Module):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def forward(self, features):
        assert torch.is_inference_mode_enabled() and not self.training
        out = features.new_zeros((len(features), 16))
        out[:, [1, 7, 8, 14]] = 2.0
        if self.error:
            out[:, 2] = 2.05
        return out


def test_successful_trace_reconstructs_without_error(corrected_board):
    trace = record_episode(FixedPolicy(False), corrected_board.regions.tolist(), "cpu")
    error, decisions = inspect_trace(trace, [1, 7, 8, 14], 0.1)
    assert error is None and trace["moves"] == 4 and trace["status"] == "SOLVED"
    assert all(d["correct"] for d in decisions)
    assert trace["steps"][-1]["selected"] is None
    assert trace["steps"][-1]["placed"] == [1, 7, 8, 14]


def test_first_wrong_move_ranks_correct_alternatives(corrected_board):
    trace = record_episode(FixedPolicy(True), corrected_board.regions.tolist(), "cpu")
    error, decisions = inspect_trace(trace, [1, 7, 8, 14], 0.1)
    assert trace["status"] == "DEAD_END"
    assert len(decisions) == 1 and not decisions[0]["correct"]
    assert error["step"] == 1 and error["depth"] == error["correctly_placed_before"] == 0
    assert error["selected"] == 2 and error["best_correct_action"] == 1
    assert error["best_correct_rank"] == 2 and error["remaining_correct_actions"] == 4
    assert error["flags"]["near_tie"] and error["logit_gap"] == pytest.approx(0.05, abs=1e-6)
    assert error["subsequent_moves"] == trace["moves"] - 1
    failure, replays = analyze_failures(
        {"example": trace},
        {"example": [1, 7, 8, 14]},
        0.1,
        [{"size": 4, "depth": 0, "forced": False, "correct": True}],
    )
    assert failure["failure_depth_counts"] == {0: 1}
    assert failure["solve_rate_given_correct_first"] is None
    assert replays["example"]["steps"] == trace["steps"]
    bad = deepcopy(trace)
    bad["steps"][0]["legal"].pop()
    with pytest.raises(ValueError, match="legal mask"):
        inspect_trace(bad, [1, 7, 8, 14], 0.1)
