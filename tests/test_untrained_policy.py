"""Validation-only scoring and the puzzle-level uncertainty report."""

from pathlib import Path

from puzzle_pilot.evaluation.untrained_policy import evaluate_untrained
from puzzle_pilot.models import PolicyConfig


def test_untrained_scoring_preserves_validation_puzzle_counts(torch_dataset_root: Path) -> None:
    report = evaluate_untrained(
        torch_dataset_root,
        PolicyConfig(hidden_channels=4, groups=2, residual_blocks=1),
        (42, 43),
    )
    assert report["samples"] == 10 and report["puzzles"] == 2
    for result in report["per_seed"].values():
        assert result["rollout"]["episodes"] == 2
        assert result["action_invalid_rate"] == result["rollout"]["invalid_action_rate"] == 0
        assert result["actions"]["empty"]["samples"] == 2
        assert {size: row["samples"] for size, row in result["actions_by_size"].items()} == {
            4: 5,
            5: 5,
        }
    for lower, upper in report["puzzle_bootstrap_95"].values():
        assert 0 <= lower <= upper <= 1
