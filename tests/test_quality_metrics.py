"""Hand-checked decision categories and descriptive summaries."""

from pathlib import Path

import pytest

from puzzle_pilot.evaluation.metrics import is_nontrivial
from puzzle_pilot.evaluation.quality import analyze_quality, decision_summary


def test_decision_summary_distinguishes_trivial_and_mixed_states() -> None:
    result = decision_summary([(1, 1, True), (3, 3, False), (4, 2, True), (5, 1, False)])
    assert result == {
        "samples": 4,
        "one_legal_fraction": 0.25,
        "all_legal_correct_fraction": 0.5,
        "nontrivial_fraction": 0.5,
        "singleton_available_fraction": 0.5,
        "random_legal_correctness": pytest.approx(0.675),
    }
    assert not is_nontrivial(3, 0)
    assert not is_nontrivial(3, 3)
    assert is_nontrivial(3, 2)


def test_quality_size_depth_groups_and_held_out_split(torch_dataset_root: Path) -> None:
    result = analyze_quality(torch_dataset_root)
    assert result["overall"]["samples"] == 40
    assert result["groups"]["depth"][0]["samples"] == 8
    assert result["by_size_depth"][4][0]["random_legal_correctness"] == pytest.approx(1 / 4)
    assert result["by_size_depth"][5][0]["random_legal_correctness"] == pytest.approx(1 / 5)
    for size, row in result["puzzles_by_size"].items():
        assert row["puzzles"] == 4
        assert sum(row["region_size_distribution"].values()) == row["puzzles"] * size
    with pytest.raises(ValueError, match="train and/or validation"):
        analyze_quality(torch_dataset_root, ("test",))
