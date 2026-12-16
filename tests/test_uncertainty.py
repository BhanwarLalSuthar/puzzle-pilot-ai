"""Verify Wilson coverage formulas and paired, stratified puzzle resampling."""

import numpy as np
import pytest

from puzzle_pilot.evaluation.uncertainty import PuzzleBootstrap, wilson


def test_wilson_known_example_and_boundaries():
    assert wilson(5, 10) == pytest.approx([0.236593, 0.763407], abs=1e-6)
    assert wilson(0, 10)[0] == 0
    assert wilson(10, 10)[1] == 1
    with pytest.raises(ValueError):
        wilson(1, 0)


def test_stratified_draws_and_ratio_weighting():
    sizes = {"a": 4, "b": 4, "c": 5, "d": 5}
    first = PuzzleBootstrap(sizes, seed=42, resamples=200)
    assert np.array_equal(first.draws, PuzzleBootstrap(sizes, seed=42, resamples=200).draws)
    assert ((first.draws < 2).sum(axis=1) == 2).all()
    values = {"a": (1, 1), "b": (1, 3), "c": (1, 2), "d": (1, 2)}
    result = first.interval(values, minimum_puzzles=1)
    assert result["estimate"] == 0.5 and result["samples"] == 8
    assert result["ci95"][0] < 0.5 < result["ci95"][1]
    assert first.interval(dict.fromkeys(sizes, (0, 0))) == {
        "estimate": None,
        "ci95": None,
        "puzzles": 0,
        "samples": 0,
        "valid_resamples": None,
    }


def test_pairing_by_id_and_whole_puzzle_comparisons():
    sizes = {str(i): 4 for i in range(5)}
    bootstrap = PuzzleBootstrap(sizes, seed=42)
    neural = {key: 1.0 for key in sizes}
    other = {key: 0.25 for key in reversed(sizes)}
    results = bootstrap.paired(neural, other)
    assert results["ci95"] == [0.75, 0.75]
    assert results["primary_favored"] == 5
    assert results["comparison_favored"] == results["equal"] == 0
    assert results["pairs"]["0"] == {"primary": 1.0, "comparison": 0.25, "delta": 0.75}
    with pytest.raises(ValueError, match="same puzzle IDs"):
        bootstrap.paired(neural, {"unmatched": 0.0})
