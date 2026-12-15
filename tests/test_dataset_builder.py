"""Configuration, reproducible builds, assignment retention, and safe failure."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from puzzle_pilot.data.builder import DatasetBuildError, build_dataset
from puzzle_pilot.data.dataset_config import DatasetConfig
from puzzle_pilot.data.integrity import verify_dataset
from puzzle_pilot.data.storage import read_puzzles


def small_config(output: Path, **changes: Any) -> dict[str, Any]:
    """Use small counts and nonempty split quotas for fast end-to-end tests."""
    return {
        "dataset_version": "v0.1",
        "feature_schema_version": 1,
        "master_seed": 42,
        "puzzle_counts": {"4": 5},
        "samples_per_puzzle": 5,
        "sampling_method": "stratified",
        "split_ratios": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "generator": {
            "max_plant_nodes": 100,
            "protect_seeds": None,
            "solver_strategy": "mrv",
            "forward_checking": True,
        },
        "max_candidate_attempts": 30,
        "max_seconds_per_size": None,
        "output_directory": str(output),
    } | changes


@pytest.mark.parametrize(
    "change",
    [
        {"dataset_version": "../x"},
        {"feature_schema_version": 2},
        {"master_seed": True},
        {"puzzle_counts": {}},
        {"puzzle_counts": {"03": 1}},
        {"puzzle_counts": {"4": 0}},
        {"samples_per_puzzle": 16},
        {"sampling_method": "random_subset"},
        {"split_ratios": {"train": 0.7, "validation": 0.1, "test": 0.1}},
        {"split_ratios": {"train": 1.0, "validation": -0.1, "test": 0.1}},
        {"split_ratios": {"train": True, "validation": 0, "test": 0}},
        {"max_candidate_attempts": 0},
        {"max_seconds_per_size": float("nan")},
        {"output_directory": ""},
    ],
)
def test_invalid_configuration(tmp_path: Path, change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        DatasetConfig.from_dict(small_config(tmp_path / "data", **change))


def test_checked_in_configs_match_requested_totals() -> None:
    root = Path(__file__).resolve().parents[1] / "configs" / "datasets"
    pilot = DatasetConfig.load(root / "pilot_v0_1.json")
    training = DatasetConfig.load(root / "training_v1_0.json")
    assert dict(pilot.puzzle_counts) == dict.fromkeys(range(4, 9), 100)
    assert dict(training.puzzle_counts) == {4: 500, 5: 1000, 6: 2000, 7: 3000, 8: 3500}
    assert pilot.samples_per_puzzle == training.samples_per_puzzle == 12
    assert pilot.master_seed == training.master_seed == 42


def test_reproducible_builds_and_independent_size_streams(tmp_path: Path) -> None:
    paths = [tmp_path / name for name in ("first", "second", "fours")]
    a, b, c = paths
    first = build_dataset(DatasetConfig.from_dict(small_config(a, puzzle_counts={"5": 3, "4": 5})))
    second = build_dataset(DatasetConfig.from_dict(small_config(b, puzzle_counts={"4": 5, "5": 3})))
    build_dataset(DatasetConfig.from_dict(small_config(c)))
    assert first["semantic_fingerprint"] == second["semantic_fingerprint"]
    assert first["configuration"]["output_directory"] != second["configuration"]["output_directory"]
    assert {
        (p["fingerprint"], p["split"], p["sampling"]["seed"])
        for p in read_puzzles(a / "puzzles.jsonl")
        if p["board_size"] == 4
    } == {
        (p["fingerprint"], p["split"], p["sampling"]["seed"])
        for p in read_puzzles(c / "puzzles.jsonl")
    }
    with (
        np.load(a / "train/size_4.npz", allow_pickle=False) as left,
        np.load(c / "train/size_4.npz", allow_pickle=False) as right,
    ):
        np.testing.assert_array_equal(left["state_ids"], right["state_ids"])
        np.testing.assert_array_equal(left["target_distributions"], right["target_distributions"])


def test_scaling_retains_puzzles_and_original_assignments(tmp_path: Path) -> None:
    original, expanded = tmp_path / "original", tmp_path / "expanded"
    build_dataset(DatasetConfig.from_dict(small_config(original)))
    next_config = DatasetConfig.from_dict(
        small_config(expanded, dataset_version="v0.2", puzzle_counts={"4": 10}, master_seed=17)
    )
    build_dataset(next_config, preserve_assignments=original)
    old = {p["fingerprint"]: p["split"] for p in read_puzzles(original / "puzzles.jsonl")}
    new = {p["fingerprint"]: p["split"] for p in read_puzzles(expanded / "puzzles.jsonl")}
    assert old.items() <= new.items() and len(new) == 10
    assert verify_dataset(original, deep=True).puzzles_verified == 5


def test_existing_output_is_protected(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "user-file"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        build_dataset(DatasetConfig.from_dict(small_config(output)))
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_budget_exhaustion_does_not_publish_or_leave_staging_files(tmp_path: Path) -> None:
    output = tmp_path / "exhausted"
    config = DatasetConfig.from_dict(
        small_config(output, puzzle_counts={"4": 5}, max_candidate_attempts=1)
    )
    with pytest.raises(DatasetBuildError, match="No dataset was published") as error:
        build_dataset(config)
    assert error.value.diagnostics["4"]["attempts"] == 1
    assert error.value.diagnostics["4"]["accepted"] <= 1
    assert list(tmp_path.iterdir()) == []


def test_stage_is_cleaned_when_verification_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reject(*args: object, **kwargs: object) -> None:
        raise ValueError("staged verification failed")

    monkeypatch.setattr("puzzle_pilot.data.builder.verify_dataset", reject)
    with pytest.raises(ValueError, match="staged verification failed"):
        build_dataset(DatasetConfig.from_dict(small_config(tmp_path / "output")))
    assert list(tmp_path.iterdir()) == []
