"""Round-trip the shard schema and independently check baseline statistics."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from puzzle_pilot.data.builder import build_dataset
from puzzle_pilot.data.dataset_config import SPLITS, DatasetConfig
from puzzle_pilot.data.integrity import verify_dataset
from puzzle_pilot.data.statistics import baseline_metrics
from puzzle_pilot.data.storage import load_shard, read_json, read_puzzles, shard_path
from test_dataset_builder import small_config


def test_round_trip_types_shapes_references_and_no_state_leakage(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    manifest = build_dataset(DatasetConfig.from_dict(small_config(root)))
    assert manifest["actual_puzzles"] == 5 and manifest["actual_samples"] == 25
    assert verify_dataset(root, deep=True).samples_verified == 25
    metadata = read_puzzles(root / "puzzles.jsonl")
    seen = set()
    assigned = {}
    for split, count in zip(SPLITS, (3, 1, 1), strict=True):
        path = root / shard_path(split, 4)
        with np.load(path, allow_pickle=False) as archive:
            assert archive["features"].shape == (count * 5, 10, 4, 4)
            assert archive["features"].dtype == np.float32
            assert archive["legal_action_masks"].dtype == np.bool_
            assert archive["correct_action_masks"].dtype == np.bool_
            assert archive["target_distributions"].shape == (count * 5, 16)
            assert archive["target_distributions"].dtype == np.float32
            assert archive["puzzle_indices"].dtype == np.int64
            assert archive["placed_queen_counts"].dtype == np.int32
            assert archive["state_ids"].dtype == np.dtype("S64")
            assert (archive["expert_action_ids"] == -1).all()
            assert all(archive[name].dtype.kind != "O" for name in archive.files)
            for index, state in zip(archive["puzzle_indices"], archive["state_ids"], strict=True):
                puzzle = metadata[index]
                assert puzzle["split"] == split
                assert assigned.setdefault(puzzle["fingerprint"], split) == split
                assert state not in seen
                seen.add(state)
    assert len(seen) == 25 and len(assigned) == 5


def test_empty_split_has_a_valid_npz_schema(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    config = DatasetConfig.from_dict(small_config(root, puzzle_counts={"4": 1}))
    build_dataset(config)
    assert load_shard(root / "validation/size_4.npz", 4, 0)["features"].shape == (0, 10, 4, 4)
    assert load_shard(root / "test/size_4.npz", 4, 0)["state_ids"].shape == (0,)


def test_statistics_match_counts_and_random_legal_baseline(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    build_dataset(DatasetConfig.from_dict(small_config(root)))
    stats = read_json(root / "statistics.json")
    legal, correct, depths = [], [], []
    for split, count in zip(SPLITS, (3, 1, 1), strict=True):
        arrays = load_shard(root / shard_path(split, 4), 4, count * 5)
        legal.extend(arrays["legal_action_masks"].sum(axis=1).tolist())
        correct.extend(arrays["correct_action_masks"].sum(axis=1).tolist())
        depths.extend(arrays["placed_queen_counts"].tolist())
    size = stats["by_size"]["4"]
    assert size["depths"] == {str(depth): count for depth, count in Counter(depths).items()}
    assert size["baseline"]["mean_correct_probability"] == pytest.approx(
        sum(c / allowed for c, allowed in zip(correct, legal, strict=True)) / 25
    )
    assert size["baseline"]["one_legal_fraction"] == legal.count(1) / 25
    assert (
        size["baseline"]["all_legal_correct_fraction"]
        == sum(c == allowed for c, allowed in zip(correct, legal, strict=True)) / 25
    )
    assert stats["storage"]["compressed_npz_bytes"] == sum(
        path.stat().st_size for path in root.rglob("*.npz")
    )
    assert stats["storage"]["raw_array_bytes"] == 25 * (46 * 4**2 + 8 + 4 + 8 + 64)
    assert baseline_metrics(np.array([1, 2, 4]), np.array([1, 2, 1])) == {
        "samples": 3,
        "mean_correct_probability": 0.75,
        "one_legal_fraction": 1 / 3,
        "all_legal_correct_fraction": 2 / 3,
        "mixed_options_fraction": 1 / 3,
    }
