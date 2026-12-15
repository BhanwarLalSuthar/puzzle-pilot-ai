"""Detect both physical corruption and valid-looking semantic tampering."""

from pathlib import Path

import numpy as np
import pytest

from puzzle_pilot.data.builder import build_dataset
from puzzle_pilot.data.dataset_config import SPLITS, DatasetConfig
from puzzle_pilot.data.integrity import DatasetIntegrityError, sha256_file, verify_dataset
from puzzle_pilot.data.storage import (
    SemanticDigest,
    load_shard,
    read_json,
    read_puzzles,
    shard_path,
    write_json,
    write_puzzles,
)
from test_dataset_builder import small_config


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """Build a disposable dataset to test tamper detection."""
    root = tmp_path / "dataset"
    build_dataset(DatasetConfig.from_dict(small_config(root)))
    return root


def _reseal(root: Path, *, rehash_semantics: bool = False) -> None:
    """Replace physical hashes so tests can exercise checks after SHA verification."""
    manifest = read_json(root / "manifest.json")
    if rehash_semantics:
        digest = SemanticDigest(1, read_puzzles(root / "puzzles.jsonl"))
        for split, count in zip(SPLITS, (15, 5, 5), strict=True):
            relative = shard_path(split, 4)
            digest.add_shard(relative, load_shard(root / relative, 4, count))
        manifest["semantic_fingerprint"] = digest.hexdigest()
        stats = read_json(root / "statistics.json")
        compressed = sum(path.stat().st_size for path in root.rglob("*.npz"))
        stats["storage"]["compressed_npz_bytes"] = compressed
        stats["storage"]["compression_ratio"] = stats["storage"]["raw_array_bytes"] / compressed
        write_json(root / "statistics.json", stats)
    manifest["files"] = {path: (root / path).stat().st_size for path in manifest["files"]}
    write_json(root / "manifest.json", manifest)
    checksums = read_json(root / "checksums.json")
    write_json(root / "checksums.json", {path: sha256_file(root / path) for path in checksums})


def test_corrupted_file_is_caught_by_checksum(dataset: Path) -> None:
    path = dataset / "train/size_4.npz"
    path.write_bytes(path.read_bytes() + b"bad")
    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch: train/size_4"):
        verify_dataset(dataset)


def test_missing_file_is_detected(dataset: Path) -> None:
    (dataset / "test/size_4.npz").unlink()
    with pytest.raises(DatasetIntegrityError, match="missing.*test/size_4"):
        verify_dataset(dataset)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("fingerprint", "0" * 64, "Canonical fingerprint"), ("split", "invalid", "split assignment")],
)
def test_invalid_puzzle_metadata(dataset: Path, field: str, value: str, message: str) -> None:
    records = read_puzzles(dataset / "puzzles.jsonl")
    records[0][field] = value
    write_puzzles(dataset / "puzzles.jsonl", records)
    _reseal(dataset)
    with pytest.raises(DatasetIntegrityError, match=message):
        verify_dataset(dataset)


def test_deep_verification_detects_a_resealed_wrong_policy(dataset: Path) -> None:
    path = dataset / "train/size_4.npz"
    arrays = load_shard(path, 4, 15)
    mask = arrays["correct_action_masks"][0]
    positive, negative = np.flatnonzero(mask)[0], np.flatnonzero(~mask)[0]
    mask[positive], mask[negative] = False, True
    distribution = arrays["target_distributions"][0]
    distribution[positive], distribution[negative] = 0, 0.25
    np.savez_compressed(path, **arrays)
    _reseal(dataset, rehash_semantics=True)
    assert verify_dataset(dataset).samples_verified == 25
    with pytest.raises(DatasetIntegrityError, match="sample 0, puzzle .*correct_action_mask"):
        verify_dataset(dataset, deep=True)


def test_semantic_fingerprint_ignores_environmental_metadata(dataset: Path) -> None:
    manifest = read_json(dataset / "manifest.json")
    fingerprint = manifest["semantic_fingerprint"]
    manifest["created_at_utc"] = "2030-01-01T00:00:00Z"
    manifest["git"] = {"working_tree_modified": False, "revision": "test"}
    write_json(dataset / "manifest.json", manifest)
    _reseal(dataset)
    assert verify_dataset(dataset).manifest["semantic_fingerprint"] == fingerprint


def test_unexpected_array_field_is_rejected(dataset: Path) -> None:
    path = dataset / "test/size_4.npz"
    arrays = load_shard(path, 4, 5)
    np.savez_compressed(path, **arrays, hidden_solution=np.zeros(5))
    _reseal(dataset)
    with pytest.raises(DatasetIntegrityError, match="unexpected numerical fields"):
        verify_dataset(dataset)


def test_puzzle_references_cannot_cross_splits(dataset: Path) -> None:
    records = read_puzzles(dataset / "puzzles.jsonl")
    foreign = next(p["puzzle_index"] for p in records if p["split"] == "validation")
    path = dataset / "train/size_4.npz"
    arrays = load_shard(path, 4, 15)
    arrays["puzzle_indices"][0] = foreign
    np.savez_compressed(path, **arrays)
    _reseal(dataset)
    with pytest.raises(DatasetIntegrityError, match="does not belong to this split"):
        verify_dataset(dataset)
