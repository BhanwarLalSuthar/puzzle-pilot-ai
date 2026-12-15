"""CPU dataset indexing, split selection, and independent cached rows."""

import pickle
from pathlib import Path

import pytest
import torch

from puzzle_pilot.data.storage import read_puzzles
from puzzle_pilot.data.torch_dataset import PuzzleDataset


def test_indexing_and_types(torch_dataset_root: Path) -> None:
    data = PuzzleDataset(torch_dataset_root, "train")
    assert len(data) == 30
    assert data[0]["board_size"] == 4 and data[-1]["board_size"] == 5
    for index, size in ((0, 4), (15, 5)):
        item = data[index]
        assert item["features"].shape == (10, size, size)
        assert item["features"].dtype == torch.float32
        assert item["target_distribution"].dtype == torch.float32
        assert item["target_distribution"].sum().item() == pytest.approx(1)
        for key in ("legal_action_mask", "correct_action_mask"):
            assert item[key].shape == (size**2,)
            assert item[key].dtype == torch.bool
            assert item[key].device.type == "cpu"
        assert item["features"].device.type == "cpu"
        assert item["expert_action_id"] == -1
        assert len(item["state_id"]) == 64
        assert item["placed_queen_count"] in range(size)
    with pytest.raises(IndexError, match="train"):
        data[30]
    with pytest.raises(IndexError):
        data[-31]
    with pytest.raises(TypeError):
        data[True]


def test_filtering_and_split_references(torch_dataset_root: Path) -> None:
    records = read_puzzles(torch_dataset_root / "puzzles.jsonl")
    groups = []
    for split, count in (("train", 15), ("validation", 5), ("test", 5)):
        dataset = PuzzleDataset(torch_dataset_root, split, board_sizes=(5,), verification="none")
        assert len(dataset) == count
        refs = {dataset[i]["puzzle_index"] for i in range(len(dataset))}
        assert all(records[i]["split"] == split and records[i]["board_size"] == 5 for i in refs)
        groups.append(refs)
    assert len(set.union(*groups)) == sum(map(len, groups))
    with pytest.raises(ValueError, match="board_sizes"):
        PuzzleDataset(torch_dataset_root, "train", board_sizes=(8,), verification="none")
    with pytest.raises(ValueError, match="Unknown split"):
        PuzzleDataset(torch_dataset_root, "other")


def test_cache_reads_once_and_returns_independent_tensors(
    torch_dataset_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from puzzle_pilot.data import torch_dataset

    original = torch_dataset.load_shard
    calls = []

    def counted(*args):
        calls.append(args[1])
        return original(*args)

    monkeypatch.setattr(torch_dataset, "load_shard", counted)
    data = PuzzleDataset(torch_dataset_root, "train", verification="none", cache_shards=1)
    first = data[0]
    first["features"].fill_(99)
    first["target_distribution"].zero_()
    assert data[0]["features"].max() == 1
    assert data[0]["target_distribution"].sum().item() == pytest.approx(1)
    assert calls == [4]
    data[-1]
    data[0]
    assert calls == [4, 5, 4]
    spawned_copy = pickle.loads(pickle.dumps(data))
    spawned_copy[0]
    assert calls == [4, 5, 4, 4]
