"""Verify development-only inventory projection without local datasets."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import write_json, write_puzzles
from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl import puzzle_source as sources


def _record(size, split, index, regions):
    return {
        "audit": {"solution_action_ids": ["hidden"]},
        "board_size": size,
        "fingerprint": "fixture",
        "puzzle_index": index,
        "region_size_std": 0.0,
        "regions": regions,
        "sampling": {},
        "split": split,
        "verified_unique": False,
    }


@pytest.fixture
def inventory(tmp_path):
    records = []
    counts = {}
    for size in sources.SIZES:
        rows = [[r] * size for r in range(size)]
        columns = [list(range(size)) for _ in range(size)]
        records.extend(
            [
                _record(size, "train", size + 300, columns),
                _record(size, "validation", size + 100, columns),
                _record(size, "train", size, rows),
                _record(size, "test", size + 200, "test layout cannot be decoded as a board"),
            ]
        )
        counts[str(size)] = {"train": {"puzzles": 2}, "validation": {"puzzles": 1}}
    write_puzzles(tmp_path / "puzzles.jsonl", records)
    write_json(
        tmp_path / "manifest.json",
        {
            "dataset_version": "v1.0",
            "status": "complete",
            "counts_by_size_and_split": counts,
        },
    )
    write_json(
        tmp_path / "checksums.json",
        {
            filename: sha256_file(tmp_path / filename)
            for filename in ("puzzles.jsonl", "manifest.json")
        },
    )
    return tmp_path


def test_only_requested_layouts_are_projected_and_cached(inventory, monkeypatch):
    reads = []

    def decode(data):
        reads.append(data)
        assert data.startswith("[[") and "hidden" not in data
        return json.loads(data)

    monkeypatch.setattr(sources, "json", SimpleNamespace(loads=decode))
    train = PuzzleSource.from_dataset(4, root=inventory)
    assert train.puzzle_indices == (4, 304)
    assert len(reads) == 10
    assert PuzzleSource.from_dataset(4, root=inventory) is train
    val = PuzzleSource.from_dataset(4, "validation", root=inventory)
    assert val.puzzle_indices == (104,)
    assert len(reads) == 15
    env = PuzzlePilotEnv(4, dataset_root=inventory)
    with pytest.raises(ValueError, match="eligible"):
        env.reset(options={"puzzle_index": 104})
    with pytest.raises(ValueError, match="eligible"):
        env.reset(options={"puzzle_index": 204})
    reference = train.empty_board(4)
    reference.place_queen(0, 0)
    assert train.empty_board(4).queen_count == 0
    assert not np.array_equal(train.empty_board(4).regions, val.empty_board(104).regions)


def test_held_out_source_rejected_before_opening_a_path(tmp_path):
    with pytest.raises(ValueError, match="train and validation"):
        PuzzleSource.from_dataset(4, "test", root=tmp_path / "missing")
    with pytest.raises(ValueError, match="train and validation"):
        PuzzlePilotEnv(4, source="test", dataset_root=tmp_path / "missing")


def test_source_rejects_tampered_inventory(inventory):
    with (inventory / "puzzles.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        PuzzleSource.from_dataset(4, root=inventory)
