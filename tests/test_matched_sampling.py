"""Verify the controlled board schedule and collision-free cycle transitions."""

from collections import Counter

import numpy as np
import pytest

from puzzle_pilot.training import matched_sampling
from puzzle_pilot.training.matched_sampling import MatchedPlan, size_schedule


def test_fixed_schedule_and_cycling_through_non_divisible_buckets():
    counts = {4: 19, 5: 23}
    schedule = size_schedule(counts, 42)
    buckets = {4: tuple(range(9)), 5: tuple(range(9, 20))}
    a = MatchedPlan(schedule, buckets, seed=42, arm="a", batch_size=4)
    repeated = MatchedPlan(schedule, buckets, seed=42, arm="a", batch_size=4)
    b = MatchedPlan(schedule, buckets, seed=42, arm="b", batch_size=4)
    assert Counter(schedule) == counts and a.schedule_sha256 == b.schedule_sha256
    assert a.batches == repeated.batches and a.plan_sha256 != b.plan_sha256
    for size, ids in buckets.items():
        rows = [
            index
            for s, batch in zip(schedule, a.batches, strict=True)
            if s == size
            for index in batch
        ]
        for offset in range(0, len(rows) - len(ids) + 1, len(ids)):
            assert sorted(rows[offset : offset + len(ids)]) == list(ids)
    assert all(len(set(batch)) == 4 for batch in a.batches)
    assert a.position(42)["sizes"]["4"] == [8, 4]
    with pytest.raises(ValueError, match="cursor"):
        a.position(43)


def test_inventory_includes_shared_intervention_in_stratified(tmp_path, monkeypatch):
    class Dataset:
        root = tmp_path
        split = "train"
        size_buckets = {4: range(3)}

        def __len__(self):
            return 3

        def _arrays(self, size):
            return {
                "state_ids": np.array([b"a", b"b", b"c"]),
                "puzzle_indices": np.array([0, 0, 1]),
            }

    records = [
        {"state_id": "a", "puzzle_index": 0, "sources": ["stratified"], "policy": None},
        {
            "state_id": "b",
            "puzzle_index": 0,
            "sources": ["stratified", "expert_corrected"],
            "policy": {"intervention": True},
        },
        {
            "state_id": "c",
            "puzzle_index": 1,
            "sources": ["expert_corrected"],
            "policy": {"intervention": True},
        },
    ]
    monkeypatch.setattr(matched_sampling, "read_puzzles", lambda path: records)
    inventory = matched_sampling.train_inventory(Dataset(), {0, 1})
    assert inventory.eligible("stratified") == {4: (0, 1)}
    assert inventory.eligible("combined") == {4: (0, 1, 2)}
    assert inventory.interventions == {1, 2}
    with pytest.raises(ValueError, match="split"):
        matched_sampling.train_inventory(Dataset(), {0})
    forbidden = Dataset()
    forbidden.split = "validation"
    with pytest.raises(ValueError, match="training data only"):
        matched_sampling.train_inventory(forbidden, {0, 1})
