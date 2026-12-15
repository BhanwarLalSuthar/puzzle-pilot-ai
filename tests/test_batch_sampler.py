"""Batch homogeneity, coverage, and seed-controlled epoch variation."""

import random

import pytest

from puzzle_pilot.data.batch_sampler import SizeGroupedBatchSampler


def test_complete_epoch_covers_unique_indices_in_homogeneous_batches() -> None:
    sampler = SizeGroupedBatchSampler({4: range(17), 8: range(17, 32)}, 4)
    batches = list(sampler)
    assert sorted(i for batch in batches for i in batch) == list(range(32))
    assert all(len({i < 17 for i in batch}) == 1 for batch in batches)
    assert len(batches) == len(sampler) == 9
    assert sorted(map(len, batches)) == [1, 3, 4, 4, 4, 4, 4, 4, 4]


def test_epoch_and_seed_are_stable_without_changing_global_rng() -> None:
    buckets = {8: range(10, 30), 4: range(10)}
    before = random.getstate()
    a = SizeGroupedBatchSampler(buckets, 3, seed=99)
    b = SizeGroupedBatchSampler(dict(reversed(list(buckets.items()))), 3, seed=99)
    first = list(a)
    assert first == list(a) == list(b)
    a.set_epoch(1)
    b.set_epoch(1)
    assert list(a) == list(b) != first
    assert sorted(i for batch in a for i in batch) == list(range(30))
    assert random.getstate() == before


def test_evaluation_order_and_drop_last_are_per_bucket() -> None:
    buckets = {5: [6, 7], 4: range(6)}
    large = SizeGroupedBatchSampler(buckets, 20, shuffle=False)
    large.set_epoch(10)
    assert list(large) == [list(range(6)), [6, 7]]
    dropped = SizeGroupedBatchSampler(buckets, 4, shuffle=False, drop_last=True)
    assert len(dropped) == 1 and list(dropped) == [[0, 1, 2, 3]]
    assert len(SizeGroupedBatchSampler({}, 4)) == 0
    with pytest.raises(ValueError, match="distinct"):
        SizeGroupedBatchSampler({4: [0, 1], 5: [1, 2]})
