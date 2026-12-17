"""Provenance-aware full-batch sampling with a shared board-size schedule."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from random import Random

import numpy as np

from puzzle_pilot.data.phase6_integrity import provenance_path
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import json_bytes, read_puzzles
from puzzle_pilot.data.torch_dataset import PuzzleDataset


@dataclass(frozen=True, slots=True)
class TrainInventory:
    """Training indices and privilege metadata loaded from matched sidecar rows."""

    buckets: dict[int, tuple[int, ...]]
    stratified: frozenset[int]
    interventions: frozenset[int]
    puzzles: dict[int, int]
    policy: frozenset[int]

    def eligible(self, provenance: str) -> dict[int, tuple[int, ...]]:
        if provenance == "combined":
            return self.buckets
        if provenance == "stratified":
            return {
                size: tuple(i for i in ids if i in self.stratified)
                for size, ids in self.buckets.items()
            }
        raise ValueError("Unknown training provenance")


def train_inventory(dataset: PuzzleDataset, training_puzzles: set[int]) -> TrainInventory:
    """Bind sidecar evidence to the actual training shard order and canonical ownership."""
    if dataset.split != "train":
        raise ValueError("A matched sampler can use training data only")
    buckets = {}
    stratified, interventions, policy = set(), set(), set()
    puzzles = {}
    for size, indices in dataset.size_buckets.items():
        arrays = dataset._arrays(size)
        metadata = read_puzzles(dataset.root / provenance_path(size))
        buckets[size] = tuple(indices)
        for index, row, state, puzzle in zip(
            indices, metadata, arrays["state_ids"], arrays["puzzle_indices"], strict=True
        ):
            if (
                row["state_id"] != bytes(state).decode("ascii")
                or row["puzzle_index"] != int(puzzle)
                or int(puzzle) not in training_puzzles
            ):
                raise ValueError("Training sidecar disagrees with trusted shard row or split")
            puzzles[index] = int(puzzle)
            if "stratified" in row["sources"]:
                stratified.add(index)
            if row["policy"] is not None:
                policy.add(index)
                if row["policy"]["intervention"]:
                    interventions.add(index)
    if len(puzzles) != len(dataset) or set(puzzles.values()) != training_puzzles:
        raise ValueError("Incomplete training inventory")
    return TrainInventory(
        buckets, frozenset(stratified), frozenset(interventions), puzzles, frozenset(policy)
    )


def size_schedule(counts: dict[int, int], seed: int) -> tuple[int, ...]:
    """Shuffle the exact quotas using a stream independent of within-size sampling."""
    if not counts or any(type(n) is not int or n < 1 for n in counts.values()):
        raise ValueError("Expected positive board-size update quotas")
    sizes = [size for size, n in sorted(counts.items()) for _ in range(n)]
    Random(derive_seed(seed, "phase6b-size-schedule")).shuffle(sizes)
    return tuple(sizes)


class _Cycle:
    def __init__(self, eligible: tuple[int, ...], rng: Random) -> None:
        self.eligible = eligible
        self.rng = rng
        self.order: list[int] = []
        self.offset = 0

    def batch(self, count: int) -> tuple[int, ...]:
        first = self.order[self.offset : self.offset + count]
        self.offset += len(first)
        if len(first) == count:
            return tuple(first)
        self.order = list(self.eligible)
        self.rng.shuffle(self.order)
        # Move cross-cycle collisions to the back of the new cycle while retaining
        # each index exactly once in that cycle. The previous tail is fully consumed.
        used = set(first)
        need = count - len(first)
        available = (i for i in range(need, len(self.order)) if self.order[i] not in used)
        for i in range(need):
            if self.order[i] in used:
                other = next(available)
                self.order[i], self.order[other] = self.order[other], self.order[i]
        self.offset = need
        return tuple(first + self.order[:need])


class MatchedPlan:
    """Deterministic plan with a single update cursor sufficient for exact resumption."""

    def __init__(
        self,
        schedule: tuple[int, ...],
        buckets: dict[int, tuple[int, ...]],
        *,
        seed: int,
        arm: str,
        batch_size: int,
    ) -> None:
        if batch_size < 1 or set(schedule) != set(buckets):
            raise ValueError("The size schedule must cover all eligible buckets")
        self.schedule = schedule
        self.batch_size = batch_size
        self.bucket_lengths = {size: len(ids) for size, ids in buckets.items()}
        flat = [i for ids in buckets.values() for i in ids]
        if len(set(flat)) != len(flat) or any(len(ids) < batch_size for ids in buckets.values()):
            raise ValueError("Matched training needs disjoint buckets with at least a full batch")
        cycles = {
            size: _Cycle(ids, Random(derive_seed(seed, "phase6b-cycle", arm, size)))
            for size, ids in buckets.items()
        }
        self.batches = tuple(cycles[size].batch(batch_size) for size in schedule)
        self.schedule_sha256 = sha256(json_bytes(schedule)).hexdigest()
        self.plan_sha256 = sha256(json_bytes(self.batches)).hexdigest()

    def position(self, updates: int) -> dict:
        """Report the next update and how many cycles and rows have been consumed."""
        if not 0 <= updates <= len(self.batches):
            raise ValueError("Invalid matched sampler cursor")
        counts = Counter(self.schedule[:updates])
        return {
            "next_update": updates,
            "sizes": {
                str(size): list(divmod(counts[size] * self.batch_size, length))
                for size, length in sorted(self.bucket_lengths.items())
            },
        }

    def exposure(self, inventory: TrainInventory, updates: int) -> dict:
        """Count actual consumed rows, unique examples, puzzles, and provenance exposure."""
        self.position(updates)
        indices = np.array(self.batches[:updates], dtype=np.int64).ravel().tolist()

        def summarize(rows: Iterable[int]) -> dict:
            entries = list(rows)
            unique = set(entries)
            return {
                "presentations": len(entries),
                "unique_states": len(unique),
                "unique_puzzles": len({inventory.puzzles[i] for i in unique}),
                "repeated_presentations": len(entries) - len(unique),
                "intervention_presentations": sum(i in inventory.interventions for i in entries),
                "unique_interventions": len(unique & inventory.interventions),
                "stratified_presentations": sum(i in inventory.stratified for i in entries),
                "policy_presentations": sum(i in inventory.policy for i in entries),
                "shared_presentations": sum(
                    i in inventory.stratified and i in inventory.policy for i in entries
                ),
            }

        return summarize(indices) | {
            "updates": updates,
            "by_size": {
                str(size): summarize(
                    i
                    for step, observed in enumerate(self.schedule[:updates])
                    if observed == size
                    for i in self.batches[step]
                )
                | {"updates": self.schedule[:updates].count(size)}
                for size in sorted(self.bucket_lengths)
            },
        }
