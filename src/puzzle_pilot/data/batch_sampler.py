"""Deterministic batches with one spatial size per batch."""

from collections.abc import Iterable, Iterator, Mapping
from random import Random

from torch.utils.data import Sampler

from puzzle_pilot.environment.rules import is_integer

from .splitting import derive_seed


class SizeGroupedBatchSampler(Sampler[list[int]]):
    """Shuffle within sizes and across completed batches using a local epoch seed."""

    def __init__(
        self,
        buckets: Mapping[int, Iterable[int]],
        batch_size: int = 32,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if not is_integer(batch_size) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not is_integer(seed) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = int(seed)
        self._epoch = 0
        self._buckets = {size: tuple(indices) for size, indices in sorted(buckets.items())}
        indices = [index for bucket in self._buckets.values() for index in bucket]
        if any(not is_integer(index) or index < 0 for index in indices):
            raise ValueError("Bucket indices must be non-negative integers")
        if len(indices) != len(set(indices)):
            raise ValueError("Bucket indices must be distinct")

    def set_epoch(self, epoch: int) -> None:
        """Choose a reproducible shuffle for the next iteration."""
        if not is_integer(epoch) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self._epoch = int(epoch)

    def __len__(self) -> int:
        extra = 0 if self.drop_last else self.batch_size - 1
        return sum((len(indices) + extra) // self.batch_size for indices in self._buckets.values())

    def __iter__(self) -> Iterator[list[int]]:
        rng = Random(derive_seed(self.seed, "loader-epoch", self._epoch))
        batches: list[list[int]] = []
        for bucket in self._buckets.values():
            indices = list(bucket)
            if self.shuffle:
                rng.shuffle(indices)
            for offset in range(0, len(indices), self.batch_size):
                batch = indices[offset : offset + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches
