"""CPU tensors backed by a bounded, process-local cache of verified NPZ shards."""

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Collection
from os import PathLike
from pathlib import Path
from typing import Literal, TypedDict

import torch
from torch import Tensor
from torch.utils.data import Dataset

from puzzle_pilot.environment.rules import is_integer

from .dataset_config import SPLITS
from .integrity import verify_dataset
from .storage import (
    PHASE6_STORAGE_SCHEMA_VERSION,
    STORAGE_SCHEMA_VERSION,
    Arrays,
    load_shard,
    read_json,
    shard_path,
)

type Verification = Literal["none", "structural", "deep"]


class PuzzleItem(TypedDict):
    """One CPU sample. Only features are the model observation."""

    features: Tensor
    legal_action_mask: Tensor
    correct_action_mask: Tensor
    target_distribution: Tensor
    board_size: int
    placed_queen_count: int
    puzzle_index: int
    state_id: str
    expert_action_id: int


def verify_loading_source(root: Path, verification: Verification) -> None:
    """Verify once in the caller before constructing loaders or starting workers."""
    if verification not in ("none", "structural", "deep"):
        raise ValueError("verification must be none, structural, or deep")
    if verification != "none":
        verify_dataset(root, deep=verification == "deep")


class PuzzleDataset(Dataset[PuzzleItem]):
    """Index one split by shard offsets, decompressing each cached shard only once.

    Returned tensors own independent row copies. The expert action is -1 when
    missing. Each spawned worker starts with an empty cache.
    """

    def __init__(
        self,
        root: str | PathLike[str],
        split: str,
        *,
        board_sizes: Collection[int] | None = None,
        verification: Verification = "structural",
        cache_shards: int = 5,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}. Expected one of {SPLITS}")
        if not is_integer(cache_shards) or cache_shards < 1:
            raise ValueError("cache_shards must be a positive integer")
        self.root = Path(root).resolve()
        self.split = split
        verify_loading_source(self.root, verification)
        manifest = read_json(self.root / "manifest.json")
        if manifest.get("status") != "complete" or manifest.get("storage_schema_version") not in (
            STORAGE_SCHEMA_VERSION,
            PHASE6_STORAGE_SCHEMA_VERSION,
        ):
            raise ValueError("Expected a complete dataset with the supported storage schema")
        self.dataset_version = manifest["dataset_version"]
        self.semantic_fingerprint = manifest["semantic_fingerprint"]
        distribution = manifest["counts_by_size_and_split"]
        available = {int(size) for size in distribution}
        if board_sizes is not None and (
            not board_sizes
            or any(not is_integer(size) for size in board_sizes)
            or not set(board_sizes) <= available
        ):
            raise ValueError(f"board_sizes must be selected from {sorted(available)}")
        sizes = sorted(available if board_sizes is None else set(map(int, board_sizes)))
        self._ranges: dict[int, range] = {}
        stop = 0
        for size in sizes:
            count = distribution[str(size)][split]["samples"]
            self._ranges[size] = range(stop, stop + count)
            stop += count
        self._sizes = tuple(self._ranges)
        self._stops = tuple(indices.stop for indices in self._ranges.values())
        self._length = stop
        self._cache_shards = int(cache_shards)
        self._cache: OrderedDict[int, Arrays] = OrderedDict()

    @property
    def size_buckets(self) -> dict[int, range]:
        """Return immutable index ranges for each selected size."""
        return self._ranges.copy()

    def __len__(self) -> int:
        return self._length

    def __getstate__(self) -> dict[str, object]:
        """Leave cached NumPy arrays in the parent when Windows spawns a worker."""
        return vars(self) | {"_cache": OrderedDict()}

    def _arrays(self, size: int) -> Arrays:
        if size in self._cache:
            self._cache.move_to_end(size)
        else:
            self._cache[size] = load_shard(
                self.root / shard_path(self.split, size), size, len(self._ranges[size])
            )
            if len(self._cache) > self._cache_shards:
                self._cache.popitem(last=False)
        return self._cache[size]

    def __getitem__(self, index: int) -> PuzzleItem:
        if not is_integer(index):
            raise TypeError("PuzzleDataset indices must be integers")
        row = int(index)
        if row < 0:
            row += len(self)
        if not 0 <= row < len(self):
            raise IndexError(f"Index {index} outside {self.split} split with {len(self)} samples")
        size = self._sizes[bisect_right(self._stops, row)]
        row -= self._ranges[size].start
        arrays = self._arrays(size)
        return {
            "features": torch.from_numpy(arrays["features"][row].copy()),
            "legal_action_mask": torch.from_numpy(arrays["legal_action_masks"][row].copy()),
            "correct_action_mask": torch.from_numpy(arrays["correct_action_masks"][row].copy()),
            "target_distribution": torch.from_numpy(arrays["target_distributions"][row].copy()),
            "board_size": size,
            "placed_queen_count": int(arrays["placed_queen_counts"][row]),
            "puzzle_index": int(arrays["puzzle_indices"][row]),
            "state_id": bytes(arrays["state_ids"][row]).decode("ascii"),
            "expert_action_id": int(arrays["expert_action_ids"][row]),
        }
