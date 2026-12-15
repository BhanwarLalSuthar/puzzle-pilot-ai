"""Size-grouped loader factory and selective device transfer."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from puzzle_pilot.environment.rules import is_integer

from .batch_sampler import SizeGroupedBatchSampler
from .dataset_config import SPLITS
from .splitting import derive_seed
from .torch_dataset import PuzzleDataset, Verification, verify_loading_source

DEVICE_FIELDS = ("features", "legal_action_mask", "correct_action_mask", "target_distribution")


@dataclass(frozen=True, slots=True)
class LoaderConfig:
    """Worker, batching, and host memory settings for the pilot."""

    batch_size: int = 32
    num_workers: int = 0
    drop_last: bool = False
    seed: int = 42
    pin_memory: bool = False
    persistent_workers: bool = False
    prefetch_factor: int | None = None
    board_sizes: tuple[int, ...] | None = None
    worker_timeout: float = 0.0

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("batch_size", self.batch_size, 1),
            ("num_workers", self.num_workers, 0),
            ("seed", self.seed, 0),
        ):
            if not is_integer(value) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.prefetch_factor is not None and (
            not is_integer(self.prefetch_factor) or self.prefetch_factor < 1
        ):
            raise ValueError("prefetch_factor must be a positive integer")
        if not 0 <= self.worker_timeout < float("inf"):
            raise ValueError("worker_timeout must be finite and non-negative")
        if self.num_workers == 0 and (
            self.persistent_workers or self.prefetch_factor is not None or self.worker_timeout
        ):
            raise ValueError("Persistence, prefetch and worker timeout require num_workers > 0")


def make_loader(
    root: str | PathLike[str],
    split: str,
    config: LoaderConfig = LoaderConfig(),
    *,
    verification: Verification = "structural",
    board_sizes: Collection[int] | None = None,
) -> DataLoader:
    """Build a split-specific loader. Call batch_sampler.set_epoch for each train epoch."""
    if board_sizes is None:
        board_sizes = config.board_sizes
    dataset = PuzzleDataset(root, split, board_sizes=board_sizes, verification=verification)
    seed = derive_seed(config.seed, "loader-split", split)
    sampler = SizeGroupedBatchSampler(
        dataset.size_buckets,
        config.batch_size,
        shuffle=split == "train",
        drop_last=config.drop_last,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        persistent_workers=config.persistent_workers,
        prefetch_factor=config.prefetch_factor,
        timeout=config.worker_timeout,
        generator=torch.Generator(device="cpu").manual_seed(seed % (1 << 64)),
    )


def make_loaders(
    root: str | PathLike[str],
    config: LoaderConfig = LoaderConfig(),
    *,
    verification: Verification = "structural",
) -> dict[str, DataLoader]:
    """Verify once and return independent train, validation and test loaders."""
    verify_loading_source(Path(root), verification)
    return {split: make_loader(root, split, config, verification="none") for split in SPLITS}


def transfer_batch(
    batch: Mapping[str, Any], device: str | torch.device, *, non_blocking: bool = False
) -> dict[str, Any]:
    """Move model and supervision tensors while leaving metadata in place."""
    return dict(batch) | {
        name: batch[name].to(device, non_blocking=non_blocking) for name in DEVICE_FIELDS
    }
