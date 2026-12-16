"""Shared data selection and execution settings for Phase 5A scripts."""

import random
from collections import defaultdict, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from puzzle_pilot.data.storage import read_puzzles
from puzzle_pilot.data.torch_dataset import PuzzleDataset
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training import SupervisedConfig


def configure(seed: int) -> str:
    """Use seeded FP32 diagnostics and return the available device."""
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return "cuda" if torch.cuda.is_available() else "cpu"


def new_model(path: Path, config: SupervisedConfig, device: str) -> PuzzlePolicyNetwork:
    """Build a fresh randomly initialized policy on the selected device."""
    return PuzzlePolicyNetwork(replace(PolicyConfig.load(path), seed=config.seed)).to(device)


def region_lookup(root: Path) -> dict[int, list[list[int]]]:
    """Read only train puzzle geometry for descriptive decision slices."""
    return {
        row["puzzle_index"]: row["regions"]
        for row in read_puzzles(root / "puzzles.jsonl")
        if row["split"] == "train"
    }


def fixed_mixed_batch(dataset: PuzzleDataset, count: int, seed: int) -> dict:
    """Cycle through shuffled depths, preferring mixed decisions without replacement."""
    preferred, fallback = defaultdict(list), defaultdict(list)
    for index in range(len(dataset)):
        sample = dataset[index]
        mixed = sample["legal_action_mask"].sum() > sample["correct_action_mask"].sum()
        (preferred if mixed else fallback)[sample["placed_queen_count"]].append(index)
    rng = random.Random(seed)
    indices = []
    for buckets in (preferred, fallback):
        active = deque()
        for depth in sorted(buckets):
            rng.shuffle(buckets[depth])
            active.append(deque(buckets[depth]))
        while active and len(indices) < count:
            depth = active.popleft()
            indices.append(depth.popleft())
            if depth:
                active.append(depth)
    if len(indices) != count:
        raise ValueError(f"Expected {count} distinct samples, found {len(indices)}")
    return default_collate([dataset[index] for index in indices])
