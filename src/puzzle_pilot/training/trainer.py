"""Epoch-level training, fixed validation batches, and greedy board rollouts."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.loaders import LoaderConfig, make_loader, transfer_batch
from puzzle_pilot.data.storage import read_json, shard_path
from puzzle_pilot.environment import GameStatus, PuzzleBoard, decode_action
from puzzle_pilot.evaluation.baselines import Episode
from puzzle_pilot.evaluation.metrics import PuzzleInfo, episode_summary, puzzle_info
from puzzle_pilot.models import greedy_action

from .config import SupervisedConfig
from .experiment_config import ExperimentConfig
from .losses import masked_soft_target_cross_entropy
from .metrics import decision_slices, summarize_metric_sums
from .steps import _metric_sums, train_step


def experiment_loader(config: ExperimentConfig, split: str) -> DataLoader:
    """Check provenance and authorized shard hashes without opening test shards."""
    if split not in ("train", "validation"):
        raise ValueError("Supervised experiments use train and validation only")
    root = Path(config.dataset)
    manifest = read_json(root / "manifest.json")
    if manifest["semantic_fingerprint"] != config.dataset_fingerprint:
        raise ValueError("Experiment dataset fingerprint does not match")
    checksums = read_json(root / "checksums.json")
    files = ["manifest.json", "puzzles.jsonl"]
    files.extend(shard_path(split, int(s)) for s in manifest["counts_by_size_and_split"])
    for relative in files:
        if sha256_file(root / relative) != checksums[relative]:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    training = config.training
    return make_loader(
        root,
        split,
        LoaderConfig(
            batch_size=training.batch_size,
            seed=training.seed,
            num_workers=training.num_workers,
            pin_memory=training.pin_memory,
            drop_last=config.drop_last,
        ),
        verification="none",
    )


def _coverage(ids: list[str], samples: int, batches: int, loader: DataLoader) -> None:
    if samples != len(loader.dataset) or batches != len(loader) or len(set(ids)) != samples:
        raise ValueError("Epoch requires complete, duplicate-free sample coverage")


def _serialize(named_sums: tuple[tuple[str, ...], Tensor]) -> dict:
    return {name: asdict(group) for name, group in summarize_metric_sums(*named_sums).items()}


def train_one_epoch(
    model: nn.Module,
    optimizer: Optimizer,
    loader: DataLoader,
    device: str,
    config: SupervisedConfig,
    *,
    epoch: int,
    global_step: int,
) -> dict[str, Any]:
    """Use every sample once and aggregate online pre-update predictions."""
    start = perf_counter()
    model.train()
    loader.batch_sampler.set_epoch(epoch)
    totals = None
    norms = []
    ids = []
    batches = 0
    for batch in loader:
        ids.extend(batch["state_id"])
        step = train_step(model, optimizer, batch, device, config, strict=False, defer_metrics=True)
        names, sums = step.metric_sums
        totals = sums if totals is None else totals + sums
        norms.append(step.gradient_norm_before)
        batches += 1
    if totals is None:
        raise ValueError("Expected a nonempty training epoch")
    values = torch.stack(norms)
    stats = torch.stack(
        (
            values.mean(),
            values.min(),
            values.max(),
            (values > config.max_gradient_norm).float().mean(),
        )
    ).tolist()
    metrics = _serialize((names, totals))
    _coverage(ids, metrics["all"]["samples"], batches, loader)
    seconds = perf_counter() - start
    return {
        "prediction_timing": "online_pre_update",
        "metrics": metrics,
        "batches": batches,
        "global_step": global_step + batches,
        "gradient_norm_mean": stats[0],
        "gradient_norm_min": stats[1],
        "gradient_norm_max": stats[2],
        "clipping_frequency": stats[3],
        "seconds": seconds,
        "samples_per_second": len(ids) / seconds,
    }


class Validation:
    """Cache the fixed CPU validation observations, labels, and reporting masks."""

    def __init__(self, loader: DataLoader, puzzles: Mapping[int, PuzzleInfo]) -> None:
        self.puzzles = dict(puzzles)
        if not self.puzzles or len({p.fingerprint for p in puzzles.values()}) != len(puzzles):
            raise ValueError("Expected distinct validation puzzles")
        sizes = sorted({p.size for p in puzzles.values()})
        regions = {index: puzzle.regions for index, puzzle in puzzles.items()}
        self.batches = []
        ids = []
        observed = set()
        samples = 0
        for batch in loader:
            ids.extend(batch["state_id"])
            observed.update(batch["puzzle_index"].tolist())
            samples += len(batch["features"])
            slices = decision_slices(batch, regions)
            slices.update({f"size_{size}": batch["board_size"] == size for size in sizes})
            slices.update(
                {
                    f"depth_{depth}": batch["placed_queen_count"] == depth
                    for depth in range(max(sizes))
                }
            )
            self.batches.append((batch, slices))
        _coverage(ids, samples, len(self.batches), loader)
        if observed != set(puzzles):
            raise ValueError("Validation states and rollout puzzle IDs disagree")

    @classmethod
    def from_config(cls, config: ExperimentConfig) -> Validation:
        """Build validation state and puzzle views from authorized files."""
        return cls(
            experiment_loader(config, "validation"), puzzle_info(Path(config.dataset), "validation")
        )

    @torch.inference_mode()
    def evaluate(self, model: nn.Module, device: str) -> dict[str, dict]:
        """Score every fixed state with sample-weighted sums and an epoch metric transfer."""
        model.eval()
        totals = None
        for batch, slices in self.batches:
            batch = transfer_batch(batch, device)
            logits = model(batch["features"])
            rows = masked_soft_target_cross_entropy(
                logits,
                batch["legal_action_mask"],
                batch["target_distribution"],
                "none",
                validate=False,
            )
            names, sums = _metric_sums(logits, batch, rows, slices)
            if totals is None:
                totals = sums
                finite = torch.isfinite(logits).all()
            else:
                totals = totals + sums
                finite = finite & torch.isfinite(logits).all()
        totals = totals.masked_fill(~finite, torch.nan)
        if not bool(torch.isfinite(totals).all()):
            raise FloatingPointError("Nonfinite validation predictions or metrics")
        return _serialize((names, totals))

    @torch.inference_mode()
    def rollout(self, model: nn.Module, device: str) -> dict:
        """Advance independent empty boards in same-size batches using engine rules."""
        model.eval()
        by_size = defaultdict(list)
        for puzzle in self.puzzles.values():
            by_size[puzzle.size].append(PuzzleBoard(puzzle.regions))
        episodes_by_size = {}
        for size, active in sorted(by_size.items()):
            start = perf_counter()
            episodes = []
            while active:
                legal = np.stack([board.get_action_mask() for board in active])
                features = np.stack([encode_state(board) for board in active])
                logits = model(torch.from_numpy(features).to(device))
                actions = greedy_action(logits, torch.from_numpy(legal).to(device)).tolist()
                live = []
                for board, mask, action in zip(active, legal, actions, strict=True):
                    invalid = not (0 <= action < len(mask) and mask[action])
                    if not invalid:
                        board.place_queen(*decode_action(action, size))
                    if not invalid and board.status is GameStatus.IN_PROGRESS:
                        live.append(board)
                    else:
                        episodes.append(
                            Episode(
                                board.status,
                                int(board.queen_count),
                                bool(invalid),
                                perf_counter() - start,
                            )
                        )
                active = live
            episodes_by_size[size] = episodes

        def summarize(episodes: list[Episode]) -> dict:
            result = episode_summary(episodes, len(episodes))
            del result["mean_seconds"]
            return result | {"solved": sum(ep.status is GameStatus.SOLVED for ep in episodes)}

        return {
            "overall": summarize([ep for group in episodes_by_size.values() for ep in group]),
            "by_size": {str(size): summarize(group) for size, group in episodes_by_size.items()},
        }
