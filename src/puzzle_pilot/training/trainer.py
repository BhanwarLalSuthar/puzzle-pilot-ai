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
from .losses import masked_set_nll, masked_soft_target_cross_entropy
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
        return self._evaluate(model, device, per_puzzle=False)[0]

    @torch.inference_mode()
    def evaluate_with_puzzles(
        self, model: nn.Module, device: str, *, research: bool = False
    ) -> tuple[dict, dict]:
        """Return the same sample-weighted metrics and per-puzzle action accuracy."""
        return self._evaluate(model, device, per_puzzle=True, research=research)

    def _evaluate(
        self, model: nn.Module, device: str, *, per_puzzle: bool, research: bool = False
    ) -> tuple[dict, dict]:
        model.eval()
        totals = None
        puzzle_totals = []
        puzzle_ids = []
        research_totals = None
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
            local_ids = tuple(dict.fromkeys(batch["puzzle_index"].tolist())) if per_puzzle else ()
            local = {f"puzzle_{index}": batch["puzzle_index"] == index for index in local_ids}
            if research:
                legal, correct = batch["legal_action_mask"], batch["correct_action_mask"]
                slices = slices | {"multiple_correct": correct.sum(1) > 1}
            names, sums = _metric_sums(logits, batch, rows, slices | local)
            if per_puzzle:
                # The sample count and top-1 numerator are sufficient for paired accuracy.
                puzzle_totals.append(sums[-len(local_ids) :, [0, 5]])
                puzzle_ids.extend(local_ids)
                sums = sums[: -len(local_ids)]
                names = names[: -len(local_ids)]
            if research:
                masks = {
                    "all": torch.ones_like(correct[:, 0]),
                    "mixed_choice": (legal & ~correct).any(1),
                    **slices,
                    "empty": batch["placed_queen_count"] == 0,
                }
                groups = torch.stack([masks[k].to(logits.device) for k in names])
                conditional = logits.masked_fill(~correct, -torch.inf).softmax(1)
                values = torch.stack(
                    (
                        masked_set_nll(logits, legal, correct, "none", validate=False),
                        conditional.max(1).values,
                        -torch.special.xlogy(conditional, conditional).sum(1),
                    ),
                    dim=1,
                )
                aggregate = (
                    values[None].masked_fill(~groups[:, :, None], 0).sum(1, dtype=torch.float64)
                )
                research_totals = (
                    aggregate if research_totals is None else research_totals + aggregate
                )
            if totals is None:
                totals = sums
                finite = torch.isfinite(logits).all()
            else:
                totals = totals + sums
                finite = finite & torch.isfinite(logits).all()
        totals = totals.masked_fill(~finite, torch.nan)
        if not bool(torch.isfinite(totals).all()):
            raise FloatingPointError("Nonfinite validation predictions or metrics")
        by_puzzle = defaultdict(lambda: [0, 0])
        if per_puzzle:
            for index, (count, hits) in zip(
                puzzle_ids, torch.cat(puzzle_totals).tolist(), strict=True
            ):
                by_puzzle[index][0] += int(count)
                by_puzzle[index][1] += int(hits)
        metrics = _serialize((names, totals))
        if research:
            if not bool(torch.isfinite(research_totals).all()):
                raise FloatingPointError("Nonfinite set-based validation metrics")
            for name, values in zip(names, research_totals.tolist(), strict=True):
                count = metrics[name]["samples"]
                for key, total in zip(
                    ("set_nll", "correct_conditional_peak", "correct_conditional_entropy"),
                    values,
                    strict=True,
                ):
                    metrics[name][key] = total / count if count else None
        return metrics, dict(by_puzzle)

    @torch.inference_mode()
    def rollout(self, model: nn.Module, device: str) -> dict:
        """Advance independent empty boards in same-size batches using engine rules."""
        episodes_by_size = defaultdict(list)
        for index, trace in self.rollout_paths(model, device).items():
            episodes_by_size[self.puzzles[index].size].append(
                Episode(GameStatus(trace["status"]), len(trace["actions"]), trace["invalid"], 0.0)
            )

        def summarize(episodes: list[Episode]) -> dict:
            result = episode_summary(episodes, len(episodes))
            del result["mean_seconds"]
            return result | {"solved": sum(ep.status is GameStatus.SOLVED for ep in episodes)}

        return {
            "overall": summarize([ep for group in episodes_by_size.values() for ep in group]),
            "by_size": {
                str(size): summarize(group) for size, group in sorted(episodes_by_size.items())
            },
        }

    @torch.inference_mode()
    def rollout_paths(
        self,
        model: nn.Module,
        device: str,
        *,
        batch_size: int | None = None,
        record_logits: bool = False,
    ) -> dict:
        """Save actual autonomous placements, with no reference solutions in the policy."""
        model.eval()
        by_size = defaultdict(list)
        paths = {}
        for index, puzzle in self.puzzles.items():
            by_size[puzzle.size].append((index, PuzzleBoard(puzzle.regions)))
            paths[index] = {"actions": []}
            if record_logits:
                paths[index]["decision_logits"] = []
        for size, group in sorted(by_size.items()):
            step = batch_size or len(group)
            for offset in range(0, len(group), step):
                active = group[offset : offset + step]
                while active:
                    legal = np.stack([board.get_action_mask() for _, board in active])
                    features = np.stack([encode_state(board) for _, board in active])
                    logits = model(torch.from_numpy(features).to(device))
                    if not bool(torch.isfinite(logits).all()):
                        raise FloatingPointError("Nonfinite rollout logits")
                    actions = greedy_action(logits, torch.from_numpy(legal).to(device)).tolist()
                    raw = logits.tolist() if record_logits else None
                    live = []
                    for row, ((index, board), mask, action) in enumerate(
                        zip(active, legal, actions, strict=True)
                    ):
                        trace = paths[index]
                        if record_logits:
                            trace["decision_logits"].append(
                                [(i, raw[row][i]) for i in np.flatnonzero(mask).tolist()]
                            )
                        invalid = not (0 <= action < len(mask) and mask[action])
                        if not invalid:
                            board.place_queen(*decode_action(action, size))
                            trace["actions"].append(action)
                        status = board.status
                        if not invalid and status is GameStatus.IN_PROGRESS:
                            live.append((index, board))
                        else:
                            trace.update(status=status.value, invalid=bool(invalid))
                    active = live
        return paths
