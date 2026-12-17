"""Record frozen predictions and score fixed states using separate inputs and labels."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
import torch
from torch import nn

from puzzle_pilot.data.loaders import LoaderConfig, make_loader
from puzzle_pilot.data.phase6_quality import challenge_flags
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_puzzles
from puzzle_pilot.environment import GameStatus, PuzzleBoard
from puzzle_pilot.models import greedy_action
from puzzle_pilot.training.losses import masked_set_nll
from puzzle_pilot.training.metrics import decision_slices, merge_metrics, policy_metrics

from .baselines import Baseline, Observation, action_support, choose_action, rollout
from .metrics import episode_summary, expected_correctness
from .replay import record_episode, warmup

PRIMARY = "trained"
INITIAL = "initial"


@dataclass(frozen=True, slots=True)
class PublicPuzzle:
    """Only information available for policy execution."""

    fingerprint: str
    regions: list[list[int]]

    @property
    def size(self) -> int:
        return len(self.regions)


def held_out_loader(root: Path, split: str):
    """Use the existing loader for one evaluation split after protocol/integrity checks."""
    if split not in ("validation", "test"):
        raise ValueError("Expected an evaluation split")
    return make_loader(root, split, LoaderConfig(batch_size=32), verification="none")


def public_puzzles(root: Path, split: str) -> dict[int, PublicPuzzle]:
    """Project the puzzle inventory onto geometry before giving it to a policy."""
    puzzles = {
        p["puzzle_index"]: PublicPuzzle(p["fingerprint"], p["regions"])
        for p in read_puzzles(root / "puzzles.jsonl")
        if p["split"] == split
    }
    if not puzzles or len({p.fingerprint for p in puzzles.values()}) != len(puzzles):
        raise ValueError("Evaluation requires distinct puzzle fingerprints")
    return puzzles


@torch.inference_mode()
def record_states(models: Mapping[str, nn.Module], loader, device: str) -> dict:
    """Evaluate feature tensors and save finite logits keyed by unique state ID."""
    predictions = {name: {} for name in models}
    for model in models.values():
        model.eval()
    count = 0
    for batch in loader:
        feature_tensor = batch["features"].to(device)
        state_ids = batch["state_id"]
        count += len(state_ids)
        for name, model in models.items():
            logits = model(feature_tensor)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("Nonfinite offline predictions")
            predictions[name].update(zip(state_ids, logits.tolist(), strict=True))
    if count != len(loader.dataset) or any(len(rows) != count for rows in predictions.values()):
        raise ValueError("Expected complete duplicate-free evaluation state coverage")
    return predictions


def record_rollouts(
    models: Mapping[str, nn.Module],
    puzzles: Mapping[int, PublicPuzzle],
    device: str,
    warmups: int,
) -> dict:
    """Warm each spatial size and record exactly one trajectory per model and puzzle."""
    results = {}
    for name, model in models.items():
        warmed = set()
        traces = {}
        for puzzle in puzzles.values():
            if puzzle.size not in warmed:
                warmup(model, PuzzleBoard(puzzle.regions), device, warmups)
                warmed.add(puzzle.size)
            traces[puzzle.fingerprint] = record_episode(model, puzzle.regions, device)
        results[name] = traces
    return results


def baseline_episodes(
    puzzles: Mapping[int, PublicPuzzle],
    *,
    seed: int,
    trials: int,
) -> dict:
    """Play the existing observable baseline policies with independent trial streams."""
    if trials < 1:
        raise ValueError("Expected at least one rollout trial per randomized policy")
    results = {policy.value: {} for policy in Baseline}
    for puzzle in puzzles.values():
        board = PuzzleBoard(puzzle.regions)
        for policy in Baseline:
            n = 1 if policy is Baseline.FIRST else trials
            episodes = [
                rollout(
                    board,
                    partial(
                        choose_action,
                        policy,
                        rng=Random(
                            derive_seed(
                                seed, "held-out-rollout", policy.value, puzzle.fingerprint, trial
                            )
                        ),
                    ),
                )
                for trial in range(n)
            ]
            stats = episode_summary(episodes, 1)
            del stats["mean_seconds"]
            results[policy.value][puzzle.fingerprint] = stats
    return results


def _group_means(values: list[float], masks: dict[str, torch.Tensor]) -> dict:
    groups = {}
    for name, mask in masks.items():
        scores = [v for v, included in zip(values, mask.tolist(), strict=True) if included]
        groups[name] = {"samples": len(scores), "top1_accuracy": mean(scores) if scores else None}
    return groups


def score_states(
    predictions: dict,
    loader,
    puzzles: Mapping[int, PublicPuzzle],
    *,
    baselines: bool = True,
    baseline_policies: tuple[Baseline, ...] = tuple(Baseline),
    challenge_metadata: Mapping[int, dict] | None = None,
    search_threshold: int | None = None,
) -> tuple[dict, list[dict], dict]:
    """Join recorded scores to labels by state ID and aggregate at puzzle and group level."""
    grouped = defaultdict(list)
    seen = set()
    for batch in loader:
        for row, state in enumerate(batch["state_id"]):
            if state in seen:
                raise ValueError("Duplicate evaluation state ID")
            seen.add(state)
            grouped[int(batch["puzzle_index"][row])].append(
                {
                    key: batch[key][row]
                    for key in (
                        "puzzle_index",
                        "features",
                        "legal_action_mask",
                        "correct_action_mask",
                        "target_distribution",
                        "placed_queen_count",
                        "board_size",
                    )
                }
                | {"state_id": state}
            )
    if len(seen) != len(loader.dataset) or set(grouped) != set(puzzles):
        raise ValueError("Evaluation states do not cover all expected puzzles")
    if any(set(scores) != seen for scores in predictions.values()):
        raise ValueError("Recorded logits and label state IDs do not match")

    sizes = sorted({p.size for p in puzzles.values()})
    results = defaultdict(dict)
    score_groups = defaultdict(lambda: defaultdict(list))
    set_groups = defaultdict(lambda: defaultdict(list))
    distribution = []
    for index, records in grouped.items():
        puzzle = puzzles[index]
        batch = {
            key: torch.stack([r[key] for r in records]) for key in records[0] if key != "state_id"
        }
        legal = batch["legal_action_mask"]
        correct = batch["correct_action_mask"]
        depth = batch["placed_queen_count"]
        size = batch["board_size"]
        if not (size == puzzle.size).all() or not ((depth >= 0) & (depth < size)).all():
            raise ValueError("State geometry does not match the puzzle inventory")
        slices = decision_slices(batch, {index: puzzle.regions})
        slices.update({"singleton": ~slices["no_singleton"], "forced": ~slices["no_forced"]})
        slices.update({f"size_{n}": size == n for n in sizes})
        slices.update({f"depth_{n}": depth == n for n in range(max(sizes))})
        slices.update({f"remaining_{n}": size - depth == n for n in range(1, max(sizes) + 1)})
        if challenge_metadata is not None:
            metadata = challenge_metadata[index]
            flags = [
                challenge_flags(
                    size=puzzle.size,
                    depth=int(depth[i]),
                    singleton_count=metadata["singleton_regions"],
                    singleton_available=bool(slices["singleton"][i]),
                    forced_available=bool(slices["forced"][i]),
                    legal_count=int(legal[i].sum()),
                    correct_count=int(correct[i].sum()),
                    nodes=metadata["solver_statistics"]["nodes_visited"],
                    threshold=search_threshold,
                )
                for i in range(len(records))
            ]
            for group in (key for key in flags[0] if key != "mixed_choice"):
                slices[group] = torch.tensor([row[group] for row in flags])
        for name, scores in predictions.items():
            logits = torch.tensor([scores[r["state_id"]] for r in records], dtype=torch.float32)
            groups = policy_metrics(
                logits, legal, correct, batch["target_distribution"], slices=slices
            )
            results[name][puzzle.fingerprint] = {key: asdict(m) for key, m in groups.items()}
            if challenge_metadata is not None:
                set_rows = masked_set_nll(logits, legal, correct, "none")
                masks = slices | {
                    "all": torch.ones(len(records), dtype=torch.bool),
                    "mixed_choice": (legal & ~correct).any(1),
                }
                for key, mask in masks.items():
                    count = groups[key].samples
                    total = set_rows[mask].sum(dtype=torch.float64).item()
                    results[name][puzzle.fingerprint][key]["set_nll"] = (
                        total / count if count else None
                    )
                    set_groups[name][key].append(total)
            for key, metrics in groups.items():
                score_groups[name][key].append(metrics)
            if name == PRIMARY:
                hit = correct.gather(1, greedy_action(logits, legal)[:, None]).flatten()
                for d, forced, good in zip(
                    depth.tolist(), slices["forced"].tolist(), hit.tolist(), strict=True
                ):
                    distribution.append(
                        {"size": puzzle.size, "depth": d, "forced": forced, "correct": good}
                    )
        if baselines:
            masks = slices | {
                "all": torch.ones(len(records), dtype=torch.bool),
                "mixed_choice": correct.any(1) & (legal & ~correct).any(1),
            }
            regions = np.asarray(puzzle.regions, dtype=np.intp)
            observations = [Observation(regions, permitted) for permitted in legal.numpy()]
            for policy in baseline_policies:
                expectation = [
                    expected_correctness(action_support(policy, obs), targets)
                    for obs, targets in zip(observations, correct.numpy(), strict=True)
                ]
                results[policy.value][puzzle.fingerprint] = _group_means(expectation, masks)
    neural = {
        name: {key: asdict(merge_metrics(groups)) for key, groups in group.items()}
        for name, group in score_groups.items()
    }
    for name, groups in set_groups.items():
        for key, totals in groups.items():
            row = neural[name][key]
            row["set_nll"] = sum(totals) / row["samples"] if row["samples"] else None
    return dict(results), distribution, neural


def neural_episode_stats(trace: dict) -> dict:
    """Use the identical episode denominators as the observable baselines."""
    return {
        "distinct_puzzles": 1,
        "episodes": 1,
        "solve_rate": float(trace["status"] == GameStatus.SOLVED.value),
        "dead_end_rate": float(trace["status"] == GameStatus.DEAD_END.value),
        "invalid_action_rate": float(trace["invalid"]),
        "mean_moves": float(trace["moves"]),
    }


def summarize_policy(episodes: dict, actions: dict) -> dict:
    """Weight each distinct puzzle equally in rollout rates and count every action row."""
    if not episodes or episodes.keys() != actions.keys():
        raise ValueError("Action and rollout summaries require the same puzzle IDs")
    result = {
        "distinct_puzzles": len(episodes),
        "episodes": sum(e["episodes"] for e in episodes.values()),
    }
    for name in ("solve_rate", "dead_end_rate", "invalid_action_rate", "mean_moves"):
        result[name] = mean(episode[name] for episode in episodes.values())
    for name in ("all", "mixed_choice", "empty", "no_singleton", "no_forced"):
        groups = [puzzle[name] for puzzle in actions.values() if puzzle[name]["samples"]]
        count = sum(group["samples"] for group in groups)
        result[name] = {
            "samples": count,
            "top1_accuracy": sum(g["samples"] * g["top1_accuracy"] for g in groups) / count
            if count
            else None,
        }
    return result
