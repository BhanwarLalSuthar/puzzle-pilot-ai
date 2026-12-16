"""Validation measurements for the randomly initialized greedy neural policy."""

from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.loaders import LoaderConfig, make_loader
from puzzle_pilot.environment import GameStatus, PuzzleBoard
from puzzle_pilot.models import NO_LEGAL_ACTION, PolicyConfig, PuzzlePolicyNetwork, greedy_action

from .baselines import Episode, Observation, forced_actions, rollout_board, singleton_cells
from .metrics import episode_summary, puzzle_info


def _score(hits: list[bool]) -> dict:
    return {"samples": len(hits), "accuracy": mean(hits) if hits else None}


def _bootstrap_interval(
    values: dict[int, list[float]], size_by_puzzle: dict[int, int]
) -> list[float]:
    """Resample puzzles within size, retaining all states and seeds of each puzzle."""
    groups = defaultdict(list)
    for puzzle, scores in values.items():
        groups[size_by_puzzle[puzzle]].append(scores)
    rng = np.random.default_rng(42)
    hits = np.zeros(2000)
    counts = np.zeros(2000)
    for group in groups.values():
        sums = np.array([sum(scores) for scores in group])
        lengths = np.array([len(scores) for scores in group])
        draws = rng.integers(len(group), size=(2000, len(group)))
        hits += sums[draws].sum(axis=1)
        counts += lengths[draws].sum(axis=1)
    return np.percentile(hits / counts, [2.5, 97.5]).tolist()


@torch.inference_mode()
def evaluate_untrained(
    root: Path,
    config: PolicyConfig,
    seeds: tuple[int, ...],
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Score fresh models on validation only, separating seed and puzzle variation."""
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Provide at least one distinct initialization seed")
    puzzles = puzzle_info(root, "validation")
    loader = make_loader(root, "validation", LoaderConfig())
    if not puzzles or not len(loader.dataset):
        raise ValueError("Validation requires puzzles and labeled states")
    per_seed = {}
    puzzle_action_hits = defaultdict(list)
    puzzle_solved = defaultdict(list)
    for seed in seeds:
        model = PuzzlePolicyNetwork(replace(config, seed=seed)).to(device).eval()
        groups: dict[tuple[str, int], list[bool]] = defaultdict(list)
        invalid = 0
        for batch in loader:
            legal = batch["legal_action_mask"]
            actions = greedy_action(model(batch["features"].to(device)), legal.to(device)).cpu()
            correct = batch["correct_action_mask"]
            for index, depth, allowed, target, action in zip(
                batch["puzzle_index"].tolist(),
                batch["placed_queen_count"].tolist(),
                legal.numpy(),
                correct.numpy(),
                actions.tolist(),
                strict=True,
            ):
                puzzle = puzzles[index]
                observation = Observation(puzzle.regions, allowed)
                valid = 0 <= action < allowed.size and bool(allowed[action])
                invalid += not valid
                hit = valid and bool(target[action])
                puzzle_action_hits[index].append(hit)
                groups["overall", 0].append(hit)
                groups["size", puzzle.size].append(hit)
                if int(target.sum()) < int(allowed.sum()):
                    groups["nontrivial", 0].append(hit)
                if depth == 0:
                    groups["empty", 0].append(hit)
                if not np.any(allowed & singleton_cells(puzzle.regions)):
                    groups["no_singleton", 0].append(hit)
                if not forced_actions(observation).size:
                    groups["no_forced", 0].append(hit)

        def select(board: PuzzleBoard, policy: PuzzlePolicyNetwork = model) -> int | None:
            features = torch.from_numpy(encode_state(board)).unsqueeze(0).to(device)
            legal_mask = torch.from_numpy(board.get_action_mask()).unsqueeze(0).to(device)
            action = int(greedy_action(policy(features), legal_mask).item())
            return None if action == NO_LEGAL_ACTION else action

        episodes: dict[int, list[Episode]] = defaultdict(list)
        for index, puzzle in puzzles.items():
            episode = rollout_board(PuzzleBoard(puzzle.regions), select)
            episodes[puzzle.size].append(episode)
            puzzle_solved[index].append(episode.status is GameStatus.SOLVED)

        actions_by_group = {
            name: _score(groups[name, 0])
            for name in ("overall", "nontrivial", "empty", "no_singleton", "no_forced")
        }
        per_seed[seed] = {
            "actions": actions_by_group,
            "action_invalid_rate": invalid / len(loader.dataset),
            "actions_by_size": {size: _score(groups["size", size]) for size in sorted(episodes)},
            "rollout": episode_summary(
                [ep for group in episodes.values() for ep in group], len(puzzles)
            ),
            "rollouts_by_size": {
                size: episode_summary(group, len(group)) for size, group in sorted(episodes.items())
            },
        }
    seed_summary = {}
    for name in next(iter(per_seed.values()))["actions"]:
        values = [
            run["actions"][name]["accuracy"]
            for run in per_seed.values()
            if run["actions"][name]["samples"]
        ]
        seed_summary[name] = {
            "mean": mean(values) if values else None,
            "sd": stdev(values) if len(values) > 1 else None,
        }
    solve_rates = [run["rollout"]["solve_rate"] for run in per_seed.values()]
    seed_summary["solve"] = {
        "mean": mean(solve_rates),
        "sd": stdev(solve_rates) if len(solve_rates) > 1 else None,
    }
    sizes = {index: puzzle.size for index, puzzle in puzzles.items()}
    return {
        "samples": len(loader.dataset),
        "puzzles": len(puzzles),
        "per_seed": per_seed,
        "seed_summary": seed_summary,
        "puzzle_bootstrap_95": {
            "overall": _bootstrap_interval(puzzle_action_hits, sizes),
            "solve": _bootstrap_interval(puzzle_solved, sizes),
        },
    }
