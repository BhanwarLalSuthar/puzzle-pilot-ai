"""Label-aware scoring and validation-only rollout evaluation."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import load_shard, read_json, read_puzzles, shard_path
from puzzle_pilot.environment import GameStatus, PuzzleBoard

from .baselines import Baseline, Episode, Observation, action_support, choose_action, rollout

EXPLORATORY_SPLITS = ("train", "validation")


@dataclass(frozen=True, slots=True)
class PuzzleInfo:
    """Public geometry and descriptive metadata used for reporting."""

    fingerprint: str
    size: int
    regions: NDArray[np.intp]
    region_sizes: tuple[int, ...]
    singleton_count: int
    nodes: int
    backtracks: int


@dataclass(frozen=True, slots=True)
class LabeledState:
    """An observation and its separate supervised label."""

    puzzle: PuzzleInfo
    observation: Observation
    correct_mask: NDArray[np.bool_]
    depth: int


def puzzle_info(root: Path, split: str) -> dict[int, PuzzleInfo]:
    """Read descriptive metadata for one exploratory split, excluding audit answers."""
    if split not in EXPLORATORY_SPLITS:
        raise ValueError("Exploratory analysis only supports train and validation")
    return {
        row["puzzle_index"]: PuzzleInfo(
            row["fingerprint"],
            row["board_size"],
            np.asarray(row["regions"], dtype=np.intp),
            tuple(row["region_sizes"]),
            row["singleton_regions"],
            row["solver_statistics"]["nodes_visited"],
            row["solver_statistics"]["backtracks"],
        )
        for row in read_puzzles(root / "puzzles.jsonl")
        if row["split"] == split
    }


def labeled_states(
    root: Path, split: str, puzzles: dict[int, PuzzleInfo]
) -> Iterator[LabeledState]:
    """Stream label-bearing rows from train or validation, one shard at a time."""
    if split not in EXPLORATORY_SPLITS:
        raise ValueError("Action evaluation only supports train and validation")
    distribution = read_json(root / "manifest.json")["counts_by_size_and_split"]
    for size in sorted(map(int, distribution)):
        rows = distribution[str(size)][split]["samples"]
        arrays = load_shard(root / shard_path(split, size), size, rows)
        for index, legal, correct, depth in zip(
            arrays["puzzle_indices"],
            arrays["legal_action_masks"],
            arrays["correct_action_masks"],
            arrays["placed_queen_counts"],
            strict=True,
        ):
            puzzle = puzzles[int(index)]
            yield LabeledState(puzzle, Observation(puzzle.regions, legal), correct, int(depth))


def expected_correctness(support: NDArray[np.intp], correct: NDArray[np.bool_]) -> float:
    """Score uniform support against the remaining solution actions."""
    if not support.size:
        raise ValueError("Expected correctness requires a nonempty action support")
    return float(np.count_nonzero(correct[support])) / support.size


def is_nontrivial(legal_count: int, correct_count: int) -> bool:
    """A nontrivial decision offers both correct and incorrect legal actions."""
    return 0 < correct_count < legal_count


def _score(values: list[float]) -> dict:
    return {"samples": len(values), "accuracy": mean(values) if values else None}


def evaluate_actions(root: Path, split: str) -> dict:
    """Compute exact conditional accuracy for all policies on one allowed split."""
    groups = {policy: defaultdict(list) for policy in Baseline}
    for state in labeled_states(root, split, puzzle_info(root, split)):
        legal = int(np.count_nonzero(state.observation.legal_action_mask))
        correct = int(np.count_nonzero(state.correct_mask))
        keys = [
            ("overall", 0),
            ("size", state.puzzle.size),
            ("depth", state.depth),
            ("singletons", state.puzzle.singleton_count),
        ]
        if state.depth == 0:
            keys.append(("empty", 0))
        if is_nontrivial(legal, correct):
            keys.append(("nontrivial", 0))
        for policy, group in groups.items():
            support = action_support(policy, state.observation)
            accuracy = expected_correctness(support, state.correct_mask)
            for key in keys:
                group[key].append(accuracy)
    report = {}
    for policy, group in groups.items():
        by_size = {key: _score(group["size", key]) for dim, key in sorted(group) if dim == "size"}
        report[policy.value] = {
            "overall": _score(group["overall", 0]),
            "empty": _score(group["empty", 0]),
            "nontrivial": _score(group["nontrivial", 0]),
            "by_size": by_size,
            "by_depth": {
                k: _score(group["depth", k]) for dim, k in sorted(group) if dim == "depth"
            },
            "by_singletons": {
                k: _score(group["singletons", k]) for dim, k in sorted(group) if dim == "singletons"
            },
            "macro_size_accuracy": mean(v["accuracy"] for v in by_size.values())
            if by_size
            else None,
        }
    return report


def episode_summary(episodes: list[Episode], puzzles: int) -> dict:
    """Summarize outcomes from the common placement-only rollout engine."""
    return {
        "distinct_puzzles": puzzles,
        "episodes": len(episodes),
        "solve_rate": mean(ep.status is GameStatus.SOLVED for ep in episodes),
        "dead_end_rate": mean(ep.status is GameStatus.DEAD_END for ep in episodes),
        "invalid_action_rate": mean(ep.invalid_action for ep in episodes),
        "mean_moves": mean(ep.moves for ep in episodes),
        "mean_seconds": mean(ep.seconds for ep in episodes),
    }


def evaluate_rollouts(root: Path, *, trials: int = 50, seed: int = 42) -> dict:
    """Use validation only, with independently seeded puzzle/trial episodes."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    puzzles = list(puzzle_info(root, "validation").values())
    if not puzzles:
        raise ValueError("Rollout evaluation needs validation puzzles")
    boards = [PuzzleBoard(puzzle.regions) for puzzle in puzzles]
    report = {}
    for policy in Baseline:
        by_size: dict[int, list[Episode]] = defaultdict(list)
        for puzzle, board in zip(puzzles, boards, strict=True):
            for trial in range(1 if policy is Baseline.FIRST else trials):
                rng = Random(derive_seed(seed, "baseline-rollout", puzzle.fingerprint, trial))
                episode = rollout(board, partial(choose_action, policy, rng=rng))
                by_size[puzzle.size].append(episode)
        report[policy.value] = {
            "overall": episode_summary(
                [ep for events in by_size.values() for ep in events], len(puzzles)
            ),
            "by_size": {
                size: episode_summary(events, sum(p.size == size for p in puzzles))
                for size, events in sorted(by_size.items())
            },
        }
    return report
