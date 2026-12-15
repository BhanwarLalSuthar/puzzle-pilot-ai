"""Descriptive, split-isolated analysis of prompts and singleton shortcuts."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .baselines import singleton_cells
from .metrics import EXPLORATORY_SPLITS, is_nontrivial, labeled_states, puzzle_info

# legal count, correct count, available singleton cell
type Decision = tuple[int, int, bool]


def decision_summary(decisions: list[Decision]) -> dict:
    """Summarize decision categories and exact uniform legal correctness."""
    return {
        "samples": len(decisions),
        "one_legal_fraction": mean(legal == 1 for legal, _, _ in decisions),
        "all_legal_correct_fraction": mean(legal == correct for legal, correct, _ in decisions),
        "nontrivial_fraction": mean(
            is_nontrivial(legal, correct) for legal, correct, _ in decisions
        ),
        "singleton_available_fraction": mean(available for _, _, available in decisions),
        "random_legal_correctness": mean(correct / legal for legal, correct, _ in decisions),
    }


def analyze_quality(root: Path, splits: tuple[str, ...] = EXPLORATORY_SPLITS) -> dict:
    """Analyze train and/or validation without reading test NPZ labels."""
    if not splits or len(set(splits)) != len(splits) or not set(splits) <= set(EXPLORATORY_SPLITS):
        raise ValueError("Select train and/or validation once each")
    groups: dict[str, dict[int, list[Decision]]] = defaultdict(lambda: defaultdict(list))
    by_size_depth: dict[int, dict[int, list[Decision]]] = defaultdict(lambda: defaultdict(list))
    all_decisions = []
    puzzle_groups: dict[int, list] = defaultdict(list)
    for split in splits:
        puzzles = puzzle_info(root, split)
        singleton_masks = {p.fingerprint: singleton_cells(p.regions) for p in puzzles.values()}
        for puzzle in puzzles.values():
            puzzle_groups[puzzle.size].append(puzzle)
        for state in labeled_states(root, split, puzzles):
            p = state.puzzle
            mask = state.observation.legal_action_mask
            legal, correct = int(np.count_nonzero(mask)), int(np.count_nonzero(state.correct_mask))
            decision = (legal, correct, bool(np.any(mask & singleton_masks[p.fingerprint])))
            for key, value in (
                ("size", p.size),
                ("depth", state.depth),
                ("remaining", p.size - state.depth),
                ("singletons", p.singleton_count),
                ("legal_count", legal),
                ("correct_count", correct),
                ("solver_nodes", p.nodes),
                ("solver_backtracks", p.backtracks),
            ):
                groups[key][value].append(decision)
            by_size_depth[p.size][state.depth].append(decision)
            all_decisions.append(decision)
    if not all_decisions:
        raise ValueError("No exploratory samples found")

    return {
        "splits": splits,
        "overall": decision_summary(all_decisions),
        "puzzles_by_size": {
            size: {
                "puzzles": len(puzzles),
                "singleton_region_counts": dict(
                    sorted(Counter(p.singleton_count for p in puzzles).items())
                ),
                "singleton_puzzle_fraction": mean(p.singleton_count > 0 for p in puzzles),
                "solution_queens_in_singletons_fraction": sum(p.singleton_count for p in puzzles)
                / (size * len(puzzles)),
                "region_size_distribution": dict(
                    sorted(Counter(value for p in puzzles for value in p.region_sizes).items())
                ),
                "solver_nodes": dict(sorted(Counter(p.nodes for p in puzzles).items())),
                "solver_backtracks": dict(sorted(Counter(p.backtracks for p in puzzles).items())),
            }
            for size, puzzles in sorted(puzzle_groups.items())
        },
        "solution_queens_in_singletons_fraction": sum(
            p.singleton_count for puzzles in puzzle_groups.values() for p in puzzles
        )
        / sum(size * len(puzzles) for size, puzzles in puzzle_groups.items()),
        "groups": {
            name: {key: decision_summary(rows) for key, rows in sorted(bucket.items())}
            for name, bucket in groups.items()
        },
        "by_size_depth": {
            size: {depth: decision_summary(rows) for depth, rows in sorted(bucket.items())}
            for size, bucket in sorted(by_size_depth.items())
        },
    }
