"""Board-size distributions and uniform legal-action supervision baselines."""

from collections import Counter
from statistics import mean, median
from typing import Any

import numpy as np

from .dataset_config import SPLITS
from .storage import Arrays, PuzzleRecord


def _histogram(values: list[int]) -> dict[str, int]:
    return {str(value): count for value, count in sorted(Counter(values).items())}


def baseline_metrics(legal: np.ndarray, correct: np.ndarray) -> dict[str, float | int | None]:
    """Aggregate per-state correct/legal probabilities and decision categories."""
    count = len(legal)
    if not count:
        return dict.fromkeys(
            (
                "mean_correct_probability",
                "one_legal_fraction",
                "all_legal_correct_fraction",
                "mixed_options_fraction",
            )
        ) | {"samples": 0}
    all_correct = legal == correct
    return {
        "samples": count,
        "mean_correct_probability": float(np.mean(correct / legal)),
        "one_legal_fraction": float(np.mean(legal == 1)),
        "all_legal_correct_fraction": float(np.mean(all_correct)),
        "mixed_options_fraction": float(np.mean((legal > 1) & ~all_correct)),
    }


class DatasetStatistics:
    """Accumulate small per-state counts while keeping one numerical shard in memory."""

    def __init__(self) -> None:
        self._groups: dict[tuple[int, str], np.ndarray] = {}
        self.raw_bytes = 0
        self.compressed_bytes = 0

    def add_shard(self, size: int, split: str, arrays: Arrays, compressed_bytes: int) -> None:
        """Collect depth, legal count, and correct count for each row."""
        self._groups[size, split] = np.column_stack(
            (
                arrays["placed_queen_counts"],
                arrays["legal_action_masks"].sum(axis=1),
                arrays["correct_action_masks"].sum(axis=1),
            )
        )
        self.raw_bytes += sum(array.nbytes for array in arrays.values())
        self.compressed_bytes += compressed_bytes

    def _summarize(self, rows: np.ndarray) -> dict[str, Any]:
        depths, legal, correct = rows.T
        return {
            "depths": _histogram(depths.tolist()),
            "legal_actions": _histogram(legal.tolist()),
            "correct_actions": _histogram(correct.tolist()),
            "baseline": baseline_metrics(legal, correct),
            "baseline_by_depth": {
                str(depth): baseline_metrics(legal[depths == depth], correct[depths == depth])
                for depth in np.unique(depths)
            },
        }

    def summarize(self, puzzles: list[PuzzleRecord], generation: dict[str, Any]) -> dict[str, Any]:
        """Summarize data quality before any model is trained."""
        by_size = {}
        for size in sorted({size for size, _ in self._groups}):
            rows = np.concatenate([self._groups[size, split] for split in SPLITS])
            records = [puzzle for puzzle in puzzles if puzzle["board_size"] == size]
            singletons = [puzzle["singleton_regions"] for puzzle in records]
            by_size[str(size)] = self._summarize(rows) | {
                "puzzles": len(records),
                "splits": {
                    split: self._summarize(self._groups[size, split])
                    | {
                        "puzzles": sum(puzzle["split"] == split for puzzle in records),
                    }
                    for split in SPLITS
                },
                "region_sizes": _histogram(
                    [n for puzzle in records for n in puzzle["region_sizes"]]
                ),
                "singleton_counts": _histogram(singletons),
                "singleton_fraction": mean(n > 0 for n in singletons),
                "singleton_mean": mean(singletons),
                "singleton_median": median(singletons),
                "solver_nodes": _histogram(
                    [p["solver_statistics"]["nodes_visited"] for p in records]
                ),
                "solver_backtracks": _histogram(
                    [p["solver_statistics"]["backtracks"] for p in records]
                ),
            }
        return {
            "by_size": by_size,
            "by_split": {
                split: self._summarize(
                    np.concatenate(
                        [rows for (_, group), rows in self._groups.items() if group == split]
                    )
                )
                | {"puzzles": sum(puzzle["split"] == split for puzzle in puzzles)}
                for split in SPLITS
            },
            "overall": self._summarize(np.concatenate(list(self._groups.values()))),
            "generation": generation,
            "storage": {
                "raw_array_bytes": self.raw_bytes,
                "compressed_npz_bytes": self.compressed_bytes,
                "compression_ratio": self.raw_bytes / self.compressed_bytes,
            },
        }
