"""Depth-first search using the puzzle board's placement rules."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.environment import PuzzleBoard, encode_action
from puzzle_pilot.environment.rules import is_integer

from .result import CountResult, ExpertAction, SearchStats, SolveResult


class RowStrategy(StrEnum):
    """Order in which search chooses its next unfilled row."""

    FIRST = "first"
    MRV = "mrv"


@dataclass(frozen=True, slots=True)
class BacktrackingSolver:
    """Find completions, with deterministic row selection and optional pruning."""

    strategy: RowStrategy = RowStrategy.MRV
    forward_checking: bool = True

    def __post_init__(self) -> None:
        """Validate the strategy, accepting either enum member or its string value."""
        object.__setattr__(self, "strategy", RowStrategy(self.strategy))

    def solve(self, board: PuzzleBoard) -> SolveResult:
        """Return the first completion and the new placements that reach it."""
        start = perf_counter()
        stats = SearchStats()
        solution: PuzzleBoard | None = None
        actions: tuple[ExpertAction, ...] = ()

        def capture(working: PuzzleBoard, path: list[tuple[int, int]]) -> None:
            nonlocal solution, actions
            solution = working.copy()
            actions = tuple(
                ExpertAction(row, col, encode_action(row, col, working.size)) for row, col in path
            )

        self._search(board, 1, stats, capture)
        stats.elapsed_seconds = perf_counter() - start
        return SolveResult(solution, actions, stats)

    def count_solutions(self, board: PuzzleBoard, limit: int = 2) -> int:
        """Count up to a positive integer limit. A result at the limit is a lower bound."""
        return self.count_with_stats(board, limit).count

    def count_with_stats(self, board: PuzzleBoard, limit: int = 2) -> CountResult:
        """Count with the same cutoff as count_solutions and retain the search counters."""
        if not is_integer(limit) or limit < 1:
            raise ValueError("Solution count limit must be a positive integer")
        start = perf_counter()
        stats = SearchStats()
        count = self._search(board, int(limit), stats)
        stats.elapsed_seconds = perf_counter() - start
        return CountResult(count, int(limit), stats)

    def has_solution(self, board: PuzzleBoard) -> bool:
        """Return whether at least one completion exists."""
        return self.count_solutions(board, limit=1) == 1

    def has_unique_solution(self, board: PuzzleBoard) -> bool:
        """Return whether exactly one completion exists."""
        return self.count_solutions(board, limit=2) == 1

    def _search(
        self,
        board: PuzzleBoard,
        limit: int,
        stats: SearchStats,
        capture: Callable[[PuzzleBoard, list[tuple[int, int]]], None] | None = None,
    ) -> int:
        working = board.copy()
        regions = working.regions if self.forward_checking else None
        path: list[tuple[int, int]] = []

        def visit(remaining: int) -> int:
            stats.nodes_visited += 1
            stats.max_depth = max(stats.max_depth, len(path))
            if working.is_solved():
                if capture is not None:
                    capture(working, path)
                return 1

            candidates = self.choose_row(working, regions)
            if candidates is None:
                stats.pruned_branches += 1
                return 0
            row, columns = candidates
            stats.forced_nodes += len(columns) == 1
            stats.candidate_columns += len(columns)
            found = 0
            for col in columns:
                stats.placements_attempted += 1
                working.place_queen(row, col)
                path.append((row, col))
                try:
                    completions = visit(remaining - found)
                finally:
                    path.pop()
                    working.remove_queen(row, col)
                if completions == 0:
                    stats.backtracks += 1
                found += completions
                if found == remaining:
                    break
            return found

        return visit(limit)

    def choose_row(
        self, board: PuzzleBoard, regions: NDArray[np.intp] | None
    ) -> tuple[int, list[int]] | None:
        """Select candidates on an unsolved board. Pass dense regions for forward checks."""
        legal = board.get_action_mask().reshape(board.size, board.size)
        occupied = board.queens
        rows = np.flatnonzero(~occupied.any(axis=1))
        if regions is not None:
            # Every row, column and region needs an existing queen or a legal candidate.
            covered = occupied | legal
            if not covered.any(axis=1).all() or not covered.any(axis=0).all():
                return None
            if not np.bincount(regions[covered], minlength=board.size).all():
                return None

        row = int(rows[0])
        if self.strategy is RowStrategy.MRV:
            counts = legal.sum(axis=1)
            row = int(rows[counts[rows].argmin()])
        return row, np.flatnonzero(legal[row]).tolist()
