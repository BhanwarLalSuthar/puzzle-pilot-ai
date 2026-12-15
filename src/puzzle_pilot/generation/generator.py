"""Solution-first generation with rejection sampling and bounded batches."""

from collections.abc import Collection
from numbers import Real
from time import perf_counter

import numpy as np

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.environment.rules import is_integer
from puzzle_pilot.solvers import BacktrackingSolver

from .canonical import canonical_layout, layout_fingerprint
from .regions import grow_regions, plant_queens
from .result import (
    GeneratedPuzzle,
    GenerationBatch,
    GenerationExhausted,
    GenerationMetadata,
    GenerationStats,
    PuzzleMetrics,
)


def _integer_at_least(value: int, minimum: int, name: str) -> int:
    if not is_integer(value) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class PuzzleGenerator:
    """Generate reproducible puzzle sequences from one local stream of candidate seeds."""

    def __init__(
        self,
        seed: int,
        *,
        solver: BacktrackingSolver | None = None,
        max_plant_nodes: int = 10_000,
        protect_seeds: bool | None = None,
    ) -> None:
        self._seed = _integer_at_least(seed, 0, "seed")
        self._max_plant_nodes = _integer_at_least(max_plant_nodes, 1, "max_plant_nodes")
        if protect_seeds is not None and not isinstance(protect_seeds, bool):
            raise ValueError("protect_seeds must be a bool or None")
        self._protect_seeds = protect_seeds
        if solver is not None and not isinstance(solver, BacktrackingSolver):
            raise ValueError("solver must be a BacktrackingSolver")
        self._solver = solver if solver is not None else BacktrackingSolver()
        self._rng = np.random.default_rng(self._seed)
        self._candidate_index = 0

    def generate(
        self, size: int, *, require_unique: bool = True, max_attempts: int = 1000
    ) -> GeneratedPuzzle:
        """Return one puzzle or raise GenerationExhausted with the attempt diagnostics."""
        batch = self.generate_batch(
            1, size=size, require_unique=require_unique, max_attempts=max_attempts
        )
        if not batch.complete:
            raise GenerationExhausted(batch)
        return batch.puzzles[0]

    def generate_batch(
        self,
        count: int,
        *,
        size: int,
        require_unique: bool = True,
        max_attempts: int = 1000,
        max_seconds: float | None = None,
        exclude_fingerprints: Collection[str] = (),
    ) -> GenerationBatch:
        """Return up to count distinct puzzles under an overall attempt budget.

        The optional time budget is checked between candidates. The current
        candidate may finish after the deadline.
        Canonical fingerprints from a prior batch can be excluded on expansion.
        """
        count = _integer_at_least(count, 1, "count")
        size = _integer_at_least(size, 4, "size")
        protect_seeds = size >= 6 if self._protect_seeds is None else self._protect_seeds
        max_attempts = _integer_at_least(max_attempts, 1, "max_attempts")
        if not isinstance(require_unique, bool):
            raise ValueError("require_unique must be a bool")
        if max_seconds is not None and (
            isinstance(max_seconds, bool)
            or not isinstance(max_seconds, Real)
            or not 0 < max_seconds < float("inf")
        ):
            raise ValueError("max_seconds must be a finite positive number")

        start = interval_start = perf_counter()
        attempts = valid = multiple = duplicates = planting_failures = last_accepted = 0
        puzzles: list[GeneratedPuzzle] = []
        seen: set[tuple[int, ...]] = set()
        excluded = set(exclude_fingerprints)
        stop = "attempt limit"
        for _ in range(max_attempts):
            if max_seconds is not None and perf_counter() - start >= max_seconds:
                stop = "time limit"
                break
            attempts += 1
            self._candidate_index += 1
            candidate_seed = int(self._rng.integers(0, 2**64, dtype=np.uint64))
            rng = np.random.default_rng(candidate_seed)
            columns = plant_queens(size, rng, self._max_plant_nodes)
            if columns is None:
                planting_failures += 1
                continue

            layout = grow_regions(columns, rng, protect_seeds=protect_seeds)
            planted = tuple(enumerate(columns))
            board = PuzzleBoard(layout)
            for cell in planted:
                board.place_queen(*cell)
            if not board.is_solved():
                raise RuntimeError("Generation invariant failed: planted queens do not solve board")
            board.reset()
            valid += 1

            identity = canonical_layout(layout)
            fingerprint = layout_fingerprint(identity)
            if identity in seen or fingerprint in excluded:
                duplicates += 1
                continue
            counted = self._solver.count_with_stats(board, limit=2)
            if counted.count == 0:
                raise RuntimeError("Generation invariant failed: solver found no planted solution")
            if counted.count == 2 and require_unique:
                multiple += 1
                continue
            expert = self._solver.solve(board)
            if not expert.found:
                raise RuntimeError("Generation invariant failed: missing expert solution")
            if counted.count == 1 and {(a.row, a.col) for a in expert.actions} != set(planted):
                raise RuntimeError("Generation invariant failed: unique answer differs from plant")

            sizes = np.bincount(board.regions.ravel(), minlength=size)
            end = perf_counter()
            metrics = PuzzleMetrics(
                size=size,
                region_sizes=tuple(sizes.tolist()),
                min_region_size=int(sizes.min()),
                max_region_size=int(sizes.max()),
                mean_region_size=float(sizes.mean()),
                std_region_size=float(sizes.std()),
                singleton_regions=int(np.count_nonzero(sizes == 1)),
                attempts=attempts - last_accepted,
                bounded_solution_count=counted.count,
                fingerprint=fingerprint,
                solver_strategy=self._solver.strategy,
                forward_checking=self._solver.forward_checking,
                uniqueness_stats=counted.stats,
                elapsed_seconds=end - interval_start,
            )
            metadata = GenerationMetadata(
                self._seed,
                candidate_seed,
                self._candidate_index,
                require_unique,
                max_attempts,
                self._max_plant_nodes,
                protect_seeds,
            )
            puzzles.append(GeneratedPuzzle(board, planted, expert, metadata, metrics))
            seen.add(identity)
            interval_start, last_accepted = end, attempts
            if len(puzzles) == count:
                stop = "complete"
                break

        stats = GenerationStats(
            attempts,
            valid,
            multiple,
            duplicates,
            planting_failures,
            len(puzzles),
            perf_counter() - start,
        )
        return GenerationBatch(tuple(puzzles), count, stats, stop)
