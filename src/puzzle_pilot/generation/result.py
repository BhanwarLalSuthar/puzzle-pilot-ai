"""Public generation outputs and diagnostics."""

from dataclasses import dataclass

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.solvers import RowStrategy, SearchStats, SolveResult


@dataclass(frozen=True, slots=True)
class GenerationMetadata:
    """Seed and settings for the accepted candidate."""

    seed: int
    candidate_seed: int
    candidate_index: int
    require_unique: bool
    max_attempts: int
    max_plant_nodes: int
    protect_seeds: bool
    mode: str = "legacy"
    delayed_fraction: float | None = None
    mutation_attempts: int = 0


@dataclass(frozen=True, slots=True)
class PuzzleMetrics:
    """Layout statistics and cost of the solver's count with cutoff two."""

    size: int
    region_sizes: tuple[int, ...]
    min_region_size: int
    max_region_size: int
    mean_region_size: float
    std_region_size: float
    singleton_regions: int
    attempts: int
    bounded_solution_count: int
    fingerprint: str
    solver_strategy: RowStrategy
    forward_checking: bool
    uniqueness_stats: SearchStats
    elapsed_seconds: float

    @property
    def is_unique(self) -> bool:
        """Return whether counting established exactly one completion."""
        return self.bounded_solution_count == 1


@dataclass(frozen=True, slots=True)
class GeneratedPuzzle:
    """An empty playable board with the planted and expert answers kept separately."""

    board: PuzzleBoard
    planted_solution: tuple[tuple[int, int], ...]
    expert: SolveResult
    metadata: GenerationMetadata
    metrics: PuzzleMetrics


@dataclass(frozen=True, slots=True)
class GenerationStats:
    """Counters for one batch or single-puzzle request."""

    attempts: int
    valid_candidates: int
    multiple_solution_rejections: int
    duplicate_rejections: int
    planting_failures: int
    accepted: int
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class GenerationBatch:
    """Accepted distinct puzzles and diagnostics, even when the budget runs out."""

    puzzles: tuple[GeneratedPuzzle, ...]
    requested: int
    stats: GenerationStats
    stop_reason: str

    @property
    def complete(self) -> bool:
        """Return whether the full request fit within the budget."""
        return len(self.puzzles) == self.requested


class GenerationExhausted(RuntimeError):
    """A single-puzzle request exhausted its attempts."""

    def __init__(self, batch: GenerationBatch) -> None:
        self.batch = batch
        stats = batch.stats
        super().__init__(
            f"{batch.stop_reason}: {stats.accepted}/{batch.requested} accepted after "
            f"{stats.attempts} attempts ({stats.valid_candidates} valid, "
            f"{stats.multiple_solution_rejections} multiple, "
            f"{stats.duplicate_rejections} duplicate, {stats.planting_failures} planting failures)"
        )
