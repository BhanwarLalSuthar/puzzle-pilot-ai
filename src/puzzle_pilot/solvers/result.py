"""Result types for expert search."""

from dataclasses import dataclass

from puzzle_pilot.environment import PuzzleBoard


@dataclass(frozen=True, slots=True)
class ExpertAction:
    """A placement on the successful search path, in replay order."""

    row: int
    col: int
    action_id: int


@dataclass(slots=True)
class SearchStats:
    """Counters for one solve or count call.

    Nodes include the root and every recursive entry, including solved and pruned
    positions. Placements attempted counts explored edges. Backtracks counts edges
    whose child subtree yielded zero solutions. Pruned branches counts entries
    rejected by forward checking. Depth counts placements beyond the input state.
    Elapsed time includes search setup and any solution snapshot.
    Forced nodes have exactly one candidate in the selected row. Candidate columns
    counts all offered columns in selected rows, including those skipped by cutoff.
    """

    nodes_visited: int = 0
    placements_attempted: int = 0
    backtracks: int = 0
    pruned_branches: int = 0
    max_depth: int = 0
    elapsed_seconds: float = 0.0
    forced_nodes: int = 0
    candidate_columns: int = 0


@dataclass(frozen=True, slots=True)
class SolveResult:
    """The first solved snapshot and new placements, plus statistics for this call."""

    board: PuzzleBoard | None
    actions: tuple[ExpertAction, ...]
    stats: SearchStats

    @property
    def found(self) -> bool:
        """Return whether search found a completion."""
        return self.board is not None


@dataclass(frozen=True, slots=True)
class CountResult:
    """A bounded count and the work spent establishing it."""

    count: int
    limit: int
    stats: SearchStats
