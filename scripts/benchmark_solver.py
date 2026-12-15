"""Compare first-solution search strategies on fixed CPU fixtures."""

import sys
from pathlib import Path
from statistics import median

from demo_solver import CORRECTED_LAYOUT, ORIGINAL_LAYOUT


def main() -> None:
    """Print deterministic search counters and median elapsed time in milliseconds."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.environment import PuzzleBoard
    from puzzle_pilot.solvers import BacktrackingSolver, RowStrategy

    partial = PuzzleBoard([[row] * 4 for row in range(4)])
    partial.place_queen(2, 0)
    cases = [
        ("Original 4x4", PuzzleBoard(ORIGINAL_LAYOUT)),
        ("Corrected 4x4", PuzzleBoard(CORRECTED_LAYOUT)),
        ("Partial rows 4x4", partial),
        *[
            (f"Row regions {n}x{n}", PuzzleBoard([[row] * n for row in range(n)]))
            for n in (6, 8, 10)
        ],
    ]
    strategies = [
        ("A", BacktrackingSolver(RowStrategy.FIRST, False)),
        ("B", BacktrackingSolver(RowStrategy.MRV, False)),
        ("C", BacktrackingSolver(RowStrategy.MRV, True)),
    ]
    repeats = 15
    print("Objective: first solution or prove none. One warmup per case and strategy.")
    print("A: first row / no checking, B: MRV / no checking, C: MRV / forward checking")
    print(f"Median of {repeats} timed runs per case and strategy.")
    print(
        f"{'Fixture':<20} {'Mode':>4} {'Nodes':>6} {'Placed':>6} {'Back':>6} {'Prune':>6} {'ms':>9}"
    )
    for name, board in cases:
        for label, solver in strategies:
            solver.solve(board)
            runs = [solver.solve(board).stats for _ in range(repeats)]
            stats = runs[0]
            elapsed_ms = 1000 * median(run.elapsed_seconds for run in runs)
            print(
                f"{name:<20} {label:>4} {stats.nodes_visited:>6} {stats.placements_attempted:>6} "
                f"{stats.backtracks:>6} {stats.pruned_branches:>6} {elapsed_ms:>9.3f}"
            )
    print("Back counts backtracks from subtrees with zero solutions.")


if __name__ == "__main__":
    main()
