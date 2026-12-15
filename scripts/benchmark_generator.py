"""Measure bounded generation and count-to-two search on generated puzzles."""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

TARGET = 20
ATTEMPTS = 500
SIZE_SECONDS = 5.0
COMPARISON_SECONDS = 5.0
FIXTURES_PER_SIZE = 5
REPEATS = 3


def _is_irregular(regions: NDArray[np.intp]) -> bool:
    """Check whether at least one region leaves gaps in its bounding rectangle."""
    for region in range(len(regions)):
        cells = np.argwhere(regions == region)
        if int(np.prod(np.ptp(cells, axis=0) + 1)) != len(cells):
            return True
    return False


def main() -> None:
    """Run the reproducible CPU benchmark from the source checkout."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.generation import PuzzleGenerator
    from puzzle_pilot.solvers import BacktrackingSolver, RowStrategy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unprotected", action="store_true", help="Use plain growth at all sizes")
    args = parser.parse_args()
    protect_seeds = False if args.unprotected else None
    print("Growth: plain at all sizes" if args.unprotected else "Growth: protect seeds at size 6+")
    print(
        f"Seed per size: 42 + size. Up to {TARGET} distinct unique puzzles, "
        f"{ATTEMPTS} attempts or {SIZE_SECONDS:g}s per size (checked between candidates)."
    )
    print(
        "size requested accepted attempts multi dup accept% median_ms p95_ms elapsed_s rate/s stop"
    )
    fixtures = []
    for size in range(4, 9):
        result = PuzzleGenerator(seed=42 + size, protect_seeds=protect_seeds).generate_batch(
            TARGET, size=size, max_attempts=ATTEMPTS, max_seconds=SIZE_SECONDS
        )
        stats = result.stats
        times = [p.metrics.elapsed_seconds * 1000 for p in result.puzzles]
        latency = f"{median(times):.2f} {np.percentile(times, 95):.2f}" if times else "- -"
        acceptance = stats.accepted / stats.attempts if stats.attempts else 0.0
        print(
            f"{size} {TARGET} {stats.accepted} {stats.attempts} "
            f"{stats.multiple_solution_rejections} {stats.duplicate_rejections} "
            f"{100 * acceptance:.1f} {latency} {stats.elapsed_seconds:.3f} "
            f"{stats.accepted / stats.elapsed_seconds:.2f} {result.stop_reason}"
        )
        irregular = [
            puzzle.board for puzzle in result.puzzles if _is_irregular(puzzle.board.regions)
        ]
        fixtures.extend(irregular[:FIXTURES_PER_SIZE])

    solvers = (
        ("A", BacktrackingSolver(RowStrategy.FIRST, False)),
        ("B", BacktrackingSolver(RowStrategy.MRV, False)),
        ("C", BacktrackingSolver(RowStrategy.MRV, True)),
    )
    print("\nA: first row; B: MRV; C: MRV with forward checking. Cutoff: two.")
    print(f"Counting on matched irregular fixtures, {REPEATS} runs per strategy and fixture.")
    samples = {label: [] for label, _ in solvers}
    matched = []
    deadline = perf_counter() + COMPARISON_SECONDS
    for board in fixtures:
        if perf_counter() >= deadline:
            break
        for label, solver in solvers:
            runs = [solver.count_with_stats(board, limit=2) for _ in range(REPEATS)]
            if any(run.count != 1 for run in runs):
                raise RuntimeError("Solver strategy disagreed on a verified unique fixture")
            samples[label].append(
                (median(run.stats.elapsed_seconds for run in runs), runs[0].stats)
            )
        matched.append(board.size)
    print(f"Compared {len(matched)}/{len(fixtures)} fixtures. Sizes: {matched}")
    print("mode median_ms median_nodes median_placed median_backtracks median_pruned")
    for label, runs in samples.items():
        if runs:
            print(
                f"{label} {1000 * median(seconds for seconds, _ in runs):.3f} "
                f"{median(stats.nodes_visited for _, stats in runs):g} "
                f"{median(stats.placements_attempted for _, stats in runs):g} "
                f"{median(stats.backtracks for _, stats in runs):g} "
                f"{median(stats.pruned_branches for _, stats in runs):g}"
            )


if __name__ == "__main__":
    main()
