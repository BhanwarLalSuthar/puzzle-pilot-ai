"""Compare two generator modes with matched sizes, seeds, and candidate budgets."""

import argparse
import sys
from pathlib import Path
from statistics import mean, median


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.generation import PuzzleGenerator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--attempts", type=int, default=150, help="Candidate cap per seed/mode/size"
    )
    parser.add_argument("--seconds", type=float, default=12, help="Soft cap per seed/mode/size")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    args = parser.parse_args()
    if (
        args.attempts < 1
        or not 0 < args.seconds < float("inf")
        or (len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0)
    ):
        parser.error("Supply positive budgets and distinct non-negative seeds")
    print(
        f"Matched seeds {args.seeds}; {args.attempts} attempts or {args.seconds:g}s per block. "
        "Time limit checked between candidates."
    )
    for size in (6, 7, 8):
        for delay in (False, True):
            seen = set()
            metrics = []
            attempts = multiple = duplicates = planting = 0
            seconds = 0.0
            mode = "delayed" if delay else "standard"
            for seed in args.seeds:
                batch = PuzzleGenerator(seed, protect_seeds=delay).generate_batch(
                    args.attempts,
                    size=size,
                    max_attempts=args.attempts,
                    max_seconds=args.seconds,
                    exclude_fingerprints=seen,
                )
                stats = batch.stats
                print(
                    f"{size}x{size} {mode} seed={seed}: {stats.attempts} candidates, "
                    f"{stats.accepted} accepted, {stats.elapsed_seconds:.3f}s ({batch.stop_reason})"
                )
                attempts += stats.attempts
                multiple += stats.multiple_solution_rejections
                duplicates += stats.duplicate_rejections
                planting += stats.planting_failures
                seconds += stats.elapsed_seconds
                metrics.extend(p.metrics for p in batch.puzzles)
                seen.update(p.metrics.fingerprint for p in batch.puzzles)
            print(
                f"  Candidate totals: {attempts}, multi {multiple}, duplicate {duplicates}, "
                f"plant failure {planting}, {seconds:.3f}s"
            )
            rate = f"{len(metrics) / attempts:.2%}" if attempts else "n/a"
            print(f"  Accepted: {len(metrics)} distinct ({rate})")
            if metrics:
                counts = [m.singleton_regions for m in metrics]
                print(
                    f"  Accepted only: singleton mean {mean(counts):.2f}, "
                    f"singleton puzzles {mean(n > 0 for n in counts):.1%}, "
                    f"mean region size SD {mean(m.std_region_size for m in metrics):.2f}, "
                    f"median nodes {median(m.uniqueness_stats.nodes_visited for m in metrics):g}, "
                    f"median backtracks {median(m.uniqueness_stats.backtracks for m in metrics):g}"
                )
            else:
                print("  Accepted-only statistics unavailable.")


if __name__ == "__main__":
    main()
