"""Summarize exploratory data quality, leaving test labels reserved."""

import argparse
import json
import sys
from pathlib import Path


def _show(label: str, row: dict) -> None:
    print(
        f"{label:>11} {row['samples']:>6} "
        f"{row['one_legal_fraction']:>8.1%} {row['all_legal_correct_fraction']:>8.1%} "
        f"{row['nontrivial_fraction']:>8.1%} {row['singleton_available_fraction']:>9.1%} "
        f"{row['random_legal_correctness']:>8.1%}"
    )


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.quality import analyze_quality

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument("--split", choices=["train", "validation", "both"], default="both")
    parser.add_argument("--json", action="store_true", help="Include all grouped results as JSON")
    args = parser.parse_args()
    splits = ("train", "validation") if args.split == "both" else (args.split,)
    report = analyze_quality(args.dataset, splits)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Exploratory splits: {', '.join(splits)}")
    print(
        f"Solution queens in singleton regions: "
        f"{report['solution_queens_in_singletons_fraction']:.1%}"
    )
    print("       size      n  one legal   all good    mixed singleton  random")
    _show("Overall", report["overall"])
    for size, result in report["groups"]["size"].items():
        _show(f"{size}x{size}", result)
    print("\nBy size/depth")
    for size, depths in report["by_size_depth"].items():
        for depth, result in depths.items():
            _show(f"{size}x{size}/{depth}", result)
    print("\nPer-puzzle distributions (full grouped results: --json)")
    for size, row in report["puzzles_by_size"].items():
        print(
            f"{size}x{size}: {row['puzzles']} puzzles, singleton counts "
            f"{row['singleton_region_counts']}, "
            f"{row['solution_queens_in_singletons_fraction']:.1%} of solution queens in singletons"
        )
        print(f"  Region areas: {row['region_size_distribution']}")
        print(f"  Solver nodes: {row['solver_nodes']}")
        print(f"  Solver backtracks: {row['solver_backtracks']}")


if __name__ == "__main__":
    main()
