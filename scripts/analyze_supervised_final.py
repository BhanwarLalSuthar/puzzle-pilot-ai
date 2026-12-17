"""Analyze saved Phase 6D observations and publish the portable model and dashboard."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.supervised_final import OUTPUT
    from puzzle_pilot.evaluation.supervised_final_analysis import analyze_final

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("analysis", "export", "report"), help="Run a single stage"
    )
    args = parser.parse_args()
    if args.stage in (None, "analysis"):
        results = analyze_final(OUTPUT)
        print(
            f"V2-D solved {results['policies']['v2d']['solved']:.0f}/500 reserved puzzles.",
            flush=True,
        )
    if args.stage in (None, "export"):
        from puzzle_pilot.evaluation.inference_artifact import export_and_benchmark

        resources = export_and_benchmark(OUTPUT)
        print(
            f"Verified portable model and measured {len(resources['rows'])} benchmark cases.",
            flush=True,
        )
    if args.stage in (None, "report"):
        from puzzle_pilot.evaluation.supervised_final_report import generate_report

        print(generate_report(OUTPUT), flush=True)


if __name__ == "__main__":
    main()
