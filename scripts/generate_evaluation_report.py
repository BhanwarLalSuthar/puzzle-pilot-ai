"""Generate the Phase 5C offline dashboard from saved evaluation artifacts."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.held_out_run import OUTPUT
    from puzzle_pilot.evaluation.reporting import generate_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT)
    parser.add_argument("--replace", action="store_true", help="Replace an existing report")
    args = parser.parse_args()
    print(generate_report(args.run, replace_existing=args.replace))


if __name__ == "__main__":
    main()
