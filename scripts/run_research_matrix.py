"""Run or resume the frozen five-condition, three-seed Phase 6C matrix."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.research import run_matrix
    from puzzle_pilot.training.research_config import OUTPUT, experiment_matrix

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT)
    parser.add_argument("--only", choices=[arm.name for arm in experiment_matrix()])
    args = parser.parse_args()
    run_matrix(args.run, only=args.only)


if __name__ == "__main__":
    main()
