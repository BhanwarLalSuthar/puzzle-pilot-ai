"""Reload and compare frozen V1 and completed fine-tuning checkpoints."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.fine_tuning_comparison import compare_runs
    from puzzle_pilot.training.fine_tuning_config import OUTPUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT)
    args = parser.parse_args()
    compare_runs(args.run)


if __name__ == "__main__":
    main()
