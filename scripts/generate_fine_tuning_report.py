"""Render the standalone fine-tuning report using saved validation artifacts."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.fine_tuning_config import OUTPUT
    from puzzle_pilot.training.fine_tuning_report import generate_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(generate_report(args.run))


if __name__ == "__main__":
    main()
