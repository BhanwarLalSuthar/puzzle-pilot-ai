"""Verify and record the single frozen Phase 6D supervised evaluation."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.supervised_final import OUTPUT, capture_evaluation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    capture_evaluation(OUTPUT, args.device, validation_only=args.validate_only)


if __name__ == "__main__":
    main()
