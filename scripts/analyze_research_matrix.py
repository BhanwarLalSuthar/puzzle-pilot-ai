"""Reload all final Phase 6C models and pin the seed-42 Phase 6D candidate."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.research_analysis import analyze_matrix
    from puzzle_pilot.training.research_config import OUTPUT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = analyze_matrix(args.run)
    print(f"Selected {result['candidate']['checkpoint']['run']} for Phase 6D.")


if __name__ == "__main__":
    main()
