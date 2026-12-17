"""Compare the pilot with the verified Phase 6A development dataset and render replays."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.phase6_reporting import generate_quality_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v1.0"))
    parser.add_argument("--run", type=Path, default=Path("experiments/phase6a"))
    args = parser.parse_args()
    print(generate_quality_report(args.dataset, args.run))


if __name__ == "__main__":
    main()
