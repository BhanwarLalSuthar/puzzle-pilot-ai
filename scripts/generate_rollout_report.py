"""Verify measured Phase 7B data and publish the offline rollout report."""

import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.rl.diagnostics import OUTPUT
    from puzzle_pilot.rl.rollout_report import generate_report

    print(generate_report(OUTPUT))


if __name__ == "__main__":
    main()
