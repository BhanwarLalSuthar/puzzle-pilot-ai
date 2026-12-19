"""Score completed Phase 7F checkpoints or rebuild the offline report."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from puzzle_pilot.rl.pretrained_report import diagnose, report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-only", action="store_true")
    args = parser.parse_args()
    diagnose()
    if not args.diagnose_only:
        report()
