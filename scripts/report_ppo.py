"""Build the standalone diagnostic report from saved measurements."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from puzzle_pilot.rl.ppo_report import generate_report

if __name__ == "__main__":
    print(generate_report(Path("experiments/phase7d")))
