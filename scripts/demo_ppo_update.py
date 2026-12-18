"""Run a fresh one-cycle update or the separate bounded five-cycle diagnostic."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from puzzle_pilot.rl.ppo_diagnostics import run_cycles, setup

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Exactly five cycles with validation")
    args = parser.parse_args()
    run_cycles(setup(), smoke=args.smoke)
    torch.cuda.empty_cache()
