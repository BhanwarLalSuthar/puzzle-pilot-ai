"""Execute the frozen Phase 7F training schedule."""

from pathlib import Path

from puzzle_pilot.rl import pretrained_study
from train_scratch_ppo import train

if __name__ == "__main__":
    train(root=Path("experiments/phase7f"), study=pretrained_study)
