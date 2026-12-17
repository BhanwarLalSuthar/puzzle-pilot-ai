"""Run both controlled CUDA fine-tuning arms sequentially or recover a selected arm."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.fine_tuning import run_fine_tuning
    from puzzle_pilot.training.fine_tuning_config import OUTPUT, FineTuningConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("a", "b", "both"), default="both")
    parser.add_argument("--run", type=Path, default=OUTPUT)
    args = parser.parse_args()
    configs = tuple(
        FineTuningConfig.load(Path(f"configs/training/fine_tune_v2_{arm}.json"))
        for arm in ("a", "b")
    )
    run_fine_tuning(args.run, configs, arm=args.arm)


if __name__ == "__main__":
    main()
