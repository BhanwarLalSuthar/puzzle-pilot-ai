"""Collect expert-corrected states and publish a verified Phase 6A dataset."""

import argparse
import sys
from pathlib import Path

import torch


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.phase6_builder import finalize_phase6
    from puzzle_pilot.data.phase6_config import Phase6Config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/phase6a_v1_0.json"))
    parser.add_argument("--run", type=Path, default=Path("experiments/phase6a"))
    args = parser.parse_args()
    config = Phase6Config.load(args.config)
    report = finalize_phase6(config, args.run, "cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"{report['manifest']['status']} dataset: {report['puzzles_verified']} puzzles, "
        f"{report['states_verified']} verified states in {config.output_directory}"
    )


if __name__ == "__main__":
    main()
