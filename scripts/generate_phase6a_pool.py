"""Generate or recover the frozen Phase 6A canonical puzzle inventory."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.phase6_config import Phase6Config
    from puzzle_pilot.data.phase6_pool import generate_pool

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/datasets/phase6a_v1_0.json"))
    parser.add_argument("--run", type=Path, default=Path("experiments/phase6a"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(generate_pool(Phase6Config.load(args.config), args.run, args.workers))


if __name__ == "__main__":
    main()
