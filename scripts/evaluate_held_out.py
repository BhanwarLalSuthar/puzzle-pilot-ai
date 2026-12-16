"""Execute the frozen Phase 5C protocol or recover analysis from saved predictions."""

import argparse
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.held_out_run import OUTPUT, recover_analysis, run_evaluation

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.analyze_only:
        result = recover_analysis(args.output)
    else:
        result = run_evaluation(args.output, device=args.device, validation_only=args.validate_only)
    if args.validate_only:
        print(
            f"Verified {result['states']['all']['samples']} states and "
            f"{result['rollout']['solved']} validation solves."
        )
    else:
        print(f"Recorded {result['solved']} held-out solves in {args.output}.")


if __name__ == "__main__":
    main()
