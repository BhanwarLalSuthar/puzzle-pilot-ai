"""Solve a local screenshot and optionally write JSON and an annotated PNG."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument(
        "--solver",
        default="classical",
        choices=(
            "classical",
            "supervised-greedy",
            "rl-greedy",
            "rl-sampled",
            "supervised-hybrid",
            "rl-hybrid",
        ),
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="Annotated PNG destination")
    parser.add_argument("--json", type=Path, help="Structured JSON destination")
    parser.add_argument("--sampling-seed", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument(
        "--debug", choices=("geometry", "recognition"), nargs="?", const="recognition"
    )
    parser.add_argument("--no-order", action="store_true")
    args = parser.parse_args()
    try:
        from puzzle_pilot.vision.solution import SolveOptions, solve_image
        from puzzle_pilot.vision.solution.annotation import Overlay
        from puzzle_pilot.vision.solution.image_io import MAX_BYTES

        image = args.image.resolve()
        targets = [path.resolve() for path in (args.output, args.json) if path is not None]
        if len(set([image, *targets])) != 1 + len(targets) or any(
            path.exists() and path.samefile(image) for path in targets
        ):
            raise ValueError("Image, annotation and JSON must use distinct paths.")
        if args.debug and args.output is None:
            raise ValueError("--debug requires --output.")
        with image.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
        variant = Overlay(args.debug or ("solution" if args.output else "none"))
        result = solve_image(
            data,
            args.solver,
            SolveOptions(
                args.device, args.sampling_seed, args.temperature, variant, not args.no_order
            ),
        )
        if args.output is not None and result.annotation_png is not None:
            args.output.write_bytes(result.annotation_png)
            print(f"PNG  {args.output}")
        if args.json is not None:
            args.json.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
            print(f"JSON {args.json}")
    except (OSError, ValueError, ImportError) as exc:
        print(f"Input error — {exc}", file=sys.stderr)
        return 2
    print(
        f"Recognition {result.recognition_status} | size {result.size or '?'} | "
        f"existing {len(result.existing_queens)} | {result.solver} {result.solver_status}"
    )
    if result.placements:
        print(
            "Placements (row, column): "
            + " ".join(f"({p.row + 1}, {p.col + 1})" for p in result.placements)
        )
    print(f"{result.verification_status} | {result.timings_ms['total']:.1f} ms")
    if result.failure_reason:
        print(result.failure_reason)
    return {"VERIFIED_SOLUTION": 0, "RECOGNITION_REJECTED": 3}.get(result.overall_status, 4)


if __name__ == "__main__":
    sys.exit(main())
