"""Verify the bytes, structure, and optionally the puzzle semantics of a saved dataset."""

import argparse
import sys
from pathlib import Path
from time import perf_counter


def main() -> int:
    """Verify all saved shards and return a nonzero status on failure."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.integrity import DatasetIntegrityError, verify_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    start = perf_counter()
    try:
        report = verify_dataset(args.dataset, deep=args.deep)
    except DatasetIntegrityError as exc:
        print(f"Dataset verification failed: {exc}", file=sys.stderr)
        return 1
    mode = "Deep" if report.deep else "Structural"
    print(
        f"{mode} verification passed for {report.puzzles_verified} puzzles and "
        f"{report.samples_verified} samples in {perf_counter() - start:.2f}s."
    )
    print(f"Semantic SHA-256: {report.manifest['semantic_fingerprint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
