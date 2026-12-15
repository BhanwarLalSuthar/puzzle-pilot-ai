"""Build a configured dataset or verify an existing output in place."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter


def main() -> int:
    """Build the requested version and report completion or budget exhaustion."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.builder import DatasetBuildError, build_dataset
    from puzzle_pilot.data.dataset_config import DatasetConfig
    from puzzle_pilot.data.integrity import verify_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--preserve-assignments", type=Path, help="Retain puzzles from this dataset"
    )
    args = parser.parse_args()
    start = perf_counter()
    try:
        config = DatasetConfig.load(args.config)
        if config.output_directory.exists() or config.output_directory.is_symlink():
            print("Output already exists. Verifying it in place.", flush=True)
            manifest = verify_dataset(config.output_directory, deep=True).manifest
            if manifest["configuration"] != config.to_dict():
                raise ValueError("Existing dataset is valid but its configuration differs")
        else:
            manifest = build_dataset(
                config,
                preserve_assignments=args.preserve_assignments,
                progress=lambda message: print(message, flush=True),
            )
    except DatasetBuildError as exc:
        print(f"{exc}\n{json.dumps(exc.diagnostics, indent=2)}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(
        f"{config.output_directory}: {manifest['actual_puzzles']} puzzles, "
        f"{manifest['actual_samples']} samples, {perf_counter() - start:.2f}s"
    )
    print(f"Semantic SHA-256: {manifest['semantic_fingerprint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
