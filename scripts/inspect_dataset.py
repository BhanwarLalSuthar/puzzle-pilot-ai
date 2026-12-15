"""Inspect verified dataset totals and one numerical example per board size."""

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    """Print a short summary without dumping complete sample tensors."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.dataset_config import SPLITS
    from puzzle_pilot.data.integrity import DatasetIntegrityError, verify_dataset
    from puzzle_pilot.data.storage import load_shard, read_json, read_puzzles, shard_path
    from puzzle_pilot.environment import PuzzleBoard, decode_action, render_board

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    args = parser.parse_args()
    root = args.dataset
    try:
        report = verify_dataset(root)
    except DatasetIntegrityError as exc:
        print(f"Dataset integrity FAILED: {exc}", file=sys.stderr)
        return 1
    manifest = report.manifest
    stats = read_json(root / "statistics.json")
    puzzles = read_puzzles(root / "puzzles.jsonl")
    print(
        f"{manifest['dataset_version']} ({manifest['status']}): {report.puzzles_verified} puzzles, "
        f"{report.samples_verified} samples"
    )
    print(
        f"Integrity: structural checks passed. Semantic SHA-256: {manifest['semantic_fingerprint']}"
    )
    storage = stats["storage"]
    print(
        f"Raw arrays: {storage['raw_array_bytes']:,} B. Compressed NPZ: "
        f"{storage['compressed_npz_bytes']:,} B ({storage['compression_ratio']:.2f}x)."
    )
    for split in SPLITS:
        summary = stats["by_split"][split]
        print(f"{split}: {summary['puzzles']} puzzles, {summary['baseline']['samples']} samples")

    for key, by_size in sorted(stats["by_size"].items(), key=lambda pair: int(pair[0])):
        size = int(key)
        distribution = manifest["counts_by_size_and_split"][key]
        split = next(split for split in SPLITS if distribution[split]["samples"])
        arrays = load_shard(root / shard_path(split, size), size, distribution[split]["samples"])
        # An interior depth makes the legal and correct choices easier to compare.
        desired_depth = min(1, max(arrays["placed_queen_counts"]))
        row = int(np.flatnonzero(arrays["placed_queen_counts"] == desired_depth)[0])
        puzzle = puzzles[int(arrays["puzzle_indices"][row])]
        print(
            f"\n{size}x{size}: {by_size['puzzles']} puzzles, "
            f"{by_size['baseline']['samples']} samples, depths {by_size['depths']}"
        )
        print(f"Puzzle {puzzle['puzzle_index']} ({split}), {puzzle['fingerprint']}")
        print(
            f"Region sizes {puzzle['region_sizes']}, "
            f"{puzzle['singleton_regions']} singleton regions."
        )
        board = PuzzleBoard(puzzle["regions"])
        for action in np.flatnonzero(arrays["features"][row, 0]):
            board.place_queen(*decode_action(action, size))
        print(render_board(board))
        correct = np.flatnonzero(arrays["correct_action_masks"][row]).tolist()
        print(f"Features: {arrays['features'][row].shape}")
        print(f"Legal actions: {np.flatnonzero(arrays['legal_action_masks'][row]).tolist()}")
        print(
            f"Correct actions and probabilities: "
            f"{[(i, round(float(arrays['target_distributions'][row, i]), 6)) for i in correct]}"
        )
        del arrays
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
