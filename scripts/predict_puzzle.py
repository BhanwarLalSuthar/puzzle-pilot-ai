"""Rank legal actions and play a local puzzle with the portable supervised model."""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.data.storage import read_json
    from puzzle_pilot.environment import PuzzleBoard, decode_action
    from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, greedy_inference, load_artifact

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path, help="JSON region matrix or {regions, placed} object")
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    puzzle = read_json(args.board)
    board = PuzzleBoard(puzzle["regions"] if isinstance(puzzle, dict) else puzzle)
    if isinstance(puzzle, dict):
        for action in puzzle.get("placed", []):
            board.place_queen(*decode_action(action, board.size))
    print(json.dumps(greedy_inference(load_artifact(args.artifact, args.device), board), indent=2))


if __name__ == "__main__":
    main()
