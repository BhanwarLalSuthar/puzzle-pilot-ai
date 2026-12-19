"""Try bounded neural or classical search on a local board, optionally tracing every decision."""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.environment import PuzzleBoard, decode_action
    from puzzle_pilot.search import Limits, Policy, SearchConfig, Strategy, search

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path, nargs="?", help="JSON matrix or {regions, placed}")
    parser.add_argument("--model", choices=("V2-D", "RL-P2"), default="V2-D")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--strategy", choices=list(Strategy), default="hybrid")
    parser.add_argument("--k", type=int)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = (
        json.loads(args.board.read_text(encoding="utf8"))
        if args.board
        else [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 2, 1]]
    )
    board = PuzzleBoard(data["regions"] if isinstance(data, dict) else data)
    if isinstance(data, dict):
        for action in data.get("placed", []):
            board.place_queen(*decode_action(action, board.size))
    try:
        config = SearchConfig(
            args.strategy,
            k=args.k,
            width=args.width,
            trace=args.trace,
            limits=Limits(expanded=2000, generated=10000, seconds=10),
        )
    except ValueError as error:
        parser.error(str(error))
    policy = None if config.strategy == Strategy.CLASSICAL else Policy.load(args.model, args.device)
    print(json.dumps(asdict(search(board, config, policy)), indent=2))


if __name__ == "__main__":
    main()
