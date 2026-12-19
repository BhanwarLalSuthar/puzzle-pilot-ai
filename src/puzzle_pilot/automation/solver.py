"""Load the frozen classical search profile and validate solver plans."""

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path

from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.search import Limits, SearchConfig, SearchResult, Strategy, search

type Solver = Callable[[PuzzleBoard], SearchResult]


def classical_solver(profile: Path) -> Solver:
    """Use the same deployment limits and cache choice as Phase 7H.2."""
    config = json.loads(profile.read_text(encoding="utf-8"))
    default = config["default_solver"]
    if config["format"] != "puzzle-pilot-search-v1" or default["strategy"] != Strategy.CLASSICAL:
        raise ValueError("Expected the frozen classical search deployment profile")
    settings = SearchConfig(
        strategy=Strategy.CLASSICAL, cache=default["cache"], limits=Limits(**config["limits"])
    )
    return partial(search, config=settings)


def validate_plan(board: PuzzleBoard, actions: tuple[int, ...]) -> None:
    """Replay the entire plan privately before any cell can be clicked."""
    replay = board.copy()
    for action in actions:
        replay.place_queen(*decode_action(action, replay.size))
    if not replay.is_solved():
        raise ValueError("Solver did not return a complete legal placement sequence")
