"""Validate solver plans before browser execution."""

from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.search.actors import Solver, classical_solver

__all__ = ["Solver", "classical_solver", "validate_plan"]


def validate_plan(board: PuzzleBoard, actions: tuple[int, ...]) -> None:
    """Replay the entire plan privately before any cell can be clicked."""
    replay = board.copy()
    for action in actions:
        replay.place_queen(*decode_action(action, replay.size))
    if not replay.is_solved():
        raise ValueError("Solver did not return a complete legal placement sequence")
