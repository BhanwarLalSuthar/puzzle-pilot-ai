"""Verified puzzle-level solutions and uniform multi-action targets."""

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.environment.rules import is_integer
from puzzle_pilot.generation import GeneratedPuzzle, puzzle_fingerprint
from puzzle_pilot.generation.canonical import layout_fingerprint
from puzzle_pilot.solvers import BacktrackingSolver


@dataclass(frozen=True, slots=True, init=False)
class VerifiedSolution:
    """An immutable, orientation-specific solution verified once on an empty board."""

    _layout: tuple[tuple[int, ...], ...]
    puzzle_id: str
    oriented_layout_id: str
    action_ids: tuple[int, ...]

    def __init__(self, board: PuzzleBoard, action_ids: Iterable[int]) -> None:
        """Replay supplied expert action IDs and establish uniqueness from the empty board."""
        if not isinstance(board, PuzzleBoard) or board.queen_count:
            raise ValueError("Solution verification requires an empty PuzzleBoard")
        try:
            actions = tuple(action_ids)
        except TypeError as exc:
            raise ValueError("Solution must be an iterable of action IDs") from exc
        if len(actions) != board.size:
            raise ValueError("Solution must contain exactly N placement actions")
        if any(not is_integer(action) for action in actions):
            raise ValueError("Solution action IDs must be integers")
        if len(set(actions)) != board.size:
            raise ValueError("Solution must contain distinct placement actions")

        replay = board.copy()
        for action in actions:
            replay.place_queen(*decode_action(action, board.size))
        if not replay.is_solved():
            raise ValueError("Solution actions must solve the supplied layout")
        if not BacktrackingSolver().has_unique_solution(board):
            raise ValueError("Policy samples require a uniquely solvable puzzle")

        regions = board.regions
        object.__setattr__(self, "_layout", tuple(map(tuple, regions.tolist())))
        object.__setattr__(self, "puzzle_id", puzzle_fingerprint(regions))
        oriented = layout_fingerprint((board.size, *regions.ravel().tolist()))
        object.__setattr__(self, "oriented_layout_id", oriented)
        object.__setattr__(self, "action_ids", tuple(map(int, actions)))

    @classmethod
    def from_generated(cls, puzzle: GeneratedPuzzle) -> VerifiedSolution:
        """Prepare generator output using the expert order and the actual playable layout."""
        if not puzzle.metrics.is_unique:
            raise ValueError("Policy samples require a uniquely solvable puzzle")
        return cls(puzzle.board, (action.action_id for action in puzzle.expert.actions))

    @property
    def size(self) -> int:
        """Return the side length of the verified puzzle."""
        return len(self._layout)

    def empty_board(self) -> PuzzleBoard:
        """Return a fresh empty board in the verified orientation."""
        return PuzzleBoard(self._layout)


@dataclass(frozen=True, slots=True)
class ActionTargets:
    """Row-major legal and correct masks and a uniform policy target."""

    legal_action_mask: NDArray[np.bool_]
    correct_action_mask: NDArray[np.bool_]
    target_distribution: NDArray[np.float32]


def build_targets(board: PuzzleBoard, solution: VerifiedSolution) -> ActionTargets:
    """Label all remaining solution queens for a compatible nonterminal observation."""
    if not isinstance(solution, VerifiedSolution):
        raise ValueError("Targets require a VerifiedSolution")
    if not isinstance(board, PuzzleBoard):
        raise ValueError("Targets require an observable PuzzleBoard")
    if board.size != solution.size or tuple(map(tuple, board.regions.tolist())) != solution._layout:
        raise ValueError("Board and solution must have the same oriented region layout")
    placed = board.queens.ravel()
    correct = np.zeros(board.size**2, dtype=bool)
    correct[list(solution.action_ids)] = True
    if np.any(placed & ~correct):
        raise ValueError("Board contains queens outside the verified solution")
    correct &= ~placed
    remaining = np.count_nonzero(correct)
    if not remaining:
        raise ValueError("A terminal solved state has no policy target")
    legal = board.get_action_mask()
    if np.any(correct & ~legal):
        raise ValueError("A remaining solution action is illegal")
    distribution = np.zeros(board.size**2, dtype=np.float32)
    distribution[correct] = 1.0 / remaining
    return ActionTargets(legal, correct, distribution)
