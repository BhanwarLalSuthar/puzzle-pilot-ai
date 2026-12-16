"""Placement policies that receive only region geometry and legal moves."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from random import Random
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.environment import GameStatus, PuzzleBoard, decode_action
from puzzle_pilot.environment.rules import is_integer


@dataclass(frozen=True, slots=True)
class Observation:
    """Dense region indices and the row-major mask derived from current queens."""

    regions: NDArray[np.intp]
    legal_action_mask: NDArray[np.bool_]

    @classmethod
    def from_board(cls, board: PuzzleBoard) -> Observation:
        """Read only observable quantities from the engine."""
        return cls(board.regions, board.get_action_mask())


class Baseline(StrEnum):
    """Available deterministic and randomized placement rules."""

    RANDOM = "random"
    FIRST = "first"
    SINGLETON = "singleton"
    FORCED = "forced"


def singleton_cells(regions: NDArray[np.intp]) -> NDArray[np.bool_]:
    """Identify cells belonging to regions of area one."""
    labels = regions.ravel()
    return np.bincount(labels)[labels] == 1


def forced_actions(observation: Observation) -> NDArray[np.intp]:
    """Find cells that are the sole legal choice for a row, column, or region.

    The legal mask already excludes rows, columns, and regions with placed queens.
    A zero-candidate unit adds no forced action.
    """
    legal = np.flatnonzero(observation.legal_action_mask)
    size = observation.regions.shape[0]
    rows, cols = divmod(legal, size)
    regions = observation.regions.ravel()[legal]
    forced = (
        (np.bincount(rows)[rows] == 1)
        | (np.bincount(cols)[cols] == 1)
        | (np.bincount(regions)[regions] == 1)
    )
    return legal[forced]


def action_support(policy: Baseline, observation: Observation) -> NDArray[np.intp]:
    """Return the equally likely actions before seeing any solution labels.

    Row-major order breaks singleton and forced ties. Both policies use the full
    legal set as their uniform fallback.
    """
    legal = np.flatnonzero(observation.legal_action_mask)
    if policy is Baseline.RANDOM:
        return legal
    if policy is Baseline.FIRST:
        return legal[:1]
    if policy is Baseline.SINGLETON:
        preferred = legal[singleton_cells(observation.regions)[legal]]
    elif policy is Baseline.FORCED:
        preferred = forced_actions(observation)
    else:
        raise ValueError(f"Unknown policy {policy!r}")
    return preferred[:1] if preferred.size else legal


def choose_action(policy: Baseline, observation: Observation, rng: Random) -> int | None:
    """Sample from the observable policy, returning None when no move is legal."""
    support = action_support(policy, observation)
    if not support.size:
        return None
    return int(support[0] if support.size == 1 else support[rng.randrange(support.size)])


@dataclass(frozen=True, slots=True)
class Episode:
    """Actual terminal status, or an invalid action, with elapsed wall time."""

    status: GameStatus
    moves: int
    invalid_action: bool
    seconds: float


def rollout(board: PuzzleBoard, select: Callable[[Observation], int | None]) -> Episode:
    """Play an empty-board episode with engine terminal checks and no hidden labels."""
    return _rollout(board, lambda _, observation: select(observation))


def rollout_board(board: PuzzleBoard, select: Callable[[PuzzleBoard], int | None]) -> Episode:
    """Use a policy that encodes the observable board from a read-isolated copy."""
    return _rollout(board, lambda current, _: select(current.copy()))


def _rollout(
    board: PuzzleBoard, select: Callable[[PuzzleBoard, Observation], int | None]
) -> Episode:
    if board.queen_count:
        raise ValueError("Rollouts require an empty input board")
    start = perf_counter()
    board = board.copy()
    state = board.status
    moves = 0
    while state is GameStatus.IN_PROGRESS:
        observation = Observation.from_board(board)
        action = select(board, observation)
        if (
            not is_integer(action)
            or not 0 <= int(action) < board.size**2
            or not observation.legal_action_mask[action]
        ):
            return Episode(state, moves, True, perf_counter() - start)
        board.place_queen(*decode_action(action, board.size))
        moves += 1
        state = board.status
    return Episode(state, moves, False, perf_counter() - start)
