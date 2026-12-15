"""Validated region layouts and mutable queen placements."""

from __future__ import annotations

from enum import Enum

import numpy as np
from numpy.typing import NDArray

from . import rules
from .actions import decode_action


class GameStatus(Enum):
    """Status of a board under the placement rules."""

    IN_PROGRESS = "IN_PROGRESS"
    SOLVED = "SOLVED"
    DEAD_END = "DEAD_END"


def _validate_connectivity(regions: NDArray[np.intp], region_ids: tuple[int, ...]) -> None:
    """Traverse every orthogonally connected component and reject repeat labels."""
    size = len(regions)
    visited = np.zeros_like(regions, dtype=bool)
    seen_regions: set[int] = set()
    for row, col in np.ndindex(regions.shape):
        if visited[row, col]:
            continue
        region = int(regions[row, col])
        if region in seen_regions:
            raise ValueError(f"Region {region_ids[region]} must be orthogonally connected")
        seen_regions.add(region)
        visited[row, col] = True
        stack = [(row, col)]
        while stack:
            r, c = stack.pop()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= nr < size and 0 <= nc < size:
                    if not visited[nr, nc] and regions[nr, nc] == region:
                        visited[nr, nc] = True
                        stack.append((nr, nc))


def _validate_regions(layout: object) -> tuple[NDArray[np.intp], tuple[int, ...]]:
    """Validate a layout and map input IDs to dense indices in first encounter order."""
    try:
        values = np.asarray(layout, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("Region layout must be a rectangular matrix") from exc
    if values.size == 0:
        raise ValueError("Region layout must be non-empty")
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("Region layout must be a two-dimensional square matrix")
    size = values.shape[0]
    if size < 4:
        raise ValueError("Board size must be at least 4")

    ids: dict[int, int] = {}
    regions = np.empty(values.shape, dtype=np.intp)
    for index, value in np.ndenumerate(values):
        if not rules.is_integer(value) or int(value) < 0:
            raise ValueError(f"Cell {index} requires a non-negative integer region ID")
        label = int(value)
        regions[index] = ids.setdefault(label, len(ids))
    if len(ids) != size:
        raise ValueError(f"Expected exactly {size} distinct regions, got {len(ids)}")
    region_ids = tuple(ids)
    _validate_connectivity(regions, region_ids)
    regions.flags.writeable = False
    return regions, region_ids


class PuzzleBoard:
    """An N-by-N board with at least four rows and independent mutable queen state.

    Construction raises ValueError for malformed layouts. All cell methods raise
    ValueError for invalid coordinates. Placement and removal also raise ValueError
    for a conflicting placement or empty removal, leaving the board unchanged.
    """

    def __init__(self, regions: object) -> None:
        """Validate the region layout and start with an empty board."""
        self._regions, self._region_ids = _validate_regions(regions)
        self._size = len(self._regions)
        self._queens = np.zeros(self._regions.shape, dtype=bool)

    @property
    def size(self) -> int:
        """Return the length of one side."""
        return self._size

    @property
    def regions(self) -> NDArray[np.intp]:
        """Return a read-only snapshot of the dense region indices."""
        snapshot = self._regions.copy()
        snapshot.flags.writeable = False
        return snapshot

    @property
    def region_ids(self) -> tuple[int, ...]:
        """Return the original label for each dense region index."""
        return self._region_ids

    @property
    def queens(self) -> NDArray[np.bool_]:
        """Return a read-only snapshot of queen placements."""
        snapshot = self._queens.copy()
        snapshot.flags.writeable = False
        return snapshot

    @property
    def queen_count(self) -> int:
        """Return the number of placed queens."""
        return np.count_nonzero(self._queens)

    def can_place(self, row: int, col: int) -> bool:
        """Check placement legality at a valid coordinate."""
        rules.require_coordinate(row, col, self.size)
        return bool(rules.legal_placements(self._regions, self._queens)[row, col])

    def place_queen(self, row: int, col: int) -> None:
        """Place a queen at a legal coordinate."""
        if not self.can_place(row, col):
            raise ValueError(f"Cannot place a queen at ({row}, {col})")
        self._queens[row, col] = True

    def remove_queen(self, row: int, col: int) -> None:
        """Remove the queen at an occupied coordinate."""
        rules.require_coordinate(row, col, self.size)
        if not self._queens[row, col]:
            raise ValueError(f"No queen at ({row}, {col})")
        self._queens[row, col] = False

    def reset(self) -> None:
        """Clear all queens and preserve the layout."""
        self._queens.fill(False)

    def copy(self) -> PuzzleBoard:
        """Copy mutable placements and share the private immutable layout."""
        board = object.__new__(PuzzleBoard)
        board._size = self._size
        board._regions = self._regions
        board._region_ids = self._region_ids
        board._queens = self._queens.copy()
        return board

    def is_solved(self) -> bool:
        """Return whether exactly N legal queens cover every row, column and region."""
        return rules.is_solved(self._regions, self._queens)

    def is_dead_end(self) -> bool:
        """Return whether an unsolved board has no remaining placement actions."""
        return self.status is GameStatus.DEAD_END

    @property
    def status(self) -> GameStatus:
        """Classify the current placements without searching future states."""
        if self.is_solved():
            return GameStatus.SOLVED
        if self.get_action_mask().any():
            return GameStatus.IN_PROGRESS
        return GameStatus.DEAD_END

    def get_valid_moves(self) -> list[tuple[int, int]]:
        """List legal placements in row-major order."""
        return [decode_action(index, self.size) for index in np.flatnonzero(self.get_action_mask())]

    def get_action_mask(self) -> NDArray[np.bool_]:
        """Return an independent flat Boolean mask indexed by placement action ID."""
        return rules.legal_placements(self._regions, self._queens).ravel()
