"""Plant non-touching queens and grow one connected region from each queen."""

import numpy as np
from numpy.random import Generator
from numpy.typing import NDArray

from puzzle_pilot.environment import PuzzleBoard


def plant_queens(size: int, rng: Generator, max_nodes: int) -> tuple[int, ...] | None:
    """Find one column per row, with a finite cap on explored placements."""
    # Row regions make the region constraint redundant during planting, so the
    # existing engine supplies exactly the row, column and adjacency constraints.
    working = PuzzleBoard(np.repeat(np.arange(size)[:, None], size, axis=1))
    path: list[int] = []
    remaining = max_nodes

    def visit(row: int) -> tuple[int, ...] | None:
        nonlocal remaining
        if row == size:
            return tuple(path)
        legal = working.get_action_mask().reshape(size, size)
        columns = rng.permutation(np.flatnonzero(legal[row])).tolist()
        del legal
        for col in columns:
            if remaining == 0:
                break
            remaining -= 1
            working.place_queen(row, col)
            path.append(col)
            solution = visit(row + 1)
            path.pop()
            working.remove_queen(row, col)
            if solution is not None:
                return solution
        return None

    return visit(0)


def grow_regions(
    columns: tuple[int, ...], rng: Generator, *, protect_seeds: bool = False
) -> NDArray[np.intp]:
    """Grow through random edges, optionally delaying expansion of some seed cells."""
    size = len(columns)
    layout = np.full((size, size), -1, dtype=np.intp)
    for region, col in enumerate(columns):
        layout[region, col] = region

    frontier: list[tuple[int, int, int]] = []

    def add_neighbors(row: int, col: int, region: int) -> None:
        for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if 0 <= r < size and 0 <= c < size and layout[r, c] == -1:
                frontier.append((r, c, region))

    protected = (
        set(rng.choice(size, size=size // 2, replace=False).tolist()) if protect_seeds else set()
    )
    for row, col in enumerate(columns):
        if row not in protected:
            add_neighbors(row, col, row)

    def expand_frontier() -> None:
        while frontier:
            index = int(rng.integers(len(frontier)))
            row, col, region = frontier[index]
            frontier[index] = frontier[-1]
            frontier.pop()
            if layout[row, col] == -1:
                layout[row, col] = region
                add_neighbors(row, col, region)

    expand_frontier()
    # Release protected seeds to reach pockets inaccessible from the first group.
    for row in sorted(protected):
        add_neighbors(row, columns[row], row)
    expand_frontier()
    return layout
