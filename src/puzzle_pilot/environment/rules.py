"""Rule checks on equally sized square queen and normalized region matrices."""

import numpy as np
from numpy.typing import NDArray


def is_integer(value: object) -> bool:
    """Accept Python and NumPy integers, excluding booleans."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def valid_coordinate(row: int, col: int, size: int) -> bool:
    """Return whether the indices identify a cell on the board."""
    return is_integer(row) and is_integer(col) and 0 <= int(row) < size and 0 <= int(col) < size


def require_coordinate(row: int, col: int, size: int) -> None:
    """Raise ValueError for a noninteger or out-of-bounds coordinate."""
    if not valid_coordinate(row, col, size):
        raise ValueError(f"Invalid coordinate ({row}, {col}) for a {size}x{size} board")


def occupied_cells(queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return an independent mask of occupied cells."""
    return queens.copy()


def row_conflicts(queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Mark cells whose row contains another queen."""
    return queens.sum(axis=1, keepdims=True) > queens


def column_conflicts(queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Mark cells whose column contains another queen."""
    return queens.sum(axis=0, keepdims=True) > queens


def region_conflicts(regions: NDArray[np.intp], queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Mark cells whose region contains another queen, using dense region IDs."""
    counts = np.bincount(regions[queens], minlength=len(regions))
    return counts[regions] > queens


def adjacent_conflicts(queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Mark cells with a queen in any of their eight immediate neighbors."""
    size = len(queens)
    padded = np.pad(queens, 1, constant_values=False)
    conflicts = np.zeros_like(queens)
    for row in range(3):
        for col in range(3):
            if (row, col) != (1, 1):
                conflicts |= padded[row : row + size, col : col + size]
    return conflicts


def _conflicts(regions: NDArray[np.intp], queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    return (
        row_conflicts(queens)
        | column_conflicts(queens)
        | region_conflicts(regions, queens)
        | adjacent_conflicts(queens)
    )


def legal_placements(regions: NDArray[np.intp], queens: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Return the legal placement grid for a valid partial state."""
    return ~(occupied_cells(queens) | _conflicts(regions, queens))


def is_valid_partial(regions: NDArray[np.intp], queens: NDArray[np.bool_]) -> bool:
    """Check that all placed queens satisfy the partial board constraints."""
    return not bool((_conflicts(regions, queens) & queens).any())


def is_solved(regions: NDArray[np.intp], queens: NDArray[np.bool_]) -> bool:
    """Check that N queens satisfy every constraint on a validated N-region layout."""
    return np.count_nonzero(queens) == len(queens) and is_valid_partial(regions, queens)
