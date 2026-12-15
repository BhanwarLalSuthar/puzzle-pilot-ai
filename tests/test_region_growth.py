"""Placement variation and connected frontier coverage."""

from itertools import combinations

import numpy as np
import pytest

from puzzle_pilot.generation.regions import grow_regions, plant_queens


@pytest.mark.parametrize("size", [4, 5, 6, 8, 10])
def test_randomized_planting(size: int) -> None:
    planted = set()
    for seed in range(6):
        columns = plant_queens(size, np.random.default_rng(seed), max_nodes=1000)
        assert columns is not None
        assert sorted(columns) == list(range(size))
        assert all(
            max(abs(r - s), abs(c - d)) > 1
            for (r, c), (s, d) in combinations(enumerate(columns), 2)
        )
        planted.add(columns)
    assert len(planted) > 1


@pytest.mark.parametrize("protect_seeds", [False, True])
@pytest.mark.parametrize("size", [4, 6, 8, 10])
def test_regions_cover_every_cell_and_stay_connected(size: int, protect_seeds: bool) -> None:
    rng = np.random.default_rng(25)
    columns = plant_queens(size, rng, 1000)
    assert columns is not None
    layout = grow_regions(columns, rng, protect_seeds=protect_seeds)
    assert layout.shape == (size, size)
    assert set(layout.flat) == set(range(size))
    for row, col in enumerate(columns):
        assert layout[row, col] == row
        cells = {tuple(cell) for cell in np.argwhere(layout == row)}
        reached = {(row, col)}
        while True:
            expanded = reached | {
                (r, c) for r, c in cells if any(abs(r - a) + abs(c - b) == 1 for a, b in reached)
            }
            if expanded == reached:
                break
            reached = expanded
        assert reached == cells


def test_planting_respects_node_budget() -> None:
    assert plant_queens(8, np.random.default_rng(2), max_nodes=7) is None
