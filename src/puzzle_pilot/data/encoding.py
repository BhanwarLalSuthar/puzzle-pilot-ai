"""Versioned, observable inputs for spatial puzzle policies."""

from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.environment.rules import adjacent_conflicts

FEATURE_SCHEMA_VERSION = 1


class FeatureChannel(IntEnum):
    """Channel indices in a schema 1 tensor."""

    QUEENS = 0
    LEGAL_PLACEMENTS = 1
    OCCUPIED_ROWS = 2
    OCCUPIED_COLUMNS = 3
    OCCUPIED_REGIONS = 4
    NEIGHBORING_QUEENS = 5
    TOP_BOUNDARY = 6
    BOTTOM_BOUNDARY = 7
    LEFT_BOUNDARY = 8
    RIGHT_BOUNDARY = 9


def encode_state(board: PuzzleBoard) -> NDArray[np.float32]:
    """Encode only playable state as a contiguous float32 (10, N, N) tensor."""
    if not isinstance(board, PuzzleBoard):
        raise TypeError("State encoding requires an observable PuzzleBoard")
    size = board.size
    queens = board.queens
    regions = board.regions
    features = np.ones((len(FeatureChannel), size, size), dtype=np.float32)
    features[FeatureChannel.QUEENS] = queens
    features[FeatureChannel.LEGAL_PLACEMENTS] = board.get_action_mask().reshape(size, size)
    features[FeatureChannel.OCCUPIED_ROWS] = queens.any(axis=1, keepdims=True)
    features[FeatureChannel.OCCUPIED_COLUMNS] = queens.any(axis=0, keepdims=True)
    occupied_regions = np.zeros(size, dtype=bool)
    occupied_regions[regions[queens]] = True
    features[FeatureChannel.OCCUPIED_REGIONS] = occupied_regions[regions]
    features[FeatureChannel.NEIGHBORING_QUEENS] = adjacent_conflicts(queens)

    vertical = regions[1:, :] != regions[:-1, :]
    horizontal = regions[:, 1:] != regions[:, :-1]
    features[FeatureChannel.TOP_BOUNDARY, 1:, :] = vertical
    features[FeatureChannel.BOTTOM_BOUNDARY, :-1, :] = vertical
    features[FeatureChannel.LEFT_BOUNDARY, :, 1:] = horizontal
    features[FeatureChannel.RIGHT_BOUNDARY, :, :-1] = horizontal
    return features
