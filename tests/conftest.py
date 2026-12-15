"""Original puzzle fixture for engine tests."""

import pytest


@pytest.fixture
def original_layout() -> list[list[int]]:
    """Return a fresh copy of the original region layout."""
    return [[0, 0, 1, 1], [0, 2, 2, 1], [3, 2, 2, 1], [3, 3, 3, 1]]
