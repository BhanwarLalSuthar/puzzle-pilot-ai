"""Observable action sampling for environment diagnostics."""

import numpy as np
from gymnasium.spaces import Discrete
from numpy.typing import NDArray


def sample_legal_action(space: Discrete, mask: NDArray[np.bool_]) -> int:
    """Sample uniformly from live legal placements using the separately seeded space."""
    if not mask.any():
        raise ValueError("No legal action is available for sampling")
    return int(space.sample(mask=mask.astype(np.int8)))
