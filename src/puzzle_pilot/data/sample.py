"""Sample arrays and metadata for replay and deduplication."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import puzzle_fingerprint
from puzzle_pilot.generation.canonical import layout_fingerprint


class SamplingMethod(StrEnum):
    """How the placement state was reached or selected."""

    TRAJECTORY = "trajectory"
    RANDOM_SUBSET = "random_subset"
    STRATIFIED = "stratified"
    EXPERT_CORRECTED = "expert_corrected"


@dataclass(frozen=True, slots=True)
class StateIdentity:
    """Canonical puzzle group, oriented layout, and sorted row-major placed IDs."""

    puzzle_id: str
    oriented_layout_id: str
    placed_action_ids: tuple[int, ...]


def state_identity(board: PuzzleBoard) -> StateIdentity:
    """Identify an observation without rotating the action coordinates."""
    regions = board.regions
    return StateIdentity(
        puzzle_fingerprint(regions),
        layout_fingerprint((board.size, *regions.ravel().tolist())),
        tuple(np.flatnonzero(board.queens).tolist()),
    )


@dataclass(frozen=True, slots=True)
class TrainingSample:
    """Independent input and target arrays, plus bookkeeping outside model inputs."""

    feature_schema_version: int
    state_id: StateIdentity
    board_size: int
    features: NDArray[np.float32]
    legal_action_mask: NDArray[np.bool_]
    correct_action_mask: NDArray[np.bool_]
    target_distribution: NDArray[np.float32]
    expert_action_id: int | None
    placed_queen_count: int
    remaining_queen_count: int
    sampling_method: SamplingMethod

    @property
    def puzzle_id(self) -> str:
        """Return the canonical fingerprint used to group puzzle variants."""
        return self.state_id.puzzle_id

    @property
    def payload_bytes(self) -> int:
        """Return the raw NumPy bytes in the input and three target arrays."""
        return (
            self.features.nbytes
            + self.legal_action_mask.nbytes
            + self.correct_action_mask.nbytes
            + self.target_distribution.nbytes
        )
