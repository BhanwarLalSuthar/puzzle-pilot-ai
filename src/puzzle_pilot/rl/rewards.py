"""Sparse rewards based on observable episode outcomes."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from numbers import Real


class EndReason(StrEnum):
    """Why the environment requires a reset after this step."""

    SOLVED = "solved"
    DEAD_END = "dead_end"
    ILLEGAL_ACTION = "illegal_action"
    TIME_LIMIT = "time_limit"


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Finite rewards for terminal outcomes. Continuing and truncated steps earn zero."""

    solved: float = 1.0
    dead_end: float = -1.0
    illegal_action: float = -1.0

    def __post_init__(self) -> None:
        for value in (self.solved, self.dead_end, self.illegal_action):
            if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
                raise ValueError("Terminal rewards must be finite real numbers")

    def for_outcome(self, reason: EndReason | None) -> float:
        """Return the immediate reward given the observable outcome."""
        match reason:
            case EndReason.SOLVED:
                return float(self.solved)
            case EndReason.DEAD_END:
                return float(self.dead_end)
            case EndReason.ILLEGAL_ACTION:
                return float(self.illegal_action)
            case _:
                return 0.0
