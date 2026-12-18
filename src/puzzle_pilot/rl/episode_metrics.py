"""Track episode outcomes and separate transition and episode denominators."""

from collections import Counter
from dataclasses import dataclass
from statistics import mean

from .rewards import EndReason


@dataclass(frozen=True, slots=True)
class Episode:
    episode_id: int
    length: int
    total_reward: float
    end_reason: str

    @property
    def solved(self) -> bool:
        return self.end_reason == EndReason.SOLVED


class EpisodeMetrics:
    """Report cumulative metrics across collection calls, including live episodes."""

    def __init__(self) -> None:
        self.episodes: list[Episode] = []
        self._live: dict[int, tuple[int, float]] = {}
        self._rewards: Counter = Counter()
        self._entropy = 0.0
        self._legal = 0

    def record(
        self, episode_id: int, reward: float, entropy: float, legal: int, reason: str | None
    ) -> None:
        length, total = self._live.get(episode_id, (0, 0.0))
        self._live[episode_id] = length + 1, total + reward
        self._rewards[(reward > 0) - (reward < 0)] += 1
        self._entropy += entropy
        self._legal += legal
        if reason is not None:
            length, total = self._live.pop(episode_id)
            self.episodes.append(Episode(episode_id, length, total, reason))

    def summary(self) -> dict:
        transitions = self._rewards.total()
        counts = Counter(e.end_reason for e in self.episodes)
        natural = [e for e in self.episodes if e.end_reason != EndReason.TIME_LIMIT]
        solved = counts[EndReason.SOLVED]
        return {
            "transitions": {
                "count": transitions,
                "positive_rewards": self._rewards[1],
                "negative_rewards": self._rewards[-1],
                "zero_rewards": self._rewards[0],
                "positive_frequency": self._rewards[1] / transitions if transitions else None,
                "negative_frequency": self._rewards[-1] / transitions if transitions else None,
                "zero_frequency": self._rewards[0] / transitions if transitions else None,
                "mean_entropy": self._entropy / transitions if transitions else None,
                "mean_legal_actions": self._legal / transitions if transitions else None,
            },
            "episodes": {
                "started": len(self.episodes) + len(self._live),
                "completed": len(self.episodes),
                "incomplete": len(self._live),
                "solved": solved,
                "dead_ends": counts[EndReason.DEAD_END],
                "illegal": counts[EndReason.ILLEGAL_ACTION],
                "truncated": counts[EndReason.TIME_LIMIT],
                "mean_length": mean(e.length for e in self.episodes) if self.episodes else None,
                "mean_return": mean(e.total_reward for e in self.episodes)
                if self.episodes
                else None,
                "natural_mean_return": mean(e.total_reward for e in natural) if natural else None,
                "solve_rate": solved / len(natural) if natural else None,
            },
        }
