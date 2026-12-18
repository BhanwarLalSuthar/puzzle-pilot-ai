"""Synchronous, fixed-size batches with explicit resets and real post-step snapshots."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.environment.rules import is_integer

from .environment import PuzzlePilotEnv, StepInfo


@dataclass(frozen=True, slots=True)
class Observations:
    features: NDArray[np.float32]
    masks: NDArray[np.bool_]
    infos: tuple[StepInfo, ...]


@dataclass(frozen=True, slots=True)
class VectorStep:
    next: Observations
    rewards: NDArray[np.float32]
    terminated: NDArray[np.bool_]
    truncated: NDArray[np.bool_]

    @property
    def completed(self) -> NDArray[np.bool_]:
        return self.terminated | self.truncated


class PuzzleVectorEnv:
    """Own separate Gymnasium environments and reset completed slots on request."""

    def __init__(self, environments: Sequence[PuzzlePilotEnv], *, seed: int = 42) -> None:
        self._envs = tuple(environments)
        if not self._envs or len({id(env) for env in self._envs}) != len(self._envs):
            raise ValueError("Provide at least one distinct environment per slot")
        self._size = self._envs[0].board_size
        if any(env.board_size != self._size for env in self._envs):
            raise ValueError("Each batch needs one fixed board size")
        if not is_integer(seed) or seed < 0:
            raise ValueError("The vector seed must be a nonnegative integer")
        self._seeds = tuple(derive_seed(int(seed), "vector-slot", slot) for slot in self.slots)
        self._started = np.zeros(len(self._envs), dtype=bool)
        self._live = np.zeros_like(self._started)
        self._features = np.empty(
            (self.num_envs, *self._envs[0].observation_space.shape), np.float32
        )
        self._infos: dict[int, StepInfo] = {}

    @property
    def board_size(self) -> int:
        return self._size

    @property
    def num_envs(self) -> int:
        return len(self._envs)

    @property
    def slots(self) -> tuple[int, ...]:
        return tuple(range(self.num_envs))

    def _indices(self, slots: Sequence[int] | None) -> tuple[int, ...]:
        indices = self.slots if slots is None else tuple(slots)
        if (
            not indices
            or any(not is_integer(i) or not 0 <= i < self.num_envs for i in indices)
            or len(set(indices)) != len(indices)
        ):
            raise ValueError("Select distinct valid environment slots")
        return indices

    def reset(
        self, slots: Sequence[int] | None = None, *, puzzle_indices: Mapping[int, int] | None = None
    ) -> Observations:
        """Reset the selected slots. Existing live episodes are protected."""
        indices = self._indices(slots)
        targets = {} if puzzle_indices is None else puzzle_indices
        if set(targets) - set(indices):
            raise ValueError("Puzzle indices must be keyed by selected slots")
        if any(self._live[i] for i in indices):
            raise RuntimeError("Reset requires unused or completed slots")
        for i in indices:
            seed = None if self._started[i] else self._seeds[i]
            options = {"puzzle_index": targets[i]} if i in targets else None
            self._features[i], self._infos[i] = self._envs[i].reset(seed=seed, options=options)
            self._started[i] = self._live[i] = True
        return self.state(indices)

    def state(
        self, slots: Sequence[int] | None = None, *, require_live: bool = False
    ) -> Observations:
        """Return isolated snapshots in the selected slot order."""
        indices = self._indices(slots)
        readable = self._live if require_live else self._started
        if any(not readable[i] for i in indices):
            raise RuntimeError("Reset unused slots, or completed slots before policy evaluation")
        infos = tuple(self._infos[i].copy() for i in indices)
        for info in infos:
            info["action_mask"] = info["action_mask"].copy()
        return Observations(
            self._features[list(indices)], np.stack([info["action_mask"] for info in infos]), infos
        )

    def step(self, actions: Sequence[int], slots: Sequence[int] | None = None) -> VectorStep:
        """Advance each selected live slot once, without resetting terminal slots."""
        indices = self._indices(slots)
        if any(not self._live[i] for i in indices):
            raise RuntimeError("Step requires live slots. Reset completed slots first")
        selected = tuple(actions)
        if len(selected) != len(indices) or any(
            not is_integer(action) or not 0 <= action < self.board_size**2 for action in selected
        ):
            raise ValueError("Provide one valid action ID per selected slot")
        rewards = np.empty(len(indices), np.float32)
        terminated = np.empty(len(indices), bool)
        truncated = np.empty(len(indices), bool)
        for row, (slot, action) in enumerate(zip(indices, selected, strict=True)):
            obs, reward, term, trunc, info = self._envs[slot].step(action)
            self._features[slot], self._infos[slot] = obs, info
            rewards[row], terminated[row], truncated[row] = reward, term, trunc
            self._live[slot] = not (term or trunc)
        return VectorStep(self.state(indices), rewards, terminated, truncated)

    def close(self) -> None:
        for env in self._envs:
            env.close()
