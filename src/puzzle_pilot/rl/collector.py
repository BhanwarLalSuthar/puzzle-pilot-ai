"""Keep policy identities and episode state across synchronous rollout horizons."""

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace

import torch

from .episode_metrics import EpisodeMetrics
from .policies import PolicyOutput, Profile, RolloutPolicy
from .rollout_buffer import RolloutBuffer, RolloutStep
from .vector_env import Observations, PuzzleVectorEnv, VectorStep

DEFAULT_ENVS = 32
DEFAULT_HORIZON = 64
DEFAULT_SEED = 42


@dataclass(frozen=True, slots=True)
class Transition:
    slots: tuple[int, ...]
    before: Observations
    after: VectorStep
    policy: PolicyOutput
    episode_ids: tuple[int, ...]

    @property
    def completed_slots(self) -> tuple[int, ...]:
        return tuple(
            slot for slot, done in zip(self.slots, self.after.completed, strict=True) if done
        )

    def buffer_row(self) -> RolloutStep:
        tensor = torch.from_numpy
        return RolloutStep(
            observations=tensor(self.before.features),
            actions=self.policy.actions,
            action_masks=tensor(self.before.masks),
            rewards=tensor(self.after.rewards),
            old_log_probs=self.policy.log_probs,
            entropy=self.policy.entropy,
            terminated=tensor(self.after.terminated),
            truncated=tensor(self.after.truncated),
            next_observations=tensor(self.after.next.features),
            next_action_masks=tensor(self.after.next.masks),
            episode_ids=torch.tensor(self.episode_ids, dtype=torch.int64),
            placement_depth=torch.tensor(
                [info["queen_count"] for info in self.before.infos], dtype=torch.int64
            ),
            end_reasons=tuple(info["end_reason"] for info in self.after.next.infos),
            values=self.policy.values,
        )


class RolloutCollector:
    """Advance live slots once per sampled action and retain unfinished episodes."""

    def __init__(self, vector: PuzzleVectorEnv, policy: RolloutPolicy) -> None:
        self.vector = vector
        self._policy = policy
        self.metrics = EpisodeMetrics()
        self._episode_numbers = [-1] * vector.num_envs

    def reset_slots(
        self, slots: Sequence[int], *, puzzle_indices: Mapping[int, int] | None = None
    ) -> None:
        self.vector.reset(slots, puzzle_indices=puzzle_indices)
        for slot in slots:
            self._episode_numbers[slot] += 1

    def advance(
        self,
        slots: Sequence[int] | None = None,
        *,
        details: bool = False,
        profile: Profile | None = None,
    ) -> Transition:
        """Record one real transition per selected live slot before any reset."""
        timing = profile or nullcontext
        indices = self.vector.slots if slots is None else tuple(slots)
        with timing("environment"):
            before = self.vector.state(indices, require_live=True)
        output = self._policy(before.features, before.masks, details=details, profile=profile)
        with timing("environment"):
            after = self.vector.step(output.actions.tolist(), indices)
        ids = tuple(self._episode_numbers[i] * self.vector.num_envs + i for i in indices)
        for episode_id, reward, entropy, info, old in zip(
            ids,
            after.rewards.tolist(),
            output.entropy.tolist(),
            after.next.infos,
            before.infos,
            strict=True,
        ):
            self.metrics.record(
                episode_id, reward, entropy, old["legal_action_count"], info["end_reason"]
            )
        return Transition(indices, before, after, output, ids)

    def collect(
        self,
        horizon: int = DEFAULT_HORIZON,
        *,
        buffer: RolloutBuffer | None = None,
        profile: Profile | None = None,
    ) -> RolloutBuffer:
        """Fill an empty rectangular buffer, resetting only finished slots."""
        with_values = self._policy.has_values
        identity = self._policy.identity
        buffer = (
            buffer
            if buffer is not None
            else RolloutBuffer(
                horizon,
                self.vector.num_envs,
                self.vector.board_size,
                identity,
                store_values=with_values,
                store_next_values=with_values,
            )
        )
        if (
            buffer.position
            or buffer.policy != identity
            or buffer.capacity != horizon
            or buffer.num_envs != self.vector.num_envs
            or buffer.board_size != self.vector.board_size
            or buffer.value_fields != (with_values, with_values)
        ):
            raise ValueError("Supply an empty buffer with the matching policy and dimensions")
        timing = profile or nullcontext
        if all(number < 0 for number in self._episode_numbers):
            with timing("environment"):
                self.reset_slots(self.vector.slots)
        pending = None
        for tick in range(horizon):
            transition = self.advance(profile=profile)
            if identity != self._policy.identity:
                raise RuntimeError("Synchronize the policy replica between rollouts")
            with timing("buffer"):
                row = transition.buffer_row()
                if pending is not None:
                    live = ~(pending.terminated | pending.truncated)
                    pending.next_values[live] = row.values[live]
                    buffer.add(pending, identity)
                if not with_values:
                    buffer.add(row, identity)
            if with_values:
                last = tick + 1 == horizon
                pending = self._value_row(row, last, profile)
                if identity != self._policy.identity:
                    raise RuntimeError("Synchronize the policy replica between rollouts")
                if last:
                    with timing("buffer"):
                        buffer.add(pending, identity)
            if completed := transition.completed_slots:
                with timing("environment"):
                    self.reset_slots(completed)
        return buffer

    def _value_row(self, row: RolloutStep, last: bool, profile: Profile | None) -> RolloutStep:
        """Evaluate true boundary observations and defer ordinary successors one tick."""
        if row.values is None:
            raise ValueError("The actor-critic policy must return current values")
        timing = profile or nullcontext
        with timing("bootstrap"):
            next_values = torch.zeros_like(row.values)
            needed = ~row.terminated if last else row.truncated
            if bool(needed.any()):
                next_values[needed] = self._policy.predict_values(
                    row.next_observations[needed], profile=profile
                )
        return replace(row, next_values=next_values)
