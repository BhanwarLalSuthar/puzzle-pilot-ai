"""Preallocated CPU storage for a single behavior policy's time-major rollout."""

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from puzzle_pilot.data.encoding import FeatureChannel
from puzzle_pilot.environment.rules import is_integer

from .policies import PolicyIdentity
from .puzzle_source import SIZES
from .returns import discounted_returns
from .rewards import EndReason


@dataclass(frozen=True, slots=True)
class RolloutStep:
    observations: Tensor
    actions: Tensor
    action_masks: Tensor
    rewards: Tensor
    old_log_probs: Tensor
    entropy: Tensor
    terminated: Tensor
    truncated: Tensor
    next_observations: Tensor
    next_action_masks: Tensor
    episode_ids: Tensor
    placement_depth: Tensor
    end_reasons: tuple[str | None, ...]
    values: Tensor | None = None
    next_values: Tensor | None = None


class RolloutBuffer:
    """Store detached CPU copies, including the actual post-step observation."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        board_size: int,
        policy: PolicyIdentity,
        *,
        store_values: bool = False,
        store_next_values: bool = False,
    ) -> None:
        if (
            not is_integer(horizon)
            or horizon < 1
            or not is_integer(num_envs)
            or num_envs < 1
            or not is_integer(board_size)
            or board_size not in SIZES
        ):
            raise ValueError("Expected a positive horizon and batch with a supported board size")
        b, n = num_envs, board_size
        obs = (b, len(FeatureChannel), n, n)
        schema = {
            "observations": (obs, torch.float32),
            "actions": ((b,), torch.int64),
            "action_masks": ((b, n * n), torch.bool),
            "rewards": ((b,), torch.float32),
            "old_log_probs": ((b,), torch.float32),
            "entropy": ((b,), torch.float32),
            "terminated": ((b,), torch.bool),
            "truncated": ((b,), torch.bool),
            "next_observations": (obs, torch.float32),
            "next_action_masks": ((b, n * n), torch.bool),
            "episode_ids": ((b,), torch.int64),
            "placement_depth": ((b,), torch.int64),
        }
        if store_values:
            schema["values"] = ((b,), torch.float32)
        if store_next_values:
            if not store_values:
                raise ValueError("Successor values require behavior values")
            schema["next_values"] = ((b,), torch.float32)
        self._storage = {
            name: torch.empty((horizon, *shape), dtype=dtype, device="cpu")
            for name, (shape, dtype) in schema.items()
        }
        self.capacity = horizon
        self.num_envs = b
        self.board_size = n
        self.policy = policy
        self._end_reasons: list[tuple[str | None, ...]] = []

    @property
    def position(self) -> int:
        return len(self._end_reasons)

    @property
    def full(self) -> bool:
        return self.position == self.capacity

    @property
    def tensor_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._storage.values())

    @property
    def value_fields(self) -> tuple[bool, bool]:
        return ("values" in self._storage, "next_values" in self._storage)

    def reset(self) -> None:
        """Invalidate previous rows while retaining the allocated tensors and policy identity."""
        self._end_reasons.clear()

    def add(self, step: RolloutStep, policy: PolicyIdentity) -> None:
        """Validate before publishing a full time slice."""
        if self.full:
            raise OverflowError("Rollout buffer is full")
        if policy != self.policy:
            raise ValueError("Rollout policy identity changed")
        if (step.values is not None, step.next_values is not None) != self.value_fields:
            raise ValueError("Rollout value estimates must be consistently present or absent")
        for field in fields(step):
            if field.name not in self._storage:
                continue
            source, target = getattr(step, field.name), self._storage[field.name]
            if (
                not isinstance(source, Tensor)
                or source.shape != target.shape[1:]
                or source.dtype != target.dtype
            ):
                raise ValueError(f"Malformed rollout field {field.name}")
            if source.device.type != "cpu":
                raise ValueError("Rollout storage expects CPU transition tensors")
        self._validate_end_reasons(step)
        if bool((step.terminated & step.truncated).any()) or not bool(
            ((step.actions >= 0) & (step.actions < self.board_size**2)).all()
        ):
            raise ValueError("Invalid action range or episode boundary flags")
        if not bool(step.action_masks.gather(1, step.actions[:, None]).all()):
            raise ValueError("Rollouts require legal behavior actions")
        for values in (
            step.rewards,
            step.old_log_probs,
            step.entropy,
            step.values,
            step.next_values,
        ):
            if values is not None and not bool(torch.isfinite(values).all()):
                raise ValueError(
                    "Rollout rewards, log probabilities, entropy and values must be finite"
                )
        if step.next_values is not None and bool((step.next_values[step.terminated] != 0).any()):
            raise ValueError("Naturally terminated transitions require zero successor value")
        for name, target in self._storage.items():
            target[self.position].copy_(getattr(step, name).detach())
        self._end_reasons.append(tuple(step.end_reasons))

    def _validate_end_reasons(self, step: RolloutStep) -> None:
        if len(step.end_reasons) != self.num_envs:
            raise ValueError("Provide one end reason per environment")
        terminal = (EndReason.SOLVED, EndReason.DEAD_END, EndReason.ILLEGAL_ACTION)
        for reason, term, trunc in zip(
            step.end_reasons, step.terminated.tolist(), step.truncated.tolist(), strict=True
        ):
            expected = terminal if term else (EndReason.TIME_LIMIT,) if trunc else (None,)
            if reason not in expected:
                raise ValueError("End reasons must agree with the transition flags")

    def tensors(self, device: str = "cpu") -> dict[str, Tensor | None]:
        """Return independent copies of the populated prefix in time-major order."""
        return {"values": None, "next_values": None} | {
            name: values[: self.position].to(device=device, copy=True)
            for name, values in self._storage.items()
        }

    def returns(self, *, gamma: float = 1.0) -> Tensor:
        """Compute discounted targets from the stored final and horizon predictions."""
        stop = slice(self.position)
        successors = self._storage.get("next_values")
        next_values = successors[stop] if successors is not None else None
        return discounted_returns(
            self._storage["rewards"][stop],
            self._storage["terminated"][stop],
            self._storage["truncated"][stop],
            gamma=gamma,
            truncation_values=next_values,
            horizon_values=next_values[-1] if self.position and next_values is not None else None,
        )

    def flatten(self, device: str = "cpu", *, for_training: bool = False) -> dict:
        """Flatten filled rows in time-then-slot order, preserving policy provenance."""
        if for_training and not self.policy.stochastic:
            raise ValueError("Deterministic evaluation trajectories are ineligible for PPO")
        return {
            "policy": self.policy,
            "end_reasons": tuple(reason for batch in self._end_reasons for reason in batch),
            **{
                key: value.flatten(0, 1) if value is not None else None
                for key, value in self.tensors(device).items()
            },
        }
