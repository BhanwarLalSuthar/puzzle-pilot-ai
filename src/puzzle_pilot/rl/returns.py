"""Discounted targets that respect natural, external and rollout boundaries."""

import math

import torch
from torch import Tensor


def discounted_returns(
    rewards: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    *,
    gamma: float = 1.0,
    truncation_values: Tensor | None = None,
    horizon_values: Tensor | None = None,
) -> Tensor:
    """Compute time-major returns with explicit values for every live boundary.

    Supply (T, B) final-state values for truncated rows and (B,) next-state
    values for live final rows. Only the required entries are read.
    """
    if (
        rewards.ndim != 2
        or not all(rewards.shape)
        or not rewards.is_floating_point()
        or not math.isfinite(gamma)
        or not 0 <= gamma <= 1
    ):
        raise ValueError("Expected nonempty (T, B) floating rewards and gamma in [0, 1]")
    for flag in (terminated, truncated):
        if flag.shape != rewards.shape or flag.dtype != torch.bool or flag.device != rewards.device:
            raise ValueError("Boundary flags must be Boolean and match rewards")
    if bool((terminated & truncated).any()) or not bool(torch.isfinite(rewards).all()):
        raise ValueError("Conflicting boundary flags or nonfinite rewards")
    live = ~(terminated[-1] | truncated[-1])
    for values, required, label in (
        (truncation_values, truncated, "truncation"),
        (horizon_values, live, "horizon"),
    ):
        if values is None:
            if bool(required.any()):
                raise ValueError(f"Provide explicit {label} bootstrap values")
        elif (
            values.shape != required.shape
            or values.device != rewards.device
            or values.dtype != rewards.dtype
            or not bool(torch.isfinite(values[required]).all())
        ):
            raise ValueError(f"Malformed {label} bootstrap values")
    continuing = torch.zeros_like(rewards[0])
    if horizon_values is not None:
        continuing = torch.where(live, horizon_values, continuing)
    results = []
    for t in reversed(range(len(rewards))):
        continuation = continuing.masked_fill(terminated[t], 0)
        if truncation_values is not None:
            continuation = torch.where(truncated[t], truncation_values[t], continuation)
        continuing = rewards[t] + gamma * continuation
        results.append(continuing)
    return torch.stack(list(reversed(results)))
