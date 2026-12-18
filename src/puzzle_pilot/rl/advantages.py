"""Detached, time-major TD residuals and generalized advantage estimates."""

from typing import NamedTuple

import torch
from torch import Tensor

from .ppo_config import finite


class Estimates(NamedTuple):
    deltas: Tensor
    raw: Tensor
    targets: Tensor


@torch.no_grad()
def td_errors(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    *,
    gamma: float = 1.0,
) -> Tensor:
    """Bootstrap through a time limit using the actual successor, never a reset."""
    if not finite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("Invalid discount")
    if rewards.ndim != 2 or not all(rewards.shape) or not rewards.is_floating_point():
        raise ValueError("Expected nonempty floating (T, B) rewards")
    for t in (values, next_values, terminated, truncated):
        if t.shape != rewards.shape or t.device != rewards.device:
            raise ValueError("Expected matching shapes and devices")
    if (
        terminated.dtype != torch.bool
        or truncated.dtype != torch.bool
        or (terminated & truncated).any()
    ):
        raise ValueError("Expected disjoint Boolean boundary flags")
    for t in (rewards, values, next_values):
        if t.dtype != rewards.dtype or not torch.isfinite(t).all():
            raise ValueError("Expected finite floating values with matching precision")
    delta = rewards + gamma * next_values.masked_fill(terminated, 0) - values
    if not torch.isfinite(delta).all():
        raise FloatingPointError("TD residual overflow")
    return delta


@torch.no_grad()
def compute_gae(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> Estimates:
    """A horizon ends the trace even if its last TD residual bootstraps."""
    if not finite(gae_lambda) or not 0 <= gae_lambda <= 1:
        raise ValueError("Invalid GAE lambda")
    delta = td_errors(rewards, values, next_values, terminated, truncated, gamma=gamma)
    raw = torch.empty_like(delta)
    future = torch.zeros_like(delta[0])
    done = terminated | truncated
    for t in reversed(range(len(delta))):
        future = delta[t] + gamma * gae_lambda * future.masked_fill(done[t], 0)
        raw[t] = future
    targets = raw + values
    if not (torch.isfinite(targets).all() & torch.isfinite(raw).all()):
        raise FloatingPointError("GAE overflow")
    return Estimates(delta, raw, targets)


@torch.no_grad()
def normalize_advantages(raw: Tensor, epsilon: float = 1e-8) -> Tensor:
    """Center once across all slots and times, using the population deviation."""
    if not finite(epsilon) or epsilon <= 0 or not raw.numel() or not raw.is_floating_point():
        raise ValueError("Expected floating advantages and a positive epsilon")
    if not torch.isfinite(raw).all():
        raise ValueError("Nonfinite advantages")
    if raw.amin() == raw.amax():
        return torch.zeros_like(raw)
    work = raw.double()
    return ((work - work.mean()) / (work.std(correction=0) + epsilon)).to(raw.dtype)
