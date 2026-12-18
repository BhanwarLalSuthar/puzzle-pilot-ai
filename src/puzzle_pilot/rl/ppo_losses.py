"""Differentiable PPO objectives. Only the new policy and critic receive gradients."""

from typing import NamedTuple

import torch
from torch import Tensor

from .distributions import MaskedCategorical
from .ppo_config import PPOConfig, finite


class PolicyTerms(NamedTuple):
    loss: Tensor
    objective: Tensor
    ratio: Tensor
    log_ratio: Tensor


class Losses(NamedTuple):
    total: Tensor
    policy: PolicyTerms
    value: Tensor
    entropy: Tensor
    reference_kl: Tensor | None = None


def exact_kl(old: Tensor, new: Tensor, masks: Tensor) -> Tensor:
    """KL(first || detached second) in nats. Accumulate over legal support in FP64."""
    p = MaskedCategorical(old.double(), masks)
    q = MaskedCategorical(new.detach().double(), masks)
    log_p = p.log_probs.masked_fill(~masks, 0)
    log_q = q.log_probs.masked_fill(~masks, 0)
    return (p.probabilities * (log_p - log_q)).sum(1)


def _vectors(first: Tensor, *others: Tensor) -> None:
    if (
        first.ndim != 1
        or not first.numel()
        or not first.is_floating_point()
        or any(
            t.shape != first.shape or t.device != first.device or t.dtype != first.dtype
            for t in others
        )
    ):
        raise ValueError("Expected matching floating (B,) vectors on one device")


def clipped_policy(
    new_log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor, epsilon: float = 0.2
) -> PolicyTerms:
    """Maximize the pessimistic surrogate by minimizing its negative."""
    _vectors(new_log_probs, old_log_probs, advantages)
    if not finite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("Expected a clip radius in (0,1)")
    log_ratio = new_log_probs - old_log_probs.detach()
    ratio = log_ratio.exp()
    adv = advantages.detach()
    objective = torch.minimum(ratio * adv, ratio.clamp(1 - epsilon, 1 + epsilon) * adv)
    loss = -objective.mean()
    if not (torch.isfinite(log_ratio).all() & torch.isfinite(ratio).all() & torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite PPO ratio or objective")
    return PolicyTerms(loss, objective, ratio, log_ratio)


def value_loss(
    predictions: Tensor, targets: Tensor, *, old_values: Tensor | None = None, epsilon: float = 0.2
) -> Tensor:
    """Full MSE, optionally taking the worse error after limiting prediction drift."""
    _vectors(predictions, targets)
    targets = targets.detach()
    errors = (predictions - targets).square()
    if old_values is not None:
        _vectors(predictions, old_values)
        if not finite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid value clip radius")
        old = old_values.detach()
        clipped = old + (predictions - old).clamp(-epsilon, epsilon)
        errors = torch.maximum(errors, (clipped - targets).square())
    loss = errors.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite critic loss")
    return loss


def ppo_loss(
    log_probs: Tensor,
    values: Tensor,
    entropy: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    targets: Tensor,
    old_values: Tensor,
    config: PPOConfig,
    reference_kl: Tensor | None = None,
) -> Losses:
    _vectors(log_probs, values, entropy, old_values)
    policy = clipped_policy(log_probs, old_log_probs, advantages, config.clip_epsilon)
    critic = value_loss(
        values,
        targets,
        old_values=old_values if config.value_clipping else None,
        epsilon=config.clip_epsilon,
    )
    bonus = entropy.mean()
    total = policy.loss + config.value_coefficient * critic - config.entropy_coefficient * bonus
    if config.reference_kl_coefficient:
        if reference_kl is None:
            raise ValueError("Missing reference KL")
        total = total + config.reference_kl_coefficient * reference_kl
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite combined PPO loss")
    return Losses(total, policy, critic, bonus, reference_kl)
