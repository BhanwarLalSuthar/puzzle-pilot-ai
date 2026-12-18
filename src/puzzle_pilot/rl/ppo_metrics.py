"""Sampled policy change and full categorical comparisons on fixed rollout states."""

import torch
from torch import Tensor

from puzzle_pilot.models import PuzzleActorCritic

from .distributions import MaskedCategorical
from .ppo_config import PPOConfig
from .ppo_losses import Losses, exact_kl, ppo_loss


def statistics(t: Tensor) -> dict[str, float]:
    return dict(
        mean=t.mean().item(), std=t.std(correction=0).item(), min=t.min().item(), max=t.max().item()
    )


@torch.no_grad()
def loss_metrics(losses: Losses, epsilon: float) -> dict[str, float]:
    ratio = losses.policy.ratio
    diff = losses.policy.log_ratio.double()
    return {
        **(
            {"current_to_reference_kl": losses.reference_kl.item()}
            if losses.reference_kl is not None
            else {}
        ),
        "policy_loss": losses.policy.loss.item(),
        "value_loss": losses.value.item(),
        "total_loss": losses.total.item(),
        "entropy": losses.entropy.item(),
        "ratio_mean": ratio.mean().item(),
        "ratio_min": ratio.min().item(),
        "ratio_max": ratio.max().item(),
        "approx_kl": (torch.expm1(diff) - diff).mean().item(),
        "sampled_kl": -diff.mean().item(),
        "clip_fraction": ((ratio < 1 - epsilon) | (ratio > 1 + epsilon)).float().mean().item(),
    }


@torch.no_grad()
def predict(
    model: PuzzleActorCritic, data: dict[str, Tensor], batch_size: int
) -> tuple[Tensor, Tensor]:
    """Bound activation memory while scoring every recorded state."""
    logits, values = zip(*(model(x) for x in data["observations"].split(batch_size)), strict=True)
    return torch.cat(logits), torch.cat(values)


@torch.no_grad()
def evaluate(
    model: PuzzleActorCritic, data: dict[str, Tensor], reference: Tensor, config: PPOConfig
) -> dict:
    """Compare on all rollout states to a frozen snapshot's logits."""
    logits, values = predict(model, data, config.minibatch_size)
    masks = data["action_masks"]
    dist = MaskedCategorical(logits, masks)
    targets = data["targets"]
    logs = dist.log_prob(data["actions"])
    losses = ppo_loss(
        logs,
        values,
        dist.entropy(),
        data["old_log_probs"],
        data["advantages"],
        targets,
        data["values"],
        config,
        exact_kl(logits, data["reference_logits"], masks).mean()
        if "reference_logits" in data
        else None,
    )
    error = targets - values
    variance = targets.var(correction=0)
    agreement = dist.greedy() == MaskedCategorical(reference, masks).greedy()
    return loss_metrics(losses, config.clip_epsilon) | {
        "exact_kl": exact_kl(reference, logits, masks).mean().item(),
        "greedy_agreement": agreement.float().mean().item(),
        "max_logit_change": (logits - reference).abs().max().item(),
        "max_log_prob_change": (logs - data["old_log_probs"]).abs().max().item(),
        "max_value_change": (values - data["values"]).abs().max().item(),
        "value_mean": values.mean().item(),
        "target_mean": targets.mean().item(),
        "mse": error.square().mean().item(),
        "explained_variance": (1 - error.var(correction=0) / variance).item()
        if variance > 0
        else None,
    }
