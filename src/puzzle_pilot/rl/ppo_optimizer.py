"""One disjoint Adam parameter set and fail-fast clipped updates."""

import torch
from torch import Tensor
from torch.optim import Adam

from puzzle_pilot.models import PuzzleActorCritic

from .ppo_config import PPOConfig


def make_optimizer(model: PuzzleActorCritic, config: PPOConfig) -> Adam:
    params = [p for group in model.parameter_groups().values() for p in group]
    if len(params) != len(set(params)) or set(params) != set(model.parameters()):
        raise ValueError("Expected disjoint and exhaustive parameter groups")
    if config.policy_learning_rate is not None:
        params = [
            {
                "name": name,
                "params": group,
                "lr": config.learning_rate
                if name == "critic_head"
                else config.policy_learning_rate,
            }
            for name, group in model.parameter_groups().items()
        ]
    return Adam(params, lr=config.learning_rate, eps=config.optimizer_epsilon)


def gradient_vector(params: tuple) -> Tensor:
    """Return an empty vector when the objective has no path to a module."""
    parts = [p.grad.flatten() for p in params if p.grad is not None]
    return torch.cat(parts) if parts else params[0].new_empty(0)


@torch.no_grad()
def parameter_changes(model: PuzzleActorCritic, original: PuzzleActorCritic) -> dict[str, float]:
    old = original.parameter_groups()
    return {
        name: torch.cat([(p - q).flatten() for p, q in zip(group, old[name], strict=True)])
        .norm()
        .item()
        for name, group in model.parameter_groups().items()
    }


def step(model: PuzzleActorCritic, optimizer: Adam, loss: Tensor, limit: float) -> dict[str, float]:
    """Reject nonfinite losses or gradients before touching Adam state."""
    optimizer.zero_grad(set_to_none=True)
    if loss.ndim or not torch.isfinite(loss):
        raise FloatingPointError("Expected a finite scalar loss")
    loss.backward()
    norms = {
        name: gradient_vector(group).norm().item()
        for name, group in model.parameter_groups().items()
    }
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
    optimizer.step()
    if not torch.isfinite(torch.cat([p.detach().flatten() for p in model.parameters()])).all():
        raise FloatingPointError("Nonfinite parameters after Adam step. Discard this run.")
    return {"gradient_norm": norm.item(), **{f"grad_{k}": v for k, v in norms.items()}}
