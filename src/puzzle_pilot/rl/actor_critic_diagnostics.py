"""Configuration, gradient checks and untrained value diagnostics for Phase 7C."""

from pathlib import Path
from statistics import fmean, pstdev, pvariance

import torch
from torch import Tensor

from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import ActorCriticConfig, PuzzleActorCritic

from .actor_critic_policy import ActorCriticRolloutPolicy
from .collector import Transition
from .diagnostics import make_collector, matched_schedule, scheduled_collection
from .puzzle_source import SIZES, PuzzleSource

OUTPUT = Path("experiments/phase7c")
CONFIG = Path("configs/models/actor_critic_v1.json")
SEED = 42


def diagnostic_gradients(
    model: PuzzleActorCritic, observations: Tensor, masks: Tensor
) -> dict[str, dict[str, float | None]]:
    """Check isolated and joint gradient paths while preserving parameter tensors."""
    before = model_fingerprint(model)
    actions = masks.int().argmax(dim=1)
    groups = model.parameter_groups()
    result = {}
    try:
        for objective, expected in (
            ("actor", {"backbone", "actor_head"}),
            ("critic", {"backbone", "critic_head"}),
            ("combined", set(groups)),
        ):
            model.zero_grad(set_to_none=True)
            if objective == "critic":
                loss = (model.value(observations) - 0.5).square().mean()
            else:
                step = model.get_action_and_value(observations, masks, actions)
                loss = -step.log_probs.mean()
                if objective == "combined":
                    loss = loss + (step.values - 0.5).square().mean()
            loss.backward()
            norms = {}
            for name, params in groups.items():
                grads = [p.grad for p in params if p.grad is not None]
                if not grads:
                    norms[name] = None
                    continue
                norm = torch.stack([g.norm() for g in grads]).norm().item()
                if len(grads) != len(params) or not all(bool(g.isfinite().all()) for g in grads):
                    raise ValueError(f"Disconnected or nonfinite gradients for {objective}/{name}")
                if norm <= 0:
                    raise ValueError(
                        f"Expected a nonzero aggregate gradient for {objective}/{name}"
                    )
                norms[name] = norm
            if {name for name, value in norms.items() if value is not None} != expected:
                raise ValueError(f"Unexpected gradient connectivity for {objective}")
            result[objective] = norms
    finally:
        model.zero_grad(set_to_none=True)
    if before != model_fingerprint(model):
        raise ValueError("Diagnostic backward changed model weights")
    return result


def _value_summary(values: list[float], targets: list[float], returns: list[float]) -> dict:
    errors = [target - value for target, value in zip(targets, values, strict=True)]
    variance = pvariance(targets)
    return {
        "episodes": len(returns),
        "states": len(values),
        "value_mean": fmean(values),
        "value_std": pstdev(values),
        "value_min": min(values),
        "value_max": max(values),
        "outside_unit_fraction": fmean(abs(v) > 1 for v in values),
        "episode_return_mean": fmean(returns),
        "mse": fmean(e**2 for e in errors),
        "mae": fmean(abs(e) for e in errors),
        "explained_variance": 1 - pvariance(errors) / variance if variance > 0 else None,
    }


def _value_episodes(model: PuzzleActorCritic, size: int, device: str):
    source = PuzzleSource.from_dataset(size, "train")
    schedule = matched_schedule(source, 32, SEED + size)
    policy = ActorCriticRolloutPolicy(model, seed=SEED + size, device=device)
    predicted = {position: [] for position in range(len(schedule))}

    def capture(step: Transition, active: dict[int, int]) -> None:
        for slot, value in zip(step.slots, step.policy.values.tolist(), strict=True):
            predicted[active[slot]].append(value)

    collector = make_collector(source, policy, 8)
    raw = scheduled_collection(collector, schedule, on_step=capture)
    values, targets, returns = [], [], []
    for position, episode in enumerate(raw["episodes"]):
        current = predicted[position]
        if len(current) != episode["length"] or episode["end_reason"] not in ("solved", "dead_end"):
            raise ValueError("Untrained value diagnostics require complete sparse trajectories")
        returns.append(episode["total_reward"])
        values.extend(current)
        targets.extend([episode["total_reward"]] * len(current))
    return values, targets, returns


def value_diagnostics(model: PuzzleActorCritic, device: str) -> dict:
    """Compare untrained predictions with actual completed episode returns."""
    by_size = {}
    values, targets, returns = [], [], []
    for size in SIZES:
        a, b, c = _value_episodes(model, size, device)
        by_size[str(size)] = _value_summary(a, b, c)
        values.extend(a)
        targets.extend(b)
        returns.extend(c)
    return {
        "dataset": "v1.0 train",
        "gamma": 1.0,
        "episodes_per_size": 32,
        "seed_rule": "42 + board size, separately seeded schedule and policy sampler",
        "all": _value_summary(values, targets, returns),
        "by_size": by_size,
    }


def actor_critic_config() -> ActorCriticConfig:
    return ActorCriticConfig.load(CONFIG)
