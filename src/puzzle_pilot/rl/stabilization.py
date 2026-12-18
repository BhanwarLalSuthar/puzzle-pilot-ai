"""Matched Phase 7E.1 rollouts, isolated value fitting and validation."""

from dataclasses import asdict
from statistics import mean

import torch
from torch import Tensor

from puzzle_pilot.models import PuzzleActorCritic

from .actor_critic_policy import ActorCriticRolloutPolicy
from .diagnostics import make_collector, scheduled_collection
from .distributions import MaskedCategorical
from .ppo_config import PPOConfig
from .ppo_diagnostics import PROVENANCE, rollout_digest
from .ppo_metrics import evaluate, exact_kl, predict
from .ppo_optimizer import parameter_changes, step
from .ppo_trainer import minibatches, prepare, timestamp
from .puzzle_source import PuzzleSource

SEEDS = (42, 43, 44)
EVAL = (701, 702, 703)
CYCLES = 10
ARMS = {"PPO-A": 3e-5, "PPO-B": 1e-5, "PPO-C": 3e-5}


def config(arm: str, seed: int) -> PPOConfig:
    return PPOConfig(seed=seed, optimization_device="cuda", policy_learning_rate=ARMS[arm])


def legacy_settings(cfg: PPOConfig) -> dict:
    """Keep the Phase 7E.1 frozen protocol compatible with its original schema."""
    return {
        k: v
        for k, v in asdict(cfg).items()
        if k not in ("reference_kl_coefficient", "detach_critic")
    }


def protocol() -> dict:
    return dict(
        provenance=PROVENANCE,
        settings={a: [legacy_settings(config(a, s)) for s in SEEDS] for a in ARMS},
        cycles=CYCLES,
        size=6,
        training="v1.0 train only, sparse default",
        validation="v1.0 validation greedy sizes 4-8 endpoints, 6 every cycle",
        streams="seed + offsets: PPO actions 0, environments 1000, shuffle 2000, "
        "preliminary actions/env 3000/4000, diagnostic 5000/6000, warm shuffle 7000",
        stochastic_seeds=list(EVAL),
        preliminary=2048,
        diagnostic=2048,
        warmup="PPO-C only, four shuffled passes of 0.5 MSE on fixed GAE targets, "
        "critic Adam, clip 0.5",
        primary="mean final greedy 6x6 across seeds",
        reference=0.86,
        regressive_below=0.84,
        secondary="stochastic solve and return, overall greedy, worst seed, critic MSE, "
        "fixed original greedy validation path KL and agreement, cycles 8-10 mean",
        preference="preserve supervised performance and improve stochastic return; "
        "no automatic promotion",
        bootstrap="paired final 6x6 puzzle percentile 95%, retain all seeds, 10000 draws",
        bootstrap_seed=7101,
    )


def preliminary(
    model: PuzzleActorCritic, source: PuzzleSource, cfg: PPOConfig, offset: int
) -> tuple[dict, dict]:
    """Collect once outside the joint trainer and retain only detached tensors."""
    if source.split not in (None, "train") or offset not in (3000, 5000):
        raise ValueError("Invalid preliminary source or stream")
    start = timestamp(cfg.device)
    policy = ActorCriticRolloutPolicy(model, seed=cfg.seed + offset)
    collector = make_collector(source, policy, cfg.num_envs, cfg.seed + offset + 1000)
    buffer = collector.collect(cfg.rollout_horizon)
    collector.vector.close()
    data, _ = prepare(buffer, cfg)
    return data, dict(
        seconds=timestamp(cfg.device) - start,
        digest=rollout_digest(buffer),
        transitions=cfg.transitions,
    )


@torch.no_grad()
def snapshot(model: PuzzleActorCritic, data: dict, cfg: PPOConfig) -> tuple[Tensor, ...]:
    logits, _ = predict(model, data, cfg.minibatch_size)
    dist = MaskedCategorical(logits, data["action_masks"])
    return logits, dist.probabilities, dist.greedy()


def warmup(
    model: PuzzleActorCritic, cfg: PPOConfig, fit: dict, diagnostic: dict, enabled: bool
) -> dict:
    """Keep the actor frozen even along the value gradient path."""
    datasets = {"fit": fit, "independent": diagnostic}
    if fit is diagnostic or any(d["targets"].requires_grad for d in datasets.values()):
        raise ValueError("Require independent detached targets")
    before = snapshot(model, fit, cfg)

    def scores():
        return {
            k: (predict(model, d, cfg.minibatch_size)[1] - d["targets"]).square().mean().item()
            for k, d in datasets.items()
        }

    initial = scores()
    steps = []
    start = timestamp(cfg.device)
    if enabled:
        model.zero_grad(set_to_none=True)
        model.actor.requires_grad_(False)
        try:
            adam = torch.optim.Adam(
                model.critic.parameters(), lr=cfg.learning_rate, eps=cfg.optimizer_epsilon
            )
            rng = torch.Generator().manual_seed(cfg.seed + 7000)
            for _ in range(4):
                for idx in minibatches(cfg, rng):
                    error = model.value(fit["observations"][idx]) - fit["targets"][idx]
                    steps.append(
                        step(
                            model,
                            adam,
                            cfg.value_coefficient * error.square().mean(),
                            cfg.max_gradient_norm,
                        )
                    )
        finally:
            model.actor.requires_grad_(True)
            model.zero_grad(set_to_none=True)
    seconds = timestamp(cfg.device) - start
    if not all(torch.equal(a, b) for a, b in zip(before, snapshot(model, fit, cfg), strict=True)):
        raise RuntimeError("Warm-up changed actor")
    return dict(
        before=initial,
        after=scores(),
        steps=len(steps),
        seconds=seconds,
        gradients=steps,
        actor_exact=True,
    )


@torch.no_grad()
def drift(model: PuzzleActorCritic, original: PuzzleActorCritic, fixed: dict) -> dict:
    delta = parameter_changes(model, original)
    for k, group in original.parameter_groups().items():
        delta[k] /= torch.cat([p.flatten() for p in group]).norm().item()
    old, _ = predict(original, fixed, 128)
    new, _ = predict(model, fixed, 128)
    mask = fixed["action_masks"]
    same = MaskedCategorical(old, mask).greedy() == MaskedCategorical(new, mask).greedy()
    return dict(
        relative=delta,
        kl=exact_kl(old, new, mask).mean().item(),
        agreement=same.float().mean().item(),
        states=len(old),
    )


def episodes(
    model: PuzzleActorCritic, source: PuzzleSource, seed: int | None, capture: list | None = None
) -> list:
    """Each schedule gets private environments and a private sampling stream."""
    with torch.random.fork_rng(devices=[]):
        policy = ActorCriticRolloutPolicy(model, seed=seed or 0, stochastic=seed is not None)
        collector = make_collector(source, policy, 32, seed or 0)

        def observe(t, _):
            if capture is not None:
                capture.append(t.buffer_row())

        return scheduled_collection(collector, source.puzzle_indices, on_step=observe)["episodes"]


def validation(model: PuzzleActorCritic, full: bool) -> dict:
    source = PuzzleSource.from_dataset(6, "validation")
    greedy = {
        str(n): episodes(model, PuzzleSource.from_dataset(n, "validation"), None)
        for n in (range(4, 9) if full else [6])
    }
    stochastic = {str(s): episodes(model, source, s) for s in EVAL}
    if sum(map(len, greedy.values())) != (500 if full else 100):
        raise ValueError("Validation schedule mismatch")

    def summary(rows):
        if not rows or any(e["end_reason"] not in ("dead_end", "solved") for e in rows):
            raise ValueError("Incomplete validation")
        return dict(
            rate=mean(int(e["end_reason"] == "solved") for e in rows),
            reward=mean(e["total_reward"] for e in rows),
            length=mean(e["length"] for e in rows),
            dead_end=mean(int(e["end_reason"] == "dead_end") for e in rows),
        )

    return dict(
        greedy=greedy,
        stochastic=stochastic,
        greedy6=summary(greedy["6"]),
        sampled6=summary(sum(stochastic.values(), [])),
        sizes={k: summary(v)["rate"] for k, v in greedy.items()},
    )


def fixed_states(original: PuzzleActorCritic) -> dict:
    rows = []
    outcomes = episodes(original, PuzzleSource.from_dataset(6, "validation"), None, rows)
    if len(outcomes) != 100 or sum(e["end_reason"] == "solved" for e in outcomes) != 86:
        raise ValueError("Frozen validation mismatch")
    return {
        k: torch.cat([getattr(t, k) for t in rows]).to(next(original.parameters()).device)
        for k in ("observations", "action_masks")
    }


def baseline_metrics(model: PuzzleActorCritic, diagnostic: dict, cfg: PPOConfig) -> dict:
    return evaluate(model, diagnostic, snapshot(model, diagnostic, cfg)[0], cfg)
