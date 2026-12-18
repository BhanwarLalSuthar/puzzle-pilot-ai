"""Bounded on-policy optimization, keeping rollout and optimizer ownership separate."""

from copy import deepcopy
from statistics import mean
from time import perf_counter

import torch
from torch import Tensor

from puzzle_pilot.data.encoding import FeatureChannel
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import PuzzleActorCritic

from .actor_critic_policy import ActorCriticRolloutPolicy
from .advantages import compute_gae, normalize_advantages
from .diagnostics import make_collector
from .distributions import MaskedCategorical
from .ppo_config import PPOConfig
from .ppo_losses import Losses, exact_kl, ppo_loss
from .ppo_metrics import evaluate, loss_metrics, statistics
from .ppo_optimizer import make_optimizer, parameter_changes, step
from .puzzle_source import PuzzleSource
from .rollout_buffer import RolloutBuffer


def timestamp(device: str) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def prepare(buffer: RolloutBuffer, config: PPOConfig) -> tuple[dict[str, Tensor], dict]:
    """Materialize immutable training inputs once, preserving time until after GAE."""
    if (
        not buffer.full
        or not buffer.policy.stochastic
        or buffer.value_fields != (True, True)
        or (buffer.capacity, buffer.num_envs) != (config.rollout_horizon, config.num_envs)
    ):
        raise ValueError("Expected a complete stochastic value rollout of the configured size")
    raw = buffer.tensors()
    obs, legal, actions = raw["observations"], raw["action_masks"], raw["actions"]
    if (
        not torch.equal(obs[:, :, FeatureChannel.LEGAL_PLACEMENTS].flatten(2), legal)
        or not ((actions >= 0) & (actions < legal.size(-1))).all()
        or not legal.gather(2, actions.unsqueeze(-1)).all()
    ):
        raise ValueError("Illegal stored action or mask mismatch")
    start = timestamp(config.device)
    estimates = compute_gae(
        raw["rewards"],
        raw["values"],
        raw["next_values"],
        raw["terminated"],
        raw["truncated"],
        gamma=config.gamma,
        gae_lambda=config.gae_lambda,
    )
    normalized = normalize_advantages(estimates.raw, config.normalization_epsilon)
    raw["advantages"] = normalized if config.normalize_advantages else estimates.raw
    raw["targets"] = estimates.targets
    end = timestamp(config.device)
    keys = (
        "observations",
        "actions",
        "action_masks",
        "old_log_probs",
        "values",
        "advantages",
        "targets",
    )
    data = {k: raw[k].flatten(0, 1).to(config.device) for k in keys}
    transfer = timestamp(config.device) - end
    terminal = raw["terminated"]
    rewards = raw["rewards"][terminal]
    return data, {
        "gae_seconds": end - start,
        "transfer_seconds": transfer,
        "raw_advantages": statistics(estimates.raw),
        "normalized_advantages": statistics(normalized),
        "behavior_entropy": raw["entropy"].mean().item(),
        "behavior_mse": estimates.raw.square().mean().item(),
        "positive": int((rewards > 0).sum()),
        "negative": int((rewards < 0).sum()),
        "episodes": len(rewards),
        "solve_rate": (rewards > 0).float().mean().item() if len(rewards) else None,
        "mean_return": rewards.mean().item() if len(rewards) else None,
    }


def rescore(model: PuzzleActorCritic, batch: dict[str, Tensor], config: PPOConfig) -> Losses:
    logits, values = model(batch["observations"], detach_critic=config.detach_critic)
    masks = batch["action_masks"]
    dist = MaskedCategorical(logits, masks)
    return ppo_loss(
        dist.log_prob(batch["actions"]),
        values,
        dist.entropy(),
        batch["old_log_probs"],
        batch["advantages"],
        batch["targets"],
        batch["values"],
        config,
        exact_kl(logits, batch["reference_logits"], masks).mean()
        if "reference_logits" in batch
        else None,
    )


def minibatches(config: PPOConfig, generator: torch.Generator) -> tuple[Tensor, ...]:
    """One deterministic permutation without replacement, partitioned into equal batches."""
    order = torch.randperm(config.transitions, generator=generator)
    return order.to(config.device).split(config.minibatch_size)


class PPOTrainer:
    """One outstanding rollout per trainer. A failed update invalidates this instance."""

    def __init__(
        self,
        model: PuzzleActorCritic,
        config: PPOConfig,
        source: PuzzleSource,
        *,
        reference_actor: torch.nn.Module | None = None,
        vector_seed: int | None = None,
    ) -> None:
        if source.split not in (None, "train"):
            raise ValueError("PPO training excludes validation layouts")
        if config.reference_kl_coefficient and reference_actor is None:
            raise ValueError("Missing frozen reference")
        if reference_actor is not None and (
            reference_actor.training
            or any(p.requires_grad for p in reference_actor.parameters())
            or set(reference_actor.parameters()).intersection(model.parameters())
        ):
            raise ValueError("Require an independent frozen evaluation policy")
        self.reference_actor = reference_actor
        self.config = config
        self.model = model.to(config.device).train()
        self.optimizer = make_optimizer(self.model, config)
        self.shuffle = torch.Generator().manual_seed(config.seed)
        self.policy = ActorCriticRolloutPolicy(
            model, device=config.collection_device, seed=config.seed
        )
        self.collector = make_collector(
            source,
            self.policy,
            config.num_envs,
            config.seed if vector_seed is None else vector_seed,
        )
        self.version = self.policy.identity.version
        self.completed_rollouts = self.optimizer_steps = 0
        self.pending: RolloutBuffer | None = None
        self.busy = False

    @property
    def environment_steps(self) -> int:
        return self.completed_rollouts * self.config.transitions

    @torch.no_grad()
    def with_reference(self, data: dict[str, Tensor]) -> dict[str, Tensor]:
        """Cache logits alongside the tensors indexed by each minibatch permutation."""
        if self.reference_actor is None:
            return data
        chunks = data["observations"].split(self.config.minibatch_size)
        return data | {"reference_logits": torch.cat([self.reference_actor(x) for x in chunks])}

    def collect(self) -> RolloutBuffer:
        """Synchronize once, then leave the replica fixed until the next collection."""
        if self.busy or self.pending is not None:
            raise RuntimeError("Finish the outstanding rollout before collection")
        self.busy = True
        start = timestamp(self.config.device)
        if self.policy.synchronize(self.model) != self.version:
            raise ValueError("Canonical policy changed outside the trainer")
        ready = timestamp(self.config.device)
        self.pending = self.collector.collect(self.config.rollout_horizon)
        self.collection_seconds = timestamp(self.config.device) - ready
        self.sync_seconds = ready - start
        self.busy = False
        return self.pending

    def update(self, buffer: RolloutBuffer) -> dict:
        """Consume only the current owned rollout and publish the new version on success."""
        if self.busy or buffer is not self.pending or self.pending is None:
            raise ValueError("Stale, foreign or consumed rollout")
        config = self.config
        start = timestamp(config.device)
        if (
            buffer.policy != self.policy.identity
            or buffer.policy.version != self.version
            or self.version != model_fingerprint(self.model)
        ):
            raise ValueError("Stale behavior policy version")
        self.busy = True
        data, row = prepare(buffer, config)
        data = self.with_reference(data)
        original = deepcopy(self.model).eval().requires_grad_(False)
        # Match the actual collection width and device for the categorical reference.
        reference = torch.cat(
            [self.policy.behavior_logits(x) for x in data["observations"].split(config.num_envs)]
        ).to(config.device)
        initial = evaluate(self.model, data, reference, config)
        if initial["max_log_prob_change"] > 1e-4 or initial["max_value_change"] > 1e-4:
            raise ValueError("Behavior scores differ from synchronized model")
        begin = timestamp(config.device)
        history, stopped = self._optimize(data)
        elapsed = timestamp(config.device) - begin
        final = evaluate(self.model, data, reference, config)
        delta = parameter_changes(self.model, original)
        version = model_fingerprint(self.model)
        steps = len(history)
        metrics = {k: mean(item[k] for item in history) for k in history[0] if k != "epoch"}
        self.completed_rollouts += 1
        self.optimizer_steps += steps
        self.version = version
        self.pending = None
        self.busy = False
        return row | {
            "cycle": self.completed_rollouts,
            "behavior_version": buffer.policy.version,
            "policy_version": version,
            "environment_steps": self.environment_steps,
            "optimizer_steps": steps,
            "total_optimizer_steps": self.optimizer_steps,
            "kl_stop": stopped,
            "initial": initial,
            "final": final,
            "change_l2": delta,
            "minibatches": history,
            "means": metrics,
            "sync_seconds": self.sync_seconds,
            "rollout_seconds": self.collection_seconds,
            "optimization_seconds": elapsed,
            "update_seconds": timestamp(config.device) - start,
        }

    def _optimize(self, data: dict[str, Tensor]) -> tuple[list[dict], bool]:
        config = self.config
        history = []
        for epoch in range(config.ppo_epochs):
            for indices in minibatches(config, self.shuffle):
                start = timestamp(config.device)
                batch = {k: t[indices] for k, t in data.items()}
                losses = rescore(self.model, batch, config)
                gradients = step(self.model, self.optimizer, losses.total, config.max_gradient_norm)
                metrics = loss_metrics(losses, config.clip_epsilon)
                # Check the policy that actually resulted from this step, on the same rows.
                with torch.no_grad():
                    diff = rescore(self.model, batch, config).policy.log_ratio.double()
                    kl = (torch.expm1(diff) - diff).mean().item()
                history.append(
                    metrics
                    | gradients
                    | {
                        "epoch": epoch + 1,
                        "post_step_kl": kl,
                        "seconds": timestamp(config.device) - start,
                    }
                )
                if config.target_kl is not None and kl > config.target_kl:
                    return history, True
        return history, False
