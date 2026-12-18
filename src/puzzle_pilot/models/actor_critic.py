"""A spatial actor and board-size-independent value head on a shared trunk."""

import json
from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .config import PolicyConfig
from .policy_network import PuzzlePolicyNetwork


@dataclass(frozen=True, slots=True)
class ActorCriticConfig:
    """Reuse the supervised architecture and seed a separate value head."""

    actor: PolicyConfig = field(default_factory=PolicyConfig)
    critic_hidden: int = 64
    critic_seed: int = 43

    def __post_init__(self) -> None:
        if not isinstance(self.actor, PolicyConfig):
            raise TypeError("actor must be a PolicyConfig")
        if type(self.critic_hidden) is not int or self.critic_hidden < 1:
            raise ValueError("critic_hidden must be a positive integer")
        if type(self.critic_seed) is not int or not 0 <= self.critic_seed < 2**63:
            raise ValueError("critic_seed must be a nonnegative signed 64-bit integer")

    @classmethod
    def from_dict(cls, config: dict) -> ActorCriticConfig:
        if not isinstance(config, dict):
            raise ValueError("Expected an Actor-Critic configuration object")
        return cls(**(config | {"actor": PolicyConfig(**config.get("actor", {}))}))

    @classmethod
    def load(cls, path: Path) -> ActorCriticConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


class ValueHead(nn.Module):
    """Globally pool shared features and predict one unconstrained scalar per board."""

    def __init__(self, channels: int, hidden: int, seed: int) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.hidden = nn.Linear(2 * channels, hidden, device="cpu", dtype=torch.float32)
            self.output = nn.Linear(hidden, 1, device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.kaiming_normal_(self.hidden.weight, nonlinearity="relu", generator=generator)
        nn.init.zeros_(self.hidden.bias)
        nn.init.normal_(self.output.weight, std=0.01 / sqrt(hidden), generator=generator)
        nn.init.zeros_(self.output.bias)

    def forward(self, shared: Tensor) -> Tensor:
        # These reductions are adaptive average/max pooling to one spatial cell.
        spatial = shared.flatten(2)
        summary = torch.cat((spatial.mean(-1), spatial.max(-1).values), dim=1)
        return self.output(self.hidden(summary).relu()).squeeze(-1)


class ActionValue(NamedTuple):
    actions: Tensor
    log_probs: Tensor
    entropy: Tensor
    values: Tensor


class PuzzleActorCritic(nn.Module):
    """Reuse the spatial policy and add a trainable critic over the same features."""

    def __init__(
        self, config: ActorCriticConfig | None = None, *, _actor: PuzzlePolicyNetwork | None = None
    ) -> None:
        super().__init__()
        self.config = config if config is not None else ActorCriticConfig()
        self.actor = _actor if _actor is not None else PuzzlePolicyNetwork(self.config.actor)
        self.critic = ValueHead(
            self.config.actor.hidden_channels, self.config.critic_hidden, self.config.critic_seed
        )
        self.initialization_mode = "random"
        self.actor_source_fingerprint: str | None = None

    def forward_features(self, observations: Tensor) -> Tensor:
        return self.actor.forward_features(observations)

    def actor_logits(self, observations: Tensor) -> Tensor:
        return self.actor(observations)

    def value(self, observations: Tensor) -> Tensor:
        return self.critic(self.forward_features(observations))

    def forward(
        self, observations: Tensor, *, detach_critic: bool = False
    ) -> tuple[Tensor, Tensor]:
        shared = self.forward_features(observations)
        return self.actor.head(shared).flatten(1), self.critic(
            shared.detach() if detach_critic else shared
        )

    def get_action_and_value(
        self,
        observations: Tensor,
        legal_action_masks: Tensor,
        actions: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> ActionValue:
        """Sample or differentiably reevaluate legal actions with the same forward pass."""
        from puzzle_pilot.rl.distributions import MaskedCategorical

        logits, values = self(observations)
        dist = MaskedCategorical(logits, legal_action_masks)
        if actions is None:
            actions = dist.sample(generator)
            log_probs = dist.log_probs.gather(1, actions[:, None]).squeeze(1)
        else:
            log_probs = dist.log_prob(actions)
        return ActionValue(actions, log_probs, dist.entropy(), values)

    def greedy_actions(self, observations: Tensor, legal_action_masks: Tensor) -> Tensor:
        """Evaluate the actor deterministically, without consulting the critic."""
        from .masking import greedy_action

        return greedy_action(self.actor_logits(observations), legal_action_masks)

    def parameter_groups(self) -> dict[str, tuple[nn.Parameter, ...]]:
        """Expose three disjoint groups for diagnostics and future training."""
        return {
            "backbone": (*self.actor.stem.parameters(), *self.actor.trunk.parameters()),
            "actor_head": tuple(self.actor.head.parameters()),
            "critic_head": tuple(self.critic.parameters()),
        }

    def parameter_counts(self) -> dict[str, int]:
        counts = {
            name: sum(p.numel() for p in group) for name, group in self.parameter_groups().items()
        }
        return counts | {"total": sum(p.numel() for p in self.parameters())}

    def parameter_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())
