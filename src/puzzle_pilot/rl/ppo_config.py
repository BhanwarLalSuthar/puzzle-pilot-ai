"""Settings for one bounded on-policy optimization cycle."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch


def finite(value: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class PPOConfig:
    """The value coefficient multiplies full mean squared error."""

    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    learning_rate: float = 0.00003
    optimizer: str = "Adam"
    optimizer_epsilon: float = 0.00001
    max_gradient_norm: float = 0.5
    target_kl: float | None = 0.02
    ppo_epochs: int = 4
    minibatch_size: int = 128
    num_envs: int = 32
    rollout_horizon: int = 64
    normalize_advantages: bool = True
    normalization_epsilon: float = 1e-8
    value_clipping: bool = False
    seed: int = 42
    precision: str = "float32"
    collection_device: str = "cpu"
    optimization_device: str = "auto"
    policy_learning_rate: float | None = None
    reference_kl_coefficient: float = 0.0
    detach_critic: bool = False

    def __post_init__(self) -> None:
        for name in ("ppo_epochs", "minibatch_size", "num_envs", "rollout_horizon"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.transitions % self.minibatch_size:
            raise ValueError("Minibatch size must divide the complete rollout")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("Invalid seed")
        for value in (self.gamma, self.gae_lambda):
            if not finite(value) or not 0 <= value <= 1:
                raise ValueError("gamma and gae_lambda must lie in [0, 1]")
        if not finite(self.clip_epsilon) or not 0 < self.clip_epsilon < 1:
            raise ValueError("clip_epsilon must lie in (0, 1)")
        for value in (
            self.value_coefficient,
            self.entropy_coefficient,
            self.reference_kl_coefficient,
        ):
            if not finite(value) or value < 0:
                raise ValueError("Loss coefficients must be finite and nonnegative")
        for name in (
            "learning_rate",
            "policy_learning_rate",
            "max_gradient_norm",
            "optimizer_epsilon",
            "normalization_epsilon",
            "target_kl",
        ):
            value = getattr(self, name)
            if name in ("target_kl", "policy_learning_rate") and value is None:
                continue
            if not finite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if (
            type(self.detach_critic) is not bool
            or type(self.normalize_advantages) is not bool
            or type(self.value_clipping) is not bool
        ):
            raise ValueError("Expected Boolean options")
        if self.optimizer != "Adam" or self.precision != "float32":
            raise ValueError("Diagnostic PPO supports FP32 Adam")
        if self.collection_device not in ("cpu", "cuda") or self.optimization_device not in (
            "auto",
            "cpu",
            "cuda",
        ):
            raise ValueError("Unknown device")

    @property
    def transitions(self) -> int:
        return self.rollout_horizon * self.num_envs

    @property
    def device(self) -> str:
        if self.optimization_device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.optimization_device

    @classmethod
    def load(cls, path: Path) -> PPOConfig:
        return cls(**json.loads(path.read_text(encoding="utf-8")))
