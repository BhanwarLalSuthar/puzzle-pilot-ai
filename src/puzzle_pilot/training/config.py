"""Validated FP32 supervised update settings."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SupervisedConfig:
    """Model update and loader settings for supervised diagnostics."""

    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "AdamW"
    betas: tuple[float, float] = (0.9, 0.999)
    epsilon: float = 1e-8
    max_gradient_norm: float = 1.0
    precision: str = "float32"
    num_workers: int = 0
    pin_memory: bool = False

    def __post_init__(self) -> None:
        for name, minimum in (("seed", 0), ("batch_size", 1), ("num_workers", 0)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.seed >= 2**64:
            raise ValueError("seed must fit in an unsigned 64-bit integer")
        for name in ("learning_rate", "epsilon", "weight_decay", "max_gradient_norm"):
            value = getattr(self, name)
            if (
                type(value) not in (float, int)
                or not isfinite(value)
                or value < 0
                or (value == 0 and name != "weight_decay")
            ):
                raise ValueError(f"{name} must be finite and valid (positive, or zero for decay)")
        if (
            not isinstance(self.betas, (tuple, list))
            or len(self.betas) != 2
            or any(type(b) not in (float, int) or not 0 <= b < 1 for b in self.betas)
        ):
            raise ValueError("betas must contain two values in [0, 1)")
        object.__setattr__(self, "betas", tuple(self.betas))
        if self.optimizer != "AdamW" or self.precision != "float32":
            raise ValueError("Supervised V1 supports AdamW and float32")
        if type(self.pin_memory) is not bool:
            raise ValueError("pin_memory must be boolean")

    @classmethod
    def load(cls, path: Path) -> SupervisedConfig:
        """Read settings from a JSON object."""
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Expected a JSON object for training settings")
        return cls(**settings)
