"""Validated configuration for the spatial policy."""

import json
from dataclasses import dataclass
from pathlib import Path

from puzzle_pilot.data.encoding import FEATURE_SCHEMA_VERSION, FeatureChannel


def validate_groups(channels: int, groups: int) -> None:
    """Require a positive number of equally sized channel groups."""
    if type(channels) is not int or channels < 1:
        raise ValueError("Hidden channels must be a positive integer")
    if type(groups) is not int or groups < 1 or channels % groups:
        raise ValueError("GroupNorm groups must be positive and divide hidden channels")


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """Feature schema and layer settings for PuzzlePilot-Net V1."""

    name: str = "PuzzlePilot-Net V1"
    input_channels: int = 10
    hidden_channels: int = 64
    residual_blocks: int = 4
    kernel_size: int = 3
    padding: int = 1
    groups: int = 8
    activation: str = "relu"
    output_channels: int = 1
    dropout: bool = False
    precision: str = "float32"
    seed: int = 42
    feature_schema_version: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Model name must be nonempty")
        validate_groups(self.hidden_channels, self.groups)
        if type(self.residual_blocks) is not int or self.residual_blocks < 1:
            raise ValueError("residual_blocks must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        fixed = {
            "input_channels": len(FeatureChannel),
            "kernel_size": 3,
            "padding": 1,
            "activation": "relu",
            "output_channels": 1,
            "dropout": False,
            "precision": "float32",
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
        }
        for field, expected in fixed.items():
            value = getattr(self, field)
            if type(value) is not type(expected) or value != expected:
                raise ValueError(f"{field} must be {expected!r} for this architecture")

    @classmethod
    def load(cls, path: Path) -> PolicyConfig:
        """Read model settings from UTF-8 JSON, applying defaults to omitted fields."""
        settings = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError("Expected a JSON object for model settings")
        return cls(**settings)
