"""Versioned architecture settings."""

from pathlib import Path

import pytest

from puzzle_pilot.models import PolicyConfig


def test_default_model_configuration_file() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/models/puzzlepilot_v1.json"
    assert PolicyConfig.load(path) == PolicyConfig()
    assert PolicyConfig(hidden_channels=24, residual_blocks=2, groups=6).groups == 6


@pytest.mark.parametrize(
    "settings",
    [
        {"input_channels": 9},
        {"output_channels": 2},
        {"hidden_channels": 0},
        {"hidden_channels": True},
        {"groups": 0},
        {"groups": 7},
        {"residual_blocks": 0},
        {"kernel_size": 5},
        {"padding": 0},
        {"seed": -1},
        {"seed": 2**64},
        {"feature_schema_version": 2},
        {"dropout": True},
        {"precision": "float16"},
    ],
)
def test_invalid_configuration(settings: dict) -> None:
    with pytest.raises(ValueError):
        PolicyConfig(**settings)
