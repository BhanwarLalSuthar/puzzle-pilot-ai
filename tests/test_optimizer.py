"""Configuration validation and AdamW parameter coverage."""

from pathlib import Path

import pytest
from torch import nn

from puzzle_pilot.models import PuzzlePolicyNetwork
from puzzle_pilot.training import SupervisedConfig, make_adamw


def test_default_training_config_and_optimizer_groups() -> None:
    path = Path(__file__).resolve().parents[1] / "configs/training/supervised_v1.json"
    config = SupervisedConfig.load(path)
    assert config == SupervisedConfig()
    model = PuzzlePolicyNetwork()
    optimizer = make_adamw(model, config)
    decay, excluded = optimizer.param_groups
    assert decay["weight_decay"] == 0.0001 and excluded["weight_decay"] == 0
    assert decay["lr"] == 0.001 and decay["betas"] == (0.9, 0.999) and decay["eps"] == 1e-8
    expected = {id(layer.weight) for layer in model.modules() if isinstance(layer, nn.Conv2d)}
    assert {id(p) for p in decay["params"]} == expected
    flat = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(flat) == len(set(flat)) == 29
    assert set(flat) == {id(p) for p in model.parameters() if p.requires_grad}


@pytest.mark.parametrize(
    "changes",
    [
        {"batch_size": 0},
        {"batch_size": True},
        {"learning_rate": -1},
        {"learning_rate": float("nan")},
        {"weight_decay": -1},
        {"max_gradient_norm": 0},
        {"max_gradient_norm": float("inf")},
        {"betas": [1, 0.9]},
        {"epsilon": 0},
        {"optimizer": "SGD"},
        {"precision": "fp16"},
    ],
)
def test_invalid_supervised_config(changes: dict) -> None:
    with pytest.raises(ValueError):
        SupervisedConfig(**changes)
