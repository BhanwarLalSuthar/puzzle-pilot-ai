"""Explicit initialization for the ReLU trunk and linear logits."""

import torch
from torch import nn


def initialize_policy(stem: nn.Module, trunk: nn.Module, head: nn.Conv2d, seed: int) -> None:
    """Initialize CPU weights with a local random stream."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    for part in (stem, trunk):
        for layer in part.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_in", nonlinearity="relu", generator=rng
                )
            elif isinstance(layer, nn.GroupNorm):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
    # Unit gain suits a linear readout with no following ReLU.
    nn.init.xavier_uniform_(head.weight, gain=1.0, generator=rng)
    nn.init.zeros_(head.bias)
