"""Same-resolution convolutional residual blocks."""

import torch
from torch import Tensor, nn

from .config import validate_groups


class ResidualBlock(nn.Module):
    """Apply two normalized convolutions and a ReLU to the residual sum."""

    def __init__(self, channels: int = 64, groups: int = 8) -> None:
        super().__init__()
        validate_groups(channels, groups)
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            3,
            padding=1,
            bias=False,
            device="cpu",
            dtype=torch.float32,
        )
        self.norm1 = nn.GroupNorm(groups, channels, device="cpu", dtype=torch.float32)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            3,
            padding=1,
            bias=False,
            device="cpu",
            dtype=torch.float32,
        )
        self.norm2 = nn.GroupNorm(groups, channels, device="cpu", dtype=torch.float32)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        residual = self.relu(self.norm1(self.conv1(x)))
        residual = self.norm2(self.conv2(residual))
        return self.relu(x + residual)
