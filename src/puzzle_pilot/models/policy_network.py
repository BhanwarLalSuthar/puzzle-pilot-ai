"""Fully convolutional policy logits in the engine's row-major action order."""

import torch
from torch import Tensor, nn

from .blocks import ResidualBlock
from .config import PolicyConfig
from .initialization import initialize_policy


class PuzzlePolicyNetwork(nn.Module):
    """Create a randomly initialized policy from a seed and network settings."""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        super().__init__()
        config = config if config is not None else PolicyConfig()
        self.config = config
        channels = config.hidden_channels
        # Module constructors also initialize CPU weights before our explicit pass.
        with torch.random.fork_rng(devices=[]):
            self.stem = nn.Sequential(
                nn.Conv2d(
                    config.input_channels,
                    channels,
                    config.kernel_size,
                    padding=config.padding,
                    bias=False,
                    device="cpu",
                    dtype=torch.float32,
                ),
                nn.GroupNorm(config.groups, channels, device="cpu", dtype=torch.float32),
                nn.ReLU(),
            )
            self.trunk = nn.Sequential(
                *(ResidualBlock(channels, config.groups) for _ in range(config.residual_blocks))
            )
            self.head = nn.Conv2d(
                channels,
                config.output_channels,
                1,
                bias=True,
                device="cpu",
                dtype=torch.float32,
            )
        initialize_policy(self.stem, self.trunk, self.head, config.seed)

    def forward(self, features: Tensor) -> Tensor:
        """Map a float32 batch of square board observations to raw cell logits."""
        return self.head(self.forward_features(features)).flatten(1)

    def forward_features(self, features: Tensor) -> Tensor:
        """Encode observable boards with the original shared convolutional layers."""
        if not isinstance(features, Tensor):
            raise TypeError("features must be a torch.Tensor")
        if (
            features.ndim != 4
            or features.shape[0] < 1
            or features.shape[1] != self.config.input_channels
            or features.shape[2] < 4
            or features.shape[2] != features.shape[3]
        ):
            raise ValueError("Expected features shaped (B, 10, N, N) with B >= 1 and N >= 4")
        if features.dtype != torch.float32:
            raise TypeError("features must have dtype float32")
        if features.device != self.head.weight.device:
            raise ValueError("features and model must be on the same device")
        return self.trunk(self.stem(features))

    def trainable_parameter_count(self) -> int:
        """Return the number of registered trainable scalars."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_breakdown(self) -> dict[str, int]:
        """Count each convolution and normalization layer with trainable scalars."""
        counts = {}
        for name, layer in self.named_modules():
            count = sum(p.numel() for p in layer.parameters(recurse=False) if p.requires_grad)
            if count:
                counts[name] = count
        return counts

    def parameter_bytes(self) -> int:
        """Return storage for model parameters, independent of activation memory."""
        return sum(p.numel() * p.element_size() for p in self.parameters())
