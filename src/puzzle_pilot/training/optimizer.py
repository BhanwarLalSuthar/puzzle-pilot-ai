"""AdamW parameter groups for convolution kernels and affine parameters."""

from torch import nn
from torch.optim import AdamW

from .config import SupervisedConfig


def make_adamw(model: nn.Module, config: SupervisedConfig) -> AdamW:
    """Assign decay to convolution kernels and exclude biases and normalization."""
    weights = {id(layer.weight) for layer in model.modules() if isinstance(layer, nn.Conv2d)}
    decay, no_decay = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            group = decay if id(parameter) in weights else no_decay
            group.append(parameter)
    if not decay and not no_decay:
        raise ValueError("AdamW requires at least one trainable parameter")
    return AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay, "name": "convolution_weights"},
            {"params": no_decay, "weight_decay": 0.0, "name": "biases_and_normalization"},
        ],
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.epsilon,
    )
