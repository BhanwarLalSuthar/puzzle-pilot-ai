"""Shape and skip connection behavior."""

import torch

from puzzle_pilot.models import ResidualBlock


def test_residual_zero_branch_leaves_relu_of_skip() -> None:
    block = ResidualBlock(8, 4)
    with torch.no_grad():
        block.conv1.weight.zero_()
        block.conv2.weight.zero_()
    features = torch.linspace(-1, 1, 2 * 8 * 5**2).reshape(2, 8, 5, 5)
    original = features.clone()
    result = block(features)
    assert result.shape == features.shape
    torch.testing.assert_close(result, features.relu(), atol=0, rtol=0)
    torch.testing.assert_close(features, original, atol=0, rtol=0)
