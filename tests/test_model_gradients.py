"""Diagnostic backward reaches every layer without updating weights."""

import torch

from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork


def test_diagnostic_gradients_leave_weights_intact() -> None:
    config = PolicyConfig(hidden_channels=8, groups=2, residual_blocks=2)
    model = PuzzlePolicyNetwork(config)
    before = [p.detach().clone() for p in model.parameters()]
    features = torch.rand(2, 10, 4, 4, requires_grad=True)
    legal = torch.zeros(2, 16, dtype=torch.bool)
    legal[:, 1::3] = True
    model(features)[legal].mean().backward()
    assert features.grad is not None and features.grad.abs().sum() > 0
    for part in (model.stem, *model.trunk, model.head):
        grads = [p.grad for p in part.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert sum(g.norm().item() for g in grads) > 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    model.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in model.parameters())
