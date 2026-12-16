"""Guarded FP32 updates and inference-only evaluation."""

from dataclasses import replace

import pytest
import torch

from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training import SupervisedConfig, evaluation_step, make_adamw, train_step


def new_policy() -> PuzzlePolicyNetwork:
    return PuzzlePolicyNetwork(PolicyConfig(hidden_channels=8, groups=2, residual_blocks=1))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_updates_clip_gradients_and_eval_preserves_state(training_batch: dict, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = replace(SupervisedConfig(), max_gradient_norm=0.05)
    model = new_policy().to(device)
    optimizer = make_adamw(model, config)
    before = [p.detach().clone() for p in model.parameters()]
    expected = evaluation_step(model, training_batch, device)["all"]
    assert not model.training and all(p.grad is None for p in model.parameters())
    result = train_step(model, optimizer, training_batch, device, config)
    assert model.training and not result.loss.requires_grad
    assert result.metrics["all"].cross_entropy == pytest.approx(expected.cross_entropy)
    assert result.gradient_norm_before.item() > 0.05
    assert result.gradient_norm_after.item() == pytest.approx(0.05, rel=1e-4)
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before, strict=True))
    updated = [p.detach().clone() for p in model.parameters()]
    grads = [p.grad.clone() for p in model.parameters()]
    counters = [v["step"].clone() for v in optimizer.state.values()]
    evaluation_step(model, training_batch, device)
    assert not model.training
    for p, old, grad in zip(model.parameters(), updated, grads, strict=True):
        assert torch.equal(p, old) and torch.equal(p.grad, grad)
    assert all(
        torch.equal(v["step"], step)
        for v, step in zip(optimizer.state.values(), counters, strict=True)
    )


def test_existing_gradients_are_cleared_before_update(training_batch: dict) -> None:
    config = SupervisedConfig()
    control, stale = new_policy(), new_policy()
    for parameter in stale.parameters():
        parameter.grad = torch.full_like(parameter, 5000)
    for model in (control, stale):
        train_step(model, make_adamw(model, config), training_batch, "cpu", config)
    for a, b in zip(control.parameters(), stale.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("case", ["loss", "gradient", "terminal"])
def test_nonfinite_guard_prevents_updates(training_batch: dict, case: str) -> None:
    config = SupervisedConfig()
    model = new_policy()
    optimizer = make_adamw(model, config)
    before = [p.detach().clone() for p in model.parameters()]
    if case == "loss":
        training_batch["features"].fill_(torch.nan)
    elif case == "terminal":
        training_batch["legal_action_mask"][0] = False
    else:
        model.head.weight.register_hook(lambda value: torch.full_like(value, torch.nan))
    with pytest.raises((FloatingPointError, RuntimeError)):
        train_step(model, optimizer, training_batch, "cpu", config, strict=False)
    assert not optimizer.state
    assert all(torch.equal(p, old) for p, old in zip(model.parameters(), before, strict=True))
    assert all(p.grad is None for p in model.parameters())
