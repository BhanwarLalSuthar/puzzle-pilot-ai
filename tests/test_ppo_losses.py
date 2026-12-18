"""Hand-computed objectives and numerical derivatives away from clip boundaries."""

import math

import pytest
import torch

from puzzle_pilot.rl.distributions import MaskedCategorical
from puzzle_pilot.rl.ppo_config import PPOConfig
from puzzle_pilot.rl.ppo_losses import clipped_policy, ppo_loss, value_loss
from puzzle_pilot.rl.ppo_metrics import exact_kl, loss_metrics


@pytest.mark.parametrize(
    "ratio,adv,objective", [(1.5, 2, 2.4), (0.5, 2, 1), (1.5, -2, -3), (0.5, -2, -1.6)]
)
def test_clipping_and_loss_sign(ratio, adv, objective):
    new = torch.tensor([math.log(ratio)], requires_grad=True)
    old = torch.zeros_like(new, requires_grad=True)
    a = torch.full_like(new, adv, requires_grad=True)
    terms = clipped_policy(new, old, a)
    assert terms.ratio.item() == pytest.approx(ratio)
    assert terms.objective.item() == pytest.approx(objective)
    assert terms.loss.item() == pytest.approx(-objective)
    terms.loss.backward()
    assert old.grad is None and a.grad is None
    assert new.grad.item() == pytest.approx(0 if objective in (2.4, -1.6) else -objective)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), 1000.0])
def test_ratio_overflow_is_not_hidden(value):
    with pytest.raises(FloatingPointError):
        clipped_policy(torch.tensor([value]), torch.zeros(1), torch.ones(1))


def test_critic_shapes_detachment_and_coefficient():
    v = torch.tensor([1.0, 3.0], requires_grad=True)
    y = torch.tensor([2.0, 1.0], requires_grad=True)
    assert value_loss(v, y).item() == 2.5
    assert value_loss(y, y, old_values=v).item() == pytest.approx((0.8**2 + 1.8**2) / 2)
    with pytest.raises(ValueError):
        value_loss(v[:, None], y)
    z = torch.zeros(2)
    loss = ppo_loss(z, v, z + 1, z, z, y, v, PPOConfig())
    assert loss.total.item() == pytest.approx(1.24)
    loss.total.backward()
    assert y.grad is None
    torch.testing.assert_close(v.grad, torch.tensor([-0.5, 1.0]))


def test_masked_entropy_exact_and_sampled_kl():
    mask = torch.tensor([[True, True, False], [False, False, True]])
    logits = torch.tensor([[0.0, 0.0, 99.0], [99.0, 1.0, 0.0]], requires_grad=True)
    dist = MaskedCategorical(logits, mask)
    assert dist.entropy().tolist() == pytest.approx([math.log(2), 0])
    dist.entropy().sum().backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[~mask].count_nonzero() == 0
    new = torch.tensor([[math.log(3), 0.0, -42.0], [0.0, 0.0, 1.0]])
    assert exact_kl(logits, new, mask).tolist() == pytest.approx([0.5 * math.log(4 / 3), 0])
    z = torch.zeros(2)
    metrics = loss_metrics(
        ppo_loss(torch.tensor([math.log(1.5), 0.0]), z, z, z, z, z, z, PPOConfig()), 0.2
    )
    assert metrics["clip_fraction"] == 0.5
    assert metrics["ratio_mean"] == 1.25
    assert metrics["approx_kl"] == pytest.approx((0.5 - math.log(1.5)) / 2)


def test_double_gradcheck():
    x = torch.tensor([-0.3, 0.04, 0.3, -0.5], dtype=torch.float64, requires_grad=True)
    a = x.new_tensor([1, -2, -1, -1])
    z = torch.zeros_like(x)
    assert torch.autograd.gradcheck(lambda t: clipped_policy(t, z, a).loss, (x,))
    assert torch.autograd.gradcheck(lambda t: value_loss(t, a), (x,))
    mask = torch.tensor([[True, False, True, True]])
    assert torch.autograd.gradcheck(lambda t: MaskedCategorical(t[None], mask).entropy(), (x,))
