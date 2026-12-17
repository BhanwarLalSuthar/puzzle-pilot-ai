"""Independent analytical and gradient checks for the Phase 6C losses."""

import math

import pytest
import torch

from puzzle_pilot.training.losses import (
    masked_hybrid_loss,
    masked_set_nll,
    masked_soft_target_cross_entropy,
)


def test_known_set_probability_and_uniform_correct_set():
    z = torch.tensor([[0.95, 0.04, 0.01], [1, 1, 1]], dtype=torch.float64).log()
    legal = torch.ones_like(z, dtype=torch.bool)
    correct = torch.tensor([[True, True, False], [True, False, True]])
    expected = torch.tensor([-math.log(0.99), math.log(1.5)], dtype=z.dtype)
    torch.testing.assert_close(masked_set_nll(z, legal, correct, "none"), expected)
    torch.testing.assert_close(masked_set_nll(z, legal, correct, "sum"), expected.sum())
    torch.testing.assert_close(masked_set_nll(z, legal, correct), expected.mean())


@pytest.mark.parametrize("size", [4, 8])
def test_gradcheck_and_hybrid_endpoints(size):
    rng = torch.Generator().manual_seed(size)
    z = torch.randn(2, size**2, dtype=torch.float64, generator=rng).requires_grad_(True)
    legal = torch.zeros_like(z, dtype=torch.bool)
    legal[0, :4], legal[1, :3] = True, True
    correct = legal.clone()
    correct[0, 0], correct[1, :2] = False, False
    targets = correct.double() / correct.sum(1, keepdim=True)

    def fn(x):
        return masked_set_nll(x, legal, correct)

    def hybrid(x):
        return masked_hybrid_loss(x, legal, correct, targets)

    assert torch.autograd.gradcheck(fn, (z,))
    assert torch.autograd.gradcheck(hybrid, (z,))
    ce = masked_soft_target_cross_entropy(z, legal, targets, "none")
    subset = masked_set_nll(z, legal, correct, "none")
    assert ce[1].item() == pytest.approx(subset[1].item())
    assert torch.equal(masked_hybrid_loss(z, legal, correct, targets, "none", alpha=0), subset)
    assert torch.equal(masked_hybrid_loss(z, legal, correct, targets, "none", alpha=1), ce)
    assert torch.equal(torch.autograd.grad(fn(z), z)[0][~legal], torch.zeros_like(z[~legal]))
    assert torch.equal(torch.autograd.grad(hybrid(z), z)[0][~legal], torch.zeros_like(z[~legal]))


def test_extreme_offsets_all_correct_and_single_legal():
    z = torch.tensor(
        [[1e30, 1e30, -1e30, 1e38], [1e30, -1e30, 1e38, 1e38]],
        dtype=torch.float32,
        requires_grad=True,
    )
    legal = torch.tensor([[True, True, True, False], [True, False, False, False]])
    correct = torch.tensor([[True, False, False, False], [True, False, False, False]])
    torch.testing.assert_close(
        masked_set_nll(z, legal, correct, "none"), torch.tensor([math.log(2), 0.0])
    )
    loss = masked_set_nll(z, legal, legal)
    assert loss.item() == 0.0
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0], torch.zeros_like(z))


@pytest.mark.parametrize("case", ["shape", "type", "subset", "empty_correct", "empty_legal", "nan"])
def test_invalid_masks_or_logits(case):
    x = torch.tensor([[1.0, 2.0, 3.0]])
    legal = torch.tensor([[True, True, False]])
    correct = torch.tensor([[True, False, False]])
    if case == "shape":
        correct = correct[:, :2]
    elif case == "type":
        correct = correct.float()
    elif case == "subset":
        correct[0, 2] = True
    elif case == "empty_correct":
        correct.fill_(False)
    elif case == "empty_legal":
        legal.fill_(False)
    else:
        x[0, 2] = float("nan")
    with pytest.raises((TypeError, ValueError)):
        masked_set_nll(x, legal, correct)
