"""Independent checks for masked cross-entropy, KL and autograd."""

import math

import pytest
import torch

from puzzle_pilot.training import (
    masked_kl_divergence,
    masked_soft_target_cross_entropy,
    target_entropy,
)


def test_manual_cross_entropy_and_entropy_examples() -> None:
    p = torch.tensor([[0.1, 0.2, 0.4, 0.3]], dtype=torch.float64)
    target = torch.tensor([[0.5, 0.5, 0.0, 0.0]], dtype=torch.float64)
    legal = torch.ones_like(target, dtype=torch.bool)
    assert masked_soft_target_cross_entropy(p.log(), legal, target).item() == pytest.approx(
        1.9560115
    )
    for count in (1, 2, 4):
        legal = torch.arange(4)[None, :] < count
        uniform = legal.double() / count
        logits = torch.zeros_like(uniform)
        assert target_entropy(uniform).item() == pytest.approx(math.log(count))
        assert masked_soft_target_cross_entropy(logits, legal, uniform).item() == pytest.approx(
            math.log(count)
        )
        assert masked_kl_divergence(logits, legal, uniform).item() == pytest.approx(0, abs=1e-12)


def _example() -> tuple:
    logits = torch.tensor([[1.0, 2.0, 4.0, -2.0], [3.0, 2.0, 1.0, 0.0]], dtype=torch.float64)
    legal = torch.tensor([[True, True, False, True], [False, False, True, False]])
    target = torch.tensor([[0.5, 0.5, 0, 0], [0, 0, 1, 0]], dtype=torch.float64)
    return logits, legal, target


@pytest.mark.parametrize("reduction,scale", [("sum", 1), ("mean", 0.5), ("none", 1)])
def test_reference_and_analytic_gradient(reduction: str, scale: float) -> None:
    logits, legal, target = _example()
    logits.requires_grad_()
    gradient = torch.zeros_like(logits)
    reference = []
    for row in range(len(logits)):
        values = logits[row, legal[row]].detach()
        probabilities = torch.exp(values - values.max())
        probabilities /= probabilities.sum()
        gold = target[row, legal[row]]
        gradient[row, legal[row]] = probabilities - gold
        reference.append(-(gold * probabilities.log()).sum())
    rows = torch.stack(reference)
    expected = rows if reduction == "none" else getattr(rows, reduction)()
    actual = masked_soft_target_cross_entropy(logits, legal, target, reduction)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(logits.grad, gradient * scale, rtol=1e-13, atol=1e-13)
    assert not logits.grad[~legal].any()


def test_gradcheck_float64() -> None:
    logits, legal, target = _example()
    assert torch.autograd.gradcheck(
        lambda scores: masked_soft_target_cross_entropy(scores, legal, target),
        (logits.requires_grad_(),),
    )


def test_extreme_legal_and_illegal_logits_are_stable_at_zero_target_entries() -> None:
    high = torch.finfo(torch.float32).max
    logits = torch.tensor([[high, -high, high, high]], requires_grad=True)
    legal = torch.tensor([[True, True, True, False]])
    target = torch.tensor([[0.5, 0.0, 0.5, 0.0]])
    loss = masked_soft_target_cross_entropy(logits, legal, target)
    assert loss.item() == pytest.approx(math.log(2))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0, 3].item() == 0


@pytest.mark.parametrize(
    "case,pattern",
    [
        ("shape", "shapes"),
        ("negative", "non-negative"),
        ("sums", "sum"),
        ("illegal", "Illegal"),
        ("terminal", "Terminal"),
        ("logits", "logits must be finite"),
        ("targets", "probabilities must be finite"),
        ("mask", "boolean"),
        ("dtype", "floating point"),
        ("reduction", "reduction"),
    ],
)
def test_invalid_loss_inputs(case: str, pattern: str) -> None:
    logits, legal, target = _example()
    reduction = "mean"
    if case == "shape":
        target = target[:, :-1]
    elif case == "negative":
        target[0, :2] = torch.tensor([-0.5, 1.5])
    elif case == "sums":
        target[0] *= 2
    elif case == "illegal":
        target[0, 2], target[0, 0] = 0.5, 0
    elif case == "terminal":
        legal[0].zero_()
    elif case == "logits":
        logits[0, 2] = torch.inf  # Raw logits are checked even at illegal cells.
    elif case == "targets":
        target[0, 0] = torch.nan
    elif case == "mask":
        legal = legal.float()
    elif case == "dtype":
        target = target.long()
    elif case == "reduction":
        reduction = "median"
    with pytest.raises((ValueError, TypeError), match=pattern):
        masked_soft_target_cross_entropy(logits, legal, target, reduction)
