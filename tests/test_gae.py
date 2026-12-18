"""Numerical references independent of the reverse-time recurrence."""

import pytest
import torch

from puzzle_pilot.rl.advantages import compute_gae, normalize_advantages, td_errors


def test_hand_trajectory_and_detachment():
    def column(data):
        return torch.tensor(data, dtype=torch.float64, requires_grad=True)[:, None]

    args = (
        column([0, 0, 0, 1]),
        column([0.2, 0.4, 0.6, 0.8]),
        column([0.4, 0.6, 0.8, 0]),
        column([0, 0, 0, 1]).bool(),
        column([0] * 4).bool(),
    )
    result = compute_gae(*args)
    for value, expected in zip(
        result, ([0.2] * 4, [0.741975, 0.5705, 0.39, 0.2], [0.941975, 0.9705, 0.99, 1]), strict=True
    ):
        assert value.flatten().tolist() == pytest.approx(expected)
        assert not value.requires_grad
    assert torch.equal(compute_gae(*args, gae_lambda=0).raw, result.deltas)
    torch.testing.assert_close(compute_gae(*args, gae_lambda=1).targets, torch.ones_like(args[0]))


@pytest.mark.parametrize("gamma", [0.0, 0.83, 1.0])
@pytest.mark.parametrize("lam", [0.0, 0.4, 1.0])
def test_forward_discounted_sum_of_deltas(gamma, lam):
    # The first slot resets twice. The second ends with a live horizon.
    r = torch.tensor([[0.0, -1.0], [0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    v = torch.tensor([[0.1, 0.3], [0.2, 0.4], [0.7, 0.5], [0.15, 0.2]])
    n = torch.tensor([[0.2, 99.0], [0.8, 0.5], [99.0, 0.2], [99.0, -0.6]])
    term = r != 0
    trunc = torch.zeros_like(term)
    trunc[1, 0] = True
    result = compute_gae(r, v, n, term, trunc, gamma=gamma, gae_lambda=lam)
    for slot in range(2):
        for t in range(4):
            expected = 0.0
            for j in range(t, 4):
                bootstrap = 0.0 if term[j, slot] else float(n[j, slot])
                delta = float(r[j, slot]) + gamma * bootstrap - float(v[j, slot])
                expected += (gamma * lam) ** (j - t) * delta
                if term[j, slot] or trunc[j, slot]:
                    break
            assert result.raw[t, slot].item() == pytest.approx(expected, abs=2e-7)
    if lam == 1:
        assert result.targets[0, 0].item() == pytest.approx(0.8 * gamma**2, abs=1e-7)
        assert result.targets[1, 1].item() == pytest.approx(-0.6 * gamma**3, abs=1e-7)


def test_population_normalization_and_constant():
    x = torch.tensor([[1.0, 3.0], [5.0, 7.0]], requires_grad=True)
    normalized = normalize_advantages(x)
    assert not normalized.requires_grad
    torch.testing.assert_close(normalized, (x - 4) / 5**0.5)
    assert normalize_advantages(torch.full((64, 32), 0.1)).count_nonzero() == 0
    assert normalize_advantages(torch.tensor([1.0])).item() == 0


@pytest.mark.parametrize(
    "index,bad",
    [
        (0, torch.ones(2)),
        (1, torch.ones(2, 1, dtype=torch.float64)),
        (2, torch.full((2, 1), float("nan"))),
        (3, torch.ones(2, 1)),
        (4, torch.empty((2, 1), dtype=torch.bool, device="meta")),
    ],
)
def test_reject_malformed_td(index, bad):
    x = torch.zeros(2, 1)
    args = [x, x, x, x.bool(), x.bool()]
    args[index] = bad
    with pytest.raises(ValueError):
        td_errors(*args)
