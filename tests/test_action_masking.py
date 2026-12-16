"""Stable legal moves, normalization, and explicit terminal behavior."""

import pytest
import torch

from puzzle_pilot.models import (
    NO_LEGAL_ACTION,
    greedy_action,
    mask_logits,
    masked_probabilities,
    sample_action,
)


def test_mask_validates_shape_and_dtype() -> None:
    with pytest.raises(ValueError, match="shape"):
        mask_logits(torch.zeros(2, 3), torch.ones(3, dtype=torch.bool))
    with pytest.raises(TypeError, match="boolean"):
        mask_logits(torch.zeros(2, 3), torch.ones(2, 3))
    with pytest.raises(TypeError, match="floating point"):
        mask_logits(torch.zeros(2, 3, dtype=torch.long), torch.ones(2, 3, dtype=torch.bool))


def test_mixed_live_single_and_terminal_rows() -> None:
    logits = torch.tensor([[9.0, 1.0, 2.0], [3.0, -2.0, 1.0], [0.0, 0.0, 0.0]])
    legal = torch.tensor([[False, True, True], [False, True, False], [False, False, False]])
    masked = mask_logits(logits, legal)
    assert torch.isneginf(masked[~legal]).all()
    assert torch.equal(masked[legal], logits[legal])
    probs = masked_probabilities(logits, legal)
    assert torch.isfinite(probs).all() and (probs[~legal] == 0).all()
    torch.testing.assert_close(probs.sum(1), torch.tensor([1.0, 1.0, 0.0]))
    assert probs[1, 1] == 1
    assert greedy_action(logits, legal).tolist() == [2, 1, NO_LEGAL_ACTION]
    assert sample_action(logits, legal, generator=torch.Generator().manual_seed(1))[
        1:
    ].tolist() == [
        1,
        NO_LEGAL_ACTION,
    ]


def test_extreme_logits_and_seeded_legal_sampling() -> None:
    high = torch.finfo(torch.float32).max
    logits = torch.tensor([[high, -high, high, high]]).repeat(30, 1)
    legal = torch.tensor([[False, True, True, True]]).expand_as(logits)
    probs = masked_probabilities(logits, legal)
    assert torch.equal(probs[0], torch.tensor([0.0, 0.0, 0.5, 0.5]))
    assert greedy_action(logits, legal).unique().tolist() == [2]
    first = sample_action(logits, legal, generator=torch.Generator().manual_seed(42))
    second = sample_action(logits, legal, generator=torch.Generator().manual_seed(42))
    assert torch.equal(first, second)
    assert set(first.tolist()) == {2, 3}
