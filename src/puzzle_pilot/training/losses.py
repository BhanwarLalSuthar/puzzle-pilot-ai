"""Soft-label cross-entropy over legal actions and its entropy floor."""

from typing import Literal

import torch
from torch import Tensor

from puzzle_pilot.models import mask_logits

type Reduction = Literal["none", "mean", "sum"]


def _reduce(values: Tensor, reduction: Reduction) -> Tensor:
    if reduction == "none":
        return values
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    raise ValueError("reduction must be 'none', 'mean', or 'sum'")


def _valid_targets(target: Tensor) -> list[tuple[Tensor, str]]:
    totals = target.sum(dim=1)
    return [
        (torch.isfinite(target).all(), "Target probabilities must be finite"),
        ((target >= 0).all(), "Target probabilities must be non-negative"),
        (
            torch.isclose(totals, torch.ones_like(totals), atol=1e-6, rtol=1e-5).all(),
            "Target probabilities must sum to one per row",
        ),
    ]


def _require(checks: list[tuple[Tensor, str]]) -> None:
    # One host read even when validating several invariants on CUDA.
    for valid, (_, message) in zip(
        torch.stack([check for check, _ in checks]).tolist(), checks, strict=True
    ):
        if not valid:
            raise ValueError(message)


def _masked_cross_entropy_rows(
    logits: Tensor,
    legal: Tensor,
    target: Tensor,
    *,
    validate: bool,
) -> Tensor:
    masked = mask_logits(logits, legal)
    if target.shape != logits.shape or not logits.shape[0]:
        raise ValueError("Expected nonempty logits and targets with matching (B, A) shapes")
    if not target.is_floating_point():
        raise TypeError("Target probabilities must be floating point")
    if target.device != logits.device:
        raise ValueError("Targets and logits must be on the same device")
    live = legal.any(dim=1)
    if validate:
        _require(
            [
                (torch.isfinite(logits).all(), "Raw logits must be finite"),
                (live.all(), "Terminal rows have no legal action"),
                *_valid_targets(target),
                (
                    (legal | (target == 0)).all(),
                    "Illegal actions must have zero target probability",
                ),
            ]
        )
    # Remove log-probabilities outside the support before multiplying by zero.
    # The connected log-softmax still propagates gradients to legal alternatives.
    log_probs = masked.masked_fill(~live[:, None], 0).log_softmax(dim=1)
    supported = log_probs.masked_fill(target == 0, 0)
    rows = -(target * supported).sum(dim=1)
    # Trusted batches skip the synchronous checks, but a terminal row still fails the step.
    return rows.masked_fill(~live, torch.nan)


def masked_soft_target_cross_entropy(
    logits: Tensor,
    legal_action_mask: Tensor,
    target_distribution: Tensor,
    reduction: Reduction = "mean",
    *,
    validate: bool = True,
) -> Tensor:
    """Compute cross-entropy with legal-only log-softmax and zero illegal gradients.

    Disable value validation only for verified supervision. Shape, device and
    dtype checks always run. Trusted terminal rows yield NaN for the step guard.
    """
    return _reduce(
        _masked_cross_entropy_rows(
            logits,
            legal_action_mask,
            target_distribution,
            validate=validate,
        ),
        reduction,
    )


def target_entropy(
    target_distribution: Tensor,
    reduction: Reduction = "mean",
    *,
    validate: bool = True,
) -> Tensor:
    """Compute -sum(y log y), with zero contribution when y is zero."""
    if target_distribution.ndim != 2 or not all(target_distribution.shape):
        raise ValueError("Expected nonempty targets shaped (B, A)")
    if not target_distribution.is_floating_point():
        raise TypeError("Target probabilities must be floating point")
    if validate:
        _require(_valid_targets(target_distribution))
    return _reduce(-torch.special.xlogy(target_distribution, target_distribution).sum(1), reduction)


def masked_kl_divergence(
    logits: Tensor,
    legal_action_mask: Tensor,
    target_distribution: Tensor,
    reduction: Reduction = "mean",
    *,
    validate: bool = True,
) -> Tensor:
    """Compute cross-entropy minus target entropy without clamping roundoff."""
    cross_entropy = _masked_cross_entropy_rows(
        logits,
        legal_action_mask,
        target_distribution,
        validate=validate,
    )
    return _reduce(
        cross_entropy - target_entropy(target_distribution, "none", validate=False), reduction
    )
