"""One supervised update and a separate gradient-free evaluation step."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from puzzle_pilot.data.encoding import FeatureChannel
from puzzle_pilot.data.loaders import transfer_batch

from .config import SupervisedConfig
from .losses import masked_soft_target_cross_entropy
from .metrics import PolicyMetrics, policy_metrics


@dataclass(frozen=True, slots=True)
class TrainingStep:
    """Pre-update prediction measurements and the gradient clipping result."""

    loss: Tensor
    gradient_norm_before: Tensor
    gradient_norm_after: Tensor | None
    learning_rate: float
    metrics: dict[str, PolicyMetrics] | None


def _metrics(
    logits: Tensor,
    batch: Mapping[str, Any],
    rows: Tensor,
    slices: Mapping[str, Tensor] | None,
) -> dict[str, PolicyMetrics]:
    empty = ~batch["features"][:, FeatureChannel.QUEENS].bool().flatten(1).any(1)
    return policy_metrics(
        logits,
        batch["legal_action_mask"],
        batch["correct_action_mask"],
        batch["target_distribution"],
        slices={"empty": empty} | dict(slices or {}),
        cross_entropy_rows=rows,
    )


def train_step(
    model: nn.Module,
    optimizer: Optimizer,
    batch: Mapping[str, Any],
    device: str | torch.device,
    config: SupervisedConfig,
    *,
    strict: bool = True,
    collect_metrics: bool = True,
    slices: Mapping[str, Tensor] | None = None,
) -> TrainingStep:
    """Update once, guarding loss and gradients before the optimizer can run.

    For previously verified batches, strict=False omits synchronous target checks.
    collect_metrics=False omits reporting reductions and the post-clipping norm.
    """
    model.train()
    batch = transfer_batch(batch, device, non_blocking=config.pin_memory)
    optimizer.zero_grad(set_to_none=True)
    # This API uses FP32 even when called inside an ambient autocast context.
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        logits = model(batch["features"])
        rows = masked_soft_target_cross_entropy(
            logits,
            batch["legal_action_mask"],
            batch["target_distribution"],
            "none",
            validate=strict,
        )
        loss = rows.mean()
    if not bool(torch.isfinite(loss) & torch.isfinite(logits).all()):
        raise FloatingPointError("Nonfinite loss or logits. Optimizer step skipped.")

    parameters = [p for p in model.parameters() if p.requires_grad]
    try:
        loss.backward()
        # A finite aggregate L2 norm implies finite gradients. Clip with a
        # bounded coefficient after this guard, before the optimizer sees them.
        before = nn.utils.clip_grad_norm_(
            parameters, config.max_gradient_norm, error_if_nonfinite=True
        )
        after = None
        metrics = None
        if collect_metrics:
            norms = [p.grad.detach().norm() for p in parameters if p.grad is not None]
            if not norms:
                raise RuntimeError("Backward produced no trainable gradients")
            after = torch.linalg.vector_norm(torch.stack(norms))
            metrics = _metrics(logits, batch, rows, slices)
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    optimizer.step()
    return TrainingStep(
        loss.detach(), before.detach(), after, float(optimizer.param_groups[0]["lr"]), metrics
    )


@torch.inference_mode()
def evaluation_step(
    model: nn.Module,
    batch: Mapping[str, Any],
    device: str | torch.device,
    *,
    slices: Mapping[str, Tensor] | None = None,
    strict: bool = True,
) -> dict[str, PolicyMetrics]:
    """Score current weights without creating gradients or touching optimizer state."""
    model.eval()
    batch = transfer_batch(batch, device)
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        logits = model(batch["features"])
        rows = masked_soft_target_cross_entropy(
            logits,
            batch["legal_action_mask"],
            batch["target_distribution"],
            "none",
            validate=strict,
        )
    return _metrics(logits, batch, rows, slices)
