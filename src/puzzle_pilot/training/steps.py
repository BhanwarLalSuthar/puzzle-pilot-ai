"""One supervised update and a separate gradient-free evaluation step."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.optim import Optimizer

from puzzle_pilot.data.encoding import FeatureChannel
from puzzle_pilot.data.loaders import transfer_batch

from .config import SupervisedConfig
from .losses import masked_set_nll, masked_soft_target_cross_entropy
from .metrics import PolicyMetrics, policy_metric_sums, summarize_metric_sums


@dataclass(frozen=True, slots=True)
class TrainingStep:
    """Pre-update prediction measurements and the gradient clipping result."""

    loss: Tensor
    gradient_norm_before: Tensor
    gradient_norm_after: Tensor | None
    learning_rate: float
    metrics: dict[str, PolicyMetrics] | None
    metric_sums: tuple[tuple[str, ...], Tensor] | None = None
    set_nll_mean: Tensor | None = None


def _metric_sums(
    logits: Tensor,
    batch: Mapping[str, Any],
    rows: Tensor,
    slices: Mapping[str, Tensor] | None,
) -> tuple[tuple[str, ...], Tensor]:
    empty = ~batch["features"][:, FeatureChannel.QUEENS].bool().flatten(1).any(1)
    return policy_metric_sums(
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
    defer_metrics: bool = False,
    mark: Callable[[str], None] | None = None,
    objective: str = "cross_entropy",
    hybrid_alpha: float = 0.5,
    measure_set: bool = False,
) -> TrainingStep:
    """Update once, guarding loss and gradients before the optimizer can run.

    For previously verified batches, strict=False omits synchronous target checks.
    collect_metrics=False omits reporting reductions and the post-clipping norm.
    defer_metrics returns device totals for epoch-level aggregation.
    """
    if objective not in ("cross_entropy", "set_nll", "hybrid") or not 0 <= hybrid_alpha <= 1:
        raise ValueError("Invalid supervised objective or hybrid coefficient")
    model.train()
    batch = transfer_batch(batch, device, non_blocking=config.pin_memory)
    optimizer.zero_grad(set_to_none=True)
    if mark:
        mark("transfer_and_zero_grad")
    # This API uses FP32 even when called inside an ambient autocast context.
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        logits = model(batch["features"])
        if mark:
            mark("forward")
        rows = masked_soft_target_cross_entropy(
            logits,
            batch["legal_action_mask"],
            batch["target_distribution"],
            "none",
            validate=strict,
        )
        set_rows = None
        if objective != "cross_entropy" or measure_set:
            set_logits = logits.detach() if objective == "cross_entropy" else logits
            set_rows = masked_set_nll(
                set_logits,
                batch["legal_action_mask"],
                batch["correct_action_mask"],
                "none",
                validate=strict,
            )
        if objective == "set_nll" or objective == "hybrid" and hybrid_alpha == 0:
            loss = set_rows.mean()
        elif objective == "hybrid" and hybrid_alpha != 1:
            loss = hybrid_alpha * rows.mean() + (1 - hybrid_alpha) * set_rows.mean()
        else:
            loss = rows.mean()
    if mark:
        mark("loss")
    if not bool(torch.isfinite(loss) & torch.isfinite(logits).all()):
        raise FloatingPointError("Nonfinite loss or logits. Optimizer step skipped.")
    if mark:
        mark("loss_finiteness_host_read")

    parameters = [p for p in model.parameters() if p.requires_grad]
    try:
        loss.backward()
        if mark:
            mark("backward")
        # A finite aggregate L2 norm implies finite gradients. Clip with a
        # bounded coefficient after this guard, before the optimizer sees them.
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            raise RuntimeError("Backward produced no trainable gradients")
        before = nn.utils.get_total_norm(grads)
        if mark:
            mark("gradient_norm")
        if not bool(torch.isfinite(before)):
            raise FloatingPointError("Nonfinite gradient norm. Optimizer step skipped.")
        if mark:
            mark("gradient_finiteness_host_read")
        nn.utils.clip_grads_with_norm_(parameters, config.max_gradient_norm, before)
        if mark:
            mark("clipping")
        after = None
        metrics = None
        sums = None
        if collect_metrics:
            sums = _metric_sums(logits, batch, rows, slices)
            if mark:
                mark("metric_calculation")
            if not defer_metrics:
                after = nn.utils.get_total_norm(grads)
                metrics = summarize_metric_sums(*sums)
                sums = None
                if mark:
                    mark("post_clip_norm_and_metric_host_read")
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    optimizer.step()
    if mark:
        mark("adamw")
    return TrainingStep(
        loss.detach(),
        before.detach(),
        after,
        float(optimizer.param_groups[0]["lr"]),
        metrics,
        sums,
        set_rows.detach().mean() if set_rows is not None else None,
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
    return summarize_metric_sums(*_metric_sums(logits, batch, rows, slices))
