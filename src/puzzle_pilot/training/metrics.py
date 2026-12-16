"""Sample-weighted policy metrics and observable decision slices."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch import Tensor

from puzzle_pilot.data.encoding import FeatureChannel
from puzzle_pilot.evaluation.baselines import Observation, forced_actions, singleton_cells
from puzzle_pilot.models import mask_logits

from .losses import masked_soft_target_cross_entropy, target_entropy


@dataclass(frozen=True, slots=True)
class PolicyMetrics:
    """Sample count, informative decisions, and means for one group."""

    samples: int
    informative_states: int
    cross_entropy: float | None
    target_entropy: float | None
    kl_divergence: float | None
    top1_accuracy: float | None
    top3_accuracy: float | None
    correct_mass: float | None
    incorrect_legal_mass: float | None
    prediction_entropy: float | None
    invalid_action_rate: float | None


def merge_metrics(groups: Iterable[PolicyMetrics]) -> PolicyMetrics:
    """Merge metrics weighted by sample count. Empty groups have undefined means."""
    nonempty = [group for group in groups if group.samples]
    samples = sum(group.samples for group in nonempty)
    return PolicyMetrics(
        samples,
        sum(group.informative_states for group in nonempty),
        *(
            sum(getattr(group, field.name) * group.samples for group in nonempty) / samples
            if samples
            else None
            for field in fields(PolicyMetrics)[2:]
        ),
    )


def decision_slices(
    batch: Mapping[str, Any],
    regions_by_index: Mapping[int, ArrayLike],
) -> dict[str, Tensor]:
    """Prepare reporting slices on the host using only observations and layout metadata."""
    legal_rows = batch["legal_action_mask"].cpu().numpy()
    empty = ~batch["features"][:, FeatureChannel.QUEENS].cpu().bool().flatten(1).any(1)
    no_singleton, no_forced = [], []
    for index, legal in zip(batch["puzzle_index"].tolist(), legal_rows, strict=True):
        regions = np.asarray(regions_by_index[index], dtype=np.intp)
        no_singleton.append(not np.any(legal & singleton_cells(regions)))
        no_forced.append(not forced_actions(Observation(regions, legal)).size)
    return {
        "empty": empty,
        "no_singleton": torch.tensor(no_singleton, dtype=torch.bool),
        "no_forced": torch.tensor(no_forced, dtype=torch.bool),
    }


@torch.no_grad()
def policy_metrics(
    logits: Tensor,
    legal: Tensor,
    correct: Tensor,
    target: Tensor,
    *,
    slices: Mapping[str, Tensor] | None = None,
    cross_entropy_rows: Tensor | None = None,
) -> dict[str, PolicyMetrics]:
    """Score one batch. Supply optional observable slices and reuse the forward loss."""
    names, sums = policy_metric_sums(
        logits, legal, correct, target, slices=slices, cross_entropy_rows=cross_entropy_rows
    )
    return summarize_metric_sums(names, sums)


def summarize_metric_sums(names: tuple[str, ...], sums: Tensor) -> dict[str, PolicyMetrics]:
    """Transfer accumulated totals once and divide by each group's sample count."""
    result = {}
    for name, (count, informative_count, *totals) in zip(names, sums.tolist(), strict=True):
        means = [total / count if count else None for total in totals]
        result[name] = PolicyMetrics(int(count), int(informative_count), *means)
    return result


@torch.no_grad()
def policy_metric_sums(
    logits: Tensor,
    legal: Tensor,
    correct: Tensor,
    target: Tensor,
    *,
    slices: Mapping[str, Tensor] | None = None,
    cross_entropy_rows: Tensor | None = None,
) -> tuple[tuple[str, ...], Tensor]:
    """Return detached group totals on the prediction device for epoch aggregation."""
    masked = mask_logits(logits, legal)
    if (
        correct.shape != legal.shape
        or correct.dtype != torch.bool
        or correct.device != legal.device
    ):
        raise ValueError("Correct-action mask must match legal mask shape, dtype and device")
    if cross_entropy_rows is None:
        cross_entropy_rows = masked_soft_target_cross_entropy(logits, legal, target, "none")
    entropy = target_entropy(target, "none", validate=False)
    probabilities = masked.softmax(dim=1)
    ranked = masked.argsort(dim=1, descending=True, stable=True)[:, :3]
    ranked_legal = legal.gather(1, ranked)
    ranked_correct = correct.gather(1, ranked) & ranked_legal
    incorrect = legal & ~correct
    informative = (correct & legal).any(1) & incorrect.any(1)
    values = torch.stack(
        (
            informative,
            cross_entropy_rows,
            entropy,
            cross_entropy_rows - entropy,
            ranked_correct[:, 0],
            ranked_correct.any(1),
            probabilities.masked_fill(~correct, 0).sum(1),
            probabilities.masked_fill(~incorrect, 0).sum(1),
            -torch.special.xlogy(probabilities, probabilities).sum(1),
            ~ranked_legal[:, 0],
        ),
        dim=1,
    )
    groups = {"all": torch.ones_like(informative), "mixed_choice": informative}
    for name, mask in (slices or {}).items():
        if name in groups or mask.shape != informative.shape or mask.dtype != torch.bool:
            raise ValueError(f"Invalid decision slice: {name}")
        groups[name] = mask.to(device=logits.device)
    stacked = torch.stack(list(groups.values()))
    sums = values.unsqueeze(0).masked_fill(~stacked[:, :, None], 0).sum(1, dtype=torch.float64)
    return tuple(groups), torch.cat((stacked.sum(1, keepdim=True), sums), dim=1)
