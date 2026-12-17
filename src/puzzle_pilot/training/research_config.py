"""Predeclared Phase 6C research conditions and exact training controls."""

from dataclasses import dataclass
from pathlib import Path

from .config import SupervisedConfig
from .fine_tuning_config import FineTuningConfig

OUTPUT = Path("experiments/phase6c")
PRIOR = Path("experiments/phase6b")
SEEDS = (42, 43, 44)
QUOTAS = {"4": 225, "5": 450, "6": 900, "7": 1350, "8": 1575}
CONDITIONS = {
    "a": ("stratified", "pretrained", "cross_entropy"),
    "b": ("combined", "pretrained", "cross_entropy"),
    "c": ("combined", "pretrained", "set_nll"),
    "d": ("combined", "pretrained", "hybrid"),
    "e": ("combined", "scratch", "cross_entropy"),
}
COMPARISONS = (("b", "a"), ("c", "b"), ("d", "b"), ("b", "e"))
REFERENCE_SEED = 42
BOOTSTRAP_SEED = 42
BOOTSTRAP_RESAMPLES = 10000
SOLVE_THRESHOLDS = (0.50, 0.60, 0.70)


@dataclass(frozen=True, slots=True)
class ResearchArm(FineTuningConfig):
    """The original fixed-budget settings with the ablation factors recorded explicitly."""

    initialization: str = "pretrained"
    objective: str = "cross_entropy"
    hybrid_alpha: float = 0.5

    def __post_init__(self) -> None:
        FineTuningConfig.__post_init__(self)
        if CONDITIONS[self.arm] != (self.provenance, self.initialization, self.objective):
            raise ValueError("Arm initialization, data and loss must match the predefined matrix")
        if not 0 <= self.hybrid_alpha <= 1:
            raise ValueError("Hybrid alpha must be in [0, 1]")


def experiment_matrix() -> tuple[ResearchArm, ...]:
    """Lock the real CUDA experiment budget and configuration before any update."""
    return tuple(
        ResearchArm(
            arm,
            provenance,
            4500,
            500,
            dict(QUOTAS),
            SupervisedConfig(seed=seed, batch_size=32, learning_rate=0.0001),
            initialization=initialization,
            objective=objective,
        )
        for seed in SEEDS
        for arm, (provenance, initialization, objective) in CONDITIONS.items()
    )
