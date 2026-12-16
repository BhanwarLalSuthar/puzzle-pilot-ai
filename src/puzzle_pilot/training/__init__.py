"""FP32 supervised update, evaluation, and checkpoint primitives."""

from .checkpoint import RestoredCheckpoint, load_checkpoint, save_checkpoint
from .config import SupervisedConfig
from .losses import masked_kl_divergence, masked_soft_target_cross_entropy, target_entropy
from .metrics import PolicyMetrics, decision_slices, merge_metrics, policy_metrics
from .optimizer import make_adamw
from .steps import TrainingStep, evaluation_step, train_step

__all__ = [
    "PolicyMetrics",
    "RestoredCheckpoint",
    "SupervisedConfig",
    "TrainingStep",
    "decision_slices",
    "evaluation_step",
    "load_checkpoint",
    "make_adamw",
    "masked_kl_divergence",
    "masked_soft_target_cross_entropy",
    "merge_metrics",
    "policy_metrics",
    "save_checkpoint",
    "target_entropy",
    "train_step",
]
