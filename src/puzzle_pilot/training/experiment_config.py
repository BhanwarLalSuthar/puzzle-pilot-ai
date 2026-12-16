"""Validated experiment, scheduler, and early stopping settings."""

import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from torch.optim import Optimizer
from torch.optim.lr_scheduler import ReduceLROnPlateau

from puzzle_pilot.models import PolicyConfig

from .config import SupervisedConfig


def _minimum_int(value: int, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _nonnegative(value: float, name: str) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class PlateauConfig:
    """Absolute validation KL improvement required by the LR scheduler."""

    factor: float = 0.5
    patience: int = 3
    threshold: float = 0.0001
    min_lr: float = 0.00001
    mode: str = "min"
    threshold_mode: str = "abs"

    def __post_init__(self) -> None:
        for name in ("factor", "threshold", "min_lr"):
            _nonnegative(getattr(self, name), name)
        _minimum_int(self.patience, "scheduler patience", 0)
        if not 0 < self.factor < 1 or (self.mode, self.threshold_mode) != ("min", "abs"):
            raise ValueError("Expected a reducing factor and min/abs KL scheduling")

    def build(self, optimizer: Optimizer) -> ReduceLROnPlateau:
        """Use PyTorch's serializable plateau scheduler."""
        return ReduceLROnPlateau(
            optimizer,
            mode=self.mode,
            factor=self.factor,
            patience=self.patience,
            threshold_mode=self.threshold_mode,
            threshold=self.threshold,
            min_lr=self.min_lr,
        )


@dataclass(frozen=True, slots=True)
class EarlyStopConfig:
    """Minimum significant drop, stale-epoch budget, and minimum run length."""

    patience: int = 10
    min_improvement: float = 0.0001
    min_epochs: int = 10

    def __post_init__(self) -> None:
        _minimum_int(self.patience, "early stopping patience", 1)
        _minimum_int(self.min_epochs, "min_epochs", 1)
        _nonnegative(self.min_improvement, "min_improvement")


@dataclass(slots=True)
class EarlyStopping:
    """Maintain an improvement reference independently of the observed minimum."""

    reference_kl: float | None = None
    best_kl: float | None = None
    last_improvement: int = 0
    stale_epochs: int = 0

    def update(self, epoch: int, kl: float, config: EarlyStopConfig) -> bool:
        """Record one evaluation, using a strict absolute improvement threshold."""
        if not isfinite(kl):
            raise FloatingPointError("Validation KL must be finite")
        self.best_kl = kl if self.best_kl is None else min(self.best_kl, kl)
        if self.reference_kl is None or kl < self.reference_kl - config.min_improvement:
            self.reference_kl = kl
            self.last_improvement = epoch
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return epoch >= config.min_epochs and self.stale_epochs >= config.patience


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Identity and run settings, with fully resolved model and optimizer options."""

    name: str
    dataset: str
    dataset_fingerprint: str
    model: PolicyConfig
    training: SupervisedConfig = SupervisedConfig()
    scheduler: PlateauConfig = PlateauConfig()
    early_stopping: EarlyStopConfig = EarlyStopConfig()
    maximum_epochs: int = 50
    drop_last: bool = False

    def __post_init__(self) -> None:
        _minimum_int(self.maximum_epochs, "maximum_epochs", 1)
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.name) or not self.dataset.strip():
            raise ValueError("Expected a directory-safe experiment name and dataset path")
        if not re.fullmatch(r"[0-9a-f]{64}", self.dataset_fingerprint):
            raise ValueError("Expected a dataset semantic SHA-256")
        if self.model.seed != self.training.seed or self.drop_last is not False:
            raise ValueError("Model and training seeds must match, with complete batches retained")
        if self.scheduler.min_lr > self.training.learning_rate:
            raise ValueError("Scheduler minimum LR must be <= initial LR")

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        """Load either a source config with model path or a resolved run config."""
        settings = json.loads(path.read_text(encoding="utf-8"))
        model = settings.pop("model")
        return cls(
            model=PolicyConfig.load(Path(model))
            if isinstance(model, str)
            else PolicyConfig(**model),
            training=SupervisedConfig(**settings.pop("training")),
            scheduler=PlateauConfig(**settings.pop("scheduler")),
            early_stopping=EarlyStopConfig(**settings.pop("early_stopping")),
            **settings,
        )
