"""Configuration for a fixed-budget, full-network fine-tuning arm."""

from dataclasses import dataclass
from pathlib import Path

from puzzle_pilot.data.storage import read_json

from .config import SupervisedConfig

DATASET = Path("datasets/v1.0")
DATASET_SHA = "616c0ec822a6d01991d9ea4c88882c83dca7bd7dc0a3c5bed431814aac9a7b57"
LEGACY = Path("datasets/v0.1")
LEGACY_SHA = "fc74a611415a4ab88741f6aeb7db7a29edbeede8d4bcc9f87d0eeb7cd6650707"
OUTPUT = Path("experiments/phase6b")
BASELINE_TRIALS = 20
BOOTSTRAP_RESAMPLES = 10000


@dataclass(frozen=True, slots=True)
class FineTuningConfig:
    """All optimizer and update budget settings for an independently resumable arm."""

    arm: str
    provenance: str
    updates: int
    validation_interval: int
    size_updates: dict[str, int]
    training: SupervisedConfig

    def __post_init__(self) -> None:
        if (self.arm, self.provenance) not in (
            ("a", "stratified"),
            *((arm, "combined") for arm in "bcde"),
        ):
            raise ValueError("Expected stratified A or combined B through E")
        if (
            type(self.updates) is not int
            or type(self.validation_interval) is not int
            or self.validation_interval < 1
            or self.updates < 1
            or any(type(n) is not int or n < 1 for n in self.size_updates.values())
            or sum(self.size_updates.values()) != self.updates
            or any(not 4 <= int(size) <= 8 for size in self.size_updates)
        ):
            raise ValueError("Invalid fixed-update fine-tuning budget")
        if self.training.num_workers or self.training.pin_memory:
            raise ValueError("Matched fine-tuning uses the recorded single-process loader")

    @property
    def name(self) -> str:
        return f"v2_{self.arm}_seed{self.training.seed}"

    @property
    def milestones(self) -> tuple[int, ...]:
        return (
            *range(self.validation_interval, self.updates, self.validation_interval),
            self.updates,
        )

    @classmethod
    def load(cls, path: Path) -> FineTuningConfig:
        """Load explicit, version-controlled experiment settings."""
        values = read_json(path)
        values["training"] = SupervisedConfig(**values["training"])
        return cls(**values)
