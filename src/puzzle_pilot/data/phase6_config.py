"""Explicit Phase 6A split quotas, growth mixtures, and finite generation budgets."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from puzzle_pilot.generation.benchmark import STRATEGIES

from .dataset_config import SPLITS
from .encoding import FEATURE_SCHEMA_VERSION
from .storage import read_json


@dataclass(frozen=True, slots=True)
class Phase6Config:
    """The pilot configuration stays independent from the fine-tuning data request."""

    dataset_version: str
    master_seed: int
    reserved_seed: int
    output_directory: str
    counts: dict[str, dict[str, int]]
    mixture: dict[str, dict[str, int]]
    max_attempts_per_group: int
    max_seconds_per_group: float
    samples_per_puzzle: int = 12
    feature_schema_version: int = FEATURE_SCHEMA_VERSION
    sampling_method: str = "stratified"
    policy_batch_size: int = 64

    def __post_init__(self) -> None:
        if (
            type(self.master_seed) is not int
            or type(self.reserved_seed) is not int
            or self.master_seed < 0
            or self.reserved_seed < 0
            or self.master_seed == self.reserved_seed
        ):
            raise ValueError("Use independent nonnegative development and reserved seeds")
        if not self.counts or self.counts.keys() != self.mixture.keys():
            raise ValueError("Each size needs both split quotas and a generation mixture")
        if (
            type(self.max_attempts_per_group) is not int
            or self.max_attempts_per_group < 1
            or not isfinite(self.max_seconds_per_group)
            or self.max_seconds_per_group <= 0
            or type(self.samples_per_puzzle) is not int
            or self.samples_per_puzzle < 1
            or type(self.policy_batch_size) is not int
            or self.policy_batch_size < 1
            or self.sampling_method != "stratified"
            or self.feature_schema_version != FEATURE_SCHEMA_VERSION
        ):
            raise ValueError("Invalid collection, sampling, or generation budget")
        for key, quotas in self.counts.items():
            size = int(key)
            if str(size) != key or not 4 <= size <= 8 or self.samples_per_puzzle >= 2**size:
                raise ValueError("Unsupported board size or subset count")
            if set(quotas) != set(SPLITS) or any(
                type(n) is not int or n < 1 for n in quotas.values()
            ):
                raise ValueError("Supply positive integer quotas for all three splits")
            mixture = self.mixture[key]
            if (
                not set(mixture) <= STRATEGIES.keys()
                or sum(mixture.values()) != 100
                or any(type(weight) is not int or weight <= 0 for weight in mixture.values())
            ):
                raise ValueError("Mixture weights must be positive integers summing to 100")

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(sorted(map(int, self.counts)))

    def mode_targets(self, size: int, split: str) -> dict[str, int]:
        """Apportion exact split quotas by largest remainder with lexical tie-breaking."""
        quotas = self.mixture[str(size)]
        total = self.counts[str(size)][split]
        products = {mode: total * weight for mode, weight in quotas.items()}
        targets = {mode: value // 100 for mode, value in products.items()}
        remaining = total - sum(targets.values())
        for mode in sorted(products, key=lambda m: (-(products[m] % 100), m))[:remaining]:
            targets[mode] += 1
        return {mode: count for mode, count in sorted(targets.items()) if count}

    @classmethod
    def load(cls, path: Path) -> Phase6Config:
        """Read a dedicated Phase 6A configuration."""
        return cls(**read_json(path))
