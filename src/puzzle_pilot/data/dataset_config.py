"""Validated JSON inputs for reproducible dataset builds."""

import json
import math
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from puzzle_pilot.solvers import RowStrategy

from .encoding import FEATURE_SCHEMA_VERSION

SPLITS = ("train", "validation", "test")


def _integer(value: object, minimum: int, field: str) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _fields(value: object, expected: set[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError(f"{field} must contain exactly: {', '.join(sorted(expected))}")
    return value


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Settings passed to the existing procedural generator and expert solver."""

    max_plant_nodes: int
    protect_seeds: bool | None
    solver_strategy: RowStrategy
    forward_checking: bool

    @classmethod
    def from_dict(cls, data: object) -> GeneratorConfig:
        """Validate generator options, including the growth-mode override."""
        options = _fields(
            data,
            {"max_plant_nodes", "protect_seeds", "solver_strategy", "forward_checking"},
            "generator",
        )
        protect, forward = options["protect_seeds"], options["forward_checking"]
        if (protect is not None and type(protect) is not bool) or type(forward) is not bool:
            raise ValueError("Invalid generator protect_seeds or forward_checking setting")
        return cls(
            _integer(options["max_plant_nodes"], 1, "max_plant_nodes"),
            protect,
            RowStrategy(options["solver_strategy"]),
            forward,
        )


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    """Configuration normalized to sorted board sizes and canonical split order."""

    dataset_version: str
    feature_schema_version: int
    master_seed: int
    puzzle_counts: tuple[tuple[int, int], ...]
    samples_per_puzzle: int
    sampling_method: str
    split_ratios: tuple[float, float, float]
    generator: GeneratorConfig
    max_candidate_attempts: int
    max_seconds_per_size: float | None
    output_directory: Path

    @classmethod
    def load(cls, path: Path) -> DatasetConfig:
        """Load a UTF-8 JSON config. Output paths resolve from the working directory."""
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: object) -> DatasetConfig:
        """Reject unsupported schemas, invalid budgets, and impossible sample counts."""
        values = _fields(data, set(cls.__dataclass_fields__), "dataset config")
        version = values["dataset_version"]
        if not isinstance(version, str) or not re.fullmatch(
            r"v[0-9]+\.[0-9]+(?:\.[0-9]+)?", version
        ):
            raise ValueError("dataset_version must look like v0.1 or v1.0.0")
        schema = _integer(values["feature_schema_version"], 1, "feature_schema_version")
        if schema != FEATURE_SCHEMA_VERSION:
            raise ValueError("Unsupported feature_schema_version")
        method = values["sampling_method"]
        if method != "stratified":
            raise ValueError("Phase 3B supports the stratified sampling_method")
        samples = _integer(values["samples_per_puzzle"], 1, "samples_per_puzzle")
        counts = values["puzzle_counts"]
        if not isinstance(counts, dict) or not counts:
            raise ValueError("puzzle_counts must map board sizes to positive counts")
        sizes = []
        for key, count in counts.items():
            if not isinstance(key, str) or not re.fullmatch(r"[1-9][0-9]*", key):
                raise ValueError("puzzle_counts keys must be canonical decimal size strings")
            size = _integer(int(key), 4, "board size")
            if samples.bit_length() > size:
                raise ValueError(f"samples_per_puzzle exceeds the subset capacity at size {size}")
            sizes.append((size, _integer(count, 1, f"puzzle_counts[{size}]")))

        raw_ratios = _fields(values["split_ratios"], set(SPLITS), "split_ratios")
        ratios = tuple(raw_ratios[split] for split in SPLITS)
        if any(type(r) not in (float, int) or not 0 <= r <= 1 for r in ratios):
            raise ValueError("Split ratios must be finite numbers in [0, 1]")
        if sum(Fraction(str(ratio)) for ratio in ratios) != 1:
            raise ValueError("Split ratios must sum to exactly 1")
        budget = values["max_seconds_per_size"]
        if budget is not None and (type(budget) not in (int, float) or not 0 < budget < math.inf):
            raise ValueError("max_seconds_per_size must be null or positive and finite")
        output = values["output_directory"]
        if not isinstance(output, str) or not output.strip():
            raise ValueError("output_directory must be a nonempty path")
        return cls(
            version,
            schema,
            _integer(values["master_seed"], 0, "master_seed"),
            tuple(sorted(sizes)),
            samples,
            method,
            ratios,
            GeneratorConfig.from_dict(values["generator"]),
            _integer(values["max_candidate_attempts"], 1, "max_candidate_attempts"),
            budget,
            Path(output),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the effective configuration in the same shape as the input file."""
        return asdict(self) | {
            "puzzle_counts": {str(size): count for size, count in self.puzzle_counts},
            "split_ratios": dict(zip(SPLITS, self.split_ratios, strict=True)),
            "output_directory": str(self.output_directory),
        }
