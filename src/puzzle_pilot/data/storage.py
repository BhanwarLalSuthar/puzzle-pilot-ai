"""Pickle-free shard schema, JSON metadata, and stable content identifiers."""

import json
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from .encoding import FeatureChannel
from .sample import StateIdentity

STORAGE_SCHEMA_VERSION = 1
PHASE6_STORAGE_SCHEMA_VERSION = 2
NO_EXPERT_ACTION = -1
type Arrays = dict[str, NDArray[Any]]


class PuzzleRecord(TypedDict):
    """One puzzle's public layout, provenance, and separate audit answer."""

    puzzle_index: int
    fingerprint: str
    board_size: int
    regions: list[list[int]]
    split: str
    seed_provenance: dict[str, Any]
    generation_config: dict[str, Any]
    region_sizes: list[int]
    singleton_regions: int
    region_size_std: float
    solver_statistics: dict[str, Any]
    verified_unique: bool
    sampling: dict[str, Any]
    audit: dict[str, Any]


def json_bytes(value: object) -> bytes:
    """Serialize JSON with a stable UTF-8 representation."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def write_json(path: Path, value: object) -> None:
    """Write human-readable, UTF-8 JSON."""
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def read_json(path: Path) -> Any:
    """Load a JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_puzzles(path: Path, records: Iterable[PuzzleRecord]) -> None:
    """Write one JSON record per puzzle in dataset index order."""
    with path.open("wb") as stream:
        for record in records:
            stream.write(json_bytes(record) + b"\n")


def read_puzzles(path: Path) -> list[PuzzleRecord]:
    """Read JSONL without interpreting arrays or executable objects."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def shard_path(split: str, size: int) -> str:
    """Return the relative filename for one split and board size."""
    return f"{split}/size_{size}.npz"


def shard_schema(size: int, rows: int) -> dict[str, tuple[tuple[int, ...], str]]:
    """Return expected shapes and explicit on-disk NumPy dtypes."""
    return {
        "features": ((rows, len(FeatureChannel), size, size), "<f4"),
        "legal_action_masks": ((rows, size**2), "|b1"),
        "correct_action_masks": ((rows, size**2), "|b1"),
        "target_distributions": ((rows, size**2), "<f4"),
        "puzzle_indices": ((rows,), "<i8"),
        "placed_queen_counts": ((rows,), "<i4"),
        "expert_action_ids": ((rows,), "<i8"),
        "state_ids": ((rows,), "|S64"),
    }


def new_shard(size: int, rows: int) -> Arrays:
    """Allocate one set of numeric buffers, including valid empty shards."""
    return {
        name: np.empty(shape, dtype=dtype)
        for name, (shape, dtype) in shard_schema(size, rows).items()
    }


def describe_arrays(arrays: Arrays) -> dict[str, Any]:
    """Describe physical dimensions and dtype for the manifest."""
    return {
        name: {"shape": list(array.shape), "dtype": array.dtype.str}
        for name, array in arrays.items()
    }


def load_shard(path: Path, size: int, rows: int) -> Arrays:
    """Load exactly the expected NumPy arrays with pickle disabled."""
    schema = shard_schema(size, rows)
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        if sorted(archive.files) != sorted(schema):
            raise ValueError(f"{path.name}: missing or unexpected numerical fields")
        for name, (shape, dtype) in schema.items():
            value = archive[name]
            if value.shape != shape or value.dtype.str != dtype:
                raise ValueError(f"{path.name}: invalid shape or dtype for {name}")
            arrays[name] = value
    return arrays


def state_digest(identity: StateIdentity) -> bytes:
    """Encode the oriented state key as 64 ASCII bytes."""
    payload = [identity.puzzle_id, identity.oriented_layout_id, identity.placed_action_ids]
    return sha256(json_bytes(payload)).hexdigest().encode("ascii")


class SemanticDigest:
    """Hash logical puzzle records and decoded arrays with unambiguous framing."""

    def __init__(
        self,
        feature_schema: int,
        records: Iterable[PuzzleRecord],
        storage_schema: int = STORAGE_SCHEMA_VERSION,
    ) -> None:
        self._hash = sha256()
        self._update(json_bytes(["puzzle-pilot/semantic", storage_schema, feature_schema]))
        for record in records:
            self._update(
                json_bytes(
                    [
                        record["puzzle_index"],
                        record["fingerprint"],
                        record["split"],
                        record["regions"],
                        record["audit"]["solution_action_ids"],
                    ]
                )
            )

    def _update(self, data: bytes | memoryview) -> None:
        self._hash.update(len(data).to_bytes(8, "big"))
        self._hash.update(data)

    def add_metadata(self, name: str, value: object) -> None:
        """Include versioned provenance without depending on JSON whitespace or timestamps."""
        self._update(json_bytes([name, value]))

    def add_shard(self, relative_path: str, arrays: Arrays) -> None:
        """Add arrays in name order, independent of ZIP metadata and compression."""
        self._update(json_bytes(relative_path))
        for name, array in sorted(arrays.items()):
            self._update(json_bytes([name, array.dtype.str, array.shape]))
            data = memoryview(np.ascontiguousarray(array)).cast("B") if array.size else b""
            self._update(data)

    def hexdigest(self) -> str:
        """Return the stable content fingerprint."""
        return self._hash.hexdigest()
