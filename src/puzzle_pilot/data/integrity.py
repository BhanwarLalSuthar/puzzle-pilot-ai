"""Reload and verify a published or staged dataset without trusting its flags."""

from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile

import numpy as np

from puzzle_pilot.environment import PuzzleBoard, decode_action

from .dataset_config import SPLITS, DatasetConfig
from .encoding import FeatureChannel, encode_state
from .sample import SamplingMethod, StateIdentity, TrainingSample, state_identity
from .splitting import derive_seed, split_counts
from .statistics import DatasetStatistics
from .storage import (
    NO_EXPERT_ACTION,
    PHASE6_STORAGE_SCHEMA_VERSION,
    STORAGE_SCHEMA_VERSION,
    Arrays,
    PuzzleRecord,
    SemanticDigest,
    describe_arrays,
    load_shard,
    read_json,
    read_puzzles,
    shard_path,
    state_digest,
)
from .targets import VerifiedSolution, build_targets
from .validation import validate_sample

if TYPE_CHECKING:
    from .phase6_config import Phase6Config

METADATA_FILES = {"config.json", "puzzles.jsonl", "statistics.json"}


class DatasetIntegrityError(ValueError):
    """A dataset artifact failed a checksum, schema, or semantic check."""


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Observed dataset totals from a reload of the saved artifacts."""

    manifest: dict[str, Any]
    puzzles_verified: int
    samples_verified: int
    deep: bool


def sha256_file(path: Path) -> str:
    """Hash a file without loading the full artifact into memory."""
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def expected_distribution(config: DatasetConfig) -> dict[str, dict[str, dict[str, int]]]:
    """Derive puzzle and sample quotas from the effective config."""
    return {
        str(size): {
            split: {"puzzles": count, "samples": count * config.samples_per_puzzle}
            for split, count in split_counts(total, config.split_ratios).items()
        }
        for size, total in config.puzzle_counts
    }


def _verify_files(root: Path, expected: set[str]) -> None:
    checksums = read_json(root / "checksums.json")
    actual = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual != expected | {"checksums.json"}:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected - {"checksums.json"})
        raise DatasetIntegrityError(
            f"File inventory differs: missing={missing}, extra={unexpected}"
        )
    if not isinstance(checksums, dict) or checksums.keys() != expected:
        raise DatasetIntegrityError("Checksum inventory differs from the expected artifacts")
    for relative in sorted(expected):
        file = root / relative
        if file.is_symlink() or sha256_file(file) != checksums[relative]:
            raise DatasetIntegrityError(f"SHA-256 mismatch: {relative}")


def _verify_puzzles(
    records: list[PuzzleRecord],
    config: DatasetConfig | Phase6Config,
    deep: bool,
    expected_counts: Counter[tuple[int, str]] | None = None,
) -> tuple[list[StateIdentity], list[VerifiedSolution]]:
    identities = []
    solutions = []
    fingerprints = set()
    observed: Counter[tuple[int, str]] = Counter()
    for index, record in enumerate(records):
        try:
            if type(record["puzzle_index"]) is not int or record["puzzle_index"] != index:
                raise ValueError("Puzzle index does not match JSONL order")
            board = PuzzleBoard(record["regions"])
            identity = state_identity(board)
            size, split = record["board_size"], record["split"]
            if type(size) is not int or size != board.size or split not in SPLITS:
                raise ValueError("Invalid board size or split assignment")
            if record["fingerprint"] != identity.puzzle_id:
                raise ValueError("Canonical fingerprint does not match region layout")
            if identity.puzzle_id in fingerprints:
                raise ValueError("Duplicate canonical fingerprint across dataset")
            if record["verified_unique"] is not True:
                raise ValueError("Puzzle metadata does not assert verified uniqueness")
            region_sizes = np.bincount(board.regions.ravel(), minlength=size)
            if (
                record["region_sizes"] != region_sizes.tolist()
                or record["singleton_regions"] != int(np.count_nonzero(region_sizes == 1))
                or record["region_size_std"] != float(region_sizes.std())
            ):
                raise ValueError("Region metadata disagrees with the layout")
            if record["sampling"] != {
                "method": config.sampling_method,
                "samples_per_puzzle": config.samples_per_puzzle,
                "include_empty": True,
                "seed": derive_seed(config.master_seed, "sample", size, identity.puzzle_id),
            }:
                raise ValueError("Sampling metadata disagrees with the configuration")
            if deep:
                solutions.append(VerifiedSolution(board, record["audit"]["solution_action_ids"]))
        except (ValueError, TypeError, KeyError) as exc:
            raise DatasetIntegrityError(f"puzzles.jsonl puzzle {index}: {exc}") from exc
        fingerprints.add(identity.puzzle_id)
        observed[size, split] += 1
        identities.append(identity)
    expected = (
        expected_counts
        if expected_counts is not None
        else Counter(
            {
                (size, split): count
                for size, total in config.puzzle_counts
                for split, count in split_counts(total, config.split_ratios).items()
            }
        )
    )
    if observed != expected:
        raise DatasetIntegrityError(
            "Puzzle counts or split assignments disagree with the configuration"
        )
    return identities, solutions


def _verify_rows(
    arrays: Arrays,
    relative: str,
    size: int,
    split: str,
    config: DatasetConfig | Phase6Config,
    records: list[PuzzleRecord],
    identities: list[StateIdentity],
    solutions: list[VerifiedSolution],
    seen: set[bytes],
    expected_samples: Counter[int] | None = None,
) -> None:
    expected_indices = {
        p["puzzle_index"] for p in records if p["split"] == split and p["board_size"] == size
    }
    counts: Counter[int] = Counter()
    depths: dict[int, set[int]] = {}
    boards: dict[int, PuzzleBoard] = {}
    for row, reference in enumerate(arrays["puzzle_indices"]):
        index = int(reference)
        try:
            if index not in expected_indices:
                raise ValueError("Puzzle reference does not belong to this split and size")
            if arrays["expert_action_ids"][row] != NO_EXPERT_ACTION:
                raise ValueError("Stratified samples must use the missing expert action sentinel")
            features = arrays["features"][row]
            placed = tuple(np.flatnonzero(features[FeatureChannel.QUEENS]).tolist())
            base = identities[index]
            identity = StateIdentity(base.puzzle_id, base.oriented_layout_id, placed)
            state_id = bytes(arrays["state_ids"][row])
            if state_id != state_digest(identity):
                raise ValueError("State ID does not match oriented layout and queen placements")
            if state_id in seen:
                raise ValueError("Duplicate state ID")
            depth = int(arrays["placed_queen_counts"][row])
            sample = TrainingSample(
                config.feature_schema_version,
                identity,
                size,
                features,
                arrays["legal_action_masks"][row],
                arrays["correct_action_masks"][row],
                arrays["target_distributions"][row],
                None,
                depth,
                size - depth,
                SamplingMethod.STRATIFIED,
            )
            validate_sample(sample)
            if solutions:
                solution = solutions[index]
                if index not in boards:
                    boards[index] = solution.empty_board()
                board = boards[index]
                board.reset()
                for action in placed:
                    board.place_queen(*decode_action(action, size))
                targets = build_targets(board, solution)
                if not np.array_equal(features, encode_state(board)):
                    raise ValueError("Recomputed observable features differ")
                for name in ("legal_action_mask", "correct_action_mask", "target_distribution"):
                    if not np.array_equal(getattr(sample, name), getattr(targets, name)):
                        raise ValueError(f"Recomputed {name} differs")
            counts[index] += 1
            depths.setdefault(index, set()).add(depth)
            seen.add(state_id)
        except (TypeError, ValueError) as exc:
            raise DatasetIntegrityError(f"{relative} sample {row}, puzzle {index}: {exc}") from exc
    expected_depths = set(range(min(size, config.samples_per_puzzle)))
    for index in expected_indices:
        quota = config.samples_per_puzzle if expected_samples is None else expected_samples[index]
        if counts[index] != quota or depths.get(index) != expected_depths:
            raise DatasetIntegrityError(
                f"{relative}: wrong sample count or depths for puzzle {index}"
            )


def _verify(root: Path, deep: bool) -> VerificationReport:
    config = DatasetConfig.load(root / "config.json")
    distribution = expected_distribution(config)
    shards = [
        (shard_path(split, size), size, split, distribution[str(size)][split]["samples"])
        for size, _ in config.puzzle_counts
        for split in SPLITS
    ]
    files = METADATA_FILES | {relative for relative, *_ in shards}
    _verify_files(root, files | {"manifest.json"})
    manifest = read_json(root / "manifest.json")
    total = sum(count for _, count in config.puzzle_counts)
    expected = {
        "dataset_version": config.dataset_version,
        "feature_schema_version": config.feature_schema_version,
        "storage_schema_version": STORAGE_SCHEMA_VERSION,
        "status": "complete",
        "master_seed": config.master_seed,
        "configuration": config.to_dict(),
        "requested_puzzles": total,
        "actual_puzzles": total,
        "requested_samples": total * config.samples_per_puzzle,
        "actual_samples": total * config.samples_per_puzzle,
        "counts_by_size_and_split": distribution,
        "files": {relative: (root / relative).stat().st_size for relative in files},
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise DatasetIntegrityError(f"Manifest field disagrees with verified dataset: {key}")
    if manifest.get("shards", {}).keys() != {relative for relative, *_ in shards}:
        raise DatasetIntegrityError("Manifest shard inventory mismatch")

    records = read_puzzles(root / "puzzles.jsonl")
    if len(records) != total:
        raise DatasetIntegrityError("Puzzle metadata count differs from manifest")
    identities, solutions = _verify_puzzles(records, config, deep)
    digest = SemanticDigest(config.feature_schema_version, records)
    seen: set[bytes] = set()
    stats = DatasetStatistics()
    for relative, size, split, rows in shards:
        try:
            arrays = load_shard(root / relative, size, rows)
        except (ValueError, OSError, BadZipFile) as exc:
            raise DatasetIntegrityError(f"{relative}: {exc}") from exc
        if manifest["shards"][relative] != describe_arrays(arrays):
            raise DatasetIntegrityError(f"Manifest array schema mismatch: {relative}")
        _verify_rows(arrays, relative, size, split, config, records, identities, solutions, seen)
        digest.add_shard(relative, arrays)
        stats.add_shard(size, split, arrays, (root / relative).stat().st_size)
        del arrays
    if digest.hexdigest() != manifest.get("semantic_fingerprint"):
        raise DatasetIntegrityError("Semantic fingerprint mismatch")
    stored_stats = read_json(root / "statistics.json")
    if stats.summarize(records, stored_stats["generation"]) != stored_stats:
        raise DatasetIntegrityError("Dataset statistics disagree with the saved shards")
    return VerificationReport(manifest, len(records), len(seen), deep)


def verify_dataset(root: Path, *, deep: bool = False) -> VerificationReport:
    """Reload all shards. Deep mode also solves every puzzle and replays every state."""
    try:
        if read_json(root / "manifest.json").get("storage_schema_version") == (
            PHASE6_STORAGE_SCHEMA_VERSION
        ):
            from .phase6_integrity import verify_phase6

            return verify_phase6(root, deep=deep)
        return _verify(root, deep)
    except DatasetIntegrityError:
        raise
    except (AttributeError, KeyError, OSError, TypeError, ValueError, BadZipFile) as exc:
        raise DatasetIntegrityError(f"{root}: invalid dataset artifact: {exc}") from exc
