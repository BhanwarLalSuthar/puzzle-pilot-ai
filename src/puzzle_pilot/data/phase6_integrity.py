"""Deep verification for variable training counts and separate policy provenance."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from puzzle_pilot.evaluation.baselines import Observation, forced_actions, singleton_cells

from .dataset_config import SPLITS
from .encoding import FeatureChannel
from .integrity import (
    METADATA_FILES,
    DatasetIntegrityError,
    VerificationReport,
    _verify_files,
    _verify_puzzles,
    _verify_rows,
)
from .phase6_config import Phase6Config
from .phase6_pool import generation_seed
from .sampling import stratified_samples
from .storage import (
    PHASE6_STORAGE_SCHEMA_VERSION,
    Arrays,
    SemanticDigest,
    describe_arrays,
    load_shard,
    read_json,
    read_puzzles,
    shard_path,
    state_digest,
)

EXCLUSIONS = "excluded_puzzles.json"


def provenance_path(size: int) -> str:
    """Privileged metadata shares the training shard's state-ID order."""
    return f"train/size_{size}.provenance.jsonl"


def phase6_digest(config: Phase6Config, records: list[dict], exclusion: list[str], sha: str):
    """Hash new semantic data whilst preserving the legacy digest format."""
    digest = SemanticDigest(config.feature_schema_version, records, PHASE6_STORAGE_SCHEMA_VERSION)
    digest.add_metadata("source_exclusions", exclusion)
    digest.add_metadata("frozen_checkpoint", sha)
    for record in records:
        digest.add_metadata("puzzle_provenance", record)
    return digest


def _verify_provenance(
    arrays: Arrays, metadata: list[dict], records: list[dict], solutions: list, config: Phase6Config
) -> Counter[int]:
    counts: Counter[int] = Counter()
    standard: dict[int, set[str]] = defaultdict(set)
    trajectories = defaultdict(list)
    if len(metadata) != len(arrays["features"]):
        raise ValueError("Training provenance count differs from shard rows")
    regions = {
        int(index): np.asarray(records[index]["regions"], dtype=np.intp)
        for index in np.unique(arrays["puzzle_indices"])
    }
    singletons = {index: singleton_cells(layout) for index, layout in regions.items()}
    for i, entry in enumerate(metadata):
        index = int(arrays["puzzle_indices"][i])
        legal, correct = arrays["legal_action_masks"][i], arrays["correct_action_masks"][i]
        depth = int(arrays["placed_queen_counts"][i])
        state_id = bytes(arrays["state_ids"][i]).decode("ascii")
        sources, policy = entry["sources"], entry["policy"]
        expected = {
            "state_id": state_id,
            "puzzle_index": index,
            "fingerprint": records[index]["fingerprint"],
            "depth": depth,
            "remaining": len(regions[index]) - depth,
            "legal_count": int(legal.sum()),
            "correct_count": int(correct.sum()),
            "singleton_available": bool(np.any(legal & singletons[index])),
            "forced_available": bool(forced_actions(Observation(regions[index], legal)).size),
        }
        if any(entry.get(k) != v for k, v in expected.items()) or sources not in (
            ["stratified"],
            ["expert_corrected"],
            ["stratified", "expert_corrected"],
        ):
            raise ValueError(f"Incorrect training provenance at state {state_id}")
        if "stratified" in sources:
            standard[index].add(state_id)
        if "expert_corrected" in sources:
            proposed = policy["proposal"]
            legal_ids, correct_ids = (
                np.flatnonzero(legal).tolist(),
                np.flatnonzero(correct).tolist(),
            )
            hit = proposed in correct_ids
            expected_action = proposed if hit else correct_ids[0]
            if (
                type(proposed) is not int
                or proposed not in legal_ids
                or not 0 < policy["probability"] <= 1
                or policy["correct_actions"] != correct_ids
                or policy["proposal_correct"] is not hit
                or policy["intervention"] is not (not hit)
                or policy["applied_action"] != expected_action
                or policy["expert_correction"] != (None if hit else expected_action)
            ):
                raise ValueError(f"Invalid expert correction at state {state_id}")
            placed = set(np.flatnonzero(arrays["features"][i, FeatureChannel.QUEENS]).tolist())
            trajectories[index].append((depth, placed, expected_action))
        elif policy is not None:
            raise ValueError("Stratified-only rows cannot have policy provenance")
        counts[index] += 1
    for index in counts:
        trajectory = sorted(trajectories[index], key=lambda row: row[0])
        solution = set(records[index]["audit"]["solution_action_ids"])
        if len(standard[index]) != config.samples_per_puzzle or len(trajectory) != len(solution):
            raise ValueError("Puzzle is missing stratified or corrected states")
        queens: set[int] = set()
        for depth, placed, action in trajectory:
            if depth != len(queens) or placed != queens or action in queens:
                raise ValueError("Corrected trajectory has an invalid transition")
            queens.add(action)
        if queens != solution:
            raise ValueError("Corrected trajectory did not reach the unique verified solution")
        if solutions:
            expected = {
                state_digest(sample.state_id).decode("ascii")
                for sample in stratified_samples(
                    solutions[index],
                    config.samples_per_puzzle,
                    seed=records[index]["sampling"]["seed"],
                )
            }
            if expected != standard[index]:
                raise ValueError("Stratified provenance disagrees with the seeded sampler")
    return counts


def verify_phase6(root: Path, *, deep: bool) -> VerificationReport:
    """Verify all checksummed arrays and the exact split and intervention references."""
    config = Phase6Config.load(root / "config.json")
    manifest = read_json(root / "manifest.json")
    shards = [(shard_path(split, size), size, split) for size in config.sizes for split in SPLITS]
    files = METADATA_FILES | {EXCLUSIONS} | {name for name, *_ in shards}
    files |= {provenance_path(size) for size in config.sizes}
    _verify_files(root, files | {"manifest.json"})
    records = read_puzzles(root / "puzzles.jsonl")
    exclusion = read_json(root / EXCLUSIONS)
    excluded = set(exclusion)
    if exclusion != sorted(excluded) or any(p["fingerprint"] in excluded for p in records):
        raise DatasetIntegrityError("Prior canonical exclusions were violated")
    groups = Counter(
        (p["board_size"], p["split"], p["generation_config"]["strategy"]) for p in records
    )
    requested = Counter(
        {
            (size, split, mode): count
            for size in config.sizes
            for split in SPLITS
            for mode, count in config.mode_targets(size, split).items()
        }
    )
    if any(n > requested[group] for group, n in groups.items()):
        raise DatasetIntegrityError("Unknown generation group or split quota overshoot")
    for puzzle in records:
        mode = puzzle["generation_config"]["strategy"]
        if puzzle["seed_provenance"]["generator_seed"] != generation_seed(
            config, puzzle["board_size"], puzzle["split"], mode
        ):
            raise DatasetIntegrityError("Split and generation seed do not match the frozen plan")
    status = "complete" if groups == requested else "partial"
    counts = Counter((p["board_size"], p["split"]) for p in records)
    identities, solutions = _verify_puzzles(records, config, deep, expected_counts=counts)
    digest = phase6_digest(config, records, exclusion, manifest["frozen_checkpoint_sha256"])
    seen: set[bytes] = set()
    verified_distribution = {str(size): {} for size in config.sizes}
    summaries = manifest["shards"]
    if set(summaries) != {name for name, *_ in shards}:
        raise DatasetIntegrityError("Incorrect Phase 6A shard inventory")
    for relative, size, split in shards:
        count = counts[size, split]
        quota = count * config.samples_per_puzzle
        rows = summaries[relative]["features"]["shape"][0]
        if (split != "train" and rows != quota) or rows < quota or rows > (quota + count * size):
            raise DatasetIntegrityError("Shard sample count outside the planned bounds")
        arrays = load_shard(root / relative, size, rows)
        if describe_arrays(arrays) != summaries[relative]:
            raise DatasetIntegrityError("Shard dimensions or dtypes differ from the manifest")
        metadata = read_puzzles(root / provenance_path(size)) if split == "train" else None
        per_puzzle = (
            Counter(entry["puzzle_index"] for entry in metadata) if metadata is not None else None
        )
        _verify_rows(
            arrays,
            relative,
            size,
            split,
            config,
            records,
            identities,
            solutions,
            seen,
            expected_samples=per_puzzle,
        )
        if metadata is not None:
            _verify_provenance(arrays, metadata, records, solutions, config)
            digest.add_metadata(provenance_path(size), metadata)
        digest.add_shard(relative, arrays)
        verified_distribution[str(size)][split] = {"puzzles": count, "samples": rows}
    expected = {
        "dataset_version": config.dataset_version,
        "configuration": read_json(root / "config.json"),
        "status": status,
        "storage_schema_version": PHASE6_STORAGE_SCHEMA_VERSION,
        "feature_schema_version": config.feature_schema_version,
        "requested_puzzles": sum(requested.values()),
        "actual_puzzles": len(records),
        "actual_samples": len(seen),
        "counts_by_size_and_split": verified_distribution,
        "semantic_fingerprint": digest.hexdigest(),
        "reserved_predictions_performed": False,
        "files": {name: (root / name).stat().st_size for name in files},
    }
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise DatasetIntegrityError("Phase 6A manifest differs from verified content")
    return VerificationReport(manifest, len(records), len(seen), deep)
