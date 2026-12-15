"""Build, validate, and publish a versioned puzzle dataset."""

import platform
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.generation import GeneratedPuzzle, PuzzleGenerator
from puzzle_pilot.solvers import BacktrackingSolver

from .dataset_config import SPLITS, DatasetConfig
from .integrity import METADATA_FILES, expected_distribution, sha256_file, verify_dataset
from .sampling import stratified_samples
from .splitting import assign_splits, derive_seed, split_counts
from .statistics import DatasetStatistics
from .storage import (
    NO_EXPERT_ACTION,
    STORAGE_SCHEMA_VERSION,
    PuzzleRecord,
    SemanticDigest,
    describe_arrays,
    new_shard,
    read_puzzles,
    shard_path,
    state_digest,
    write_json,
    write_puzzles,
)
from .targets import VerifiedSolution


class DatasetBuildError(RuntimeError):
    """A requested dataset could not be completed within the configured budget."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        self.diagnostics = diagnostics
        super().__init__(message)


def _record(puzzle: GeneratedPuzzle) -> PuzzleRecord:
    metadata, metrics = puzzle.metadata, puzzle.metrics
    return {
        "puzzle_index": -1,
        "fingerprint": metrics.fingerprint,
        "board_size": metrics.size,
        "regions": puzzle.board.regions.tolist(),
        "split": "",
        "seed_provenance": {
            "generator_seed": metadata.seed,
            "candidate_seed": metadata.candidate_seed,
            "candidate_index": metadata.candidate_index,
            "attempts_since_previous_acceptance": metrics.attempts,
        },
        "generation_config": {
            "max_attempts": metadata.max_attempts,
            "max_plant_nodes": metadata.max_plant_nodes,
            "protect_seeds": metadata.protect_seeds,
            "require_unique": metadata.require_unique,
            "solver_strategy": metrics.solver_strategy,
            "forward_checking": metrics.forward_checking,
        },
        "region_sizes": list(metrics.region_sizes),
        "singleton_regions": metrics.singleton_regions,
        "region_size_std": metrics.std_region_size,
        "solver_statistics": asdict(metrics.uniqueness_stats),
        "verified_unique": metrics.is_unique,
        "sampling": {},
        "audit": {"solution_action_ids": [action.action_id for action in puzzle.expert.actions]},
    }


def _retained(
    path: Path | None, config: DatasetConfig
) -> tuple[list[PuzzleRecord], dict[str, Any] | None]:
    if path is None:
        return [], None
    manifest = verify_dataset(path).manifest
    records = read_puzzles(path / "puzzles.jsonl")
    quotas = {
        (size, split): count
        for size, total in config.puzzle_counts
        for split, count in split_counts(total, config.split_ratios).items()
    }
    retained = Counter((record["board_size"], record["split"]) for record in records)
    if any(count > quotas.get(key, 0) for key, count in retained.items()):
        raise ValueError("New quotas cannot fit the retained per-size split assignments")
    return records, {
        "dataset_version": manifest["dataset_version"],
        "semantic_fingerprint": manifest["semantic_fingerprint"],
    }


def _generate_records(
    config: DatasetConfig, records: list[PuzzleRecord], progress: Callable[[str], None] | None
) -> dict[str, Any]:
    options = config.generator
    solver = BacktrackingSolver(options.solver_strategy, options.forward_checking)
    diagnostics = {}
    complete = True
    for size, target in config.puzzle_counts:
        existing = {p["fingerprint"] for p in records if p["board_size"] == size}
        seed = derive_seed(config.master_seed, "candidate", size)
        generation = {}
        needed = target - len(existing)
        if needed:
            batch = PuzzleGenerator(
                seed,
                solver=solver,
                max_plant_nodes=options.max_plant_nodes,
                protect_seeds=options.protect_seeds,
            ).generate_batch(
                needed,
                size=size,
                require_unique=True,
                max_attempts=config.max_candidate_attempts,
                max_seconds=config.max_seconds_per_size,
                exclude_fingerprints=existing,
            )
            records.extend(_record(puzzle) for puzzle in batch.puzzles)
            complete &= batch.complete
            generation = asdict(batch.stats) | {"stop_reason": batch.stop_reason}
        else:
            generation = dict.fromkeys(
                (
                    "attempts",
                    "valid_candidates",
                    "multiple_solution_rejections",
                    "duplicate_rejections",
                    "planting_failures",
                    "accepted",
                    "elapsed_seconds",
                ),
                0,
            ) | {"stop_reason": "retained"}
        attempts, accepted, elapsed = (
            generation["attempts"],
            generation["accepted"],
            generation["elapsed_seconds"],
        )
        diagnostics[str(size)] = generation | {
            "generator_seed": seed,
            "protect_seeds": size >= 6 if options.protect_seeds is None else options.protect_seeds,
            "retained": len(existing),
            "requested": target,
            "acceptance_rate": accepted / attempts if attempts else 0.0,
            "duplicate_rejection_rate": generation["duplicate_rejections"] / attempts
            if attempts
            else 0.0,
            "puzzles_per_second": accepted / elapsed if elapsed else 0.0,
        }
        if progress is not None:
            progress(
                f"{size}x{size}: {accepted + len(existing)}/{target} puzzles, "
                f"{attempts} attempts, {elapsed:.2f}s ({generation['stop_reason']})"
            )
    if not complete:
        raise DatasetBuildError(
            "Generation budget exhausted. No dataset was published.", diagnostics
        )
    return diagnostics


def _assign_records(
    records: list[PuzzleRecord], config: DatasetConfig, retained: dict[str, str]
) -> None:
    assignments = assign_splits(
        ((p["board_size"], p["fingerprint"]) for p in records),
        config.master_seed,
        config.split_ratios,
        retained=retained,
    )
    records.sort(key=lambda p: (p["board_size"], p["fingerprint"]))
    for index, record in enumerate(records):
        size, fingerprint = record["board_size"], record["fingerprint"]
        record["puzzle_index"] = index
        record["split"] = assignments[fingerprint]
        record["sampling"] = {
            "method": config.sampling_method,
            "samples_per_puzzle": config.samples_per_puzzle,
            "include_empty": True,
            "seed": derive_seed(config.master_seed, "sample", size, fingerprint),
        }


def _write_shard(
    path: Path, size: int, records: list[PuzzleRecord], samples_per_puzzle: int
) -> dict[str, np.ndarray]:
    arrays = new_shard(size, len(records) * samples_per_puzzle)
    row = 0
    for puzzle in records:
        solution = VerifiedSolution(
            PuzzleBoard(puzzle["regions"]), puzzle["audit"]["solution_action_ids"]
        )
        samples = stratified_samples(solution, samples_per_puzzle, seed=puzzle["sampling"]["seed"])
        for sample in samples:
            arrays["features"][row] = sample.features
            arrays["legal_action_masks"][row] = sample.legal_action_mask
            arrays["correct_action_masks"][row] = sample.correct_action_mask
            arrays["target_distributions"][row] = sample.target_distribution
            arrays["puzzle_indices"][row] = puzzle["puzzle_index"]
            arrays["placed_queen_counts"][row] = sample.placed_queen_count
            arrays["expert_action_ids"][row] = NO_EXPERT_ACTION
            arrays["state_ids"][row] = state_digest(sample.state_id)
            row += 1
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
    return arrays


def _git_info() -> dict[str, str | bool | None]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[3],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()

    try:
        return {
            "revision": git("rev-parse", "HEAD"),
            "working_tree_modified": bool(git("status", "--porcelain")),
        }
    except OSError, subprocess.SubprocessError:
        return {"revision": None, "working_tree_modified": None}


def _write_artifacts(
    stage: Path,
    config: DatasetConfig,
    records: list[PuzzleRecord],
    generation: dict[str, Any],
    inherited: dict[str, Any] | None,
) -> dict[str, Any]:
    write_json(stage / "config.json", config.to_dict())
    write_puzzles(stage / "puzzles.jsonl", records)
    digest = SemanticDigest(config.feature_schema_version, records)
    statistics = DatasetStatistics()
    shards = {}
    for size, _ in config.puzzle_counts:
        for split in SPLITS:
            relative = shard_path(split, size)
            subset = [p for p in records if p["board_size"] == size and p["split"] == split]
            arrays = _write_shard(stage / relative, size, subset, config.samples_per_puzzle)
            shards[relative] = describe_arrays(arrays)
            digest.add_shard(relative, arrays)
            statistics.add_shard(size, split, arrays, (stage / relative).stat().st_size)
            del arrays

    write_json(stage / "statistics.json", statistics.summarize(records, generation))
    files = METADATA_FILES | shards.keys()
    requested = sum(count for _, count in config.puzzle_counts)
    manifest = {
        "dataset_version": config.dataset_version,
        "storage_schema_version": STORAGE_SCHEMA_VERSION,
        "feature_schema_version": config.feature_schema_version,
        "status": "complete",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "master_seed": config.master_seed,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "git": _git_info(),
        "configuration": config.to_dict(),
        "retained_from": inherited,
        "requested_puzzles": requested,
        "actual_puzzles": len(records),
        "requested_samples": requested * config.samples_per_puzzle,
        "actual_samples": sum(shard["features"]["shape"][0] for shard in shards.values()),
        "counts_by_size_and_split": expected_distribution(config),
        "files": {path: (stage / path).stat().st_size for path in files},
        "shards": shards,
        "semantic_fingerprint": digest.hexdigest(),
    }
    write_json(stage / "manifest.json", manifest)
    write_json(
        stage / "checksums.json",
        {relative: sha256_file(stage / relative) for relative in sorted(files | {"manifest.json"})},
    )
    return manifest


def build_dataset(
    config: DatasetConfig,
    *,
    preserve_assignments: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Publish an independently deep-verified dataset to a new output directory."""
    output = config.output_directory.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Dataset output already exists: {output}")
    records, inherited = _retained(preserve_assignments, config)
    locked = {record["fingerprint"]: record["split"] for record in records}
    output.parent.mkdir(parents=True, exist_ok=True)
    # A sibling staging area keeps the final rename on the same filesystem.
    with TemporaryDirectory(prefix=f".{output.name}-staging-", dir=output.parent) as staging:
        generation = _generate_records(config, records, progress)
        _assign_records(records, config, locked)
        stage = Path(staging) / "dataset"
        stage.mkdir()
        manifest = _write_artifacts(stage, config, records, generation, inherited)
        if progress is not None:
            progress("Deep-verifying all staged shards before publication.")
        verify_dataset(stage, deep=True)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Dataset output already exists: {output}")
        stage.rename(output)
    return manifest
