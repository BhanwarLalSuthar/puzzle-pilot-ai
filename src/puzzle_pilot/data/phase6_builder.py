"""Materialize and publish a deeply checked Phase 6A dataset from a frozen puzzle pool."""

import platform
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn

from puzzle_pilot.environment import PuzzleBoard
from puzzle_pilot.evaluation.held_out import PRIMARY
from puzzle_pilot.evaluation.held_out_run import load_frozen, model_fingerprint
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import run_lock
from puzzle_pilot.training.run_files import write_json as atomic_json

from .builder import _git_info
from .dataset_config import SPLITS
from .integrity import METADATA_FILES, sha256_file, verify_dataset
from .phase6_config import Phase6Config
from .phase6_integrity import EXCLUSIONS, phase6_digest, provenance_path
from .phase6_pool import pool_lock_data
from .phase6_sources import PRIMARY_SHA256, freeze_sources
from .policy_collection import collect_corrected, merge_policy_samples
from .sample import TrainingSample
from .sampling import stratified_samples
from .splitting import derive_seed
from .storage import (
    NO_EXPERT_ACTION,
    PHASE6_STORAGE_SCHEMA_VERSION,
    describe_arrays,
    new_shard,
    read_json,
    shard_path,
    state_digest,
    write_json,
    write_puzzles,
)
from .targets import VerifiedSolution


def _pool_records(config: Phase6Config, directory: Path, exclusion: list[str]) -> tuple[list, dict]:
    plan = read_json(directory / "generation_plan.json")
    if plan != pool_lock_data(config, directory, exclusion):
        raise ValueError("The pool must match the frozen generation plan")
    records = []
    groups = {}
    seen = set(exclusion)
    for size in config.sizes:
        inventory = read_json(directory / "pool" / f"size_{size}.json")
        groups[str(size)] = {"groups": inventory["groups"], "seconds": inventory["seconds"]}
        for record in inventory["records"]:
            fingerprint = record["fingerprint"]
            if fingerprint in seen or record["board_size"] != size or record["split"] not in SPLITS:
                raise ValueError("Canonical overlap or unassigned puzzle in completed pool")
            seen.add(fingerprint)
            records.append(record)
    records.sort(key=lambda p: (p["board_size"], p["fingerprint"]))
    for index, record in enumerate(records):
        record["puzzle_index"] = index
        record["sampling"] = {
            "method": "stratified",
            "samples_per_puzzle": config.samples_per_puzzle,
            "include_empty": True,
            "seed": derive_seed(
                config.master_seed, "sample", record["board_size"], record["fingerprint"]
            ),
        }
    return records, groups


def _store_rows(path: Path, size: int, items: list[tuple[int, TrainingSample]]) -> dict:
    arrays = new_shard(size, len(items))
    for row, (index, sample) in enumerate(items):
        arrays["features"][row] = sample.features
        arrays["legal_action_masks"][row] = sample.legal_action_mask
        arrays["correct_action_masks"][row] = sample.correct_action_mask
        arrays["target_distributions"][row] = sample.target_distribution
        arrays["puzzle_indices"][row] = index
        arrays["placed_queen_counts"][row] = sample.placed_queen_count
        arrays["expert_action_ids"][row] = NO_EXPERT_ACTION
        arrays["state_ids"][row] = state_digest(sample.state_id)
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
    return arrays


def shard_samples(
    records: list[dict],
    split: str,
    config: Phase6Config,
    model: nn.Module | None,
    device: str,
) -> tuple[list[tuple[int, TrainingSample]], list[dict]]:
    """Keep the only model call behind the already assigned training split."""
    if split not in SPLITS or any(puzzle["split"] != split for puzzle in records):
        raise ValueError("Shard records must already belong to the requested split")
    if split == "train" and model is None:
        raise ValueError("Training shard requires the frozen model")
    items = []
    metadata = []
    batch_size = config.policy_batch_size
    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        verified = [
            (p, VerifiedSolution(PuzzleBoard(p["regions"]), p["audit"]["solution_action_ids"]))
            for p in batch
        ]
        traces = (
            collect_corrected(model, verified, device) if split == "train" else [()] * len(batch)
        )
        for (puzzle, solution), trace in zip(verified, traces, strict=True):
            stratified = stratified_samples(
                solution, config.samples_per_puzzle, seed=puzzle["sampling"]["seed"]
            )
            index = puzzle["puzzle_index"]
            if split == "train":
                merged = merge_policy_samples(stratified, trace, puzzle)
                items.extend((index, sample) for sample, _ in merged)
                metadata.extend(info for _, info in merged)
            else:
                items.extend((index, sample) for sample in stratified)
    return items, metadata


def write_phase6(
    stage: Path,
    config: Phase6Config,
    records: list[dict],
    generation: dict,
    exclusion: list[str],
    model: nn.Module,
    device: str,
    *,
    progress: Callable[[str], None] | None = None,
    checkpoint_sha: str = PRIMARY_SHA256,
) -> dict:
    """Persist the existing numeric arrays plus checksummed training-only JSONL provenance."""
    write_json(stage / "config.json", asdict(config))
    write_puzzles(stage / "puzzles.jsonl", records)
    write_json(stage / EXCLUSIONS, exclusion)
    digest = phase6_digest(config, records, exclusion, checkpoint_sha)
    shards = {}
    counts = {str(size): {} for size in config.sizes}
    totals: Counter[str] = Counter()
    for size in config.sizes:
        for split in SPLITS:
            subset = [p for p in records if p["board_size"] == size and p["split"] == split]
            relative = shard_path(split, size)
            items, metadata = shard_samples(subset, split, config, model, device)
            arrays = _store_rows(stage / relative, size, items)
            if split == "train":
                sidecar = provenance_path(size)
                write_puzzles(stage / sidecar, metadata)
                digest.add_metadata(sidecar, metadata)
                totals["stratified_states"] += sum("stratified" in r["sources"] for r in metadata)
                totals["policy_states"] += sum(r["policy"] is not None for r in metadata)
                totals["overlap"] += sum(len(r["sources"]) == 2 for r in metadata)
                totals["interventions"] += sum(
                    r["policy"]["intervention"] for r in metadata if r["policy"] is not None
                )
                totals["training_states"] += len(metadata)
            counts[str(size)][split] = {"puzzles": len(subset), "samples": len(items)}
            shards[relative] = describe_arrays(arrays)
            digest.add_shard(relative, arrays)
            if progress:
                progress(
                    f"{size}x{size} {split}: wrote {len(subset):,} puzzles, "
                    f"{len(items):,} distinct states"
                )
            del arrays, items, metadata
    requested = sum(n for partitions in config.counts.values() for n in partitions.values())
    public_stats = {"generation": generation, "training_collection": dict(totals)}
    write_json(stage / "statistics.json", public_stats)
    files = METADATA_FILES | shards.keys() | {EXCLUSIONS}
    files |= {provenance_path(size) for size in config.sizes}
    manifest = {
        "dataset_version": config.dataset_version,
        "storage_schema_version": PHASE6_STORAGE_SCHEMA_VERSION,
        "feature_schema_version": config.feature_schema_version,
        "configuration": asdict(config),
        "git": _git_info(),
        "status": "complete" if len(records) == requested else "partial",
        "requested_puzzles": requested,
        "actual_puzzles": len(records),
        "actual_samples": sum(s["samples"] for row in counts.values() for s in row.values()),
        "counts_by_size_and_split": counts,
        "semantic_fingerprint": digest.hexdigest(),
        "frozen_checkpoint_sha256": checkpoint_sha,
        "reserved_predictions_performed": False,
        "files": {name: (stage / name).stat().st_size for name in sorted(files)},
        "shards": shards,
    }
    write_json(stage / "manifest.json", manifest)
    write_json(
        stage / "checksums.json",
        {name: sha256_file(stage / name) for name in sorted(files | {"manifest.json"})},
    )
    return manifest


def finalize_phase6(config: Phase6Config, directory: Path, device: str) -> dict:
    """Stage, deep-verify and publish a new dataset without modifying its sources."""
    output = Path(config.output_directory).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        sources = freeze_sources(directory)
        exclusion = sources["excluded_puzzles"]
        records, stats = _pool_records(config, directory, exclusion)
        configure(config.master_seed, device)
        original = Path("experiments/supervised_v1_seed42")
        model, identity = load_frozen(original, PRIMARY, device)
        before = model_fingerprint(model)
        if identity["sha256"] != PRIMARY_SHA256:
            raise ValueError("Frozen model identity mismatch")
        start = perf_counter()
        with TemporaryDirectory(prefix=f".{output.name}-staging-", dir=output.parent) as temp:
            stage = Path(temp) / "dataset"
            stage.mkdir()
            manifest = write_phase6(
                stage,
                config,
                records,
                stats,
                exclusion,
                model,
                device,
                progress=lambda line: print(line, flush=True),
            )
            after = model_fingerprint(model)
            if before != after or any(
                p.grad is not None or p.requires_grad for p in model.parameters()
            ):
                raise RuntimeError("Frozen parameters or gradient status changed")
            collection_seconds = perf_counter() - start
            verification_start = perf_counter()
            print("Deep-verifying staged shards and corrected trajectories.", flush=True)
            verified = verify_dataset(stage, deep=True)
            verification_seconds = perf_counter() - verification_start
            freeze_sources(directory)
            if output.exists() or output.is_symlink():
                raise FileExistsError(output)
            stage.rename(output)
        report = {
            "manifest": manifest,
            "dataset": config.output_directory,
            "command": [sys.executable, *sys.argv],
            "python": platform.python_version(),
            "numpy": np.__version__,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "inference_device": device,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "checkpoint": identity,
            "model_fingerprint_before": before,
            "model_fingerprint_after": after,
            "optimizer_updates": 0,
            "collection_and_write_seconds": collection_seconds,
            "verification_seconds": verification_seconds,
            "puzzles_verified": verified.puzzles_verified,
            "states_verified": verified.samples_verified,
            "deep_verified": verified.deep,
            "prior_artifacts_matched": True,
        }
        atomic_json(directory / "build_summary.json", report)
        return report
