"""Generate independently seeded split/mode groups and checkpoint completed sizes."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from puzzle_pilot.generation import PuzzleGenerator
from puzzle_pilot.generation.benchmark import STRATEGIES
from puzzle_pilot.training.run_files import run_lock, write_json

from .builder import _record
from .dataset_config import SPLITS
from .integrity import sha256_file
from .phase6_config import Phase6Config
from .phase6_sources import freeze_sources
from .splitting import derive_seed
from .storage import read_json


def generation_seed(config: Phase6Config, size: int, split: str, mode: str) -> int:
    """Keep reserved candidates in an independent stream."""
    seed = config.reserved_seed if split == "test" else config.master_seed
    return derive_seed(seed, "phase6a-candidates", size, split, mode)


def generate_size(config: Phase6Config, size: int, exclusion: set[str], target: Path) -> dict:
    """Keep one canonical exclusion set across all mode and split groups at this size."""
    start = perf_counter()
    seen = set(exclusion)
    records = []
    groups = []
    for split in SPLITS:
        for mode, desired in config.mode_targets(size, split).items():
            seed = generation_seed(config, size, split, mode)
            batch = PuzzleGenerator(seed, **STRATEGIES[mode]).generate_batch(
                desired,
                size=size,
                exclude_fingerprints=seen,
                max_attempts=config.max_attempts_per_group,
                max_seconds=config.max_seconds_per_group,
            )
            for puzzle in batch.puzzles:
                record = _record(puzzle)
                record["split"] = split
                record["generation_config"].update(
                    {
                        "strategy": mode,
                        "growth_mode": puzzle.metadata.mode,
                        "delayed_fraction": puzzle.metadata.delayed_fraction,
                        "mutation_attempts": puzzle.metadata.mutation_attempts,
                    }
                )
                records.append(record)
                seen.add(record["fingerprint"])
            groups.append(
                asdict(batch.stats)
                | {
                    "split": split,
                    "strategy": mode,
                    "requested": desired,
                    "generator_seed": seed,
                    "stop_reason": batch.stop_reason,
                }
            )
            print(
                f"{size}x{size} {split:>10} {mode:>8} "
                f"{batch.stats.accepted}/{desired} in {batch.stats.attempts} attempts",
                flush=True,
            )
    result = {"size": size, "records": records, "groups": groups, "seconds": perf_counter() - start}
    write_json(target, result)
    return {"size": size, "puzzles": len(records), "seconds": result["seconds"]}


def pool_lock_data(config: Phase6Config, directory: Path, exclusion: list[str]) -> dict:
    """Tie resumable generation to the benchmark, frozen settings, and exclusions."""
    return {
        "configuration": asdict(config),
        "benchmark_sha256": sha256_file(directory / "generation_benchmark.json"),
        "prior_exclusions": exclusion,
    }


def generate_pool(config: Phase6Config, directory: Path, workers: int) -> dict:
    """Start missing sizes or use completed size checkpoints from the same run."""
    if workers < 1:
        raise ValueError("workers must be positive")
    start = perf_counter()
    sources = freeze_sources(directory)
    pool = directory / "pool"
    pool.mkdir(exist_ok=True)
    lock = directory / "generation_plan.json"
    plan = pool_lock_data(config, directory, sources["excluded_puzzles"])
    with run_lock(directory):
        if lock.exists():
            if read_json(lock) != plan:
                raise ValueError("Frozen generation plan differs from requested settings")
        else:
            if any(pool.iterdir()):
                raise ValueError("Untracked generation pool files exist without a frozen plan")
            write_json(lock, plan)
        missing = [size for size in config.sizes if not (pool / f"size_{size}.json").exists()]
        if missing:
            with ProcessPoolExecutor(max_workers=min(workers, len(missing))) as executor:
                jobs = [
                    executor.submit(
                        generate_size,
                        config,
                        size,
                        set(sources["excluded_puzzles"]),
                        pool / f"size_{size}.json",
                    )
                    for size in missing
                ]
                for job in as_completed(jobs):
                    row = job.result()
                    print(
                        f"Committed {row['size']}x{row['size']} pool: {row['puzzles']} puzzles "
                        f"in {row['seconds']:.2f}s",
                        flush=True,
                    )
        previous = directory / "generation_timing.json"
        if missing or not previous.exists():
            elapsed = perf_counter() - start
            accumulated = read_json(previous)["elapsed_seconds"] if previous.exists() else 0
            write_json(previous, {"elapsed_seconds": elapsed + accumulated, "workers": workers})
        return read_json(previous)
