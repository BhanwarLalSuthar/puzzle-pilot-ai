"""Measure complete rollouts and profile their CPU and CUDA stages separately."""

import platform
import sys
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium
import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT
from puzzle_pilot.evaluation.replay import synchronize
from puzzle_pilot.rl.collector import DEFAULT_SEED
from puzzle_pilot.rl.diagnostics import (
    OUTPUT,
    frozen_model,
    make_collector,
    make_policy,
    sampling_seed,
)
from puzzle_pilot.rl.puzzle_source import PuzzleSource
from puzzle_pilot.rl.rollout_buffer import RolloutBuffer
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

SIZES = (4, 6, 8)
COUNTS = (1, 8, 16, 32, 64)
HORIZON = 32
WARMUP = 8
PROFILE = 16
REPEATS = 2


class StageTiming:
    """Record queued CUDA events without adding per-stage synchronization."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.seconds = defaultdict(float)
        self.events = defaultdict(list)

    @contextmanager
    def measure(self, name: str):
        if self.device == "cuda" and name in ("h2d", "inference", "sampling"):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            yield
            end.record()
            self.events[name].append((start, end))
        else:
            started = perf_counter()
            yield
            self.seconds[name] += perf_counter() - started

    def means(self, batches: int) -> dict:
        synchronize(self.device)
        measured = dict(self.seconds)
        for name, events in self.events.items():
            measured[name] = sum(start.elapsed_time(end) for start, end in events) / 1000
        if self.device == "cpu":
            measured["h2d"] = measured["d2h"] = 0
        return {name: 1000 * value / batches for name, value in measured.items()}


def one_case(source: PuzzleSource, count: int, device: str, model) -> dict:
    name = "uniform" if model is None else "v2d_stochastic"
    started = perf_counter()
    policy = make_policy(name, seed=sampling_seed(name, source.size), device=device, model=model)
    collector = make_collector(source, policy, count)
    buffer = RolloutBuffer(HORIZON, count, source.size, policy.identity)
    setup = perf_counter() - started
    started = perf_counter()
    collector.collect(WARMUP)
    synchronize(device)
    warmup = perf_counter() - started
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trials = []
    for _ in range(REPEATS):
        buffer.reset()
        completed_before = len(collector.metrics.episodes)
        synchronize(device)
        started = perf_counter()
        collector.collect(HORIZON, buffer=buffer)
        synchronize(device)
        elapsed = perf_counter() - started
        trials.append(
            {
                "seconds": elapsed,
                "transitions": buffer.position * count,
                "completed_episodes": len(collector.metrics.episodes) - completed_before,
            }
        )
    allocated = torch.cuda.max_memory_allocated() if device == "cuda" else None
    reserved = torch.cuda.max_memory_reserved() if device == "cuda" else None
    timing = StageTiming(device)
    collector.collect(PROFILE, profile=timing.measure)
    stages = timing.means(PROFILE)
    collector.vector.close()
    return {
        "size": source.size,
        "num_envs": count,
        "policy": name,
        "device": device,
        "setup_seconds": setup,
        "warmup_seconds": warmup,
        "trials": trials,
        "transitions_per_second": median(t["transitions"] / t["seconds"] for t in trials),
        "episodes_per_second": median(t["completed_episodes"] / t["seconds"] for t in trials),
        "mean_stage_ms_per_batch": stages,
        "cpu_buffer_bytes": buffer.tensor_bytes,
        "peak_cuda_allocated_bytes": allocated,
        "peak_cuda_reserved_bytes": reserved,
    }


def main() -> None:
    configure(DEFAULT_SEED, "cuda")
    before = sha256_file(ARTIFACT / "model.pt")
    cpu, cuda = frozen_model("cpu"), frozen_model("cuda")
    digest = model_fingerprint(cpu)
    started = perf_counter()
    sources = {size: PuzzleSource.from_dataset(size, "train") for size in SIZES}
    load = perf_counter() - started
    rows = []
    for size, source in sources.items():
        for count in COUNTS:
            for device, model in (("cpu", None), ("cpu", cpu), ("cuda", cuda)):
                result = one_case(source, count, device, model)
                rows.append(result)
                print(
                    f"{size}x{size} B={count:2} {result['policy']} {device} "
                    f"{result['transitions_per_second']:.0f} transitions/s",
                    flush=True,
                )
    if before != sha256_file(ARTIFACT / "model.pt") or any(
        model_fingerprint(model) != digest for model in (cpu, cuda)
    ):
        raise ValueError("Frozen weights changed during benchmarking")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "benchmark.json",
        {
            "command": [sys.executable, *sys.argv],
            "dataset": "v1.0 train",
            "seed": DEFAULT_SEED,
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "gymnasium": gymnasium.__version__,
            "numpy": np.__version__,
            "os": platform.platform(),
            "cpu": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "horizon": HORIZON,
            "repeats": REPEATS,
            "warmup_steps": WARMUP,
            "profile_steps": PROFILE,
            "source_preload_seconds": load,
            "portable_sha256": before,
            "cases": rows,
        },
    )


if __name__ == "__main__":
    main()
