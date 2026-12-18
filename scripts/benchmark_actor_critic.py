"""Benchmark initialized Actor-Critic computation and value-aware collection."""

import platform
import sys
from collections.abc import Callable
from pathlib import Path
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from benchmark_rollout import StageTiming
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, board_inputs
from puzzle_pilot.evaluation.replay import synchronize
from puzzle_pilot.rl.actor_critic_checkpoints import transfer_actor
from puzzle_pilot.rl.actor_critic_diagnostics import OUTPUT, SEED, actor_critic_config
from puzzle_pilot.rl.actor_critic_policy import ActorCriticRolloutPolicy
from puzzle_pilot.rl.collector import DEFAULT_HORIZON
from puzzle_pilot.rl.diagnostics import frozen_model, make_collector
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, PuzzleSource
from puzzle_pilot.rl.rollout_buffer import RolloutBuffer
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

SIZES = (4, 6, 8)
BATCHES = (1, 16, 32, 64, 128)
SLOTS = (16, 32, 64)
MICRO_WARMUP = 3
MICRO_REPEATS = 9
ROLLOUT_WARMUP = 8
ROLLOUT_REPEATS = 2
PROFILE_STEPS = 8
PROFILE_REPEATS = 3


def reset_cuda_peaks(device: str) -> None:
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def cuda_peaks(device: str) -> dict:
    return {
        "allocated": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "reserved": torch.cuda.max_memory_reserved() if device == "cuda" else None,
    }


def timed(case: Callable, device: str) -> dict:
    for _ in range(MICRO_WARMUP):
        case()
    synchronize(device)
    reset_cuda_peaks(device)
    times = []
    for _ in range(MICRO_REPEATS):
        start = perf_counter()
        case()
        synchronize(device)
        times.append((perf_counter() - start) * 1000)
    return {
        "median_ms": median(times),
        "milliseconds": times,
        "peak_cuda_bytes": cuda_peaks(device),
    }


def model_case(model, source: PuzzleSource, batch: int, device: str) -> dict:
    boards = [source.empty_board(index) for index in source.puzzle_indices[:batch]]
    observations, masks = board_inputs(boards, device)
    generator = torch.Generator(device=device).manual_seed(SEED)
    actions = masks.int().argmax(dim=1)

    def backward():
        model.zero_grad(set_to_none=True)
        result = model.get_action_and_value(observations, masks, actions)
        (-result.log_probs.mean() + (result.values - 0.5).square().mean()).backward()

    with torch.inference_mode():
        operations = {
            "actor_only": timed(lambda: model.actor_logits(observations), device),
            "critic_only": timed(lambda: model.value(observations), device),
            "combined": timed(lambda: model(observations), device),
            "masked_sample": timed(
                lambda: model.get_action_and_value(observations, masks, generator=generator), device
            ),
        }
    operations["forward_backward"] = timed(backward, device)
    model.zero_grad(set_to_none=True)
    for op in operations.values():
        op["samples_per_second"] = batch * 1000 / op["median_ms"]
    return {"board_size": source.size, "batch": batch, "device": device, "operations": operations}


def rollout_case(model, source: PuzzleSource, slots: int, device: str) -> dict:
    start = perf_counter()
    policy = ActorCriticRolloutPolicy(model, device=device, seed=SEED)
    collector = make_collector(source, policy, slots)
    buffer = RolloutBuffer(
        DEFAULT_HORIZON,
        slots,
        source.size,
        policy.identity,
        store_values=True,
        store_next_values=True,
    )
    setup = perf_counter() - start
    collector.collect(ROLLOUT_WARMUP)
    synchronize(device)
    reset_cuda_peaks(device)
    trials = []
    for _ in range(ROLLOUT_REPEATS):
        buffer.reset()
        before = len(collector.metrics.episodes)
        start = perf_counter()
        collector.collect(buffer=buffer)
        synchronize(device)
        elapsed = perf_counter() - start
        trials.append(
            {
                "seconds": elapsed,
                "transitions": slots * buffer.position,
                "completed_episodes": len(collector.metrics.episodes) - before,
            }
        )
    peaks = cuda_peaks(device)
    stages = []
    for _ in range(PROFILE_REPEATS):
        timing = StageTiming(device)
        collector.collect(PROFILE_STEPS, profile=timing.measure)
        profile = timing.means(PROFILE_STEPS)
        profile["device_transfer"] = (
            sum(profile.get(key, 0.0) for key in ("h2d", "d2h", "bootstrap_h2d", "bootstrap_d2h"))
            if device == "cuda"
            else 0.0
        )
        stages.append(profile)
    collector.vector.close()
    if not bool(buffer.returns().isfinite().all()):
        raise ValueError("Benchmarked rollout has invalid bootstrap values")
    return {
        "board_size": source.size,
        "slots": slots,
        "device": device,
        "setup_seconds": setup,
        "trials": trials,
        "transitions_per_second": median(row["transitions"] / row["seconds"] for row in trials),
        "episodes_per_second": median(row["completed_episodes"] / row["seconds"] for row in trials),
        "stage_ms_per_step": {
            key: median(row.get(key, 0.0) for row in stages) for key in set().union(*stages)
        },
        "buffer_bytes": buffer.tensor_bytes,
        "peak_cuda_bytes": peaks,
    }


def main() -> None:
    configure(SEED, "cuda")
    before = sha256_file(ARTIFACT / "model.pt")
    source = frozen_model("cpu")
    config = actor_critic_config()
    sources = {size: PuzzleSource.from_dataset(size, "train") for size in SIZES}
    model_rows, rollout_rows = [], []
    for device in ("cpu", "cuda"):
        model = transfer_actor(source, config).to(device).eval()
        version = model_fingerprint(model)
        for pool in sources.values():
            for batch in BATCHES:
                result = model_case(model, pool, batch, device)
                model_rows.append(result)
                print(
                    device,
                    pool.size,
                    batch,
                    result["operations"]["combined"]["median_ms"],
                    flush=True,
                )
        for pool in sources.values():
            for slots in SLOTS:
                result = rollout_case(model, pool, slots, device)
                rollout_rows.append(result)
                print(
                    device,
                    pool.size,
                    slots,
                    f"{result['transitions_per_second']:.0f}/s",
                    flush=True,
                )
        if version != model_fingerprint(model):
            raise ValueError("Benchmark changed Actor-Critic tensors")
    if before != sha256_file(ARTIFACT / "model.pt"):
        raise ValueError("Benchmark modified the portable source")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "benchmark.json",
        {
            "command": [sys.executable, *sys.argv],
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cpu": platform.processor(),
            "cpu_threads": torch.get_num_threads(),
            "gpu": torch.cuda.get_device_name(),
            "cuda": torch.version.cuda,
            "dataset": "v1.0 train",
            "dataset_fingerprint": read_json(DEVELOPMENT_DATASET / "manifest.json")[
                "semantic_fingerprint"
            ],
            "seed": SEED,
            "portable_sha256": before,
            "micro_repeats": MICRO_REPEATS,
            "micro_warmup": MICRO_WARMUP,
            "rollout_horizon": DEFAULT_HORIZON,
            "rollout_warmup": ROLLOUT_WARMUP,
            "rollout_repeats": ROLLOUT_REPEATS,
            "profile_steps": PROFILE_STEPS,
            "profile_repeats": PROFILE_REPEATS,
            "model": model_rows,
            "rollout": rollout_rows,
        },
    )


if __name__ == "__main__":
    main()
