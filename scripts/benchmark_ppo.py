"""Measure isolated PPO cycles on bitwise matched development experience."""

import gc
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from puzzle_pilot.rl.ppo_diagnostics import fresh, record, rollout_digest, setup


def benchmark(config) -> dict:
    gc.collect()
    cuda = config.device == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    trainer = fresh(config)
    buffer = trainer.collect()
    row = trainer.update(buffer)
    trainer.collector.vector.close()
    seconds = row["sync_seconds"] + row["rollout_seconds"] + row["update_seconds"]
    adam_bytes = sum(
        t.numel() * t.element_size()
        for state in trainer.optimizer.state.values()
        for t in state.values()
        if isinstance(t, torch.Tensor)
    )
    return {
        k: row[k]
        for k in (
            "sync_seconds",
            "rollout_seconds",
            "transfer_seconds",
            "gae_seconds",
            "update_seconds",
            "optimization_seconds",
            "optimizer_steps",
            "kl_stop",
        )
    } | {
        "minibatch_size": config.minibatch_size,
        "minibatch_seconds": row["means"]["seconds"],
        "transitions_per_second": config.transitions / seconds,
        "optimizer_steps_per_second": row["optimizer_steps"] / row["optimization_seconds"],
        "end_to_end_steps_per_second": row["optimizer_steps"] / seconds,
        "cycle_seconds": seconds,
        "adam_bytes": adam_bytes,
        "peak_allocated": torch.cuda.max_memory_allocated() if cuda else None,
        "peak_reserved": torch.cuda.max_memory_reserved() if cuda else None,
        "rollout_sha256": rollout_digest(buffer),
    }


def main() -> None:
    config = setup()
    # Initialize device kernels before timing, without taking any warm-up optimizer steps.
    warm = fresh(config)
    with torch.no_grad():
        warm.model(torch.zeros(config.minibatch_size, 10, 6, 6, device=config.device))
    warm.collector.vector.close()
    del warm
    cases = []
    for size in (64, 128, 256):
        case = benchmark(replace(config, minibatch_size=size))
        print(case, flush=True)
        cases.append(case)
    if len({case["rollout_sha256"] for case in cases}) != 1:
        raise ValueError("Mismatched benchmark experience")
    record("benchmark", config, {"cases": cases})


if __name__ == "__main__":
    main()
    torch.cuda.empty_cache()
