"""Measure warmed CPU environment operations with uniformly sampled legal actions."""

import os
import platform
import sys
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium as gym
import numpy as np

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl.agents import sample_legal_action
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, SIZES
from puzzle_pilot.training.run_files import write_json

SEED = 42
WARMUP = 30
EPISODES = 500
ENCODINGS = 2500
OUTPUT = Path("experiments/phase7a")


def _timed_episodes(env: PuzzlePilotEnv, episodes: int, seed: int) -> dict:
    """Measure operation durations and full episode throughput independently."""
    env.action_space.seed(seed + 100)
    reset_ns, mask_ns, step_ns = [], [], []
    started = perf_counter_ns()
    for episode in range(episodes):
        tick = perf_counter_ns()
        env.reset(seed=seed if episode == 0 else None)
        reset_ns.append(perf_counter_ns() - tick)
        for _ in range(env.board_size):
            tick = perf_counter_ns()
            mask = env.action_masks()
            mask_ns.append(perf_counter_ns() - tick)
            action = sample_legal_action(env.action_space, mask)
            tick = perf_counter_ns()
            _, _, terminated, truncated, info = env.step(action)
            step_ns.append(perf_counter_ns() - tick)
            if terminated:
                break
        else:
            raise RuntimeError("Benchmark episode did not reach a terminal board")
        if truncated or not info["last_action_legal"]:
            raise RuntimeError("Benchmark requires natural episodes with legal placements")
    elapsed = (perf_counter_ns() - started) / 1e9
    return {
        "reset_ns": reset_ns,
        "mask_ns": mask_ns,
        "step_ns": step_ns,
        "loop_seconds": elapsed,
        "episode_count": episodes,
        "transition_count": len(step_ns),
    }


def _percentiles_ns(samples: list[int]) -> dict[str, float]:
    median, p95 = np.percentile(samples, (50, 95)) / 1000
    return {"median_us": float(median), "p95_us": float(p95)}


def main() -> None:
    rows = []
    print("All latency medians are in microseconds, CPU only, after 30 warmup episodes.")
    print("size setup_ms reset_us encode_us mask_us step_us transitions/s episodes/s")
    for size in SIZES:
        started = perf_counter_ns()
        source = PuzzleSource.from_dataset(size)
        env = PuzzlePilotEnv(size, source=source)
        setup_ms = (perf_counter_ns() - started) / 1e6
        _timed_episodes(env, WARMUP, SEED + size)
        history = _timed_episodes(env, EPISODES, SEED + size)

        # Measure the encoder alone on the same size using preloaded training boards.
        examples = [source.empty_board(index) for index in source.puzzle_indices[:32]]
        for board in examples:
            encode_state(board)
        encode_ns = []
        for repeat in range(ENCODINGS):
            board = examples[repeat % len(examples)]
            tick = perf_counter_ns()
            encode_state(board)
            encode_ns.append(perf_counter_ns() - tick)
        env.close()
        row = {
            "size": size,
            "setup_ms": setup_ms,
            "reset": _percentiles_ns(history["reset_ns"]),
            "encode": _percentiles_ns(encode_ns),
            "mask": _percentiles_ns(history["mask_ns"]),
            "step": _percentiles_ns(history["step_ns"]),
            "transitions_per_second": history["transition_count"] / history["loop_seconds"],
            "step_only_per_second": history["transition_count"] * 1e9 / sum(history["step_ns"]),
            "episodes_per_second": history["episode_count"] / history["loop_seconds"],
            "transitions": history["transition_count"],
            "episodes": history["episode_count"],
            "loop_seconds": history["loop_seconds"],
        }
        rows.append(row)
        print(
            f"{size:4} {setup_ms:8.2f} {row['reset']['median_us']:8.2f}"
            f" {row['encode']['median_us']:9.2f} {row['mask']['median_us']:7.2f}"
            f" {row['step']['median_us']:7.2f} {row['transitions_per_second']:13.0f}"
            f" {row['episodes_per_second']:10.0f}"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "benchmark.json",
        {
            "command": [sys.executable, *sys.argv],
            "dataset": "v1.0 train",
            "dataset_fingerprint": read_json(DEVELOPMENT_DATASET / "manifest.json")[
                "semantic_fingerprint"
            ],
            "seed": SEED,
            "environment_seed": "42 + board size",
            "agent_seed": "142 + board size",
            "python": platform.python_version(),
            "numpy": np.__version__,
            "gymnasium": gym.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "warmup_episodes": WARMUP,
            "encoding_repeats": ENCODINGS,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
