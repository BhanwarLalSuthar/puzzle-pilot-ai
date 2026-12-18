"""Run the matched 10,000-episode Phase 7B training-layout experiment."""

import argparse
import platform
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium
import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT
from puzzle_pilot.rl.collector import DEFAULT_ENVS, DEFAULT_HORIZON, DEFAULT_SEED
from puzzle_pilot.rl.diagnostics import (
    OUTPUT,
    POLICIES,
    RepresentativeEpisodes,
    frozen_model,
    make_collector,
    make_policy,
    matched_schedule,
    random_model,
    reward_summary,
    sampling_seed,
    scheduled_collection,
)
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, SIZES, PuzzleSource
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

EPISODES = 500


def analyze(device: str) -> dict:
    configure(DEFAULT_SEED, device)
    frozen, random_net = frozen_model(device), random_model(device)
    before = sha256_file(ARTIFACT / "model.pt")
    models = {"v2d_greedy": frozen, "v2d_stochastic": frozen, "random_net": random_net}
    tensor_before = {name: model_fingerprint(model) for name, model in models.items()}
    results = {}
    for size in SIZES:
        source = PuzzleSource.from_dataset(size, "train")
        schedule_seed = derive_seed(DEFAULT_SEED, "phase7b-schedule", size)
        schedule = matched_schedule(source, EPISODES, schedule_seed)
        groups = {}
        for name in POLICIES:
            seed = sampling_seed(name, size)
            policy = make_policy(
                name,
                seed=seed,
                model=models.get(name),
                device="cpu" if name == "uniform" else device,
            )
            viewer = RepresentativeEpisodes(source, schedule)
            collector = make_collector(source, policy, DEFAULT_ENVS)
            raw = scheduled_collection(collector, schedule, on_step=viewer, details=True)
            groups[name] = {
                "identity": asdict(policy.identity),
                "sampling_seed": seed,
                "raw": raw,
                "summary": reward_summary(raw),
                "traces": viewer.traces,
            }
            episode = raw["metrics"]["episodes"]
            print(
                f"{size}x{size} {name} {episode['solved']}/{episode['completed']} solves, "
                f"{raw['metrics']['transitions']['count']} transitions.",
                flush=True,
            )
        results[str(size)] = {
            "schedule_seed": schedule_seed,
            "schedule": schedule,
            "policies": groups,
        }
    after = sha256_file(ARTIFACT / "model.pt")
    if before != after or tensor_before != {
        name: model_fingerprint(model) for name, model in models.items()
    }:
        raise ValueError("Policy parameters changed during rollout collection")
    return {
        "command": [sys.executable, *sys.argv],
        "git_revision": subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
        "dataset": "v1.0 train",
        "dataset_fingerprint": read_json(DEVELOPMENT_DATASET / "manifest.json")[
            "semantic_fingerprint"
        ],
        "seed": DEFAULT_SEED,
        "num_envs": DEFAULT_ENVS,
        "horizon": DEFAULT_HORIZON,
        "episodes_per_case": EPISODES,
        "device": device,
        "python": platform.python_version(),
        "gymnasium": gymnasium.__version__,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "portable_sha256": before,
        "tensor_identities": tensor_before,
        "by_size": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "reward_sparsity.json", analyze(args.device))


if __name__ == "__main__":
    main()
