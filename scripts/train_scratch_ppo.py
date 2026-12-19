"""Run the six frozen Phase 7E.3 experiments sequentially on CUDA."""

import argparse
import os
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import mean, pvariance
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.rl import scratch_study as study
from puzzle_pilot.rl.actor_critic_checkpoints import save_actor_critic
from puzzle_pilot.rl.ppo_checkpoint import restore_ppo, save_ppo
from puzzle_pilot.rl.ppo_config import PPOConfig
from puzzle_pilot.rl.ppo_trainer import PPOTrainer
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, SIZES, PuzzleSource
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import run_lock, write_json

ROOT = Path("experiments/phase7e3")


def audit(root_dir=ROOT) -> dict:
    """Snapshot protected files without opening held-out benchmark payloads."""
    paths = [
        Path("datasets/v0.1"),
        DEVELOPMENT_DATASET,
        Path("artifacts/puzzlepilot_v2_d"),
        *(p for p in root_dir.parent.iterdir() if p.is_dir() and p != root_dir),
    ]
    return {
        p.as_posix(): [p.stat().st_size, p.stat().st_mtime_ns]
        for root in paths
        for p in root.rglob("*")
        if p.is_file() and p.name != ".run.lock"
    }


def freeze(path: Path, data: dict) -> None:
    if path.exists():
        if read_json(path) != data:
            raise ValueError(f"Frozen artifact differs: {path}")
    else:
        write_json(path, data)


def link_once(source: Path, target: Path) -> None:
    if target.exists():
        if not os.path.samefile(source, target):
            raise ValueError(f"Published checkpoint does not match {source}")
    else:
        os.link(source, target)


def endpoints_signature(validation: dict) -> dict:
    return {
        mode: {
            n: {s: v["predictions_sha256"] for s, v in trials.items()}
            for n, trials in result["samples"].items()
        }
        for mode, result in validation.items()
    }


def run(
    arm: str, seed: int, protocol: dict, train, valid, groups, *, root=ROOT, study=study
) -> dict:
    path = root / arm / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "summary.json").exists():
        return read_json(path / "summary.json")
    mp = protocol["runs"][arm][str(seed)]
    prior_attempt = (path / "config.json").exists()
    freeze(path / "config.json", mp)
    order = mp["schedule"]
    cfg = PPOConfig(**mp["config"])
    configure(study.stream(seed, "global"), "cuda")
    begun = perf_counter()
    model = study.initialize(seed)
    initial = model_fingerprint(model)
    reference = None
    if "source_sha256" in protocol:
        reference = study.verify(model, protocol)
    elif (model.initialization_mode, model.actor_source_fingerprint) != ("random", None):
        raise ValueError("Scratch run requires randomly initialized weights")
    dataset = protocol["dataset_fingerprint"]
    provenance = protocol.get("source_sha256") or f"phase7e3/{arm}/{seed}/random/{initial}"
    checkpoints = sorted(path.glob("cycle-*.pt"))
    history_path = path / "history.json"
    history = read_json(history_path) if history_path.exists() else []
    start = int(checkpoints[-1].stem.split("-")[1]) if checkpoints else 0
    unpublished_cycles = sum(r["cycle"] > start for r in history)
    history = [r for r in history if r["cycle"] <= start]
    if [r["cycle"] for r in history] != list(range(1, start + 1)):
        raise ValueError("Checkpoint is missing its matching cycle history")

    initial_path = path / "validation-00.json"
    if initial_path.exists():
        initial_eval = read_json(initial_path)
    else:
        initial_eval = study.validation(model, valid, groups, endpoint=True)
        write_json(initial_path, initial_eval)
    identity = {
        "fingerprint": initial,
        "initialization": model.initialization_mode,
        "pretrained_fingerprint": model.actor_source_fingerprint,
        "parameters": model.parameter_counts(),
        "prediction_fingerprints": endpoints_signature(initial_eval),
    }
    if reference is not None:
        identity.update(study.identity(model, initial_eval))
    freeze(path / "initial_identity.json", identity)
    if not (path / "cycle-00.pt").exists():
        save_actor_critic(path / "cycle-00.pt", model)
    matched = root / study.ARMS[0] / str(seed) / "initial_identity.json"
    if arm != study.ARMS[0] and read_json(matched) != identity:
        raise ValueError("Matched initial tensors or validation predictions differ")

    recoveries_path = path / "recoveries.json"
    recoveries = read_json(recoveries_path) if recoveries_path.exists() else []
    if prior_attempt:
        recoveries.append(
            {
                "cycle": start,
                "environments": "reset" if start < len(order) else "finalization only",
                "unpublished_cycles": unpublished_cycles,
            }
        )
        write_json(recoveries_path, recoveries)
    if 0 < start < len(order):
        trainer = restore_ppo(
            checkpoints[-1],
            train[order[start - 1]],
            dataset=dataset,
            source_checkpoint=provenance,
            reference_actor=reference,
        )
        if (
            trainer.completed_rollouts != start
            or trainer.config != cfg
            or trainer.model.initialization_mode != model.initialization_mode
            or trainer.model.actor_source_fingerprint != model.actor_source_fingerprint
            or trainer.version != history[-1]["policy_version"]
        ):
            raise ValueError("PPO recovery does not match the run")
    else:
        trainer = PPOTrainer(model, cfg, train[order[0]], reference_actor=reference)
        if (
            trainer.optimizer.state
            or trainer.version != initial
            or trainer.reference_actor is not reference
        ):
            raise ValueError("Expected fresh Adam and initial policy")
        trainer.policy.restore_sampling_state(
            torch.Generator().manual_seed(study.stream(seed, "actions")).get_state()
        )
        trainer.shuffle.manual_seed(study.stream(seed, "shuffle"))

    buckets = study.SizeBuckets(trainer, train, resume_cycle=start)
    tracker = study.SuccessTracker(history)
    for cycle in range(start + 1, len(order) + 1):
        cycle_started = perf_counter()
        n = order[cycle - 1]
        collector = buckets.select(n)
        before = len(collector.metrics.episodes)
        torch.cuda.reset_peak_memory_stats()
        buffer = trainer.collect()
        row = trainer.update(buffer)
        completed = collector.metrics.episodes[before:]
        first = tracker.observe(buffer, completed, cycle)
        if row["episodes"] != len(completed) or row["positive"] != sum(e.solved for e in completed):
            raise ValueError("Training terminal metrics disagree with episode ledger")
        if reference is not None:
            study.monitor(row, arm, seed, reference, protocol)
        gradients = [step["gradient_norm"] for step in row.pop("minibatches")]
        row.update(
            board_size=n,
            mean_episode_length=mean(e.length for e in completed) if completed else None,
            return_variance=pvariance(e.total_reward for e in completed) if completed else None,
            zero_success=row["positive"] == 0,
            first_success=first,
            gradient_norm_min=min(gradients),
            gradient_norm_max=max(gradients),
            gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            gpu_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
        if cycle in study.EVALUATIONS:
            evaluation = study.validation(
                trainer.model, valid, groups, endpoint=cycle == len(order)
            )
            write_json(path / f"validation-{cycle:02}.json", evaluation)
        row["elapsed_seconds"] = perf_counter() - cycle_started
        history.append(row)
        write_json(history_path, history)
        if cycle in study.EVALUATIONS:
            save_ppo(
                path / f"cycle-{cycle:02}.pt",
                trainer,
                dataset=dataset,
                source_checkpoint=provenance,
            )
            solved = evaluation["greedy"]["summary"]["solved"]
            print(f"{arm}/{seed} cycle {cycle}: {solved}/500 greedy", flush=True)
    buckets.close()

    validations = {
        str(cycle): read_json(path / f"validation-{cycle:02}.json")["greedy"]["summary"]
        for cycle in study.EVALUATIONS
    }
    best = max(study.EVALUATIONS, key=lambda c: validations[str(c)]["solved"])
    final = study.EVALUATIONS[-1]
    link_once(path / f"cycle-{best:02}.pt", path / "best.pt")
    link_once(path / f"cycle-{final:02}.pt", path / "final.pt")
    result = {
        "arm": arm,
        "seed": seed,
        "initial_identity": identity,
        "recovery_events": recoveries,
        "validation": validations,
        "best_validation_cycle": best,
        "total_transitions": history[-1]["environment_steps"],
        "total_optimizer_steps": history[-1]["total_optimizer_steps"],
        "per_size_transitions": {
            str(n): cfg.transitions * sum(row["board_size"] == n for row in history) for n in SIZES
        },
        "elapsed_seconds": perf_counter() - begun
        if not start
        else sum(r["elapsed_seconds"] for r in history),
        "gpu_peak_allocated_mib": max(r["gpu_peak_allocated_mib"] for r in history),
        "gpu_peak_reserved_mib": max(r["gpu_peak_reserved_mib"] for r in history),
    }
    write_json(path / "summary.json", result)
    print(
        f"Completed {arm}/{seed}: {validations[str(final)]['solved']}/500 greedy, "
        f"{result['total_transitions']} transitions",
        flush=True,
    )
    return result


def train(*, root=ROOT, study=study) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with run_lock(root):
        manifest = read_json(DEVELOPMENT_DATASET / "manifest.json")
        inventory = DEVELOPMENT_DATASET / "puzzles.jsonl"
        checksums = read_json(DEVELOPMENT_DATASET / "checksums.json")
        before = audit(root)
        freeze(root / "protected_before.json", before)
        protocol = study.protocol(manifest["semantic_fingerprint"])
        freeze(root / "protocol.json", protocol)
        if not torch.cuda.is_available():
            raise RuntimeError("PPO study requires CUDA")
        freeze(
            root / "environment.json",
            {
                "command": [sys.executable, *sys.argv],
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "versions": {p: version(p) for p in ("torch", "numpy", "gymnasium")},
                "device": torch.cuda.get_device_name(),
                "cuda": torch.version.cuda,
                "total_gpu_memory_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
                "cpu_threads": 4,
                "development_manifest_sha256": checksums["manifest.json"],
                "development_inventory_sha256": checksums[inventory.name],
            },
        )
        started = perf_counter()
        train_sources = study.training_sources()
        valid = {n: PuzzleSource.from_dataset(n, "validation") for n in SIZES}
        groups = study.validation_groups()
        for arm in study.ARMS:
            for seed in study.SEEDS:
                run(arm, seed, protocol, train_sources, valid, groups, root=root, study=study)
        if (
            audit(root) != before
            or sha256_file(inventory) != checksums[inventory.name]
            or sha256_file(DEVELOPMENT_DATASET / "manifest.json") != checksums["manifest.json"]
        ):
            raise RuntimeError("Protected dataset or artifact changes detected")
        write_json(root / "integrity.json", {"protected_files": len(before), "unchanged": True})
        if not (root / "execution.json").exists():
            write_json(root / "execution.json", {"invocation_seconds": perf_counter() - started})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        train()
    from puzzle_pilot.rl.scratch_report import report

    report(ROOT)


if __name__ == "__main__":
    main()
