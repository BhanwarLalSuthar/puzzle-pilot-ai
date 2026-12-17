"""Execute independent fixed-budget fine-tuning, with resumable validation boundaries."""

import csv
import io
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from puzzle_pilot.data.builder import _git_info
from puzzle_pilot.data.storage import json_bytes, read_json, read_puzzles
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.metrics import evaluate_actions, evaluate_rollouts
from puzzle_pilot.models import PuzzlePolicyNetwork

from .checkpoint import load_checkpoint, save_checkpoint
from .experiment import configure
from .fine_tuning_config import (
    BASELINE_TRIALS,
    BOOTSTRAP_RESAMPLES,
    DATASET,
    DATASET_SHA,
    FineTuningConfig,
)
from .fine_tuning_source import identity_digest, pretrained, snapshot_sources
from .fine_tuning_validation import FineValidation, checked_split
from .matched_sampling import MatchedPlan, TrainInventory, size_schedule, train_inventory
from .optimizer import make_adamw
from .run_files import atomic_text, run_lock, write_json
from .steps import train_step
from .trainer import _serialize


def select_checkpoints(history: list[dict]) -> dict[str, int]:
    """Choose best validation views independently of the primary final-step comparison."""

    def kl(row):
        return row["validation"]["states"]["all"]["kl_divergence"]

    return {
        "best_kl": min(history, key=kl)["step"],
        "best_solve": min(history, key=lambda r: (-r["validation"]["rollout"]["solved"], kl(r)))[
            "step"
        ],
    }


def write_arm_history(directory: Path, history: list[dict]) -> None:
    """Rebuild machine-readable history from the committed checkpoint records."""
    rows = []
    research = "set_nll" in history[0]["validation"]["states"]["all"]
    for row in history:
        v = row["validation"]
        t = row["training"] or {}
        rows.append(
            {
                "step": row["step"],
                "validation_solved": v["rollout"]["solved"],
                "validation_solve_rate": v["rollout"]["solve_rate"],
                **{
                    f"validation_{key}": v["states"]["all"][key]
                    for key in ("cross_entropy", "kl_divergence", "top1_accuracy", "correct_mass")
                },
                **(
                    {
                        "validation_set_nll": v["states"]["all"]["set_nll"],
                        "training_set_nll": t.get("set_nll"),
                        "training_optimized_loss": t.get("optimized_loss"),
                        "training_objective": t.get("objective"),
                    }
                    if research
                    else {}
                ),
                **{
                    f"training_{key}": t.get("metrics", {}).get(key)
                    for key in ("cross_entropy", "kl_divergence", "top1_accuracy", "correct_mass")
                },
                **{
                    key: t.get(key)
                    for key in (
                        "learning_rate",
                        "seconds",
                        "samples_per_second",
                        "gradient_norm_mean",
                        "clipping_frequency",
                        "peak_allocated_mib",
                        "peak_reserved_mib",
                    )
                },
            }
        )
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(directory / "history.csv", buffer.getvalue())
    atomic_text(
        directory / "metrics.jsonl",
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in history),
    )


def train_window(
    model,
    optimizer,
    dataset,
    plan: MatchedPlan,
    config: FineTuningConfig,
    device: str,
    start: int,
    end: int,
) -> dict:
    """Run the fixed update slice, reducing detached metric tensors at the boundary."""
    loader = DataLoader(
        dataset,
        batch_sampler=plan.batches[start:end],
        num_workers=0,
        pin_memory=False,
        generator=torch.Generator().manual_seed(config.training.seed),
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    totals = None
    norms = []
    research = hasattr(config, "objective")
    objective = getattr(config, "objective", "cross_entropy")
    optimized_and_set = []
    for batch in loader:
        result = train_step(
            model,
            optimizer,
            batch,
            device,
            config.training,
            strict=False,
            defer_metrics=True,
            objective=objective,
            hybrid_alpha=getattr(config, "hybrid_alpha", 0.5),
            measure_set=research,
        )
        names, values = result.metric_sums
        totals = values if totals is None else totals + values
        norms.append(result.gradient_norm_before)
        if research:
            optimized_and_set.append(torch.stack((result.loss, result.set_nll_mean)))
    if len(norms) != end - start or not norms:
        raise ValueError("A fine-tuning window did not consume the expected updates")
    grad = torch.stack(norms)
    grad_stats = torch.stack(
        (
            grad.mean(),
            grad.min(),
            grad.max(),
            (grad > config.training.max_gradient_norm).float().mean(),
        )
    ).tolist()
    metrics = _serialize((names, totals))["all"]
    if metrics["samples"] != (end - start) * config.training.batch_size:
        raise ValueError("A fine-tuning window did not consume full batches")
    objective_metrics = {}
    if research:
        optimized, set_nll = torch.stack(optimized_and_set).double().mean(0).tolist()
        objective_metrics = {
            "objective": objective,
            "optimized_loss": optimized,
            "set_nll": set_nll,
        }
    elapsed = perf_counter() - started
    return {
        **objective_metrics,
        "metrics": metrics,
        "metric_timing": "online_pre_update",
        "updates": end - start,
        "gradient_norm_mean": grad_stats[0],
        "gradient_norm_min": grad_stats[1],
        "gradient_norm_max": grad_stats[2],
        "clipping_frequency": grad_stats[3],
        "learning_rate": config.training.learning_rate,
        "seconds": elapsed,
        "samples_per_second": metrics["samples"] / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
    }


def _environment(device: str, config: FineTuningConfig) -> dict:
    return {
        "command": [sys.executable, *sys.argv],
        "git": _git_info(),
        "device": device,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "seed": config.training.seed,
    }


def run_arm(
    directory: Path,
    config: FineTuningConfig,
    plan: MatchedPlan,
    inventory: TrainInventory,
    dataset,
    validation: FineValidation,
    source: PuzzlePolicyNetwork,
    initial: dict,
    protocol: dict,
    *,
    device: str,
    through_step: int | None = None,
) -> dict:
    """Run or recover an arm. The authoritative progress marker is its last checkpoint."""
    configure(config.training.seed, device)
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        return _run_arm(
            directory,
            config,
            plan,
            inventory,
            dataset,
            validation,
            source,
            initial,
            protocol,
            device=device,
            through_step=through_step,
        )


def _run_arm(
    directory,
    config,
    plan,
    inventory,
    dataset,
    validation,
    source,
    initial,
    protocol,
    *,
    device,
    through_step,
):
    fingerprint = protocol["dataset_fingerprint"]
    protocol_sha = identity_digest(protocol)
    model_hash = model_fingerprint(source)
    limit = config.updates if through_step is None else through_step
    if limit not in (0, *config.milestones):
        raise ValueError("Pause at a configured validation checkpoint")
    paths = directory / "checkpoints"
    evidence = directory / "validation"
    evidence.mkdir(exist_ok=True)
    last = paths / "last.pt"
    state = {}
    history = []
    step = 0

    if last.exists():
        restored = load_checkpoint(
            last,
            dataset_fingerprint=fingerprint,
            expected_model_config=source.config,
            map_location=device,
            restore_rng=True,
        )
        model, optimizer, step = restored.model, restored.optimizer, restored.global_step
        state = restored.experiment_state or {}
        history = state["history"]
        if (
            restored.purpose != f"{config.name}/last"
            or restored.config != config.training
            or history[-1]["step"] != step
            or state["sampling"] != plan.position(step)
            or state["protocol_sha256"] != protocol_sha
            or state["plan_sha256"] != plan.plan_sha256
            or state["source_tensor_sha256"] != model_hash
        ):
            raise ValueError("Resume checkpoint differs from the frozen arm and sampler")
    else:
        model = PuzzlePolicyNetwork(source.config).to(device)
        model.load_state_dict(source.state_dict(), strict=True)
        optimizer = make_adamw(model, config.training)
        if (
            model_fingerprint(model) != model_hash
            or optimizer.state
            or any(
                a.data_ptr() == b.data_ptr()
                for a, b in zip(model.parameters(), source.parameters(), strict=True)
            )
        ):
            raise ValueError("Expected independent pretrained weights and a fresh optimizer")
        write_json(directory / "config.json", asdict(config))
        write_json(directory / "protocol.json", protocol)
        write_json(directory / "environment.json", _environment(device, config))

    def save(role: str) -> None:
        save_checkpoint(
            paths / f"{role}.pt",
            model,
            optimizer,
            config.training,
            global_step=step,
            dataset_fingerprint=fingerprint,
            purpose=f"{config.name}/{role}",
            replace_existing=role != "initial",
            experiment_state=state,
        )

    def publish() -> dict:
        if step == 0 and not (paths / "initial.pt").exists():
            save("initial")
        for role, best_step in state["best_steps"].items():
            if best_step == step:
                save(role)
            elif not (paths / f"{role}.pt").exists():
                raise FileNotFoundError(paths / f"{role}.pt")
        write_arm_history(directory, history)
        exposures = plan.exposure(inventory, step)
        write_json(directory / "sample_exposure.json", exposures)
        train = [row["training"] for row in history if row["training"]]
        summary = {
            "completed": step == config.updates,
            "step": step,
            "best_steps": state["best_steps"],
            "seconds": sum(row["seconds"] for row in train),
            "validation_seconds": sum(
                r["validation"]["validation_seconds"] + r["validation"]["rollout_seconds"]
                for r in history[1:]
            ),
            "peak_allocated_mib": max((row["peak_allocated_mib"] or 0 for row in train), default=0),
            "peak_reserved_mib": max((row["peak_reserved_mib"] or 0 for row in train), default=0),
            "source_tensor_sha256": model_hash,
            "tensor_sha256": model_fingerprint(model),
            "exposure": exposures,
        }
        write_json(directory / "summary.json", summary)
        return summary

    def checkpoint(record: dict, detail: dict) -> dict:
        nonlocal state
        write_json(evidence / f"step_{step:05d}.json", detail)
        history.append(record)
        state = {
            "history": history,
            "best_steps": select_checkpoints(history),
            "sampling": plan.position(step),
            "plan_sha256": plan.plan_sha256,
            "schedule_sha256": plan.schedule_sha256,
            "protocol_sha256": protocol_sha,
            "source_tensor_sha256": model_hash,
        }
        save("last")
        return publish()

    if history:
        summary_path = directory / "summary.json"
        if step == config.updates and summary_path.exists():
            completed = read_json(summary_path)
            if completed["completed"] and completed["step"] == step:
                return completed
        summary = publish()
    else:
        summary = checkpoint(
            {"step": 0, "validation": initial["metrics"], "training": None}, initial["puzzles"]
        )

    for end in config.milestones:
        if not step < end <= limit:
            continue
        train = train_window(model, optimizer, dataset, plan, config, device, step, end)
        step = end
        measured, detail = validation.evaluate(model, device)
        summary = checkpoint({"step": step, "training": train, "validation": measured}, detail)
        v, rollout = measured["states"]["all"], measured["rollout"]
        print(
            f"V2-{config.arm.upper()} {step:4d}/{config.updates} | "
            f"train CE {train['metrics']['cross_entropy']:.4f} | "
            f"val KL {v['kl_divergence']:.4f} | top-1 {v['top1_accuracy']:.2%} | "
            f"solved {rollout['solved']}/{rollout['puzzles']}",
            flush=True,
        )
    if model_fingerprint(source) != model_hash:
        raise RuntimeError("The frozen source tensors changed during fine-tuning")
    return summary


def _protocol(configs, plans, inventory, validation, dataset, source_identity, snapshots) -> dict:
    puzzles = read_puzzles(DATASET / "puzzles.jsonl")
    train = sorted(p["fingerprint"] for p in puzzles if p["split"] == "train")
    valid = sorted(p["fingerprint"] for p in puzzles if p["split"] == "validation")
    state_ids = sorted(
        bytes(state).decode("ascii")
        for size in dataset.size_buckets
        for state in dataset._arrays(size)["state_ids"]
    )
    validation_ids = sorted(i for batch, _ in validation.engine.batches for i in batch["state_id"])
    if (
        len(train) != 4000
        or len(valid) != 500
        or len(set(train + valid)) != 4500
        or len(state_ids) != 67456
        or len(validation_ids) != 6000
        or len(set(state_ids + validation_ids)) != 73456
    ):
        raise ValueError("Development split overlap or unexpected inventory")
    return {
        "dataset": DATASET.as_posix(),
        "dataset_fingerprint": DATASET_SHA,
        "pretrained": source_identity,
        "input_inventory_sha256": identity_digest(snapshots),
        "train_puzzle_fingerprints_sha256": identity_digest(train),
        "validation_puzzle_fingerprints_sha256": identity_digest(valid),
        "train_state_ids_sha256": identity_digest(state_ids),
        "validation_state_ids_sha256": identity_digest(validation_ids),
        "schedule": list(plans["a"].schedule),
        "schedule_sha256": plans["a"].schedule_sha256,
        "plan_sha256": {arm: p.plan_sha256 for arm, p in plans.items()},
        "arms": {c.arm: json.loads(json_bytes(asdict(c))) for c in configs},
        "eligible_by_size": {
            c.arm: {str(s): len(ids) for s, ids in inventory.eligible(c.provenance).items()}
            for c in configs
        },
        "eligible_interventions": {
            c.arm: sum(
                i in inventory.interventions
                for ids in inventory.eligible(c.provenance).values()
                for i in ids
            )
            for c in configs
        },
        "primary_metric": "greedy v1.0 validation puzzle completion",
        "primary_comparison": "V2-B last.pt minus V2-A last.pt at step 4500",
        "secondary": ["last versus frozen V1", "selected best checkpoints", "legacy validation"],
        "baseline_trials_per_randomized_policy_puzzle": BASELINE_TRIALS,
        "rollout_batch_size": 64,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "seed": configs[0].training.seed,
        "scheduler": None,
        "early_stopping": None,
    }


def run_fine_tuning(directory: Path, configs: tuple[FineTuningConfig, ...], *, arm: str) -> None:
    """Freeze shared inputs, measure validation baselines once, then run arms sequentially."""
    a, b = configs
    if (a.arm, b.arm) != ("a", "b") or (
        a.training,
        a.updates,
        a.validation_interval,
        a.size_updates,
    ) != (b.training, b.updates, b.validation_interval, b.size_updates):
        raise ValueError("Arms must share all update and optimizer settings")
    configure(a.training.seed, "cuda")
    source, identity = pretrained()
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        snapshots = snapshot_sources()
        loader = checked_split(DATASET, "train", DATASET_SHA, training_sidecars=True)
        dataset = loader.dataset
        indices = {
            p["puzzle_index"]
            for p in read_puzzles(DATASET / "puzzles.jsonl")
            if p["split"] == "train"
        }
        inventory = train_inventory(dataset, indices)
        if (
            len(inventory.stratified),
            len(inventory.policy),
            len(inventory.interventions),
            len(inventory.stratified & inventory.policy),
        ) != (48000, 27200, 4983, 7744):
            raise ValueError("v1.0 training provenance differs from Phase 6A")
        schedule = size_schedule(
            {int(size): n for size, n in a.size_updates.items()}, a.training.seed
        )
        plans = {
            c.arm: MatchedPlan(
                schedule,
                inventory.eligible(c.provenance),
                seed=c.training.seed,
                arm=c.arm,
                batch_size=c.training.batch_size,
            )
            for c in configs
        }
        validation = FineValidation(DATASET, DATASET_SHA)
        protocol = _protocol(configs, plans, inventory, validation, dataset, identity, snapshots)
        path = directory / "protocol.json"
        if path.exists():
            if (
                read_json(path) != protocol
                or read_json(directory / "original_artifacts.json") != snapshots
            ):
                raise ValueError("The frozen Phase 6B protocol or original artifacts changed")
        else:
            write_json(directory / "original_artifacts.json", snapshots)
            write_json(path, protocol)
            print("Frozen matched-update protocol and source hashes recorded.", flush=True)
        baseline_path = directory / "baseline.json"
        if baseline_path.exists():
            baseline = read_json(baseline_path)
            if baseline["protocol_sha256"] != identity_digest(protocol):
                raise ValueError("Saved validation baseline differs from the frozen protocol")
        else:
            metrics, detail = validation.evaluate(source.cuda(), "cuda")
            source.cpu()
            if model_fingerprint(source) != identity["tensor_sha256"]:
                raise ValueError("Frozen V1 changed during validation")
            print(
                f"Frozen V1 solved {metrics['rollout']['solved']}/500. "
                "Recording four observable baselines.",
                flush=True,
            )
            baseline = {
                "protocol_sha256": identity_digest(protocol),
                "metrics": metrics,
                "puzzles": detail,
                "heuristic_actions": evaluate_actions(DATASET, "validation"),
                "heuristic_rollouts": evaluate_rollouts(
                    DATASET, trials=BASELINE_TRIALS, seed=a.training.seed
                ),
            }
            write_json(baseline_path, baseline)
        for config in configs:
            if arm in ("both", config.arm):
                result = run_arm(
                    directory / config.name,
                    config,
                    plans[config.arm],
                    inventory,
                    dataset,
                    validation,
                    source,
                    baseline,
                    protocol,
                    device="cuda",
                )
                print(f"{config.name} committed {result['step']} updates.", flush=True)
        if snapshot_sources() != snapshots:
            raise ValueError("Prior datasets or artifacts changed during fine-tuning")
