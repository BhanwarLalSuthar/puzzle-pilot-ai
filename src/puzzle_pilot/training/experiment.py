"""Supervised experiment orchestration and epoch-boundary recovery."""

import json
import os
import platform
import random
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from puzzle_pilot.models import PuzzlePolicyNetwork

from .checkpoint import load_checkpoint, save_checkpoint
from .experiment_config import EarlyStopping, ExperimentConfig
from .optimizer import make_adamw
from .run_files import run_lock, write_history, write_json
from .trainer import Validation, experiment_loader, train_one_epoch


def configure(seed: int, device: str) -> None:
    """Set deterministic FP32 behavior and seed all relevant random generators."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Verify the environment before training.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def environment(config: ExperimentConfig, model: PuzzlePolicyNetwork, device: str) -> dict:
    """Record the source and environment used for the experiment."""

    def git(*args: str) -> str:
        return subprocess.check_output(("git", *args), encoding="utf-8").strip()

    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "command": [sys.executable, *sys.argv],
        "git_revision": git("rev-parse", "HEAD"),
        "working_tree_status": subprocess.check_output(
            ("git", "status", "--short"), encoding="utf-8"
        )
        .rstrip()
        .splitlines(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20
        if device == "cuda"
        else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cpu_threads": torch.get_num_threads(),
        "dataset_fingerprint": config.dataset_fingerprint,
        "model": asdict(model.config),
        "trainable_parameters": model.trainable_parameter_count(),
        "training": asdict(config.training),
        "seed": config.training.seed,
    }


def new_directory(config: ExperimentConfig, output: Path | None) -> Path:
    """Claim a new run directory without overwriting an existing run."""
    directory = output or Path("experiments") / config.name
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if output is not None:
            raise
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        directory = directory.with_name(f"{directory.name}-{stamp}")
        directory.mkdir(exist_ok=False)
    return directory


def select_best(history: list[dict]) -> dict[str, int]:
    """Return epoch candidates, breaking solve ties using actual validation KL."""

    def kl(record: dict) -> float:
        return record["validation"]["all"]["kl_divergence"]

    return {
        "best_kl": min(history, key=kl)["epoch"],
        "best_solve": min(history, key=lambda r: (-r["rollout"]["overall"]["solved"], kl(r)))[
            "epoch"
        ],
    }


def _summary(history: list[dict], state: dict) -> dict:
    train = [r["training"] for r in history[1:]]
    return {
        "completed_epochs": history[-1]["epoch"],
        "global_step": history[-1]["global_step"],
        "stop_reason": state["stop_reason"],
        "best_epochs": state["best_epochs"],
        "early_stopping": state["early_stopping"],
        "training_seconds": sum(run["seconds"] for run in train),
        "validation_seconds": sum(r["validation_seconds"] for r in history),
        "rollout_seconds": sum(r["rollout_seconds"] for r in history),
        "lr_changes": [
            {"epoch": r["epoch"], "used": r["learning_rate"], "next": r["next_learning_rate"]}
            for r in history[1:]
            if r["learning_rate"] != r["next_learning_rate"]
        ],
    }


def _train(
    directory: Path,
    config: ExperimentConfig,
    train: DataLoader,
    validation: Validation,
    device: str,
    *,
    resume: bool,
    through_epoch: int | None,
) -> dict:
    checkpoint_dir = directory / "checkpoints"
    last = checkpoint_dir / "last.pt"
    if resume:
        restored = load_checkpoint(
            last,
            dataset_fingerprint=config.dataset_fingerprint,
            map_location=device,
            expected_model_config=config.model,
            restore_rng=True,
        )
        state = restored.experiment_state
        if state is None or restored.purpose != f"{directory.name}/last":
            raise ValueError("Resume requires this run's last.pt checkpoint")
        if restored.config != config.training or state["experiment_config"] != asdict(config):
            raise ValueError("Resume experiment configuration does not match")
        model, optimizer = restored.model, restored.optimizer
        scheduler = config.scheduler.build(optimizer)
        scheduler.load_state_dict(state["scheduler"])
        stopper = EarlyStopping(**state["early_stopping"])
        history = state["history"]
        epoch = state["completed_epoch"]
        if (
            epoch != history[-1]["epoch"]
            or restored.global_step != history[-1]["global_step"]
            or state["sampler_epoch"] != epoch
        ):
            raise ValueError("Checkpoint progress is inconsistent")
        if not state["stop_reason"]:
            with (directory / "resume_commands.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {
                            "epoch": epoch,
                            "command": [sys.executable, *sys.argv],
                            "utc": datetime.now(UTC).isoformat(),
                        }
                    )
                    + "\n"
                )
    else:
        model = PuzzlePolicyNetwork(config.model).to(device)
        optimizer = make_adamw(model, config.training)
        scheduler = config.scheduler.build(optimizer)
        stopper = EarlyStopping()
        history = []
        epoch = -1
        state = {}
        write_json(directory / "config.json", asdict(config))
        write_json(directory / "environment.json", environment(config, model, device))

    def save(role: str) -> None:
        save_checkpoint(
            checkpoint_dir / f"{role}.pt",
            model,
            optimizer,
            config.training,
            global_step=history[-1]["global_step"],
            dataset_fingerprint=config.dataset_fingerprint,
            purpose=f"{directory.name}/{role}",
            experiment_state=state,
            replace_existing=role != "initial",
        )

    def publish_views() -> dict:
        # last.pt commits the epoch. If interrupted during publication, resume can
        # reconstruct the views and any best checkpoint for that committed epoch.
        if epoch == 0 and not (checkpoint_dir / "initial.pt").exists():
            save("initial")
        for role, best_epoch in state["best_epochs"].items():
            if epoch == best_epoch:
                save(role)
            elif not (checkpoint_dir / f"{role}.pt").exists():
                raise FileNotFoundError(checkpoint_dir / f"{role}.pt")
        write_history(directory, history)
        result = _summary(history, state)
        write_json(directory / "summary.json", result)
        return result

    if resume:
        summary_path = directory / "summary.json"
        if state["stop_reason"] and summary_path.exists():
            completed = _summary(history, state)
            if json.loads(summary_path.read_text(encoding="utf-8")) == completed:
                return completed
        result = publish_views()
        if state["stop_reason"]:
            return result

    limit = config.maximum_epochs if through_epoch is None else through_epoch
    next_epoch = epoch + 1
    for epoch in range(next_epoch, limit + 1):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        used_lr = float(optimizer.param_groups[0]["lr"])
        online = None
        if epoch:
            online = train_one_epoch(
                model,
                optimizer,
                train,
                device,
                config.training,
                epoch=epoch,
                global_step=history[-1]["global_step"],
            )
        started = perf_counter()
        metrics = validation.evaluate(model, device)
        validation_seconds = perf_counter() - started
        started = perf_counter()
        rollout = validation.rollout(model, device)
        rollout_seconds = perf_counter() - started
        kl = metrics["all"]["kl_divergence"]
        should_stop = stopper.update(epoch, kl, config.early_stopping)
        # Epoch zero is a checkpoint candidate and early stopping reference.
        # The scheduler receives one step per completed trained epoch only.
        if epoch:
            scheduler.step(kl)
        next_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "global_step": online["global_step"] if online else 0,
                "training": online,
                "validation": metrics,
                "rollout": rollout,
                "learning_rate": used_lr,
                "next_learning_rate": next_lr,
                "validation_seconds": validation_seconds,
                "rollout_seconds": rollout_seconds,
                "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20
                if device == "cuda"
                else None,
                "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20
                if device == "cuda"
                else None,
            }
        )
        reason = None
        if should_stop:
            reason = "early_stopping"
        elif epoch == config.maximum_epochs:
            reason = "maximum_epochs"
        state = {
            "completed_epoch": epoch,
            "sampler_epoch": epoch,
            "history": history,
            "scheduler": scheduler.state_dict(),
            "early_stopping": asdict(stopper),
            "best_epochs": select_best(history),
            "stop_reason": reason,
            "experiment_config": asdict(config),
        }
        save("last")
        result = publish_views()
        train_loss = f"{online['metrics']['all']['cross_entropy']:.6f}" if online else "n/a"
        solved = rollout["overall"]["solved"]
        puzzles = rollout["overall"]["distinct_puzzles"]
        print(
            f"Epoch {epoch:02d} | step {history[-1]['global_step']} | train CE {train_loss} | "
            f"val KL {kl:.6f} | top-1 {metrics['all']['top1_accuracy']:.2%} | "
            f"solved {solved}/{puzzles} | LR {used_lr:g} -> {next_lr:g}",
            flush=True,
        )
        if reason:
            break
    return result


def run_experiment(
    directory: Path,
    config: ExperimentConfig,
    *,
    device: str = "cuda",
    resume: bool = False,
    through_epoch: int | None = None,
    train: DataLoader | None = None,
    validation: Validation | None = None,
) -> dict:
    """Run or explicitly continue an experiment, with injectable small test fixtures."""
    if through_epoch is not None and not 0 <= through_epoch <= config.maximum_epochs:
        raise ValueError("Pause epoch must be in the configured range")
    configure(config.training.seed, device)
    if train is None:
        train = experiment_loader(config, "train")
    if validation is None:
        validation = Validation.from_config(config)
    with run_lock(directory):
        if not resume and any(
            (directory / name).exists()
            for name in (
                "config.json",
                "summary.json",
                "checkpoints",
            )
        ):
            raise FileExistsError("Use explicit resume or a new experiment directory")
        return _train(
            directory, config, train, validation, device, resume=resume, through_epoch=through_epoch
        )
