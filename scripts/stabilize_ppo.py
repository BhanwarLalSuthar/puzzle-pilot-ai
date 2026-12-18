"""Execute the frozen nine-run study sequentially. Rerun to recover completed boundaries."""

import argparse
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium
import numpy as np
import torch

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.rl import stabilization as study
from puzzle_pilot.rl.ppo_checkpoint import restore_ppo, save_ppo
from puzzle_pilot.rl.ppo_diagnostics import (
    PROVENANCE,
    SOURCE,
    restore_actor_critic,
    rollout_digest,
    setup,
)
from puzzle_pilot.rl.ppo_trainer import PPOTrainer
from puzzle_pilot.rl.puzzle_source import PuzzleSource
from puzzle_pilot.rl.stabilization_report import report
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

ROOT = Path("experiments/phase7e1")


def run(
    arm: str,
    seed: int,
    original,
    fixed,
    source,
    fit,
    diag,
    info,
    *,
    root=ROOT,
    settings=None,
    reference=None,
) -> None:
    directory = root / arm / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "final.pt").exists():
        return
    cfg = settings or study.config(arm, seed)
    fingerprint = model_fingerprint(reference) if reference is not None else None
    configure(seed, cfg.device)
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    history = directory / "history.json"

    def checkpoint(i):
        return directory / ("final.pt" if i == study.CYCLES else f"cycle{i}.pt")

    count = max((i for i in range(1, study.CYCLES) if checkpoint(i).exists()), default=0)
    interrupted = history.exists() or (directory / "initial.pt").exists()
    if count:
        trainer = restore_ppo(checkpoint(count), source, reference_actor=reference, **PROVENANCE)
        record = read_json(history)
        if trainer.config != cfg or trainer.version != record["rows"][count]["policy_version"]:
            raise ValueError("Resume mismatch")
        record["rows"] = record["rows"][: count + 1]
        record["resumed"].append(count)
    else:
        model = restore_actor_critic(SOURCE, cfg.device)
        warm = study.warmup(model, cfg, fit, diag, arm == "PPO-C")
        trainer = PPOTrainer(model, cfg, source, vector_seed=seed + 1000, reference_actor=reference)
        trainer.shuffle.manual_seed(seed + 2000)
        groups = {}
        for g in trainer.optimizer.param_groups:
            name = g["name"]
            if tuple(map(id, g["params"])) != tuple(map(id, model.parameter_groups()[name])):
                raise ValueError("Adam membership")
            groups[name] = g["lr"]
        if groups != dict(
            backbone=cfg.policy_learning_rate, actor_head=cfg.policy_learning_rate, critic_head=3e-5
        ):
            raise ValueError("Adam rates")
        write_json(
            directory / "config.json",
            dict(
                arm=arm,
                settings=asdict(cfg),
                groups=groups,
                command=[sys.executable, *sys.argv],
                python=platform.python_version(),
                cpu=platform.processor(),
                threads=torch.get_num_threads(),
                gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda,
                torch=str(torch.__version__),
                numpy=np.__version__,
                gym=gymnasium.__version__,
                **PROVENANCE,
            ),
        )
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=trainer.optimizer.state_dict(),
                version=trainer.version,
                **PROVENANCE,
            ),
            directory / "initial.pt",
        )
        diag = trainer.with_reference(diag)
        record = dict(
            preliminary=info,
            warmup=warm,
            resumed=[0] if interrupted else [],
            rows=[
                dict(
                    cycle=0,
                    policy_version=trainer.version,
                    final=study.baseline_metrics(model, diag, cfg),
                    drift=study.drift(model, original, fixed),
                    validation=study.validation(model, True),
                    optimizer_steps=0,
                    environment_steps=0,
                )
            ],
        )
        write_json(history, record)
    if reference is not None:
        record["reference_before"] = fingerprint
    elapsed = record.get("wall_seconds", 0)
    for i in range(count + 1, study.CYCLES + 1):
        buffer = trainer.collect()
        row = trainer.update(buffer)
        row.update(
            digest=rollout_digest(buffer),
            drift=study.drift(trainer.model, original, fixed),
            validation=study.validation(trainer.model, i == study.CYCLES),
        )
        if reference is not None:
            record["reference_after"] = model_fingerprint(reference)
            if record["reference_after"] != fingerprint:
                raise RuntimeError("Frozen actor changed")
        record["rows"].append(row)
        record.update(
            peak_bytes=max(record.get("peak_bytes", 0), torch.cuda.max_memory_allocated()),
            wall_seconds=elapsed + perf_counter() - started,
        )
        write_json(history, record)
        save_ppo(checkpoint(i), trainer, **PROVENANCE)
        v = row["validation"]
        print(
            arm,
            seed,
            i,
            v["greedy6"]["rate"],
            v["sampled6"]["rate"],
            row["optimizer_steps"],
            round(record["wall_seconds"], 1),
            flush=True,
        )
    trainer.collector.vector.close()


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    frozen = ROOT / "protocol.json"
    if frozen.exists():
        if read_json(frozen) != study.protocol():
            raise ValueError("Protocol changed")
    else:
        write_json(frozen, study.protocol())
    setup()
    source = PuzzleSource.from_dataset(6, "train")
    original = restore_actor_critic(SOURCE, "cuda")
    fixed = study.fixed_states(original)
    for seed in study.SEEDS:
        if all((ROOT / a / str(seed) / "final.pt").exists() for a in study.ARMS):
            continue
        configure(seed, "cuda")
        cfg = study.config("PPO-A", seed)
        fit, f = study.preliminary(original, source, cfg, 3000)
        diag, d = study.preliminary(original, source, cfg, 5000)
        for arm in study.ARMS:
            run(arm, seed, original, fixed, source, fit, diag, dict(fit=f, diagnostic=d))
            torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Read completed runs only")
    if not parser.parse_args().report_only:
        main()
    report(ROOT)
