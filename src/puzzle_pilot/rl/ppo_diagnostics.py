"""Pinned Phase 7D inputs, diagnostic schedules and measurements."""

import platform
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import gymnasium
import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

from .actor_critic_checkpoints import restore_actor_critic
from .actor_critic_policy import ActorCriticRolloutPolicy
from .diagnostics import make_collector, scheduled_collection
from .ppo_checkpoint import restore_ppo, save_ppo
from .ppo_config import PPOConfig
from .ppo_trainer import PPOTrainer
from .puzzle_source import DEVELOPMENT_DATASET, PuzzleSource
from .rollout_buffer import RolloutBuffer

OUTPUT = Path("experiments/phase7d")
SOURCE = Path("experiments/phase7c/pretrained_actor_untrained_critic.pt")
SHA = "0a2111bc245cec8d8ea738c2fcd0a428a4cb0d5fe9b1ae65fabfb0813b668657"
DATASET = "616c0ec822a6d01991d9ea4c88882c83dca7bd7dc0a3c5bed431814aac9a7b57"
PROVENANCE = {"dataset": DATASET, "source_checkpoint": SHA}


def setup() -> PPOConfig:
    cfg = PPOConfig.load(Path("configs/rl/ppo_diagnostic.json"))
    configure(cfg.seed, cfg.device)
    manifest = read_json(DEVELOPMENT_DATASET / "manifest.json")
    if sha256_file(SOURCE) != SHA or manifest["semantic_fingerprint"] != DATASET:
        raise ValueError("Phase 7C or v1.0 identity mismatch")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    return cfg


def fresh(config: PPOConfig) -> PPOTrainer:
    return PPOTrainer(restore_actor_critic(SOURCE), config, PuzzleSource.from_dataset(6, "train"))


def rollout_digest(buffer: RolloutBuffer) -> str:
    digest = sha256(buffer.policy.version.encode())
    for name, t in sorted(buffer.tensors().items()):
        digest.update(name.encode())
        digest.update(t.numpy().tobytes())
    return digest.hexdigest()


def record(name: str, config: PPOConfig, results: dict) -> None:
    write_json(
        OUTPUT / f"{name}.json",
        {
            "config": asdict(config),
            "device": config.device,
            "command": [sys.executable, *sys.argv],
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "gymnasium": gymnasium.__version__,
            "cpu": platform.processor(),
            "threads": torch.get_num_threads(),
            "platform": platform.platform(),
            "gpu": torch.cuda.get_device_name() if config.device == "cuda" else None,
            "source": str(SOURCE),
            "training": "v1.0 train 6x6",
            **PROVENANCE,
            **results,
        },
    )


def validation(trainer: PPOTrainer) -> dict:
    """Evaluate every 6x6 validation index once in stable order on CPU."""
    source = PuzzleSource.from_dataset(6, "validation")
    policy = ActorCriticRolloutPolicy(trainer.model, stochastic=False, seed=trainer.config.seed)
    collector = make_collector(source, policy, trainer.config.num_envs, trainer.config.seed)
    result = scheduled_collection(collector, source.puzzle_indices)
    return {"episodes": result["episodes"], **result["metrics"]["episodes"]}


def run_cycles(config: PPOConfig, *, smoke: bool) -> None:
    """Keep the same vector live for exactly one or five cycles."""
    trainer = fresh(config)
    results = {"rows": []}
    if smoke:
        results["validation_before"] = validation(trainer)
    for index in range(5 if smoke else 1):
        buffer = trainer.collect()
        row = trainer.update(buffer)
        row["rollout_sha256"] = rollout_digest(buffer)
        if row["behavior_version"] == row["policy_version"]:
            raise RuntimeError("No parameter change")
        results["rows"].append(row)
        print(index + 1, row["optimizer_steps"], row["final"], flush=True)
    trainer.collector.vector.close()
    if smoke:
        results["validation_after"] = validation(trainer)
    name = "smoke" if smoke else "first"
    path = OUTPUT / f"{name}_{trainer.version}.pt"
    if not path.exists():
        save_ppo(path, trainer, **PROVENANCE)
    restored = restore_ppo(path, PuzzleSource.from_dataset(6), **PROVENANCE)
    if (
        restored.version != trainer.version
        or restored.config != config
        or restored.optimizer_steps != trainer.optimizer_steps
        or restored.environment_steps != trainer.environment_steps
        or not torch.equal(restored.shuffle.get_state(), trainer.shuffle.get_state())
        or not torch.equal(restored.policy.sampling_state(), trainer.policy.sampling_state())
    ):
        raise RuntimeError("PPO checkpoint mismatch")
    torch.testing.assert_close(
        restored.optimizer.state_dict(), trainer.optimizer.state_dict(), rtol=0, atol=0
    )
    restored.collector.vector.close()
    record(
        name,
        config,
        results
        | {
            "checkpoint": str(path),
            "checkpoint_sha256": sha256_file(path),
            "restore_verified": True,
            "resume": "reset",
        },
    )
