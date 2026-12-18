"""Atomic PPO boundaries with deterministic fresh environment resets on resume."""

import os
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from puzzle_pilot.data.encoding import FEATURE_SCHEMA_VERSION
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import ActorCriticConfig, PuzzleActorCritic
from puzzle_pilot.training.checkpoint import _restore_rng, _rng_state

from .environment import DEFAULT_REWARDS
from .ppo_config import PPOConfig
from .ppo_trainer import PPOTrainer
from .puzzle_source import PuzzleSource

FORMAT = "puzzle-pilot-ppo-v1"


def save_ppo(path: Path, trainer: PPOTrainer, *, dataset: str, source_checkpoint: str) -> None:
    """Publish only completed updates. Never overwrite an existing checkpoint."""
    if (
        trainer.busy
        or trainer.pending is not None
        or not trainer.completed_rollouts
        or trainer.version != model_fingerprint(trainer.model)
    ):
        raise ValueError("Save only at a completed PPO update boundary")
    if not dataset or not source_checkpoint:
        raise ValueError("Missing checkpoint provenance")
    model = trainer.model
    payload = {
        "reference_actor": model_fingerprint(trainer.reference_actor)
        if trainer.reference_actor is not None
        else None,
        "format": FORMAT,
        "config": asdict(trainer.config),
        "model_config": asdict(model.config),
        "model": model.state_dict(),
        "optimizer": trainer.optimizer.state_dict(),
        "actor_source": model.actor_source_fingerprint,
        "initialization": model.initialization_mode,
        "policy_version": trainer.version,
        "rollouts": trainer.completed_rollouts,
        "environment_steps": trainer.environment_steps,
        "optimizer_steps": trainer.optimizer_steps,
        "rng": _rng_state(),
        "shuffle": trainer.shuffle.get_state(),
        "sampling": trainer.policy.sampling_state(),
        "sampling_mode": "masked_stochastic",
        "resume": "reset",
        "size": trainer.collector.vector.board_size,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "rewards": asdict(DEFAULT_REWARDS),
        "dataset": dataset,
        "source_checkpoint": source_checkpoint,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        torch.save(payload, temp)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def restore_ppo(
    path: Path,
    source: PuzzleSource,
    *,
    dataset: str,
    source_checkpoint: str,
    reference_actor: torch.nn.Module | None = None,
) -> PPOTrainer:
    """Resume counters, weights, Adam and RNGs. Start new layout streams for all slots."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "format": FORMAT,
        "dataset": dataset,
        "source_checkpoint": source_checkpoint,
        "feature_schema": FEATURE_SCHEMA_VERSION,
        "rewards": asdict(DEFAULT_REWARDS),
        "size": source.size,
        "resume": "reset",
        "sampling_mode": "masked_stochastic",
    }
    if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible PPO checkpoint or provenance")
    config = PPOConfig(**saved["config"])
    count, steps = saved["rollouts"], saved["optimizer_steps"]
    maximum_steps = config.ppo_epochs * config.transitions // config.minibatch_size
    if (
        type(count) is not int
        or type(steps) is not int
        or count < 1
        or saved["environment_steps"] != count * config.transitions
        or not count <= steps <= count * maximum_steps
    ):
        raise ValueError("Invalid PPO counters")
    model = PuzzleActorCritic(ActorCriticConfig.from_dict(saved["model_config"]))
    model.load_state_dict(saved["model"], strict=True)
    model.actor_source_fingerprint = saved["actor_source"]
    model.initialization_mode = saved["initialization"]
    if saved["policy_version"] != model_fingerprint(model):
        raise ValueError("PPO checkpoint policy version mismatch")
    seed = derive_seed(config.seed, "ppo-resume", count)
    if saved.get("reference_actor") != (
        model_fingerprint(reference_actor) if reference_actor is not None else None
    ):
        raise ValueError("Reference fingerprint mismatch")
    trainer = PPOTrainer(model, config, source, vector_seed=seed, reference_actor=reference_actor)
    expected_groups = trainer.optimizer.state_dict()["param_groups"]
    if saved["optimizer"]["param_groups"] != expected_groups:
        raise ValueError("Adam parameter groups disagree with configuration")
    trainer.optimizer.load_state_dict(saved["optimizer"])
    if any(
        group["eps"] != config.optimizer_epsilon for group in trainer.optimizer.param_groups
    ) or any(int(trainer.optimizer.state[p]["step"]) != steps for p in model.parameters()):
        raise ValueError("Adam state disagrees with PPO configuration or counters")
    trainer.completed_rollouts, trainer.optimizer_steps = count, steps
    trainer.shuffle.set_state(saved["shuffle"])
    trainer.policy.restore_sampling_state(saved["sampling"])
    _restore_rng(saved["rng"])
    return trainer
