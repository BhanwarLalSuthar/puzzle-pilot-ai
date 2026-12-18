"""Transfer and safely serialize Actor-Critic model tensors and provenance."""

import os
import re
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from puzzle_pilot.data.encoding import FEATURE_SCHEMA_VERSION
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import load_artifact
from puzzle_pilot.models import ActorCriticConfig, PuzzleActorCritic, PuzzlePolicyNetwork

FORMAT = "puzzle-pilot-actor-critic-v1"


def transfer_actor(
    source: PuzzlePolicyNetwork, config: ActorCriticConfig | None = None
) -> PuzzleActorCritic:
    """Copy all supervised tensors and leave the freshly seeded critic independent."""
    if config is None:
        config = ActorCriticConfig(actor=source.config)
    if replace(config.actor, seed=source.config.seed, name=source.config.name) != source.config:
        raise ValueError("The configured actor and source architecture differ")
    actor = deepcopy(source).cpu().train().requires_grad_(True)
    actor.config = config.actor
    destination = PuzzleActorCritic(config, _actor=actor)
    destination.initialization_mode = "pretrained_actor"
    destination.actor_source_fingerprint = model_fingerprint(source)
    return destination


def load_pretrained_actor(
    path: Path, config: ActorCriticConfig | None = None, *, device: str = "cpu"
) -> PuzzleActorCritic:
    """Validate the portable supervised artifact before copying it into a new model."""
    return transfer_actor(load_artifact(path, "cpu"), config).to(device)


def synchronize_weights(destination: PuzzleActorCritic, source: PuzzleActorCritic) -> str:
    """Copy both heads and the backbone into existing independent storage."""
    if source is destination:
        raise ValueError("Synchronization requires an independent model replica")
    tensors, targets = source.state_dict(), destination.state_dict()
    if tensors.keys() != targets.keys() or any(
        (value.shape, value.dtype) != (targets[name].shape, targets[name].dtype)
        for name, value in tensors.items()
    ):
        raise ValueError("Actor-Critic replica architecture differs")
    destination.load_state_dict(tensors, strict=True)
    destination.config = source.config
    destination.actor.config = source.actor.config
    destination.initialization_mode = source.initialization_mode
    destination.actor_source_fingerprint = source.actor_source_fingerprint
    return model_fingerprint(destination)


def save_actor_critic(path: Path, model: PuzzleActorCritic) -> str:
    """Atomically publish an initialized checkpoint without overwriting an existing file."""
    version = model_fingerprint(model)
    payload = {
        "format": FORMAT,
        "config": asdict(model.config),
        "initialization_mode": model.initialization_mode,
        "actor_source_fingerprint": model.actor_source_fingerprint,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "critic_seed": model.config.critic_seed,
        "policy_version": version,
        "model": {name: t.detach().cpu() for name, t in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return version


def restore_actor_critic(path: Path, device: str = "cpu") -> PuzzleActorCritic:
    """Restore a versioned tensor-only checkpoint on the requested device."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (
        not isinstance(state, dict)
        or state.get("format") != FORMAT
        or state.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported Actor-Critic checkpoint format or feature schema")
    config = ActorCriticConfig.from_dict(state["config"])
    mode, fingerprint = state["initialization_mode"], state["actor_source_fingerprint"]
    if (
        state["critic_seed"] != config.critic_seed
        or mode not in ("random", "pretrained_actor")
        or (mode == "random" and fingerprint is not None)
        or (
            mode == "pretrained_actor"
            and (
                not isinstance(fingerprint, str)
                or re.fullmatch("[0-9a-f]{64}", fingerprint) is None
            )
        )
    ):
        raise ValueError("Invalid Actor-Critic initialization provenance")
    model = PuzzleActorCritic(config)
    model.load_state_dict(state["model"], strict=True)
    if model_fingerprint(model) != state["policy_version"]:
        raise ValueError("Actor-Critic policy version does not match its tensors")
    model.initialization_mode = mode
    model.actor_source_fingerprint = fingerprint
    return model.to(device)
