"""Atomic supervised checkpoints with safe tensor-only restoration."""

import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch
from torch.optim import AdamW

from puzzle_pilot.data.encoding import FEATURE_SCHEMA_VERSION
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork

from .config import SupervisedConfig
from .optimizer import make_adamw

FORMAT = "puzzle-pilot-supervised-v1"


def _rng_state() -> dict[str, Any]:
    generator, keys, position, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (generator, keys.tolist(), position, gaussian, cached),
        "torch_cpu": torch.random.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def _restore_rng(state: dict[str, Any]) -> None:
    cuda = state["torch_cuda"]
    if cuda and (not torch.cuda.is_available() or len(cuda) != torch.cuda.device_count()):
        raise ValueError("Restoring CUDA RNG requires the same CUDA device count")
    generator, keys, position, gaussian, cached = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.random.set_rng_state(state["torch_cpu"].cpu())
    if cuda:
        torch.cuda.set_rng_state_all([value.cpu() for value in cuda])


def _read(path: Path, fingerprint: str) -> dict[str, Any]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or saved.get("format") != FORMAT:
        raise ValueError("Unsupported PuzzlePilot checkpoint format")
    if saved["dataset_fingerprint"] != fingerprint:
        raise ValueError("Checkpoint dataset fingerprint does not match")
    if saved["feature_schema_version"] != FEATURE_SCHEMA_VERSION:
        raise ValueError("Checkpoint feature schema is incompatible")
    return saved


@dataclass(frozen=True, slots=True)
class RestoredCheckpoint:
    """Fresh model and optimizer plus recorded progress and configuration."""

    model: PuzzlePolicyNetwork
    optimizer: AdamW
    config: SupervisedConfig
    global_step: int
    dataset_fingerprint: str
    purpose: str
    model_seed: int
    seed: int
    experiment_state: dict[str, Any] | None = None


def save_checkpoint(
    path: Path,
    model: PuzzlePolicyNetwork,
    optimizer: AdamW,
    config: SupervisedConfig,
    *,
    global_step: int,
    dataset_fingerprint: str,
    purpose: str,
    replace_existing: bool = False,
    experiment_state: dict[str, Any] | None = None,
) -> None:
    """Publish completed bytes atomically. Replacement requires a matching run."""
    if type(global_step) is not int or global_step < 0:
        raise ValueError("global_step must be a non-negative integer")
    if not re.fullmatch(r"[0-9a-f]{64}", dataset_fingerprint):
        raise ValueError("Expected the dataset semantic SHA-256")
    if not isinstance(purpose, str) or not purpose.strip():
        raise ValueError("Checkpoint purpose must be explicit")
    if path.exists() and not replace_existing:
        raise FileExistsError(path)
    metadata = {
        "format": FORMAT,
        "dataset_fingerprint": dataset_fingerprint,
        "feature_schema_version": model.config.feature_schema_version,
        "model_config": asdict(model.config),
        "training_config": asdict(config),
        "global_step": global_step,
        "seed": config.seed,
        "purpose": purpose,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            torch.save(
                metadata
                | {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "rng": _rng_state(),
                    "experiment_state": experiment_state,
                },
                stream,
            )
            stream.flush()
            os.fsync(stream.fileno())
        if replace_existing and path.exists():
            previous = _read(path, dataset_fingerprint)
            if any(
                previous[key] != metadata[key]
                for key in (
                    "model_config",
                    "training_config",
                    "purpose",
                    "seed",
                )
            ):
                raise ValueError("Replacement requires the same model, training config and purpose")
            os.replace(temp, path)
        else:
            # Same-directory hard-link publication is atomic and fails if a file already exists.
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_checkpoint(
    path: Path,
    *,
    dataset_fingerprint: str,
    map_location: str | torch.device = "cpu",
    expected_model_config: PolicyConfig | None = None,
    restore_rng: bool = False,
) -> RestoredCheckpoint:
    """Load a compatible model and AdamW state on the requested device."""
    # AdamW maps moments to their parameters while leaving non-capturable step
    # counters on the CPU. Deserializing everything to CUDA would move those too.
    saved = _read(path, dataset_fingerprint)
    model_config = PolicyConfig(**saved["model_config"])
    if expected_model_config is not None and model_config != expected_model_config:
        raise ValueError("Checkpoint model configuration does not match")
    config = SupervisedConfig(**saved["training_config"])
    if saved["seed"] != config.seed:
        raise ValueError("Checkpoint seed disagrees with training configuration")
    model = PuzzlePolicyNetwork(model_config).to(map_location)
    model.load_state_dict(saved["model"], strict=True)
    optimizer = make_adamw(model, config)
    optimizer.load_state_dict(saved["optimizer"])
    if restore_rng:
        _restore_rng(saved["rng"])
    return RestoredCheckpoint(
        model,
        optimizer,
        config,
        saved["global_step"],
        dataset_fingerprint,
        saved["purpose"],
        model_config.seed,
        config.seed,
        saved.get("experiment_state"),
    )
