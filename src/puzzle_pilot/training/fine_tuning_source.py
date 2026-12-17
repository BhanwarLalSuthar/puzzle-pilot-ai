"""Verify the frozen V1 source and record immutable dataset and artifact identities."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.phase6_sources import ORIGINALS, PRIMARY, PRIMARY_SHA256
from puzzle_pilot.data.storage import json_bytes
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork

from .checkpoint import _read
from .fine_tuning_config import DATASET, LEGACY_SHA


def pretrained(
    path: Path = PRIMARY,
    *,
    device: str = "cpu",
    expected_sha: str = PRIMARY_SHA256,
) -> tuple[PuzzlePolicyNetwork, dict]:
    """Instantiate a fresh V1 network and apply only the trusted weight tensors."""
    digest = sha256_file(path)
    if digest != expected_sha:
        raise ValueError("Pretrained checkpoint SHA-256 differs")
    payload = _read(path, LEGACY_SHA)
    config = PolicyConfig(**payload["model_config"])
    state = payload.get("experiment_state") or {}
    if (
        config != PolicyConfig()
        or (state.get("completed_epoch"), payload["global_step"]) != (2, 300)
        or payload["purpose"] != "supervised_v1_seed42/best_kl"
    ):
        raise ValueError("Expected the original epoch-2 V1 checkpoint")
    model = PuzzlePolicyNetwork(config).to(device)
    model.load_state_dict(payload["model"], strict=True)
    count = model.trainable_parameter_count()
    if count != 301889:
        raise ValueError("V1 architecture parameter count differs")
    return model, {
        "path": path.as_posix(),
        "sha256": digest,
        "epoch": 2,
        "source_update": 300,
        "parameters": count,
        "architecture": asdict(config),
        "tensor_sha256": model_fingerprint(model),
    }


def snapshot_sources() -> dict[str, str]:
    """Record byte integrity. Reserved shards are hashed without decoding labels."""
    return {
        path.as_posix(): sha256_file(path)
        for root in (*ORIGINALS, DATASET, Path("experiments/phase6a"))
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def identity_digest(values) -> str:
    """Stable digest for a canonical identity list or protocol object."""
    return sha256(json_bytes(values)).hexdigest()
