"""Tensor-safe checkpoint continuation, portability, and destination protection."""

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from puzzle_pilot.training import (
    SupervisedConfig,
    load_checkpoint,
    make_adamw,
    save_checkpoint,
    train_step,
)
from test_training_step import new_policy

FINGERPRINT = "a" * 64


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_restore_optimizer_and_next_update(
    tmp_path: Path, training_batch: dict, device: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = SupervisedConfig()
    original = new_policy().to(device)
    optimizer = make_adamw(original, config)
    for _ in range(3):
        train_step(original, optimizer, training_batch, device, config, collect_metrics=False)
    path = tmp_path / "diagnostic.pt"
    save_checkpoint(
        path,
        original,
        optimizer,
        config,
        global_step=3,
        dataset_fingerprint=FINGERPRINT,
        purpose="tiny-batch-diagnostic",
    )
    restored = load_checkpoint(path, dataset_fingerprint=FINGERPRINT, map_location=device)
    assert restored.config == config and restored.global_step == 3
    assert restored.purpose == "tiny-batch-diagnostic"
    with torch.inference_mode():
        x = training_batch["features"].to(device)
        torch.testing.assert_close(original.eval()(x), restored.model.eval()(x), atol=0, rtol=0)
    for a, b in zip(optimizer.state.values(), restored.optimizer.state.values(), strict=True):
        assert a.keys() == b.keys() and b["step"].device.type == "cpu"
        for key in a:
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    for model, opt in ((original, optimizer), (restored.model, restored.optimizer)):
        train_step(model, opt, training_batch, device, config, collect_metrics=False)
    for a, b in zip(original.parameters(), restored.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)
    # Device-independent read also works for checkpoints written from CUDA.
    cpu = load_checkpoint(path, dataset_fingerprint=FINGERPRINT)
    assert cpu.model.head.weight.device.type == "cpu"


def test_compatibility_and_atomic_existing_file_protection(tmp_path: Path) -> None:
    model = new_policy()
    config = SupervisedConfig()
    optimizer = make_adamw(model, config)
    path = tmp_path / "checkpoint.pt"
    kwargs = {"dataset_fingerprint": FINGERPRINT, "purpose": "tiny-batch-diagnostic"}
    save_checkpoint(path, model, optimizer, config, global_step=0, **kwargs)
    contents = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, optimizer, config, global_step=1, **kwargs)
    assert path.read_bytes() == contents
    with pytest.raises(ValueError, match="fingerprint"):
        load_checkpoint(path, dataset_fingerprint="b" * 64)
    with pytest.raises(ValueError, match="model configuration"):
        load_checkpoint(
            path,
            dataset_fingerprint=FINGERPRINT,
            expected_model_config=replace(model.config, seed=1),
        )
    with pytest.raises(ValueError, match="purpose"):
        save_checkpoint(
            path,
            model,
            optimizer,
            config,
            global_step=1,
            replace_existing=True,
            dataset_fingerprint=FINGERPRINT,
            purpose="other-run",
        )
    assert path.read_bytes() == contents
    save_checkpoint(path, model, optimizer, config, global_step=1, replace_existing=True, **kwargs)
    assert load_checkpoint(path, dataset_fingerprint=FINGERPRINT).global_step == 1
    assert list(tmp_path.iterdir()) == [path]


def test_rng_replay_is_optional(tmp_path: Path) -> None:
    model = new_policy()
    config = SupervisedConfig()
    optimizer = make_adamw(model, config)
    path = tmp_path / "rng.pt"
    save_checkpoint(
        path,
        model,
        optimizer,
        config,
        global_step=0,
        dataset_fingerprint=FINGERPRINT,
        purpose="tiny-batch-diagnostic",
    )
    expected = (random.random(), np.random.random(), torch.rand(1).item())
    load_checkpoint(path, dataset_fingerprint=FINGERPRINT, restore_rng=True)
    assert (random.random(), np.random.random(), torch.rand(1).item()) == expected
