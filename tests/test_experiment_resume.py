"""Verify an interrupted epoch sequence against a continuous training fixture."""

import csv
import json
from dataclasses import replace

import pytest
import torch

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.models import PolicyConfig
from puzzle_pilot.training.checkpoint import load_checkpoint
from puzzle_pilot.training.config import SupervisedConfig
from puzzle_pilot.training.experiment import run_experiment
from puzzle_pilot.training.experiment_config import EarlyStopConfig, ExperimentConfig, PlateauConfig
from puzzle_pilot.training.trainer import experiment_loader


@pytest.fixture
def run_config(torch_dataset_root):
    return ExperimentConfig(
        "fixture",
        str(torch_dataset_root),
        read_json(torch_dataset_root / "manifest.json")["semantic_fingerprint"],
        PolicyConfig(hidden_channels=8, residual_blocks=1),
        training=SupervisedConfig(batch_size=3),
        scheduler=PlateauConfig(patience=0, threshold=100.0),
        early_stopping=EarlyStopConfig(patience=2, min_improvement=100.0, min_epochs=4),
        maximum_epochs=5,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_continuous_and_resumed_updates_match(tmp_path, run_config, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    continuous = tmp_path / "continuous"
    resumed = tmp_path / "resumed"
    continuous.mkdir()
    resumed.mkdir()
    full = run_experiment(continuous, run_config, device=device)
    paused = run_experiment(resumed, run_config, device=device, through_epoch=2)
    assert paused["completed_epochs"] == 2 and paused["stop_reason"] is None
    # Simulate a stale CSV after last.pt committed.
    (resumed / "history.csv").write_text("stale", encoding="utf-8")
    result = run_experiment(resumed, run_config, device=device, resume=True)
    assert result["stop_reason"] == full["stop_reason"] == "early_stopping"
    assert result["completed_epochs"] == full["completed_epochs"] == 4
    assert (
        result["global_step"]
        == full["global_step"]
        == 4 * len(experiment_loader(run_config, "train"))
    )
    assert result["lr_changes"] == full["lr_changes"]
    assert result["lr_changes"][0] == {"epoch": 2, "used": 0.001, "next": 0.0005}
    assert result["early_stopping"] == full["early_stopping"]
    assert result["best_epochs"] == full["best_epochs"]

    def reload(directory):
        return load_checkpoint(
            directory / "checkpoints/last.pt", dataset_fingerprint=run_config.dataset_fingerprint
        )

    first, second = reload(continuous), reload(resumed)
    for a, b in zip(first.model.parameters(), second.model.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for key in ("scheduler", "early_stopping", "sampler_epoch"):
        assert first.experiment_state[key] == second.experiment_state[key]
    assert second.experiment_state["scheduler"]["last_epoch"] == result["completed_epochs"]
    for a, b in zip(
        first.experiment_state["history"], second.experiment_state["history"], strict=True
    ):
        assert a["validation"] == b["validation"]
        assert a["rollout"] == b["rollout"]
        if a["training"]:
            assert a["training"]["metrics"] == b["training"]["metrics"]
    with (resumed / "history.csv").open(newline="", encoding="utf-8") as stream:
        assert [int(row["epoch"]) for row in csv.DictReader(stream)] == list(range(5))
    lines = (resumed / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["epoch"] for line in lines] == list(range(5))
    existing = {p: p.stat().st_mtime_ns for p in resumed.rglob("*") if p.is_file()}
    assert run_experiment(resumed, run_config, device=device, resume=True) == result
    assert {p: p.stat().st_mtime_ns for p in existing} == existing


def test_fingerprint_and_test_split_rejected(run_config):
    with pytest.raises(ValueError, match="fingerprint"):
        experiment_loader(replace(run_config, dataset_fingerprint="a" * 64), "train")
    with pytest.raises(ValueError, match="train and validation"):
        experiment_loader(run_config, "test")
