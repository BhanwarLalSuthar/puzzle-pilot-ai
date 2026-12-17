"""Check the weight-only source and an actual interrupted fixed-update sequence."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training.checkpoint import load_checkpoint, save_checkpoint
from puzzle_pilot.training.config import SupervisedConfig
from puzzle_pilot.training.fine_tuning import run_arm, select_checkpoints
from puzzle_pilot.training.fine_tuning_config import LEGACY_SHA, FineTuningConfig
from puzzle_pilot.training.fine_tuning_source import pretrained
from puzzle_pilot.training.fine_tuning_validation import checked_split
from puzzle_pilot.training.matched_sampling import MatchedPlan, TrainInventory
from puzzle_pilot.training.optimizer import make_adamw
from puzzle_pilot.training.steps import train_step

FINGERPRINT = "a" * 64


def test_pretrained_loads_only_weights_and_returns_independent_models(tmp_path, training_batch):
    model = PuzzlePolicyNetwork()
    config = SupervisedConfig()
    opt = make_adamw(model, config)
    train_step(model, opt, training_batch, "cpu", config)
    path = tmp_path / "best_kl.pt"
    save_checkpoint(
        path,
        model,
        opt,
        config,
        global_step=300,
        dataset_fingerprint=LEGACY_SHA,
        purpose="supervised_v1_seed42/best_kl",
        experiment_state={"completed_epoch": 2},
    )
    a, identity = pretrained(path, expected_sha=sha256_file(path))
    b, _ = pretrained(path, expected_sha=sha256_file(path))
    assert model_fingerprint(a) == model_fingerprint(b) == identity["tensor_sha256"]
    assert opt.state
    fresh = make_adamw(a, config)
    assert not fresh.state and a.trainable_parameter_count() == 301889
    train_step(a, fresh, training_batch, "cpu", config)
    assert model_fingerprint(a) != identity["tensor_sha256"]
    assert model_fingerprint(b) == model_fingerprint(model) == identity["tensor_sha256"]


def test_splits_and_best_checkpoint_tie_breaking():
    with pytest.raises(ValueError, match="development splits"):
        checked_split(Path("unused"), "test", FINGERPRINT)

    def row(step, solved, kl):
        return {
            "step": step,
            "validation": {"rollout": {"solved": solved}, "states": {"all": {"kl_divergence": kl}}},
        }

    assert select_checkpoints([row(0, 4, 0.2), row(5, 4, 0.1), row(10, 3, 0.05)]) == {
        "best_solve": 5,
        "best_kl": 10,
    }


class ValidationFixture:
    def evaluate(self, model, device):
        return {
            "states": {
                "all": {
                    "kl_divergence": 0.2,
                    "top1_accuracy": 0.75,
                    "cross_entropy": 0.4,
                    "correct_mass": 0.8,
                }
            },
            "rollout": {"solved": 3, "puzzles": 4, "solve_rate": 0.75},
            "validation_seconds": 0.0,
            "rollout_seconds": 0.0,
        }, {}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_resume_matches_continuous_updates(tmp_path, training_batch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = FineTuningConfig("a", "stratified", 4, 2, {"4": 4}, SupervisedConfig(batch_size=2))
    dataset = [{k: v[i % 2] for k, v in training_batch.items()} for i in range(5)]
    buckets = {4: tuple(range(5))}
    inventory = TrainInventory(
        buckets, frozenset(range(5)), frozenset((1,)), dict.fromkeys(range(5), 1), frozenset((1, 3))
    )
    plan = MatchedPlan((4,) * 4, buckets, seed=42, arm="a", batch_size=2)
    source = PuzzlePolicyNetwork(replace(PolicyConfig(), hidden_channels=8, residual_blocks=1))
    validation = ValidationFixture()
    metrics, details = validation.evaluate(source, "cpu")
    initial = {"metrics": metrics, "puzzles": details}
    args = (
        config,
        plan,
        inventory,
        dataset,
        validation,
        source,
        initial,
        {"dataset_fingerprint": FINGERPRINT},
    )
    full = run_arm(tmp_path / "full", *args, device=device)
    stopped = run_arm(tmp_path / "resume", *args, device=device, through_step=2)
    resumed = run_arm(tmp_path / "resume", *args, device=device)
    assert stopped["step"] == 2 and resumed["step"] == full["step"] == 4
    assert resumed["tensor_sha256"] == full["tensor_sha256"]
    assert resumed["exposure"] == full["exposure"]
    assert resumed["exposure"]["presentations"] == 8
    assert resumed["exposure"]["unique_states"] == 5
    checkpoint = load_checkpoint(
        tmp_path / "resume/checkpoints/last.pt", dataset_fingerprint=FINGERPRINT
    )
    assert checkpoint.experiment_state["sampling"] == plan.position(4)
    assert [r["step"] for r in checkpoint.experiment_state["history"]] == [0, 2, 4]
