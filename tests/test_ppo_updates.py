"""Small on-policy integration tests, with no external checkpoints or data."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from puzzle_pilot.rl.ppo_config import PPOConfig
from puzzle_pilot.rl.ppo_trainer import PPOTrainer, minibatches, prepare
from puzzle_pilot.rl.puzzle_source import PuzzleSource


def test_training_excludes_validation(ppo_fixture, corrected_board):
    model, cfg, _ = ppo_fixture
    validation = PuzzleSource(4, [(0, corrected_board.regions)], split="validation")
    with pytest.raises(ValueError, match="validation"):
        PPOTrainer(model, cfg, validation)


def test_defaults_and_permutation_coverage():
    cfg = PPOConfig.load(Path("configs/rl/ppo_diagnostic.json"))
    assert cfg == PPOConfig()
    left, right = (torch.Generator().manual_seed(42) for _ in range(2))
    for _ in range(cfg.ppo_epochs):
        batches = minibatches(cfg, left)
        assert len(batches) == 16
        actual = torch.cat(batches).cpu()
        assert torch.equal(actual.sort().values, torch.arange(2048))
        assert torch.equal(actual, torch.cat(minibatches(cfg, right)).cpu())


@pytest.mark.parametrize(
    "options",
    [
        {"gamma": -1},
        {"gae_lambda": 1.1},
        {"clip_epsilon": 1},
        {"target_kl": 0},
        {"learning_rate": float("nan")},
        {"minibatch_size": 33},
        {"num_envs": True},
        {"precision": "half"},
        {"optimizer": "SGD"},
        {"value_clipping": 1},
        {"normalization_epsilon": 0},
        {"entropy_coefficient": -1},
        {"ppo_epochs": 0},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        PPOConfig(**options)


def test_update_once_and_synchronize(ppo_fixture):
    trainer = PPOTrainer(*ppo_fixture)
    buffer = trainer.collect()
    saved = buffer.tensors()
    with pytest.raises(RuntimeError):
        trainer.collect()
    data, _ = prepare(buffer, trainer.config)
    assert data["advantages"].mean().item() == pytest.approx(0, abs=1e-6)
    assert data["advantages"].std(correction=0).item() == pytest.approx(1)
    assert torch.equal(data["actions"], saved["actions"].flatten())
    row = trainer.update(buffer)
    assert row["optimizer_steps"] == 4 and not row["kl_stop"]
    assert row["behavior_version"] != trainer.version
    assert all(delta > 0 for delta in row["change_l2"].values())
    assert [r["epoch"] for r in row["minibatches"]] == [1, 1, 2, 2]
    assert torch.equal(saved["old_log_probs"], buffer.tensors()["old_log_probs"])
    assert trainer.policy.identity.version == row["behavior_version"]
    with pytest.raises(ValueError, match="consumed"):
        trainer.update(buffer)
    current = trainer.collect()
    assert current.policy.version == trainer.version
    with pytest.raises(ValueError, match="Stale"):
        trainer.update(buffer)
    current.policy = buffer.policy
    with pytest.raises(ValueError, match="version"):
        trainer.update(current)


def test_reject_mask_change(ppo_fixture):
    trainer = PPOTrainer(*ppo_fixture)
    buffer = trainer.collect()
    buffer._storage["action_masks"][0, 0].zero_()
    with pytest.raises(ValueError, match="mask"):
        trainer.update(buffer)
    assert not trainer.optimizer.state


def test_kl_stops_current_update(ppo_fixture):
    model, cfg, source = ppo_fixture
    trainer = PPOTrainer(model, replace(cfg, target_kl=1e-14), source)
    row = trainer.update(trainer.collect())
    assert row["optimizer_steps"] == 1 and row["kl_stop"]
    assert trainer.collect().policy.version == trainer.version


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_to_cuda_scores_and_parameter_sync(ppo_fixture):
    model, cfg, source = ppo_fixture
    conv, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    old = conv.allow_tf32, matmul.allow_tf32
    try:
        conv.allow_tf32 = matmul.allow_tf32 = False
        trainer = PPOTrainer(model, replace(cfg, optimization_device="cuda"), source)
        buffer = trainer.collect()
        assert buffer.tensors()["old_log_probs"].device.type == "cpu"
        row = trainer.update(buffer)
        assert row["initial"]["ratio_min"] == pytest.approx(1, abs=1e-4)
        assert row["initial"]["ratio_max"] == pytest.approx(1, abs=1e-4)
        assert trainer.collect().policy.version == row["policy_version"]
    finally:
        conv.allow_tf32, matmul.allow_tf32 = old
