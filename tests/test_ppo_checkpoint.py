"""Reset-on-resume must be reproducible across independent restorations."""

import pytest
import torch

from puzzle_pilot.rl.ppo_checkpoint import restore_ppo, save_ppo
from puzzle_pilot.rl.ppo_trainer import PPOTrainer


def test_ppo_resume(tmp_path, ppo_fixture):
    trainer = PPOTrainer(*ppo_fixture)
    source = ppo_fixture[2]
    path = tmp_path / "cycle.pt"
    provenance = dict(dataset="fixture", source_checkpoint="initial")
    buffer = trainer.collect()
    with pytest.raises(ValueError, match="boundary"):
        save_ppo(path, trainer, **provenance)
    trainer.update(buffer)
    save_ppo(path, trainer, **provenance)
    with pytest.raises(FileExistsError):
        save_ppo(path, trainer, **provenance)
    with pytest.raises(ValueError, match="provenance"):
        restore_ppo(path, source, dataset="wrong", source_checkpoint="initial")
    a, b = (restore_ppo(path, source, **provenance) for _ in range(2))
    assert a.version == trainer.version and a.optimizer_steps == 4 and a.environment_steps == 10
    torch.testing.assert_close(
        a.optimizer.state_dict(), trainer.optimizer.state_dict(), atol=0, rtol=0
    )
    assert torch.equal(a.policy.sampling_state(), trainer.policy.sampling_state())
    assert torch.equal(a.shuffle.get_state(), trainer.shuffle.get_state())
    first, second = a.collect(), b.collect()
    assert first.tensors()["placement_depth"][0].sum() == 0
    torch.testing.assert_close(first.tensors(), second.tensors(), rtol=0, atol=0)
    assert a.update(first)["policy_version"] == b.update(second)["policy_version"]
    assert a.completed_rollouts == 2 and a.environment_steps == 20 and a.optimizer_steps == 8
