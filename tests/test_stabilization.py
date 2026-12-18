"""Small CPU fixtures for matched stabilization and paired reporting."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
import torch

from puzzle_pilot.rl import stabilization as study
from puzzle_pilot.rl.ppo_checkpoint import restore_ppo, save_ppo
from puzzle_pilot.rl.ppo_optimizer import make_optimizer
from puzzle_pilot.rl.ppo_trainer import PPOTrainer
from puzzle_pilot.rl.stabilization_report import aggregate, paired


@pytest.mark.parametrize("arm", study.ARMS)
def test_adam_membership_and_budget(arm, ppo_fixture):
    model, _, _ = ppo_fixture
    for seed in study.SEEDS:
        cfg = study.config(arm, seed)
        assert cfg.transitions == 2048 and study.CYCLES * cfg.transitions == 20480
        adam = make_optimizer(model, cfg)
        params = [p for g in adam.param_groups for p in g["params"]]
        assert len(params) == len(set(params)) == len(list(model.parameters()))
        assert set(params) == set(model.parameters())
        for group in adam.param_groups:
            name = group["name"]
            assert set(group["params"]) == set(model.parameter_groups()[name])
            assert group["lr"] == (1e-5 if arm == "PPO-B" and name != "critic_head" else 3e-5)
            assert group["eps"] == 1e-5


def test_warmup_only_critic_and_fresh_joint(ppo_fixture):
    model, cfg, source = ppo_fixture
    old = deepcopy(model)
    fit, info = study.preliminary(model, source, cfg, 3000)
    diag, _ = study.preliminary(model, source, cfg, 5000)
    assert study.preliminary(model, source, cfg, 3000)[1]["digest"] == info["digest"]
    targets = fit["targets"].clone()
    assert not targets.requires_grad
    before = study.snapshot(model, fit, cfg)
    assert study.warmup(model, cfg, fit, diag, False)["steps"] == 0
    assert all(torch.equal(p, q) for p, q in zip(old.parameters(), model.parameters(), strict=True))
    with pytest.raises(ValueError, match="independent"):
        study.warmup(model, cfg, fit, fit, True)
    result = study.warmup(model, cfg, fit, diag, True)
    assert result["steps"] == 8
    assert all(g["grad_backbone"] == g["grad_actor_head"] == 0 for g in result["gradients"])
    for x, y in zip(before, study.snapshot(model, fit, cfg), strict=True):
        assert torch.equal(x, y)
    assert torch.equal(fit["targets"], targets)
    changes = study.drift(model, old, fit)
    assert changes["kl"] == 0 and changes["agreement"] == 1
    assert changes["relative"]["critic_head"] > 0
    assert changes["relative"]["backbone"] == changes["relative"]["actor_head"] == 0
    trainer = PPOTrainer(model, cfg, source)
    assert all(p.requires_grad for p in model.parameters())
    assert not trainer.optimizer.state and trainer.pending is None
    with pytest.raises(ValueError, match="foreign"):
        trainer.update(fit)
    assert trainer.update(trainer.collect())["environment_steps"] == cfg.transitions


def test_relative_l2_is_group_normalized(ppo_fixture):
    model, cfg, source = ppo_fixture
    data, _ = study.preliminary(model, source, cfg, 3000)
    original = deepcopy(model)
    with torch.no_grad():
        for p in model.actor.head.parameters():
            p.mul_(1.25)
    delta = study.drift(model, original, data)["relative"]
    assert delta == pytest.approx(dict(backbone=0, actor_head=0.25, critic_head=0))


def test_evaluation_private_streams(ppo_fixture):
    trainer = PPOTrainer(*ppo_fixture)
    model, _, source = ppo_fixture
    state = trainer.policy.sampling_state()
    shuffle = trainer.shuffle.get_state()
    global_state = torch.get_rng_state()
    assert study.episodes(model, source, 701) == study.episodes(model, source, 701)
    assert torch.equal(global_state, torch.get_rng_state())
    assert torch.equal(state, trainer.policy.sampling_state())
    assert torch.equal(shuffle, trainer.shuffle.get_state())
    assert trainer.environment_steps == 0


def test_group_resume(tmp_path, ppo_fixture):
    model, cfg, source = ppo_fixture
    trainer = PPOTrainer(model, replace(cfg, policy_learning_rate=1e-5), source)
    trainer.update(trainer.collect())
    path = tmp_path / "cycle.pt"
    save_ppo(path, trainer, **study.PROVENANCE)
    recovered = restore_ppo(path, source, **study.PROVENANCE)
    assert [g["lr"] for g in recovered.optimizer.param_groups] == [1e-5, 1e-5, 3e-5]
    assert recovered.update(recovered.collect())["cycle"] == 2


def test_paired_resamples_retain_seed_cancellation():
    a = np.array([[1, 0], [0, 1], [1, 1]])
    b = np.array([[0, 1], [1, 0], [0, 0]])
    assert paired(a, b) == pytest.approx(dict(delta=1 / 3, low=1 / 3, high=1 / 3))


def test_screen_and_sample_sd():
    rows = [
        dict.fromkeys(("greedy", "sampled", "overall", "reward", "kl", "mse"), v)
        for v in (0.83, 0.84, 0.85)
    ]
    stats = aggregate(rows)
    assert not stats["regressive"]
    assert stats["sd"]["greedy"] == pytest.approx(0.01)
    rows[0]["greedy"] = 0.82
    assert aggregate(rows)["regressive"]
