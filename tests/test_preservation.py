"""Independent checks for the two Phase 7E.2 interventions."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from puzzle_pilot.rl.ppo_losses import exact_kl
from puzzle_pilot.rl.ppo_optimizer import parameter_changes, step
from puzzle_pilot.rl.ppo_trainer import PPOTrainer, prepare, rescore


def test_reference_kl_derivative_and_support():
    x = torch.tensor([[0.1, 3.0, 0.4], [-2.0, 1.0, 3.0]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([[1.0, -7.0, 2.0], [1.0, 0.0, -3.0]], dtype=torch.double, requires_grad=True)
    mask = torch.tensor([[True, False, True], [False, True, False]])
    kl = exact_kl(x, y, mask)
    p = x[0, mask[0]].softmax(0)
    q = y[0, mask[0]].softmax(0)
    expected = (p * (p / q).log()).sum()
    torch.testing.assert_close(kl[0], expected)
    assert kl[1] == 0 and (kl >= -1e-14).all()
    assert torch.equal(exact_kl(x, x, mask), torch.zeros_like(kl))
    assert torch.autograd.gradcheck(lambda z: exact_kl(z, y, mask), (x,))
    kl.sum().backward()
    assert y.grad is None and not x.grad[~mask].any()
    torch.testing.assert_close(x.grad[0, mask[0]], p * ((p / q).log() - expected))


def test_extreme_logits():
    x = torch.tensor([[1e30, -1e30, 1e31]], requires_grad=True)
    loss = exact_kl(x, -x, torch.tensor([[True, True, False]])).sum()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("objective", ["value", "policy", "total"])
def test_isolation(ppo_fixture, objective):
    model, cfg, source = ppo_fixture
    trainer = PPOTrainer(model, replace(cfg, detach_critic=True), source)
    data, _ = prepare(trainer.collect(), cfg)
    before = deepcopy(model)
    for a, b in zip(
        model(data["observations"]), model(data["observations"], detach_critic=True), strict=True
    ):
        assert torch.equal(a, b)
    losses = rescore(model, data, trainer.config)
    loss = losses.policy.loss if objective == "policy" else getattr(losses, objective)
    step(model, trainer.optimizer, loss, 0.5)
    changes = parameter_changes(model, before)
    assert (changes["critic_head"] > 0) == (objective != "policy")
    assert (changes["backbone"] > 0) == (objective != "value")
    assert (changes["actor_head"] > 0) == (objective != "value")
    if objective == "value":
        assert all(p.grad is None for p in model.actor.parameters())


def test_zero_penalty_and_frozen_actor(ppo_fixture):
    model, cfg, source = ppo_fixture
    ref = deepcopy(model.actor).eval().requires_grad_(False)
    trainer = PPOTrainer(
        model, replace(cfg, reference_kl_coefficient=0.1), source, reference_actor=ref
    )
    buffer = trainer.collect()
    data, _ = prepare(buffer, cfg)
    from puzzle_pilot.rl.stabilization import baseline_metrics

    cached = trainer.with_reference(data)
    assert baseline_metrics(model, cached, trainer.config)["current_to_reference_kl"] == 0
    idx = torch.arange(cfg.transitions - 1, -1, -1)
    torch.testing.assert_close(cached["reference_logits"][idx], ref(data["observations"][idx]))
    baseline = rescore(model, data, cfg)
    data["reference_logits"] = torch.randn_like(model.actor_logits(data["observations"]))
    assert torch.equal(baseline.total, rescore(model, data, cfg).total)
    terms = rescore(model, data, trainer.config)
    assert terms.reference_kl > 0
    torch.testing.assert_close(terms.total, baseline.total + 0.1 * terms.reference_kl)
    result = trainer.update(buffer)
    assert "current_to_reference_kl" in result["means"]
    assert all(p.grad is None and p not in trainer.optimizer.state for p in ref.parameters())


def test_completed_returns_by_depth():
    from puzzle_pilot.rl.preservation_diagnostics import quality

    result = quality(
        [dict(puzzle=1, reward=1.0, values=[0.0, 0.5]), dict(puzzle=1, reward=-1.0, values=[0.0])]
    )
    assert result["mixed_starts"] == 1
    assert result["n"] == 3 and result["mse"] == 0.75
    assert result["bias"] == pytest.approx(-1 / 6)
    assert result["depth"]["0"]["constant_mse"] == 1
    assert result["depth"]["0"]["ev"] == 0
    assert result["depth"]["1"]["ev"] is None


def test_paired_interaction_keeps_seeds_together():
    import numpy as np

    from puzzle_pilot.rl.preservation_report import contrasts

    zeros = np.zeros((3, 2))
    f = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    result = contrasts(
        {"V2-D": zeros, "PPO-B": zeros, "PPO-D": 1 + zeros, "PPO-E": zeros, "PPO-F": f}
    )
    for value in result["F - D - E + B"].values():
        assert value == pytest.approx(-2 / 3)


def test_reference_checkpoint_binding(ppo_fixture, tmp_path):
    from puzzle_pilot.rl.ppo_checkpoint import restore_ppo, save_ppo

    model, cfg, source = ppo_fixture
    frozen = deepcopy(model.actor).eval().requires_grad_(False)
    cfg = replace(cfg, reference_kl_coefficient=0.1, detach_critic=True)
    trainer = PPOTrainer(model, cfg, source, reference_actor=frozen)
    trainer.update(trainer.collect())
    path = tmp_path / "cycle.pt"
    provenance = dict(dataset="fixture", source_checkpoint="initial")
    save_ppo(path, trainer, **provenance)
    with pytest.raises(ValueError, match="Reference fingerprint"):
        restore_ppo(path, source, **provenance)
    restored = restore_ppo(path, source, reference_actor=frozen, **provenance)
    assert restored.config == cfg and restored.version == trainer.version
