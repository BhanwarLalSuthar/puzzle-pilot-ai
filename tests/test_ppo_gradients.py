"""Separate the actor and value gradient paths and guard Adam state."""

import pytest
import torch

from puzzle_pilot.rl.ppo_optimizer import step
from puzzle_pilot.rl.ppo_trainer import PPOTrainer, prepare, rescore


@pytest.mark.parametrize("arm", ["actor", "critic", "head", "combined"])
def test_gradient_routes_and_clipping(ppo_fixture, arm):
    model, config, _ = ppo_fixture
    trainer = PPOTrainer(*ppo_fixture)
    params = [p for g in trainer.optimizer.param_groups for p in g["params"]]
    assert len(params) == len(set(params)) and set(params) == set(model.parameters())
    data, _ = prepare(trainer.collect(), config)
    old = model.actor_logits(data["observations"]).detach()
    if arm == "head":
        model.actor.requires_grad_(False)
    losses = rescore(model, data, config)
    objective = {
        "actor": losses.policy.loss,
        "critic": losses.value,
        "head": losses.value,
        "combined": losses.total,
    }[arm]
    norms = step(model, trainer.optimizer, objective, 0.01)
    assert (norms["grad_actor_head"] > 0) == (arm in ("actor", "combined"))
    assert (norms["grad_critic_head"] > 0) == (arm != "actor")
    assert (norms["grad_backbone"] > 0) == (arm != "head")
    assert torch.cat([p.grad.flatten() for p in params if p.grad is not None]).norm() <= 0.010001
    if arm == "head":
        assert torch.equal(old, model.actor_logits(data["observations"]))


def test_nonfinite_gradient_rejected_before_step(ppo_fixture):
    trainer = PPOTrainer(*ppo_fixture)
    p = next(trainer.model.parameters())
    before = p.detach().clone()
    p.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    with pytest.raises(RuntimeError, match="non-finite"):
        step(trainer.model, trainer.optimizer, p.sum(), 0.5)
    assert torch.equal(p, before) and not trainer.optimizer.state
