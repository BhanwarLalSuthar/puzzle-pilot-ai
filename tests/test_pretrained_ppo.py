"""Phase 7F contracts using only synthetic data."""

import pytest
import torch

from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.rl import pretrained_study as study
from puzzle_pilot.rl import scratch_study as scratch
from puzzle_pilot.rl.ppo_losses import exact_kl
from puzzle_pilot.rl.pretrained_report import P1, P2, budget, select
from puzzle_pilot.rl.pretrained_validation import critic, relative


def test_protocol(monkeypatch):
    model = scratch.initialize(42)
    monkeypatch.setattr(study, "initialize", lambda _: model)
    design = study.protocol(study.DATASET)
    assert design["validation_cycles"] == list(range(0, 61, 10))
    for seed in study.SEEDS:
        a, b = [design["runs"][arm][str(seed)] for arm in study.ARMS]
        assert a["schedule"] == b["schedule"] == scratch.schedule("RL-S1", seed)
        assert a["streams"] == b["streams"]
        assert a["config"] | dict(reference_kl_coefficient=0.1, detach_critic=True) == b["config"]
        assert a["config"]["learning_rate"] == 3e-5
        assert a["config"]["policy_learning_rate"] == 1e-5
        assert b["total_transitions"] == 122880
    with pytest.raises(ValueError):
        study.protocol("other")


def test_rank_all_seeds():
    def row(g, s, k):
        return dict(
            greedy=dict(summary=dict(solved=g)),
            stochastic=dict(summary=dict(solved=s)),
            actions=dict(reference_to_current=k),
        )

    finals = {arm: {seed: row(350, 900, 0.2) for seed in study.SEEDS} for arm in study.ARMS}
    assert select(finals) == P1
    finals[P2][44] = row(350, 900, 0.1)
    assert select(finals) == P2
    finals[P1][43] = row(350, 901, 0.4)
    assert select(finals) == P1
    finals[P2][42] = row(351, 800, 0.5)
    assert select(finals) == P2
    del finals[P1][44]
    with pytest.raises(ValueError):
        select(finals)


def test_stop_is_strict_post_step_and_exhaustion_is_distinct():
    model = torch.nn.Linear(2, 1)
    protocol = dict(reference=model_fingerprint(model))
    steps = [dict(post_step_kl=0.02)] * 64
    row = dict(minibatches=steps, kl_stop=False)
    study.monitor(row, P1, 42, model, protocol)
    assert row["stop_reason"] == "epochs"
    row.update(minibatches=steps[:2] + [dict(post_step_kl=0.021)], kl_stop=True)
    study.monitor(row, P1, 42, model, protocol)
    assert row["last_post_step_kl"] == 0.021
    row["minibatches"].append(dict(post_step_kl=0.03))
    with pytest.raises(ValueError):
        study.monitor(row, P1, 42, model, protocol)


def test_sampled_kl_expectation_under_behavior():
    old = torch.tensor([[0.9, 0.1]], dtype=torch.double)
    new = torch.tensor([[0.4, 0.6]], dtype=torch.double)
    delta = new.log() - old.log()
    expected = (old * (delta.expm1() - delta)).sum()
    legal = torch.ones_like(old, dtype=torch.bool)
    assert exact_kl(old.log(), new.log(), legal).item() == pytest.approx(expected.item())
    assert exact_kl(new.log(), old.log(), legal).item() != pytest.approx(expected.item())


def test_actual_update_distribution():
    rows = [
        dict(
            kl_stop=i < 64,
            optimizer_steps=i,
            initial=dict(max_log_prob_change=0),
            final=dict(exact_kl=0.01),
            rollout_seconds=2,
            optimization_seconds=1,
        )
        for i in (2, 2, 64)
    ]
    result = budget(rows)
    assert result["updates"] == 68 and result["histogram"] == {2: 2, 64: 1}
    assert result["stops"] == 2 and result["exact_above"] == 0


def test_constant_return_depth():
    rows = [dict(values=[0.0, 0.5], reward=1, puzzle=1), dict(values=[0.0], reward=-1, puzzle=2)]
    result = critic(rows, -0.5)
    assert result["depth"]["1"]["ev"] is None
    assert result["depth"]["1"]["train_mse"] == pytest.approx(2.25)
    assert result["train_mse"] == pytest.approx((2.25 * 2 + 0.25) / 3)


def test_relative_change():
    model = scratch.initialize(42)
    other = scratch.initialize(42)
    assert not any(relative(model, other).values())
    with torch.no_grad():
        for p in other.parameter_groups()["critic_head"]:
            p.mul_(2)
    assert relative(other, model)["critic_head"] == pytest.approx(1)
