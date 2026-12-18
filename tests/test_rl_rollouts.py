"""Check vector resets, masked policies, time-major storage and episode accounting."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl.collector import RolloutCollector
from puzzle_pilot.rl.diagnostics import matched_schedule, reward_summary, scheduled_collection
from puzzle_pilot.rl.distributions import MaskedCategorical
from puzzle_pilot.rl.policies import PolicyIdentity, RolloutPolicy
from puzzle_pilot.rl.returns import discounted_returns
from puzzle_pilot.rl.rollout_buffer import RolloutBuffer
from puzzle_pilot.rl.vector_env import PuzzleVectorEnv


class FixturePolicy(nn.Module):
    """Score the known fixture placements highest without reading labels at inference."""

    def __init__(self) -> None:
        super().__init__()
        scores = torch.full((16,), -9.0)
        scores[[1, 7, 8, 14]] = torch.tensor([10.0, 9.0, 8.0, 7.0])
        self.scores = nn.Parameter(scores)

    def forward(self, features):
        assert torch.is_inference_mode_enabled() and not self.training
        return self.scores.expand(len(features), -1)


@pytest.fixture
def source(corrected_board):
    return PuzzleSource.from_fixtures(4, [corrected_board.regions])


def vector(source, *limits):
    return PuzzleVectorEnv(
        [PuzzlePilotEnv(4, source=source, max_episode_steps=limit) for limit in limits], seed=42
    )


def policy(stochastic=False, seed=42):
    return RolloutPolicy(
        PolicyIdentity("fixture", "1", stochastic), model=FixturePolicy(), seed=seed
    )


def test_vector_partial_reset_distinguishes_termination_and_truncation(source):
    batch = vector(source, 1, None, None)
    empty = batch.reset()
    assert empty.features.shape == (3, 10, 4, 4) and empty.masks.shape == (3, 16)
    step = batch.step([1, 2, 1])
    assert step.truncated.tolist() == [True, False, False]
    assert step.terminated.tolist() == [False, False, False]
    assert step.next.features[0, 0, 0, 1] == 1 and step.next.masks[0].any()
    with pytest.raises(RuntimeError, match="live slots"):
        batch.step([7, 4, 7])
    with pytest.raises(RuntimeError, match="completed slots"):
        batch.reset([0, 1])
    reset = batch.reset([0])
    assert not reset.features[0, 0].any() and step.next.features[0, 0, 0, 1] == 1
    np.testing.assert_array_equal(batch.state([1, 2]).features, step.next.features[1:])
    assert not np.array_equal(step.next.features[1], step.next.features[2])
    batch.step([4, 7], [1, 2])
    natural = batch.step([13, 8], [1, 2])
    assert natural.terminated.tolist() == [True, False]
    assert not natural.next.masks[0].any()
    batch.reset([1])
    assert not natural.next.masks[0].any()


def test_reset_seed_streams_and_snapshot_isolation(corrected_board):
    rows = np.repeat(np.arange(4)[:, None], 4, axis=1)
    source = PuzzleSource.from_fixtures(4, [corrected_board.regions, rows, rows.T])
    first, second = vector(source, 1, 1), vector(source, 1, 1)
    assert first._seeds[0] != first._seeds[1]
    for _ in range(15):
        a, b = first.reset(), second.reset()
        np.testing.assert_array_equal(a.features, b.features)
        a.features[:] = 0
        a.infos[0]["action_mask"][:] = False
        assert first.state().masks.all()
        first.step([1, 1])
        second.step([1, 1])


def test_batch_rejects_duplicates_and_invalid_actions_before_mutation(source):
    env = PuzzlePilotEnv(4, source=source)
    with pytest.raises(ValueError, match="distinct"):
        PuzzleVectorEnv([env, env])
    five = PuzzleSource.from_fixtures(5, [np.repeat(np.arange(5)[:, None], 5, axis=1)])
    with pytest.raises(ValueError, match="fixed board size"):
        PuzzleVectorEnv([env, PuzzlePilotEnv(5, source=five)])
    batch = vector(source, None, None)
    with pytest.raises(RuntimeError, match="live slots"):
        batch.step([1, 1])
    opened = batch.reset()
    with pytest.raises(ValueError, match="valid action ID"):
        batch.step([1, 19])
    np.testing.assert_array_equal(batch.state().features, opened.features)


def test_masked_categorical_matches_independent_legal_log_softmax_and_gradients():
    logits = torch.tensor(
        [[0.3, 10.0, -0.7], [9.0, -2.0, 8.0]], dtype=torch.float64, requires_grad=True
    )
    legal = torch.tensor([[True, False, True], [False, True, False]])
    actions = torch.tensor([2, 1])
    dist = MaskedCategorical(logits, legal)
    reference = torch.stack((logits[0, legal[0]].log_softmax(0)[1], logits[1, 1].log_softmax(0)))
    torch.testing.assert_close(dist.log_prob(actions), reference)
    assert dist.greedy().tolist() == [0, 1]
    assert dist.entropy()[1] == 0
    assert torch.all(dist.probabilities[~legal] == 0)
    torch.testing.assert_close(dist.probabilities.sum(1), torch.ones(2, dtype=logits.dtype))
    (dist.log_prob(actions).sum() + dist.entropy().sum()).backward()
    assert torch.isfinite(logits.grad).all() and torch.all(logits.grad[~legal] == 0)
    assert logits.grad[0, 2] != 0
    with pytest.raises(ValueError, match="illegal"):
        dist.log_prob(torch.tensor([1, 1]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_finite_logits_and_reproducibility(dtype):
    largest = torch.finfo(dtype).max
    logits = torch.tensor([[largest, -largest, largest], [3.0, 1.0, 0.0]], dtype=dtype)
    mask = torch.tensor([[True, True, False], [True, False, True]])
    dist = MaskedCategorical(logits, mask)
    assert dist.entropy().isfinite().all()
    assert dist.log_prob(torch.tensor([1, 0])).isfinite().all()
    assert dist.probabilities[0].tolist() == [1.0, 0.0, 0.0]
    a, b = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    for _ in range(20):
        actions = dist.sample(a)
        assert torch.equal(actions, dist.sample(b)) and mask[torch.arange(2), actions].all()
    with pytest.raises(ValueError, match="live row"):
        MaskedCategorical(logits, torch.zeros_like(mask))


def test_buffer_retains_terminal_snapshots_and_episode_ids_across_calls(source):
    behavior = policy()
    collector = RolloutCollector(vector(source, None, 2), behavior)
    first = collector.collect(3)
    values = first.tensors()
    assert first.full and first.position == 3
    assert values["observations"].shape == (3, 2, 10, 4, 4)
    assert values["actions"].dtype == torch.int64 and values["values"] is None
    assert values["truncated"].tolist() == [[False, False], [False, True], [False, False]]
    assert values["episode_ids"].tolist() == [[0, 1], [0, 1], [0, 3]]
    assert values["next_observations"][1, 1, 0].sum() == 2
    assert values["observations"][2, 1, 0].sum() == 0
    assert values["next_action_masks"][1, 1].any()
    assert torch.all(values["old_log_probs"] == 0) and torch.all(values["entropy"] == 0)
    values["actions"][:] = 12
    assert first.flatten()["actions"].tolist()[:2] == [1, 1]
    with pytest.raises(ValueError, match="ineligible"):
        first.flatten(for_training=True)
    second = collector.collect(1)
    after = second.tensors()
    assert after["episode_ids"].tolist() == [[0, 3]]
    assert after["terminated"].tolist() == [[True, False]]
    assert after["truncated"].tolist() == [[False, True]]
    assert collector.metrics.summary()["episodes"] == {
        "started": 3,
        "completed": 3,
        "incomplete": 0,
        "solved": 1,
        "dead_ends": 0,
        "illegal": 0,
        "truncated": 2,
        "mean_length": 8 / 3,
        "mean_return": 1 / 3,
        "natural_mean_return": 1.0,
        "solve_rate": 1.0,
    }


def test_buffer_malformed_rows_and_overflow(source):
    behavior = policy(stochastic=True)
    collector = RolloutCollector(vector(source, None), behavior)
    collector.reset_slots([0])
    row = collector.advance().buffer_row()
    buffer = RolloutBuffer(1, 1, 4, behavior.identity)
    with pytest.raises(ValueError, match="rollout field"):
        buffer.add(replace(row, rewards=row.rewards.double()), behavior.identity)
    with pytest.raises(ValueError, match="identity"):
        buffer.add(row, PolicyIdentity("fixture", "2", True))
    updated = replace(row, observations=row.observations.clone().requires_grad_())
    buffer.add(updated, behavior.identity)
    assert not buffer.tensors()["observations"].requires_grad
    assert buffer.flatten(for_training=True)["policy"] == behavior.identity
    with pytest.raises(OverflowError):
        buffer.add(row, behavior.identity)
    buffer.reset()
    assert buffer.position == 0 and not buffer.full


def test_frozen_policy_and_exact_scheduled_counts(source):
    model = FixturePolicy()
    expected = model.scores.detach().clone()
    behavior = RolloutPolicy(PolicyIdentity("fixture", "1", True), model=model, seed=42)
    collector = RolloutCollector(vector(source, None, None, None), behavior)
    schedule = matched_schedule(source, 7, 17)
    raw = scheduled_collection(collector, schedule, horizon=2)
    assert [e["puzzle_index"] for e in raw["episodes"]] == schedule
    assert raw["metrics"]["episodes"]["completed"] == 7
    assert raw["metrics"]["transitions"]["count"] == sum(e["length"] for e in raw["episodes"])
    assert reward_summary(raw)["distinct_puzzles"] == 1
    assert torch.equal(model.scores, expected) and model.scores.grad is None


@pytest.mark.parametrize(
    ("rewards", "gamma", "expected"),
    [
        ([0.0, 0.0, 0.0, 1.0], 1.0, [1.0, 1.0, 1.0, 1.0]),
        ([0.0, 0.0, -1.0], 1.0, [-1.0, -1.0, -1.0]),
        ([0.0, 0.0, 0.0, 1.0], 0.99, [0.970299, 0.9801, 0.99, 1.0]),
    ],
)
def test_known_discounted_returns(rewards, gamma, expected):
    values = torch.tensor(rewards)[:, None]
    flags = torch.zeros_like(values, dtype=torch.bool)
    terminal = flags.clone()
    terminal[-1] = True
    actual = discounted_returns(values, terminal, flags, gamma=gamma)
    torch.testing.assert_close(actual[:, 0], torch.tensor(expected))


def test_returns_never_propagate_reset_episodes_and_require_bootstrap_values():
    rewards = torch.tensor([[0.0, 0.0], [0.0, -1.0], [0.0, 0.0], [1.0, 0.0]])
    terminated = torch.tensor([[False, False], [False, True], [False, False], [True, False]])
    truncated = torch.tensor([[False, False], [True, False], [False, False], [False, False]])
    with pytest.raises(ValueError, match="truncation"):
        discounted_returns(rewards, terminated, truncated)
    final_values = torch.zeros_like(rewards)
    final_values[1, 0] = 0.8
    with pytest.raises(ValueError, match="horizon"):
        discounted_returns(rewards, terminated, truncated, truncation_values=final_values)
    actual = discounted_returns(
        rewards,
        terminated,
        truncated,
        gamma=0.9,
        truncation_values=final_values,
        horizon_values=torch.tensor([float("nan"), 0.5]),
    )
    torch.testing.assert_close(
        actual, torch.tensor([[0.648, -0.9], [0.72, -1.0], [0.9, 0.405], [1.0, 0.45]])
    )
