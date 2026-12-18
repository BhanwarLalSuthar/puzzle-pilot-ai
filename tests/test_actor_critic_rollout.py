"""Verify real successor observations, explicit bootstrap targets and rollout versions."""

import pytest
import torch
from torch import Tensor, nn

from puzzle_pilot.models import ActorCriticConfig, PolicyConfig, PuzzleActorCritic
from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl.actor_critic_policy import ActorCriticRolloutPolicy
from puzzle_pilot.rl.collector import RolloutCollector
from puzzle_pilot.rl.policies import PolicyIdentity, RolloutPolicy
from puzzle_pilot.rl.rollout_buffer import RolloutBuffer
from puzzle_pilot.rl.vector_env import PuzzleVectorEnv


class DepthCritic(nn.Module):
    """Return deliberately distinct values for empty, truncated and live boards."""

    def __init__(self, preferred: list[int]) -> None:
        super().__init__()
        scores = torch.full((16,), -9.0)
        for rank, action in enumerate(preferred):
            scores[action] = 10.0 - rank
        self.scores = nn.Parameter(scores)

    def value(self, obs: Tensor) -> Tensor:
        depths = obs[:, 0].sum((1, 2)).long()
        return obs.new_tensor([-0.9, 0.8, -0.4, 0.25, 0.6])[depths]

    def forward(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        assert torch.is_inference_mode_enabled()
        return self.scores.expand(len(obs), -1), self.value(obs)


class SyntheticPolicy(RolloutPolicy):
    has_values = True

    def __init__(self, actions: list[int]) -> None:
        super().__init__(PolicyIdentity("depth_fixture", "1", False), model=DepthCritic(actions))
        self.boundaries = []

    @torch.inference_mode()
    def predict_values(self, observations: Tensor, *, profile=None) -> Tensor:
        self.boundaries.append(observations[:, 0].sum((1, 2)).tolist())
        return self._model.value(observations)


@pytest.fixture
def source(corrected_board):
    return PuzzleSource.from_fixtures(4, [corrected_board.regions])


def build(source, policy, limits):
    vector = PuzzleVectorEnv(
        [PuzzlePilotEnv(4, source=source, max_episode_steps=limit) for limit in limits]
    )
    return RolloutCollector(vector, policy)


def test_truncation_and_live_horizon_reuse_true_successor_values(source):
    policy = SyntheticPolicy([1, 7, 8, 14])
    collector = build(source, policy, [1, None])
    first = collector.collect(2)
    data = first.tensors()
    assert policy.boundaries == [[1.0], [1.0, 2.0]]
    torch.testing.assert_close(data["values"], torch.tensor([[-0.9, -0.9], [-0.9, 0.8]]))
    torch.testing.assert_close(data["next_values"], torch.tensor([[0.8, 0.8], [0.8, -0.4]]))
    assert data["truncated"].tolist() == [[True, False], [True, False]]
    assert (
        data["next_observations"][0, 0, 0].sum() == 1 and data["observations"][1, 0, 0].sum() == 0
    )
    torch.testing.assert_close(
        first.returns(gamma=0.9), torch.tensor([[0.72, -0.324], [0.72, -0.36]])
    )
    assert not data["values"].requires_grad and not data["next_values"].requires_grad
    second = collector.collect(2)
    second_data = second.tensors()
    assert second_data["terminated"].tolist() == [[False, False], [False, True]]
    assert second_data["truncated"][-1].tolist() == [True, False]
    assert second_data["episode_ids"][:, 1].tolist() == [1, 1]
    assert policy.boundaries[-1] == [1.0]
    assert second_data["next_values"][-1, 1] == 0
    torch.testing.assert_close(second.returns(gamma=0.9), torch.tensor([[0.72, 0.9], [0.72, 1.0]]))


def test_natural_failure_has_zero_value_and_returns_stop_at_resets(source):
    policy = SyntheticPolicy([2, 4, 13])
    collector = build(source, policy, [None])
    data = collector.collect(6)
    assert policy.boundaries == []
    values = data.tensors()
    assert values["episode_ids"].view(-1).tolist() == [0, 0, 0, 1, 1, 1]
    torch.testing.assert_close(data.returns(), torch.full((6, 1), -1.0))
    assert values["next_values"].view(-1).tolist()[2::3] == [0.0, 0.0]
    assert values["values"][3, 0] == torch.tensor(-0.9)


def test_replica_version_guard_and_criticless_storage(source):
    config = ActorCriticConfig(PolicyConfig(hidden_channels=8, groups=2, residual_blocks=1), 8)
    initial = PuzzleActorCritic(config)
    policy = ActorCriticRolloutPolicy(initial, device="cpu")
    collector = build(source, policy, [None])
    first = collector.collect(1)
    assert first.tensors()["values"].shape == (1, 1)
    assert first.policy.version == policy.identity.version
    policy.synchronize(PuzzleActorCritic(ActorCriticConfig(config.actor, 8, 19)))
    first.reset()
    with pytest.raises(ValueError, match="matching policy"):
        collector.collect(1, buffer=first)
    assert collector.collect(1).policy.version != first.policy.version
    uniform = RolloutPolicy(PolicyIdentity("uniform", "1", True))
    no_values = build(source, uniform, [None]).collect(1)
    assert no_values.value_fields == (False, False)
    assert no_values.tensors()["next_values"] is None
    with pytest.raises(ValueError, match="horizon"):
        no_values.returns()
    with pytest.raises(ValueError, match="Successor values"):
        RolloutBuffer(1, 1, 4, uniform.identity, store_next_values=True)
