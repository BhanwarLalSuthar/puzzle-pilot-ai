"""Exercise the RL episode contract against small, independent engine fixtures."""

import random

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium.envs.registration import EnvSpec
from gymnasium.utils.env_checker import check_env

from puzzle_pilot.data.encoding import FeatureChannel, encode_state
from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork, greedy_action
from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource, RewardConfig
from puzzle_pilot.rl.agents import sample_legal_action


def _stripes(size: int, *, vertical: bool = False) -> list[list[int]]:
    return [[c if vertical else r for c in range(size)] for r in range(size)]


@pytest.fixture
def source(corrected_board):
    return PuzzleSource.from_fixtures(4, [corrected_board.regions])


@pytest.fixture
def env(source):
    return PuzzlePilotEnv(4, source=source)


@pytest.mark.parametrize("size", range(4, 9))
def test_fixed_spaces_and_observable_features(size):
    layout = _stripes(size)
    env = PuzzlePilotEnv(size, source=PuzzleSource.from_fixtures(size, [layout]))
    action_space, observation_space = env.action_space, env.observation_space
    observation, info = env.reset(seed=7)
    assert isinstance(action_space, gym.spaces.Discrete) and action_space.n == size * size
    assert isinstance(observation_space, gym.spaces.Box)
    assert observation_space.shape == (10, size, size)
    assert observation_space.dtype == np.dtype("float32")
    assert observation.flags.c_contiguous and observation_space.contains(observation)
    np.testing.assert_array_equal(observation, encode_state(PuzzleBoard(layout)))
    assert info["board_size"] == size and info["legal_action_count"] == size * size
    assert env.reset()[0].shape == observation.shape
    assert env.action_space is action_space and env.observation_space is observation_space


@pytest.mark.parametrize("size", [3, 9, True, 4.0])
def test_invalid_sizes_are_rejected_before_loading_dataset(size):
    with pytest.raises(ValueError, match="Board size"):
        PuzzlePilotEnv(size)


def test_initialization_and_official_checker(source):
    with pytest.raises(ValueError, match="same board size"):
        PuzzlePilotEnv(5, source=source)
    with pytest.raises(ValueError, match="step limit"):
        PuzzlePilotEnv(4, source=source, max_episode_steps=0)
    with pytest.raises(ValueError, match="render"):
        PuzzlePilotEnv(4, source=source, render_mode="human")
    spec = EnvSpec("PuzzlePilot-v0", PuzzlePilotEnv, kwargs={"board_size": 4, "source": source})
    env = gym.make(spec, render_mode="ansi")
    check_env(env.unwrapped)
    env.reset(seed=0)
    assert isinstance(env.render(), str) and "+" in env.render()
    env.close()
    env.close()


def test_full_solve_matches_engine_and_observations(env, corrected_board):
    observation, info = env.reset(seed=42)
    total = 0.0
    assert not observation[FeatureChannel.QUEENS].any()
    assert info["last_action_legal"] is None and info["episode_step"] == 0
    for depth, action in enumerate([1, 7, 8, 14], 1):
        assert info["action_mask"][action]
        observation, reward, terminated, truncated, info = env.step(np.int64(action))
        corrected_board.place_queen(*decode_action(action, 4))
        np.testing.assert_array_equal(observation, encode_state(corrected_board))
        np.testing.assert_array_equal(info["action_mask"], corrected_board.get_action_mask())
        np.testing.assert_array_equal(env.action_masks(), info["action_mask"])
        assert info["queen_count"] == info["episode_step"] == depth
        assert info["last_action_legal"] and env.observation_space.contains(observation)
        assert (reward, terminated, truncated) == (float(depth == 4), depth == 4, False)
        total += reward
    assert info["board_status"] == "SOLVED" and info["end_reason"] == "solved"
    assert info["solved"] and total == 1 and not env.action_masks().any()
    with pytest.raises(RuntimeError, match="episode ends"):
        env.step(0)
    assert env.reset()[1]["queen_count"] == 0


@pytest.mark.parametrize("limit", [None, 3])
def test_observable_dead_end_takes_precedence_over_limit(source, limit):
    env = PuzzlePilotEnv(4, source=source, max_episode_steps=limit)
    env.reset()
    for depth, action in enumerate((2, 4, 13), 1):
        _, reward, terminated, truncated, info = env.step(action)
        assert info["last_action_legal"]
        assert info["board_status"] == ("DEAD_END" if depth == 3 else "IN_PROGRESS")
        assert (reward, terminated, truncated) == (-float(depth == 3), depth == 3, False)
        if depth == 1:
            assert info["legal_action_count"] == 5
    assert info["end_reason"] == "dead_end" and not env.action_masks().any()
    assert env.reset()[1]["end_reason"] is None


def test_illegal_placement_is_terminal_without_board_mutation(env):
    env.reset()
    before, _, _, _, earlier = env.step(1)
    after, reward, terminated, truncated, info = env.step(1)
    assert (reward, terminated, truncated) == (-1.0, True, False)
    assert info["end_reason"] == "illegal_action" and info["board_status"] == "IN_PROGRESS"
    assert info["last_action_legal"] is False and not info["solved"]
    assert info["episode_step"] == 2 and info["queen_count"] == 1
    assert info["legal_action_count"] == earlier["legal_action_count"] > 0
    np.testing.assert_array_equal(after, before)
    np.testing.assert_array_equal(info["action_mask"], earlier["action_mask"])
    with pytest.raises(RuntimeError, match="episode ends"):
        env.step(7)
    assert env.reset()[1]["legal_action_count"] == 16


@pytest.mark.parametrize("action", [-1, 16, "4", 4.0, None, True, np.bool_(False), [1]])
def test_out_of_space_or_malformed_actions_do_not_advance_episode(env, action):
    env.reset()
    before = env.action_masks()
    with pytest.raises(ValueError, match="Invalid action ID"):
        env.step(action)
    np.testing.assert_array_equal(env.action_masks(), before)
    assert env.step(1)[4]["episode_step"] == 1


def test_calls_before_reset_and_copy_protection(env):
    with pytest.raises(RuntimeError, match="before accessing"):
        env.step(1)
    with pytest.raises(RuntimeError, match="before accessing"):
        env.action_masks()
    assert env.render() is None
    observation, info = env.reset()
    assert set(info) == {
        "board_size",
        "queen_count",
        "episode_step",
        "legal_action_count",
        "action_mask",
        "board_status",
        "end_reason",
        "last_action_legal",
        "solved",
    }
    observation[:] = 0
    info["action_mask"][:] = False
    given_mask = env.action_masks()
    assert given_mask.dtype == np.bool_ and given_mask.shape == (16,) and given_mask.all()
    given_mask[:] = False
    observed, _, _, _, info = env.step(1)
    assert info["last_action_legal"] and observed[FeatureChannel.QUEENS, 0, 1] == 1


def test_truncation_keeps_observable_mask_and_state(source):
    env = PuzzlePilotEnv(4, source=source, max_episode_steps=1)
    env.reset()
    observation, reward, terminated, truncated, info = env.step(1)
    assert (reward, terminated, truncated) == (0.0, False, True)
    assert info["end_reason"] == "time_limit" and info["board_status"] == "IN_PROGRESS"
    assert info["queen_count"] == 1 and env.action_masks().any()
    np.testing.assert_array_equal(observation[1].ravel(), env.action_masks())
    with pytest.raises(RuntimeError, match="episode ends"):
        env.step(7)


def test_custom_terminal_reward_and_natural_solve_at_limit(source):
    with pytest.raises(ValueError, match="finite"):
        RewardConfig(solved=float("nan"))
    env = PuzzlePilotEnv(4, source=source, max_episode_steps=4, rewards=RewardConfig(solved=2))
    env.reset()
    for action in (1, 7, 8, 14):
        _, reward, terminated, truncated, info = env.step(action)
    assert (reward, terminated, truncated, info["end_reason"]) == (2, True, False, "solved")


def test_reproducible_local_reset_rng_and_debug_selection(corrected_board):
    fixtures = [_stripes(4), _stripes(4, vertical=True), corrected_board.regions]
    source = PuzzleSource.from_fixtures(4, fixtures)
    a, b, c = [PuzzlePilotEnv(4, source=source) for _ in range(3)]
    py_before, np_before = random.getstate(), np.random.get_state()

    def sequence(env, seed):
        return [env.reset(seed=seed if n == 0 else None)[0].tobytes() for n in range(12)]

    chain = sequence(a, 42)
    assert chain == sequence(b, 42) == sequence(a, 42)
    assert chain != sequence(c, 17) and len(set(chain)) == 3
    a.reset(seed=42)
    b.reset(seed=42)
    selected, _ = a.reset(options={"puzzle_index": 2})
    np.testing.assert_array_equal(selected, encode_state(corrected_board))
    np.testing.assert_array_equal(a.reset()[0], b.reset()[0])
    with pytest.raises(ValueError, match="eligible"):
        a.reset(options={"puzzle_index": 40})
    with pytest.raises(ValueError, match="puzzle_index option"):
        a.reset(options={"feature_override": []})
    assert random.getstate() == py_before
    np_after = np.random.get_state()
    np.testing.assert_array_equal(np_after[1], np_before[1])
    assert (np_after[0], *np_after[2:]) == (np_before[0], *np_before[2:])


def test_policy_masking_and_separate_random_agent_rng(env):
    observation, info = env.reset(seed=42)
    model = PuzzlePolicyNetwork(PolicyConfig()).eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(observation)[None])
        action = greedy_action(logits, torch.from_numpy(info["action_mask"])[None]).item()
    assert env.step(action)[4]["last_action_legal"]
    mask = env.action_masks()
    env.action_space.seed(8)
    a = [sample_legal_action(env.action_space, mask) for _ in range(30)]
    env.action_space.seed(8)
    assert a == [sample_legal_action(env.action_space, mask) for _ in range(30)]
    assert all(mask[action] for action in a)
