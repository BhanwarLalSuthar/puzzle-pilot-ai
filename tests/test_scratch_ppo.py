"""Focused tests for the scratch PPO protocol using small development fixtures."""

import json
import random
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.rl import scratch_study as study
from puzzle_pilot.rl.environment import PuzzlePilotEnv
from puzzle_pilot.rl.ppo_trainer import PPOTrainer
from puzzle_pilot.rl.puzzle_source import SIZES, PuzzleSource
from puzzle_pilot.rl.scratch_report import outcomes, paired, retention, sparsity


@pytest.mark.parametrize("seed", study.SEEDS)
def test_matched_random_only_models(seed, monkeypatch):
    def no_load(*args, **kwargs):
        raise AssertionError("Fresh initialization attempted a checkpoint load")

    monkeypatch.setattr(torch, "load", no_load)
    left, right = study.initialize(seed), study.initialize(seed)
    assert left.initialization_mode == right.initialization_mode == "random"
    assert left.actor_source_fingerprint is right.actor_source_fingerprint is None
    assert model_fingerprint(left) == model_fingerprint(right)
    assert model_fingerprint(left) != model_fingerprint(study.initialize(seed + 1))
    assert left.parameter_counts()["total"] == 310210
    assert all(
        a.data_ptr() != b.data_ptr()
        for a, b in zip(left.parameters(), right.parameters(), strict=True)
    )


@pytest.mark.parametrize("seed", study.SEEDS)
def test_schedule_order_and_equal_training_budget(seed):
    mixed, progressive = (study.schedule(arm, seed) for arm in study.ARMS)
    assert len(mixed) == len(progressive) == 60
    assert mixed != progressive
    assert mixed == study.schedule("RL-S1", seed)
    for start in range(0, 60, 5):
        assert sorted(mixed[start : start + 5]) == list(SIZES)
    for start, n in enumerate(SIZES):
        assert progressive[start * 12 : (start + 1) * 12] == [n] * 12
    for arm in (mixed, progressive):
        budget = {n: count * study.config(seed).transitions for n, count in Counter(arm).items()}
        assert sum(budget.values()) == 122880
        assert budget == dict.fromkeys(SIZES, 24576)
    cfg = study.config(seed)
    assert cfg.reference_kl_coefficient == 0
    assert not cfg.detach_critic


def test_training_sources_exclude_validation_and_unlabeled_fixtures(ppo_fixture, corrected_board):
    model, cfg, fixture = ppo_fixture
    trainer = PPOTrainer(model, cfg, fixture)
    validation = PuzzleSource(4, [(0, corrected_board.regions)], split="validation")
    for excluded in (fixture, validation):
        with pytest.raises(ValueError, match="training layouts"):
            study.SizeBuckets(trainer, {4: excluded})


def test_training_inventory_projects_geometry_without_solution_fields(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_version": "v1.0",
                "status": "complete",
                "counts_by_size_and_split": {str(n): {"train": {"puzzles": 1}} for n in SIZES},
            }
        ),
        encoding="utf-8",
    )
    rows = [
        {
            "attempt": 0,
            "board_size": n,
            "fingerprint": str(n),
            "puzzle_index": n + offset,
            "region_size_std": 0,
            "regions": np.arange(n)[:, None].repeat(n, axis=1).tolist(),
            "sampling": {},
            "solution_actions": ["opaque hidden label"],
            "split": split,
            "verified_unique": True,
        }
        for n in SIZES
        for split, offset in (("train", 0), ("validation", 10))
    ]
    inventory = tmp_path / "puzzles.jsonl"
    inventory.write_text(
        "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows),
        encoding="utf-8",
    )
    (tmp_path / "checksums.json").write_text(
        json.dumps({p.name: sha256_file(p) for p in (manifest, inventory)}), encoding="utf-8"
    )
    source = PuzzleSource.from_dataset(4, "train", root=tmp_path)
    assert source.puzzle_indices == (4,)
    assert not source.empty_board(4).queens.any()
    with pytest.raises(ValueError, match="not eligible"):
        source.empty_board(14)


def test_environment_exposes_only_current_board_and_puzzle_draws_have_separate_rng(corrected_board):
    layouts = [(0, corrected_board.regions), (1, corrected_board.regions.T)]
    source = PuzzleSource(4, layouts, split="train")
    a, b = (PuzzlePilotEnv(4, source=source, puzzle_seed=5) for _ in range(2))
    for i in range(12):
        left, info = a.reset(seed=i)
        right, _ = b.reset(seed=100 + i)
        assert left.shape == (10, 4, 4) and not left[0].any()
        assert not {"solution", "expert_action", "correct_action_mask"}.intersection(info)
        np.testing.assert_array_equal(left, right)
        assert any(np.array_equal(left, encode_state(source.empty_board(j))) for j in (0, 1))


def test_size_switch_uses_current_policy_and_preserves_live_episode(ppo_fixture, corrected_board):
    model, cfg, _ = ppo_fixture
    cfg = replace(cfg, num_envs=1, rollout_horizon=1, minibatch_size=1, ppo_epochs=1)
    sources = {
        4: PuzzleSource(4, [(0, corrected_board.regions)], split="train"),
        5: PuzzleSource(5, [(0, np.arange(5)[:, None].repeat(5, axis=1))], split="train"),
    }
    trainer = PPOTrainer(model, cfg, sources[4])
    buckets = study.SizeBuckets(trainer, sources)
    first = buckets.select(4)
    a = trainer.collect()
    a_raw = a.tensors()
    with pytest.raises(RuntimeError, match="current rollout"):
        buckets.select(5)
    trainer.update(a)
    assert not bool(a_raw["terminated"].any())
    buckets.select(5)
    b = trainer.collect()
    assert b.policy.version != a.policy.version
    assert b.tensors()["observations"].shape == (1, 1, 10, 5, 5)
    trainer.update(b)
    assert buckets.select(4) is first
    c = trainer.collect()
    raw = c.tensors()
    assert c.policy.version == trainer.version != b.policy.version
    assert torch.equal(a_raw["next_observations"], raw["observations"])
    assert torch.equal(a_raw["episode_ids"], raw["episode_ids"])
    current = trainer.policy.predict_values(raw["observations"][0])
    assert torch.equal(current, raw["values"][0])
    assert trainer.environment_steps == 2
    buckets.close()


def test_validation_does_not_advance_training_or_global_rng(ppo_fixture, corrected_board):
    model, cfg, fixture = ppo_fixture
    trainer = PPOTrainer(model, cfg, fixture)
    source = PuzzleSource(4, [(0, corrected_board.regions)], split="validation")
    torch_before = torch.random.get_rng_state()
    numpy_before = np.random.get_state()
    random_before = random.getstate()
    sampling_before = trainer.policy.sampling_state()
    shuffle_before = trainer.shuffle.get_state()
    left = study.evaluate_size(model, source, 701)
    right = study.evaluate_size(model, source, 701)
    assert left == right
    assert torch.equal(torch_before, torch.random.get_rng_state())
    assert torch.equal(sampling_before, trainer.policy.sampling_state())
    assert torch.equal(shuffle_before, trainer.shuffle.get_state())
    np.testing.assert_equal(numpy_before, np.random.get_state())
    assert random_before == random.getstate()


def test_first_success_across_rollout_horizons_and_zero_success():
    def buffer(actions, ends, ids=(0, 0)):
        values = {
            "episode_ids": torch.tensor(ids),
            "actions": torch.tensor(actions),
            "end_reasons": ends,
        }
        return SimpleNamespace(board_size=4, capacity=2, num_envs=1, flatten=lambda: values)

    tracker = study.SuccessTracker([])
    assert tracker.observe(buffer((1, 7), (None, None)), [], 1) is None
    result = tracker.observe(buffer((8, 14), (None, "solved")), [object()], 2)
    assert result["actions_row_major"] == [1, 7, 8, 14]
    assert result["global_transition"] == 4
    assert result["global_episode"] == result["size_episode"] == 1
    empty = sparsity(
        [
            {
                "board_size": 4,
                "episodes": 2,
                "positive": 0,
                "negative": 2,
                "zero_success": True,
                "behavior_entropy": 1.0,
                "first_success": None,
                "environment_steps": 10,
            }
        ],
        4,
    )
    assert empty["zero_success_rollout_fraction"] == 1
    assert empty["positive_reward_frequency"] == empty["return_variance"] == 0


def test_forgetting_uses_stage_end_and_observed_maximum():
    rates = dict(zip(study.EVALUATIONS, [0.1, 0.2, 0.6, 0.7, 0.5, 0.4], strict=True))
    curve = retention(rates, 5)
    assert curve == pytest.approx(
        {
            "initial": 0.1,
            "before_direct_exposure": 0.2,
            "pre_exposure_change": 0.1,
            "stage_end": 0.6,
            "final": 0.4,
            "best_observed": 0.7,
            "final_minus_stage": -0.2,
        }
    )


def test_aggregation_keeps_seed_outcomes_together_and_weights_sizes():
    deltas = {
        "4": np.array([[1, 1], [0, 0], [-1, -1]]),
        "8": np.ones((3, 6)),
    }
    aggregate = paired(deltas)
    assert aggregate["overall"]["mean"] == 0.75
    assert aggregate["overall"]["low"] == aggregate["overall"]["high"] == 0.75
    assert aggregate["overall"]["sd"] == 0.25
    assert aggregate["macro"]["mean"] == 0.5
    evaluation = {
        "stochastic": {
            "samples": {
                "4": {
                    "701": {"outcomes": [{"puzzle_index": 1, "end_reason": "solved"}]},
                    "702": {"outcomes": [{"puzzle_index": 1, "end_reason": "dead_end"}]},
                }
            }
        }
    }
    ids, sampled = outcomes(evaluation, "stochastic", 4)
    assert ids == [1] and sampled.tolist() == [0.5]


def test_empirical_critic_baseline_and_undefined_explained_variance():
    stats = study.critic_quality([0.25, 0.25], [-1, -1])
    assert stats["explained_variance"] is None
    assert stats["constant_mean_mse"] == 0
    assert stats["mse"] == 1.5625
    assert study.critic_quality([-1, 1], [-1, 1])["explained_variance"] == 1
