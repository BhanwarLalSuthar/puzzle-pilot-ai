"""Exercise schedule alignment, weight sources and safe compatibility checks."""

import csv
from dataclasses import asdict, replace

import torch

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training.config import SupervisedConfig
from puzzle_pilot.training.fine_tuning import run_arm
from puzzle_pilot.training.fine_tuning_config import FineTuningConfig
from puzzle_pilot.training.matched_sampling import MatchedPlan, TrainInventory
from puzzle_pilot.training.research import (
    DEVELOPMENT_KEYS,
    canonical,
    initial_model,
    reuse_mismatches,
    sampling_plans,
)
from puzzle_pilot.training.research_config import CONDITIONS, SEEDS, ResearchArm, experiment_matrix


def test_predeclared_matrix_controls_and_initialization():
    matrix = experiment_matrix()
    assert len(matrix) == 15
    assert {arm.training.seed for arm in matrix} == set(SEEDS)
    assert all(arm.updates == 4500 and arm.training.batch_size == 32 for arm in matrix)
    assert all(
        (arm.provenance, arm.initialization, arm.objective) == CONDITIONS[arm.arm] for arm in matrix
    )
    source = PuzzlePolicyNetwork()
    scratch = {model_fingerprint(initial_model(arm, source)) for arm in matrix if arm.arm == "e"}
    assert len(scratch) == 3
    assert all(initial_model(arm, source) is source for arm in matrix if arm.arm != "e")


def test_combined_samples_match_across_objective_and_model_seed():
    buckets = {size: tuple(range(100 * size, 100 * size + 43)) for size in range(4, 9)}
    all_ids = [i for rows in buckets.values() for i in rows]
    inventory = TrainInventory(buckets, frozenset(all_ids), frozenset(), {}, frozenset())
    matrix = experiment_matrix()
    plans = sampling_plans(matrix, inventory)
    for seed in SEEDS:
        assert len({plans[f"v2_{arm}_seed{seed}"].plan_sha256 for arm in "bcde"}) == 1
        assert len({plans[f"v2_{arm}_seed{seed}"].schedule_sha256 for arm in "abcde"}) == 1
    assert len({plans[f"v2_b_seed{seed}"].plan_sha256 for seed in SEEDS}) == 3
    arm = matrix[0]
    legacy = FineTuningConfig(
        arm.arm,
        arm.provenance,
        arm.updates,
        arm.validation_interval,
        arm.size_updates,
        arm.training,
    )
    plan = plans[arm.name]
    development = dict.fromkeys(DEVELOPMENT_KEYS, "fixture")
    prior = development | {
        "arms": {"a": canonical(asdict(legacy))},
        "schedule": list(plan.schedule),
        "schedule_sha256": plan.schedule_sha256,
        "plan_sha256": {"a": plan.plan_sha256},
        "eligible_by_size": {"a": {str(s): len(ids) for s, ids in buckets.items()}},
        "rollout_batch_size": 64,
        "scheduler": None,
        "early_stopping": None,
    }
    assert not reuse_mismatches(prior, development, arm, plan)
    prior["plan_sha256"]["a"] = "different"
    assert reuse_mismatches(prior, development, arm, plan) == ["actual sample order"]


def test_hybrid_resume_reproduces_optimized_loss_and_parameters(tmp_path, training_batch):
    class Validation:
        def evaluate(self, model, device):
            return {
                "states": {
                    "all": {
                        "kl_divergence": 0.2,
                        "cross_entropy": 0.4,
                        "correct_mass": 0.8,
                        "top1_accuracy": 0.75,
                        "set_nll": 0.1,
                    }
                },
                "rollout": {"solved": 3, "puzzles": 4, "solve_rate": 0.75},
                "validation_seconds": 0.0,
                "rollout_seconds": 0.0,
            }, {}

    config = ResearchArm(
        "d", "combined", 4, 2, {"4": 4}, SupervisedConfig(batch_size=2), objective="hybrid"
    )
    dataset = [{k: value[i % 2] for k, value in training_batch.items()} for i in range(5)]
    buckets = {4: tuple(range(5))}
    inventory = TrainInventory(
        buckets, frozenset(range(5)), frozenset(), dict.fromkeys(range(5), 1), frozenset()
    )
    plan = MatchedPlan((4,) * 4, buckets, seed=42, arm="b", batch_size=2)
    source = PuzzlePolicyNetwork(replace(PolicyConfig(), hidden_channels=8, residual_blocks=1))
    validation = Validation()
    metrics, paths = validation.evaluate(source, "cpu")
    args = (
        config,
        plan,
        inventory,
        dataset,
        validation,
        source,
        {"metrics": metrics, "puzzles": paths},
        {"dataset_fingerprint": "a" * 64},
    )
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    expected = run_arm(full, *args, device="cpu")
    run_arm(resumed, *args, device="cpu", through_step=2)
    observed = run_arm(resumed, *args, device="cpu")
    assert expected["tensor_sha256"] == observed["tensor_sha256"]
    assert read_json(full / "sample_exposure.json") == read_json(resumed / "sample_exposure.json")
    for directory in (full, resumed):
        with (directory / "history.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["step"] for row in rows] == ["0", "2", "4"]
        assert rows[-1]["training_objective"] == "hybrid"
        objective = float(rows[-1]["training_optimized_loss"])
        common_ce, set_nll = (
            float(rows[-1][key]) for key in ("training_cross_entropy", "training_set_nll")
        )
        torch.testing.assert_close(objective, 0.5 * (common_ce + set_nll), atol=1e-6, rtol=1e-6)
