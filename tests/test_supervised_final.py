"""Verify Phase 6D behavior on synthetic boards without opening the held-out split."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation import supervised_final
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import (
    export_artifact,
    greedy_inference,
    load_artifact,
    verify_equivalence,
)
from puzzle_pilot.evaluation.replay import record_episode
from puzzle_pilot.evaluation.supervised_final_analysis import (
    aggregate_trials,
    confidence_rows,
    inspect_final_traces,
    reliability,
    solve_intervals,
)
from puzzle_pilot.evaluation.supervised_final_report import verify_report
from puzzle_pilot.models import PuzzlePolicyNetwork
from puzzle_pilot.training.checkpoint import FORMAT
from puzzle_pilot.training.fine_tuning_source import identity_digest


def test_protocol_cannot_change(tmp_path, monkeypatch):
    monkeypatch.setattr(supervised_final, "_environment", lambda: {"git_revision": "example"})
    design = supervised_final.frozen_design("cpu", {"v2d": {}}, 22)
    assert (design["primary_comparison"], design["resamples"], design["split"]) == (
        "forced",
        10000,
        "test",
    )
    original = supervised_final.locked_protocol(tmp_path, design, {"source": "hash"})
    assert supervised_final.locked_protocol(tmp_path, design, {"source": "hash"}) == original
    with pytest.raises(ValueError, match="changed"):
        supervised_final.locked_protocol(tmp_path, design | {"seed": 9}, {"source": "hash"})


def test_checkpoint_identity_and_frozen_model(tmp_path, monkeypatch):
    net = PuzzlePolicyNetwork()
    identity = model_fingerprint(net)
    path = tmp_path / "last.pt"
    torch.save(
        {
            "format": FORMAT,
            "dataset_fingerprint": supervised_final.DATASET_SHA,
            "feature_schema_version": 1,
            "model_config": asdict(net.config),
            "model": net.state_dict(),
            "seed": 42,
            "global_step": 4500,
            "purpose": "v2_d_seed42/last",
            "experiment_state": {"protocol_sha256": "matrix"},
        },
        path,
    )
    digest = sha256_file(path)
    entry = {
        "path": path.as_posix(),
        "step": 4500,
        "checkpoint_sha256": digest,
        "tensor_sha256": identity,
    }
    candidate = {
        "condition": "d",
        "representative_seed": 42,
        "dataset_fingerprint": supervised_final.DATASET_SHA,
        "checkpoint": entry,
        "protocol_sha256": "matrix",
    }
    monkeypatch.setitem(supervised_final.LOCKED_CHECKPOINTS, "v2d", (path, digest))
    monkeypatch.setattr(supervised_final, "RESEARCH", tmp_path)
    (tmp_path / "candidate.json").write_text(json.dumps(candidate))
    (tmp_path / "research_comparison.json").write_text(
        json.dumps(
            {
                "protocol_sha256": "matrix",
                "runs": {"d": {"42": {"checkpoint": entry}}},
            }
        )
    )
    restored, details = supervised_final.load_final_model("v2d", "cpu")
    assert details["tensor_sha256"] == identity
    supervised_final.verify_frozen({"v2d": restored}, {"v2d": details})
    with torch.no_grad():
        next(restored.parameters()).add_(1)
    with pytest.raises(ValueError, match="changed"):
        supervised_final.verify_frozen({"v2d": restored}, {"v2d": details})
    monkeypatch.setitem(supervised_final.LOCKED_CHECKPOINTS, "v2d", (path, "altered"))
    with pytest.raises(ValueError, match="Checkpoint hash"):
        supervised_final.load_final_model("v2d", "cpu")


def test_trials_macro_and_paired_intervals():
    one = aggregate_trials([["SOLVED", 4, False, 0.01], ["DEAD_END", 2, False, 0.02]], 2)
    assert one["solve_rate"] == 0.5 and one["mean_moves"] == 3
    sizes = {"a": 4, "b": 4, "c": 6, "d": 6, "e": 6}
    episodes = {
        name: {key: {"solve_rate": rate} for key, rate in zip(sizes, rates, strict=True)}
        for name, rates in (("v2d", [1, 1, 0, 0, 0]), ("forced", [0, 1, 0.5, 0, 0]))
    }
    actions = {
        "v2d": {
            key: {"all": {"top1_accuracy": 0.5, "correct_mass": 0.75, "samples": i}}
            for i, key in enumerate(sizes, 1)
        }
    }
    design = {
        "seed": 42,
        "resamples": 100,
        "primary_policy": "v2d",
        "primary_comparison": "forced",
        "secondary_comparisons": [],
    }
    result = solve_intervals(episodes, actions, sizes, design)
    assert result["policy_solve"]["v2d"]["dataset_weighted"]["estimate"] == 0.4
    assert result["policy_solve"]["v2d"]["macro"]["estimate"] == 0.5
    assert result["v2d_action"]["all"]["top1_accuracy"]["samples"] == 15
    pair = result["paired_solve"]["forced"]
    assert pair["estimate"] == 0.1
    assert [pair[n] for n in ("primary_favored", "comparison_favored", "equal")] == [1, 1, 3]


def test_confidence_keeps_legal_actions_and_soft_target_semantics():
    probs = np.array([[0.2, 0.3, 0.5, 1.0], [0.45, 0.45, 0.1, 1.0]])
    legal = np.tile([True, True, True, False], (2, 1))
    target = np.tile([0.5, 0.5, 0, 0], (2, 1))
    rows = confidence_rows(np.log(probs), legal, target)
    assert rows["best_rank"].tolist() == [2, 1]
    assert rows["hit"].tolist() == [False, True]
    assert np.allclose(rows["brier"], [0.38, 0.015])
    assert np.allclose(rows["mass"], [0.5, 0.9])
    assert np.allclose(rows["reference"], [0.5, 0.5])
    bins = reliability(rows["confidence"], rows["hit"], rows["mass"], 10)
    assert sum(group["states"] for group in bins) == 2


def test_failure_retrospective_is_annotated_without_altering_trace(corrected_board):
    class FixedPolicy(nn.Module):
        def forward(self, features):
            assert torch.is_inference_mode_enabled() and not self.training
            out = features.new_zeros((len(features), 16))
            out[:, [1, 7, 8, 14]] = 2
            out[:, 2] = 2.05
            return out

    trace = record_episode(FixedPolicy(), corrected_board.regions.tolist(), "cpu")
    original = deepcopy(trace)
    result, replays = inspect_final_traces(
        {"puzzle": trace},
        {
            "puzzle": {
                "puzzle_index": 31,
                "board_size": 4,
                "generation_config": {"strategy": "standard"},
                "singleton_regions": 2,
                "solver_statistics": {"nodes_visited": 30},
                "audit": {"solution_action_ids": [1, 7, 8, 14]},
            }
        },
        {"near_tie_logit_gap": 0.1, "high_search_cost_nodes": 30},
    )
    assert result["rank_second_rate"] == 1
    error = result["failures"][0]
    assert (
        error["puzzle_id"],
        error["depth"],
        error["selected"],
        error["best_correct_action"],
    ) == (31, 0, 2, 1)
    assert error["high_search_cost"] and trace == original
    assert replays["puzzle"]["steps"] == original["steps"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_portable_export_matches_source(tmp_path, corrected_board, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = PuzzlePolicyNetwork().to(device).eval().requires_grad_(False)
    identity = model_fingerprint(model)
    directory = tmp_path / "portable"
    export_artifact(directory, model, {"sha256": "checkpoint"}, "SHA `{model_sha256}`")
    export_artifact(directory, model, {"sha256": "checkpoint"}, "existing files remain usable")
    restored = load_artifact(directory, device)
    assert (
        verify_equivalence(model, restored, [corrected_board], device)[
            "max_absolute_logit_difference"
        ]
        == 0
    )
    assert model_fingerprint(model) == identity and all(p.grad is None for p in model.parameters())
    payload = torch.load(directory / "model.pt", weights_only=True)
    assert set(payload) == {"format", "model_config", "feature_schema_version", "model"}
    response = greedy_inference(restored, corrected_board)
    assert response["status"] in {"SOLVED", "DEAD_END"} and corrected_board.queen_count == 0
    assert sum(move["probability"] for move in response["ranked_actions"]) == pytest.approx(1)
    (directory / "feature_schema.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        load_artifact(directory, device)


def test_future_rl_config_preserves_split_distribution_and_exclusions():
    root = Path("configs/datasets")
    previous = read_json(root / "phase6a_v1_0.json")
    future = read_json(root / "v1.1_rl_benchmark.json")
    assert future["split"] == "test"
    assert future["counts_by_size"] == {
        size: quota["test"] for size, quota in previous["counts"].items()
    }
    assert future["mixture_percent_by_size"] == previous["mixture"]
    assert future["generation_seed"] not in {previous["master_seed"], previous["reserved_seed"]}
    assert future["canonical_exclusion"]["all_splits_of"] == [
        "datasets/v0.1/puzzles.jsonl",
        "datasets/v1.0/puzzles.jsonl",
    ]
    assert future["evaluation"]["resamples"] >= 10000


def test_report_rejects_wrong_numbers():
    protocol = {"design": {"expected_puzzles": 1, "expected_states": 12}}
    digest = identity_digest(protocol)
    result = {
        "protocol_sha256": digest,
        "calibration": {"states": 12},
        "policies": {"v1": {"solved": 0}, "v2d": {"solved": 1}},
        "by_size": {
            name: {"4": {"puzzles": 1, "solved": count}} for name, count in (("v1", 0), ("v2d", 1))
        },
        "statistics": {"paired_solve": {"v1": {"pairs": {"p1": {"primary": 1}}}}},
        "failures": {"failed_puzzles": 0},
    }
    replays = {
        "p1": {
            "size": 4,
            "paths": {
                "v1": {"status": "DEAD_END", "first_error": {}},
                "v2d": {"status": "SOLVED", "first_error": None},
            },
        }
    }
    resources = {"protocol_sha256": digest}
    verify_report(protocol, result, replays, resources)
    replays["p1"]["paths"]["v2d"]["status"] = "DEAD_END"
    with pytest.raises(ValueError, match="solve counts differ"):
        verify_report(protocol, result, replays, resources)
