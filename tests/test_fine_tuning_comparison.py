"""Paired analysis, layer norms and report evidence agreement on small fixtures."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training.fine_tuning import write_arm_history
from puzzle_pilot.training.fine_tuning_comparison import layer_changes, paired_comparison
from puzzle_pilot.training.fine_tuning_report import check_report
from puzzle_pilot.training.fine_tuning_source import identity_digest


def fixture_result():
    all_states = {
        "cross_entropy": 0.42,
        "kl_divergence": 0.2,
        "top1_accuracy": 0.75,
        "correct_mass": 0.8,
    }
    return {
        "states": {"all": all_states, "mixed_choice": all_states, "no_forced": all_states},
        "rollout": {"solved": 5, "puzzles": 5, "solve_rate": 1.0},
    }


def test_paired_comparison_aligns_and_reproduces():
    yes = {"size": 7, "status": "SOLVED", "action_rows_hits": [12, 11]}
    no = {"size": 7, "status": "DEAD_END", "action_rows_hits": [12, 9]}
    a = dict.fromkeys((str(i) for i in range(5)), yes)
    b = dict.fromkeys(reversed(list(a)), no)
    result = fixture_result()
    first = paired_comparison(a, b, result, result, seed=42, resamples=200)
    assert first == paired_comparison(a, b, result, result, seed=42, resamples=200)
    assert first["solve"]["estimate"] == 1
    assert first["larger_solve"]["ci95"] == [1.0, 1.0]
    assert first["action"]["estimate"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError, match="identical puzzle"):
        paired_comparison(a, {"missing": no}, result, result, seed=42, resamples=200)


def test_relative_layer_adaptation_uses_exact_groups():
    config = replace(PolicyConfig(), hidden_channels=8)
    source, final = PuzzlePolicyNetwork(config), PuzzlePolicyNetwork(config)
    with torch.no_grad():
        final.head.weight.mul_(2)
    change = layer_changes(source, final)
    assert len(change) == 6
    assert change["Policy head"]["relative_change"] == 1
    assert sum(g["difference_norm"] > 0 for g in change.values()) == 1
    assert sum(g["parameters"] for g in change.values()) == source.trainable_parameter_count()


def test_report_rejects_tampered_csv_or_replay(tmp_path: Path):
    protocol = {"seed": 42}
    result = fixture_result()
    history = [{"step": 0, "validation": result, "training": None}]
    arms = {
        arm: {"history": history, "checkpoints": {"last": {"metrics": result}}}
        for arm in ("a", "b")
    }
    puzzles = {
        str(i): {"paths": {m: {"status": "SOLVED"} for m in ("v1", "a", "b")}} for i in range(5)
    }
    pair = {"solve": {"pairs": {key: {"primary": 1.0, "comparison": 1.0} for key in puzzles}}}
    comparison = {
        "protocol_sha256": identity_digest(protocol),
        "baseline": result,
        "arms": arms,
        "paired": {"b_minus_a": pair},
    }
    for arm in arms:
        directory = tmp_path / f"v2_{arm}_seed42"
        directory.mkdir()
        write_arm_history(directory, history)
    check_report(tmp_path, protocol, comparison, puzzles)
    puzzles["0"]["paths"]["b"]["status"] = "DEAD_END"
    with pytest.raises(ValueError, match="terminal outcome"):
        check_report(tmp_path, protocol, comparison, puzzles)
    csv = tmp_path / "v2_a_seed42/history.csv"
    csv.write_text(csv.read_text().replace(",5,1.0,", ",4,1.0,"), encoding="utf-8")
    with pytest.raises(ValueError, match="CSV history"):
        check_report(tmp_path, protocol, comparison, puzzles)
