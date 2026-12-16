"""Check artifact agreement and safe, standalone replay report embedding."""

import json
import re

import pytest

from puzzle_pilot.evaluation.held_out_analysis import _csv
from puzzle_pilot.evaluation.reporting import generate_report
from puzzle_pilot.training.run_files import write_json


def test_report_validates_artifacts_and_preserves_completed_output(tmp_path):
    action = {"samples": 1, "top1_accuracy": 1.0}
    policy = {
        "episodes": 1,
        "distinct_puzzles": 1,
        "solve_rate": 1.0,
        "mean_moves": 4.0,
        "dead_end_rate": 0.0,
        "invalid_action_rate": 0.0,
        **{
            group: action for group in ("all", "mixed_choice", "empty", "no_singleton", "no_forced")
        },
    }
    pair = {"estimate": 0.0, "ci95": [0.0, 0.0], "pairs": {"id": {"comparison": 1.0}}}
    write_json(
        tmp_path / "test_metrics.json",
        {
            "states": {"all": action},
            "policies": {"trained": policy, "forced": policy},
            "solved": 1,
            "failed": 0,
        },
    )
    write_json(
        tmp_path / "summary.json",
        {
            "test": action,
            "solved": 1,
            "failed": 0,
            "solve_rate": 1.0,
            "primary_comparison": pair,
        },
    )
    write_json(
        tmp_path / "rollout_traces.json",
        {
            "id": {"status": "SOLVED", "first_error": None, "size": 4},
        },
    )
    write_json(tmp_path / "bootstrap_intervals.json", {"paired_solve": {"forced": pair}})
    write_json(tmp_path / "failure_analysis.json", {"failures": []})
    sentinel = "</script><script>alert(1)</script>"
    write_json(tmp_path / "checkpoint_identity.json", {"trained": {"model": {"name": sentinel}}})
    _csv(
        tmp_path / "baseline_comparison.csv",
        [
            {
                "policy": name,
                **{k: v for k, v in policy.items() if not isinstance(v, dict)},
                **{
                    f"{group}_accuracy": 1.0
                    for group in ("all", "mixed_choice", "empty", "no_singleton", "no_forced")
                },
            }
            for name in ("trained", "forced")
        ],
    )
    _csv(
        tmp_path / "per_puzzle_results.csv",
        [
            {"policy": name, "fingerprint": "id", "board_size": 4, "solve_rate": 1.0}
            for name in ("trained", "forced")
        ],
    )
    path = generate_report(tmp_path)
    html = path.read_text(encoding="utf-8")
    payload = re.search(r'id="data">(.*?)</script>', html, re.S)[1]
    data = json.loads(payload)
    assert sentinel not in html and data["identity"]["model"]["name"] == sentinel
    assert data["summary"]["solved"] == 1
    saved = path.stat().st_mtime_ns
    assert generate_report(tmp_path) == path and path.stat().st_mtime_ns == saved
    write_json(tmp_path / "checkpoint_identity.json", {"trained": {"model": {"name": "changed"}}})
    with pytest.raises(FileExistsError):
        generate_report(tmp_path)
    generate_report(tmp_path, replace_existing=True)
    _csv(
        tmp_path / "per_puzzle_results.csv",
        [
            {"policy": name, "fingerprint": "id", "board_size": 4, "solve_rate": 0.0}
            for name in ("trained", "forced")
        ],
    )
    with pytest.raises(ValueError, match="Per-puzzle CSV results"):
        generate_report(tmp_path, replace_existing=True)
