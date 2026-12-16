"""Validate evaluation artifact agreement and embed a standalone replay dashboard."""

import csv
import json
from pathlib import Path

from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.run_files import atomic_text

from .replay_dashboard import HTML


def _verify(directory: Path, results: dict, replays: dict, intervals: dict, summary: dict) -> None:
    policies = results["policies"]
    if (
        results["states"]["all"] != summary["test"]
        or results["solved"] != summary["solved"]
        or results["failed"] != summary["failed"]
        or sum(t["status"] == "SOLVED" for t in replays.values()) != summary["solved"]
        or len(replays) != policies["trained"]["distinct_puzzles"]
        or policies["trained"]["solve_rate"] != summary["solve_rate"]
        or intervals["paired_solve"]["forced"]["estimate"]
        != summary["primary_comparison"]["estimate"]
        or intervals["paired_solve"]["forced"]["ci95"] != summary["primary_comparison"]["ci95"]
    ):
        raise ValueError("Summary, replay, and test statistics disagree")
    with (directory / "baseline_comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [r["policy"] for r in rows] != list(policies):
        raise ValueError("CSV policy inventory differs")
    for row in rows:
        policy = policies[row["policy"]]
        for key in (
            "episodes",
            "distinct_puzzles",
            "solve_rate",
            "mean_moves",
            "dead_end_rate",
            "invalid_action_rate",
        ):
            if float(row[key]) != policy[key]:
                raise ValueError(f"CSV policy value differs for {row['policy']}/{key}")
        for group in ("all", "mixed_choice", "empty", "no_singleton", "no_forced"):
            value = policy[group]["top1_accuracy"]
            if row[f"{group}_accuracy"] != ("" if value is None else str(value)):
                raise ValueError(f"CSV action value differs for {row['policy']}/{group}")
    with (directory / "per_puzzle_results.csv").open(encoding="utf-8", newline="") as stream:
        puzzle_rows = list(csv.DictReader(stream))
    identities = {(row["policy"], row["fingerprint"]) for row in puzzle_rows}
    if len(puzzle_rows) != len(identities) or identities != {
        (name, key) for name in policies for key in replays
    }:
        raise ValueError("Per-puzzle CSV inventory differs")
    for row in puzzle_rows:
        key, policy = row["fingerprint"], row["policy"]
        trace = replays[key]
        solved = (
            float(trace["status"] == "SOLVED")
            if policy == "trained"
            else (intervals["paired_solve"][policy]["pairs"][key]["comparison"])
        )
        if int(row["board_size"]) != trace["size"] or float(row["solve_rate"]) != solved:
            raise ValueError("Per-puzzle CSV results differ from replay or paired outcome")


def generate_report(directory: Path, *, replace_existing: bool = False) -> Path:
    """Generate an offline dashboard without invoking the model or reading test shards."""

    def read(name: str) -> dict:
        return read_json(directory / f"{name}.json")

    results, summary, intervals = read("test_metrics"), read("summary"), read("bootstrap_intervals")
    replays, failures = read("rollout_traces"), read("failure_analysis")
    _verify(directory, results, replays, intervals, summary)
    if {key for key, trace in replays.items() if trace["first_error"]} != {
        entry["fingerprint"] for entry in failures["failures"]
    }:
        raise ValueError("Failure report and replay trace identities disagree")
    identity = read("checkpoint_identity")["trained"]
    payload = {
        "results": results,
        "summary": summary,
        "intervals": intervals,
        "replays": replays,
        "failures": {key: value for key, value in failures.items() if key != "failures"},
        "identity": identity,
    }
    embedded = json.dumps(payload, allow_nan=False).replace("<", "\\u003c")
    text = HTML.replace("__EVALUATION_DATA__", embedded)
    path = directory / "evaluation_report.html"
    if path.exists():
        if path.read_text(encoding="utf-8") == text:
            return path
        if not replace_existing:
            raise FileExistsError("Use --replace to regenerate an existing report")
    atomic_text(path, text)
    return path
