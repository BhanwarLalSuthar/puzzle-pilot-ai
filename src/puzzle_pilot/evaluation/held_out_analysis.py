"""Reduce saved held-out decisions to matched results, uncertainty, and replay diagnostics."""

import csv
import io
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from puzzle_pilot.data.storage import read_json, read_puzzles
from puzzle_pilot.training.run_files import atomic_text, write_json

from .baselines import Baseline
from .held_out import (
    PRIMARY,
    held_out_loader,
    neural_episode_stats,
    public_puzzles,
    score_states,
    summarize_policy,
)
from .replay import inspect_trace
from .uncertainty import PuzzleBootstrap, wilson


def _csv(path: Path, rows: list[dict]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def _state_distribution(offline: list[dict], autonomous: list[dict]) -> dict:
    def row(states: list[dict]) -> dict:
        return {
            "decisions": len(states),
            "forced_frequency": mean(s["forced"] for s in states) if states else None,
            "action_accuracy": mean(s["correct"] for s in states) if states else None,
        }

    result = {"overall": {"offline": row(offline), "rollout": row(autonomous)}, "by_size_depth": []}
    for size, depth in sorted({(s["size"], s["depth"]) for s in offline + autonomous}):
        result["by_size_depth"].append(
            {
                "size": size,
                "depth": depth,
                "offline": row([s for s in offline if (s["size"], s["depth"]) == (size, depth)]),
                "rollout": row([s for s in autonomous if (s["size"], s["depth"]) == (size, depth)]),
            }
        )
    return result


def analyze_failures(
    traces: dict,
    references: dict[str, list[int]],
    near_tie: float,
    offline: list[dict],
) -> tuple[dict, dict]:
    """Join references only after inference and annotate recorded traces for playback."""
    if references.keys() != traces.keys():
        raise ValueError("Replay references and recorded puzzles must align")
    failures = []
    replays = {}
    decisions = []
    for key, trace in traces.items():
        error, rows = inspect_trace(trace, references[key], near_tie)
        decisions.extend(rows)
        if error is not None:
            failures.append(
                {
                    "fingerprint": key,
                    "size": trace["size"],
                    "regions": trace["regions"],
                    **error,
                }
            )
        replays[key] = trace | {"reference": references[key], "first_error": error}

    first_move_errors = sum(error["depth"] == 0 for error in failures)
    first_move_correct_puzzles = len(traces) - first_move_errors
    solved = len(traces) - len(failures)
    depth_counts = Counter(error["depth"] for error in failures)
    flags = Counter(
        name for error in failures for name, enabled in error["flags"].items() if enabled
    )
    comparison = _state_distribution(offline, decisions)
    return {
        "failures": failures,
        "failure_depth_counts": dict(sorted(depth_counts.items())),
        "flag_counts": {
            name: flags[name]
            for name in ("singleton_ignored", "forced_ignored", "no_forced", "near_tie")
        },
        "near_tie_logit_gap_max": near_tie,
        "first_move_errors": first_move_errors,
        "first_move_error_rate": first_move_errors / len(traces),
        "correct_first_move_puzzles": first_move_correct_puzzles,
        "solve_rate_given_correct_first": solved / first_move_correct_puzzles
        if first_move_correct_puzzles
        else None,
        "state_comparison": comparison,
    }, replays


def statistical_results(
    primary_actions: dict,
    actions_by_policy: dict,
    episodes: dict,
    sizes: dict,
    *,
    seed: int,
    resamples: int,
    minimum_puzzles: int,
) -> dict:
    """Compute sample-weighted grouped action and paired per-puzzle solve intervals."""
    bootstrap = PuzzleBootstrap(sizes, seed=seed, resamples=resamples)
    grouped = {}
    for group in next(iter(primary_actions.values())):
        grouped[group] = {}
        for metric in ("top1_accuracy", "correct_mass"):
            values = {
                key: ((m[metric] or 0.0) * m["samples"], m["samples"])
                for key, scores in primary_actions.items()
                if (m := scores[group]) is not None
            }
            grouped[group][metric] = bootstrap.interval(values, minimum_puzzles=minimum_puzzles)
    primary_solve = {key: event["solve_rate"] for key, event in episodes[PRIMARY].items()}
    primary_action = {key: score["all"]["top1_accuracy"] for key, score in primary_actions.items()}
    solved = sum(primary_solve.values())
    return {
        "seed": seed,
        "resamples": resamples,
        "minimum_group_puzzles": minimum_puzzles,
        "wilson_solve_ci95": wilson(int(solved), len(sizes)),
        "solve": bootstrap.interval({key: (rate, 1) for key, rate in primary_solve.items()}),
        "solve_by_size": {
            size: bootstrap.interval(
                {
                    key: (rate, 1) if sizes[key] == size else (0.0, 0)
                    for key, rate in primary_solve.items()
                }
            )
            for size in sorted(set(sizes.values()))
        },
        "groups": grouped,
        "paired_solve": {
            name: bootstrap.paired(
                primary_solve, {key: e["solve_rate"] for key, e in results.items()}
            )
            for name, results in episodes.items()
            if name != PRIMARY
        },
        "paired_action": {
            name: bootstrap.paired(
                primary_action,
                {key: state["all"]["top1_accuracy"] for key, state in scores.items()},
            )
            for name, scores in actions_by_policy.items()
            if name != PRIMARY
        },
    }


def analyze_saved(directory: Path, protocol: dict, observations: dict, baselines: dict) -> dict:
    """Create evaluation artifacts using saved logits/rollouts and the fixed offline labels."""
    root = Path(protocol["dataset"])
    puzzles = public_puzzles(root, "test")
    sizes = {p.fingerprint: p.size for p in puzzles.values()}
    actions, offline, neural = score_states(
        observations["states"], held_out_loader(root, "test"), puzzles
    )
    traces = observations["rollouts"]
    references = {
        row["fingerprint"]: row["audit"]["solution_action_ids"]
        for row in read_puzzles(root / "puzzles.jsonl")
        if row["split"] == "test"
    }
    for puzzle in puzzles.values():
        trace = traces[PRIMARY][puzzle.fingerprint]
        if trace["regions"] != puzzle.regions or trace["size"] != puzzle.size:
            raise ValueError("Replay geometry does not match the pinned test puzzle")
    failure, replays = analyze_failures(
        traces[PRIMARY], references, protocol["near_tie_logit_gap"], offline
    )
    episodes = baselines | {
        name: {key: neural_episode_stats(trace) for key, trace in results.items()}
        for name, results in traces.items()
    }
    policies = {
        name: summarize_policy(episodes[name], actions[name])
        for name in (PRIMARY, *(p.value for p in Baseline), "initial")
    }
    by_size = {
        str(size): {
            name: summarize_policy(
                {key: e for key, e in episodes[name].items() if sizes[key] == size},
                {key: a for key, a in actions[name].items() if sizes[key] == size},
            )
            for name in policies
        }
        for size in sorted(set(sizes.values()))
    }
    intervals = statistical_results(
        actions[PRIMARY],
        actions,
        episodes,
        sizes,
        seed=protocol["seed"],
        resamples=protocol["bootstrap_resamples"],
        minimum_puzzles=protocol["min_group_puzzles"],
    )
    timing = [
        step["forward_ms"]
        for trace in replays.values()
        for step in trace["steps"]
        if "forward_ms" in step
    ]
    mean_episode = mean(trace["seconds"] for trace in replays.values())
    test = {
        "states": neural[PRIMARY],
        "initial_states": neural["initial"],
        "policies": policies,
        "by_size": by_size,
        "solved": sum(t["status"] == "SOLVED" for t in replays.values()),
        "failed": len(failure["failures"]),
        "timing": {
            "forward_calls": len(timing),
            "median_forward_ms": median(timing),
            "p95_forward_ms": float(np.percentile(timing, 95)),
            "mean_episode_ms": mean_episode * 1000,
        },
    }
    _csv(
        directory / "baseline_comparison.csv",
        [
            {
                "policy": name,
                **{k: v for k, v in values.items() if not isinstance(v, dict)},
                **{
                    f"{group}_accuracy": values[group]["top1_accuracy"]
                    for group in ("all", "mixed_choice", "empty", "no_singleton", "no_forced")
                },
            }
            for name, values in policies.items()
        ],
    )
    _csv(
        directory / "per_puzzle_results.csv",
        [
            {
                "fingerprint": key,
                "board_size": sizes[key],
                "policy": name,
                **episodes[name][key],
                "action_samples": actions[name][key]["all"]["samples"],
                "action_accuracy": actions[name][key]["all"]["top1_accuracy"],
            }
            for key in sorted(sizes)
            for name in policies
        ],
    )
    write_json(directory / "test_metrics.json", test)
    write_json(directory / "failure_analysis.json", failure)
    write_json(directory / "rollout_traces.json", replays)
    write_json(directory / "bootstrap_intervals.json", intervals)
    validation = read_json(directory / "validation_verification.json")
    return {
        "test": test["states"]["all"],
        "solved": test["solved"],
        "failed": test["failed"],
        "solve_rate": policies[PRIMARY]["solve_rate"],
        "timing": test["timing"],
        "validation": {"states": validation["states"]["all"], "rollout": validation["rollout"]},
        "primary_comparison": {
            key: value
            for key, value in intervals["paired_solve"]["forced"].items()
            if key != "pairs"
        },
    }
