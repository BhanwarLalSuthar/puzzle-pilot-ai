"""Analyze committed Phase 6D predictions and trials without running a model."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.phase6_quality import challenge_flags
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.training.fine_tuning_source import identity_digest
from puzzle_pilot.training.fine_tuning_validation import PUZZLE_GROUPS
from puzzle_pilot.training.run_files import run_lock, write_json

from .held_out import (
    held_out_loader,
    neural_episode_stats,
    public_puzzles,
    score_states,
    summarize_policy,
)
from .replay import inspect_trace
from .supervised_final import BASELINES, DATASET, NEURAL, original_snapshot, puzzle_metadata
from .uncertainty import PuzzleBootstrap, wilson


def _percentiles(values: list[float]) -> dict:
    return {
        key: float(np.percentile(values, quantile)) if values else None
        for key, quantile in (("median", 50), ("p95", 95))
    }


def aggregate_trials(trials: list, expected: int) -> dict:
    """Reduce repeat trials to one outcome probability vector for a single puzzle."""
    if len(trials) != expected or not trials:
        raise ValueError("Unexpected baseline trial count")
    return {
        "episodes": len(trials),
        "solve_rate": mean(status == "SOLVED" for status, _, _, _ in trials),
        "dead_end_rate": mean(status == "DEAD_END" for status, _, _, _ in trials),
        "invalid_action_rate": mean(invalid for _, _, invalid, _ in trials),
        "mean_moves": mean(moves for _, moves, _, _ in trials),
        "episode_seconds": mean(seconds for _, _, _, seconds in trials),
    }


def solve_intervals(episodes: dict, actions: dict, sizes: dict, design: dict) -> dict:
    """Use shared puzzle draws for action ratios, macro rates and paired differences."""
    bootstrap = PuzzleBootstrap(sizes, seed=design["seed"], resamples=design["resamples"])
    counts = Counter(sizes.values())
    scales = {key: len(sizes) / (len(counts) * counts[size]) for key, size in sizes.items()}
    rates = {
        name: {key: row["solve_rate"] for key, row in rows.items()}
        for name, rows in episodes.items()
    }
    primary = design["primary_policy"]
    solved = sum(rates[primary].values())
    groups = {}
    for group in next(iter(actions[primary].values())):
        groups[group] = {}
        for metric in ("top1_accuracy", "correct_mass"):
            groups[group][metric] = bootstrap.interval(
                {
                    key: (
                        (row[group][metric] or 0.0) * row[group]["samples"],
                        row[group]["samples"],
                    )
                    for key, row in actions[primary].items()
                }
            )
    return {
        "wilson_ci95": wilson(int(solved), len(sizes)),
        "policy_solve": {
            name: {
                "dataset_weighted": bootstrap.interval(
                    {key: (rate, 1) for key, rate in rows.items()}
                ),
                "macro": bootstrap.interval(
                    {key: (rate * scales[key], 1) for key, rate in rows.items()}
                ),
            }
            for name, rows in rates.items()
        },
        "paired_solve": {
            name: bootstrap.paired(rates[primary], rates[name])
            for name in (design["primary_comparison"], *design["secondary_comparisons"])
        },
        "v2d_solve_by_size": {
            str(size): bootstrap.interval(
                {
                    key: (rate, 1) if sizes[key] == size else (0.0, 0)
                    for key, rate in rates[primary].items()
                }
            )
            for size in sorted(counts)
        },
        "v2d_action": groups,
    }


def confidence_rows(logits: np.ndarray, legal: np.ndarray, target: np.ndarray) -> dict:
    """Per-state soft-target Brier, reference confidence and best correct rank."""
    masked = np.where(legal, logits.astype(np.float64), -np.inf)
    correct = target > 0
    if not (legal.any(axis=1) & correct.any(axis=1)).all() or (correct & ~legal).any():
        raise ValueError("Calibration needs at least one legal correct action per row")
    ranked = np.argsort(-masked, stable=True)
    shifted = masked - masked.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    chosen = ranked[:, 0]
    rows = np.arange(len(chosen))
    return {
        "confidence": probabilities[rows, chosen],
        "hit": correct[rows, chosen],
        "mass": (probabilities * correct).sum(axis=1),
        "brier": ((probabilities - target) ** 2).sum(axis=1),
        "best_rank": np.take_along_axis(correct, ranked, axis=1).argmax(axis=1) + 1,
        "reference": target.max(axis=1),
    }


def reliability(confidence: np.ndarray, hit: np.ndarray, mass: np.ndarray, bins: int) -> list[dict]:
    """Summarize action selection frequency and correctness in fixed bins."""
    indices = np.minimum((confidence * bins).astype(np.intp), bins - 1)
    return [
        {
            "lower": i / bins,
            "upper": (i + 1) / bins,
            "states": int(mask.sum()),
            "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
            "accuracy": float(hit[mask].mean()) if mask.any() else None,
            "mean_correct_mass": float(mass[mask].mean()) if mask.any() else None,
        }
        for i in range(bins)
        for mask in [indices == i]
    ]


def calibration(predictions: dict, loader, bins: int) -> dict:
    """Compute confidence diagnostics on solution-consistent labeled states."""
    data = defaultdict(list)
    for batch in loader:
        logits = np.asarray([predictions[key] for key in batch["state_id"]])
        values = confidence_rows(
            logits, batch["legal_action_mask"].numpy(), batch["target_distribution"].numpy()
        )
        for name, value in values.items():
            data[name].append(value)
    values = {name: np.concatenate(chunks) for name, chunks in data.items()}
    return {
        "states": len(values["hit"]),
        "soft_target_brier": float(values["brier"].mean()),
        "mean_selected_probability": float(values["confidence"].mean()),
        "empirical_accuracy": float(values["hit"].mean()),
        "mean_correct_mass": float(values["mass"].mean()),
        "best_correct_rank_counts": dict(sorted(Counter(map(int, values["best_rank"])).items())),
        "policy_reliability": reliability(
            values["confidence"], values["hit"], values["mass"], bins
        ),
        "target_reference_reliability": reliability(
            values["reference"], np.ones_like(values["hit"]), np.ones_like(values["mass"]), bins
        ),
    }


def inspect_final_traces(
    traces: dict, metadata: Mapping[str, dict], design: dict
) -> tuple[dict, dict]:
    """Review hidden references retrospectively and preserve annotated replay decisions."""
    if traces.keys() != metadata.keys():
        raise ValueError("Traces and puzzle metadata differ")
    failures = []
    replays = {}
    concentration = defaultdict(list)
    for key, trace in traces.items():
        puzzle = metadata[key]
        solution = puzzle["audit"]["solution_action_ids"]
        error, _ = inspect_trace(trace, solution, design["near_tie_logit_gap"])
        replays[key] = trace | {"first_error": error, "reference": solution}
        steps = trace["steps"][:-1]
        if error:
            failures.append(
                {
                    "puzzle_id": puzzle["puzzle_index"],
                    "fingerprint": key,
                    "size": puzzle["board_size"],
                    "generation_mode": puzzle["generation_config"]["strategy"],
                    "singleton_count": puzzle["singleton_regions"],
                    "search_nodes": puzzle["solver_statistics"]["nodes_visited"],
                    "high_search_cost": (
                        puzzle["solver_statistics"]["nodes_visited"]
                        >= design["high_search_cost_nodes"]
                    ),
                    **error,
                }
            )
            steps = steps[: error["step"]]
        concentrations = [step["probabilities"][step["selected"]] for step in steps]
        for size in ("all", str(puzzle["board_size"])):
            concentration[size, trace["status"]].append(
                (concentrations[0], concentrations[-1], mean(concentrations))
            )
    count = len(failures)
    ranks = Counter(row["best_correct_rank"] for row in failures)
    by_size = Counter(row["size"] for row in failures)
    groups = Counter(p["board_size"] for p in metadata.values())
    ignored_forced = sum(row["flags"]["forced_ignored"] for row in failures)
    ignored_singleton = sum(row["flags"]["singleton_ignored"] for row in failures)
    return {
        "failed_puzzles": count,
        "failures": failures,
        "depth_counts": dict(sorted(Counter(row["depth"] for row in failures).items())),
        "rank_counts": dict(sorted(ranks.items())),
        "rank_second_rate": ranks[2] / count if count else None,
        "rank_top3_rate": (ranks[2] + ranks[3]) / count if count else None,
        "ignored_forced": ignored_forced,
        "ignored_forced_rate": ignored_forced / count if count else None,
        "ignored_singleton": ignored_singleton,
        "ignored_singleton_rate": ignored_singleton / count if count else None,
        "by_size": {
            str(size): {"puzzles": n, "failures": by_size[size], "rate": by_size[size] / n}
            for size, n in sorted(groups.items())
        },
        "concentration_by_outcome": [
            {
                "size": size,
                "status": status,
                "puzzles": len(rows),
                "empty_confidence": mean(row[0] for row in rows),
                "latest_consistent_confidence": mean(row[1] for row in rows),
                "mean_consistent_confidence": mean(row[2] for row in rows),
            }
            for (size, status), rows in concentration.items()
        ],
    }, replays


def puzzle_groups(metadata: dict, threshold: int) -> dict:
    """Apply unchanged Phase 6C layout filters on the authorized split."""
    result = {name: set() for name in PUZZLE_GROUPS}
    for key, p in metadata.items():
        flags = challenge_flags(
            size=p["board_size"],
            depth=0,
            singleton_count=p["singleton_regions"],
            singleton_available=False,
            forced_available=False,
            legal_count=0,
            correct_count=0,
            nodes=p["solver_statistics"]["nodes_visited"],
            threshold=threshold,
        )
        for name, group in result.items():
            if flags[name]:
                group.add(key)
    return result


def generalization(
    validation: dict, test_states: dict, test_rollout: dict, by_size: dict, challenges: dict
) -> dict:
    """Compute test minus validation using the Phase 6C grouping definitions."""

    def compare(before: dict, after: dict, metrics: tuple[str, ...]) -> dict:
        return {
            "validation": before,
            "test": after,
            "test_minus_validation": {
                key: after[key] - before[key]
                if before[key] is not None and after[key] is not None
                else None
                for key in metrics
            },
        }

    metrics = ("top1_accuracy", "correct_mass", "kl_divergence")
    return {
        "states": {
            name: compare(before, test_states[name], metrics)
            for name, before in validation["states"].items()
        },
        "rollout": compare(validation["rollout"], test_rollout, ("solve_rate",)),
        "rollout_by_size": {
            size: compare(before, by_size[size], ("solve_rate",))
            for size, before in validation["rollout_by_size"].items()
        },
        "rollout_challenges": {
            name: compare(before, challenges[name], ("solve_rate",))
            for name, before in validation["rollout_challenges"].items()
        },
    }


def _group_rollouts(episodes: dict, keys: set) -> dict:
    solved = sum(episodes[key]["solve_rate"] for key in keys)
    return {
        "puzzles": len(keys),
        "solved": solved,
        "solve_rate": solved / len(keys) if keys else None,
    }


def _read_capture(directory: Path, name: str, digest: str) -> dict:
    result = read_json(directory / name)
    if result["protocol_sha256"] != digest:
        raise ValueError(f"Mismatched raw capture {name}")
    return result["records"]


def analyze_final(directory: Path) -> dict:
    """Reduce committed captures and produce the report's data sources."""
    with run_lock(directory):
        return _analyze_final(directory)


def _analyze_final(directory: Path) -> dict:
    protocol = read_json(directory / "evaluation_protocol.json")
    torch.set_num_threads(protocol["environment"]["threads"])
    design = protocol["design"]
    digest = identity_digest(protocol)
    integrity = read_json(directory / "capture_verified.json")
    if integrity["protocol_sha256"] != digest or original_snapshot() != protocol["original_files"]:
        raise ValueError("Frozen protocol or original artifact integrity differs")
    validation = read_json(directory / "validation_verified.json")["models"]
    predictions = {
        name: _read_capture(directory, f"test_states_{name}.json", digest) for name in NEURAL
    }
    traces = {
        name: _read_capture(directory, f"test_rollouts_{name}.json", digest) for name in NEURAL
    }
    puzzles = public_puzzles(DATASET, design["split"])
    loader = held_out_loader(DATASET, design["split"])
    metadata = puzzle_metadata(design["split"])
    by_id = {r["fingerprint"]: r for r in metadata.values()}
    sizes = {p.fingerprint: p.size for p in puzzles.values()}
    threshold = design["high_search_cost_nodes"]
    actions, _, scores = score_states(
        predictions,
        loader,
        puzzles,
        baseline_policies=BASELINES,
        challenge_metadata=metadata,
        search_threshold=threshold,
    )
    episodes = {
        name: {key: neural_episode_stats(trace) for key, trace in rollouts.items()}
        for name, rollouts in traces.items()
    }
    for policy in BASELINES:
        trials = _read_capture(directory, f"test_trials_{policy}.json", digest)
        episodes[str(policy)] = {
            key: aggregate_trials(rows, design["randomized_trials_per_puzzle"])
            for key, rows in trials.items()
        }
    summaries = {name: summarize_policy(rows, actions[name]) for name, rows in episodes.items()}
    intervals = solve_intervals(episodes, actions, sizes, design)
    board_sizes = sorted(set(sizes.values()))
    by_size = {
        name: {
            str(size): _group_rollouts(rows, {key for key, n in sizes.items() if n == size})
            for size in board_sizes
        }
        for name, rows in episodes.items()
    }
    timing = {
        name: {
            "batch_one_forward_ms": _percentiles(
                [step["forward_ms"] for trace in rows.values() for step in trace["steps"][:-1]]
            ),
            "episode_ms": _percentiles([trace["seconds"] * 1000 for trace in rows.values()]),
        }
        for name, rows in traces.items()
    }
    for name, summary in summaries.items():
        summary["macro_solve_rate"] = mean(row["solve_rate"] for row in by_size[name].values())
        summary["solved"] = sum(
            row["solve_rate"] * row["episodes"] for row in episodes[name].values()
        )
        if name in timing:
            summary["timing"] = timing[name]
        else:
            summary["mean_episode_ms"] = 1000 * mean(
                row["episode_seconds"] for row in episodes[name].values()
            )
    replay_data = {}
    failure_data = {}
    for name, rollouts in traces.items():
        failure_data[name], replay_data[name] = inspect_final_traces(rollouts, by_id, design)
    primary = design["primary_policy"]
    challenges = {
        name: _group_rollouts(episodes[primary], group)
        for name, group in puzzle_groups(by_id, threshold).items()
    }
    comparison = generalization(
        validation[primary], scores[primary], summaries[primary], by_size[primary], challenges
    )
    result = {
        "protocol_sha256": digest,
        "capture_sha256": {p.name: sha256_file(p) for p in sorted(directory.glob("test_*.json"))},
        "policies": summaries,
        "state_metrics": scores,
        "by_size": by_size,
        "puzzle_challenges": challenges,
        "generalization": comparison,
        "statistics": intervals,
        "calibration": calibration(predictions[primary], loader, design["confidence_bins"]),
        "failures": failure_data[primary],
        "first_error_depth_counts": {
            name: value["depth_counts"] for name, value in failure_data.items()
        },
        "original_files_verified": integrity["original_files_verified"],
    }
    write_json(directory / "analysis.json", result)
    write_json(
        directory / "replays.json",
        {
            key: {
                "puzzle_id": by_id[key]["puzzle_index"],
                "size": sizes[key],
                "paths": {name: replay_data[name][key] for name in ("v1", "v2d")},
            }
            for key in sizes
        },
    )
    return result
