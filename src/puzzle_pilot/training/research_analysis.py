"""Analyze fixed-budget research checkpoints with seed-aligned paired puzzle outcomes."""

import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median, stdev

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.evaluation.held_out_run import _check_metrics, model_fingerprint
from puzzle_pilot.evaluation.uncertainty import PuzzleBootstrap

from .checkpoint import load_checkpoint
from .config import SupervisedConfig
from .experiment import configure
from .fine_tuning_config import DATASET, DATASET_SHA, LEGACY, LEGACY_SHA
from .fine_tuning_source import identity_digest, pretrained
from .fine_tuning_validation import FineValidation
from .research import canonical, initial_model, research_snapshot
from .research_config import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COMPARISONS,
    CONDITIONS,
    REFERENCE_SEED,
    SEEDS,
    SOLVE_THRESHOLDS,
    ResearchArm,
)
from .run_files import run_lock, write_json

COMMON = (
    "top1_accuracy",
    "top3_accuracy",
    "correct_mass",
    "cross_entropy",
    "kl_divergence",
    "target_entropy",
    "set_nll",
    "prediction_entropy",
)
STATE_GROUPS = (
    "mixed_choice",
    "no_forced_move",
    "no_singleton_move",
    "intermediate_depth",
    "zero_singleton_board",
    "at_most_one_singleton_board",
    "size_7_or_8",
    "high_search_cost",
    "multiple_correct",
)
PUZZLE_GROUPS = (
    "zero_singleton_board",
    "at_most_one_singleton_board",
    "size_7_or_8",
    "high_search_cost",
)


def paired_seed_interval(
    left: dict[int, dict],
    right: dict[int, dict],
    *,
    seed: int,
    resamples: int,
    large_only: bool = False,
) -> dict:
    """Keep all matched seed predictions together when resampling a puzzle."""
    if left.keys() != right.keys() or not left:
        raise ValueError("Paired outcomes need identical training seeds")
    seeds = sorted(left)
    sizes = {key: row["size"] for key, row in left[seeds[0]].items()}
    for runs in (left, right):
        for paths in runs.values():
            if {key: row["size"] for key, row in paths.items()} != sizes:
                raise ValueError("Paired runs need identical puzzle fingerprints and sizes")
    if large_only:
        sizes = {key: size for key, size in sizes.items() if size >= 7}
    per_seed, puzzle_rows = {}, {}
    for key in sizes:
        left_solved = [int(left[s][key]["status"] == "SOLVED") for s in seeds]
        right_solved = [int(right[s][key]["status"] == "SOLVED") for s in seeds]
        puzzle_rows[key] = {
            "left": left_solved,
            "right": right_solved,
            "delta": [a - b for a, b in zip(left_solved, right_solved, strict=True)],
        }
    for i, s in enumerate(seeds):
        deltas = [v["delta"][i] for v in puzzle_rows.values()]
        per_seed[str(s)] = {
            "difference": mean(deltas),
            "wins": deltas.count(1),
            "losses": deltas.count(-1),
            "ties": deltas.count(0),
        }
    puzzle_delta = {key: (mean(row["delta"]), 1) for key, row in puzzle_rows.items()}
    interval = PuzzleBootstrap(sizes, seed=seed, resamples=resamples).interval(puzzle_delta)
    seed_deltas = [row["difference"] for row in per_seed.values()]
    return interval | {
        "seeds": seeds,
        "per_seed": per_seed,
        "sample_sd_across_seed_differences": (stdev(seed_deltas) if len(seed_deltas) > 1 else None),
        "paired_puzzle_count": len(sizes),
        "puzzle_outcomes": puzzle_rows,
    }


def choose_candidate(results: dict[str, dict[str, dict]], representative: int) -> tuple[str, dict]:
    """Maximize mean final solve count, tie-break by KL, then take a predeclared seed."""
    expected = set(map(str, SEEDS))
    if not results or any(set(runs) != expected for runs in results.values()):
        raise ValueError("Candidate selection requires all three declared seeds per condition")

    def key(condition: str):
        entries = results[condition].values()
        return (
            -sum(run["final"]["rollout"]["solved"] for run in entries),
            mean(run["final"]["states"]["all"]["kl_divergence"] for run in entries),
            condition,
        )

    name = min(results, key=key)
    return name, results[name][str(representative)]


def ranking_summary(paths: dict) -> dict:
    """Describe the remaining correct actions at observed first-error states."""
    ranks = [
        trace["first_error_ranking"] for trace in paths.values() if "first_error_ranking" in trace
    ]
    return {
        "first_errors": len(ranks),
        "best_correct_rank_counts": dict(
            sorted(
                Counter(str(r["best_correct_rank"]) for r in ranks).items(),
                key=lambda item: int(item[0]),
            )
        ),
        "best_correct_in_top3": mean(r["best_correct_rank"] <= 3 for r in ranks) if ranks else None,
        "median_correct_logit_gap": median(r["best_correct_logit_gap"] for r in ranks)
        if ranks
        else None,
    }


def _check_result(actual: dict, expected: dict) -> None:
    _check_metrics(
        actual, {key: val for key, val in expected.items() if not key.endswith("_seconds")}
    )


def _load_model(run: Path, arm: ResearchArm, protocol: dict, source, device: str):
    reused = protocol["prior_reuse"].get(arm.name, {})
    prior = reused.get("reused", False)
    directory = Path(reused["directory"]) if prior else run / arm.name
    summary = read_json(directory / "summary.json")
    if not summary["completed"] or summary["step"] != arm.updates:
        raise ValueError(f"The fixed update budget is incomplete for {arm.name}")
    checkpoint = directory / "checkpoints" / "last.pt"
    digest = sha256_file(checkpoint)
    if prior and digest != reused["checkpoints"]["last"]["sha256"]:
        raise ValueError(f"Reused checkpoint bytes differ for {arm.name}")
    expected_protocol = reused["prior_protocol_sha256"] if prior else identity_digest(protocol)
    config = initial_model(arm, source).config
    saved = load_checkpoint(
        checkpoint,
        dataset_fingerprint=DATASET_SHA,
        expected_model_config=config,
        map_location=device,
    )
    fingerprint = model_fingerprint(saved.model)
    initial = load_checkpoint(
        directory / "checkpoints" / "initial.pt",
        dataset_fingerprint=DATASET_SHA,
        expected_model_config=config,
    )
    if (
        initial.global_step != 0
        or initial.optimizer.state
        or model_fingerprint(initial.model) != protocol["initial_tensors"][arm.name]
    ):
        raise ValueError(f"Step-zero weights or optimizer differ from the protocol for {arm.name}")
    parameters = [param for group in saved.optimizer.param_groups for param in group["params"]]
    optimizer_state = saved.optimizer.state
    if any(
        param not in optimizer_state or int(optimizer_state[param]["step"].item()) != arm.updates
        for param in parameters
    ):
        raise ValueError(f"Incomplete parameter update counters for {arm.name}")
    if (
        saved.global_step != arm.updates
        or saved.config != arm.training
        or saved.purpose != f"{arm.name}/last"
        or fingerprint != summary["tensor_sha256"]
        or saved.experiment_state["protocol_sha256"] != expected_protocol
        or saved.experiment_state["plan_sha256"] != protocol["plan_sha256"][arm.name]
        or saved.experiment_state["source_tensor_sha256"] != protocol["initial_tensors"][arm.name]
        or summary["exposure"]["presentations"] != arm.updates * arm.training.batch_size
    ):
        raise ValueError(f"Final checkpoint/protocol mismatch for {arm.name}")
    history = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if [r["step"] for r in history] != [0, *arm.milestones]:
        raise ValueError(f"Validation milestones differ for {arm.name}")
    evidence = read_json(directory / "validation" / f"step_{arm.updates:05d}.json")
    return (
        saved.model,
        summary,
        history,
        evidence,
        {
            "run": arm.name,
            "step": arm.updates,
            "path": checkpoint.as_posix(),
            "checkpoint_sha256": digest,
            "tensor_sha256": fingerprint,
            "reused": prior,
        },
    )


def _relabel_history(history: list[dict], initial: dict, final: dict) -> list[dict]:
    """Add remeasured endpoints while retaining the original intermediate evidence."""
    history[0]["validation"].update(initial)
    history[-1]["validation"].update(final)
    for row in history[1:]:
        training = row["training"]
        if "objective" not in training:
            training["objective"] = "cross_entropy"
            training["optimized_loss"] = training["metrics"]["cross_entropy"]
    return history


def _final_evidence(run, arm, protocol, source, evaluator, legacy, baseline, device):
    model, summary, history, previous_paths, checkpoint = _load_model(
        run, arm, protocol, source, device
    )
    final, paths = evaluator.evaluate(model, device, rank_errors=True)
    _check_result(final, history[-1]["validation"])
    _check_metrics(paths, previous_paths)
    legacy_metrics, _ = legacy.evaluate(model, device)
    initial = (
        baseline["metrics"] if arm.initialization == "pretrained" else history[0]["validation"]
    )
    return {
        "checkpoint": checkpoint,
        "final": final,
        "legacy": legacy_metrics,
        "history": _relabel_history(history, initial, final),
        "ranking": ranking_summary(paths),
        "exposure": summary["exposure"],
        "train_seconds": summary["seconds"],
        "validation_seconds": summary["validation_seconds"],
        "peak_allocated_mib": summary["peak_allocated_mib"],
        "peak_reserved_mib": summary["peak_reserved_mib"],
        "threshold_updates": {
            str(threshold): next(
                (
                    r["step"]
                    for r in history
                    if r["validation"]["rollout"]["solve_rate"] >= threshold
                ),
                None,
            )
            for threshold in SOLVE_THRESHOLDS
        },
    }, paths


def aggregate_condition(runs: dict[str, dict]) -> dict:
    """Summarize seed variability independently of puzzle-bootstrap uncertainty."""
    rate = [r["final"]["rollout"]["solve_rate"] for r in runs.values()]
    entries = list(runs.values())
    stages = [r["step"] for r in entries[0]["history"]]
    return {
        "mean_solve_rate": mean(rate),
        "sample_sd_solve_rate": stdev(rate),
        "min_solve_rate": min(rate),
        "max_solve_rate": max(rate),
        "validation": {
            key: mean(r["final"]["states"]["all"][key] for r in entries) for key in COMMON
        },
        "by_size": {
            size: {
                "solve_rate": mean(
                    r["final"]["rollout_by_size"][size]["solve_rate"] for r in entries
                ),
                "top1_accuracy": mean(
                    r["final"]["states"][f"size_{size}"]["top1_accuracy"] for r in entries
                ),
            }
            for size in entries[0]["final"]["rollout_by_size"]
        },
        "state_challenges": {
            group: {
                key: mean(r["final"]["states"][group][key] for r in entries)
                for key in ("top1_accuracy", "correct_mass", "set_nll", "correct_conditional_peak")
            }
            | {"samples": entries[0]["final"]["states"][group]["samples"]}
            for group in STATE_GROUPS
        },
        "puzzle_challenges": {
            group: {
                "solve_rate": mean(
                    r["final"]["rollout_challenges"][group]["solve_rate"] for r in entries
                ),
                "puzzles": entries[0]["final"]["rollout_challenges"][group]["puzzles"],
            }
            for group in PUZZLE_GROUPS
        },
        "legacy": {
            "solve_rate": mean(r["legacy"]["rollout"]["solve_rate"] for r in entries),
            "top1_accuracy": mean(r["legacy"]["states"]["all"]["top1_accuracy"] for r in entries),
            "by_size": {
                size: {
                    "solve_rate": mean(
                        r["legacy"]["rollout_by_size"][size]["solve_rate"] for r in entries
                    ),
                    "top1_accuracy": mean(
                        r["legacy"]["states"][f"size_{size}"]["top1_accuracy"] for r in entries
                    ),
                }
                for size in entries[0]["legacy"]["rollout_by_size"]
            },
        },
        "curve": [
            {
                "step": step,
                "solve_rate": mean(
                    r["history"][i]["validation"]["rollout"]["solve_rate"] for r in entries
                ),
                **{
                    key: mean(r["history"][i]["validation"]["states"]["all"][key] for r in entries)
                    for key in COMMON
                    if all(key in r["history"][i]["validation"]["states"]["all"] for r in entries)
                },
            }
            for i, step in enumerate(stages)
        ],
        "training_seconds": sum(r["train_seconds"] for r in entries),
        "peak_allocated_mib": max(r["peak_allocated_mib"] for r in entries),
        "peak_reserved_mib": max(r["peak_reserved_mib"] for r in entries),
    }


def analyze_matrix(directory: Path, *, device: str = "cuda") -> dict:
    """Reload all final models, compute common metrics, and record the selected candidate."""
    configure(42, device)
    with run_lock(directory):
        return _analyze_matrix(directory, device)


def _analyze_matrix(directory: Path, device: str) -> dict:
    protocol = read_json(directory / "protocol.json")
    before = read_json(directory / "original_artifacts.json")
    if (
        research_snapshot() != before
        or identity_digest(before) != protocol["input_inventory_sha256"]
    ):
        raise ValueError("An original artifact differs from the frozen protocol")
    source, source_identity = pretrained()
    if source_identity != protocol["pretrained"]:
        raise ValueError("Frozen source identity differs")
    baseline = read_json(directory / "baseline.json")
    if baseline["protocol_sha256"] != identity_digest(protocol):
        raise ValueError("Frozen baseline protocol mismatch")
    evaluator = FineValidation(DATASET, DATASET_SHA, research=True)
    legacy = FineValidation(LEGACY, LEGACY_SHA, challenge=False, research=True)
    legacy_v1, _ = legacy.evaluate(source.to(device), device)
    source.cpu()
    results: dict[str, dict] = {condition: {} for condition in CONDITIONS}
    paths: dict[str, dict] = {condition: {} for condition in CONDITIONS}
    for name, raw in protocol["matrix"].items():
        config = (
            ResearchArm.load(directory / name / "config.json")
            if (directory / name / "config.json").exists()
            else ResearchArm(**(raw | {"training": SupervisedConfig(**raw["training"])}))
        )
        if config.name != name or canonical(asdict(config)) != raw:
            raise ValueError(f"Run config differs from the frozen matrix for {name}")
        measured, outcomes = _final_evidence(
            directory, config, protocol, source, evaluator, legacy, baseline, device
        )
        results[config.arm][str(config.training.seed)] = measured
        paths[config.arm][config.training.seed] = outcomes
        print(f"Reload verified {name}: {measured['final']['rollout']['solved']}/500.", flush=True)
    summaries = {arm: aggregate_condition(runs) for arm, runs in results.items()}
    comparisons = {}
    for left, right in COMPARISONS:
        comparisons[f"{left}_minus_{right}"] = {
            "solve": paired_seed_interval(
                paths[left], paths[right], seed=BOOTSTRAP_SEED, resamples=BOOTSTRAP_RESAMPLES
            ),
            "large_solve": paired_seed_interval(
                paths[left],
                paths[right],
                seed=BOOTSTRAP_SEED,
                resamples=BOOTSTRAP_RESAMPLES,
                large_only=True,
            ),
            "common_metric_differences": {
                key: summaries[left]["validation"][key] - summaries[right]["validation"][key]
                for key in COMMON
            },
        }
    chosen, evidence = choose_candidate(results, REFERENCE_SEED)
    candidate = {
        "condition": chosen,
        "representative_seed": REFERENCE_SEED,
        "selection": protocol["selection"],
        "checkpoint": evidence["checkpoint"],
        "mean_validation_solve_rate": summaries[chosen]["mean_solve_rate"],
        "mean_validation_kl": summaries[chosen]["validation"]["kl_divergence"],
        "dataset_fingerprint": DATASET_SHA,
        "protocol_sha256": identity_digest(protocol),
    }
    if (
        model_fingerprint(source) != source_identity["tensor_sha256"]
        or research_snapshot() != before
    ):
        raise ValueError("Original model or artifacts changed during analysis")
    write_json(directory / "validation_outcomes.json", paths)
    write_json(directory / "candidate.json", candidate)
    result = {
        "protocol_sha256": identity_digest(protocol),
        "runs": results,
        "conditions": summaries,
        "baseline": baseline["metrics"],
        "baseline_legacy": legacy_v1,
        "baseline_ranking": ranking_summary(baseline["puzzles"]),
        "paired_comparisons": comparisons,
        "candidate": candidate,
        "original_files_verified": len(before),
        "new_training_runs": sum(
            not r["checkpoint"]["reused"] for runs in results.values() for r in runs.values()
        ),
        "new_training_seconds": sum(
            r["train_seconds"]
            for runs in results.values()
            for r in runs.values()
            if not r["checkpoint"]["reused"]
        ),
    }
    write_json(directory / "research_comparison.json", result)
    return result
