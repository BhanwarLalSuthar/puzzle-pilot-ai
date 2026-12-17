"""Independent checkpoint reloads, paired validation comparisons, and layer changes."""

import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

from torch import nn

from puzzle_pilot.data.storage import read_json, read_puzzles
from puzzle_pilot.evaluation.held_out_run import _check_metrics, model_fingerprint
from puzzle_pilot.evaluation.uncertainty import PuzzleBootstrap
from puzzle_pilot.models import PolicyConfig

from .checkpoint import load_checkpoint
from .config import SupervisedConfig
from .experiment import configure
from .fine_tuning_config import DATASET, DATASET_SHA, LEGACY, LEGACY_SHA
from .fine_tuning_source import identity_digest, pretrained, snapshot_sources
from .fine_tuning_validation import FineValidation
from .run_files import write_json

ROLES = ("initial", "last", "best_solve", "best_kl")
LAYERS = {
    "stem": "Input stem",
    **{f"trunk.{i}": f"Residual block {i + 1}" for i in range(4)},
    "head": "Policy head",
}


def layer_changes(initial: nn.Module, final: nn.Module) -> dict:
    """Use float64 squared norms and group each trainable parameter exactly once."""
    before, after = dict(initial.named_parameters()), dict(final.named_parameters())
    if before.keys() != after.keys():
        raise ValueError("Model parameters must align for adaptation analysis")
    totals = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for name, orig in before.items():
        a, b = orig.detach().cpu().double(), after[name].detach().cpu().double()
        key = name.split(".")[0]
        if key == "trunk":
            key = ".".join(name.split(".")[:2])
        group = totals[LAYERS[key]]
        for i, tensor in enumerate((a, b, b - a)):
            group[i] += tensor.square().sum().item()
        group[3] += a.numel()
    return {
        layer: {
            "initial_norm": sqrt(raw[0]),
            "final_norm": sqrt(raw[1]),
            "difference_norm": sqrt(raw[2]),
            "relative_change": sqrt(raw[2] / raw[0]) if raw[0] else None,
            "parameters": int(raw[3]),
        }
        for layer, raw in totals.items()
    }


def _pair_outcomes(paths: dict, other: dict) -> tuple[dict, dict, dict]:
    if paths.keys() != other.keys() or any(
        path["size"] != other[key]["size"] for key, path in paths.items()
    ):
        raise ValueError("Paired policies must cover identical puzzle IDs and sizes")
    sizes = {key: path["size"] for key, path in paths.items()}
    return sizes, paths, other


def paired_comparison(
    paths: dict,
    other: dict,
    result: dict,
    reference: dict,
    *,
    seed: int,
    resamples: int,
) -> dict:
    """Pair predictions by canonical puzzle, including a size-7/8 solve comparison."""
    sizes, paths, other = _pair_outcomes(paths, other)
    bootstrap = PuzzleBootstrap(sizes, seed=seed, resamples=resamples)
    solve = {key: float(path["status"] == "SOLVED") for key, path in paths.items()}
    comparison = {key: float(path["status"] == "SOLVED") for key, path in other.items()}
    large = {key: size for key, size in sizes.items() if size >= 7}
    large_comparison = None
    if large:
        large_comparison = PuzzleBootstrap(large, seed=seed, resamples=resamples).paired(
            {key: solve[key] for key in large}, {key: comparison[key] for key in large}
        )
    # Exact numerator/denominator matching is required for the sample-level aggregate.
    numerators = {}
    for key, path in paths.items():
        n, hits = path["action_rows_hits"]
        ref_n, ref_hits = other[key]["action_rows_hits"]
        if n != ref_n or n < 1:
            raise ValueError("Paired state counts differ")
        numerators[key] = (hits - ref_hits, n)
    differences = {
        key: result["states"][group][metric] - reference["states"][group][metric]
        for key, group, metric in (
            ("top1_accuracy", "all", "top1_accuracy"),
            ("mixed_choice_accuracy", "mixed_choice", "top1_accuracy"),
            ("no_forced_accuracy", "no_forced", "top1_accuracy"),
            ("kl_divergence", "all", "kl_divergence"),
        )
        if result["states"][group][metric] is not None
        and reference["states"][group][metric] is not None
    }
    return {
        "solve": bootstrap.paired(solve, comparison),
        "larger_solve": large_comparison,
        "action": bootstrap.interval(numerators),
        "differences": differences,
    }


def _verify_arm(
    run: Path,
    config: dict,
    protocol: dict,
    evaluator: FineValidation,
    legacy: FineValidation,
    source: nn.Module,
    device: str,
) -> tuple[dict, dict, dict]:
    name = f"v2_{config['arm']}_seed{config['training']['seed']}"
    directory = run / name
    summary = read_json(directory / "summary.json")
    exposure = read_json(directory / "sample_exposure.json")
    if (
        not summary["completed"]
        or summary["step"] != config["updates"]
        or exposure != summary["exposure"]
        or exposure["presentations"] != config["updates"] * config["training"]["batch_size"]
        or {size: row["updates"] for size, row in exposure["by_size"].items()}
        != config["size_updates"]
    ):
        raise ValueError(f"{name} has not completed the fixed update budget")
    history = [
        json.loads(line)
        for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_step = {r["step"]: r for r in history}
    expected = {"initial": 0, "last": config["updates"], **summary["best_steps"]}
    records, paths = {}, {}
    for role in ROLES:
        step = expected[role]
        saved = load_checkpoint(
            directory / "checkpoints" / f"{role}.pt",
            dataset_fingerprint=DATASET_SHA,
            expected_model_config=PolicyConfig(),
            map_location=device,
        )
        if (
            saved.purpose != f"{name}/{role}"
            or saved.global_step != step
            or saved.config != SupervisedConfig(**config["training"])
            or saved.experiment_state["protocol_sha256"] != identity_digest(protocol)
            or saved.experiment_state["plan_sha256"] != protocol["plan_sha256"][config["arm"]]
        ):
            raise ValueError(f"Unexpected checkpoint identity for {name}/{role}")
        weights = model_fingerprint(saved.model)
        if role == "initial" and (
            weights != protocol["pretrained"]["tensor_sha256"] or saved.optimizer.state
        ):
            raise ValueError("Initial checkpoints must match V1 with fresh AdamW")
        recorded = by_step[step]["validation"]
        measured, paths[role] = evaluator.evaluate(saved.model, device)
        _check_metrics(measured, {k: v for k, v in recorded.items() if not k.endswith("_seconds")})
        _check_metrics(paths[role], read_json(directory / "validation" / f"step_{step:05d}.json"))
        records[role] = {"step": step, "metrics": measured, "tensor_sha256": weights}
        if role == "last":
            states = saved.optimizer.state
            params = [p for group in saved.optimizer.param_groups for p in group["params"]]
            if any(p not in states or int(states[p]["step"].item()) != step for p in params):
                raise ValueError(
                    "An expected parameter did not participate in all optimizer updates"
                )
            records["parameter_changes"] = layer_changes(source, saved.model)
            legacy_result, _ = legacy.evaluate(saved.model, device)
        print(f"Reload verified {name}/{role} at update {step}.", flush=True)
    if records["last"]["tensor_sha256"] != summary["tensor_sha256"]:
        raise ValueError("Final tensor fingerprint differs from the committed run")
    return {"summary": summary, "history": history, "checkpoints": records}, paths, legacy_result


def compare_runs(run: Path, *, device: str = "cuda") -> dict:
    """Compare only validation states and saved checkpoint roles, with offline paired inference."""
    protocol = read_json(run / "protocol.json")
    before = read_json(run / "original_artifacts.json")
    if snapshot_sources() != before or protocol["input_inventory_sha256"] != identity_digest(
        before
    ):
        raise ValueError("Source artifact hashes differ from the frozen protocol")
    configure(protocol["seed"], device)
    source, identity = pretrained()
    if identity != protocol["pretrained"]:
        raise ValueError("Pretrained model differs from the frozen protocol")
    baseline = read_json(run / "baseline.json")
    evaluator = FineValidation(DATASET, DATASET_SHA)
    legacy = FineValidation(LEGACY, LEGACY_SHA, challenge=False)
    lv1, _ = legacy.evaluate(source.to(device), device)
    source.cpu()
    runs, paths, legacy_results = {}, {"v1": baseline["puzzles"]}, {"v1": lv1}
    arm_paths = {}
    for arm in ("a", "b"):
        result, recorded, legacy_result = _verify_arm(
            run, protocol["arms"][arm], protocol, evaluator, legacy, source, device
        )
        runs[arm] = result
        paths[arm] = recorded["last"]
        arm_paths[arm] = recorded
        legacy_results[arm] = legacy_result

    def compare(left, right, left_role="last", right_role="last"):
        left_metrics = runs[left]["checkpoints"][left_role]["metrics"]
        right_metrics = (
            baseline["metrics"]
            if right == "v1"
            else runs[right]["checkpoints"][right_role]["metrics"]
        )
        return paired_comparison(
            arm_paths[left][left_role],
            paths["v1"] if right == "v1" else arm_paths[right][right_role],
            left_metrics,
            right_metrics,
            seed=protocol["seed"],
            resamples=protocol["bootstrap_resamples"],
        )

    result = {
        "protocol_sha256": identity_digest(protocol),
        "baseline": baseline["metrics"],
        "arms": runs,
        "heuristic_actions": baseline["heuristic_actions"],
        "heuristic_rollouts": baseline["heuristic_rollouts"],
        "paired": {
            "b_minus_a": compare("b", "a"),
            "a_minus_v1": compare("a", "v1"),
            "b_minus_v1": compare("b", "v1"),
            "best_solve_b_minus_a": compare("b", "a", "best_solve", "best_solve"),
            "best_kl_b_minus_a": compare("b", "a", "best_kl", "best_kl"),
        },
        "legacy": legacy_results,
    }
    geometry = {
        p["fingerprint"]: p["regions"]
        for p in read_puzzles(DATASET / "puzzles.jsonl")
        if p["split"] == "validation"
    }
    if any(set(p) != geometry.keys() for p in paths.values()):
        raise ValueError("Recorded replay paths differ from validation geometry")
    if snapshot_sources() != before or model_fingerprint(source) != identity["tensor_sha256"]:
        raise ValueError("An original dataset, experiment, or parameter changed")
    result["integrity"] = {
        "original_files_verified": len(before),
        "original_files_match": True,
        "source_weights_match": True,
    }
    write_json(
        run / "validation_replays.json",
        {
            key: {
                "regions": regions,
                "size": len(regions),
                "paths": {name: entries[key] for name, entries in paths.items()},
            }
            for key, regions in geometry.items()
        },
    )
    write_json(run / "comparison.json", result)
    print("Matched and best-checkpoint comparisons plus legacy regression saved.", flush=True)
    return result
