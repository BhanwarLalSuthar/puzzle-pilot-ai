"""Freeze and run the Phase 6C matrix using the existing fine-tuning checkpoints."""

import json
from dataclasses import asdict, replace
from pathlib import Path

from puzzle_pilot.data.builder import _git_info
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import json_bytes, read_json, read_puzzles
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.models import PuzzlePolicyNetwork

from .checkpoint import load_checkpoint
from .experiment import configure
from .fine_tuning import _protocol, run_arm
from .fine_tuning_config import DATASET, DATASET_SHA, FineTuningConfig
from .fine_tuning_source import identity_digest, pretrained, snapshot_sources
from .fine_tuning_validation import FineValidation, checked_split
from .matched_sampling import MatchedPlan, size_schedule, train_inventory
from .research_config import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COMPARISONS,
    PRIOR,
    REFERENCE_SEED,
    SEEDS,
    SOLVE_THRESHOLDS,
    ResearchArm,
    experiment_matrix,
)
from .run_files import run_lock, write_json

DEVELOPMENT_KEYS = (
    "dataset",
    "dataset_fingerprint",
    "pretrained",
    "train_puzzle_fingerprints_sha256",
    "validation_puzzle_fingerprints_sha256",
    "train_state_ids_sha256",
    "validation_state_ids_sha256",
)


def canonical(value) -> dict:
    """Use the same list and string representations as the persisted JSON protocol."""
    return json.loads(json_bytes(value))


def research_snapshot() -> dict[str, str]:
    """Protect both datasets and all prior experiment bytes, including the reused runs."""
    return snapshot_sources() | {
        p.as_posix(): sha256_file(p) for p in sorted(PRIOR.rglob("*")) if p.is_file()
    }


def initial_model(arm: ResearchArm, source: PuzzlePolicyNetwork) -> PuzzlePolicyNetwork:
    """Choose an immutable source for weight copying by the common arm runner."""
    if arm.initialization == "scratch":
        return PuzzlePolicyNetwork(replace(source.config, seed=arm.training.seed))
    return source


def sampling_plans(matrix, inventory) -> dict[str, MatchedPlan]:
    """Reuse the combined stream from B for C, D and E regardless of model RNG."""
    plans = {}
    for seed in sorted({arm.training.seed for arm in matrix}):
        configs = [arm for arm in matrix if arm.training.seed == seed]
        base = configs[0]
        order = size_schedule({int(size): n for size, n in base.size_updates.items()}, seed)
        by_data = {
            provenance: MatchedPlan(
                order,
                inventory.eligible(provenance),
                seed=seed,
                arm=stream,
                batch_size=base.training.batch_size,
            )
            for provenance, stream in (("stratified", "a"), ("combined", "b"))
        }
        plans.update({arm.name: by_data[arm.provenance] for arm in configs})
    return plans


def reuse_mismatches(
    prior: dict, development: dict, arm: ResearchArm, plan: MatchedPlan
) -> list[str]:
    """Check the actual protocol, including identities, sample order and budget."""
    expected_arm = {name: getattr(arm, name) for name in FineTuningConfig.__dataclass_fields__}
    expected_arm["training"] = asdict(arm.training)
    checks = {
        "development identity": all(prior.get(key) == development[key] for key in DEVELOPMENT_KEYS),
        "optimizer or budget": prior.get("arms", {}).get(arm.arm) == canonical(expected_arm),
        "board-size schedule": prior.get("schedule_sha256") == plan.schedule_sha256
        and prior.get("schedule") == list(plan.schedule),
        "actual sample order": prior.get("plan_sha256", {}).get(arm.arm) == plan.plan_sha256,
        "eligible bucket sizes": prior.get("eligible_by_size", {}).get(arm.arm)
        == {str(size): count for size, count in plan.bucket_lengths.items()},
        "evaluation protocol": prior.get("rollout_batch_size") == 64,
        "learning-rate controls": "scheduler" in prior
        and prior["scheduler"] is None
        and "early_stopping" in prior
        and prior["early_stopping"] is None,
        "listed ablation": arm.initialization == "pretrained" and arm.objective == "cross_entropy",
    }
    return [name for name, matches in checks.items() if not matches]


def reuse_record(
    prior: dict,
    comparison: dict,
    development: dict,
    arm: ResearchArm,
    plan: MatchedPlan,
    source: PuzzlePolicyNetwork,
) -> dict:
    """Verify a previous finished run without overwriting any part of it."""
    mismatches = reuse_mismatches(prior, development, arm, plan)
    if comparison["protocol_sha256"] != identity_digest(prior):
        mismatches.append("checkpoint comparison provenance")
    directory = PRIOR / arm.name
    if mismatches:
        return {"reused": False, "reason": ", ".join(mismatches)}
    summary = read_json(directory / "summary.json")
    old = comparison["arms"][arm.arm]
    if (
        old["summary"] != summary
        or not summary["completed"]
        or summary["step"] != arm.updates
        or summary["exposure"]["presentations"] != arm.updates * arm.training.batch_size
    ):
        return {"reused": False, "reason": "incomplete prior budget or summary mismatch"}
    checkpoints = {}
    for role, step in (("initial", 0), ("last", arm.updates)):
        path = directory / "checkpoints" / f"{role}.pt"
        saved = load_checkpoint(
            path, dataset_fingerprint=DATASET_SHA, expected_model_config=source.config
        )
        recorded = old["checkpoints"][role]
        weights = model_fingerprint(saved.model)
        if (
            saved.purpose != f"{arm.name}/{role}"
            or saved.global_step != step
            or saved.config != arm.training
            or saved.experiment_state is None
            or saved.experiment_state["protocol_sha256"] != identity_digest(prior)
            or saved.experiment_state["plan_sha256"] != plan.plan_sha256
            or saved.experiment_state["sampling"] != plan.position(step)
            or recorded["tensor_sha256"] != weights
            or role == "initial"
            and (saved.optimizer.state or weights != development["pretrained"]["tensor_sha256"])
            or role == "last"
            and weights != summary["tensor_sha256"]
        ):
            return {"reused": False, "reason": f"checkpoint compatibility {role}"}
        checkpoints[role] = {"sha256": sha256_file(path), "tensor_sha256": weights, "step": step}
    return {
        "reused": True,
        "directory": directory.as_posix(),
        "checkpoints": checkpoints,
        "prior_protocol_sha256": identity_digest(prior),
    }


def _freeze(run: Path, matrix, plans, inventory, validation, dataset, source, identity) -> dict:
    previous = read_json(PRIOR / "protocol.json")
    comparison = read_json(PRIOR / "comparison.json")
    snapshots = research_snapshot()
    seed42 = tuple(arm for arm in matrix if arm.training.seed == 42 and arm.arm in ("a", "b"))
    base_protocol = _protocol(
        seed42,
        {a.arm: plans[a.name] for a in seed42},
        inventory,
        validation,
        dataset,
        identity,
        snapshots,
    )
    development = {key: base_protocol[key] for key in DEVELOPMENT_KEYS}
    reused = {
        arm.name: reuse_record(previous, comparison, development, arm, plans[arm.name], source)
        for arm in seed42
    }
    settings = {
        **development,
        "input_inventory_sha256": identity_digest(snapshots),
        "git_revision": _git_info()["revision"]
        if not (run / "protocol.json").exists()
        else read_json(run / "protocol.json")["git_revision"],
        "matrix": {arm.name: canonical(asdict(arm)) for arm in matrix},
        "sizes": {
            str(seed): {
                "order": list(plans[f"v2_b_seed{seed}"].schedule),
                "sha256": plans[f"v2_b_seed{seed}"].schedule_sha256,
            }
            for seed in SEEDS
        },
        "plan_sha256": {name: plan.plan_sha256 for name, plan in plans.items()},
        "eligible_by_size": base_protocol["eligible_by_size"],
        "prior_reuse": reused,
        "initial_tensors": {
            arm.name: model_fingerprint(initial_model(arm, source)) for arm in matrix
        },
        "primary_metric": "complete greedy validation solves at update 4500",
        "paired_conditions": [f"{left}_minus_{right}" for left, right in COMPARISONS],
        "selection": {
            "criterion": "maximize mean final validation solves across all three seeds",
            "tie_break": "minimize mean validation KL then alphabetical condition",
            "representative_seed": REFERENCE_SEED,
        },
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "resamples": BOOTSTRAP_RESAMPLES,
            "stratify": "board size",
            "seed_pairing": "fixed within each resampled puzzle",
        },
        "analysis_thresholds": list(SOLVE_THRESHOLDS),
        "rollout_batch_size": 64,
        "scheduler": None,
        "early_stopping": None,
    }
    protocol_path = run / "protocol.json"
    originals = run / "original_artifacts.json"
    if protocol_path.exists():
        if read_json(protocol_path) != settings or read_json(originals) != snapshots:
            raise ValueError("Phase 6C protocol or protected inputs changed")
    else:
        write_json(originals, snapshots)
        write_json(protocol_path, settings)
        for name, entry in reused.items():
            status = "reused after compatibility checks" if entry["reused"] else entry["reason"]
            print(f"{name}: {status}.", flush=True)
        print("Frozen Phase 6C protocol recorded for all 15 conditions and seeds.", flush=True)
    return settings


def run_matrix(directory: Path, *, only: str | None = None, device: str = "cuda") -> None:
    """Train the outstanding arms sequentially, recovering from committed windows."""
    if device != "cuda":
        raise ValueError("The full Phase 6C matrix requires CUDA")
    configure(42, device)
    source, identity = pretrained()
    matrix = experiment_matrix()
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        dataset = checked_split(DATASET, "train", DATASET_SHA, training_sidecars=True).dataset
        indices = {
            p["puzzle_index"]
            for p in read_puzzles(DATASET / "puzzles.jsonl")
            if p["split"] == "train"
        }
        inventory = train_inventory(dataset, indices)
        plans = sampling_plans(matrix, inventory)
        validation = FineValidation(DATASET, DATASET_SHA, research=True)
        protocol = _freeze(
            directory, matrix, plans, inventory, validation, dataset, source, identity
        )
        baseline_path = directory / "baseline.json"
        if baseline_path.exists():
            baseline = read_json(baseline_path)
            if baseline["protocol_sha256"] != identity_digest(protocol):
                raise ValueError("Baseline metrics belong to a different protocol")
        else:
            metrics, detail = validation.evaluate(source.to(device), device, rank_errors=True)
            source.cpu()
            baseline = {
                "metrics": metrics,
                "puzzles": detail,
                "protocol_sha256": identity_digest(protocol),
            }
            write_json(baseline_path, baseline)
        for arm in matrix:
            if only is not None and arm.name != only:
                continue
            if protocol["prior_reuse"].get(arm.name, {}).get("reused"):
                continue
            output = directory / arm.name
            completed = output / "summary.json"
            if completed.exists() and read_json(completed)["completed"]:
                if read_json(output / "protocol.json") != protocol:
                    raise ValueError(f"Completed run protocol mismatch: {arm.name}")
                print(f"{arm.name}: already committed 4500 updates.", flush=True)
                continue
            original = initial_model(arm, source)
            if model_fingerprint(original) != protocol["initial_tensors"][arm.name]:
                raise ValueError(f"Unexpected initialization for {arm.name}")
            initial = baseline
            if arm.initialization == "scratch" and not (output / "checkpoints/last.pt").exists():
                metrics, details = validation.evaluate(original.to(device), device)
                original.cpu()
                initial = {"metrics": metrics, "puzzles": details}
            print(
                f"Starting or resuming {arm.name} ({arm.initialization}, {arm.objective}).",
                flush=True,
            )
            try:
                result = run_arm(
                    output,
                    arm,
                    plans[arm.name],
                    inventory,
                    dataset,
                    validation,
                    original,
                    initial,
                    protocol,
                    device=device,
                )
            except FloatingPointError as failure:
                write_json(
                    output / "numerical_failure.json", {"arm": arm.name, "error": str(failure)}
                )
                raise
            print(
                f"Completed {arm.name}: {result['step']} updates, "
                f"{result['exposure']['presentations']} presentations.",
                flush=True,
            )
        if research_snapshot() != read_json(directory / "original_artifacts.json"):
            raise ValueError("Original datasets or experiments changed")
