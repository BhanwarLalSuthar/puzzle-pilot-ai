"""Lock the Phase 5C protocol, verify validation, and execute the test evaluation."""

import math
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from torch import nn

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import json_bytes, read_json
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training.checkpoint import load_checkpoint
from puzzle_pilot.training.experiment import configure, environment
from puzzle_pilot.training.experiment_config import ExperimentConfig
from puzzle_pilot.training.run_files import run_lock, write_json

from .held_out import (
    INITIAL,
    PRIMARY,
    baseline_episodes,
    held_out_loader,
    neural_episode_stats,
    public_puzzles,
    record_rollouts,
    record_states,
    score_states,
    summarize_policy,
)
from .held_out_analysis import analyze_saved

DATASET = Path("datasets/v0.1")
TRAINING_RUN = Path("experiments/supervised_v1_seed42")
OUTPUT = Path("experiments/phase5c_heldout_seed42")
FINGERPRINT = "fc74a611415a4ab88741f6aeb7db7a29edbeede8d4bcc9f87d0eeb7cd6650707"
SEED = 42
BOOTSTRAP_RESAMPLES = 10000
BASELINE_TRIALS = 100
EPOCHS = {PRIMARY: 2, INITIAL: 0}
FILES = {PRIMARY: "best_kl", INITIAL: "initial"}


def model_fingerprint(model: nn.Module) -> str:
    """Fingerprint actual model tensor values independent of checkpoint metadata."""
    digest = sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json_bytes([name, array.dtype.str, array.shape, array.nbytes]))
        digest.update(array.tobytes())
    return digest.hexdigest()


def verify_manifest(root: Path, fingerprint: str) -> dict:
    """Require the pinned semantic identity before processing state predictions."""
    manifest = read_json(root / "manifest.json")
    if manifest["semantic_fingerprint"] != fingerprint:
        raise ValueError("Dataset semantic fingerprint does not match the frozen protocol")
    return manifest


def _hash_tree(root: Path) -> dict:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def _snapshot(dataset: Path, run: Path) -> dict:
    manifest = verify_manifest(dataset, FINGERPRINT)
    files = _hash_tree(dataset)
    checksums = read_json(dataset / "checksums.json")
    if len(files) != 20 or {k: v for k, v in files.items() if k != "checksums.json"} != checksums:
        raise ValueError("Original 20-file pilot inventory or content hashes differ")
    return {
        "semantic_fingerprint": manifest["semantic_fingerprint"],
        "dataset_files": files,
        "training_run_files": _hash_tree(run),
    }


def load_frozen(
    run: Path,
    name: str,
    device: str,
    *,
    fingerprint: str = FINGERPRINT,
) -> tuple[PuzzlePolicyNetwork, dict]:
    """Validate the fixed role, epoch, training progress and architecture before use."""
    role, epoch = FILES[name], EPOCHS[name]
    path = run / "checkpoints" / f"{role}.pt"
    config = PolicyConfig()
    restored = load_checkpoint(
        path,
        dataset_fingerprint=fingerprint,
        map_location=device,
        expected_model_config=config,
    )
    state = restored.experiment_state or {}
    model = restored.model
    count = model.trainable_parameter_count()
    if (
        restored.purpose != f"{run.name}/{role}"
        or restored.model_seed != SEED
        or restored.seed != SEED
        or state.get("completed_epoch") != epoch
        or restored.global_step != epoch * 150
        or count != 301889
    ):
        raise ValueError(f"Checkpoint identity does not match the frozen {name} role")
    digest = model_fingerprint(model)
    if name == INITIAL and (
        restored.optimizer.state or model_fingerprint(PuzzlePolicyNetwork(config)) != digest
    ):
        raise ValueError("Initial checkpoint does not match fresh seed-42 weights")
    model.eval().requires_grad_(False)
    return model, {
        "path": path.as_posix(),
        "role": role,
        "epoch": epoch,
        "global_step": restored.global_step,
        "parameter_count": count,
        "sha256": sha256_file(path),
        "parameter_fingerprint": digest,
        "model": asdict(config),
        "dataset_fingerprint": fingerprint,
    }


def _lock_protocol(directory: Path, protocol: dict) -> None:
    path = directory / "evaluation_protocol.json"
    if path.exists():
        raise FileExistsError(f"Frozen protocol already exists at {path}")
    write_json(path, protocol)


def _protocol(dataset: Path, run: Path, snapshot: dict, identities: dict, env: dict) -> dict:
    return {
        "version": 1,
        "dataset": dataset.as_posix(),
        "dataset_fingerprint": FINGERPRINT,
        "split": "test",
        "training_run": run.as_posix(),
        "frozen_utc": datetime.now(UTC).isoformat(),
        "git_revision": env["git_revision"],
        "working_tree_status": env["working_tree_status"],
        "device": env["device"],
        "precision": "float32",
        "state_batch_size": 32,
        "expected_states": 600,
        "expected_puzzles": 50,
        "seed": SEED,
        "python_seed": SEED,
        "numpy_seed": SEED,
        "torch_seed": SEED,
        "rollout_seed_rule": "derive_seed(42, held-out-rollout, policy, fingerprint, trial_index)",
        "randomized_trials_per_puzzle": BASELINE_TRIALS,
        "deterministic_trials_per_puzzle": 1,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "min_group_puzzles": 5,
        "bootstrap_interval": "95% percentile, whole puzzles sampled within board size",
        "primary_metric": "greedy complete-puzzle solve rate",
        "primary_comparison": "forced-move-first, paired per-puzzle solve probabilities",
        "secondary_metrics": [
            "top-1 action accuracy",
            "top-3 action accuracy",
            "sample-weighted cross-entropy",
            "target entropy",
            "KL divergence",
            "correct probability mass",
            "incorrect legal probability mass",
            "prediction entropy",
            "mixed-choice accuracy",
            "empty-board accuracy",
            "no-singleton accuracy",
            "no-forced-move accuracy",
            "invalid action rate",
            "dead-end rate",
            "average moves",
            "inference latency",
        ],
        "grouping": "size, placed queens, remaining queens, empty, mixed, singleton, forced",
        "warmups_per_board_size": 3,
        "rollout_timing_batch_size": 1,
        "inference_timing": "forward wall time fenced on the evaluation device, excluding transfer",
        "near_tie_logit_gap": 0.1,
        "near_tie_definition": "selected-minus-best-correct logit <= 0.1",
        "tie_break": "lowest row-major index among equal logits",
        "checkpoints": identities,
        "integrity_before": snapshot,
    }


def _check_metrics(actual: dict, reference: dict) -> None:
    for name, value in reference.items():
        observed = actual[name]
        if isinstance(value, dict):
            _check_metrics(observed, value)
        elif isinstance(value, float):
            if not math.isclose(observed, value, abs_tol=1e-6, rel_tol=1e-5):
                raise ValueError(
                    f"Validation reference discrepancy for {name}: {observed}, {value}"
                )
        elif observed != value:
            raise ValueError(f"Validation reference discrepancy for {name}: {observed}, {value}")


def validate_pipeline(
    dataset: Path,
    run: Path,
    model: nn.Module,
    device: str,
    warmups: int,
) -> dict:
    """Reproduce the earlier epoch-2 validation result using the new scoring pipeline."""
    before = model_fingerprint(model)
    models = {PRIMARY: model}
    loader = held_out_loader(dataset, "validation")
    puzzles = public_puzzles(dataset, "validation")
    recorded = record_states(models, loader, device)
    actions, _, scores = score_states(recorded, loader, puzzles, baselines=False)
    traces = record_rollouts(models, puzzles, device, warmups)[PRIMARY]
    episodes = {key: neural_episode_stats(trace) for key, trace in traces.items()}
    rollout = summarize_policy(episodes, actions[PRIMARY])
    rollout["solved"] = sum(t["status"] == "SOLVED" for t in traces.values())
    expected = read_json(run / "checkpoint_evaluation.json")["best_kl"]
    if expected["epoch"] != EPOCHS[PRIMARY] or expected["global_step"] != 300:
        raise ValueError("Expected the Phase 5B epoch-2 validation reference")
    _check_metrics(scores[PRIMARY], expected["validation"])
    _check_metrics(
        rollout, {k: v for k, v in expected["rollout"]["overall"].items() if k in rollout}
    )
    for size, expected_rollout in expected["rollout"]["by_size"].items():
        ids = {key for key, trace in traces.items() if trace["size"] == int(size)}
        size_episodes = {key: value for key, value in episodes.items() if key in ids}
        size_actions = {key: value for key, value in actions[PRIMARY].items() if key in ids}
        summary = summarize_policy(size_episodes, size_actions)
        summary["solved"] = sum(traces[key]["status"] == "SOLVED" for key in ids)
        _check_metrics(summary, {k: v for k, v in expected_rollout.items() if k in summary})
    _verify_frozen({PRIMARY: model}, {PRIMARY: {"parameter_fingerprint": before}})
    return {"states": scores[PRIMARY], "rollout": rollout, "verified": True}


def _verify_frozen(models: dict, identities: dict) -> dict:
    after = {}
    for name, model in models.items():
        digest = model_fingerprint(model)
        if (
            model.training
            or digest != identities[name]["parameter_fingerprint"]
            or any(p.grad is not None or p.requires_grad for p in model.parameters())
        ):
            raise ValueError("Frozen evaluation changed weights, mode, or gradient state")
        after[name] = digest
    return after


def _run_environment(run: Path, model: nn.Module, device: str) -> dict:
    training = ExperimentConfig.load(run / "config.json")
    result = environment(training, model, device)
    result.update(
        {
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "purpose": "frozen inference and statistical evaluation",
        }
    )
    return result


def run_evaluation(directory: Path, *, device: str, validation_only: bool = False) -> dict:
    """Persist protocol and validation evidence before the sole test prediction pass."""
    configure(SEED, device)
    snapshot = _snapshot(DATASET, TRAINING_RUN)
    if read_json(TRAINING_RUN / "summary.json")["best_epochs"]["best_kl"] != EPOCHS[PRIMARY]:
        raise ValueError("Phase 5B selection differs from the predetermined checkpoint")
    model, identity = load_frozen(TRAINING_RUN, PRIMARY, device)
    if validation_only:
        return validate_pipeline(DATASET, TRAINING_RUN, model, device, 3)
    initial, initial_identity = load_frozen(TRAINING_RUN, INITIAL, device)
    models = {PRIMARY: model, INITIAL: initial}
    identities = {PRIMARY: identity, INITIAL: initial_identity}
    env = _run_environment(TRAINING_RUN, model, device)
    protocol = _protocol(DATASET, TRAINING_RUN, snapshot, identities, env)
    directory.mkdir(parents=True, exist_ok=False)
    with run_lock(directory):
        _lock_protocol(directory, protocol)
        write_json(directory / "checkpoint_identity.json", identities)
        write_json(directory / "environment.json", env)
        validation = validate_pipeline(
            DATASET, TRAINING_RUN, model, device, protocol["warmups_per_board_size"]
        )
        write_json(directory / "validation_verification.json", validation)
        print(
            "Locked protocol saved. Epoch-2 validation metrics and rollouts reproduced.", flush=True
        )
        loader = held_out_loader(DATASET, "test")
        puzzles = public_puzzles(DATASET, "test")
        if (len(loader.dataset), len(puzzles)) != (600, 50):
            raise ValueError("Test inventory differs from the frozen protocol")
        predictions = {
            "protocol_sha256": sha256_file(directory / "evaluation_protocol.json"),
            "states": record_states(models, loader, device),
            "rollouts": record_rollouts(
                models, puzzles, device, protocol["warmups_per_board_size"]
            ),
        }
        after = _verify_frozen(models, identities)
        write_json(
            directory / "parameter_verification.json",
            {
                "before": {name: i["parameter_fingerprint"] for name, i in identities.items()},
                "after": after,
                "gradients_absent": True,
                "optimizer_updates": 0,
            },
        )
        write_json(directory / "test_predictions.json", predictions)
        print("Saved model predictions. Running matched observable baselines.", flush=True)
        return _finish(directory, protocol, predictions, puzzles)


def _finish(directory: Path, protocol: dict, predictions: dict, puzzles: dict) -> dict:
    baseline_path = directory / "baseline_trials.json"
    if baseline_path.exists():
        baselines = read_json(baseline_path)
    else:
        baselines = baseline_episodes(
            puzzles, seed=protocol["seed"], trials=protocol["randomized_trials_per_puzzle"]
        )
        write_json(baseline_path, baselines)
    summary = analyze_saved(directory, protocol, predictions, baselines)
    after = _snapshot(Path(protocol["dataset"]), Path(protocol["training_run"]))
    if after != protocol["integrity_before"]:
        raise ValueError("Pilot or training experiment changed during frozen evaluation")
    parameters = read_json(directory / "parameter_verification.json")
    if parameters["before"] != parameters["after"] or not parameters["gradients_absent"]:
        raise ValueError("Missing frozen parameter integrity check")
    write_json(
        directory / "integrity_verification.json",
        {
            "matched": True,
            "snapshot_after": after,
            "parameters": parameters,
        },
    )
    write_json(directory / "summary.json", summary)
    return summary


def recover_analysis(directory: Path) -> dict:
    """Build analysis outputs from committed predictions without running inference."""
    with run_lock(directory):
        if (directory / "summary.json").exists():
            raise FileExistsError("The completed evaluation is already recorded")
        path = directory / "evaluation_protocol.json"
        protocol = read_json(path)
        predictions = read_json(directory / "test_predictions.json")
        if predictions["protocol_sha256"] != sha256_file(path):
            raise ValueError("Saved predictions belong to a different protocol")
        if (
            _snapshot(Path(protocol["dataset"]), Path(protocol["training_run"]))
            != (protocol["integrity_before"])
        ):
            raise ValueError("Inputs changed after the protocol was frozen")
        puzzles = public_puzzles(Path(protocol["dataset"]), "test")
        return _finish(directory, protocol, predictions, puzzles)
