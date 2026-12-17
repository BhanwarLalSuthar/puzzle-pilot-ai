"""Freeze, verify and record the independent supervised evaluation."""

import functools
import platform
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from random import Random

import numpy as np
import torch

from puzzle_pilot.data.encoding import FeatureChannel, encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.phase6_quality import _threshold
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.data.storage import read_json, read_puzzles
from puzzle_pilot.environment import PuzzleBoard, decode_action
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork
from puzzle_pilot.training.checkpoint import _read
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.fine_tuning_config import DATASET, DATASET_SHA
from puzzle_pilot.training.fine_tuning_source import identity_digest, pretrained
from puzzle_pilot.training.run_files import run_lock, write_json

from .baselines import Baseline, choose_action, rollout
from .held_out import held_out_loader, public_puzzles, record_rollouts, record_states, score_states
from .held_out_run import _check_metrics, model_fingerprint
from .replay import inspect_trace, record_episode

OUTPUT = Path("experiments/phase6d")
RESEARCH = Path("experiments/phase6c")
LOCKED_CHECKPOINTS = {
    "v2b": (
        Path("experiments/phase6b/v2_b_seed42/checkpoints/last.pt"),
        "841a4101221f416bd07eccf828b75e7383a17b2a8f871208d22b9e3b2376d84c",
    ),
    "v2d": (
        RESEARCH / "v2_d_seed42/checkpoints/last.pt",
        "4c5ad1488bd39483fc825ac7fbe5724f0ff3812e9d85f264dcec6d640d400166",
    ),
}
NEURAL = ("v1", "v2b", "v2d")
BASELINES = (Baseline.FORCED, Baseline.SINGLETON, Baseline.RANDOM)
PAIRS = ("forced", "v1", "v2b")
SEED = 42
RESAMPLES = 10000
TRIALS = 100
QUOTAS = {"4": 40, "5": 60, "6": 100, "7": 150, "8": 150}


def load_final_model(name: str, device: str) -> tuple[PuzzlePolicyNetwork, dict]:
    """Load the predeclared tensors without constructing an optimizer."""
    if name == "v1":
        model, identity = pretrained(device=device)
    else:
        path, expected_hash = LOCKED_CHECKPOINTS[name]
        if sha256_file(path) != expected_hash:
            raise ValueError(f"Checkpoint hash differs for {name}")
        candidate = read_json(RESEARCH / "candidate.json")
        comparison = read_json(RESEARCH / "research_comparison.json")
        entry = comparison["runs"][name[-1]]["42"]["checkpoint"]
        if name == "v2d" and (
            entry != candidate["checkpoint"]
            or candidate["condition"] != "d"
            or candidate["representative_seed"] != 42
            or candidate["dataset_fingerprint"] != DATASET_SHA
            or candidate["protocol_sha256"] != comparison["protocol_sha256"]
        ):
            raise ValueError("The selected candidate differs from the Phase 6C identity")
        saved = _read(path, DATASET_SHA)
        config = PolicyConfig(**saved["model_config"])
        if (
            config != PolicyConfig()
            or entry["path"] != path.as_posix()
            or entry["checkpoint_sha256"] != expected_hash
            or saved["seed"] != 42
            or entry["step"] != saved["global_step"]
            or saved["global_step"] != 4500
            or saved["purpose"] != f"v2_{name[-1]}_seed42/last"
            or (
                name == "v2d"
                and saved["experiment_state"]["protocol_sha256"] != comparison["protocol_sha256"]
            )
        ):
            raise ValueError(f"Checkpoint role or configuration differs for {name}")
        model = PuzzlePolicyNetwork(config).to(device)
        model.load_state_dict(saved["model"], strict=True)
        digest = model_fingerprint(model)
        if digest != entry["tensor_sha256"] or model.trainable_parameter_count() != 301889:
            raise ValueError(f"Checkpoint tensors differ for {name}")
        identity = {
            "path": path.as_posix(),
            "sha256": expected_hash,
            "tensor_sha256": digest,
            "source_update": saved["global_step"],
            "parameters": model.trainable_parameter_count(),
            "architecture": asdict(config),
        }
    return model.eval().requires_grad_(False), identity


def original_snapshot() -> dict[str, str]:
    """Hash original bytes, including legacy test shards without decoding them."""
    roots = [*Path("datasets").iterdir(), *Path("experiments").iterdir()]
    return {
        p.as_posix(): sha256_file(p)
        for root in sorted(roots)
        if root.is_dir() and root != OUTPUT and not root.is_relative_to(OUTPUT)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def dataset_identity(snapshot: dict) -> dict:
    """Verify the complete v1.0 inventory and predeclared denominators."""
    manifest = read_json(DATASET / "manifest.json")
    checksums = read_json(DATASET / "checksums.json")
    expectations = {f"{DATASET.as_posix()}/{name}": value for name, value in checksums.items()}
    inventory = {
        name: value
        for name, value in snapshot.items()
        if name.startswith(DATASET.as_posix() + "/") and not name.endswith("/checksums.json")
    }
    if inventory != expectations or manifest["semantic_fingerprint"] != DATASET_SHA:
        raise ValueError("Frozen v1.0 dataset inventory or semantic fingerprint differs")
    counts = manifest["counts_by_size_and_split"]
    if manifest["status"] != "complete" or any(
        counts[size][split] != {"puzzles": quota, "samples": quota * 12}
        for size, quota in QUOTAS.items()
        for split in ("validation", "test")
    ):
        raise ValueError("Expected complete frozen validation and test quotas")
    return manifest


def frozen_design(device: str, identities: dict, threshold: int) -> dict:
    """The analysis and policy choices fixed before test inference."""
    return {
        "version": 1,
        "dataset": DATASET.as_posix(),
        "dataset_fingerprint": DATASET_SHA,
        "split": "test",
        "checkpoints": identities,
        "device": device,
        "precision": "float32",
        "puzzles_by_size": QUOTAS,
        "expected_puzzles": 500,
        "expected_states": 6000,
        "seed": SEED,
        "state_batch_size": 32,
        "rollout_batch_size": 1,
        "warmups_per_size": 3,
        "randomized_trials_per_puzzle": TRIALS,
        "neural_trials_per_puzzle": 1,
        "baseline_seed_rule": "derive_seed(seed, held-out-rollout, policy, fingerprint, trial)",
        "primary_policy": "v2d",
        "comparison_policies": [*NEURAL, *map(str, BASELINES)],
        "primary_metric": "dataset-weighted complete greedy solve rate",
        "primary_comparison": PAIRS[0],
        "secondary_comparisons": list(PAIRS[1:]),
        "resamples": RESAMPLES,
        "confidence": 0.95,
        "intervals": "Wilson for V2-D count, percentile bootstrap stratified by board size",
        "macro_average": "each of the five board-size solve rates has equal weight",
        "action_metrics": [
            "top1_accuracy",
            "top3_accuracy",
            "cross_entropy",
            "target_entropy",
            "kl_divergence",
            "set_nll",
            "correct_mass",
            "incorrect_legal_mass",
            "prediction_entropy",
            "invalid_action_rate",
        ],
        "rollout_metrics": [
            "solved",
            "solve_rate",
            "dead_end_rate",
            "invalid_action_rate",
            "mean_moves",
            "first_error_depth",
            "forward_ms",
            "episode_seconds",
        ],
        "state_groups": (
            "Phase 6C challenge filters, board size, placement depth, remaining queens, empty"
        ),
        "high_search_cost_nodes": threshold,
        "high_search_cost_rule": "training 90th percentile, higher quantile, inclusive",
        "confidence_bins": 10,
        "concentration": (
            "selected probability summary by outcome, empty and latest consistent state"
        ),
        "near_tie_logit_gap": 0.1,
        "tie_break": "lowest row-major index among equal logits",
        "benchmark": {"sizes": [4, 6, 8], "batches": [1, 32, 128], "warmups": 10, "repeats": 40},
    }


def verify_frozen(models: dict, identities: dict) -> None:
    """Ensure inference did not mutate weights, gradients or training mode."""
    for name, model in models.items():
        if (
            model.training
            or any(p.requires_grad or p.grad is not None for p in model.parameters())
            or model_fingerprint(model) != identities[name]["tensor_sha256"]
        ):
            raise ValueError(f"Model state changed during inference: {name}")


def _environment() -> dict:
    return {
        "frozen_utc": datetime.now(UTC).isoformat(),
        "git_revision": subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
        "working_tree_status": subprocess.check_output(
            ("git", "status", "--short"), text=True
        ).splitlines(),
        "command": [sys.executable, *sys.argv],
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def locked_protocol(directory: Path, design: dict, snapshot: dict) -> dict:
    """Publish once, or verify that a continuation uses the exact frozen inputs."""
    path = directory / "evaluation_protocol.json"
    if path.exists():
        protocol = read_json(path)
        if protocol["design"] != design or protocol["original_files"] != snapshot:
            raise ValueError("The frozen evaluation design or original artifacts changed")
        return protocol
    protocol = {"design": design, "environment": _environment(), "original_files": snapshot}
    write_json(path, protocol)
    return protocol


def puzzle_metadata(split: str) -> dict:
    return {
        row["puzzle_index"]: row
        for row in read_puzzles(DATASET / "puzzles.jsonl")
        if row["split"] == split
    }


def _compare_validation(actual: dict, expected: dict) -> None:
    for key in (
        "samples",
        "top1_accuracy",
        "top3_accuracy",
        "correct_mass",
        "kl_divergence",
        "set_nll",
    ):
        _check_metrics(actual, {key: expected[key]})


def verify_validation(models: dict, protocol: dict, device: str) -> dict:
    """Reproduce the archived state metrics and every size-specific solve count."""
    design = protocol["design"]
    loader = held_out_loader(DATASET, "validation")
    puzzles = public_puzzles(DATASET, "validation")
    metadata = puzzle_metadata("validation")
    for batch in loader:
        for i, index in enumerate(batch["puzzle_index"].tolist()):
            board = PuzzleBoard(puzzles[index].regions)
            features = batch["features"][i].numpy()
            for action in np.flatnonzero(features[FeatureChannel.QUEENS]):
                board.place_queen(*decode_action(int(action), board.size))
            if not np.array_equal(encode_state(board), features) or not np.array_equal(
                board.get_action_mask(), batch["legal_action_mask"][i].numpy()
            ):
                raise ValueError("Validation features or legal mask differ from the engine")
    recorded = record_states(models, loader, device)
    _, _, scores = score_states(
        recorded,
        loader,
        puzzles,
        baselines=False,
        challenge_metadata=metadata,
        search_threshold=design["high_search_cost_nodes"],
    )
    traces = record_rollouts(models, puzzles, device, design["warmups_per_size"])
    comparison = read_json(RESEARCH / "research_comparison.json")
    archived = {
        "v1": comparison["baseline"],
        **{name: comparison["runs"][name[-1]]["42"]["final"] for name in NEURAL[1:]},
    }
    output = {}
    solutions = {p["fingerprint"]: p["audit"]["solution_action_ids"] for p in metadata.values()}
    for name, model_traces in traces.items():
        reference = archived[name]
        repeated_sizes = set()
        for key, trace in model_traces.items():
            inspect_trace(trace, solutions[key], design["near_tie_logit_gap"])
            if trace["size"] not in repeated_sizes:
                repeated = record_episode(models[name], trace["regions"], device)
                decisions = [[s["selected"], s["probabilities"]] for s in trace["steps"]]
                if [[s["selected"], s["probabilities"]] for s in repeated["steps"]] != decisions:
                    raise ValueError(f"Repeated validation inference changed for {name}")
                repeated_sizes.add(trace["size"])
        for group in scores[name].keys() & reference["states"].keys():
            _compare_validation(scores[name][group], reference["states"][group])
        by_size = Counter(str(t["size"]) for t in model_traces.values() if t["status"] == "SOLVED")
        if len(model_traces) != 500 or sum(by_size.values()) != reference["rollout"]["solved"]:
            raise ValueError(f"Validation solve count changed for {name}")
        for size in QUOTAS:
            if by_size[size] != reference["rollout_by_size"][size]["solved"]:
                raise ValueError(f"Size-{size} validation solve count changed for {name}")
        output[name] = {
            "states": scores[name],
            "rollout": reference["rollout"],
            "rollout_by_size": reference["rollout_by_size"],
            "rollout_challenges": reference["rollout_challenges"],
        }
    if output["v2d"]["rollout"]["solved"] != 360:
        raise ValueError("Expected V2-D validation result of 360/500")
    verify_frozen(models, design["checkpoints"])
    return {"protocol_sha256": identity_digest(protocol), "models": output}


def record_baseline(puzzles: dict, policy: Baseline, seed: int, trials: int) -> dict:
    """Retain every independent trial, with seed implied by its puzzle and index."""
    results = {}
    for puzzle in puzzles.values():
        board = PuzzleBoard(puzzle.regions)
        episodes = []
        for trial in range(trials):
            rng = Random(
                derive_seed(seed, "held-out-rollout", policy.value, puzzle.fingerprint, trial)
            )
            episode = rollout(board, functools.partial(choose_action, policy, rng=rng))
            episodes.append(
                [episode.status.value, episode.moves, episode.invalid_action, episode.seconds]
            )
        results[puzzle.fingerprint] = episodes
    return results


def _capture_file(path: Path, digest: str, capture) -> None:
    if path.exists():
        if read_json(path)["protocol_sha256"] != digest:
            raise ValueError(f"Recorded predictions have a different protocol: {path.name}")
        return
    write_json(path, {"protocol_sha256": digest, "records": capture()})
    print(f"Saved {path.name}", flush=True)


def capture_evaluation(directory: Path, device: str, *, validation_only: bool = False) -> None:
    """Persist test decisions after validation, and reuse already committed captures."""
    if directory.resolve() != OUTPUT.resolve():
        raise ValueError(f"This frozen evaluation uses {OUTPUT}")
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        configure(SEED, device)
        snapshot = original_snapshot()
        dataset_identity(snapshot)
        loaded = {name: load_final_model(name, device) for name in NEURAL}
        models = {name: value[0] for name, value in loaded.items()}
        identities = {name: value[1] for name, value in loaded.items()}
        threshold = _threshold(puzzle_metadata("train"))
        protocol = locked_protocol(
            directory, frozen_design(device, identities, threshold), snapshot
        )
        digest = identity_digest(protocol)
        validation_path = directory / "validation_verified.json"
        if not validation_path.exists():
            write_json(validation_path, verify_validation(models, protocol, device))
        validation = read_json(validation_path)
        if (
            validation["protocol_sha256"] != digest
            or validation["models"]["v2d"]["rollout"]["solved"] != 360
        ):
            raise ValueError("Saved validation belongs to a different protocol or model")
        print("Verified v1.0 validation solves for V1 201, V2-B 352, and V2-D 360.", flush=True)
        if validation_only:
            return
        design = protocol["design"]
        puzzles = public_puzzles(DATASET, "test")
        loader = held_out_loader(DATASET, "test")
        if (
            Counter(str(p.size) for p in puzzles.values()) != QUOTAS
            or len(loader.dataset) != design["expected_states"]
        ):
            raise ValueError("Reserved benchmark coverage differs")
        for name, model in models.items():
            _capture_file(
                directory / f"test_states_{name}.json",
                digest,
                lambda name=name, model=model: record_states({name: model}, loader, device)[name],
            )
            _capture_file(
                directory / f"test_rollouts_{name}.json",
                digest,
                lambda name=name, model=model: record_rollouts(
                    {name: model}, puzzles, device, design["warmups_per_size"]
                )[name],
            )
        for policy in BASELINES:
            _capture_file(
                directory / f"test_trials_{policy}.json",
                digest,
                functools.partial(
                    record_baseline,
                    puzzles,
                    policy,
                    design["seed"],
                    design["randomized_trials_per_puzzle"],
                ),
            )
        verify_frozen(models, identities)
        if original_snapshot() != snapshot:
            raise ValueError("An original artifact changed during evaluation")
        write_json(
            directory / "capture_verified.json",
            {
                "protocol_sha256": digest,
                "original_files_verified": len(snapshot),
                "checkpoint_integrity": identities,
                "model_parameters_unchanged": True,
            },
        )
