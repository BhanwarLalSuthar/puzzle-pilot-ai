"""Reload and verify each supervised checkpoint on validation only."""

import argparse
import json
import sys
from math import isclose
from pathlib import Path


def check_metrics(actual: dict, expected: dict, path: str = "") -> None:
    """Check counts and outcomes exactly, with FP32 tolerance for metric means."""
    if actual.keys() != expected.keys():
        raise ValueError(f"Metric fields differ at {path}")
    for key, value in actual.items():
        other = expected[key]
        field = f"{path}/{key}"
        if isinstance(value, dict):
            check_metrics(value, other, field)
        elif type(value) is float and type(other) is float:
            if not isclose(value, other, abs_tol=1e-6, rel_tol=1e-5):
                raise ValueError(f"Checkpoint metric mismatch at {field}: {value} vs {other}")
        elif value != other:
            raise ValueError(f"Checkpoint metric mismatch at {field}: {value} vs {other}")


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.training.checkpoint import load_checkpoint
    from puzzle_pilot.training.experiment import configure
    from puzzle_pilot.training.experiment_config import ExperimentConfig
    from puzzle_pilot.training.run_files import write_json
    from puzzle_pilot.training.trainer import Validation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    directory = args.run
    config = ExperimentConfig.load(directory / "config.json")
    configure(config.training.seed, "cuda")
    validation = Validation.from_config(config)
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    if not summary["stop_reason"]:
        raise ValueError("Checkpoint verification requires a completed experiment")
    history = {
        record["epoch"]: record
        for line in (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if (record := json.loads(line))
    }
    roles = {"initial": 0, **summary["best_epochs"], "last": summary["completed_epochs"]}
    report = {}
    for role, epoch in roles.items():
        saved = load_checkpoint(
            directory / "checkpoints" / f"{role}.pt",
            dataset_fingerprint=config.dataset_fingerprint,
            expected_model_config=config.model,
            map_location="cuda",
        )
        expected = history[epoch]
        if (
            saved.purpose != f"{directory.name}/{role}"
            or saved.experiment_state["completed_epoch"] != epoch
            or saved.global_step != expected["global_step"]
            or saved.config != config.training
        ):
            raise ValueError(f"Unexpected checkpoint identity for {role}")
        metrics = validation.evaluate(saved.model, "cuda")
        rollout = validation.rollout(saved.model, "cuda")
        check_metrics(metrics, expected["validation"], f"{role}/validation")
        check_metrics(rollout, expected["rollout"], f"{role}/rollout")
        report[role] = {
            "epoch": epoch,
            "global_step": saved.global_step,
            "validation": metrics,
            "rollout": rollout,
        }
        solved = rollout["overall"]["solved"]
        puzzles = rollout["overall"]["distinct_puzzles"]
        print(
            f"{role} | epoch {epoch} | KL {metrics['all']['kl_divergence']:.8f} | "
            f"top-1 {metrics['all']['top1_accuracy']:.2%} | solved {solved}/{puzzles} | verified"
        )
    write_json(directory / "checkpoint_evaluation.json", report)


if __name__ == "__main__":
    main()
