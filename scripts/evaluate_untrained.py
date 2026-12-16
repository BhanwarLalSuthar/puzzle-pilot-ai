"""Compare randomly initialized greedy policies with the validation baselines."""

import argparse
import json
import sys
from pathlib import Path

import torch


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.metrics import evaluate_actions, evaluate_rollouts
    from puzzle_pilot.evaluation.untrained_policy import evaluate_untrained
    from puzzle_pilot.models import PolicyConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument("--config", type=Path, default=Path("configs/models/puzzlepilot_v1.json"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = evaluate_untrained(
        args.dataset,
        PolicyConfig.load(args.config),
        tuple(args.seeds),
        device=args.device,
    )
    baseline = evaluate_actions(args.dataset, "validation")
    rollouts = evaluate_rollouts(args.dataset)
    if args.json:
        print(
            json.dumps(
                report | {"baseline_actions": baseline, "baseline_rollouts": rollouts}, indent=2
            )
        )
        return
    print(
        f"Randomly initialized, untrained policies. Validation on {args.device}. "
        f"{report['samples']} states and {report['puzzles']} distinct puzzles per seed."
    )
    for seed, run in report["per_seed"].items():
        print(f"Seed {seed}:")
        for group, score in run["actions"].items():
            accuracy = f"{score['accuracy']:.2%}" if score["samples"] else "n/a"
            print(f"  {group}: {accuracy} (n={score['samples']})")
        print(
            f"  Solved {run['rollout']['solve_rate']:.2%}; "
            f"invalid actions {run['action_invalid_rate']:.2%}; "
            f"episodes with invalid actions {run['rollout']['invalid_action_rate']:.2%}"
        )
        for size, row in run["actions_by_size"].items():
            episodes = run["rollouts_by_size"][size]
            print(
                f"  {size}x{size}: {row['accuracy']:.2%} action (n={row['samples']}), "
                f"{episodes['solve_rate']:.2%} solved (n={episodes['episodes']})"
            )
    print("Initialization seed mean and sample SD:")
    for name, row in report["seed_summary"].items():
        center = f"{row['mean']:.2%}" if row["mean"] is not None else "n/a"
        spread = f"{row['sd']:.2%}" if row["sd"] is not None else "n/a"
        print(f"  {name}: {center}, SD {spread}")
    print("95% puzzle bootstrap intervals (2,000 draws stratified by size, across seeds):")
    for key, (lower, upper) in report["puzzle_bootstrap_95"].items():
        print(f"  {key}: [{lower:.2%}, {upper:.2%}]")
    print("Validation non-neural baselines:")
    for name, scores in baseline.items():
        episodes = rollouts[name]["overall"]
        print(
            f"  {name}: {scores['overall']['accuracy']:.2%} action, "
            f"{episodes['solve_rate']:.2%} solved"
        )


if __name__ == "__main__":
    main()
