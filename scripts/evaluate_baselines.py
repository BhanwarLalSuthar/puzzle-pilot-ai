"""Evaluate observable placement baselines on train and validation only."""

import argparse
import json
import sys
from pathlib import Path


def _format(score: dict) -> str:
    return f"{score['accuracy']:.2%} (n={score['samples']})" if score["samples"] else "n=0"


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from puzzle_pilot.evaluation.metrics import evaluate_actions, evaluate_rollouts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/v0.1"))
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    action_results = {
        split: evaluate_actions(args.dataset, split) for split in ("train", "validation")
    }
    rollout_results = evaluate_rollouts(args.dataset, trials=args.trials, seed=args.seed)
    if args.json:
        print(
            json.dumps(
                {"actions": action_results, "validation_rollouts": rollout_results}, indent=2
            )
        )
        return
    for split, report in action_results.items():
        print(f"\n{split} exact expected action correctness")
        for policy, scores in report.items():
            print(
                f"{policy}: all {_format(scores['overall'])}, "
                f"nontrivial {_format(scores['nontrivial'])}, empty {_format(scores['empty'])}, "
                f"size macro {scores['macro_size_accuracy']:.2%}"
            )
            for group in ("by_size", "by_depth", "by_singletons"):
                print(
                    f"  {group}: "
                    + " | ".join(f"{key}: {_format(score)}" for key, score in scores[group].items())
                )
    print(
        f"\nValidation rollouts: seed {args.seed}, "
        f"{args.trials} trials/puzzle for randomized rules."
    )
    for policy, results in rollout_results.items():
        for size, row in [("all", results["overall"]), *results["by_size"].items()]:
            print(
                f"{policy}/{size}: {row['distinct_puzzles']} puzzles, {row['episodes']} episodes, "
                f"solved {row['solve_rate']:.2%}, dead end {row['dead_end_rate']:.2%}, "
                f"invalid {row['invalid_action_rate']:.2%}, moves {row['mean_moves']:.2f}, "
                f"ms/episode {row['mean_seconds'] * 1000:.3f}"
            )


if __name__ == "__main__":
    main()
