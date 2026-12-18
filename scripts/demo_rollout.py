"""Demonstrate an exact 2,048-transition rollout and frozen validation parity."""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import decode_action
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.rl.collector import DEFAULT_ENVS, DEFAULT_HORIZON, DEFAULT_SEED, Transition
from puzzle_pilot.rl.diagnostics import (
    OUTPUT,
    frozen_model,
    make_collector,
    make_policy,
    sampling_seed,
    scheduled_collection,
)
from puzzle_pilot.rl.puzzle_source import SIZES, PuzzleSource
from puzzle_pilot.rl.returns import discounted_returns
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json


def demo() -> dict:
    source = PuzzleSource.from_dataset(6, "train")
    collector = make_collector(source, make_policy("uniform", seed=DEFAULT_SEED))
    buffer = collector.collect()
    collector.vector.close()
    summary = collector.metrics.summary()
    assert summary["transitions"]["count"] == DEFAULT_ENVS * DEFAULT_HORIZON
    rewards = torch.tensor([[0.0], [0.0], [0.0], [1.0]])
    terminal = torch.tensor([[False], [False], [False], [True]])
    example = discounted_returns(rewards, terminal, torch.zeros_like(terminal), gamma=0.99)
    print(f"Collected {summary['transitions']['count']} real transitions.", flush=True)
    print(f"Gamma 0.99 solution example {example.flatten().tolist()}", flush=True)
    return summary | {
        "buffer_bytes": buffer.tensor_bytes,
        "gamma_099_example": example.flatten().tolist(),
    }


def validate_size(size: int, device: str, model, prior: dict, mismatches: list) -> dict:
    source = PuzzleSource.from_dataset(size, "validation")
    schedule = list(source.puzzle_indices)
    boards = [source.empty_board(index) for index in schedule]
    archives = [prior[puzzle_fingerprint(board.regions)] for board in boards]
    compared = Counter()
    policy = make_policy(
        "v2d_greedy", model=model, device=device, seed=sampling_seed("v2d_greedy", size)
    )

    def compare(step: Transition, positions: dict[int, int]) -> None:
        for row, slot in enumerate(step.slots):
            number = positions[slot]
            board, archived = boards[number], archives[number]
            depth = step.before.infos[row]["queen_count"]
            if number in compared or depth >= len(archived["actions"]):
                continue
            proposed = step.policy.actions[row].item()
            expected = archived["actions"][depth]
            if proposed != expected:
                scalar = policy(
                    step.before.features[row : row + 1], step.before.masks[row : row + 1]
                ).actions.item()
                mismatches.append(
                    {
                        "puzzle": schedule[number],
                        "size": size,
                        "depth": depth,
                        "batched_action": proposed,
                        "scalar_action": scalar,
                        "archived_action": expected,
                    }
                )
                compared[number] += 1
                continue
            np.testing.assert_array_equal(step.before.features[row], encode_state(board))
            np.testing.assert_array_equal(step.before.masks[row], board.get_action_mask())
            board.place_queen(*decode_action(proposed, size))
            np.testing.assert_array_equal(step.after.next.features[row], encode_state(board))
            np.testing.assert_array_equal(step.after.next.masks[row], board.get_action_mask())
            if step.after.completed[row] and archived["status"] != board.status.value:
                raise ValueError("Validation terminal status differs")

    collector = make_collector(source, policy)
    raw = scheduled_collection(collector, schedule, on_step=compare)
    solved = raw["metrics"]["episodes"]["solved"]
    return {
        "solved": solved,
        "puzzles": len(schedule),
        "decisions": raw["metrics"]["transitions"]["count"],
        "paths_with_mismatch": len(compared),
    }


def validate(device: str) -> dict:
    """Run the frozen batched policy and compare every archived decision and board."""
    prior = read_json(Path("experiments/phase6c/validation_outcomes.json"))["d"]["42"]
    reference = read_json(Path("experiments/phase7a/verification.json"))["frozen_model"]
    before = sha256_file(ARTIFACT / "model.pt")
    model = frozen_model(device)
    digest = model_fingerprint(model)
    mismatches = []
    counts = {}
    for size in SIZES:
        result = validate_size(size, device, model, prior, mismatches)
        counts[str(size)] = result
        print(f"Frozen V2-D {size}x{size}: {result['solved']}/{result['puzzles']}.", flush=True)
    after = sha256_file(ARTIFACT / "model.pt")
    if before != after or digest != model_fingerprint(model):
        raise ValueError("Frozen model changed")
    out = {
        "device": device,
        "dataset": "v1.0 validation",
        "model_before_sha256": before,
        "model_after_sha256": after,
        "tensor_sha256": digest,
        "solved": sum(x["solved"] for x in counts.values()),
        "puzzles": len(prior),
        "decisions": sum(x["decisions"] for x in counts.values()),
        "by_size": counts,
        "mismatches": mismatches,
    }
    write_json(OUTPUT / "validation.json", out)
    if mismatches or (out["solved"], out["decisions"]) != (
        reference["solved"],
        reference["actions_matched"],
    ):
        raise ValueError(
            "Batched validation differs. See saved scalar comparison and action diagnostics"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    configure(DEFAULT_SEED, args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "demo.json", demo() | {"command": [sys.executable, *sys.argv]})
    result = validate(args.device)
    print(
        f"Validation matched {result['solved']}/{result['puzzles']} "
        f"and {result['decisions']} actions."
    )


if __name__ == "__main__":
    main()
