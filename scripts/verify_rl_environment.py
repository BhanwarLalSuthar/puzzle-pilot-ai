"""Run Gymnasium's checker and reproduce frozen V2-D validation trajectories."""

import argparse
import platform
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gymnasium as gym
import numpy as np
import torch
from gymnasium.envs.registration import EnvSpec
from gymnasium.utils.env_checker import check_env

from puzzle_pilot.data.encoding import encode_state
from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.storage import read_json
from puzzle_pilot.environment import decode_action
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, load_artifact
from puzzle_pilot.generation.canonical import puzzle_fingerprint
from puzzle_pilot.models import greedy_action, mask_logits
from puzzle_pilot.rl import PuzzlePilotEnv, PuzzleSource
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, SIZES
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

OUTPUT = Path("experiments/phase7a")
ARCHIVE = Path("experiments/phase6c/validation_outcomes.json")
MODEL_SHA256 = "0d58688bc926d215df892a24ab1c65063e5c9f6cb6cade3e7e74938188d058be"
EXPECTED = {4: (40, 37), 5: (60, 55), 6: (100, 86), 7: (150, 102), 8: (150, 80)}


def verify_gymnasium() -> list[int]:
    """Run all official checks, including alternate render mode and close checks."""
    for size in SIZES:
        spec = EnvSpec("PuzzlePilot-v0", PuzzlePilotEnv, kwargs={"board_size": size})
        env = gym.make(spec)
        check_env(env.unwrapped)
        env.close()
        print(f"Gymnasium checker passed for {size}x{size}.", flush=True)
    return list(SIZES)


def verify_trace(
    env: PuzzlePilotEnv,
    source: PuzzleSource,
    index: int,
    archived: dict,
    select: Callable[[np.ndarray, np.ndarray], tuple[int, float | None]],
) -> int:
    """Verify the archived decisions against live inference and a separate engine board."""
    board = source.empty_board(index)
    observation, info = env.reset(options={"puzzle_index": index})
    for depth, expected in enumerate([*archived["actions"], None]):
        np.testing.assert_array_equal(observation, encode_state(board))
        mask = board.get_action_mask()
        np.testing.assert_array_equal(info["action_mask"], mask)
        np.testing.assert_array_equal(env.action_masks(), mask)
        if info["board_status"] != board.status.value or info["queen_count"] != depth:
            raise ValueError(f"Board state parity failed for puzzle {index} at depth {depth}")
        if expected is None:
            if mask.any() or info["board_status"] != archived["status"]:
                raise ValueError(f"Terminal status differs for validation puzzle {index}")
            return depth
        action, gap = select(observation, mask)
        if action != expected:
            raise ValueError(
                f"Decision mismatch for puzzle {index}, depth {depth}: "
                f"portable action {action}, archived action {expected}, top-two logit gap {gap}"
            )
        observation, _, terminated, truncated, info = env.step(action)
        board.place_queen(*decode_action(expected, board.size))
        if (
            not info["last_action_legal"]
            or truncated
            or terminated != (depth + 1 == len(archived["actions"]))
        ):
            raise ValueError(f"Episode boundary differs for validation puzzle {index}")
    raise RuntimeError("Missing terminal state comparison")


@torch.inference_mode()
def verify_v2d(device: str) -> dict:
    """Run batch-one greedy inference on each archived v1.0 validation puzzle."""
    configure(42, device)
    model_file = ARTIFACT / "model.pt"
    before = sha256_file(model_file)
    if before != MODEL_SHA256:
        raise ValueError("Portable V2-D file differs from the frozen Phase 6D export")
    model = load_artifact(ARTIFACT, device)
    tensor_hash = model_fingerprint(model)
    archived = read_json(ARCHIVE)["d"]["42"]
    visited = set()
    results = {}

    def select(observation: np.ndarray, mask: np.ndarray) -> tuple[int, float | None]:
        inputs = torch.from_numpy(observation)[None].to(device)
        legal = torch.from_numpy(mask)[None].to(device)
        logits = model(inputs)
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite V2-D validation logits")
        action = int(greedy_action(logits, legal).item())
        if int(mask.sum()) < 2:
            return action, None
        first, second = mask_logits(logits, legal).topk(2).values[0].tolist()
        return action, first - second

    for size in SIZES:
        source = PuzzleSource.from_dataset(size, "validation")
        env = PuzzlePilotEnv(size, source=source)
        solves, decisions = 0, 0
        for index in source.puzzle_indices:
            key = puzzle_fingerprint(source.empty_board(index).regions)
            if key in visited or key not in archived:
                raise ValueError(f"Duplicate or unfamiliar validation puzzle {index}")
            visited.add(key)
            reference = archived[key]
            decisions += verify_trace(env, source, index, reference, select)
            solves += reference["status"] == "SOLVED"
        env.close()
        count = len(source.puzzle_indices)
        if (count, solves) != EXPECTED[size]:
            raise ValueError(f"Validation solves differ at board size {size}")
        results[str(size)] = {"puzzles": count, "solved": solves, "decisions": decisions}
        print(f"V2-D {size}x{size}: {solves}/{count}, {decisions} actions matched.", flush=True)
    after = sha256_file(model_file)
    if visited != archived.keys() or before != after or tensor_hash != model_fingerprint(model):
        raise ValueError("Validation coverage, exported file, or model tensors differ")
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("The portable inference model left frozen evaluation mode")
    return {
        "solved": sum(r["solved"] for r in results.values()),
        "puzzles": len(visited),
        "actions_matched": sum(r["decisions"] for r in results.values()),
        "by_size": results,
        "model_before_sha256": before,
        "model_after_sha256": after,
        "tensor_sha256": tensor_hash,
        "dataset": "v1.0 validation",
        "batch_size": 1,
        "dataset_fingerprint": read_json(DEVELOPMENT_DATASET / "manifest.json")[
            "semantic_fingerprint"
        ],
        "device": device,
        "torch": str(torch.__version__),
        "seed": 42,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    checked = verify_gymnasium()
    result = verify_v2d(args.device)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(
        OUTPUT / "verification.json",
        {
            "command": [sys.executable, *sys.argv],
            "gymnasium": gym.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "environment_checker_passed_sizes": checked,
            "frozen_model": result,
        },
    )
    print(f"Verified frozen V2-D validation result of {result['solved']}/{result['puzzles']}.")


if __name__ == "__main__":
    main()
