"""Verify initialized weights, full validation parity and untrained critic diagnostics."""

import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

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
from puzzle_pilot.rl.actor_critic_checkpoints import (
    restore_actor_critic,
    save_actor_critic,
    synchronize_weights,
    transfer_actor,
)
from puzzle_pilot.rl.actor_critic_diagnostics import (
    OUTPUT,
    SEED,
    actor_critic_config,
    diagnostic_gradients,
    value_diagnostics,
)
from puzzle_pilot.rl.actor_critic_policy import ActorCriticRolloutPolicy
from puzzle_pilot.rl.collector import Transition
from puzzle_pilot.rl.diagnostics import frozen_model, make_collector, scheduled_collection
from puzzle_pilot.rl.distributions import MaskedCategorical
from puzzle_pilot.rl.puzzle_source import DEVELOPMENT_DATASET, SIZES, PuzzleSource
from puzzle_pilot.rl.returns import discounted_returns
from puzzle_pilot.training.experiment import configure
from puzzle_pilot.training.run_files import write_json

FP32_CUDA = {"atol": 1e-6, "rtol": 1e-5}
CROSS_DEVICE = {"atol": 5e-5, "rtol": 1e-5}
EXACT = {"atol": 0, "rtol": 0}


def validation_inputs(size: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    source = PuzzleSource.from_dataset(size, "validation")
    features, masks = [], []
    for index in source.puzzle_indices[:8]:
        board = source.empty_board(index)
        features.append(encode_state(board))
        masks.append(board.get_action_mask())
        board.place_queen(*decode_action(int(np.flatnonzero(masks[-1])[0]), size))
        features.append(encode_state(board))
        masks.append(board.get_action_mask())
    return torch.from_numpy(np.stack(features)).to(device), torch.from_numpy(np.stack(masks)).to(
        device
    )


@torch.inference_mode()
def input_parity(reference, ac, device: str) -> dict:
    paired = {}
    tolerance = EXACT if device == "cpu" else FP32_CUDA
    for size in SIZES:
        features, masks = validation_inputs(size, device)
        old_logits = reference(features)
        new_logits, values = ac(features)
        old = MaskedCategorical(old_logits, masks)
        new = MaskedCategorical(new_logits, masks)
        sampled = new.sample(torch.Generator(device=device).manual_seed(SEED))
        errors = {}
        for key, a, b in (
            ("logits", old_logits, new_logits),
            ("probabilities", old.probabilities, new.probabilities),
            ("selected_log_probs", old.log_prob(sampled), new.log_prob(sampled)),
        ):
            torch.testing.assert_close(a, b, **tolerance)
            errors[key] = (a - b).abs().max().item()
        torch.testing.assert_close(old.greedy(), ac.greedy_actions(features, masks), **EXACT)
        torch.testing.assert_close(old.greedy(), new.greedy(), **EXACT)
        if not bool(values.isfinite().all()):
            raise ValueError("Nonfinite initial critic outputs")
        paired[str(size)] = errors | {"boards": len(features), "greedy_matches": len(features)}
    return paired


@torch.inference_mode()
def validation_size(reference, model, archived: dict, size: int, device: str) -> dict:
    source = PuzzleSource.from_dataset(size, "validation")
    schedule = list(source.puzzle_indices)
    boards = [source.empty_board(index) for index in schedule]
    prior = [archived[puzzle_fingerprint(board.regions)] for board in boards]
    policy = ActorCriticRolloutPolicy(model, device=device, stochastic=False)
    maximum = 0.0

    def verify(step: Transition, active: dict[int, int]) -> None:
        nonlocal maximum
        features = torch.from_numpy(step.before.features).to(device)
        masks = torch.from_numpy(step.before.masks).to(device)
        old = reference(features)
        new, values = model(features)
        torch.testing.assert_close(old, new, **FP32_CUDA)
        torch.testing.assert_close(values.cpu(), step.policy.values, **FP32_CUDA)
        maximum = max(maximum, (old - new).abs().max().item())
        expected = MaskedCategorical(old, masks).greedy().cpu()
        torch.testing.assert_close(expected, step.policy.actions, **EXACT)
        for row, slot in enumerate(step.slots):
            i = active[slot]
            board, archive = boards[i], prior[i]
            depth = board.queen_count
            proposed = step.policy.actions[row].item()
            if proposed != archive["actions"][depth]:
                scalar = model.greedy_actions(features[row : row + 1], masks[row : row + 1]).item()
                raise ValueError(
                    f"Validation action differs for {schedule[i]} at depth {depth}. "
                    f"Batched {proposed}, scalar {scalar}, archived {archive['actions'][depth]}"
                )
            np.testing.assert_array_equal(step.before.features[row], encode_state(board))
            np.testing.assert_array_equal(step.before.masks[row], board.get_action_mask())
            board.place_queen(*decode_action(proposed, size))
            np.testing.assert_array_equal(step.after.next.features[row], encode_state(board))
            np.testing.assert_array_equal(step.after.next.masks[row], board.get_action_mask())
            if step.after.completed[row] != (board.queen_count == len(archive["actions"])):
                raise ValueError("Episode boundary differs from the archived actor")
            if step.after.completed[row] and archive["status"] != board.status.value:
                raise ValueError("Terminal board differs from the archived actor")

    collector = make_collector(source, policy)
    raw = scheduled_collection(collector, schedule, on_step=verify)
    return {
        "puzzles": len(schedule),
        "solved": raw["metrics"]["episodes"]["solved"],
        "decisions": raw["metrics"]["transitions"]["count"],
        "max_raw_logit_difference": maximum,
    }


@torch.inference_mode()
def predictions(model, replica, *, cross_device: bool) -> dict:
    source = next(model.parameters()).device
    destination = next(replica.parameters()).device
    features, _ = validation_inputs(8, str(source))
    a, b = model(features), replica(features.to(destination))
    error = {}
    for name, left, right in zip(("logits", "values"), a, b, strict=True):
        torch.testing.assert_close(
            left.cpu(), right.cpu(), **(CROSS_DEVICE if cross_device else EXACT)
        )
        error[name] = (left.cpu() - right.cpu()).abs().max().item()
    return error


def verify_serialization(model, cuda) -> dict:
    path = OUTPUT / "pretrained_actor_untrained_critic.pt"
    version = save_actor_critic(path, model) if not path.exists() else model_fingerprint(model)
    cpu_restored = restore_actor_critic(path).eval()
    cuda_restored = restore_actor_critic(path, "cuda").eval()
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        from_cuda = Path(tmp) / "cuda_source.pt"
        save_actor_critic(from_cuda, cuda)
        cuda_to_cpu = restore_actor_critic(from_cuda).eval()
        reverse = predictions(model, cuda_to_cpu, cross_device=False)
    replica = restore_actor_critic(path).eval()
    synced = synchronize_weights(replica, cuda)
    if synced != version or model_fingerprint(cpu_restored) != version:
        raise ValueError("Synchronization or restoration changed the policy version")
    return {
        "checkpoint": path.as_posix(),
        "checkpoint_sha256": sha256_file(path),
        "policy_version": version,
        "cpu_restore": predictions(model, cpu_restored, cross_device=False),
        "cpu_to_cuda_restore": predictions(cuda, cuda_restored, cross_device=False),
        "cuda_to_cpu_restore": reverse,
        "cuda_source_vs_cpu_replica": predictions(cuda, replica, cross_device=True),
        "cross_device_tolerance": CROSS_DEVICE,
    }


def verify_bootstrap_targets() -> dict:
    """Record independent one-step targets for both natural and live boundaries."""
    rewards = torch.tensor([[1.0, -1.0, 0.0, 0.0]], dtype=torch.float64)
    terminated = torch.tensor([[True, True, False, False]])
    truncated = torch.tensor([[False, False, True, False]])
    target = discounted_returns(
        rewards,
        terminated,
        truncated,
        gamma=0.9,
        truncation_values=rewards.new_tensor([[0.0, 0.0, 0.8, 0.0]]),
        horizon_values=rewards.new_tensor([0.0, 0.0, 0.0, -0.4]),
    )
    torch.testing.assert_close(target, rewards.new_tensor([[1.0, -1.0, 0.72, -0.36]]))
    return dict(
        zip(("solve", "dead_end", "truncated", "live_horizon"), target[0].tolist(), strict=True)
    )


def main() -> None:
    configure(SEED, "cuda")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    before = sha256_file(ARTIFACT / "model.pt")
    reference = frozen_model("cpu")
    reference_hash = model_fingerprint(reference)
    config = actor_critic_config()
    model = transfer_actor(reference, config).eval()
    expected = model_fingerprint(model)
    source_params, actor_params = reference.state_dict(), model.actor.state_dict()
    if source_params.keys() != actor_params.keys() or any(
        not torch.equal(value, actor_params[name])
        or value.data_ptr() == actor_params[name].data_ptr()
        for name, value in source_params.items()
    ):
        raise ValueError("Actor transfer requires equal tensors and independent storage")
    cpu_comparison = input_parity(reference, model, "cpu")
    gradients = diagnostic_gradients(model, *validation_inputs(6, "cpu"))
    cuda_reference = frozen_model("cuda")
    cuda_model = transfer_actor(reference, config).to("cuda").eval()
    cuda_comparison = input_parity(cuda_reference, cuda_model, "cuda")
    gradients_cuda = diagnostic_gradients(cuda_model, *validation_inputs(6, "cuda"))
    archive = read_json(Path("experiments/phase6c/validation_outcomes.json"))["d"]["42"]
    by_size = {}
    for size in SIZES:
        outcome = validation_size(cuda_reference, cuda_model, archive, size, "cuda")
        by_size[str(size)] = outcome
        print(
            f"{size}x{size}: {outcome['solved']}/{outcome['puzzles']} validation solves.",
            flush=True,
        )
    totals = {
        key: sum(row[key] for row in by_size.values()) for key in ("puzzles", "solved", "decisions")
    }
    if totals != {"puzzles": 500, "solved": 360, "decisions": 3164}:
        raise ValueError(f"Actor-Critic validation parity failed: {totals}")
    diagnostics = value_diagnostics(model, "cpu")
    serialization = verify_serialization(model, cuda_model)
    collector = make_collector(
        PuzzleSource.from_dataset(6, "train"), ActorCriticRolloutPolicy(model, device="cpu")
    )
    buffer = collector.collect()
    values = buffer.tensors()
    result = buffer.returns()
    collector.vector.close()
    if buffer.policy.version != expected or not bool(result.isfinite().all()):
        raise ValueError("Rollout values or policy identity failed")
    after = sha256_file(ARTIFACT / "model.pt")
    if (
        after != before
        or reference_hash != model_fingerprint(reference)
        or any(model_fingerprint(candidate) != expected for candidate in (model, cuda_model))
    ):
        raise ValueError("Model tensors or portable source changed")
    out = {
        "command": [sys.executable, *sys.argv],
        "git_revision": subprocess.check_output(("git", "rev-parse", "HEAD"), text=True).strip(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "dataset_fingerprint": read_json(DEVELOPMENT_DATASET / "manifest.json")[
            "semantic_fingerprint"
        ],
        "config": read_json(Path("configs/models/actor_critic_v1.json")),
        "parameters": model.parameter_counts(),
        "parameter_bytes": model.parameter_bytes(),
        "source_file_sha256_before": before,
        "source_file_sha256_after": after,
        "source_actor_tensors": len(source_params),
        "source_actor_fingerprint": reference_hash,
        "actor_transfer": {
            "cpu": cpu_comparison,
            "cuda": cuda_comparison,
            "cuda_tolerance": FP32_CUDA,
        },
        "gradient_norms": {"cpu": gradients, "cuda": gradients_cuda},
        "bootstrap_targets_gamma_0_9": verify_bootstrap_targets(),
        "validation": totals | {"dataset": "v1.0 validation", "by_size": by_size},
        "untrained_critic": diagnostics,
        "serialization": serialization,
        "rollout": {
            "shape": list(values["values"].shape),
            "next_values_shape": list(values["next_values"].shape),
            "transitions": values["values"].numel(),
            "buffer_bytes": buffer.tensor_bytes,
            "policy_version": buffer.policy.version,
            "completed_episodes": len(collector.metrics.episodes),
        },
    }
    write_json(OUTPUT / "verification.json", out)
    print(out["validation"], diagnostics["all"], out["rollout"], flush=True)


if __name__ == "__main__":
    main()
