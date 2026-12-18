"""Matched development schedules for reward analysis and frozen-policy parity."""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pvariance

import numpy as np

from puzzle_pilot.data.integrity import sha256_file
from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.evaluation.held_out_run import model_fingerprint
from puzzle_pilot.evaluation.inference_artifact import ARTIFACT, load_artifact
from puzzle_pilot.models import PolicyConfig, PuzzlePolicyNetwork

from .collector import DEFAULT_ENVS, DEFAULT_HORIZON, DEFAULT_SEED, RolloutCollector, Transition
from .environment import PuzzlePilotEnv
from .policies import PolicyIdentity, RolloutPolicy
from .puzzle_source import PuzzleSource
from .vector_env import PuzzleVectorEnv

OUTPUT = Path("experiments/phase7b")
POLICIES = ("uniform", "random_net", "v2d_stochastic", "v2d_greedy")
PORTABLE_SHA = "0d58688bc926d215df892a24ab1c65063e5c9f6cb6cade3e7e74938188d058be"
DISCOUNTS = (1.0, 0.99, 0.95)


def frozen_model(device: str) -> PuzzlePolicyNetwork:
    if sha256_file(ARTIFACT / "model.pt") != PORTABLE_SHA:
        raise ValueError("The portable V2-D export differs from Phase 6D")
    return load_artifact(ARTIFACT, device)


def make_policy(name: str, *, seed: int, model=None, device: str = "cpu") -> RolloutPolicy:
    if name == "uniform":
        return RolloutPolicy(PolicyIdentity(name, "uniform-legal-v1", True), seed=seed)
    if name not in POLICIES or model is None:
        raise ValueError("Unknown or incomplete rollout policy")
    return RolloutPolicy(
        PolicyIdentity(name, model_fingerprint(model), name != "v2d_greedy"),
        model=model,
        device=device,
        seed=seed,
    )


def random_model(device: str) -> PuzzlePolicyNetwork:
    return (
        PuzzlePolicyNetwork(PolicyConfig(seed=DEFAULT_SEED)).to(device).eval().requires_grad_(False)
    )


def make_collector(
    source: PuzzleSource,
    policy: RolloutPolicy,
    num_envs: int = DEFAULT_ENVS,
    seed: int = DEFAULT_SEED,
) -> RolloutCollector:
    vector = PuzzleVectorEnv(
        [PuzzlePilotEnv(source.size, source=source) for _ in range(num_envs)], seed=seed
    )
    return RolloutCollector(vector, policy)


def matched_schedule(source: PuzzleSource, count: int, seed: int) -> list[int]:
    """Draw permutation cycles so small inventories repeat evenly."""
    rng = np.random.default_rng(seed)
    indices = source.puzzle_indices
    return [
        int(index)
        for _ in range((count + len(indices) - 1) // len(indices))
        for index in rng.permutation(indices)
    ][:count]


def scheduled_collection(
    collector: RolloutCollector,
    schedule: Sequence[int],
    *,
    horizon: int = DEFAULT_HORIZON,
    on_step: Callable[[Transition, dict[int, int]], None] | None = None,
    details: bool = False,
) -> dict:
    """Start every indexed episode exactly once, with no filler at the tail."""
    if not schedule or horizon < 1 or collector.metrics.episodes:
        raise ValueError("Use a fresh collector and a nonempty episode schedule")
    width = collector.vector.num_envs
    active = {slot: slot for slot in range(min(width, len(schedule)))}
    collector.reset_slots(tuple(active), puzzle_indices={slot: schedule[slot] for slot in active})
    completed = {}
    windows: list[bool] = []
    ticks = 0
    while active:
        step = collector.advance(tuple(active), details=details)
        if ticks % horizon == 0:
            windows.append(False)
        ticks += 1
        if on_step is not None:
            on_step(step, active)
        reset = {}
        for slot, episode in zip(
            step.completed_slots,
            collector.metrics.episodes[-len(step.completed_slots) :]
            if step.completed_slots
            else (),
            strict=True,
        ):
            position = active.pop(slot)
            completed[position] = asdict(episode) | {"puzzle_index": schedule[position]}
            windows[-1] |= episode.solved
            if position + width < len(schedule):
                active[slot] = position + width
                reset[slot] = schedule[position + width]
        if reset:
            collector.reset_slots(tuple(reset), puzzle_indices=reset)
    collector.vector.close()
    return {
        "episodes": [completed[i] for i in range(len(schedule))],
        "metrics": collector.metrics.summary(),
        "batch_successes": windows,
        "vector_steps": ticks,
        "window_horizon": horizon,
    }


def reward_summary(result: dict) -> dict:
    """Reduce only completed natural trajectories with the default sparse rewards."""
    rows = result["episodes"]
    windows = result["batch_successes"]
    successes = [i for i, e in enumerate(rows, 1) if e["end_reason"] == "solved"]
    if (
        not rows
        or not windows
        or any(
            e["total_reward"] != (1.0 if e["end_reason"] == "solved" else -1.0)
            or e["end_reason"] not in ("solved", "dead_end", "illegal_action")
            for e in rows
        )
    ):
        raise ValueError("Reward sparsity analysis requires complete natural sparse episodes")
    episode_metrics = result["metrics"]["episodes"]
    if not np.isclose(episode_metrics["mean_return"], 2 * episode_metrics["solve_rate"] - 1):
        raise ValueError("Episode returns and solve rate disagree")
    successful_steps = sum(rows[i - 1]["length"] for i in successes)
    transitions = result["metrics"]["transitions"]["count"]
    return {
        "distinct_puzzles": len({e["puzzle_index"] for e in rows}),
        "failures": len(rows) - len(successes),
        "first_success_episode": successes[0] if successes else None,
        "longest_success_free_run": max(
            right - left - 1
            for left, right in zip([0, *successes], [*successes, len(rows) + 1], strict=True)
        ),
        "rollout_batches": len(windows),
        "fraction_batches_with_success": mean(windows),
        "positive_terminal_return_rate": len(successes) / len(rows),
        "positive_monte_carlo_trajectory_rate": len(successes) / len(rows),
        "successful_transition_fraction": successful_steps / transitions,
        "episode_return_variance": pvariance(e["total_reward"] for e in rows),
        "transition_mc_return_variance": 4
        * (successful_steps / transitions)
        * (1 - successful_steps / transitions),
        "length_counts": dict(sorted(Counter(e["length"] for e in rows).items())),
        "return_counts": dict(sorted(Counter(e["total_reward"] for e in rows).items())),
        "first_state_return": {
            str(gamma): {
                outcome: mean(group)
                if (
                    group := [
                        e["total_reward"] * gamma ** (e["length"] - 1)
                        for e in rows
                        if (e["total_reward"] > 0) == (outcome == "solved")
                    ]
                )
                else None
                for outcome in ("solved", "failed")
            }
            for gamma in DISCOUNTS
        },
    }


class RepresentativeEpisodes:
    """Capture actual decision distributions and retain one path per observed outcome."""

    def __init__(self, source: PuzzleSource, schedule: list[int]) -> None:
        self.source = source
        self.schedule = schedule
        self.traces: dict[str, dict] = {}
        self._active: dict[int, list[dict]] = {}

    def __call__(self, transition: Transition, schedule_positions: dict[int, int]) -> None:
        probabilities = transition.policy.probabilities.tolist()
        actions = transition.policy.actions.tolist()
        for row, slot in enumerate(transition.slots):
            outcome = transition.after.next.infos[row]["end_reason"]
            start = transition.before.features[row]
            action = actions[row]
            step = {
                "placed": np.flatnonzero(start[0]).tolist(),
                "legal": np.flatnonzero(transition.before.masks[row]).tolist(),
                "selected": action,
                "probabilities": probabilities[row],
                "reward": float(transition.after.rewards[row]),
                "status": "IN_PROGRESS",
            }
            path = self._active.setdefault(slot, [])
            path.append(step)
            if outcome is not None:
                puzzle_index = self.schedule[schedule_positions[slot]]
                if outcome not in self.traces:
                    board = self.source.empty_board(puzzle_index)
                    self.traces[outcome] = {
                        "puzzle_index": puzzle_index,
                        "size": board.size,
                        "regions": board.regions.tolist(),
                        "first_error": None,
                        "reference": [],
                        "status": transition.after.next.infos[row]["board_status"],
                        "steps": [
                            *path,
                            {
                                "placed": np.flatnonzero(
                                    transition.after.next.features[row, 0]
                                ).tolist(),
                                "legal": np.flatnonzero(transition.after.next.masks[row]).tolist(),
                                "selected": None,
                                "probabilities": None,
                                "reward": None,
                                "status": transition.after.next.infos[row]["board_status"],
                            },
                        ],
                        "return": sum(item["reward"] for item in path),
                    }
                del self._active[slot]


def sampling_seed(name: str, size: int) -> int:
    return derive_seed(DEFAULT_SEED, "phase7b-policy", name, size) % (2**63)
