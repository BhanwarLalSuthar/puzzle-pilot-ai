"""Frozen schedules, isolated environment buckets, and scratch PPO diagnostics."""

import re
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from statistics import mean, pvariance

import numpy as np
import torch

from puzzle_pilot.data.splitting import derive_seed
from puzzle_pilot.models import ActorCriticConfig, PolicyConfig, PuzzleActorCritic

from .actor_critic_policy import ActorCriticRolloutPolicy
from .collector import RolloutCollector
from .diagnostics import make_collector, scheduled_collection
from .environment import DEFAULT_REWARDS, PuzzlePilotEnv
from .episode_metrics import Episode
from .ppo_config import PPOConfig
from .ppo_trainer import PPOTrainer
from .puzzle_source import DEVELOPMENT_DATASET, SIZES, PuzzleSource
from .rollout_buffer import RolloutBuffer
from .vector_env import PuzzleVectorEnv

ARMS = ("RL-S1", "RL-S2")
SEEDS = (42, 43, 44)
EVALUATIONS = (0, 12, 24, 36, 48, 60)
EVAL_SEEDS = (701, 702, 703)
BOOTSTRAP_SEED = 7101
BOOTSTRAP_DRAWS = 10_000
CYCLES_PER_SIZE = 12


def stream(seed: int, purpose: str, *keys: int) -> int:
    return derive_seed(seed, f"phase7e3-{purpose}", *keys) % 2**63


def schedule(arm: str, seed: int) -> list[int]:
    if arm == "RL-S2":
        return [n for n in SIZES for _ in range(CYCLES_PER_SIZE)]
    if arm != "RL-S1":
        raise ValueError("Unknown scratch PPO condition")
    rng = np.random.default_rng(stream(seed, "schedule"))
    return [int(n) for _ in range(CYCLES_PER_SIZE) for n in rng.permutation(SIZES)]


def config(seed: int) -> PPOConfig:
    return PPOConfig(seed=seed, learning_rate=0.0003, optimization_device="cuda")


def initialize(seed: int) -> PuzzleActorCritic:
    """Build both heads and the shared trunk from constructor initialization alone."""
    return PuzzleActorCritic(
        ActorCriticConfig(
            actor=PolicyConfig(seed=stream(seed, "actor-init")),
            critic_seed=stream(seed, "critic-init"),
        )
    )


def protocol(dataset: str) -> dict:
    return {
        "dataset_fingerprint": dataset,
        "training_split": "train",
        "validation_split": "validation",
        "initialization": "random constructor",
        "critic_only_warmup": False,
        "feature_channels": 10,
        "rewards": asdict(DEFAULT_REWARDS),
        "resume": "reset all buckets with new environment and puzzle streams keyed by cycle",
        "validation_cycles": list(EVALUATIONS),
        "validation_puzzles": 500,
        "endpoint_stochastic_seeds": list(EVAL_SEEDS),
        "high_search_cost": "train nodes_visited 90th percentile, higher quantile",
        "primary": "final overall greedy RL-S2 minus RL-S1 at 122880 transitions",
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": BOOTSTRAP_DRAWS, "stratify": "board size"},
        "runs": {
            arm: {
                str(seed): {
                    "config": asdict(config(seed)),
                    "model_config": asdict(initialize(seed).config),
                    "schedule": schedule(arm, seed),
                    "per_size_transitions": CYCLES_PER_SIZE * config(seed).transitions,
                    "total_transitions": EVALUATIONS[-1] * config(seed).transitions,
                    "streams": {
                        "global": stream(seed, "global"),
                        "actions": stream(seed, "actions"),
                        "shuffle": stream(seed, "shuffle"),
                        "schedule": stream(seed, "schedule"),
                        "by_size": {
                            str(n): {
                                "environment": stream(seed, "environment", n, 0),
                                "puzzles_by_slot": [
                                    stream(seed, "puzzles", n, 0, slot)
                                    for slot in range(config(seed).num_envs)
                                ],
                            }
                            for n in SIZES
                        },
                    },
                }
                for seed in SEEDS
            }
            for arm in ARMS
        },
    }


def training_sources() -> dict[int, PuzzleSource]:
    return {n: PuzzleSource.from_dataset(n, "train") for n in SIZES}


class SizeBuckets:
    """Route one trainer and its synchronized policy through independent live boards."""

    def __init__(
        self, trainer: PPOTrainer, sources: dict[int, PuzzleSource], *, resume_cycle: int = 0
    ) -> None:
        if any(source.split != "train" or source.size != n for n, source in sources.items()):
            raise ValueError("Scratch PPO requires explicitly partitioned training layouts")
        self.trainer = trainer
        trainer.collector.vector.close()
        seed = trainer.config.seed
        self.collectors = {
            n: RolloutCollector(
                PuzzleVectorEnv(
                    [
                        PuzzlePilotEnv(
                            n,
                            source=source,
                            puzzle_seed=stream(seed, "puzzles", n, resume_cycle, i),
                        )
                        for i in range(trainer.config.num_envs)
                    ],
                    seed=stream(seed, "environment", n, resume_cycle),
                ),
                trainer.policy,
            )
            for n, source in sources.items()
        }

    def select(self, size: int) -> RolloutCollector:
        if self.trainer.busy or self.trainer.pending is not None:
            raise RuntimeError("Finish the current rollout before selecting a size")
        collector = self.collectors[size]
        self.trainer.collector = collector
        return collector

    def close(self) -> None:
        for collector in self.collectors.values():
            collector.vector.close()


class SuccessTracker:
    """Keep real action paths across horizons and report the first completion for each size."""

    def __init__(self, history: list[dict]) -> None:
        self.total_episodes = sum(row["episodes"] for row in history)
        self.live: dict[int, dict[int, list[int]]] = {}
        self.first = {
            row["board_size"]: row["first_success"] for row in history if row["first_success"]
        }
        self.per_size = Counter()
        for row in history:
            self.per_size[row["board_size"]] += row["episodes"]

    def observe(self, buffer: RolloutBuffer, episodes: list[Episode], cycle: int) -> dict | None:
        n = buffer.board_size
        self.per_size[n] += len(episodes)
        self.total_episodes += len(episodes)
        if n in self.first:
            return None
        live = self.live.setdefault(n, {})
        flat = buffer.flatten()
        prior = self.total_episodes - len(episodes)
        prior_size = self.per_size[n] - len(episodes)
        for i, (eid, action, end) in enumerate(
            zip(
                flat["episode_ids"].tolist(),
                flat["actions"].tolist(),
                flat["end_reasons"],
                strict=True,
            ),
            1,
        ):
            path = live.setdefault(eid, [])
            path.append(action)
            if end is None:
                continue
            prior += 1
            prior_size += 1
            del live[eid]
            if end == "solved":
                width = buffer.num_envs
                record = {
                    "cycle": cycle,
                    "global_transition": (cycle - 1) * buffer.capacity * width + i,
                    "global_episode": prior,
                    "size_episode": prior_size,
                    "episode_id": eid,
                    "actions_row_major": path,
                }
                self.first[n] = record
                del self.live[n]
                return record
        return None


_METADATA_SPLIT = re.compile(r',"split":"([^"]+)","verified_unique":')
_METADATA_FIELDS = {
    key: re.compile(rf'"{key}":(\d+)')
    for key in ("puzzle_index", "singleton_regions", "nodes_visited")
}


def validation_groups(root=DEVELOPMENT_DATASET) -> tuple[float, dict[int, dict]]:
    """Read only scalar difficulty fields for development puzzles, outside training."""
    costs = []
    validation = {}
    with (root / "puzzles.jsonl").open(encoding="utf-8") as inventory:
        for line in inventory:
            split = _METADATA_SPLIT.search(line)[1]
            if split not in ("train", "validation"):
                continue
            fields = {
                name: int(pattern.search(line)[1]) for name, pattern in _METADATA_FIELDS.items()
            }
            if split == "train":
                costs.append(fields["nodes_visited"])
            else:
                validation[fields["puzzle_index"]] = fields
    return float(np.quantile(costs, 0.9, method="higher")), validation


def critic_quality(values: list[float], returns: list[float]) -> dict:
    """Score fixed predictions against actual completed discounted returns at gamma one."""
    error = [y - v for v, y in zip(values, returns, strict=True)]
    variance = pvariance(returns)
    return {
        "states": len(returns),
        "mse": mean(e * e for e in error),
        "constant_mean_mse": variance,
        "explained_variance": 1 - pvariance(error) / variance if variance else None,
        "mean_prediction": mean(values),
        "mean_target": mean(returns),
    }


def episode_summary(rows: list[dict]) -> dict:
    count = len(rows)
    solves = sum(e["end_reason"] == "solved" for e in rows)
    invalid = sum(e["end_reason"] == "illegal_action" for e in rows)
    moves = sum(e["length"] for e in rows)
    return {
        "puzzles": count,
        "solved": solves,
        "solve_rate": solves / count if count else None,
        "mean_return": mean(e["total_reward"] for e in rows) if count else None,
        "mean_length": moves / count if count else None,
        "invalid_actions": invalid,
        "invalid_action_rate": invalid / moves if moves else None,
    }


def evaluate_size(
    model: PuzzleActorCritic, source: PuzzleSource, seed: int | None, *, replay: bool = False
) -> dict:
    if source.split != "validation":
        raise ValueError("Scratch evaluations require development validation layouts")
    digest = sha256()
    actions = {}
    paths: dict[int, list[float]] = {}
    entropy = []

    with torch.random.fork_rng(devices=[]):
        policy = ActorCriticRolloutPolicy(model, seed=seed or 0, stochastic=seed is not None)
        collector = make_collector(source, policy, 32, seed or 0)

        def observe(t, active):
            output = t.policy
            if replay:
                for slot, action in zip(t.slots, output.actions.tolist(), strict=True):
                    actions.setdefault(active[slot], []).append(action)
            entropy.extend(output.categorical_entropy.tolist())
            for tensor in (output.actions, output.values, output.categorical_entropy):
                digest.update(tensor.numpy().tobytes())
            if seed is not None:
                for slot, value in zip(t.slots, output.values.tolist(), strict=True):
                    paths.setdefault(active[slot], []).append(value)

        rows = scheduled_collection(
            collector, source.puzzle_indices, on_step=observe, details=True
        )["episodes"]

    if replay:
        for i, row in enumerate(rows):
            row["actions"] = actions[i]
    result = {
        "outcomes": rows,
        "predictions_sha256": digest.hexdigest(),
        "entropy": mean(entropy),
        "summary": episode_summary(rows),
    }
    if seed is not None:
        result["completed_returns"] = {
            "values": [v for index in range(len(rows)) for v in paths[index]],
            "returns": [e["total_reward"] for index, e in enumerate(rows) for _ in paths[index]],
        }
    return result


def validation(
    model: PuzzleActorCritic,
    sources: dict[int, PuzzleSource],
    groups: tuple[float, dict[int, dict]],
    *,
    endpoint: bool,
    replay: bool = False,
) -> dict:
    threshold, metadata = groups
    results = {}
    for label, mode in [("greedy", (None,)), ("stochastic", EVAL_SEEDS if endpoint else ())]:
        if not mode:
            continue
        samples = {
            str(n): {str(s): evaluate_size(model, source, s, replay=replay) for s in mode}
            for n, source in sources.items()
        }
        by_size = {
            n: [row for run in trials.values() for row in run["outcomes"]]
            for n, trials in samples.items()
        }
        rows = sum(by_size.values(), [])
        if len(rows) != 500 * len(mode) or any(e["end_reason"] == "time_limit" for e in rows):
            raise ValueError("Expected complete validation schedules over 500 puzzles")
        summary = episode_summary(rows)
        size_summary = {n: episode_summary(group) for n, group in by_size.items()}
        summary["macro_rate"] = mean(v["solve_rate"] for v in size_summary.values())
        summary["entropy"] = sum(
            v["entropy"] * sum(e["length"] for e in v["outcomes"])
            for trials in samples.values()
            for v in trials.values()
        ) / sum(e["length"] for e in rows)
        item = {
            "summary": summary,
            "sizes": size_summary,
            "zero_singleton": episode_summary(
                [e for e in rows if metadata[e["puzzle_index"]]["singleton_regions"] == 0]
            ),
            "high_search_cost": episode_summary(
                [e for e in rows if metadata[e["puzzle_index"]]["nodes_visited"] >= threshold]
            ),
            "samples": samples,
        }
        if label == "stochastic":
            item["critic"] = {
                n: critic_quality(
                    sum([v["completed_returns"]["values"] for v in trials.values()], []),
                    sum([v["completed_returns"]["returns"] for v in trials.values()], []),
                )
                for n, trials in samples.items()
            }
        results[label] = item
    return results
